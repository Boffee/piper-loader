//! Compile-time GPU-API-free asynchronous host read-ahead producer for [`HostStore`].
//!
//! Reads cold disk / non-pinned entries in bounded `<= io_buffer_bytes` chunks on a background
//! thread holding ONLY `Arc<Mutex<RamCache>>` and `Arc<DirectFileReader>` — structurally
//! guaranteeing zero CUDA/HIP API calls, zero raw GPU pointers off-thread, and compile-time
//! CUDA/HIP Graph capture safety.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

use parking_lot::Mutex;

use crate::direct_io::DirectFileReader;
use crate::error::{LoaderError, Result};
use crate::host_memory::SPAN_ALIGNMENT;
use crate::host_store::HostStore;
use crate::host_store::cpu_read::{
    CpuReadMode, CpuReadStats, read_backing_range_with, read_ranges_gpu_api_free,
};
use crate::host_store::entry::{CpuReadRange, EntryId};
use crate::host_store::ram_cache::RamCache;

pub(super) enum PrefetchChunk {
    /// One contiguous `<= segment_capacity` slice of an oversized (`> segment_capacity`) entry.
    Slice {
        entry_id: EntryId,
        source_offset: usize,
        bytes: Vec<u8>,
    },
    /// One packed batch of consecutive small non-pinned entries (`<= segment_capacity` total).
    Batch {
        entries: Vec<(EntryId, usize, usize)>,
        bytes: Vec<u8>,
        stats: CpuReadStats,
    },
}

struct PrefetchSession {
    cancel: Arc<AtomicBool>,
    receiver: Option<Receiver<Result<PrefetchChunk>>>,
    worker: Option<JoinHandle<()>>,
    // Validates originating `HostStore` on consumption, drops strictly AFTER `worker.join()` in
    // `Drop` so `RamCache::drop` never executes on the background thread, and releases immediately
    // once closed or consumed.
    cache: Arc<Mutex<RamCache>>,
}

impl Drop for PrefetchSession {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.receiver = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Active chunk reader taken from [`HostPrefetch`] during one main-thread GPU transfer.
///
/// Dropping before draining cancels remaining host reads, drops the receiver (immediately
/// unblocking any parked sender), and joins the producer thread.
pub(super) struct PrefetchReader {
    session: PrefetchSession,
    peeked: Option<PrefetchChunk>,
}

impl PrefetchReader {
    pub(super) fn peek(&mut self) -> Result<Option<&PrefetchChunk>> {
        if self.peeked.is_none()
            && let Some(rx) = self.session.receiver.as_ref()
            && let Ok(next) = rx.recv()
        {
            self.peeked = Some(next?);
        }
        Ok(self.peeked.as_ref())
    }

    pub(super) fn take_peeked(&mut self) -> Option<PrefetchChunk> {
        self.peeked.take()
    }

    pub(super) fn take_matching_slice(
        &mut self,
        expected_entry_id: EntryId,
        expected_offset: usize,
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        let Some(PrefetchChunk::Slice {
            entry_id,
            source_offset,
            bytes,
        }) = self.peek()?
        else {
            return Err(LoaderError::State(
                "host prefetch ended prematurely during oversized entry".into(),
            ));
        };
        if *entry_id != expected_entry_id || *source_offset != expected_offset {
            return Err(LoaderError::State(
                "host prefetch slice offset mismatch".into(),
            ));
        }
        if bytes.is_empty() || bytes.len() > max_bytes {
            return Err(LoaderError::State(format!(
                "host prefetch slice length {}B out of bounds for remaining {max_bytes}B",
                bytes.len()
            )));
        }
        let Some(PrefetchChunk::Slice { bytes, .. }) = self.take_peeked() else {
            unreachable!("just peeked matching Slice");
        };
        Ok(bytes)
    }
}

/// RAII handle for an in-flight, compile-time GPU-API-free host read-ahead.
///
/// Holds no `GpuRuntime`, no GPU pointers, and no `HostStore` — safe to cancel or drop during
/// active CUDA/HIP Graph capture without any GPU synchronization.
pub struct HostPrefetch {
    session: Mutex<Option<PrefetchSession>>,
}

impl HostPrefetch {
    /// Cancel remaining host reads and join the producer thread (pure CPU, idempotent).
    pub fn close(&self) {
        let session = self.session.lock().take();
        drop(session);
    }

    /// Return `true` if this prefetch has been consumed or closed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.session.lock().is_none()
    }

    pub(super) fn take_reader(
        &self,
        expected_cache: &Arc<Mutex<RamCache>>,
    ) -> Result<Option<PrefetchReader>> {
        let mut guard = self.session.lock();
        if let Some(session) = guard.as_ref()
            && !Arc::ptr_eq(&session.cache, expected_cache)
        {
            return Err(LoaderError::InvalidArgument(
                "HostPrefetch belongs to a different HostStore".into(),
            ));
        }
        Ok(guard.take().map(|session| PrefetchReader {
            session,
            peeked: None,
        }))
    }
}

impl Drop for HostPrefetch {
    fn drop(&mut self) {
        self.close();
    }
}

/// Compile-time GPU-API-free producer loop: takes ONLY `Arc<Mutex<RamCache>>` and
/// `Arc<DirectFileReader>` (zero access to `GpuRuntime`).
fn run_prefetch_producer(
    cache: Arc<Mutex<RamCache>>,
    reader: Arc<DirectFileReader>,
    items: Vec<(EntryId, usize)>,
    segment_capacity: usize,
    cancel: Arc<AtomicBool>,
    sender: SyncSender<Result<PrefetchChunk>>,
) {
    if let Err(error) =
        run_prefetch_loop(&cache, &reader, &items, segment_capacity, &cancel, &sender)
        && !cancel.load(Ordering::Acquire)
    {
        // All `cache.lock()` guards have dropped before `run_prefetch_loop` returns, so channel
        // backpressure here can never retain `cache.lock()` and deadlock consumers.
        let _ = sender.send(Err(error));
    }
}

fn run_prefetch_loop(
    cache: &Arc<Mutex<RamCache>>,
    reader: &DirectFileReader,
    items: &[(EntryId, usize)],
    segment_capacity: usize,
    cancel: &AtomicBool,
    sender: &SyncSender<Result<PrefetchChunk>>,
) -> Result<()> {
    let mut index = 0usize;
    while index < items.len() {
        if cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let (first_id, first_bytes) = items[index];
        if first_bytes > segment_capacity {
            let registered = {
                let mut guard = cache.lock();
                if guard.lookup_any_cached(first_id, false).is_some() {
                    index += 1;
                    continue;
                }
                guard.get_backing(first_id)?
            };
            let mut offset = 0usize;
            while offset < first_bytes {
                if cancel.load(Ordering::Acquire) {
                    return Ok(());
                }
                let take = (first_bytes - offset).min(segment_capacity);
                let mut buffer = vec![0u8; take];
                read_backing_range_with(reader, &registered, offset, &mut buffer, Some(cancel))?;
                if sender
                    .send(Ok(PrefetchChunk::Slice {
                        entry_id: first_id,
                        source_offset: offset,
                        bytes: buffer,
                    }))
                    .is_err()
                {
                    return Ok(());
                }
                offset += take;
            }
            index += 1;
            continue;
        }

        let mut ranges: Vec<CpuReadRange> = Vec::new();
        let mut entries: Vec<(EntryId, usize, usize)> = Vec::new();
        let mut cursor = 0usize;
        {
            let guard = cache.lock();
            if guard.is_pinned_cached(first_id) {
                index += 1;
                continue;
            }
            while index < items.len() {
                let (id, size_bytes) = items[index];
                if size_bytes > segment_capacity || guard.is_pinned_cached(id) {
                    break;
                }
                if !entries.is_empty() && cursor.saturating_add(size_bytes) > segment_capacity {
                    break;
                }
                ranges.push(CpuReadRange {
                    id,
                    source_offset: 0,
                    destination_offset: cursor,
                    size_bytes,
                });
                entries.push((id, cursor, size_bytes));
                cursor += size_bytes;
                index += 1;
            }
        }
        let mut buffer = vec![0u8; cursor];
        let stats = read_ranges_gpu_api_free(
            cache,
            reader,
            &mut buffer,
            &ranges,
            CpuReadMode::ReadOnly,
            Some(cancel),
        )?;
        if sender
            .send(Ok(PrefetchChunk::Batch {
                entries,
                bytes: buffer,
                stats,
            }))
            .is_err()
        {
            return Ok(());
        }
    }
    Ok(())
}

impl HostStore {
    /// Start an asynchronous, compile-time GPU-API-free host read-ahead for `entry_ids`.
    ///
    /// Returns `Ok(None)` immediately (zero threads spawned) when `entry_ids` is empty or every
    /// non-empty entry is already cached in pinned RAM. Otherwise spawns a bounded background
    /// producer streaming `<= io_buffer_bytes` chunks to be consumed by
    /// [`Self::transfer_batch_to_gpu_with_prefetch`].
    pub fn start_host_prefetch(&self, entry_ids: &[EntryId]) -> Result<Option<HostPrefetch>> {
        if entry_ids.is_empty() {
            return Ok(None);
        }
        let mut items = Vec::with_capacity(entry_ids.len());
        let mut all_pinned = true;
        {
            let guard = self.cache.lock();
            for &id in entry_ids {
                let size_bytes = guard.get_entry_bytes(id)?;
                if size_bytes == 0 {
                    continue;
                }
                all_pinned &= guard.is_pinned_cached(id);
                items.push((id, size_bytes));
            }
        }
        if items.is_empty() || all_pinned {
            return Ok(None);
        }

        let segment_capacity = self.io_buffer_bytes_config.max(SPAN_ALIGNMENT);
        let channel_depth = self.num_io_buffers_config.clamp(1, 8);
        let (sender, receiver) = mpsc::sync_channel(channel_depth);
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cache = Arc::clone(&self.cache);
        let worker_reader = Arc::clone(&self.reader);
        let worker_cancel = Arc::clone(&cancel);

        let Ok(worker) = thread::Builder::new()
            .name("piper-host-prefetch".into())
            .spawn(move || {
                run_prefetch_producer(
                    worker_cache,
                    worker_reader,
                    items,
                    segment_capacity,
                    worker_cancel,
                    sender,
                );
            })
        else {
            return Ok(None);
        };

        Ok(Some(HostPrefetch {
            session: Mutex::new(Some(PrefetchSession {
                cancel,
                receiver: Some(receiver),
                worker: Some(worker),
                cache: Arc::clone(&self.cache),
            })),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;
    use crate::host_store::HostStoreConfig;
    use crate::host_store::entry::EntryBacking;

    #[test]
    fn producer_error_send_under_full_channel_never_holds_cache_lock() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let store = Arc::new(
            HostStore::new(
                gpu,
                HostStoreConfig {
                    max_pinned_bytes: 16 * 1024,
                    max_pageable_bytes: 0,
                    chunk_bytes: 16 * 1024,
                    num_io_buffers: 1,
                    io_buffer_bytes: 4096,
                    direct_io: false,
                },
            )
            .unwrap(),
        );
        let id_a = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x11u8; 4096])))
            .unwrap();
        let id_missing = store
            .register_entry(EntryBacking::Memory(Arc::new(vec![0x22u8; 8192])))
            .unwrap();
        store.unregister_entry(id_missing).unwrap();

        let (sender, receiver) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cache = Arc::clone(&store.cache);
        let worker_reader = Arc::clone(&store.reader);
        let worker_cancel = Arc::clone(&cancel);
        // Send two 4 KiB batches first so receiving the first guarantees the producer is running,
        // has refilled the 1-slot channel with the second, and immediately hits `get_backing`
        // failure on the oversized `id_missing` while the channel is full.
        let items = vec![(id_a, 4096), (id_a, 4096), (id_missing, 8192)];
        let worker = thread::spawn(move || {
            run_prefetch_producer(
                worker_cache,
                worker_reader,
                items,
                4096,
                worker_cancel,
                sender,
            );
        });

        // Receive chunk 0 so producer sends chunk 1 (refilling the 1-slot channel) and blocks in
        // `sender.send(Err(_))` on `id_missing`.
        assert!(matches!(
            receiver.recv().unwrap(),
            Ok(PrefetchChunk::Batch { .. })
        ));

        // Repeatedly acquire `store.cache` on a watchdog thread while chunk 1 remains unread in
        // the channel; if the producer holds `cache.lock()` across `sender.send(Err)`, this
        // deadlocks and trips the timeout instead of completing immediately.
        let probe_store = Arc::clone(&store);
        let (done_tx, done_rx) = mpsc::channel();
        let probe = thread::spawn(move || {
            for _ in 0..1024 {
                let _ = probe_store.stats();
                thread::yield_now();
            }
            let _ = done_tx.send(());
        });
        let probe_result = done_rx.recv_timeout(Duration::from_secs(2));
        if probe_result.is_err() {
            // Unblock the deadlocked producer so the test fails cleanly instead of hanging.
            drop(receiver);
            let _ = probe.join();
            let _ = worker.join();
            panic!("producer held RamCache mutex while blocked sending error on full channel");
        }
        probe.join().unwrap();
        assert!(matches!(
            receiver.recv().unwrap(),
            Ok(PrefetchChunk::Batch { .. })
        ));
        assert!(matches!(
            receiver.recv().unwrap(),
            Err(LoaderError::InvalidArgument(_))
        ));
        worker.join().unwrap();
    }
}
