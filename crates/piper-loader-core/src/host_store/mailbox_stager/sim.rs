//! Deterministic CPU GPU-side doorbell simulator for `FakeGpuRuntime` tests.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use super::MailboxStager;
use super::wire::{
    MAILBOX_OFF_ACK_SEQ, MAILBOX_OFF_DONE_SEQ, MAILBOX_OFF_FETCH_ITEMS, MAILBOX_OFF_FLAGS,
    MAILBOX_OFF_FREE_GEN, MAILBOX_OFF_NUM_EVICT, MAILBOX_OFF_NUM_FETCH, MAILBOX_OFF_NUM_SLABS,
    MAILBOX_OFF_PROMOTED_MASK, MAILBOX_OFF_REQ_SEQ, MAILBOX_OFF_STATUS, MAILBOX_OFF_TAG,
};
use super::worker::TargetKind;
use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuBackendKind;

impl MailboxStager {
    fn validate_sim_target_slab_bytes(&self, tag: i32, slab_copy_bytes: &[usize]) -> Result<bool> {
        let Some(target) = self.shared.targets.lock().get(&tag).cloned() else {
            return Ok(false);
        };
        for (s, &nbytes) in slab_copy_bytes.iter().enumerate() {
            let target_max = match target.as_ref() {
                TargetKind::IndexedEntries {
                    slab_slot_bytes, ..
                } => slab_slot_bytes.get(s).copied().unwrap_or(0),
                TargetKind::SegmentedBatch { segment_bytes, .. } => {
                    if s == 0 {
                        *segment_bytes
                    } else {
                        0
                    }
                }
                TargetKind::RowTable {
                    field_aligned_strides,
                    ..
                } => field_aligned_strides.get(s).copied().unwrap_or(0),
                TargetKind::ExclusiveState { state_map } => {
                    if s == 0 {
                        state_map.entry_bytes
                    } else {
                        0
                    }
                }
            };
            if nbytes > target_max {
                return Err(LoaderError::InvalidArgument(format!(
                    "slab_copy_bytes[{s}] ({nbytes}) exceeds registered target slab size ({target_max})"
                )));
            }
        }
        Ok(true)
    }

    fn validate_sim_exchange(
        &self,
        tag: i32,
        fetch_items: &[i32],
        evict_items: &[i32],
        slab_copy_bytes: &[usize],
        fetch_dst_ptrs: &[Vec<usize>],
        evict_src_ptrs: &[Vec<usize>],
    ) -> Result<bool> {
        if self.runtime.backend() != GpuBackendKind::Fake {
            return Err(LoaderError::InvalidArgument(
                "simulate_gpu_exchange is only supported on FakeGpuRuntime".into(),
            ));
        }
        self.check_error()?;
        let num_slabs = slab_copy_bytes.len();
        if num_slabs == 0 || num_slabs > self.shared.max_slabs {
            return Err(LoaderError::InvalidArgument(format!(
                "invalid num_slabs {num_slabs}"
            )));
        }
        if fetch_items.len() > self.shared.max_items || evict_items.len() > self.shared.max_items {
            return Err(LoaderError::InvalidArgument(
                "simulate_gpu_exchange items exceed max_items".into(),
            ));
        }
        for (label, items, ptrs) in [
            ("fetch_dst_ptrs", fetch_items, fetch_dst_ptrs),
            ("evict_src_ptrs", evict_items, evict_src_ptrs),
        ] {
            if !items.is_empty() {
                if ptrs.len() != num_slabs {
                    return Err(LoaderError::InvalidArgument(format!(
                        "{label} len ({}) != num_slabs ({num_slabs})",
                        ptrs.len()
                    )));
                }
                for (s, row) in ptrs.iter().enumerate() {
                    if row.len() != items.len() {
                        return Err(LoaderError::InvalidArgument(format!(
                            "{label}[{s}] len ({}) != items len ({})",
                            row.len(),
                            items.len()
                        )));
                    }
                }
            }
        }
        for (s, &nbytes) in slab_copy_bytes.iter().enumerate() {
            let fetch_max = self
                .shared
                .bounce_fetch
                .slab_strides
                .get(s)
                .copied()
                .unwrap_or(0);
            if nbytes > fetch_max {
                return Err(LoaderError::InvalidArgument(format!(
                    "slab_copy_bytes[{s}] ({nbytes}) exceeds bounce fetch stride ({fetch_max})"
                )));
            }
            if !evict_items.is_empty()
                && let Some(be) = &self.shared.bounce_evict
            {
                let evict_max = be.slab_strides.get(s).copied().unwrap_or(0);
                if nbytes > evict_max {
                    return Err(LoaderError::InvalidArgument(format!(
                        "slab_copy_bytes[{s}] ({nbytes}) exceeds bounce evict stride ({evict_max})"
                    )));
                }
            }
        }
        self.validate_sim_target_slab_bytes(tag, slab_copy_bytes)
    }

    /// Execute one GPU-side doorbell round-trip on CPU for deterministic `FakeGpuRuntime`
    /// testing (exercises the real ring buffer, worker thread, zero-copy/bounce paths,
    /// `promoted_mask`, and error latching without GPU hardware).
    ///
    /// # Safety
    /// Every nonzero pointer in `fetch_dst_ptrs[s][i]` must point to a writable CPU buffer of
    /// `slab_copy_bytes[s]` bytes, and every nonzero pointer in `evict_src_ptrs[s][i]` must
    /// point to a readable CPU buffer of `slab_copy_bytes[s]` bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn simulate_gpu_exchange(
        &self,
        tag: i32,
        fetch_items: &[i32],
        evict_items: &[i32],
        promoted_mask: [u64; 4],
        slab_copy_bytes: &[usize],
        fetch_dst_ptrs: &[Vec<usize>],
        evict_src_ptrs: &[Vec<usize>],
    ) -> Result<()> {
        let tag_validated = self.validate_sim_exchange(
            tag,
            fetch_items,
            evict_items,
            slab_copy_bytes,
            fetch_dst_ptrs,
            evict_src_ptrs,
        )?;
        let num_slabs = slab_copy_bytes.len();

        let (seq, _ring_keep, _fetch_keep, _evict_keep) = {
            let mut inner = self.inner.lock();
            if !inner.is_open() {
                return Err(LoaderError::State("MailboxStager is closed".into()));
            }
            if self.shared.abort.load(Ordering::Acquire) {
                return self
                    .check_error()
                    .and(Err(LoaderError::State("MailboxStager is aborted".into())));
            }
            let r = inner
                .ring_buf
                .as_ref()
                .map(Arc::clone)
                .ok_or_else(|| LoaderError::State("MailboxStager is closed".into()))?;
            let bf = inner
                .bounce_fetch_buf
                .as_ref()
                .map(Arc::clone)
                .ok_or_else(|| LoaderError::State("MailboxStager is closed".into()))?;
            let be = inner.bounce_evict_buf.as_ref().map(Arc::clone);
            let s = inner.sim_seq;
            inner.sim_seq += 1;
            (s, r, bf, be)
        };
        let slot_idx = ((seq - 1) % (self.shared.num_slots as i64)) as usize;
        let slot_gen = (seq - 1) / (self.shared.num_slots as i64);
        let slot = self.shared.slot_view(slot_idx);

        if slot_gen > 0 {
            let free_ptr = slot.atomic_i64(MAILBOX_OFF_FREE_GEN);
            while free_ptr.load(Ordering::Acquire) < slot_gen {
                if self.shared.stop.load(Ordering::Acquire) {
                    return Err(LoaderError::State(
                        "MailboxStager closed during exchange".into(),
                    ));
                }
                thread::yield_now();
            }
        }

        // Write Cacheline 0 payload + item arrays.
        // SAFETY: `FakeGpuRuntime` host memory is kept alive by `_ring_keep` and exclusively
        // owned by this GPU simulator until `req_seq` is published with Release.
        unsafe {
            *((slot.base + MAILBOX_OFF_NUM_FETCH) as *mut i32) = fetch_items.len() as i32;
            *((slot.base + MAILBOX_OFF_NUM_EVICT) as *mut i32) = evict_items.len() as i32;
            *((slot.base + MAILBOX_OFF_NUM_SLABS) as *mut i32) = num_slabs as i32;
            *((slot.base + MAILBOX_OFF_TAG) as *mut i32) = tag;
            *((slot.base + MAILBOX_OFF_FLAGS) as *mut i32) = 0;
            let mp = (slot.base + MAILBOX_OFF_PROMOTED_MASK) as *mut u64;
            for (k, &word) in promoted_mask.iter().enumerate() {
                *mp.add(k) = word;
            }
            if !fetch_items.is_empty() {
                std::ptr::copy_nonoverlapping(
                    fetch_items.as_ptr(),
                    (slot.base + MAILBOX_OFF_FETCH_ITEMS) as *mut i32,
                    fetch_items.len(),
                );
            }
            if !evict_items.is_empty() {
                std::ptr::copy_nonoverlapping(
                    evict_items.as_ptr(),
                    (slot.base + slot.off_evict_items) as *mut i32,
                    evict_items.len(),
                );
            }
        }

        slot.atomic_i64(MAILBOX_OFF_REQ_SEQ)
            .store(seq, Ordering::Release);

        while slot.atomic_i64(MAILBOX_OFF_ACK_SEQ).load(Ordering::Acquire) != seq {
            if self.shared.stop.load(Ordering::Acquire) {
                return Err(LoaderError::State(
                    "MailboxStager closed during exchange".into(),
                ));
            }
            thread::yield_now();
        }
        let status = slot.atomic_i32(MAILBOX_OFF_STATUS).load(Ordering::Relaxed);
        if status != 0 {
            self.check_error()?;
            return Err(LoaderError::State(format!(
                "HostMailbox request {seq} failed with status {status}"
            )));
        }

        // Guard against TOCTOU where a concurrently registered `tag` appeared between
        // `validate_sim_exchange` and worker resolution with smaller slab sizes than
        // `slab_copy_bytes`: complete `done_seq` cleanly without issuing OOB copies.
        let copy_check = if tag_validated {
            Ok(())
        } else {
            self.validate_sim_target_slab_bytes(tag, slab_copy_bytes)
                .and_then(|found| {
                    if found {
                        Ok(())
                    } else {
                        Err(LoaderError::State(format!(
                            "HostMailbox request {seq} resolved unregistered target tag {tag}"
                        )))
                    }
                })
        };

        if copy_check.is_ok() {
            // Simulate GPU D2H first, then H2D (exact same order as `exchange.py`!).
            for (s, &nbytes) in slab_copy_bytes.iter().enumerate() {
                if !evict_items.is_empty() {
                    let srcs = &evict_src_ptrs[s];
                    for (i, &raw_id) in evict_items.iter().enumerate() {
                        if raw_id < 0 {
                            continue;
                        }
                        // SAFETY: `dst_ptrs[s, i]` was written before `ack_seq` Release.
                        let dst_dev = unsafe {
                            *((slot.base + slot.off_dst_ptrs) as *const u64)
                                .add(s * self.shared.max_items + i)
                        };
                        if dst_dev != 0 && srcs[i] != 0 {
                            // SAFETY: On `FakeGpuRuntime`, `dev_ptr == host_ptr`, `_evict_keep` /
                            // worker pin keeps `dst_dev` live for `nbytes`, and caller guarantees
                            // `srcs[i]` is readable for `nbytes` bytes.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    srcs[i] as *const u8,
                                    dst_dev as *mut u8,
                                    nbytes,
                                );
                            }
                        }
                    }
                }
                if !fetch_items.is_empty() {
                    let dsts = &fetch_dst_ptrs[s];
                    for (i, &raw_id) in fetch_items.iter().enumerate() {
                        if raw_id < 0 {
                            continue;
                        }
                        // SAFETY: `src_ptrs[s, i]` was written before `ack_seq` Release.
                        let src_dev = unsafe {
                            *((slot.base + slot.off_src_ptrs) as *const u64)
                                .add(s * self.shared.max_items + i)
                        };
                        if src_dev != 0 && dsts[i] != 0 {
                            // SAFETY: On `FakeGpuRuntime`, `dev_ptr == host_ptr`, `_fetch_keep` /
                            // worker pin keeps `src_dev` live for `nbytes`, and caller guarantees
                            // `dsts[i]` is writable for `nbytes` bytes.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    src_dev as *const u8,
                                    dsts[i] as *mut u8,
                                    nbytes,
                                );
                            }
                        }
                    }
                }
            }
        }

        slot.atomic_i64(MAILBOX_OFF_DONE_SEQ)
            .store(seq, Ordering::Release);
        while slot
            .atomic_i64(MAILBOX_OFF_FREE_GEN)
            .load(Ordering::Acquire)
            < slot_gen + 1
        {
            if self.shared.stop.load(Ordering::Acquire) {
                return Err(LoaderError::State(
                    "MailboxStager closed during exchange".into(),
                ));
            }
            thread::yield_now();
        }
        copy_check?;
        self.check_error()
    }
}
