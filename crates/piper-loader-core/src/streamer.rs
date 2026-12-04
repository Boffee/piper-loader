use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::StreamHandle;
use crate::host_store::{HostStore, WeightId};
use crate::ticket_ring::TicketRing;

/// Registered logical unit (e.g. a DiT block, `embed`, `head`, or dense layer).
#[derive(Debug, Clone)]
pub struct UnitDef {
    pub unit_id: u32,
    pub layout_sig: u64,
    pub weights: Vec<WeightId>,
    pub nbytes: usize,
}

/// Reusable GPU slot allocated by PyTorch and registered with `BlockStreamer`.
#[derive(Debug, Clone)]
pub struct UnitSlotDef {
    pub slot_id: u32,
    pub layout_sig: u64,
    /// Raw GPU destination `data_ptr()` for each weight position in the unit.
    pub dst_ptrs: Vec<usize>,
    pub nbytes: usize,
}

/// Result of `enter_unit()` or `prefetch_unit()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitAcquire {
    pub slot_id: u32,
    pub cache_hit: bool,
    /// When `true`, raw base weights were just copied on `copy_stream`; caller
    /// may run optional GPU transcode / LoRA merge kernels on `copy_stream` and
    /// MUST call `finish_staging(slot_id, copy_stream, compute_stream)`.
    pub needs_finish_staging: bool,
}

#[derive(Debug, Clone, Default)]
pub struct StreamerStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetches: u64,
    pub evictions: u64,
}

struct SlotState {
    def: UnitSlotDef,
    /// `(unit_id, adapter_epoch)` currently resident in this slot.
    resident: Option<(u32, u64)>,
    ready_ticket: u64,
    last_reader_ticket: u64,
    in_use: bool,
    staging: bool,
    last_use_seq: u64,
}

struct StreamerInner {
    units: HashMap<u32, UnitDef>,
    slots: HashMap<u32, SlotState>,
    seq: u64,
    hits: u64,
    misses: u64,
    prefetches: u64,
    evictions: u64,
}

/// Explicit DiT & dense-layer block streamer with overlapped prefetch and
/// `adapter_epoch` LoRA hot-swap invalidation.
///
/// Replaces `ResidencyEngine` + `ElasticVramPool` + `StreamLease`:
/// - Zero hidden `nn.Module` hooks, zero execution predictor, zero mid-forward
///   budget resizing.
/// - Same-layout units (e.g. DiT `double_blocks[0..N]`) share ping-pong or
///   budgeted slots cleanly via one `TicketRing`.
/// - Swapping LoRA bumps `adapter_epoch`: cached slots with old epochs miss
///   automatically and re-merge from Tier 2a/2b RAM without touching disk.
pub struct BlockStreamer {
    host: Arc<HostStore>,
    tickets: Arc<TicketRing>,
    inner: Mutex<StreamerInner>,
}

impl BlockStreamer {
    #[must_use]
    pub fn new(host: Arc<HostStore>, tickets: Arc<TicketRing>) -> Self {
        Self {
            host,
            tickets,
            inner: Mutex::new(StreamerInner {
                units: HashMap::new(),
                slots: HashMap::new(),
                seq: 1,
                hits: 0,
                misses: 0,
                prefetches: 0,
                evictions: 0,
            }),
        }
    }

    pub fn register_unit(&self, def: UnitDef) -> Result<()> {
        let mut g = self.inner.lock();
        if g.units.contains_key(&def.unit_id) {
            return Err(LoaderError::InvalidArgument(format!(
                "unit_id {} already registered",
                def.unit_id
            )));
        }
        g.units.insert(def.unit_id, def);
        Ok(())
    }

    pub fn register_slot(&self, def: UnitSlotDef) -> Result<()> {
        let mut g = self.inner.lock();
        if g.slots.contains_key(&def.slot_id) {
            return Err(LoaderError::InvalidArgument(format!(
                "slot_id {} already registered",
                def.slot_id
            )));
        }
        g.slots.insert(
            def.slot_id,
            SlotState {
                def,
                resident: None,
                ready_ticket: 0,
                last_reader_ticket: 0,
                in_use: false,
                staging: false,
                last_use_seq: 0,
            },
        );
        Ok(())
    }

    /// Enter `unit_id` for execution on `compute_stream`.
    ///
    /// On cache hit (same `unit_id` and `adapter_epoch`), orders `compute_stream`
    /// after `ready_ticket` and returns immediately. On miss, selects an idle
    /// matching-layout slot, waits for its prior `last_reader_ticket` on
    /// `copy_stream`, stages all weights asynchronously, and returns
    /// `needs_finish_staging = true` (caller runs optional transcode/LoRA kernels
    /// on `copy_stream` and calls `finish_staging()`).
    pub fn enter_unit(
        &self,
        unit_id: u32,
        adapter_epoch: u64,
        compute_stream: StreamHandle,
        copy_stream: StreamHandle,
        cache_in_ram: bool,
    ) -> Result<UnitAcquire> {
        let (unit, hit_info, chosen_slot) = {
            let mut g = self.inner.lock();
            let unit = g
                .units
                .get(&unit_id)
                .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown unit_id {unit_id}")))?
                .clone();

            // Check for cache hit (including an already-prefetched slot!).
            let hit_id = g
                .slots
                .iter()
                .find(|(_, s)| {
                    !s.in_use && !s.staging && s.resident == Some((unit_id, adapter_epoch))
                })
                .map(|(&sid, _)| sid);

            if let Some(sid) = hit_id {
                g.seq += 1;
                let seq = g.seq;
                g.hits += 1;
                let slot = g.slots.get_mut(&sid).expect("hit slot");
                slot.in_use = true;
                slot.last_use_seq = seq;
                (unit, Some((sid, slot.ready_ticket)), None)
            } else {
                // Pick empty or LRU idle slot matching layout_sig.
                let vic_id = pick_streamer_slot(&g, unit.layout_sig).ok_or_else(|| {
                    LoaderError::Capacity(format!(
                        "no idle GPU slot available for unit {unit_id} (layout_sig={})",
                        unit.layout_sig
                    ))
                })?;
                let evicted = g.slots[&vic_id].resident.is_some();
                g.misses += 1;
                if evicted {
                    g.evictions += 1;
                }
                let slot = g.slots.get_mut(&vic_id).expect("victim slot");
                let prev_reader = slot.last_reader_ticket;
                let dst_ptrs = slot.def.dst_ptrs.clone();
                if dst_ptrs.len() != unit.weights.len() {
                    return Err(LoaderError::InvalidArgument(format!(
                        "slot {} has {} buffers, unit {} has {} weights",
                        vic_id,
                        dst_ptrs.len(),
                        unit_id,
                        unit.weights.len()
                    )));
                }
                slot.in_use = true;
                slot.staging = true;
                slot.resident = Some((unit_id, adapter_epoch));
                (unit, None, Some((vic_id, prev_reader, dst_ptrs)))
            }
        };

        if let Some((sid, ready_ticket)) = hit_info {
            self.tickets.wait_on_stream(compute_stream, ready_ticket)?;
            return Ok(UnitAcquire {
                slot_id: sid,
                cache_hit: true,
                needs_finish_staging: false,
            });
        }

        let (sid, prev_reader, dst_ptrs) = chosen_slot.expect("miss selected slot");
        if let Err(err) = self.stage_unit_into_slot(
            &unit.weights,
            &dst_ptrs,
            prev_reader,
            copy_stream,
            cache_in_ram,
        ) {
            let drain_ticket = self.tickets.stamp(copy_stream).unwrap_or(0);
            let mut g = self.inner.lock();
            if let Some(s) = g.slots.get_mut(&sid) {
                if drain_ticket != 0 {
                    s.last_reader_ticket = drain_ticket;
                }
                s.ready_ticket = 0;
                s.in_use = false;
                s.staging = false;
                s.resident = None;
            }
            return Err(err);
        }

        Ok(UnitAcquire {
            slot_id: sid,
            cache_hit: false,
            needs_finish_staging: true,
        })
    }

    /// Best-effort asynchronous prefetch of `unit_id` into an idle matching slot
    /// on `copy_stream`. Returns `Ok(None)` if already cached or no idle slot exists.
    pub fn prefetch_unit(
        &self,
        unit_id: u32,
        adapter_epoch: u64,
        copy_stream: StreamHandle,
        cache_in_ram: bool,
    ) -> Result<Option<UnitAcquire>> {
        let Some((unit, sid, prev_reader, dst_ptrs)) = ({
            let mut g = self.inner.lock();
            let unit = g
                .units
                .get(&unit_id)
                .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown unit_id {unit_id}")))?
                .clone();

            // Already resident or currently in use/staging -> skip!
            let already = g
                .slots
                .values()
                .any(|s| s.resident == Some((unit_id, adapter_epoch)));
            if already {
                return Ok(None);
            }
            let Some(vic_id) = pick_streamer_slot(&g, unit.layout_sig) else {
                return Ok(None);
            };
            let evicted = g.slots[&vic_id].resident.is_some();
            if evicted {
                g.evictions += 1;
            }
            g.prefetches += 1;
            let slot = g.slots.get_mut(&vic_id).expect("victim slot");
            let prev_reader = slot.last_reader_ticket;
            let dst_ptrs = slot.def.dst_ptrs.clone();
            if dst_ptrs.len() != unit.weights.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "slot {} buffer count mismatch for unit {}",
                    vic_id, unit_id
                )));
            }
            slot.staging = true;
            slot.resident = Some((unit_id, adapter_epoch));
            Some((unit, vic_id, prev_reader, dst_ptrs))
        }) else {
            return Ok(None);
        };

        if let Err(err) = self.stage_unit_into_slot(
            &unit.weights,
            &dst_ptrs,
            prev_reader,
            copy_stream,
            cache_in_ram,
        ) {
            let drain_ticket = self.tickets.stamp(copy_stream).unwrap_or(0);
            let mut g = self.inner.lock();
            if let Some(s) = g.slots.get_mut(&sid) {
                if drain_ticket != 0 {
                    s.last_reader_ticket = drain_ticket;
                }
                s.ready_ticket = 0;
                s.staging = false;
                s.resident = None;
            }
            return Err(err);
        }

        Ok(Some(UnitAcquire {
            slot_id: sid,
            cache_hit: false,
            needs_finish_staging: true,
        }))
    }

    /// Complete staging of `slot_id` on `copy_stream` (after optional GPU
    /// transcode or LoRA merge kernels), stamping its `ready_ticket` and
    /// optionally ordering `compute_stream` after it.
    pub fn finish_staging(
        &self,
        slot_id: u32,
        copy_stream: StreamHandle,
        compute_stream: Option<StreamHandle>,
    ) -> Result<u64> {
        let ticket = self.tickets.stamp(copy_stream)?;
        {
            let mut g = self.inner.lock();
            g.seq += 1;
            let seq = g.seq;
            let slot = g.slots.get_mut(&slot_id).ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown slot_id {slot_id}"))
            })?;
            slot.ready_ticket = ticket;
            slot.staging = false;
            slot.last_use_seq = seq;
        }
        if let Some(cs) = compute_stream {
            self.tickets.wait_on_stream(cs, ticket)?;
        }
        Ok(ticket)
    }

    /// Roll back a slot whose post-copy staging (e.g. GPU transcode or LoRA
    /// merge) failed before `finish_staging()` could complete, leaving the slot
    /// empty and reusable without wedging `reset_slots()`.
    pub fn abort_staging(&self, slot_id: u32, copy_stream: StreamHandle) -> Result<()> {
        {
            let g = self.inner.lock();
            let slot = g.slots.get(&slot_id).ok_or_else(|| {
                LoaderError::InvalidArgument(format!("unknown slot_id {slot_id}"))
            })?;
            if !slot.staging {
                return Err(LoaderError::State(format!(
                    "cannot abort staging on slot {slot_id}: slot is not staging"
                )));
            }
        }
        let ticket = self.tickets.stamp(copy_stream)?;
        let mut g = self.inner.lock();
        let slot = g
            .slots
            .get_mut(&slot_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown slot_id {slot_id}")))?;
        if !slot.staging {
            return Err(LoaderError::State(format!(
                "cannot abort staging on slot {slot_id}: slot is not staging"
            )));
        }
        slot.last_reader_ticket = ticket;
        slot.ready_ticket = 0;
        slot.in_use = false;
        slot.staging = false;
        slot.resident = None;
        Ok(())
    }

    /// Release `slot_id` after execution on `compute_stream` has been enqueued.
    pub fn exit_unit(&self, slot_id: u32, compute_stream: StreamHandle) -> Result<u64> {
        let ticket = self.tickets.stamp(compute_stream)?;
        let mut g = self.inner.lock();
        let slot = g
            .slots
            .get_mut(&slot_id)
            .ok_or_else(|| LoaderError::InvalidArgument(format!("unknown slot_id {slot_id}")))?;
        slot.last_reader_ticket = ticket;
        slot.in_use = false;
        Ok(ticket)
    }

    /// Step-boundary reset: rejects if any unit is currently active/staging,
    /// host-synchronizes all pending GPU tickets, and clears registered slots so
    /// caller can free or reallocate VRAM cleanly.
    pub fn reset_slots(&self) -> Result<()> {
        {
            let g = self.inner.lock();
            if g.slots.values().any(|s| s.in_use || s.staging) {
                return Err(LoaderError::State(
                    "cannot reset BlockStreamer slots while a unit is active or staging".into(),
                ));
            }
        }
        self.tickets.sync_all()?;
        let mut g = self.inner.lock();
        if g.slots.values().any(|s| s.in_use || s.staging) {
            return Err(LoaderError::State(
                "cannot reset BlockStreamer slots while a unit is active or staging".into(),
            ));
        }
        g.slots.clear();
        Ok(())
    }

    #[must_use]
    pub fn stats(&self) -> StreamerStats {
        let g = self.inner.lock();
        StreamerStats {
            hits: g.hits,
            misses: g.misses,
            prefetches: g.prefetches,
            evictions: g.evictions,
        }
    }

    fn stage_unit_into_slot(
        &self,
        weights: &[WeightId],
        dst_ptrs: &[usize],
        prev_reader_ticket: u64,
        copy_stream: StreamHandle,
        cache_in_ram: bool,
    ) -> Result<()> {
        // Guarantee copy_stream never overwrites storage still read by compute_stream.
        self.tickets
            .wait_on_stream(copy_stream, prev_reader_ticket)?;
        for (&wid, &dst_ptr) in weights.iter().zip(dst_ptrs) {
            unsafe {
                self.host.transfer_to_gpu(
                    wid,
                    dst_ptr,
                    copy_stream,
                    &self.tickets,
                    cache_in_ram,
                )?;
            }
        }
        Ok(())
    }
}

fn pick_streamer_slot(g: &StreamerInner, layout_sig: u64) -> Option<u32> {
    // Prefer empty idle slot first, then least-recently-used idle slot.
    let mut best_lru: Option<(u32, u64)> = None;
    for (&sid, s) in &g.slots {
        if s.def.layout_sig != layout_sig || s.in_use || s.staging {
            continue;
        }
        if s.resident.is_none() {
            return Some(sid);
        }
        if best_lru.is_none_or(|(_, seq)| s.last_use_seq < seq) {
            best_lru = Some((sid, s.last_use_seq));
        }
    }
    best_lru.map(|(sid, _)| sid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;
    use crate::host_store::{HostStoreConfig, WeightBacking};

    #[test]
    fn dit_ping_pong_prefetch_and_adapter_epoch_invalidation() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let ring = Arc::new(TicketRing::new(gpu.clone(), 32).unwrap());
        let host = Arc::new(
            HostStore::new(
                gpu.clone(),
                HostStoreConfig {
                    max_pinned_bytes: 65536,
                    max_private_bytes: 0,
                    slab_bytes: 65536,
                    bounce_slots: 2,
                    bounce_slot_bytes: 4096,
                    enable_direct_io: false,
                },
            )
            .unwrap(),
        );
        let streamer = BlockStreamer::new(host.clone(), ring);

        let w0 = host.register_weight(WeightBacking::Memory(Arc::new(vec![0x10; 64])));
        let w1 = host.register_weight(WeightBacking::Memory(Arc::new(vec![0x20; 64])));
        let w2 = host.register_weight(WeightBacking::Memory(Arc::new(vec![0x30; 64])));
        for (i, w) in [(0, w0), (1, w1), (2, w2)] {
            streamer
                .register_unit(UnitDef {
                    unit_id: i,
                    layout_sig: 1,
                    weights: vec![w],
                    nbytes: 64,
                })
                .unwrap();
        }

        let mut slot0_buf = vec![0u8; 64];
        let mut slot1_buf = vec![0u8; 64];
        streamer
            .register_slot(UnitSlotDef {
                slot_id: 0,
                layout_sig: 1,
                dst_ptrs: vec![slot0_buf.as_mut_ptr() as usize],
                nbytes: 64,
            })
            .unwrap();
        streamer
            .register_slot(UnitSlotDef {
                slot_id: 1,
                layout_sig: 1,
                dst_ptrs: vec![slot1_buf.as_mut_ptr() as usize],
                nbytes: 64,
            })
            .unwrap();

        let comp = StreamHandle(1);
        let copy = StreamHandle(2);

        // Step 1: enter unit 0 (miss), prefetch unit 1 into slot 1, exit unit 0.
        let a0 = streamer.enter_unit(0, 1, comp, copy, true).unwrap();
        assert!(!a0.cache_hit && a0.needs_finish_staging);
        streamer
            .finish_staging(a0.slot_id, copy, Some(comp))
            .unwrap();

        let p1 = streamer.prefetch_unit(1, 1, copy, true).unwrap().unwrap();
        assert_ne!(p1.slot_id, a0.slot_id);
        streamer.finish_staging(p1.slot_id, copy, None).unwrap();
        streamer.exit_unit(a0.slot_id, comp).unwrap();

        // Enter unit 1 -> cache hit from overlapped prefetch!
        let a1 = streamer.enter_unit(1, 1, comp, copy, true).unwrap();
        assert!(a1.cache_hit && !a1.needs_finish_staging);
        assert_eq!(a1.slot_id, p1.slot_id);
        streamer.exit_unit(a1.slot_id, comp).unwrap();

        // Bump adapter_epoch (LoRA swap!) -> unit 1 misses and re-stages cleanly!
        let a1_lora = streamer.enter_unit(1, 2, comp, copy, true).unwrap();
        assert!(!a1_lora.cache_hit && a1_lora.needs_finish_staging);
        streamer
            .finish_staging(a1_lora.slot_id, copy, Some(comp))
            .unwrap();
        streamer.exit_unit(a1_lora.slot_id, comp).unwrap();
        assert_eq!(streamer.stats().hits, 1);
        assert_eq!(streamer.stats().prefetches, 1);
    }
}
