use std::sync::Arc;

use crate::error::Result;
use crate::gpu_ffi::StreamHandle;
use crate::host_store::{HostStore, WeightId};
use crate::ticket_ring::TicketRing;

/// One-shot all-resident GPU weight loader.
///
/// Loads every weight (or a modified LoRA subset) via `HostStore` on `stream`
/// and host-synchronizes once before returning so subsequent forward passes and
/// CUDA/HIP Graph captures execute with zero per-layer loader calls and zero
/// cross-stream event waits.
pub struct ResidentStore {
    host: Arc<HostStore>,
    tickets: Arc<TicketRing>,
}

impl ResidentStore {
    #[must_use]
    pub fn new(host: Arc<HostStore>, tickets: Arc<TicketRing>) -> Self {
        Self { host, tickets }
    }

    /// Copy `(weight_id, dst_gpu_ptr)` pairs on `stream` and host-synchronize
    /// once at the end so all destination tensors are graph-capture-ready.
    ///
    /// # Safety
    /// Each `dst_gpu_ptr` must be a valid GPU allocation of at least
    /// `host.weight_nbytes(weight_id)` bytes.
    pub unsafe fn load_and_sync(
        &self,
        items: &[(WeightId, usize)],
        stream: StreamHandle,
        cache_in_ram: bool,
    ) -> Result<()> {
        let mut last_ticket = 0u64;
        for &(weight_id, dst_gpu) in items {
            let t = unsafe {
                self.host.transfer_to_gpu(
                    weight_id,
                    dst_gpu,
                    stream,
                    &self.tickets,
                    cache_in_ram,
                )?
            };
            if t != 0 {
                last_ticket = t;
            }
        }
        if last_ticket != 0 {
            self.tickets.sync_host(last_ticket)?;
        }
        Ok(())
    }

    /// Asynchronous variant (no host sync) for callers chaining GPU transcode or
    /// LoRA merge kernels on `stream` before calling `sync_ticket()`.
    ///
    /// # Safety
    /// Each `dst_gpu_ptr` must be a valid GPU allocation of at least
    /// `host.weight_nbytes(weight_id)` bytes.
    pub unsafe fn load_async(
        &self,
        items: &[(WeightId, usize)],
        stream: StreamHandle,
        cache_in_ram: bool,
    ) -> Result<u64> {
        let mut last_ticket = 0u64;
        for &(weight_id, dst_gpu) in items {
            let t = unsafe {
                self.host.transfer_to_gpu(
                    weight_id,
                    dst_gpu,
                    stream,
                    &self.tickets,
                    cache_in_ram,
                )?
            };
            if t != 0 {
                last_ticket = t;
            }
        }
        Ok(last_ticket)
    }

    pub fn sync_ticket(&self, ticket: u64) -> Result<()> {
        self.tickets.sync_host(ticket)
    }
}
