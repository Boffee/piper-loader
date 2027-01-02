//! RAII GPU-pinned host memory region owned privately by `gpu_ffi`.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use super::{DeviceGuard, GpuRuntime, allocate_zeroed_mapped_host};
use crate::error::Result;
use crate::host_memory::{AlignedRegion, resolve_aligned_size};

enum PinnedStorage {
    /// Page-aligned [`AlignedRegion`] registered via backend host registration; `close()` calls
    /// `unregister_host` before releasing the mapping (leaking on unregistration failure).
    RegisteredRegion(AlignedRegion),
    /// Driver-allocated coherent mapped host memory (`allocate_mapped_host`); `close()` releases
    /// directly via `free_mapped_host`.
    AllocatedMapped,
}

struct PinnedBacking {
    runtime: Arc<dyn GpuRuntime>,
    device_id: Option<i32>,
    storage: PinnedStorage,
}

/// Page-aligned GPU-pinned host memory region with optional verified UVA GPU mapping.
///
/// Allocated via [`GpuRuntime::allocate_pinned_host`]; each backend selects its coherent pinning
/// strategy privately (CUDA: 2 MiB THP [`AlignedRegion`] + `cudaHostRegister`; ROCm/HIP:
/// `hipHostMalloc(..., Portable | Mapped | Coherent)` with fallback to [`AlignedRegion`] +
/// `hipHostRegister(Portable)`).
pub struct PinnedHostRegion {
    pointer: *mut u8,
    size_bytes: usize,
    uva_device_base: Option<u64>,
    backing: Option<PinnedBacking>,
}

// SAFETY: `PinnedHostRegion` owns a unique pinned host virtual memory allocation.
unsafe impl Send for PinnedHostRegion {}
// SAFETY: Shared references only expose immutable base pointer/metadata; mutation requires `&mut self`.
unsafe impl Sync for PinnedHostRegion {}

impl PinnedHostRegion {
    /// Allocate `size_bytes` (rounded up to OS page size) of GPU-pinned host memory.
    ///
    /// When `use_allocated_mapped` is `true`, attempts direct coherent mapped allocation
    /// (`allocate_mapped_host`) first, falling back to an OS [`AlignedRegion`] + host registration.
    pub(super) fn allocate(
        runtime: Arc<dyn GpuRuntime>,
        size_bytes: usize,
        use_allocated_mapped: bool,
    ) -> Result<Self> {
        let (allocated_bytes, page) = resolve_aligned_size(size_bytes)?;
        if use_allocated_mapped
            && let Ok((non_null, device_id)) =
                allocate_zeroed_mapped_host(runtime.as_ref(), allocated_bytes, page)
        {
            return Ok(Self::build(
                runtime,
                non_null.as_ptr(),
                allocated_bytes,
                device_id,
                PinnedStorage::AllocatedMapped,
                true,
            ));
        }
        let mut aligned_region = AlignedRegion::allocate(allocated_bytes)?;
        let pointer = aligned_region.as_mut_pointer();
        let region_bytes = aligned_region.size_bytes();
        // SAFETY: `aligned_region` owns a live page-aligned allocation of `region_bytes` bytes;
        // `PinnedHostRegion` unregisters it before dropping.
        let is_mapped = unsafe { runtime.register_host(pointer, region_bytes)? };
        let device_id = runtime.get_device().ok();
        Ok(Self::build(
            runtime,
            pointer,
            region_bytes,
            device_id,
            PinnedStorage::RegisteredRegion(aligned_region),
            is_mapped,
        ))
    }

    fn build(
        runtime: Arc<dyn GpuRuntime>,
        pointer: *mut u8,
        size_bytes: usize,
        device_id: Option<i32>,
        storage: PinnedStorage,
        is_mapped: bool,
    ) -> Self {
        let uva_device_base = if is_mapped {
            let probe_device = device_id.unwrap_or(0);
            // SAFETY: `pointer` is a live non-null mapped allocation owned by `self` on `runtime`.
            match unsafe { runtime.get_mapped_device_pointer(pointer, probe_device) } {
                Ok(device_pointer) if device_pointer != 0 && device_pointer == pointer as usize => {
                    Some(device_pointer as u64)
                }
                _ => None,
            }
        } else {
            None
        };
        Self {
            pointer,
            size_bytes,
            uva_device_base,
            backing: Some(PinnedBacking {
                runtime,
                device_id,
                storage,
            }),
        }
    }

    /// Return the verified portable UVA GPU device base address if this region is mapped
    /// for zero-copy GPU kernel reads/writes (`None` for DMA-only or non-UVA regions).
    #[must_use]
    pub fn mapped_device_pointer(&self) -> Option<u64> {
        self.uva_device_base
    }

    #[must_use]
    pub fn get_pointer(&self) -> *const u8 {
        self.pointer
    }

    #[must_use]
    pub fn get_mut_pointer(&mut self) -> *mut u8 {
        self.pointer
    }

    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    /// Unregister/free GPU-pinned backing and release underlying memory (idempotent).
    ///
    /// If GPU unregistration or mapped-host deallocation fails, clears the handle without
    /// unmapping or double-freeing memory the GPU driver may still hold, and returns the error.
    pub fn close(&mut self) -> Result<()> {
        if self.pointer.is_null() {
            return Ok(());
        }
        let pointer = self.pointer;
        let size_bytes = self.size_bytes;
        self.pointer = std::ptr::null_mut();
        self.size_bytes = 0;
        self.uva_device_base = None;
        let Some(backing) = self.backing.take() else {
            return Ok(());
        };
        let _device = DeviceGuard::enter_optional(backing.runtime.as_ref(), backing.device_id).ok();
        match backing.storage {
            PinnedStorage::RegisteredRegion(aligned_region) => {
                let aligned_region = ManuallyDrop::new(aligned_region);
                // SAFETY: `pointer` was registered on `backing.runtime`; caller ensures no
                // in-flight DMA/GPU access. `ManuallyDrop` guarantees `aligned_region` is leaked
                // on error or unwind rather than unmapping memory the GPU driver may still hold.
                unsafe { backing.runtime.unregister_host(pointer)? };
                drop(ManuallyDrop::into_inner(aligned_region));
                Ok(())
            }
            PinnedStorage::AllocatedMapped => {
                // SAFETY: `pointer` was returned by `allocate_mapped_host(size_bytes)` on
                // `backing.runtime`; caller ensures no in-flight DMA/GPU access.
                unsafe { backing.runtime.free_mapped_host(pointer, size_bytes) }
            }
        }
    }
}

impl Drop for PinnedHostRegion {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
