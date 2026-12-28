//! RAII GPU-pinned host memory region owned privately by `gpu_ffi`.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use super::{DeviceGuard, DynamicGpuRuntime, FakeGpuRuntime, GpuRuntime};
use crate::error::Result;
use crate::host_memory::{AlignedRegion, resolve_aligned_size};

#[derive(Clone)]
pub(super) enum PinnedHostRuntime {
    Dynamic(Arc<DynamicGpuRuntime>),
    Fake(Arc<FakeGpuRuntime>),
}

impl PinnedHostRuntime {
    fn get_runtime(&self) -> &dyn GpuRuntime {
        match self {
            Self::Dynamic(runtime) => runtime.as_ref(),
            Self::Fake(runtime) => runtime.as_ref(),
        }
    }

    /// Pin a live page-aligned host allocation via backend host registration.
    ///
    /// # Safety
    /// `[pointer, pointer + size_bytes)` must be a live page-aligned host allocation that outlives
    /// the registration until `unregister_host`.
    unsafe fn register_mapped_host(&self, pointer: *mut u8, size_bytes: usize) -> Result<bool> {
        match self {
            // SAFETY: Caller upholds the host-registration precondition.
            Self::Dynamic(runtime) => unsafe {
                runtime.register_mapped_host_raw(pointer, size_bytes)
            },
            // SAFETY: Caller upholds the host-registration precondition.
            Self::Fake(runtime) => unsafe { runtime.register_mapped_host_raw(pointer, size_bytes) },
        }
    }

    /// Unregister a host allocation previously registered by this runtime.
    ///
    /// # Safety
    /// `pointer` must have been registered on this runtime and have no in-flight DMA or GPU access.
    unsafe fn unregister_host(&self, pointer: *mut u8) -> Result<()> {
        match self {
            // SAFETY: Caller upholds the host-unregistration precondition.
            Self::Dynamic(runtime) => unsafe { runtime.unregister_host_raw(pointer) },
            // SAFETY: Caller upholds the host-unregistration precondition.
            Self::Fake(runtime) => unsafe { runtime.unregister_host_raw(pointer) },
        }
    }
}

enum PinnedStorage {
    /// Page-aligned [`AlignedRegion`] registered via backend host registration; `close()` calls
    /// `unregister_host` before releasing the mapping (leaking on unregistration failure).
    RegisteredRegion(AlignedRegion),
    /// Driver-allocated coherent mapped host memory (`allocate_mapped_host`); `close()` releases
    /// directly via `free_mapped_host`.
    AllocatedMapped,
}

struct PinnedBacking {
    runtime: PinnedHostRuntime,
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
        runtime: PinnedHostRuntime,
        size_bytes: usize,
        use_allocated_mapped: bool,
    ) -> Result<Self> {
        let (allocated_bytes, page) = resolve_aligned_size(size_bytes)?;
        if use_allocated_mapped
            && let Some(region) = Self::try_from_allocated_mapped(&runtime, allocated_bytes, page)
        {
            return Ok(region);
        }
        let mut aligned_region = AlignedRegion::allocate(allocated_bytes)?;
        // SAFETY: `aligned_region` owns a live page-aligned allocation of
        // `aligned_region.size_bytes()` bytes; `PinnedHostRegion` unregisters it before dropping.
        let is_mapped = unsafe {
            runtime.register_mapped_host(
                aligned_region.as_mut_pointer(),
                aligned_region.size_bytes(),
            )?
        };
        Ok(Self::from_registered_region(
            runtime,
            aligned_region,
            is_mapped,
        ))
    }

    /// Wrap an [`AlignedRegion`] that has just been registered on `runtime`.
    fn from_registered_region(
        runtime: PinnedHostRuntime,
        mut region: AlignedRegion,
        is_mapped: bool,
    ) -> Self {
        let pointer = region.as_mut_pointer();
        let size_bytes = region.size_bytes();
        let mut pinned = Self {
            pointer,
            size_bytes,
            uva_device_base: None,
            backing: Some(PinnedBacking {
                runtime,
                device_id: None,
                storage: PinnedStorage::RegisteredRegion(region),
            }),
        };
        pinned.resolve_metadata(is_mapped);
        pinned
    }

    /// Attempt direct coherent mapped host allocation (`allocate_mapped_host`), enforcing
    /// non-null, page alignment, and zero-initialization before probing UVA identity.
    fn try_from_allocated_mapped(
        runtime: &PinnedHostRuntime,
        allocated_bytes: usize,
        page: usize,
    ) -> Option<Self> {
        // SAFETY: `allocated_bytes` is validated in `1..=isize::MAX` and page-aligned.
        let raw = unsafe { runtime.get_runtime().allocate_mapped_host(allocated_bytes) }.ok()?;
        if raw.is_null() {
            return None;
        }
        if !(raw as usize).is_multiple_of(page) {
            // SAFETY: `raw` was just returned by `allocate_mapped_host(allocated_bytes)` and has
            // never been exposed; release immediately before falling back.
            let _ = unsafe { runtime.get_runtime().free_mapped_host(raw, allocated_bytes) };
            return None;
        }
        let mut pinned = Self {
            pointer: raw,
            size_bytes: allocated_bytes,
            uva_device_base: None,
            backing: Some(PinnedBacking {
                runtime: runtime.clone(),
                device_id: None,
                storage: PinnedStorage::AllocatedMapped,
            }),
        };
        // SAFETY: `pinned.pointer` is exclusively owned, page-aligned, and valid for
        // `allocated_bytes` bytes; zero-initializing up front ensures Rust slice views never
        // observe uninit bytes.
        unsafe { std::ptr::write_bytes(pinned.pointer, 0, allocated_bytes) };
        pinned.resolve_metadata(true);
        Some(pinned)
    }

    fn resolve_metadata(&mut self, is_mapped: bool) {
        let Some(backing) = self.backing.as_mut() else {
            return;
        };
        let runtime = backing.runtime.get_runtime();
        backing.device_id = runtime.get_device().ok();
        if is_mapped {
            let probe_device = backing.device_id.unwrap_or(0);
            // SAFETY: `self.pointer` is a live non-null mapped allocation owned by `self` on `runtime`.
            self.uva_device_base =
                match unsafe { runtime.get_mapped_device_pointer(self.pointer, probe_device) } {
                    Ok(device_pointer)
                        if device_pointer != 0 && device_pointer == self.pointer as usize =>
                    {
                        Some(device_pointer as u64)
                    }
                    _ => None,
                };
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
        let _device =
            DeviceGuard::enter_optional(backing.runtime.get_runtime(), backing.device_id).ok();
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
                unsafe {
                    backing
                        .runtime
                        .get_runtime()
                        .free_mapped_host(pointer, size_bytes)
                }
            }
        }
    }
}

impl Drop for PinnedHostRegion {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
