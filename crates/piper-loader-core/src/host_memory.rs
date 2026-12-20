use std::sync::Arc;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime};

/// OS page size (at least 4096 bytes).
#[must_use]
pub fn os_page_size() -> usize {
    #[cfg(miri)]
    {
        4096
    }
    #[cfg(all(unix, not(miri)))]
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query taking no pointers.
        let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if sz > 0 { sz as usize } else { 4096 }
    }
    #[cfg(all(windows, not(miri)))]
    {
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        // SAFETY: `SYSTEM_INFO` is a plain Win32 POD struct filled by `GetSystemInfo`.
        let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
        // SAFETY: `&mut info` is valid writable storage for `SYSTEM_INFO`.
        unsafe { GetSystemInfo(&mut info) };
        if info.dwPageSize > 0 {
            info.dwPageSize as usize
        } else {
            4096
        }
    }
}

/// Round `size` up to a multiple of `align` (must be power of two).
#[must_use]
pub const fn align_up(size: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (size + (align - 1)) & !(align - 1)
}

/// Round `size` down to a multiple of `align` (must be power of two).
#[must_use]
pub const fn align_down(size: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    size & !(align - 1)
}

/// Minimum host slab/span alignment granularity (4 KiB).
pub(crate) const SPAN_ALIGNMENT: usize = 4096;

/// Round `nbytes.max(1)` up to `SPAN_ALIGNMENT`, returning `None` if it would
/// overflow or exceed `isize::MAX`.
#[must_use]
pub(crate) fn checked_align_span(nbytes: usize) -> Option<usize> {
    let max_span = (isize::MAX as usize) - (SPAN_ALIGNMENT - 1);
    let clamped = nbytes.max(1);
    (clamped <= max_span).then(|| align_up(clamped, SPAN_ALIGNMENT))
}

/// Discover default `(max_pinned_bytes, max_pageable_bytes)` budgets for this host.
///
/// - Linux: 80% pinned / 0% pageable of available memory (bounded by cgroup limit).
/// - Windows: 45% pinned / 30% pageable of physical RAM (leaving WDDM commit headroom).
#[must_use]
pub fn default_ram_budgets() -> (usize, usize) {
    let page = os_page_size().max(4096);
    let total = available_host_ram_bytes().unwrap_or(0);
    #[cfg(windows)]
    let (pin_pct, page_pct) = (45usize, 30usize);
    #[cfg(not(windows))]
    let (pin_pct, page_pct) = (80usize, 0usize);

    let pinned = align_down(((total as u128) * (pin_pct as u128) / 100) as usize, page);
    let pageable = align_down(((total as u128) * (page_pct as u128) / 100) as usize, page);
    (pinned, pageable)
}

#[cfg(target_os = "linux")]
fn available_host_ram_bytes() -> Option<usize> {
    let mut mem_total = None;
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                mem_total = Some(kb.saturating_mul(1024));
                break;
            }
        }
    }
    let mut best = mem_total?;
    if let Some(cg) = linux_cgroup_memory_limit() {
        best = best.min(cg);
    }
    usize::try_from(best).ok()
}

#[cfg(target_os = "linux")]
fn linux_cgroup_memory_limit() -> Option<u64> {
    let mut tightest: Option<u64> = None;
    // Check cgroup v2 paths from /proc/self/cgroup.
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            let mut parts = line.splitn(3, ':');
            let _hier = parts.next();
            let controllers = parts.next().unwrap_or("");
            let rel_path = parts.next().unwrap_or("");
            if controllers.is_empty() {
                // cgroup v2 unified hierarchy: walk from leaf up to /sys/fs/cgroup.
                let mut cur = std::path::PathBuf::from("/sys/fs/cgroup");
                let trimmed = rel_path.trim_start_matches('/');
                if !trimmed.is_empty() {
                    cur.push(trimmed);
                }
                loop {
                    let limit_file = cur.join("memory.max");
                    if let Ok(raw) = std::fs::read_to_string(&limit_file)
                        && let Ok(val) = raw.trim().parse::<u64>()
                    {
                        tightest = Some(tightest.map_or(val, |t| t.min(val)));
                    }
                    if cur == std::path::Path::new("/sys/fs/cgroup") || !cur.pop() {
                        break;
                    }
                }
            }
        }
    }
    // Also check cgroup v1 limit if mounted.
    if let Ok(raw) = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        && let Ok(val) = raw.trim().parse::<u64>()
        && val < (1u64 << 60)
    {
        tightest = Some(tightest.map_or(val, |t| t.min(val)));
    }
    tightest
}

#[cfg(windows)]
fn available_host_ram_bytes() -> Option<usize> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: `MEMORYSTATUSEX` is a plain Win32 POD struct filled by `GlobalMemoryStatusEx`.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `&mut status` is valid writable storage with `dwLength` initialized.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return None;
    }
    usize::try_from(status.ullTotalPhys).ok()
}

#[cfg(all(unix, not(target_os = "linux")))]
fn available_host_ram_bytes() -> Option<usize> {
    // SAFETY: `sysconf` queries read-only OS constants and takes no pointers.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    // SAFETY: `sysconf` queries read-only OS constants and takes no pointers.
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages > 0 && page_sz > 0 {
        usize::try_from((pages as u128) * (page_sz as u128)).ok()
    } else {
        None
    }
}

/// Minimum size for 2 MiB alignment + Linux `MADV_HUGEPAGE` hint.
#[cfg(all(target_os = "linux", not(miri)))]
const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

struct PinnedRegion {
    runtime: Arc<dyn GpuRuntime>,
    device_id: Option<i32>,
    /// Verified UVA device base address (`dev_ptr == host_ptr`) for zero-copy GPU kernel
    /// access without runtime FFI calls; `None` if mapped registration is unavailable.
    uva_dev_base: Option<u64>,
}

/// Page-aligned OS memory region (`mmap` on Unix, `VirtualAlloc` on Windows)
/// with optional portable CUDA/HIP host registration.
///
/// On Linux, allocations of at least 2 MiB are aligned to 2 MiB and hinted with
/// `MADV_HUGEPAGE` so kernel page faulting and `HostRegister` operate on 2 MiB
/// transparent huge pages when available.
pub struct AlignedRegion {
    ptr: *mut u8,
    len: usize,
    pinned: Option<PinnedRegion>,
}

// SAFETY: `AlignedRegion` owns a unique virtual memory allocation.
unsafe impl Send for AlignedRegion {}
// SAFETY: Shared references only expose immutable base pointer/metadata; mutation requires `&mut self`.
unsafe impl Sync for AlignedRegion {}

impl AlignedRegion {
    /// Allocate `len` bytes (rounded up to OS page size) of page-aligned host RAM.
    pub fn allocate(len: usize) -> Result<Self> {
        let page = os_page_size().max(4096);
        let max_len = (isize::MAX as usize) - (page - 1);
        if len == 0 || len > max_len {
            return Err(LoaderError::InvalidArgument(format!(
                "AlignedRegion size {len} must be in 1..={max_len}"
            )));
        }
        let alloc_len = align_up(len, page);
        let ptr = os_alloc_aligned(alloc_len, page)?;
        Ok(Self {
            ptr,
            len: alloc_len,
            pinned: None,
        })
    }

    /// Allocate and immediately register with `host_register` so all 2–4 local
    /// GPUs can DMA directly from this slab.
    pub fn allocate_pinned(len: usize, runtime: Arc<dyn GpuRuntime>) -> Result<Self> {
        let mut region = Self::allocate(len)?;
        region.register_portable(runtime)?;
        Ok(region)
    }

    /// Register this region with `PORTABLE | MAPPED` GPU pinning (falling back to
    /// `PORTABLE` DMA-only registration when mapped access is unavailable).
    pub fn register_portable(&mut self, runtime: Arc<dyn GpuRuntime>) -> Result<()> {
        if self.ptr.is_null() {
            return Err(LoaderError::State("AlignedRegion is closed".into()));
        }
        if self.pinned.is_some() {
            return Err(LoaderError::State(
                "AlignedRegion is already GPU-registered".into(),
            ));
        }
        // SAFETY: `self.ptr` is a live page-aligned allocation of `self.len` bytes owned by
        // `self`, and `close()`/`Drop` unregisters it before unmapping.
        let is_mapped = unsafe { runtime.host_register_mapped(self.ptr, self.len)? };
        let device_id = runtime.get_device().ok();
        let uva_dev_base = if is_mapped {
            let probe_dev = device_id.unwrap_or(0);
            // SAFETY: `self.ptr` was just registered via `host_register_mapped` returning `true`.
            match unsafe { runtime.host_get_device_pointer(self.ptr, probe_dev) } {
                Ok(dev_ptr) if dev_ptr == self.ptr as usize => Some(dev_ptr as u64),
                _ => None,
            }
        } else {
            None
        };
        self.pinned = Some(PinnedRegion {
            runtime,
            device_id,
            uva_dev_base,
        });
        Ok(())
    }

    /// Return the verified portable UVA GPU device base address if this region is mapped
    /// for zero-copy GPU kernel reads/writes (`None` for pageable or DMA-only regions).
    #[must_use]
    pub fn mapped_device_ptr(&self) -> Option<u64> {
        self.pinned.as_ref().and_then(|p| p.uva_dev_base)
    }

    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[must_use]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    #[must_use]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    #[must_use]
    fn is_pinned(&self) -> bool {
        self.pinned.is_some()
    }

    /// Unregister (if GPU-pinned) and release the underlying OS mapping (idempotent).
    ///
    /// If GPU unregistration fails, retains the OS mapping safely instead of unmapping
    /// memory the GPU driver may still consider pinned, and returns the GPU error.
    pub fn close(&mut self) -> Result<()> {
        if self.ptr.is_null() {
            return Ok(());
        }
        if let Some(pin) = self.pinned.take() {
            let _dev = DeviceGuard::enter_optional(pin.runtime.as_ref(), pin.device_id).ok();
            // SAFETY: `self.ptr` was registered on `pin.runtime`; caller ensures no in-flight
            // DMA/GPU access.
            if let Err(err) = unsafe { pin.runtime.host_unregister(self.ptr) } {
                self.ptr = std::ptr::null_mut();
                self.len = 0;
                return Err(err);
            }
        }
        os_free_aligned(self.ptr, self.len);
        self.ptr = std::ptr::null_mut();
        self.len = 0;
        Ok(())
    }
}

impl Drop for AlignedRegion {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(miri)]
fn os_alloc_aligned(len: usize, page: usize) -> Result<*mut u8> {
    debug_assert!(len > 0);
    let layout = std::alloc::Layout::from_size_align(len, page)
        .map_err(|e| LoaderError::InvalidArgument(format!("invalid aligned layout: {e}")))?;
    // SAFETY: `len` is non-zero and rounded up to power-of-two `page` by `AlignedRegion::allocate`.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(LoaderError::Capacity(format!(
            "failed to allocate {len} bytes of aligned host memory"
        )));
    }
    Ok(ptr)
}

#[cfg(miri)]
fn os_free_aligned(ptr: *mut u8, len: usize) {
    let page = os_page_size().max(4096);
    if let Ok(layout) = std::alloc::Layout::from_size_align(len, page) {
        // SAFETY: `ptr` was allocated by `os_alloc_aligned(len, page)` above and freed at most once.
        unsafe { std::alloc::dealloc(ptr, layout) };
    }
}

#[cfg(all(unix, not(miri)))]
fn mmap_anon(len: usize) -> *mut libc::c_void {
    // SAFETY: Anonymous private mapping of `len` page-aligned bytes.
    unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
fn os_alloc_aligned(len: usize, page: usize) -> Result<*mut u8> {
    if len >= HUGE_PAGE_BYTES
        && HUGE_PAGE_BYTES.is_multiple_of(page)
        && let Some(reserve) = len
            .checked_add(HUGE_PAGE_BYTES)
            .filter(|&r| r <= isize::MAX as usize)
    {
        let raw_void = mmap_anon(reserve);
        if raw_void != libc::MAP_FAILED && !raw_void.is_null() {
            let raw = raw_void.cast::<u8>();
            let raw_addr = raw as usize;
            let aligned_addr = align_up(raw_addr, HUGE_PAGE_BYTES);
            let head = aligned_addr - raw_addr;
            let tail = reserve - head - len;
            // SAFETY: `head < HUGE_PAGE_BYTES` and `head + len + tail == reserve`, with `head`,
            // `len`, and `tail` all multiples of `page`. Unmapping the leading/trailing slivers
            // leaves an exact `[aligned, aligned + len)` VMA, and `MADV_HUGEPAGE` is a best-effort
            // hint on that live mapping.
            let aligned = unsafe {
                let aligned = raw.add(head);
                if head > 0 {
                    let _ = libc::munmap(raw.cast(), head);
                }
                if tail > 0 {
                    let _ = libc::munmap(aligned.add(len).cast(), tail);
                }
                let _ = libc::madvise(aligned.cast(), len, libc::MADV_HUGEPAGE);
                aligned
            };
            return Ok(aligned);
        }
    }
    let ptr = mmap_anon(len);
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(ptr.cast::<u8>())
}

#[cfg(all(unix, not(target_os = "linux"), not(miri)))]
fn os_alloc_aligned(len: usize, _page: usize) -> Result<*mut u8> {
    let ptr = mmap_anon(len);
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(ptr.cast::<u8>())
}

#[cfg(all(unix, not(miri)))]
fn os_free_aligned(ptr: *mut u8, len: usize) {
    // SAFETY: `ptr` and `len` were returned by `os_alloc_aligned` and are unmapped at most once.
    let _ = unsafe { libc::munmap(ptr.cast(), len) };
}

#[cfg(all(windows, not(miri)))]
fn os_alloc_aligned(len: usize, _page: usize) -> Result<*mut u8> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    // SAFETY: Requests a fresh anonymous read/write virtual allocation of `len` bytes from Win32.
    let ptr = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    };
    if ptr.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(ptr.cast::<u8>())
}

#[cfg(all(windows, not(miri)))]
fn os_free_aligned(ptr: *mut u8, _len: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: `ptr` was returned by `VirtualAlloc` above and is released at most once.
    let _ = unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_ffi::FakeGpuRuntime;

    #[test]
    fn aligned_region_allocates_pins_and_unpins_cleanly() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        {
            let mut reg = AlignedRegion::allocate_pinned(8192, gpu.clone()).unwrap();
            assert!(reg.is_pinned());
            assert_eq!(reg.as_ptr() as usize % 4096, 0);
            assert_eq!(gpu.stats().registered_regions, 1);
            // SAFETY: `reg` owns a live `reg.len()`-byte page-aligned allocation uniquely borrowed here.
            unsafe {
                std::ptr::write_bytes(reg.as_mut_ptr(), 0xAB, reg.len());
                assert_eq!(*reg.as_ptr(), 0xAB);
            }
        }
        assert_eq!(gpu.stats().registered_regions, 0);
    }

    #[cfg_attr(miri, ignore = "reads /proc and cgroup memory limits")]
    #[test]
    fn default_budgets_are_page_aligned() {
        let page = os_page_size();
        let (pinned, pageable) = default_ram_budgets();
        assert_eq!(pinned % page, 0);
        assert_eq!(pageable % page, 0);
    }

    #[test]
    fn aligned_region_thp_alignment_registration_and_errors() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        assert!(matches!(
            AlignedRegion::allocate(0),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert!(matches!(
            AlignedRegion::allocate(usize::MAX),
            Err(LoaderError::InvalidArgument(_))
        ));

        // 2 MiB + 4 KiB allocation exercises the Linux 2 MiB THP alignment path.
        let big_len = (2 * 1024 * 1024) + 4096;
        let mut reg = AlignedRegion::allocate(big_len).expect("allocate >= 2 MiB");
        assert!(reg.len() >= big_len);
        assert!(!reg.is_pinned());
        #[cfg(all(target_os = "linux", not(miri)))]
        assert_eq!(reg.as_ptr() as usize % HUGE_PAGE_BYTES, 0);

        // Failed registration leaves region cleanly unpinned and recoverable.
        gpu.set_fail_host_register(true);
        assert!(matches!(
            reg.register_portable(gpu.clone()),
            Err(LoaderError::Gpu(_))
        ));
        assert!(!reg.is_pinned());
        assert_eq!(gpu.stats().registered_regions, 0);
        gpu.set_fail_host_register(false);

        reg.register_portable(gpu.clone())
            .expect("register_portable");
        assert!(reg.is_pinned());
        assert_eq!(gpu.stats().registered_regions, 1);
        assert!(matches!(
            reg.register_portable(gpu.clone()),
            Err(LoaderError::State(_))
        ));

        reg.close().expect("close");
        reg.close().expect("idempotent close");
        assert!(reg.is_empty());
        assert_eq!(gpu.stats().registered_regions, 0);
    }

    #[cfg_attr(
        miri,
        ignore = "intentionally retains mapping on host_unregister failure"
    )]
    #[test]
    fn aligned_region_retains_mapping_on_unregister_failure() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        // Unregister failure returns Err and retains mapping safely (no double-unregister on Drop).
        let mut reg_fail = AlignedRegion::allocate(4096).expect("alloc fail");
        reg_fail
            .register_portable(gpu.clone())
            .expect("register_portable");
        gpu.set_fail_host_unregister(true);
        assert!(matches!(reg_fail.close(), Err(LoaderError::Gpu(_))));
        assert!(reg_fail.as_ptr().is_null());
        assert!(reg_fail.is_empty());
        gpu.set_fail_host_unregister(false);
        drop(reg_fail);
        assert_eq!(gpu.stats().registered_regions, 1);
    }

    #[test]
    fn aligned_region_unregisters_on_registration_device_and_restores_caller_device() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let mut reg = AlignedRegion::allocate(4096).expect("alloc");
        gpu.set_device(1).expect("set dev 1");
        reg.register_portable(gpu.clone())
            .expect("register on dev 1");

        gpu.set_device(0).expect("set dev 0");
        reg.close().expect("close");
        assert_eq!(gpu.last_unregister_device(), 1);
        assert_eq!(gpu.get_device().expect("get dev"), 0);
    }
}
