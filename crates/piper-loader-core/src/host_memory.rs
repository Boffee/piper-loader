use std::sync::Arc;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::{DeviceGuard, GpuRuntime};

/// OS page size (at least 4096 bytes).
#[must_use]
pub fn os_page_size() -> usize {
    #[cfg(unix)]
    {
        let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if sz > 0 { sz as usize } else { 4096 }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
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

/// Discover default `(tier2a_pinned_bytes, tier2b_private_bytes)` budgets for this host.
///
/// - Linux: 70% pinned / 10% private of available memory (bounded by cgroup limit).
/// - Windows: 45% pinned / 30% private of physical RAM (leaving WDDM commit headroom).
#[must_use]
pub fn default_host_budgets() -> (usize, usize) {
    let page = os_page_size().max(4096);
    let total = available_host_ram_bytes().unwrap_or(0);
    #[cfg(windows)]
    let (pin_pct, priv_pct) = (45usize, 30usize);
    #[cfg(not(windows))]
    let (pin_pct, priv_pct) = (70usize, 10usize);

    let pinned = align_down(((total as u128) * (pin_pct as u128) / 100) as usize, page);
    let private = align_down(((total as u128) * (priv_pct as u128) / 100) as usize, page);
    (pinned, private)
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
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return None;
    }
    usize::try_from(status.ullTotalPhys).ok()
}

#[cfg(all(unix, not(target_os = "linux")))]
fn available_host_ram_bytes() -> Option<usize> {
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages > 0 && page_sz > 0 {
        usize::try_from((pages as u128) * (page_sz as u128)).ok()
    } else {
        None
    }
}

/// Minimum size for 2 MiB alignment + Linux `MADV_HUGEPAGE` hint.
#[cfg(target_os = "linux")]
const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinMode {
    Portable,
    Mapped,
}

struct PinnedRegion {
    runtime: Arc<dyn GpuRuntime>,
    mode: PinMode,
    device_id: Option<i32>,
}

/// Page-aligned OS memory region (`mmap` on Unix, `VirtualAlloc` on Windows)
/// with optional portable or device-mapped CUDA/HIP host registration.
///
/// On Linux, allocations of at least 2 MiB are aligned to 2 MiB and hinted with
/// `MADV_HUGEPAGE` so kernel page faulting and `HostRegister` operate on 2 MiB
/// transparent huge pages when available.
pub struct AlignedRegion {
    ptr: *mut u8,
    len: usize,
    pinned: Option<PinnedRegion>,
    on_free: Option<Box<dyn FnOnce() + Send + Sync>>,
}

// Safety: `AlignedRegion` owns a unique virtual memory allocation.
unsafe impl Send for AlignedRegion {}
unsafe impl Sync for AlignedRegion {}

impl AlignedRegion {
    fn aligned_len_for_page(len: usize, page: usize) -> Result<usize> {
        let max_len = (isize::MAX as usize) - (page - 1);
        if len == 0 || len > max_len {
            return Err(LoaderError::InvalidArgument(format!(
                "AlignedRegion size {len} must be in 1..={max_len}"
            )));
        }
        Ok(align_up(len, page))
    }

    /// Validate `len` and return the page-aligned byte length [`AlignedRegion::allocate`]
    /// will reserve from the OS.
    pub(crate) fn aligned_len(len: usize) -> Result<usize> {
        Self::aligned_len_for_page(len, os_page_size().max(4096))
    }

    /// Allocate `len` bytes (rounded up to OS page size) of page-aligned host RAM.
    pub fn allocate(len: usize) -> Result<Self> {
        let page = os_page_size().max(4096);
        let alloc_len = Self::aligned_len_for_page(len, page)?;
        let ptr = os_alloc_aligned(alloc_len, page)?;
        Ok(Self {
            ptr,
            len: alloc_len,
            pinned: None,
            on_free: None,
        })
    }

    /// Allocate and immediately register with `host_register(..., false)` so all
    /// 2–4 local GPUs can DMA directly from this slab.
    pub fn allocate_pinned(len: usize, runtime: Arc<dyn GpuRuntime>) -> Result<Self> {
        let mut region = Self::allocate(len)?;
        region.register_portable(runtime)?;
        Ok(region)
    }

    fn register(&mut self, runtime: Arc<dyn GpuRuntime>, mode: PinMode) -> Result<()> {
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
        unsafe { runtime.host_register(self.ptr, self.len, mode == PinMode::Mapped)? };
        let device_id = runtime.get_device().ok();
        self.pinned = Some(PinnedRegion {
            runtime,
            mode,
            device_id,
        });
        Ok(())
    }

    /// Register this region with `PORTABLE` DMA pinning across all GPUs.
    pub fn register_portable(&mut self, runtime: Arc<dyn GpuRuntime>) -> Result<()> {
        self.register(runtime, PinMode::Portable)
    }

    /// Register this region with `PORTABLE | MAPPED` visibility so GPU kernels and
    /// async DMAs on any local GPU can access it directly.
    pub fn register_mapped(&mut self, runtime: Arc<dyn GpuRuntime>) -> Result<()> {
        self.register(runtime, PinMode::Mapped)
    }

    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[must_use]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// Mutable byte view over the full allocated region (`len()` bytes).
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.ptr.is_null() || self.len == 0 {
            return &mut [];
        }
        // SAFETY: `self.ptr` is uniquely owned by `&mut self` and valid for `self.len <= isize::MAX` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn is_pinned(&self) -> bool {
        self.pinned.is_some()
    }

    #[must_use]
    pub fn is_mapped(&self) -> bool {
        matches!(
            self.pinned,
            Some(PinnedRegion {
                mode: PinMode::Mapped,
                ..
            })
        )
    }

    #[must_use]
    pub(crate) fn pinned_runtime(&self) -> Option<&Arc<dyn GpuRuntime>> {
        self.pinned.as_ref().map(|p| &p.runtime)
    }

    /// Attach a one-shot callback invoked after [`AlignedRegion::close`] or [`Drop`]
    /// unregisters and unmaps the OS region. Skipped (dropped without running) if
    /// `host_unregister` fails and the OS mapping must be retained.
    pub(crate) fn set_on_free(&mut self, on_free: Box<dyn FnOnce() + Send + Sync>) {
        debug_assert!(!self.ptr.is_null());
        debug_assert!(self.on_free.is_none());
        self.on_free = Some(on_free);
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
                // Mapping stays pinned in the OS/driver; drop `on_free` without invoking it
                // so pinned-budget accounting stays honest.
                self.on_free = None;
                return Err(err);
            }
        }
        os_free_aligned(self.ptr, self.len);
        self.ptr = std::ptr::null_mut();
        self.len = 0;
        if let Some(on_free) = self.on_free.take() {
            on_free();
        }
        Ok(())
    }
}

impl Drop for AlignedRegion {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(unix)]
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

#[cfg(target_os = "linux")]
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
            // leaves an exact `[aligned, aligned + len)` VMA.
            let aligned = unsafe { raw.add(head) };
            if head > 0 {
                let _ = unsafe { libc::munmap(raw.cast(), head) };
            }
            if tail > 0 {
                let _ = unsafe { libc::munmap(aligned.add(len).cast(), tail) };
            }
            // Best-effort THP hint: kernel falls back to base pages automatically if unavailable.
            let _ = unsafe { libc::madvise(aligned.cast(), len, libc::MADV_HUGEPAGE) };
            return Ok(aligned);
        }
    }
    let ptr = mmap_anon(len);
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(ptr.cast::<u8>())
}

#[cfg(all(unix, not(target_os = "linux")))]
fn os_alloc_aligned(len: usize, _page: usize) -> Result<*mut u8> {
    let ptr = mmap_anon(len);
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(ptr.cast::<u8>())
}

#[cfg(unix)]
fn os_free_aligned(ptr: *mut u8, len: usize) {
    let _ = unsafe { libc::munmap(ptr.cast(), len) };
}

#[cfg(windows)]
fn os_alloc_aligned(len: usize, _page: usize) -> Result<*mut u8> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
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

#[cfg(windows)]
fn os_free_aligned(ptr: *mut u8, _len: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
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
            unsafe {
                std::ptr::write_bytes(reg.as_mut_ptr(), 0xAB, reg.len());
                assert_eq!(*reg.as_ptr(), 0xAB);
            }
        }
        assert_eq!(gpu.stats().registered_regions, 0);
    }

    #[test]
    fn default_budgets_are_page_aligned() {
        let page = os_page_size();
        let (pin, priv_b) = default_host_budgets();
        assert_eq!(pin % page, 0);
        assert_eq!(priv_b % page, 0);
    }

    #[test]
    fn aligned_region_deferred_mapped_registration_alignment_and_errors() {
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
        assert!(!reg.is_mapped());
        #[cfg(target_os = "linux")]
        assert_eq!(reg.as_ptr() as usize % HUGE_PAGE_BYTES, 0);

        // Populate before deferred mapped registration; untouched tail stays OS-zeroed.
        reg.as_mut_slice()[..4096].fill(0x3D);
        assert_eq!(reg.as_mut_slice()[big_len - 1], 0);

        // Failed registration leaves region cleanly unpinned and recoverable.
        gpu.set_fail_host_register(true);
        assert!(matches!(
            reg.register_mapped(gpu.clone()),
            Err(LoaderError::Gpu(_))
        ));
        assert!(!reg.is_pinned());
        assert_eq!(gpu.stats().registered_regions, 0);
        assert_eq!(gpu.stats().live_mapped_allocs, 0);
        gpu.set_fail_host_register(false);

        reg.register_mapped(gpu.clone()).expect("register_mapped");
        assert!(reg.is_pinned());
        assert!(reg.is_mapped());
        assert_eq!(gpu.stats().registered_regions, 1);
        assert_eq!(gpu.stats().live_mapped_allocs, 1);
        // Double registration rejected.
        assert!(matches!(
            reg.register_portable(gpu.clone()),
            Err(LoaderError::State(_))
        ));
        assert!(matches!(
            reg.register_mapped(gpu.clone()),
            Err(LoaderError::State(_))
        ));
        assert_eq!(reg.as_mut_slice()[0], 0x3D);

        reg.close().expect("close");
        reg.close().expect("idempotent close");
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);
        assert_eq!(gpu.stats().registered_regions, 0);
        assert_eq!(gpu.stats().live_mapped_allocs, 0);

        // Unregister failure returns Err and retains mapping safely (no double-unregister on Drop).
        let mut reg_fail = AlignedRegion::allocate(4096).expect("alloc fail");
        reg_fail
            .register_mapped(gpu.clone())
            .expect("register_mapped");
        gpu.set_fail_host_unregister(true);
        assert!(matches!(reg_fail.close(), Err(LoaderError::Gpu(_))));
        assert!(reg_fail.as_ptr().is_null());
        assert!(reg_fail.is_empty());
        gpu.set_fail_host_unregister(false);
        drop(reg_fail);
        // Mapping stayed registered because unregister failed; verify no crash or panic.
        assert_eq!(gpu.stats().live_mapped_allocs, 1);
    }

    #[test]
    fn aligned_region_unregisters_on_registration_device_and_restores_caller_device() {
        let gpu = Arc::new(FakeGpuRuntime::new());
        let mut reg = AlignedRegion::allocate(4096).expect("alloc");
        gpu.set_device(1).expect("set dev 1");
        reg.register_mapped(gpu.clone()).expect("register on dev 1");

        gpu.set_device(0).expect("set dev 0");
        reg.close().expect("close");
        assert_eq!(gpu.last_unregister_device(), 1);
        assert_eq!(gpu.get_device().expect("get dev"), 0);
    }

    #[test]
    fn aligned_region_on_free_runs_once_and_skips_on_unregister_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let gpu = Arc::new(FakeGpuRuntime::new());
        let calls = Arc::new(AtomicUsize::new(0));

        // Fires once on explicit close(), not again on idempotent close() or Drop.
        let mut reg = AlignedRegion::allocate(4096).expect("alloc");
        reg.register_mapped(gpu.clone()).expect("register");
        let c1 = Arc::clone(&calls);
        let g1 = Arc::clone(&gpu);
        reg.set_on_free(Box::new(move || {
            // Must run only after host_unregister has completed.
            assert_eq!(g1.stats().registered_regions, 0);
            c1.fetch_add(1, Ordering::SeqCst);
        }));
        reg.close().expect("close");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        reg.close().expect("idempotent close");
        drop(reg);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Fires on Drop even when never GPU-registered.
        {
            let mut reg2 = AlignedRegion::allocate(4096).expect("alloc2");
            let c2 = Arc::clone(&calls);
            reg2.set_on_free(Box::new(move || {
                c2.fetch_add(1, Ordering::SeqCst);
            }));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Skipped when host_unregister fails and OS mapping is retained.
        let mut reg3 = AlignedRegion::allocate(4096).expect("alloc3");
        reg3.register_mapped(gpu.clone()).expect("register3");
        let c3 = Arc::clone(&calls);
        reg3.set_on_free(Box::new(move || {
            c3.fetch_add(1, Ordering::SeqCst);
        }));
        gpu.set_fail_host_unregister(true);
        assert!(matches!(reg3.close(), Err(LoaderError::Gpu(_))));
        gpu.set_fail_host_unregister(false);
        drop(reg3);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
