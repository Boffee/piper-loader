use std::sync::Arc;

use crate::error::{LoaderError, Result};
use crate::gpu_ffi::GpuRuntime;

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

/// Page-aligned OS memory region (`mmap` on Unix, `VirtualAlloc` on Windows)
/// with optional portable CUDA/HIP host registration.
pub struct AlignedRegion {
    ptr: *mut u8,
    len: usize,
    pinned_runtime: Option<Arc<dyn GpuRuntime>>,
}

// Safety: `AlignedRegion` owns a unique virtual memory allocation.
unsafe impl Send for AlignedRegion {}
unsafe impl Sync for AlignedRegion {}

impl AlignedRegion {
    /// Allocate `len` bytes (rounded up to OS page size) of page-aligned host RAM.
    pub fn allocate(len: usize) -> Result<Self> {
        if len == 0 {
            return Err(LoaderError::InvalidArgument(
                "AlignedRegion size must be > 0".into(),
            ));
        }
        let page = os_page_size().max(4096);
        let alloc_len = align_up(len, page);
        let ptr = os_alloc_aligned(alloc_len)?;
        Ok(Self {
            ptr,
            len: alloc_len,
            pinned_runtime: None,
        })
    }

    /// Allocate and immediately register with `host_register_portable` so all
    /// 2–4 local GPUs can DMA directly from this slab.
    pub fn allocate_pinned(len: usize, runtime: Arc<dyn GpuRuntime>) -> Result<Self> {
        let mut region = Self::allocate(len)?;
        unsafe { runtime.host_register_portable(region.ptr, region.len)? };
        region.pinned_runtime = Some(runtime);
        Ok(region)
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

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn is_pinned(&self) -> bool {
        self.pinned_runtime.is_some()
    }
}

impl Drop for AlignedRegion {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        if let Some(rt) = self.pinned_runtime.take() {
            // If GPU unregistration fails, retain the OS mapping safely instead of
            // unmapping memory the GPU driver may still consider pinned.
            if unsafe { rt.host_unregister(self.ptr) }.is_err() {
                self.ptr = std::ptr::null_mut();
                return;
            }
        }
        os_free_aligned(self.ptr, self.len);
        self.ptr = std::ptr::null_mut();
    }
}

#[cfg(unix)]
fn os_alloc_aligned(len: usize) -> Result<*mut u8> {
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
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
fn os_alloc_aligned(len: usize) -> Result<*mut u8> {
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
}
