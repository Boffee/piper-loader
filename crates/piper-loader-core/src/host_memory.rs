use crate::error::{LoaderError, Result};

/// OS page size (at least 4096 bytes).
#[must_use]
pub fn get_os_page_bytes() -> usize {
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

/// Round `size` up to a multiple of power-of-two `align`, returning `None` on overflow.
#[must_use]
pub(crate) const fn checked_align_up(size: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    match size.checked_add(align - 1) {
        Some(rounded) => Some(rounded & !(align - 1)),
        None => None,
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

/// Minimum host chunk/span alignment granularity (4 KiB).
pub(crate) const SPAN_ALIGNMENT: usize = 4096;

/// Return `(page_bytes, max_size_bytes)` where `page_bytes = get_os_page_bytes().max(4096)`
/// and `max_size_bytes` is the largest byte size that aligns up to `page_bytes` within `isize::MAX`.
#[must_use]
pub(crate) fn resolve_os_page_limit() -> (usize, usize) {
    let page = get_os_page_bytes().max(SPAN_ALIGNMENT);
    let max_size_bytes = (isize::MAX as usize) - (page - 1);
    (page, max_size_bytes)
}

/// Validate that raw host address `[pointer .. pointer + size_bytes)` is non-null (when
/// `size_bytes > 0`), non-wrapping, and `<= isize::MAX`.
pub fn validate_host_range(pointer: usize, size_bytes: usize) -> Result<()> {
    if size_bytes > isize::MAX as usize {
        return Err(LoaderError::InvalidArgument(
            "destination_bytes exceeds isize::MAX".into(),
        ));
    }
    if size_bytes > 0 && (pointer == 0 || pointer.checked_add(size_bytes).is_none()) {
        return Err(LoaderError::InvalidArgument(
            "destination pointer must be non-null and non-wrapping".into(),
        ));
    }
    Ok(())
}

/// Round `nbytes.max(1)` up to `SPAN_ALIGNMENT`, returning `None` if it would
/// overflow or exceed `isize::MAX`.
#[must_use]
pub(crate) fn checked_align_span(nbytes: usize) -> Option<usize> {
    checked_align_up(nbytes.max(1), SPAN_ALIGNMENT)
        .filter(|&aligned| aligned <= isize::MAX as usize)
}

/// Discover default `(max_pinned_bytes, max_pageable_bytes)` budgets for this host.
///
/// - Linux: 80% pinned / 0% pageable of total physical/cgroup memory.
/// - Windows: 45% pinned / 30% pageable of physical RAM (leaving WDDM commit headroom).
#[must_use]
pub fn resolve_default_ram_budgets() -> (usize, usize) {
    let (page, _) = resolve_os_page_limit();
    let total = total_host_ram_bytes().unwrap_or(0);
    #[cfg(windows)]
    let (pin_pct, page_pct) = (45usize, 30usize);
    #[cfg(not(windows))]
    let (pin_pct, page_pct) = (80usize, 0usize);

    let pinned = align_down(((total as u128) * (pin_pct as u128) / 100) as usize, page);
    let pageable = align_down(((total as u128) * (page_pct as u128) / 100) as usize, page);
    (pinned, pageable)
}

#[cfg(target_os = "linux")]
pub(crate) fn total_host_ram_bytes() -> Option<usize> {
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
pub(crate) fn total_host_ram_bytes() -> Option<usize> {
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
pub(crate) fn total_host_ram_bytes() -> Option<usize> {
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

pub(crate) fn resolve_aligned_size(size_bytes: usize) -> Result<(usize, usize)> {
    let (page, max_size_bytes) = resolve_os_page_limit();
    if size_bytes == 0 || size_bytes > max_size_bytes {
        return Err(LoaderError::InvalidArgument(format!(
            "AlignedRegion size {size_bytes} must be in 1..={max_size_bytes}"
        )));
    }
    let aligned = checked_align_up(size_bytes, page).expect("size_bytes <= max_size_bytes");
    Ok((aligned, page))
}

/// Page-aligned OS host memory region (`mmap` on Unix, `VirtualAlloc` on Windows).
///
/// On Linux, allocations of at least 2 MiB are aligned to 2 MiB and hinted with
/// `MADV_HUGEPAGE` so kernel page faulting and GPU host registration operate on 2 MiB
/// transparent huge pages when available.
pub struct AlignedRegion {
    pointer: *mut u8,
    size_bytes: usize,
}

// SAFETY: `AlignedRegion` owns a unique virtual memory allocation.
unsafe impl Send for AlignedRegion {}
// SAFETY: Shared references only expose immutable base pointer/metadata; mutation requires `&mut self`.
unsafe impl Sync for AlignedRegion {}

impl AlignedRegion {
    /// Allocate `size_bytes` bytes (rounded up to OS page size) of page-aligned host RAM.
    pub fn allocate(size_bytes: usize) -> Result<Self> {
        let (allocated_bytes, page) = resolve_aligned_size(size_bytes)?;
        let pointer = allocate_os_aligned(allocated_bytes, page)?;
        Ok(Self {
            pointer,
            size_bytes: allocated_bytes,
        })
    }

    #[must_use]
    pub fn as_pointer(&self) -> *const u8 {
        self.pointer
    }

    #[must_use]
    pub fn as_mut_pointer(&mut self) -> *mut u8 {
        self.pointer
    }

    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    /// Release the underlying OS mapping (idempotent).
    pub fn close(&mut self) {
        if self.pointer.is_null() {
            return;
        }
        let pointer = self.pointer;
        let size_bytes = self.size_bytes;
        self.pointer = std::ptr::null_mut();
        self.size_bytes = 0;
        free_os_aligned(pointer, size_bytes);
    }
}

impl Drop for AlignedRegion {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(miri)]
fn allocate_os_aligned(size_bytes: usize, page: usize) -> Result<*mut u8> {
    debug_assert!(size_bytes > 0);
    let layout = std::alloc::Layout::from_size_align(size_bytes, page).map_err(|error| {
        LoaderError::InvalidArgument(format!("invalid aligned layout: {error}"))
    })?;
    // SAFETY: `size_bytes` is non-zero and rounded up to power-of-two `page` by `AlignedRegion::allocate`.
    let pointer = unsafe { std::alloc::alloc_zeroed(layout) };
    if pointer.is_null() {
        return Err(LoaderError::Capacity(format!(
            "failed to allocate {size_bytes} bytes of aligned host memory"
        )));
    }
    Ok(pointer)
}

#[cfg(miri)]
fn free_os_aligned(pointer: *mut u8, size_bytes: usize) {
    let page = get_os_page_bytes().max(4096);
    if let Ok(layout) = std::alloc::Layout::from_size_align(size_bytes, page) {
        // SAFETY: `pointer` was allocated by `allocate_os_aligned(size_bytes, page)` above and freed at most once.
        unsafe { std::alloc::dealloc(pointer, layout) };
    }
}

#[cfg(all(unix, not(miri)))]
fn map_anonymous(size_bytes: usize) -> *mut libc::c_void {
    // SAFETY: Anonymous private mapping of `size_bytes` page-aligned bytes.
    unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size_bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
fn allocate_os_aligned(size_bytes: usize, page: usize) -> Result<*mut u8> {
    if size_bytes >= HUGE_PAGE_BYTES
        && HUGE_PAGE_BYTES.is_multiple_of(page)
        && let Some(reserve) = size_bytes
            .checked_add(HUGE_PAGE_BYTES)
            .filter(|&r| r <= isize::MAX as usize)
    {
        let raw_void = map_anonymous(reserve);
        if raw_void != libc::MAP_FAILED && !raw_void.is_null() {
            let raw = raw_void.cast::<u8>();
            let raw_address = raw as usize;
            let aligned_address = align_up(raw_address, HUGE_PAGE_BYTES);
            let head = aligned_address - raw_address;
            let tail = reserve - head - size_bytes;
            // SAFETY: `head < HUGE_PAGE_BYTES` and `head + size_bytes + tail == reserve`, with `head`,
            // `size_bytes`, and `tail` all multiples of `page`. Unmapping the leading/trailing slivers
            // leaves an exact `[aligned, aligned + size_bytes)` VMA, and `MADV_HUGEPAGE` is a best-effort
            // hint on that live mapping.
            let aligned = unsafe {
                let aligned = raw.add(head);
                if head > 0 {
                    let _ = libc::munmap(raw.cast(), head);
                }
                if tail > 0 {
                    let _ = libc::munmap(aligned.add(size_bytes).cast(), tail);
                }
                let _ = libc::madvise(aligned.cast(), size_bytes, libc::MADV_HUGEPAGE);
                aligned
            };
            return Ok(aligned);
        }
    }
    let pointer = map_anonymous(size_bytes);
    if pointer == libc::MAP_FAILED || pointer.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(pointer.cast::<u8>())
}

#[cfg(all(unix, not(target_os = "linux"), not(miri)))]
fn allocate_os_aligned(size_bytes: usize, _page: usize) -> Result<*mut u8> {
    let pointer = map_anonymous(size_bytes);
    if pointer == libc::MAP_FAILED || pointer.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(pointer.cast::<u8>())
}

#[cfg(all(unix, not(miri)))]
fn free_os_aligned(pointer: *mut u8, size_bytes: usize) {
    // SAFETY: `pointer` and `size_bytes` were returned by `allocate_os_aligned` and are unmapped at most once.
    let _ = unsafe { libc::munmap(pointer.cast(), size_bytes) };
}

#[cfg(all(windows, not(miri)))]
fn allocate_os_aligned(size_bytes: usize, _page: usize) -> Result<*mut u8> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    // SAFETY: Requests a fresh anonymous read/write virtual allocation of `size_bytes` bytes from Win32.
    let pointer = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            size_bytes,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    };
    if pointer.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(pointer.cast::<u8>())
}

#[cfg(all(windows, not(miri)))]
fn free_os_aligned(pointer: *mut u8, _size_bytes: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: `pointer` was returned by `VirtualAlloc` above and is released at most once.
    let _ = unsafe { VirtualFree(pointer.cast(), 0, MEM_RELEASE) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg_attr(miri, ignore = "reads /proc and cgroup memory limits")]
    #[test]
    fn default_budgets_are_page_aligned() {
        let (page, max_size_bytes) = resolve_os_page_limit();
        assert!(page >= SPAN_ALIGNMENT && page.is_power_of_two());
        assert_eq!(checked_align_up(max_size_bytes, page), Some(max_size_bytes));
        assert!(total_host_ram_bytes().unwrap_or(0) > 0);
        let (pinned, pageable) = resolve_default_ram_budgets();
        assert_eq!(pinned % page, 0);
        assert_eq!(pageable % page, 0);
    }

    #[test]
    fn checked_align_helpers_handle_boundaries_and_overflow() {
        assert_eq!(checked_align_up(0, 64), Some(0));
        assert_eq!(checked_align_up(1, 64), Some(64));
        assert_eq!(checked_align_up(64, 64), Some(64));
        assert_eq!(checked_align_up(65, 64), Some(128));
        assert_eq!(checked_align_up(usize::MAX, 64), None);
        assert_eq!(checked_align_up(usize::MAX - 62, 64), None);
        assert_eq!(checked_align_up(usize::MAX - 63, 64), Some(usize::MAX - 63));

        assert_eq!(checked_align_span(0), Some(SPAN_ALIGNMENT));
        assert_eq!(checked_align_span(1), Some(SPAN_ALIGNMENT));
        assert_eq!(
            checked_align_span(SPAN_ALIGNMENT + 1),
            Some(2 * SPAN_ALIGNMENT)
        );
        assert_eq!(checked_align_span(isize::MAX as usize), None);
    }

    #[test]
    fn aligned_region_thp_alignment_bounds_and_idempotent_close() {
        assert!(matches!(
            AlignedRegion::allocate(0),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert!(matches!(
            AlignedRegion::allocate(usize::MAX),
            Err(LoaderError::InvalidArgument(_))
        ));

        // 2 MiB + 4 KiB allocation exercises the Linux 2 MiB THP alignment path.
        let big_bytes = (2 * 1024 * 1024) + 4096;
        let mut region = AlignedRegion::allocate(big_bytes).expect("allocate >= 2 MiB");
        assert!(region.size_bytes() >= big_bytes);
        assert_eq!(
            region.as_pointer() as usize % get_os_page_bytes().max(4096),
            0
        );
        #[cfg(all(target_os = "linux", not(miri)))]
        assert_eq!(region.as_pointer() as usize % HUGE_PAGE_BYTES, 0);

        // SAFETY: `region` owns a live `size_bytes()` allocation uniquely borrowed here.
        unsafe {
            std::ptr::write_bytes(region.as_mut_pointer(), 0xAB, 64);
            assert_eq!(*region.as_pointer(), 0xAB);
        }

        region.close();
        region.close();
        assert!(region.as_pointer().is_null());
        assert_eq!(region.size_bytes(), 0);
    }
}
