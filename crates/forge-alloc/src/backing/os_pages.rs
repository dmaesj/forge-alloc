//! `OsPages` — the OS implementation of `PageSource`. See [`OsPages`].

use core::ptr::NonNull;

use forge_alloc_core::{AllocError, PageSource};

use super::mmap::{capture_os_error, capture_synthetic_einval, page_size};

/// The OS [`PageSource`]: aligned reservations with real commit / decommit.
///
/// Stateless and zero-sized, so it is `Copy`, `Send` and `Sync`; every call
/// is one or a few syscalls.
///
/// | op | Linux / other Unix | Windows |
/// |---|---|---|
/// | `reserve` | `mmap(PROT_READ\|PROT_WRITE, MAP_PRIVATE\|MAP_ANONYMOUS[\|MAP_NORESERVE])` of exactly `len`, kept if already aligned; otherwise `mmap` of `len + align`, then `munmap` the unaligned head and tail | `VirtualAlloc(MEM_RESERVE)` of exactly `len`, kept if already aligned; otherwise `VirtualAlloc(MEM_RESERVE)` of `len + align`, `VirtualFree(MEM_RELEASE)`, then `VirtualAlloc(MEM_RESERVE)` of exactly `len` at the aligned address, retried if another thread takes the address in between |
/// | `commit` | no-op (demand paging; [`commit_is_implicit`](PageSource::commit_is_implicit) is `true`) | `VirtualAlloc(MEM_COMMIT, PAGE_READWRITE)` |
/// | `decommit` | Linux: `madvise(MADV_DONTNEED)`, RSS drops at once. macOS / BSD: `madvise(MADV_FREE)`, reclaimed lazily. Other Unix: `MADV_DONTNEED` | `VirtualFree(MEM_DECOMMIT)`: drops the commit charge, unlike `MEM_RESET` |
/// | `release` | `munmap` | `VirtualFree(MEM_RELEASE)` |
/// | `advise(NoHugePages)` | Linux / Android: `madvise(MADV_NOHUGEPAGE)`. Other Unix: no-op | no-op |
///
/// `reserve` tries the exact-`len` reservation first only when it is likely
/// to land aligned (`align` is the page size, `align` is at most the Windows
/// 64 KiB allocation granularity, or `len` is a multiple of `align`, as for
/// equal-sized segments); a hit costs one syscall.
///
/// # Why not `PROT_NONE` + `mprotect` on Unix
///
/// Toggling protection per committed range splits the mapping into one VMA
/// per range. A heap with tens of thousands of 64 KiB spans would approach
/// Linux's `vm.max_map_count` (65530 by default). `MADV_DONTNEED` keeps one
/// VMA per reservation. The cost: a decommitted range is still readable and
/// writable (it reads as zeros on Linux) instead of faulting.
///
/// # Commit charge on Linux
///
/// `MAP_NORESERVE` keeps the reservation out of the commit charge under the
/// default heuristic overcommit mode. Under `vm.overcommit_memory = 2` the
/// kernel ignores the flag and charges the whole reservation.
///
/// A page is backed by physical memory on first touch. Under overcommit,
/// that touch can trigger the OOM killer instead of an `AllocError`; see
/// the [`PageSource`] docs on demand paging.
///
/// # macOS / BSD: lazy reclaim
///
/// `MADV_FREE` pages stay in RSS (and macOS `phys_footprint`) until the
/// system needs memory, so a consumer's "committed" figure counts what it
/// handed back, not what the OS has reclaimed yet. `MADV_FREE_REUSABLE`
/// would make the footprint drop at once, but it needs a matching
/// `MADV_FREE_REUSE` before reuse, i.e. an explicit commit step; that would
/// make [`commit_is_implicit`](PageSource::commit_is_implicit) `false` on
/// macOS. Not done: the RSS-sensitive deployment target is Linux.
///
/// # Transparent huge pages (Linux)
///
/// With THP set to `always`, a large aligned reservation may be backed by
/// 2 MiB huge pages. Residency then grows in 2 MiB steps, and decommitting
/// a smaller range splits the huge page. A consumer that decommits at a
/// finer grain can opt its reservations out with
/// [`advise`](PageSource::advise)`(`[`PageHint::NoHugePages`](forge_alloc_core::PageHint::NoHugePages)`)`,
/// which issues `madvise(MADV_NOHUGEPAGE)`; under the default `madvise` THP
/// mode such ranges never get huge pages anyway.
///
/// OS errors are recorded in the same per-thread slot as
/// [`MmapBacked`](crate::MmapBacked)'s; read them with
/// [`mmap_last_os_error`](crate::mmap_last_os_error).
#[derive(Clone, Copy, Debug, Default)]
pub struct OsPages;

impl OsPages {
    /// The OS page source.
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

/// Validate `reserve`'s preconditions and return `len + align`, the
/// over-reservation that is guaranteed to contain an `align`-aligned window
/// of `len` bytes.
///
/// The over-reservation is also capped at `isize::MAX`: Rust requires every
/// allocation (and so every `ptr.add(offset)` a consumer does inside the
/// returned window) to stay within `isize::MAX` bytes, and a 32-bit kernel
/// with a 3 GiB user split could otherwise satisfy a larger request.
fn reserve_total(len: usize, align: usize, page: usize) -> Option<usize> {
    if len == 0 || len % page != 0 || !align.is_power_of_two() || align < page {
        return None;
    }
    len.checked_add(align)
        .filter(|&total| total <= isize::MAX as usize)
}

/// Whether `reserve` should first try a plain `len`-byte reservation and keep
/// it if it happens to be `align`-aligned (one syscall instead of two to
/// four). Correctness never depends on the answer: a misaligned result is
/// given back and the over-reservation path runs.
///
/// - `align == page`: every mapping is page-aligned, so the try always hits.
/// - Windows, `align <= 64 KiB`: reservations are aligned to the 64 KiB
///   allocation granularity, so the try always hits.
/// - `len % align == 0`: the kernel tends to place a new mapping right next
///   to the previous one (Linux top-down, Windows bottom-up), so after one
///   aligned reservation of a multiple of `align` the next is usually
///   aligned too (the `SEG`-sized segment pattern).
///
/// Otherwise (`len` not a multiple of `align`, e.g. a one-off large
/// mapping) the try would usually miss and cost two extra syscalls, so it is
/// skipped.
#[inline]
fn try_exact_first(len: usize, align: usize, page: usize) -> bool {
    align == page || len % align == 0 || (cfg!(windows) && align <= 64 << 10)
}

#[cfg(test)]
std::thread_local! {
    /// Test-only count of reservations satisfied by the exact first try.
    static EXACT_HITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[inline]
fn count_exact_hit() {
    #[cfg(test)]
    EXACT_HITS.with(|c| c.set(c.get() + 1));
}

/// `mmap` an anonymous private read-write mapping of `len` bytes at an
/// address of the kernel's choosing. `None` on failure, with the error
/// recorded. Never returns null.
#[cfg(unix)]
fn unix_mmap(len: usize) -> Option<*mut libc::c_void> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    // SAFETY: anonymous private mapping with a null hint and non-zero
    // length; the result is checked against MAP_FAILED.
    let raw = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            flags,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        capture_os_error();
        return None;
    }
    if raw.is_null() {
        // Only possible with `vm.mmap_min_addr = 0`, and then an aligned
        // window could start at address 0, which `NonNull` forbids.
        // SAFETY: `[raw, raw + len)` is the mapping just created.
        unsafe { libc::munmap(raw, len) };
        capture_synthetic_einval();
        return None;
    }
    Some(raw)
}

// SAFETY: see the per-method comments. `reserve` returns an `align`-aligned
// range of exactly `len` bytes that the kernel will not hand out again until
// it is unmapped; commit/decommit/release act only on the ranges given.
unsafe impl PageSource for OsPages {
    #[inline]
    fn page_size(&self) -> usize {
        page_size()
    }

    #[cfg(unix)]
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        let Some(total) = reserve_total(len, align, page_size()) else {
            capture_synthetic_einval();
            return Err(AllocError);
        };
        if try_exact_first(len, align, page_size()) {
            if let Some(p) = unix_mmap(len) {
                if p as usize % align == 0 {
                    count_exact_hit();
                    // SAFETY: `unix_mmap` never returns null.
                    return Ok(unsafe { NonNull::new_unchecked(p as *mut u8) });
                }
                // Misaligned: give it back and over-reserve instead.
                // SAFETY: `[p, p + len)` is the mapping just created and
                // nothing references it.
                unsafe { libc::munmap(p, len) };
            }
            // A failed exact attempt falls through: the over-reservation
            // below then fails too (recording its own error), or succeeds.
        }
        let Some(raw) = unix_mmap(total) else {
            return Err(AllocError);
        };
        let raw_addr = raw as usize;
        // `raw` is page-aligned and `total = len + align`, so the aligned
        // window `[aligned, aligned + len)` lies inside `[raw, raw + total)`:
        // `aligned - raw_addr < align`, hence `head + len < total`.
        let aligned = (raw_addr + (align - 1)) & !(align - 1);
        let head = aligned - raw_addr;
        let tail = total - head - len;
        // Trim the unaligned head and tail. Both are page multiples: `raw`
        // and `aligned` are page-aligned (`align >= page`), and `len` and
        // `total` are page multiples.
        if head != 0 {
            // SAFETY: `[raw, raw + head)` is part of the mapping just created
            // and nothing references it.
            if unsafe { libc::munmap(raw, head) } != 0 {
                capture_os_error();
                // A failed munmap changes nothing, so the whole original
                // mapping is still ours. Best-effort cleanup.
                // SAFETY: `[raw, raw + total)` is the mapping just created.
                unsafe { libc::munmap(raw, total) };
                return Err(AllocError);
            }
        }
        if tail != 0 {
            // SAFETY: `[aligned + len, aligned + len + tail)` is the end of the
            // same mapping and nothing references it.
            if unsafe { libc::munmap((aligned + len) as *mut libc::c_void, tail) } != 0 {
                capture_os_error();
                // The head is already unmapped and another thread may have
                // mapped something there since, so unmap only what is still
                // ours: `[aligned, raw + total)`. Unmapping from `raw` would
                // tear down that other thread's mapping.
                // SAFETY: `[aligned, aligned + len + tail)` is the remainder
                // of the mapping just created.
                unsafe { libc::munmap(aligned as *mut libc::c_void, len + tail) };
                return Err(AllocError);
            }
        }
        // SAFETY: `aligned >= raw_addr`, which is non-null (checked above).
        Ok(unsafe { NonNull::new_unchecked(aligned as *mut u8) })
    }

    #[cfg(windows)]
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        use windows_sys::Win32::Foundation::ERROR_INVALID_ADDRESS;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };

        use super::mmap::mmap_set_last_os_error;
        let Some(total) = reserve_total(len, align, page_size()) else {
            capture_synthetic_einval();
            return Err(AllocError);
        };
        if try_exact_first(len, align, page_size()) {
            // SAFETY: a null base with MEM_RESERVE picks a fresh range; the
            // result is checked for null.
            let p = unsafe { VirtualAlloc(core::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) };
            if !p.is_null() {
                if p as usize % align == 0 {
                    count_exact_hit();
                    // SAFETY: non-null.
                    return Ok(unsafe { NonNull::new_unchecked(p as *mut u8) });
                }
                // Misaligned: give it back and over-reserve instead.
                // SAFETY: `p` is the base of the reservation just made.
                unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            }
            // A failed exact attempt falls through: the over-reservation
            // below then fails too (recording its own error), or succeeds.
        }
        // Windows cannot trim a reservation, so find an aligned address by
        // over-reserving, release it, and re-reserve exactly `len` there.
        // Another thread can take the address in between; retry a bounded
        // number of times.
        const ATTEMPTS: usize = 8;
        for _ in 0..ATTEMPTS {
            // SAFETY: a null base with MEM_RESERVE picks a fresh range; the
            // result is checked for null.
            let raw =
                unsafe { VirtualAlloc(core::ptr::null(), total, MEM_RESERVE, PAGE_READWRITE) };
            if raw.is_null() {
                capture_os_error();
                return Err(AllocError);
            }
            let raw_addr = raw as usize;
            let aligned = (raw_addr + (align - 1)) & !(align - 1);
            // Even when `raw` is already aligned, re-reserve exactly `len` so
            // the reservation's size matches what `release` is given.
            // SAFETY: `raw` is the base of the reservation just made.
            if unsafe { VirtualFree(raw, 0, MEM_RELEASE) } == 0 {
                capture_os_error();
                return Err(AllocError);
            }
            // SAFETY: re-reserve inside the range just released. Allocation
            // granularity (64 KiB) divides `aligned` whenever `align >= 64 KiB`;
            // for smaller `align`, `aligned == raw_addr`, which is itself
            // granularity-aligned. Null means another thread took it.
            let p = unsafe { VirtualAlloc(aligned as *const _, len, MEM_RESERVE, PAGE_READWRITE) };
            if p.is_null() {
                // Capture now: this is the failing call. After the loop the
                // thread's last error may belong to a later, unrelated call.
                capture_os_error();
                continue;
            }
            if p as usize == aligned {
                // SAFETY: non-null.
                return Ok(unsafe { NonNull::new_unchecked(p as *mut u8) });
            }
            // Defensive: the OS placed it elsewhere. Give it back, retry.
            // SAFETY: `p` is the base of a reservation we own.
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            // No syscall failed, so `GetLastError` holds nothing meaningful;
            // record "wrong address" explicitly.
            mmap_set_last_os_error(ERROR_INVALID_ADDRESS as i32);
        }
        Err(AllocError)
    }

    #[cfg(unix)]
    #[inline]
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        // Demand paging: the first touch commits. Nothing to do.
        debug_assert_eq!(ptr.as_ptr() as usize % page_size(), 0);
        debug_assert!(len != 0 && len % page_size() == 0);
        Ok(())
    }

    #[cfg(windows)]
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        debug_assert_eq!(ptr.as_ptr() as usize % page_size(), 0);
        debug_assert!(len != 0 && len % page_size() == 0);
        // SAFETY: the caller guarantees the range lies in a live reservation;
        // MEM_COMMIT is idempotent on already-committed pages.
        let p = unsafe { VirtualAlloc(ptr.as_ptr() as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        if p.is_null() {
            capture_os_error();
            return Err(AllocError);
        }
        Ok(())
    }

    #[cfg(unix)]
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        debug_assert_eq!(ptr.as_ptr() as usize % page_size(), 0);
        debug_assert!(len != 0 && len % page_size() == 0);
        // Linux: MADV_DONTNEED on a private anonymous mapping frees the pages
        // at once; later reads see zero-filled pages. Elsewhere MADV_DONTNEED
        // is only a hint, and MADV_FREE is the "contents no longer needed"
        // advice (reclaimed lazily under memory pressure). Unix targets
        // without MADV_FREE (e.g. illumos, AIX) fall back to MADV_DONTNEED.
        #[cfg(any(
            target_vendor = "apple",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        ))]
        let advice = libc::MADV_FREE;
        #[cfg(not(any(
            target_vendor = "apple",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        )))]
        let advice = libc::MADV_DONTNEED;
        // SAFETY: the caller guarantees the range lies in a live reservation
        // and holds no live objects.
        let rc = unsafe { libc::madvise(ptr.as_ptr() as *mut libc::c_void, len, advice) };
        if rc != 0 {
            capture_os_error();
            return false;
        }
        true
    }

    #[cfg(windows)]
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_DECOMMIT};
        debug_assert_eq!(ptr.as_ptr() as usize % page_size(), 0);
        debug_assert!(len != 0 && len % page_size() == 0);
        // `VirtualFree(ptr, 0, MEM_DECOMMIT)` decommits the whole region, so a
        // zero length (a contract violation) is refused even in release
        // builds rather than turning into a mass decommit.
        if len == 0 {
            capture_synthetic_einval();
            return false;
        }
        // SAFETY: the caller guarantees the range lies in a live reservation
        // and holds no live objects. MEM_DECOMMIT of uncommitted pages in the
        // range is permitted.
        if unsafe { VirtualFree(ptr.as_ptr() as *mut _, len, MEM_DECOMMIT) } == 0 {
            capture_os_error();
            return false;
        }
        true
    }

    #[cfg(unix)]
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        // SAFETY: the caller passes back exactly a live reservation.
        if unsafe { libc::munmap(ptr.as_ptr() as *mut libc::c_void, len) } != 0 {
            capture_os_error();
            return false;
        }
        true
    }

    #[cfg(windows)]
    unsafe fn release(&self, ptr: NonNull<u8>, _len: usize) -> bool {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        // SAFETY: the caller passes back the base of a live reservation; with
        // MEM_RELEASE the size must be 0 and the whole reservation is freed.
        if unsafe { VirtualFree(ptr.as_ptr() as *mut _, 0, MEM_RELEASE) } == 0 {
            capture_os_error();
            return false;
        }
        true
    }

    #[inline]
    fn commit_is_implicit(&self) -> bool {
        cfg!(unix)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe fn advise(&self, ptr: NonNull<u8>, len: usize, hint: forge_alloc_core::PageHint) {
        // Hints this source does not know are ignored, as the trait allows.
        if hint == forge_alloc_core::PageHint::NoHugePages {
            // SAFETY: the caller guarantees a page-aligned range inside a
            // live reservation. MADV_NOHUGEPAGE changes no contents. A
            // failure (e.g. a kernel without THP) is harmless for a hint;
            // record it for diagnostics only.
            let rc = unsafe {
                libc::madvise(
                    ptr.as_ptr() as *mut libc::c_void,
                    len,
                    libc::MADV_NOHUGEPAGE,
                )
            };
            if rc != 0 {
                capture_os_error();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEG: usize = 4 << 20;

    #[test]
    fn reserve_is_aligned_and_releasable() {
        let os = OsPages::new();
        for _ in 0..8 {
            let p = os.reserve(SEG, SEG).unwrap();
            assert_eq!(p.as_ptr() as usize % SEG, 0);
            // SAFETY: (p, SEG) is the live reservation just made.
            assert!(unsafe { os.release(p, SEG) });
        }
    }

    #[test]
    fn commit_write_decommit_recommit() {
        let os = OsPages::new();
        let page = os.page_size();
        let p = os.reserve(SEG, SEG).unwrap();
        let span = 64 << 10;
        // SAFETY: page-aligned sub-range of the live reservation.
        let r = unsafe { NonNull::new_unchecked(p.as_ptr().add(span)) };
        unsafe {
            os.commit(r, span).unwrap();
            core::ptr::write_bytes(r.as_ptr(), 0xAB, span);
            assert_eq!(*r.as_ptr().add(span - 1), 0xAB);
            assert!(os.decommit(r, span));
            // Recommit and the range is usable again (contents arbitrary).
            os.commit(r, span).unwrap();
            core::ptr::write_bytes(r.as_ptr(), 0xCD, span);
            assert_eq!(*r.as_ptr(), 0xCD);
            #[cfg(any(target_os = "linux", target_os = "android"))]
            {
                // MADV_DONTNEED zero-fills on Linux.
                assert!(os.decommit(r, page));
                assert_eq!(*r.as_ptr(), 0);
            }
            let _ = page;
            assert!(os.release(p, SEG));
        }
    }

    #[test]
    fn reserve_rejects_bad_arguments() {
        let os = OsPages::new();
        let page = os.page_size();
        assert!(os.reserve(0, page).is_err());
        assert!(os.reserve(page + 1, page).is_err());
        assert!(os.reserve(page, page * 3).is_err());
        assert!(os.reserve(page, page / 2).is_err());
        assert!(os.reserve(usize::MAX - page + 1, page).is_err());
    }

    #[test]
    fn rejected_reserve_records_synthetic_einval() {
        use crate::{mmap_clear_last_os_error, mmap_last_os_error};
        #[cfg(unix)]
        let einval = libc::EINVAL;
        #[cfg(windows)]
        let einval = windows_sys::Win32::Foundation::ERROR_INVALID_PARAMETER as i32;
        let os = OsPages::new();
        mmap_clear_last_os_error();
        assert!(os.reserve(0, os.page_size()).is_err());
        assert_eq!(
            mmap_last_os_error().and_then(|e| e.raw_os_error()),
            Some(einval)
        );
    }

    /// A request that passes the argument checks but exceeds any 64-bit
    /// user address space: the OS refuses it, the error is recorded, and
    /// nothing is left reserved.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn os_refused_reserve_records_error() {
        use crate::{mmap_clear_last_os_error, mmap_last_os_error};
        let os = OsPages::new();
        mmap_clear_last_os_error();
        assert!(os.reserve(1 << 62, SEG).is_err());
        assert!(mmap_last_os_error().is_some());
        // The source still works afterwards.
        let p = os.reserve(SEG, SEG).unwrap();
        // SAFETY: (p, SEG) is the live reservation just made.
        assert!(unsafe { os.release(p, SEG) });
    }

    #[test]
    fn commit_is_idempotent() {
        let os = OsPages::new();
        let p = os.reserve(SEG, SEG).unwrap();
        let span = 64 << 10;
        // SAFETY: page-aligned sub-ranges of the live reservation; the
        // second commit overlaps the first.
        unsafe {
            os.commit(p, span).unwrap();
            *p.as_ptr() = 9;
            os.commit(p, 2 * span).unwrap();
            assert_eq!(*p.as_ptr(), 9, "re-commit must keep contents");
            *p.as_ptr().add(2 * span - 1) = 1;
            assert!(os.release(p, SEG));
        }
    }

    #[test]
    fn reserve_total_caps_at_isize_max() {
        let page = 4096;
        let max = isize::MAX as usize;
        // `len + align` fits in `usize` but exceeds `isize::MAX`: rejected
        // before any syscall, so no window can outgrow Rust's allocation limit.
        let len = (max - page + 1) & !(page - 1);
        assert_eq!(reserve_total(len, page, page), None);
        assert_eq!(reserve_total(len - page, page, page), Some(len));
        assert_eq!(reserve_total(page, page, page), Some(2 * page));
    }

    /// `advise` is a pure hint: contents and usability survive it.
    #[test]
    fn advise_no_huge_pages_keeps_range_usable() {
        let os = OsPages::new();
        let p = os.reserve(SEG, SEG).unwrap();
        unsafe {
            os.commit(p, SEG).unwrap();
            *p.as_ptr() = 5;
            os.advise(p, SEG, forge_alloc_core::PageHint::NoHugePages);
            assert_eq!(*p.as_ptr(), 5);
            *p.as_ptr().add(SEG - 1) = 6;
            assert!(os.release(p, SEG));
        }
    }

    fn exact_hits() -> usize {
        EXACT_HITS.with(|c| c.get())
    }

    /// When the plain mapping is guaranteed aligned (`align == page`, or on
    /// Windows `align <= 64 KiB`), `reserve` is always a single syscall.
    #[test]
    fn page_aligned_reserve_takes_the_exact_path() {
        let os = OsPages::new();
        let page = os.page_size();
        let mut aligns = vec![page];
        if cfg!(windows) {
            aligns.push(64 << 10);
        }
        for align in aligns {
            for len in [page, 3 * page, 17 * page] {
                let before = exact_hits();
                let p = os.reserve(len, align).unwrap();
                assert_eq!(exact_hits(), before + 1, "len {len:#x} align {align:#x}");
                assert_eq!(p.as_ptr() as usize % align, 0);
                // SAFETY: (p, len) is the live reservation just made.
                assert!(unsafe { os.release(p, len) });
            }
        }
    }

    /// The `SEG` pattern: many live `SEG`-aligned `SEG`-sized reservations.
    /// Every result is aligned and distinct whichever path produced it.
    #[test]
    fn many_segment_reservations_are_aligned_and_distinct() {
        let os = OsPages::new();
        let before = exact_hits();
        let ps: Vec<_> = (0..64).map(|_| os.reserve(SEG, SEG).unwrap()).collect();
        let hits = exact_hits() - before;
        let mut addrs: Vec<usize> = ps.iter().map(|p| p.as_ptr() as usize).collect();
        addrs.sort_unstable();
        for w in addrs.windows(2) {
            assert!(w[1] - w[0] >= SEG, "overlapping reservations");
        }
        for &p in &ps {
            assert_eq!(p.as_ptr() as usize % SEG, 0);
            // Commit and touch both ends: the whole window is reserved.
            // SAFETY: page-aligned sub-ranges of the live reservation.
            unsafe {
                os.commit(p, SEG).unwrap();
                p.as_ptr().write(1);
                p.as_ptr().add(SEG - 1).write(1);
                assert!(os.release(p, SEG));
            }
        }
        std::eprintln!("SEG reserves via exact path: {hits}/64");
    }

    #[test]
    fn try_exact_first_policy() {
        let page = 4096;
        assert!(try_exact_first(3 * page, page, page));
        assert!(try_exact_first(SEG, SEG, page));
        assert!(try_exact_first(2 * SEG, SEG, page));
        assert!(!try_exact_first(SEG + page, SEG, page));
        assert_eq!(try_exact_first(page, 64 << 10, page), cfg!(windows));
    }

    #[test]
    fn small_align_reservation_works() {
        let os = OsPages::new();
        let page = os.page_size();
        let p = os.reserve(page * 3, page).unwrap();
        assert_eq!(p.as_ptr() as usize % page, 0);
        unsafe {
            os.commit(p, page * 3).unwrap();
            *p.as_ptr().add(page * 3 - 1) = 7;
            assert!(os.release(p, page * 3));
        }
    }
}
