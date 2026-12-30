//! `SpanHeap` over the real OS page source (`OsSpanHeap`): Windows uses
//! explicit commit (`VirtualAlloc(MEM_COMMIT)` / `MEM_DECOMMIT`), Unix
//! demand paging plus `MADV_DONTNEED`. Not run under Miri (syscalls).
//!
//! Also holds the `#[ignore]`d transparent-huge-page RSS measurement
//! behind the `no_huge_pages` default (design §8a); see `thp_rss_*`.

#![cfg(all(feature = "std", any(unix, windows), target_has_atomic = "ptr"))]

use allocator_api2::vec::Vec as AVec;
use forge_alloc::{
    Allocator, Deallocator, NonZeroLayout, OsPages, OsSpanHeap, PageSource, SpanHeap,
    SpanHeapConfig, StdCompat,
};

fn lay(size: usize, align: usize) -> NonZeroLayout {
    NonZeroLayout::from_size_align(size, align).unwrap()
}

#[test]
#[cfg_attr(miri, ignore)]
fn os_heap_round_trip_and_policy() {
    let h: OsSpanHeap = SpanHeap::with_config(
        OsPages::new(),
        SpanHeapConfig {
            keep_committed_spans: 0,
            keep_empty_segments: 0,
            ..SpanHeapConfig::default()
        },
    );
    let mut live = Vec::new();
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..20_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let size = 1 + (x % 4096) as usize;
        let l = lay(size, 1 << ((x >> 60) % 6));
        let p = h.allocate(l).unwrap().cast::<u8>();
        unsafe { core::ptr::write_bytes(p.as_ptr(), size as u8, size) };
        live.push((p, l));
    }
    // Two 1 MiB objects: a 16-span run each.
    for _ in 0..2 {
        let l = lay(1 << 20, 64);
        let p = h.allocate(l).unwrap().cast::<u8>();
        unsafe { core::ptr::write_bytes(p.as_ptr(), 7, 1 << 20) };
        live.push((p, l));
    }
    let s = h.stats();
    assert!(s.segments >= 2);
    assert_eq!(s.commit_calls > 0, !OsPages::new().commit_is_implicit());
    for (p, l) in live.drain(..) {
        let n = l.size().get();
        let v = if n == 1 << 20 { 7 } else { n as u8 };
        unsafe {
            assert_eq!(*p.as_ptr(), v);
            assert_eq!(*p.as_ptr().add(n - 1), v);
            h.deallocate(p, l);
        }
    }
    let s = h.stats();
    assert_eq!((s.in_use, s.requested), (0, 0));
    // Everything retired, decommitted and released.
    assert_eq!((s.segments, s.reserved, s.committed), (0, 0, 0));
    assert!(s.decommit_calls > 0 && s.release_calls > 0);
    assert_eq!(s.os_failures, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn os_heap_reuses_decommitted_spans() {
    let h = OsSpanHeap::with_config(
        OsPages::new(),
        SpanHeapConfig {
            keep_committed_spans: 0,
            ..SpanHeapConfig::default()
        },
    );
    let l = lay(64 << 10, 1);
    for round in 0..4u8 {
        let ps: Vec<_> = (0..40)
            .map(|_| h.allocate(l).unwrap().cast::<u8>())
            .collect();
        for &p in &ps {
            // Recommitted memory is writable again.
            unsafe { core::ptr::write_bytes(p.as_ptr(), round, 64 << 10) };
        }
        for p in ps {
            unsafe {
                assert_eq!(*p.as_ptr().add(12345), round);
                h.deallocate(p, l);
            }
        }
    }
    assert_eq!(h.stats().segments, 1); // kept: keep_empty_segments = 1
}

#[test]
#[cfg_attr(miri, ignore)]
fn os_heap_std_compat_vec() {
    let h = OsSpanHeap::new(OsPages::new());
    let mut v: AVec<u64, StdCompat<OsSpanHeap>> = AVec::new_in(StdCompat::new(h.clone()));
    // Stays within 1 MiB (capacity 131072 · 8 B): LARGE is not built yet.
    for i in 0..100_000u64 {
        v.push(i);
    }
    assert_eq!(v.iter().sum::<u64>(), 100_000 * 99_999 / 2);
    drop(v);
    assert_eq!(h.stats().in_use, 0);
}

// ---------------------------------------------------------------------------
// Transparent huge pages: RSS with and without `advise(NoHugePages)`.
//
// Run each configuration in its own process (RSS is per process):
//
//   for t in madvise_mode_no_advise madvise_mode_advise always_no_advise always_advise; do
//     cargo test -p forge-alloc --release --test span_heap_os -- --ignored --exact --nocapture thp_rss_$t
//   done
//
// `always_*` emulate THP mode `always` without changing the system setting:
// the page source issues `madvise(MADV_HUGEPAGE)` on every reservation,
// which makes it eligible exactly as `always` would; the heap's
// `MADV_NOHUGEPAGE` advice (when enabled) overrides it, as it overrides
// `always`.
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod thp {
    use super::*;
    use core::ptr::NonNull;
    use forge_alloc::{AllocError, PageHint};

    /// `OsPages` whose reservations are THP-eligible (as under `always`).
    pub struct HugeEligible;

    unsafe impl PageSource for HugeEligible {
        fn page_size(&self) -> usize {
            OsPages::new().page_size()
        }
        fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
            let p = OsPages::new().reserve(len, align)?;
            unsafe { libc::madvise(p.as_ptr().cast(), len, libc::MADV_HUGEPAGE) };
            Ok(p)
        }
        unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
            unsafe { OsPages::new().commit(ptr, len) }
        }
        unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
            unsafe { OsPages::new().decommit(ptr, len) }
        }
        unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
            unsafe { OsPages::new().release(ptr, len) }
        }
        fn commit_is_implicit(&self) -> bool {
            true
        }
        unsafe fn advise(&self, ptr: NonNull<u8>, len: usize, hint: PageHint) {
            unsafe { OsPages::new().advise(ptr, len, hint) }
        }
    }

    /// `AnonHugePages` of this process, MiB.
    pub fn anon_huge_mib() -> f64 {
        let s = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
        s.lines()
            .find(|l| l.starts_with("AnonHugePages:"))
            .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
            .map_or(0.0, |kib| kib / 1024.0)
    }

    pub fn rss_mib() -> f64 {
        let s = std::fs::read_to_string("/proc/self/statm").unwrap();
        let pages: usize = s.split_whitespace().nth(1).unwrap().parse().unwrap();
        (pages * OsPages::new().page_size()) as f64 / (1 << 20) as f64
    }

    /// Fill ~256 MiB with 16..=1024 B objects, free ~90% scattered, then
    /// the rest; print RSS (above the baseline) at each stage.
    pub fn measure<P: PageSource>(name: &str, pages: P, no_huge_pages: bool) {
        let thp = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .unwrap_or_default();
        let h = SpanHeap::with_config(
            pages,
            SpanHeapConfig {
                no_huge_pages,
                ..SpanHeapConfig::default()
            },
        );
        let target = 256usize << 20;
        let mut live: Vec<(NonNull<u8>, NonZeroLayout)> = Vec::with_capacity(600_000);
        let base = rss_mib();
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        while h.stats().in_use < target {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let l = lay(16 + (x % 1009) as usize, 8);
            let p = h.allocate(l).unwrap().cast::<u8>();
            unsafe { core::ptr::write_bytes(p.as_ptr(), 1, l.size().get()) };
            live.push((p, l));
        }
        let full = rss_mib() - base;
        let huge = anon_huge_mib();
        let committed_full = h.stats().committed >> 20;
        // Free ~90%: every object whose hashed index is not 0 mod 10.
        let mut kept = Vec::new();
        for (i, (p, l)) in live.drain(..).enumerate() {
            let hsh = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
            if hsh % 10 == 0 {
                kept.push((p, l));
            } else {
                unsafe { h.deallocate(p, l) };
            }
        }
        let after90 = rss_mib() - base;
        let s90 = h.stats();
        for (p, l) in kept {
            unsafe { h.deallocate(p, l) };
        }
        let empty = rss_mib() - base;
        let s = h.stats();
        println!(
            "THP[{}] {name}: no_huge_pages={no_huge_pages} | RSS MiB above baseline: \
             full={full:.1} (committed {committed_full}, AnonHugePages {huge:.0}) after-90%-free={after90:.1} \
             (in_use {} MiB, committed {} MiB) all-free={empty:.1} (committed {} MiB, \
             decommits {}, segments {})",
            thp.trim(),
            s90.in_use >> 20,
            s90.committed >> 20,
            s.committed >> 20,
            s.decommit_calls,
            s.segments,
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "RSS measurement; run alone with --exact --nocapture"]
fn thp_rss_madvise_mode_no_advise() {
    thp::measure("system mode", OsPages::new(), false);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "RSS measurement; run alone with --exact --nocapture"]
fn thp_rss_madvise_mode_advise() {
    thp::measure("system mode", OsPages::new(), true);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "RSS measurement; run alone with --exact --nocapture"]
fn thp_rss_always_no_advise() {
    thp::measure("emulated always", thp::HugeEligible, false);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "RSS measurement; run alone with --exact --nocapture"]
fn thp_rss_always_advise() {
    thp::measure("emulated always", thp::HugeEligible, true);
}

/// LARGE blocks (by size and by alignment) over the OS: each is its own
/// reservation, readable and writable end to end, released on free; a
/// bulk-free teardown followed by `trim` leaves only the kept segment's
/// header committed.
#[test]
#[cfg_attr(miri, ignore)]
fn os_heap_large_blocks_bulk_free_and_trim() {
    let h = OsSpanHeap::new(OsPages::new());
    let mut live = Vec::new();
    for (size, align) in [
        ((1 << 20) + 1, 8),
        (5 << 20, 4096),
        (100, 128 << 10),
        (3 << 20, 2 << 20),
    ] {
        let l = lay(size, align);
        let p = h.allocate(l).unwrap().cast::<u8>();
        assert_eq!(p.as_ptr() as usize % align, 0);
        unsafe { core::ptr::write_bytes(p.as_ptr(), 0x5A, size) };
        live.push((p, l));
    }
    assert_eq!(h.stats().large_reservations, 4);
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    for _ in 0..50_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let l = lay(16 + (x % 1009) as usize, 8);
        let p = h.allocate(l).unwrap().cast::<u8>();
        unsafe { p.as_ptr().write(1) };
        live.push((p, l));
    }
    let guard = h.bulk_free();
    for (p, l) in live {
        unsafe {
            if l.size().get() > 1 << 16 || l.align().get() > 1 << 16 {
                assert_eq!(*p.as_ptr().add(l.size().get() - 1), 0x5A);
            }
            h.deallocate(p, l);
        }
    }
    let during = h.stats();
    assert_eq!(during.large_reservations, 0);
    drop(guard);
    h.trim();
    let s = h.stats();
    assert_eq!((s.in_use, s.requested, s.os_failures), (0, 0, 0));
    assert_eq!(s.segments, 1);
    assert!(s.committed <= OsPages::new().page_size().max(4096), "{s:?}");
    assert_eq!(s.reserved, 4 << 20);
}
