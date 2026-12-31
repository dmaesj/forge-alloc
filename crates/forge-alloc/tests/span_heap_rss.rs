//! RSS proof (design §7, milestone M-D): process RSS (Linux:
//! `/proc/self/statm`; Windows: the working set) across fill → free all →
//! `trim` on `OsPages`, for one heap and for 17 heaps (Determ's per-database
//! heaps), and the system allocator's retained RSS in the same scenario.
//!
//! The assertions cover `SpanHeap` only. After `trim`, RSS must be back
//! within the heap's own `committed` (header pages of the kept empty
//! segments) plus a fixed slack for the test's own noise; `committed`
//! itself is checked exactly. The system allocator's numbers are printed
//! for comparison:
//!
//!   cargo test -p forge-alloc --release --test span_heap_rss -- --nocapture
//!
//! One test in its own binary, so no other test thread moves the process's
//! RSS while it runs. Not under Miri (syscalls); not on macOS, where
//! decommit is `MADV_FREE` and RSS drops only under memory pressure.

#![cfg(all(
    feature = "std",
    any(target_os = "linux", windows),
    target_has_atomic = "ptr",
    not(miri)
))]

use core::ptr::NonNull;
use forge_alloc::{
    Allocator, Deallocator, NonZeroLayout, OsPages, OsSpanHeap, PageSource, SpanHeap,
    SpanHeapStats, System,
};

/// Live bytes (requested sizes) each scenario allocates.
const FILL: usize = 256 << 20;
/// Determ's heap count: 16 databases plus one shared heap.
const HEAPS: usize = 17;
/// RSS noise the test itself may add between two readings: code pages
/// faulted in on first use, the output buffer, the segment table. Far below
/// what any retained span would show (the fill is 256 MiB).
const SLACK: usize = 4 << 20;

#[cfg(target_os = "linux")]
fn rss() -> usize {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap();
    let pages: usize = s.split_whitespace().nth(1).unwrap().parse().unwrap();
    pages * OsPages::new().page_size()
}

#[cfg(windows)]
fn rss() -> usize {
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut c = ProcessMemoryCounters {
        cb: size_of::<ProcessMemoryCounters>() as u32,
        ..Default::default()
    };
    // SAFETY: `c` is a correctly sized, writable PROCESS_MEMORY_COUNTERS;
    // the pseudo-handle of the current process needs no closing.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    assert_ne!(ok, 0, "K32GetProcessMemoryInfo failed");
    c.working_set_size
}

/// Release the system allocator's free memory, its counterpart of `trim`
/// (glibc `malloc_trim(0)`; nothing on Windows).
fn system_trim() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: a plain libc call with no pointer arguments.
    unsafe {
        libc::malloc_trim(0);
    }
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

/// RSS above `base`, in MiB (negative if below).
fn above(base: usize) -> f64 {
    (rss() as f64 - base as f64) / (1 << 20) as f64
}

type Live = Vec<(usize, NonNull<u8>, NonZeroLayout)>;

/// A `Vec` for `n` entries whose pages are already resident, so filling it
/// does not move RSS after the baseline is taken.
fn resident_vec(n: usize) -> Live {
    let dummy = NonZeroLayout::from_size_align(16, 8).unwrap();
    let mut v = Vec::with_capacity(n);
    v.resize(n, (0, NonNull::dangling(), dummy));
    v.clear();
    v
}

/// Allocate mixed 16..=1024 B blocks (a fixed xorshift sequence) until
/// their requested sizes sum to `FILL`, spreading them round-robin over
/// `heaps`, and write every byte so every page is resident.
fn fill<A: Allocator>(heaps: &[A], live: &mut Live) {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut bytes = 0;
    let mut i = 0;
    while bytes < FILL {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let l = NonZeroLayout::from_size_align(16 + (x % 1009) as usize, 8).unwrap();
        let h = i % heaps.len();
        let p = heaps[h].allocate(l).unwrap().cast::<u8>();
        // SAFETY: a fresh block of `l.size()` bytes.
        unsafe { core::ptr::write_bytes(p.as_ptr(), 0xA5, l.size().get()) };
        live.push((h, p, l));
        bytes += l.size().get();
        i += 1;
    }
}

fn free_all<A: Allocator>(heaps: &[A], live: &mut Live) {
    for (h, p, l) in live.drain(..) {
        // SAFETY: allocated by `fill` from `heaps[h]` with `l`, freed once.
        unsafe { heaps[h].deallocate(p, l) };
    }
}

fn sum(heaps: &[OsSpanHeap]) -> SpanHeapStats {
    let mut t = SpanHeapStats::default();
    for s in heaps.iter().map(SpanHeap::stats) {
        t.in_use += s.in_use;
        t.committed += s.committed;
        t.reserved += s.reserved;
        t.segments += s.segments;
        t.decommit_calls += s.decommit_calls;
        t.release_calls += s.release_calls;
    }
    t
}

/// The header bytes `trim` keeps committed: one header (page rounded) per
/// kept empty segment.
fn kept_headers(heaps: &[OsSpanHeap]) -> usize {
    let page = OsPages::new().page_size();
    let hdr = 4096usize.max(page); // the 2144-byte header, page rounded
    heaps
        .iter()
        .map(|h| h.config().keep_empty_segments.min(1) * hdr)
        .sum()
}

/// `SpanHeap` on `n` heaps: fill, free all (plain frees for one heap,
/// inside one bulk-free guard per heap for several, as Determ flushes),
/// then `trim` every heap.
fn span_heap_scenario(n: usize, live: &mut Live) {
    let base = rss();
    let heaps: Vec<OsSpanHeap> = (0..n).map(|_| OsSpanHeap::new(OsPages::new())).collect();
    fill(&heaps, live);
    let full = above(base);
    let s_full = sum(&heaps);
    if n == 1 {
        free_all(&heaps, live);
    } else {
        let guards: Vec<_> = heaps.iter().map(SpanHeap::bulk_free).collect();
        free_all(&heaps, live);
        drop(guards);
    }
    let freed = above(base);
    let s_freed = sum(&heaps);
    for h in &heaps {
        h.trim();
    }
    let trimmed = above(base);
    let s_trim = sum(&heaps);
    println!(
        "RSS SpanHeap x{n:2}: full {full:7.1} MiB (committed {:.1}) | freed{} {freed:6.1} MiB \
         (committed {:.1}) | trim {trimmed:5.2} MiB (committed {:.3}, {} segments, \
         {} decommit / {} release calls in all)",
        mib(s_full.committed),
        if n == 1 { "" } else { " in guards" },
        mib(s_freed.committed),
        mib(s_trim.committed),
        s_trim.segments,
        s_trim.decommit_calls,
        s_trim.release_calls,
    );
    // The fill happened and the RSS reading saw it, so the check after
    // `trim` below cannot pass on a meter that never moves.
    assert!(s_full.in_use >= FILL);
    assert!(
        full >= mib(FILL / 2),
        "RSS rose only {full:.1} MiB during a {:.0} MiB fill",
        mib(FILL)
    );
    assert_eq!(s_trim.in_use, 0);
    // Only the header page of each kept empty segment stays committed.
    assert_eq!(s_trim.segments, n);
    assert_eq!(s_trim.committed, kept_headers(&heaps));
    let back = rss().saturating_sub(base);
    assert!(
        back <= s_trim.committed + SLACK,
        "RSS {:.1} MiB above the baseline after trim (committed {:.3} MiB)",
        mib(back),
        mib(s_trim.committed)
    );
    drop(heaps);
}

/// The system allocator on the same sequence: free all, then (glibc)
/// `malloc_trim(0)`. `pinned` keeps one block allocated after the fill
/// live while the fill is freed, as any long-lived later allocation does
/// in a real program, so glibc cannot trim the top of its heap.
fn system_scenario(pinned: bool, live: &mut Live) {
    let base = rss();
    let heaps = [System];
    fill(&heaps, live);
    let full = above(base);
    let pin_l = NonZeroLayout::from_size_align(64, 8).unwrap();
    let pin = pinned.then(|| System.allocate(pin_l).unwrap().cast::<u8>());
    free_all(&heaps, live);
    let freed = above(base);
    system_trim();
    let trimmed = above(base);
    if let Some(p) = pin {
        // SAFETY: allocated above with `pin_l`.
        unsafe { System.deallocate(p, pin_l) };
    }
    system_trim();
    println!(
        "RSS System{}: full {full:7.1} MiB | freed {freed:6.1} MiB | {} {trimmed:5.2} MiB",
        if pinned { " (pinned)  " } else { "           " },
        if cfg!(target_os = "linux") {
            "malloc_trim"
        } else {
            "after trim (none)"
        },
    );
}

#[test]
fn span_heap_rss_returns_to_baseline_after_trim() {
    // About 520 B per block on average: 600k entries hold 256 MiB.
    let mut live = resident_vec(600_000);
    span_heap_scenario(1, &mut live);
    span_heap_scenario(HEAPS, &mut live);
    system_scenario(false, &mut live);
    system_scenario(true, &mut live);
}
