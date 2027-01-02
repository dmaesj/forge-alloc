//! Unit tests for `SpanHeap` over `HeapPages` (Miri-safe: no syscalls).

use alloc::vec::Vec;
use core::cell::Cell;
use core::ptr::NonNull;

use forge_alloc_core::{AllocError, Allocator, Deallocator, NonZeroLayout, PageHint, PageSource};

use super::class::{class_index, CAPACITY, CLASS_SIZE, RUN_SPANS};
use super::segment::{SEG, SPAN};
use super::{SpanHeap, SpanHeapConfig, SpanHeapStats};
use crate::backing::{HeapPages, PageCalls};

const HDR: usize = 4096;
const K64: usize = 64 << 10;

fn lay(size: usize, align: usize) -> NonZeroLayout {
    NonZeroLayout::from_size_align(size, align).unwrap()
}

fn cfg(keep_spans: usize, keep_segs: usize, ahead: usize) -> SpanHeapConfig {
    SpanHeapConfig {
        keep_committed_spans: keep_spans,
        keep_empty_segments: keep_segs,
        commit_ahead_spans: ahead,
        no_huge_pages: true,
    }
}

fn alloc(h: &SpanHeap<impl PageSource>, l: NonZeroLayout) -> NonNull<u8> {
    h.allocate(l).unwrap().cast()
}

/// `committed` must equal what the explicit-commit `HeapPages` tracks, and
/// `reserved` its live reservations.
fn check_pages<P: PageSource>(h: &SpanHeap<P>, hp: &HeapPages) {
    let s = h.stats();
    if let Some(c) = hp.committed_bytes() {
        assert_eq!(s.committed, c, "{s:?}");
    }
    assert_eq!(s.reserved, hp.reserved_bytes());
    assert_eq!(s.segments + s.large_reservations, hp.live_reservations());
}

#[test]
fn alloc_free_counters_implicit() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    assert_eq!(h.stats(), SpanHeapStats::default());
    let l = lay(100, 8);
    let p = alloc(&h, l);
    assert_eq!(p.as_ptr() as usize % 16, 0);
    let s = h.stats();
    assert_eq!((s.in_use, s.requested), (112, 100));
    assert_eq!((s.segments, s.reserved), (1, SEG));
    // Implicit commit: no commit-ahead, no commit calls.
    assert_eq!(s.committed, HDR + SPAN);
    assert_eq!(s.commit_calls, 0);
    unsafe { h.deallocate(p, l) };
    let s = h.stats();
    assert_eq!((s.in_use, s.requested), (0, 0));
    // The retired span stays committed (within the keep budget).
    assert_eq!((s.committed, s.decommit_calls), (HDR + SPAN, 0));
    assert_eq!(
        hp.calls(),
        PageCalls {
            reserve: 1,
            advise: 1,
            ..PageCalls::default()
        }
    );
    check_pages(&h, &hp);
}

#[test]
fn explicit_commit_first_allocation_syscalls() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l = lay(16, 1);
    let p = alloc(&h, l);
    let c = hp.calls();
    // Header pages + one batched commit of 16 spans (commit-ahead).
    assert_eq!((c.reserve, c.commit, c.advise), (1, 2, 1));
    let s = h.stats();
    assert_eq!(s.committed, HDR + 16 * SPAN);
    assert_eq!(s.commit_calls, 2);
    check_pages(&h, &hp);
    assert!(hp.is_committed(p, SPAN));
    unsafe { h.deallocate(p, l) };
    check_pages(&h, &hp);
}

/// 64 KiB objects take one span each: filling a segment costs one header
/// commit plus ceil(63 / 16) batched span commits.
#[test]
fn commit_ahead_batching() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l = lay(K64, 1);
    let c64 = class_index(K64, 1).unwrap();
    assert_eq!((RUN_SPANS[c64], CAPACITY[c64]), (1, 1));
    let mut ps = Vec::new();
    for i in 0..63 {
        ps.push(alloc(&h, l));
        let want_commits = 1 + i / 16 + 1;
        assert_eq!(h.stats().commit_calls, want_commits, "after {}", i + 1);
        check_pages(&h, &hp);
    }
    assert_eq!(hp.calls().commit, 5);
    assert_eq!(h.stats().segments, 1);
    // Segment full: the next one costs a reserve and two commits.
    ps.push(alloc(&h, l));
    let c = hp.calls();
    assert_eq!((c.reserve, c.commit), (2, 7));
    check_pages(&h, &hp);
    // Spans are handed out in address order within a segment.
    for w in ps[..63].windows(2) {
        assert_eq!(w[1].as_ptr() as usize - w[0].as_ptr() as usize, SPAN);
    }
    for p in ps {
        unsafe { h.deallocate(p, l) };
        check_pages(&h, &hp);
    }
}

#[test]
fn implicit_mode_never_commits() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..70).map(|_| alloc(&h, l)).collect();
    assert_eq!(hp.calls().commit, 0);
    let s = h.stats();
    assert_eq!(s.commit_calls, 0);
    assert_eq!(s.committed, 2 * HDR + 70 * SPAN);
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
    check_pages(&h, &hp);
}

/// Above the keep budget the heap decommits down to half of it: queued
/// spans first (the oldest one's segment, in address order, one syscall
/// per contiguous range), and cached runs, oldest first, only when the
/// queued spans are not enough.
#[test]
fn keep_budget_decommits_queued_then_cached_down_to_half() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(2, 1, 1));
    let l = lay(K64, 1);
    // Spans 1..=6, one object each.
    let ps: Vec<_> = (0..6).map(|_| alloc(&h, l)).collect();
    assert_eq!(h.stats().commit_calls, 7);
    unsafe {
        h.deallocate(ps[0], l); // cached (class had none)
        h.deallocate(ps[1], l); // queued
    }
    assert_eq!(h.stats().decommit_calls, 0);
    assert_eq!(h.inner.cached_spans(), 1);
    unsafe { h.deallocate(ps[2], l) };
    // Three held, keep 2, target 1: the queued spans 2 and 3 go, in one
    // call; the cached run (span 1) stays.
    assert_eq!(h.stats().decommit_calls, 1);
    assert_eq!(h.inner.cached_spans(), 1);
    assert!(hp.is_committed(ps[0], SPAN));
    assert!(!hp.is_committed(ps[1], SPAN) && !hp.is_committed(ps[2], SPAN));
    check_pages(&h, &hp);
    // Span 4 is queued: two held, no call.
    unsafe { h.deallocate(ps[3], l) };
    assert_eq!(h.stats().decommit_calls, 1);
    // Reuse takes the cached run (no commit call, no new run).
    let (before, built) = (h.stats().commit_calls, h.inner.runs_built());
    let q = alloc(&h, l);
    assert_eq!(q, ps[0]);
    assert_eq!(h.stats().commit_calls, before);
    assert_eq!(h.inner.runs_built(), built);
    unsafe {
        h.deallocate(q, l); // cached again
        h.deallocate(ps[4], l); // queued: spans 4 and 5 queued, 1 cached
    }
    // Three held, target 1: queued spans 4 and 5, one call; span 1 stays.
    assert_eq!(h.stats().decommit_calls, 2);
    assert!(!hp.is_committed(ps[3], SPAN) && !hp.is_committed(ps[4], SPAN));
    assert!(hp.is_committed(ps[0], SPAN));
    check_pages(&h, &hp);
    unsafe { h.deallocate(ps[5], l) }; // queued: two held, no call
    assert_eq!(h.stats().decommit_calls, 2);
    check_pages(&h, &hp);
    // Class C (16 B) takes the committed span 6 and caches it when freed;
    // class D (32 B) commits span 2 and caches it: three cached runs,
    // nothing queued, three held.
    let (c, d) = (lay(16, 1), lay(32, 1));
    let pc = alloc(&h, c);
    assert_eq!(pc, ps[5]);
    unsafe { h.deallocate(pc, c) };
    assert_eq!(h.stats().decommit_calls, 2);
    let pd = alloc(&h, d);
    assert_eq!(pd, ps[1]);
    unsafe { h.deallocate(pd, d) };
    // Target 1 and nothing queued: the oldest cached runs go, A's (span 1)
    // then C's (span 6), one call each; D's, the youngest, stays.
    let s = h.stats();
    assert_eq!(s.decommit_calls, 4);
    assert_eq!(h.inner.cached_spans(), 1);
    assert!(!hp.is_committed(ps[0], SPAN) && !hp.is_committed(ps[5], SPAN));
    assert!(hp.is_committed(ps[1], SPAN));
    assert_eq!((s.segments, s.committed), (1, HDR + SPAN));
    check_pages(&h, &hp);
}

/// A multi-span run retires as one contiguous decommit.
#[test]
fn retired_run_decommits_in_one_call() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 1, 1));
    let l = lay(40 << 10, 1);
    let c = class_index(40 << 10, 1).unwrap();
    assert_eq!(RUN_SPANS[c], 2);
    let p = alloc(&h, l);
    assert_eq!(h.stats().committed, HDR + 2 * SPAN);
    unsafe { h.deallocate(p, l) };
    let s = h.stats();
    assert_eq!(s.decommit_calls, 1);
    assert_eq!(s.committed, HDR);
    // Empty but kept (keep_empty_segments = 1).
    assert_eq!((s.segments, s.release_calls), (1, 0));
    check_pages(&h, &hp);
}

/// Prefetched spans of a segment that empties are queued too, so the
/// whole segment decommits (one call: the evicted cached run is queued
/// after them and the queued pass merges the contiguous range) and, past
/// the empty-segment budget, is released.
#[test]
fn empty_segment_is_released_past_budget() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 0, 16));
    let l = lay(100, 1);
    let p = alloc(&h, l);
    assert_eq!(h.stats().committed, HDR + 16 * SPAN);
    unsafe { h.deallocate(p, l) };
    let s = h.stats();
    assert_eq!((s.decommit_calls, s.release_calls), (1, 1));
    assert_eq!((s.segments, s.reserved, s.committed), (0, 0, 0));
    assert_eq!(hp.live_reservations(), 0);
    // And the heap starts over.
    let p = alloc(&h, l);
    assert_eq!(h.stats().segments, 1);
    unsafe { h.deallocate(p, l) };
}

#[test]
fn keep_empty_segments_budget() {
    let hp = HeapPages::new();
    let h = SpanHeap::with_config(&hp, cfg(0, 1, 1));
    let l = lay(K64, 1);
    // Three full segments.
    let ps: Vec<_> = (0..3 * 63).map(|_| alloc(&h, l)).collect();
    assert_eq!(h.stats().segments, 3);
    for p in &ps {
        unsafe { h.deallocate(*p, l) };
    }
    let s = h.stats();
    // Implicit mode: decommit still happens (MADV_DONTNEED), one span at a
    // time here since frees alternate with decommits.
    assert_eq!(s.decommit_calls, 3 * 63);
    assert_eq!((s.segments, s.release_calls), (1, 2));
    assert_eq!(s.committed, HDR);
    check_pages(&h, &hp);
}

/// A store flipping between 0 and 1 objects reuses one committed span with
/// no syscalls.
#[test]
fn flip_zero_one_is_syscall_free() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l = lay(48, 16);
    let p = alloc(&h, l);
    unsafe { h.deallocate(p, l) };
    let calls = hp.calls();
    let stats = h.stats();
    for _ in 0..100 {
        let q = alloc(&h, l);
        assert_eq!(q, p);
        unsafe { h.deallocate(q, l) };
    }
    assert_eq!(hp.calls(), calls);
    assert_eq!(h.stats(), stats);
}

/// The class's cached run is reused first; then spans are reused in
/// segment creation order, not FIFO order.
#[test]
fn reuse_in_segment_creation_order() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..70).map(|_| alloc(&h, l)).collect();
    unsafe {
        h.deallocate(ps[20], l); // segment 1: the class's cached run
        h.deallocate(ps[66], l); // segment 2
        h.deallocate(ps[10], l); // segment 1
    }
    assert_eq!(alloc(&h, l), ps[20]);
    assert_eq!(alloc(&h, l), ps[10]);
    assert_eq!(alloc(&h, l), ps[66]);
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
}

/// A committed free span in a later segment wins over a decommitted one in
/// an earlier segment (run search step 1 before step 2, design §4.1): no
/// commit call. Pins the one-scan search to the old two-pass order.
#[test]
fn committed_span_in_later_segment_beats_free_span_in_earlier() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(2, 4, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..2 * 63).map(|_| alloc(&h, l)).collect();
    assert_eq!(h.stats().segments, 2);
    unsafe {
        h.deallocate(ps[0], l); // segment 1, span 1: cached
        h.deallocate(ps[1], l); // segment 1, span 2: queued
        h.deallocate(ps[2], l); // segment 1, span 3: queued; over budget
    }
    // Target 1: the two queued spans go in one call; the cached run stays.
    assert_eq!(h.stats().decommit_calls, 1);
    unsafe { h.deallocate(ps[63], l) }; // segment 2: queued, two held
    assert_eq!(h.stats().decommit_calls, 1);
    let before = h.stats().commit_calls;
    // The cached run, then segment 2's committed span, with no commit.
    assert_eq!(alloc(&h, l), ps[0]);
    assert_eq!(alloc(&h, l), ps[63]);
    assert_eq!(h.stats().commit_calls, before);
    // Only decommitted spans are left: they are committed again.
    assert_eq!(alloc(&h, l), ps[1]);
    assert_eq!(h.stats().commit_calls, before + 1);
    assert_eq!(alloc(&h, l), ps[2]);
    assert_eq!(h.stats().commit_calls, before + 2);
    check_pages(&h, &hp);
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
    check_pages(&h, &hp);
}

/// Releasing a segment from the middle, then the front, of the segment
/// table keeps placement in creation order (as when releases renumbered a
/// `slot` in every later header), and rewrites no header: every live
/// segment keeps the `seq` it was created with, and a new segment gets the
/// next one and goes after them. (Debug builds: the table check in the run
/// search passes.)
#[test]
fn release_keeps_creation_order_without_renumbering() {
    use super::segment::{seg_of, SegmentHeader};
    fn seq(p: NonNull<u8>) -> u64 {
        let seg: *mut SegmentHeader = seg_of(p.as_ptr());
        unsafe { (*seg).seq }
    }
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 0, 1));
    let l = lay(K64, 1);
    let mut ps: Vec<_> = (0..4 * 63).map(|_| alloc(&h, l)).collect();
    assert_eq!(h.stats().segments, 4);
    let seqs = |ps: &[NonNull<u8>]| ps.chunks(63).map(|c| seq(c[0])).collect::<Vec<_>>();
    assert_eq!(seqs(&ps), [0, 1, 2, 3]);
    // Empty segment 2 (the middle): released.
    for p in ps.drain(63..126) {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!((h.stats().segments, h.stats().release_calls), (3, 1));
    assert_eq!(seqs(&ps), [0, 2, 3]);
    h.inner.check_invariants(true);
    // ps: seg 1 = 0..63, seg 3 = 63..126, seg 4 = 126..189.
    unsafe {
        h.deallocate(ps[150], l); // segment 4
        h.deallocate(ps[100], l); // segment 3
        h.deallocate(ps[5], l); // segment 1
    }
    assert_eq!(alloc(&h, l), ps[5]);
    assert_eq!(alloc(&h, l), ps[100]);
    assert_eq!(alloc(&h, l), ps[150]);
    // Empty segment 1 (the front): released.
    for p in ps.drain(0..63) {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!((h.stats().segments, h.stats().release_calls), (2, 2));
    assert_eq!(seqs(&ps), [2, 3]);
    h.inner.check_invariants(true);
    unsafe {
        h.deallocate(ps[100], l); // segment 4
        h.deallocate(ps[10], l); // segment 3
    }
    assert_eq!(alloc(&h, l), ps[10]);
    assert_eq!(alloc(&h, l), ps[100]);
    // Both full: a new segment, seq 4, placed after them.
    ps.extend((0..63).map(|_| alloc(&h, l)));
    assert_eq!(seqs(&ps), [2, 3, 4]);
    unsafe {
        h.deallocate(ps[130], l); // segment 5
        h.deallocate(ps[70], l); // segment 4
        h.deallocate(ps[20], l); // segment 3
    }
    assert_eq!(alloc(&h, l), ps[20]);
    assert_eq!(alloc(&h, l), ps[70]);
    assert_eq!(alloc(&h, l), ps[130]);
    // Empty segment 4 (the middle again): released; 3 still precedes 5.
    for p in ps.drain(63..126) {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!(seqs(&ps), [2, 4]);
    unsafe {
        h.deallocate(ps[100], l); // segment 5
        h.deallocate(ps[30], l); // segment 3
    }
    assert_eq!(alloc(&h, l), ps[30]);
    assert_eq!(alloc(&h, l), ps[100]);
    h.inner.check_invariants(true);
    check_pages(&h, &hp);
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!(h.stats().segments, 0);
    assert_eq!(hp.live_reservations(), 0);
    // A fresh segment starts the table over, with the next seq.
    let p = alloc(&h, l);
    assert_eq!((h.stats().segments, seq(p)), (1, 5));
    unsafe { h.deallocate(p, l) };
}

/// Free list is LIFO; carving is lazy and in address order; a full run
/// leaves the non-full list and a fresh run starts; a full run that
/// regains free objects goes to the back of the list (design §12).
#[test]
fn run_fill_and_free_list() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(16, 1);
    let n = CAPACITY[0] as usize;
    let ps: Vec<_> = (0..n).map(|_| alloc(&h, l)).collect();
    for (i, p) in ps.iter().enumerate() {
        assert_eq!(p.as_ptr() as usize - ps[0].as_ptr() as usize, 16 * i);
    }
    assert_eq!(ps[0].as_ptr() as usize % SPAN, 0);
    // Next object comes from a new run (span 2).
    let extra = alloc(&h, l);
    assert_eq!(extra.as_ptr() as usize, ps[0].as_ptr() as usize + SPAN);
    unsafe {
        h.deallocate(ps[7], l);
        h.deallocate(ps[3], l);
    }
    // The run that regained free objects waits behind the head run
    // (`extra`'s), which keeps serving until it is full.
    let rest: Vec<_> = (1..n).map(|_| alloc(&h, l)).collect();
    for (i, p) in rest.iter().enumerate() {
        assert_eq!(p.as_ptr() as usize, extra.as_ptr() as usize + 16 * (i + 1));
    }
    // Then the first run again, LIFO inside it.
    assert_eq!(alloc(&h, l), ps[3]);
    assert_eq!(alloc(&h, l), ps[7]);
    h.inner.check_invariants(true);
    unsafe { h.deallocate(extra, l) };
    for p in rest.into_iter().chain(ps) {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!(h.stats().in_use, 0);
}

/// The free list links objects by their offset in the segment (design
/// §12): objects in a run's continuation spans and in the segment's last
/// span (offsets up to just under `SEG`) come back exactly, LIFO inside a
/// run, and the free writes only the 4-byte link into the object.
#[test]
fn free_list_offsets_cover_continuation_and_last_spans() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    // 40 KiB: 2-span runs of 3 objects; object 2 starts in the second span.
    let l = lay(40 << 10, 8);
    let c = class_index(40 << 10, 8).unwrap();
    assert_eq!((RUN_SPANS[c], CAPACITY[c]), (2, 3));
    let a: Vec<_> = (0..3).map(|_| alloc(&h, l)).collect();
    let b: Vec<_> = (0..3).map(|_| alloc(&h, l)).collect();
    assert_eq!(a[2].as_ptr().addr() - a[0].as_ptr().addr(), 80 << 10);
    // Two of A's three objects (freeing all three would empty the run).
    for p in [a[2], a[0]] {
        unsafe { p.as_ptr().write_bytes(0xAB, 64) };
        unsafe { h.deallocate(p, l) };
        // Only the link (the first 4 bytes) was written.
        assert!((4..64).all(|i| unsafe { p.as_ptr().add(i).read() } == 0xAB));
    }
    h.inner.check_invariants(true);
    assert_eq!(alloc(&h, l), a[0]);
    assert_eq!(alloc(&h, l), a[2]);
    // 32 KiB: 1-span runs of 2 objects; they fill the rest of the segment,
    // the last run in its last span.
    let l2 = lay(32 << 10, 8);
    let c2 = class_index(32 << 10, 8).unwrap();
    assert_eq!((RUN_SPANS[c2], CAPACITY[c2]), (1, 2));
    let runs = 63 - 2 * 2; // data spans left after the two 40 KiB runs
    let q: Vec<_> = (0..2 * runs).map(|_| alloc(&h, l2)).collect();
    assert_eq!((q[2 * runs - 1].as_ptr().addr() & (SEG - 1)) / SPAN, 63);
    assert_eq!(h.stats().segments, 1);
    // Free the second object of every run, last run first: the runs go
    // back on the list in that order, and come back in it.
    let freed: Vec<_> = q.iter().skip(1).step_by(2).rev().copied().collect();
    for &p in &freed {
        unsafe { h.deallocate(p, l2) };
    }
    h.inner.check_invariants(true);
    for &p in &freed {
        assert_eq!(alloc(&h, l2), p);
    }
    h.inner.check_invariants(true);
    for p in q {
        unsafe { h.deallocate(p, l2) };
    }
    for p in a.into_iter().chain(b) {
        unsafe { h.deallocate(p, l) };
    }
    h.inner.check_invariants(true);
    assert_eq!(h.stats().in_use, 0);
}

#[test]
fn alignment_of_every_class_and_align() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let mut align = 1;
    while align <= SPAN {
        for size in [1, 17, 100, 1000, 3000, 50_000, 300_000] {
            let l = lay(size, align);
            let a = alloc(&h, l);
            let b = alloc(&h, l);
            for p in [a, b] {
                assert_eq!(p.as_ptr() as usize % align, 0, "size {size} align {align}");
            }
            unsafe {
                h.deallocate(a, l);
                h.deallocate(b, l);
            }
        }
        align <<= 1;
    }
    assert_eq!(h.stats().in_use, 0);
}

#[test]
fn unserved_requests_fail_cleanly() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    for l in [lay(16, SEG), lay(3 << 20, 2 * SEG)] {
        assert_eq!(h.allocate(l), Err(AllocError));
        assert_eq!(SpanHeap::<&HeapPages>::class_size(l), None);
    }
    assert_eq!(h.stats(), SpanHeapStats::default());
    assert_eq!(hp.calls(), PageCalls::default());
}

#[test]
fn page_size_above_span_fails_every_allocation() {
    let hp = HeapPages::with_page_size(2 * SPAN);
    let h = SpanHeap::new(&hp);
    assert_eq!(h.allocate(lay(16, 1)), Err(AllocError));
    assert_eq!(hp.calls(), PageCalls::default());
}

#[test]
fn header_rounds_to_page_size() {
    let hp = HeapPages::with_page_size(16 << 10).explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(16, 1, 1));
    let l = lay(16, 1);
    let p = alloc(&h, l);
    assert_eq!(h.stats().committed, (16 << 10) + SPAN);
    check_pages(&h, &hp);
    unsafe { h.deallocate(p, l) };
}

#[test]
fn class_size_equals_in_use_delta() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let mut live = Vec::new();
    for (i, size) in [
        1usize,
        16,
        17,
        33,
        255,
        1024,
        1025,
        4096,
        5000,
        65_537,
        1 << 20,
    ]
    .into_iter()
    .enumerate()
    {
        let l = lay(size, 1 << (i % 8));
        let before = h.stats().in_use;
        let p = h.allocate(l).unwrap();
        let cs = SpanHeap::<&HeapPages>::class_size(l).unwrap();
        assert_eq!(h.stats().in_use - before, cs);
        assert_eq!(p.len(), cs);
        assert_eq!(unsafe { h.usable_size(p.cast(), l) }, Some(cs));
        live.push((p.cast::<u8>(), l));
    }
    for (p, l) in live {
        let before = h.stats().in_use;
        unsafe { h.deallocate(p, l) };
        assert_eq!(
            before - h.stats().in_use,
            SpanHeap::<&HeapPages>::class_size(l).unwrap()
        );
    }
}

#[test]
fn ids_and_owner_id() {
    let hp = HeapPages::new();
    let a = SpanHeap::new(&hp);
    let b = SpanHeap::new(&hp);
    assert!(a.id() >= 1);
    assert!(b.id() > a.id());
    assert_eq!(a.clone().id(), a.id());
    let l = lay(64, 8);
    let pa = alloc(&a, l);
    let pb = alloc(&b, l);
    unsafe {
        assert_eq!(SpanHeap::<&HeapPages>::owner_id(pa), a.id());
        assert_eq!(SpanHeap::<&HeapPages>::owner_id(pb), b.id());
        // Interior pointers of the object map to the same heap.
        let inner = NonNull::new_unchecked(pa.as_ptr().add(63));
        assert_eq!(SpanHeap::<&HeapPages>::owner_id(inner), a.id());
        a.deallocate(pa, l);
        b.deallocate(pb, l);
    }
}

/// `deallocate_unowned` needs no handle; a clone frees a block of the
/// original.
#[test]
fn free_without_handle_and_through_clone() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(200, 8);
    let p = alloc(&h, l);
    let q = alloc(&h, l);
    unsafe { SpanHeap::<&HeapPages>::deallocate_unowned(p, l) };
    let c = h.clone();
    unsafe { c.deallocate(q, l) };
    assert_eq!(h.stats().in_use, 0);
}

fn fill(p: NonNull<u8>, n: usize, v: u8) {
    unsafe { core::ptr::write_bytes(p.as_ptr(), v, n) };
}

/// Every byte of the first `n` is `v`. Under Miri, past 4 KiB, a sample:
/// every 251st byte and the last (a byte-wise sweep of MiBs is minutes).
fn check(p: NonNull<u8>, n: usize, v: u8) {
    let s = unsafe { core::slice::from_raw_parts(p.as_ptr(), n) };
    if cfg!(miri) && n > 4096 {
        assert!(s.iter().step_by(251).all(|&b| b == v) && s[n - 1] == v);
    } else {
        assert!(s.iter().all(|&b| b == v));
    }
}

#[test]
fn grow_and_shrink() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l100 = lay(100, 8);
    let p = alloc(&h, l100);
    fill(p, 100, 0xA1);
    // Same class (112): in place, only `requested` changes.
    let l110 = lay(110, 8);
    let g = unsafe { h.grow(p, l100, l110) }.unwrap();
    assert_eq!(g.cast::<u8>(), p);
    assert_eq!((h.stats().in_use, h.stats().requested), (112, 110));
    // Another class: moves, contents kept.
    let l500 = lay(500, 8);
    let g = unsafe { h.grow(p, l110, l500) }.unwrap().cast::<u8>();
    assert_ne!(g, p);
    check(g, 100, 0xA1);
    assert_eq!((h.stats().in_use, h.stats().requested), (512, 500));
    // A refused grow (here: the LARGE reservation) leaves the block intact.
    let before = h.stats();
    hp.fail_reserve_after(Some(0));
    assert!(unsafe { h.grow(g, l500, lay(2 << 20, 8)) }.is_err());
    hp.fail_reserve_after(None);
    assert_eq!(h.stats(), before);
    check(g, 100, 0xA1);
    // Shrink within the class: in place.
    let l450 = lay(450, 8);
    let s = unsafe { h.shrink(g, l500, l450) }.unwrap().cast::<u8>();
    assert_eq!(s, g);
    // Shrink to another class: moves, prefix kept.
    let l20 = lay(20, 8);
    let t = unsafe { h.shrink(s, l450, l20) }.unwrap().cast::<u8>();
    assert_ne!(t, s);
    check(t, 20, 0xA1);
    assert_eq!((h.stats().in_use, h.stats().requested), (32, 20));
    unsafe { h.deallocate(t, l20) };
    assert_eq!(h.stats().in_use, 0);
}

/// Every `PageSource` failure on the allocation path is an `AllocError`
/// with the heap unchanged, and the heap works once the source recovers.
#[test]
fn reserve_failure() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    hp.fail_reserve_after(Some(0));
    assert_eq!(h.allocate(lay(16, 1)), Err(AllocError));
    assert_eq!(h.stats(), SpanHeapStats::default());
    hp.fail_reserve_after(None);
    let p = alloc(&h, lay(16, 1));
    unsafe { h.deallocate(p, lay(16, 1)) };
}

#[test]
fn commit_failures() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l = lay(K64, 1);
    // Header commit refused: the reservation is released again.
    hp.fail_commit_after(Some(0));
    assert_eq!(h.allocate(l), Err(AllocError));
    assert_eq!(h.stats(), SpanHeapStats::default());
    assert_eq!(hp.live_reservations(), 0);
    // Run commit refused (header committed): released again. The source
    // saw a successful header commit and a successful cleanup release;
    // neither is counted (a failed allocation leaves `stats()` unchanged).
    hp.fail_commit_after(Some(1));
    let calls = hp.calls();
    assert_eq!(h.allocate(l), Err(AllocError));
    assert_eq!(h.stats(), SpanHeapStats::default());
    assert_eq!(hp.live_reservations(), 0);
    assert_eq!(hp.calls().release, calls.release + 1);
    assert_eq!(hp.committed_bytes(), Some(0));
    hp.fail_commit_after(None);
    // Use up the 16 committed-ahead spans.
    let ps: Vec<_> = (0..16).map(|_| alloc(&h, l)).collect();
    let before = h.stats();
    hp.fail_commit_after(Some(0));
    assert_eq!(h.allocate(l), Err(AllocError));
    assert_eq!(h.stats(), before);
    check_pages(&h, &hp);
    hp.fail_commit_after(None);
    let q = alloc(&h, l);
    for p in ps.into_iter().chain([q]) {
        unsafe { h.deallocate(p, l) };
    }
    check_pages(&h, &hp);
}

/// A source refusing commits longer than `max` bytes.
struct LimitCommit<'a> {
    inner: &'a HeapPages,
    max: Cell<usize>,
}

unsafe impl PageSource for LimitCommit<'_> {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        self.inner.reserve(len, align)
    }
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        if len > self.max.get() {
            return Err(AllocError);
        }
        unsafe { self.inner.commit(ptr, len) }
    }
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        unsafe { self.inner.decommit(ptr, len) }
    }
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        unsafe { self.inner.release(ptr, len) }
    }
    fn commit_is_implicit(&self) -> bool {
        self.inner.commit_is_implicit()
    }
    unsafe fn advise(&self, ptr: NonNull<u8>, len: usize, hint: PageHint) {
        unsafe { self.inner.advise(ptr, len, hint) }
    }
}

/// A refused commit-ahead falls back to committing just the run.
#[test]
fn commit_ahead_falls_back_to_exact_run() {
    let hp = HeapPages::new().explicit_commit();
    let src = LimitCommit {
        inner: &hp,
        max: Cell::new(2 * SPAN),
    };
    let h = SpanHeap::new(&src);
    let l = lay(K64, 1);
    let p = alloc(&h, l);
    let s = h.stats();
    assert_eq!((s.committed, s.commit_calls), (HDR + SPAN, 2));
    assert_eq!(hp.committed_bytes(), Some(s.committed));
    // A 16-span run (1 MiB class) cannot be committed at all.
    src.max.set(SPAN);
    let before = h.stats();
    assert_eq!(h.allocate(lay(1 << 20, 1)), Err(AllocError));
    assert_eq!(h.stats(), before);
    unsafe { h.deallocate(p, l) };
}

#[cfg(feature = "std")]
fn catch<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
}

/// A refused decommit: counted in `os_failures`, the spans stay committed
/// and reusable, a debug assertion fires.
#[cfg(feature = "std")]
#[test]
fn decommit_refused() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 1, 1));
    let l = lay(K64, 1);
    let p = alloc(&h, l);
    let q = alloc(&h, l);
    hp.fail_decommit_after(Some(0));
    let r = catch(|| unsafe { h.deallocate(p, l) });
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    let s = h.stats();
    assert_eq!((s.os_failures, s.decommit_calls), (1, 0));
    assert_eq!(s.committed, HDR + 2 * SPAN);
    check_pages(&h, &hp);
    hp.fail_decommit_after(None);
    // Reused without a commit.
    let before = h.stats().commit_calls;
    assert_eq!(alloc(&h, l), p);
    assert_eq!(h.stats().commit_calls, before);
    unsafe {
        h.deallocate(p, l);
        h.deallocate(q, l);
    }
    check_pages(&h, &hp);
}

/// A refused release: counted, the segment stays reserved and usable.
#[cfg(feature = "std")]
#[test]
fn release_refused() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 0, 1));
    let l = lay(K64, 1);
    let p = alloc(&h, l);
    hp.fail_release_after(Some(0));
    let r = catch(|| unsafe { h.deallocate(p, l) });
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    let s = h.stats();
    assert_eq!((s.os_failures, s.release_calls), (1, 0));
    assert_eq!((s.segments, s.reserved, s.committed), (1, SEG, HDR));
    check_pages(&h, &hp);
    hp.fail_release_after(None);
    let p = alloc(&h, l);
    assert_eq!(h.stats().segments, 1);
    unsafe { h.deallocate(p, l) };
    // Two empty segments are not possible here; this one is released now.
    let s = h.stats();
    assert_eq!((s.segments, s.release_calls), (0, 1));
    assert_eq!(hp.live_reservations(), 0);
}

#[cfg(all(feature = "std", debug_assertions))]
#[test]
fn drop_with_live_objects_panics_and_still_releases() {
    let hp = HeapPages::new();
    let r = catch(|| {
        let h = SpanHeap::new(&hp);
        let _leak = alloc(&h, lay(64, 8));
        drop(h);
    });
    let msg = r.unwrap_err();
    let msg = msg.downcast_ref::<std::string::String>().unwrap();
    assert!(msg.contains("live objects"), "{msg}");
    assert_eq!(hp.live_reservations(), 0);
}

#[cfg(feature = "std")]
#[test]
fn drop_with_live_objects_while_panicking_does_not_abort() {
    let hp = HeapPages::new();
    let r = catch(|| {
        let h = SpanHeap::new(&hp);
        let _leak = alloc(&h, lay(64, 8));
        panic!("outer");
    });
    let msg = r.unwrap_err();
    assert_eq!(msg.downcast_ref::<&str>(), Some(&"outer"));
    assert_eq!(hp.live_reservations(), 0);
}

/// A source whose first `release` is refused; later ones go through.
struct RefuseFirstRelease<'a> {
    inner: &'a HeapPages,
    refused: Cell<bool>,
}

unsafe impl PageSource for RefuseFirstRelease<'_> {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        self.inner.reserve(len, align)
    }
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        unsafe { self.inner.commit(ptr, len) }
    }
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        unsafe { self.inner.decommit(ptr, len) }
    }
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        if !self.refused.replace(true) {
            return false;
        }
        unsafe { self.inner.release(ptr, len) }
    }
    fn commit_is_implicit(&self) -> bool {
        self.inner.commit_is_implicit()
    }
}

/// Dropping the heap tries every segment even when one release is refused
/// (the debug assertion fires only after the loop).
#[cfg(feature = "std")]
#[test]
fn drop_releases_every_segment_despite_a_refusal() {
    let hp = HeapPages::new();
    let src = RefuseFirstRelease {
        inner: &hp,
        refused: Cell::new(false),
    };
    let l = lay(K64, 1);
    let r = catch(|| {
        let h = SpanHeap::new(&src);
        // Two segments.
        let ps: Vec<_> = (0..64).map(|_| alloc(&h, l)).collect();
        assert_eq!(h.stats().segments, 2);
        for p in ps {
            unsafe { h.deallocate(p, l) };
        }
        assert_eq!(h.stats().segments, 2);
        drop(h);
    });
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    // Only the refused one is left (`HeapPages` frees it on drop).
    assert_eq!(hp.live_reservations(), 1);
}

/// A pointer inside an object (not its start) is caught in debug builds by
/// the free path's own check, before the reciprocal index (exact only for
/// object starts) is computed. 7/4 · 512 KiB objects: the last 16 bytes of
/// object 0 map to index 1 under the reciprocal.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "not an object start")]
fn interior_pointer_free_is_caught_in_debug() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let size = 7 << 17;
    let l = lay(size, 1);
    assert_eq!(SpanHeap::<&HeapPages>::class_size(l), Some(size));
    let p = alloc(&h, l);
    unsafe { h.deallocate(NonNull::new_unchecked(p.as_ptr().add(size - 16)), l) };
}

/// A freed object's link (its segment offset, design §12) that is not an
/// object start of the run's carved objects is caught in debug builds by
/// the allocation that pops it, before the free list changes: a link into
/// the middle of an object, past the bump cursor, below the run (the
/// header span) or outside the segment.
#[cfg(all(debug_assertions, feature = "std"))]
#[test]
fn corrupt_free_link_is_caught_in_debug() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(64, 8);
    let a = alloc(&h, l);
    let b = alloc(&h, l);
    let c = alloc(&h, l);
    let off = |p: NonNull<u8>| (p.as_ptr().addr() & (SEG - 1)) as u32;
    unsafe { h.deallocate(b, l) };
    let link = b.as_ptr().cast::<u32>();
    assert_eq!(unsafe { link.read() }, 0);
    for bad in [
        off(a) + 8,
        off(c) + 64,
        off(a) + 64 * 100,
        16,
        SEG as u32,
        u32::MAX,
    ] {
        unsafe { link.write(bad) };
        let r = catch(|| h.allocate(l));
        let msg = r.unwrap_err();
        let msg = msg.downcast_ref::<&str>().copied().unwrap_or_default();
        assert!(msg.contains("corrupt free list"), "{bad:#x}: {msg}");
    }
    // Each panic came before any change: with the link restored, the list
    // is intact.
    unsafe { link.write(0) };
    h.inner.check_invariants(true);
    assert_eq!(h.stats().in_use, 2 * 64);
    assert_eq!(alloc(&h, l), b);
    let d = alloc(&h, l);
    assert_eq!(d.as_ptr().addr(), c.as_ptr().addr() + 64);
    for p in [a, b, c, d] {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!(h.stats().in_use, 0);
}

/// Only the last handle checks for live objects.
#[test]
fn dropping_a_clone_is_fine() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(64, 8);
    let p = alloc(&h, l);
    drop(h.clone());
    unsafe { h.deallocate(p, l) };
}

#[cfg(not(debug_assertions))]
#[test]
fn release_build_drop_with_live_objects_releases() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let _leak = alloc(&h, lay(64, 8));
    drop(h);
    assert_eq!(hp.live_reservations(), 0);
}

#[test]
fn no_huge_pages_flag_controls_advise() {
    let hp = HeapPages::new();
    let h = SpanHeap::with_config(
        &hp,
        SpanHeapConfig {
            no_huge_pages: false,
            ..SpanHeapConfig::default()
        },
    );
    let p = alloc(&h, lay(16, 1));
    assert_eq!(hp.calls().advise, 0);
    unsafe { h.deallocate(p, lay(16, 1)) };
    assert!(SpanHeapConfig::default().no_huge_pages);
}

#[test]
fn every_class_round_trips() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    for &size in CLASS_SIZE.iter() {
        let l = lay(size as usize, 1);
        let p = alloc(&h, l);
        fill(p, size as usize, 0x5A);
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!(h.stats().in_use, 0);
}

/// A page source that breaks `PageSource` safety clause 6: its `commit`
/// allocates from the heap that is calling it. Without the guard this handed
/// the same block to the inner and the outer call (found in review).
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "re-entered from inside its PageSource")]
fn reentrant_page_source_is_caught_in_debug() {
    use alloc::rc::Rc;
    use core::cell::RefCell;

    type Slot = Rc<RefCell<Option<SpanHeap<Reentrant>>>>;
    struct Reentrant {
        inner: HeapPages,
        heap: Slot,
    }
    // SAFETY: forwards to `HeapPages` except for the deliberate clause-6
    // violation this test exists to catch.
    unsafe impl PageSource for Reentrant {
        fn page_size(&self) -> usize {
            self.inner.page_size()
        }
        fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
            self.inner.reserve(len, align)
        }
        unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
            // Take the handle out first so the heap is not kept alive by a cycle.
            if let Some(h) = self.heap.borrow_mut().take() {
                let _ = h.allocate(lay(16, 8));
            }
            // SAFETY: forwarded.
            unsafe { self.inner.commit(ptr, len) }
        }
        unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
            // SAFETY: forwarded.
            unsafe { self.inner.decommit(ptr, len) }
        }
        unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
            // SAFETY: forwarded.
            unsafe { self.inner.release(ptr, len) }
        }
        fn commit_is_implicit(&self) -> bool {
            self.inner.commit_is_implicit()
        }
    }

    let slot: Slot = Rc::new(RefCell::new(None));
    let heap = SpanHeap::new(Reentrant {
        inner: HeapPages::new().explicit_commit(),
        heap: slot.clone(),
    });
    *slot.borrow_mut() = Some(heap.clone());
    // The first allocation reserves a segment and commits it: re-entry.
    let _ = heap.allocate(lay(16, 8));
}

/// A source that panics in the named method (once), before forwarding.
struct PanicOnce<'a> {
    inner: &'a HeapPages,
    op: Cell<Option<&'static str>>,
}

impl PanicOnce<'_> {
    fn hit(&self, op: &'static str) {
        if self.op.get() == Some(op) {
            self.op.set(None);
            panic!("injected {op} panic");
        }
    }
}

// SAFETY: forwards to `HeapPages`, or panics before doing anything.
unsafe impl PageSource for PanicOnce<'_> {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        self.hit("reserve");
        self.inner.reserve(len, align)
    }
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        self.hit("commit");
        unsafe { self.inner.commit(ptr, len) }
    }
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        self.hit("decommit");
        unsafe { self.inner.decommit(ptr, len) }
    }
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        self.hit("release");
        unsafe { self.inner.release(ptr, len) }
    }
    fn commit_is_implicit(&self) -> bool {
        self.inner.commit_is_implicit()
    }
    unsafe fn advise(&self, ptr: NonNull<u8>, len: usize, hint: PageHint) {
        self.hit("advise");
        unsafe { self.inner.advise(ptr, len, hint) }
    }
}

/// A panic inside any `PageSource` method leaves the heap consistent and
/// usable: no debug re-entry flag stays set, a failed allocation leaves
/// `stats()` unchanged (a fresh reservation may leak, uncounted), and a
/// panic on the free path leaves the counters matching the source.
#[cfg(feature = "std")]
#[test]
fn panicking_page_source_leaves_heap_consistent() {
    let l = lay(K64, 1);
    for op in ["reserve", "commit", "advise"] {
        let hp = HeapPages::new().explicit_commit();
        let src = PanicOnce {
            inner: &hp,
            op: Cell::new(Some(op)),
        };
        let h = SpanHeap::new(&src);
        assert!(catch(|| h.allocate(l)).is_err(), "{op}");
        assert_eq!(h.stats(), SpanHeapStats::default(), "{op}");
        let p = alloc(&h, l);
        let s = h.stats();
        assert_eq!((s.segments, s.commit_calls), (1, 2), "{op}");
        // What the leaked reservation of the failed allocation holds.
        let leaked = if op == "advise" { HDR + 16 * SPAN } else { 0 };
        assert_eq!(hp.committed_bytes().unwrap() - s.committed, leaked, "{op}");
        unsafe { h.deallocate(p, l) };
    }
    // Free path: the free itself completed; the decommit / release did not.
    for op in ["decommit", "release"] {
        let hp = HeapPages::new().explicit_commit();
        let src = PanicOnce {
            inner: &hp,
            op: Cell::new(None),
        };
        let h = SpanHeap::with_config(&src, cfg(0, 0, 1));
        let p = alloc(&h, l);
        src.op.set(Some(op));
        assert!(catch(|| unsafe { h.deallocate(p, l) }).is_err(), "{op}");
        let s = h.stats();
        assert_eq!(s.in_use, 0, "{op}");
        assert_eq!(s.committed, hp.committed_bytes().unwrap(), "{op}");
        assert_eq!((s.segments, s.reserved), (1, SEG), "{op}");
        assert_eq!(s.segments, hp.live_reservations(), "{op}");
        // Usable again, and the next empty-out returns everything.
        let p = alloc(&h, l);
        unsafe { h.deallocate(p, l) };
        assert_eq!(h.stats().segments, 0, "{op}");
        assert_eq!(hp.live_reservations(), 0, "{op}");
    }
}

/// Design §10.8: spans whose decommit was refused in an already fully free
/// segment stay committed and keep the segment reserved; nothing re-queues
/// them until a run is placed there and retired again.
#[cfg(feature = "std")]
#[test]
fn refused_decommit_in_free_segment_waits_for_next_retire() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 0, 1));
    let l = lay(K64, 1);
    let p = alloc(&h, l);
    hp.fail_decommit_after(Some(0));
    let _ = catch(|| unsafe { h.deallocate(p, l) });
    hp.fail_decommit_after(None);
    // Still reserved and committed: the spans left the FIFO.
    let s = h.stats();
    assert_eq!((s.segments, s.committed, s.os_failures), (1, HDR + SPAN, 1));
    check_pages(&h, &hp);
    // A run placed in the span (no commit) and retired re-queues it.
    let q = alloc(&h, lay(16, 1));
    assert_eq!(h.stats().commit_calls, 2);
    unsafe { h.deallocate(q, lay(16, 1)) };
    let s = h.stats();
    assert_eq!((s.segments, s.committed, s.decommit_calls), (0, 0, 1));
    assert_eq!(hp.live_reservations(), 0);
}

// ----------------------------------------------------------------------
// Keep budget, decommit merging, cached runs, free-path class check
// ----------------------------------------------------------------------

/// The default keep budget is 64 spans (4 MiB): freeing a burst of up to
/// 4 MiB of runs makes no decommit, and one more span starts a pass that
/// returns half the budget plus one in one call.
#[test]
fn burst_up_to_4mib_makes_no_decommit() {
    assert_eq!(SpanHeapConfig::default().keep_committed_spans, 64);
    // Implicit commit: 64 one-span runs across two segments.
    for n in [64, 65] {
        let hp = HeapPages::new();
        let h = SpanHeap::new(&hp);
        let l = lay(K64, 1);
        let ps: Vec<_> = (0..n).map(|_| alloc(&h, l)).collect();
        for p in ps {
            unsafe { h.deallocate(p, l) };
        }
        let s = h.stats();
        if n == 64 {
            assert_eq!(s.decommit_calls, 0);
            assert_eq!(s.committed, 2 * HDR + 64 * SPAN);
        } else {
            // 65 held, target 32: the cached run (span 1) and the 32
            // queued spans after it, one call.
            assert_eq!(s.decommit_calls, 1);
            assert_eq!(s.committed, 2 * HDR + 32 * SPAN);
        }
        check_pages(&h, &hp);
    }
    // Explicit commit: one segment filled exactly (no prefetched spans).
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..63).map(|_| alloc(&h, l)).collect();
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
    let s = h.stats();
    assert_eq!((s.decommit_calls, s.committed), (0, HDR + 63 * SPAN));
    check_pages(&h, &hp);
    // Mixed 16..=1024 B objects, about 2 MiB, freed in a scattered order.
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut ps = Vec::new();
    while h.stats().in_use < (2 << 20) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let l = lay(16 + (x % 1009) as usize, 8);
        ps.push((alloc(&h, l), l));
    }
    while !ps.is_empty() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let (p, l) = ps.swap_remove((x % ps.len() as u64) as usize);
        unsafe { h.deallocate(p, l) };
    }
    assert!(h.stats().committed <= HDR + 64 * SPAN, "{:?}", h.stats());
    assert_eq!(h.stats().decommit_calls, 0);
    check_pages(&h, &hp);
}

/// Decommits are merged by address: runs freed newest-address first (the
/// FIFO order is the reverse of address order) go back nine spans per call
/// at keep 16, where retiring one span at a time used to cost one call
/// per retire.
#[test]
fn decommit_calls_merge_by_address() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(16, 1, 1));
    let l = lay(K64, 1);
    // Spans 1..=63; span 63 stays live so the segment never empties.
    let ps: Vec<_> = (0..63).map(|_| alloc(&h, l)).collect();
    for (n, i) in (0..62).rev().enumerate() {
        unsafe { h.deallocate(ps[i], l) };
        // Every ninth free from the 17th tips the budget (16 held + 1):
        // the cached run and the eight queued spans below it, one call.
        let passes = if n + 1 >= 17 { (n + 1 - 17) / 9 + 1 } else { 0 };
        assert_eq!(h.stats().decommit_calls, passes, "after {} frees", n + 1);
        check_pages(&h, &hp);
    }
    // 62 frees, 6 passes of 9 spans; 8 retired spans stay committed.
    let s = h.stats();
    assert_eq!(s.decommit_calls, 6);
    assert_eq!(s.committed, HDR + (1 + 8) * SPAN);
    unsafe { h.deallocate(ps[62], l) };
}

/// Queued spans of one segment are decommitted lowest address first, one
/// call per contiguous range.
#[test]
fn queued_spans_decommit_in_address_order() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(6, 1, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..12).map(|_| alloc(&h, l)).collect();
    unsafe {
        // Cache the class's run elsewhere first (span 12), so the frees
        // below are all queued.
        h.deallocate(ps[11], l);
        // Queued in this order: spans 8, 2, 7, 3, 9, 4.
        for i in [7, 1, 6, 2, 8, 3] {
            h.deallocate(ps[i], l);
        }
    }
    // 7 held, keep 6, target 3: the segment of the oldest queued span
    // (span 8) gives up its four lowest queued spans: 2..=4 in one call,
    // then 7 in another. Spans 8 and 9 stay queued, and the cached run
    // (span 12), queued spans being enough, stays.
    let s = h.stats();
    assert_eq!(s.decommit_calls, 2);
    assert!(hp.is_committed(ps[11], SPAN));
    for i in [1, 2, 3, 6] {
        assert!(!hp.is_committed(ps[i], SPAN), "span {}", i + 1);
    }
    for i in [7, 8] {
        assert!(hp.is_committed(ps[i], SPAN), "span {}", i + 1);
    }
    check_pages(&h, &hp);
    for i in [0, 4, 5, 9, 10] {
        unsafe { h.deallocate(ps[i], l) };
    }
    check_pages(&h, &hp);
}

/// One object allocated and freed again and again in a class with no
/// other live object: after the first cycle the class's cached run is
/// reused, so no run is built and no syscall is made, at the same
/// address every time (64 B, 64 KiB and the 16-span 1 MiB class).
#[test]
fn single_object_cycle_in_empty_class_is_free_after_warmup() {
    for size in [64, K64, 1 << 20] {
        let hp = HeapPages::new().explicit_commit();
        let h = SpanHeap::new(&hp);
        let l = lay(size, 8);
        let p = alloc(&h, l);
        unsafe { h.deallocate(p, l) };
        let (calls, stats, built) = (hp.calls(), h.stats(), h.inner.runs_built());
        assert_eq!(built, 1);
        for _ in 0..100 {
            let q = alloc(&h, l);
            assert_eq!(q, p, "size {size}");
            unsafe { h.deallocate(q, l) };
        }
        assert_eq!(hp.calls(), calls, "size {size}");
        assert_eq!(h.stats(), stats, "size {size}");
        assert_eq!(h.inner.runs_built(), built, "size {size}");
    }
}

/// Over budget, queued spans are decommitted before any cached run, even
/// cached runs older than every queued span: with enough queued spans to
/// reach the target, both classes keep their cached runs.
#[test]
fn queued_spans_are_decommitted_before_cached_runs() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(6, 1, 1));
    let a = lay(K64, 1);
    let b = lay(2 * K64, 1);
    assert_eq!(RUN_SPANS[class_index(2 * K64, 1).unwrap()], 2);
    // Spans 1..=5 (class A), then 6..=7 (class B).
    let pa: Vec<_> = (0..5).map(|_| alloc(&h, a)).collect();
    let pb = alloc(&h, b);
    unsafe {
        h.deallocate(pa[0], a); // A cached
        h.deallocate(pb, b); // B cached: 3 held
        for p in &pa[1..] {
            h.deallocate(*p, a); // queued: spans 2..=5
        }
    }
    // 7 held, keep 6, target 3: the four queued spans go in one call; both
    // cached runs (3 spans) stay.
    let s = h.stats();
    assert_eq!(s.decommit_calls, 1);
    assert_eq!(h.inner.cached_spans(), 3);
    assert!(hp.is_committed(pa[0], SPAN));
    assert!(hp.is_committed(pb, 2 * SPAN));
    assert!(pa[1..].iter().all(|p| !hp.is_committed(*p, SPAN)));
    assert_eq!(s.committed, HDR + 3 * SPAN);
    check_pages(&h, &hp);
    // Both classes reuse their cached run: no run built, no call.
    let (calls, built) = (hp.calls(), h.inner.runs_built());
    assert_eq!(alloc(&h, a), pa[0]);
    assert_eq!(alloc(&h, b), pb);
    assert_eq!((hp.calls(), h.inner.runs_built()), (calls, built));
    unsafe {
        h.deallocate(pa[0], a);
        h.deallocate(pb, b);
    }
    check_pages(&h, &hp);
}

/// A free burst in one class that tips the default budget pays for itself
/// out of its own retired spans: the cached runs of two other classes,
/// cached before the burst, stay intact, and their next allocation builds
/// no run and makes no syscall.
#[test]
fn burst_in_one_class_keeps_other_classes_cached_runs() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp); // keep 64, target 32, commit-ahead 16
    let (a, b, c) = (lay(64, 8), lay(2 * K64, 8), lay(K64, 8));
    // Span 1 (A; spans 2..=16 committed ahead), spans 2..=3 (B).
    let pa = alloc(&h, a);
    let pb = alloc(&h, b);
    unsafe {
        h.deallocate(pa, a);
        h.deallocate(pb, b);
    }
    assert_eq!(h.inner.cached_spans(), 3);
    // Class C: segment 1 spans 4..=63, then segment 2 spans 1..=20.
    let pc: Vec<_> = (0..80).map(|_| alloc(&h, c)).collect();
    for p in &pc {
        unsafe { h.deallocate(*p, c) };
        h.inner.check_invariants(true);
    }
    // The first C run is cached, the other 79 queued. With 61 queued, 65
    // are held: one pass decommits the 33 lowest queued spans of segment 1
    // (spans 5..=37) in one call. The last 18 frees stay within budget.
    let s = h.stats();
    assert_eq!(s.decommit_calls, 1);
    assert_eq!(h.inner.cached_spans(), 1 + 2 + 1);
    assert!(pc[1..=33].iter().all(|p| !hp.is_committed(*p, SPAN)));
    assert!(hp.is_committed(pc[34], SPAN));
    assert!(hp.is_committed(pa, SPAN) && hp.is_committed(pb, 2 * SPAN));
    check_pages(&h, &hp);
    // A and B reuse their cached runs: no run built, no syscall.
    let (calls, built) = (hp.calls(), h.inner.runs_built());
    let qa = alloc(&h, a);
    let qb = alloc(&h, b);
    assert_eq!((qa, qb), (pa, pb));
    assert_eq!(hp.calls(), calls);
    assert_eq!(h.inner.runs_built(), built);
    unsafe {
        h.deallocate(qa, a);
        h.deallocate(qb, b);
    }
    h.inner.check_invariants(true);
    check_pages(&h, &hp);
}

/// A cached run lives in its segment, so the segment is not released
/// while it is cached; evicting it lets the segment go. Dropping the heap
/// with cached runs releases everything.
#[test]
fn cached_run_holds_segment_until_evicted() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(1, 0, 1));
    let l = lay(16, 1);
    let p = alloc(&h, l);
    unsafe { h.deallocate(p, l) };
    // One span held (cached), within keep 1: the segment stays.
    assert_eq!(h.inner.cached_spans(), 1);
    assert_eq!(h.stats().segments, 1);
    // A second class's run tips the budget: both cached runs are evicted
    // (target 0) and the empty segment is released.
    let q = alloc(&h, lay(64, 1));
    unsafe { h.deallocate(q, lay(64, 1)) };
    let s = h.stats();
    assert_eq!((s.segments, s.committed, s.release_calls), (0, 0, 1));
    assert_eq!(hp.live_reservations(), 0);
    // Drop with cached runs.
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    for size in [16, 64, K64, 1 << 20] {
        let p = alloc(&h, lay(size, 1));
        unsafe { h.deallocate(p, lay(size, 1)) };
    }
    assert_eq!(h.inner.cached_spans(), 1 + 1 + 1 + 16);
    drop(h);
    assert_eq!(hp.live_reservations(), 0);
}

/// A free with a layout of another class panics in every build, before
/// any counter changes.
#[test]
#[should_panic(expected = "SpanHeap: deallocate layout does not match the allocation's size class")]
fn layout_mismatch_free_panics() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let p = alloc(&h, lay(100, 8));
    let _keep = alloc(&h, lay(100, 8));
    unsafe { h.deallocate(p, lay(200, 8)) };
}

/// A free with a layout no class serves (above 1 MiB, or aligned above
/// 64 KiB) cannot match the block: it panics in every build like any
/// class mismatch, before any counter changes, instead of returning
/// silently (and leaking the block) in release builds.
#[cfg(feature = "std")]
#[test]
fn unserved_layout_free_panics_cleanly() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(100, 8);
    let p = alloc(&h, l);
    let before = h.stats();
    for bad in [lay(2 << 20, 8), lay(100, 2 * SPAN)] {
        let r = catch(|| unsafe { h.deallocate(p, bad) });
        let msg = r.unwrap_err();
        let msg = msg.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(
            msg.contains("does not match the allocation's size class"),
            "{msg}"
        );
        assert_eq!(h.stats(), before);
    }
    unsafe { h.deallocate(p, l) };
    assert_eq!(h.stats().in_use, 0);
}

/// The same check, release builds included, observed: the counters are
/// untouched and the block can still be freed correctly. A double free of
/// a run's last object hits the (now empty, cached) run and panics too.
#[cfg(feature = "std")]
#[test]
fn layout_mismatch_and_last_object_double_free_panic_cleanly() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(100, 8);
    let p = alloc(&h, l);
    let before = h.stats();
    let r = catch(|| unsafe { h.deallocate(p, lay(16, 8)) });
    let msg = r.unwrap_err();
    let msg = msg.downcast_ref::<&str>().copied().unwrap_or_default();
    assert!(
        msg.contains("does not match the allocation's size class"),
        "{msg}"
    );
    assert_eq!(h.stats(), before);
    unsafe { h.deallocate(p, l) };
    assert_eq!(h.stats().in_use, 0);
    let after = h.stats();
    let r = catch(|| unsafe { h.deallocate(p, l) });
    let msg = r.unwrap_err();
    let msg = msg.downcast_ref::<&str>().copied().unwrap_or_default();
    assert!(msg.contains("double free"), "{msg}");
    assert_eq!(h.stats(), after);
}

/// Class 64 B with run A full but for one freed slot (head of the non-full
/// list) and run B, behind it, whose only object `b0` was just freed: B is
/// the class's cached run, cached in place as the list's tail. Returns
/// (heap state built over `hp`, A's objects with the freed one's index,
/// `b0`).
fn two_runs_tail_cached(
    hp: &HeapPages,
    config: SpanHeapConfig,
) -> (SpanHeap<&HeapPages>, Vec<NonNull<u8>>, usize, NonNull<u8>) {
    let l = lay(64, 8);
    let h = SpanHeap::with_config(hp, config);
    let cap = CAPACITY[class_index(64, 8).unwrap()] as usize;
    let a: Vec<_> = (0..cap).map(|_| alloc(&h, l)).collect();
    let b0 = alloc(&h, l);
    assert_eq!(h.inner.runs_built(), 2);
    let hole = 5;
    // B empties as the only run on its list: cached in place. A, full,
    // then regains a free object and goes ahead of it (design §12).
    unsafe { h.deallocate(b0, l) };
    unsafe { h.deallocate(a[hole], l) };
    let c = class_index(64, 8).unwrap();
    let run = |p: NonNull<u8>| p.as_ptr().addr() & !(SPAN - 1);
    let mut order = vec![run(a[0])];
    if h.inner.cached_spans() == 1 {
        order.push(run(b0));
    }
    assert_eq!(h.inner.nonfull_runs(c), order);
    h.inner.check_invariants(true);
    (h, a, hole, b0)
}

/// A run that regains a free object goes to the back of its class's
/// non-full list, but ahead of the class's run cached in place, which stays
/// last (design §12): with two such runs the list is in the order they
/// regained objects, each is served LIFO inside, and the cached run is
/// reached and revived only after both are full again.
#[test]
fn regained_runs_queue_ahead_of_run_cached_in_place() {
    let hp = HeapPages::new();
    let l = lay(64, 8);
    let c = class_index(64, 8).unwrap();
    let (h, mut a, hole, b0) = two_runs_tail_cached(&hp, SpanHeapConfig::default());
    let cap = CAPACITY[c] as usize;
    // Fill A and B again, then all but one object of a third run C.
    assert_eq!(alloc(&h, l), a[hole]);
    let b = alloc(&h, l);
    assert_eq!(b, b0);
    let rest: Vec<_> = (1..cap).map(|_| alloc(&h, l)).collect();
    let cs: Vec<_> = (0..cap - 1).map(|_| alloc(&h, l)).collect();
    assert_eq!(h.inner.runs_built(), 3);
    let run = |p: NonNull<u8>| p.as_ptr().addr() & !(SPAN - 1);
    assert_eq!(h.inner.nonfull_runs(c), [run(cs[0])]);
    // Empty B: its first free appends it behind C, and it is the tail
    // when it empties, so it is cached in place there.
    unsafe { h.deallocate(b, l) };
    for p in rest {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!(h.inner.cached_spans(), 1);
    assert_eq!(h.inner.nonfull_runs(c), [run(cs[0]), run(b0)]);
    // A regains two objects, then C one more: A goes ahead of B, C stays
    // where it is.
    unsafe { h.deallocate(a[9], l) };
    unsafe { h.deallocate(a[2], l) };
    unsafe { h.deallocate(cs[4], l) };
    assert_eq!(h.inner.nonfull_runs(c), [run(cs[0]), run(a[0]), run(b0)]);
    h.inner.check_invariants(true);
    // C first (its freed object, then its last uncarved one), then A
    // (LIFO), then B revived at object 0.
    assert_eq!(alloc(&h, l), cs[4]);
    let last = alloc(&h, l);
    assert_eq!(last.as_ptr().addr(), cs[0].as_ptr().addr() + 64 * (cap - 1));
    assert_eq!(alloc(&h, l), a[2]);
    assert_eq!(alloc(&h, l), a[9]);
    assert_eq!(h.inner.cached_spans(), 1);
    let y = alloc(&h, l);
    assert_eq!(y, b0);
    assert_eq!(h.inner.cached_spans(), 0);
    assert_eq!(h.inner.runs_built(), 3);
    h.inner.check_invariants(true);
    unsafe { h.deallocate(y, l) };
    for p in a.drain(..).chain(cs).chain([last]) {
        unsafe { h.deallocate(p, l) };
    }
    h.inner.check_invariants(true);
    assert_eq!(h.stats().in_use, 0);
}

/// A run that empties as the tail of its class's non-full list stays there
/// as the cached run (design §4.2, §10 note 30): the runs ahead of it are
/// allocated from first, it is reached and revived only once they are
/// full, and it restarts at object 0, exactly as a cached run reused by
/// `new_run` does. An object allocated and freed alone in its class then
/// reuses the same run and address with no list change and no syscall.
#[test]
fn cached_in_place_keeps_placement_and_list_order() {
    let hp = HeapPages::new();
    let l = lay(64, 8);
    let (h, mut a, hole, b0) = two_runs_tail_cached(&hp, SpanHeapConfig::default());
    assert_eq!(h.inner.cached_spans(), 1);
    // A (the head) first: its freed slot.
    let x = alloc(&h, l);
    assert_eq!(x, a[hole]);
    assert_eq!(h.inner.cached_spans(), 1);
    // A is full again: B, revived, from object 0.
    let y = alloc(&h, l);
    assert_eq!(y, b0);
    assert_eq!(h.inner.cached_spans(), 0);
    assert_eq!(h.inner.runs_built(), 2);
    h.inner.check_invariants(true);
    // One object alone in B: alloc / free keeps reusing B in place.
    let calls = hp.calls();
    unsafe { h.deallocate(y, l) };
    for _ in 0..200 {
        assert_eq!(h.inner.cached_spans(), 1);
        let p = alloc(&h, l);
        assert_eq!(p, b0);
        assert_eq!(h.inner.cached_spans(), 0);
        unsafe { h.deallocate(p, l) };
    }
    h.inner.check_invariants(true);
    assert_eq!(hp.calls(), calls);
    assert_eq!(h.inner.runs_built(), 2);
    for p in a.drain(..) {
        unsafe { h.deallocate(p, l) };
    }
    h.inner.check_invariants(true);
    assert_eq!(h.stats().in_use, 0);
}

/// A run cached in place leaves its list when the keep budget evicts it or
/// `trim` returns it; the class then goes on from the runs left.
#[test]
fn cached_in_place_run_leaves_its_list_on_eviction_and_trim() {
    let l = lay(64, 8);
    // Keep budget 0: B is evicted (and decommitted) as soon as it is cached.
    let hp = HeapPages::new().explicit_commit();
    let (h, mut a, hole, _) = two_runs_tail_cached(&hp, cfg(0, 1, 1));
    assert_eq!(h.inner.cached_spans(), 0);
    check_pages(&h, &hp);
    assert_eq!(alloc(&h, l), a[hole]);
    // A is full and B is gone: a new run.
    let n = alloc(&h, l);
    assert_eq!(h.inner.runs_built(), 3);
    h.inner.check_invariants(true);
    unsafe { h.deallocate(n, l) };
    for p in a.drain(..) {
        unsafe { h.deallocate(p, l) };
    }
    h.inner.check_invariants(true);
    drop(h);
    // `trim` returns B the same way.
    let hp = HeapPages::new().explicit_commit();
    let (h, mut a, hole, _) = two_runs_tail_cached(&hp, SpanHeapConfig::default());
    h.trim();
    assert_eq!(h.inner.cached_spans(), 0);
    h.inner.check_invariants(true);
    check_pages(&h, &hp);
    assert_eq!(alloc(&h, l), a[hole]);
    let n = alloc(&h, l);
    assert_eq!(h.inner.runs_built(), 3);
    unsafe { h.deallocate(n, l) };
    for p in a.drain(..) {
        unsafe { h.deallocate(p, l) };
    }
    h.inner.check_invariants(true);
}

/// A double free into a run cached in place (still on its list, behind
/// another run) panics before any change, like one into a cached run off
/// the list.
#[cfg(feature = "std")]
#[test]
fn double_free_into_run_cached_in_place_panics() {
    let hp = HeapPages::new();
    let l = lay(64, 8);
    let (h, mut a, hole, b0) = two_runs_tail_cached(&hp, SpanHeapConfig::default());
    let before = h.stats();
    let r = catch(|| unsafe { h.deallocate(b0, l) });
    let msg = r.unwrap_err();
    let msg = msg.downcast_ref::<&str>().copied().unwrap_or_default();
    assert!(msg.contains("double free"), "{msg}");
    assert_eq!(h.stats(), before);
    h.inner.check_invariants(true);
    a.remove(hole);
    for p in a {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!(h.stats().in_use, 0);
}

/// Two heaps fed the same operation sequence place every block at the same
/// (segment `seq`, LARGE table slot, offset) and make the same syscalls,
/// through cached-run reuse, eviction, merged decommits, segment release,
/// LARGE blocks, bulk-free scopes and `trim`.
#[test]
fn placement_is_deterministic_across_identical_runs() {
    use super::segment::{seg_of, SegmentHeader};

    fn place(p: NonNull<u8>) -> (u64, u32, usize) {
        let seg: *mut SegmentHeader = seg_of(p.as_ptr());
        let (seq, slot) = unsafe { ((*seg).seq, (*seg).large_slot) };
        (seq, slot, p.as_ptr() as usize & (SEG - 1))
    }

    fn run(config: SpanHeapConfig) -> (Vec<(u64, u32, usize)>, SpanHeapStats, PageCalls) {
        let hp = HeapPages::new().explicit_commit();
        let h = SpanHeap::with_config(&hp, config);
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let n = if cfg!(miri) { 100 } else { 3000 };
        let mut live: Vec<(NonNull<u8>, NonZeroLayout)> = Vec::new();
        let mut trace = Vec::new();
        let mut guard = None;
        for step in 0..n {
            // Bulk-free scopes and trims at fixed steps.
            match step % 250 {
                100 => guard = Some(h.bulk_free()),
                200 => guard = None,
                _ => {}
            }
            if step % (n / 4) == n / 4 - 1 {
                h.trim();
            }
            let r = rnd();
            // Grow, then drain, then grow again.
            let free_bias = if (step / (n / 6)) % 2 == 0 { 3 } else { 7 };
            if !live.is_empty() && r % 10 < free_bias {
                let (p, l) = live.swap_remove((rnd() % live.len() as u64) as usize);
                unsafe { h.deallocate(p, l) };
            } else {
                let size = match r % 16 {
                    15 => {
                        (1 << 20)
                            + 1
                            + (r >> 8) as usize % if cfg!(miri) { 8 << 10 } else { 2 << 20 }
                    }
                    0..=9 => 1 + (r >> 8) as usize % 1024,
                    10..=13 => 1 + (r >> 8) as usize % (16 << 10),
                    _ => 1 + (r >> 8) as usize % (300 << 10),
                };
                let l = lay(size, 8);
                let p = alloc(&h, l);
                trace.push(place(p));
                live.push((p, l));
            }
        }
        drop(guard);
        for (p, l) in live {
            unsafe { h.deallocate(p, l) };
        }
        let s = h.stats();
        let c = hp.calls();
        drop(h);
        (trace, s, c)
    }

    // Under Miri, the two tight configurations only.
    let configs: &[SpanHeapConfig] = if cfg!(miri) {
        &[cfg(3, 0, 4), cfg(0, 0, 1)]
    } else {
        &[SpanHeapConfig::default(), cfg(3, 0, 4), cfg(0, 0, 1)]
    };
    for &config in configs {
        let a = run(config);
        let b = run(config);
        // The policy paths ran: eviction / decommit, and (with nothing
        // held at the end) release.
        if config.keep_committed_spans <= 3 {
            assert!(a.1.decommit_calls > 0, "{:?}", a.1);
        }
        if config.keep_committed_spans == 0 {
            assert!(a.1.release_calls > 0, "{:?}", a.1);
        }
        assert_eq!(a, b, "{config:?}");
    }
}

/// A source refusing (or panicking in) `decommit` / `release` on a
/// pseudo-random schedule.
#[cfg(feature = "std")]
struct Flaky<'a> {
    inner: &'a HeapPages,
    x: Cell<u64>,
    /// Refuse about one call in `every` (0 = never).
    every: u64,
}

#[cfg(feature = "std")]
impl Flaky<'_> {
    fn refuse(&self) -> bool {
        let mut x = self.x.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.x.set(x);
        if self.every != 0 && x % (3 * self.every) == 1 && !std::thread::panicking() {
            panic!("injected page source panic");
        }
        self.every != 0 && x % self.every == 0
    }
}

#[cfg(feature = "std")]
// SAFETY: forwards to `HeapPages`, or refuses / panics before doing
// anything (a refused release leaves the reservation unchanged: clause 7).
unsafe impl PageSource for Flaky<'_> {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        self.inner.reserve(len, align)
    }
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        unsafe { self.inner.commit(ptr, len) }
    }
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        !self.refuse() && unsafe { self.inner.decommit(ptr, len) }
    }
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        !self.refuse() && unsafe { self.inner.release(ptr, len) }
    }
    fn commit_is_implicit(&self) -> bool {
        self.inner.commit_is_implicit()
    }
}

/// Random alloc / free over many configurations (keep 0, 1, odd, default;
/// commit-ahead; refused or panicking decommits and releases), mixed with
/// LARGE blocks (by size and by alignment), nested bulk-free guards and
/// `trim` calls: after every operation the FIFO, the `queued` bitmaps, the
/// cached runs, the segment table, the LARGE table and the counters agree,
/// `held <= keep` (outside a guard, when no pass was cut short),
/// `committed` matches the source, and every live block keeps its
/// contents (no decommit ever covers it). At the end, with nothing live,
/// a final `trim` leaves only header pages committed (when the source
/// refused nothing).
#[cfg(feature = "std")]
#[test]
fn policy_invariants_hold_under_random_ops() {
    let (mut larges, mut trims, mut ends) = (0, 0, 0);
    let n = if cfg!(miri) { 60 } else { 3000 };
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    // Under Miri: fewer configurations and operations (each segment is a
    // 4 MiB `HeapPages` block).
    let keeps: &[usize] = if cfg!(miri) {
        &[1]
    } else {
        &[0, 1, 2, 3, 5, 16, 64]
    };
    for &keep in keeps {
        // Under Miri, one (keep-empty, commit-ahead) pair.
        let pairs: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 1)]
        } else {
            &[(0, 1), (1, 4), (2, 16)]
        };
        for &(segs, ahead) in pairs {
            for explicit in [false, true] {
                if cfg!(miri) && !explicit {
                    continue;
                }
                for every in [0u64, 7] {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let hp = if explicit {
                        HeapPages::new().explicit_commit()
                    } else {
                        HeapPages::new()
                    };
                    let src = Flaky {
                        inner: &hp,
                        x: Cell::new(seed | 1),
                        every,
                    };
                    let h = SpanHeap::with_config(&src, cfg(keep, segs, ahead));
                    let mut x = seed | 1;
                    let mut rnd = move || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    // A panic in the source (or a debug panic on a refusal) cuts a
                    // pass short; the budget is restored only by a later retire.
                    let strict = every == 0;
                    let mut live: Vec<(NonNull<u8>, NonZeroLayout, u8)> = Vec::new();
                    let mut guards = Vec::new();

                    for step in 0..n {
                        let r = rnd();
                        let free_bias = if (step / (n / 8)) % 2 == 0 { 4 } else { 7 };
                        // Under Miri, every path at fixed steps too, so the short run
                        // covers each: LARGE, guard start, trim, guard end.
                        let kind = match if cfg!(miri) { step % 20 } else { 0 } {
                            5 => 0,
                            9 => 2,
                            14 => 4,
                            17 => 3,
                            _ => r % 32,
                        };
                        let ok = match kind {
                            0 | 1 => {
                                // LARGE: by alignment (small size), or by size
                                // (just over 1 MiB under Miri).
                                let (size, align) = if r & 64 == 0 {
                                    let a = if cfg!(miri) { 17 } else { 17 + (r >> 40) % 5 };
                                    (1 + (r >> 8) as usize % (8 << 10), 1 << a)
                                } else {
                                    let extra = if cfg!(miri) { 8 << 10 } else { 2 << 20 };
                                    (
                                        (1 << 20) + 1 + (r >> 8) as usize % extra,
                                        1 << ((r >> 40) % 8),
                                    )
                                };
                                let l = lay(size, align);
                                let p = alloc(&h, l);
                                assert_eq!(p.as_ptr() as usize % align, 0);
                                let v = (r >> 32) as u8;
                                fill(p, size.min(64), v);
                                live.push((p, l, v));
                                larges += 1;
                                true
                            }
                            2 if guards.len() < 3 => {
                                guards.push(h.bulk_free());
                                true
                            }
                            3 if !guards.is_empty() => {
                                let g = guards.pop().unwrap();
                                ends += 1;
                                catch(move || drop(g)).is_ok()
                            }
                            4 => {
                                trims += 1;
                                catch(|| h.trim()).is_ok()
                            }
                            _ if !live.is_empty() && r % 10 < free_bias => {
                                let (p, l, v) =
                                    live.swap_remove((rnd() % live.len() as u64) as usize);
                                let len = l.size().get().min(64);
                                check(p, len, v);
                                catch(|| unsafe { h.deallocate(p, l) }).is_ok()
                            }
                            _ => {
                                let size = match r % 8 {
                                    0..=4 => 1 + (r >> 8) as usize % 1024,
                                    5 | 6 => 1 + (r >> 8) as usize % (16 << 10),
                                    _ => 1 + (r >> 8) as usize % (1 << 20),
                                };
                                let align = 1 << ((r >> 40) % 8);
                                let l = lay(size, align);
                                let p = alloc(&h, l);
                                assert_eq!(p.as_ptr() as usize % align, 0);
                                let v = (r >> 32) as u8;
                                fill(p, l.size().get().min(64), v);
                                live.push((p, l, v));
                                true
                            }
                        };
                        assert_eq!(h.inner.bulk_depth(), guards.len());
                        h.inner.check_invariants(ok && strict);
                        check_pages(&h, &hp);
                        // (Under Miri each block is checked when freed only.)
                        for &(p, l, v) in live.iter().filter(|_| !cfg!(miri)) {
                            check(p, l.size().get().min(64), v);
                        }
                    }

                    for (p, l, v) in live {
                        check(p, l.size().get().min(64), v);
                        let ok = catch(|| unsafe { h.deallocate(p, l) }).is_ok();
                        h.inner.check_invariants(ok && strict);
                    }
                    for g in guards {
                        let ok = catch(move || drop(g)).is_ok();
                        h.inner.check_invariants(ok && strict);
                    }
                    assert_eq!(h.stats().in_use, 0);
                    let ok = catch(|| h.trim()).is_ok();
                    h.inner.check_invariants(ok && strict);
                    check_pages(&h, &hp);
                    let s = h.stats();
                    if strict {
                        assert_eq!(s.committed, s.segments * HDR, "{s:?}");
                        assert!(s.segments <= segs, "{s:?}");
                        assert_eq!(s.large_reservations, 0, "{s:?}");
                    }
                    // Drop reports a refused release with a debug assertion.
                    let _ = catch(move || drop(h));
                    if strict {
                        assert_eq!(hp.live_reservations(), 0);
                    }
                }
            }
        }
    }
    assert!(larges > 0 && trims > 0 && ends > 0);
}

/// Every free entry point accepts every servable layout: at each class
/// boundary (the smallest size mapping to a class, the class size, one
/// byte past it), every alignment from 1 to 64 KiB, and 1 MiB. Blocks
/// freed through `deallocate`, `deallocate_unowned` and `StdCompat` leave
/// the same counters. For each block, a layout of another class (one
/// byte past the class, or the next alignment when it changes the class)
/// and an unserved layout panic through both entry points with the
/// counters unchanged.
#[cfg(feature = "std")]
#[test]
fn every_free_entry_point_at_every_class_boundary_and_alignment() {
    use super::class::{MAX_SMALL, NUM_CLASSES};
    use allocator_api2::alloc::Allocator as Api2;
    use forge_alloc_core::StdCompat;

    fn panics_with(f: impl FnOnce(), want: &str) {
        let e = catch(f).unwrap_err();
        let msg = e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        assert!(msg.contains(want), "{msg}");
    }

    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let std = StdCompat::new(h.clone());
    let mismatch = "does not match the allocation's size class";
    let mut sizes = Vec::new();
    for c in 0..NUM_CLASSES {
        let lo = if c == 0 {
            1
        } else {
            CLASS_SIZE[c - 1] as usize + 1
        };
        let hi = CLASS_SIZE[c] as usize;
        sizes.extend([lo, hi]);
        if hi < MAX_SMALL {
            sizes.push(hi + 1);
        }
    }
    let step = if cfg!(miri) { 17 } else { 1 };
    for &size in sizes.iter().step_by(step) {
        let mut align = 1;
        while align <= SPAN {
            let l = lay(size, align);
            let cs = SpanHeap::<&HeapPages>::class_size(l).expect("servable");
            let base = h.stats();
            let a = alloc(&h, l);
            let b = alloc(&h, l);
            let s = std.allocate(l.to_layout()).unwrap();
            assert_eq!(s.len(), size);
            let s = s.cast::<u8>();
            for p in [a, b, s] {
                assert_eq!(p.as_ptr() as usize % align, 0, "size {size} align {align}");
            }
            let full = h.stats();
            assert_eq!(full.in_use - base.in_use, 3 * cs);
            // Layouts of another class, and unserved ones.
            // One byte past the class: the next class, or unserved above
            // 1 MiB.
            let mut bad = vec![lay(size, 2 * SPAN), lay(cs + 1, align)];
            let up = lay(size, align * 2);
            if SpanHeap::<&HeapPages>::class_size(up) != Some(cs) {
                bad.push(up);
            }
            for bl in bad {
                panics_with(|| unsafe { Deallocator::deallocate(&h, a, bl) }, mismatch);
                panics_with(
                    || unsafe { SpanHeap::<&HeapPages>::deallocate_unowned(a, bl) },
                    mismatch,
                );
                panics_with(|| unsafe { std.deallocate(a, bl.to_layout()) }, mismatch);
                assert_eq!(h.stats(), full, "size {size} align {align} bad {bl:?}");
            }
            unsafe {
                Deallocator::deallocate(&h, a, l);
                SpanHeap::<&HeapPages>::deallocate_unowned(b, l);
                std.deallocate(s, l.to_layout());
            }
            let after = h.stats();
            assert_eq!(
                (after.in_use, after.requested),
                (base.in_use, base.requested),
                "size {size} align {align}"
            );
            align <<= 1;
        }
    }
    assert_eq!(h.stats().in_use, 0);
    h.inner.check_invariants(true);
}

// ----------------------------------------------------------------------
// LARGE path (design §3.4)
// ----------------------------------------------------------------------

/// Offset of `p` from the start of its `SEG` window (where the header is).
fn seg_off(p: NonNull<u8>) -> usize {
    p.as_ptr() as usize & (SEG - 1)
}

/// A LARGE block is its own reservation: header page, then the object;
/// committed whole in one call; counted in `in_use` 4096-rounded, in
/// `committed` / `reserved` by its reservation; freeing it releases the
/// reservation in one call.
#[test]
fn large_block_layout_and_counters() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let size = (2 << 20) + 5;
    let l = lay(size, 8);
    let cls = (2 << 20) + 4096;
    let b = h.allocate(l).unwrap();
    assert_eq!(b.len(), cls);
    let p = b.cast::<u8>();
    assert_eq!(seg_off(p), HDR);
    let s = h.stats();
    assert_eq!((s.in_use, s.requested), (cls, size));
    assert_eq!((s.committed, s.reserved), (HDR + cls, HDR + cls));
    assert_eq!((s.segments, s.large_reservations), (0, 1));
    assert_eq!(s.commit_calls, 1);
    assert_eq!((hp.calls().reserve, hp.calls().commit), (1, 1));
    assert!(hp.is_committed(p, cls));
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
    fill(p, size, 0x3C);
    unsafe {
        assert_eq!(SpanHeap::<&HeapPages>::owner_id(p), h.id());
        assert_eq!(h.usable_size(p, l), Some(cls));
        SpanHeap::<&HeapPages>::deallocate_unowned(p, l);
    }
    let s = h.stats();
    assert_eq!(
        (s.in_use, s.requested, s.committed, s.reserved),
        (0, 0, 0, 0)
    );
    assert_eq!((s.large_reservations, s.release_calls), (0, 1));
    assert_eq!(hp.live_reservations(), 0);
    h.inner.check_invariants(true);
    // Implicit commit: no commit call, the reservation still counts.
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let p = alloc(&h, l);
    let s = h.stats();
    assert_eq!((s.committed, s.commit_calls), (HDR + cls, 0));
    unsafe { h.deallocate(p, l) };
    assert_eq!(hp.calls().commit, 0);
}

/// Every power-of-two alignment from 1 to `SEG / 2`: the object is aligned
/// and starts inside the first `SEG` window (so the free path finds the
/// header), at `max(header, align)`. Alignment `SEG` and above is refused.
#[test]
fn large_start_bound_for_every_alignment() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let mut align = 1;
    while align <= SEG / 2 {
        for size in [(1 << 20) + 1, 100] {
            let l = lay(size, align);
            if align <= SPAN && size <= 1 << 20 {
                continue; // a size class
            }
            let p = alloc(&h, l);
            assert_eq!(p.as_ptr() as usize % align, 0, "align {align}");
            assert_eq!(seg_off(p), HDR.max(align), "align {align}");
            assert!(seg_off(p) < SEG);
            assert_eq!(h.stats().large_reservations, 1);
            unsafe { h.deallocate(p, l) };
        }
        align <<= 1;
    }
    for l in [lay(100, SEG), lay(5 << 20, SEG)] {
        assert_eq!(h.allocate(l), Err(AllocError));
        assert_eq!(SpanHeap::<&HeapPages>::class_size(l), None);
    }
    assert_eq!(hp.live_reservations(), 0);
}

/// `class_size` of a LARGE layout is the size rounded up to 4096 (not the
/// page size); the reservation is page-rounded and always covers it.
#[test]
fn large_class_size_is_4096_rounded_on_any_page_size() {
    for page in [1024, 4096, 16 << 10, 64 << 10] {
        let hp = HeapPages::with_page_size(page).explicit_commit();
        let h = SpanHeap::new(&hp);
        let l = lay((1 << 20) + 1, 16);
        let cls = (1 << 20) + 4096;
        assert_eq!(SpanHeap::<&HeapPages>::class_size(l), Some(cls));
        let b = h.allocate(l).unwrap();
        assert_eq!(b.len(), cls);
        let p = b.cast::<u8>();
        assert!(hp.is_committed(
            NonNull::new(p.as_ptr().wrapping_sub(seg_off(p) % page)).unwrap(),
            (seg_off(p) % page + cls).next_multiple_of(page)
        ));
        let s = h.stats();
        assert_eq!(s.in_use, cls, "page {page}");
        assert_eq!(s.committed, hp.committed_bytes().unwrap(), "page {page}");
        assert!(s.committed >= seg_off(p) + cls);
        fill(p, cls, 1);
        unsafe { h.deallocate(p, l) };
        assert_eq!(h.stats().committed, 0);
    }
}

/// Every `PageSource` failure on the LARGE path is an `AllocError` with
/// the heap unchanged; a refused commit releases the fresh reservation.
#[test]
fn large_allocation_failures_leave_heap_unchanged() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l = lay(3 << 20, 64);
    hp.fail_reserve_after(Some(0));
    assert_eq!(h.allocate(l), Err(AllocError));
    hp.fail_reserve_after(None);
    assert_eq!(h.stats(), SpanHeapStats::default());
    hp.fail_commit_after(Some(0));
    assert_eq!(h.allocate(l), Err(AllocError));
    hp.fail_commit_after(None);
    assert_eq!(h.stats(), SpanHeapStats::default());
    assert_eq!(hp.live_reservations(), 0);
    let p = alloc(&h, l);
    unsafe { h.deallocate(p, l) };
    assert_eq!(hp.live_reservations(), 0);
}

/// A refused release of a freed LARGE block (safety clause 7: the
/// reservation is unchanged): the block is freed, the reservation stays
/// counted and flagged, a second free panics, `trim` releases it, and if
/// `trim` is refused too, dropping the heap releases it.
#[cfg(feature = "std")]
#[test]
fn large_release_refused_then_trim_and_drop() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l = lay(2 << 20, 8);
    let p = alloc(&h, l);
    let q = alloc(&h, l);
    hp.fail_release_after(Some(0));
    let r = catch(|| unsafe { h.deallocate(p, l) });
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    let s = h.stats();
    assert_eq!((s.in_use, s.os_failures), (2 << 20, 1));
    assert_eq!(
        (s.large_reservations, s.reserved),
        (2, 2 * (HDR + (2 << 20)))
    );
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
    // A second free of the same block: caught, nothing changes.
    let before = h.stats();
    let e = catch(|| unsafe { h.deallocate(p, l) }).unwrap_err();
    let msg = e.downcast_ref::<&str>().copied().unwrap_or_default();
    assert!(msg.contains("double free"), "{msg}");
    assert_eq!(h.stats(), before);
    // `trim` retries: refused again, then accepted.
    let r = catch(|| h.trim());
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    assert_eq!(h.stats().large_reservations, 2);
    assert_eq!(h.stats().os_failures, 2);
    hp.fail_release_after(None);
    h.trim();
    let s = h.stats();
    assert_eq!((s.large_reservations, s.reserved), (1, HDR + (2 << 20)));
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
    // Refused once more, then the heap drops: released there.
    hp.fail_release_after(Some(0));
    let _ = catch(|| unsafe { h.deallocate(q, l) });
    assert_eq!(hp.live_reservations(), 1);
    hp.fail_release_after(None);
    drop(h);
    assert_eq!(hp.live_reservations(), 0);
}

#[cfg(feature = "std")]
fn panic_msg(e: std::boxed::Box<dyn core::any::Any + Send>) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

/// Mismatched layouts on LARGE blocks, and LARGE layouts on size-class
/// blocks, panic in every build before any counter changes (design §4.4);
/// the block can still be freed correctly afterwards.
#[cfg(feature = "std")]
#[test]
fn large_layout_mismatch_panics_before_any_change() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let big = lay((2 << 20) + 100, 8);
    let aligned = lay(100, 4 * SPAN);
    let small = lay(100, 8);
    let pb = alloc(&h, big);
    let pa = alloc(&h, aligned);
    let ps = alloc(&h, small);
    let _keep = alloc(&h, small);
    let before = h.stats();
    let calls = hp.calls();
    let cases = [
        (pb, small),                          // a size class for a LARGE block
        (pb, lay(1 << 20, 8)),                // the 1 MiB class for a LARGE block
        (pb, lay((2 << 20) + 5000, 8)),       // another 4096-rounded size
        (pb, lay((2 << 20) + 100, 2 * SPAN)), // another offset
        (pb, lay((2 << 20) + 100, SEG)),      // no block can have it
        (pa, lay(100, 2 * SPAN)),             // another offset
        (pa, lay(100, 64)),                   // a size class for a LARGE block
        (ps, big),                            // LARGE for a size-class block
        (ps, aligned),                        // LARGE (alignment) for a size-class block
        (ps, lay(100, SEG)),                  // no block can have it
    ];
    for (p, bad) in cases {
        let msg = panic_msg(catch(|| unsafe { h.deallocate(p, bad) }).unwrap_err());
        assert!(
            msg.contains("does not match the allocation's size class"),
            "{bad:?}: {msg}"
        );
        assert_eq!(h.stats(), before, "{bad:?}");
        assert_eq!(hp.calls(), calls, "{bad:?}");
    }
    // The right layouts free them.
    unsafe {
        h.deallocate(pb, big);
        h.deallocate(pa, aligned);
        h.deallocate(ps, small);
        h.deallocate(_keep, small);
    }
    assert_eq!(h.stats().in_use, 0);
    h.inner.check_invariants(true);
}

/// `grow` / `shrink` across the LARGE boundary keep the contents; a LARGE
/// resize that needs the same reservation length stays in place (only
/// the counters change), anything else moves (shrinking too, so the
/// spare pages go back).
#[test]
fn large_grow_and_shrink() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l1 = lay(1000, 8);
    let p = alloc(&h, l1);
    fill(p, 1000, 0x77);
    // Small -> LARGE: moves.
    let l2 = lay((2 << 20) + 1, 8);
    let g = unsafe { h.grow(p, l1, l2) }.unwrap();
    assert_eq!(g.len(), (2 << 20) + 4096);
    let g = g.cast::<u8>();
    check(g, 1000, 0x77);
    fill(g, (2 << 20) + 1, 0x78);
    assert_eq!(h.stats().large_reservations, 1);
    // Same 4096-rounded size: in place, no call.
    let calls = hp.calls();
    let l3 = lay((2 << 20) + 4096, 8);
    let g3 = unsafe { h.grow(g, l2, l3) }.unwrap();
    assert_eq!(g3.cast::<u8>(), g);
    assert_eq!(hp.calls(), calls);
    assert_eq!(
        (h.stats().in_use, h.stats().requested),
        ((2 << 20) + 4096, (2 << 20) + 4096)
    );
    // Shrink within the same reservation length: in place.
    let l3b = lay((2 << 20) + 1, 8);
    let g3b = unsafe { h.shrink(g, l3, l3b) }.unwrap();
    assert_eq!(g3b.cast::<u8>(), g);
    assert_eq!(h.stats().requested, (2 << 20) + 1);
    // Bigger: moves (one reserve + commit, one release).
    let l4 = lay(3 << 20, 8);
    let g4 = unsafe { h.grow(g, l3b, l4) }.unwrap().cast::<u8>();
    assert_ne!(g4, g);
    check(g4, (2 << 20) + 1, 0x78);
    assert_eq!(h.stats().large_reservations, 1);
    // (The size-class segment keeps its header and 16 committed spans.)
    let seg = HDR + 16 * SPAN;
    assert_eq!(h.stats().committed, seg + HDR + (3 << 20));
    // Smaller LARGE: moves too, and the committed bytes shrink.
    let l5 = lay((1 << 20) + 10, 8);
    let g5 = unsafe { h.shrink(g4, l4, l5) }.unwrap().cast::<u8>();
    assert_ne!(g5, g4);
    check(g5, (1 << 20) + 10, 0x78);
    assert_eq!(h.stats().committed, seg + HDR + (1 << 20) + 4096);
    // LARGE -> small: moves into a size class.
    let l6 = lay(500, 8);
    let g6 = unsafe { h.shrink(g5, l5, l6) }.unwrap().cast::<u8>();
    check(g6, 500, 0x78);
    assert_eq!(h.stats().large_reservations, 0);
    assert_eq!((h.stats().in_use, h.stats().requested), (512, 500));
    unsafe { h.deallocate(g6, l6) };
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
}

// ----------------------------------------------------------------------
// Bulk free (design §4.3)
// ----------------------------------------------------------------------

/// Inside a guard, freeing makes no decommit or release call; when the
/// guard ends, the budget is applied once with one call per segment. At
/// keep 0 that returns everything: three segments, one call each for the
/// queued spans, then one for the class's cached run (span 1 of the first
/// segment, evicted last, after its neighbours are gone), and two
/// releases. Without a guard, keep 0 costs one call per span.
#[test]
fn bulk_free_defers_to_one_call_per_segment() {
    let l = lay(K64, 1);
    for guarded in [true, false] {
        let hp = HeapPages::new().explicit_commit();
        let h = SpanHeap::with_config(&hp, cfg(0, 1, 1));
        // Three segments (two under Miri).
        let nseg = if cfg!(miri) { 2 } else { 3 };
        let ps: Vec<_> = (0..nseg * 63).map(|_| alloc(&h, l)).collect();
        let base = h.stats();
        let guard = guarded.then(|| h.bulk_free());
        for (k, p) in ps.into_iter().enumerate() {
            unsafe { h.deallocate(p, l) };
            if !cfg!(miri) || k % 16 == 0 {
                h.inner.check_invariants(true);
            }
        }
        if guarded {
            let s = h.stats();
            assert_eq!(s.decommit_calls, base.decommit_calls);
            assert_eq!(s.release_calls, base.release_calls);
            assert_eq!(s.committed, base.committed);
            assert_eq!(h.inner.bulk_depth(), 1);
        }
        drop(guard);
        let s = h.stats();
        assert_eq!(h.inner.bulk_depth(), 0);
        assert_eq!(
            s.decommit_calls,
            if guarded { nseg + 1 } else { nseg * 63 },
            "guarded {guarded}"
        );
        assert_eq!(
            (s.segments, s.release_calls, s.committed),
            (1, nseg - 1, HDR)
        );
        check_pages(&h, &hp);
        h.inner.check_invariants(true);
    }
}

/// With the default budget (64, target 32) the end-of-guard pass keeps 32
/// spans committed, all from queued spans: the first segment's queued
/// spans in one call (its cached run stays, so it is not empty), the
/// second segment in one call (empty, kept: `keep_empty_segments` 1), the
/// lowest 32 spans of the third in one call. The cached run is not
/// touched.
#[test]
fn bulk_free_default_budget_keeps_half() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(64, 1, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..3 * 63).map(|_| alloc(&h, l)).collect();
    let guard = h.bulk_free();
    for p in &ps {
        unsafe { h.deallocate(*p, l) };
    }
    assert_eq!(h.stats().decommit_calls, 0);
    drop(guard);
    let s = h.stats();
    assert_eq!((s.decommit_calls, s.release_calls), (3, 0));
    assert_eq!(s.committed, 3 * HDR + 32 * SPAN);
    assert_eq!(h.inner.cached_spans(), 1);
    assert!(hp.is_committed(ps[0], SPAN));
    // The youngest retired spans stay: the top of the third segment.
    assert!(hp.is_committed(ps[2 * 63 + 32], 31 * SPAN));
    assert!(ps[1..2 * 63 + 32]
        .iter()
        .all(|p| !hp.is_committed(*p, SPAN)));
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
    // And `trim` right after the guard returns the rest.
    h.trim();
    let s = h.stats();
    assert_eq!((s.committed, s.segments), (HDR, 1));
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
}

/// Guards nest: only the outermost one's end runs the pass. A guard during
/// which nothing was retired past the budget costs nothing.
#[test]
fn bulk_free_nests_and_is_free_when_idle() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 1, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..10).map(|_| alloc(&h, l)).collect();
    let (stats, calls) = (h.stats(), hp.calls());
    drop(h.bulk_free());
    assert_eq!((h.stats(), hp.calls()), (stats, calls));
    let outer = h.bulk_free();
    let inner = outer.heap().bulk_free();
    assert_eq!(h.inner.bulk_depth(), 2);
    for p in &ps[..5] {
        unsafe { h.deallocate(*p, l) };
    }
    drop(inner);
    assert_eq!(h.stats().decommit_calls, 0);
    for p in &ps[5..] {
        unsafe { h.deallocate(*p, l) };
    }
    drop(outer);
    let s = h.stats();
    // Queued spans 2..=10 in one call, then the cached run (span 1).
    assert_eq!(s.decommit_calls, 2);
    assert_eq!(s.committed, HDR);
    h.inner.check_invariants(true);
}

/// A LARGE block freed inside a guard is released at once.
#[test]
fn bulk_free_releases_large_blocks_at_once() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(2 << 20, 8);
    let p = alloc(&h, l);
    let g = h.bulk_free();
    unsafe { h.deallocate(p, l) };
    assert_eq!(h.stats().large_reservations, 0);
    assert_eq!(hp.live_reservations(), 0);
    drop(g);
}

/// The guard's pass also runs when it drops during unwinding.
#[cfg(feature = "std")]
#[test]
fn bulk_free_pass_runs_during_unwinding() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 1, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..63).map(|_| alloc(&h, l)).collect();
    let r = catch(|| {
        let _g = h.bulk_free();
        for p in &ps {
            unsafe { h.deallocate(*p, l) };
        }
        panic!("teardown failed");
    });
    assert!(r.is_err());
    assert_eq!(h.inner.bulk_depth(), 0);
    let s = h.stats();
    // Queued spans 2..=63 in one call, then the cached run (span 1).
    assert_eq!((s.decommit_calls, s.committed), (2, HDR));
    h.inner.check_invariants(true);
}

// ----------------------------------------------------------------------
// trim (design §4.3)
// ----------------------------------------------------------------------

/// `trim` returns every cached run, every retired span and every span
/// committed ahead, merged by address: a live run's prefetched neighbours
/// and an adjacent cached run go in one call. Only the live run and the
/// header stay committed.
#[test]
fn trim_returns_cached_queued_and_prefetched_spans() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp); // keep 64, commit-ahead 16
    let a = alloc(&h, lay(16, 1)); // span 1; spans 2..=16 prefetched
    let b = alloc(&h, lay(64, 1)); // span 2 (prefetched, no commit)
    unsafe { h.deallocate(b, lay(64, 1)) }; // cached
    assert_eq!(h.stats().committed, HDR + 16 * SPAN);
    assert_eq!(h.stats().decommit_calls, 0);
    h.trim();
    let s = h.stats();
    assert_eq!(s.decommit_calls, 1);
    assert_eq!(s.committed, HDR + SPAN);
    assert_eq!(h.inner.cached_spans(), 0);
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
    // Idempotent.
    let (stats, calls) = (h.stats(), hp.calls());
    h.trim();
    assert_eq!((h.stats(), hp.calls()), (stats, calls));
    unsafe { h.deallocate(a, lay(16, 1)) };
    h.trim();
    let s = h.stats();
    assert_eq!((s.committed, s.segments), (HDR, 1));
    check_pages(&h, &hp);
}

/// `trim` inside a guard returns what the guard has let accumulate so far;
/// frees after it stay deferred until the guard ends, which applies the
/// budget; `trim` right after the guard returns the rest.
#[test]
fn trim_inside_and_right_after_a_guard() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(64, 1, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..2 * 63).map(|_| alloc(&h, l)).collect();
    let g = h.bulk_free();
    // Free segment 1.
    for p in &ps[..63] {
        unsafe { h.deallocate(*p, l) };
    }
    assert_eq!(h.stats().decommit_calls, 0);
    h.trim();
    let s = h.stats();
    // Segment 1 decommitted in one call and kept (keep_empty_segments 1);
    // segment 2 untouched.
    assert_eq!((s.decommit_calls, s.release_calls), (1, 0));
    assert_eq!(s.committed, 2 * HDR + 63 * SPAN);
    assert_eq!(h.inner.bulk_depth(), 1);
    h.inner.check_invariants(true);
    // Half of segment 2, still inside the guard: deferred.
    for p in &ps[63..95] {
        unsafe { h.deallocate(*p, l) };
    }
    assert_eq!(h.stats().decommit_calls, 1);
    drop(g);
    // 32 held, within the budget of 64: the pass makes no call.
    assert_eq!(h.stats().decommit_calls, 1);
    assert_eq!(h.stats().committed, 2 * HDR + 63 * SPAN);
    h.trim();
    let s = h.stats();
    assert_eq!((s.decommit_calls, s.committed), (2, 2 * HDR + 31 * SPAN));
    check_pages(&h, &hp);
    for p in &ps[95..] {
        unsafe { h.deallocate(*p, l) };
    }
    h.trim();
    let s = h.stats();
    // Both segments empty: one is kept, the other released.
    assert_eq!((s.segments, s.committed, s.release_calls), (1, HDR, 1));
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
}

/// `trim` finishes the whole pass even when the source refuses a decommit
/// or a release on the way (counted; in debug builds one panic after the
/// pass), and retries a segment release refused earlier.
#[cfg(feature = "std")]
#[test]
fn trim_completes_despite_refusals() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(64, 0, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..3 * 63).map(|_| alloc(&h, l)).collect();
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
    // No refusal: keep_empty_segments 0 releases every segment.
    h.trim();
    let s = h.stats();
    assert_eq!((s.segments, s.committed, s.release_calls), (0, 0, 3));
    // A refused release: the segment stays; the next `trim` releases it.
    let ps: Vec<_> = (0..2 * 63).map(|_| alloc(&h, l)).collect();
    let g = h.bulk_free();
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
    hp.fail_release_after(Some(0));
    hp.fail_decommit_after(Some(1));
    let r = catch(|| h.trim());
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    let s = h.stats();
    // One segment decommitted (release refused), the other's decommit
    // refused: both stay, counted.
    assert_eq!(s.segments, 2);
    assert_eq!(s.os_failures, 2);
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
    hp.fail_release_after(None);
    hp.fail_decommit_after(None);
    h.trim();
    let s = h.stats();
    assert_eq!((s.segments, s.committed, s.reserved), (0, 0, 0));
    drop(g);
    assert_eq!(hp.live_reservations(), 0);
}

/// `trim` with live objects: survivors in several classes (one span,
/// two-span and sixteen-span runs) and a live LARGE block. Afterwards
/// every survivor's run is committed with its contents intact (sampled
/// bytes), every other data span of the segment is decommitted (cached
/// runs, retired spans, spans committed ahead), the freed LARGE block's
/// reservation is gone, and `committed` is exactly the header, the live
/// runs and the LARGE reservation.
#[test]
fn trim_with_survivors_keeps_live_runs_and_returns_the_rest() {
    use super::segment::{seg_of, SegmentHeader};
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp); // keep 64, commit-ahead 16
    let (small, mid, big) = (lay(1024, 8), lay(40 << 10, 8), lay(1 << 20, 8));
    let (cs, cm, cb) = (
        class_index(1024, 8).unwrap(),
        class_index(40 << 10, 8).unwrap(),
        class_index(1 << 20, 8).unwrap(),
    );
    assert_eq!((RUN_SPANS[cs], CAPACITY[cs]), (1, 64));
    assert_eq!((RUN_SPANS[cm], CAPACITY[cm]), (2, 3));
    assert_eq!((RUN_SPANS[cb], CAPACITY[cb]), (16, 1));
    // One segment: 1 KiB runs at spans 1..=3, 40 KiB runs at 4..=9,
    // 1 MiB runs at 10..=57, a 64 B run at 58 (59..=63 committed ahead).
    let ps: Vec<_> = (0..3 * 64).map(|_| alloc(&h, small)).collect();
    let pm: Vec<_> = (0..3 * 3).map(|_| alloc(&h, mid)).collect();
    let pb: Vec<_> = (0..3).map(|_| alloc(&h, big)).collect();
    let tiny = alloc(&h, lay(64, 8));
    let (large, dead) = (lay((2 << 20) + 1, 8), lay(3 << 20, 8));
    let pl = alloc(&h, large);
    let pd = alloc(&h, dead);
    assert_eq!(h.stats().segments, 1);
    let seg: *mut SegmentHeader = seg_of(ps[0].as_ptr());
    let span = |p: NonNull<u8>| {
        assert_eq!(seg_of(p.as_ptr()), seg);
        seg_off(p) / SPAN
    };
    assert_eq!(
        (span(ps[0]), span(pm[0]), span(pb[0]), span(tiny)),
        (1, 4, 10, 58)
    );
    // Survivors: 1 KiB objects in runs 1 and 3, one 40 KiB object in run 2,
    // the middle 1 MiB block, and the LARGE block. (block, len, run base,
    // run spans)
    let live = [
        (ps[5], 1024, ps[0], 1),
        (ps[2 * 64 + 63], 1024, ps[2 * 64], 1),
        (pm[4], 40 << 10, pm[3], 2),
        (pb[1], 1 << 20, pb[1], 16),
    ];
    let samples = |len: usize| [0, 1, len / 3, len / 2, len - 2, len - 1];
    let pattern = |k: usize, i: usize| (k * 31 + i * 7 + 1) as u8;
    let all = live
        .iter()
        .map(|&(p, len, ..)| (p, len))
        .chain([(pl, large.size().get())]);
    for (k, (p, len)) in all.clone().enumerate() {
        for (i, off) in samples(len).into_iter().enumerate() {
            unsafe { p.as_ptr().add(off).write(pattern(k, i)) };
        }
    }
    // Free the rest: run 2 of 1 KiB (cached), runs 1 and 3 of 40 KiB (the
    // first cached, the other queued), 1 MiB runs 1 and 3 (likewise), the
    // 64 B run (cached), the second LARGE block (released at once).
    let survivors: Vec<_> = live.iter().map(|l| l.0).collect();
    for (blocks, l) in [(&ps, small), (&pm, mid), (&pb, big)] {
        for &p in blocks.iter().filter(|p| !survivors.contains(p)) {
            unsafe { h.deallocate(p, l) };
        }
    }
    unsafe {
        h.deallocate(tiny, lay(64, 8));
        h.deallocate(pd, dead);
    }
    assert_eq!(h.stats().decommit_calls, 0);
    assert_eq!(h.inner.cached_spans(), 1 + 2 + 16 + 1);
    h.trim();
    h.inner.check_invariants(true);
    let s = h.stats();
    // Contents intact.
    for (k, (p, len)) in all.enumerate() {
        for (i, off) in samples(len).into_iter().enumerate() {
            assert_eq!(
                unsafe { p.as_ptr().add(off).read() },
                pattern(k, i),
                "block {k}"
            );
        }
    }
    // Live runs committed; every other data span decommitted.
    let mut live_spans = 0u64;
    for &(_, _, base, k) in &live {
        assert!(hp.is_committed(base, k * SPAN));
        live_spans |= ((1u64 << k) - 1) << span(base);
    }
    assert_eq!(live_spans.count_ones(), 1 + 1 + 2 + 16);
    for i in 1..64 {
        let p = unsafe { NonNull::new_unchecked(seg.cast::<u8>().add(i * SPAN)) };
        assert_eq!(
            hp.is_committed(p, SPAN),
            live_spans & (1 << i) != 0,
            "span {i}"
        );
    }
    // The LARGE reservation: header page, then the 4096-rounded object.
    let large_len = HDR + ((2 << 20) + 4096);
    assert_eq!(seg_off(pl), HDR);
    let lbase = unsafe { NonNull::new_unchecked(pl.as_ptr().sub(HDR)) };
    assert!(hp.is_committed(lbase, large_len));
    assert_eq!((s.segments, s.large_reservations), (1, 1));
    assert_eq!(s.committed, HDR + 20 * SPAN + large_len);
    check_pages(&h, &hp);
    for (p, len, ..) in live {
        let l = lay(len, 8);
        unsafe { h.deallocate(p, l) };
    }
    unsafe { h.deallocate(pl, large) };
    h.trim();
    assert_eq!(h.stats().committed, HDR);
    check_pages(&h, &hp);
}

/// Determ's case (design §4.3): 17 heaps (2 under Miri) over one explicit-commit
/// `HeapPages`, each filled with mixed sizes (16 B .. 1 MiB and LARGE),
/// all freed (half of the heaps inside a bulk-free guard, one of them
/// trimmed while its guard is still active), then trimmed. Afterwards each
/// heap commits exactly `hdr_bytes` (its header pages, `HDR` here) per
/// remaining segment, keeps at most `keep_empty_segments` segments, and
/// `HeapPages`' own commit and reservation counts equal the sum over the
/// heaps.
#[test]
fn seventeen_heaps_trim_to_headers() {
    let hp = HeapPages::new().explicit_commit();
    // Under Miri, two heaps (each case below still runs).
    let n_heaps = if cfg!(miri) { 2 } else { 17 };
    let heaps: Vec<_> = (0..n_heaps).map(|_| SpanHeap::new(&hp)).collect();
    let per_heap = if cfg!(miri) { 24 } else { 1500 };
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for (i, h) in heaps.iter().enumerate() {
        let mut live = Vec::new();
        for _ in 0..per_heap {
            let r = rnd();
            let size = match r % 16 {
                0..=9 => 16 + (r >> 8) as usize % 1009,
                10..=13 => 1 + (r >> 8) as usize % (64 << 10),
                14 => 1 + (r >> 8) as usize % (1 << 20),
                _ if cfg!(miri) => (1 << 20) + 1 + (r >> 8) as usize % (8 << 10),
                _ => (1 << 20) + 1 + (r >> 8) as usize % (2 << 20),
            };
            let l = lay(size, 8);
            live.push((alloc(h, l), l));
        }
        // Scattered free order.
        for k in (1..live.len()).rev() {
            live.swap(k, (rnd() % (k as u64 + 1)) as usize);
        }
        let guard = (i % 2 == 0).then(|| h.bulk_free());
        if i == if cfg!(miri) { 0 } else { 4 } {
            // Trim with the guard still active, half freed.
            let rest = live.split_off(live.len() / 2);
            for (p, l) in rest {
                unsafe { h.deallocate(p, l) };
            }
            h.trim();
            h.inner.check_invariants(true);
        }
        for (p, l) in live {
            unsafe { h.deallocate(p, l) };
        }
        drop(guard);
        h.trim();
        h.inner.check_invariants(true);
    }
    let (mut committed, mut reserved) = (0, 0);
    for h in &heaps {
        let s = h.stats();
        assert_eq!((s.in_use, s.requested, s.large_reservations), (0, 0, 0));
        assert!(s.segments <= h.config().keep_empty_segments, "{s:?}");
        assert!(s.committed <= s.segments * HDR, "{s:?}");
        assert_eq!(s.committed, s.segments * HDR, "{s:?}");
        committed += s.committed;
        reserved += s.reserved;
    }
    assert_eq!(hp.committed_bytes(), Some(committed));
    assert_eq!(hp.reserved_bytes(), reserved);
    drop(heaps);
    assert_eq!(hp.live_reservations(), 0);
}

/// A refused LARGE commit whose cleanup release is refused too: the
/// fresh reservation leaks uncounted, only `os_failures` changes (a debug
/// assertion in debug builds, `AllocError` otherwise), and the heap keeps
/// working.
#[cfg(feature = "std")]
#[test]
fn large_refused_commit_and_refused_cleanup_release() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let l = lay(2 << 20, 8);
    hp.fail_commit_after(Some(0));
    hp.fail_release_after(Some(0));
    let r = catch(|| h.allocate(l));
    hp.fail_commit_after(None);
    hp.fail_release_after(None);
    // A debug assertion in debug builds, `AllocError` otherwise.
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    if let Ok(r) = r {
        assert_eq!(r, Err(AllocError));
    }
    let s = h.stats();
    assert_eq!(
        s,
        SpanHeapStats {
            os_failures: 1,
            ..SpanHeapStats::default()
        }
    );
    assert_eq!(hp.live_reservations(), 1); // the leaked reservation
    h.inner.check_invariants(true);
    let p = alloc(&h, l);
    unsafe { h.deallocate(p, l) };
    assert_eq!(h.stats().large_reservations, 0);
    assert_eq!(hp.live_reservations(), 1);
}

/// The direct `allocator_api2` impl on LARGE blocks: `allocate_zeroed`
/// zeroes a reservation that held dirty bytes before, `grow_zeroed` in
/// place zeroes exactly the new tail after an in-place shrink left dirty
/// bytes there, and alignment-changing `grow` / `shrink` move between a
/// size class, LARGE-by-alignment and LARGE-by-size, keeping the contents
/// and reporting exact lengths.
#[test]
fn direct_api2_large_zeroing_and_alignment_changes() {
    use allocator_api2::alloc::Allocator as Api2;
    use core::alloc::Layout;
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let ly = |s, a| Layout::from_size_align(s, a).unwrap();
    // `allocate_zeroed` after a dirty block of the same layout.
    let l1 = ly((2 << 20) + 4000, 8);
    let b = Api2::allocate(&h, l1).unwrap();
    fill(b.cast(), l1.size(), 0xEE);
    unsafe { Api2::deallocate(&h, b.cast(), l1) };
    let b = Api2::allocate_zeroed(&h, l1).unwrap();
    assert_eq!(b.len(), l1.size());
    check(b.cast(), l1.size(), 0);
    fill(b.cast(), l1.size(), 0xEE);
    // In-place shrink, then in-place `grow_zeroed` over the dirty tail.
    let l2 = ly((2 << 20) + 10, 8);
    let b2 = unsafe { Api2::shrink(&h, b.cast(), l1, l2) }.unwrap();
    assert_eq!((b2.cast::<u8>(), b2.len()), (b.cast::<u8>(), l2.size()));
    let b3 = unsafe { Api2::grow_zeroed(&h, b2.cast(), l2, l1) }.unwrap();
    assert_eq!((b3.cast::<u8>(), b3.len()), (b.cast::<u8>(), l1.size()));
    let p = b3.cast::<u8>();
    check(p, l2.size(), 0xEE);
    check(
        unsafe { NonNull::new_unchecked(p.as_ptr().add(l2.size())) },
        l1.size() - l2.size(),
        0,
    );
    // Alignment changes: LARGE by size -> LARGE by size and alignment ->
    // LARGE by alignment only -> a size class -> LARGE by alignment.
    let l4 = ly(l1.size(), 256 << 10);
    let b4 = unsafe { Api2::grow(&h, p, l1, l4) }.unwrap();
    assert_eq!(b4.len(), l4.size());
    assert_eq!(b4.cast::<u8>().as_ptr() as usize % (256 << 10), 0);
    check(b4.cast(), l2.size(), 0xEE);
    let l5 = ly(100, 128 << 10);
    let b5 = unsafe { Api2::shrink(&h, b4.cast(), l4, l5) }.unwrap();
    assert_eq!(b5.len(), 100);
    assert_eq!(b5.cast::<u8>().as_ptr() as usize % (128 << 10), 0);
    check(b5.cast(), 100, 0xEE);
    let l6 = ly(50, 8);
    let b6 = unsafe { Api2::shrink(&h, b5.cast(), l5, l6) }.unwrap();
    assert_eq!(h.stats().large_reservations, 0);
    check(b6.cast(), 50, 0xEE);
    let l7 = ly(60, 1 << 21);
    let b7 = unsafe { Api2::grow_zeroed(&h, b6.cast(), l6, l7) }.unwrap();
    assert_eq!(b7.cast::<u8>().as_ptr() as usize % (1 << 21), 0);
    check(b7.cast(), 50, 0xEE);
    check(
        unsafe { NonNull::new_unchecked(b7.cast::<u8>().as_ptr().add(50)) },
        10,
        0,
    );
    assert_eq!(h.stats().large_reservations, 1);
    unsafe { Api2::deallocate(&h, b7.cast(), l7) };
    let s = h.stats();
    assert_eq!((s.in_use, s.requested, s.large_reservations), (0, 0, 0));
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
}

/// A guard owns a handle: while it lives (a leaked guard: forever) the heap
/// is not dropped even when every other handle is, so nothing is released.
#[test]
fn guard_keeps_the_heap_alive() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(100, 8);
    let p = alloc(&h, l);
    let g = core::mem::ManuallyDrop::new(h.bulk_free());
    drop(h);
    // The last user handle is gone; the guard's handle still frees.
    assert_eq!(hp.live_reservations(), 1);
    unsafe { SpanHeap::<&HeapPages>::deallocate_unowned(p, l) };
    assert_eq!(g.heap().stats().in_use, 0);
    assert_eq!(hp.live_reservations(), 1);
    drop(core::mem::ManuallyDrop::into_inner(g));
    assert_eq!(hp.live_reservations(), 0);
}

/// A move in `grow` whose free of the old block is refused by the source
/// completes in every build: the new block is returned, the old
/// reservation stays (flagged, counted in `os_failures`) for `trim`, and no
/// debug assertion fires after the new block exists (which would leak it
/// and let the caller free the old block again).
#[test]
fn refused_release_during_a_move_does_not_panic() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let (l1, l2) = (lay(2 << 20, 8), lay(5 << 20, 8));
    let p = alloc(&h, l1);
    unsafe { p.as_ptr().write_bytes(0x5A, 2 << 20) };
    hp.fail_release_after(Some(0));
    let q = unsafe { Allocator::grow(&h, p, l1, l2) }
        .unwrap()
        .cast::<u8>();
    assert_ne!(p, q);
    assert_eq!(unsafe { *q.as_ptr().add((2 << 20) - 1) }, 0x5A);
    let s = h.stats();
    assert_eq!((s.os_failures, s.large_reservations), (1, 2));
    h.inner.check_invariants(true);
    hp.fail_release_after(None);
    h.trim();
    assert_eq!(h.stats().large_reservations, 1);
    check_pages(&h, &hp);
    unsafe { h.deallocate(q, l2) };
    assert_eq!(h.stats().large_reservations, 0);
}

/// A source that panics while a move in `grow` frees the old block unwinds
/// out of `quietly`; the refusal assertion must be on again afterwards (a
/// drop guard restores it), so a later refused release still panics in
/// debug builds. The old block is freed (a second free is caught) and the
/// new one leaks.
#[cfg(feature = "std")]
#[test]
fn quiet_refusals_restored_after_a_source_panic_in_a_move() {
    let hp = HeapPages::new().explicit_commit();
    let src = PanicOnce {
        inner: &hp,
        op: Cell::new(None),
    };
    let h = SpanHeap::new(&src);
    let (l1, l2) = (lay(2 << 20, 8), lay(5 << 20, 8));
    let p = alloc(&h, l1);
    src.op.set(Some("release"));
    assert!(catch(|| unsafe { Allocator::grow(&h, p, l1, l2) }).is_err());
    let s = h.stats();
    assert_eq!((s.large_reservations, s.in_use), (2, 5 << 20));
    let e = catch(|| unsafe { h.deallocate(p, l1) }).unwrap_err();
    assert!(panic_msg(e).contains("already freed"));
    // A refused release now: the debug assertion fires again.
    let q = alloc(&h, l1);
    hp.fail_release_after(Some(0));
    let r = catch(|| unsafe { h.deallocate(q, l1) });
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    hp.fail_release_after(None);
    h.trim();
    assert_eq!(h.stats().large_reservations, 1); // the leaked new block
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
    // Dropping with the leaked block panics in debug builds; it still
    // releases everything.
    let _ = catch(move || drop(h));
    assert_eq!(hp.live_reservations(), 0);
}

/// An alignment-changing `grow` / `shrink` / `grow_zeroed` through the
/// direct `allocator_api2` impl frees the old block quietly, like the forge
/// `grow` / `shrink`: a refused release or decommit there is counted but
/// never panics once the new block exists.
#[test]
fn api2_realigning_move_with_refused_free_does_not_panic() {
    use allocator_api2::alloc::Allocator as Api2;
    use core::alloc::Layout;
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 0, 1));
    let ly = |s, a| Layout::from_size_align(s, a).unwrap();
    // LARGE -> LARGE with another alignment; the old release is refused.
    let (l1, l2) = (ly(2 << 20, 8), ly(3 << 20, 256 << 10));
    let p = Api2::allocate(&h, l1).unwrap().cast::<u8>();
    unsafe { p.as_ptr().write(0x5A) };
    hp.fail_release_after(Some(0));
    let q = unsafe { Api2::grow(&h, p, l1, l2) }.unwrap();
    hp.fail_release_after(None);
    assert_eq!(q.len(), l2.size());
    assert_eq!(q.cast::<u8>().as_ptr() as usize % (256 << 10), 0);
    assert_eq!(unsafe { *q.cast::<u8>().as_ptr() }, 0x5A);
    assert_eq!(h.stats().os_failures, 1);
    // Size class -> size class with another alignment; the emptied run's
    // decommit (keep budget 0) is refused.
    let (l3, l4, l5) = (ly(1000, 8), ly(100, 64), ly(200, 128));
    let a = Api2::allocate(&h, l3).unwrap().cast::<u8>();
    unsafe { a.as_ptr().write(0x6B) };
    hp.fail_decommit_after(Some(0));
    let b = unsafe { Api2::shrink(&h, a, l3, l4) }.unwrap();
    hp.fail_decommit_after(None);
    assert_eq!(b.len(), 100);
    assert_eq!(b.cast::<u8>().as_ptr() as usize % 64, 0);
    assert_eq!(unsafe { *b.cast::<u8>().as_ptr() }, 0x6B);
    assert_eq!(h.stats().os_failures, 2);
    unsafe { b.cast::<u8>().as_ptr().add(50).write_bytes(0xEE, 50) };
    hp.fail_decommit_after(Some(0));
    let c = unsafe { Api2::grow_zeroed(&h, b.cast(), l4, l5) }.unwrap();
    hp.fail_decommit_after(None);
    assert_eq!(c.len(), 200);
    assert_eq!(c.cast::<u8>().as_ptr() as usize % 128, 0);
    check(c.cast(), 1, 0x6B);
    check(
        unsafe { NonNull::new_unchecked(c.cast::<u8>().as_ptr().add(50)) },
        50,
        0xEE,
    );
    check(
        unsafe { NonNull::new_unchecked(c.cast::<u8>().as_ptr().add(100)) },
        100,
        0,
    );
    assert_eq!(h.stats().os_failures, 3);
    h.inner.check_invariants(true);
    unsafe {
        Api2::deallocate(&h, c.cast(), l5);
        Api2::deallocate(&h, q.cast(), l2);
    }
    h.trim();
    let s = h.stats();
    assert_eq!((s.in_use, s.requested, s.large_reservations), (0, 0, 0));
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
}

/// A move in `grow` / `shrink` with an `old` layout the block does not have
/// panics before the new block is allocated (every build), so nothing
/// leaks and the heap is unchanged; in debug builds so does a block of
/// another heap (its refusals would not be silenced).
#[cfg(feature = "std")]
#[test]
fn move_with_a_wrong_old_layout_panics_before_allocating() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let (ls, ll) = (lay(100, 8), lay(2 << 20, 8));
    let small = alloc(&h, ls);
    let large = alloc(&h, ll);
    let before = (h.stats(), hp.live_reservations(), hp.committed_bytes());
    let cases = [
        (small, lay(500, 8), lay(5000, 8)),        // another size class
        (small, lay(3 << 20, 8), lay(50, 8)),      // LARGE layout, small block
        (large, lay(100, 8), lay(5000, 8)),        // size class, LARGE block
        (large, lay(3 << 20, 8), lay(50, 8)),      // LARGE size differs
        (large, lay(3 << 20, 8), lay(9 << 20, 8)), // LARGE, both LARGE
    ];
    for (i, &(p, old, new)) in cases.iter().enumerate() {
        let r = catch(|| unsafe {
            if new.size() >= old.size() {
                Allocator::grow(&h, p, old, new)
            } else {
                Allocator::shrink(&h, p, old, new)
            }
        });
        let msg = panic_msg(r.unwrap_err());
        assert!(msg.contains("does not match"), "case {i}: {msg}");
        let now = (h.stats(), hp.live_reservations(), hp.committed_bytes());
        assert_eq!(now, before, "case {i}");
    }
    #[cfg(debug_assertions)]
    {
        let h2 = SpanHeap::new(&hp);
        let other = alloc(&h2, ls);
        let (s1, s2) = (h.stats(), h2.stats());
        let r = catch(|| unsafe { Allocator::grow(&h, other, ls, lay(5000, 8)) });
        assert!(panic_msg(r.unwrap_err()).contains("another heap"));
        assert_eq!((h.stats(), h2.stats()), (s1, s2));
        unsafe { h2.deallocate(other, ls) };
    }
    unsafe {
        h.deallocate(small, ls);
        h.deallocate(large, ll);
    }
    h.inner.check_invariants(true);
}

/// A free with the right class (or LARGE size) but a size above every live
/// request overflows `requested`: in debug builds that panic must come
/// before the free changes anything, so the block stays live (it was put
/// on its run's free list first, and the next allocation handed it out
/// again while the caller still held it).
#[cfg(all(feature = "std", debug_assertions))]
#[test]
fn wrong_size_free_panics_before_any_change() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    // Small: 100 and 112 B share the 112 B class.
    let (l, wrong) = (lay(100, 8), lay(112, 8));
    let p = alloc(&h, l);
    let before = h.stats();
    let r = catch(|| unsafe { SpanHeap::<&HeapPages>::deallocate_unowned(p, wrong) });
    assert!(panic_msg(r.unwrap_err()).contains("overflow"));
    assert_eq!(h.stats(), before);
    h.inner.check_invariants(true);
    let q = alloc(&h, l);
    assert_ne!(q, p, "the block was put on the free list");
    unsafe {
        h.deallocate(q, l);
        h.deallocate(p, l);
    }
    // LARGE: both sizes round to the same 4096 multiple.
    let (l, wrong) = (lay((2 << 20) + 100, 8), lay((2 << 20) + 200, 8));
    let p = alloc(&h, l);
    let before = (h.stats(), hp.live_reservations(), hp.committed_bytes());
    let r = catch(|| unsafe { SpanHeap::<&HeapPages>::deallocate_unowned(p, wrong) });
    assert!(panic_msg(r.unwrap_err()).contains("overflow"));
    assert_eq!(
        (h.stats(), hp.live_reservations(), hp.committed_bytes()),
        before
    );
    h.inner.check_invariants(true);
    unsafe { h.deallocate(p, l) };
    assert_eq!((h.stats().in_use, h.stats().requested), (0, 0));
    check_pages(&h, &hp);
    h.inner.check_invariants(true);
}

/// The same wrong size in a move panics before the new block exists (the
/// move's free would otherwise overflow `requested` after allocating:
/// the new block leaked and the caller freed the old one again).
#[cfg(all(feature = "std", debug_assertions))]
#[test]
fn move_with_a_wrong_size_panics_before_allocating() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    for (l, wrong, new) in [
        (lay(100, 8), lay(112, 8), lay(5000, 8)),
        (
            lay((2 << 20) + 100, 8),
            lay((2 << 20) + 200, 8),
            lay(9 << 20, 8),
        ),
    ] {
        let p = alloc(&h, l);
        let before = (h.stats(), hp.live_reservations(), hp.committed_bytes());
        let r = catch(|| unsafe { Allocator::grow(&h, p, wrong, new) });
        assert!(panic_msg(r.unwrap_err()).contains("exceeds the requested bytes"));
        assert_eq!(
            (h.stats(), hp.live_reservations(), hp.committed_bytes()),
            before
        );
        h.inner.check_invariants(true);
        unsafe { h.deallocate(p, l) };
    }
    check_pages(&h, &hp);
}

/// An in-place resize within a class makes the free path's checks first
/// (design §4.4): a wrong `old` class, a LARGE block, a double-freed last
/// object, an interior pointer or a block of another heap (the last two in
/// debug builds) panic with nothing changed. Before the fix the in-place
/// path only adjusted `requested`, so each of these silently drifted it.
#[cfg(feature = "std")]
#[test]
fn in_place_resize_checks_the_block_before_any_change() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::new(&hp);
    let (l500, l100, l110) = (lay(500, 8), lay(100, 8), lay(110, 8));
    let big = lay(2 << 20, 8);
    let p500 = alloc(&h, l500);
    let pl = alloc(&h, big);
    // A run whose only object is freed: cached, recorded `FREE_CLASS`.
    let freed = alloc(&h, l100);
    unsafe { h.deallocate(freed, l100) };
    let mut cases = std::vec![
        // 100 and 110 share the 112 B class; the block is in the 512 B one.
        (p500, l100, l110, "does not match"),
        (p500, l110, l100, "does not match"),
        // A size-class layout for a LARGE block.
        (pl, l100, l110, "does not match"),
        // The last object of its run, already freed.
        (freed, l100, l110, "double free"),
    ];
    #[cfg(debug_assertions)]
    {
        let interior = unsafe { NonNull::new_unchecked(p500.as_ptr().add(16)) };
        cases.push((interior, l500, lay(510, 8), "not an object start"));
    }
    for (i, &(p, old, new, want)) in cases.iter().enumerate() {
        let before = (h.stats(), hp.calls());
        let r = catch(|| unsafe {
            if new.size() >= old.size() {
                Allocator::grow(&h, p, old, new)
            } else {
                Allocator::shrink(&h, p, old, new)
            }
        });
        let msg = panic_msg(r.unwrap_err());
        assert!(msg.contains(want), "case {i}: {msg}");
        assert_eq!((h.stats(), hp.calls()), before, "case {i}");
        h.inner.check_invariants(true);
    }
    #[cfg(debug_assertions)]
    {
        let h2 = SpanHeap::new(&hp);
        let other = alloc(&h2, l100);
        let (s1, s2) = (h.stats(), h2.stats());
        let r = catch(|| unsafe { Allocator::grow(&h, other, l100, l110) });
        assert!(panic_msg(r.unwrap_err()).contains("another heap"));
        assert_eq!((h.stats(), h2.stats()), (s1, s2));
        let pl2 = alloc(&h2, big);
        let (s1b, s2b) = (h.stats(), h2.stats());
        let r = catch(|| unsafe { Allocator::grow(&h, pl2, big, lay((2 << 20) + 1, 8)) });
        assert!(panic_msg(r.unwrap_err()).contains("another heap"));
        assert_eq!((h.stats(), h2.stats()), (s1b, s2b));
        unsafe {
            h2.deallocate(other, l100);
            h2.deallocate(pl2, big);
        }
        assert_eq!(h2.stats().in_use, 0);
    }
    // The right layouts still resize in place and free.
    let g = unsafe { Allocator::grow(&h, p500, l500, lay(510, 8)) }.unwrap();
    assert_eq!(g.cast::<u8>(), p500);
    unsafe {
        h.deallocate(p500, lay(510, 8));
        h.deallocate(pl, big);
    }
    assert_eq!((h.stats().in_use, h.stats().requested), (0, 0));
    h.inner.check_invariants(true);
}

/// A source refusing about one `decommit` / `release` in `every`, on a
/// pseudo-random schedule; it never panics.
struct Refusing<'a> {
    inner: &'a HeapPages,
    x: Cell<u64>,
    every: u64,
}

impl Refusing<'_> {
    fn refuse(&self) -> bool {
        let mut x = self.x.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.x.set(x);
        x % self.every == 0
    }
}

// SAFETY: forwards to `HeapPages`, or refuses before doing anything (a
// refused release leaves the reservation unchanged: clause 7).
unsafe impl PageSource for Refusing<'_> {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        self.inner.reserve(len, align)
    }
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        unsafe { self.inner.commit(ptr, len) }
    }
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        !self.refuse() && unsafe { self.inner.decommit(ptr, len) }
    }
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        !self.refuse() && unsafe { self.inner.release(ptr, len) }
    }
    fn commit_is_implicit(&self) -> bool {
        self.inner.commit_is_implicit()
    }
}

/// The keep budget under refusals (design §4.2, §10 notes 8 and 25): with
/// a source refusing up to every second `decommit` / `release` (and the
/// debug refusal assertion silenced, as in a release build), every pass
/// still terminates and `held <= keep_committed_spans` holds after every
/// completed operation outside a guard, cached-run evictions included.
/// `policy_invariants_hold_under_random_ops` skips that check whenever its
/// source refuses, because there a debug panic cuts the pass short.
#[cfg(feature = "std")]
#[test]
fn keep_budget_holds_after_every_op_despite_refusals() {
    let n = if cfg!(miri) { 40 } else { 3000 };
    let keeps: &[usize] = if cfg!(miri) {
        &[1]
    } else {
        &[0, 1, 2, 3, 5, 16]
    };
    let pairs: &[(usize, usize)] = if cfg!(miri) {
        &[(0, 4)]
    } else {
        &[(0, 1), (1, 4), (2, 16)]
    };
    let everies: &[u64] = if cfg!(miri) { &[2] } else { &[2, 3, 5] };
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    for &keep in keeps {
        for &(segs, ahead) in pairs {
            for explicit in [false, true] {
                if cfg!(miri) && !explicit {
                    continue;
                }
                for &every in everies {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let hp = if explicit {
                        HeapPages::new().explicit_commit()
                    } else {
                        HeapPages::new()
                    };
                    let src = Refusing {
                        inner: &hp,
                        x: Cell::new(seed | 1),
                        every,
                    };
                    let h = SpanHeap::with_config(&src, cfg(keep, segs, ahead));
                    let mut x = seed.rotate_left(17) | 1;
                    let mut rnd = move || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    let mut live: Vec<(NonNull<u8>, NonZeroLayout)> = Vec::new();
                    let mut guards = Vec::new();
                    for step in 0..n {
                        let r = rnd();
                        let free_bias = if (step / (n / 8).max(1)) % 2 == 0 {
                            4
                        } else {
                            7
                        };
                        match r % 32 {
                            0 if guards.len() < 2 => guards.push(h.bulk_free()),
                            1 if !guards.is_empty() => {
                                let g = guards.pop().unwrap();
                                h.inner.quietly(move || drop(g));
                            }
                            2 => h.inner.quietly(|| h.trim()),
                            _ if !live.is_empty() && r % 10 < free_bias => {
                                let i = (rnd() % live.len() as u64) as usize;
                                let (p, l) = live.swap_remove(i);
                                h.inner.quietly(|| unsafe { h.deallocate(p, l) });
                            }
                            _ => {
                                let size = match r % 8 {
                                    0..=4 => 1 + (r >> 8) as usize % 1024,
                                    5 | 6 => 1 + (r >> 8) as usize % (16 << 10),
                                    _ => 1 + (r >> 8) as usize % (1 << 20),
                                };
                                let l = lay(size, 1 << ((r >> 40) % 8));
                                live.push((alloc(&h, l), l));
                            }
                        }
                        h.inner.check_invariants(true);
                        check_pages(&h, &hp);
                    }
                    for (p, l) in live {
                        h.inner.quietly(|| unsafe { h.deallocate(p, l) });
                        h.inner.check_invariants(true);
                    }
                    for g in guards {
                        h.inner.quietly(move || drop(g));
                        h.inner.check_invariants(true);
                    }
                    assert!(h.stats().os_failures > 0, "the source refused nothing");
                    h.inner.quietly(|| h.trim());
                    h.inner.check_invariants(true);
                    check_pages(&h, &hp);
                    // Drop reports a refused release with a debug assertion.
                    let _ = catch(move || drop(h));
                }
            }
        }
    }
}

/// The run search index (design §4.1, note 32) picks the segment the
/// linear creation-order scan picked, at every `new_run`: test builds
/// compare the two inside `new_run`, and `check_invariants` recomputes the
/// index from the table. The sequence grows past 64 and 128 segments (so
/// the summary level and multi-word shifts are used), then releases
/// segments at the front, in the middle, at word boundaries and at random
/// while it keeps allocating and freeing runs of 1, 2 and 16 spans.
/// Under Miri it stays just past 64 segments.
#[test]
fn segment_search_index_matches_linear_scan() {
    let (target, steps) = if cfg!(miri) { (66, 300) } else { (140, 6000) };
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(8, 0, 4));
    let sizes = [1 << 20, 1 << 20, K64, 2 * K64, 40 << 10, 3000, 64];
    let mut live: Vec<(NonNull<u8>, NonZeroLayout)> = Vec::new();
    let mut x = 0x5851_F42D_4C95_7F2Du64;
    let mut rnd = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    let base = |p: NonNull<u8>| p.as_ptr() as usize & !(SEG - 1);
    // Free every live block of the segment holding `live[i]`.
    let empty_segment = |live: &mut Vec<(NonNull<u8>, NonZeroLayout)>, i: usize| {
        let b = base(live[i].0);
        live.retain(|&(p, l)| {
            let keep = base(p) != b;
            if !keep {
                unsafe { h.deallocate(p, l) };
            }
            keep
        });
    };
    while h.stats().segments < target {
        let l = lay(
            if rnd(8) == 0 {
                sizes[rnd(sizes.len())]
            } else {
                1 << 20
            },
            8,
        );
        live.push((alloc(&h, l), l));
    }
    h.inner.check_invariants(true);
    // Releases at the front, at and around word boundaries, in the middle.
    let mut order: Vec<usize> = live.iter().map(|&(p, _)| base(p)).collect();
    order.dedup();
    for pick in [0, 63, 64, 1, order.len() / 2] {
        if let Some(&b) = order.get(pick) {
            if let Some(i) = live.iter().position(|&(p, _)| base(p) == b) {
                empty_segment(&mut live, i);
            }
        }
    }
    h.inner.check_invariants(true);
    let built = h.inner.runs_built();
    for step in 0..steps {
        match rnd(20) {
            0..=8 => {
                let l = lay(sizes[rnd(sizes.len())], 8);
                live.push((alloc(&h, l), l));
            }
            9..=16 if !live.is_empty() => {
                let (p, l) = live.swap_remove(rnd(live.len()));
                unsafe { h.deallocate(p, l) };
            }
            17 | 18 if !live.is_empty() => {
                let i = rnd(live.len());
                empty_segment(&mut live, i);
            }
            19 => h.trim(),
            _ => {}
        }
        if step % 50 == 0 {
            h.inner.check_invariants(true);
        }
    }
    assert!(h.inner.runs_built() > built + steps / 10);
    for (p, l) in live {
        unsafe { h.deallocate(p, l) };
    }
    h.trim();
    h.inner.check_invariants(true);
    assert_eq!(h.stats().segments, 0);
}
