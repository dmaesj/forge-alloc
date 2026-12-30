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
fn check_pages(h: &SpanHeap<&HeapPages>, hp: &HeapPages) {
    let s = h.stats();
    if let Some(c) = hp.committed_bytes() {
        assert_eq!(s.committed, c, "{s:?}");
    }
    assert_eq!(s.reserved, hp.reserved_bytes());
    assert_eq!(s.segments, hp.live_reservations());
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

/// The retire FIFO decommits the oldest spans above the keep budget, one
/// syscall per contiguous range.
#[test]
fn keep_budget_decommits_oldest_first() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(2, 1, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..6).map(|_| alloc(&h, l)).collect();
    assert_eq!(h.stats().commit_calls, 7);
    unsafe {
        h.deallocate(ps[0], l);
        h.deallocate(ps[1], l);
    }
    assert_eq!(h.stats().decommit_calls, 0);
    unsafe { h.deallocate(ps[2], l) };
    // Three queued, keep 2: the oldest (span 1) goes.
    assert_eq!(h.stats().decommit_calls, 1);
    assert!(!hp.is_committed(ps[0], SPAN));
    assert!(hp.is_committed(ps[1], 2 * SPAN));
    check_pages(&h, &hp);
    unsafe { h.deallocate(ps[3], l) };
    assert_eq!(h.stats().decommit_calls, 2);
    assert!(!hp.is_committed(ps[1], SPAN));
    check_pages(&h, &hp);
    // Reuse takes a committed span (no commit call).
    let before = h.stats().commit_calls;
    let q = alloc(&h, l);
    assert_eq!(q, ps[2]);
    assert_eq!(h.stats().commit_calls, before);
    unsafe {
        h.deallocate(q, l);
        h.deallocate(ps[4], l);
        h.deallocate(ps[5], l);
    }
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
/// whole segment decommits (one call) and, past the empty-segment budget,
/// is released.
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

/// Spans are reused in segment creation order, not FIFO order.
#[test]
fn reuse_in_segment_creation_order() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..70).map(|_| alloc(&h, l)).collect();
    unsafe {
        h.deallocate(ps[66], l); // segment 2
        h.deallocate(ps[10], l); // segment 1
    }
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
    let h = SpanHeap::with_config(&hp, cfg(1, 4, 1));
    let l = lay(K64, 1);
    let ps: Vec<_> = (0..2 * 63).map(|_| alloc(&h, l)).collect();
    assert_eq!(h.stats().segments, 2);
    unsafe {
        h.deallocate(ps[0], l); // segment 1: queued, committed
        h.deallocate(ps[63], l); // segment 2: queued; segment 1's decommits
    }
    assert_eq!(h.stats().decommit_calls, 1);
    let before = h.stats().commit_calls;
    assert_eq!(alloc(&h, l), ps[63]);
    assert_eq!(h.stats().commit_calls, before);
    // Only the decommitted span is left: it is committed again.
    assert_eq!(alloc(&h, l), ps[0]);
    assert_eq!(h.stats().commit_calls, before + 1);
    check_pages(&h, &hp);
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
    check_pages(&h, &hp);
}

/// Releasing a segment from the middle, then the front, of the segment
/// table renumbers the later ones: placement stays in creation order and
/// (debug builds) the table check in the run search passes.
#[test]
fn release_renumbers_segment_table() {
    let hp = HeapPages::new().explicit_commit();
    let h = SpanHeap::with_config(&hp, cfg(0, 0, 1));
    let l = lay(K64, 1);
    let mut ps: Vec<_> = (0..4 * 63).map(|_| alloc(&h, l)).collect();
    assert_eq!(h.stats().segments, 4);
    // Empty segment 2 (slot 1): released.
    for p in ps.drain(63..126) {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!((h.stats().segments, h.stats().release_calls), (3, 1));
    // ps: seg 1 = 0..63, seg 3 = 63..126, seg 4 = 126..189.
    unsafe {
        h.deallocate(ps[150], l); // segment 4
        h.deallocate(ps[100], l); // segment 3
        h.deallocate(ps[5], l); // segment 1
    }
    assert_eq!(alloc(&h, l), ps[5]);
    assert_eq!(alloc(&h, l), ps[100]);
    assert_eq!(alloc(&h, l), ps[150]);
    // Empty segment 1 (slot 0): released; the other two shift down.
    for p in ps.drain(0..63) {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!((h.stats().segments, h.stats().release_calls), (2, 2));
    unsafe {
        h.deallocate(ps[100], l); // segment 4
        h.deallocate(ps[10], l); // segment 3
    }
    assert_eq!(alloc(&h, l), ps[10]);
    assert_eq!(alloc(&h, l), ps[100]);
    check_pages(&h, &hp);
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
    assert_eq!(h.stats().segments, 0);
    assert_eq!(hp.live_reservations(), 0);
    // And a fresh segment starts the table over.
    let p = alloc(&h, l);
    assert_eq!(h.stats().segments, 1);
    unsafe { h.deallocate(p, l) };
}

/// Free list is LIFO; carving is lazy and in address order; a full run
/// leaves the non-full list and a fresh run starts.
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
    // The run with free objects is back at the head: LIFO reuse.
    assert_eq!(alloc(&h, l), ps[3]);
    assert_eq!(alloc(&h, l), ps[7]);
    unsafe { h.deallocate(extra, l) };
    for p in ps {
        unsafe { h.deallocate(p, l) };
    }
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
    for l in [lay((1 << 20) + 1, 1), lay(16, 2 * SPAN), lay(16, SEG)] {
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

fn check(p: NonNull<u8>, n: usize, v: u8) {
    let s = unsafe { core::slice::from_raw_parts(p.as_ptr(), n) };
    assert!(s.iter().all(|&b| b == v));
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
    // Growing past 1 MiB fails and leaves the block intact.
    let before = h.stats();
    assert!(unsafe { h.grow(g, l500, lay(2 << 20, 8)) }.is_err());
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
