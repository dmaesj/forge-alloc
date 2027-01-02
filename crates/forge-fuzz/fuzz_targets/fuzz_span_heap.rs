#![no_main]
//! Fuzz target: `SpanHeap<&HeapPages>` under arbitrary allocate / free /
//! grow / shrink / bulk-free / trim sequences, with a small input-chosen
//! `SpanHeapConfig` (so decommit and release fire often) and `HeapPages`
//! fault injection on reserve / commit / decommit / release.
//!
//! Invariants checked after every op:
//! - every live block keeps its tag pattern (checked before it is freed or
//!   resized, and for all blocks every few ops and at the end): catches
//!   overlap, stray writes and decommit of a live span (`HeapPages` poisons
//!   decommitted memory);
//! - alignment, `owner_id`, `usable_size == class_size`;
//! - `HeapPages::is_committed` over every live block;
//! - `stats().requested` / `stats().in_use` against the model;
//! - the heap's `segments + large_reservations` / `reserved` / (explicit
//!   commit) `committed` against what `HeapPages` holds, allowing only for
//!   reservations leaked by a refused cleanup release (documented);
//! - a failed allocation leaves the stats unchanged (except `os_failures`);
//! - at the end: everything freed and trimmed leaves at most
//!   `keep_empty_segments` segments and no LARGE reservation, and dropping
//!   the heap releases every reservation except documented leaks.
//!
//! A debug-build refusal panic ("the page source refused a ...") is
//! documented behaviour when a decommit / release fault is armed and is
//! accepted (the heap is consistent when it fires); any other panic is a bug.

#[path = "common.rs"]
mod common;

use arbitrary::Arbitrary;
use core::ptr::NonNull;
use forge_alloc::{
    Allocator, BulkFree, Deallocator, HeapPages, NonZeroLayout, SpanHeap, SpanHeapConfig,
    SpanHeapStats,
};
use libfuzzer_sys::fuzz_target;

type Heap<'a> = SpanHeap<&'a HeapPages>;

const MIB: usize = 1 << 20;
/// Cap on the sum of live requested sizes.
const LIVE_CAP: usize = 24 * MIB;
const MAX_OPS: usize = 256;
const REFUSAL: &str = "SpanHeap: the page source refused a";

#[derive(Arbitrary, Debug, Clone, Copy)]
enum SizeSpec {
    Small(u16),
    Medium(u32),
    Large(u32),
    /// A power of two plus a small delta: class boundaries.
    Pow2(u8, i8),
}

impl SizeSpec {
    fn size(self) -> usize {
        match self {
            SizeSpec::Small(v) => 1 + usize::from(v) % 1024,
            SizeSpec::Medium(v) => 1025 + v as usize % (MIB - 1024),
            SizeSpec::Large(v) => MIB + 1 + v as usize % (5 * MIB),
            SizeSpec::Pow2(e, d) => {
                let base = 1usize << (e % 23);
                (base as isize + isize::from(d)).max(1) as usize
            }
        }
    }
}

fn align_of(a: u8) -> usize {
    if a >= 250 {
        // LARGE by alignment: 64 KiB .. 1 MiB.
        1 << (16 + (a - 250) % 5)
    } else {
        1 << (a % 13) // 1 .. 4096
    }
}

#[derive(Arbitrary, Debug, Clone, Copy, Default)]
struct Faults {
    reserve: Option<u8>,
    commit: Option<u8>,
    decommit: Option<u8>,
    release: Option<u8>,
}

#[derive(Arbitrary, Debug)]
struct Cfg {
    keep_committed: u8,
    keep_empty: u8,
    commit_ahead: u8,
    no_huge_pages: bool,
    page: u8,
    explicit: bool,
    faults: Faults,
}

#[derive(Arbitrary, Debug)]
enum Op {
    Alloc(SizeSpec, u8),
    Free(u16, bool),
    Grow(u16, SizeSpec),
    Shrink(u16, u32),
    BulkOpen,
    BulkClose,
    Trim,
    SetFaults(Faults),
    VerifyAll,
}

#[derive(Arbitrary, Debug)]
struct Input {
    cfg: Cfg,
    ops: Vec<Op>,
}

#[derive(Clone, Copy)]
struct Block {
    ptr: NonNull<u8>,
    layout: NonZeroLayout,
    /// Usable length reported by the heap (the class size).
    len: usize,
    id: u32,
}

struct Leaks {
    count: usize,
    reserved: usize,
    committed: usize,
}

fn set_faults(pages: &HeapPages, f: Faults) {
    let b = |o: Option<u8>| o.map(|n| usize::from(n % 32));
    pages.fail_reserve_after(b(f.reserve));
    pages.fail_commit_after(b(f.commit));
    pages.fail_decommit_after(b(f.decommit));
    pages.fail_release_after(b(f.release));
}

fn refusals(pages: &HeapPages) -> usize {
    let c = pages.calls();
    c.decommit_failed + c.release_failed
}

/// Run a heap call; accept only the documented refusal panic, and only if
/// the source really refused something during the call. `Some(r)` if the
/// call returned, `None` if it raised the refusal panic.
fn call<R>(pages: &HeapPages, what: &str, f: impl FnOnce() -> R) -> Option<R> {
    let before = refusals(pages);
    match common::catch(f) {
        Ok(r) => Some(r),
        Err(msg) => {
            if msg.contains(REFUSAL) && refusals(pages) > before {
                None
            } else {
                panic!("{what}: unexpected panic: {msg}");
            }
        }
    }
}

/// Page-rounded range of a block, for `is_committed`.
fn page_range(p: NonNull<u8>, len: usize, page: usize) -> (NonNull<u8>, usize) {
    let a = p.as_ptr().addr();
    let start = a & !(page - 1);
    let end = (a + len).next_multiple_of(page);
    let q = p.as_ptr().with_addr(start);
    (NonNull::new(q).unwrap(), end - start)
}

fn check(heap: &Heap<'_>, pages: &HeapPages, live: &[Block], leaks: &Leaks, page: usize) {
    let s = heap.stats();
    let req: usize = live.iter().map(|b| b.layout.size().get()).sum();
    let cls: usize = live.iter().map(|b| Heap::class_size(b.layout).unwrap()).sum();
    assert_eq!(s.requested, req, "stats.requested != sum of live sizes: {s:?}");
    assert_eq!(s.in_use, cls, "stats.in_use != sum of class sizes: {s:?}");
    for b in live {
        let (p, l) = page_range(b.ptr, b.len, page);
        assert!(
            pages.is_committed(p, l),
            "live block {} at {:p} len {} not committed",
            b.id,
            b.ptr,
            b.len
        );
    }
    assert_eq!(
        pages.live_reservations(),
        s.segments + s.large_reservations + leaks.count,
        "reservation count mismatch: {s:?}"
    );
    assert_eq!(
        pages.reserved_bytes(),
        s.reserved + leaks.reserved,
        "reserved bytes mismatch: {s:?}"
    );
    if let Some(c) = pages.committed_bytes() {
        assert_eq!(c, s.committed + leaks.committed, "committed bytes mismatch: {s:?}");
    }
}

fn stats_eq_but_failures(a: &SpanHeapStats, b: &SpanHeapStats) -> bool {
    let mut b2 = *b;
    b2.os_failures = a.os_failures;
    *a == b2
}

/// After an allocation (or resize) failed: the heap's counters must be
/// unchanged; a reservation may leak only if a release was refused.
fn account_failed_alloc(
    pages: &HeapPages,
    heap: &Heap<'_>,
    before: (SpanHeapStats, usize, usize, usize, usize),
    leaks: &mut Leaks,
) {
    let (s0, n0, r0, c0, rel0) = before;
    let s1 = heap.stats();
    assert!(
        stats_eq_but_failures(&s0, &s1),
        "failed allocation changed the heap's stats:\nbefore {s0:?}\nafter  {s1:?}"
    );
    let n1 = pages.live_reservations();
    let r1 = pages.reserved_bytes();
    let c1 = pages.committed_bytes().unwrap_or(0);
    if n1 != n0 || r1 != r0 || c1 != c0 {
        assert!(
            pages.calls().release_failed > rel0 && n1 > n0,
            "failed allocation changed the source without a refused release: \
             reservations {n0}->{n1}, reserved {r0}->{r1}, committed {c0}->{c1}"
        );
        leaks.count += n1 - n0;
        leaks.reserved += r1 - r0;
        leaks.committed += c1 - c0;
    }
}

fn snapshot(pages: &HeapPages, heap: &Heap<'_>) -> (SpanHeapStats, usize, usize, usize, usize) {
    (
        heap.stats(),
        pages.live_reservations(),
        pages.reserved_bytes(),
        pages.committed_bytes().unwrap_or(0),
        pages.calls().release_failed,
    )
}

fn check_new_block(heap: &Heap<'_>, b: NonNull<[u8]>, layout: NonZeroLayout) -> NonNull<u8> {
    let p = b.cast::<u8>();
    assert_eq!(p.as_ptr().addr() % layout.align().get(), 0, "misaligned block");
    assert_eq!(Some(b.len()), Heap::class_size(layout), "block len != class size");
    assert!(b.len() >= layout.size().get());
    // SAFETY: `p` was just issued by `heap` and is live.
    assert_eq!(unsafe { Heap::owner_id(p) }, heap.id(), "owner_id mismatch");
    // SAFETY: as above, with its own layout.
    assert_eq!(
        unsafe { heap.usable_size(p, layout) },
        Heap::class_size(layout),
        "usable_size != class_size"
    );
    p
}

fuzz_target!(|input: Input| {
    let c = &input.cfg;
    let page = [1024usize, 4096, 4096, 16384, 65536, 131072][usize::from(c.page) % 6];
    let mut pages = HeapPages::with_page_size(page);
    if c.explicit {
        pages = pages.explicit_commit();
    }
    let cfg = SpanHeapConfig {
        keep_committed_spans: usize::from(c.keep_committed % 9),
        keep_empty_segments: usize::from(c.keep_empty % 3),
        commit_ahead_spans: usize::from(c.commit_ahead % 5),
        no_huge_pages: c.no_huge_pages,
    };
    set_faults(&pages, c.faults);
    let heap: Heap<'_> = SpanHeap::with_config(&pages, cfg);
    assert_eq!(heap.config(), cfg);

    let mut live: Vec<Block> = Vec::new();
    let mut guards: Vec<BulkFree<&HeapPages>> = Vec::new();
    let mut leaks = Leaks { count: 0, reserved: 0, committed: 0 };
    let mut next_id: u32 = 1;
    let mut live_bytes: usize = 0;

    for (step, op) in input.ops.iter().take(MAX_OPS).enumerate() {
        match *op {
            Op::Alloc(spec, a) => {
                let size = spec.size();
                if live_bytes + size > LIVE_CAP {
                    continue;
                }
                let Ok(layout) = NonZeroLayout::from_size_align(size, align_of(a)) else {
                    continue;
                };
                let before = snapshot(&pages, &heap);
                match call(&pages, "allocate", || heap.allocate(layout)) {
                    Some(Ok(b)) => {
                        let p = check_new_block(&heap, b, layout);
                        let id = next_id;
                        next_id += 1;
                        // SAFETY: fresh block of `b.len()` usable bytes.
                        unsafe { common::fill(p, b.len(), id) };
                        live_bytes += size;
                        live.push(Block { ptr: p, layout, len: b.len(), id });
                    }
                    Some(Err(_)) | None => {
                        account_failed_alloc(&pages, &heap, before, &mut leaks);
                    }
                }
            }
            Op::Free(i, unowned) => {
                if live.is_empty() {
                    continue;
                }
                let b = live.swap_remove(usize::from(i) % live.len());
                // SAFETY: live block of `b.len` bytes.
                unsafe { common::verify(b.ptr, b.len, b.id, "before free") };
                live_bytes -= b.layout.size().get();
                // Freed even if the refusal panic fires (documented).
                call(&pages, "deallocate", || unsafe {
                    if unowned {
                        Heap::deallocate_unowned(b.ptr, b.layout);
                    } else {
                        heap.deallocate(b.ptr, b.layout);
                    }
                });
            }
            Op::Grow(..) | Op::Shrink(..) if live.is_empty() => {}
            Op::Grow(i, spec) => {
                let idx = usize::from(i) % live.len();
                let old = live[idx].layout;
                let new_size = old.size().get() + spec.size() % (2 * MIB);
                if live_bytes - old.size().get() + new_size > LIVE_CAP {
                    continue;
                }
                let Ok(new) = NonZeroLayout::from_size_align(new_size, old.align().get()) else {
                    continue;
                };
                resize(&heap, &pages, &mut live, idx, new, &mut next_id, &mut live_bytes, &mut leaks, true);
            }
            Op::Shrink(i, v) => {
                let idx = usize::from(i) % live.len();
                let old = live[idx].layout;
                let new_size = 1 + v as usize % old.size().get();
                let Ok(new) = NonZeroLayout::from_size_align(new_size, old.align().get()) else {
                    continue;
                };
                resize(&heap, &pages, &mut live, idx, new, &mut next_id, &mut live_bytes, &mut leaks, false);
            }
            Op::BulkOpen => {
                if guards.len() < 4 {
                    guards.push(heap.bulk_free());
                }
            }
            Op::BulkClose => {
                if let Some(g) = guards.pop() {
                    call(&pages, "end bulk_free", move || drop(g));
                }
            }
            Op::Trim => {
                call(&pages, "trim", || heap.trim());
            }
            Op::SetFaults(f) => set_faults(&pages, f),
            Op::VerifyAll => {
                for b in &live {
                    // SAFETY: live block.
                    unsafe { common::verify(b.ptr, b.len, b.id, "verify-all") };
                }
            }
        }
        check(&heap, &pages, &live, &leaks, page);
        if step % 16 == 15 {
            for b in &live {
                // SAFETY: live block.
                unsafe { common::verify(b.ptr, b.len, b.id, "periodic verify") };
            }
        }
    }

    // Teardown with no faults: verify and free everything, end the guards,
    // trim, and check the heap gives everything back.
    set_faults(&pages, Faults::default());
    for b in live.drain(..) {
        // SAFETY: live block.
        unsafe { common::verify(b.ptr, b.len, b.id, "final verify") };
        unsafe { heap.deallocate(b.ptr, b.layout) };
    }
    drop(guards);
    heap.trim();
    let s = heap.stats();
    assert_eq!((s.in_use, s.requested), (0, 0), "{s:?}");
    assert_eq!(s.large_reservations, 0, "LARGE reservation kept after trim: {s:?}");
    assert!(
        s.segments <= cfg.keep_empty_segments,
        "more empty segments than keep_empty_segments after trim: {s:?}"
    );
    assert!(
        s.committed <= s.segments * page.max(4096),
        "more than header pages committed after trim: {s:?}"
    );
    check(&heap, &pages, &[], &leaks, page);
    drop(heap);
    assert_eq!(
        pages.live_reservations(),
        leaks.count,
        "heap drop left reservations behind"
    );
    assert_eq!(pages.reserved_bytes(), leaks.reserved);
});

#[allow(clippy::too_many_arguments)]
fn resize(
    heap: &Heap<'_>,
    pages: &HeapPages,
    live: &mut [Block],
    idx: usize,
    new: NonZeroLayout,
    next_id: &mut u32,
    live_bytes: &mut usize,
    leaks: &mut Leaks,
    grow: bool,
) {
    let b = live[idx];
    // SAFETY: live block.
    unsafe { common::verify(b.ptr, b.len, b.id, "before resize") };
    let before = snapshot(pages, heap);
    let r = call(pages, if grow { "grow" } else { "shrink" }, || unsafe {
        if grow {
            heap.grow(b.ptr, b.layout, new)
        } else {
            heap.shrink(b.ptr, b.layout, new)
        }
    });
    match r {
        Some(Ok(nb)) => {
            let p = check_new_block(heap, nb, new);
            let keep = b.layout.size().get().min(new.size().get());
            // SAFETY: `p` is live with at least `keep` bytes.
            unsafe { common::verify(p, keep, b.id, "contents after resize") };
            let id = *next_id;
            *next_id += 1;
            unsafe { common::fill(p, nb.len(), id) };
            *live_bytes = *live_bytes - b.layout.size().get() + new.size().get();
            live[idx] = Block { ptr: p, layout: new, len: nb.len(), id };
        }
        Some(Err(_)) | None => {
            // The old block is untouched.
            unsafe { common::verify(b.ptr, b.len, b.id, "after failed resize") };
            account_failed_alloc(pages, heap, before, leaks);
        }
    }
}
