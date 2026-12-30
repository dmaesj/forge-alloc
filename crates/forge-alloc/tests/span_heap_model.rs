//! `SpanHeap` against a model, over `HeapPages` (explicit and implicit
//! commit, random policy budgets): random alloc / free / grow / shrink
//! sequences with mixed sizes and alignments (LARGE blocks by size and by
//! alignment included) and frees in random order, mixed with nested
//! bulk-free guards and `trim` calls.
//!
//! After every step: live blocks never overlap (class-rounded extents),
//! alignment holds, every block keeps its fill pattern, `in_use` and
//! `requested` equal the model (an independent class table and LARGE
//! rounding), `reserved` and the segment plus LARGE reservation count
//! equal `HeapPages`' live reservations, and in explicit-commit mode
//! `committed` equals `HeapPages::committed_bytes()` and every live block
//! lies in committed pages. After a `trim` with nothing live, only header
//! pages of at most `keep_empty_segments` segments stay committed.
//!
//! Runs under Miri with fewer, shorter cases.

#![cfg(target_has_atomic = "ptr")]

use std::collections::BTreeMap;
use std::ptr::NonNull;

use forge_alloc::{
    Allocator, BulkFree, Deallocator, HeapPages, NonZeroLayout, SpanHeap, SpanHeapConfig,
    SpanHeapStats,
};
use proptest::prelude::*;

const SPAN: usize = 64 << 10;
const SEG: usize = 4 << 20;
const MAX_SMALL: usize = 1 << 20;
/// `HeapPages`' page size, and the size the 2144-byte header rounds to.
const PAGE: usize = 4096;

/// The design's class table, built independently of the implementation.
fn ref_classes() -> Vec<usize> {
    let mut v = vec![
        16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896,
        1024,
    ];
    for n in 10..20 {
        for q in [5, 6, 7, 8] {
            v.push((1usize << n) * q / 4);
        }
    }
    assert_eq!(v.len(), 60);
    v
}

/// What a block of `size` / `align` counts in `in_use`: the smallest class
/// that fits `size` and whose objects (at multiples of the class from a
/// 64 KiB-aligned run) are `align`-aligned; past the classes (LARGE), the
/// size rounded up to 4096; `None` for an alignment of 4 MiB or more.
fn ref_class(classes: &[usize], size: usize, align: usize) -> Option<usize> {
    if align >= SEG {
        return None;
    }
    if align <= SPAN {
        if let Some(c) = classes
            .iter()
            .copied()
            .find(|&c| c >= size && (c & c.wrapping_neg()).min(SPAN) >= align)
        {
            return Some(c);
        }
    }
    Some(size.next_multiple_of(4096))
}

#[derive(Clone, Debug)]
enum Op {
    Alloc {
        size: usize,
        align_log2: u32,
    },
    Free(usize),
    Grow(usize, usize),
    Shrink(usize, usize),
    /// Start a bulk-free guard (at most three nested).
    BulkBegin,
    /// End the innermost guard.
    BulkEnd,
    Trim,
}

fn max_size() -> usize {
    if cfg!(miri) {
        20 << 10
    } else {
        3 * MAX_SMALL
    }
}

fn size_strategy() -> impl Strategy<Value = usize> {
    let big = max_size();
    prop_oneof![
        6 => 1usize..=128,
        6 => 1usize..=1024,
        3 => 1usize..=16 << 10,
        1 => 1usize..=big.min(MAX_SMALL + 4096),
        1 => 1usize..=big,
    ]
}

fn op_strategy() -> impl Strategy<Value = Op> {
    // Under Miri, LARGE by alignment stays at 128 KiB (small reservations).
    let top = if cfg!(miri) { 17 } else { 22 };
    prop_oneof![
        5 => (size_strategy(), prop_oneof![8 => 0u32..=4, 2 => 0u32..=17, 1 => 17u32..=top])
            .prop_map(|(size, align_log2)| Op::Alloc { size, align_log2 }),
        4 => any::<usize>().prop_map(Op::Free),
        1 => (any::<usize>(), size_strategy()).prop_map(|(i, s)| Op::Grow(i, s)),
        1 => (any::<usize>(), size_strategy()).prop_map(|(i, s)| Op::Shrink(i, s)),
        1 => Just(Op::BulkBegin),
        1 => Just(Op::BulkEnd),
        1 => Just(Op::Trim),
    ]
}

fn config_strategy() -> impl Strategy<Value = (bool, SpanHeapConfig)> {
    (any::<bool>(), 0usize..=20, 0usize..=2, 0usize..=20).prop_map(
        |(explicit, keep_committed_spans, keep_empty_segments, commit_ahead_spans)| {
            (
                explicit,
                SpanHeapConfig {
                    keep_committed_spans,
                    keep_empty_segments,
                    commit_ahead_spans,
                    ..SpanHeapConfig::default()
                },
            )
        },
    )
}

struct Block {
    ptr: NonNull<u8>,
    layout: NonZeroLayout,
    class: usize,
    fill: u8,
}

fn fill(b: &Block) {
    unsafe { std::ptr::write_bytes(b.ptr.as_ptr(), b.fill, b.layout.size().get()) };
}

/// Every byte of the first `n` keeps the block's pattern.
fn check_full(b: &Block, n: usize) {
    let s = unsafe { std::slice::from_raw_parts(b.ptr.as_ptr(), n) };
    if let Some(i) = s.iter().position(|&x| x != b.fill) {
        panic!(
            "block {:p} ({:?}) byte {i} = {:#x}, want {:#x}",
            b.ptr, b.layout, s[i], b.fill
        );
    }
}

/// First and last byte (cheap per-step sweep over every block).
fn check_ends(b: &Block) {
    let n = b.layout.size().get();
    unsafe {
        assert_eq!(*b.ptr.as_ptr(), b.fill, "{:p}", b.ptr);
        assert_eq!(*b.ptr.as_ptr().add(n - 1), b.fill, "{:p}", b.ptr);
    }
}

struct Model {
    classes: Vec<usize>,
    blocks: Vec<Block>,
    /// start address → end address (class-rounded) of every live block.
    extents: BTreeMap<usize, usize>,
    in_use: usize,
    requested: usize,
    next_fill: u8,
}

impl Model {
    fn insert(&mut self, b: Block) {
        let start = b.ptr.as_ptr() as usize;
        let end = start + b.class;
        if let Some((&s, &e)) = self.extents.range(..end).next_back() {
            assert!(
                e <= start || s >= end,
                "overlap: [{start:#x},{end:#x}) vs [{s:#x},{e:#x})"
            );
        }
        assert_eq!(
            start % b.layout.align().get(),
            0,
            "misaligned {:?}",
            b.layout
        );
        self.extents.insert(start, end);
        self.in_use += b.class;
        self.requested += b.layout.size().get();
        self.blocks.push(b);
    }

    fn remove(&mut self, i: usize) -> Block {
        let b = self.blocks.swap_remove(i);
        self.extents.remove(&(b.ptr.as_ptr() as usize)).unwrap();
        self.in_use -= b.class;
        self.requested -= b.layout.size().get();
        b
    }

    fn fill_byte(&mut self) -> u8 {
        self.next_fill = self.next_fill.wrapping_add(1).max(1);
        self.next_fill
    }
}

fn run(explicit: bool, cfg: SpanHeapConfig, ops: Vec<Op>) -> SpanHeapStats {
    let hp = if explicit {
        HeapPages::new().explicit_commit()
    } else {
        HeapPages::new()
    };
    let h = SpanHeap::with_config(&hp, cfg);
    let mut guards: Vec<BulkFree<&HeapPages>> = Vec::new();
    let mut m = Model {
        classes: ref_classes(),
        blocks: Vec::new(),
        extents: BTreeMap::new(),
        in_use: 0,
        requested: 0,
        next_fill: 0,
    };
    for op in ops {
        match op {
            Op::Alloc { size, align_log2 } => {
                let layout = NonZeroLayout::from_size_align(size, 1 << align_log2).unwrap();
                let want = ref_class(&m.classes, size, layout.align().get());
                assert_eq!(SpanHeap::<&HeapPages>::class_size(layout), want);
                let before = h.stats();
                match h.allocate(layout) {
                    Ok(p) => {
                        let class = want.expect("allocated an unservable layout");
                        assert_eq!(p.len(), class);
                        let b = Block {
                            ptr: p.cast(),
                            layout,
                            class,
                            fill: m.fill_byte(),
                        };
                        fill(&b);
                        m.insert(b);
                    }
                    Err(_) => {
                        assert!(want.is_none(), "{layout:?} refused");
                        assert_eq!(h.stats(), before);
                    }
                }
            }
            Op::Free(i) => {
                if m.blocks.is_empty() {
                    continue;
                }
                let b = m.remove(i % m.blocks.len());
                check_full(&b, b.layout.size().get());
                unsafe { h.deallocate(b.ptr, b.layout) };
            }
            Op::Grow(i, s) | Op::Shrink(i, s) => {
                if m.blocks.is_empty() {
                    continue;
                }
                let idx = i % m.blocks.len();
                let (old, align) = (m.blocks[idx].layout, m.blocks[idx].layout.align().get());
                let grow = matches!(op, Op::Grow(..));
                let ns = if grow {
                    old.size().get().max(s)
                } else {
                    old.size().get().min(s)
                };
                let new = NonZeroLayout::from_size_align(ns, align).unwrap();
                let want = ref_class(&m.classes, ns, align);
                let before = h.stats();
                let b = m.remove(idx);
                let r = unsafe {
                    if grow {
                        h.grow(b.ptr, old, new)
                    } else {
                        h.shrink(b.ptr, old, new)
                    }
                };
                match r {
                    Ok(p) => {
                        let class = want.expect("resized to an unservable layout");
                        assert_eq!(p.len(), class);
                        if class == b.class {
                            assert_eq!(p.cast::<u8>(), b.ptr, "same class must stay in place");
                        } else {
                            assert_ne!(p.cast::<u8>(), b.ptr, "a new class must move");
                        }
                        let nb = Block {
                            ptr: p.cast(),
                            layout: new,
                            class,
                            fill: b.fill,
                        };
                        check_full(&nb, old.size().get().min(ns));
                        // Re-fill the grown tail with the pattern.
                        fill(&nb);
                        m.insert(nb);
                    }
                    Err(_) => {
                        assert!(want.is_none(), "{new:?} refused");
                        assert_eq!(h.stats(), before);
                        check_full(&b, old.size().get());
                        m.insert(b);
                    }
                }
            }
            Op::BulkBegin => {
                if guards.len() < 3 {
                    guards.push(h.bulk_free());
                }
            }
            Op::BulkEnd => {
                guards.pop();
            }
            Op::Trim => {
                h.trim();
                let s = h.stats();
                if m.blocks.is_empty() {
                    assert_eq!(s.committed, s.segments * PAGE, "{s:?}");
                    assert!(s.segments <= cfg.keep_empty_segments, "{s:?}");
                    assert_eq!(s.large_reservations, 0);
                }
            }
        }
        // Per-step invariants.
        let s = h.stats();
        assert_eq!(s.in_use, m.in_use);
        assert_eq!(s.requested, m.requested);
        assert_eq!(s.reserved, hp.reserved_bytes());
        assert_eq!(s.segments + s.large_reservations, hp.live_reservations());
        assert_eq!(s.os_failures, 0);
        assert!(s.committed <= s.reserved);
        if let Some(c) = hp.committed_bytes() {
            assert_eq!(s.committed, c);
        }
        for b in &m.blocks {
            check_ends(b);
            if explicit {
                let page = 4096;
                let start = b.ptr.as_ptr() as usize & !(page - 1);
                let end = (b.ptr.as_ptr() as usize + b.layout.size().get()).next_multiple_of(page);
                let p = NonNull::new(std::ptr::without_provenance_mut::<u8>(start)).unwrap();
                assert!(hp.is_committed(p, end - start), "{:p} not committed", b.ptr);
            }
        }
    }
    while !m.blocks.is_empty() {
        let b = m.remove(m.blocks.len() - 1);
        check_full(&b, b.layout.size().get());
        unsafe { h.deallocate(b.ptr, b.layout) };
    }
    drop(guards);
    let s = h.stats();
    assert_eq!((s.in_use, s.requested), (0, 0));
    if let Some(c) = hp.committed_bytes() {
        assert_eq!(s.committed, c);
    }
    // Everything back but the kept segments' header pages.
    h.trim();
    let t = h.stats();
    assert_eq!(t.committed, t.segments * PAGE, "{t:?}");
    assert!(t.segments <= cfg.keep_empty_segments, "{t:?}");
    assert_eq!(t.reserved, t.segments * SEG);
    drop(h);
    assert_eq!(hp.live_reservations(), 0);
    s
}

fn config() -> ProptestConfig {
    if cfg!(miri) {
        ProptestConfig {
            cases: 2,
            failure_persistence: None,
            ..ProptestConfig::default()
        }
    } else {
        ProptestConfig {
            cases: 96,
            ..ProptestConfig::default()
        }
    }
}

fn ops_len() -> std::ops::Range<usize> {
    if cfg!(miri) {
        10..40
    } else {
        50..400
    }
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn span_heap_matches_model(
        (explicit, cfg) in config_strategy(),
        ops in prop::collection::vec(op_strategy(), ops_len()),
    ) {
        run(explicit, cfg, ops);
    }
}

/// A deterministic long run that empties and refills the heap several
/// times with tight budgets, so retire / decommit / release all happen.
#[test]
fn churn_with_tight_budgets() {
    let n = if cfg!(miri) { 25 } else { 3000 };
    let mut ops = Vec::new();
    let mut x = 0x1234_5678_9ABC_DEF1u64;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for round in 0..3 {
        for _ in 0..n {
            let r = rnd();
            let size = match r % 4 {
                0 => 1 + (r >> 8) as usize % 64,
                1 => 1 + (r >> 8) as usize % 1024,
                2 => 1 + (r >> 8) as usize % (8 << 10),
                _ => 1 + (r >> 8) as usize % if cfg!(miri) { 8 << 10 } else { 200 << 10 },
            };
            ops.push(Op::Alloc {
                size,
                align_log2: (r >> 40) as u32 % 7,
            });
            if rnd() % 3 == 0 {
                ops.push(Op::Free(rnd() as usize));
            }
        }
        // Drain most of it, in random order.
        for _ in 0..n {
            ops.push(Op::Free(rnd() as usize));
        }
        let _ = round;
    }
    // Under Miri, explicit commit only.
    for explicit in [true, false] {
        if cfg!(miri) && !explicit {
            continue;
        }
        let s = run(
            explicit,
            SpanHeapConfig {
                keep_committed_spans: 1,
                keep_empty_segments: 0,
                commit_ahead_spans: 4,
                ..SpanHeapConfig::default()
            },
            ops.clone(),
        );
        // The policy paths all ran.
        // (The short Miri workload fits in one segment: nothing to release.)
        assert!(s.decommit_calls > 0, "{s:?}");
        assert!(cfg!(miri) || s.release_calls > 0, "{s:?}");
        assert_eq!(s.commit_calls > 0, explicit);
    }
}
