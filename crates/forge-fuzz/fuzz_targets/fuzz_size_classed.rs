#![no_main]
//! Fuzz target: `SizeClassed` over `InlineBacked` or `BumpArena<HeapBytes>`,
//! with the default classes or input-chosen ones, under arbitrary allocate /
//! free / grow / shrink sequences.
//!
//! Invariants:
//! - every live block keeps its tag pattern over its whole usable length
//!   (verified before free / resize, periodically, and at the end);
//! - alignment, and no two live blocks overlap;
//! - routing matches a per-class model: a request goes to the smallest class
//!   whose stride covers `max(size, align)`, and is served from that class
//!   (usable_size == stride) exactly while the class has a free slot,
//!   otherwise from the backing; a class allocation never fails;
//! - grow / shrink keep the first `min(old, new)` bytes;
//! - `corruption_events() == 0`;
//! - invalid class tables (not strictly increasing powers of two >= 4) are
//!   refused by the constructor.

#[path = "common.rs"]
mod common;

use arbitrary::Arbitrary;
use core::ptr::NonNull;
use forge_alloc::{
    Allocator, BumpArena, Deallocator, FixedRange, HeapBytes, InlineBacked, NonZeroLayout,
    SizeClassed,
};
use libfuzzer_sys::fuzz_target;

const MAX_OPS: usize = 512;

#[derive(Arbitrary, Debug)]
enum Backing {
    Inline,
    Heap(u16),
}

#[derive(Arbitrary, Debug)]
enum Classes {
    Default,
    /// Four classes given as log2 sizes (may be invalid on purpose).
    Custom([u8; 4]),
}

#[derive(Arbitrary, Debug)]
enum Op {
    Alloc(u16, u8),
    Free(u16),
    Grow(u16, u16),
    Shrink(u16, u16),
    VerifyAll,
}

#[derive(Arbitrary, Debug)]
struct Input {
    backing: Backing,
    classes: Classes,
    slots: u8,
    /// `Some`: one count per class through `with_class_slots` (the first
    /// `N` entries, each 1..=32); `None`: one count for every class.
    per_class: Option<[u8; 8]>,
    ops: Vec<Op>,
}

#[derive(Clone, Copy)]
struct Block {
    ptr: NonNull<u8>,
    layout: NonZeroLayout,
    len: usize,
    id: u32,
    /// Class index, or `None` for a backing (fallback) block.
    class: Option<usize>,
}

fn valid(sizes: &[usize]) -> bool {
    let mut last = 0;
    sizes.iter().all(|&s| {
        let ok = s >= 4 && s.is_power_of_two() && s > last;
        last = s;
        ok
    })
}

struct Model<'a> {
    sizes: &'a [usize],
    /// Slot count of each class.
    slots: Vec<usize>,
    used: Vec<usize>,
}

impl Model<'_> {
    fn pick(&self, layout: NonZeroLayout) -> Option<usize> {
        let req = layout.size().get().max(layout.align().get());
        self.sizes.iter().position(|&s| s >= req)
    }
}

fn run<B: Allocator + FixedRange, const N: usize>(
    a: &SizeClassed<B, N>,
    sizes: &[usize],
    slots: &[usize],
    ops: &[Op],
) {
    assert_eq!(&a.class_sizes()[..], sizes);
    let mut m = Model {
        sizes,
        slots: slots.to_vec(),
        used: vec![0; N],
    };
    let mut live: Vec<Block> = Vec::new();
    let mut next_id = 1u32;

    let place = |a: &SizeClassed<B, N>,
                 m: &mut Model<'_>,
                 live: &[Block],
                 r: Result<NonNull<[u8]>, _>,
                 layout: NonZeroLayout,
                 id: u32|
     -> Option<Block> {
        let want = m.pick(layout);
        let class_free = want.is_some_and(|c| m.used[c] < m.slots[c]);
        let b = match r {
            Ok(b) => b,
            Err(_) => {
                assert!(
                    !class_free,
                    "class allocation failed with a free slot: {layout:?}"
                );
                return None;
            }
        };
        let p = b.cast::<u8>();
        assert_eq!(p.as_ptr().addr() % layout.align().get(), 0, "misaligned");
        assert!(
            b.len() >= layout.size().get(),
            "block shorter than requested"
        );
        // SAFETY: live block from `a` with `layout`.
        let us = unsafe { a.usable_size(p, layout) };
        let class = if class_free {
            let c = want.unwrap();
            assert_eq!(
                us,
                Some(m.sizes[c]),
                "not served from class {c}: {layout:?}"
            );
            assert_eq!(b.len(), m.sizes[c]);
            m.used[c] += 1;
            Some(c)
        } else {
            // Neither backing reports a usable size, so a class block is
            // the only kind with `Some`.
            assert_eq!(us, None, "routed to a class with no free slot: {layout:?}");
            None
        };
        let (pa, pl) = (p.as_ptr().addr(), b.len());
        for o in live {
            assert!(
                !common::overlaps(pa, pl, o.ptr.as_ptr().addr(), o.len),
                "new block {pa:#x}+{pl} overlaps live block {} at {:p}+{}",
                o.id,
                o.ptr,
                o.len
            );
        }
        // SAFETY: fresh block of `b.len()` bytes.
        unsafe { common::fill(p, pl, id) };
        Some(Block {
            ptr: p,
            layout,
            len: pl,
            id,
            class,
        })
    };

    for (step, op) in ops.iter().take(MAX_OPS).enumerate() {
        match *op {
            Op::Alloc(size, al) => {
                let size = 1 + usize::from(size) % 4096;
                let Ok(layout) = NonZeroLayout::from_size_align(size, 1 << (al % 10)) else {
                    continue;
                };
                let r = a.allocate(layout);
                if let Some(b) = place(a, &mut m, &live, r, layout, next_id) {
                    next_id += 1;
                    live.push(b);
                }
            }
            Op::Free(i) => {
                if live.is_empty() {
                    continue;
                }
                let b = live.swap_remove(usize::from(i) % live.len());
                unsafe { common::verify(b.ptr, b.len, b.id, "before free") };
                if let Some(c) = b.class {
                    m.used[c] -= 1;
                }
                unsafe { a.deallocate(b.ptr, b.layout) };
            }
            Op::Grow(i, d) | Op::Shrink(i, d) => {
                if live.is_empty() {
                    continue;
                }
                let idx = usize::from(i) % live.len();
                let b = live[idx];
                let old = b.layout.size().get();
                let grow = matches!(op, Op::Grow(..));
                let new_size = if grow {
                    old + usize::from(d) % 2048
                } else {
                    1 + usize::from(d) % old
                };
                let Ok(new) = NonZeroLayout::from_size_align(new_size, b.layout.align().get())
                else {
                    continue;
                };
                unsafe { common::verify(b.ptr, b.len, b.id, "before resize") };
                let r = unsafe {
                    if grow {
                        a.grow(b.ptr, b.layout, new)
                    } else {
                        a.shrink(b.ptr, b.layout, new)
                    }
                };
                let others: Vec<Block> = live
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != idx)
                    .map(|(_, o)| *o)
                    .collect();
                // The default grow / shrink allocates the new block while
                // the old one is still live, then frees the old one.
                if let Ok(nb) = r {
                    let keep = old.min(new_size);
                    unsafe { common::verify(nb.cast(), keep, b.id, "contents after resize") };
                }
                if r.is_ok() {
                    // Check routing / overlap against the blocks still live
                    // (the old one is freed by now), then refill.
                    let mut m_with_old = Model {
                        sizes: m.sizes,
                        slots: m.slots.clone(),
                        used: m.used.clone(),
                    };
                    let placed = place(a, &mut m_with_old, &others, r, new, next_id).unwrap();
                    next_id += 1;
                    m.used = m_with_old.used;
                    if let Some(c) = b.class {
                        m.used[c] -= 1;
                    }
                    live[idx] = placed;
                } else {
                    let req = new_size.max(b.layout.align().get());
                    let c = m.pick(new);
                    assert!(
                        !c.is_some_and(|c| m.used[c] < m.slots[c]),
                        "resize to a class with a free slot failed ({req})"
                    );
                    unsafe { common::verify(b.ptr, b.len, b.id, "after failed resize") };
                }
            }
            Op::VerifyAll => {
                for b in &live {
                    unsafe { common::verify(b.ptr, b.len, b.id, "verify-all") };
                }
            }
        }
        assert_eq!(a.corruption_events(), 0, "corruption event recorded");
        if step % 32 == 31 {
            for b in &live {
                unsafe { common::verify(b.ptr, b.len, b.id, "periodic verify") };
            }
        }
    }
    for b in live.drain(..) {
        unsafe { common::verify(b.ptr, b.len, b.id, "final verify") };
        unsafe { a.deallocate(b.ptr, b.layout) };
    }
    assert_eq!(a.corruption_events(), 0, "corruption event recorded");
}

fn counts<const N: usize>(input: &Input, slots: u32) -> [u32; N] {
    let mut c = [slots; N];
    if let Some(raw) = input.per_class {
        for (c, r) in c.iter_mut().zip(raw) {
            *c = 1 + u32::from(r % 32);
        }
    }
    c
}

fn build<B: Allocator + FixedRange, const N: usize>(
    backing: B,
    input: &Input,
    sizes: [usize; N],
    counts: [u32; N],
) -> Result<SizeClassed<B, N>, forge_alloc::AllocError> {
    if input.per_class.is_some() {
        SizeClassed::with_class_slots(backing, sizes, counts)
    } else {
        SizeClassed::with_class_sizes(backing, sizes, counts[0])
    }
}

/// Whether a bump backing of `room` bytes must accept the classes: each
/// region plus at most one stride of alignment padding fits.
fn must_fit(room: Option<usize>, sizes: &[usize], counts: &[u32]) -> bool {
    room.is_some_and(|room| {
        valid(sizes)
            && sizes.iter().zip(counts).map(|(&s, &c)| s * (c as usize + 1)).sum::<usize>() <= room
    })
}

/// `room`: usable bytes of a bump backing that aligns any stride, or
/// `None` when the backing may refuse for other reasons (alignment).
fn with_backing<B: Allocator + FixedRange>(backing: B, input: &Input, slots: u32, room: Option<usize>) {
    match input.classes {
        Classes::Default => {
            let counts = counts::<8>(input, slots);
            let sizes = forge_alloc::DEFAULT_CLASS_SIZES_8;
            let fit = must_fit(room, &sizes, &counts);
            // Refused when the backing is too small for the regions.
            let Ok(a) = build(backing, input, sizes, counts) else {
                assert!(!fit, "default classes refused with room: {counts:?}");
                return;
            };
            let sizes = *a.class_sizes();
            run(&a, &sizes, &counts.map(|c| c as usize), &input.ops);
        }
        Classes::Custom(e) => {
            let sizes = e.map(|x| 1usize << (x % 14));
            let counts = counts::<4>(input, slots);
            match build(backing, input, sizes, counts) {
                Ok(a) => {
                    assert!(valid(&sizes), "invalid class table accepted: {sizes:?}");
                    run(&a, &sizes, &counts.map(|c| c as usize), &input.ops);
                }
                Err(_) => {
                    // Refused: invalid table, or the backing was too small.
                    assert!(
                        !must_fit(room, &sizes, &counts),
                        "valid classes refused with room: {sizes:?} {counts:?}"
                    );
                }
            }
        }
    }
}

fuzz_target!(|input: Input| {
    let slots = 1 + u32::from(input.slots % 32);
    match input.backing {
        Backing::Inline => {
            // Too small for the largest custom classes at high slot
            // counts: the constructor refuses those (also exercised).
            with_backing(InlineBacked::<{ 1 << 18 }>::new(), &input, slots, None);
        }
        Backing::Heap(n) => {
            let size = 4096 + usize::from(n) * 64;
            let Ok(hb) = HeapBytes::new(size) else { return };
            let Ok(arena) = BumpArena::new(hb) else {
                return;
            };
            with_backing(arena, &input, slots, Some(size));
        }
    }
});
