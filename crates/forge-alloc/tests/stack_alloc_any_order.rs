//! `StackAlloc` with frees, grows and shrinks in any order.
//!
//! A model tracks the live blocks. After every step: live blocks keep their
//! contents, never overlap, and lie below the cursor; once nothing is live,
//! the cursor is back at zero (every out-of-order free was reclaimed).

use allocator_api2::vec::Vec as AVec;
use core::ptr::NonNull;
use forge_alloc::{
    Allocator, Deallocator, FixedRange, HeapBytes, NonZeroLayout, StackAlloc, StdCompat,
};
use proptest::prelude::*;

const CAP: usize = 16 * 1024;

#[derive(Debug, Clone)]
enum Op {
    Alloc { size: usize, align_log2: u32 },
    Free(usize),
    Grow(usize, usize),
    Shrink(usize, usize),
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => (1usize..256, 0u32..6).prop_map(|(size, align_log2)| Op::Alloc { size, align_log2 }),
        3 => any::<usize>().prop_map(Op::Free),
        2 => (any::<usize>(), 1usize..256).prop_map(|(i, d)| Op::Grow(i, d)),
        1 => (any::<usize>(), 1usize..256).prop_map(|(i, d)| Op::Shrink(i, d)),
    ]
}

struct Live {
    ptr: NonNull<u8>,
    layout: NonZeroLayout,
    fill: u8,
}

fn check(s: &StackAlloc<HeapBytes>, live: &[Live]) {
    let base = s.base().as_ptr() as usize;
    let mut spans: Vec<(usize, usize)> = live
        .iter()
        .map(|b| {
            let off = b.ptr.as_ptr() as usize - base;
            (off, off + b.layout.size().get())
        })
        .collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        assert!(w[0].1 <= w[1].0, "live blocks overlap: {w:?}");
    }
    if let Some(&(_, end)) = spans.iter().max_by_key(|s| s.1) {
        assert!(end <= s.allocated(), "live block above the cursor");
    }
    for b in live {
        // SAFETY: live block of `size` bytes, filled with `fill`.
        let bytes = unsafe { core::slice::from_raw_parts(b.ptr.as_ptr(), b.layout.size().get()) };
        assert!(bytes.iter().all(|&x| x == b.fill), "contents changed");
    }
    if live.is_empty() {
        assert_eq!(s.allocated(), 0, "everything freed but not reclaimed");
    }
}

fn fill(b: &Live) {
    // SAFETY: live block of `size` bytes.
    unsafe { b.ptr.as_ptr().write_bytes(b.fill, b.layout.size().get()) };
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: if cfg!(miri) { 4 } else { 512 },
        // Miri isolation forbids the cwd lookup behind the failure file.
        failure_persistence: if cfg!(miri) { None } else { ProptestConfig::default().failure_persistence },
        ..ProptestConfig::default()
    })]

    #[test]
    fn any_order_matches_model(ops in prop::collection::vec(op(), 1..if cfg!(miri) { 40 } else { 200 })) {
        let s = StackAlloc::new(HeapBytes::new(CAP).unwrap()).unwrap();
        let mut live: Vec<Live> = Vec::new();
        let mut next_fill = 1u8;
        for op in ops {
            match op {
                Op::Alloc { size, align_log2 } => {
                    let layout = NonZeroLayout::from_size_align(size, 1 << align_log2).unwrap();
                    if let Ok(p) = s.allocate(layout) {
                        let b = Live { ptr: p.cast(), layout, fill: next_fill };
                        fill(&b);
                        live.push(b);
                    }
                }
                Op::Free(i) if !live.is_empty() => {
                    let b = live.swap_remove(i % live.len());
                    unsafe { s.deallocate(b.ptr, b.layout) };
                }
                Op::Grow(i, d) if !live.is_empty() => {
                    let i = i % live.len();
                    let old = live[i].layout;
                    let new = NonZeroLayout::from_size_align(old.size().get() + d, old.align().get()).unwrap();
                    if let Ok(p) = unsafe { s.grow(live[i].ptr, old, new) } {
                        // The old contents moved with the block (in place or
                        // relocated) before the new fill overwrites them.
                        // SAFETY: `p` is live for `new.size() >= old.size()`.
                        let kept = unsafe { core::slice::from_raw_parts(p.cast::<u8>().as_ptr(), old.size().get()) };
                        prop_assert!(kept.iter().all(|&x| x == live[i].fill), "grow lost contents");
                        live[i].ptr = p.cast();
                        live[i].layout = new;
                        live[i].fill = next_fill;
                        fill(&live[i]);
                    }
                }
                Op::Shrink(i, d) if !live.is_empty() => {
                    let i = i % live.len();
                    let old = live[i].layout;
                    let size = old.size().get().saturating_sub(d).max(1);
                    let new = NonZeroLayout::from_size_align(size, old.align().get()).unwrap();
                    let p = unsafe { s.shrink(live[i].ptr, old, new) }.unwrap();
                    prop_assert_eq!(p.cast::<u8>(), live[i].ptr, "shrink never moves");
                    live[i].layout = new;
                }
                _ => {}
            }
            next_fill = next_fill.wrapping_add(1).max(1);
            check(&s, &live);
        }
        // Free the rest in the generated (non-LIFO) order: all reclaimed.
        while let Some(b) = live.pop() {
            let i = (b.fill as usize) % (live.len() + 1);
            live.push(b);
            let b = live.swap_remove(i);
            unsafe { s.deallocate(b.ptr, b.layout) };
            check(&s, &live);
        }
        prop_assert_eq!(s.allocated(), 0);
    }
}

/// The case that motivated in-place growth: a `Vec` growing through
/// `StdCompat` used to free out of order on its first reallocation.
#[test]
fn vec_grows_in_place_as_top_block() {
    let s = StackAlloc::new(HeapBytes::new(CAP).unwrap()).unwrap();
    {
        let mut v = AVec::new_in(StdCompat::new(&s));
        let n = if cfg!(miri) { 64 } else { 1000 };
        for i in 0..n {
            v.push(i as u64);
        }
        assert_eq!(s.allocated(), v.capacity() * 8, "one block, grown in place");
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as u64));
    }
    assert_eq!(s.allocated(), 0);
}

/// Two `Vec`s growing alternately: the one underneath relocates on every
/// growth, leaving dead frames. Dropping in either order reclaims all.
#[test]
fn interleaved_vecs_reclaim_everything() {
    for drop_first_a in [true, false] {
        let s = StackAlloc::new(HeapBytes::new(CAP).unwrap()).unwrap();
        let mut a = AVec::new_in(StdCompat::new(&s));
        let mut b = AVec::new_in(StdCompat::new(&s));
        for i in 0..64u32 {
            a.push(i);
            b.push(!i);
        }
        assert!(a.iter().enumerate().all(|(i, &x)| x == i as u32));
        assert!(b.iter().enumerate().all(|(i, &x)| x == !(i as u32)));
        if drop_first_a {
            drop(a);
            drop(b);
        } else {
            drop(b);
            drop(a);
        }
        assert_eq!(s.allocated(), 0, "drop_first_a = {drop_first_a}");
    }
}
