//! Regression: an allocator-api2 `grow` / `shrink` may change the alignment,
//! but the forge `grow` / `shrink` contract forbids it. `StdCompat` used to
//! forward such calls, and `BumpArena`'s in-place grow fast path then returned
//! the old (under-aligned) pointer. `StdCompat` now relocates instead.

use core::alloc::Layout;

use allocator_api2::alloc::Allocator as A2;
use forge_alloc::{BumpArena, InlineBacked, StdCompat};

#[test]
fn grow_raising_alignment_returns_aligned_block_with_contents() {
    let arena = BumpArena::new(InlineBacked::<{ 16 * 1024 }>::new()).unwrap();
    let a = StdCompat::new(&arena);
    // Knock the cursor off any large alignment.
    let pad = a.allocate(Layout::from_size_align(1, 1).unwrap()).unwrap();
    let old = Layout::from_size_align(3, 1).unwrap();
    let p = a.allocate(old).unwrap().cast::<u8>();
    unsafe {
        p.as_ptr().copy_from_nonoverlapping([1u8, 2, 3].as_ptr(), 3);
        // The most recent block, so BumpArena's in-place fast path would fire.
        let new = Layout::from_size_align(64, 64).unwrap();
        let q = a.grow(p, old, new).unwrap().cast::<u8>();
        assert_eq!(
            q.as_ptr() as usize % 64,
            0,
            "grow must honour the new alignment"
        );
        assert_eq!(core::slice::from_raw_parts(q.as_ptr(), 3), &[1, 2, 3]);
        a.deallocate(q, new);
        a.deallocate(pad.cast(), Layout::from_size_align(1, 1).unwrap());
    }
}

#[test]
fn shrink_raising_alignment_returns_aligned_block_with_contents() {
    let arena = BumpArena::new(InlineBacked::<{ 16 * 1024 }>::new()).unwrap();
    let a = StdCompat::new(&arena);
    let _pad = a.allocate(Layout::from_size_align(1, 1).unwrap()).unwrap();
    let old = Layout::from_size_align(40, 1).unwrap();
    let p = a.allocate(old).unwrap().cast::<u8>();
    unsafe {
        for i in 0..40 {
            *p.as_ptr().add(i) = i as u8;
        }
        let new = Layout::from_size_align(16, 32).unwrap();
        let q = a.shrink(p, old, new).unwrap().cast::<u8>();
        assert_eq!(q.as_ptr() as usize % 32, 0);
        for i in 0..16 {
            assert_eq!(*q.as_ptr().add(i), i as u8);
        }
        a.deallocate(q, new);
    }
}

#[test]
fn same_alignment_grow_still_forwards_in_place() {
    let arena = BumpArena::new(InlineBacked::<{ 16 * 1024 }>::new()).unwrap();
    let a = StdCompat::new(&arena);
    let old = Layout::from_size_align(8, 8).unwrap();
    let p = a.allocate(old).unwrap().cast::<u8>();
    unsafe {
        let new = Layout::from_size_align(32, 8).unwrap();
        let q = a.grow(p, old, new).unwrap().cast::<u8>();
        // BumpArena grows the most recent block in place.
        assert_eq!(q, p);
        a.deallocate(q, new);
    }
}
