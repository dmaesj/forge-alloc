//! `SpanHeap` as an `allocator_api2` allocator, through `StdCompat` and
//! directly: `Vec`
//! growth across classes, `Box` (whose pointer Miri retags, so the free
//! path must not rely on the caller's provenance reaching the segment
//! header), moves of the owning collection, and clones of the handle.
//! Miri-safe (`HeapPages`).

#![cfg(target_has_atomic = "ptr")]

use std::alloc::Layout;

use allocator_api2::alloc::Allocator as Api2;
use allocator_api2::boxed::Box as ABox;
use allocator_api2::vec::Vec as AVec;
use forge_alloc::{HeapPages, SpanHeap, StdCompat};

type Heap = SpanHeap<HeapPages>;

fn heap() -> Heap {
    SpanHeap::new(HeapPages::new())
}

#[test]
fn vec_grows_across_classes() {
    let h = heap();
    let n = if cfg!(miri) { 3000 } else { 100_000 };
    let mut v: AVec<u64, StdCompat<Heap>> = AVec::new_in(StdCompat::new(h.clone()));
    for i in 0..n {
        v.push(i);
    }
    assert!(h.stats().in_use >= n as usize * 8);
    for (i, x) in v.iter().enumerate() {
        assert_eq!(*x, i as u64);
    }
    v.truncate(10);
    v.shrink_to_fit();
    assert_eq!(h.stats().requested, 80);
    // Moving the Vec (and the handle it owns) invalidates nothing.
    let moved = Box::new(v);
    let mut v = *moved;
    v.push(10);
    assert_eq!(v.iter().sum::<u64>(), 55);
    drop(v);
    assert_eq!(h.stats().in_use, 0);
}

#[test]
fn refused_large_reserve_fails_without_abort() {
    let hp = HeapPages::new();
    let h = SpanHeap::new(&hp);
    let mut v: AVec<u8, StdCompat<SpanHeap<&HeapPages>>> = AVec::new_in(StdCompat::new(h.clone()));
    v.push(1);
    // A LARGE reservation the source refuses: an error, not an abort.
    hp.fail_reserve_after(Some(0));
    assert!(v.try_reserve_exact(2 << 20).is_err());
    hp.fail_reserve_after(None);
    assert_eq!(v[0], 1);
    // Accepted: the Vec moves into a LARGE block, contents kept.
    v.try_reserve_exact(2 << 20).unwrap();
    assert_eq!(h.stats().large_reservations, 1);
    assert_eq!(v[0], 1);
    drop(v);
    assert_eq!(h.stats().in_use, 0);
    assert_eq!(hp.live_reservations(), 1); // the size-class segment
}

/// `SpanHeap` is an `allocator_api2` allocator itself (no `StdCompat`):
/// a `Vec` grows through every class into LARGE and back down, `Box`es
/// free through clones, and the reported lengths are exact (`requested`
/// tracks `Vec` capacity, which it could not if the heap reported the
/// class size).
#[test]
fn direct_allocator_api2_impl() {
    let h = heap();
    let n = if cfg!(miri) { 1 << 12 } else { 1 << 19 };
    let mut v: AVec<u64, Heap> = AVec::new_in(h.clone());
    for i in 0..n {
        v.push(i);
    }
    assert_eq!(h.stats().requested, v.capacity() * 8);
    if !cfg!(miri) {
        // 4 MiB of `u64`: a LARGE block.
        assert_eq!(h.stats().large_reservations, 1);
    }
    v.truncate(3);
    v.shrink_to_fit();
    assert_eq!(h.stats().requested, 24);
    assert_eq!(h.stats().large_reservations, 0);
    assert_eq!(v.iter().sum::<u64>(), 3);
    // A LARGE block through the direct impl, by alignment. (Through the
    // trait rather than a `Box` of an over-aligned type: a 128 KiB-aligned
    // stack temporary can skip the Windows stack probe.)
    let l = Layout::from_size_align(64, 128 << 10).unwrap();
    let b = Api2::allocate_zeroed(&h, l).unwrap();
    assert_eq!(b.len(), 64);
    assert_eq!(b.cast::<u8>().as_ptr() as usize % (128 << 10), 0);
    assert_eq!(h.stats().large_reservations, 1);
    let b = unsafe {
        Api2::grow(
            &h,
            b.cast(),
            l,
            Layout::from_size_align(5000, 128 << 10).unwrap(),
        )
    }
    .unwrap();
    assert_eq!(b.len(), 5000);
    assert_eq!(h.stats().large_reservations, 1);
    unsafe {
        Api2::deallocate(
            &h,
            b.cast(),
            Layout::from_size_align(5000, 128 << 10).unwrap(),
        )
    };
    assert_eq!(h.stats().large_reservations, 0);
    // Zero-sized values never reach the heap.
    let z = ABox::new_in((), h.clone());
    drop(z);
    let boxes: Vec<_> = (0..100u32).map(|i| ABox::new_in(i, h.clone())).collect();
    assert_eq!(h.stats().requested, 24 + 400);
    drop(boxes);
    drop(v);
    let s = h.stats();
    assert_eq!((s.in_use, s.requested, s.large_reservations), (0, 0, 0));
}

#[test]
fn boxes_and_shared_handles() {
    let h = heap();
    let mut boxes = Vec::new();
    for i in 0..200u32 {
        let b = ABox::new_in([i; 9], StdCompat::new(h.clone()));
        boxes.push(b);
    }
    let one = ABox::new_in(7u8, StdCompat::new(h.clone()));
    assert_eq!(*one, 7);
    assert_eq!(h.stats().requested, 200 * 36 + 1);
    // Free in a scattered order.
    let mut i = 0;
    while !boxes.is_empty() {
        i = (i + 37) % boxes.len();
        let b = boxes.swap_remove(i);
        assert!(b.iter().all(|&x| x == b[0]));
    }
    drop(one);
    assert_eq!(h.stats().in_use, 0);
}

#[test]
fn two_vecs_one_heap_interleaved() {
    let h = heap();
    let mut a: AVec<u32, StdCompat<Heap>> = AVec::new_in(StdCompat::new(h.clone()));
    let mut b: AVec<u16, StdCompat<Heap>> = AVec::new_in(StdCompat::new(h.clone()));
    for i in 0..if cfg!(miri) { 500 } else { 20_000 } {
        a.push(i);
        b.push(i as u16);
    }
    a = AVec::new_in(StdCompat::new(h.clone()));
    drop(b);
    assert_eq!(h.stats().in_use, 0);
    drop(a);
}
