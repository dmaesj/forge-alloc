//! `SpanHeap` through `StdCompat` as an `allocator_api2` allocator: `Vec`
//! growth across classes, `Box` (whose pointer Miri retags, so the free
//! path must not rely on the caller's provenance reaching the segment
//! header), moves of the owning collection, and clones of the handle.
//! Miri-safe (`HeapPages`).

#![cfg(target_has_atomic = "ptr")]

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
fn oversized_reserve_fails_without_abort() {
    let h = heap();
    let mut v: AVec<u8, StdCompat<Heap>> = AVec::new_in(StdCompat::new(h.clone()));
    v.push(1);
    // LARGE (> 1 MiB) is not served yet: an error, not an abort.
    assert!(v.try_reserve_exact(2 << 20).is_err());
    assert_eq!(v[0], 1);
    drop(v);
    assert_eq!(h.stats().in_use, 0);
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
