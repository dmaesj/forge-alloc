//! `StdCompat<X>` for a `MoveStable` `X`: an `allocator_api2` `Vec` that owns
//! the allocator survives being moved around (returned from a function, boxed
//! and unboxed, `mem::swap` / `mem::replace`d, its allocator detached and
//! moved on its own), with pushes (and so grows) after every move.
//!
//! Every allocator here sits on heap or global memory, so the suite runs
//! under Miri, which is what catches a dangling block after a move. The
//! inline-memory case is covered only through a borrow (`&BumpArena<
//! InlineBacked<_>>`); owning it is rejected at compile time (see the
//! `compile_fail` doctests on `StdCompat` and `InlineBacked`).

#![cfg(feature = "std")]

use allocator_api2::alloc::{Allocator as A2, Global};
use allocator_api2::vec::Vec as AVec;
use forge_alloc::{
    Api2Compat, BumpArena, Canary, HeapBytes, InlineBacked, MoveStable, Quarantine,
    SharedBumpArena, SizeClassed, Slab, SlabOwner, Statistics, StdCompat, System, WithFallback,
};

/// Builds a `Vec` inside this frame and returns it: the `Vec` (and the
/// allocator it owns) moves out to the caller.
fn filled<A: A2>(alloc: A, base: u64, init_cap: usize) -> AVec<u64, A> {
    let mut v = AVec::with_capacity_in(init_cap, alloc);
    for i in 0..4 {
        v.push(base + i);
    }
    v
}

fn check<A: A2>(v: &AVec<u64, A>, base: u64) {
    for (i, x) in v.iter().enumerate() {
        assert_eq!(*x, base + i as u64, "element {i} corrupted after a move");
    }
}

/// Every `Vec` here ends with at most 9 elements, so `init_cap = 32` never
/// reallocates (for fixed-slot allocators) and `init_cap = 1` grows through
/// several reallocations (for everything else).
fn exercise<A: A2>(mut mk: impl FnMut() -> A, init_cap: usize) {
    // 1. Returned from a function.
    let mut v = filled(mk(), 0, init_cap);
    v.push(4);
    check(&v, 0);

    // 2. Moved onto the heap and back out.
    let boxed = std::boxed::Box::new(v);
    let mut v = *boxed;
    v.push(5);
    check(&v, 0);

    // 3. `mem::swap` with a Vec owning a different allocator instance.
    let mut w = filled(mk(), 100, init_cap);
    core::mem::swap(&mut v, &mut w);
    v.push(104);
    w.push(6);
    check(&v, 100);
    check(&w, 0);

    // 4. `mem::replace`.
    let mut old = core::mem::replace(&mut v, filled(mk(), 200, init_cap));
    old.push(105);
    v.push(204);
    check(&old, 100);
    check(&v, 200);

    // 5. Allocator detached from its buffer, moved through the heap on its
    //    own, then reattached.
    let (ptr, len, cap, alloc) = w.into_raw_parts_with_alloc();
    let alloc = std::boxed::Box::new(alloc);
    // SAFETY: the parts come straight from `into_raw_parts_with_alloc`.
    let mut w = unsafe { AVec::from_raw_parts_in(ptr, len, cap, *alloc) };
    w.push(7);
    w.push(8);
    check(&w, 0);

    // Free in an order unrelated to creation.
    drop(v);
    drop(w);
    drop(old);
}

fn heap_arena(bytes: usize) -> BumpArena<HeapBytes> {
    BumpArena::new(HeapBytes::new(bytes).unwrap()).unwrap()
}

#[test]
fn system() {
    exercise(|| StdCompat::new(System), 1);
}

#[test]
fn bump_arena_over_heap_bytes() {
    exercise(|| StdCompat::new(heap_arena(4096)), 1);
}

#[test]
fn shared_bump_arena_over_heap_bytes() {
    exercise(
        || StdCompat::new(SharedBumpArena::new(HeapBytes::new(4096).unwrap()).unwrap()),
        1,
    );
}

#[test]
fn slab_over_heap_arena() {
    exercise(
        || StdCompat::new(Slab::<[u64; 32], _>::new(4, heap_arena(4096)).unwrap()),
        32,
    );
}

#[test]
fn slab_owner_over_heap_arena() {
    exercise(
        || StdCompat::new(SlabOwner::<[u64; 32], _>::new(4, heap_arena(4096)).unwrap()),
        32,
    );
}

#[test]
fn size_classed_over_heap_arena() {
    exercise(
        || StdCompat::new(SizeClassed::with_default_classes(heap_arena(16 * 1024), 4).unwrap()),
        1,
    );
}

#[test]
fn with_fallback_heap_arena_then_system() {
    // A tiny primary, so growth spills into the secondary.
    exercise(
        || StdCompat::new(WithFallback::new(heap_arena(64), System)),
        1,
    );
}

#[test]
fn hardening_stack_over_system() {
    exercise(
        || {
            StdCompat::new(Canary::new_with_seed(
                Statistics::new(Quarantine::<_, 4>::new(System)),
                0x5eed,
            ))
        },
        1,
    );
}

#[test]
fn canary_over_size_classed_heap_arena() {
    exercise(
        || {
            StdCompat::new(Canary::new_with_seed(
                SizeClassed::with_default_classes(heap_arena(16 * 1024), 4).unwrap(),
                0x5eed,
            ))
        },
        1,
    );
}

#[test]
fn borrowed_inline_arena() {
    let a = BumpArena::new(InlineBacked::<{ 16 * 1024 }>::new()).unwrap();
    let b = BumpArena::new(InlineBacked::<{ 16 * 1024 }>::new()).unwrap();
    let mut flip = false;
    exercise(
        || {
            flip = !flip;
            StdCompat::new(if flip { &a } else { &b })
        },
        1,
    );
}

#[test]
fn api2_compat_global() {
    exercise(|| StdCompat::new(Api2Compat::new(Global)), 1);
}

#[test]
fn copies_of_a_copy_allocator_free_each_others_blocks() {
    // Clause 2: `StdCompat<System>` / `StdCompat<&A>` are `Copy`; a block
    // grown and freed through a copy must be fine.
    let arena = heap_arena(4096);
    let a = StdCompat::new(&arena);
    let mut v = AVec::with_capacity_in(1, a);
    v.push(1u64);
    let mut w = v.clone(); // clones the allocator
    w.push(2);
    v.push(3);
    drop(v);
    assert_eq!(&w[..], &[1, 2]);
}

/// Compile-time: every shipped allocator over OS/heap/static memory is
/// `MoveStable` (and so usable behind an owned `StdCompat`).
#[allow(dead_code)]
fn assert_move_stable() {
    fn is<T: MoveStable>() {}
    is::<System>();
    is::<HeapBytes>();
    is::<forge_alloc::StaticBacked<'static>>();
    is::<BumpArena<HeapBytes>>();
    is::<SharedBumpArena<HeapBytes>>();
    is::<forge_alloc::StackAlloc<HeapBytes>>();
    is::<Slab<u64, BumpArena<HeapBytes>>>();
    is::<SlabOwner<u64, BumpArena<HeapBytes>>>();
    // `SlabOwner` keeps its slab behind an `Arc`, so even an inline backing is fine.
    is::<SlabOwner<u64, InlineBacked<1024>>>();
    is::<SizeClassed<BumpArena<HeapBytes>, 8>>();
    is::<WithFallback<BumpArena<HeapBytes>, System>>();
    is::<forge_alloc::BumpDeallocator<'static>>();
    is::<&BumpArena<InlineBacked<1024>>>();
    is::<Api2Compat<Global>>();
    is::<Canary<System>>();
    is::<Statistics<System>>();
    is::<Quarantine<System, 4>>();
    is::<forge_alloc::PoisonOnFree<System>>();
    is::<forge_alloc::ZeroizeOnFree<System>>();
    is::<forge_alloc::CacheJitter<System>>();
    is::<forge_alloc::Faulty<System, forge_alloc::NeverFail>>();
    is::<forge_alloc::Watermark<System, forge_alloc::NullHandler>>();
    #[cfg(any(unix, windows))]
    {
        is::<forge_alloc::MmapBacked>();
        is::<forge_alloc::LockedMmapBacked>();
        is::<forge_alloc::HugePageBacked>();
        is::<forge_alloc::GuardPage<forge_alloc::MmapBacked>>();
        is::<forge_alloc::HugePageAligned<forge_alloc::MmapBacked>>();
        is::<forge_alloc::NumaLocal<forge_alloc::MmapBacked>>();
        is::<forge_alloc::SplitMetadata<forge_alloc::MmapBacked>>();
        is::<forge_alloc::ExtendableSlab<u64>>();
    }
}
