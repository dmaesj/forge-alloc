//! `Api2Compat<A>` — use an `allocator_api2` allocator as a forge
//! [`Allocator`]. The reverse of [`StdCompat`](super::StdCompat).

use core::alloc::Layout;
use core::ptr::NonNull;

use super::allocator::{Allocator, Deallocator};
use super::non_zero_layout::{AllocError, NonZeroLayout};

/// Adapter that lets an [`allocator_api2::alloc::Allocator`] stand in
/// wherever a forge [`Allocator`] is required. The reverse of
/// [`StdCompat`](super::StdCompat).
///
/// Every call is a straight forward: the [`NonZeroLayout`] is converted to a
/// [`Layout`] (lossless; a `NonZeroLayout` is always a valid `Layout`), and
/// `allocate`, `allocate_zeroed`, `deallocate`, `grow` and `shrink` go to the
/// inner allocator's methods of the same name. `usable_size` reports `None`
/// and `reset` fails (the forge defaults), because `allocator_api2` has no
/// way to answer either.
///
/// Typical use: give a forge-generic container a test or fault-injecting
/// allocator that only speaks `allocator_api2` (for example
/// `allocator_api2::alloc::Global`).
///
/// The allocation domain (which instances may free which pointers, see the
/// [`Deallocator`] safety contract) is the inner allocator's: a pointer may
/// be freed through any `Api2Compat` whose inner allocator could free it
/// directly (for `allocator_api2`, that includes clones and copies of the
/// allocator that issued it).
///
/// Round-tripping preserves allocation behaviour, with two caveats:
/// - `StdCompat<Api2Compat<A>>` behaves as `A` for non-zero layouts;
///   zero-size requests are absorbed by `StdCompat` and never reach `A`.
/// - `Api2Compat<StdCompat<F>>` allocates, frees and resizes as `F` (all
///   layouts are non-zero, so `StdCompat`'s ZST path is never taken), but
///   `F`'s forge-only extras (`usable_size`, `reset`, `capacity_bytes`,
///   `corruption_events`) are not visible through the `allocator_api2`
///   layer and report the forge defaults. Use `F` directly when they matter.
#[derive(Copy, Clone, Debug, Default)]
pub struct Api2Compat<A> {
    inner: A,
}

impl<A> Api2Compat<A> {
    /// Wrap an `allocator_api2` allocator.
    #[inline]
    pub const fn new(inner: A) -> Self {
        Self { inner }
    }

    /// Borrow the inner allocator.
    #[inline]
    pub fn inner(&self) -> &A {
        &self.inner
    }

    /// Consume the adapter and return the inner allocator.
    #[inline]
    pub fn into_inner(self) -> A {
        self.inner
    }
}

#[inline]
fn std_layout(layout: NonZeroLayout) -> Layout {
    layout.to_layout()
}

// SAFETY: `deallocate` forwards to the inner allocator with the same pointer
// and the equivalent `Layout`. The caller's forge contract (pointer issued by
// this domain, `layout` *equal* to the issuing layout, not yet freed) implies
// the inner allocator's (pointer currently allocated by it, `layout` *fits*
// the block), because every pointer `self` issues came from the inner
// allocator for exactly the layout the forge caller passed.
unsafe impl<A: allocator_api2::alloc::Allocator> Deallocator for Api2Compat<A> {
    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
        // SAFETY: see the impl-level comment.
        unsafe { self.inner.deallocate(ptr, std_layout(layout)) }
    }
}

// SAFETY: every method forwards to the inner `allocator_api2` allocator,
// whose contract (returned blocks are aligned and at least `layout.size()`
// long, distinct while live, grow/shrink preserve contents and leave the old
// block live on error, `allocate_zeroed` zeroes) implies the forge
// `Allocator` contract. Forge layouts are never zero-size, so the
// `allocator_api2` ZST path is never exercised, and forge's grow/shrink
// preconditions (same alignment) are strictly narrower than allocator_api2's.
unsafe impl<A: allocator_api2::alloc::Allocator> Allocator for Api2Compat<A> {
    #[inline]
    fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
        self.inner.allocate(std_layout(layout))
    }

    #[inline]
    fn allocate_zeroed(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
        self.inner.allocate_zeroed(std_layout(layout))
    }

    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: the caller upholds forge `grow`'s contract, which implies
        // allocator_api2's (`new.size() >= old.size()`, `ptr` from `self`).
        unsafe { self.inner.grow(ptr, std_layout(old), std_layout(new)) }
    }

    #[inline]
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: as in `grow`, with `new.size() <= old.size()`.
        unsafe { self.inner.shrink(ptr, std_layout(old), std_layout(new)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StdCompat;
    use core::cell::Cell;

    /// A minimal allocator_api2 allocator over the global allocator that
    /// counts live blocks, remembers the last layout it was given, and fails
    /// every `allocate` while `fail` is set.
    #[derive(Default)]
    struct Counting {
        live: Cell<isize>,
        last: Cell<Option<Layout>>,
        fail: Cell<bool>,
    }

    unsafe impl allocator_api2::alloc::Allocator for Counting {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            assert!(layout.size() != 0);
            self.last.set(Some(layout));
            if self.fail.get() {
                return Err(AllocError);
            }
            // SAFETY: non-zero size, checked above.
            let p = NonNull::new(unsafe { alloc::alloc::alloc(layout) }).ok_or(AllocError)?;
            self.live.set(self.live.get() + 1);
            Ok(NonNull::slice_from_raw_parts(p, layout.size()))
        }
        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            self.last.set(Some(layout));
            self.live.set(self.live.get() - 1);
            // SAFETY: issued by `allocate` with this layout.
            unsafe { alloc::alloc::dealloc(ptr.as_ptr(), layout) }
        }
    }

    fn nzl(size: usize, align: usize) -> NonZeroLayout {
        NonZeroLayout::from_size_align(size, align).unwrap()
    }

    #[test]
    fn forwards_allocate_and_deallocate_with_same_layout() {
        let a = Api2Compat::new(Counting::default());
        let l = nzl(48, 16);
        let b = a.allocate(l).unwrap();
        assert!(b.len() >= 48);
        assert_eq!(b.cast::<u8>().as_ptr() as usize % 16, 0);
        assert_eq!(
            a.inner().last.get(),
            Some(Layout::from_size_align(48, 16).unwrap())
        );
        unsafe { a.deallocate(b.cast(), l) };
        assert_eq!(a.inner().live.get(), 0);
    }

    #[test]
    fn allocate_zeroed_is_zero() {
        let a = Api2Compat::new(Counting::default());
        let l = nzl(64, 8);
        let b = a.allocate_zeroed(l).unwrap();
        let s = unsafe { core::slice::from_raw_parts(b.cast::<u8>().as_ptr(), 64) };
        assert!(s.iter().all(|&x| x == 0));
        unsafe { a.deallocate(b.cast(), l) };
    }

    #[test]
    fn grow_and_shrink_preserve_contents() {
        let a = Api2Compat::new(Counting::default());
        let (l1, l2, l3) = (nzl(8, 8), nzl(64, 8), nzl(4, 8));
        let p = a.allocate(l1).unwrap().cast::<u8>();
        unsafe {
            for i in 0..8 {
                *p.as_ptr().add(i) = i as u8;
            }
            let q = a.grow(p, l1, l2).unwrap().cast::<u8>();
            for i in 0..8 {
                assert_eq!(*q.as_ptr().add(i), i as u8);
            }
            let r = a.shrink(q, l2, l3).unwrap().cast::<u8>();
            for i in 0..4 {
                assert_eq!(*r.as_ptr().add(i), i as u8);
            }
            a.deallocate(r, l3);
        }
        assert_eq!(a.inner().live.get(), 0);
    }

    #[test]
    fn usable_size_none_and_reset_fails() {
        let mut a = Api2Compat::new(Counting::default());
        let l = nzl(16, 8);
        let b = a.allocate(l).unwrap().cast::<u8>();
        assert_eq!(unsafe { a.usable_size(b, l) }, None);
        unsafe { a.deallocate(b, l) };
        assert!(a.reset().is_err());
    }

    #[test]
    fn round_trips_through_std_compat() {
        // forge -> api2 -> forge
        let a = Api2Compat::new(StdCompat::new(Api2Compat::new(Counting::default())));
        let l = nzl(32, 8);
        let b = a.allocate(l).unwrap();
        unsafe { a.deallocate(b.cast(), l) };
        assert_eq!(a.inner().inner().inner().live.get(), 0);

        // api2 -> forge -> api2
        let s = StdCompat::new(Api2Compat::new(Counting::default()));
        let v = {
            let mut v = allocator_api2::vec::Vec::new_in(&s);
            v.extend_from_slice(&[1u32, 2, 3]);
            v.iter().sum::<u32>()
        };
        assert_eq!(v, 6);
        assert_eq!(s.inner().inner().live.get(), 0);
    }

    #[test]
    fn inner_alloc_error_propagates() {
        let a = Api2Compat::new(Counting::default());
        a.inner().fail.set(true);
        assert_eq!(a.allocate(nzl(16, 8)), Err(AllocError));
        assert_eq!(a.allocate_zeroed(nzl(16, 8)), Err(AllocError));
        assert_eq!(a.inner().live.get(), 0);
    }

    #[test]
    fn failed_resize_leaves_old_block_live() {
        let a = Api2Compat::new(Counting::default());
        let (small, big) = (nzl(8, 8), nzl(64, 8));
        let p = a.allocate(big).unwrap().cast::<u8>();
        unsafe {
            for i in 0..8 {
                *p.as_ptr().add(i) = 0xA0 | i as u8;
            }
            a.inner().fail.set(true);
            // allocator_api2's default grow/shrink allocate-copy-free; the
            // failed allocate must surface as Err with `p` untouched.
            assert_eq!(a.grow(p, big, nzl(128, 8)), Err(AllocError));
            assert_eq!(a.shrink(p, big, small), Err(AllocError));
            assert_eq!(a.inner().live.get(), 1);
            for i in 0..8 {
                assert_eq!(*p.as_ptr().add(i), 0xA0 | i as u8);
            }
            a.inner().fail.set(false);
            a.deallocate(p, big);
        }
        assert_eq!(a.inner().live.get(), 0);
    }

    #[test]
    fn deallocate_after_grow_forwards_the_new_layout() {
        let a = Api2Compat::new(Counting::default());
        let (l1, l2) = (nzl(8, 16), nzl(96, 16));
        let p = a.allocate(l1).unwrap().cast::<u8>();
        unsafe {
            let q = a.grow(p, l1, l2).unwrap();
            assert!(q.len() >= 96);
            assert_eq!(q.cast::<u8>().as_ptr() as usize % 16, 0);
            a.deallocate(q.cast(), l2);
        }
        assert_eq!(a.inner().last.get(), Some(l2.to_layout()));
        assert_eq!(a.inner().live.get(), 0);
    }

    #[test]
    fn works_over_global_and_by_reference() {
        let g = Api2Compat::new(allocator_api2::alloc::Global);
        let l = nzl(24, 8);
        let big = nzl(4096, 8);
        // Forge blanket `&A` impl over the adapter.
        let r = &g;
        let b = r.allocate_zeroed(l).unwrap().cast::<u8>();
        unsafe {
            let b = r.grow(b, l, big).unwrap().cast::<u8>();
            assert_eq!(*b.as_ptr().add(23), 0);
            let b = r.shrink(b, big, l).unwrap().cast::<u8>();
            // `Global` is a stateless forwarder: any instance (here a copy)
            // is the same allocation domain.
            let g2 = g;
            g2.deallocate(b, l);
        }
        assert_eq!(g.capacity_bytes(), None);
        assert_eq!(g.corruption_events(), 0);

        // allocator_api2's blanket `&A` impl inside the adapter.
        let c = Counting::default();
        let byref = Api2Compat::new(&c);
        let b = byref.allocate(l).unwrap();
        unsafe { byref.deallocate(b.cast(), l) };
        assert_eq!(c.live.get(), 0);
    }

    #[test]
    fn send_sync_follow_inner() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Api2Compat<allocator_api2::alloc::Global>>();
    }

    #[test]
    fn clone_when_inner_is_clone() {
        #[derive(Clone)]
        struct C;
        let a = Api2Compat::new(C);
        let _b = a.clone();
    }
}
