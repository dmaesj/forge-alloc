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
/// Round-tripping is lossless in both directions:
/// `StdCompat<Api2Compat<A>>` behaves as `A`, and `Api2Compat<StdCompat<F>>`
/// behaves as `F` for non-zero layouts.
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
// and the equivalent `Layout`; the caller's forge contract (pointer issued by
// `self` for `layout`) is exactly the inner allocator's contract, because
// every pointer `self` issues came from the inner allocator.
unsafe impl<A: allocator_api2::alloc::Allocator> Deallocator for Api2Compat<A> {
    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
        // SAFETY: see the impl-level comment.
        unsafe { self.inner.deallocate(ptr, std_layout(layout)) }
    }
}

// SAFETY: every method forwards to the inner `allocator_api2` allocator,
// whose contract (returned blocks are valid for the layout, distinct while
// live, grow/shrink preserve contents) matches the forge `Allocator`
// contract for non-zero layouts.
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
    /// counts live blocks and remembers the last layout it was given.
    #[derive(Default)]
    struct Counting {
        live: Cell<isize>,
        last: Cell<Option<Layout>>,
    }

    unsafe impl allocator_api2::alloc::Allocator for Counting {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            assert!(layout.size() != 0);
            self.last.set(Some(layout));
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
    fn clone_when_inner_is_clone() {
        #[derive(Clone)]
        struct C;
        let a = Api2Compat::new(C);
        let _b = a.clone();
    }
}
