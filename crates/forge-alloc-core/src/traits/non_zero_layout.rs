//! `NonZeroLayout`, the library's internal layout contract, plus the
//! `StdCompat<A>` shim that bridges to `allocator_api2::Allocator`.
//!
//! ZSTs are absorbed at the `StdCompat` boundary so that no primitive ever
//! sees `size == 0`. This eliminates a recurring class of subtle bugs around
//! dangling-pointer handling.

use core::alloc::Layout;
use core::fmt;
use core::num::NonZeroUsize;
use core::ptr::NonNull;

pub use allocator_api2::alloc::AllocError;

/// A `Layout` with `size > 0` and a power-of-two alignment.
///
/// All primitives in this crate take `NonZeroLayout` rather than `Layout`. ZST
/// handling happens once, at the [`StdCompat`] boundary, instead of being
/// reinvented in every implementor.
#[derive(Copy, Clone, PartialEq, Eq)]
pub struct NonZeroLayout {
    size: NonZeroUsize,
    align: NonZeroUsize,
}

impl NonZeroLayout {
    /// Construct from a non-zero size and non-zero alignment.
    ///
    /// Returns [`LayoutError`] if `align` is not a power of two or if rounding
    /// `size` up to `align` would overflow `isize::MAX`.
    #[inline]
    pub const fn new(size: NonZeroUsize, align: NonZeroUsize) -> Result<Self, LayoutError> {
        if !align.get().is_power_of_two() {
            return Err(LayoutError);
        }
        // Match std::alloc::Layout's overflow rule: size, when rounded up to
        // align, must not exceed isize::MAX.
        let max = (isize::MAX as usize) - (align.get() - 1);
        if size.get() > max {
            return Err(LayoutError);
        }
        Ok(Self { size, align })
    }

    /// Construct from raw `usize` size and alignment. Convenience wrapper.
    #[inline]
    pub const fn from_size_align(size: usize, align: usize) -> Result<Self, LayoutError> {
        let Some(size) = NonZeroUsize::new(size) else {
            return Err(LayoutError);
        };
        let Some(align) = NonZeroUsize::new(align) else {
            return Err(LayoutError);
        };
        Self::new(size, align)
    }

    /// Layout for storing one `T`. Returns `None` if `T` is a ZST.
    #[inline]
    pub const fn for_type<T>() -> Option<Self> {
        let size = core::mem::size_of::<T>();
        let align = core::mem::align_of::<T>();
        let Some(size) = NonZeroUsize::new(size) else {
            return None;
        };
        // align_of always returns a power of two, never zero — unwrap is safe.
        let align = match NonZeroUsize::new(align) {
            Some(a) => a,
            None => return None,
        };
        match Self::new(size, align) {
            Ok(layout) => Some(layout),
            Err(_) => None,
        }
    }

    /// Layout for an array of `n` `T`s. Returns `None` if `T` is a ZST,
    /// `n` is zero, or the resulting size overflows.
    ///
    /// Mirrors `core::alloc::Layout::array::<T>(n)`'s padding rules: each
    /// element is padded out to `align_of::<T>()` (which `size_of::<T>()`
    /// already encodes via the trailing-pad rule, so for sized types the
    /// product is identical). The explicit `pad_to_align` step keeps the
    /// math correct if a future `repr` ever lets `size_of` skip the
    /// trailing pad — `#[repr(C, packed)]` types stay correct because
    /// their `align` is 1 and `pad_to_align` is a no-op.
    #[inline]
    pub const fn array<T>(n: usize) -> Option<Self> {
        let Some(elem) = Self::for_type::<T>() else {
            return None;
        };
        let padded = elem.pad_to_align();
        let Some(total) = padded.size.get().checked_mul(n) else {
            return None;
        };
        let Some(total) = NonZeroUsize::new(total) else {
            return None;
        };
        match Self::new(total, padded.align) {
            Ok(l) => Some(l),
            Err(_) => None,
        }
    }

    /// Size in bytes. Guaranteed nonzero.
    #[inline]
    pub const fn size(&self) -> NonZeroUsize {
        self.size
    }

    /// Alignment in bytes. Guaranteed nonzero and a power of two.
    #[inline]
    pub const fn align(&self) -> NonZeroUsize {
        self.align
    }

    /// Round `size` up so the layout's total footprint is a multiple of
    /// `align`. Useful for packing arrays of this layout end-to-end.
    #[inline]
    pub const fn pad_to_align(&self) -> Self {
        let align = self.align.get();
        // The plain `+` cannot overflow. Rust evaluates `size + align - 1` as
        // `(size + align) - 1`, so the load-bearing intermediate is `size +
        // align`, NOT the final `size + align - 1`. `new` caps `size` at
        // `isize::MAX - (align - 1)`, so `size + align <= isize::MAX + 1`.
        // That ceiling is `2^(usize::BITS - 1)` (2^63 on 64-bit, 2^31 on
        // 32-bit) — always `<= usize::MAX = 2^usize::BITS - 1`, so the
        // intermediate fits without wrapping on every target width.
        let padded = (self.size.get() + align - 1) & !(align - 1);
        // Pin that load-bearing coincidence: `isize::MAX - (align - 1)` is
        // itself an `align`-multiple (since `isize::MAX + 1 = 2^(usize::BITS
        // - 1)` is a power of two, hence a multiple of every power-of-two
        // align <= it), so rounding the capped size up never exceeds it. This struct-literal bypasses `new`, so if a
        // future change ever loosened `new`'s bound to `isize::MAX`, the
        // result could violate `to_layout`'s `from_size_align_unchecked`
        // precondition and feed UB to the real `Global`. Catch that here.
        debug_assert!(
            padded <= (isize::MAX as usize) - (align - 1),
            "pad_to_align: padded size exceeds the isize::MAX layout bound",
        );
        // `padded >= size.get() > 0`, so `NonZeroUsize::new` is provably
        // `Some`; the `None` arm is unreachable (kept only because `?`/unwrap
        // aren't available in this `const fn`).
        let size = match NonZeroUsize::new(padded) {
            Some(s) => s,
            None => self.size,
        };
        Self {
            size,
            align: self.align,
        }
    }

    /// Convert to a standard `core::alloc::Layout`. Always succeeds.
    #[inline]
    pub const fn to_layout(&self) -> Layout {
        // SAFETY: NonZeroLayout's invariants are a strict superset of Layout's.
        unsafe { Layout::from_size_align_unchecked(self.size.get(), self.align.get()) }
    }
}

impl fmt::Debug for NonZeroLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NonZeroLayout")
            .field("size", &self.size.get())
            .field("align", &self.align.get())
            .finish()
    }
}

impl TryFrom<Layout> for NonZeroLayout {
    type Error = LayoutError;
    #[inline]
    fn try_from(value: Layout) -> Result<Self, Self::Error> {
        Self::from_size_align(value.size(), value.align())
    }
}

impl From<NonZeroLayout> for Layout {
    #[inline]
    fn from(value: NonZeroLayout) -> Self {
        value.to_layout()
    }
}

/// Errors returned when constructing a [`NonZeroLayout`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LayoutError;

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid NonZeroLayout (zero size, zero/non-power-of-two align, or overflow)")
    }
}

#[cfg(feature = "std")]
impl std::error::Error for LayoutError {}

/// Adapter that exposes any [`crate::Allocator`] as an
/// [`allocator_api2::alloc::Allocator`].
///
/// Handles zero-sized allocations at the boundary — the inner allocator never
/// receives a `size == 0` request.
///
/// Every block it returns reports a length of exactly the requested size,
/// even when the inner allocator handed out more (a `Slab` slot, a size
/// class). `allocator_api2` lets a caller free or resize a block with any
/// size between the requested size and the reported length, while the forge
/// [`Deallocator`](crate::Deallocator) contract requires the *exact* issuing
/// layout; reporting the requested size makes the two coincide.
///
/// # Only move-stable allocators
///
/// `StdCompat<A>` is an `allocator_api2` allocator only when
/// `A:` [`MoveStable`](crate::MoveStable). `allocator_api2` lets safe code
/// move an allocator while its blocks are live (a `Vec<T, A>` owns `A` and is
/// moved freely), so an allocator whose memory sits inside the value (an
/// `InlineBacked` arena) would leave those blocks dangling. For such an
/// allocator, wrap a reference instead: `StdCompat::new(&arena)`.
///
/// ```compile_fail,E0277
/// use core::ptr::NonNull;
/// use forge_alloc_core::{AllocError, Allocator, Deallocator, NonZeroLayout, StdCompat};
///
/// /// Hands out memory from an array stored inside the value.
/// struct Inline([u8; 64]);
/// unsafe impl Deallocator for Inline {
///     unsafe fn deallocate(&self, _: NonNull<u8>, _: NonZeroLayout) {}
/// }
/// unsafe impl Allocator for Inline {
///     fn allocate(&self, _: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
///         Err(AllocError)
///     }
/// }
/// fn api2<A: allocator_api2::alloc::Allocator>(_: A) {}
///
/// api2(StdCompat::new(Inline([0; 64]))); // error: `Inline: MoveStable` is not satisfied
/// ```
///
/// A reference is always move-stable:
///
/// ```
/// # use core::ptr::NonNull;
/// # use forge_alloc_core::{AllocError, Allocator, Deallocator, NonZeroLayout, StdCompat};
/// # struct Inline([u8; 64]);
/// # unsafe impl Deallocator for Inline {
/// #     unsafe fn deallocate(&self, _: NonNull<u8>, _: NonZeroLayout) {}
/// # }
/// # unsafe impl Allocator for Inline {
/// #     fn allocate(&self, _: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
/// #         Err(AllocError)
/// #     }
/// # }
/// # fn api2<A: allocator_api2::alloc::Allocator>(_: A) {}
/// let inline = Inline([0; 64]);
/// api2(StdCompat::new(&inline));
/// ```
#[derive(Copy, Clone, Debug, Default)]
pub struct StdCompat<A> {
    inner: A,
}

impl<A> StdCompat<A> {
    /// Wrap an inner allocator.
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

impl<A: crate::Allocator> StdCompat<A> {
    /// Move a block to a fresh allocation with layout `new`, copying
    /// `min(old.size(), new.size())` bytes, then free the old block. Used when
    /// an allocator-api2 `grow` / `shrink` changes the alignment, which the
    /// forge `grow` / `shrink` contract does not allow. On allocation failure
    /// the old block is untouched and still owned by the caller.
    ///
    /// # Safety
    ///
    /// `ptr` must be a live block issued by `self.inner` with layout `old`.
    unsafe fn relocate(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let dst = exact(self.inner.allocate(new)?, new);
        let n = core::cmp::min(old.size().get(), new.size().get());
        // SAFETY: `ptr` is valid for `old.size() >= n` bytes; `dst` is a fresh,
        // disjoint block of at least `new.size() >= n` bytes; then `ptr` is
        // freed with the layout it was issued for.
        unsafe {
            core::ptr::copy_nonoverlapping(ptr.as_ptr(), dst.cast::<u8>().as_ptr(), n);
            self.inner.deallocate(ptr, old);
        }
        Ok(dst)
    }
}

/// `block` with its length cut to `layout.size()`. See [`StdCompat`]: an
/// `allocator_api2` caller may hand back any size up to the reported length,
/// and the inner forge allocator must see exactly the size it issued for.
#[inline]
fn exact(block: NonNull<[u8]>, layout: NonZeroLayout) -> NonNull<[u8]> {
    debug_assert!(block.len() >= layout.size().get());
    NonNull::slice_from_raw_parts(block.cast::<u8>(), layout.size().get())
}

/// Build the dangling pointer used for zero-sized allocations. Per the
/// `allocator_api2::Allocator` contract, even ZST returns must be aligned to
/// the layout's alignment; `NonNull::<u8>::dangling()` is aligned to 1 and is
/// not sufficient when the requested layout has `align > 1` (e.g.
/// `Layout::new::<[u32; 0]>()` with alignment 4).
#[inline]
fn dangling_for_align(align: usize) -> NonNull<u8> {
    // Invariants from a valid `Layout`: align is a power of two and non-zero,
    // so it is a valid pointer value.
    debug_assert!(align.is_power_of_two() && align != 0);
    // The result is a ZST sentinel that is never dereferenced, so it carries
    // no provenance; `without_provenance_mut` builds it as a bare address and
    // keeps Miri's int-to-ptr provenance check quiet.
    let ptr = core::ptr::without_provenance_mut::<u8>(align);
    // SAFETY: `align` is non-zero, so the resulting pointer is non-null.
    unsafe { NonNull::new_unchecked(ptr) }
}

unsafe impl<A: crate::Allocator + crate::MoveStable> allocator_api2::alloc::Allocator
    for StdCompat<A>
{
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        match NonZeroLayout::try_from(layout) {
            Ok(nzl) => self.inner.allocate(nzl).map(|b| exact(b, nzl)),
            Err(_) => Ok(NonNull::slice_from_raw_parts(
                dangling_for_align(layout.align()),
                0,
            )),
        }
    }

    /// Forwarded (rather than the allocator-api2 default of allocate + zero)
    /// so the inner allocator's own `allocate_zeroed` runs: it may skip the
    /// zeroing for memory it knows is already zero.
    #[inline]
    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        match NonZeroLayout::try_from(layout) {
            Ok(nzl) => self.inner.allocate_zeroed(nzl).map(|b| exact(b, nzl)),
            Err(_) => Ok(NonNull::slice_from_raw_parts(
                dangling_for_align(layout.align()),
                0,
            )),
        }
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if let Ok(nzl) = NonZeroLayout::try_from(layout) {
            // SAFETY: forwarded from the caller of `<StdCompat<_> as
            // allocator_api2::Allocator>::deallocate`, who already promises
            // that `ptr` was issued by `self` for `layout`. ZST layouts are
            // filtered out above.
            unsafe { self.inner.deallocate(ptr, nzl) }
        }
        // ZST: no-op. `ptr` is dangling per allocator-api2 contract.
    }

    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        match (NonZeroLayout::try_from(old), NonZeroLayout::try_from(new)) {
            (Ok(old_nz), Ok(new_nz)) if old_nz.align() == new_nz.align() => {
                // SAFETY: caller upholds allocator-api2's grow contract, and
                // the alignments match as forge `grow` requires.
                unsafe { self.inner.grow(ptr, old_nz, new_nz) }.map(|b| exact(b, new_nz))
            }
            (Ok(old_nz), Ok(new_nz)) => {
                // allocator-api2 allows the alignment to change; forge `grow`
                // does not. Relocate instead of forwarding.
                // SAFETY: caller promises `ptr` came from `self` with `old`.
                unsafe { self.relocate(ptr, old_nz, new_nz) }
            }
            (Err(_), Ok(new_nz)) => self.inner.allocate(new_nz).map(|b| exact(b, new_nz)),
            (Ok(_), Err(_)) => Err(AllocError),
            (Err(_), Err(_)) => Ok(NonNull::slice_from_raw_parts(
                dangling_for_align(new.align()),
                0,
            )),
        }
    }

    /// Routed through `grow` (rather than the allocator-api2
    /// default of `allocate_zeroed` + copy + free, which never resizes in
    /// place), then zeroes the new tail `old.size()..new.size()`. Growing
    /// from a zero-sized block is a plain `allocate_zeroed`.
    #[inline]
    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if old.size() == 0 {
            // Nothing to keep, nothing to free (`ptr` is dangling).
            return self.allocate_zeroed(new);
        }
        // SAFETY: forwarded; the caller upholds allocator-api2's grow
        // contract, which is the same as grow_zeroed's.
        let block = unsafe { self.grow(ptr, old, new) }?;
        // SAFETY: `grow` returned a block of exactly `new.size() >= old.size()`
        // writable bytes, so `old.size()..new.size()` is in bounds.
        unsafe {
            core::ptr::write_bytes(
                block.cast::<u8>().as_ptr().add(old.size()),
                0,
                new.size() - old.size(),
            );
        }
        Ok(block)
    }

    #[inline]
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        match (NonZeroLayout::try_from(old), NonZeroLayout::try_from(new)) {
            (Ok(old_nz), Ok(new_nz)) if old_nz.align() == new_nz.align() => {
                // SAFETY: caller upholds allocator-api2's shrink contract, and
                // the alignments match as forge `shrink` requires.
                unsafe { self.inner.shrink(ptr, old_nz, new_nz) }.map(|b| exact(b, new_nz))
            }
            (Ok(old_nz), Ok(new_nz)) => {
                // Alignment change: relocate (see `grow`).
                // SAFETY: caller promises `ptr` came from `self` with `old`.
                unsafe { self.relocate(ptr, old_nz, new_nz) }
            }
            (Ok(old_nz), Err(_)) => {
                // Shrinking to zero: free and return a dangling pointer
                // aligned to the new layout.
                // SAFETY: caller promises ptr/old came from self.
                unsafe { self.inner.deallocate(ptr, old_nz) };
                Ok(NonNull::slice_from_raw_parts(
                    dangling_for_align(new.align()),
                    0,
                ))
            }
            (Err(_), Err(_)) => {
                // ZST → ZST: in-spec shrink (new.size() == old.size() == 0).
                // No deallocate (ptr is dangling for old ZST); return a fresh
                // dangling pointer aligned to the new layout.
                Ok(NonNull::slice_from_raw_parts(
                    dangling_for_align(new.align()),
                    0,
                ))
            }
            // (Err, Ok): growing from zero to non-zero via shrink is a
            // contract violation in allocator-api2; the inner allocator must
            // not be called.
            (Err(_), Ok(_)) => Err(AllocError),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_size() {
        assert!(NonZeroLayout::from_size_align(0, 8).is_err());
    }

    #[test]
    fn rejects_non_power_of_two_align() {
        assert!(NonZeroLayout::from_size_align(16, 3).is_err());
    }

    #[test]
    fn for_type_zst_returns_none() {
        assert!(NonZeroLayout::for_type::<()>().is_none());
    }

    #[test]
    fn for_type_struct_returns_some() {
        let l = NonZeroLayout::for_type::<u64>().expect("u64 is not a ZST");
        assert_eq!(l.size().get(), 8);
        assert_eq!(l.align().get(), 8);
    }

    #[test]
    fn pad_to_align_rounds_up() {
        let l = NonZeroLayout::from_size_align(13, 8).unwrap();
        assert_eq!(l.pad_to_align().size().get(), 16);
    }

    #[test]
    fn pad_to_align_idempotent_when_aligned() {
        let l = NonZeroLayout::from_size_align(16, 8).unwrap();
        assert_eq!(l.pad_to_align().size().get(), 16);
    }

    #[test]
    fn roundtrip_via_layout() {
        let nzl = NonZeroLayout::from_size_align(24, 8).unwrap();
        let l: Layout = nzl.into();
        let back: NonZeroLayout = l.try_into().unwrap();
        assert_eq!(nzl, back);
    }

    #[test]
    fn array_overflow_returns_none() {
        assert!(NonZeroLayout::array::<u64>(usize::MAX).is_none());
    }

    #[test]
    fn array_zero_elements_returns_none() {
        assert!(NonZeroLayout::array::<u64>(0).is_none());
    }

    /// Boundary: `size == isize::MAX - (align - 1)` is exactly the largest
    /// permitted size for the given alignment per `NonZeroLayout::new`'s
    /// overflow rule. Off-by-one here would either spuriously reject the
    /// boundary or accept a value one past it.
    #[test]
    fn new_accepts_exact_isize_max_minus_align_minus_one() {
        for align in [1, 2, 4, 8, 16, 32, 1024, 4096] {
            let max = (isize::MAX as usize) - (align - 1);
            let r = NonZeroLayout::from_size_align(max, align);
            assert!(
                r.is_ok(),
                "size = isize::MAX - (align-1) = {max} with align = {align} must be accepted",
            );
            // One past must be rejected.
            let over = max.wrapping_add(1);
            // (skip when max + 1 wraps past usize::MAX, which doesn't apply
            // for any normal align on 64-bit; on 32-bit isize::MAX < usize::MAX
            // so wrap is impossible too.)
            if over != 0 {
                assert!(
                    NonZeroLayout::from_size_align(over, align).is_err(),
                    "size = isize::MAX - (align-1) + 1 = {over} (align = {align}) must be rejected",
                );
            }
        }
    }

    /// Boundary: `pad_to_align` on a layout whose size is the maximum
    /// admissible — `size + (align - 1)` must not overflow. The constraint
    /// in `new()` guarantees `size + (align - 1) <= isize::MAX`, so the
    /// computed padded value cannot wrap.
    #[test]
    fn pad_to_align_at_boundary_does_not_overflow() {
        for align in [1, 2, 4, 8, 16, 4096] {
            let max = (isize::MAX as usize) - (align - 1);
            let l = NonZeroLayout::from_size_align(max, align).unwrap();
            // pad_to_align should produce size == isize::MAX (already aligned
            // when `size + align - 1 == isize::MAX` and align is a power of two).
            let padded = l.pad_to_align();
            assert!(padded.size().get() >= max);
            assert!(padded.size().get() <= isize::MAX as usize);
        }
    }

    /// `array::<T>(usize::MAX)` must reject via the `checked_mul` overflow
    /// guard rather than panicking or producing a bogus layout.
    #[test]
    fn array_usize_max_elements_returns_none() {
        assert!(NonZeroLayout::array::<u8>(usize::MAX).is_none());
        assert!(NonZeroLayout::array::<u32>(usize::MAX).is_none());
        assert!(NonZeroLayout::array::<u64>(usize::MAX).is_none());
        // Even for a 1-byte-aligned ZST? for_type::<()>() returns None first,
        // so array<()> is None too.
        assert!(NonZeroLayout::array::<()>(usize::MAX).is_none());
    }

    /// Regression: `StdCompat` used to pass the inner allocator's oversized
    /// block length through. An `allocator_api2` caller may then free or
    /// resize with that length (it "fits"), handing the forge inner a layout
    /// other than the issuing one. Every returned length must now be the
    /// requested size, so the only fitting layout is the exact one.
    #[test]
    fn stdcompat_reports_exactly_the_requested_size() {
        use alloc::vec::Vec;
        use allocator_api2::alloc::Allocator as A2;
        use core::cell::RefCell;

        /// Hands out 64-byte-aligned, 256-byte slots whatever the request,
        /// reports the whole slot, and asserts every free / resize names the
        /// exact layout it issued.
        #[derive(Default)]
        struct Oversized {
            issued: RefCell<Vec<(usize, NonZeroLayout)>>,
        }
        impl Oversized {
            /// Forget `ptr`'s record, asserting it was issued with `layout`.
            fn take(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
                let mut v = self.issued.borrow_mut();
                let i = v
                    .iter()
                    .position(|&(p, _)| p == ptr.as_ptr() as usize)
                    .expect("live block");
                assert_eq!(v.swap_remove(i).1, layout, "inexact layout");
            }
        }
        const SLOT: usize = 256;
        fn slot_layout() -> Layout {
            Layout::from_size_align(SLOT, 64).unwrap()
        }
        unsafe impl crate::Deallocator for Oversized {
            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
                self.take(ptr, layout);
                // SAFETY: allocated below with `slot_layout()`.
                unsafe { alloc::alloc::dealloc(ptr.as_ptr(), slot_layout()) };
            }
        }
        // SAFETY: test allocator over the global heap; nothing is stored inline.
        unsafe impl crate::MoveStable for Oversized {}
        unsafe impl crate::Allocator for Oversized {
            fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
                assert!(layout.size().get() <= SLOT && layout.align().get() <= 64);
                // SAFETY: non-zero size.
                let p = NonNull::new(unsafe { alloc::alloc::alloc(slot_layout()) })
                    .ok_or(AllocError)?;
                self.issued.borrow_mut().push((p.as_ptr() as usize, layout));
                Ok(NonNull::slice_from_raw_parts(p, SLOT))
            }
            unsafe fn grow(
                &self,
                ptr: NonNull<u8>,
                old: NonZeroLayout,
                new: NonZeroLayout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                assert!(new.size().get() <= SLOT);
                self.take(ptr, old);
                self.issued.borrow_mut().push((ptr.as_ptr() as usize, new));
                Ok(NonNull::slice_from_raw_parts(ptr, SLOT))
            }
            unsafe fn shrink(
                &self,
                ptr: NonNull<u8>,
                old: NonZeroLayout,
                new: NonZeroLayout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                // SAFETY: forwarded; same in-place behaviour as `grow`.
                unsafe { self.grow(ptr, old, new) }
            }
        }

        let s = StdCompat::new(Oversized::default());
        let l8 = Layout::from_size_align(8, 8).unwrap();
        let l32 = Layout::from_size_align(32, 8).unwrap();
        let l16_16 = Layout::from_size_align(16, 16).unwrap();
        let zst = Layout::from_size_align(0, 8).unwrap();
        // A caller that always uses the reported length, as allocator_api2
        // permits.
        let b = s.allocate(l8).unwrap();
        assert_eq!(b.len(), 8);
        let fit = |len: usize, l: Layout| Layout::from_size_align(len, l.align()).unwrap();
        unsafe {
            let b = s.grow(b.cast(), fit(b.len(), l8), l32).unwrap();
            assert_eq!(b.len(), 32);
            let b = s.shrink(b.cast(), fit(b.len(), l32), l8).unwrap();
            assert_eq!(b.len(), 8);
            // Alignment change: the relocate path.
            let b = s.grow(b.cast(), fit(b.len(), l8), l16_16).unwrap();
            assert_eq!(b.len(), 16);
            s.deallocate(b.cast(), fit(b.len(), l16_16));
            // ZST -> non-zero grow.
            let z = s.allocate(zst).unwrap();
            let b = s.grow(z.cast(), zst, l32).unwrap();
            assert_eq!(b.len(), 32);
            s.deallocate(b.cast(), fit(b.len(), l32));
        }
        assert!(s.inner().issued.borrow().is_empty());
    }

    /// Regression: `StdCompat::shrink` previously returned `Err(AllocError)`
    /// for the in-spec ZST → ZST shrink case. The allocator-api2 contract
    /// requires only `new.size() <= old.size()`, so `0 <= 0` must succeed.
    #[test]
    fn stdcompat_shrink_zst_to_zst_succeeds() {
        struct NeverAlloc;
        // SAFETY: a never-called Deallocator stub — used only to satisfy the
        // bound on `StdCompat`; the ZST → ZST shrink path never reaches it.
        unsafe impl crate::Deallocator for NeverAlloc {
            unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: NonZeroLayout) {
                unreachable!("ZST → ZST shrink must not touch the inner allocator");
            }
        }
        // SAFETY: issues nothing; nothing is stored inline.
        unsafe impl crate::MoveStable for NeverAlloc {}
        // SAFETY: as above — never called for this test.
        unsafe impl crate::Allocator for NeverAlloc {
            fn allocate(&self, _layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
                unreachable!("ZST → ZST shrink must not touch the inner allocator");
            }
        }

        let s = StdCompat::new(NeverAlloc);
        let zst = Layout::from_size_align(0, 8).unwrap();
        // SAFETY: ptr is dangling for a ZST input, never dereferenced.
        let result = unsafe {
            <StdCompat<NeverAlloc> as allocator_api2::alloc::Allocator>::shrink(
                &s,
                dangling_for_align(8),
                zst,
                zst,
            )
        };
        assert!(result.is_ok(), "ZST → ZST shrink should succeed");
        let slice = result.unwrap();
        assert_eq!(slice.len(), 0);
    }

    /// `StdCompat::grow_zeroed` must resize through the inner `grow` (so an
    /// in-place inner keeps the pointer), keep the old bytes, and zero
    /// exactly the new tail, including on the ZST and alignment-change paths.
    #[test]
    fn stdcompat_grow_zeroed_goes_through_inner_grow() {
        use allocator_api2::alloc::Allocator as A2;
        use core::cell::Cell;

        const CAP: usize = 64;
        const JUNK: u8 = 0xAA;
        fn cap_layout() -> Layout {
            Layout::from_size_align(CAP, 64).unwrap()
        }
        /// 64-byte, 64-aligned junk-filled blocks; `grow` is in place.
        #[derive(Default)]
        struct InPlace {
            grows: Cell<usize>,
        }
        unsafe impl crate::Deallocator for InPlace {
            unsafe fn deallocate(&self, ptr: NonNull<u8>, _layout: NonZeroLayout) {
                // SAFETY: allocated below with `cap_layout()`.
                unsafe { alloc::alloc::dealloc(ptr.as_ptr(), cap_layout()) };
            }
        }
        // SAFETY: test allocator over the global heap; nothing is stored inline.
        unsafe impl crate::MoveStable for InPlace {}
        unsafe impl crate::Allocator for InPlace {
            fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
                assert!(layout.size().get() <= CAP && layout.align().get() <= 64);
                // SAFETY: non-zero size.
                let p =
                    NonNull::new(unsafe { alloc::alloc::alloc(cap_layout()) }).ok_or(AllocError)?;
                // SAFETY: `p` is valid for CAP bytes.
                unsafe { p.as_ptr().write_bytes(JUNK, CAP) };
                Ok(NonNull::slice_from_raw_parts(p, CAP))
            }
            unsafe fn grow(
                &self,
                ptr: NonNull<u8>,
                _old: NonZeroLayout,
                new: NonZeroLayout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                assert!(new.size().get() <= CAP);
                self.grows.set(self.grows.get() + 1);
                Ok(NonNull::slice_from_raw_parts(ptr, CAP))
            }
        }

        let s = StdCompat::new(InPlace::default());
        let l4 = Layout::from_size_align(4, 8).unwrap();
        let l16 = Layout::from_size_align(16, 8).unwrap();
        let l32_32 = Layout::from_size_align(32, 32).unwrap();
        let bytes = |b: NonNull<[u8]>| unsafe {
            core::slice::from_raw_parts(b.cast::<u8>().as_ptr(), b.len())
        };
        unsafe {
            let b = s.allocate(l4).unwrap();
            b.cast::<u8>()
                .as_ptr()
                .copy_from([1u8, 2, 3, 4].as_ptr(), 4);
            // Same alignment: in place through the inner `grow`.
            let g = s.grow_zeroed(b.cast(), l4, l16).unwrap();
            assert_eq!(g.cast::<u8>(), b.cast::<u8>(), "must grow in place");
            assert_eq!(s.inner().grows.get(), 1);
            assert_eq!(bytes(g), &[1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            // Alignment change: relocated, still zero-extended.
            let r = s.grow_zeroed(g.cast(), l16, l32_32).unwrap();
            assert_eq!(r.len(), 32);
            assert_eq!(&bytes(r)[..4], &[1, 2, 3, 4]);
            assert!(bytes(r)[4..].iter().all(|&x| x == 0));
            s.deallocate(r.cast(), l32_32);
            // From a ZST: all zero.
            let zst = Layout::from_size_align(0, 8).unwrap();
            let z = s.allocate(zst).unwrap();
            let n = s.grow_zeroed(z.cast(), zst, l16).unwrap();
            assert_eq!(n.len(), 16);
            assert!(bytes(n).iter().all(|&x| x == 0));
            s.deallocate(n.cast(), l16);
            // ZST -> ZST: no inner call.
            let zz = s.grow_zeroed(z.cast(), zst, zst).unwrap();
            assert_eq!(zz.len(), 0);
        }
    }

    /// `StdCompat::allocate_zeroed` must reach the inner allocator's own
    /// `allocate_zeroed` (not allocate + memset), and report the exact size.
    #[test]
    fn stdcompat_forwards_allocate_zeroed() {
        use allocator_api2::alloc::Allocator as A2;
        use core::cell::Cell;

        #[derive(Default)]
        struct CountZeroed {
            zeroed: Cell<usize>,
        }
        unsafe impl crate::Deallocator for CountZeroed {
            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
                // SAFETY: issued by `allocate*` below with this layout.
                unsafe { alloc::alloc::dealloc(ptr.as_ptr(), layout.to_layout()) }
            }
        }
        // SAFETY: test allocator over the global heap; nothing is stored inline.
        unsafe impl crate::MoveStable for CountZeroed {}
        unsafe impl crate::Allocator for CountZeroed {
            fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
                // SAFETY: non-zero size.
                let p = NonNull::new(unsafe { alloc::alloc::alloc(layout.to_layout()) })
                    .ok_or(AllocError)?;
                Ok(NonNull::slice_from_raw_parts(p, layout.size().get()))
            }
            fn allocate_zeroed(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
                self.zeroed.set(self.zeroed.get() + 1);
                // SAFETY: non-zero size.
                let p = NonNull::new(unsafe { alloc::alloc::alloc_zeroed(layout.to_layout()) })
                    .ok_or(AllocError)?;
                Ok(NonNull::slice_from_raw_parts(p, layout.size().get()))
            }
        }

        let a = StdCompat::new(CountZeroed::default());
        let l = Layout::from_size_align(32, 8).unwrap();
        let b = a.allocate_zeroed(l).unwrap();
        assert_eq!(b.len(), 32);
        assert_eq!(a.inner().zeroed.get(), 1);
        let s = unsafe { core::slice::from_raw_parts(b.cast::<u8>().as_ptr(), 32) };
        assert!(s.iter().all(|&x| x == 0));
        unsafe { a.deallocate(b.cast(), l) };
        // ZST: no inner call.
        let z = a
            .allocate_zeroed(Layout::from_size_align(0, 16).unwrap())
            .unwrap();
        assert_eq!(z.len(), 0);
        assert_eq!(a.inner().zeroed.get(), 1);
    }
}
