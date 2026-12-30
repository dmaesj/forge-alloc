//! `MoveStable` — allocators and regions whose memory does not live inside
//! the value itself.

/// Marker for allocators (and [`FixedRange`](super::FixedRange) regions)
/// whose handed-out memory is **not stored inside the value**, so moving the
/// value invalidates nothing.
///
/// Required by [`StdCompat`](super::StdCompat)'s
/// [`allocator_api2::alloc::Allocator`] impl. That trait lets safe code move
/// an allocator while blocks it issued are live: a `Vec<T, A>` owns its
/// allocator by value and is moved freely. An allocator whose memory is an
/// inline array (`InlineBacked<N>`, and any arena or slab over it) would
/// leave every such block dangling after the move.
///
/// # Safety
///
/// Implementors guarantee:
///
/// 1. **Moves are harmless.** Moving a value of this type (including by
///    `mem::swap` / `mem::replace`) does not invalidate any block it has
///    issued, does not change which blocks it may deallocate, and, for a
///    [`FixedRange`](super::FixedRange) type, does not change
///    [`base`](super::FixedRange::base).
/// 2. **Clones are the same allocator.** If the type is `Clone`, any clone
///    may `deallocate` / `grow` / `shrink` a block issued by any other clone,
///    for as long as any of them lives. (A type that is not `Clone` meets
///    this trivially.)
///
/// # Implementing it for a wrapper
///
/// A wrapper that stores its inner allocator by value and hands out only
/// the inner allocator's memory is move-stable exactly when the inner one
/// is: `unsafe impl<I: MoveStable> MoveStable for Wrapper<I> {}`. It must
/// also not be `Clone` unless clause 2 holds.
pub unsafe trait MoveStable {}

// SAFETY: moving a reference does not move the allocator it points to, and
// every copy of `&A` is the same allocator.
unsafe impl<A: ?Sized> MoveStable for &A {}

// SAFETY: `Api2Compat<A>` stores an `allocator_api2` allocator, whose own
// contract already requires both clauses (moving or cloning it must not
// invalidate issued blocks; clones behave as the same allocator).
unsafe impl<A: allocator_api2::alloc::Allocator> MoveStable for super::Api2Compat<A> {}
