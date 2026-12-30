//! `StackAlloc<B>` — stack allocator. Memory is reclaimed from the top:
//! freeing the most recent block rolls the cursor back in O(1).
//!
//! Frees need not be in LIFO order. A block freed while others sit above it
//! is marked dead (O(log depth)) and reclaimed as soon as everything above
//! it has been freed. Its bytes stay in use until then: a pattern that never
//! empties the region above a freed block (a FIFO queue, a sliding window)
//! never gets those bytes back and eventually exhausts the backing.
//! The top block grows and shrinks in place, which suits a growing `Vec`.
//! A double free, or a pointer that is not a live block, is *detected*, not
//! undefined behavior: debug builds panic, and release builds ignore it.
//! Detection is best effort: once a freed block's bytes have been reclaimed
//! and handed out again, a second free of the old pointer frees the new block.
//!
//! Cheaper than [`BumpArena`](crate::layout::BumpArena) for patterns that
//! reclaim memory mostly in LIFO order — typical of nested scope allocations
//! where teardown is the inverse of construction.
//!
//! See `docs/ARCHITECTURE.md` for the stack-allocator design.

use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::ptr::NonNull;

use forge_alloc_core::{AllocError, Allocator, Deallocator, FixedRange, NonZeroLayout};

/// Stack allocator over a [`FixedRange`] backing.
///
/// Keeps a frame stack: each `allocate` pushes a frame, and freeing the top
/// block pops it and rolls the cursor back. Blocks may be freed in any order:
/// a block freed while others sit above it is marked dead, and its bytes come
/// back as soon as everything above it is freed. `grow` and `shrink` of the
/// top block happen in place (a growing `Vec` that is the most recent
/// allocation never copies); for any other block, `grow` relocates and
/// `shrink` keeps the block where it is.
pub struct StackAlloc<B: FixedRange> {
    backing: B,
    // No cached `base` pointer: structure-relative backings (e.g.
    // `InlineBacked`) report a different `base()` after a move, so we
    // re-query through `self.backing.base()` at every access instead.
    // The happy-path cost is one extra indirect load.
    capacity: usize,
    /// Current top of stack — bytes used.
    cursor: UnsafeCell<usize>,
    /// Frame stack, one entry per block not yet reclaimed, in strictly
    /// increasing `off` order. Popping a frame restores the cursor to its
    /// `prev`. The top frame is never dead.
    ///
    /// `Vec` uses the global allocator via `alloc::vec::Vec`; this means
    /// `StackAlloc` allocates from the global heap for its own bookkeeping
    /// (not from the supplied backing). For pure-no-heap use cases, this is
    /// the right trade-off — the actual user allocations still flow through
    /// the backing.
    frames: UnsafeCell<Vec<Frame>>,
}

/// One block on the stack.
#[derive(Copy, Clone, Debug)]
struct Frame {
    /// Aligned offset of the block from the backing's base.
    off: usize,
    /// Cursor before this block was allocated; restored when the frame is
    /// popped, so the block's alignment padding is reclaimed too.
    prev: usize,
    /// Freed out of order; popped once it reaches the top.
    dead: bool,
}

impl<B: FixedRange> StackAlloc<B> {
    /// Construct a stack allocator over `backing`'s entire range.
    ///
    /// The frame stack starts at capacity 0 and grows on demand via the
    /// global allocator. For workloads with a known maximum nesting
    /// depth, prefer [`Self::with_max_depth`] to pre-reserve the frame
    /// stack and avoid heap reallocations on the alloc hot path.
    pub fn new(backing: B) -> Result<Self, AllocError> {
        Self::with_max_depth(backing, 0)
    }

    /// Construct with a hint for the maximum frame depth. The frame
    /// stack is pre-allocated with `max_depth` capacity, so the alloc
    /// hot path does not trigger a `Vec` grow / reallocation while at most
    /// `max_depth` frames are held. A block freed out of order keeps its
    /// frame until it is reclaimed, so it still counts toward the depth.
    ///
    /// If `max_depth` is exceeded at runtime the `Vec` will grow
    /// normally — the constructor's value is a hint, not a hard cap.
    /// Pass `0` for the same behavior as [`Self::new`].
    pub fn with_max_depth(backing: B, max_depth: usize) -> Result<Self, AllocError> {
        let capacity = backing.size();
        if capacity == 0 {
            return Err(AllocError);
        }
        // Use `Vec::new()` + `try_reserve_exact` so an absurd `max_depth`
        // (e.g. `usize::MAX`) translates allocation failure to `AllocError`
        // instead of panicking inside `Vec::with_capacity`.
        let mut frames: Vec<Frame> = Vec::new();
        if max_depth > 0 {
            frames
                .try_reserve_exact(max_depth)
                .map_err(|_| AllocError)?;
        }
        Ok(Self {
            backing,
            capacity,
            cursor: UnsafeCell::new(0),
            frames: UnsafeCell::new(frames),
        })
    }

    /// Bytes currently in use.
    #[inline]
    pub fn allocated(&self) -> usize {
        // SAFETY: !Sync.
        unsafe { *self.cursor.get() }
    }

    /// Bytes remaining.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.capacity - self.allocated()
    }

    /// Borrow the backing.
    #[inline]
    pub fn backing(&self) -> &B {
        &self.backing
    }
}

unsafe impl<B: FixedRange> Deallocator for StackAlloc<B> {
    /// Freeing the top block pops it, plus any already-freed blocks directly
    /// beneath it, in O(1) amortised. Freeing any other live block marks it
    /// dead (O(log depth)); its bytes come back once everything above it has
    /// been freed. A double free or a pointer that is not a live block is
    /// detected: debug builds panic, release builds ignore it.
    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, _layout: NonZeroLayout) {
        // SAFETY: !Sync — single-threaded access to frames + cursor.
        unsafe {
            let frames = &mut *self.frames.get();
            let base_addr = self.backing.base().as_ptr() as usize;
            // Wrapping: a foreign pointer below `base` must not underflow-
            // panic; it simply matches no frame.
            let p_off = (ptr.as_ptr() as usize).wrapping_sub(base_addr);
            let Some(&Frame {
                off: top_off,
                prev: top_prev,
                ..
            }) = frames.last()
            else {
                debug_assert!(
                    false,
                    "StackAlloc::deallocate: stack is empty (double free?)",
                );
                return;
            };
            if top_off == p_off {
                // The top frame is never dead: dead frames are popped as soon
                // as they surface (below).
                frames.pop();
                let mut cursor = top_prev;
                // Reclaim every already-freed frame now on top.
                while let Some(f) = frames.last() {
                    if !f.dead {
                        break;
                    }
                    cursor = f.prev;
                    frames.pop();
                }
                *self.cursor.get() = cursor;
                return;
            }
            // Not the top: frame offsets strictly increase, so binary search.
            match frames.binary_search_by_key(&p_off, |f| f.off) {
                Ok(i) if !frames[i].dead => frames[i].dead = true,
                Ok(_) => debug_assert!(
                    false,
                    "StackAlloc::deallocate: double free (offset {p_off})",
                ),
                Err(_) => debug_assert!(
                    false,
                    "StackAlloc::deallocate: pointer is not a live block (offset {p_off})",
                ),
            }
        }
    }
}

unsafe impl<B: FixedRange> Allocator for StackAlloc<B> {
    #[inline]
    fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
        let align = layout.align().get();
        let size = layout.size().get();
        // Re-query the backing base each call; structure-relative backings
        // change address on move.
        let base = self.backing.base();
        let base_addr = base.as_ptr() as usize;

        // SAFETY: !Sync.
        unsafe {
            let cursor_ptr = self.cursor.get();
            let cur = *cursor_ptr;
            let raw = base_addr.checked_add(cur).ok_or(AllocError)?;
            let aligned = raw.checked_add(align - 1).ok_or(AllocError)? & !(align - 1);
            let aligned_off = aligned - base_addr;
            let end_off = aligned_off.checked_add(size).ok_or(AllocError)?;
            if end_off > self.capacity {
                return Err(AllocError);
            }
            // Commit the block on the backing before recording the frame or
            // advancing the cursor, so a declined commit (a `lazy_commit`
            // MmapBacked on Windows) leaves the stack unchanged and surfaces
            // as AllocError instead of a fault on first write. No-op for
            // already-writable backings. StackAlloc is `!Sync` single-writer,
            // so the plain-cell watermark in MmapBacked is sound here, same
            // as BumpArena.
            self.backing.commit(aligned_off, size)?;
            // Room for the frame first, so a full frame stack is an
            // AllocError rather than an abort inside `Vec::push`.
            (&mut *self.frames.get())
                .try_reserve(1)
                .map_err(|_| AllocError)?;
            // Record the frame BEFORE advancing the cursor. `cur` is the
            // value to restore on this frame's deallocate (which gives back
            // the alignment-pad bytes between `cur` and `aligned_off`).
            (&mut *self.frames.get()).push(Frame {
                off: aligned_off,
                prev: cur,
                dead: false,
            });
            *cursor_ptr = end_off;
            let p = base.as_ptr().add(aligned_off);
            Ok(NonNull::slice_from_raw_parts(
                NonNull::new_unchecked(p),
                size,
            ))
        }
    }

    /// The top block grows in place (the cursor moves; nothing is copied).
    /// Any other block relocates: a new block is allocated on top, the
    /// contents copied, and the old block freed (marked dead until it
    /// surfaces).
    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new.size() >= old.size());
        debug_assert_eq!(old.align(), new.align());
        let p_off = (ptr.as_ptr() as usize).wrapping_sub(self.backing.base().as_ptr() as usize);
        // SAFETY: !Sync; the borrow of `frames` ends before `allocate` /
        // `deallocate` below take their own.
        let is_top = unsafe { (*self.frames.get()).last().map(|f| f.off) } == Some(p_off);
        if is_top {
            // Nothing lies above the top block, so it can grow up to the end
            // of the backing. A relocation could not fit either (it would
            // start at or above the current cursor), so failure is final.
            let end = p_off.checked_add(new.size().get()).ok_or(AllocError)?;
            if end > self.capacity {
                return Err(AllocError);
            }
            self.backing.commit(p_off, new.size().get())?;
            // SAFETY: !Sync.
            unsafe { *self.cursor.get() = end };
            return Ok(NonNull::slice_from_raw_parts(ptr, new.size().get()));
        }
        let dst = self.allocate(new)?;
        // SAFETY: `ptr` is live for `old.size()` bytes (caller contract);
        // `dst` is a fresh block of `new.size() >= old.size()` bytes above
        // the cursor, disjoint from `ptr`. Then `ptr` is freed with its
        // issuing layout.
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                dst.cast::<u8>().as_ptr(),
                old.size().get(),
            );
            self.deallocate(ptr, old);
        }
        Ok(dst)
    }

    /// Never moves the block. The top block also gives its tail back (the
    /// cursor moves down); any other block keeps its bytes until it is
    /// popped.
    #[inline]
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new.size() <= old.size());
        debug_assert_eq!(old.align(), new.align());
        let p_off = (ptr.as_ptr() as usize).wrapping_sub(self.backing.base().as_ptr() as usize);
        // SAFETY: !Sync.
        unsafe {
            if (*self.frames.get()).last().map(|f| f.off) == Some(p_off) {
                // `p_off + new.size() <= p_off + old.size() <= capacity`.
                *self.cursor.get() = p_off + new.size().get();
            }
        }
        Ok(NonNull::slice_from_raw_parts(ptr, new.size().get()))
    }

    #[inline]
    fn capacity_bytes(&self) -> Option<usize> {
        Some(self.capacity)
    }
}

impl<B: FixedRange> FixedRange for StackAlloc<B> {
    #[inline]
    fn base(&self) -> NonNull<u8> {
        self.backing.base()
    }

    #[inline]
    fn size(&self) -> usize {
        self.capacity
    }
}

// SAFETY: as `BumpArena`: blocks come from `backing`. Not `Clone`.
unsafe impl<B: FixedRange + forge_alloc_core::MoveStable> forge_alloc_core::MoveStable
    for StackAlloc<B>
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backing::InlineBacked;

    #[test]
    fn lifo_alloc_then_free_restores_cursor() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let layout = NonZeroLayout::from_size_align(64, 8).unwrap();
        let a = s.allocate(layout).unwrap();
        assert_eq!(s.allocated(), 64);
        unsafe { s.deallocate(a.cast(), layout) };
        assert_eq!(s.allocated(), 0);
    }

    #[test]
    fn nested_alloc_then_lifo_free_works() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let l1 = NonZeroLayout::from_size_align(32, 8).unwrap();
        let l2 = NonZeroLayout::from_size_align(16, 8).unwrap();
        let a = s.allocate(l1).unwrap();
        let _b = s.allocate(l2).unwrap();
        assert_eq!(s.allocated(), 48);
        // Free in reverse (LIFO).
        unsafe { s.deallocate(_b.cast(), l2) };
        // After freeing the top, cursor rolls back to start of b's slot = 32.
        assert_eq!(s.allocated(), 32);
        unsafe { s.deallocate(a.cast(), l1) };
        assert_eq!(s.allocated(), 0);
    }

    /// An out-of-order free is deferred, not lost: `a`'s bytes stay in use
    /// while `b` is above it, and both come back when `b` is freed.
    #[test]
    fn out_of_order_free_is_reclaimed_when_it_surfaces() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let layout = NonZeroLayout::from_size_align(8, 8).unwrap();
        let a = s.allocate(layout).unwrap();
        let b = s.allocate(layout).unwrap();
        unsafe { s.deallocate(a.cast(), layout) };
        assert_eq!(s.allocated(), 16, "a is below b: not reclaimable yet");
        unsafe { s.deallocate(b.cast(), layout) };
        assert_eq!(s.allocated(), 0, "freeing b also pops the dead a");
    }

    /// Several dead frames in a row are all popped by one top free, and a
    /// live frame below them stops the sweep.
    #[test]
    fn top_free_sweeps_consecutive_dead_frames_only() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let l = NonZeroLayout::from_size_align(8, 8).unwrap();
        let a = s.allocate(l).unwrap();
        let b = s.allocate(l).unwrap();
        let c = s.allocate(l).unwrap();
        let d = s.allocate(l).unwrap();
        unsafe {
            s.deallocate(b.cast(), l);
            s.deallocate(c.cast(), l);
            s.deallocate(d.cast(), l);
        }
        assert_eq!(
            s.allocated(),
            8,
            "b, c, d reclaimed; live a stops the sweep"
        );
        unsafe { s.deallocate(a.cast(), l) };
        assert_eq!(s.allocated(), 0);
    }

    #[test]
    #[should_panic(expected = "double free")]
    #[cfg(debug_assertions)]
    fn double_free_of_dead_frame_panics_in_debug() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let l = NonZeroLayout::from_size_align(8, 8).unwrap();
        let a = s.allocate(l).unwrap();
        let _b = s.allocate(l).unwrap();
        unsafe {
            s.deallocate(a.cast(), l);
            s.deallocate(a.cast(), l);
        }
    }

    #[test]
    #[should_panic(expected = "not a live block")]
    #[cfg(debug_assertions)]
    fn foreign_pointer_panics_in_debug() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let l = NonZeroLayout::from_size_align(8, 8).unwrap();
        let _a = s.allocate(l).unwrap();
        let mut other = 0u64;
        unsafe { s.deallocate(NonNull::from(&mut other).cast(), l) };
    }

    /// Release builds ignore a double free and a foreign pointer: the stack
    /// stays consistent and later frees still reclaim everything.
    #[test]
    #[cfg(not(debug_assertions))]
    fn bad_frees_are_ignored_in_release() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let l = NonZeroLayout::from_size_align(8, 8).unwrap();
        let a = s.allocate(l).unwrap();
        let b = s.allocate(l).unwrap();
        let mut other = 0u64;
        unsafe {
            s.deallocate(a.cast(), l);
            s.deallocate(a.cast(), l); // double free of a dead frame
            s.deallocate(NonNull::from(&mut other).cast(), l); // foreign
            assert_eq!(s.allocated(), 16);
            s.deallocate(b.cast(), l);
        }
        assert_eq!(s.allocated(), 0);
    }

    /// The top block grows and shrinks in place; the cursor follows.
    #[test]
    fn top_block_grows_and_shrinks_in_place() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let l8 = NonZeroLayout::from_size_align(8, 8).unwrap();
        let l64 = NonZeroLayout::from_size_align(64, 8).unwrap();
        let l16 = NonZeroLayout::from_size_align(16, 8).unwrap();
        let a = s.allocate(l8).unwrap().cast::<u8>();
        unsafe { a.as_ptr().write_bytes(0xAB, 8) };
        let g = unsafe { s.grow(a, l8, l64) }.unwrap();
        assert_eq!(g.cast::<u8>(), a, "top grows in place");
        assert_eq!(g.len(), 64);
        assert_eq!(s.allocated(), 64);
        assert!(unsafe { core::slice::from_raw_parts(a.as_ptr(), 8) }
            .iter()
            .all(|&x| x == 0xAB));
        let sh = unsafe { s.shrink(a, l64, l16) }.unwrap();
        assert_eq!(sh.cast::<u8>(), a);
        assert_eq!(s.allocated(), 16, "top shrink returns the tail");
        unsafe { s.deallocate(a, l16) };
        assert_eq!(s.allocated(), 0);
    }

    /// Growing the top block past the backing fails and leaves it intact.
    #[test]
    fn top_block_grow_past_capacity_fails_cleanly() {
        let s = StackAlloc::new(InlineBacked::<64>::new()).unwrap();
        let l8 = NonZeroLayout::from_size_align(8, 8).unwrap();
        let big = NonZeroLayout::from_size_align(128, 8).unwrap();
        let a = s.allocate(l8).unwrap().cast::<u8>();
        assert!(unsafe { s.grow(a, l8, big) }.is_err());
        assert_eq!(s.allocated(), 8);
        unsafe { s.deallocate(a, l8) };
        assert_eq!(s.allocated(), 0);
    }

    /// A non-top block relocates on grow (contents kept, old freed as dead)
    /// and stays put on shrink.
    #[test]
    fn non_top_block_relocates_on_grow_and_stays_on_shrink() {
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let l8 = NonZeroLayout::from_size_align(8, 8).unwrap();
        let l32 = NonZeroLayout::from_size_align(32, 8).unwrap();
        let a = s.allocate(l8).unwrap().cast::<u8>();
        let b = s.allocate(l8).unwrap().cast::<u8>();
        unsafe { a.as_ptr().write_bytes(0x5A, 8) };
        let g = unsafe { s.grow(a, l8, l32) }.unwrap().cast::<u8>();
        assert_ne!(g, a, "non-top grow relocates");
        assert!(unsafe { core::slice::from_raw_parts(g.as_ptr(), 8) }
            .iter()
            .all(|&x| x == 0x5A));
        // b is now below g and not top: shrink keeps it in place.
        let sb = unsafe { s.shrink(b, l8, NonZeroLayout::from_size_align(4, 8).unwrap()) }.unwrap();
        assert_eq!(sb.cast::<u8>(), b);
        unsafe {
            s.deallocate(g, l32);
            assert_eq!(s.allocated(), 16, "b live; dead a below it");
            s.deallocate(b, NonZeroLayout::from_size_align(4, 8).unwrap());
        }
        assert_eq!(s.allocated(), 0, "b's free also sweeps the dead a");
    }

    /// Backing whose `commit` declines anything past `limit` bytes, standing
    /// in for a `lazy_commit` mapping that hit the OS commit limit.
    struct CommitLimited {
        inner: InlineBacked<256>,
        limit: usize,
    }

    impl FixedRange for CommitLimited {
        fn base(&self) -> NonNull<u8> {
            self.inner.base()
        }
        fn size(&self) -> usize {
            self.inner.size()
        }
        fn commit(&self, offset: usize, len: usize) -> Result<(), AllocError> {
            if offset + len > self.limit {
                Err(AllocError)
            } else {
                Ok(())
            }
        }
    }

    /// A declined commit fails `allocate` and both `grow` paths (in place
    /// and relocating) with the stack and the block left exactly as they
    /// were: contents intact, nothing marked dead, everything reclaimable.
    #[test]
    fn declined_commit_leaves_stack_and_block_untouched() {
        let s = StackAlloc::new(CommitLimited {
            inner: InlineBacked::<256>::new(),
            limit: 64,
        })
        .unwrap();
        let l16 = NonZeroLayout::from_size_align(16, 8).unwrap();
        let l128 = NonZeroLayout::from_size_align(128, 8).unwrap();
        let a = s.allocate(l16).unwrap().cast::<u8>();
        unsafe { a.as_ptr().write_bytes(0x3C, 16) };

        // Top grow: fits the capacity, but the commit is declined.
        assert!(unsafe { s.grow(a, l16, l128) }.is_err());
        assert_eq!(s.allocated(), 16);
        assert!(s.allocate(l128).is_err());
        assert_eq!(s.allocated(), 16);

        // Non-top grow: the relocation's commit is declined; `a` must not be
        // freed (marked dead) by the failed attempt.
        let b = s.allocate(l16).unwrap().cast::<u8>();
        assert!(unsafe { s.grow(a, l16, l128) }.is_err());
        assert!(unsafe { core::slice::from_raw_parts(a.as_ptr(), 16) }
            .iter()
            .all(|&x| x == 0x3C));
        unsafe {
            s.deallocate(b, l16);
            assert_eq!(s.allocated(), 16, "a is still live");
            s.deallocate(a, l16);
        }
        assert_eq!(s.allocated(), 0);
    }

    #[test]
    fn exhaustion_returns_error() {
        let s = StackAlloc::new(InlineBacked::<64>::new()).unwrap();
        let big = NonZeroLayout::from_size_align(64, 1).unwrap();
        let _ = s.allocate(big).unwrap();
        let one = NonZeroLayout::from_size_align(1, 1).unwrap();
        assert!(s.allocate(one).is_err());
    }

    #[test]
    fn three_level_nested_lifo() {
        // The original ship's "nested LIFO" test passed only by coincidence
        // (the first allocation lived at offset 0, colliding with the empty
        // sentinel). This test pushes the first frame off zero and exercises
        // three nesting levels — only possible with a real frame stack.
        let s = StackAlloc::new(InlineBacked::<256>::new()).unwrap();
        let layout = NonZeroLayout::from_size_align(16, 8).unwrap();
        let a = s.allocate(layout).unwrap();
        let b = s.allocate(layout).unwrap();
        let c = s.allocate(layout).unwrap();
        // Free in reverse — every pop must succeed.
        unsafe {
            s.deallocate(c.cast(), layout);
            assert_eq!(s.allocated(), 32);
            s.deallocate(b.cast(), layout);
            assert_eq!(s.allocated(), 16);
            s.deallocate(a.cast(), layout);
            assert_eq!(s.allocated(), 0);
        }
    }

    #[test]
    fn fixed_range_contains_allocations() {
        let s = StackAlloc::new(InlineBacked::<128>::new()).unwrap();
        let layout = NonZeroLayout::from_size_align(16, 8).unwrap();
        let block = s.allocate(layout).unwrap();
        assert!(s.contains(block.cast::<u8>()));
    }
}
