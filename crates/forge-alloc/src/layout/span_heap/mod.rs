//! `SpanHeap<P>` — a growable, decommitting, size-classed heap over a
//! [`PageSource`]. User-facing docs are on [`SpanHeap`]; the design is
//! `docs/design/SPAN_HEAP.md`.
//!
//! Modules: `class` (size-class tables), `segment` (header layout and
//! pointer math), `heap` (hot path and span policy).
//!
//! # Safety invariants
//!
//! - Each segment header stores a back-pointer to the heap state inside
//!   the `Rc`, which never moves while any handle lives; segments are
//!   released when the last handle drops, so a pointer may only be freed
//!   while its heap is alive.
//! - Every object lies inside committed spans of its run; free-list links
//!   (`u16` object indices) live in the first two bytes of freed objects,
//!   and every class is at least 16 bytes.
//! - The heap never touches an object's bytes between `allocate` and
//!   `deallocate`.
//! - Header and object accesses on the free path use the provenance
//!   exposed when the segment was reserved, so a caller's pointer with
//!   narrower provenance (retagged through a `Box`, say) still reaches the
//!   header.

mod class;
mod heap;
mod segment;
#[cfg(test)]
mod tests;

use alloc::rc::Rc;
use core::fmt;
use core::ptr::NonNull;

use forge_alloc_core::{AllocError, Allocator, Deallocator, MoveStable, NonZeroLayout, PageSource};

use class::{class_index, CLASS_SIZE};
use heap::HeapInner;

/// Tuning for a [`SpanHeap`]. The defaults are the design's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanHeapConfig {
    /// Free but still committed spans the heap may hold: retired spans in
    /// the retire FIFO plus the spans of each class's cached empty run.
    /// Once more than this many are held, the heap decommits down to half
    /// of it in one pass (cached runs first, then the oldest retired
    /// spans, merged by address). Default 64 (4 MiB), so a free burst of
    /// up to 4 MiB makes no syscall.
    pub keep_committed_spans: usize,
    /// Fully decommitted segments kept reserved before further ones are
    /// released. Default 1.
    pub keep_empty_segments: usize,
    /// When a run needs new spans committed, commit up to this many spans
    /// in total (the run plus free spans after it) in one call, so filling
    /// a heap costs about one commit per MiB instead of one per span. Only
    /// matters for a source with explicit commit (Windows); spans committed
    /// ahead are not subject to `keep_committed_spans` until their segment
    /// empties. Default 16 (1 MiB).
    pub commit_ahead_spans: usize,
    /// Advise each segment with
    /// [`PageHint::NoHugePages`](forge_alloc_core::PageHint::NoHugePages)
    /// (`madvise(MADV_NOHUGEPAGE)` on Linux), so transparent huge pages
    /// never back a segment. Default `true`; see the design's §8a for the
    /// measurement behind it.
    pub no_huge_pages: bool,
}

impl Default for SpanHeapConfig {
    fn default() -> Self {
        Self {
            keep_committed_spans: 64,
            keep_empty_segments: 1,
            commit_ahead_spans: 16,
            no_huge_pages: true,
        }
    }
}

/// A snapshot of a [`SpanHeap`]'s counters. All counts are exact and depend
/// only on the operation sequence (and, for `committed`, on the page size,
/// which rounds the header).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpanHeapStats {
    /// Σ class size of live objects (what [`SpanHeap::class_size`] reports
    /// per object).
    pub in_use: usize,
    /// Σ requested `layout.size()` of live objects.
    pub requested: usize,
    /// Bytes committed: committed data spans · 64 KiB + header pages. With
    /// an implicit-commit source (Unix) this counts the spans the heap
    /// treats as committed: spans it has used and not yet decommitted.
    pub committed: usize,
    /// Bytes reserved: segments · 4 MiB.
    pub reserved: usize,
    /// Live segments.
    pub segments: usize,
    /// Successful `commit` calls (none with an implicit-commit source).
    /// A failed allocation counts none: when a fresh segment's run commit
    /// is refused, its already-committed header is not counted either.
    pub commit_calls: usize,
    /// Successful `decommit` calls.
    pub decommit_calls: usize,
    /// Successful `release` calls, except the cleanup release of a fresh
    /// segment after a refused commit (a failed allocation leaves the
    /// counters unchanged).
    pub release_calls: usize,
    /// `decommit` / `release` calls the source refused. The range stays
    /// counted as committed (or the segment as reserved), except a refused
    /// cleanup release of a fresh segment, which was never counted: that
    /// reservation leaks uncounted.
    pub os_failures: usize,
}

/// A growable, decommitting, size-classed heap over a [`PageSource`].
/// Design: `docs/design/SPAN_HEAP.md`.
///
/// Serves any request up to 1 MiB from 60 size classes (every power of two
/// from 16 B to 1 MiB is an exact class). Memory comes from 4 MiB-aligned
/// 4 MiB *segments* reserved from `P`, split into 64 KiB *spans*; a *run*
/// of 1..=16 spans holds objects of one class. Allocation pops a free list
/// or bumps a cursor in the run at the head of the class's non-full list;
/// free pushes onto the run's free list. Neither searches, locks or uses
/// atomics, and a free finds the run and the heap from the pointer alone
/// ([`deallocate_unowned`](Self::deallocate_unowned)).
///
/// A run that empties stays whole as its class's *cached* run if the class
/// has none (the next run of that class reuses it with no search or
/// syscall); otherwise it is *retired*: its spans stay committed in a FIFO.
/// Once more than [`keep_committed_spans`](SpanHeapConfig::keep_committed_spans)
/// spans are held this way, the heap decommits down to half that, cached
/// runs first and then the oldest retired spans, merging adjacent spans
/// into one call (Linux `MADV_DONTNEED`, Windows `MEM_DECOMMIT`), so freed
/// memory goes back to the OS. A segment that
/// ends up fully decommitted is released once more than
/// [`keep_empty_segments`](SpanHeapConfig::keep_empty_segments) such
/// segments exist. The policy counts operations, never time, so one
/// operation sequence always gives the same syscalls and
/// [counters](SpanHeapStats). Memory freed in a scattered pattern that
/// leaves every run partly used stays committed: only empty runs go back.
///
/// **Not built yet** (milestone M-C): requests above 1 MiB or with an
/// alignment above 64 KiB (the LARGE path) return [`AllocError`]; there is
/// no bulk-free guard and no `trim`.
///
/// # Backing
///
/// Any [`PageSource`]: [`OsPages`](crate::OsPages) in production
/// ([`OsSpanHeap`] is the alias), [`HeapPages`](crate::HeapPages) for MIRI,
/// tests and `no_std + alloc`. A source whose page size exceeds 64 KiB
/// cannot serve spans; every allocation from it fails.
///
/// # Handles and threads
///
/// A cheap clonable handle (`Rc`); clones are the same heap. Neither `Send`
/// nor `Sync`: one heap per thread. Implements the forge [`Allocator`], and
/// through [`StdCompat`](forge_alloc_core::StdCompat) (it is
/// [`MoveStable`]) `allocator_api2::alloc::Allocator`.
///
/// ```
/// use forge_alloc::{Allocator, Deallocator, HeapPages, NonZeroLayout, SpanHeap};
///
/// let heap = SpanHeap::new(HeapPages::new());
/// let layout = NonZeroLayout::from_size_align(100, 8).unwrap();
/// let block = heap.allocate(layout).unwrap();
/// assert_eq!(block.len(), 112); // the class size
/// assert_eq!(heap.stats().in_use, 112);
/// unsafe { heap.deallocate(block.cast(), layout) };
/// assert_eq!(heap.stats().in_use, 0);
/// ```
///
/// # Dropping
///
/// Dropping the last handle releases every segment. In debug builds with
/// the `std` feature it panics if objects are still allocated (unless the
/// thread is already panicking); otherwise any still-held pointer dangles.
pub struct SpanHeap<P: PageSource> {
    inner: Rc<HeapInner<P>>,
}

/// A [`SpanHeap`] over the OS page source.
#[cfg(all(feature = "std", any(unix, windows)))]
pub type OsSpanHeap = SpanHeap<crate::OsPages>;

#[cfg(target_has_atomic = "64")]
fn next_id() -> u64 {
    use core::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[cfg(not(target_has_atomic = "64"))]
fn next_id() -> u64 {
    use core::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed) as u64
}

/// `deallocate` with a layout no class serves (so no block was ever issued
/// with it): panics in every build, like a class mismatch (design §4.4).
#[cold]
#[inline(never)]
#[track_caller]
fn unserved_layout(layout: NonZeroLayout) -> ! {
    panic!(
        "SpanHeap: deallocate layout does not match the allocation's size class \
         ({layout:?} maps to no class)"
    );
}

impl<P: PageSource> SpanHeap<P> {
    /// A heap with the default [`SpanHeapConfig`]. Reserves nothing yet.
    pub fn new(pages: P) -> Self {
        Self::with_config(pages, SpanHeapConfig::default())
    }

    /// A heap with the given configuration. Reserves nothing yet.
    pub fn with_config(pages: P, cfg: SpanHeapConfig) -> Self {
        Self {
            inner: Rc::new(HeapInner::new(pages, cfg, next_id())),
        }
    }

    /// The heap's counters.
    pub fn stats(&self) -> SpanHeapStats {
        self.inner.stats()
    }

    /// The configuration the heap was built with.
    pub fn config(&self) -> SpanHeapConfig {
        self.inner.config()
    }

    /// The page source.
    pub fn page_source(&self) -> &P {
        self.inner.pages()
    }

    /// Process-unique id of this heap (shared by its clones), from a global
    /// counter starting at 1.
    ///
    /// Ids are identity only: their values follow the process-wide order in
    /// which heaps were created, across all threads, so they are not
    /// reproducible between runs. Use them for equality checks (as
    /// [`owner_id`](Self::owner_id) does); never feed them into hashing,
    /// ordering, or any state a replay must reproduce.
    pub fn id(&self) -> u64 {
        self.inner.id
    }

    /// Id of the heap that issued `ptr`, read from its segment header.
    ///
    /// # Safety
    ///
    /// `ptr` was returned by a live `SpanHeap` (of any page source) and not
    /// yet freed.
    pub unsafe fn owner_id(ptr: NonNull<u8>) -> u64 {
        // SAFETY: forwarded.
        unsafe { HeapInner::<P>::owner_id(ptr) }
    }

    /// The class-rounded size a block with `layout` gets: exactly what it
    /// adds to [`SpanHeapStats::in_use`], and its
    /// [`usable_size`](Allocator::usable_size). `None` if this heap cannot
    /// serve `layout` (size above 1 MiB or alignment above 64 KiB; the
    /// LARGE path that will serve them is not built yet). A pure function
    /// of the class table.
    pub fn class_size(layout: NonZeroLayout) -> Option<usize> {
        class_index(layout.size().get(), layout.align().get()).map(|c| CLASS_SIZE[c] as usize)
    }

    /// Free a block without a handle: the heap is found from the pointer
    /// (its segment header holds a back-pointer). This is the free path;
    /// [`Deallocator::deallocate`] calls it.
    ///
    /// # Wrappers
    ///
    /// This skips every wrapper between the caller and the heap. It is sound
    /// only if each such wrapper is *free-transparent*: its `deallocate` is a
    /// pure forward with no per-free bookkeeping.
    ///
    /// | wrapper | free-transparent? |
    /// |---|---|
    /// | `Faulty` | **yes**: `deallocate` forwards unconditionally (it faults only on allocate) |
    /// | `Statistics`, `Watermark` | no: their live/peak counters would drift |
    /// | `PoisonOnFree`, `Canary` | no: the poison / canary check is skipped |
    /// | `Quarantine` | no: the pointer bypasses quarantine, so reuse becomes immediate |
    /// | `CacheJitter`, `SplitMetadata`, `GuardPage` | no: they change the pointer or the layout |
    ///
    /// # Safety
    ///
    /// - `ptr` was returned by `allocate` / `allocate_zeroed` / `grow` /
    ///   `shrink` of a `SpanHeap<P>` (this same `P`) that is still alive
    ///   (some handle to it exists), and has not been freed.
    /// - `layout` is exactly the layout that allocation used.
    /// - The call is made on the thread that owns the heap (the one holding
    ///   its handles), never concurrently with another use of the heap: the
    ///   free path updates the heap's unsynchronised state.
    ///
    /// # Panics
    ///
    /// In every build, if `layout` maps to a different size class than the
    /// block's run, or to no class at all ("deallocate layout does not
    /// match the allocation's size class"), or if the block's run is
    /// already empty (a double free of its last object; caught until its
    /// spans are reused or its segment is released, after which the
    /// double free is undefined behaviour like any other). All three are
    /// checked before any counter changes.
    /// Debug builds also check the segment header's magic, the object
    /// start and the live count, so most other violations panic in tests
    /// instead of corrupting the heap. Debug builds also panic if the
    /// free is made from inside the heap's own [`PageSource`], or if the
    /// source refuses a `decommit` / `release` the free triggers (counted
    /// in [`SpanHeapStats::os_failures`]; the panic comes after the heap
    /// is consistent again, and the block is freed).
    #[inline]
    pub unsafe fn deallocate_unowned(ptr: NonNull<u8>, layout: NonZeroLayout) {
        let size = layout.size().get();
        let Some(c) = class_index(size, layout.align().get()) else {
            // No block was ever issued with this layout, so it cannot be the
            // allocation's: the same check, and panic, as a class mismatch.
            unserved_layout(layout)
        };
        // SAFETY: forwarded (caller).
        unsafe { HeapInner::<P>::free(ptr, c, size) }
    }

    /// Resize `ptr` from `old` to `new` (same alignment): in place when both
    /// map to the same class, else allocate, copy, free.
    ///
    /// # Safety: `ptr` is live from `self` with layout `old`.
    #[inline]
    unsafe fn resize(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert_eq!(old.align(), new.align());
        let (os, ns) = (old.size().get(), new.size().get());
        let align = new.align().get();
        if let Some(c) = class_index(ns, align) {
            if class_index(os, align) == Some(c) {
                self.inner.resize_in_place(os, ns);
                return Ok(NonNull::slice_from_raw_parts(ptr, CLASS_SIZE[c] as usize));
            }
        }
        let dst = self.allocate(new)?;
        // SAFETY: `ptr` holds `os` bytes, `dst` at least `ns`; disjoint
        // live blocks. Then `ptr` is freed with its own layout.
        unsafe {
            core::ptr::copy_nonoverlapping(ptr.as_ptr(), dst.cast::<u8>().as_ptr(), os.min(ns));
            Self::deallocate_unowned(ptr, old);
        }
        Ok(dst)
    }
}

impl<P: PageSource> Clone for SpanHeap<P> {
    /// Another handle to the same heap (a reference-count bump).
    fn clone(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }
}

impl<P: PageSource> fmt::Debug for SpanHeap<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpanHeap")
            .field("id", &self.id())
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl<P: PageSource> Drop for SpanHeap<P> {
    fn drop(&mut self) {
        // The last handle: the `Rc` field drops after this and releases
        // every segment (also if this panics: field drop glue still runs).
        #[cfg(all(feature = "std", debug_assertions))]
        if Rc::strong_count(&self.inner) == 1 && !std::thread::panicking() {
            let s = self.inner.stats();
            if s.in_use != 0 {
                panic!(
                    "SpanHeap dropped with live objects: in_use = {} B, requested = {} B",
                    s.in_use, s.requested
                );
            }
        }
    }
}

// SAFETY: the heap state, including the page source, lives behind the
// `Rc`, and the memory it hands out lives in reservations made by the page
// source, never inside the handle; moving a handle moves only the `Rc`
// pointer, so it invalidates nothing. Every clone shares the same
// `HeapInner` (clause 2): any clone may free or resize any block, and the
// segments are released only when the last clone drops.
unsafe impl<P: PageSource> MoveStable for SpanHeap<P> {}

// SAFETY: `deallocate_unowned` frees a block issued by this heap (or a
// clone, which is the same heap) with its exact layout; the caller's
// contract is the trait's.
unsafe impl<P: PageSource> Deallocator for SpanHeap<P> {
    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
        // SAFETY: `ptr` is live from this heap (caller).
        debug_assert_eq!(
            unsafe { Self::owner_id(ptr) },
            self.id(),
            "SpanHeap: block freed through another heap"
        );
        // SAFETY: forwarded; this heap is alive (`&self`).
        unsafe { Self::deallocate_unowned(ptr, layout) }
    }
}

// SAFETY: every block is an object of a class at least `layout.size()`
// bytes long, at an offset of its run that is a multiple of the class's
// natural alignment, which `class_index` picks `>= layout.align()`; runs
// of one heap never overlap and an object is handed out at most once until
// freed; the heap writes an object's bytes only after `deallocate` (the
// free-list link). `grow` / `shrink` stay in place only within the same
// class and otherwise allocate before freeing, so on `Err` the original
// is untouched.
unsafe impl<P: PageSource> Allocator for SpanHeap<P> {
    #[inline]
    fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
        let size = layout.size().get();
        let c = class_index(size, layout.align().get()).ok_or(AllocError)?;
        let p = self.inner.alloc(c, size)?;
        Ok(NonNull::slice_from_raw_parts(p, CLASS_SIZE[c] as usize))
    }

    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new.size() >= old.size());
        // SAFETY: forwarded (caller).
        unsafe { self.resize(ptr, old, new) }
    }

    #[inline]
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new.size() <= old.size());
        // SAFETY: forwarded (caller).
        unsafe { self.resize(ptr, old, new) }
    }

    /// The class size ([`SpanHeap::class_size`]).
    #[inline]
    unsafe fn usable_size(&self, _ptr: NonNull<u8>, layout: NonZeroLayout) -> Option<usize> {
        Self::class_size(layout)
    }
}
