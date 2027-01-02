//! `SpanHeap<P>` — a growable, decommitting, size-classed heap over a
//! [`PageSource`]. User-facing docs are on [`SpanHeap`]; the design is
//! `docs/design/SPAN_HEAP.md`.
//!
//! Modules: `class` (size-class tables), `segment` (header layout and
//! pointer math), `heap` (hot path, span policy, LARGE path, bulk free
//! and `trim`).
//!
//! # Safety invariants
//!
//! - A LARGE block's reservation starts with the same header (magic
//!   `LARGE`), and the block starts in the reservation's first `SEG`
//!   window, so the free path reaches it with the same mask.
//! - Each segment header stores a back-pointer to the heap state inside
//!   the `Rc`, which never moves while any handle lives; segments are
//!   released when the last handle drops, so a pointer may only be freed
//!   while its heap is alive.
//! - Every object lies inside committed spans of its run; free-list links
//!   (`u32` offsets from the segment base) live in the first four bytes
//!   of freed objects, and every class is at least 16 bytes and 16-aligned.
//! - The heap never touches an object's bytes between `allocate` and
//!   `deallocate`.
//! - Header and object accesses on the free path use the provenance
//!   exposed when the segment was reserved, so a caller's pointer with
//!   narrower provenance (retagged through a `Box`, say) still reaches the
//!   header.

mod class;
mod fit;
mod heap;
mod segment;
#[cfg(test)]
mod tests;

use alloc::rc::Rc;
use core::alloc::Layout;
use core::fmt;
use core::ptr::NonNull;

use forge_alloc_core::{
    AllocError, Allocator, Deallocator, MoveStable, NonZeroLayout, PageSource, StdCompat,
};

use class::{class_index, CLASS_SIZE};
use heap::HeapInner;
use segment::{LARGE_GRAIN, SEG};

/// Tuning for a [`SpanHeap`]. The defaults are the design's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanHeapConfig {
    /// Free but still committed spans the heap may hold: retired spans in
    /// the retire FIFO plus the spans of each class's cached empty run.
    /// Once more than this many are held, the heap decommits down to half
    /// of it in one pass: retired spans first, segment by segment from the
    /// oldest, merged by address; cached runs, oldest first, only if that
    /// is not enough (so a burst in one class leaves the other classes'
    /// cached runs alone). Default 64 (4 MiB), so a free burst of up to
    /// 4 MiB makes no syscall.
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
    /// per object: the size class, or `size` rounded up to 4096 for a
    /// LARGE block).
    pub in_use: usize,
    /// Σ requested `layout.size()` of live objects.
    pub requested: usize,
    /// Bytes committed: committed data spans · 64 KiB + segment header
    /// pages + LARGE reservations (each wholly committed). With an
    /// implicit-commit source (Unix) this counts the spans the heap treats
    /// as committed: spans it has used and not yet decommitted.
    ///
    /// A LARGE block counts its whole reservation: the header pages, the
    /// gap that aligns the object, and the pages past its 4096-rounded
    /// size up to the page size, even those the object never touches. So
    /// `committed` is not [`in_use`](Self::in_use) plus a constant: for a
    /// LARGE block the difference depends on its alignment and on the
    /// page size.
    pub committed: usize,
    /// Bytes reserved: segments · 4 MiB + LARGE reservations.
    pub reserved: usize,
    /// Live segments (LARGE reservations not included).
    pub segments: usize,
    /// LARGE reservations held: one per live LARGE block, plus any freed
    /// one whose release the source refused (retried by
    /// [`trim`](SpanHeap::trim) and when the heap drops).
    pub large_reservations: usize,
    /// Successful `commit` calls (none with an implicit-commit source).
    /// A failed allocation counts none: when a fresh segment's run commit
    /// is refused, its already-committed header is not counted either.
    pub commit_calls: usize,
    /// Successful `decommit` calls.
    pub decommit_calls: usize,
    /// Successful `release` calls, except the cleanup release of a fresh
    /// segment or LARGE reservation after a refused commit (a failed
    /// allocation leaves the counters unchanged).
    pub release_calls: usize,
    /// `decommit` / `release` calls the source refused. The range stays
    /// counted as committed (or the segment or LARGE reservation as
    /// reserved), except a refused cleanup release of a fresh segment or
    /// LARGE reservation, which was never counted: that reservation leaks
    /// uncounted.
    pub os_failures: usize,
}

/// A growable, decommitting, size-classed heap over a [`PageSource`].
/// Design: `docs/design/SPAN_HEAP.md`.
///
/// Serves any request up to 1 MiB (aligned up to 64 KiB) from 60 size
/// classes (every power of two from 16 B to 1 MiB is an exact class).
/// Larger or more aligned requests (alignment below 4 MiB) are *LARGE*:
/// each is its own 4 MiB-aligned reservation from `P`, committed whole,
/// with a header page in front, and freeing it releases the reservation.
/// Memory for the size classes comes from 4 MiB-aligned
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
/// spans are held this way, the heap decommits down to half that, the
/// oldest retired spans first and cached runs only if still over, merging
/// adjacent spans into one call (Linux `MADV_DONTNEED`, Windows `MEM_DECOMMIT`), so freed
/// memory goes back to the OS. A segment that
/// ends up fully decommitted is released once more than
/// [`keep_empty_segments`](SpanHeapConfig::keep_empty_segments) such
/// segments exist. The policy counts operations, never time, so one
/// operation sequence always gives the same syscalls and
/// [counters](SpanHeapStats). Memory freed in a scattered pattern that
/// leaves every run partly used stays committed: only empty runs go back.
///
/// Tearing down a large structure can run inside a [`bulk_free`](Self::bulk_free)
/// guard: the budget is applied once when the guard ends, so adjacent
/// spans merge into about one decommit per segment. [`trim`](Self::trim)
/// returns every free committed span regardless of the budget.
///
/// # Giving memory back
///
/// Once every object is freed, what stays committed depends on how they
/// were freed:
///
/// | after | free memory still committed |
/// |---|---|
/// | plain frees | up to `keep_committed_spans` spans (default 4 MiB) |
/// | the last [`bulk_free`](Self::bulk_free) guard ends | up to `keep_committed_spans / 2` spans (default 2 MiB) if more than `keep_committed_spans` were held; otherwise all of them, up to `keep_committed_spans` |
/// | [`trim`](Self::trim) | none: only the header page of up to `keep_empty_segments` empty segments (default one 4 KiB page) |
///
/// (plus one header page for each segment still holding a kept span). So
/// call `trim` after dropping a large structure when RSS matters: a server
/// with one heap per database keeps 2 MiB per heap after a guard that
/// flushed more than the budget ends (34 MiB for 17 heaps; up to 4 MiB
/// per heap after a smaller flush), and one page per heap after `trim`.
/// `tests/span_heap_rss.rs` measures this against process RSS (design §11.1).
///
/// ```
/// use forge_alloc::{Allocator, Deallocator, HeapPages, NonZeroLayout, SpanHeap};
///
/// let heap = SpanHeap::new(HeapPages::new());
/// let layout = NonZeroLayout::from_size_align(256, 8).unwrap();
/// let blocks: Vec<_> = (0..10_000).map(|_| heap.allocate(layout).unwrap()).collect();
/// {
///     // No decommit per emptied run while the guard lives.
///     let _guard = heap.bulk_free();
///     for b in blocks {
///         unsafe { heap.deallocate(b.cast(), layout) };
///     }
/// } // The guard ends: one pass, down to half the keep budget.
/// heap.trim(); // The rest.
/// let s = heap.stats();
/// assert_eq!(s.in_use, 0);
/// assert_eq!((s.segments, s.committed), (1, 4096)); // one kept header page
/// ```
///
/// # Performance
///
/// An allocation pops a free list or bumps a cursor, a free pushes onto
/// one, and an object that is allocated and freed alone in its class
/// keeps reusing the class's cached run in place, with no list change and
/// no syscall. Finding free spans for a new run scans the segments up to 16
/// of them and reads a bitmap index beyond, with the same choice either
/// way. What these paths cost against the platform allocator is
/// measured in `forge-bench`'s `span_heap` bench (design §11). The first
/// write to each new page is a page fault, which every allocator pays and
/// which dominates filling a fresh heap; a heap that gave memory back pays
/// it again when it refills. `keep_committed_spans` trades that refill
/// cost against the memory kept.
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
/// nor `Sync`: one heap per thread. Implements the forge [`Allocator`] and
/// `allocator_api2::alloc::Allocator` directly (the latter behaves exactly
/// as [`StdCompat`](forge_alloc_core::StdCompat)`<SpanHeap>`, which also
/// works since it is [`MoveStable`]: blocks report exactly
/// `layout.size()` bytes). One difference, in debug builds: an
/// alignment-changing `grow` / `shrink` through the direct impl never
/// panics on a refused `decommit` / `release` while freeing the old block,
/// as the forge `grow` / `shrink` never do; through `StdCompat` it may
/// (the generic move frees with a plain `deallocate`). With both traits in
/// scope, call through the trait path (`Allocator::allocate(&heap, layout)`)
/// to pick one.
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
/// Dropping the last handle releases every segment and LARGE reservation.
/// A live [`BulkFree`] guard holds a handle. In debug builds with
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

/// The in-use size of a LARGE block of `layout` (`size` rounded up to
/// 4096), or `None` if no block can have it (alignment of 4 MiB or more).
fn large_class_size(size: usize, align: usize) -> Option<usize> {
    if align >= SEG {
        return None;
    }
    size.checked_next_multiple_of(LARGE_GRAIN)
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
    /// adds to [`SpanHeapStats::in_use`], its
    /// [`usable_size`](Allocator::usable_size) and the length the forge
    /// [`Allocator::allocate`] reports. For a LARGE layout (size above
    /// 1 MiB or alignment above 64 KiB) it is the size rounded up to 4096
    /// (a fixed constant, not the page size). `None` if no heap can serve
    /// `layout` (alignment of 4 MiB or more). A pure function of the class
    /// table.
    ///
    /// It does not depend on the page source, so it can return `Some` for
    /// a layout that allocation still refuses with [`AllocError`]: any
    /// layout when the source's page size exceeds 64 KiB (spans must be
    /// page multiples, so such a heap serves nothing), and a LARGE layout
    /// whose reservation length (header pages, alignment offset and
    /// rounded size) overflows `usize`. No live block ever has such a
    /// layout, so for every block the heap has issued, `class_size` is
    /// exactly what it counts.
    pub fn class_size(layout: NonZeroLayout) -> Option<usize> {
        let (size, align) = (layout.size().get(), layout.align().get());
        match class_index(size, align) {
            Some(c) => Some(CLASS_SIZE[c] as usize),
            None => large_class_size(size, align),
        }
    }

    /// Start a bulk-free scope (design §4.3) for tearing down a large
    /// structure: until the guard drops, freeing makes no decommit or
    /// release call for size-class blocks (an emptied run is still cached
    /// or queued, as usual, but the keep budget is not applied). When the
    /// last active guard drops, the budget is applied once:
    /// queued spans segment by segment, adjacent spans merged (cached runs
    /// only if that is not enough), so the teardown costs about one decommit call per
    /// segment instead of one per budget overflow; segments left fully
    /// decommitted are released beyond
    /// [`keep_empty_segments`](SpanHeapConfig::keep_empty_segments).
    ///
    /// Guards nest (a depth counter) and own a handle, so a guard has no
    /// lifetime and keeps the heap alive. A LARGE block freed inside a
    /// guard is still released at once (one call either way).
    /// [`trim`](Self::trim) may be called inside a guard.
    ///
    /// Ending a guard costs one branch when the budget is not exceeded. The
    /// pass also runs when the guard drops during unwinding; there, with
    /// the `std` feature, it makes no debug assertion of its own (refusals
    /// are only counted in [`os_failures`](SpanHeapStats::os_failures)).
    /// Without `std` the unwinding state cannot be queried, so a refusal in
    /// that pass is the usual debug assertion, and a panic during
    /// unwinding aborts.
    ///
    /// Leaking a guard (`mem::forget`) leaks its handle: the heap is then
    /// never dropped, so its segments and LARGE reservations are never
    /// released, and the budget stays suspended (`trim` still works).
    ///
    /// ```
    /// use forge_alloc::{Allocator, Deallocator, HeapPages, NonZeroLayout, SpanHeap};
    ///
    /// let heap = SpanHeap::new(HeapPages::new());
    /// let l = NonZeroLayout::from_size_align(64 << 10, 8).unwrap();
    /// let blocks: Vec<_> = (0..200).map(|_| heap.allocate(l).unwrap()).collect();
    /// let guard = heap.bulk_free();
    /// for b in blocks {
    ///     unsafe { heap.deallocate(b.cast(), l) };
    /// }
    /// assert_eq!(heap.stats().decommit_calls, 0);
    /// drop(guard); // one pass, merged by address
    /// assert!(heap.stats().decommit_calls <= 8);
    /// ```
    pub fn bulk_free(&self) -> BulkFree<P> {
        self.inner.begin_bulk();
        BulkFree { heap: self.clone() }
    }

    /// Return every free committed span to the source now, ignoring
    /// [`keep_committed_spans`](SpanHeapConfig::keep_committed_spans):
    /// every cached empty run is evicted, then each segment's free
    /// committed spans (cached, retired, or committed ahead) are
    /// decommitted in address order, one call per maximal contiguous
    /// range, segments in creation order; segments left fully decommitted
    /// are released down to
    /// [`keep_empty_segments`](SpanHeapConfig::keep_empty_segments), and a
    /// freed LARGE block whose release the source refused earlier is
    /// released again.
    ///
    /// Afterwards only the spans of runs with live objects, one header page
    /// range per remaining segment, live LARGE blocks, and ranges the
    /// source refused stay committed; with nothing live, `committed` is
    /// `segments ·` header pages and `segments <= keep_empty_segments`.
    ///
    /// Inside a [`bulk_free`](Self::bulk_free) guard it returns what the
    /// guard has let accumulate so far; blocks freed after it, still inside
    /// the guard, are handled when the guard ends. A refusal is counted in
    /// [`os_failures`](SpanHeapStats::os_failures) and, in debug builds,
    /// panics once the whole pass is done (the heap is consistent).
    pub fn trim(&self) {
        self.inner.trim();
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
    /// block's run ("deallocate layout does not match the allocation's
    /// size class"; a LARGE layout for a size-class block, a size-class
    /// layout for a LARGE block, a LARGE layout whose 4096-rounded size or
    /// alignment-derived offset differs from the LARGE block's, and an
    /// alignment of 4 MiB or more all count), or if the block's run is
    /// already empty (a double free of its last object; caught until its
    /// spans are reused or its segment is released, after which the
    /// double free is undefined behaviour like any other). A double free
    /// of a LARGE block is caught only while its reservation is kept
    /// (its release was refused); once released it is undefined behaviour.
    /// All of these are checked before any counter changes. `grow` /
    /// `shrink` make the same checks on the old block and layout before any
    /// change, also when they resize in place.
    /// Debug builds also check the segment header's magic, the object
    /// start and the live count, and panic (before any change) on a size
    /// above the bytes still requested, so most other violations panic in tests
    /// instead of corrupting the heap. Debug builds also panic if the
    /// free is made from inside the heap's own [`PageSource`], or if the
    /// source refuses a `decommit` / `release` the free triggers (counted
    /// in [`SpanHeapStats::os_failures`]; the panic comes after the heap
    /// is consistent again, and the block is freed), except when `grow` /
    /// `shrink` frees the old block of a move.
    #[inline]
    pub unsafe fn deallocate_unowned(ptr: NonNull<u8>, layout: NonZeroLayout) {
        let (size, align) = (layout.size().get(), layout.align().get());
        let Some(c) = class_index(size, align) else {
            // The branch that used to reject an unserved layout: LARGE (or
            // a layout no block can have, which panics there).
            // SAFETY: forwarded (caller).
            return unsafe { HeapInner::<P>::free_large(ptr, size, align) };
        };
        // SAFETY: forwarded (caller).
        unsafe { HeapInner::<P>::free(ptr, c, size) }
    }

    /// Resize `ptr` from `old` to `new` (same alignment): in place when both
    /// map to the same class, or are LARGE and need the same reservation
    /// length; else allocate, copy, free. Every path makes the free path's
    /// checks on `(ptr, old)` first, so a wrong `old` layout or a freed or
    /// foreign block panics before any change (design §4.4).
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
        match (class_index(os, align), class_index(ns, align)) {
            (Some(a), Some(c)) if a == c => {
                // SAFETY: `ptr` is live from this heap (caller); checked
                // like a free of class `c` before anything changes.
                unsafe { self.inner.resize_in_place(ptr, c, os, ns) };
                return Ok(NonNull::slice_from_raw_parts(ptr, CLASS_SIZE[c] as usize));
            }
            (None, None) => {
                // SAFETY: `ptr` is a live LARGE block (caller).
                if let Some(cls) = unsafe { self.inner.resize_large_in_place(ptr, os, ns, align) } {
                    return Ok(NonNull::slice_from_raw_parts(ptr, cls));
                }
            }
            _ => {}
        }
        // SAFETY: forwarded (caller).
        unsafe { self.move_block(ptr, old, new) }
    }

    /// Move `ptr` (layout `old`) to a fresh block of layout `new` (any
    /// alignment): allocate, copy `min` of the sizes, free `ptr`. On `Err`
    /// `ptr` is untouched.
    ///
    /// No panic can come once the new block exists, except from a
    /// panicking `PageSource` inside the free (the old block is then freed
    /// and the new one leaks; a second free of the old one is caught as a
    /// double free): every check the free makes runs first, and the debug
    /// refusal assertion is off during the free (refusals are still
    /// counted in `os_failures`). A panic after `dst` exists would leak it
    /// and let the caller free `ptr` a second time.
    ///
    /// # Safety: `ptr` is live from `self` with layout `old`.
    unsafe fn move_block(
        &self,
        ptr: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // The refusal assertion is silenced on `self.inner`, so the block
        // must be this heap's (or a clone's: the same `inner`).
        // SAFETY: `ptr` is live (caller).
        debug_assert_eq!(
            unsafe { Self::owner_id(ptr) },
            self.id(),
            "SpanHeap: block resized through another heap"
        );
        let (os, ns) = (old.size().get(), new.size().get());
        // SAFETY: `ptr` is live with layout `old` (caller). Panics here,
        // before anything changes, if the free below would.
        unsafe { HeapInner::<P>::check_free(ptr, os, old.align().get()) };
        let dst = self.allocate(new)?;
        // SAFETY: `ptr` holds `os` bytes, `dst` at least `ns`; disjoint
        // live blocks. Then `ptr` is freed with its own layout (checked
        // above), quietly.
        unsafe {
            core::ptr::copy_nonoverlapping(ptr.as_ptr(), dst.cast::<u8>().as_ptr(), os.min(ns));
            self.inner.quietly(|| Self::deallocate_unowned(ptr, old));
        }
        Ok(dst)
    }

    /// The `allocator_api2` move for an alignment change (which the forge
    /// `grow` / `shrink` contract does not allow): as
    /// [`StdCompat`]'s, but through [`move_block`](Self::move_block), so it
    /// cannot panic once the new block exists. `None` if either layout is
    /// zero-sized or the alignments agree (the caller forwards).
    ///
    /// # Safety: as for `allocator_api2::alloc::Allocator::grow`.
    unsafe fn api2_realign(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Option<Result<NonNull<[u8]>, AllocError>> {
        if old.align() == new.align() {
            return None;
        }
        let (Ok(o), Ok(n)) = (NonZeroLayout::try_from(old), NonZeroLayout::try_from(new)) else {
            return None;
        };
        // SAFETY: `ptr` is live from this heap with `old` (caller).
        let r = unsafe { self.move_block(ptr, o, n) };
        // Exactly `new.size()` bytes, as `StdCompat` reports.
        Some(r.map(|b| NonNull::slice_from_raw_parts(b.cast::<u8>(), new.size())))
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
// class (or a LARGE block's same reservation length) and otherwise
// allocate before freeing, so on `Err` the original is untouched.
unsafe impl<P: PageSource> Allocator for SpanHeap<P> {
    #[inline]
    fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
        let (size, align) = (layout.size().get(), layout.align().get());
        let Some(c) = class_index(size, align) else {
            // The branch that used to return `AllocError`: LARGE.
            let (p, cls) = self.inner.alloc_large(size, align)?;
            return Ok(NonNull::slice_from_raw_parts(p, cls));
        };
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

// SAFETY: every method forwards to `StdCompat<&SpanHeap<P>>`, whose
// `allocator_api2` impl is sound for any `MoveStable` forge allocator (a
// reference is one), except an alignment-changing `grow` / `shrink` (and
// `grow_zeroed` built on `grow`), which moves the block as `StdCompat`
// does (allocate, copy the smaller size, free; exact lengths) but through
// `move_block`, so no debug check or refusal assertion fires once the new
// block exists. The blocks are this heap's, so any clone may free or
// resize them (`MoveStable` clause 2 above), and moving the handle moves
// only the `Rc`.
unsafe impl<P: PageSource> allocator_api2::alloc::Allocator for SpanHeap<P> {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        allocator_api2::alloc::Allocator::allocate(&StdCompat::new(self), layout)
    }

    #[inline]
    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        allocator_api2::alloc::Allocator::allocate_zeroed(&StdCompat::new(self), layout)
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: forwarded (caller).
        unsafe { allocator_api2::alloc::Allocator::deallocate(&StdCompat::new(self), ptr, layout) }
    }

    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: forwarded (caller).
        if let Some(r) = unsafe { self.api2_realign(ptr, old, new) } {
            return r;
        }
        // SAFETY: forwarded (caller).
        unsafe { allocator_api2::alloc::Allocator::grow(&StdCompat::new(self), ptr, old, new) }
    }

    /// As `StdCompat`'s: `allocate_zeroed` from a zero-sized block, else
    /// this `grow` and the new tail zeroed.
    #[inline]
    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if old.size() == 0 {
            return allocator_api2::alloc::Allocator::allocate_zeroed(self, new);
        }
        // SAFETY: forwarded (caller).
        let block = unsafe { allocator_api2::alloc::Allocator::grow(self, ptr, old, new) }?;
        // SAFETY: `grow` returned exactly `new.size() >= old.size()`
        // writable bytes.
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
        // SAFETY: forwarded (caller).
        if let Some(r) = unsafe { self.api2_realign(ptr, old, new) } {
            return r;
        }
        // SAFETY: forwarded (caller).
        unsafe { allocator_api2::alloc::Allocator::shrink(&StdCompat::new(self), ptr, old, new) }
    }
}

/// A bulk-free scope of a [`SpanHeap`], from [`SpanHeap::bulk_free`]: while
/// any guard is alive, freeing makes no decommit or release call for
/// size-class blocks; when the last one drops, the keep budget is applied
/// once (design §4.3). Owns a handle (no lifetime), so it can be kept
/// across calls that borrow the structure being torn down.
#[must_use = "dropping the guard at once ends the bulk-free scope"]
pub struct BulkFree<P: PageSource> {
    heap: SpanHeap<P>,
}

impl<P: PageSource> BulkFree<P> {
    /// The heap this guard belongs to.
    pub fn heap(&self) -> &SpanHeap<P> {
        &self.heap
    }
}

impl<P: PageSource> Drop for BulkFree<P> {
    fn drop(&mut self) {
        self.heap.inner.end_bulk();
    }
}

impl<P: PageSource> fmt::Debug for BulkFree<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BulkFree")
            .field("heap", &self.heap.id())
            .finish()
    }
}
