//! `HeapInner`: the state behind a `SpanHeap` handle, the small/medium hot
//! path (design §3.3), the span policy (design §4.1, §4.2), bulk free and
//! `trim` (design §4.3) and the LARGE path (design §3.4).
//!
//! All state is in `Cell`s or in segment headers reached through raw
//! pointers, so no `&mut` is ever held across a call into the
//! `PageSource` (which is user code).

use alloc::vec::Vec;
use core::cell::{Cell, UnsafeCell};
use core::ptr::{self, NonNull};

use forge_alloc_core::{AllocError, PageHint, PageSource};

use super::class::{class_index, object_index, CAPACITY, CLASS_SIZE, NUM_CLASSES, RUN_SPANS};
use super::fit::{self, FitIndex};
use super::segment::{
    first_fit, meta, range_mask, run_base, seg_of, span_base, SegmentHeader, SpanMeta, DATA_MASK,
    FREE_CLASS, LARGE_CLASS, LARGE_GRAIN, MAGIC_LARGE, MAGIC_SEGMENT, SEG, SPAN, SPANS, SPAN_SHIFT,
};
use super::{SpanHeapConfig, SpanHeapStats};

/// A `Cell<usize>` counter.
#[derive(Default)]
struct Counter(Cell<usize>);

impl Counter {
    #[inline(always)]
    fn get(&self) -> usize {
        self.0.get()
    }
    #[inline(always)]
    fn add(&self, n: usize) {
        self.0.set(self.0.get() + n);
    }
    #[inline(always)]
    fn sub(&self, n: usize) {
        self.0.set(self.0.get() - n);
    }
}

/// Up to this many segments `new_run` scans the segment table; above it,
/// it refreshes and reads the search index (design §4.1, note 32). Both
/// pick the same segment; the threshold only chooses the cheaper way. A
/// scan costs about ten instructions per segment, the refresh plus the
/// two-level lookup about 160 more than a one-segment scan (callgrind,
/// 64 KiB run cycle), so they break even near 16 segments (64 MiB).
const LINEAR_SCAN_MAX: usize = 16;

/// A segment-table entry: the segment, its creation sequence number (the
/// table's sort key, equal to the header's `seq`) and a copy of its
/// `free_spans` / `committed_free` bitmaps (kept equal to the header's by
/// [`HeapInner::sync`]), and the run lengths the search index holds for
/// it: `fit::lens(free, cfree)` unless the entry is dirty in the index.
#[derive(Clone, Copy)]
struct SegEntry {
    seg: NonNull<SegmentHeader>,
    seq: u64,
    free: u64,
    cfree: u64,
    lens: fit::Lens,
}

/// The free path's class check failed: `found` is the class recorded for
/// the run, which differs from the class of the layout passed to
/// `deallocate`. Panics in every build, before any counter changes.
#[cold]
#[inline(never)]
#[track_caller]
fn class_mismatch(found: u8) -> ! {
    if found == FREE_CLASS {
        panic!("SpanHeap: deallocate of a block whose run is empty or free (double free?)");
    }
    panic!("SpanHeap: deallocate layout does not match the allocation's size class");
}

/// A LARGE-layout free whose block is not a LARGE block of that size and
/// alignment (or whose layout no LARGE block can have): panics in every
/// build, before any counter changes (design §4.4).
#[cold]
#[inline(never)]
#[track_caller]
fn large_mismatch(why: &str) -> ! {
    panic!("SpanHeap: deallocate layout does not match the allocation's size class ({why})");
}

/// One call into the page source (see [`HeapInner::src`]). Derefs to `P`; in
/// debug builds dropping it clears the heap's `in_source` flag.
struct SourceCall<'a, P: PageSource> {
    heap: &'a HeapInner<P>,
}

impl<P: PageSource> core::ops::Deref for SourceCall<'_, P> {
    type Target = P;
    #[inline]
    fn deref(&self) -> &P {
        &self.heap.pages
    }
}

impl<P: PageSource> Drop for SourceCall<'_, P> {
    #[inline]
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        self.heap.in_source.set(false);
    }
}

/// A class's non-full run list: head and tail side by side, so the
/// allocation path (head) and a free that appends a run (tail) touch one
/// cache line.
struct NonFull {
    /// The run allocations are served from.
    head: Cell<Option<NonNull<SpanMeta>>>,
    /// The last run, meaningful only while `head` is `Some` (emptying
    /// the list leaves it stale). Runs that regain a free object are
    /// appended here (design §12).
    tail: Cell<Option<NonNull<SpanMeta>>>,
}

pub(crate) struct HeapInner<P: PageSource> {
    /// Per-class list of runs with a free object; the head is allocated from.
    nonfull: [NonFull; NUM_CLASSES],
    in_use: Counter,
    requested: Counter,
    pages: P,
    /// Set while a `PageSource` method runs (debug builds). A source that
    /// re-enters this heap breaks `PageSource` safety clause 6; the entry
    /// points check this flag and panic instead of corrupting the heap.
    #[cfg(debug_assertions)]
    in_source: Cell<bool>,
    /// Debug only: set while a move (`SpanHeap::move_block`: `grow` /
    /// `shrink` and the direct `allocator_api2` realign) frees the old
    /// block, so a refusal there cannot panic after the new block exists
    /// (the caller would then free the old block a second time).
    #[cfg(debug_assertions)]
    quiet_refusals: Cell<bool>,
    /// `pages.commit_is_implicit()`, cached (constant by contract).
    implicit: bool,
    /// Committed bytes at the start of each segment for its header (page
    /// rounded); 0 if the page size exceeds `SPAN`, which makes every
    /// allocation fail.
    hdr_bytes: usize,
    /// `pages.page_size()`, cached (constant by contract).
    page: usize,
    /// Active [`BulkFree`](super::BulkFree) guards (design §4.3). While
    /// non-zero a retire applies no keep budget, so the free path makes no
    /// decommit or release call for small blocks.
    bulk_depth: Cell<usize>,
    /// Every LARGE reservation (live block, or freed with its release
    /// refused), indexed by its header's `large_slot`. Accessed only through
    /// short borrows, like `segs`.
    large: UnsafeCell<Vec<NonNull<SegmentHeader>>>,
    cfg: SpanHeapConfig,
    pub(crate) id: u64,
    /// The segment table: every live segment, in creation order (sorted by
    /// `seq`), with a copy of its span bitmaps (see [`SegEntry`]). Accessed
    /// only through short borrows that never span a `PageSource` call or
    /// another borrow.
    segs: UnsafeCell<Vec<SegEntry>>,
    /// The run search index over `segs` (design §4.1, note 32): which
    /// table entries have `k` contiguous free / committed free spans.
    /// Accessed like `segs`, through short borrows.
    fits: UnsafeCell<FitIndex>,
    /// The `seq` the next segment gets.
    next_seq: Cell<u64>,
    /// Retire FIFO (design §4.2): free committed spans, oldest first.
    fifo_head: Cell<Option<NonNull<SpanMeta>>>,
    fifo_tail: Cell<Option<NonNull<SpanMeta>>>,
    fifo_len: Counter,
    /// Per class, the cached empty run (design §4.2): kept whole when its
    /// last object is freed, reused by the next `new_run` of the class or,
    /// if cached in place as the tail of `nonfull[c]`, by the allocation
    /// that reaches it (see [`revive`](Self::revive)).
    cached: [Cell<Option<NonNull<SpanMeta>>>; NUM_CLASSES],
    /// Per class, when its cached run was cached (`next_cache_age` at that
    /// moment); meaningful only while `cached[c]` is set. The smallest age
    /// is the oldest cached run, the next to evict. A stamp instead of a
    /// linked list keeps caching and reusing a run to a few plain writes
    /// (the transient-object cycle of design §4.2); eviction, which is
    /// rare, scans the classes for the minimum.
    cache_age: [Cell<u64>; NUM_CLASSES],
    next_cache_age: Cell<u64>,
    /// Spans held by cached runs (they count toward `keep_committed_spans`).
    cached_spans: Counter,
    /// Runs built by `take_run` (a cache hit builds none). Test diagnostics.
    #[cfg(test)]
    runs_built: Counter,
    /// Segments with every data span free and decommitted.
    empty_segments: Counter,
    committed: Counter,
    reserved: Counter,
    segments: Counter,
    commit_calls: Counter,
    decommit_calls: Counter,
    release_calls: Counter,
    os_failures: Counter,
}

impl<P: PageSource> HeapInner<P> {
    /// Report an OS refusal (`decommit` / `release` returned `false`): a
    /// debug assertion, skipped while the thread is already unwinding (a
    /// second panic would abort) and while a move frees its old block
    /// (see [`quietly`](Self::quietly)).
    /// Called only after the heap's bookkeeping is consistent again.
    #[cold]
    #[allow(clippy::unused_self)]
    fn os_refused(&self, what: &str) {
        // Only the debug message reads `what`; Kani's older toolchain does not
        // count the implicit format-arg capture as a use under `-D warnings`.
        let _ = what;
        #[cfg(feature = "std")]
        if std::thread::panicking() {
            return;
        }
        #[cfg(debug_assertions)]
        if self.quiet_refusals.get() {
            return;
        }
        debug_assert!(false, "SpanHeap: the page source refused a {what}");
    }

    /// Run `f` with the refusal assertion suppressed (debug builds only;
    /// refusals are still counted in `os_failures`). The previous state is
    /// restored by a drop guard, so also when `f` unwinds (a panicking
    /// source): otherwise the flag would stay set and silence every later
    /// refusal.
    pub(crate) fn quietly<R>(&self, f: impl FnOnce() -> R) -> R {
        #[cfg(debug_assertions)]
        struct Restore<'a>(&'a Cell<bool>, bool);
        #[cfg(debug_assertions)]
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        #[cfg(debug_assertions)]
        let _restore = Restore(&self.quiet_refusals, self.quiet_refusals.replace(true));
        f()
    }

    pub(crate) fn new(pages: P, cfg: SpanHeapConfig, id: u64) -> Self {
        let page = pages.page_size();
        let hdr = core::mem::size_of::<SegmentHeader>().next_multiple_of(page);
        let hdr_bytes = if page <= SPAN { hdr } else { 0 };
        Self {
            nonfull: [const {
                NonFull {
                    head: Cell::new(None),
                    tail: Cell::new(None),
                }
            }; NUM_CLASSES],
            in_use: Counter::default(),
            requested: Counter::default(),
            implicit: pages.commit_is_implicit(),
            pages,
            #[cfg(debug_assertions)]
            in_source: Cell::new(false),
            #[cfg(debug_assertions)]
            quiet_refusals: Cell::new(false),
            hdr_bytes,
            page,
            bulk_depth: Cell::new(0),
            large: UnsafeCell::new(Vec::new()),
            cfg,
            id,
            segs: UnsafeCell::new(Vec::new()),
            fits: UnsafeCell::new(FitIndex::default()),
            next_seq: Cell::new(0),
            fifo_head: Cell::new(None),
            fifo_tail: Cell::new(None),
            fifo_len: Counter::default(),
            cached: [const { Cell::new(None) }; NUM_CLASSES],
            cache_age: [const { Cell::new(0) }; NUM_CLASSES],
            next_cache_age: Cell::new(0),
            cached_spans: Counter::default(),
            #[cfg(test)]
            runs_built: Counter::default(),
            empty_segments: Counter::default(),
            committed: Counter::default(),
            reserved: Counter::default(),
            segments: Counter::default(),
            commit_calls: Counter::default(),
            decommit_calls: Counter::default(),
            release_calls: Counter::default(),
            os_failures: Counter::default(),
        }
    }

    pub(crate) fn pages(&self) -> &P {
        &self.pages
    }

    /// The page source, for one call. In debug builds the returned guard
    /// marks the heap as inside its source until the call finishes.
    #[inline]
    fn src(&self) -> SourceCall<'_, P> {
        #[cfg(debug_assertions)]
        {
            debug_assert!(!self.in_source.get(), "SpanHeap: nested PageSource call");
            self.in_source.set(true);
        }
        SourceCall { heap: self }
    }

    /// Panic (debug builds) if the page source re-entered this heap.
    #[inline(always)]
    fn check_not_in_source(&self) {
        #[cfg(debug_assertions)]
        assert!(
            !self.in_source.get(),
            "SpanHeap re-entered from inside its PageSource (PageSource safety clause 6)"
        );
    }

    pub(crate) fn config(&self) -> SpanHeapConfig {
        self.cfg
    }

    pub(crate) fn stats(&self) -> SpanHeapStats {
        SpanHeapStats {
            in_use: self.in_use.get(),
            requested: self.requested.get(),
            committed: self.committed.get(),
            reserved: self.reserved.get(),
            segments: self.segments.get(),
            commit_calls: self.commit_calls.get(),
            decommit_calls: self.decommit_calls.get(),
            release_calls: self.release_calls.get(),
            os_failures: self.os_failures.get(),
            // SAFETY: a short borrow of the LARGE table.
            large_reservations: unsafe { self.large_table() }.len(),
        }
    }

    /// Active bulk-free guards.
    #[cfg(test)]
    pub(crate) fn bulk_depth(&self) -> usize {
        self.bulk_depth.get()
    }

    /// Runs built so far (cache hits excluded).
    #[cfg(test)]
    pub(crate) fn runs_built(&self) -> usize {
        self.runs_built.get()
    }

    /// Spans held by cached empty runs.
    #[cfg(test)]
    pub(crate) fn cached_spans(&self) -> usize {
        self.cached_spans.get()
    }

    /// The base addresses of the runs on `nonfull[c]`, head first.
    #[cfg(test)]
    pub(crate) fn nonfull_runs(&self, c: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut cur = self.nonfull[c].head.get();
        while let Some(m) = cur {
            // SAFETY: runs on the list are live span metadata.
            unsafe {
                out.push(run_base(m.as_ptr()).addr());
                cur = (*m.as_ptr()).next;
            }
        }
        out
    }

    /// Test builds: check every cross-structure invariant of the span
    /// policy (design §4.1, §4.2), the LARGE table (§3.4) and the counters,
    /// and panic on the first violation. `keep` says whether
    /// `held <= keep_committed_spans` must hold (it may not after a debug
    /// panic on a refused decommit cut a pass short); it is not checked
    /// while a bulk-free guard is active, which suspends the budget.
    #[cfg(test)]
    pub(crate) fn check_invariants(&self, keep: bool) {
        // SAFETY: test-only walk of live structures; no `PageSource` call
        // and no other table borrow while it runs.
        unsafe {
            self.debug_check_table();
            let mut queued_total = 0usize;
            let mut committed = 0usize;
            let mut empty = 0usize;
            let mut last_seq = None;
            for e in self.table().iter() {
                let seg = e.seg.as_ptr();
                assert_eq!(e.seq, (*seg).seq, "entry seq vs header");
                assert!(last_seq < Some(e.seq), "table not sorted by seq");
                assert!(e.seq < self.next_seq.get(), "seq not yet issued");
                last_seq = Some(e.seq);
                let (free, cfree, q) = ((*seg).free_spans, (*seg).committed_free, (*seg).queued);
                assert_eq!(free & !DATA_MASK, 0, "span 0 free");
                assert_eq!(cfree & !free, 0, "committed_free not free");
                assert_eq!(q & !cfree, 0, "queued not committed_free");
                queued_total += q.count_ones() as usize;
                committed +=
                    self.hdr_bytes + SPAN * ((DATA_MASK & !free) | cfree).count_ones() as usize;
                let is_empty = free == DATA_MASK && cfree == 0;
                assert_eq!((*seg).empty, is_empty, "empty flag (seq {})", (*seg).seq);
                empty += is_empty as usize;
                for i in 1..SPANS {
                    let s = meta(seg, i);
                    if free & (1 << i) != 0 {
                        assert_eq!((*s).class, FREE_CLASS, "free span {i} has a class");
                        assert_eq!((*s).head_offset, 0);
                    }
                }
            }
            // LARGE reservations: table links, headers, and their share of
            // the counters.
            let (mut large_bytes, mut large_live) = (0usize, 0usize);
            for (i, &seg) in self.large_table().iter().enumerate() {
                let seg = seg.as_ptr();
                assert_eq!((*seg).magic, MAGIC_LARGE, "LARGE magic (slot {i})");
                assert_eq!((*seg).large_slot as usize, i, "LARGE slot");
                assert_eq!((*seg).heap, (self as *const Self).cast(), "LARGE heap");
                assert_eq!((*seg).heap_id, self.id);
                let (len, size) = ((*seg).large_len, (*seg).large_size);
                assert!(size > 0 && size % LARGE_GRAIN == 0, "LARGE size {size}");
                assert!(len % self.page == 0 && len > size, "LARGE len {len}");
                for k in 0..SPANS {
                    assert_eq!((*meta(seg, k)).class, LARGE_CLASS, "LARGE span marker");
                    assert_eq!((*meta(seg, k)).head_offset, 0);
                }
                large_bytes += len;
                if !(*seg).large_freed {
                    large_live += size;
                }
            }
            assert_eq!(
                committed + large_bytes,
                self.committed.get(),
                "committed counter"
            );
            assert_eq!(
                self.segments.get() * SEG + large_bytes,
                self.reserved.get(),
                "reserved counter"
            );
            assert_eq!(self.segments.get(), self.table().len(), "segments");
            assert!(
                self.table()
                    .iter()
                    .enumerate()
                    .all(|(i, e)| self.fits().is_dirty(i) || e.lens == fit::lens(e.free, e.cfree)),
                "table run lengths (non-dirty entries)"
            );
            assert!(
                self.fits().matches(self.table().iter().map(|e| e.lens)),
                "run search index vs table run lengths"
            );
            assert!(self.in_use.get() >= large_live, "in_use below LARGE");
            assert_eq!(empty, self.empty_segments.get(), "empty_segments");
            // FIFO: links, membership = queued bitmaps, length.
            let mut n = 0usize;
            let mut prev = None;
            let mut cur = self.fifo_head.get();
            while let Some(s) = cur {
                let s = s.as_ptr();
                assert_eq!((*s).prev, prev, "FIFO prev link");
                assert!(
                    (*seg_of(s)).queued & (1 << (*s).idx) != 0,
                    "FIFO span not queued"
                );
                n += 1;
                assert!(n <= queued_total, "FIFO longer than the queued bitmaps");
                prev = NonNull::new(s);
                cur = (*s).next;
            }
            assert_eq!(self.fifo_tail.get(), prev, "FIFO tail");
            assert_eq!(n, queued_total, "FIFO length vs queued bitmaps");
            assert_eq!(n, self.fifo_len.get(), "fifo_len");
            // Cached runs: one per class at most, on no list or the tail
            // of `nonfull[c]` (in place), with distinct ages below
            // `next_cache_age`.
            let mut spans = 0usize;
            let mut ages = Vec::new();
            for (c, slot) in self.cached.iter().enumerate() {
                let Some(m) = slot.get() else { continue };
                let m = m.as_ptr();
                // On no list, or in place: the tail of `nonfull[c]`.
                assert!((*m).next.is_none(), "cached run not a list tail");
                if self.cached_in_place(m, c) {
                    let mut t = self.nonfull[c].head.get();
                    while let Some(n) = t.filter(|n| (*n.as_ptr()).next.is_some()) {
                        t = (*n.as_ptr()).next;
                    }
                    assert_eq!(
                        t,
                        NonNull::new(m),
                        "cached in place but not nonfull[{c}]'s tail"
                    );
                }
                assert_eq!((*m).class, FREE_CLASS);
                assert_eq!((*m).live, 0);
                assert_eq!(((*m).bump, (*m).free_head), (0, 0), "cached run not reset");
                let age = self.cache_age[c].get();
                assert!(age < self.next_cache_age.get(), "cache age not yet issued");
                ages.push(age);
                let seg = seg_of(m);
                let (h, k) = ((*m).idx as usize, (*m).run_spans as usize);
                assert_eq!(k, RUN_SPANS[c] as usize);
                assert_eq!(
                    (*seg).free_spans & range_mask(h, k),
                    0,
                    "cached run spans free"
                );
                for i in h + 1..h + k {
                    assert_eq!((*meta(seg, i)).class as usize, c);
                    assert_eq!((*meta(seg, i)).head_offset as usize, i - h);
                }
                spans += k;
            }
            ages.sort_unstable();
            assert!(
                ages.windows(2).all(|w| w[0] < w[1]),
                "cache ages not distinct"
            );
            assert_eq!(spans, self.cached_spans.get(), "cached_spans");
            // Non-full lists.
            for (c, list) in self.nonfull.iter().enumerate() {
                let mut prev = None;
                let mut cur = list.head.get();
                while let Some(m) = cur {
                    let m = m.as_ptr();
                    assert_eq!((*m).prev, prev, "nonfull prev link");
                    if self.cached[c].get() == NonNull::new(m) {
                        // Cached in place (checked above).
                        assert!((*m).next.is_none());
                    } else {
                        assert_eq!((*m).class as usize, c, "nonfull run class");
                        assert!((*m).live > 0, "empty uncached run on nonfull");
                    }
                    assert!((*m).live < CAPACITY[c], "full run on nonfull");
                    prev = NonNull::new(m);
                    cur = (*m).next;
                }
                if prev.is_some() {
                    assert_eq!(list.tail.get(), prev, "nonfull[{c}] tail");
                }
            }
            // A bulk-free guard suspends the keep budget until it ends.
            if keep && self.bulk_depth.get() == 0 {
                assert!(
                    self.held() <= self.cfg.keep_committed_spans,
                    "held {} > keep {}",
                    self.held(),
                    self.cfg.keep_committed_spans
                );
            }
        }
    }

    /// In-place resize of the class-`c` object `ptr` from `old` to `new`
    /// requested bytes: only `requested` changes. Makes the free path's
    /// checks first ([`locate`](Self::locate): the class check in every
    /// build, re-entry, magic, object start and live count in debug
    /// builds), so a wrong `old` layout, a foreign block or a double-freed
    /// last object panics before any change, as a free would (design §4.4).
    ///
    /// # Safety: `ptr` is a live block of this heap (as for
    /// [`free`](Self::free)); `old` is its requested size.
    #[inline]
    pub(crate) unsafe fn resize_in_place(
        &self,
        ptr: NonNull<u8>,
        c: usize,
        old: usize,
        new: usize,
    ) {
        // SAFETY: forwarded (caller). Panics before any change.
        let heap = unsafe { Self::locate(ptr, c).2 };
        debug_assert!(
            ptr::eq(heap, self),
            "SpanHeap: block resized through another heap"
        );
        // First: with a wrong `old` (same class, other size) this is the
        // change that can overflow, and its debug panic comes before any.
        self.requested.sub(old);
        self.requested.add(new);
    }

    // ------------------------------------------------------------------
    // Hot path (design §3.3)
    // ------------------------------------------------------------------

    /// Allocate one object of class `c`, accounting `req` requested bytes.
    #[inline]
    pub(crate) fn alloc(&self, c: usize, req: usize) -> Result<NonNull<u8>, AllocError> {
        self.check_not_in_source();
        let run = match self.nonfull[c].head.get() {
            Some(r) => r,
            None => self.new_run(c)?,
        };
        let size = CLASS_SIZE[c] as usize;
        let m = run.as_ptr();
        // SAFETY: `run` heads a live run of class `c` in a live segment
        // (it is on `nonfull[c]`, so it has a free object): either the free
        // list is non-empty, and its head (a segment offset) is a freed
        // object of the run whose first four bytes hold the next link
        // (written by `free`), or `bump < capacity` and object `bump` was
        // never carved. Both lie inside the run's committed spans.
        unsafe {
            let fh = (*m).free_head;
            let obj = if fh != 0 {
                // No multiply and no run base on this path: the link is
                // the object's offset in its segment (design §12).
                let p = seg_of(m).cast::<u8>().add(fh as usize);
                let next = p.cast::<u32>().read();
                debug_assert!(
                    next == 0 || {
                        let off = (next as usize).wrapping_sub(run_base(m).addr() & (SEG - 1));
                        off % size == 0 && off / size < (*m).bump as usize
                    },
                    "SpanHeap: corrupt free list"
                );
                (*m).free_head = next;
                p
            } else {
                let b = (*m).bump;
                debug_assert!(b < CAPACITY[c]);
                (*m).bump = b + 1;
                run_base(m).add(b as usize * size)
            };
            let live = (*m).live + 1;
            (*m).live = live;
            // The first object of a run: if the run was cached in place
            // (design §4.2), it is in use again. One predictable branch;
            // the class load runs only for a run's first object.
            if live == 1 && (*m).class == FREE_CLASS {
                self.revive(m, c);
            }
            if live == CAPACITY[c] {
                // Full: `m` is the list head, pop it.
                self.pop_nonfull(c, m);
            }
            self.in_use.add(size);
            self.requested.add(req);
            Ok(NonNull::new_unchecked(obj))
        }
    }

    /// Free an object of class `c` with `req` requested bytes.
    ///
    /// # Safety
    ///
    /// `ptr` is a live object of class `c` issued by a live `HeapInner<P>`
    /// with this exact `P`, for a request of `req` bytes.
    #[inline]
    pub(crate) unsafe fn free(ptr: NonNull<u8>, c: usize, req: usize) {
        // SAFETY: forwarded (caller). Every check panics before any change.
        let (seg, m, heap) = unsafe { Self::locate(ptr, c) };
        let addr = ptr.as_ptr().addr();
        // First: with a wrong `req` (same class, other size) this is the
        // one change that can overflow, and its debug panic must come
        // before the run is touched.
        heap.requested.sub(req);
        // SAFETY: `locate` checked that `ptr` is an object of the class-`c`
        // run headed by `m` in the live segment `seg`, owned by `heap`;
        // every class is >= 16 B and 16-aligned, so the aligned 4-byte
        // link write stays inside it.
        unsafe {
            seg.cast::<u8>()
                .with_addr(addr)
                .cast::<u32>()
                .write((*m).free_head);
            // The object's offset in its segment: never 0 (span 0 is the
            // header), below `SEG`, so it fits the `u32`.
            (*m).free_head = (addr & (SEG - 1)) as u32;
            let live = (*m).live;
            (*m).live = live - 1;
            heap.in_use.sub(CLASS_SIZE[c] as usize);
            let was_full = live == CAPACITY[c];
            if live == 1 {
                heap.retire_run(m, c, was_full);
            } else if was_full {
                heap.push_nonfull(c, m);
            }
        }
    }

    /// Every check the free of the class-`c` object `ptr` makes, with no
    /// change: the segment header, the run head and the owning heap.
    /// Panics (class check in every build; magic, re-entry,
    /// object start and live count in debug builds) exactly where that free
    /// would.
    ///
    /// # Safety: as for [`free`](Self::free).
    #[inline]
    unsafe fn locate<'a>(
        ptr: NonNull<u8>,
        c: usize,
    ) -> (*mut SegmentHeader, *mut SpanMeta, &'a Self) {
        let addr = ptr.as_ptr().addr();
        // The caller's pointer may carry narrower provenance than the
        // segment (say, retagged through a `Box`), so reach the header
        // through the provenance exposed when the segment was created.
        let seg: *mut SegmentHeader = ptr::with_exposed_provenance_mut(addr & !(SEG - 1));
        // SAFETY: `ptr` is in a live segment (caller), so `seg` is its
        // header and `i` one of its spans; the header's span metadata says
        // where the run starts; `heap` is the live owner (caller).
        unsafe {
            // A LARGE header passes: its span entries record `LARGE_CLASS`,
            // so the class check below rejects the small-class layout.
            debug_assert!(
                (*seg).magic == MAGIC_SEGMENT || (*seg).magic == MAGIC_LARGE,
                "SpanHeap: pointer not from a SpanHeap"
            );
            let i = (addr & (SEG - 1)) >> SPAN_SHIFT;
            let h = i - (*meta(seg, i)).head_offset as usize;
            let m = meta(seg, h);
            // In every build: a layout of another class would index the
            // wrong capacity and size and corrupt the counters. A free or
            // cached run records `FREE_CLASS`, so this also stops a free
            // into an empty run (a double free of its last object).
            let found = (*m).class;
            if found as usize != c {
                class_mismatch(found);
            }
            let heap = &*((*seg).heap as *const Self);
            heap.check_not_in_source();
            let off = addr - span_base(seg, h).addr();
            // Checked before `object_index`, which is exact only for
            // multiples of the class (its own debug check would fire first
            // with a less helpful message).
            debug_assert!(
                off % CLASS_SIZE[c] as usize == 0,
                "SpanHeap: not an object start"
            );
            debug_assert!(
                object_index(off, c) < (*m).bump as usize,
                "SpanHeap: not an object start"
            );
            debug_assert!((*m).live > 0, "SpanHeap: double free");
            (seg, m, heap)
        }
    }

    /// Make every check freeing `ptr` with layout `size` / `align` would
    /// make, changing nothing: panics exactly where that free would (and,
    /// in debug builds, where its `requested` subtraction would). A move
    /// in `resize` calls this before it allocates, so no check can fire
    /// once the new block exists.
    ///
    /// # Safety: as for [`free`](Self::free) / [`free_large`](Self::free_large).
    pub(crate) unsafe fn check_free(ptr: NonNull<u8>, size: usize, align: usize) {
        // SAFETY: forwarded (caller).
        let heap = unsafe {
            match class_index(size, align) {
                Some(c) => Self::locate(ptr, c).2,
                None => Self::large_header(ptr, size, align).1,
            }
        };
        // The free's `requested` subtraction (debug overflow check): a
        // size of the right class but above every live request panics
        // here, not after a move has allocated. (`requested` only grows
        // before that free.)
        debug_assert!(
            heap.requested.get() >= size,
            "SpanHeap: deallocate size exceeds the requested bytes (layout mismatch)"
        );
    }

    /// Id of the heap owning `ptr`.
    ///
    /// # Safety
    ///
    /// `ptr` was issued by a live `SpanHeap`.
    pub(crate) unsafe fn owner_id(ptr: NonNull<u8>) -> u64 {
        let seg: *const SegmentHeader =
            ptr::with_exposed_provenance(ptr.as_ptr().addr() & !(SEG - 1));
        // SAFETY: `seg` is the live header of `ptr`'s segment (caller).
        unsafe {
            debug_assert!((*seg).magic == MAGIC_SEGMENT || (*seg).magic == MAGIC_LARGE);
            (*seg).heap_id
        }
    }

    // ------------------------------------------------------------------
    // LARGE path (design §3.4)
    // ------------------------------------------------------------------

    /// The LARGE table.
    ///
    /// # Safety: as for [`table`](Self::table).
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn large_table(&self) -> &mut Vec<NonNull<SegmentHeader>> {
        // SAFETY: exclusive by the caller's contract; not `Sync`.
        unsafe { &mut *self.large.get() }
    }

    /// Geometry of a LARGE block for `size` / `align`: the object's offset
    /// from the reservation base, the reservation length, and the in-use
    /// size. `None` if no LARGE block can have this layout (`align >= SEG`,
    /// arithmetic overflow, or a page size above `SPAN`).
    ///
    /// The offset is the header pages rounded up to `align`, so it is below
    /// `SEG / 2 + SPAN <= SEG` for every `align <= SEG / 2`, and the object
    /// start always lies in the reservation's first `SEG` window: `ptr &
    /// !(SEG - 1)` finds the header.
    #[inline]
    pub(crate) fn large_geometry(
        &self,
        size: usize,
        align: usize,
    ) -> Option<(usize, usize, usize)> {
        if align >= SEG || self.hdr_bytes == 0 {
            return None;
        }
        let cls = size.checked_next_multiple_of(LARGE_GRAIN)?;
        let off = self.hdr_bytes.next_multiple_of(align);
        let len = off.checked_add(cls)?.checked_next_multiple_of(self.page)?;
        debug_assert!(off < SEG && off % align == 0);
        Some((off, len, cls))
    }

    /// Allocate a LARGE block: its own `SEG`-aligned reservation of `len`
    /// bytes, all committed, headed by a LARGE header. Returns the object
    /// and its in-use size. On `Err` the heap is unchanged (a refused
    /// cleanup release after a refused commit leaks the reservation and
    /// counts in `os_failures`, as for a segment).
    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_large(
        &self,
        size: usize,
        align: usize,
    ) -> Result<(NonNull<u8>, usize), AllocError> {
        self.check_not_in_source();
        let (off, len, cls) = self.large_geometry(size, align).ok_or(AllocError)?;
        // Room for the table entry first, so nothing can fail for want of
        // it once the reservation exists.
        // SAFETY: a short borrow of the LARGE table.
        unsafe { self.large_table() }
            .try_reserve(1)
            .map_err(|_| AllocError)?;
        let base = self.src().reserve(len, SEG)?;
        debug_assert_eq!(base.as_ptr().addr() % SEG, 0);
        if !self.implicit {
            // SAFETY: the whole fresh reservation; `len` is a page multiple.
            if unsafe { self.src().commit(base, len) }.is_err() {
                // SAFETY: the reservation just made, holding nothing.
                if !unsafe { self.src().release(base, len) } {
                    self.os_failures.add(1);
                    self.os_refused("release");
                }
                return Err(AllocError);
            }
        }
        // Exposed so the free path can reach the header from the object
        // pointer, whatever its provenance.
        let _ = base.as_ptr().expose_provenance();
        let seg = base.as_ptr().cast::<SegmentHeader>();
        // SAFETY: a short borrow of the LARGE table.
        let slot = unsafe { self.large_table() }.len();
        // SAFETY: the reservation is committed (or implicitly so) and
        // nothing else refers to it; the push does not allocate (reserved
        // above); `off + cls <= len`.
        unsafe {
            seg.write(SegmentHeader {
                magic: MAGIC_LARGE,
                empty: false,
                large_freed: false,
                heap: (self as *const Self).cast(),
                heap_id: self.id,
                seq: 0,
                free_spans: 0,
                committed_free: 0,
                queued: 0,
                large_len: len,
                large_size: cls,
                large_slot: slot as u32,
                span: [const {
                    SpanMeta {
                        class: LARGE_CLASS,
                        head_offset: 0,
                        run_spans: 0,
                        idx: 0,
                        live: 0,
                        bump: 0,
                        free_head: 0,
                        next: None,
                        prev: None,
                    }
                }; SPANS],
            });
            self.large_table().push(NonNull::new_unchecked(seg));
            self.committed.add(len);
            self.reserved.add(len);
            if !self.implicit {
                self.commit_calls.add(1);
            }
            self.in_use.add(cls);
            self.requested.add(size);
            Ok((NonNull::new_unchecked(base.as_ptr().add(off)), cls))
        }
    }

    /// The LARGE header of `ptr` and its geometry check: panics (every
    /// build) unless `ptr` is the object of a live LARGE block whose
    /// in-use size and offset match `size` / `align`. Returns the header
    /// and the heap.
    ///
    /// # Safety
    ///
    /// `ptr` was issued by a live `SpanHeap` (small or LARGE) and its
    /// header is still mapped.
    #[inline]
    unsafe fn large_header<'a>(
        ptr: NonNull<u8>,
        size: usize,
        align: usize,
    ) -> (*mut SegmentHeader, &'a Self) {
        let addr = ptr.as_ptr().addr();
        let seg: *mut SegmentHeader = ptr::with_exposed_provenance_mut(addr & !(SEG - 1));
        // SAFETY: `seg` is the header of `ptr`'s segment or reservation
        // (caller), committed for the heap's lifetime; `heap` is its live
        // owner.
        unsafe {
            if (*seg).magic != MAGIC_LARGE {
                debug_assert_eq!(
                    (*seg).magic,
                    MAGIC_SEGMENT,
                    "SpanHeap: pointer not from a SpanHeap"
                );
                large_mismatch("a layout no size class serves, for a block of a size class");
            }
            let heap = &*((*seg).heap as *const Self);
            heap.check_not_in_source();
            if (*seg).large_freed {
                panic!("SpanHeap: deallocate of a LARGE block already freed (double free?)");
            }
            match heap.large_geometry(size, align) {
                Some((off, len, cls)) if cls == (*seg).large_size && addr - seg.addr() == off => {
                    debug_assert_eq!(len, (*seg).large_len);
                }
                _ => large_mismatch("LARGE size or alignment differs"),
            }
            (seg, heap)
        }
    }

    /// Free a LARGE block: release its reservation (one call).
    ///
    /// # Safety
    ///
    /// As for [`free`](Self::free), with `size` / `align` the allocation's
    /// layout, which maps to no size class.
    #[cold]
    #[inline(never)]
    pub(crate) unsafe fn free_large(ptr: NonNull<u8>, size: usize, align: usize) {
        // SAFETY: forwarded (caller). Every check panics before any change.
        unsafe {
            let (seg, heap) = Self::large_header(ptr, size, align);
            // First, as in `free`: the one change a wrong size can overflow.
            heap.requested.sub(size);
            heap.in_use.sub((*seg).large_size);
            // Freed from here on: if the release below is refused (or the
            // source panics) the reservation stays, flagged, and `trim` or
            // the heap's drop releases it later.
            (*seg).large_freed = true;
            if !heap.release_large(seg) {
                heap.os_refused("release");
            }
        }
    }

    /// Resize a LARGE block in place if its new in-use size needs exactly
    /// its current reservation (same length): only the counters change.
    /// Returns the new in-use size, or `None` (the caller moves the block).
    ///
    /// # Safety
    ///
    /// `ptr` is a live LARGE block of this heap with layout `(old, align)`;
    /// `(new, align)` maps to no size class.
    pub(crate) unsafe fn resize_large_in_place(
        &self,
        ptr: NonNull<u8>,
        old: usize,
        new: usize,
        align: usize,
    ) -> Option<usize> {
        self.check_not_in_source();
        // SAFETY: forwarded (caller); checks panic before any change.
        unsafe {
            let (seg, heap) = Self::large_header(ptr, old, align);
            debug_assert!(
                ptr::eq(heap, self),
                "SpanHeap: block resized through another heap"
            );
            let (_, len, cls) = self.large_geometry(new, align)?;
            if len != (*seg).large_len {
                return None;
            }
            // First, as in `free`: the one change a wrong size can overflow.
            self.requested.sub(old);
            self.requested.add(new);
            self.in_use.sub((*seg).large_size);
            self.in_use.add(cls);
            (*seg).large_size = cls;
            Some(cls)
        }
    }

    /// Release the LARGE reservation `seg` (its block is freed): on
    /// success drop it from the table and the counters. On refusal count
    /// it in `os_failures` and return `false`; it stays in the table,
    /// counted, flagged freed (safety clause 7: still reserved).
    ///
    /// # Safety: `seg` is in the LARGE table with `large_freed` set.
    unsafe fn release_large(&self, seg: *mut SegmentHeader) -> bool {
        // SAFETY: `seg` is a live LARGE reservation (caller); after a
        // successful release it is not touched again, and the entry moved
        // into its slot is another live header.
        unsafe {
            debug_assert!((*seg).large_freed);
            let (slot, len) = ((*seg).large_slot as usize, (*seg).large_len);
            let base = NonNull::new_unchecked(seg.cast::<u8>());
            if !self.src().release(base, len) {
                self.os_failures.add(1);
                return false;
            }
            let t = self.large_table();
            t.swap_remove(slot);
            if let Some(moved) = t.get(slot) {
                (*moved.as_ptr()).large_slot = slot as u32;
            }
            self.release_calls.add(1);
            self.committed.sub(len);
            self.reserved.sub(len);
            true
        }
    }

    // ------------------------------------------------------------------
    // Intrusive lists
    // ------------------------------------------------------------------

    /// Link the run head `m` into `nonfull[c]` at the tail, or just ahead
    /// of the tail if that is the class's run cached in place (which
    /// stays last, design §4.2).
    ///
    /// Appending, not pushing at the head, is what keeps a churning class
    /// cheap (design §12): the allocation path serves the head run until it
    /// is full, while a run that regains free objects waits at the back and
    /// collects more frees before the head reaches it. Pushed at the head,
    /// a run that just lost one object of a full run would be filled by the
    /// very next allocation of the class and popped again: a list change,
    /// on a branch taken at random, on both paths for every such free.
    ///
    /// # Safety: `m` is a live run head of class `c` on no list; the list
    /// links of `nonfull[c]` are consistent.
    #[inline]
    unsafe fn push_nonfull(&self, c: usize, m: *mut SpanMeta) {
        let me = NonNull::new(m);
        // SAFETY: `m` and every run on `nonfull[c]` are live span metadata
        // (caller, list invariant).
        unsafe {
            let list = &self.nonfull[c];
            // `tail` is stale while the list is empty.
            let t = match (list.head.get(), list.tail.get()) {
                (Some(_), Some(t)) => t,
                _ => {
                    (*m).prev = None;
                    (*m).next = None;
                    list.head.set(me);
                    list.tail.set(me);
                    return;
                }
            };
            if self.cached[c].get() == Some(t) {
                // Ahead of the run cached in place.
                let t = t.as_ptr();
                let p = (*t).prev;
                (*m).prev = p;
                (*m).next = NonNull::new(t);
                match p {
                    Some(p) => (*p.as_ptr()).next = me,
                    None => list.head.set(me),
                }
                (*t).prev = me;
            } else {
                (*t.as_ptr()).next = me;
                (*m).prev = Some(t);
                (*m).next = None;
                list.tail.set(me);
            }
        }
    }

    /// # Safety: `m` is the head of `nonfull[c]`.
    #[inline]
    unsafe fn pop_nonfull(&self, c: usize, m: *mut SpanMeta) {
        // SAFETY: as in `push_nonfull`.
        unsafe {
            debug_assert!((*m).prev.is_none());
            let next = (*m).next;
            // An emptied list leaves `tail` stale: it is read only while
            // `head` is `Some`.
            if let Some(n) = next {
                (*n.as_ptr()).prev = None;
            }
            (*m).next = None;
            self.nonfull[c].head.set(next);
        }
    }

    /// # Safety: `m` is on `nonfull[c]`.
    unsafe fn unlink_nonfull(&self, c: usize, m: *mut SpanMeta) {
        // SAFETY: as in `push_nonfull`.
        unsafe {
            let (next, prev) = ((*m).next, (*m).prev);
            match prev {
                Some(p) => (*p.as_ptr()).next = next,
                None => self.nonfull[c].head.set(next),
            }
            match next {
                Some(n) => (*n.as_ptr()).prev = prev,
                None => self.nonfull[c].tail.set(prev),
            }
            (*m).next = None;
            (*m).prev = None;
        }
    }

    /// Append a free committed span to the retire FIFO.
    ///
    /// # Safety: `s` is a free committed span of a live segment, not in
    /// the FIFO.
    unsafe fn fifo_push(&self, s: *mut SpanMeta) {
        // SAFETY: live span metadata (caller, list invariant).
        unsafe {
            let (seg, bit) = (seg_of(s), 1u64 << (*s).idx);
            debug_assert!((*seg).queued & bit == 0);
            debug_assert!((*seg).committed_free & bit != 0);
            (*seg).queued |= bit;
            (*s).next = None;
            (*s).prev = self.fifo_tail.get();
            match self.fifo_tail.get() {
                Some(t) => (*t.as_ptr()).next = NonNull::new(s),
                None => self.fifo_head.set(NonNull::new(s)),
            }
        }
        self.fifo_tail.set(NonNull::new(s));
        self.fifo_len.add(1);
    }

    /// # Safety: `s` is in the FIFO.
    unsafe fn fifo_unlink(&self, s: *mut SpanMeta) {
        // SAFETY: as in `fifo_push`.
        unsafe {
            let (seg, bit) = (seg_of(s), 1u64 << (*s).idx);
            debug_assert!((*seg).queued & bit != 0);
            let (next, prev) = ((*s).next, (*s).prev);
            match prev {
                Some(p) => (*p.as_ptr()).next = next,
                None => self.fifo_head.set(next),
            }
            match next {
                Some(n) => (*n.as_ptr()).prev = prev,
                None => self.fifo_tail.set(prev),
            }
            (*s).next = None;
            (*s).prev = None;
            (*seg).queued &= !bit;
        }
        self.fifo_len.sub(1);
    }

    /// Make the empty run headed by `m` (class `c`) its class's cached
    /// run, the youngest one (largest `cache_age`), reset so its next
    /// object is object 0. The run either is on no list, or stays as the
    /// tail of `nonfull[c]` (cached *in place*: no class is reached before
    /// all the runs ahead of it are full, exactly as if it waited off the
    /// list for `new_run`; the allocation that reaches it revives it, see
    /// [`revive`](Self::revive)).
    ///
    /// # Safety: `m` heads a live run of class `c` with `live == 0`, either
    /// on no list (its links `None`) or the tail of `nonfull[c]`; class `c`
    /// has no cached run.
    #[inline]
    unsafe fn cache_push(&self, m: *mut SpanMeta, c: usize) {
        // SAFETY: live span metadata (caller, list invariant).
        unsafe {
            debug_assert!(self.cached[c].get().is_none() && (*m).live == 0);
            debug_assert!((*m).next.is_none());
            (*m).class = FREE_CLASS;
            (*m).bump = 0;
            (*m).free_head = 0;
            let age = self.next_cache_age.get();
            self.next_cache_age.set(age + 1);
            self.cache_age[c].set(age);
            self.cached[c].set(NonNull::new(m));
            self.cached_spans.add((*m).run_spans as usize);
        }
    }

    /// Take class `c`'s cached run `m` out of the cache. The run still
    /// records `FREE_CLASS` and keeps its list position: the caller either
    /// revives or frees it.
    ///
    /// # Safety: `m` is class `c`'s cached run.
    #[inline]
    unsafe fn cache_unlink(&self, m: *mut SpanMeta, c: usize) {
        // SAFETY: as in `cache_push`.
        unsafe {
            debug_assert_eq!(self.cached[c].get(), NonNull::new(m));
            self.cached[c].set(None);
            self.cached_spans.sub((*m).run_spans as usize);
        }
    }

    /// Whether class `c`'s cached run `m` is cached in place (the tail of
    /// `nonfull[c]`) rather than on no list.
    ///
    /// # Safety: `m` is class `c`'s cached run.
    #[inline]
    unsafe fn cached_in_place(&self, m: *mut SpanMeta, c: usize) -> bool {
        // SAFETY: live span metadata (caller).
        unsafe { (*m).prev.is_some() || self.nonfull[c].head.get() == NonNull::new(m) }
    }

    /// Take class `c`'s cached run `m` out of the cache and off
    /// `nonfull[c]` if it was cached in place, to free its spans
    /// (eviction, `trim`). Placement is unaffected: a run cached in place
    /// is the tail of its list, the last run that class would reach.
    ///
    /// # Safety: `m` is class `c`'s cached run.
    unsafe fn uncache_off_list(&self, m: *mut SpanMeta, c: usize) {
        // SAFETY: as in `cache_unlink`; `m` is on `nonfull[c]` if cached
        // in place.
        unsafe {
            if self.cached_in_place(m, c) {
                self.unlink_nonfull(c, m);
            }
            self.cache_unlink(m, c);
        }
    }

    /// The allocation path just took the first object of run `m` (class
    /// `c`, now `live == 1`): if `m` was cached in place, it is in use
    /// again, so take it out of the cache. Its bump cursor and free list
    /// were reset when it was cached.
    ///
    /// # Safety: `m` heads a live run of class `c` on `nonfull[c]` (or just
    /// popped from it).
    #[cold]
    #[inline(never)]
    unsafe fn revive(&self, m: *mut SpanMeta, c: usize) {
        // SAFETY: live span metadata (caller).
        unsafe {
            debug_assert_eq!((*m).class, FREE_CLASS);
            self.cache_unlink(m, c);
            (*m).class = c as u8;
        }
    }

    /// The oldest cached run (smallest `cache_age`) and its class: the
    /// next to evict. O(classes); called only by the keep pass and `trim`.
    #[cold]
    fn oldest_cached(&self) -> Option<(NonNull<SpanMeta>, usize)> {
        let mut best: Option<(u64, NonNull<SpanMeta>, usize)> = None;
        for (c, (slot, age)) in self.cached.iter().zip(&self.cache_age).enumerate() {
            if let Some(m) = slot.get() {
                if best.is_none_or(|(a, _, _)| age.get() < a) {
                    best = Some((age.get(), m, c));
                }
            }
        }
        best.map(|(_, m, c)| (m, c))
    }

    // ------------------------------------------------------------------
    // Span reuse (design §4.1)
    // ------------------------------------------------------------------

    /// Create a run for class `c` and put it on `nonfull[c]`. Heap state is
    /// unchanged on `Err`.
    #[cold]
    #[inline(never)]
    fn new_run(&self, c: usize) -> Result<NonNull<SpanMeta>, AllocError> {
        // 0. The class's cached empty run: no search, no syscall. (A run
        // cached in place is on `nonfull[c]`, which is empty here, so
        // this one is on no list; it was reset when it was cached.)
        if let Some(m) = self.cached[c].get() {
            let m = m.as_ptr();
            // SAFETY: a cached run heads a live, empty run of class `c`.
            unsafe {
                debug_assert!((*m).next.is_none() && (*m).prev.is_none());
                self.cache_unlink(m, c);
                (*m).class = c as u8;
                self.push_nonfull(c, m);
                return Ok(NonNull::new_unchecked(m));
            }
        }
        if self.hdr_bytes == 0 {
            return Err(AllocError);
        }
        let k = RUN_SPANS[c] as usize;
        // (1) the first segment, in creation order, with `k` committed free
        // spans, else (2) the first with `k` free spans. Up to
        // `LINEAR_SCAN_MAX` segments a scan of the table finds them; above
        // that, the lowest set bits of the search index (design §4.1, note
        // 32), which are the entries the scan would pick. Test builds always
        // take both and compare them.
        // SAFETY: the table holds live segments only.
        unsafe { self.debug_check_table() };
        // SAFETY: short borrows of the index and the table; nothing else
        // borrows them here.
        let (committed, free) = unsafe {
            let (ci, fi) = if !cfg!(test) && self.table().len() <= LINEAR_SCAN_MAX {
                self.linear_scan(k)
            } else {
                self.refresh_fits();
                let f = self.fits();
                let ci = f.first(fit::COMMITTED, k);
                let fi = if ci.is_none() {
                    f.first(fit::FREE, k)
                } else {
                    None
                };
                #[cfg(test)]
                assert_eq!(
                    (ci, fi),
                    self.linear_scan(k),
                    "SpanHeap: run search index differs from the linear scan (k {k})"
                );
                (ci, fi)
            };
            let t = self.table();
            let pick = |i: Option<usize>, mask: fn(&SegEntry) -> u64| {
                i.map(|i| {
                    let e = &t[i];
                    let j = first_fit(mask(e), k)
                        .expect("SpanHeap: run search picked a segment without the run");
                    (e.seg.as_ptr(), j)
                })
            };
            (pick(ci, |e| e.free & e.cfree), pick(fi, |e| e.free))
        };
        // SAFETY: the table holds live segments only.
        unsafe {
            // 1. Already committed free spans: no syscall.
            if let Some((seg, j)) = committed {
                return Ok(self.take_run(seg, j, k, c));
            }
            // 2. Free spans: commit them (plus commit-ahead).
            if let Some((seg, j)) = free {
                let n = self.commit_for_run(seg, (*seg).free_spans, j, k)?;
                if !self.implicit {
                    self.commit_calls.add(1);
                }
                return Ok(self.carve(seg, j, k, n, c));
            }
            // 3. A new segment.
            self.new_segment_run(c, k)
        }
    }

    /// The segment table.
    ///
    /// # Safety: no other reference into the table is live, and the
    /// returned one is dropped before the next call (in particular, it is
    /// never held across a `PageSource` call).
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn table(&self) -> &mut Vec<SegEntry> {
        // SAFETY: exclusive by the caller's contract; `HeapInner` is not
        // `Sync`.
        unsafe { &mut *self.segs.get() }
    }

    /// The run search index.
    ///
    /// # Safety: as for [`table`](Self::table).
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn fits(&self) -> &mut FitIndex {
        // SAFETY: exclusive by the caller's contract; `HeapInner` is not
        // `Sync`.
        unsafe { &mut *self.fits.get() }
    }

    /// Bring the search index up to date: recompute the run lengths of
    /// every entry `sync` marked dirty and flip the bits that changed.
    /// O(segments / 64) plus the dirty entries; entries changed several
    /// times since the last search (the take and the retire of a run, or a
    /// decommit pass) are recomputed once.
    ///
    /// # Safety: as for [`table`](Self::table) and [`fits`](Self::fits).
    #[inline]
    unsafe fn refresh_fits(&self) {
        // SAFETY: short borrows of the index and the table (caller); they
        // are distinct cells.
        unsafe {
            let f = self.fits();
            let t = self.table();
            for w in 0..f.dirty_words() {
                let mut d = f.take_dirty(w);
                while d != 0 {
                    let i = w * 64 + d.trailing_zeros() as usize;
                    d &= d - 1;
                    let e = &mut t[i];
                    let new = fit::lens(e.free, e.cfree);
                    if new != e.lens {
                        f.update(i, e.lens, new);
                        e.lens = new;
                    }
                }
            }
        }
    }

    /// The run search as a scan of the table in creation order (design
    /// §4.1): the index of the first entry with `k` committed free spans,
    /// else of the first with `k` free spans. Used up to `LINEAR_SCAN_MAX`
    /// segments, and in test builds as the reference for the index.
    ///
    /// # Safety: as for [`table`](Self::table).
    unsafe fn linear_scan(&self, k: usize) -> (Option<usize>, Option<usize>) {
        let (mut committed, mut free) = (None, None);
        // SAFETY: a short borrow of the table (caller).
        for (i, e) in unsafe { self.table() }.iter().enumerate() {
            if first_fit(e.free & e.cfree, k).is_some() {
                committed = Some(i);
                break;
            }
            if free.is_none() && first_fit(e.free, k).is_some() {
                free = Some(i);
            }
        }
        (committed, if committed.is_none() { free } else { None })
    }

    /// Copy `seg`'s span bitmaps into its segment-table entry and mark the
    /// entry dirty in the search index. Called after every change to
    /// `free_spans` / `committed_free`.
    ///
    /// # Safety: `seg` is live and in the table.
    #[inline]
    unsafe fn sync(&self, seg: *mut SegmentHeader) {
        // SAFETY: `seg` is live and in the table (caller); short borrows
        // of the table and the index.
        unsafe {
            let i = self.seg_index(seg);
            let e = &mut self.table()[i];
            e.free = (*seg).free_spans;
            e.cfree = (*seg).committed_free;
            // The search refreshes the entry's run lengths (`refresh_fits`).
            self.fits().mark(i);
        }
    }

    /// Index of `seg`'s entry in the segment table: a binary search on
    /// `seq` (the table is sorted by it), O(log segments).
    ///
    /// # Safety: `seg` is live and in the table.
    #[inline]
    unsafe fn seg_index(&self, seg: *mut SegmentHeader) -> usize {
        // SAFETY: `seg` is live (caller); a short borrow of the table.
        unsafe {
            let seq = (*seg).seq;
            let t = self.table();
            match t.binary_search_by_key(&seq, |e| e.seq) {
                Ok(i) => {
                    debug_assert_eq!(t[i].seg.as_ptr(), seg);
                    i
                }
                Err(_) => unreachable!("SpanHeap: segment not in its table"),
            }
        }
    }

    /// Debug builds: the table is sorted by `seq` and every entry matches
    /// its segment header (`seq` and both bitmaps). The run search reads
    /// every entry, so a stale one anywhere, not only the chosen one,
    /// would change placement.
    ///
    /// # Safety: the table holds live segments only.
    #[inline]
    unsafe fn debug_check_table(&self) {
        // SAFETY: table segments are live (caller); a short borrow of the
        // table.
        #[cfg(debug_assertions)]
        unsafe {
            let t = self.table();
            for (i, e) in t.iter().enumerate() {
                let seg = e.seg.as_ptr();
                assert!(
                    (*seg).seq == e.seq
                        && (i == 0 || t[i - 1].seq < e.seq)
                        && e.free == (*seg).free_spans
                        && e.cfree == (*seg).committed_free
                        && (self.fits().is_dirty(i) || e.lens == fit::lens(e.free, e.cfree)),
                    "SpanHeap: segment table out of sync (index {i}, seq {})",
                    e.seq
                );
            }
            assert!(
                self.fits().matches(t.iter().map(|e| e.lens)),
                "SpanHeap: run search index out of sync with the segment table"
            );
        }
    }

    /// How many spans from `j` to commit for a `k`-span run: `k`, or in
    /// explicit-commit mode up to the end of the free range starting at
    /// `j` (in `free_spans`), capped at `commit_ahead_spans` in total.
    fn commit_len(&self, free_spans: u64, j: usize, k: usize) -> usize {
        if self.implicit {
            return k;
        }
        let avail = (free_spans >> j).trailing_ones() as usize;
        k.max(avail.min(self.cfg.commit_ahead_spans))
    }

    /// Commit the spans for a `k`-span run at span `j` of `seg` (with
    /// commit-ahead over the free range in `free_spans`) and return how
    /// many spans from `j` are now committed. If the ahead commit is
    /// refused, retry with exactly `k` spans. On `Err` nothing changed.
    /// Does not read the header, so it also serves a fresh reservation.
    /// On `Ok` with an explicit-commit source exactly one `commit` call
    /// succeeded; the caller counts it once the allocation can no longer
    /// fail (or panic in the source), so a failed allocation counts none.
    ///
    /// # Safety: `seg` is a live reservation, `free_spans` its free-span
    /// bitmap, and spans `j .. j + k` are free.
    unsafe fn commit_for_run(
        &self,
        seg: *mut SegmentHeader,
        free_spans: u64,
        j: usize,
        k: usize,
    ) -> Result<usize, AllocError> {
        let n = self.commit_len(free_spans, j, k);
        if self.implicit {
            return Ok(n);
        }
        // SAFETY: spans `j .. j + n` are free, inside the reservation, and
        // `SPAN` is a multiple of the page size (`hdr_bytes != 0`).
        let base = unsafe { NonNull::new_unchecked(span_base(seg, j)) };
        let n = if unsafe { self.src().commit(base, n * SPAN) }.is_ok() {
            n
        } else if n > k && unsafe { self.src().commit(base, k * SPAN) }.is_ok() {
            k
        } else {
            return Err(AllocError);
        };
        Ok(n)
    }

    /// Account spans `j .. j + n` of `seg` as committed (the first `k`
    /// become the run, the rest prefetched) and build the run.
    ///
    /// # Safety: `seg` is live, spans `j .. j + n` free and now committed.
    unsafe fn carve(
        &self,
        seg: *mut SegmentHeader,
        j: usize,
        k: usize,
        n: usize,
        c: usize,
    ) -> NonNull<SpanMeta> {
        // SAFETY: `seg` is live (caller).
        unsafe {
            let fresh = (range_mask(j, n) & !(*seg).committed_free).count_ones() as usize;
            self.committed.add(fresh * SPAN);
            if (*seg).empty {
                (*seg).empty = false;
                self.empty_segments.sub(1);
            }
            // Prefetched spans: committed and free, but not in the FIFO.
            (*seg).committed_free |= range_mask(j + k, n - k);
            self.take_run(seg, j, k, c)
        }
    }

    /// Turn free committed spans `j .. j + k` of `seg` into a class-`c`
    /// run on `nonfull[c]`.
    ///
    /// # Safety: `seg` is live and in the segment table; spans `j .. j + k`
    /// are free and committed (or about to be counted so by the caller).
    unsafe fn take_run(
        &self,
        seg: *mut SegmentHeader,
        j: usize,
        k: usize,
        c: usize,
    ) -> NonNull<SpanMeta> {
        // SAFETY: `seg` is live and `j + k <= SPANS` (first-fit result).
        unsafe {
            let mask = range_mask(j, k);
            let mut q = (*seg).queued & mask;
            while q != 0 {
                let i = q.trailing_zeros() as usize;
                q &= q - 1;
                self.fifo_unlink(meta(seg, i));
            }
            for i in j..j + k {
                let s = meta(seg, i);
                (*s).class = c as u8;
                (*s).head_offset = (i - j) as u8;
            }
            #[cfg(test)]
            self.runs_built.add(1);
            (*seg).free_spans &= !mask;
            (*seg).committed_free &= !mask;
            self.sync(seg);
            let m = meta(seg, j);
            (*m).run_spans = k as u8;
            (*m).live = 0;
            (*m).bump = 0;
            (*m).free_head = 0;
            self.push_nonfull(c, m);
            NonNull::new_unchecked(m)
        }
    }

    /// Reserve a segment and build the first run in it. On `Err` the heap
    /// is unchanged (unless the OS also refuses the cleanup release; then
    /// the reservation leaks and `os_failures` counts it).
    #[cold]
    fn new_segment_run(&self, c: usize, k: usize) -> Result<NonNull<SpanMeta>, AllocError> {
        // Room for the table entry first, so nothing below can fail after
        // the segment is reserved for want of it.
        // SAFETY: a short borrow of the table.
        unsafe { self.table() }
            .try_reserve(1)
            .map_err(|_| AllocError)?;
        // SAFETY: a short borrow of the table.
        let n = unsafe { self.table() }.len();
        // SAFETY: a short borrow of the index.
        unsafe { self.fits() }
            .try_reserve(n + 1)
            .map_err(|_| AllocError)?;
        let base = self.src().reserve(SEG, SEG)?;
        debug_assert_eq!(base.as_ptr().addr() % SEG, 0);
        let seg = base.as_ptr().cast::<SegmentHeader>();
        let fail = |this: &Self| {
            // SAFETY: the reservation just made, holding nothing.
            if !unsafe { this.src().release(base, SEG) } {
                this.os_failures.add(1);
                self.os_refused("release");
            }
            Err(AllocError)
        };
        if !self.implicit {
            // SAFETY: a page-rounded prefix of the fresh reservation.
            if unsafe { self.src().commit(base, self.hdr_bytes) }.is_err() {
                return fail(self);
            }
        }
        // SAFETY: the fresh reservation; every data span is free.
        let n = match unsafe { self.commit_for_run(seg, DATA_MASK, 1, k) } {
            Ok(n) => n,
            Err(_) => return fail(self),
        };
        // Exposed so `free` / `owner_id` can reach the header from object
        // pointers with narrower provenance.
        let _ = base.as_ptr().expose_provenance();
        if self.cfg.no_huge_pages {
            // SAFETY: the whole live reservation.
            unsafe { self.src().advise(base, SEG, PageHint::NoHugePages) };
        }
        // Larger than every `seq` in the table, so the push keeps it sorted.
        let seq = self.next_seq.get();
        self.next_seq.set(seq + 1);
        // SAFETY: the header pages are committed and writable; nothing else
        // refers to this memory yet.
        unsafe {
            seg.write(SegmentHeader {
                magic: MAGIC_SEGMENT,
                empty: false,
                large_freed: false,
                heap: (self as *const Self).cast(),
                heap_id: self.id,
                seq,
                free_spans: DATA_MASK,
                committed_free: 0,
                queued: 0,
                large_len: 0,
                large_size: 0,
                large_slot: 0,
                span: [const {
                    SpanMeta {
                        class: FREE_CLASS,
                        head_offset: 0,
                        run_spans: 0,
                        idx: 0,
                        live: 0,
                        bump: 0,
                        free_head: 0,
                        next: None,
                        prev: None,
                    }
                }; SPANS],
            });
            for i in 0..SPANS {
                (*meta(seg, i)).idx = i as u8;
            }
            // Capacity reserved above: this push does not allocate.
            self.table().push(SegEntry {
                seg: NonNull::new_unchecked(seg),
                seq,
                free: DATA_MASK,
                cfree: 0,
                lens: fit::lens(DATA_MASK, 0),
            });
            // Capacity reserved above: this does not allocate either.
            let n = self.table().len();
            self.fits().push(n - 1, fit::lens(DATA_MASK, 0));
        }
        self.segments.add(1);
        self.reserved.add(SEG);
        self.committed.add(self.hdr_bytes);
        if !self.implicit {
            // The header and the run, counted only now: a panic in
            // `advise` above must not leave them counted.
            self.commit_calls.add(2);
        }
        // SAFETY: the segment is live and linked; spans 1 .. 1 + n are
        // free and committed.
        Ok(unsafe { self.carve(seg, 1, k, n, c) })
    }

    // ------------------------------------------------------------------
    // Retire and release (design §4.2)
    // ------------------------------------------------------------------

    /// The run headed by `m` (class `c`) just lost its last object. If the
    /// class has no cached run, `m` becomes it; otherwise its spans are
    /// freed and queued in the retire FIFO. Then the keep budget applies.
    ///
    /// A run that becomes the cached run while it is the tail of
    /// `nonfull[c]` stays there (cached in place): every run ahead of it
    /// is allocated from first, exactly as when it waited off the list for
    /// `new_run`, so placement is the same, and an object that keeps being
    /// allocated and freed alone in its class makes no list change at all.
    ///
    /// # Safety: `m` heads a live run with `live == 0`; `was_full` says
    /// whether it was full before the last free (then it is not on
    /// `nonfull[c]`).
    #[cold]
    #[inline(never)]
    unsafe fn retire_run(&self, m: *mut SpanMeta, c: usize, was_full: bool) {
        // SAFETY: `m` is live span metadata of a live segment (caller).
        unsafe {
            if self.cached[c].get().is_none() {
                // A run that was full is on no list (its `next` is `None`).
                if (*m).next.is_some() {
                    self.unlink_nonfull(c, m);
                }
                self.cache_push(m, c);
            } else {
                self.retire_to_fifo(m, c, was_full);
            }
        }
        // A bulk-free guard defers the budget to its end (design §4.3).
        if self.bulk_depth.get() == 0 && self.held() > self.cfg.keep_committed_spans {
            self.enforce_keep();
        }
    }

    /// The `retire_run` case where class `c` already has a cached run:
    /// free `m`'s spans and queue them in the retire FIFO. Kept out of
    /// line so the caching case stays a small leaf.
    ///
    /// # Safety: as for `retire_run`.
    #[cold]
    #[inline(never)]
    unsafe fn retire_to_fifo(&self, m: *mut SpanMeta, c: usize, was_full: bool) {
        // SAFETY: `m` is live span metadata of a live segment (caller).
        unsafe {
            if !was_full {
                self.unlink_nonfull(c, m);
            }
            let (seg, h, k) = self.free_run_spans(m);
            for i in h..h + k {
                self.fifo_push(meta(seg, i));
            }
            self.sync(seg);
        }
    }

    // ------------------------------------------------------------------
    // Bulk free and trim (design §4.3)
    // ------------------------------------------------------------------

    /// Start a bulk-free scope (one more active guard).
    pub(crate) fn begin_bulk(&self) {
        self.check_not_in_source();
        self.bulk_depth.set(self.bulk_depth.get() + 1);
    }

    /// End a bulk-free scope; when the last one ends, apply the keep budget
    /// once (queued spans per segment, merged by address, then cached runs
    /// only if still over the target). Costs one branch when nothing was
    /// retired beyond the budget.
    pub(crate) fn end_bulk(&self) {
        let d = self.bulk_depth.get();
        debug_assert!(d > 0);
        // Decremented first, so a panic in the pass leaves the heap out of
        // bulk mode.
        self.bulk_depth.set(d - 1);
        if d == 1 {
            self.enforce_keep();
        }
    }

    /// Return every free committed span (design §4.3, `trim`), ignoring the
    /// keep budget: evict every cached run, then in segment creation order
    /// decommit each segment's committed free spans (queued, cached,
    /// prefetched or left by a refused decommit) in address order, one
    /// call per maximal contiguous range; release fully decommitted
    /// segments beyond `keep_empty_segments`; retry the release of LARGE
    /// reservations whose release was refused. Afterwards only spans of
    /// live runs, header pages, live LARGE blocks and refused ranges stay
    /// committed. Every refusal is counted; the debug assertion for them
    /// fires once, after the whole pass.
    pub(crate) fn trim(&self) {
        self.check_not_in_source();
        let mut refused = false;
        // SAFETY: cached runs, table segments, queued spans and LARGE
        // entries are live; table borrows are short and never span a
        // `PageSource` call.
        unsafe {
            // 1. Cached runs become committed free spans (no call yet).
            while let Some((m, c)) = self.oldest_cached() {
                let m = m.as_ptr();
                self.uncache_off_list(m, c);
                let (seg, _, _) = self.free_run_spans(m);
                self.sync(seg);
            }
            // 2. Every segment, in creation order.
            let mut i = 0;
            // (`map` copies the pointer out: no table borrow outlives the
            // condition.)
            while let Some(seg) = self.table().get(i).map(|e| e.seg.as_ptr()) {
                let mut cf = (*seg).committed_free;
                while cf != 0 {
                    let lo = cf.trailing_zeros() as usize;
                    let n = (cf >> lo).trailing_ones() as usize;
                    let mask = range_mask(lo, n);
                    cf &= !mask;
                    let mut q = (*seg).queued & mask;
                    while q != 0 {
                        let s = q.trailing_zeros() as usize;
                        q &= q - 1;
                        self.fifo_unlink(meta(seg, s));
                    }
                    refused |= !self.decommit_range_quiet(seg, lo, n);
                }
                if (*seg).free_spans == DATA_MASK && (*seg).committed_free == 0 {
                    if !(*seg).empty {
                        (*seg).empty = true;
                        self.empty_segments.add(1);
                    }
                    if self.empty_segments.get() > self.cfg.keep_empty_segments {
                        if self.release_segment_quiet(seg) {
                            // The next segment moved into slot `i`.
                            continue;
                        }
                        refused = true;
                    }
                }
                i += 1;
            }
            // 3. LARGE reservations whose release was refused.
            let mut j = 0;
            while let Some(seg) = self.large_table().get(j).map(|s| s.as_ptr()) {
                if (*seg).large_freed {
                    if self.release_large(seg) {
                        // The last entry moved into slot `j`.
                        continue;
                    }
                    refused = true;
                }
                j += 1;
            }
        }
        if refused {
            self.os_refused("decommit or release");
        }
    }

    /// Return the spans of the empty run headed by `m` (on no list) to the
    /// segment as free and committed, not yet queued. If that leaves the
    /// segment unused, queue its other committed free spans (prefetched, or
    /// left by a refused decommit), so the keep budget can return them and
    /// the segment can be released. The caller queues or decommits the
    /// run's own spans and then calls `sync`.
    ///
    /// # Safety: `m` heads a live run with `live == 0`, on no list.
    unsafe fn free_run_spans(&self, m: *mut SpanMeta) -> (*mut SegmentHeader, usize, usize) {
        // SAFETY: `m` is live span metadata of a live segment (caller).
        unsafe {
            let seg = seg_of(m);
            let (h, k) = ((*m).idx as usize, (*m).run_spans as usize);
            for i in h..h + k {
                let s = meta(seg, i);
                (*s).class = FREE_CLASS;
                (*s).head_offset = 0;
            }
            let mask = range_mask(h, k);
            (*seg).free_spans |= mask;
            if (*seg).free_spans == DATA_MASK {
                let mut pre = (*seg).committed_free & !(*seg).queued;
                while pre != 0 {
                    let i = pre.trailing_zeros() as usize;
                    pre &= pre - 1;
                    self.fifo_push(meta(seg, i));
                }
            }
            (*seg).committed_free |= mask;
            (seg, h, k)
        }
    }

    /// Committed free spans the keep budget governs: queued in the FIFO or
    /// held by cached runs.
    #[inline]
    fn held(&self) -> usize {
        self.fifo_len.get() + self.cached_spans.get()
    }

    /// The keep budget (design §4.2). Once more than `keep_committed_spans`
    /// spans are held, decommit down to `keep_committed_spans / 2`:
    ///
    /// 1. queued spans first: take the segment of the oldest queued span
    ///    and decommit its queued spans in address order, one call per
    ///    contiguous range, until the target is reached or the segment has
    ///    none left; repeat with the next oldest;
    /// 2. only once nothing is queued, cached runs, oldest cached first:
    ///    each is [evicted](Self::evict) into queued spans, which step 1
    ///    then decommits (merged with any adjacent queued span of its
    ///    segment).
    ///
    /// So a burst that retires many runs in one class pays for itself out
    /// of its own retired spans, and the other classes keep their cached
    /// runs (and skip the next `new_run`) unless the queued spans alone
    /// cannot bring the heap down to the target. Cached runs still count
    /// toward `held`, so the bound on committed free memory is the same.
    ///
    /// Stopping at half the budget makes one pass return many spans, so
    /// adjacent ones share a call instead of each retire paying its own.
    ///
    /// The pass ends even when the source refuses: every queued step takes
    /// at least one span off the FIFO (a refused span stays committed-free,
    /// unqueued), and every eviction takes a run out of the cache, which
    /// the pass never refills.
    #[cold]
    #[inline(never)]
    fn enforce_keep(&self) {
        let keep = self.cfg.keep_committed_spans;
        if self.held() <= keep {
            return;
        }
        let target = keep / 2;
        while self.held() > target {
            // SAFETY: cached runs and FIFO members belong to live segments.
            unsafe {
                if let Some(s) = self.fifo_head.get() {
                    self.decommit_queued(seg_of(s.as_ptr()), self.held() - target);
                } else if let Some((m, c)) = self.oldest_cached() {
                    self.evict(m.as_ptr(), c);
                } else {
                    break;
                }
            }
        }
    }

    /// Evict the cached run `m`: free its spans and queue them (after any
    /// spans of its segment that [`free_run_spans`](Self::free_run_spans)
    /// queues because the segment became unused). `held` is unchanged, or
    /// grows by those extra spans (each segment empties at most once per
    /// pass, so the pass still ends); the caller's queued pass then
    /// decommits them in address order, so the run and adjacent queued
    /// spans of its segment share a call.
    ///
    /// # Safety: `m` is class `c`'s cached run.
    unsafe fn evict(&self, m: *mut SpanMeta, c: usize) {
        // SAFETY: `m` heads a live, empty, cached run (caller).
        unsafe {
            self.uncache_off_list(m, c);
            // May queue the segment's prefetched spans.
            let (seg, h, k) = self.free_run_spans(m);
            for i in h..h + k {
                self.fifo_push(meta(seg, i));
            }
            self.sync(seg);
        }
    }

    /// Decommit up to `need` queued spans of `seg`, lowest address first,
    /// one call per contiguous range.
    ///
    /// # Safety: `seg` is live and has a queued span; `need >= 1`.
    unsafe fn decommit_queued(&self, seg: *mut SegmentHeader, mut need: usize) {
        // SAFETY: `seg` is live (caller); queued spans are its free,
        // committed spans.
        unsafe {
            let mut q = (*seg).queued;
            debug_assert!(q != 0);
            while need > 0 && q != 0 {
                let lo = q.trailing_zeros() as usize;
                let len = (q >> lo).trailing_ones() as usize;
                let n = len.min(need);
                for i in lo..lo + n {
                    self.fifo_unlink(meta(seg, i));
                }
                q &= !range_mask(lo, len);
                need -= n;
                self.decommit_range(seg, lo, n);
            }
            self.maybe_release(seg);
        }
    }

    /// Decommit spans `lo .. lo + n` of `seg` (free, committed, not
    /// queued) in one call. If the source refuses, they stay committed-free
    /// (like prefetched spans: reusable without a commit) and count toward
    /// `committed`.
    ///
    /// # Safety: `seg` is live; the spans are free, committed and not
    /// queued; `n >= 1`.
    unsafe fn decommit_range(&self, seg: *mut SegmentHeader, lo: usize, n: usize) {
        // SAFETY: forwarded (caller).
        if !unsafe { self.decommit_range_quiet(seg, lo, n) } {
            self.os_refused("decommit");
        }
    }

    /// [`decommit_range`](Self::decommit_range) without the debug
    /// assertion on refusal (still counted): returns whether it succeeded.
    ///
    /// # Safety: as for `decommit_range`.
    unsafe fn decommit_range_quiet(&self, seg: *mut SegmentHeader, lo: usize, n: usize) -> bool {
        // SAFETY: the range lies in the live reservation (caller), and
        // `SPAN` is a multiple of the page size.
        unsafe {
            let base = NonNull::new_unchecked(span_base(seg, lo));
            if self.src().decommit(base, n * SPAN) {
                self.decommit_calls.add(1);
                self.committed.sub(n * SPAN);
                (*seg).committed_free &= !range_mask(lo, n);
                self.sync(seg);
                true
            } else {
                self.os_failures.add(1);
                false
            }
        }
    }

    /// If `seg` has become empty (all data spans free and decommitted),
    /// count it, and release it if more than `keep_empty_segments` are.
    ///
    /// # Safety: `seg` is live.
    unsafe fn maybe_release(&self, seg: *mut SegmentHeader) {
        // SAFETY: `seg` is live (caller).
        unsafe {
            if (*seg).empty || (*seg).free_spans != DATA_MASK || (*seg).committed_free != 0 {
                return;
            }
            (*seg).empty = true;
            self.empty_segments.add(1);
            if self.empty_segments.get() > self.cfg.keep_empty_segments {
                self.release_segment(seg);
            }
        }
    }

    /// Release an empty segment. On refusal it stays linked, empty and
    /// counted.
    ///
    /// # Safety: `seg` is live, linked and holds no run.
    unsafe fn release_segment(&self, seg: *mut SegmentHeader) {
        // SAFETY: forwarded (caller).
        if !unsafe { self.release_segment_quiet(seg) } {
            self.os_refused("release");
        }
    }

    /// [`release_segment`](Self::release_segment) without the debug
    /// assertion on refusal (still counted): returns whether it succeeded.
    ///
    /// # Safety: as for `release_segment`.
    unsafe fn release_segment_quiet(&self, seg: *mut SegmentHeader) -> bool {
        // SAFETY: `seg` is live and linked (caller); after `release` it is
        // not touched again.
        unsafe {
            // Found before the release: the header is gone after it.
            let i = self.seg_index(seg);
            let base = NonNull::new_unchecked(seg.cast::<u8>());
            if !self.src().release(base, SEG) {
                self.os_failures.add(1);
                return false;
            }
            // Keep creation order: the later entries shift down one (a
            // contiguous move); their `seq`, and so every header, is
            // unchanged.
            let n = self.table().len();
            self.table().remove(i);
            // The index shifts the same way: O(segments / 64) word moves.
            self.fits().remove(i, n);
        }
        self.release_calls.add(1);
        self.segments.sub(1);
        self.reserved.sub(SEG);
        self.committed.sub(self.hdr_bytes);
        self.empty_segments.sub(1);
        true
    }
}

impl<P: PageSource> Drop for HeapInner<P> {
    /// Release every segment and LARGE reservation (live objects included:
    /// see `SpanHeap`'s drop contract).
    fn drop(&mut self) {
        let mut refused = false;
        for seg in core::mem::take(self.large.get_mut()) {
            // SAFETY: LARGE reservations are live; each is released once
            // and not touched after (its length is read first).
            unsafe {
                let len = (*seg.as_ptr()).large_len;
                if self.src().release(seg.cast(), len) {
                    self.release_calls.add(1);
                } else {
                    self.os_failures.add(1);
                    refused = true;
                }
            }
        }
        let segs = core::mem::take(self.segs.get_mut());
        for e in segs {
            // SAFETY: table segments are live; each is released once and
            // not touched after.
            unsafe {
                if self.src().release(e.seg.cast(), SEG) {
                    self.release_calls.add(1);
                } else {
                    self.os_failures.add(1);
                    refused = true;
                }
            }
        }
        // Reported once every segment has been tried, so a debug assertion
        // on one refusal does not leak the segments after it.
        if refused {
            self.os_refused("release");
        }
    }
}
