//! `HeapInner`: the state behind a `SpanHeap` handle, the small/medium hot
//! path (design §3.3) and the span policy (design §4.1, §4.2).
//!
//! All state is in `Cell`s or in segment headers reached through raw
//! pointers, so no `&mut` is ever held across a call into the
//! `PageSource` (which is user code).

use alloc::vec::Vec;
use core::cell::{Cell, UnsafeCell};
use core::ptr::{self, NonNull};

use forge_alloc_core::{AllocError, PageHint, PageSource};

use super::class::{object_index, CAPACITY, CLASS_SIZE, NUM_CLASSES, RUN_SPANS};
use super::segment::{
    first_fit, meta, range_mask, run_base, seg_of, span_base, SegmentHeader, SpanMeta, DATA_MASK,
    FLAG_CACHED, FREE_CLASS, MAGIC_SEGMENT, SEG, SPAN, SPANS, SPAN_SHIFT,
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

/// A segment-table entry: the segment and a copy of its `free_spans` /
/// `committed_free` bitmaps (kept equal to the header's by
/// [`HeapInner::sync`]), so the run search scans one dense array instead
/// of loading headers 4 MiB apart.
#[derive(Clone, Copy)]
struct SegEntry {
    seg: NonNull<SegmentHeader>,
    free: u64,
    cfree: u64,
}

/// Report an OS refusal (`decommit` / `release` returned `false`): a debug
/// assertion, skipped while the thread is already unwinding (a second
/// panic would abort). Called only after the heap's bookkeeping is
/// consistent again.
#[cold]
fn os_refused(what: &str) {
    #[cfg(feature = "std")]
    if std::thread::panicking() {
        return;
    }
    debug_assert!(false, "SpanHeap: the page source refused a {what}");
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

pub(crate) struct HeapInner<P: PageSource> {
    /// Per-class list of runs with a free object; the head is allocated from.
    nonfull: [Cell<Option<NonNull<SpanMeta>>>; NUM_CLASSES],
    in_use: Counter,
    requested: Counter,
    pages: P,
    /// Set while a `PageSource` method runs (debug builds). A source that
    /// re-enters this heap breaks `PageSource` safety clause 6; the entry
    /// points check this flag and panic instead of corrupting the heap.
    #[cfg(debug_assertions)]
    in_source: Cell<bool>,
    /// `pages.commit_is_implicit()`, cached (constant by contract).
    implicit: bool,
    /// Committed bytes at the start of each segment for its header (page
    /// rounded); 0 if the page size exceeds `SPAN`, which makes every
    /// allocation fail.
    hdr_bytes: usize,
    cfg: SpanHeapConfig,
    pub(crate) id: u64,
    /// The segment table: every live segment, in creation order, with a
    /// copy of its span bitmaps (see [`SegEntry`]). Accessed only through
    /// short borrows that never span a `PageSource` call or another borrow.
    segs: UnsafeCell<Vec<SegEntry>>,
    /// Retire FIFO (design §4.2): free committed spans, oldest first.
    fifo_head: Cell<Option<NonNull<SpanMeta>>>,
    fifo_tail: Cell<Option<NonNull<SpanMeta>>>,
    fifo_len: Counter,
    /// Per class, the cached empty run (design §4.2): kept whole when its
    /// last object is freed, reused by the next `new_run` of the class.
    cached: [Cell<Option<NonNull<SpanMeta>>>; NUM_CLASSES],
    /// Every cached run, oldest first (eviction order), linked through the
    /// run heads' `next` / `prev`.
    cache_head: Cell<Option<NonNull<SpanMeta>>>,
    cache_tail: Cell<Option<NonNull<SpanMeta>>>,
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
    pub(crate) fn new(pages: P, cfg: SpanHeapConfig, id: u64) -> Self {
        let page = pages.page_size();
        let hdr = core::mem::size_of::<SegmentHeader>().next_multiple_of(page);
        let hdr_bytes = if page <= SPAN { hdr } else { 0 };
        Self {
            nonfull: [const { Cell::new(None) }; NUM_CLASSES],
            in_use: Counter::default(),
            requested: Counter::default(),
            implicit: pages.commit_is_implicit(),
            pages,
            #[cfg(debug_assertions)]
            in_source: Cell::new(false),
            hdr_bytes,
            cfg,
            id,
            segs: UnsafeCell::new(Vec::new()),
            fifo_head: Cell::new(None),
            fifo_tail: Cell::new(None),
            fifo_len: Counter::default(),
            cached: [const { Cell::new(None) }; NUM_CLASSES],
            cache_head: Cell::new(None),
            cache_tail: Cell::new(None),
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
        }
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

    /// Test builds: check every cross-structure invariant of the span
    /// policy (design §4.1, §4.2) and panic on the first violation. `keep`
    /// says whether `held <= keep_committed_spans` must hold (it may not
    /// after a debug panic on a refused decommit cut a pass short).
    #[cfg(test)]
    pub(crate) fn check_invariants(&self, keep: bool) {
        // SAFETY: test-only walk of live structures; no `PageSource` call
        // and no other table borrow while it runs.
        unsafe {
            self.debug_check_table();
            let mut queued_total = 0usize;
            let mut committed = 0usize;
            let mut empty = 0usize;
            for e in self.table().iter() {
                let seg = e.seg.as_ptr();
                let (free, cfree, q) = ((*seg).free_spans, (*seg).committed_free, (*seg).queued);
                assert_eq!(free & !DATA_MASK, 0, "span 0 free");
                assert_eq!(cfree & !free, 0, "committed_free not free");
                assert_eq!(q & !cfree, 0, "queued not committed_free");
                queued_total += q.count_ones() as usize;
                committed +=
                    self.hdr_bytes + SPAN * ((DATA_MASK & !free) | cfree).count_ones() as usize;
                let is_empty = free == DATA_MASK && cfree == 0;
                assert_eq!((*seg).empty, is_empty, "empty flag (slot {})", (*seg).slot);
                empty += is_empty as usize;
                for i in 1..SPANS {
                    let s = meta(seg, i);
                    if free & (1 << i) != 0 {
                        assert_eq!((*s).class, FREE_CLASS, "free span {i} has a class");
                        assert_eq!((*s).head_offset, 0);
                    }
                }
            }
            assert_eq!(committed, self.committed.get(), "committed counter");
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
            // Cache list.
            let (mut spans, mut runs) = (0usize, 0usize);
            let mut prev = None;
            let mut cur = self.cache_head.get();
            while let Some(m) = cur {
                let m = m.as_ptr();
                assert_eq!((*m).prev, prev, "cache prev link");
                assert!((*m).flags & FLAG_CACHED != 0);
                assert_eq!((*m).class, FREE_CLASS);
                assert_eq!((*m).live, 0);
                let c = (*m).bump as usize;
                assert_eq!(self.cached[c].get(), NonNull::new(m), "cached[{c}]");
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
                runs += 1;
                prev = NonNull::new(m);
                cur = (*m).next;
            }
            assert_eq!(self.cache_tail.get(), prev, "cache tail");
            assert_eq!(spans, self.cached_spans.get(), "cached_spans");
            assert_eq!(
                runs,
                self.cached.iter().filter(|c| c.get().is_some()).count(),
                "cached[] vs cache list"
            );
            // Non-full lists.
            for (c, head) in self.nonfull.iter().enumerate() {
                let mut prev = None;
                let mut cur = head.get();
                while let Some(m) = cur {
                    let m = m.as_ptr();
                    assert_eq!((*m).prev, prev, "nonfull prev link");
                    assert_eq!((*m).class as usize, c, "nonfull run class");
                    assert!((*m).flags & FLAG_CACHED == 0);
                    assert!((*m).live < CAPACITY[c], "full run on nonfull");
                    prev = NonNull::new(m);
                    cur = (*m).next;
                }
            }
            if keep {
                assert!(
                    self.held() <= self.cfg.keep_committed_spans,
                    "held {} > keep {}",
                    self.held(),
                    self.cfg.keep_committed_spans
                );
            }
        }
    }

    /// In-place resize inside one class: only `requested` changes.
    #[inline]
    pub(crate) fn resize_in_place(&self, old: usize, new: usize) {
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
        let run = match self.nonfull[c].get() {
            Some(r) => r,
            None => self.new_run(c)?,
        };
        let size = CLASS_SIZE[c] as usize;
        let m = run.as_ptr();
        // SAFETY: `run` heads a live run of class `c` in a live segment
        // (it is on `nonfull[c]`, so it has a free object): either the free
        // list is non-empty, and its head is a freed object of the run
        // whose first two bytes hold the next link (written by `free`), or
        // `bump < capacity` and object `bump` was never carved. Both lie
        // inside the run's committed spans.
        unsafe {
            let base = run_base(m);
            let fh = (*m).free_head;
            let obj = if fh != 0 {
                let p = base.add((fh as usize - 1) * size);
                let next = p.cast::<u16>().read();
                debug_assert!(next <= (*m).bump, "SpanHeap: corrupt free list");
                (*m).free_head = next;
                p
            } else {
                let b = (*m).bump;
                debug_assert!(b < CAPACITY[c]);
                (*m).bump = b + 1;
                base.add(b as usize * size)
            };
            let live = (*m).live + 1;
            (*m).live = live;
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
        let addr = ptr.as_ptr().addr();
        // The caller's pointer may carry narrower provenance than the
        // segment (say, retagged through a `Box`), so reach the header
        // through the provenance exposed when the segment was created.
        let seg: *mut SegmentHeader = ptr::with_exposed_provenance_mut(addr & !(SEG - 1));
        // SAFETY: `ptr` is in a live segment (caller), so `seg` is its
        // header and `i` one of its spans; the header's span metadata says
        // where the run starts; `heap` is the live owner (caller); the
        // object is inside the run, and every class is >= 16 B, so the
        // 2-byte link write stays inside it.
        unsafe {
            debug_assert_eq!(
                (*seg).magic,
                MAGIC_SEGMENT,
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
            let idx = object_index(off, c);
            debug_assert!(idx < (*m).bump as usize, "SpanHeap: not an object start");
            seg.cast::<u8>()
                .with_addr(addr)
                .cast::<u16>()
                .write((*m).free_head);
            (*m).free_head = idx as u16 + 1;
            let live = (*m).live;
            debug_assert!(live > 0, "SpanHeap: double free");
            (*m).live = live - 1;
            heap.in_use.sub(CLASS_SIZE[c] as usize);
            heap.requested.sub(req);
            let was_full = live == CAPACITY[c];
            if live == 1 {
                heap.retire_run(m, c, was_full);
            } else if was_full {
                heap.push_nonfull(c, m);
            }
        }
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
            debug_assert_eq!((*seg).magic, MAGIC_SEGMENT);
            (*seg).heap_id
        }
    }

    // ------------------------------------------------------------------
    // Intrusive lists
    // ------------------------------------------------------------------

    /// # Safety: `m` is a run head not on any list.
    #[inline]
    unsafe fn push_nonfull(&self, c: usize, m: *mut SpanMeta) {
        let head = self.nonfull[c].get();
        // SAFETY: `m` and `head` are live span metadata (caller, list invariant).
        unsafe {
            (*m).prev = None;
            (*m).next = head;
            if let Some(h) = head {
                (*h.as_ptr()).prev = NonNull::new(m);
            }
        }
        self.nonfull[c].set(NonNull::new(m));
    }

    /// # Safety: `m` is the head of `nonfull[c]`.
    #[inline]
    unsafe fn pop_nonfull(&self, c: usize, m: *mut SpanMeta) {
        // SAFETY: as in `push_nonfull`.
        unsafe {
            debug_assert!((*m).prev.is_none());
            let next = (*m).next;
            if let Some(n) = next {
                (*n.as_ptr()).prev = None;
            }
            (*m).next = None;
            self.nonfull[c].set(next);
        }
    }

    /// # Safety: `m` is on `nonfull[c]`.
    unsafe fn unlink_nonfull(&self, c: usize, m: *mut SpanMeta) {
        // SAFETY: as in `push_nonfull`.
        unsafe {
            let (next, prev) = ((*m).next, (*m).prev);
            match prev {
                Some(p) => (*p.as_ptr()).next = next,
                None => self.nonfull[c].set(next),
            }
            if let Some(n) = next {
                (*n.as_ptr()).prev = prev;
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
    /// run, the youngest in the cache list.
    ///
    /// # Safety: `m` heads a live run of class `c` with `live == 0`, on no
    /// list, and class `c` has no cached run.
    unsafe fn cache_push(&self, m: *mut SpanMeta, c: usize) {
        // SAFETY: live span metadata (caller, list invariant).
        unsafe {
            debug_assert!(self.cached[c].get().is_none() && (*m).live == 0);
            (*m).class = FREE_CLASS;
            (*m).bump = c as u16;
            (*m).flags |= FLAG_CACHED;
            (*m).next = None;
            (*m).prev = self.cache_tail.get();
            match self.cache_tail.get() {
                Some(t) => (*t.as_ptr()).next = NonNull::new(m),
                None => self.cache_head.set(NonNull::new(m)),
            }
            self.cache_tail.set(NonNull::new(m));
            self.cached[c].set(NonNull::new(m));
            self.cached_spans.add((*m).run_spans as usize);
        }
    }

    /// Take the cached run `m` off the cache; returns its class. The run
    /// still records `FREE_CLASS`: the caller either revives or frees it.
    ///
    /// # Safety: `m` is a cached run.
    unsafe fn cache_unlink(&self, m: *mut SpanMeta) -> usize {
        // SAFETY: as in `cache_push`.
        unsafe {
            debug_assert!((*m).flags & FLAG_CACHED != 0);
            let c = (*m).bump as usize;
            debug_assert_eq!(self.cached[c].get(), NonNull::new(m));
            let (next, prev) = ((*m).next, (*m).prev);
            match prev {
                Some(p) => (*p.as_ptr()).next = next,
                None => self.cache_head.set(next),
            }
            match next {
                Some(n) => (*n.as_ptr()).prev = prev,
                None => self.cache_tail.set(prev),
            }
            (*m).next = None;
            (*m).prev = None;
            (*m).flags &= !FLAG_CACHED;
            self.cached[c].set(None);
            self.cached_spans.sub((*m).run_spans as usize);
            c
        }
    }

    // ------------------------------------------------------------------
    // Span reuse (design §4.1)
    // ------------------------------------------------------------------

    /// Create a run for class `c` and put it on `nonfull[c]`. Heap state is
    /// unchanged on `Err`.
    #[cold]
    #[inline(never)]
    fn new_run(&self, c: usize) -> Result<NonNull<SpanMeta>, AllocError> {
        // 0. The class's cached empty run: no search, no syscall.
        if let Some(m) = self.cached[c].get() {
            let m = m.as_ptr();
            // SAFETY: a cached run heads a live, empty run of class `c`.
            unsafe {
                self.cache_unlink(m);
                (*m).class = c as u8;
                (*m).bump = 0;
                (*m).free_head = 0;
                self.push_nonfull(c, m);
                return Ok(NonNull::new_unchecked(m));
            }
        }
        if self.hdr_bytes == 0 {
            return Err(AllocError);
        }
        let k = RUN_SPANS[c] as usize;
        // One scan in creation order finds both (1) the first segment with
        // `k` committed free spans and (2) the first with `k` free spans;
        // (2) is used only if there is no (1), exactly as two passes would.
        let (mut committed, mut free) = (None, None);
        // SAFETY: the table holds live segments only.
        unsafe { self.debug_check_table() };
        // SAFETY: a short borrow of the table; nothing else borrows it here.
        for e in unsafe { self.table() }.iter() {
            if let Some(j) = first_fit(e.free & e.cfree, k) {
                committed = Some((e.seg.as_ptr(), j));
                break;
            }
            if free.is_none() {
                free = first_fit(e.free, k).map(|j| (e.seg.as_ptr(), j));
            }
        }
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

    /// Copy `seg`'s span bitmaps into its segment-table entry. Called after
    /// every change to `free_spans` / `committed_free`.
    ///
    /// # Safety: `seg` is live and in the table.
    #[inline]
    unsafe fn sync(&self, seg: *mut SegmentHeader) {
        // SAFETY: `seg` is live (caller); a short borrow of the table.
        unsafe {
            let e = &mut self.table()[(*seg).slot as usize];
            debug_assert_eq!(e.seg.as_ptr(), seg);
            e.free = (*seg).free_spans;
            e.cfree = (*seg).committed_free;
        }
    }

    /// Debug builds: every table entry matches its segment header (slot
    /// and both bitmaps). The run search reads every entry, so a stale one
    /// anywhere, not only the chosen one, would change placement.
    ///
    /// # Safety: the table holds live segments only.
    #[inline]
    unsafe fn debug_check_table(&self) {
        // SAFETY: table segments are live (caller); a short borrow of the
        // table.
        #[cfg(debug_assertions)]
        unsafe {
            for (i, e) in self.table().iter().enumerate() {
                let seg = e.seg.as_ptr();
                assert!(
                    (*seg).slot as usize == i
                        && e.free == (*seg).free_spans
                        && e.cfree == (*seg).committed_free,
                    "SpanHeap: segment table out of sync (slot {i})"
                );
            }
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
        let base = self.src().reserve(SEG, SEG)?;
        debug_assert_eq!(base.as_ptr().addr() % SEG, 0);
        let seg = base.as_ptr().cast::<SegmentHeader>();
        let fail = |this: &Self| {
            // SAFETY: the reservation just made, holding nothing.
            if !unsafe { this.src().release(base, SEG) } {
                this.os_failures.add(1);
                os_refused("release");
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
        // SAFETY: a short borrow of the table.
        let slot = unsafe { self.table().len() };
        // SAFETY: the header pages are committed and writable; nothing else
        // refers to this memory yet.
        unsafe {
            seg.write(SegmentHeader {
                magic: MAGIC_SEGMENT,
                empty: false,
                heap: (self as *const Self).cast(),
                heap_id: self.id,
                slot: slot as u32,
                free_spans: DATA_MASK,
                committed_free: 0,
                queued: 0,
                span: [const {
                    SpanMeta {
                        class: FREE_CLASS,
                        head_offset: 0,
                        run_spans: 0,
                        idx: 0,
                        live: 0,
                        bump: 0,
                        free_head: 0,
                        flags: 0,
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
                free: DATA_MASK,
                cfree: 0,
            });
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
    /// # Safety: `m` heads a live run with `live == 0`; `was_full` says
    /// whether it was full before the last free (then it is not on
    /// `nonfull[c]`).
    #[cold]
    #[inline(never)]
    unsafe fn retire_run(&self, m: *mut SpanMeta, c: usize, was_full: bool) {
        // SAFETY: `m` is live span metadata of a live segment (caller).
        unsafe {
            if !was_full {
                self.unlink_nonfull(c, m);
            }
            if self.cached[c].get().is_none() {
                self.cache_push(m, c);
            } else {
                let (seg, h, k) = self.free_run_spans(m);
                for i in h..h + k {
                    self.fifo_push(meta(seg, i));
                }
                self.sync(seg);
            }
        }
        self.enforce_keep();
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
    /// 1. cached runs first, oldest cached first: each is freed and its
    ///    lowest spans, as many as are still over the target, decommitted
    ///    in one call (the rest are queued); once the last cached run goes
    ///    whole, that call extends over adjacent queued spans (see
    ///    [`evict`](Self::evict));
    /// 2. then queued spans: take the segment of the oldest queued span and
    ///    decommit its queued spans in address order, one call per
    ///    contiguous range, until the target is reached or the segment has
    ///    none left; repeat with the next oldest.
    ///
    /// Stopping at half the budget makes one pass return many spans, so
    /// adjacent ones share a call instead of each retire paying its own.
    fn enforce_keep(&self) {
        let keep = self.cfg.keep_committed_spans;
        if self.held() <= keep {
            return;
        }
        let target = keep / 2;
        while self.held() > target {
            // SAFETY: cached runs and FIFO members belong to live segments.
            unsafe {
                if let Some(m) = self.cache_head.get() {
                    self.evict(m.as_ptr(), target);
                } else if let Some(s) = self.fifo_head.get() {
                    self.decommit_queued(seg_of(s.as_ptr()), self.held() - target);
                } else {
                    break;
                }
            }
        }
    }

    /// Evict the cached run `m` while more than `target` spans are held:
    /// free its spans and decommit the lowest of them, as many as are over
    /// the target, in one call; queue the rest. If the whole run goes and
    /// no other cached run is left, the same call also covers queued spans
    /// adjacent to the run (lower addresses first, then higher), while the
    /// heap is still over the target.
    ///
    /// # Safety: `m` is a cached run and more than `target` spans are held.
    unsafe fn evict(&self, m: *mut SpanMeta, target: usize) {
        // SAFETY: `m` heads a live, empty, cached run (caller); the spans
        // around it are spans of the same live segment.
        unsafe {
            self.cache_unlink(m);
            // May queue the segment's prefetched spans.
            let (seg, h, k) = self.free_run_spans(m);
            // The run's own spans are neither cached nor queued now.
            let mut need = self.held() + k - target;
            let take = need.min(k);
            need -= take;
            let (mut lo, mut hi) = (h, h + take);
            if take == k && self.cache_head.get().is_none() {
                while need > 0 && lo > 1 && (*seg).queued & (1 << (lo - 1)) != 0 {
                    lo -= 1;
                    self.fifo_unlink(meta(seg, lo));
                    need -= 1;
                }
                while need > 0 && hi < SPANS && (*seg).queued & (1 << hi) != 0 {
                    self.fifo_unlink(meta(seg, hi));
                    hi += 1;
                    need -= 1;
                }
            }
            for i in h + take..h + k {
                self.fifo_push(meta(seg, i));
            }
            self.sync(seg);
            // Last: a refusal panics in debug builds, with the heap
            // consistent.
            self.decommit_range(seg, lo, hi - lo);
            self.maybe_release(seg);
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
        // SAFETY: the range lies in the live reservation (caller), and
        // `SPAN` is a multiple of the page size.
        unsafe {
            let base = NonNull::new_unchecked(span_base(seg, lo));
            if self.src().decommit(base, n * SPAN) {
                self.decommit_calls.add(1);
                self.committed.sub(n * SPAN);
                (*seg).committed_free &= !range_mask(lo, n);
                self.sync(seg);
            } else {
                self.os_failures.add(1);
                os_refused("decommit");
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
        // SAFETY: `seg` is live and linked (caller); after `release` it is
        // not touched again.
        unsafe {
            let slot = (*seg).slot as usize;
            let base = NonNull::new_unchecked(seg.cast::<u8>());
            if !self.src().release(base, SEG) {
                self.os_failures.add(1);
                os_refused("release");
                return;
            }
            // Keep creation order: shift the later segments down and
            // renumber them (O(segments), once per release syscall).
            let segs = self.table();
            segs.remove(slot);
            for (i, e) in segs.iter().enumerate().skip(slot) {
                (*e.seg.as_ptr()).slot = i as u32;
            }
        }
        self.release_calls.add(1);
        self.segments.sub(1);
        self.reserved.sub(SEG);
        self.committed.sub(self.hdr_bytes);
        self.empty_segments.sub(1);
    }
}

impl<P: PageSource> Drop for HeapInner<P> {
    /// Release every segment (live objects included: see `SpanHeap`'s
    /// drop contract).
    fn drop(&mut self) {
        let mut refused = false;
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
            os_refused("release");
        }
    }
}
