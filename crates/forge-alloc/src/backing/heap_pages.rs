//! `HeapPages` — a `PageSource` over the global allocator. See [`HeapPages`].

use alloc::alloc::{alloc, dealloc, Layout};
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};
use core::ptr::NonNull;

use forge_alloc_core::{AllocError, PageHint, PageSource};

/// Call counts recorded by a [`HeapPages`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageCalls {
    /// Successful `reserve` calls.
    pub reserve: usize,
    /// Successful `commit` calls.
    pub commit: usize,
    /// Successful `decommit` calls.
    pub decommit: usize,
    /// Successful `release` calls.
    pub release: usize,
    /// `advise` calls with a valid range.
    pub advise: usize,
    /// Failed `reserve` calls (bad arguments, injected failure, or the
    /// global allocator returning null).
    pub reserve_failed: usize,
    /// Failed `commit` calls (injected failure or refused contract violation).
    pub commit_failed: usize,
    /// Failed `decommit` calls (injected failure or refused contract violation).
    pub decommit_failed: usize,
    /// Failed `release` calls (injected failure or refused contract violation).
    pub release_failed: usize,
}

/// One live reservation.
#[derive(Debug)]
struct Reservation {
    /// The allocation's base pointer, kept with its provenance so `release`
    /// and `Drop` free through the original pointer (MIRI-checkable).
    base: NonNull<u8>,
    len: usize,
    align: usize,
    /// Bit `i` set = page `i` is committed. Only maintained in explicit-commit
    /// mode; empty otherwise.
    committed: Vec<u64>,
}

/// Per-operation failure budgets: `None` = never fail; `Some(n)` = the next
/// `n` otherwise-successful calls succeed, then every call fails.
#[derive(Debug, Default)]
struct Budgets {
    reserve: Cell<Option<usize>>,
    commit: Cell<Option<usize>>,
    decommit: Cell<Option<usize>>,
    release: Cell<Option<usize>>,
}

/// A [`PageSource`] over the global allocator, for MIRI, tests and
/// `no_std + alloc` targets.
///
/// - `reserve` allocates an aligned block from the global allocator.
/// - `commit` checks the range and counts the call. The memory is always
///   accessible, so by default [`commit_is_implicit`](PageSource::commit_is_implicit)
///   is `true`; build with [`explicit_commit`](Self::explicit_commit) to
///   emulate a Windows-style source whose consumers must call `commit`.
/// - `decommit` overwrites the range with [`HeapPages::POISON`], so a consumer
///   that reads decommitted memory sees obvious garbage in tests.
/// - `release` frees the block.
///
/// As a test oracle it also:
///
/// - checks the trait contract (every range must be page-aligned and inside
///   a live reservation) and panics on a violation;
/// - counts every call, successful and failed ([`PageCalls`]);
/// - injects failures into `reserve`, `commit`, `decommit` and `release`
///   (`fail_*_after`);
/// - in explicit-commit mode, tracks which pages are committed, so a
///   consumer's own "committed bytes" counter can be checked against
///   [`committed_bytes`](Self::committed_bytes) and
///   [`is_committed`](Self::is_committed).
///
/// Each call does one O(log n) lookup in the number of live reservations
/// plus O(range pages / 64) bitmap work; `reserved_bytes` and
/// `committed_bytes` are O(1) running counters.
///
/// `!Sync` (interior `Cell`/`RefCell` bookkeeping); share it between several
/// consumers on one thread through `&HeapPages`, which is also a
/// `PageSource`.
#[derive(Debug)]
pub struct HeapPages {
    page: usize,
    explicit: bool,
    /// Live reservations keyed by base address.
    live: RefCell<BTreeMap<usize, Reservation>>,
    /// Sum of `len` over `live` (kept in step so `reserved_bytes` is O(1)).
    reserved: Cell<usize>,
    /// Set bits across every `committed` bitmap in `live` (explicit mode;
    /// kept in step so `committed_bytes` is O(1)).
    committed_pages: Cell<usize>,
    calls: Cell<PageCalls>,
    budgets: Budgets,
}

impl HeapPages {
    /// Byte written over decommitted ranges.
    pub const POISON: u8 = 0xD7;

    /// A source with a 4 KiB page size and implicit commit.
    pub fn new() -> Self {
        Self::with_page_size(4096)
    }

    /// A source with the given page size and implicit commit.
    ///
    /// # Panics
    ///
    /// If `page` is not a non-zero power of two.
    pub fn with_page_size(page: usize) -> Self {
        assert!(
            page.is_power_of_two(),
            "HeapPages: page size must be a power of two"
        );
        Self {
            page,
            explicit: false,
            live: RefCell::new(BTreeMap::new()),
            reserved: Cell::new(0),
            committed_pages: Cell::new(0),
            calls: Cell::new(PageCalls::default()),
            budgets: Budgets::default(),
        }
    }

    /// Make [`commit_is_implicit`](PageSource::commit_is_implicit) report
    /// `false` and track commit state per page. A builder step, so the value
    /// is fixed before any consumer can observe it (the `PageSource`
    /// contract requires it to be constant).
    pub fn explicit_commit(mut self) -> Self {
        self.explicit = true;
        self
    }

    /// Call counts so far.
    pub fn calls(&self) -> PageCalls {
        self.calls.get()
    }

    /// Number of reservations not yet released (leak check).
    pub fn live_reservations(&self) -> usize {
        self.live.borrow().len()
    }

    /// Total bytes in live reservations.
    pub fn reserved_bytes(&self) -> usize {
        self.reserved.get()
    }

    /// Committed bytes across live reservations, in explicit-commit mode.
    /// `None` in implicit mode, where every reserved byte is always
    /// accessible and "committed" has no separate meaning.
    pub fn committed_bytes(&self) -> Option<usize> {
        if !self.explicit {
            return None;
        }
        Some(self.committed_pages.get() * self.page)
    }

    /// Whether every page of `[ptr, ptr + len)` is committed. In implicit
    /// mode this is just "inside a live reservation". `false` for a range
    /// that is empty, misaligned or not inside a live reservation (never
    /// panics).
    pub fn is_committed(&self, ptr: NonNull<u8>, len: usize) -> bool {
        let live = self.live.borrow();
        let Some((r, first)) = self.locate(&live, ptr, len) else {
            return false;
        };
        !self.explicit || word_masks(first, len / self.page).all(|(w, m)| r.committed[w] & m == m)
    }

    /// Let the next `n` successful `reserve` calls through, then fail every
    /// call; `None` removes the limit.
    pub fn fail_reserve_after(&self, n: Option<usize>) {
        self.budgets.reserve.set(n);
    }

    /// Same as [`fail_reserve_after`](Self::fail_reserve_after) for `commit`.
    /// Consumers skip `commit` while it is implicit; build with
    /// [`explicit_commit`](Self::explicit_commit) to exercise this.
    pub fn fail_commit_after(&self, n: Option<usize>) {
        self.budgets.commit.set(n);
    }

    /// Same for `decommit`. A failed decommit returns `false` and leaves the
    /// range, its contents and its commit state untouched.
    pub fn fail_decommit_after(&self, n: Option<usize>) {
        self.budgets.decommit.set(n);
    }

    /// Same for `release`. A failed release returns `false` and leaves the
    /// reservation live (it is freed when the `HeapPages` drops), like an OS
    /// that refused the unmap.
    pub fn fail_release_after(&self, n: Option<usize>) {
        self.budgets.release.set(n);
    }

    /// `true` if the budget allows one more successful call (and spends it).
    fn take(budget: &Cell<Option<usize>>) -> bool {
        match budget.get() {
            None => true,
            Some(0) => false,
            Some(n) => {
                budget.set(Some(n - 1));
                true
            }
        }
    }

    fn bump(&self, f: impl FnOnce(&mut PageCalls)) {
        let mut c = self.calls.get();
        f(&mut c);
        self.calls.set(c);
    }

    /// The first page index of the non-empty page-aligned range
    /// `[p, p + len)` within the reservation at `base` of `r_len` bytes, if
    /// the range lies inside it.
    fn first_page(&self, p: usize, len: usize, base: usize, r_len: usize) -> Option<usize> {
        if len == 0 || p % self.page != 0 || len % self.page != 0 {
            return None;
        }
        let off = p - base;
        (off <= r_len && len <= r_len - off).then_some(off / self.page)
    }

    /// The reservation containing the non-empty page-aligned range
    /// `[ptr, ptr + len)`, and the range's first page index within it.
    fn locate<'a>(
        &self,
        live: &'a BTreeMap<usize, Reservation>,
        ptr: NonNull<u8>,
        len: usize,
    ) -> Option<(&'a Reservation, usize)> {
        let p = ptr.as_ptr().addr();
        let (&base, r) = live.range(..=p).next_back()?;
        self.first_page(p, len, base, r.len).map(|first| (r, first))
    }

    /// [`locate`](Self::locate), mutably.
    fn locate_mut<'a>(
        &self,
        live: &'a mut BTreeMap<usize, Reservation>,
        ptr: NonNull<u8>,
        len: usize,
    ) -> Option<(&'a mut Reservation, usize)> {
        let p = ptr.as_ptr().addr();
        let (&base, r) = live.range_mut(..=p).next_back()?;
        self.first_page(p, len, base, r.len).map(|first| (r, first))
    }

    /// Report a contract violation: panic, unless this thread is already
    /// unwinding (a second panic would abort and hide the first). Then the
    /// caller refuses the operation instead, which is always sound.
    ///
    /// Detecting an unwind needs `std`; without the `std` feature a
    /// violation always panics, so one during unwinding aborts.
    fn violation(msg: core::fmt::Arguments<'_>) {
        #[cfg(feature = "std")]
        if std::thread::panicking() {
            return;
        }
        panic!("{msg}");
    }

    /// Report a bad range passed to `op`.
    fn range_violation(op: &str, ptr: NonNull<u8>, len: usize) {
        let p = ptr.as_ptr().addr();
        Self::violation(format_args!(
            "HeapPages::{op}: range {p:#x}+{len:#x} is empty, not page-aligned, \
             or not inside a live reservation"
        ));
    }

    /// Validate a range for `op`; on failure report a violation and return
    /// `false`.
    fn check(&self, op: &str, ptr: NonNull<u8>, len: usize) -> bool {
        let ok = self.locate(&self.live.borrow(), ptr, len).is_some();
        if !ok {
            Self::range_violation(op, ptr, len);
        }
        ok
    }

    /// `commit` / `decommit` bookkeeping with a single map lookup: validate
    /// the range for `op` (reporting a violation on failure), spend one unit
    /// of `budget`, and in explicit mode set (`committed`) or clear the
    /// range's commit bits. `false` if refused or out of budget, with
    /// nothing changed.
    fn apply(
        &self,
        op: &str,
        ptr: NonNull<u8>,
        len: usize,
        budget: &Cell<Option<usize>>,
        committed: bool,
    ) -> bool {
        let mut live = self.live.borrow_mut();
        let Some((r, first)) = self.locate_mut(&mut live, ptr, len) else {
            drop(live);
            Self::range_violation(op, ptr, len);
            return false;
        };
        if !Self::take(budget) {
            return false;
        }
        if self.explicit {
            let changed = mark(&mut r.committed, first, len / self.page, committed);
            let pages = self.committed_pages.get();
            self.committed_pages.set(if committed {
                pages + changed
            } else {
                pages - changed
            });
        }
        true
    }

    /// `reserve` without the failure counter; see [`PageSource::reserve`].
    fn try_reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        if len == 0 || len % self.page != 0 || !align.is_power_of_two() || align < self.page {
            return Err(AllocError);
        }
        let layout = Layout::from_size_align(len, align).map_err(|_| AllocError)?;
        // Only a call that would otherwise succeed spends the budget, so
        // `fail_reserve_after(Some(n))` means exactly `n` more reservations.
        if self.budgets.reserve.get() == Some(0) {
            return Err(AllocError);
        }
        // SAFETY: `layout` has non-zero size.
        let base = NonNull::new(unsafe { alloc(layout) }).ok_or(AllocError)?;
        let spent = Self::take(&self.budgets.reserve);
        debug_assert!(spent);
        let committed = if self.explicit {
            vec![0u64; (len / self.page).div_ceil(64)]
        } else {
            Vec::new()
        };
        self.live.borrow_mut().insert(
            base.as_ptr().addr(),
            Reservation {
                base,
                len,
                align,
                committed,
            },
        );
        self.reserved.set(self.reserved.get() + len);
        self.bump(|c| c.reserve += 1);
        Ok(base)
    }
}

/// The words of a page bitmap covering pages `first..first + n` (`n > 0`),
/// each with the mask of the range's bits in it.
fn word_masks(first: usize, n: usize) -> impl Iterator<Item = (usize, u64)> {
    debug_assert!(n > 0);
    let last = first + n - 1;
    let (w0, w1) = (first / 64, last / 64);
    (w0..=w1).map(move |w| {
        let lo = if w == w0 { first % 64 } else { 0 };
        let hi = if w == w1 { last % 64 } else { 63 };
        // Bits lo..=hi; `hi - lo` is in 0..=63, so the shift is in range.
        (w, (u64::MAX >> (63 - (hi - lo))) << lo)
    })
}

/// Set (`on`) or clear the bits of pages `first..first + n` (`n > 0`);
/// return how many bits changed.
fn mark(bits: &mut [u64], first: usize, n: usize, on: bool) -> usize {
    let mut changed = 0;
    for (w, m) in word_masks(first, n) {
        let word = &mut bits[w];
        if on {
            changed += (m & !*word).count_ones() as usize;
            *word |= m;
        } else {
            changed += (m & *word).count_ones() as usize;
            *word &= !m;
        }
    }
    changed
}

// SAFETY: the `NonNull`s in `live` are the bases of global-allocator blocks
// this `HeapPages` owns exclusively, and the global allocator may free a block
// on any thread. The other fields (`Cell`, `RefCell`, plain data) are `Send`.
// Not `Sync`: the `Cell` / `RefCell` bookkeeping is unsynchronised.
unsafe impl Send for HeapPages {}

impl Default for HeapPages {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for HeapPages {
    fn drop(&mut self) {
        // Free anything the consumer leaked (or failed to release), so tests
        // under MIRI report the consumer's leak through `live_reservations`
        // rather than as a MIRI leak error here.
        for r in core::mem::take(self.live.get_mut()).into_values() {
            // SAFETY: allocated in `reserve` with exactly this layout.
            unsafe {
                dealloc(
                    r.base.as_ptr(),
                    Layout::from_size_align_unchecked(r.len, r.align),
                )
            };
        }
    }
}

// SAFETY: `reserve` hands out fresh global-allocator blocks of the requested
// size and alignment, disjoint by the allocator's contract, and always
// accessible until `release`; `decommit` writes only inside the given range
// (checked); `release` frees exactly the block named; `commit_is_implicit`
// is fixed at construction.
unsafe impl PageSource for HeapPages {
    #[inline]
    fn page_size(&self) -> usize {
        self.page
    }

    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        let r = self.try_reserve(len, align);
        if r.is_err() {
            self.bump(|c| c.reserve_failed += 1);
        }
        r
    }

    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        if !self.apply("commit", ptr, len, &self.budgets.commit, true) {
            self.bump(|c| c.commit_failed += 1);
            return Err(AllocError);
        }
        self.bump(|c| c.commit += 1);
        Ok(())
    }

    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        if !self.apply("decommit", ptr, len, &self.budgets.decommit, false) {
            self.bump(|c| c.decommit_failed += 1);
            return false;
        }
        // SAFETY: checked to lie inside a live block we own; the caller
        // guarantees no live object overlaps it.
        unsafe { core::ptr::write_bytes(ptr.as_ptr(), Self::POISON, len) };
        self.bump(|c| c.decommit += 1);
        true
    }

    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        use alloc::collections::btree_map::Entry;
        let p = ptr.as_ptr().addr();
        let mut live = self.live.borrow_mut();
        let entry = match live.entry(p) {
            Entry::Occupied(e) if e.get().len == len => e,
            _ => {
                drop(live);
                Self::violation(format_args!(
                    "HeapPages::release: {p:#x}+{len:#x} is not a live reservation"
                ));
                self.bump(|c| c.release_failed += 1);
                return false;
            }
        };
        if !Self::take(&self.budgets.release) {
            drop(live);
            self.bump(|c| c.release_failed += 1);
            return false;
        }
        let r = entry.remove();
        drop(live);
        self.reserved.set(self.reserved.get() - r.len);
        let pages: usize = r.committed.iter().map(|w| w.count_ones() as usize).sum();
        self.committed_pages.set(self.committed_pages.get() - pages);
        // SAFETY: allocated in `reserve` with exactly this size and alignment;
        // `r.base` carries the allocation's provenance.
        unsafe {
            dealloc(
                r.base.as_ptr(),
                Layout::from_size_align_unchecked(r.len, r.align),
            )
        };
        self.bump(|c| c.release += 1);
        true
    }

    #[inline]
    fn commit_is_implicit(&self) -> bool {
        !self.explicit
    }

    unsafe fn advise(&self, ptr: NonNull<u8>, len: usize, _hint: PageHint) {
        if self.check("advise", ptr, len) {
            self.bump(|c| c.advise += 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(p: NonNull<u8>, off: usize) -> NonNull<u8> {
        // SAFETY: tests only offset within live reservations.
        unsafe { NonNull::new_unchecked(p.as_ptr().add(off)) }
    }

    #[test]
    fn reserve_aligned_decommit_poisons_release_frees() {
        let hp = HeapPages::new();
        let p = hp.reserve(64 << 10, 64 << 10).unwrap();
        assert_eq!(p.as_ptr() as usize % (64 << 10), 0);
        unsafe {
            core::ptr::write_bytes(p.as_ptr(), 1, 64 << 10);
            let q = at(p, 4096);
            assert!(hp.decommit(q, 8192));
            assert_eq!(*p.as_ptr(), 1);
            assert_eq!(*q.as_ptr(), HeapPages::POISON);
            assert_eq!(*q.as_ptr().add(8191), HeapPages::POISON);
            assert_eq!(*q.as_ptr().add(8192), 1);
            assert_eq!(hp.live_reservations(), 1);
            assert!(hp.release(p, 64 << 10));
        }
        assert_eq!(hp.live_reservations(), 0);
        assert_eq!(
            hp.calls(),
            PageCalls {
                reserve: 1,
                decommit: 1,
                release: 1,
                ..PageCalls::default()
            }
        );
    }

    #[test]
    fn fault_injection_budgets() {
        let hp = HeapPages::new();
        hp.fail_reserve_after(Some(1));
        let p = hp.reserve(4096, 4096).unwrap();
        assert!(hp.reserve(4096, 4096).is_err());
        hp.fail_commit_after(Some(0));
        unsafe {
            assert!(hp.commit(p, 4096).is_err());
            hp.fail_commit_after(None);
            assert!(hp.commit(p, 4096).is_ok());
            assert!(hp.release(p, 4096));
        }
        hp.fail_reserve_after(None);
        assert!(hp.reserve(4096, 4096).is_ok()); // freed by Drop
    }

    #[test]
    fn injected_decommit_failure_leaves_range_untouched() {
        let hp = HeapPages::new().explicit_commit();
        let p = hp.reserve(8192, 4096).unwrap();
        unsafe {
            hp.commit(p, 8192).unwrap();
            p.as_ptr().write(7);
            hp.fail_decommit_after(Some(0));
            assert!(!hp.decommit(p, 4096));
            assert_eq!(*p.as_ptr(), 7);
            assert!(hp.is_committed(p, 8192));
            assert_eq!(hp.committed_bytes(), Some(8192));
            hp.fail_decommit_after(None);
            assert!(hp.decommit(p, 4096));
            assert!(hp.release(p, 8192));
        }
        let c = hp.calls();
        assert_eq!((c.decommit, c.decommit_failed), (1, 1));
    }

    #[test]
    fn injected_release_failure_keeps_reservation_live() {
        let hp = HeapPages::new();
        let p = hp.reserve(4096, 4096).unwrap();
        hp.fail_release_after(Some(0));
        unsafe {
            assert!(!hp.release(p, 4096));
            assert_eq!(hp.live_reservations(), 1);
            // Still usable: the OS refused the unmap.
            p.as_ptr().write(1);
            hp.fail_release_after(None);
            assert!(hp.release(p, 4096));
        }
        assert_eq!(hp.live_reservations(), 0);
        let c = hp.calls();
        assert_eq!((c.release, c.release_failed), (1, 1));
    }

    #[test]
    fn explicit_mode_tracks_commit_state() {
        let hp = HeapPages::new().explicit_commit();
        assert!(!hp.commit_is_implicit());
        let p = hp.reserve(16 * 4096, 4096).unwrap();
        assert_eq!(hp.committed_bytes(), Some(0));
        assert!(!hp.is_committed(p, 4096));
        unsafe {
            hp.commit(at(p, 4096), 3 * 4096).unwrap();
            assert_eq!(hp.committed_bytes(), Some(3 * 4096));
            assert!(hp.is_committed(at(p, 4096), 3 * 4096));
            assert!(!hp.is_committed(p, 2 * 4096));
            // Idempotent.
            hp.commit(at(p, 4096), 4096).unwrap();
            assert_eq!(hp.committed_bytes(), Some(3 * 4096));
            assert!(hp.decommit(at(p, 2 * 4096), 4096));
            assert_eq!(hp.committed_bytes(), Some(2 * 4096));
            assert!(!hp.is_committed(at(p, 4096), 3 * 4096));
            // Decommitting uncommitted pages is allowed and changes nothing.
            assert!(hp.decommit(at(p, 10 * 4096), 2 * 4096));
            assert_eq!(hp.committed_bytes(), Some(2 * 4096));
            assert!(hp.release(p, 16 * 4096));
        }
        assert_eq!(hp.committed_bytes(), Some(0));
    }

    #[test]
    fn commit_bitmap_spans_more_than_one_word() {
        let hp = HeapPages::new().explicit_commit();
        let p = hp.reserve(130 * 4096, 4096).unwrap();
        unsafe {
            hp.commit(at(p, 60 * 4096), 70 * 4096).unwrap();
            assert_eq!(hp.committed_bytes(), Some(70 * 4096));
            assert!(hp.is_committed(at(p, 129 * 4096), 4096));
            assert!(!hp.is_committed(at(p, 59 * 4096), 4096));
            assert!(hp.release(p, 130 * 4096));
        }
    }

    /// Ranges ending exactly on a bitmap word boundary, and a reservation
    /// whose page count is not a multiple of 64.
    #[test]
    fn commit_bitmap_word_boundaries() {
        let hp = HeapPages::new().explicit_commit();
        let p = hp.reserve(65 * 4096, 4096).unwrap();
        unsafe {
            hp.commit(p, 64 * 4096).unwrap();
            assert_eq!(hp.committed_bytes(), Some(64 * 4096));
            assert!(hp.is_committed(p, 64 * 4096));
            assert!(!hp.is_committed(p, 65 * 4096));
            assert!(!hp.is_committed(at(p, 64 * 4096), 4096));
            hp.commit(at(p, 64 * 4096), 4096).unwrap();
            assert!(hp.is_committed(p, 65 * 4096));
            assert!(hp.decommit(at(p, 63 * 4096), 2 * 4096));
            assert_eq!(hp.committed_bytes(), Some(63 * 4096));
            assert!(hp.is_committed(p, 63 * 4096));
            assert!(!hp.is_committed(at(p, 63 * 4096), 4096));
            assert!(hp.release(p, 65 * 4096));
        }
    }

    /// A range starting exactly at (or running past) a reservation's end
    /// is outside it.
    #[test]
    fn range_at_or_past_reservation_end_is_outside() {
        let hp = HeapPages::new();
        let p = hp.reserve(2 * 4096, 4096).unwrap();
        // One past the end: computing the address is fine, it is never
        // dereferenced.
        let end = NonNull::new(p.as_ptr().wrapping_add(2 * 4096)).unwrap();
        assert!(!hp.is_committed(end, 4096));
        assert!(!hp.is_committed(at(p, 4096), 2 * 4096));
        assert!(hp.is_committed(at(p, 4096), 4096));
        assert!(!hp.is_committed(p, 0));
        // SAFETY: the live reservation just made.
        assert!(unsafe { hp.release(p, 2 * 4096) });
    }

    #[test]
    fn implicit_mode_has_no_commit_figure() {
        let hp = HeapPages::new();
        let p = hp.reserve(4096, 4096).unwrap();
        assert_eq!(hp.committed_bytes(), None);
        assert!(hp.is_committed(p, 4096));
        assert!(!hp.is_committed(at(p, 1), 4096));
        assert_eq!(hp.reserved_bytes(), 4096);
    }

    #[test]
    fn lookup_picks_the_right_reservation() {
        let hp = HeapPages::new().explicit_commit();
        let ps: Vec<_> = (0..8)
            .map(|_| hp.reserve(2 * 4096, 4096).unwrap())
            .collect();
        unsafe {
            for (i, &p) in ps.iter().enumerate() {
                if i % 2 == 0 {
                    hp.commit(at(p, 4096), 4096).unwrap();
                }
            }
            for (i, &p) in ps.iter().enumerate() {
                assert_eq!(hp.is_committed(at(p, 4096), 4096), i % 2 == 0);
                assert!(!hp.is_committed(p, 4096));
            }
            for &p in &ps {
                assert!(hp.release(p, 2 * 4096));
            }
        }
    }

    /// Committed pages recomputed from the bitmaps (the running counter's
    /// reference value).
    fn recount(hp: &HeapPages) -> usize {
        hp.live
            .borrow()
            .values()
            .flat_map(|r| r.committed.iter())
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// Word-wise masks agree with a per-bit model for every range shape:
    /// inside one word, ending or starting on a word boundary, spanning
    /// several words.
    #[test]
    fn word_masks_match_per_bit_model() {
        const PAGES: usize = 200;
        let mut bits = [0u64; PAGES.div_ceil(64)];
        let mut model = [false; PAGES];
        // xorshift: deterministic, cheap under MIRI.
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = |m: usize| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m as u64) as usize
        };
        let edge = [(0, 64), (63, 1), (63, 2), (64, 64), (0, PAGES), (127, 73)];
        for step in 0..300 {
            let (first, n) = match edge.get(step) {
                Some(&e) => e,
                None => {
                    let first = rnd(PAGES);
                    (first, 1 + rnd(PAGES - first))
                }
            };
            let on = step % 3 != 2;
            let expect = model[first..first + n].iter().filter(|&&b| b != on).count();
            assert_eq!(mark(&mut bits, first, n, on), expect, "{first}+{n}");
            model[first..first + n].fill(on);
            for (i, &b) in model.iter().enumerate() {
                assert_eq!(bits[i / 64] & (1 << (i % 64)) != 0, b, "page {i}");
            }
            let f2 = rnd(PAGES);
            let n2 = 1 + rnd(PAGES - f2);
            let all = word_masks(f2, n2).all(|(w, m)| bits[w] & m == m);
            assert_eq!(all, model[f2..f2 + n2].iter().all(|&b| b));
        }
    }

    /// The running `committed_bytes` / `reserved_bytes` counters equal the
    /// values recomputed from the live reservations through commits,
    /// decommits, failed calls and releases.
    #[test]
    fn running_counters_match_recomputed_values() {
        let hp = HeapPages::new().explicit_commit();
        let check = |hp: &HeapPages| {
            assert_eq!(hp.committed_bytes(), Some(recount(hp) * 4096));
            let reserved: usize = hp.live.borrow().values().map(|r| r.len).sum();
            assert_eq!(hp.reserved_bytes(), reserved);
        };
        let a = hp.reserve(130 * 4096, 4096).unwrap();
        let b = hp.reserve(3 * 4096, 4096).unwrap();
        check(&hp);
        unsafe {
            hp.commit(at(a, 10 * 4096), 100 * 4096).unwrap();
            hp.commit(at(a, 60 * 4096), 70 * 4096).unwrap(); // overlaps
            hp.commit(b, 3 * 4096).unwrap();
            check(&hp);
            assert!(hp.decommit(at(a, 63 * 4096), 2 * 4096));
            assert!(hp.decommit(at(a, 0), 4096)); // never committed
            check(&hp);
            hp.fail_commit_after(Some(0));
            assert!(hp.commit(a, 4096).is_err());
            hp.fail_commit_after(None);
            hp.fail_decommit_after(Some(0));
            assert!(!hp.decommit(b, 4096));
            hp.fail_decommit_after(None);
            check(&hp);
            assert!(hp.release(a, 130 * 4096));
            check(&hp);
            assert_eq!(hp.committed_bytes(), Some(3 * 4096));
            assert!(hp.release(b, 3 * 4096));
        }
        check(&hp);
        assert_eq!(hp.reserved_bytes(), 0);
    }

    #[test]
    fn advise_is_counted_and_checked() {
        let hp = HeapPages::new();
        let p = hp.reserve(4096, 4096).unwrap();
        unsafe { hp.advise(p, 4096, PageHint::NoHugePages) };
        assert_eq!(hp.calls().advise, 1);
    }

    #[test]
    fn rejected_reserve_does_not_spend_budget() {
        let hp = HeapPages::new();
        hp.fail_reserve_after(Some(1));
        // Passes the argument checks but its layout exceeds `isize::MAX`.
        let len = (isize::MAX as usize + 1) - 4096;
        assert!(hp.reserve(len, 8192).is_err());
        let p = hp.reserve(4096, 4096).unwrap();
        assert!(hp.reserve(4096, 4096).is_err());
        assert_eq!(hp.calls().reserve, 1);
        // SAFETY: the live reservation just made.
        assert!(unsafe { hp.release(p, 4096) });
    }

    #[test]
    fn rejects_bad_reserve_arguments() {
        let hp = HeapPages::new();
        assert!(hp.reserve(0, 4096).is_err());
        assert!(hp.reserve(4097, 4096).is_err());
        assert!(hp.reserve(4096, 2048).is_err());
        assert!(hp.reserve(4096, 3 * 4096).is_err());
    }

    #[test]
    #[should_panic(expected = "not inside a live reservation")]
    fn decommit_outside_reservation_panics() {
        let hp = HeapPages::new();
        let p = hp.reserve(4096, 4096).unwrap();
        unsafe {
            hp.decommit(at(p, 4096), 4096);
        }
    }

    #[test]
    #[should_panic(expected = "not a live reservation")]
    fn double_release_panics() {
        let hp = HeapPages::new();
        let p = hp.reserve(4096, 4096).unwrap();
        unsafe {
            hp.release(p, 4096);
            hp.release(p, 4096);
        }
    }

    #[test]
    #[should_panic(expected = "not a live reservation")]
    fn release_with_wrong_len_panics() {
        let hp = HeapPages::new();
        let p = hp.reserve(8192, 4096).unwrap();
        // SAFETY: deliberately violates the contract; HeapPages refuses
        // (panics) before touching the block, which `Drop` then frees.
        unsafe {
            hp.release(p, 4096);
        }
    }

    #[test]
    #[should_panic(expected = "not page-aligned")]
    fn commit_misaligned_panics() {
        let hp = HeapPages::new();
        let p = hp.reserve(8192, 4096).unwrap();
        unsafe {
            let _ = hp.commit(at(p, 1), 4096);
        }
    }

    #[test]
    fn failures_are_counted() {
        let hp = HeapPages::new();
        assert!(hp.reserve(0, 4096).is_err());
        hp.fail_reserve_after(Some(0));
        assert!(hp.reserve(4096, 4096).is_err());
        hp.fail_reserve_after(None);
        let p = hp.reserve(4096, 4096).unwrap();
        hp.fail_commit_after(Some(0));
        unsafe {
            assert!(hp.commit(p, 4096).is_err());
            assert!(hp.release(p, 4096));
        }
        let c = hp.calls();
        assert_eq!((c.reserve, c.reserve_failed), (1, 2));
        assert_eq!((c.commit, c.commit_failed), (0, 1));
    }

    /// Storing provenance-carrying `NonNull` bases must not cost `Send`.
    #[test]
    fn heap_pages_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<HeapPages>();
    }

    /// `Drop` frees leaked reservations through their original pointers
    /// (MIRI checks the provenance).
    #[test]
    fn drop_frees_leaked_reservations() {
        let hp = HeapPages::new();
        let p = hp.reserve(8192, 4096).unwrap();
        // SAFETY: inside the live reservation.
        unsafe { p.as_ptr().write(1) };
        let _ = hp.reserve(4096, 4096).unwrap();
        assert_eq!(hp.live_reservations(), 2);
        drop(hp);
    }

    /// During unwinding a contract violation must not panic again (that
    /// aborts); the call is refused instead.
    #[cfg(feature = "std")]
    #[test]
    fn violation_while_unwinding_refuses_instead_of_aborting() {
        struct ReleaseTwiceOnDrop<'a>(&'a HeapPages, NonNull<u8>);
        impl Drop for ReleaseTwiceOnDrop<'_> {
            fn drop(&mut self) {
                unsafe {
                    assert!(self.0.release(self.1, 4096));
                    assert!(!self.0.release(self.1, 4096));
                    assert!(!self.0.decommit(self.1, 4096));
                }
            }
        }
        let hp = HeapPages::new();
        let p = hp.reserve(4096, 4096).unwrap();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = ReleaseTwiceOnDrop(&hp, p);
            panic!("outer");
        }));
        assert!(r.is_err());
        assert_eq!(hp.live_reservations(), 0);
    }
}
