//! `HeapPages` — a `PageSource` over the global allocator. See [`HeapPages`].

use alloc::alloc::{alloc, dealloc, Layout};
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};
use core::ptr::NonNull;

use forge_alloc_core::{AllocError, PageSource};

/// Call counts recorded by a [`HeapPages`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageCalls {
    /// Successful `reserve` calls.
    pub reserve: usize,
    /// Successful `commit` calls.
    pub commit: usize,
    /// Successful `decommit` calls (a refused contract violation is not
    /// counted).
    pub decommit: usize,
    /// Successful `release` calls (a refused contract violation is not
    /// counted).
    pub release: usize,
    /// Failed `reserve` calls (bad arguments, injected failure, or the
    /// global allocator returning null).
    pub reserve_failed: usize,
    /// Failed `commit` calls (injected failure or contract violation).
    pub commit_failed: usize,
}

/// A [`PageSource`] over the global allocator, for MIRI, tests and
/// `no_std + alloc` targets.
///
/// - `reserve` allocates an aligned block from the global allocator.
/// - `commit` is a no-op that only checks and counts (by default [`commit_is_implicit`](PageSource::commit_is_implicit)
///   is `true`): the block is always accessible.
/// - `decommit` overwrites the range with [`HeapPages::POISON`], so a consumer
///   that reads decommitted memory sees obvious garbage in tests.
/// - `release` frees the block.
///
/// It also checks the trait contract (every range must lie inside a live
/// reservation, page-aligned) and panics on a violation, counts every call,
/// and can inject failures into `reserve` and `commit`, which makes it the
/// backing for consumer tests (e.g. proving a heap batches its decommits, or
/// surfaces `AllocError` with its state unchanged).
///
/// `!Sync` (interior `Cell`/`RefCell` bookkeeping); share it between several
/// consumers on one thread through `&HeapPages`, which is also a
/// `PageSource`.
#[derive(Debug)]
pub struct HeapPages {
    page: usize,
    /// Live reservations: `(base, len, align)`. The base keeps the
    /// allocation's provenance, so `Drop` frees through the original pointer
    /// rather than one rebuilt from an integer (which MIRI cannot track).
    live: RefCell<Vec<(NonNull<u8>, usize, usize)>>,
    calls: Cell<PageCalls>,
    /// Remaining successful `reserve` calls before every call fails;
    /// `None` = never fail.
    reserve_budget: Cell<Option<usize>>,
    /// Same for `commit`.
    commit_budget: Cell<Option<usize>>,
    /// What `commit_is_implicit` reports (default `true`).
    implicit_commit: Cell<bool>,
}

impl HeapPages {
    /// Byte written over decommitted ranges.
    pub const POISON: u8 = 0xD7;

    /// A source with a 4 KiB page size.
    pub fn new() -> Self {
        Self::with_page_size(4096)
    }

    /// A source with the given page size.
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
            live: RefCell::new(Vec::new()),
            calls: Cell::new(PageCalls::default()),
            reserve_budget: Cell::new(None),
            commit_budget: Cell::new(None),
            implicit_commit: Cell::new(true),
        }
    }

    /// Call counts so far.
    pub fn calls(&self) -> PageCalls {
        self.calls.get()
    }

    /// Number of reservations not yet released (leak check).
    pub fn live_reservations(&self) -> usize {
        self.live.borrow().len()
    }

    /// Let the next `n` `reserve` calls succeed and every later one fail;
    /// `None` removes the limit.
    pub fn fail_reserve_after(&self, n: Option<usize>) {
        self.reserve_budget.set(n);
    }

    /// Let the next `n` `commit` calls succeed and every later one fail;
    /// `None` removes the limit. A consumer that honours
    /// [`commit_is_implicit`](PageSource::commit_is_implicit) skips `commit`
    /// while it reports `true`; call
    /// [`set_commit_implicit(false)`](Self::set_commit_implicit) to exercise it.
    pub fn fail_commit_after(&self, n: Option<usize>) {
        self.commit_budget.set(n);
    }

    /// Choose what [`commit_is_implicit`](PageSource::commit_is_implicit)
    /// reports. `false` emulates a Windows-style source, so a consumer's
    /// explicit `commit` calls can be counted and failed in tests.
    ///
    /// # Panics
    ///
    /// If any reservation is live: the [`PageSource`] contract requires
    /// `commit_is_implicit` to be constant while a consumer may have cached
    /// it, so set it before the first `reserve`.
    pub fn set_commit_implicit(&self, implicit: bool) {
        assert_eq!(
            self.live_reservations(),
            0,
            "HeapPages::set_commit_implicit: must be called before the first reserve"
        );
        self.implicit_commit.set(implicit);
    }

    fn take_budget(budget: &Cell<Option<usize>>) -> bool {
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

    /// `reserve` without the failure counter; see [`PageSource::reserve`].
    fn try_reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        if len == 0 || len % self.page != 0 || !align.is_power_of_two() || align < self.page {
            return Err(AllocError);
        }
        let layout = Layout::from_size_align(len, align).map_err(|_| AllocError)?;
        // Only a call that would otherwise succeed spends the budget, so
        // `fail_reserve_after(Some(n))` means exactly `n` more reservations.
        if self.reserve_budget.get() == Some(0) {
            return Err(AllocError);
        }
        // SAFETY: `layout` has non-zero size.
        let p = NonNull::new(unsafe { alloc(layout) }).ok_or(AllocError)?;
        let spent = Self::take_budget(&self.reserve_budget);
        debug_assert!(spent);
        self.live.borrow_mut().push((p, len, align));
        self.bump(|c| c.reserve += 1);
        Ok(p)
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

    /// `true` if `[ptr, ptr + len)` is a non-empty page-aligned sub-range of
    /// one live reservation. Otherwise reports a [violation](Self::violation)
    /// and returns `false`.
    fn check_range(&self, op: &str, ptr: NonNull<u8>, len: usize) -> bool {
        let p = ptr.as_ptr().addr();
        if len == 0 || p % self.page != 0 || len % self.page != 0 {
            Self::violation(format_args!(
                "HeapPages::{op}: range {p:#x}+{len:#x} is empty or not page-aligned"
            ));
            return false;
        }
        let inside = self.live.borrow().iter().any(|&(base, rlen, _)| {
            let base = base.as_ptr().addr();
            p >= base && p - base <= rlen && len <= rlen - (p - base)
        });
        if !inside {
            Self::violation(format_args!(
                "HeapPages::{op}: range {p:#x}+{len:#x} is not inside a live reservation"
            ));
        }
        inside
    }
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
        // Free anything the consumer leaked, so tests under MIRI report the
        // consumer's leak through `live_reservations` rather than as a
        // MIRI leak error here.
        for (base, len, align) in self.live.get_mut().drain(..) {
            // SAFETY: allocated in `reserve` with exactly this layout.
            unsafe { dealloc(base.as_ptr(), Layout::from_size_align_unchecked(len, align)) };
        }
    }
}

// SAFETY: `reserve` hands out fresh global-allocator blocks of the requested
// size and alignment, disjoint by the allocator's contract, and always
// accessible until `release`; `decommit` writes only inside the given range
// (checked); `release` frees exactly the block named.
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
        if !self.check_range("commit", ptr, len) || !Self::take_budget(&self.commit_budget) {
            self.bump(|c| c.commit_failed += 1);
            return Err(AllocError);
        }
        self.bump(|c| c.commit += 1);
        Ok(())
    }

    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        if !self.check_range("decommit", ptr, len) {
            return false;
        }
        // SAFETY: checked to lie inside a live block we own; the caller
        // guarantees no live object overlaps it.
        unsafe { core::ptr::write_bytes(ptr.as_ptr(), Self::POISON, len) };
        self.bump(|c| c.decommit += 1);
        true
    }

    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        let p = ptr.as_ptr().addr();
        let mut live = self.live.borrow_mut();
        let Some(idx) = live
            .iter()
            .position(|&(base, rlen, _)| base.as_ptr().addr() == p && rlen == len)
        else {
            drop(live);
            Self::violation(format_args!(
                "HeapPages::release: {p:#x}+{len:#x} is not a live reservation"
            ));
            return false;
        };
        let (_, _, align) = live.swap_remove(idx);
        drop(live);
        // SAFETY: allocated in `reserve` with exactly this size and alignment.
        unsafe { dealloc(ptr.as_ptr(), Layout::from_size_align_unchecked(len, align)) };
        self.bump(|c| c.release += 1);
        true
    }

    #[inline]
    fn commit_is_implicit(&self) -> bool {
        self.implicit_commit.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_aligned_decommit_poisons_release_frees() {
        let hp = HeapPages::new();
        let p = hp.reserve(64 << 10, 64 << 10).unwrap();
        assert_eq!(p.as_ptr() as usize % (64 << 10), 0);
        unsafe {
            core::ptr::write_bytes(p.as_ptr(), 1, 64 << 10);
            let q = NonNull::new_unchecked(p.as_ptr().add(4096));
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
                commit: 0,
                decommit: 1,
                release: 1,
                reserve_failed: 0,
                commit_failed: 0,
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
            let q = NonNull::new_unchecked(p.as_ptr().add(4096));
            hp.decommit(q, 4096);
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
            let q = NonNull::new_unchecked(p.as_ptr().add(1));
            let _ = hp.commit(q, 4096);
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

    #[test]
    #[should_panic(expected = "before the first reserve")]
    fn set_commit_implicit_with_live_reservation_panics() {
        let hp = HeapPages::new();
        let _p = hp.reserve(4096, 4096).unwrap();
        hp.set_commit_implicit(false);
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

    #[test]
    fn set_commit_implicit_before_reserve() {
        let hp = HeapPages::new();
        hp.set_commit_implicit(false);
        assert!(!hp.commit_is_implicit());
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
