//! `PageSource` — a provider of aligned virtual-memory reservations with
//! page-granular commit / decommit.
//!
//! [`OsBacked`](super::OsBacked) models *one* fixed region with a monotonic
//! commit watermark. A growable heap that commits and decommits arbitrary
//! page ranges inside many aligned reservations needs a different
//! capability, so `PageSource` is a separate trait. Like
//! [`FixedRange`](super::FixedRange) it is decoupled from
//! [`Allocator`](super::Allocator): a page source owns no allocator state, it
//! only talks to the OS (or, for tests, to the global allocator).
//!
//! The protocol for one reservation is:
//!
//! ```text
//! reserve(len, align) ──► [ commit(r) ─► use r ─► decommit(r) ]* ──► release(base, len)
//! ```
//!
//! where every `r` is a page-aligned sub-range of the reservation.

use core::ptr::NonNull;

use super::non_zero_layout::AllocError;

/// A usage hint passed to [`PageSource::advise`]. `#[non_exhaustive]`, so
/// new hints can be added without breaking implementors (which ignore hints
/// they do not know).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PageHint {
    /// The consumer commits and decommits this range at a granularity finer
    /// than a huge page, so backing it with transparent huge pages would make
    /// residency grow in huge-page steps and turn each decommit into a huge
    /// page split. `OsPages` maps this to `madvise(MADV_NOHUGEPAGE)` on
    /// Linux; elsewhere it is a no-op.
    NoHugePages,
}

/// Hands out aligned virtual-memory reservations and commits / decommits
/// pages inside them.
///
/// # Safety
///
/// Implementors guarantee:
///
/// 1. [`page_size`](Self::page_size) returns a non-zero power of two that
///    never changes for the lifetime of `self`.
/// 2. A successful [`reserve(len, align)`](Self::reserve) returns a pointer
///    aligned to `align` such that `[ptr, ptr + len)` is address space owned
///    exclusively by the caller and disjoint from every other live
///    reservation, until it is passed to [`release`](Self::release).
/// 3. After a successful [`commit`](Self::commit) (or, when
///    [`commit_is_implicit`](Self::commit_is_implicit) is `true`, at any time
///    after `reserve`), the committed range is readable and writable until it
///    is decommitted or its reservation released. Its *contents* are not
///    guaranteed: bytes never written since `reserve` (or since the last
///    `decommit`) may be uninitialised, so a consumer must write them
///    before reading them. (`OsPages` hands out zeroed pages on a fresh
///    reservation, and on Linux / Windows after a decommit too, but on
///    macOS / BSD a decommitted page may keep its old contents;
///    `HeapPages` hands out uninitialised memory, which MIRI flags if read.)
/// 4. [`decommit`](Self::decommit) and [`release`](Self::release) never read,
///    write, or change the state of any byte outside the range they are
///    given.
/// 5. [`commit_is_implicit`](Self::commit_is_implicit) returns the same value
///    for the lifetime of `self`, so a consumer may cache it.
/// 6. **No re-entry.** No method of `self` calls back into a consumer that
///    is using this source (for example by allocating from, or freeing
///    into, a heap built on it), directly or indirectly. A consumer calls
///    its source while its own bookkeeping is half-updated; a callback that
///    re-entered it could see that state and, for instance, receive a block
///    that is also being handed out by the outer call.
/// 7. When [`release`](Self::release) returns `false`, the reservation is
///    unchanged: still reserved, still committed where it was, and still
///    usable by the caller, who may retry the release later.
///
/// # Demand paging and overcommit
///
/// "Readable and writable" in clause 3 is an address-space promise, not a
/// promise of physical memory. When `commit_is_implicit()` is `true` (Unix),
/// a page gets physical memory on first touch, and under Linux overcommit
/// that touch can trigger the OOM killer (or `SIGBUS`) instead of an
/// [`AllocError`]. A consumer can only surface the failures the source
/// reports: a refused `reserve` or `commit`. On Windows `commit` charges
/// the commit limit up front, so the failure is an `AllocError`.
pub unsafe trait PageSource {
    /// Commit granularity in bytes — the OS page size for an OS-backed
    /// source. A non-zero power of two, constant for the lifetime of `self`.
    fn page_size(&self) -> usize;

    /// Reserve `len` bytes of address space aligned to `align`, *not*
    /// necessarily committed.
    ///
    /// Preconditions (an implementation returns `Err` if they fail):
    /// `align` is a power of two and `>= page_size()`; `len` is a non-zero
    /// multiple of `page_size()`.
    ///
    /// # Errors
    ///
    /// [`AllocError`] if the preconditions fail or the address space cannot
    /// be reserved. Nothing is reserved in that case.
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError>;

    /// Commit `[ptr, ptr + len)` so it can be read and written. Idempotent:
    /// committing an already-committed page succeeds.
    ///
    /// # Errors
    ///
    /// [`AllocError`] if the OS declines (e.g. the Windows commit limit is
    /// reached). On `Err` the caller must not touch any page of the range it
    /// had not already committed; pages that were committed before the call
    /// stay committed and keep their contents.
    ///
    /// # Safety
    ///
    /// `ptr` and `len` must be multiples of `page_size()`, `len > 0`, and
    /// `[ptr, ptr + len)` must lie inside one live reservation returned by
    /// this source.
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError>;

    /// Give the physical pages of `[ptr, ptr + len)` back to the OS — and on
    /// Windows the commit charge too. The range stays reserved; its contents
    /// are lost and must be treated as uninitialised until the range is
    /// committed again and re-initialised.
    ///
    /// Returns `false` if the OS refused. The caller must then keep treating
    /// the range as committed (it still is).
    ///
    /// # Safety
    ///
    /// Same range preconditions as [`commit`](Self::commit). No live object
    /// may overlap the range: its contents are destroyed.
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool;

    /// Release a whole reservation, committed or not.
    ///
    /// Returns `false` if the OS refused. The reservation is then unchanged
    /// and still live (safety clause 7): the caller may keep using it and
    /// retry the release later; if it never succeeds the address space is
    /// leaked.
    ///
    /// # Safety
    ///
    /// `(ptr, len)` must be exactly a pair previously returned by / passed to
    /// a successful [`reserve`](Self::reserve) on this source, not yet
    /// released. No live object may lie inside it.
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool;

    /// `true` if [`commit`](Self::commit) is a no-op because pages are
    /// committed on first touch (demand paging on Unix, or a heap-backed
    /// test source). Lets a consumer skip the call on its hot path. The
    /// default is the conservative `false`.
    #[inline]
    fn commit_is_implicit(&self) -> bool {
        false
    }

    /// Advise the source how a range will be used. Purely a hint: it never
    /// changes contents, commit state or correctness, and a source may
    /// ignore it (the default does). See [`PageHint`].
    ///
    /// # Safety
    ///
    /// `[ptr, ptr + len)` must be a page-aligned, non-empty range inside one
    /// live reservation returned by this source.
    #[inline]
    unsafe fn advise(&self, ptr: NonNull<u8>, len: usize, hint: PageHint) {
        let _ = (ptr, len, hint);
    }
}

// SAFETY: every method forwards to `P`, which upholds the contract.
unsafe impl<P: PageSource + ?Sized> PageSource for &P {
    #[inline]
    fn page_size(&self) -> usize {
        (**self).page_size()
    }
    #[inline]
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError> {
        (**self).reserve(len, align)
    }
    #[inline]
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError> {
        // SAFETY: forwarded; the caller upholds `commit`'s contract.
        unsafe { (**self).commit(ptr, len) }
    }
    #[inline]
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool {
        // SAFETY: forwarded; the caller upholds `decommit`'s contract.
        unsafe { (**self).decommit(ptr, len) }
    }
    #[inline]
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool {
        // SAFETY: forwarded; the caller upholds `release`'s contract.
        unsafe { (**self).release(ptr, len) }
    }
    #[inline]
    fn commit_is_implicit(&self) -> bool {
        (**self).commit_is_implicit()
    }
    #[inline]
    unsafe fn advise(&self, ptr: NonNull<u8>, len: usize, hint: PageHint) {
        // SAFETY: forwarded; the caller upholds `advise`'s contract.
        unsafe { (**self).advise(ptr, len, hint) }
    }
}
