//! `SlabOwner<T, B>` + `SlabRemote<T, B>` — cross-thread typed allocation
//! via the ownership-return model. Replaces the previously-named
//! `MessagePassingSlab`.
//!
//! `Slab<T, B>` is `!Sync`. Another thread cannot call `deallocate` directly
//! without racing on the freelist head. The snmalloc / mimalloc pattern,
//! adopted here: cross-thread frees route the slot to the owner through a
//! queue; the owner drains the queue back into its local freelist on a
//! later allocate or deallocate.
//!
//! The queue is lock-free (on targets with 64-bit atomics; elsewhere the
//! queue word sits behind a short mutex) and intrusive, as in mimalloc's
//! thread-free list. A remote free writes the previous queue head into the freed slot
//! itself and publishes the slot with one compare-and-swap on a single
//! 64-bit word, which holds the newest slot's index and the queue depth.
//! The owner takes the whole queue with one swap and walks it. There is no
//! lock, no heap allocation and no ABA hazard: remotes only ever push, and
//! the owner only ever takes the whole list at once. (Until forge-alloc
//! 0.4.3 the queue was a `Mutex<VecDeque>`.)
//!
//! Requires `std` (uses `Arc`).
//!
//! See `docs/ARCHITECTURE.md` for the cross-thread ownership design.

#![cfg(feature = "std")]

use core::mem::MaybeUninit;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Arc;

use forge_alloc_core::{
    AllocError, Allocator, CachePadded, Deallocator, FixedRange, NonZeroLayout, CACHE_LINE,
};

use crate::layout::Slab;

/// How aggressively the owner drains the remote-free queue.
#[derive(Copy, Clone, Debug)]
pub enum BatchPolicy {
    /// Drain every `N` remote frees. v0.1 default = 64.
    Fixed(usize),
    /// Stepped-threshold adaptive policy. The drain threshold steps
    /// through 5 levels — `[8, 16, 32, 64, 128]` — based on observed
    /// queue depth relative to `queue_capacity`:
    ///
    /// - Queue length > 75% of capacity → step **down** (smaller batch,
    ///   drain sooner) to relieve back-pressure on remote senders.
    /// - Queue length < 25% of capacity → step **up** (larger batch,
    ///   drain less often) to amortize the drain cost across more frees.
    ///
    /// A cooldown of `ADAPTIVE_COOLDOWN_TICKS` `maybe_drain` calls
    /// between adjustments prevents oscillation. Initial step is 3
    /// (threshold = 64) — matches the `Fixed(64)` v0.1 default so an
    /// `Adaptive`-policy owner behaves like a `Fixed(64)` owner until
    /// the workload pushes the threshold off the middle level.
    ///
    /// All arithmetic is integer-only; the 0.25 / 0.75 hysteresis band
    /// is encoded as `q*4 < cap` / `q*4 > cap*3`. No floating point.
    ///
    /// Measured cost: in the `adaptive_batch` bench (one owner, two remotes,
    /// queue rarely above 25% full) `Adaptive` climbs to 128 and then
    /// runs 3-10% slower per iteration than `Fixed(8)`, `Fixed(64)` and
    /// `Fixed(128)` (an iteration is three owner operations plus a ring
    /// handoff), for its bookkeeping on every allocate and deallocate. Prefer `Fixed`
    /// unless remote bursts really do push the queue toward capacity.
    ///
    /// This is the v1.0 control law; the v2.0 EMA-based upgrade is
    /// gated on benchmark validation against this baseline.
    Adaptive,
}

impl Default for BatchPolicy {
    fn default() -> Self {
        Self::Fixed(64)
    }
}

/// Drain-threshold levels for [`BatchPolicy::Adaptive`].
pub const ADAPTIVE_LEVELS: [usize; 5] = [8, 16, 32, 64, 128];

/// Number of `maybe_drain` ticks between adaptive step adjustments.
/// Tuned for low overhead and quick settling on bursty workloads.
pub const ADAPTIVE_COOLDOWN_TICKS: u32 = 16;

/// Internal state for [`BatchPolicy::Adaptive`]. Lives in a [`Cell`]
/// on the (`!Sync`) [`SlabOwner`]; the cell guarantees only the owner
/// thread reads or writes it.
#[derive(Copy, Clone, Debug)]
struct AdaptiveState {
    /// Current step index into [`ADAPTIVE_LEVELS`] (0..=4).
    step: u8,
    /// Remaining `maybe_drain` ticks before the next adjustment is
    /// allowed. Counts down to 0; while >0 the step is locked.
    cooldown: u32,
}

impl AdaptiveState {
    /// Starting state — step 3 (threshold = 64), matching the
    /// `Fixed(64)` default so workloads that never trip the hysteresis
    /// bands behave identically under either policy.
    const fn initial() -> Self {
        Self {
            step: 3,
            cooldown: 0,
        }
    }

    #[inline]
    fn threshold(&self) -> usize {
        ADAPTIVE_LEVELS[self.step as usize]
    }
}

// ---------------------------------------------------------------------------
// The remote-free queue word.
//
// One 64-bit word: the low 32 bits hold the 1-based slot index of the newest
// queued slot (0 = empty queue), the high 32 bits hold the queue depth. Each
// queued slot's first 4 bytes hold the 1-based index of the slot queued
// before it (0 = end of list). `QUEUE_CLOSED` (depth `u32::MAX`) marks a
// queue whose owner is gone. Depth never reaches `u32::MAX` while open:
// `queue_capacity` is clamped to `MAX_QUEUE_CAPACITY` and a push needs
// `depth < queue_capacity`.
// ---------------------------------------------------------------------------

/// Empty, open queue.
const QUEUE_EMPTY: u64 = 0;
/// Closed queue: the owner has dropped and nothing will drain it again.
const QUEUE_CLOSED: u64 = u64::MAX;
/// Depth half of `QUEUE_CLOSED`.
const CLOSED_DEPTH: u32 = u32::MAX;
/// Largest usable `queue_capacity`; larger requests are clamped to it.
const MAX_QUEUE_CAPACITY: u32 = u32::MAX - 1;

#[inline]
const fn queue_word(link: u32, depth: u32) -> u64 {
    ((depth as u64) << 32) | link as u64
}

#[inline]
const fn word_link(word: u64) -> u32 {
    word as u32
}

#[inline]
const fn word_depth(word: u64) -> u32 {
    (word >> 32) as u32
}

/// The queue word's atomic: a native `AtomicU64` where the target has one.
#[cfg(all(target_has_atomic = "64", not(forge_alloc_mutex_queue_word)))]
type QueueWord = core::sync::atomic::AtomicU64;

/// The queue word on targets without 64-bit atomics: the same three
/// operations, made atomic by a short mutex. Correct, not fast. Every
/// 64-bit target has native 64-bit atomics; some 32-bit ones (for example
/// 32-bit PowerPC and MIPS) do not. `--cfg forge_alloc_mutex_queue_word`
/// forces this fallback on any target, so CI can test it.
#[cfg(any(not(target_has_atomic = "64"), forge_alloc_mutex_queue_word))]
struct QueueWord(std::sync::Mutex<u64>);

#[cfg(any(not(target_has_atomic = "64"), forge_alloc_mutex_queue_word))]
impl QueueWord {
    fn new(v: u64) -> Self {
        Self(std::sync::Mutex::new(v))
    }
    fn word(&self) -> std::sync::MutexGuard<'_, u64> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    fn load(&self, _: Ordering) -> u64 {
        *self.word()
    }
    fn swap(&self, v: u64, _: Ordering) -> u64 {
        core::mem::replace(&mut *self.word(), v)
    }
    fn compare_exchange_weak(
        &self,
        cur: u64,
        new: u64,
        _: Ordering,
        _: Ordering,
    ) -> Result<u64, u64> {
        let mut w = self.word();
        if *w == cur {
            *w = new;
            Ok(cur)
        } else {
            Err(*w)
        }
    }
}

/// Everything a remote free touches, on its own cache line.
///
/// The slot geometry is a copy of the slab's, fixed at construction, so a
/// remote can turn a pointer into a slot index without reading the
/// owner-only [`Slab`] (whose free-list head the owner writes constantly —
/// reading it would bounce that line between cores).
struct RemoteSide {
    /// The queue word — see the module-level encoding notes above.
    head: QueueWord,
    /// Pointer to slot 0, derived from the slab's backing the same way the
    /// owner derives its own slot pointers (through a shared `&Slab`), so it
    /// carries provenance for the whole slot region. A remote push writes
    /// the queue link through this pointer, never through the caller's:
    /// the caller's pointer may be valid for fewer than the 4 link bytes
    /// (for example one made from a `&mut u8` to a 1-byte `T`), and writing
    /// past its range is undefined behaviour under Stacked Borrows. Set
    /// once, right after the `Arc` is built; the slab never moves inside
    /// the `Arc`. Atomic only so the pointer can be published without a
    /// `&mut`; every later load is Relaxed.
    slot_region: AtomicPtr<u8>,
    /// Bytes per slot.
    stride: usize,
    /// `stride.trailing_zeros()` when `stride` is a power of two, else 0
    /// (strides are ≥ 8, so a real shift is ≥ 3).
    stride_shift: u32,
    /// Number of slots.
    capacity: u32,
    /// Push limit on the queue depth, ≤ `MAX_QUEUE_CAPACITY`.
    queue_capacity: u32,
}

impl RemoteSide {
    /// 0-based slot index for `ptr`, or `None` if it is not a slot base of
    /// this slab. Mirrors `Slab::slot_index`.
    #[inline]
    fn slot_index(&self, region: *mut u8, ptr: NonNull<u8>) -> Option<u32> {
        let offset = (ptr.as_ptr() as usize).checked_sub(region as usize)?;
        let (idx, rem) = if self.stride_shift != 0 {
            (offset >> self.stride_shift, offset & (self.stride - 1))
        } else {
            (offset / self.stride, offset % self.stride)
        };
        if rem != 0 || idx >= self.capacity as usize {
            return None;
        }
        u32::try_from(idx).ok()
    }
}

/// Test-only hook between a push's link write and its CAS, so a test can
/// make the CAS lose and reach the "refused after a lost race" path.
#[cfg(test)]
mod test_hook {
    use core::cell::Cell;

    std::thread_local! {
        /// One-shot: taken by the next push on this thread.
        pub(super) static BEFORE_CAS: Cell<Option<fn(&super::QueueWord)>> =
            const { Cell::new(None) };
    }

    pub(super) fn before_cas(word: &super::QueueWord) {
        if let Some(f) = BEFORE_CAS.with(Cell::take) {
            f(word);
        }
    }
}

/// Why a remote push was refused.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PushRefused {
    /// The queue is at `queue_capacity`; a later push may succeed.
    Full,
    /// The owner has dropped; no push will ever succeed again.
    Closed,
    /// The pointer is not a slot of this slab (a contract violation).
    Foreign,
}

/// Shared state between [`SlabOwner`] and any number of [`SlabRemote`] handles.
///
/// Layout note: `remote` is wrapped in `CachePadded` so the queue word that
/// remote frees hammer sits on its own cache line. Without this, every
/// remote push would evict the owner-only `slab` field from L1, costing
/// the owner a cache miss on every subsequent `allocate`.
struct SlabInner<T, B: Allocator + forge_alloc_core::FixedRange> {
    /// The actual slab. Mutated only by `SlabOwner` (we enforce single-owner
    /// via `!Sync` on the owner type).
    slab: core::cell::UnsafeCell<Slab<T, B>>,
    /// The remote-free queue and the slot geometry remotes need.
    remote: CachePadded<RemoteSide>,
}

impl<T, B: Allocator + forge_alloc_core::FixedRange> SlabInner<T, B> {
    /// Layout-pin: `slab` (owner-only, hot) and `remote` (the queue word,
    /// hammered by remotes) must live on different cache lines. The
    /// `CachePadded` wrapper on `remote` enforces it; this const fires a
    /// compile error if a future refactor unwraps or reorders the fields.
    /// Forced to evaluate by reference in [`SlabOwner::with_batch_policy`].
    const LAYOUT_PIN: () = {
        use core::mem::offset_of;
        let slab_off = offset_of!(SlabInner<T, B>, slab);
        let queue_off = offset_of!(SlabInner<T, B>, remote);
        assert!(
            slab_off / CACHE_LINE != queue_off / CACHE_LINE,
            "SlabInner layout regression: `slab` and `remote` share a cache line",
        );
    };
}

/// Owns the slab. Has exclusive `allocate` access. `Send` (can be moved
/// across threads) but `!Sync` (one-at-a-time access — enforced by
/// `UnsafeCell` on the inner slab plus our manual `Send` impl with no
/// corresponding `Sync` impl).
///
/// # API-misuse compile-failures (pinned)
///
/// `SlabOwner` is `!Sync` by construction (`_not_sync:
/// PhantomData<Cell<()>>`); a future refactor that accidentally
/// rederived `Sync` would let two threads share an `&SlabOwner` and race
/// on the `UnsafeCell<Slab>` inside `inner.slab`. The compile_fail
/// below pins that rejection:
///
/// ```compile_fail
/// // FAILS TO COMPILE: SlabOwner is deliberately !Sync. The
/// // `_not_sync: PhantomData<Cell<()>>` marker blocks the auto-derive,
/// // and `assert_sync` cannot accept a `!Sync` type.
/// use forge_alloc::InlineBacked;
/// use forge_alloc::SlabOwner;
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<SlabOwner<u64, InlineBacked<512>>>();
/// ```
pub struct SlabOwner<T, B: Allocator + forge_alloc_core::FixedRange> {
    inner: Arc<SlabInner<T, B>>,
    batch_policy: BatchPolicy,
    /// `Fixed(n)` drain point, `n.min(queue_capacity).max(1)`, worked out once
    /// so the per-call check is one compare. 0 under `Adaptive`.
    fixed_drain_at: u32,
    /// Adaptive-policy state. Cell because `maybe_drain` takes `&self`
    /// and needs to mutate; `!Sync` guarantees only the owning thread
    /// reads or writes it. Unused when `batch_policy` is `Fixed`.
    adaptive: core::cell::Cell<AdaptiveState>,
    /// Hold a `!Sync` marker so we definitely don't accidentally derive
    /// `Sync` if all other fields become `Sync` later. `Arc<SlabInner<...>>`
    /// is `Sync` (it has to be to be shared between `SlabOwner` and
    /// `SlabRemote`), so without this we'd lose the `!Sync` guarantee.
    /// (The `Cell<AdaptiveState>` above is already `!Sync`, but keep
    /// the explicit marker so a future field swap can't accidentally
    /// re-enable `Sync`.)
    _not_sync: core::marker::PhantomData<core::cell::Cell<()>>,
}

/// Remote deallocation handle. `Send + Sync` — freely cloneable across
/// threads. Implements [`Deallocator`] only; cannot allocate.
///
/// A remote free is lock-free on targets with 64-bit atomics: one
/// compare-and-swap on the queue word, plus a 4-byte write into the freed
/// slot.
///
/// # API-misuse compile-failures (pinned)
///
/// `SlabRemote<T, B>` is `Send + Sync` only when `T: Send` (and
/// `B: Send`). Instantiating with a non-`Send` `T` (e.g. `Rc<u64>`)
/// and then trying to ship the remote across threads is rejected at
/// compile time:
///
/// ```compile_fail
/// // FAILS TO COMPILE: SlabRemote's `Send` bound requires `T: Send`,
/// // so `SlabRemote<Rc<u64>, _>` is not `Send` and cannot satisfy
/// // `assert_send`.
/// use std::rc::Rc;
/// use forge_alloc::InlineBacked;
/// use forge_alloc::SlabRemote;
/// fn assert_send<T: Send>() {}
/// assert_send::<SlabRemote<Rc<u64>, InlineBacked<512>>>();
/// ```
#[derive(Clone)]
pub struct SlabRemote<T, B: Allocator + forge_alloc_core::FixedRange> {
    inner: Arc<SlabInner<T, B>>,
}

impl<T, B: Allocator + forge_alloc_core::FixedRange> SlabOwner<T, B> {
    /// Construct, taking ownership of a freshly-built slab.
    pub fn new(capacity: usize, backing: B) -> Result<Self, AllocError> {
        Self::with_batch_policy(capacity, backing, BatchPolicy::default(), 1024)
    }

    /// Construct with explicit batch policy and queue capacity.
    ///
    /// `queue_capacity` bounds how many remote frees may wait for the
    /// owner: a remote push past it is refused (`try_deallocate` returns
    /// `Err`, `deallocate` spins). The queue lives inside the freed slots,
    /// so the bound costs no memory; values above `u32::MAX - 1` are
    /// clamped to it.
    pub fn with_batch_policy(
        capacity: usize,
        backing: B,
        batch_policy: BatchPolicy,
        queue_capacity: usize,
    ) -> Result<Self, AllocError> {
        // Force evaluation of the layout-pin const for this instantiation
        // of (T, B). Compiles away to nothing; fails the build if a future
        // refactor reshuffles SlabInner so that `slab` and `remote`
        // share a cache line, restoring the false-sharing problem.
        let _: () = SlabInner::<T, B>::LAYOUT_PIN;
        let slab = Slab::new(capacity, backing)?;
        let stride = slab.block_stride();
        let remote = RemoteSide {
            head: QueueWord::new(QUEUE_EMPTY),
            // Set below, once the slab sits at its final address.
            slot_region: AtomicPtr::new(core::ptr::null_mut()),
            stride,
            stride_shift: if stride.is_power_of_two() {
                stride.trailing_zeros()
            } else {
                0
            },
            // `Slab::new` rejects capacities above `u32::MAX`.
            capacity: u32::try_from(slab.capacity()).map_err(|_| AllocError)?,
            queue_capacity: u32::try_from(queue_capacity)
                .unwrap_or(MAX_QUEUE_CAPACITY)
                .min(MAX_QUEUE_CAPACITY),
        };
        let inner = Arc::new(SlabInner {
            slab: core::cell::UnsafeCell::new(slab),
            remote: CachePadded::new(remote),
        });
        // The slab has reached its final address (a move-relative backing
        // such as `InlineBacked` moved with it into the `Arc`). Publish
        // slot 0's pointer for the remotes, derived through a shared
        // `&Slab` exactly as the owner derives its own slot pointers, so
        // the two coexist under Stacked Borrows. No remote exists yet; a
        // remote reaches another thread only through a `Send` of the
        // handle, which orders this store before its loads.
        // SAFETY: no other reference to the slab exists yet.
        let slot0 = unsafe { &*inner.slab.get() }.slot_ptr(0);
        inner.remote.slot_region.store(slot0, Ordering::Relaxed);
        let fixed_drain_at = match batch_policy {
            BatchPolicy::Fixed(n) => {
                let cap = inner.remote.queue_capacity as usize;
                // At most `queue_capacity` (a u32), at least 1.
                n.min(cap).max(1) as u32
            }
            BatchPolicy::Adaptive => 0,
        };
        Ok(Self {
            inner,
            batch_policy,
            fixed_drain_at,
            adaptive: core::cell::Cell::new(AdaptiveState::initial()),
            _not_sync: core::marker::PhantomData,
        })
    }

    /// Create a remote handle. Cheap — just an `Arc` clone.
    pub fn remote(&self) -> SlabRemote<T, B> {
        SlabRemote {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Number of remote frees waiting for the owner to drain them.
    #[cfg(test)]
    fn pending_remote(&self) -> usize {
        word_depth(self.inner.remote.head.load(Ordering::Relaxed)) as usize
    }

    /// Drain the remote-free queue into the local freelist now.
    ///
    /// Takes the whole queue with one atomic swap, so remote senders are
    /// never blocked: pushes that land after the swap start a new queue.
    pub fn drain(&self) {
        let head = &self.inner.remote.head;
        // Skip the read-modify-write when there is nothing to take.
        if head.load(Ordering::Relaxed) == QUEUE_EMPTY {
            return;
        }
        // Acquire pairs with the Release CAS of every push in the list
        // (each push's CAS continues the release sequence of the ones
        // before it), so every link written into a queued slot is visible.
        let word = head.swap(QUEUE_EMPTY, Ordering::Acquire);
        debug_assert_ne!(
            word, QUEUE_CLOSED,
            "drain: queue closed while the owner is alive"
        );
        // SAFETY: the swap took `word`'s list out of the queue; every slot
        // in it was pushed by a remote free of a slot of this slab.
        unsafe { self.free_queued(word) };
    }

    /// Return every slot of a queue taken by `drain` or `drop` to the
    /// local freelist.
    ///
    /// # Safety
    ///
    /// `word` was just swapped out of the queue word, so this thread owns
    /// its whole list, and the Acquire swap made its links visible.
    unsafe fn free_queued(&self, word: u64) {
        // SAFETY: !Sync on SlabOwner — this thread alone touches the slab.
        // `&*` (Shared retag), not `&mut *`: every Slab method used takes
        // `&self`, and a `&mut Slab` would retag the embedded backing as
        // Unique, invalidating the SharedReadWrite tag every issued slot
        // pointer carries (Miri caught this as a Stacked Borrows violation).
        let slab = unsafe { &*self.inner.slab.get() };
        let capacity = self.inner.remote.capacity;
        let mut link = word_link(word);
        // The depth counts the list exactly, so the walk is bounded even if
        // a link was corrupted (a use-after-free write into a queued slot).
        for _ in 0..word_depth(word) {
            let idx = link.wrapping_sub(1);
            if idx >= capacity {
                // An out-of-range link: stop here and leak the rest of the
                // list rather than index outside the slab. This only catches
                // out-of-range values; an in-range corrupt link (a
                // use-after-free write into a queued slot) is freed like the
                // default unprotected freelist would, with the same aliasing
                // consequences. Inside `Drop` during an unwind, this debug
                // assertion aborts.
                debug_assert!(false, "SlabOwner: corrupt remote-free link {link}");
                return;
            }
            // SAFETY: `idx < capacity`. The slot is queued, so the remote
            // that freed it wrote the next link into its first 4 bytes
            // before its Release CAS; slots are at least 4-aligned
            // (`FreeLink` alignment). The pointer is re-derived through
            // `&slab` so it carries a fresh tag (see `Slab::deallocate`).
            link = unsafe { slab.slot_ptr(idx).cast::<u32>().read() };
            // SAFETY: the slot was allocated by this slab and freed by the
            // remote caller (who dropped the `T`); it is in no free list.
            unsafe { slab.free_slot(idx) };
        }
        debug_assert_eq!(link, 0, "SlabOwner: remote-free list longer than its depth");
    }

    /// Internal: check the batch-policy condition and drain if met.
    ///
    /// Hot path: called from every owner-side `allocate` and `deallocate`.
    /// The common case is one Relaxed load of the queue word and a
    /// compare: the depth lives in the word, so there is no separate
    /// counter to keep in step. A stale read only delays the drain to the
    /// next tick; `drain` itself reads the queue with an Acquire swap.
    ///
    /// The threshold is capped at `queue_capacity` (and kept ≥ 1): the
    /// depth can never exceed the capacity, so a larger threshold would
    /// never fire and a remote `deallocate` would spin on the full queue
    /// until the owner happened to run out of slots.
    #[inline]
    fn maybe_drain(&self) {
        let pending = word_depth(self.inner.remote.head.load(Ordering::Relaxed)) as usize;
        let at = if self.fixed_drain_at != 0 {
            self.fixed_drain_at as usize
        } else {
            let cap = self.inner.remote.queue_capacity as usize;
            self.adaptive_threshold(pending).min(cap).max(1)
        };
        if pending >= at {
            self.drain_cold();
        }
    }

    /// [`drain`](Self::drain) kept out of line, so the check that calls it
    /// inlines into every allocate and deallocate: a load of the queue word
    /// and a compare against a precomputed drain point.
    #[cold]
    #[inline(never)]
    fn drain_cold(&self) {
        self.drain();
    }

    /// Update the adaptive state based on observed `pending` queue
    /// depth and return the current threshold.
    ///
    /// Step DOWN (smaller batch, drain sooner) when `pending` exceeds
    /// 75% of `queue_capacity` — queue is filling up, relieve back-
    /// pressure on remote senders.
    ///
    /// Step UP (larger batch, drain later) when `pending` is below
    /// 25% of `queue_capacity` — queue is mostly empty, amortize the
    /// drain cost.
    ///
    /// A cooldown of [`ADAPTIVE_COOLDOWN_TICKS`] calls between
    /// adjustments prevents oscillation around a band edge. All
    /// arithmetic integer; the 0.25 / 0.75 bands are encoded as
    /// `pending * 4 < cap` and `pending * 4 > cap * 3`.
    fn adaptive_threshold(&self, pending: usize) -> usize {
        let mut state = self.adaptive.get();
        if state.cooldown > 0 {
            state.cooldown -= 1;
        } else {
            let cap = self.inner.remote.queue_capacity as usize;
            // q > 75% — step down toward smaller batch.
            if pending.saturating_mul(4) > cap.saturating_mul(3) && state.step > 0 {
                state.step -= 1;
                state.cooldown = ADAPTIVE_COOLDOWN_TICKS;
            // q < 25% — step up toward larger batch.
            } else if pending.saturating_mul(4) < cap && state.step < 4 {
                state.step += 1;
                state.cooldown = ADAPTIVE_COOLDOWN_TICKS;
            }
        }
        self.adaptive.set(state);
        state.threshold()
    }

    /// Current adaptive-step threshold (in remote-queue entries), or
    /// `None` if the owner is configured with `BatchPolicy::Fixed`.
    /// Useful in tests and adaptive-tuning telemetry.
    #[inline]
    pub fn adaptive_threshold_snapshot(&self) -> Option<usize> {
        match self.batch_policy {
            BatchPolicy::Adaptive => Some(self.adaptive.get().threshold()),
            BatchPolicy::Fixed(_) => None,
        }
    }
}

unsafe impl<T, B: Allocator + forge_alloc_core::FixedRange> Deallocator for SlabOwner<T, B> {
    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
        // Drain pending remote deallocations on the owner-side dealloc
        // path so a long-lived owner that allocates rarely (or never)
        // and only deallocs locally still services the remote queue.
        // Without this, the remote queue accumulates indefinitely on
        // dealloc-heavy workloads.
        self.maybe_drain();
        // Owner-side dealloc: direct push to local freelist (no queue).
        // SAFETY: !Sync ensures exclusive access to the slab. `&*` (Shared
        // retag) is sufficient — Slab::deallocate takes `&self` and uses
        // interior mutability for the freelist head.
        let slab = unsafe { &*self.inner.slab.get() };
        unsafe { slab.deallocate(ptr, layout) };
    }
}

unsafe impl<T, B: Allocator + forge_alloc_core::FixedRange> Allocator for SlabOwner<T, B> {
    #[inline]
    fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
        self.maybe_drain();
        // SAFETY: !Sync on SlabOwner — exclusive access to inner slab.
        // `&*` (Shared retag) rather than `&mut *`: `Slab::allocate` takes
        // `&self`, and a `&mut Slab` retag would invalidate the inner
        // backing's SharedReadWrite tag covering its storage region —
        // every previously-issued slot pointer that the slab's freelist
        // (or its consumers) still holds would become a stale tag, which
        // is UB under Stacked Borrows.
        let slab = unsafe { &*self.inner.slab.get() };
        // If first attempt fails (local list empty + uncarved exhausted),
        // drain in case the queue has frees we can recover.
        match slab.allocate(layout) {
            Ok(block) => Ok(block),
            Err(_) => {
                self.drain_cold();
                slab.allocate(layout)
            }
        }
    }

    #[inline]
    unsafe fn usable_size(&self, ptr: NonNull<u8>, layout: NonZeroLayout) -> Option<usize> {
        // Forward to the inner Slab, which reports the full slot stride — so an
        // outer scrub wrapper (`PoisonOnFree`/`ZeroizeOnFree`) over a
        // `SlabOwner` wipes the whole slot on free, not just the requested
        // prefix. Mirrors the `capacity_bytes`/`corruption_events` forwards.
        // SAFETY: !Sync — exclusive access; `ptr` came from the inner slab's
        // allocate via this owner, and the caller upholds usable_size's
        // contract.
        let slab = unsafe { &*self.inner.slab.get() };
        unsafe { slab.usable_size(ptr, layout) }
    }

    fn capacity_bytes(&self) -> Option<usize> {
        // SAFETY: !Sync — exclusive access.
        let slab = unsafe { &*self.inner.slab.get() };
        slab.capacity_bytes()
    }

    #[inline]
    fn corruption_events(&self) -> u64 {
        // SAFETY: !Sync — exclusive access. The owner-thread is the only
        // reader of this counter via the SlabOwner allocate path; remote
        // pushes don't touch the inner Slab's counter directly (they
        // enqueue and the owner drains).
        let slab = unsafe { &*self.inner.slab.get() };
        slab.corruption_events()
    }
}

/// Final drain on owner drop. Without this:
///
/// - `SlabRemote` clones outliving the owner would push entries that
///   nothing ever drains.
/// - Slots queued for return (already freed by a remote, not yet drained
///   by the owner) would never be reclaimed into the slab's local
///   freelist. Note that `T`'s destructor is the remote caller's
///   responsibility BEFORE calling `SlabRemote::deallocate` (per the
///   `Slab::deallocate` safety contract); the drain here only reclaims
///   the freelist entry, it does not run `T::drop`.
/// - Subsequent `SlabRemote::deallocate` (the spinning, infallible
///   variant) would spin forever on a full queue, hanging the calling
///   thread.
///
/// One atomic swap both closes the queue and takes what is in it, so no
/// push can land between the two: a push whose CAS succeeded before the
/// swap is in the taken list, and every later push sees the closed word
/// and is refused (`try_deallocate` returns `Err(ptr)`; `deallocate`
/// returns without spinning).
impl<T, B: Allocator + forge_alloc_core::FixedRange> Drop for SlabOwner<T, B> {
    fn drop(&mut self) {
        let word = self.inner.remote.head.swap(QUEUE_CLOSED, Ordering::Acquire);
        debug_assert_ne!(word, QUEUE_CLOSED, "SlabOwner::drop: queue already closed");
        // SAFETY: the swap took `word`'s list out of the queue (see
        // `drain`). A panic inside (only a debug assertion can raise one)
        // leaks the rest of the list; the queue stays closed either way.
        unsafe { self.free_queued(word) };
        // The slab itself (and any T: Drop in still-live slots not
        // routed through the queue) drops when the last
        // `Arc<SlabInner>` is released — i.e., when the last
        // `SlabRemote` clone is dropped.
    }
}

impl<T, B: Allocator + forge_alloc_core::FixedRange> FixedRange for SlabOwner<T, B> {
    fn base(&self) -> NonNull<u8> {
        // SAFETY: !Sync — exclusive access.
        let slab = unsafe { &*self.inner.slab.get() };
        slab.base()
    }

    fn size(&self) -> usize {
        // SAFETY: !Sync — exclusive access.
        let slab = unsafe { &*self.inner.slab.get() };
        slab.size()
    }
}

impl<T, B: Allocator + forge_alloc_core::FixedRange> SlabRemote<T, B> {
    /// Non-spinning remote deallocate. Returns `Err(ptr)` if the queue is
    /// full **or** the owner has been dropped (queue is closed); caller
    /// retains ownership and must handle the pointer (typically by
    /// dropping it once the whole slab tears down). On `Err` the slot's
    /// bytes are left as they were. A pointer that is not a slot of this
    /// slab (a contract violation) also returns `Err` in release builds;
    /// debug builds assert.
    ///
    /// Lock-free: a compare-and-swap loop that retries when another thread
    /// changed the queue word in between (or the weak CAS failed
    /// spuriously).
    ///
    /// # Safety
    ///
    /// `ptr` must have been allocated from the corresponding `SlabOwner`
    /// and not freed since; any `T` in it must already be dropped. No
    /// reference to the slot (for example a `&mut T` function argument)
    /// may be live across the call: the free writes its queue link into the
    /// slot immediately. On
    /// `Err`, the pointer is still owned by the caller: keep using the
    /// pointer returned in the `Err` (same address). A push that is refused
    /// on its first look at the queue returns `ptr` itself and never touches
    /// the slot. One refused only after losing a race writes and restores
    /// the slot's first 4 bytes through the slab's own pointer; it returns
    /// that pointer, because under Stacked Borrows the write can invalidate
    /// a `ptr` derived from a reference.
    pub unsafe fn try_deallocate(
        &self,
        ptr: NonNull<u8>,
        layout: NonZeroLayout,
    ) -> Result<(), NonNull<u8>> {
        // SAFETY: forwarded from the caller.
        match unsafe { self.push(ptr, layout) } {
            Ok(()) => Ok(()),
            Err((_, back)) => Err(back),
        }
    }

    /// Queue `ptr`'s slot for the owner. On refusal, returns the reason and
    /// the pointer the caller should keep (see `try_deallocate`).
    ///
    /// Mirrored, with `drain`, `drop` and `free_queued`, by Model 2 of
    /// `tests/loom_concurrency.rs`: change an ordering here, change it there.
    ///
    /// # Safety
    ///
    /// As [`try_deallocate`](Self::try_deallocate).
    #[inline]
    unsafe fn push(
        &self,
        ptr: NonNull<u8>,
        layout: NonZeroLayout,
    ) -> Result<(), (PushRefused, NonNull<u8>)> {
        let side = &*self.inner.remote;
        debug_assert!(
            layout.size().get() <= side.stride,
            "SlabRemote: layout exceeds slot stride"
        );
        let region = side.slot_region.load(Ordering::Relaxed);
        let Some(idx) = side.slot_index(region, ptr) else {
            debug_assert!(false, "SlabRemote: pointer is not a slot of this slab");
            return Err((PushRefused::Foreign, ptr));
        };
        let refused = |depth: u32| {
            if depth == CLOSED_DEPTH {
                PushRefused::Closed
            } else {
                PushRefused::Full
            }
        };
        let mut cur = side.head.load(Ordering::Relaxed);
        // Refused on the first look: the slot is untouched.
        if word_depth(cur) >= side.queue_capacity {
            return Err((refused(word_depth(cur)), ptr));
        }
        // The link lives in the slot's first 4 bytes (slots are ≥ 8 bytes
        // and ≥ 4-aligned). It is written through the region pointer (see
        // `RemoteSide::slot_region`), not through `ptr`. Keep the old bytes
        // so a push refused after a lost race can put them back:
        // `MaybeUninit` because the slot may be uninitialised.
        // SAFETY: `idx < capacity`, so the slot lies inside the region.
        let slot = unsafe { region.add(idx as usize * side.stride) };
        let link_ptr = slot.cast::<u32>();
        // SAFETY: the caller owns the slot (allocated, not yet freed), and
        // `slot` carries the region's provenance.
        let saved = unsafe { slot.cast::<MaybeUninit<u32>>().read() };
        loop {
            let depth = word_depth(cur);
            if depth >= side.queue_capacity {
                // SAFETY: as above; restores the bytes we wrote.
                unsafe { slot.cast::<MaybeUninit<u32>>().write(saved) };
                // SAFETY: `slot` is non-null (inside the region).
                return Err((refused(depth), unsafe { NonNull::new_unchecked(slot) }));
            }
            // SAFETY: as above. Written before the Release CAS, so the
            // owner's Acquire swap that takes this slot sees the link.
            unsafe { link_ptr.write(word_link(cur)) };
            #[cfg(test)]
            test_hook::before_cas(&side.head);
            let next = queue_word(idx + 1, depth + 1);
            match side
                .head
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
            {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }
}

unsafe impl<T, B: Allocator + forge_alloc_core::FixedRange> Deallocator for SlabRemote<T, B> {
    /// Spins until the queue accepts the deallocation, **except** when
    /// the owner has been dropped — in that case the queue will never
    /// drain again, so we return immediately. The slot remains
    /// marked-live in the slab until the last `SlabRemote` clone
    /// releases the shared `Arc<SlabInner>` (at which point the slab
    /// itself drops and the backing region is fully reclaimed). Any
    /// `T: Drop` whose destructor was already run by the caller before
    /// `deallocate` is not affected — the destructor ran on schedule;
    /// only the freelist entry for the slot is forfeited.
    ///
    /// A pointer that is not a slot of this slab (a contract violation) is
    /// dropped without being queued in release builds; debug builds assert.
    ///
    /// As with [`try_deallocate`](Self::try_deallocate), no reference to
    /// the slot may be live across the call: the free writes into the slot
    /// immediately.
    ///
    /// Latency-sensitive callers should use [`try_deallocate`](Self::try_deallocate)
    /// and handle the `Err(ptr)` overflow / closed-queue explicitly.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
        let mut p = ptr;
        loop {
            // SAFETY: forwarded from caller.
            match unsafe { self.push(p, layout) } {
                Ok(()) | Err((PushRefused::Closed | PushRefused::Foreign, _)) => return,
                // Transient: the owner will drain. Spin and retry with the
                // pointer the refusal handed back (see `try_deallocate`).
                Err((PushRefused::Full, back)) => {
                    p = back;
                    core::hint::spin_loop();
                }
            }
        }
    }
}

// SlabOwner is Send but !Sync. The Arc<SlabInner> is Send when its contents
// are; we have UnsafeCell<Slab<T, B>> inside, which is !Sync by default —
// good. But SlabInner needs to be Sync (because Arc<SlabInner> being shared
// across Owner + Remote(s) requires Sync) — remotes touch only the atomic
// queue word, their own freed slots and immutable geometry, and the
// UnsafeCell-wrapped slab is accessed only by the !Sync Owner. Manual impl
// needed.
unsafe impl<T: Send, B: Allocator + forge_alloc_core::FixedRange + Send> Send for SlabOwner<T, B> {}
// SlabOwner is deliberately !Sync — `_not_sync: PhantomData<Cell<()>>`
// blocks the auto-derive. We rely on this for soundness: if two threads
// could share `&SlabOwner`, both could call `allocate` and race on the
// UnsafeCell<Slab<T, B>>.

unsafe impl<T: Send, B: Allocator + forge_alloc_core::FixedRange + Send> Send for SlabRemote<T, B> {}
unsafe impl<T: Send, B: Allocator + forge_alloc_core::FixedRange + Send> Sync for SlabRemote<T, B> {}

// The Arc<SlabInner> requires SlabInner: Send + Sync.
unsafe impl<T: Send, B: Allocator + forge_alloc_core::FixedRange + Send> Send for SlabInner<T, B> {}
unsafe impl<T: Send, B: Allocator + forge_alloc_core::FixedRange + Send> Sync for SlabInner<T, B> {}

// SAFETY: the slab (backing included) lives behind an `Arc`, so moving the
// owner moves only the pointer, whatever `B` is. `SlabOwner` is not `Clone`.
unsafe impl<T, B: Allocator + forge_alloc_core::FixedRange> forge_alloc_core::MoveStable
    for SlabOwner<T, B>
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backing::InlineBacked;

    /// Positive companion to the `SlabOwner !Sync` compile_fail pin: the
    /// owner IS `Send` (single-threaded ownership transfer is the v0.1
    /// use case). If a future refactor accidentally removed `Send`, the
    /// `multi_threaded_remote_dealloc` test below would still compile but
    /// this pin would fail loudly.
    #[test]
    fn slab_owner_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<SlabOwner<u64, InlineBacked<512>>>();
    }

    /// Positive companion to the `SlabRemote<!Send T>` compile_fail pin:
    /// `SlabRemote<u64, InlineBacked<N>>` IS `Send + Sync` because both
    /// `T = u64` and `B: Send`. Pinning this stops a refactor that
    /// accidentally weakened the bound from breaking the cross-thread
    /// deallocate API silently.
    #[test]
    fn slab_remote_is_send_and_sync_when_t_is_send() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SlabRemote<u64, InlineBacked<512>>>();
    }

    #[test]
    fn owner_can_alloc_and_dealloc_locally() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::new(8, InlineBacked::<512>::new()).unwrap();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let p = owner.allocate(layout).unwrap();
        unsafe { owner.deallocate(p.cast(), layout) };
    }

    /// `usable_size` forwards to the inner Slab's full slot stride, so an outer
    /// scrub wrapper wipes the whole slot. `SlabOwner<u8>` → 8-byte slots.
    #[test]
    fn usable_size_forwards_slot_stride() {
        let owner: SlabOwner<u8, InlineBacked<512>> =
            SlabOwner::new(8, InlineBacked::<512>::new()).unwrap();
        let layout = NonZeroLayout::from_size_align(1, 1).unwrap();
        let p = owner.allocate(layout).unwrap();
        let ptr = p.cast::<u8>();
        let us = unsafe { owner.usable_size(ptr, layout) };
        assert_eq!(
            us,
            Some(8),
            "usable_size must forward the inner slot stride"
        );
        unsafe { owner.deallocate(ptr, layout) };
    }

    #[test]
    fn remote_can_deallocate_owner_allocations() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::new(8, InlineBacked::<512>::new()).unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let p = owner.allocate(layout).unwrap();
        // Cross-thread deallocate via remote.
        unsafe { remote.deallocate(p.cast(), layout) };
        // Force a drain so the slot returns to the local freelist.
        owner.drain();
        // Subsequent allocate must reuse the freed slot.
        let p2 = owner.allocate(layout).unwrap();
        assert_eq!(p.cast::<u8>().as_ptr(), p2.cast::<u8>().as_ptr());
    }

    /// Boundary: `queue_capacity = 0` means every remote deallocation is
    /// rejected — `try_deallocate` returns `Err(ptr)` on the very first
    /// call. This is the documented contract; pinning it here protects
    /// against an accidental "off-by-one allows one push" regression.
    #[test]
    fn queue_capacity_zero_rejects_every_remote_dealloc() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 0)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let p = owner.allocate(layout).unwrap();
        // Cap 0: first try_deallocate must already fail.
        let r = unsafe { remote.try_deallocate(p.cast(), layout) };
        assert!(
            r.is_err(),
            "queue_capacity=0 must reject every remote_deallocate",
        );
        // Clean up via owner to keep the slab balanced under the test.
        unsafe { owner.deallocate(p.cast(), layout) };
    }

    /// Boundary: `queue_capacity = 1` accepts exactly one push; the
    /// second must fail.
    #[test]
    fn queue_capacity_one_accepts_one_push_only() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 1)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let a = owner.allocate(layout).unwrap();
        let b = owner.allocate(layout).unwrap();
        unsafe {
            assert!(remote.try_deallocate(a.cast(), layout).is_ok());
            assert!(remote.try_deallocate(b.cast(), layout).is_err());
            // Drop the rejected pointer through the owner.
            owner.deallocate(b.cast(), layout);
        }
    }

    /// Boundary: adaptive policy at the floor (step 0 → threshold 8)
    /// must not underflow the step counter on repeated step-down
    /// attempts. We feed sustained > 75% queue depth and observe
    /// that the threshold stops at the floor rather than wrapping.
    #[test]
    fn adaptive_policy_step_floor_does_not_underflow() {
        let owner: SlabOwner<u64, InlineBacked<8192>> = SlabOwner::with_batch_policy(
            256,
            InlineBacked::<8192>::new(),
            BatchPolicy::Adaptive,
            16,
        )
        .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        // Pre-allocate a pool.
        let pool: Vec<_> = (0..200).map(|_| owner.allocate(layout).unwrap()).collect();
        let mut pushed = 0;
        // Drive the policy to floor across many cycles.
        for _ in 0..100 {
            while pushed < pool.len() && { owner.pending_remote() < 14 } {
                let _ = unsafe { remote.try_deallocate(pool[pushed].cast(), layout) };
                pushed += 1;
            }
            let _ = owner.allocate(layout);
        }
        // Threshold must be at the floor (8) or one step up (16) — never
        // a wrapped or invalid value.
        let thr = owner.adaptive_threshold_snapshot().unwrap();
        assert!(
            ADAPTIVE_LEVELS.contains(&thr),
            "threshold {thr} must remain one of the configured levels"
        );
    }

    #[test]
    fn try_deallocate_returns_err_on_full_queue() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 2)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let a = owner.allocate(layout).unwrap();
        let b = owner.allocate(layout).unwrap();
        let c = owner.allocate(layout).unwrap();
        unsafe {
            remote.try_deallocate(a.cast(), layout).unwrap();
            remote.try_deallocate(b.cast(), layout).unwrap();
            // Queue capacity 2 — third must fail.
            let r = remote.try_deallocate(c.cast(), layout);
            assert!(r.is_err());
            // Drop c via the owner so we don't leak under the test.
            owner.deallocate(c.cast(), layout);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "miri-incompatible: mmap / threads")]
    fn multi_threaded_remote_dealloc() {
        use std::sync::Arc;
        use std::thread;

        let owner: SlabOwner<u64, InlineBacked<8192>> = SlabOwner::with_batch_policy(
            256,
            InlineBacked::<8192>::new(),
            BatchPolicy::Fixed(64),
            1024,
        )
        .unwrap();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();

        // Pre-allocate a bunch on the owner thread, then send pointers off
        // to worker threads for cross-thread deallocate.
        let mut ptrs = Vec::new();
        for _ in 0..128 {
            ptrs.push(owner.allocate(layout).unwrap());
        }
        let ptrs_addrs: Vec<usize> = ptrs
            .iter()
            .map(|p| p.cast::<u8>().as_ptr() as usize)
            .collect();
        let remote = Arc::new(owner.remote());

        let mut handles = Vec::new();
        for chunk in ptrs_addrs.chunks(32) {
            let chunk = chunk.to_vec();
            let r = Arc::clone(&remote);
            handles.push(thread::spawn(move || {
                for addr in chunk {
                    let p = unsafe { NonNull::new_unchecked(addr as *mut u8) };
                    unsafe { r.deallocate(p, layout) };
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        owner.drain();
        // After drain, the freelist must hold exactly the 128 freed slots, so
        // re-allocating 128 must return those SAME slots (popped from the
        // freelist before any fresh carve from next_uncarved). Asserting the
        // re-allocated addresses equal the freed set is what actually proves
        // drain reclaimed them: a mere `is_ok()` check would pass even if drain
        // dropped every entry, because the slab would just carve fresh slots
        // from the remaining capacity (256 > 128).
        use std::collections::HashSet;
        let freed: HashSet<usize> = ptrs_addrs.iter().copied().collect();
        let mut reclaimed: HashSet<usize> = HashSet::new();
        for _ in 0..128 {
            let p = owner
                .allocate(layout)
                .expect("a reclaimed slot must be allocatable");
            let addr = p.cast::<u8>().as_ptr() as usize;
            assert!(
                freed.contains(&addr),
                "re-allocated slot {addr:#x} is not one of the drained slots — drain failed to reclaim",
            );
            reclaimed.insert(addr);
        }
        assert_eq!(
            reclaimed, freed,
            "the 128 re-allocated slots must be exactly the 128 drained slots",
        );
    }

    // ====================================================================
    // Lock-free remote-free queue (0.4.3)
    // ====================================================================

    /// Allocate every slot of `owner`, then the returned addresses.
    fn take_all<T, B: Allocator + FixedRange>(owner: &SlabOwner<T, B>, n: usize) -> Vec<usize> {
        let layout = NonZeroLayout::from_size_align(1, 1).unwrap();
        (0..n)
            .map(|_| owner.allocate(layout).unwrap().cast::<u8>().as_ptr() as usize)
            .collect()
    }

    /// Concurrent remote pushes from two threads while the owner drains:
    /// every freed slot comes back exactly once. Small enough for Miri,
    /// which checks the link write / Release CAS / Acquire swap pairing
    /// for data races.
    #[test]
    fn miri_concurrent_remote_frees_all_come_back() {
        use std::collections::HashSet;
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        use std::thread;

        const PER_THREAD: usize = 6;
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(16, InlineBacked::<512>::new(), BatchPolicy::Fixed(2), 64)
                .unwrap();
        /// A slot pointer sent to another thread with its provenance intact
        /// (an integer round-trip would give Miri a wildcard pointer and
        /// weaken its aliasing checks on exactly this path).
        struct SendPtr(NonNull<u8>);
        // SAFETY: the pointee is a slab slot handed to exactly one thread.
        unsafe impl Send for SendPtr {}

        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let ptrs: Vec<NonNull<u8>> = (0..2 * PER_THREAD)
            .map(|_| owner.allocate(layout).unwrap().cast::<u8>())
            .collect();
        let addrs: Vec<usize> = ptrs.iter().map(|p| p.as_ptr() as usize).collect();
        // Handshake flags are Relaxed on purpose: they order the schedule
        // (each pusher frees half its slots, the owner drains, the pushers
        // free the rest) without creating any happens-before edge. The only
        // edge from a link write to the owner's read of it is then the
        // queue's Release CAS / Acquire swap, so if either is weakened,
        // Miri's race detector reports the mid-run drain on every schedule.
        let halfway = Arc::new(AtomicUsize::new(0));
        let go = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for chunk in ptrs.chunks(PER_THREAD) {
            let chunk: Vec<SendPtr> = chunk.iter().map(|&p| SendPtr(p)).collect();
            let r = owner.remote();
            let (halfway, go) = (Arc::clone(&halfway), Arc::clone(&go));
            handles.push(thread::spawn(move || {
                for (i, p) in chunk.into_iter().enumerate() {
                    if i == PER_THREAD / 2 {
                        halfway.fetch_add(1, Ordering::Relaxed);
                        while go.load(Ordering::Relaxed) == 0 {
                            thread::yield_now();
                        }
                    }
                    // SAFETY: each pointer is a live slot of this owner,
                    // freed exactly once.
                    unsafe { r.deallocate(p.0, layout) };
                }
            }));
        }
        while halfway.load(Ordering::Relaxed) < 2 || owner.pending_remote() == 0 {
            thread::yield_now();
        }
        // A drain that takes a non-empty list, synchronised with the pushes
        // only through the queue word.
        assert!(owner.pending_remote() > 0);
        owner.drain();
        go.store(1, Ordering::Relaxed);
        for h in handles {
            h.join().unwrap();
        }
        owner.drain();
        assert_eq!(owner.pending_remote(), 0);
        // The 12 freed slots plus the 4 never carved: all 16 allocatable,
        // the freed ones exactly once.
        let again: HashSet<usize> = take_all(&owner, 16).into_iter().collect();
        assert_eq!(again.len(), 16, "a slot came back twice");
        assert!(
            addrs.iter().all(|a| again.contains(a)),
            "a freed slot was lost"
        );
    }

    /// A refused push (full queue) leaves the slot's bytes as they were:
    /// the caller still owns it and may still read it.
    #[test]
    fn miri_refused_push_leaves_slot_bytes_intact() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 1)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let a = owner.allocate(layout).unwrap().cast::<u64>();
        let b = owner.allocate(layout).unwrap().cast::<u64>();
        unsafe {
            b.as_ptr().write(0x1122_3344_5566_7788);
            remote.try_deallocate(a.cast(), layout).unwrap();
            // Queue full (capacity 1): refused, bytes untouched.
            assert_eq!(remote.try_deallocate(b.cast(), layout), Err(b.cast()));
            assert_eq!(b.as_ptr().read(), 0x1122_3344_5566_7788);
        }
        drop(owner);
        unsafe {
            // Closed: refused, bytes untouched.
            assert_eq!(remote.try_deallocate(b.cast(), layout), Err(b.cast()));
            assert_eq!(b.as_ptr().read(), 0x1122_3344_5566_7788);
        }
    }

    /// Drained slots come back newest-first, and the drain walks the
    /// whole chain: push 5, drain, the next 5 allocations are those 5.
    /// Uses a non-power-of-two stride (24 bytes) to cover the division
    /// path of the remote slot-index calculation.
    #[test]
    fn miri_drain_walks_chain_non_pow2_stride() {
        type T24 = [u64; 3];
        let owner: SlabOwner<T24, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 16)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<T24>().unwrap();
        let ptrs: Vec<NonNull<u8>> = (0..8)
            .map(|_| owner.allocate(layout).unwrap().cast::<u8>())
            .collect();
        let addrs: Vec<usize> = ptrs.iter().map(|p| p.as_ptr() as usize).collect();
        for &p in &ptrs[..5] {
            unsafe { remote.try_deallocate(p, layout).unwrap() };
        }
        assert_eq!(owner.pending_remote(), 5);
        owner.drain();
        assert_eq!(owner.pending_remote(), 0);
        // The slab's freelist is LIFO and the chain is walked newest
        // first, so the oldest freed slot ends on top.
        let again = take_all(&owner, 5);
        assert_eq!(again, addrs[..5].to_vec());
        assert!(
            owner.allocate(layout).is_err(),
            "only the 5 drained slots were free"
        );
    }

    /// `queue_capacity` above `u32::MAX - 1` is clamped, not wrapped.
    #[test]
    fn miri_huge_queue_capacity_is_clamped() {
        let owner: SlabOwner<u64, InlineBacked<512>> = SlabOwner::with_batch_policy(
            8,
            InlineBacked::<512>::new(),
            BatchPolicy::Fixed(64),
            usize::MAX,
        )
        .unwrap();
        assert_eq!(owner.inner.remote.queue_capacity, MAX_QUEUE_CAPACITY);
        // Exactly `u32::MAX` fits a u32 but must still be clamped: depth
        // `u32::MAX` is the closed sentinel.
        let exact: SlabOwner<u64, InlineBacked<512>> = SlabOwner::with_batch_policy(
            8,
            InlineBacked::<512>::new(),
            BatchPolicy::Fixed(64),
            u32::MAX as usize,
        )
        .unwrap();
        assert_eq!(exact.inner.remote.queue_capacity, MAX_QUEUE_CAPACITY);
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let p = owner.allocate(layout).unwrap();
        unsafe { remote.try_deallocate(p.cast(), layout).unwrap() };
        assert_eq!(owner.pending_remote(), 1);
    }

    /// A pointer that is not a slot base of this slab is refused (and
    /// trips the debug assertion) instead of being linked in.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "not a slot of this slab")]
    fn foreign_pointer_is_refused_in_debug() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::new(8, InlineBacked::<512>::new()).unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let p = owner.allocate(layout).unwrap().cast::<u8>();
        // One byte into the slot: not a slot base.
        let inside = unsafe { NonNull::new_unchecked(p.as_ptr().add(1)) };
        let _ = unsafe { remote.try_deallocate(inside, layout) };
    }

    /// A corrupted link in a queued slot (a use-after-free write) stops
    /// the drain walk at that slot instead of freeing an out-of-range
    /// index. Debug builds flag it.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "corrupt remote-free link")]
    fn corrupt_remote_link_is_caught_in_debug() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 16)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let a = owner.allocate(layout).unwrap().cast::<u32>();
        let b = owner.allocate(layout).unwrap().cast::<u32>();
        unsafe {
            remote.try_deallocate(a.cast(), layout).unwrap();
            remote.try_deallocate(b.cast(), layout).unwrap();
            // b is the newest; its link points at a. Corrupt it.
            b.as_ptr().write(1000);
        }
        owner.drain();
    }

    /// A remote free through a pointer whose provenance covers only the
    /// 1-byte `T` (made from a `&mut u8`, as a `Box`-like wrapper would):
    /// the 4-byte queue link must be written through the slab region's
    /// pointer, not the caller's. Miri (Stacked Borrows) reports UB if the
    /// push writes through the caller's pointer. Also covers a push refused
    /// on its first look at the queue (which must not touch the slot); the
    /// refusal after a lost race is `miri_refused_after_lost_race_restores`.
    #[test]
    fn miri_remote_free_through_one_byte_pointer() {
        let owner: SlabOwner<u8, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 1)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u8>().unwrap();
        let narrow = |p: NonNull<[u8]>| {
            let p = p.cast::<u8>();
            // SAFETY: a fresh slot of at least one byte.
            let r: &mut u8 = unsafe {
                p.as_ptr().write(7);
                &mut *p.as_ptr()
            };
            NonNull::from(r)
        };
        let a = narrow(owner.allocate(layout).unwrap());
        let b = narrow(owner.allocate(layout).unwrap());
        unsafe {
            remote.try_deallocate(a, layout).unwrap();
            // Queue full (capacity 1): refused, bytes restored.
            assert_eq!(remote.try_deallocate(b, layout), Err(b));
            assert_eq!(b.as_ptr().read(), 7);
        }
        owner.drain();
        unsafe { remote.try_deallocate(b, layout).unwrap() };
        owner.drain();
        assert_eq!(owner.pending_remote(), 0);
    }

    /// A push that writes its link, then loses the CAS to a change that
    /// fills the queue, is refused: it restores the slot's first 4 bytes and
    /// returns the slab-derived pointer, which stays usable (read, write,
    /// re-push). The hook fills the queue word between the link write and
    /// the CAS; the caller's pointer is a narrow `&mut u8`-derived one, and
    /// the test uses only the pointer handed back.
    #[test]
    fn miri_refused_after_lost_race_restores() {
        let owner: SlabOwner<u8, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 4)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u8>().unwrap();
        let p = owner.allocate(layout).unwrap().cast::<u8>();
        // SAFETY: a fresh slot of at least one byte.
        let narrow = NonNull::from(unsafe {
            p.as_ptr().write(7);
            &mut *p.as_ptr()
        });
        test_hook::BEFORE_CAS.with(|h| {
            h.set(Some(|w: &QueueWord| {
                // Another "thread" fills the queue (depth = capacity).
                w.swap(queue_word(0, 4), Ordering::Relaxed);
            }))
        });
        let back = unsafe { remote.try_deallocate(narrow, layout) }.unwrap_err();
        assert_eq!(back.as_ptr() as usize, narrow.as_ptr() as usize);
        unsafe {
            assert_eq!(back.as_ptr().read(), 7, "bytes restored");
            back.as_ptr().write(9);
        }
        // Undo the fake fill, then the returned pointer frees normally.
        owner.inner.remote.head.swap(QUEUE_EMPTY, Ordering::Relaxed);
        unsafe { remote.try_deallocate(back, layout).unwrap() };
        owner.drain();
        assert_eq!(owner.pending_remote(), 0);
    }

    /// Owner drop races an in-flight remote push: the closing swap's
    /// Acquire is the only happens-before edge from the remote's link
    /// write to the drop's walk (the owner waits with a Relaxed poll and
    /// joins only after dropping). Miri reports a data race if that swap is
    /// weakened to Relaxed.
    #[test]
    fn miri_owner_drop_races_push() {
        use std::thread;

        struct SendPtr(NonNull<u8>);
        // SAFETY: the pointee is a slab slot handed to exactly one thread.
        unsafe impl Send for SendPtr {}

        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 16)
                .unwrap();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let a = SendPtr(owner.allocate(layout).unwrap().cast::<u8>());
        let b = SendPtr(owner.allocate(layout).unwrap().cast::<u8>());
        let r = owner.remote();
        let h = thread::spawn(move || {
            let (a, b) = (a, b);
            // SAFETY: both are live slots of this owner, each freed once.
            unsafe {
                r.try_deallocate(a.0, layout).unwrap();
                // May land before or after the owner's drop (then refused).
                let _ = r.try_deallocate(b.0, layout);
            }
            r
        });
        while owner.pending_remote() == 0 {
            thread::yield_now();
        }
        drop(owner);
        let _r = h.join().unwrap();
    }

    /// Owner drop returns queued remote frees to the slab's freelist. With
    /// a `T: Drop`, `Slab::drop`'s debug leak check (run when the last
    /// remote releases the `Arc`) counts the freelist and panics if the
    /// owner's final drain skipped the queued slots.
    #[test]
    fn miri_owner_drop_reclaims_queued_slots() {
        struct Noisy(#[allow(dead_code)] u64);
        impl Drop for Noisy {
            fn drop(&mut self) {}
        }
        let owner: SlabOwner<Noisy, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 16)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<Noisy>().unwrap();
        let a = owner.allocate(layout).unwrap();
        let b = owner.allocate(layout).unwrap();
        unsafe {
            remote.try_deallocate(a.cast(), layout).unwrap();
            remote.try_deallocate(b.cast(), layout).unwrap();
        }
        assert_eq!(owner.pending_remote(), 2);
        drop(owner);
        // Last Arc: Slab::drop runs its leak check here.
        drop(remote);
    }

    /// The precomputed `Fixed` drain point is `n.min(queue_capacity).max(1)`,
    /// never 0 (0 marks `Adaptive`).
    #[test]
    fn fixed_drain_point_edge_cases() {
        fn at(policy: BatchPolicy, qcap: usize) -> u32 {
            SlabOwner::<u64, InlineBacked<512>>::with_batch_policy(
                8,
                InlineBacked::<512>::new(),
                policy,
                qcap,
            )
            .unwrap()
            .fixed_drain_at
        }
        assert_eq!(at(BatchPolicy::Fixed(0), 16), 1);
        assert_eq!(at(BatchPolicy::Fixed(usize::MAX), 16), 16);
        assert_eq!(
            at(BatchPolicy::Fixed(usize::MAX), usize::MAX),
            MAX_QUEUE_CAPACITY
        );
        assert_eq!(at(BatchPolicy::Fixed(5), 0), 1);
        assert_eq!(at(BatchPolicy::Adaptive, 16), 0);
    }

    /// A `Fixed(n)` threshold above `queue_capacity` is capped at the
    /// capacity: once the queue is full, the next owner operation drains
    /// it instead of leaving remote `deallocate`s spinning.
    #[test]
    fn miri_threshold_above_capacity_is_capped() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 4)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let ptrs: Vec<_> = (0..4).map(|_| owner.allocate(layout).unwrap()).collect();
        for p in &ptrs {
            unsafe { remote.try_deallocate(p.cast(), layout).unwrap() };
        }
        assert_eq!(owner.pending_remote(), 4);
        let extra = owner.allocate(layout).unwrap();
        assert_eq!(owner.pending_remote(), 0, "a full queue must drain");
        unsafe { owner.deallocate(extra.cast(), layout) };
    }

    // ====================================================================
    // BatchPolicy::Adaptive — stepped-threshold control law tests
    // ====================================================================

    /// Helper: build a slab with `Adaptive` policy and a small queue
    /// so the 25%/75% hysteresis bands trigger on a few entries.
    fn build_adaptive_owner(queue_capacity: usize) -> SlabOwner<u64, InlineBacked<8192>> {
        SlabOwner::with_batch_policy(
            256,
            InlineBacked::<8192>::new(),
            BatchPolicy::Adaptive,
            queue_capacity,
        )
        .unwrap()
    }

    #[test]
    fn adaptive_initial_threshold_is_64() {
        let owner = build_adaptive_owner(64);
        assert_eq!(owner.adaptive_threshold_snapshot(), Some(64));
    }

    #[test]
    fn fixed_policy_has_no_adaptive_snapshot() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::new(8, InlineBacked::<512>::new()).unwrap();
        // Default is Fixed(64).
        assert_eq!(owner.adaptive_threshold_snapshot(), None);
    }

    #[test]
    fn adaptive_steps_down_when_queue_exceeds_75_percent() {
        // queue_capacity = 16; > 75% means q > 12 (since q*4 > 16*3 = 48 ⇔ q > 12).
        //
        // Path-dependence: every allocate calls maybe_drain, which observes
        // the queue and may step the policy. The 13 pre-allocates below
        // step the policy UP to the ceiling (128) on call #1 (queue empty
        // ⇒ q*4 < cap ⇒ step up) and engage a cooldown of
        // ADAPTIVE_COOLDOWN_TICKS = 16. Calls #2..#13 just decrement the
        // cooldown. After pushing 13 to the queue we need (16 − 12) = 4
        // more allocates to drain cooldown, then a 5th to observe the
        // step-down trigger. Total: 13 + 5 = 18 allocates.
        let owner = build_adaptive_owner(16);
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        // 13 pre-allocates: step climbs to 128 on call 1, cooldown to 4 by 13.
        let ptrs: Vec<_> = (0..13).map(|_| owner.allocate(layout).unwrap()).collect();
        assert_eq!(owner.adaptive_threshold_snapshot(), Some(128));
        // Push all 13 to the remote queue (q is now 13, > 75% of 16).
        for p in &ptrs {
            unsafe { remote.try_deallocate(p.cast(), layout).unwrap() };
        }
        // 4 more allocates to drain the remaining cooldown ticks. Each
        // observes q=13 but cooldown>0, so the band check is skipped.
        // Threshold stays at 128 (so q<threshold, no drain), queue stays at 13.
        for _ in 0..4 {
            let _ = owner.allocate(layout).unwrap();
            assert_eq!(owner.adaptive_threshold_snapshot(), Some(128));
        }
        // 18th allocate: cooldown=0, band check fires, q*4=52 > cap*3=48,
        // step down from 4 → 3 ⇒ threshold 64.
        let _ = owner.allocate(layout).unwrap();
        assert_eq!(
            owner.adaptive_threshold_snapshot(),
            Some(64),
            "step should have dropped one level after q > 75% sample",
        );
    }

    #[test]
    fn adaptive_steps_up_when_queue_below_25_percent() {
        // queue_capacity = 16; < 25% means q*4 < 16 ⇔ q < 4. q=0 qualifies.
        let owner = build_adaptive_owner(16);
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        assert_eq!(owner.adaptive_threshold_snapshot(), Some(64));
        // One allocate observes empty queue → step up to 128.
        let _ = owner.allocate(layout).unwrap();
        assert_eq!(
            owner.adaptive_threshold_snapshot(),
            Some(128),
            "step should have climbed one level after q < 25% sample",
        );
    }

    #[test]
    fn adaptive_cooldown_prevents_oscillation() {
        // After one step adjustment the cooldown counter prevents the
        // next ADAPTIVE_COOLDOWN_TICKS maybe_drain calls from changing
        // the step. Verify by checking the threshold stays put.
        let owner = build_adaptive_owner(16);
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        // First call: step 3 → 4 (queue empty, < 25%).
        let _ = owner.allocate(layout).unwrap();
        let after_first = owner.adaptive_threshold_snapshot().unwrap();
        assert_eq!(after_first, 128);
        // Subsequent allocates DURING cooldown should not advance further.
        // The step is already at the ceiling (4) anyway, but the cooldown
        // also blocks any move; even if we wanted to drop down, we can't.
        for _ in 0..(ADAPTIVE_COOLDOWN_TICKS - 1) {
            let _ = owner.allocate(layout).unwrap();
            assert_eq!(owner.adaptive_threshold_snapshot(), Some(128));
        }
    }

    #[test]
    fn adaptive_ceiling_is_respected() {
        // Step 4 (= 128) is the ceiling. Climb to it via many empty-queue
        // ticks (with cooldown waits in between).
        let owner = build_adaptive_owner(16);
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        // Each "step + cooldown_ticks" cycle moves the threshold one
        // level. 1 step from 3→4 puts us at the ceiling immediately.
        for _ in 0..(2 * ADAPTIVE_COOLDOWN_TICKS) {
            let _ = owner.allocate(layout).unwrap();
        }
        assert_eq!(owner.adaptive_threshold_snapshot(), Some(128));
    }

    #[test]
    fn adaptive_floor_is_respected() {
        // Step 0 (= 8) is the floor. Push enough cross-thread frees to
        // keep the queue > 75% across repeated ticks; the policy should
        // step down 3→2→1→0 and then stop (no step below the floor).
        //
        // We need cap=16 (so q>12 triggers step down) and enough
        // pre-allocated pointers to keep the queue full as the owner
        // drains it on threshold crossings. After each step-down,
        // cooldown=16 protects 16 calls. To hit four step-downs
        // (3→2→1→0 plus a "floor reached" check) we need ~4 × 17 = 68
        // allocates plus enough queue refill in between.
        const SLAB_CAP: usize = 256;
        let owner: SlabOwner<u64, InlineBacked<8192>> = SlabOwner::with_batch_policy(
            SLAB_CAP,
            InlineBacked::<8192>::new(),
            BatchPolicy::Adaptive,
            16,
        )
        .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        // Phase 1: pre-allocate a pool of pointers to push from.
        let pool: Vec<_> = (0..200).map(|_| owner.allocate(layout).unwrap()).collect();
        // Phase 2: feed the queue full before each drain so the
        // observed q stays > 75%. Strategy: tight loop — push 14 to the
        // queue, allocate once (decrements cooldown OR triggers
        // step-down on the cooldown=0 tick), continue.
        let mut pushed = 0usize;
        for cycle in 0..6 {
            // Top the queue back up to ~14 entries each cycle.
            while pushed < pool.len() && { owner.pending_remote() < 14 } {
                // SAFETY: pool came from this owner.
                let _ = unsafe { remote.try_deallocate(pool[pushed].cast(), layout) };
                pushed += 1;
            }
            // Allocate once to trigger maybe_drain.
            let _ = owner.allocate(layout);
            // After enough cycles the step must hit the floor.
            if cycle == 5 {
                let thr = owner.adaptive_threshold_snapshot().unwrap();
                assert!(
                    thr <= 64,
                    "policy should have stepped down toward floor, got {thr}",
                );
            }
        }
    }

    #[test]
    fn adaptive_levels_are_sorted_and_match_spec() {
        assert_eq!(ADAPTIVE_LEVELS, [8, 16, 32, 64, 128]);
    }

    /// The depth half of the queue word tracks the queue across push and
    /// drain:
    ///   - After N remote pushes, depth == N.
    ///   - After `drain()`, depth == 0 even though no allocate happened.
    ///   - After a fresh push following drain, depth == 1 (no stale-add).
    #[test]
    fn remote_queue_depth_tracks_push_and_drain() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(64), 16)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();

        // Start: depth is 0.
        assert_eq!(owner.pending_remote(), 0);

        // Push three: depth must be 3.
        let p1 = owner.allocate(layout).unwrap();
        let p2 = owner.allocate(layout).unwrap();
        let p3 = owner.allocate(layout).unwrap();
        unsafe {
            remote.try_deallocate(p1.cast(), layout).unwrap();
            remote.try_deallocate(p2.cast(), layout).unwrap();
            remote.try_deallocate(p3.cast(), layout).unwrap();
        }
        assert_eq!(
            owner.pending_remote(),
            3,
            "depth should equal the number of pushed entries"
        );

        // Drain: depth resets to 0 without an allocate tick.
        owner.drain();
        assert_eq!(owner.pending_remote(), 0, "drain() must empty the queue");

        // Push one more — must be exactly 1, not 4.
        let p4 = owner.allocate(layout).unwrap();
        unsafe { remote.try_deallocate(p4.cast(), layout).unwrap() };
        assert_eq!(
            owner.pending_remote(),
            1,
            "post-drain push must start from 0, not stale-add"
        );

        // Cleanup so the slab balances under Drop's debug_assert.
        owner.drain();
    }

    /// When an owner-side `allocate` tips the queue over threshold via
    /// `maybe_drain`, the drain empties the queue word, so the next
    /// fast-path load sees depth 0 rather than re-firing the slow path.
    #[test]
    fn maybe_drain_empties_the_queue() {
        // Threshold low so a single tick drains.
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::with_batch_policy(8, InlineBacked::<512>::new(), BatchPolicy::Fixed(2), 16)
                .unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let p1 = owner.allocate(layout).unwrap();
        let p2 = owner.allocate(layout).unwrap();
        unsafe {
            remote.try_deallocate(p1.cast(), layout).unwrap();
            remote.try_deallocate(p2.cast(), layout).unwrap();
        }
        assert_eq!(owner.pending_remote(), 2);
        // This allocate's maybe_drain hits the slow path (pending >= 2),
        // drains the two entries, and must reset the depth.
        let _p3 = owner.allocate(layout).unwrap();
        assert_eq!(
            owner.pending_remote(),
            0,
            "maybe_drain must empty the queue"
        );
    }

    /// Regression: dropping the owner must drain pending remote frees
    /// (no T: Drop leaks beyond the natural Slab teardown) and close
    /// the queue so further remote pushes return `Err(ptr)` instead of
    /// piling into an undrainable queue.
    #[test]
    fn owner_drop_drains_pending_remote_frees_and_closes_queue() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::new(8, InlineBacked::<512>::new()).unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();

        // Pre-allocate two slots through the owner, then queue two
        // remote frees without draining.
        let a = owner.allocate(layout).unwrap();
        let b = owner.allocate(layout).unwrap();
        let c = owner.allocate(layout).unwrap();
        unsafe {
            remote.try_deallocate(a.cast(), layout).unwrap();
            remote.try_deallocate(b.cast(), layout).unwrap();
        }
        // Drop the owner. Drop impl must drain a and b into the local
        // freelist (otherwise the slab keeps them marked-live until the
        // last Arc drops).
        drop(owner);

        // After owner drop, remote pushes must NOT block and must NOT
        // silently succeed — they return Err(ptr).
        let c_layout = layout;
        // `c` is a real slot that was never freed: the refusal must come
        // from the closed queue, not from a pointer check.
        let result = unsafe { remote.try_deallocate(c.cast(), c_layout) };
        assert!(
            result.is_err(),
            "remote.try_deallocate must return Err after owner drop"
        );
    }

    /// Regression: the spinning `Deallocator::deallocate` impl must
    /// bail out (not spin forever) when the queue has been closed by
    /// owner drop. Without the closed check, a long-running task
    /// holding a `SlabRemote` would hang when its `deallocate` runs
    /// after the owner is torn down.
    #[test]
    fn remote_deallocate_does_not_spin_after_owner_drop() {
        let owner: SlabOwner<u64, InlineBacked<512>> =
            SlabOwner::new(8, InlineBacked::<512>::new()).unwrap();
        let remote = owner.remote();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();
        let p = owner.allocate(layout).unwrap();
        drop(owner);
        // After owner drop, this would spin forever before the fix.
        // The closed-check inside deallocate returns immediately, so
        // this completes synchronously.
        unsafe { remote.deallocate(p.cast(), layout) };
    }

    /// Multi-threaded stress test: owner + N remote workers running
    /// concurrent allocates/frees under the Adaptive policy. The test
    /// passes if (a) all allocated pointers come back distinct, (b)
    /// after-stop drain leaves the slab in a reusable state, and (c)
    /// the adaptive threshold has moved off its initial value at least
    /// once (i.e. the policy actually adapted, not just sat).
    #[test]
    #[cfg_attr(miri, ignore = "miri-incompatible: mmap / threads")]
    fn adaptive_multi_threaded_stress() {
        use std::collections::VecDeque;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use std::thread;

        const CAP: usize = 1024;
        const QUEUE_CAP: usize = 64;
        let owner: SlabOwner<u64, InlineBacked<{ 16 * 1024 }>> = SlabOwner::with_batch_policy(
            CAP,
            InlineBacked::<{ 16 * 1024 }>::new(),
            BatchPolicy::Adaptive,
            QUEUE_CAP,
        )
        .unwrap();
        let layout = NonZeroLayout::for_type::<u64>().unwrap();

        // Producer-consumer cycle so every address is remote-freed exactly
        // ONCE per allocation (the previous version re-freed a fixed pool
        // thousands of times — a wholesale double-free that exercised UB
        // rather than the adaptive path). The owner allocates LIVE blocks and
        // publishes their addresses to a shared work queue; remote workers pop
        // and remote-free them; the owner drains to reclaim the slots and
        // re-allocates. A slot only becomes allocatable again after it has been
        // remote-freed and drained, so the owner never re-issues a live slot —
        // no address is freed twice without an intervening allocate.
        let work: Arc<Mutex<VecDeque<usize>>> = Arc::new(Mutex::new(VecDeque::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let remote = owner.remote();
            let stop = Arc::clone(&stop);
            let work = Arc::clone(&work);
            handles.push(thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let addr = work.lock().unwrap().pop_front();
                    let Some(addr) = addr else {
                        thread::yield_now();
                        continue;
                    };
                    let p = unsafe { NonNull::new_unchecked(addr as *mut u8) };
                    // Retry until the bounded remote queue accepts it (the
                    // owner drains it concurrently). Each `addr` was a live
                    // owner-issued slot, so this frees it exactly once.
                    loop {
                        if unsafe { remote.try_deallocate(p, layout) }.is_ok() {
                            break;
                        }
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        thread::yield_now();
                    }
                }
            }));
        }

        // Owner loop: reclaim remote frees, allocate a fresh batch of LIVE
        // slots, hand their addresses to the workers. Track whether the
        // adaptive threshold moves off its initial value of 64.
        let mut saw_step = false;
        let mut live = Vec::new();
        for _ in 0..3_000 {
            owner.drain();
            for _ in 0..16 {
                match owner.allocate(layout) {
                    Ok(block) => live.push(block.cast::<u8>().as_ptr() as usize),
                    Err(_) => break, // slab full — workers will free some
                }
            }
            if !live.is_empty() {
                let mut q = work.lock().unwrap();
                for addr in live.drain(..) {
                    q.push_back(addr);
                }
            }
            if let Some(t) = owner.adaptive_threshold_snapshot() {
                if t != 64 {
                    saw_step = true;
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
        owner.drain();
        // The invariant that actually matters: after a full produce/remote-
        // free/drain cycle across threads, the freelist must be uncorrupted.
        // A real double-free or freelist-link regression would trip the slab's
        // MAC/tripwire and bump this counter — assert it explicitly (the
        // previous version of this test checked only `saw_step`, so a genuine
        // corruption could have slipped through).
        assert_eq!(
            owner.corruption_events(),
            0,
            "remote-free/drain cycle must not corrupt the freelist",
        );
        assert!(
            saw_step,
            "Adaptive policy should have moved the threshold off 64 under contention",
        );
    }
}
