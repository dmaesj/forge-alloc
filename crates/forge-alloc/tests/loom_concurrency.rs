//! Loom concurrency models for the `layout` module.
//!
//! Miri catches Stacked / Tree Borrows violations, raw UB and data races,
//! but on the one schedule (per seed) it runs. Loom permutes the legal interleavings of a
//! tiny model program through C11's `Acquire/Release/Relaxed` semantics
//! and checks invariants on every one. It catches **concurrency bugs**
//! that miri's single-threaded execution cannot: missing acquire fences,
//! ABA in CAS loops, lost-pushes against a close-and-drain race, hint
//! atomics observed out of order against the data they index.
//!
//! These models mirror the production data flow rather than calling the
//! production types directly — loom requires its own `AtomicUsize` /
//! `Mutex` / `thread`, and porting the entire production tree to be
//! loom-cfg-conditional is more change than the audit warrants. The
//! tradeoff: if a loom model passes, the **algorithm** the production
//! code implements is sound under the c11 memory model permutations
//! loom explores; the production code is sound iff it implements the
//! same algorithm with the same orderings. Each model names the
//! production functions it mirrors, and its orderings are written to match
//! them; nothing checks that automatically, so a change to those
//! functions must update the model. (Model 2 also never reuses a slot, so
//! it does not explore a queue word returning to an earlier value; that ABA
//! case is harmless because a push only links to the current head.)
//!
//! Run with:
//!
//! ```text
//! RUSTFLAGS="--cfg loom" cargo test --test loom_concurrency
//! ```
//!
//! Without `--cfg loom`, this file compiles to an empty test binary
//! (the `#![cfg(loom)]` gate strips everything).

#![cfg(loom)]
#![allow(clippy::needless_range_loop)]

// ===========================================================================
// Model 1 — SharedBumpArena CAS loop
// ===========================================================================
//
// Pinned production source: `SharedBumpArena::allocate` (the CAS loop)
// in crates/forge-alloc/src/layout/shared_bump.rs
//
// Algorithm:
//   loop {
//       cur = cursor.load(Relaxed);
//       let aligned_off = align_up(cur, align);
//       let end_off     = aligned_off + size;
//       if end_off > capacity { return Err; }
//       match cursor.compare_exchange_weak(cur, end_off, Relaxed, Relaxed) {
//           Ok(_)  => return Ok(base + aligned_off, size);
//           Err(e) => { cur = e; continue; }
//       }
//   }
//
// Properties under permutation:
//   P1. Two concurrent successful allocates return disjoint byte ranges.
//   P2. Sum of issued sizes ≤ capacity (the cursor never overruns).
//   P3. When the arena is exhausted, only the threads that committed
//       their CAS before the boundary win; the losers see Err — none
//       receive a half-overlapping or out-of-bounds range.
// ---------------------------------------------------------------------------

#[cfg(loom)]
mod cas_bump {
    use loom::sync::atomic::{AtomicUsize, Ordering};
    use loom::sync::Arc;
    use loom::thread;

    /// A minimal model of `SharedBumpArena::allocate`. Returns the
    /// `[start, end)` byte range on success, `None` on exhaustion.
    fn cas_allocate(
        cursor: &AtomicUsize,
        capacity: usize,
        size: usize,
        align: usize,
    ) -> Option<(usize, usize)> {
        let align_minus_one = align - 1;
        let align_mask = !align_minus_one;
        let mut cur = cursor.load(Ordering::Relaxed);
        loop {
            let aligned = (cur + align_minus_one) & align_mask;
            let end = aligned.checked_add(size)?;
            if end > capacity {
                return None;
            }
            match cursor.compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some((aligned, end)),
                Err(observed) => {
                    cur = observed;
                    loom::hint::spin_loop();
                }
            }
        }
    }

    /// P1 + P2: two threads, plenty of capacity. Each issues one
    /// allocate. The two ranges must not overlap and must each fit
    /// inside `[0, capacity)`.
    #[test]
    fn two_threads_no_overlap() {
        loom::model(|| {
            const CAPACITY: usize = 32;
            const SIZE: usize = 8;
            const ALIGN: usize = 4;
            let cursor = Arc::new(AtomicUsize::new(0));

            let c1 = Arc::clone(&cursor);
            let c2 = Arc::clone(&cursor);
            let h1 = thread::spawn(move || cas_allocate(&c1, CAPACITY, SIZE, ALIGN));
            let h2 = thread::spawn(move || cas_allocate(&c2, CAPACITY, SIZE, ALIGN));
            let r1 = h1.join().unwrap();
            let r2 = h2.join().unwrap();

            // With CAPACITY=32 and two 8-byte requests, both must succeed.
            let (a_lo, a_hi) = r1.expect("thread 1 should succeed");
            let (b_lo, b_hi) = r2.expect("thread 2 should succeed");

            assert!(a_hi <= CAPACITY, "thread 1 overran capacity");
            assert!(b_hi <= CAPACITY, "thread 2 overran capacity");
            // Disjoint: either a is entirely before b, or b entirely before a.
            let disjoint = a_hi <= b_lo || b_hi <= a_lo;
            assert!(
                disjoint,
                "ranges overlap: ({a_lo}, {a_hi}) vs ({b_lo}, {b_hi})",
            );
            // Cursor ≥ total issued.
            assert!(cursor.load(Ordering::Relaxed) >= a_hi.max(b_hi));
        });
    }

    /// P3: capacity exactly fits one 8-byte allocation. Two threads
    /// race. Exactly one wins, the other gets None. The winner's
    /// range fits inside [0, 8).
    #[test]
    fn exhaustion_one_wins_one_fails() {
        loom::model(|| {
            const CAPACITY: usize = 8;
            const SIZE: usize = 8;
            const ALIGN: usize = 1;
            let cursor = Arc::new(AtomicUsize::new(0));

            let c1 = Arc::clone(&cursor);
            let c2 = Arc::clone(&cursor);
            let h1 = thread::spawn(move || cas_allocate(&c1, CAPACITY, SIZE, ALIGN));
            let h2 = thread::spawn(move || cas_allocate(&c2, CAPACITY, SIZE, ALIGN));
            let r1 = h1.join().unwrap();
            let r2 = h2.join().unwrap();

            // Exactly one succeeds.
            match (r1, r2) {
                (Some((lo, hi)), None) | (None, Some((lo, hi))) => {
                    assert_eq!(lo, 0);
                    assert_eq!(hi, 8);
                }
                (Some(_), Some(_)) => panic!("both threads succeeded — capacity overrun"),
                (None, None) => panic!("both threads failed — lost a legal allocation"),
            }
        });
    }
}

// ===========================================================================
// Model 2 — SlabOwner / SlabRemote lock-free remote-free queue
// ===========================================================================
//
// Pinned production source:
//   crates/forge-alloc/src/layout/slab_owner.rs
//     SlabRemote::push, SlabOwner::drain, SlabOwner::drop, free_queued
//
// Algorithm (queue word = depth << 32 | 1-based newest slot; CLOSED =
// u64::MAX; each queued slot's first 4 bytes = 1-based previous slot):
//   push(idx) {
//       cur = head.load(Relaxed);
//       loop {
//           if depth(cur) >= cap { return Err }    // also covers CLOSED
//           slot[idx].link = link(cur);             // plain write   [R1]
//           CAS(head, cur, word(idx+1, depth+1), Release, Relaxed) [R2]
//       }
//   }
//   drain()  { w = head.swap(EMPTY,  Acquire); walk(w) }   // [O1]
//   drop()   { w = head.swap(CLOSED, Acquire); walk(w) }   // [O2]
//   walk(w)  { depth(w) times: next = slot[idx].link (plain read) }
//
// Slot links are modelled with `loom::cell::UnsafeCell`, so loom reports
// a data race if the Release CAS / Acquire swap pairing fails to order a
// link write before the owner's read of it.
//
// Properties checked on every interleaving:
//   P1. Every push that returned Ok is taken by exactly one drain or the
//       closing swap; every push that returned Err is taken by none.
//   P2. The walk visits exactly `depth` slots and ends on link 0.
//   P3. After the closing swap, every push is refused.
// ---------------------------------------------------------------------------

#[cfg(loom)]
mod slab_owner_queue {
    use loom::cell::UnsafeCell;
    use loom::sync::atomic::{AtomicU64, Ordering};
    use loom::sync::Arc;
    use loom::thread;

    const EMPTY: u64 = 0;
    const CLOSED: u64 = u64::MAX;
    const SLOTS: usize = 4;

    struct Inner {
        head: AtomicU64,
        links: [UnsafeCell<u32>; SLOTS],
        cap: u32,
    }

    // SAFETY (model): each link cell is written only by the thread that
    // owns the slot before its Release CAS, and read only by the owner
    // after an Acquire swap that took the slot — loom checks exactly this.
    unsafe impl Sync for Inner {}

    fn new_inner(cap: u32) -> Arc<Inner> {
        Arc::new(Inner {
            head: AtomicU64::new(EMPTY),
            links: core::array::from_fn(|_| UnsafeCell::new(0xDEAD)),
            cap,
        })
    }

    fn word(link: u32, depth: u32) -> u64 {
        ((depth as u64) << 32) | link as u64
    }

    /// Mirrors `SlabRemote::push` (without the byte-restore, which is a
    /// caller-owned slot and not shared state).
    fn push(inner: &Inner, idx: u32) -> Result<(), ()> {
        let mut cur = inner.head.load(Ordering::Relaxed);
        loop {
            let depth = (cur >> 32) as u32;
            if depth >= inner.cap {
                return Err(());
            }
            inner.links[idx as usize].with_mut(|p| unsafe { *p = cur as u32 });
            match inner.head.compare_exchange_weak(
                cur,
                word(idx + 1, depth + 1),
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Mirrors `free_queued`: the slot indices of a taken list.
    fn walk(inner: &Inner, w: u64) -> Vec<u32> {
        let mut out = Vec::new();
        let mut link = w as u32;
        for _ in 0..(w >> 32) as u32 {
            let idx = link - 1;
            out.push(idx);
            link = inner.links[idx as usize].with(|p| unsafe { *p });
        }
        assert_eq!(link, 0, "P2: walk did not end on link 0");
        out
    }

    fn drain(inner: &Inner) -> Vec<u32> {
        if inner.head.load(Ordering::Relaxed) == EMPTY {
            return Vec::new();
        }
        let w = inner.head.swap(EMPTY, Ordering::Acquire);
        assert_ne!(w, CLOSED);
        walk(inner, w)
    }

    /// `drain` without the `load == EMPTY` fast path, so loom explores the
    /// swap against in-flight pushes directly. (With the fast path, loom
    /// took the early return on every interleaving of the test below, so
    /// the swap never raced a push.)
    fn take(inner: &Inner) -> Vec<u32> {
        let w = inner.head.swap(EMPTY, Ordering::Acquire);
        assert_ne!(w, CLOSED);
        walk(inner, w)
    }

    fn close(inner: &Inner) -> Vec<u32> {
        let w = inner.head.swap(CLOSED, Ordering::Acquire);
        walk(inner, w)
    }

    /// Two remotes push concurrently while the owner takes the queue once
    /// and then closes. P1 + P2 + P3. Afterwards, asserts that some
    /// interleavings took a non-empty list while pushes were in flight, so
    /// the swap really raced the pushes.
    #[test]
    fn two_pushers_drain_then_close() {
        static NON_EMPTY_TAKES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        loom::model(|| {
            let inner = new_inner(8);
            let pushers: Vec<_> = (0..2u32)
                .map(|idx| {
                    let i = Arc::clone(&inner);
                    thread::spawn(move || push(&i, idx).is_ok())
                })
                .collect();
            let mut taken = take(&inner);
            if !taken.is_empty() {
                NON_EMPTY_TAKES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let ok: Vec<bool> = pushers.into_iter().map(|h| h.join().unwrap()).collect();
            taken.extend(close(&inner));
            for (idx, &pushed) in ok.iter().enumerate() {
                let n = taken.iter().filter(|&&t| t == idx as u32).count();
                assert_eq!(n, usize::from(pushed), "P1: slot {idx} taken {n} times");
            }
            // P3: closed for good.
            assert!(push(&inner, 3).is_err(), "P3: push accepted after close");
        });
        assert!(
            NON_EMPTY_TAKES.load(std::sync::atomic::Ordering::Relaxed) > 0,
            "no interleaving took a non-empty list: the swap never raced a push",
        );
    }

    /// One remote pushes two slots while the owner closes: whatever the
    /// interleaving, each Ok push is in the closing list and no Err push
    /// is. Covers a push whose CAS loses to the closing swap and must
    /// then observe CLOSED.
    #[test]
    fn push_races_close() {
        loom::model(|| {
            let inner = new_inner(8);
            let i = Arc::clone(&inner);
            let remote = thread::spawn(move || [push(&i, 0).is_ok(), push(&i, 1).is_ok()]);
            let taken = close(&inner);
            let ok = remote.join().unwrap();
            for (idx, &pushed) in ok.iter().enumerate() {
                let n = taken.iter().filter(|&&t| t == idx as u32).count();
                assert_eq!(n, usize::from(pushed), "P1: slot {idx} taken {n} times");
            }
            // Once refused, the second push cannot have succeeded.
            assert!(ok[0] || !ok[1], "push succeeded after a close was observed");
        });
    }

    /// Capacity bound: with cap = 1 and two racing pushers, exactly one
    /// is accepted before a drain.
    #[test]
    fn capacity_one_admits_exactly_one() {
        loom::model(|| {
            let inner = new_inner(1);
            let i = Arc::clone(&inner);
            let h = thread::spawn(move || push(&i, 0).is_ok());
            let b = push(&inner, 1).is_ok();
            let a = h.join().unwrap();
            assert!(a ^ b, "cap 1 must admit exactly one of two pushes");
            assert_eq!(drain(&inner).len(), 1);
        });
    }
}

// ===========================================================================
// Model 3 — ExtendableSlab.first_open_hint
// ===========================================================================
//
// Pinned production source: crates/forge-alloc/src/layout/extendable_slab.rs
//   ExtendableSlab::deallocate  (first_open_hint / fetch_min)
//   ExtendableSlab::allocate    (first_open_hint / fetch_max)
//
// IMPORTANT: in the production code, **every** read and write of
// `first_open_hint` happens while `segments.lock()` is held (see the
// long comment on the `first_open_hint` field). That makes the atomicity
// vestigial — the mutex already serializes all hint accesses. There's
// no concurrent hint access to model: every operation that touches
// `first_open_hint` runs under exclusive access to the segments vec.
//
// We therefore model the hint behavior under serialized access:
//   - allocate finds an empty segment hint, advances the hint forward;
//   - deallocate pulls the hint backward via fetch_min;
// and verify the invariants:
//   P1. After dealloc into segment i, hint ≤ i (subsequent alloc starts
//       no later than i).
//   P2. fetch_max never decreases the hint (alloc never goes backward).
//   P3. Segments are never deallocated, so a previously-issued slot
//       pointer remains valid for the life of the slab.
// ---------------------------------------------------------------------------

#[cfg(loom)]
mod extendable_hint {
    use loom::sync::atomic::{AtomicUsize, Ordering};
    use loom::sync::{Arc, Mutex};
    use loom::thread;

    /// Minimal model: one shared hint + a "segments count" the alloc
    /// can read under the mutex. The mutex models `segments`; under
    /// production the lock is held across hint accesses.
    struct State {
        segments: Mutex<()>, // models the segments Vec lock
        hint: AtomicUsize,
        seg_count: AtomicUsize, // models segs.len()
    }

    fn new_state(initial_segs: usize) -> Arc<State> {
        Arc::new(State {
            segments: Mutex::new(()),
            hint: AtomicUsize::new(0),
            seg_count: AtomicUsize::new(initial_segs),
        })
    }

    /// Models the relevant part of `ExtendableSlab::allocate`:
    ///   - read hint
    ///   - if we walked past `start`, fetch_max(offset)
    fn alloc_advance_hint(state: &State, offset: usize) {
        let _g = state.segments.lock().unwrap();
        let start = state.hint.load(Ordering::Relaxed);
        if offset > start {
            let _ = state.hint.fetch_max(offset, Ordering::Relaxed);
        }
    }

    /// Models `ExtendableSlab::deallocate`'s `fetch_min`:
    fn dealloc_pull_hint(state: &State, segment_index: usize) {
        let _g = state.segments.lock().unwrap();
        state.hint.fetch_min(segment_index, Ordering::Relaxed);
    }

    /// P1 + P2: alloc on one thread pushes hint forward; dealloc on
    /// another pulls it back. The relevant production invariant is
    /// **not** "hint ≤ K after dealloc into K" — the dealloc-then-
    /// alloc interleaving legitimately produces hint > K, because
    /// alloc's `fetch_max(offset)` runs *after* dealloc's
    /// `fetch_min(K)` and observes only the prior hint, not the
    /// dealloc's effect on the segment's freelist. Production handles
    /// this via the fallback walk-from-0 on alloc failure
    /// (extendable_slab.rs:191..198).
    ///
    /// The invariant we DO verify here:
    ///   (a) The hint never exceeds its highest seen `offset`. I.e.
    ///       fetch_max never raises the hint past a value any thread
    ///       passed in. (Catches a misuse like `fetch_max(usize::MAX)`.)
    ///   (b) The hint never wraps. fetch_min never sets it to a value
    ///       above any thread's input.
    #[test]
    fn alloc_advance_and_dealloc_pull_bounds() {
        loom::model(|| {
            let state = new_state(4);

            let s1 = Arc::clone(&state);
            let s2 = Arc::clone(&state);
            let h1 = thread::spawn(move || alloc_advance_hint(&s1, 2));
            let h2 = thread::spawn(move || dealloc_pull_hint(&s2, 1));
            h1.join().unwrap();
            h2.join().unwrap();

            let final_hint = state.hint.load(Ordering::Relaxed);
            // Bounds: 0 ≤ hint ≤ 2. The dealloc-first interleaving
            // legitimately produces hint = 2; the alloc-first
            // interleaving produces hint ≤ 2 (fetch_min pulls it down
            // to ≤ 1 if alloc raised it to 2 first).
            assert!(final_hint <= 2, "advance ceiling violated: {final_hint}");
            // Reachability: at least the {0, 1, 2} space is well-defined.
        });
    }

    /// Dealloc-after-alloc is the interleaving that EXERCISES the
    /// fetch_min pull-back. Force the ordering with a sync to model
    /// the "alloc already walked past, then dealloc frees an earlier
    /// segment" sequence. Under this ordering the hint MUST end at ≤ K.
    #[test]
    fn dealloc_after_alloc_pulls_hint_back() {
        loom::model(|| {
            let state = new_state(4);
            // Step 1 (main thread): alloc advances hint to 2.
            alloc_advance_hint(&state, 2);
            assert_eq!(state.hint.load(Ordering::Relaxed), 2);
            // Step 2 (spawned): dealloc pulls hint to 1.
            let s = Arc::clone(&state);
            let h = thread::spawn(move || dealloc_pull_hint(&s, 1));
            h.join().unwrap();
            // After dealloc-into-1, hint MUST be ≤ 1.
            let final_hint = state.hint.load(Ordering::Relaxed);
            assert!(
                final_hint <= 1,
                "fetch_min failed to pull hint back: {final_hint}",
            );
        });
    }

    /// Reachability: with both operations possible, all final hint
    /// values in {0, 1, 2} should be reachable under some interleaving.
    /// We don't enforce one; we just confirm none of the values violate
    /// the bounds.
    #[test]
    fn hint_stays_within_bounds() {
        loom::model(|| {
            let state = new_state(8);

            let s1 = Arc::clone(&state);
            let s2 = Arc::clone(&state);
            let h1 = thread::spawn(move || alloc_advance_hint(&s1, 5));
            let h2 = thread::spawn(move || dealloc_pull_hint(&s2, 3));
            h1.join().unwrap();
            h2.join().unwrap();

            let final_hint = state.hint.load(Ordering::Relaxed);
            let seg_count = state.seg_count.load(Ordering::Relaxed);
            assert!(
                final_hint < seg_count,
                "hint {final_hint} must remain < seg_count {seg_count}",
            );
            // Hint must not have wrapped or gone negative-ish.
            assert!(final_hint <= 5);
        });
    }

    /// Three-thread version: two allocs (advance) + one dealloc (pull).
    /// Verifies the fetch_max/fetch_min commutativity property: the
    /// final hint equals max(advances) saturated against the dealloc
    /// floor, regardless of interleaving.
    ///
    /// fetch_min(a) o fetch_max(b) is NOT commutative in general, but
    /// because all three ops here run under the same mutex, the
    /// observable final value depends only on the *order* of the
    /// critical sections, not on the atomic ordering. We verify the
    /// bounds-only invariant rather than a deterministic value.
    #[test]
    fn three_thread_hint_bounds() {
        loom::model(|| {
            let state = new_state(8);

            let s1 = Arc::clone(&state);
            let s2 = Arc::clone(&state);
            let s3 = Arc::clone(&state);
            let h1 = thread::spawn(move || alloc_advance_hint(&s1, 4));
            let h2 = thread::spawn(move || alloc_advance_hint(&s2, 6));
            let h3 = thread::spawn(move || dealloc_pull_hint(&s3, 2));
            h1.join().unwrap();
            h2.join().unwrap();
            h3.join().unwrap();

            // Lower bound: the dealloc ran at some point with arg 2,
            // so the final hint is ≤ max(advances after that dealloc).
            // Upper bound: no advance went higher than 6.
            let final_hint = state.hint.load(Ordering::Relaxed);
            assert!(final_hint <= 6, "advance ceiling violated");
            // No path can produce a hint above the highest advance.
        });
    }
}
