//! Re-key fast paths (design §17) for [`BTreeMap::try_replace_key`].
//!
//! Before `f` runs, with the tree untouched, the new position is located:
//! first by probing `new_cmp` against the old slot's neighbours and one
//! slot further (the new key stays in the old slot, or passes one
//! neighbour in the old leaf), else by a `new_cmp` descent, which qualifies
//! when it ends elsewhere in the old leaf or in another leaf that has room.
//! Then the old pair is read out (the slot is *vacated*, its bits left
//! behind), `f` runs, the result is checked with at most two `Ord` calls
//! against the target's neighbours, and the new pair is written:
//!
//! - [`Target::InPlace`]: into the old slot, at any level;
//! - [`Target::Shift`]: a shift within the old leaf; no subtree size
//!   changes, so a Counted tree updates no count;
//! - [`Target::Room`]: an insertion into a leaf with room, then the vacated
//!   slot is removed as `remove` would (merges go to the spares of a
//!   reservation).
//!
//! None of them allocates. Everything else (a full target leaf other than
//! the old slot's, a collision with a stored key, a descent that ends next
//! to the old slot) goes to the soft-removal path. A single-leaf tree never
//! needs room: its moves are shifts, even when the leaf is full.
//!
//! A vacated slot is never read again as a `K` or `V`: `f` may have freed
//! the old pair's resources. If `f`, `new_cmp` or `Ord` unwinds while the
//! slot is vacated, [`Vacated`]'s drop removes it structurally
//! ([`BTreeMap::remove_vacated`]); the pair `f` returned is dropped by the
//! unwind.

use core::cmp::Ordering;
use core::ptr;

use forge_alloc_core::Allocator;

use super::{add_path, BTreeMap, InsertError, NodePtr, ReplaceKeyResult, Search, S};
use crate::btree::raw::{next_edge, next_kv, prev_edge, prev_kv, Edge, Kv};
use crate::btree::Counting;

// Path counts of re-keys on this thread (tests only): in place, shift,
// room, slow (including a failed `Ord` confirmation).
#[cfg(test)]
std::thread_local! {
    pub(crate) static PATHS: core::cell::Cell<[usize; 4]> = const { core::cell::Cell::new([0; 4]) };
}

#[inline(always)]
fn count_path(_i: usize) {
    #[cfg(test)]
    PATHS.with(|p| {
        let mut a = p.get();
        a[_i] += 1;
        p.set(a);
    });
}

/// Outcome of [`BTreeMap::replace_key_fast`].
pub(crate) enum Fast<K, V, F> {
    /// Handled; the map is valid.
    Done(ReplaceKeyResult<K, V>),
    /// Not a fast case. Nothing changed and `f` did not run. `Some(edge)`:
    /// the new key's leaf edge, found by the descent, in a full leaf other
    /// than the old slot's, which is a leaf slot: the edge stays valid after
    /// the slow path's soft removal, so it need not search again.
    Slow(F, Hint),
}

/// Where the new pair goes, decided before `f` runs.
#[derive(Clone, Copy)]
enum Target {
    /// Into the old slot itself (any level).
    InPlace,
    /// Leaf slot `to` (an index in the leaf without the old element), with
    /// the old element at leaf slot `from`.
    Shift { from: usize, to: usize },
    /// Leaf edge `at` of `leaf`, a leaf other than the old slot's node, with
    /// room for one more element.
    Room { leaf: NodePtr, at: usize },
}

/// A fast case: the target and its two neighbours (for the `Ord` check).
type Planned = (Target, Option<Kv>, Option<Kv>);

/// The slow path's hint: see [`Fast::Slow`].
type Hint = Option<(NodePtr, usize)>;

/// Result of probing the old leaf.
enum Probe {
    /// The new key goes to leaf slot `.0`, between `.1` and `.2`.
    Hit(usize, Option<Kv>, Option<Kv>),
    /// It leaves the leaf (or the probe could not tell).
    Miss,
    /// It equals a stored key.
    Collide,
}

impl<K, V, A: Allocator, C: Counting> BTreeMap<K, V, A, C> {
    /// Try the fast cases of a re-key of the element at `(node, height,
    /// idx)`. See the module docs; `check` asserts the `new_cmp` contract as
    /// in [`Self::replace_key_impl`].
    ///
    /// # Safety
    /// `(node, height, idx)` is an element of the current tree.
    pub(crate) unsafe fn replace_key_fast<G, F>(
        &mut self,
        node: NodePtr,
        height: usize,
        idx: usize,
        new_cmp: &mut G,
        f: F,
        check: bool,
    ) -> Fast<K, V, F>
    where
        K: Ord,
        G: FnMut(&K) -> Ordering,
        F: FnOnce(K, V) -> (K, V),
    {
        // SAFETY: the slot is an element of the current tree (caller), which
        // nothing changes until `f` runs.
        let (target, lo, hi) = match unsafe { self.plan(node, height, idx, new_cmp) } {
            Ok(p) => p,
            Err(hint) => {
                count_path(3);
                return Fast::Slow(f, hint);
            }
        };

        // Read the old pair out. From here until the commit the slot is
        // vacated; `guard` removes it if anything unwinds.
        // SAFETY: the slot is initialized; it is not read again.
        let (k, v) = unsafe {
            (
                ptr::read(S::<K, V>::key(node, idx)),
                ptr::read(S::<K, V>::val(node, idx)),
            )
        };
        let mut guard = Vacated {
            map: self,
            node,
            height,
            idx,
            armed: true,
        };
        let (k, v) = f(k, v);
        if check {
            assert!(
                new_cmp(&k) == Ordering::Equal,
                "try_replace_key: `new_cmp` disagrees with the key `f` returned"
            );
        }
        // Confirm with `Ord` (at most two calls) that the new key belongs
        // between the target's neighbours; `new_cmp` may disagree with `Ord`.
        // SAFETY: `lo` and `hi` are initialized slots other than the vacated
        // one (`plan` excludes it), in a tree `f` could not touch.
        let fits = unsafe {
            lo.is_none_or(|a| a.key::<K, V>().cmp(&k) == Ordering::Less)
                && hi.is_none_or(|b| k.cmp(b.key::<K, V>()) == Ordering::Less)
        };
        if !fits {
            // Remove the vacated slot, then insert where `Ord` says.
            drop(guard);
            count_path(3);
            return Fast::Done(self.insert_moved(k, v));
        }
        guard.armed = false;
        drop(guard);
        // SAFETY: commit; no user code runs. The slot is vacated. `Shift`
        // moves initialized slots of the same leaf over it and writes the new
        // pair into the freed position; `Room` inserts into another leaf
        // with room (which moves nothing in the old slot's node) and then
        // removes the vacated slot.
        unsafe {
            match target {
                Target::InPlace => {
                    count_path(0);
                    ptr::write(S::<K, V>::key(node, idx), k);
                    ptr::write(S::<K, V>::val(node, idx), v);
                }
                Target::Shift { from, to } => {
                    count_path(1);
                    if to > from {
                        S::<K, V>::move_kv(node, from + 1, node, from, to - from);
                    } else {
                        S::<K, V>::move_kv(node, to, node, to + 1, from - to);
                    }
                    ptr::write(S::<K, V>::key(node, to), k);
                    ptr::write(S::<K, V>::val(node, to), v);
                }
                Target::Room { leaf, at } => {
                    count_path(2);
                    S::<K, V>::insert_kv_fit(leaf, at, k, v);
                    self.len += 1;
                    if C::COUNTED {
                        add_path::<K, V, C>(leaf, true);
                    }
                    self.remove_vacated(node, height, idx);
                    self.maybe_shrink();
                }
            }
        }
        Fast::Done(Ok(Some(None)))
    }

    /// Locate the new key's position for a fast case, or `Err` (with the
    /// hint of [`Fast::Slow`]) for the soft-removal path. Calls only `new_cmp`; changes nothing.
    ///
    /// # Safety
    /// `(node, height, idx)` is an element of the current tree.
    unsafe fn plan<G>(
        &self,
        node: NodePtr,
        height: usize,
        idx: usize,
        new_cmp: &mut G,
    ) -> Result<Planned, Hint>
    where
        G: FnMut(&K) -> Ordering,
    {
        let slot = Kv { node, height, idx };
        // SAFETY: (whole body) the tree is valid; every key read is an
        // initialized slot of a live node (I3), never the old slot's
        // neighbours' own positions after a change (nothing changes here).
        unsafe {
            let pred = || prev_kv::<K, V>(prev_edge::<K, V>(slot));
            let succ = next_kv::<K, V>(next_edge::<K, V>(slot));
            let mut cmp =
                |kv: Option<Kv>, none: Ordering| kv.map_or(none, |kv| new_cmp(kv.key::<K, V>()));
            let leaf_len = if height == 0 { S::<K, V>::len(node) } else { 0 };
            let probe = match cmp(succ, Ordering::Less) {
                Ordering::Equal => Probe::Collide,
                Ordering::Less => {
                    let p = pred();
                    match cmp(p, Ordering::Greater) {
                        Ordering::Greater => return Ok((Target::InPlace, p, succ)),
                        Ordering::Equal => Probe::Collide,
                        // Below the predecessor: a leaf slot whose
                        // predecessor is in the same leaf may move down in it.
                        Ordering::Less if height == 0 && idx >= 1 => {
                            probe_down(node, idx, &mut cmp)
                        }
                        Ordering::Less => Probe::Miss,
                    }
                }
                Ordering::Greater if height == 0 && idx + 1 < leaf_len => {
                    probe_up::<K, V>(node, idx, &mut cmp)
                }
                Ordering::Greater => Probe::Miss,
            };
            match probe {
                Probe::Hit(to, lo, hi) => Ok((Target::Shift { from: idx, to }, lo, hi)),
                Probe::Collide => Err(None),
                Probe::Miss => {
                    // Another leaf with room: found by a `new_cmp` descent.
                    let Some(Search::GoDown(leaf, at)) = self.search_by(&mut *new_cmp) else {
                        return Err(None);
                    };
                    let e = Edge {
                        node: leaf,
                        idx: at,
                    };
                    let (lo, hi) = (prev_kv::<K, V>(e), next_kv::<K, V>(e));
                    // Next to the old slot (only if `new_cmp` answered the
                    // probes and the descent differently): its bits must not
                    // be compared after `f`; leave it to the slow path.
                    let is_old =
                        |kv: Option<Kv>| kv.is_some_and(|kv| kv.node == node && kv.idx == idx);
                    if is_old(lo) || is_old(hi) {
                        return Err(None);
                    }
                    if leaf == node {
                        // Elsewhere in the old leaf: pre-removal edge `at`
                        // (not `idx` or `idx + 1`, excluded just above) is
                        // slot `at - 1` or `at` once the old element is out.
                        let to = if at > idx { at - 1 } else { at };
                        return Ok((Target::Shift { from: idx, to }, lo, hi));
                    }
                    if S::<K, V>::len(leaf) == S::<K, V>::cap(leaf) {
                        return Err((height == 0).then_some((leaf, at)));
                    }
                    Ok((Target::Room { leaf, at }, lo, hi))
                }
            }
        }
    }

    /// Insert a moved pair whose old slot is already gone: a collision
    /// replaces the value (the new key is dropped last), otherwise a normal
    /// insertion (spares first). Then the best-effort shrink.
    fn insert_moved(&mut self, k: K, v: V) -> ReplaceKeyResult<K, V>
    where
        K: Ord,
    {
        let mut dead_key = None;
        let out = match self.search(&k) {
            Some(Search::Found(n, _, i)) => {
                dead_key = Some(k);
                // SAFETY: the slot is initialized.
                Ok(Some(Some(unsafe { ptr::replace(S::<K, V>::val(n, i), v) })))
            }
            found => {
                let at = match found {
                    Some(Search::GoDown(leaf, i)) => Some((leaf, i)),
                    _ => None,
                };
                // SAFETY: `at` comes from the search just above.
                match unsafe { self.insert_vacant(at, k, v) } {
                    Ok(_) => Ok(Some(None)),
                    Err(e) => Err(InsertError::new(Some(e.into_inner()))),
                }
            }
        };
        self.maybe_shrink();
        // `out` is a local: dropped, not leaked, if `K::drop` unwinds
        // (rust-lang/rust#47949).
        drop(dead_key);
        out
    }

    /// Remove the element slot `(node, height, idx)` whose pair was moved
    /// out (its bits are never read), as [`Self::remove_at`] does: an
    /// internal slot takes its in-order predecessor. Never allocates, runs
    /// no user code; freed nodes go to the spares of a reservation.
    ///
    /// # Safety
    /// The slot exists in the current tree, `height` is `node`'s level, and
    /// the slot's pair has been moved out.
    pub(crate) unsafe fn remove_vacated(&mut self, node: NodePtr, height: usize, idx: usize) {
        // SAFETY: (whole body) live nodes; indices follow I3/I4. The vacated
        // slot is only overwritten (raw copy or write), never read.
        unsafe {
            let leaf = if height == 0 {
                let len = S::<K, V>::len(node);
                S::<K, V>::move_kv(node, idx + 1, node, idx, len - idx - 1);
                S::<K, V>::set_len(node, len - 1);
                node
            } else {
                let mut n = S::<K, V>::edge(node, idx);
                for _ in 1..height {
                    n = S::<K, V>::edge(n, S::<K, V>::len(n));
                }
                let (pk, pv) = S::<K, V>::remove_kv(n, S::<K, V>::len(n) - 1);
                ptr::write(S::<K, V>::key(node, idx), pk);
                ptr::write(S::<K, V>::val(node, idx), pv);
                n
            };
            self.len -= 1;
            if C::COUNTED {
                add_path::<K, V, C>(leaf, false);
            }
            self.fix_underflow(leaf, &mut None);
        }
    }
}

/// Probe one slot past the successor: the old leaf slot `idx` has its
/// successor `leaf[idx + 1]` below the new key. A hit is the one-neighbour
/// move (the ZINCRBY shape); longer moves are left to the descent.
///
/// # Safety
/// `leaf` is a live leaf of the current tree; `idx + 1 < len(leaf)`.
unsafe fn probe_up<K, V>(
    leaf: NodePtr,
    idx: usize,
    cmp: &mut impl FnMut(Option<Kv>, Ordering) -> Ordering,
) -> Probe {
    // SAFETY: caller; slots `< len` are initialized.
    let len = unsafe { S::<K, V>::len(leaf) };
    let at = |i| {
        Some(Kv {
            node: leaf,
            height: 0,
            idx: i,
        })
    };
    // The new pair goes just below pre-removal slot `idx + 2` (or the
    // leaf's upper bound), at slot `idx + 1` once the old element is out.
    if idx + 2 < len {
        match cmp(at(idx + 2), Ordering::Less) {
            Ordering::Less => Probe::Hit(idx + 1, at(idx + 1), at(idx + 2)),
            Ordering::Equal => Probe::Collide,
            Ordering::Greater => Probe::Miss,
        }
    } else {
        Probe::Miss
    }
}

/// [`probe_up`] mirrored: the predecessor `leaf[idx - 1]` is above the new
/// key (`1 <= idx < len(leaf)`). Reads nothing itself: `cmp` does.
fn probe_down(
    leaf: NodePtr,
    idx: usize,
    cmp: &mut impl FnMut(Option<Kv>, Ordering) -> Ordering,
) -> Probe {
    let at = |i| {
        Some(Kv {
            node: leaf,
            height: 0,
            idx: i,
        })
    };
    // The new pair goes just above slot `idx - 2`, at slot `idx - 1`.
    if idx >= 2 {
        match cmp(at(idx - 2), Ordering::Greater) {
            Ordering::Greater => Probe::Hit(idx - 1, at(idx - 2), at(idx - 1)),
            Ordering::Equal => Probe::Collide,
            Ordering::Less => Probe::Miss,
        }
    } else {
        Probe::Miss
    }
}

/// Removes a vacated slot if dropped while armed (an unwind out of `f`,
/// `new_cmp` or `Ord`).
struct Vacated<'a, K, V, A: Allocator, C: Counting> {
    map: &'a mut BTreeMap<K, V, A, C>,
    node: NodePtr,
    height: usize,
    idx: usize,
    armed: bool,
}

impl<K, V, A: Allocator, C: Counting> Drop for Vacated<'_, K, V, A, C> {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: the slot was vacated by `replace_key_fast` and the tree
            // is otherwise unchanged (`f` has no access to it).
            unsafe { self.map.remove_vacated(self.node, self.height, self.idx) };
        }
    }
}
