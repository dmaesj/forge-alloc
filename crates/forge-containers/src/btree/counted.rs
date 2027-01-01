//! Order statistics of [`Counted`] trees (design §6.7): `rank`, `index_of`,
//! `nth`, `nth_mut`, `range_by_index`, `count_range`,
//! `drain_range_by_index`. Each descends once, reading the per-edge counts
//! of the internal nodes on the way: O(height · fan-out), no allocation.

use core::borrow::Borrow;
use core::ops::{Bound, RangeBounds};

use forge_alloc_core::Allocator;

use super::iter::{DrainRange, Iter};
use super::map::{search_node, BTreeMap};
use super::node::{NodePtr, Slots};
use super::raw::{Edge, Kv, RawRange};
use super::set::{self, BTreeSet};
use super::Counted;

type S<K, V> = Slots<K, V>;

/// Clamp an index range to `[0, len]`; empty (`a >= b`) never panics.
fn index_bounds(r: &impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    let a = match r.start_bound() {
        Bound::Included(&a) => a,
        Bound::Excluded(&a) => a.saturating_add(1),
        Bound::Unbounded => 0,
    };
    let b = match r.end_bound() {
        Bound::Included(&b) => b.saturating_add(1),
        Bound::Excluded(&b) => b,
        Bound::Unbounded => len,
    };
    let b = b.min(len);
    (a.min(b), b)
}

/// The element at index `i` of the subtree under `node` (level `h`).
///
/// # Safety
/// `node` is live at level `h` of a counted tree with exact counts, and
/// `i` is less than the subtree's size.
unsafe fn kv_at<K, V>(mut node: NodePtr, mut h: usize, mut i: usize) -> Kv {
    // SAFETY: (whole body) live nodes; indices stay within `[0, len]`
    // because `i` is below the subtree size.
    unsafe {
        while h > 0 {
            let mut e = 0;
            loop {
                let c = S::<K, V>::count(node, e);
                if i < c {
                    break;
                }
                if i == c {
                    return Kv {
                        node,
                        height: h,
                        idx: e,
                    };
                }
                i -= c + 1;
                e += 1;
                debug_assert!(e <= S::<K, V>::len(node), "I9: counts below the index");
            }
            node = S::<K, V>::edge(node, e);
            h -= 1;
        }
        debug_assert!(i < S::<K, V>::len(node), "I9: counts below the index");
        Kv {
            node,
            height: 0,
            idx: i,
        }
    }
}

/// The number of elements before leaf edge `e` (counted trees).
///
/// # Safety
/// `e` is a leaf edge of a live counted tree with exact counts.
pub(crate) unsafe fn edge_rank<K, V>(e: Edge) -> usize {
    let mut r = e.idx;
    let mut n = e.node;
    // SAFETY: caller; parent links are valid (I4).
    unsafe {
        while let Some(p) = S::<K, V>::parent(n) {
            let pi = S::<K, V>::parent_idx(n);
            for c in 0..pi {
                r += S::<K, V>::count(p, c) + 1;
            }
            n = p;
        }
    }
    r
}

/// The leaf edge with exactly `pos` elements of the subtree before it.
///
/// # Safety
/// As [`kv_at`], with `pos <=` the subtree's size.
pub(crate) unsafe fn edge_at<K, V>(mut node: NodePtr, mut h: usize, mut pos: usize) -> Edge {
    // SAFETY: as in `kv_at`.
    unsafe {
        while h > 0 {
            let mut e = 0;
            loop {
                let c = S::<K, V>::count(node, e);
                if pos <= c {
                    break;
                }
                pos -= c + 1;
                e += 1;
                debug_assert!(e <= S::<K, V>::len(node), "I9: counts below the index");
            }
            node = S::<K, V>::edge(node, e);
            h -= 1;
        }
        debug_assert!(pos <= S::<K, V>::len(node), "I9: counts below the index");
        Edge { node, idx: pos }
    }
}

impl<K, V, A: Allocator> BTreeMap<K, V, A, Counted> {
    /// Whether `key` is present, and the number of elements `< key` (or
    /// `<= key` if `le`). One descent.
    fn rank_impl<Q>(&self, key: &Q, le: bool) -> (bool, usize)
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        let (Some(mut node), mut h) = self.raw_parts() else {
            return (false, 0);
        };
        let mut rank = 0;
        let mut cmp = |k: &K| key.cmp(k.borrow());
        // SAFETY: (whole loop) descent through live nodes of a counted tree
        // with exact counts; indices from `search_node` are in `[0, len]`.
        unsafe {
            loop {
                let (found, i) = search_node::<K, V>(node, &mut cmp);
                let below = |n: NodePtr, upto: usize| {
                    (0..upto).map(|e| S::<K, V>::count(n, e)).sum::<usize>()
                };
                if h == 0 {
                    return (found, rank + i + usize::from(found && le));
                }
                if found {
                    return (true, rank + below(node, i + 1) + i + usize::from(le));
                }
                rank += below(node, i) + i;
                node = S::<K, V>::edge(node, i);
                h -= 1;
            }
        }
    }

    /// The number of elements less than `key`: the index `key` has, or
    /// would have once inserted (a lower bound). Defined whether or not
    /// `key` is present. O(log n).
    ///
    /// For the number of elements `<= key`, use
    /// [`count_range(..=key)`](Self::count_range).
    pub fn rank<Q>(&self, key: &Q) -> usize
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.rank_impl(key, false).1
    }

    /// The index of `key` in key order, if present. O(log n), one descent.
    pub fn index_of<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        let (found, r) = self.rank_impl(key, false);
        found.then_some(r)
    }

    /// The `i`-th smallest key and its value. O(log n).
    pub fn nth(&self, i: usize) -> Option<(&K, &V)> {
        if i >= self.len() {
            return None;
        }
        let (root, h) = self.raw_parts();
        // SAFETY: `i < len`; shared references to single slots for `&self`.
        unsafe {
            let kv = kv_at::<K, V>(root?, h, i);
            Some((kv.key::<K, V>(), kv.val::<K, V>()))
        }
    }

    /// The `i`-th smallest key and a mutable reference to its value.
    pub fn nth_mut(&mut self, i: usize) -> Option<(&K, &mut V)> {
        if i >= self.len() {
            return None;
        }
        let (root, h) = self.raw_parts();
        // SAFETY: `i < len`; `&mut self` is exclusive; single-slot
        // references (I13).
        unsafe {
            let kv = kv_at::<K, V>(root?, h, i);
            Some((kv.key::<K, V>(), kv.val_mut::<K, V>()))
        }
    }

    /// The leaf-edge range of indices `[a, b)`, clamped; `None` if empty.
    fn index_range(&self, r: &impl RangeBounds<usize>) -> (Option<RawRange>, usize) {
        let (a, b) = index_bounds(r, self.len());
        let (Some(root), h) = self.raw_parts() else {
            return (None, 0);
        };
        if a >= b {
            return (None, 0);
        }
        // SAFETY: `a < b <= len`.
        let range = unsafe {
            RawRange {
                front: edge_at::<K, V>(root, h, a),
                back: edge_at::<K, V>(root, h, b),
            }
        };
        (Some(range), b - a)
    }

    /// Iterator over the elements with indices in `r`, in order. The range
    /// is clamped to `[0, len]`; reversed or empty ranges give an empty
    /// iterator (never a panic). Double-ended, exact-size. O(log n) to
    /// create.
    ///
    /// The iterator has no O(log n) `nth`: `.skip(offset)` or `.nth(offset)`
    /// on it walks `offset` elements. To start at an offset, put it in the
    /// range instead: `range_by_index(offset..)` (pagination:
    /// `range_by_index(offset..offset + limit)`).
    pub fn range_by_index<R: RangeBounds<usize>>(&self, r: R) -> Iter<'_, K, V> {
        let (range, n) = self.index_range(&r);
        Iter::new(range, n)
    }

    /// Remove the elements with indices in `r` (clamped as in
    /// [`Self::range_by_index`]), yielding them in order. Dropping the
    /// iterator early removes the rest. Never allocates.
    pub fn drain_range_by_index<R: RangeBounds<usize>>(
        &mut self,
        r: R,
    ) -> DrainRange<'_, K, V, A, Counted> {
        let (range, n) = self.index_range(&r);
        // As in `BTreeMap::drain_range`: `r` goes before the iterator
        // exists, so an unwinding `Drop` of `r` can never drain the range.
        drop(r);
        DrainRange::new(self, range, n)
    }

    /// The number of elements whose keys lie in `r`. O(log n): two rank
    /// descents. Every bound kind works. Reversed bounds, or
    /// `(Excluded(x), Excluded(x))`, give 0 (never a panic).
    pub fn count_range<Q, R>(&self, r: R) -> usize
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
        R: RangeBounds<Q>,
    {
        let lower = match r.start_bound() {
            Bound::Included(x) => self.rank_impl(x, false).1,
            Bound::Excluded(x) => self.rank_impl(x, true).1,
            Bound::Unbounded => 0,
        };
        let upper = match r.end_bound() {
            Bound::Included(x) => self.rank_impl(x, true).1,
            Bound::Excluded(x) => self.rank_impl(x, false).1,
            Bound::Unbounded => self.len(),
        };
        upper.saturating_sub(lower)
    }
}

impl<K, A: Allocator> BTreeSet<K, A, Counted> {
    /// The number of elements less than `value` (a lower bound); see
    /// [`BTreeMap::rank`].
    pub fn rank<Q>(&self, value: &Q) -> usize
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.as_map().rank(value)
    }

    /// The index of `value`, if present.
    pub fn index_of<Q>(&self, value: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.as_map().index_of(value)
    }

    /// The `i`-th smallest element.
    pub fn nth(&self, i: usize) -> Option<&K> {
        self.as_map().nth(i).map(|(k, ())| k)
    }

    /// Iterator over the elements with indices in `r`; see
    /// [`BTreeMap::range_by_index`].
    pub fn range_by_index<R: RangeBounds<usize>>(&self, r: R) -> set::Iter<'_, K> {
        set::Iter::from_keys(self.as_map().range_by_index(r))
    }

    /// The number of elements in `r`; see [`BTreeMap::count_range`].
    pub fn count_range<Q, R>(&self, r: R) -> usize
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
        R: RangeBounds<Q>,
    {
        self.as_map().count_range(r)
    }

    /// Remove the elements with indices in `r`, yielding them in order;
    /// dropping the iterator early removes the rest. See
    /// [`BTreeMap::drain_range_by_index`].
    pub fn drain_range_by_index<R: RangeBounds<usize>>(
        &mut self,
        r: R,
    ) -> set::DrainRange<'_, K, A, Counted> {
        set::DrainRange::from_map(self.as_map_mut().drain_range_by_index(r))
    }
}

#[cfg(test)]
pub(crate) fn index_bounds_for_test(r: &impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    index_bounds(r, len)
}
