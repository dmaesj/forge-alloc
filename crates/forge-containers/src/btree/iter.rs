//! Map iterators (design §7). Every borrowing iterator is two leaf-edge
//! handles over the tree, so it is a few words in size and never allocates.

use core::fmt;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::{mem, ptr};

use forge_alloc_core::Allocator;

use super::counted::{edge_at, edge_rank};
use super::map::BTreeMap;
use super::node::Slots as S;
use super::raw::{next_edge, next_kv, DyingRange, Edge, Kv, RawRange};
use super::{Counting, Global, Plain};

/// `min`/`max` of an iterator in key order: one step from an end
/// (O(height)) instead of a full walk, as std.
macro_rules! sorted_min_max {
    (@sorted $item:ty) => {
        fn min(mut self) -> Option<$item>
        where
            $item: Ord,
        {
            self.next()
        }

        fn max(mut self) -> Option<$item>
        where
            $item: Ord,
        {
            self.next_back()
        }
    };
}

// ------------------------------------------------------------------- Iter

/// Iterator over `(&K, &V)` in key order, from [`BTreeMap::iter`](super::BTreeMap::iter).
pub struct Iter<'a, K, V> {
    range: Option<RawRange>,
    length: usize,
    _m: PhantomData<&'a (K, V)>,
}

impl<K, V> Iter<'_, K, V> {
    pub(crate) fn new(range: Option<RawRange>, length: usize) -> Self {
        Self {
            range,
            length,
            _m: PhantomData,
        }
    }
}

impl<K, V> Clone for Iter<'_, K, V> {
    fn clone(&self) -> Self {
        Self::new(self.range, self.length)
    }
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        if self.length == 0 {
            return None;
        }
        // SAFETY: the range covers `length` elements of a tree borrowed
        // shared for `'a`.
        let kv = unsafe { self.range.as_mut()?.next::<K, V>()? };
        self.length -= 1;
        // SAFETY: as above; shared references to single slots.
        Some(unsafe { (kv.key::<K, V>(), kv.val::<K, V>()) })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.length, Some(self.length))
    }

    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }

    sorted_min_max!(@sorted Self::Item);
}

impl<K, V> DoubleEndedIterator for Iter<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.length == 0 {
            return None;
        }
        // SAFETY: as in `next`.
        let kv = unsafe { self.range.as_mut()?.next_back::<K, V>()? };
        self.length -= 1;
        // SAFETY: as in `next`.
        Some(unsafe { (kv.key::<K, V>(), kv.val::<K, V>()) })
    }
}

impl<K, V> ExactSizeIterator for Iter<'_, K, V> {}
impl<K, V> FusedIterator for Iter<'_, K, V> {}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for Iter<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

// SAFETY: an `Iter` hands out `&K` / `&V` only, like `&BTreeMap`.
unsafe impl<K: Sync, V: Sync> Send for Iter<'_, K, V> {}
// SAFETY: as above.
unsafe impl<K: Sync, V: Sync> Sync for Iter<'_, K, V> {}

// ---------------------------------------------------------------- IterMut

/// Iterator over `(&K, &mut V)` in key order, from
/// [`BTreeMap::iter_mut`](super::BTreeMap::iter_mut).
pub struct IterMut<'a, K, V> {
    range: Option<RawRange>,
    length: usize,
    _m: PhantomData<&'a mut (K, V)>,
}

impl<K, V> IterMut<'_, K, V> {
    pub(crate) fn new(range: Option<RawRange>, length: usize) -> Self {
        Self {
            range,
            length,
            _m: PhantomData,
        }
    }
}

impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);

    fn next(&mut self) -> Option<Self::Item> {
        if self.length == 0 {
            return None;
        }
        // SAFETY: the tree is borrowed exclusively for `'a`; navigation
        // reads headers and edges only, never a yielded value slot (I13).
        let kv = unsafe { self.range.as_mut()?.next::<K, V>()? };
        self.length -= 1;
        // SAFETY: each slot is yielded once (the two ends never cross).
        Some(unsafe { (kv.key::<K, V>(), kv.val_mut::<K, V>()) })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.length, Some(self.length))
    }

    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }

    sorted_min_max!(@sorted Self::Item);
}

impl<K, V> DoubleEndedIterator for IterMut<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.length == 0 {
            return None;
        }
        // SAFETY: as in `next`.
        let kv = unsafe { self.range.as_mut()?.next_back::<K, V>()? };
        self.length -= 1;
        // SAFETY: as in `next`.
        Some(unsafe { (kv.key::<K, V>(), kv.val_mut::<K, V>()) })
    }
}

impl<K, V> ExactSizeIterator for IterMut<'_, K, V> {}
impl<K, V> FusedIterator for IterMut<'_, K, V> {}

impl<K, V> fmt::Debug for IterMut<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IterMut")
            .field("len", &self.length)
            .finish_non_exhaustive()
    }
}

// SAFETY: as `&mut BTreeMap` (std's bounds).
unsafe impl<K: Send, V: Send> Send for IterMut<'_, K, V> {}
// SAFETY: `&IterMut` exposes nothing; as std.
unsafe impl<K: Sync, V: Sync> Sync for IterMut<'_, K, V> {}

// ------------------------------------------------------ Keys/Values/ValuesMut

macro_rules! project {
    ($(#[$doc:meta])* $name:ident, $inner:ident, $item:ty, |$k:ident, $v:ident| $proj:expr $(, $sorted:ident)?) => {
        $(#[$doc])*
        pub struct $name<'a, K, V> {
            inner: $inner<'a, K, V>,
        }

        impl<'a, K, V> $name<'a, K, V> {
            pub(crate) fn new(inner: $inner<'a, K, V>) -> Self {
                Self { inner }
            }
        }

        impl<'a, K, V> Iterator for $name<'a, K, V> {
            type Item = $item;

            fn next(&mut self) -> Option<$item> {
                self.inner.next().map(|($k, $v)| $proj)
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                self.inner.size_hint()
            }

            fn last(mut self) -> Option<$item> {
                self.next_back()
            }

            $(sorted_min_max!(@$sorted $item);)?
        }

        impl<'a, K, V> DoubleEndedIterator for $name<'a, K, V> {
            fn next_back(&mut self) -> Option<$item> {
                self.inner.next_back().map(|($k, $v)| $proj)
            }
        }

        impl<K, V> ExactSizeIterator for $name<'_, K, V> {}
        impl<K, V> FusedIterator for $name<'_, K, V> {}
    };
}

project!(
    /// Iterator over the keys in order, from [`BTreeMap::keys`](super::BTreeMap::keys).
    Keys,
    Iter,
    &'a K,
    |k, _v| k,
    sorted
);
project!(
    /// Iterator over the values in key order, from
    /// [`BTreeMap::values`](super::BTreeMap::values).
    Values,
    Iter,
    &'a V,
    |_k, v| v
);
project!(
    /// Iterator over mutable values in key order, from
    /// [`BTreeMap::values_mut`](super::BTreeMap::values_mut).
    ValuesMut,
    IterMut,
    &'a mut V,
    |_k, v| v
);

impl<K, V> Clone for Keys<'_, K, V> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<K, V> Clone for Values<'_, K, V> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<K: fmt::Debug, V> fmt::Debug for Keys<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K, V: fmt::Debug> fmt::Debug for Values<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K, V> fmt::Debug for ValuesMut<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValuesMut")
            .field("len", &self.inner.length)
            .finish_non_exhaustive()
    }
}

// ------------------------------------------------------------------ Range

/// Iterator over `(&K, &V)` for a key range, from
/// [`BTreeMap::range`](super::BTreeMap::range). Empty, never a panic, when
/// the bounds are reversed or exclude each other.
pub struct Range<'a, K, V> {
    range: Option<RawRange>,
    _m: PhantomData<&'a (K, V)>,
}

impl<K, V> Range<'_, K, V> {
    pub(crate) fn new(range: Option<RawRange>) -> Self {
        Self {
            range,
            _m: PhantomData,
        }
    }
}

impl<K, V> Clone for Range<'_, K, V> {
    fn clone(&self) -> Self {
        Self::new(self.range)
    }
}

impl<'a, K, V> Iterator for Range<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        // SAFETY: the tree is borrowed shared for `'a`; `front <= back` by
        // construction, so the walk stops at `back`.
        let kv = unsafe { self.range.as_mut()?.next::<K, V>()? };
        // SAFETY: as above.
        Some(unsafe { (kv.key::<K, V>(), kv.val::<K, V>()) })
    }

    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }

    sorted_min_max!(@sorted Self::Item);
}

impl<K, V> DoubleEndedIterator for Range<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        // SAFETY: as in `next`.
        let kv = unsafe { self.range.as_mut()?.next_back::<K, V>()? };
        // SAFETY: as in `next`.
        Some(unsafe { (kv.key::<K, V>(), kv.val::<K, V>()) })
    }
}

impl<K, V> FusedIterator for Range<'_, K, V> {}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for Range<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

// SAFETY: as `Iter`.
unsafe impl<K: Sync, V: Sync> Send for Range<'_, K, V> {}
// SAFETY: as `Iter`.
unsafe impl<K: Sync, V: Sync> Sync for Range<'_, K, V> {}

// --------------------------------------------------------------- IntoIter

/// Owning iterator over `(K, V)` in key order, from
/// `BTreeMap::into_iter`. Frees each node once both ends have moved past
/// it; dropping it drops the remaining elements and frees the rest, also
/// when an element's `Drop` panics. The allocator is dropped last.
pub struct IntoIter<K, V, A: Allocator = Global, C: Counting = Plain> {
    dying: DyingRange<K, V, C>,
    alloc: A,
}

impl<K, V, A: Allocator, C: Counting> IntoIter<K, V, A, C> {
    pub(crate) fn new(dying: DyingRange<K, V, C>, alloc: A) -> Self {
        Self { dying, alloc }
    }
}

impl<K, V, A: Allocator, C: Counting> Iterator for IntoIter<K, V, A, C> {
    type Item = (K, V);

    fn next(&mut self) -> Option<(K, V)> {
        // SAFETY: the nodes were issued by `self.alloc` (I10).
        unsafe { self.dying.next(&self.alloc) }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.dying.len(), Some(self.dying.len()))
    }
}

impl<K, V, A: Allocator, C: Counting> DoubleEndedIterator for IntoIter<K, V, A, C> {
    fn next_back(&mut self) -> Option<(K, V)> {
        // SAFETY: as in `next`.
        unsafe { self.dying.next_back(&self.alloc) }
    }
}

impl<K, V, A: Allocator, C: Counting> ExactSizeIterator for IntoIter<K, V, A, C> {}
impl<K, V, A: Allocator, C: Counting> FusedIterator for IntoIter<K, V, A, C> {}

impl<K, V, A: Allocator, C: Counting> Drop for IntoIter<K, V, A, C> {
    fn drop(&mut self) {
        // Elements and nodes go before `self.alloc` is dropped (Q14).
        // SAFETY: as in `next`.
        unsafe { self.dying.drop_all(&self.alloc) };
    }
}

impl<K, V, A: Allocator, C: Counting> fmt::Debug for IntoIter<K, V, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IntoIter")
            .field("len", &self.dying.len())
            .finish_non_exhaustive()
    }
}

// SAFETY: the iterator owns the remaining elements and the allocator.
unsafe impl<K: Send, V: Send, A: Allocator + Send, C: Counting> Send for IntoIter<K, V, A, C> {}
// SAFETY: `&IntoIter` exposes nothing but its length.
unsafe impl<K: Sync, V: Sync, A: Allocator + Sync, C: Counting> Sync for IntoIter<K, V, A, C> {}

// ------------------------------------------------------------- DrainRange

/// Removing iterator over `(K, V)` for a key range, from
/// [`BTreeMap::drain_range`](super::BTreeMap::drain_range). Each `next`
/// completes one removal, so the map is valid between calls. Dropping it
/// removes and drops the rest of the range, also when an element's `Drop`
/// panics.
pub struct DrainRange<'a, K, V, A: Allocator = Global, C: Counting = Plain> {
    map: &'a mut BTreeMap<K, V, A, C>,
    /// The leaf edge before the next element to remove.
    front: Option<Edge>,
    /// The leaf edge after the last element to remove, while still valid
    /// (until the first `next`).
    back: Option<Edge>,
    remaining: usize,
    /// `true` once `next` has removed an element (its removals skip the
    /// shrink, so the drop runs it).
    removed: bool,
}

impl<'a, K, V, A: Allocator, C: Counting> DrainRange<'a, K, V, A, C> {
    pub(crate) fn new(
        map: &'a mut BTreeMap<K, V, A, C>,
        range: Option<RawRange>,
        remaining: usize,
    ) -> Self {
        Self {
            map,
            front: range.map(|r| r.front),
            back: range.map(|r| r.back),
            remaining,
            removed: false,
        }
    }

    /// The edge `remaining` elements after `front`.
    ///
    /// # Safety
    /// `front` is a leaf edge of the current tree followed by at least
    /// `remaining` elements.
    unsafe fn locate_back(&self, front: Edge) -> Edge {
        // SAFETY: caller.
        unsafe {
            if C::COUNTED {
                let (root, h) = self.map.raw_parts();
                return edge_at::<K, V>(
                    root.unwrap(),
                    h,
                    edge_rank::<K, V>(front) + self.remaining,
                );
            }
            let mut e = front;
            for _ in 0..self.remaining {
                e = next_edge::<K, V>(next_kv::<K, V>(e).unwrap());
            }
            e
        }
    }
}

/// Drops the dead range's elements in order, then cuts the range out of the
/// tree; also when unwinding from a panicking element `Drop` (a second
/// panic aborts, as in `std`).
struct BulkDrop<'r, K, V, A: Allocator, C: Counting> {
    map: &'r mut BTreeMap<K, V, A, C>,
    /// Elements not dropped yet.
    rest: RawRange,
    front: Edge,
    back: Edge,
    n: usize,
}

impl<K, V, A: Allocator, C: Counting> BulkDrop<'_, K, V, A, C> {
    /// Drop the remaining elements in place.
    fn drop_rest(&mut self) {
        if !(mem::needs_drop::<K>() || mem::needs_drop::<V>()) {
            return;
        }
        // SAFETY: `rest` walks the unchanged tree; each slot is dropped once
        // (the range advances before the drop runs).
        while let Some(kv) = unsafe { self.rest.next::<K, V>() } {
            unsafe { drop_kv_in_place::<K, V>(kv) };
        }
    }
}

impl<K, V, A: Allocator, C: Counting> Drop for BulkDrop<'_, K, V, A, C> {
    fn drop(&mut self) {
        self.drop_rest();
        // SAFETY: every slot of the range is dead now.
        unsafe { self.map.remove_dead_range(self.front, self.back, self.n) };
        self.map.maybe_shrink();
    }
}

/// Drop the key and value of `kv` in place; the value is dropped even if the
/// key's `Drop` panics.
///
/// # Safety
/// The slot is initialized and never used again.
unsafe fn drop_kv_in_place<K, V>(kv: Kv) {
    struct Val<V>(*mut V);
    impl<V> Drop for Val<V> {
        fn drop(&mut self) {
            // SAFETY: the value slot is initialized (caller).
            unsafe { ptr::drop_in_place(self.0) };
        }
    }
    // SAFETY: caller.
    unsafe {
        let _v = Val(S::<K, V>::val(kv.node, kv.idx));
        ptr::drop_in_place(S::<K, V>::key(kv.node, kv.idx));
    }
}

impl<K, V, A: Allocator, C: Counting> Iterator for DrainRange<'_, K, V, A, C> {
    type Item = (K, V);

    fn next(&mut self) -> Option<(K, V)> {
        if self.remaining == 0 {
            return None;
        }
        let front = self.front?;
        // SAFETY: `front` is a leaf edge of the current tree (located, or
        // returned by the previous tracked removal) followed by at least
        // `remaining` elements of the range.
        unsafe {
            let kv = next_kv::<K, V>(front)?;
            let (pair, next) = self.map.remove_kv_tracking(kv);
            self.front = next;
            self.back = None;
            self.remaining -= 1;
            self.removed = true;
            Some(pair)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }

    /// The number of elements left; they are removed in bulk on drop.
    fn count(self) -> usize {
        self.remaining
    }
}

impl<K, V, A: Allocator, C: Counting> ExactSizeIterator for DrainRange<'_, K, V, A, C> {}
impl<K, V, A: Allocator, C: Counting> FusedIterator for DrainRange<'_, K, V, A, C> {}

impl<K, V, A: Allocator, C: Counting> Drop for DrainRange<'_, K, V, A, C> {
    fn drop(&mut self) {
        let Some(front) = self.front.filter(|_| self.remaining > 0) else {
            // Everything was yielded (by tracked removals), or the range was
            // empty: shrink only if something was removed.
            if self.removed {
                self.map.maybe_shrink();
            }
            return;
        };
        // SAFETY: `front` is followed by the `remaining` elements of the
        // range; `back` (if still set) ends them.
        let back = self
            .back
            .unwrap_or_else(|| unsafe { self.locate_back(front) });
        let n = mem::replace(&mut self.remaining, 0);
        let mut bulk = BulkDrop {
            map: &mut *self.map,
            rest: RawRange { front, back },
            front,
            back,
            n,
        };
        // A panicking element `Drop` unwinds through `bulk`, whose own drop
        // finishes the job.
        bulk.drop_rest();
    }
}

impl<K, V, A: Allocator, C: Counting> fmt::Debug for DrainRange<'_, K, V, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DrainRange")
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

// SAFETY: like `&mut BTreeMap`.
unsafe impl<K: Send, V: Send, A: Allocator + Send, C: Counting> Send
    for DrainRange<'_, K, V, A, C>
{
}
// SAFETY: `&DrainRange` exposes only its length.
unsafe impl<K: Sync, V: Sync, A: Allocator + Sync, C: Counting> Sync
    for DrainRange<'_, K, V, A, C>
{
}
