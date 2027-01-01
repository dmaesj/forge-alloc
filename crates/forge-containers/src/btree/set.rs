//! [`BTreeSet`] (a thin wrapper over `BTreeMap<K, (), A, C>`) and its
//! iterator and guard types.

use core::borrow::Borrow;
use core::fmt;
use core::iter::FusedIterator;
use core::ops::RangeBounds;

use forge_alloc_core::{AllocError, Allocator, MoveStable, NonZeroLayout};

use super::map::{self, BTreeMap, NodeUsage};
use super::{Counting, Global, InsertError, Plain};

/// An ordered set whose nodes come from the allocator `A`.
///
/// Fallible where it can allocate, infallible where it removes; see the
/// [module docs](super). Values are stored once; the set keeps no value
/// array (`()` is zero-sized).
// `repr(transparent)`: a `&BTreeMap<K, (), A, C>` is reinterpreted as a
// `&BTreeSet` by `ReservedInsert::set`.
#[repr(transparent)]
pub struct BTreeSet<K, A: Allocator = Global, C: Counting = Plain> {
    map: BTreeMap<K, (), A, C>,
}

impl<K> BTreeSet<K, Global, Plain> {
    /// An empty set on the global heap. Allocates nothing.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
        }
    }
}

impl<K, A: Allocator + MoveStable, C: Counting> BTreeSet<K, A, C> {
    /// An empty set whose nodes will come from `alloc`. Allocates nothing.
    /// See [`BTreeMap::new_in`] for the `MoveStable` bound.
    #[must_use]
    pub const fn new_in(alloc: A) -> Self {
        Self {
            map: BTreeMap::new_in(alloc),
        }
    }
}

impl<K, A: Allocator + MoveStable + Default, C: Counting> Default for BTreeSet<K, A, C> {
    fn default() -> Self {
        Self::new_in(A::default())
    }
}

impl<K, A: Allocator, C: Counting> BTreeSet<K, A, C> {
    /// The allocator the set's nodes come from.
    pub fn allocator(&self) -> &A {
        self.map.allocator()
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// `true` if the set holds no element (it then owns no node, apart
    /// from the spares of a [`Self::try_reserve`] in force).
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Remove every element and free every node.
    pub fn clear(&mut self) {
        self.map.clear();
    }

    /// Add `value`. Returns `true` if it was not present (a present equal
    /// element is kept, as in `std`).
    ///
    /// # Errors
    ///
    /// If a node allocation fails the set is unchanged and `value` comes
    /// back in the error.
    pub fn insert(&mut self, value: K) -> Result<bool, InsertError<K>>
    where
        K: Ord,
    {
        match self.map.insert(value, ()) {
            Ok(old) => Ok(old.is_none()),
            Err(e) => Err(InsertError::new(e.into_inner().0)),
        }
    }

    /// Add `value`, replacing and returning an equal element if present.
    ///
    /// # Errors
    ///
    /// As [`Self::insert`].
    pub fn replace(&mut self, value: K) -> Result<Option<K>, InsertError<K>>
    where
        K: Ord,
    {
        match self.map.replace_entry(value, ()) {
            Ok(old) => Ok(old.map(|(k, ())| k)),
            Err(e) => Err(InsertError::new(e.into_inner().0)),
        }
    }

    /// `true` if an element equal to `value` is present.
    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.map.contains_key(value)
    }

    /// The stored element equal to `value`.
    pub fn get<Q>(&self, value: &Q) -> Option<&K>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.map.get_key_value(value).map(|(k, ())| k)
    }

    /// Remove the element equal to `value`; `true` if it was present.
    pub fn remove<Q>(&mut self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.map.remove_entry(value).is_some()
    }

    /// Remove and return the stored element equal to `value`.
    pub fn take<Q>(&mut self, value: &Q) -> Option<K>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.map.remove_entry(value).map(|(k, ())| k)
    }

    /// The smallest element.
    pub fn first(&self) -> Option<&K> {
        self.map.first_key_value().map(|(k, ())| k)
    }

    /// The largest element.
    pub fn last(&self) -> Option<&K> {
        self.map.last_key_value().map(|(k, ())| k)
    }

    /// Remove and return the smallest element.
    pub fn pop_first(&mut self) -> Option<K> {
        self.map.pop_first().map(|(k, ())| k)
    }

    /// Remove and return the largest element.
    pub fn pop_last(&mut self) -> Option<K> {
        self.map.pop_last().map(|(k, ())| k)
    }

    /// Iterator over the elements in order. Double-ended, exact-size.
    pub fn iter(&self) -> Iter<'_, K> {
        Iter {
            inner: self.map.keys(),
        }
    }

    /// Iterator over the elements in `range`, in order. Never panics:
    /// reversed bounds give an empty iterator. See [`BTreeMap::range`].
    pub fn range<T, R>(&self, range: R) -> Range<'_, K>
    where
        T: ?Sized + Ord,
        K: Borrow<T>,
        R: RangeBounds<T>,
    {
        Range {
            inner: self.map.range(range),
        }
    }

    /// Keep only the elements for which `f` returns `true`. Never allocates.
    pub fn retain<F: FnMut(&K) -> bool>(&mut self, mut f: F) {
        self.map.retain(|k, ()| f(k));
    }

    /// Remove the elements in `range`, yielding them in order; dropping the
    /// iterator early removes the rest. See [`BTreeMap::drain_range`].
    pub fn drain_range<T, R>(&mut self, range: R) -> DrainRange<'_, K, A, C>
    where
        T: ?Sized + Ord,
        K: Borrow<T>,
        R: RangeBounds<T>,
    {
        DrainRange {
            inner: self.map.drain_range(range),
        }
    }

    /// A copy of the set, same shape, on a clone of the allocator.
    ///
    /// # Errors
    ///
    /// As [`BTreeMap::try_clone`].
    pub fn try_clone(&self) -> Result<Self, AllocError>
    where
        K: Clone,
        A: Clone + MoveStable,
    {
        Ok(Self {
            map: self.map.try_clone()?,
        })
    }

    /// Replace the element equal to `old` with `f(old)` without cloning it,
    /// allocating only what the new position needs (usually nothing). See
    /// [`BTreeMap::try_replace_key`]: `new_cmp(stored)` says how the **new**
    /// element compares to `stored`.
    ///
    /// Returns `Ok(None)` if `old` is absent (`f` did not run). Returns
    /// `Ok(Some(true))` once moved. Returns `Ok(Some(false))` if an equal
    /// element was already present; it is kept and the new one dropped.
    ///
    /// # Errors
    ///
    /// `InsertError` holding `None`: allocation refused, set **unchanged**,
    /// `f` did not run. `Some(k)` happens only if `f`'s result disagrees with
    /// `new_cmp` and its real position could not be allocated; `old` is gone.
    ///
    /// # Panics
    ///
    /// With debug assertions on, panics (set valid, `old` gone) if `new_cmp`
    /// does not return `Equal` for the element `f` returned. Panics in
    /// `new_cmp`, `Ord` or `f` are handled as in
    /// [`BTreeMap::try_replace_key`].
    pub fn try_replace<Q, F>(
        &mut self,
        old: &Q,
        new_cmp: impl FnMut(&K) -> core::cmp::Ordering,
        f: F,
    ) -> Result<Option<bool>, InsertError<Option<K>>>
    where
        K: Borrow<Q> + Ord,
        Q: ?Sized + Ord,
        F: FnOnce(K) -> K,
    {
        match self.map.try_replace_key(old, new_cmp, |k, ()| (f(k), ())) {
            Ok(r) => Ok(r.map(|displaced| displaced.is_none())),
            Err(e) => Err(InsertError::new(e.into_inner().map(|(k, ())| k))),
        }
    }

    /// Insert every element of `iter`; present elements are kept.
    /// (Unlike [`Self::try_from_iter_in`], where the last equal element
    /// wins.)
    ///
    /// # Errors
    ///
    /// Prefix semantics, as [`BTreeMap::try_extend`]: the failing element
    /// comes back, those before it stay inserted.
    pub fn try_extend<I: IntoIterator<Item = K>>(&mut self, iter: I) -> Result<(), InsertError<K>>
    where
        K: Ord,
    {
        let mut iter = iter.into_iter();
        while let Some(k) = iter.next() {
            if let Err(e) = self.insert(k) {
                // As in `BTreeMap::try_extend`: the rest is dropped while
                // the error is a local, so an unwinding `Drop` leaks
                // nothing.
                drop(iter);
                return Err(e);
            }
        }
        Ok(())
    }

    /// Reserve the nodes of one insertion so a later
    /// [`ReservedInsert::insert`] cannot fail. See
    /// [`BTreeMap::try_reserve_insert`].
    ///
    /// # Errors
    ///
    /// `AllocError` if the reservation fails; the set is unchanged.
    pub fn try_reserve_insert(&mut self) -> Result<ReservedInsert<'_, K, A, C>, AllocError> {
        Ok(ReservedInsert {
            inner: self.map.try_reserve_insert()?,
        })
    }

    /// Reserve spare nodes so that the next `additional` insertions
    /// (`insert`, `replace`, [`Self::try_replace`], `try_extend` items, a
    /// reserved-insert guard's insertion) cannot fail for lack of memory;
    /// [`Self::clear`] ends the reservation. "Ensure at least", idempotent;
    /// on `Err` the spares held before the call are kept unchanged. See
    /// [`BTreeMap::try_reserve`].
    ///
    /// ```
    /// use forge_containers::btree::{BTreeSet, Counted, Global};
    ///
    /// let mut zset: BTreeSet<(u64, u64), Global, Counted> = BTreeSet::default();
    /// let members = [(5, 1), (3, 2), (9, 3)];
    /// zset.try_reserve(members.len())?; // the only step that can fail
    /// for m in members {
    ///     zset.insert(m).expect("reserved");
    /// }
    /// zset.release_reserve();
    /// assert_eq!(zset.rank(&(5, 1)), 1);
    /// # Ok::<(), forge_containers::btree::AllocError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `AllocError` if a spare cannot be allocated; see
    /// [`BTreeMap::try_reserve`].
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AllocError> {
        self.map.try_reserve(additional)
    }

    /// Free every spare node; see [`BTreeMap::release_reserve`].
    pub fn release_reserve(&mut self) {
        self.map.release_reserve();
    }

    /// Exact heap footprint; see [`BTreeMap::heap_bytes`].
    pub fn heap_bytes(&self, class: impl Fn(NonZeroLayout) -> usize) -> usize {
        self.map.heap_bytes(class)
    }

    /// Node counts and layouts; see [`BTreeMap::node_usage`].
    pub fn node_usage(&self) -> NodeUsage {
        self.map.node_usage()
    }

    pub(crate) fn as_map(&self) -> &BTreeMap<K, (), A, C> {
        &self.map
    }

    pub(crate) fn as_map_mut(&mut self) -> &mut BTreeMap<K, (), A, C> {
        &mut self.map
    }
}

impl<K: fmt::Debug, A: Allocator, C: Counting> fmt::Debug for BTreeSet<K, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set()
            .entries(self.map.iter().map(|(k, ())| k))
            .finish()
    }
}

impl<K: PartialEq, A: Allocator, C: Counting> PartialEq for BTreeSet<K, A, C> {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
    }
}

impl<K: Eq, A: Allocator, C: Counting> Eq for BTreeSet<K, A, C> {}

impl<K, A: Allocator + MoveStable, C: Counting> BTreeSet<K, A, C> {
    /// Build a set from `iter` on `alloc`; of equal elements the last one is
    /// kept.
    ///
    /// # Errors
    ///
    /// All-or-nothing, as [`BTreeMap::try_from_iter_in`].
    pub fn try_from_iter_in<I: IntoIterator<Item = K>>(
        iter: I,
        alloc: A,
    ) -> Result<Self, AllocError>
    where
        K: Ord,
    {
        Ok(Self {
            map: BTreeMap::try_from_iter_in(iter.into_iter().map(|k| (k, ())), alloc)?,
        })
    }
}

impl<K, A: Allocator, C: Counting> IntoIterator for BTreeSet<K, A, C> {
    type Item = K;
    type IntoIter = IntoIter<K, A, C>;

    /// Consume the set, yielding its elements in order.
    fn into_iter(self) -> IntoIter<K, A, C> {
        IntoIter {
            inner: self.map.into_iter(),
        }
    }
}

impl<'a, K, A: Allocator, C: Counting> IntoIterator for &'a BTreeSet<K, A, C> {
    type Item = &'a K;
    type IntoIter = Iter<'a, K>;

    fn into_iter(self) -> Iter<'a, K> {
        self.iter()
    }
}

/// Iterator over a set's elements in order, from [`BTreeSet::iter`].
pub struct Iter<'a, K> {
    inner: map::Keys<'a, K, ()>,
}

impl<'a, K> Iter<'a, K> {
    pub(crate) fn from_keys(it: map::Iter<'a, K, ()>) -> Self {
        Self {
            inner: map::Keys::new(it),
        }
    }
}

/// Iterator over a set's elements in a range, from [`BTreeSet::range`].
pub struct Range<'a, K> {
    inner: map::Range<'a, K, ()>,
}

/// Owning iterator over a set's elements, from `BTreeSet::into_iter`.
pub struct IntoIter<K, A: Allocator = Global, C: Counting = Plain> {
    inner: map::IntoIter<K, (), A, C>,
}

/// Removing iterator from [`BTreeSet::drain_range`]; dropping it removes the
/// rest of the range.
pub struct DrainRange<'a, K, A: Allocator = Global, C: Counting = Plain> {
    inner: map::DrainRange<'a, K, (), A, C>,
}

impl<'a, K, A: Allocator, C: Counting> DrainRange<'a, K, A, C> {
    pub(crate) fn from_map(inner: map::DrainRange<'a, K, (), A, C>) -> Self {
        Self { inner }
    }
}

macro_rules! set_iter {
    ($name:ident<$($p:tt),*> where [$($b:tt)*], $item:ty, |$x:ident| $proj:expr $(, $sorted:ident)?) => {
        impl<$($b)*> Iterator for $name<$($p),*> {
            type Item = $item;

            fn next(&mut self) -> Option<$item> {
                self.inner.next().map(|$x| $proj)
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                self.inner.size_hint()
            }

            $(set_iter!(@$sorted $item);)?
        }

        impl<$($b)*> FusedIterator for $name<$($p),*> {}
    };
    // Removing iterators: `count` lets the drop remove the rest in bulk
    // (instead of one tracked removal per element).
    (@drain $item:ty) => {
        fn count(self) -> usize {
            self.inner.count()
        }
    };
    // Sorted, double-ended borrowing iterators: `last`/`min`/`max` take one
    // step from an end (O(height)) instead of walking everything (as std).
    (@sorted $item:ty) => {
        fn last(mut self) -> Option<$item> {
            self.next_back()
        }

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

set_iter!(Iter<'a, K> where ['a, K], &'a K, |k| k, sorted);
set_iter!(Range<'a, K> where ['a, K], &'a K, |kv| kv.0, sorted);
set_iter!(IntoIter<K, A, C> where [K, A: Allocator, C: Counting], K, |kv| kv.0);
set_iter!(DrainRange<'a, K, A, C> where ['a, K, A: Allocator, C: Counting], K, |kv| kv.0, drain);

impl<K> DoubleEndedIterator for Iter<'_, K> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back()
    }
}

impl<K> DoubleEndedIterator for Range<'_, K> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|kv| kv.0)
    }
}

impl<K, A: Allocator, C: Counting> DoubleEndedIterator for IntoIter<K, A, C> {
    fn next_back(&mut self) -> Option<K> {
        self.inner.next_back().map(|kv| kv.0)
    }
}

impl<K> ExactSizeIterator for Iter<'_, K> {}
impl<K, A: Allocator, C: Counting> ExactSizeIterator for IntoIter<K, A, C> {}
impl<K, A: Allocator, C: Counting> ExactSizeIterator for DrainRange<'_, K, A, C> {}

impl<K> Clone for Iter<'_, K> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<K> Clone for Range<'_, K> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<K: fmt::Debug> fmt::Debug for Iter<'_, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K: fmt::Debug> fmt::Debug for Range<'_, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K, A: Allocator, C: Counting> fmt::Debug for IntoIter<K, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

impl<K, A: Allocator, C: Counting> fmt::Debug for DrainRange<'_, K, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

/// A set borrowed together with the nodes of one insertion, from
/// [`BTreeSet::try_reserve_insert`]; [`Self::insert`] cannot fail.
///
/// Same cost and caveats as the map's [`map::ReservedInsert`]. To move one
/// element, [`BTreeSet::try_replace`] usually allocates nothing.
pub struct ReservedInsert<'a, K, A: Allocator = Global, C: Counting = Plain> {
    inner: map::ReservedInsert<'a, K, (), A, C>,
}

impl<K, A: Allocator, C: Counting> ReservedInsert<'_, K, A, C> {
    /// The set, for reading.
    pub fn set(&self) -> &BTreeSet<K, A, C> {
        let m: *const BTreeMap<K, (), A, C> = self.inner.map();
        // SAFETY: `BTreeSet` is a `repr(transparent)` wrapper of exactly
        // this map type; the shared borrow keeps `self` borrowed.
        unsafe { &*m.cast::<BTreeSet<K, A, C>>() }
    }

    /// Bytes held by the reservation; see
    /// [`map::ReservedInsert::reserved_bytes`].
    pub fn reserved_bytes(&self, class: impl Fn(NonZeroLayout) -> usize) -> usize {
        self.inner.reserved_bytes(class)
    }

    /// `true` if an element equal to `value` is present.
    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.inner.contains_key(value)
    }

    /// The stored element equal to `value`.
    pub fn get<Q>(&self, value: &Q) -> Option<&K>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.inner.map().get_key_value(value).map(|(k, ())| k)
    }

    /// Remove the element equal to `value`; `true` if it was present.
    pub fn remove<Q>(&mut self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.inner.remove_entry(value).is_some()
    }

    /// Remove and return the stored element equal to `value`.
    pub fn take<Q>(&mut self, value: &Q) -> Option<K>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.inner.remove_entry(value).map(|(k, ())| k)
    }

    /// Remove and return the smallest element.
    pub fn pop_first(&mut self) -> Option<K> {
        self.inner.pop_first().map(|(k, ())| k)
    }

    /// Remove and return the largest element.
    pub fn pop_last(&mut self) -> Option<K> {
        self.inner.pop_last().map(|(k, ())| k)
    }

    /// Add `value` using the reserved nodes; **cannot fail**. Returns `true`
    /// if it was not present (a present equal element is kept).
    pub fn insert(self, value: K) -> bool
    where
        K: Ord,
    {
        self.inner.insert(value, ()).is_none()
    }
}

impl<K: fmt::Debug, A: Allocator, C: Counting> fmt::Debug for ReservedInsert<'_, K, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReservedInsert")
            .field("set", self.set())
            .finish_non_exhaustive()
    }
}
