//! `BTreeSet`: a thin wrapper over `BTreeMap<K, (), A, C>`.

use core::borrow::Borrow;
use core::fmt;

use forge_alloc_core::{Allocator, MoveStable};

use super::map::BTreeMap;
use super::{Counting, Global, InsertError, Plain};

/// An ordered set whose nodes come from the allocator `A`.
///
/// Fallible where it can allocate, infallible where it removes; see the
/// [module docs](super). Values are stored once; the set keeps no value
/// array (`()` is zero-sized).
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

    /// `true` if the set holds no element (it then owns no node).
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

    #[cfg(test)]
    pub(crate) fn as_map(&self) -> &BTreeMap<K, (), A, C> {
        &self.map
    }
}

impl<K: fmt::Debug, A: Allocator, C: Counting> fmt::Debug for BTreeSet<K, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set()
            .entries(self.map.walk().map(|(k, ())| k))
            .finish()
    }
}

impl<K: PartialEq, A: Allocator, C: Counting> PartialEq for BTreeSet<K, A, C> {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
    }
}

impl<K: Eq, A: Allocator, C: Counting> Eq for BTreeSet<K, A, C> {}
