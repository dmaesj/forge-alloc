//! The entry API (design §2.2). `BTreeMap::entry` only searches; allocation
//! happens in the inserting calls, which reserve every node they need
//! before touching the tree (and before running a value-making closure).

use core::fmt;

use forge_alloc_core::Allocator;

use super::map::{BTreeMap, ReserveGuard};
use super::node::{NodePtr, Slots};
use super::{Counting, InsertError};

/// A view into one key's place in a [`BTreeMap`], from
/// [`BTreeMap::entry`].
pub enum Entry<'a, K, V, A: Allocator, C: Counting> {
    /// The key is absent.
    Vacant(VacantEntry<'a, K, V, A, C>),
    /// The key is present.
    Occupied(OccupiedEntry<'a, K, V, A, C>),
}

/// An absent key's place in a [`BTreeMap`].
pub struct VacantEntry<'a, K, V, A: Allocator, C: Counting> {
    map: &'a mut BTreeMap<K, V, A, C>,
    key: K,
    /// Leaf edge where the key belongs; `None` for an empty map.
    at: Option<(NodePtr, usize)>,
}

/// A present key's place in a [`BTreeMap`].
pub struct OccupiedEntry<'a, K, V, A: Allocator, C: Counting> {
    map: &'a mut BTreeMap<K, V, A, C>,
    node: NodePtr,
    height: usize,
    idx: usize,
}

// SAFETY (review R-1): an entry is a `&mut BTreeMap` plus a position inside
// that same tree (and, if vacant, an owned key), so it is `Send`/`Sync`
// exactly when `&mut BTreeMap` is. `Entry` follows from its variants.
unsafe impl<K: Send, V: Send, A: Allocator + Send, C: Counting> Send
    for VacantEntry<'_, K, V, A, C>
{
}
// SAFETY: as above.
unsafe impl<K: Sync, V: Sync, A: Allocator + Sync, C: Counting> Sync
    for VacantEntry<'_, K, V, A, C>
{
}
// SAFETY: as above.
unsafe impl<K: Send, V: Send, A: Allocator + Send, C: Counting> Send
    for OccupiedEntry<'_, K, V, A, C>
{
}
// SAFETY: as above.
unsafe impl<K: Sync, V: Sync, A: Allocator + Sync, C: Counting> Sync
    for OccupiedEntry<'_, K, V, A, C>
{
}

impl<'a, K: Ord, V, A: Allocator, C: Counting> Entry<'a, K, V, A, C> {
    /// The entry's key.
    pub fn key(&self) -> &K {
        match self {
            Entry::Vacant(e) => e.key(),
            Entry::Occupied(e) => e.key(),
        }
    }

    /// Run `f` on the value if the key is present.
    #[must_use]
    pub fn and_modify<F: FnOnce(&mut V)>(mut self, f: F) -> Self {
        if let Entry::Occupied(e) = &mut self {
            f(e.get_mut());
        }
        self
    }

    /// The value, inserting `value` if the key is absent.
    ///
    /// # Errors
    ///
    /// If the insertion cannot allocate, the map is unchanged and the key
    /// and `value` come back in the error.
    pub fn or_insert(self, value: V) -> Result<&'a mut V, InsertError<(K, V)>> {
        match self {
            Entry::Occupied(e) => Ok(e.into_mut()),
            Entry::Vacant(e) => e.insert(value),
        }
    }

    /// The value, inserting `f()` if the key is absent. `f` runs only after
    /// the needed nodes are reserved.
    ///
    /// # Errors
    ///
    /// If the reservation fails, `f` is not called, the map is unchanged and
    /// the key comes back in the error.
    pub fn or_insert_with<F: FnOnce() -> V>(self, f: F) -> Result<&'a mut V, InsertError<K>> {
        self.or_insert_with_key(|_| f())
    }

    /// Like [`Self::or_insert_with`], with the key passed to `f`.
    ///
    /// # Errors
    ///
    /// As [`Self::or_insert_with`].
    pub fn or_insert_with_key<F: FnOnce(&K) -> V>(self, f: F) -> Result<&'a mut V, InsertError<K>> {
        match self {
            Entry::Occupied(e) => Ok(e.into_mut()),
            Entry::Vacant(e) => e.insert_with(f),
        }
    }

    /// The value, inserting `V::default()` if the key is absent.
    ///
    /// # Errors
    ///
    /// As [`Self::or_insert_with`].
    pub fn or_default(self) -> Result<&'a mut V, InsertError<K>>
    where
        V: Default,
    {
        self.or_insert_with(V::default)
    }
}

impl<'a, K: Ord, V, A: Allocator, C: Counting> VacantEntry<'a, K, V, A, C> {
    pub(crate) fn new(
        map: &'a mut BTreeMap<K, V, A, C>,
        key: K,
        at: Option<(NodePtr, usize)>,
    ) -> Self {
        Self { map, key, at }
    }

    /// The key that would be inserted.
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Give the key back without inserting.
    pub fn into_key(self) -> K {
        self.key
    }

    /// Insert `value` under the key.
    ///
    /// # Errors
    ///
    /// If a node allocation fails, the map is unchanged and the key and
    /// `value` come back in the error.
    pub fn insert(self, value: V) -> Result<&'a mut V, InsertError<(K, V)>> {
        // SAFETY: `at` came from the search in `entry` and the map has not
        // been mutated since (it is borrowed by this entry).
        let (n, i) = unsafe { self.map.insert_vacant(self.at, self.key, value)? };
        // SAFETY: the slot was just initialized; the `&'a mut` borrow of the
        // map is consumed, so the reference is unique for `'a`.
        Ok(unsafe { &mut *Slots::<K, V>::val(n, i) })
    }

    fn insert_with<F: FnOnce(&K) -> V>(self, f: F) -> Result<&'a mut V, InsertError<K>> {
        let res = match self.map.reserve_for(self.at) {
            Ok(r) => r,
            Err(_) => return Err(InsertError::new(self.key)),
        };
        // The guard frees the reservation if `f` panics.
        let guard = ReserveGuard::<K, V, A, C>::wrap(self.map.allocator(), res);
        let value = f(&self.key);
        let mut res = guard.into_inner();
        let map = self.map;
        // SAFETY: as in `insert`; `f` could not touch the map (it is
        // exclusively borrowed by this entry).
        let (n, i) = unsafe { map.insert_reserved(self.at, self.key, value, &mut res) };
        res.release::<K, V, C, A>(map.allocator());
        // SAFETY: as in `insert`.
        Ok(unsafe { &mut *Slots::<K, V>::val(n, i) })
    }
}

impl<'a, K, V, A: Allocator, C: Counting> OccupiedEntry<'a, K, V, A, C> {
    pub(crate) fn new(
        map: &'a mut BTreeMap<K, V, A, C>,
        node: NodePtr,
        height: usize,
        idx: usize,
    ) -> Self {
        Self {
            map,
            node,
            height,
            idx,
        }
    }

    /// The stored key.
    pub fn key(&self) -> &K {
        // SAFETY: the slot is initialized and stays put while the entry
        // borrows the map.
        unsafe { &*Slots::<K, V>::key(self.node, self.idx) }
    }

    /// The stored value.
    pub fn get(&self) -> &V {
        // SAFETY: as in `key`.
        unsafe { &*Slots::<K, V>::val(self.node, self.idx) }
    }

    /// The stored value, mutably.
    pub fn get_mut(&mut self) -> &mut V {
        // SAFETY: as in `key`; `&mut self` is exclusive.
        unsafe { &mut *Slots::<K, V>::val(self.node, self.idx) }
    }

    /// The stored value, for the whole borrow of the map.
    pub fn into_mut(self) -> &'a mut V {
        // SAFETY: as in `key`; the map borrow is consumed.
        unsafe { &mut *Slots::<K, V>::val(self.node, self.idx) }
    }

    /// Replace the value, returning the old one. Never allocates.
    pub fn insert(&mut self, value: V) -> V {
        core::mem::replace(self.get_mut(), value)
    }

    /// Remove the entry, returning the value.
    pub fn remove(self) -> V {
        self.remove_entry().1
    }

    /// Remove the entry, returning the stored key and the value.
    pub fn remove_entry(self) -> (K, V) {
        // SAFETY: the position came from a search on the current tree.
        let out = unsafe { self.map.remove_at(self.node, self.height, self.idx) };
        self.map.maybe_shrink();
        out
    }
}

impl<K: fmt::Debug + Ord, V: fmt::Debug, A: Allocator, C: Counting> fmt::Debug
    for Entry<'_, K, V, A, C>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Entry::Vacant(e) => f.debug_tuple("Vacant").field(e.key()).finish(),
            Entry::Occupied(e) => f
                .debug_tuple("Occupied")
                .field(e.key())
                .field(e.get())
                .finish(),
        }
    }
}

impl<K: fmt::Debug + Ord, V, A: Allocator, C: Counting> fmt::Debug for VacantEntry<'_, K, V, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("VacantEntry").field(self.key()).finish()
    }
}

impl<K: fmt::Debug, V: fmt::Debug, A: Allocator, C: Counting> fmt::Debug
    for OccupiedEntry<'_, K, V, A, C>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OccupiedEntry")
            .field("key", self.key())
            .field("value", self.get())
            .finish()
    }
}
