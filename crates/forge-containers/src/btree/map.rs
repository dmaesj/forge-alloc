//! [`BTreeMap`] and its iterator, entry and guard types.

use core::borrow::Borrow;
use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
use core::mem;
use core::ops::{Bound, RangeBounds};
use core::ptr;

use forge_alloc_core::{AllocError, Allocator, MoveStable, NonZeroLayout};

pub use super::entry::{Entry, OccupiedEntry, VacantEntry};
pub use super::iter::{DrainRange, IntoIter, Iter, IterMut, Keys, Range, Values, ValuesMut};

use super::node::{NodePtr, Plan, Slots};
use super::raw::{next_edge, next_kv, prev_edge, prev_kv, DyingRange, Edge, Kv, RawRange};
use super::{Counting, Global, InsertError, Plain};

#[path = "bulk.rs"]
mod bulk;
#[path = "rekey.rs"]
pub(crate) mod rekey;
#[path = "spares.rs"]
pub(crate) mod spares;

use spares::Spares;

/// An ordered map whose nodes come from the allocator `A`.
///
/// Fallible where it can allocate, infallible where it removes; see the
/// [module docs](super) for how it differs from `std`.
///
/// `C` selects the counting mode: [`Plain`] (the default) or
/// [`Counted`](super::Counted), which adds O(log n) order statistics.
pub struct BTreeMap<K, V, A: Allocator = Global, C: Counting = Plain> {
    /// `None` iff `len == 0` (I1).
    root: Option<NodePtr>,
    len: usize,
    /// Internal levels above the leaves (0 when the root is a leaf).
    height: usize,
    /// Spare nodes from [`Self::try_reserve`] (design §14).
    spares: Spares,
    alloc: A,
    _m: PhantomData<(K, V, C)>,
}

// SAFETY: the tree owns its keys, values and allocator; sending it sends
// them. No node is shared with another tree.
unsafe impl<K: Send, V: Send, A: Allocator + Send, C: Counting> Send for BTreeMap<K, V, A, C> {}
// SAFETY: `&BTreeMap` only hands out `&K`, `&V` and `&A`.
unsafe impl<K: Sync, V: Sync, A: Allocator + Sync, C: Counting> Sync for BTreeMap<K, V, A, C> {}

/// Result of a key search.
pub(crate) enum Search {
    /// The key is at `(node, height, idx)`.
    Found(NodePtr, usize, usize),
    /// The key is absent; it belongs at leaf edge `(leaf, idx)`.
    GoDown(NodePtr, usize),
}

/// Where a split put the element being inserted.
enum Side {
    Left(usize),
    Median,
    Right(usize),
}

/// Nodes allocated in advance for one insertion (design §6.2), kept as two
/// chains linked through the unused nodes' `parent` field. Freed with
/// [`Reserve::release`] or by a [`ReserveGuard`].
pub(crate) struct Reserve {
    leaves: Option<NodePtr>,
    internals: Option<NodePtr>,
    /// A root-leaf block of the given tier capacity: the first root of an
    /// empty tree, or the next tier of a full small root (design §4.3).
    root: Option<(NodePtr, usize)>,
}

impl Reserve {
    const fn new() -> Self {
        Self {
            leaves: None,
            internals: None,
            root: None,
        }
    }

    /// Take the reserved root-leaf block, initialized empty, with its
    /// capacity; `None` if none is reserved.
    fn take_root<K, V>(&mut self) -> Option<NodePtr> {
        let (n, cap) = self.root.take()?;
        // SAFETY: `n` is a reserved block of `leaf_layout(cap)`.
        unsafe { Slots::<K, V>::init(n, cap) };
        Some(n)
    }

    fn pop(chain: &mut Option<NodePtr>) -> NodePtr {
        let n = chain.expect("forge-containers BTree: reservation exhausted (bug)");
        // SAFETY: chain nodes are live blocks whose header was written by
        // `push`.
        *chain = unsafe { (*n.as_ptr().cast::<Option<NodePtr>>()).take() };
        n
    }

    fn push(chain: &mut Option<NodePtr>, n: NodePtr) {
        // SAFETY: `n` is a fresh block of at least header size; the first
        // header word is the `parent` field, used as the chain link.
        unsafe { ptr::write(n.as_ptr().cast::<Option<NodePtr>>(), chain.take()) };
        *chain = Some(n);
    }

    /// Take a reserved leaf, initialized as an empty full-capacity leaf.
    fn take_leaf<K, V, C: Counting>(&mut self) -> NodePtr {
        let n = Self::pop(&mut self.leaves);
        // SAFETY: `n` is a reserved leaf-sized block.
        unsafe { Slots::<K, V>::init(n, Plan::<K, V, C>::L_CAP) };
        n
    }

    /// Take a reserved internal node, initialized empty.
    fn take_internal<K, V, C: Counting>(&mut self) -> NodePtr {
        let n = Self::pop(&mut self.internals);
        // SAFETY: `n` is a reserved internal-sized block.
        unsafe { Slots::<K, V>::init(n, Plan::<K, V, C>::I_CAP) };
        n
    }

    /// `true` if no node is reserved (dropping it would leak nothing).
    pub(crate) fn is_empty(&self) -> bool {
        self.leaves.is_none() && self.internals.is_none() && self.root.is_none()
    }

    /// Number of reserved `(leaves, internal nodes)`.
    fn counts(&self) -> (usize, usize) {
        let count = |mut c: Option<NodePtr>| {
            let mut n = 0;
            while let Some(p) = c {
                n += 1;
                // SAFETY: chain nodes are live blocks whose first word was
                // written by `push`.
                c = unsafe { *p.as_ptr().cast::<Option<NodePtr>>() };
            }
            n
        };
        (count(self.leaves), count(self.internals))
    }

    /// Free every node still reserved.
    pub(crate) fn release<K, V, C: Counting, A: Allocator>(&mut self, alloc: &A) {
        if let Some((n, cap)) = self.root.take() {
            // SAFETY: allocated by `alloc` with `leaf_layout(cap)` (I10).
            unsafe { alloc.deallocate(n.cast(), Plan::<K, V, C>::leaf_layout(cap)) };
        }
        while self.leaves.is_some() {
            let n = Self::pop(&mut self.leaves);
            // SAFETY: allocated by `alloc` with the full-leaf layout (I10).
            unsafe { alloc.deallocate(n.cast(), Plan::<K, V, C>::LEAF_LAYOUT) };
        }
        while self.internals.is_some() {
            let n = Self::pop(&mut self.internals);
            // SAFETY: allocated by `alloc` with the internal layout (I10).
            unsafe { alloc.deallocate(n.cast(), Plan::<K, V, C>::INTERNAL_LAYOUT) };
        }
    }
}

/// Frees a [`Reserve`] on drop (allocation failure, or a panic in user code
/// that runs between reserving and inserting).
pub(crate) struct ReserveGuard<'a, K, V, A: Allocator, C: Counting> {
    reserve: Reserve,
    alloc: &'a A,
    _m: PhantomData<(K, V, C)>,
}

impl<'a, K, V, A: Allocator, C: Counting> ReserveGuard<'a, K, V, A, C> {
    fn new(alloc: &'a A) -> Self {
        Self {
            reserve: Reserve::new(),
            alloc,
            _m: PhantomData,
        }
    }

    fn add_leaf(&mut self) -> Result<(), AllocError> {
        let block = self.alloc.allocate(Plan::<K, V, C>::LEAF_LAYOUT)?;
        Reserve::push(&mut self.reserve.leaves, block.cast());
        Ok(())
    }

    fn add_internal(&mut self) -> Result<(), AllocError> {
        let block = self.alloc.allocate(Plan::<K, V, C>::INTERNAL_LAYOUT)?;
        Reserve::push(&mut self.reserve.internals, block.cast());
        Ok(())
    }

    /// Disarm the guard and hand the reservation over.
    pub(crate) fn into_inner(mut self) -> Reserve {
        mem::replace(&mut self.reserve, Reserve::new())
    }
}

impl<K, V, A: Allocator, C: Counting> Drop for ReserveGuard<'_, K, V, A, C> {
    fn drop(&mut self) {
        self.reserve.release::<K, V, C, A>(self.alloc);
    }
}

impl<K, V> BTreeMap<K, V, Global, Plain> {
    /// An empty map on the global heap. Allocates nothing.
    #[must_use]
    pub const fn new() -> Self {
        Self::new_in(forge_alloc_core::Api2Compat::new(
            allocator_api2::alloc::Global,
        ))
    }
}

impl<K, V, A: Allocator + MoveStable, C: Counting> BTreeMap<K, V, A, C> {
    /// An empty map whose nodes will come from `alloc`. Allocates nothing.
    ///
    /// `A: MoveStable` because the map owns `alloc` by value and safe code
    /// moves the map: an allocator whose memory lives inside the value would
    /// leave every node dangling.
    #[must_use]
    pub const fn new_in(alloc: A) -> Self {
        Self {
            root: None,
            len: 0,
            height: 0,
            spares: Spares::new(),
            alloc,
            _m: PhantomData,
        }
    }
}

impl<K, V, A: Allocator + MoveStable + Default, C: Counting> Default for BTreeMap<K, V, A, C> {
    fn default() -> Self {
        Self::new_in(A::default())
    }
}

type S<K, V> = Slots<K, V>;

/// Result of [`BTreeMap::try_replace_key`]: `Ok(None)` if the old key is
/// absent, `Ok(Some(displaced))` once moved; see the method.
pub type ReplaceKeyResult<K, V> = Result<Option<Option<V>>, InsertError<Option<(K, V)>>>;

/// Result of [`BTreeMap::replace_entry`]: the previous pair, or the input back.
pub(crate) type ReplaceResult<K, V> = Result<Option<(K, V)>, InsertError<(K, V)>>;

impl<K, V, A: Allocator, C: Counting> BTreeMap<K, V, A, C> {
    /// The allocator the map's nodes come from.
    pub fn allocator(&self) -> &A {
        &self.alloc
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` if the map holds no element (it then owns no node, apart
    /// from the spares of a [`Self::try_reserve`] in force).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Remove every element and free every node, spares included (design
    /// §14). The map keeps its allocator.
    pub fn clear(&mut self) {
        self.free_spares();
        let root = self.root.take();
        let height = mem::replace(&mut self.height, 0);
        let len = mem::replace(&mut self.len, 0);
        // SAFETY: the tree was detached above, so its nodes are dropped and
        // freed exactly once, through the allocator that issued them.
        unsafe {
            let mut dying = DyingRange::<K, V, C>::new(root, height, len);
            dying.drop_all(&self.alloc);
        }
    }

    // ---------------------------------------------------------------- search

    /// Search for `key` (design §6.1). Only here does user code (`Ord`,
    /// `Borrow`) run during a lookup or mutation.
    pub(crate) fn search<Q>(&self, key: &Q) -> Option<Search>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.search_by(|k: &K| key.cmp(k.borrow()))
    }

    /// Search with a comparator: `cmp(stored)` says how the sought key
    /// compares to `stored`.
    pub(crate) fn search_by(&self, mut cmp: impl FnMut(&K) -> Ordering) -> Option<Search> {
        let mut node = self.root?;
        let mut height = self.height;
        loop {
            // SAFETY: `node` is live; slots `[0, len)` are initialized (I3).
            let (found, idx) = unsafe { search_node::<K, V>(node, &mut cmp) };
            if found {
                return Some(Search::Found(node, height, idx));
            }
            if height == 0 {
                return Some(Search::GoDown(node, idx));
            }
            // SAFETY: internal node, `idx <= len` (I4).
            node = unsafe { S::<K, V>::edge_ic(node, idx, Plan::<K, V, C>::I_CAP) };
            height -= 1;
        }
    }

    /// The value stored under `key`.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        match self.search(key)? {
            // SAFETY: the slot is initialized; the reference lives as long
            // as `&self`.
            Search::Found(n, _, i) => Some(unsafe { &*S::<K, V>::val(n, i) }),
            Search::GoDown(..) => None,
        }
    }

    /// The stored key and value under `key`.
    pub fn get_key_value<Q>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        match self.search(key)? {
            // SAFETY: the slot is initialized.
            Search::Found(n, _, i) => {
                Some(unsafe { (&*S::<K, V>::key(n, i), &*S::<K, V>::val(n, i)) })
            }
            Search::GoDown(..) => None,
        }
    }

    /// A mutable reference to the value stored under `key`.
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        match self.search(key)? {
            // SAFETY: the slot is initialized and `&mut self` is exclusive.
            Search::Found(n, _, i) => Some(unsafe { &mut *S::<K, V>::val(n, i) }),
            Search::GoDown(..) => None,
        }
    }

    /// `true` if `key` is present.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        matches!(self.search(key), Some(Search::Found(..)))
    }

    fn first_leaf(&self) -> Option<NodePtr> {
        let mut n = self.root?;
        for _ in 0..self.height {
            // SAFETY: internal node; edge 0 exists (I4).
            n = unsafe { S::<K, V>::edge(n, 0) };
        }
        Some(n)
    }

    fn last_leaf(&self) -> Option<NodePtr> {
        let mut n = self.root?;
        for _ in 0..self.height {
            // SAFETY: internal node; edge `len` exists (I4).
            n = unsafe { S::<K, V>::edge(n, S::<K, V>::len(n)) };
        }
        Some(n)
    }

    /// The smallest key and its value.
    pub fn first_key_value(&self) -> Option<(&K, &V)> {
        let leaf = self.first_leaf()?;
        // SAFETY: a leaf of a non-empty tree holds >= 1 element (I1, I6).
        unsafe { Some((&*S::<K, V>::key(leaf, 0), &*S::<K, V>::val(leaf, 0))) }
    }

    /// The largest key and its value.
    pub fn last_key_value(&self) -> Option<(&K, &V)> {
        let leaf = self.last_leaf()?;
        // SAFETY: as in `first_key_value`; `len >= 1`.
        unsafe {
            let i = S::<K, V>::len(leaf) - 1;
            Some((&*S::<K, V>::key(leaf, i), &*S::<K, V>::val(leaf, i)))
        }
    }

    // ---------------------------------------------------------------- insert

    /// Insert `value` under `key`. Returns the previous value (the stored key
    /// is kept, as in `std`).
    ///
    /// # Errors
    ///
    /// If a node allocation fails the map is unchanged and the pair comes
    /// back in the [`InsertError`].
    pub fn insert(&mut self, key: K, value: V) -> Result<Option<V>, InsertError<(K, V)>>
    where
        K: Ord,
    {
        let at = match self.search(&key) {
            Some(Search::Found(n, _, i)) => {
                // SAFETY: the slot is initialized; `replace` hands the old
                // value back without dropping it here.
                let old = unsafe { ptr::replace(S::<K, V>::val(n, i), value) };
                // Drop the unused key while `old` is still a local: a
                // `K::drop` unwinding at the return would leak the value
                // being returned (rust-lang/rust#47949).
                drop(key);
                return Ok(Some(old));
            }
            Some(Search::GoDown(leaf, i)) => {
                // SAFETY: `leaf` is live (it came from the search).
                if unsafe { S::<K, V>::len(leaf) < S::<K, V>::cap(leaf) } {
                    // Fast path: room in the leaf, nothing to reserve.
                    // SAFETY: room for one slot; `i <= len` (search).
                    unsafe {
                        S::<K, V>::insert_kv_fit(leaf, i, key, value);
                        if C::COUNTED {
                            add_path::<K, V, C>(leaf, true);
                        }
                    }
                    self.len += 1;
                    return Ok(None);
                }
                Some((leaf, i))
            }
            None => None,
        };
        // SAFETY: `at` came from the search above with no mutation since.
        unsafe { self.insert_vacant(at, key, value) }.map(|_| None)
    }

    /// Insert at a vacant position found by a search: reserve, then insert.
    /// Returns the slot the element ended up in.
    ///
    /// # Safety
    /// `at` is the result of a search for `key` on the current tree.
    pub(crate) unsafe fn insert_vacant(
        &mut self,
        at: Option<(NodePtr, usize)>,
        key: K,
        value: V,
    ) -> Result<(NodePtr, usize), InsertError<(K, V)>> {
        match self.reserve_for(at) {
            Ok(mut res) => {
                // SAFETY: caller; `res` holds exactly the nodes this insert
                // needs.
                let pos = unsafe { self.insert_reserved(at, key, value, &mut res) };
                self.recycle_reserve(&mut res);
                Ok(pos)
            }
            Err(AllocError) => Err(InsertError::new((key, value))),
        }
    }

    /// Get the entry for `key`, for in-place insertion or update. Never
    /// allocates.
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V, A, C>
    where
        K: Ord,
    {
        match self.search(&key) {
            Some(Search::Found(node, height, idx)) => {
                Entry::Occupied(OccupiedEntry::new(self, node, height, idx))
            }
            Some(Search::GoDown(leaf, idx)) => {
                Entry::Vacant(VacantEntry::new(self, key, Some((leaf, idx))))
            }
            None => Entry::Vacant(VacantEntry::new(self, key, None)),
        }
    }

    /// Replace the stored key equal to `key` (and its value), or insert.
    /// Returns the previous pair. Used by `BTreeSet::replace`.
    pub(crate) fn replace_entry(&mut self, key: K, value: V) -> ReplaceResult<K, V>
    where
        K: Ord,
    {
        let at = match self.search(&key) {
            Some(Search::Found(n, _, i)) => {
                // SAFETY: the slot is initialized; the old pair is returned.
                return Ok(Some(unsafe {
                    (
                        ptr::replace(S::<K, V>::key(n, i), key),
                        ptr::replace(S::<K, V>::val(n, i), value),
                    )
                }));
            }
            Some(Search::GoDown(leaf, i)) => Some((leaf, i)),
            None => None,
        };
        // SAFETY: `at` came from the single search above (review R-2).
        unsafe { self.insert_vacant(at, key, value) }.map(|_| None)
    }

    /// Allocate exactly the nodes an insertion at leaf edge `at` needs
    /// (design §6.2): none if the leaf has room; otherwise one leaf, one
    /// internal node per consecutive full ancestor, and one more internal
    /// node if the split chain reaches the root. An empty tree needs one
    /// root block; a full small root the next tier. Spares (design §14) are
    /// used first. On failure every node already obtained is freed and the
    /// tree and its spares are untouched. Reads headers only; runs no user
    /// code.
    pub(crate) fn reserve_for(
        &mut self,
        at: Option<(NodePtr, usize)>,
    ) -> Result<Reserve, AllocError> {
        let Some((leaf, _)) = at else {
            // A first root: any spare root block, else tier 0.
            return self.reserve_nodes(Some(None), 0, 0);
        };
        // SAFETY: `leaf` and its ancestors are live nodes (I4, I5).
        unsafe {
            let cap = S::<K, V>::cap(leaf);
            if S::<K, V>::len(leaf) < cap {
                return Ok(Reserve::new());
            }
            if cap < Plan::<K, V, C>::L_CAP {
                // A full small root leaf grows by a tier instead of
                // splitting (only the root can be small, I7).
                debug_assert!(S::<K, V>::parent(leaf).is_none());
                return self.reserve_nodes(Some(Some(cap)), 0, 0);
            }
            let mut internals = 0;
            let mut n = leaf;
            loop {
                match S::<K, V>::parent(n) {
                    None => {
                        internals += 1;
                        break;
                    }
                    Some(p) => {
                        if S::<K, V>::len(p) < Plan::<K, V, C>::I_CAP {
                            break;
                        }
                        internals += 1;
                        n = p;
                    }
                }
            }
            self.reserve_nodes(None, 1, internals)
        }
    }

    /// Insert `(key, value)` at leaf edge `at` (or as the first element if
    /// `at` is `None`), splitting with reserved nodes. Infallible and free of
    /// user code. Returns the slot the element ended up in.
    ///
    /// # Safety
    /// `at` is the result of a search for `key` on the current tree (or
    /// `None` for an empty tree), and `res` came from
    /// [`Self::reserve_for`]`(at)` with no mutation in between.
    pub(crate) unsafe fn insert_reserved(
        &mut self,
        at: Option<(NodePtr, usize)>,
        key: K,
        value: V,
        res: &mut Reserve,
    ) -> (NodePtr, usize) {
        let (mut leaf, idx) = match at {
            Some(x) => x,
            None => {
                // A tier block normally; a full leaf if a guard reserved for
                // a taller tree that its removals emptied.
                let root = match res.take_root::<K, V>() {
                    Some(r) => r,
                    None => res.take_leaf::<K, V, C>(),
                };
                self.root = Some(root);
                self.height = 0;
                (root, 0)
            }
        };
        // SAFETY: `leaf` is live; a full small root has a reserved next-tier
        // block (`reserve_for`, `try_reserve_insert`).
        unsafe {
            let cap = S::<K, V>::cap(leaf);
            if S::<K, V>::len(leaf) == cap && cap < Plan::<K, V, C>::L_CAP {
                let new = res
                    .take_root::<K, V>()
                    .expect("forge-containers BTree: reservation exhausted (bug)");
                self.relocate_root_leaf(leaf, new);
                leaf = new;
            }
        }
        self.len += 1;
        // Append split (design §6.2): decided at the first split.
        let mut append = false;
        let mut node = leaf;
        let mut idx = idx;
        let mut height = 0usize;
        let (mut k, mut v) = (key, value);
        let mut edge: Option<NodePtr> = None;
        let mut pos: Option<(NodePtr, usize)> = None;
        // SAFETY (whole loop): every node touched is live; reserved nodes
        // cover every split (caller), so `take_*` never runs dry.
        unsafe {
            loop {
                let fits = S::<K, V>::len(node) < S::<K, V>::cap(node);
                if fits {
                    match edge {
                        None => S::<K, V>::insert_kv_fit(node, idx, k, v),
                        Some(e) => {
                            S::<K, V>::insert_internal_fit(node, idx, k, v, e, C::COUNTED, 0);
                            if C::COUNTED {
                                // The split child and its new sibling.
                                fix_count::<K, V>(S::<K, V>::edge(node, idx), height - 1);
                                fix_count::<K, V>(e, height - 1);
                            }
                        }
                    }
                    if C::COUNTED {
                        // Every subtree above `node` gained one element.
                        add_path::<K, V, C>(node, true);
                    }
                    return pos.unwrap_or((node, idx));
                }
                let c = S::<K, V>::len(node);
                if height == 0 {
                    // Inserting after the last element of the tree: keep the
                    // left node full and start the new right node with only
                    // the new element, so ascending fills pack nodes.
                    append = idx == c && on_right_spine::<K, V>(node);
                }
                let l = if append { c - 1 } else { c / 2 };
                let (right, mk, mv, side) = match edge {
                    None => {
                        let right = res.take_leaf::<K, V, C>();
                        let (mk, mv, side) = split_leaf::<K, V>(node, right, idx, k, v, l);
                        (right, mk, mv, side)
                    }
                    Some(e) => {
                        let right = res.take_internal::<K, V, C>();
                        // The child that split one level down sits at edge
                        // `idx` of `node` before this split moves it.
                        let lc = S::<K, V>::edge(node, idx);
                        let (mk, mv, side) =
                            split_internal::<K, V>(node, right, idx, k, v, e, C::COUNTED, l);
                        if C::COUNTED {
                            fix_count::<K, V>(lc, height - 1);
                            fix_count::<K, V>(e, height - 1);
                        }
                        (right, mk, mv, side)
                    }
                };
                if pos.is_none() {
                    pos = match side {
                        Side::Left(i) => Some((node, i)),
                        Side::Right(i) => Some((right, i)),
                        Side::Median => None,
                    };
                }
                match S::<K, V>::parent(node) {
                    Some(p) => {
                        idx = S::<K, V>::parent_idx(node);
                        node = p;
                        height += 1;
                        k = mk;
                        v = mv;
                        edge = Some(right);
                    }
                    None => {
                        let root = res.take_internal::<K, V, C>();
                        ptr::write(S::<K, V>::key(root, 0), mk);
                        ptr::write(S::<K, V>::val(root, 0), mv);
                        ptr::write(S::<K, V>::edge_ptr(root, 0), node);
                        ptr::write(S::<K, V>::edge_ptr(root, 1), right);
                        S::<K, V>::set_len(root, 1);
                        S::<K, V>::correct_children(root, 0, 1);
                        if C::COUNTED {
                            fix_count::<K, V>(node, height);
                            fix_count::<K, V>(right, height);
                        }
                        self.root = Some(root);
                        self.height = height + 1;
                        return pos.unwrap_or((root, 0));
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- remove

    /// Remove `key`, returning its value.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        let (k, v) = self.remove_entry(key)?;
        // Not `.map(|(_, v)| v)`: a `K::drop` unwinding there leaks the
        // value being returned (rust-lang/rust#47949); a local is dropped.
        drop(k);
        Some(v)
    }

    /// Remove `key`, returning the stored key and its value.
    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        let out = self.remove_entry_keep(key);
        self.maybe_shrink();
        out
    }

    /// [`Self::remove_entry`] without the best-effort shrink.
    fn remove_entry_keep<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        match self.search(key)? {
            // SAFETY: the position comes from a search on the current tree.
            Search::Found(n, h, i) => Some(unsafe { self.remove_at(n, h, i) }),
            Search::GoDown(..) => None,
        }
    }

    /// Remove and return the smallest element.
    pub fn pop_first(&mut self) -> Option<(K, V)> {
        let out = self.pop_first_keep();
        self.maybe_shrink();
        out
    }

    /// Remove and return the largest element.
    pub fn pop_last(&mut self) -> Option<(K, V)> {
        let out = self.pop_last_keep();
        self.maybe_shrink();
        out
    }

    fn pop_first_keep(&mut self) -> Option<(K, V)> {
        let leaf = self.first_leaf()?;
        // SAFETY: a leaf of a non-empty tree holds >= 1 element.
        Some(unsafe { self.remove_at(leaf, 0, 0) })
    }

    fn pop_last_keep(&mut self) -> Option<(K, V)> {
        let leaf = self.last_leaf()?;
        // SAFETY: as in `pop_first_keep`.
        Some(unsafe { self.remove_at(leaf, 0, S::<K, V>::len(leaf) - 1) })
    }

    /// Remove the element at `(node, height, idx)` (design §6.4). Never
    /// allocates and runs no user code.
    ///
    /// # Safety
    /// The slot exists in the current tree and `height` is `node`'s level.
    pub(crate) unsafe fn remove_at(&mut self, node: NodePtr, height: usize, idx: usize) -> (K, V) {
        // SAFETY: caller.
        unsafe { self.remove_impl(node, height, idx, false).0 }
    }

    /// Remove element `kv` and return the leaf edge where the elements after
    /// it now start (std's `remove_kv_tracking`); `None` if the tree became
    /// empty.
    ///
    /// # Safety
    /// `kv` is an element of the current tree.
    pub(crate) unsafe fn remove_kv_tracking(&mut self, kv: Kv) -> ((K, V), Option<Edge>) {
        // SAFETY: caller.
        unsafe { self.remove_impl(kv.node, kv.height, kv.idx, true) }
    }

    /// # Safety
    /// As [`Self::remove_at`].
    unsafe fn remove_impl(
        &mut self,
        node: NodePtr,
        height: usize,
        idx: usize,
        track: bool,
    ) -> ((K, V), Option<Edge>) {
        // SAFETY: (whole body) every node touched is live; indices follow I3/I4.
        unsafe {
            let (kv, leaf, pos) = if height == 0 {
                (S::<K, V>::remove_kv(node, idx), node, Edge { node, idx })
            } else {
                // Swap in the in-order predecessor: the last element of the
                // rightmost leaf under edge `idx` (non-empty by I6).
                let mut n = S::<K, V>::edge(node, idx);
                for _ in 1..height {
                    n = S::<K, V>::edge(n, S::<K, V>::len(n));
                }
                let (pk, pv) = S::<K, V>::remove_kv(n, S::<K, V>::len(n) - 1);
                let k = ptr::replace(S::<K, V>::key(node, idx), pk);
                let v = ptr::replace(S::<K, V>::val(node, idx), pv);
                // The successor gap: before the first element right of the
                // predecessor's new slot.
                let pos = if track {
                    next_edge::<K, V>(Kv { node, height, idx })
                } else {
                    Edge { node: n, idx: 0 }
                };
                ((k, v), n, pos)
            };
            self.len -= 1;
            if C::COUNTED {
                add_path::<K, V, C>(leaf, false);
            }
            let mut pos = Some(pos);
            self.fix_underflow(leaf, &mut pos);
            (kv, if track { pos } else { None })
        }
    }

    /// Restore I6 upward from `leaf` after a removal: merge or steal with a
    /// sibling, collapse an empty root. Only moves data between existing
    /// nodes and frees nodes; works for any `len < MIN`, including 0.
    ///
    /// `pos` is a leaf edge kept pointing at the same gap of the in-order
    /// sequence: only the leaf-level step moves elements between leaves
    /// (higher levels move whole subtrees, which leaves leaf edges intact),
    /// so it is remapped there; it becomes `None` if the tree empties.
    unsafe fn fix_underflow(&mut self, leaf: NodePtr, pos: &mut Option<Edge>) {
        let mut node = leaf;
        let mut h = 0usize;
        // SAFETY: (whole body) `node` is live at level `h`; parents and
        // siblings are live (I4).
        unsafe {
            loop {
                let Some(p) = S::<K, V>::parent(node) else {
                    if S::<K, V>::len(node) == 0 {
                        if h == 0 {
                            self.free_leaf(node);
                            self.root = None;
                            self.height = 0;
                            *pos = None;
                        } else {
                            let child = S::<K, V>::edge(node, 0);
                            S::<K, V>::set_parent(child, None, 0);
                            self.free_internal(node);
                            self.root = Some(child);
                            self.height -= 1;
                        }
                    }
                    return;
                };
                let min = if h == 0 {
                    Plan::<K, V, C>::L_MIN
                } else {
                    Plan::<K, V, C>::I_MIN
                };
                if S::<K, V>::len(node) >= min {
                    return;
                }
                let pidx = S::<K, V>::parent_idx(node);
                let (sep, left, right, right_underfull) = if pidx > 0 {
                    (pidx - 1, S::<K, V>::edge(p, pidx - 1), node, true)
                } else {
                    (0, node, S::<K, V>::edge(p, 1), false)
                };
                if h == 0 {
                    if let Some(e) = pos.as_mut() {
                        remap_leaf_edge::<K, V>(e, left, right, right_underfull);
                    }
                }
                if !self.rebalance(p, sep, left, right, h, right_underfull) {
                    return;
                }
                node = p;
                h += 1;
            }
        }
    }

    /// Merge `right` into `left` around separator `sep` of `p` if they fit
    /// in one node (returns `true`), else move one element through the
    /// separator into the underfull side (`right_underfull` says which).
    unsafe fn rebalance(
        &mut self,
        p: NodePtr,
        sep: usize,
        left: NodePtr,
        right: NodePtr,
        h: usize,
        right_underfull: bool,
    ) -> bool {
        // SAFETY: (whole body) `left` and `right` are adjacent children of
        // `p` at level `h` separated by key `sep`; all moves stay within
        // capacity (checked or implied by the merge test).
        unsafe {
            let ll = S::<K, V>::len(left);
            let rl = S::<K, V>::len(right);
            // Counted: `left` and `right` subtree sizes as seen by `p`.
            let (cl, cr) = if C::COUNTED {
                (S::<K, V>::count(p, sep), S::<K, V>::count(p, sep + 1))
            } else {
                (0, 0)
            };
            if ll + 1 + rl <= S::<K, V>::cap(left) {
                let (sk, sv) = S::<K, V>::remove_internal_kv_right_edge(p, sep, C::COUNTED);
                if C::COUNTED {
                    S::<K, V>::set_count(p, sep, cl + 1 + cr);
                }
                ptr::write(S::<K, V>::key(left, ll), sk);
                ptr::write(S::<K, V>::val(left, ll), sv);
                S::<K, V>::move_kv(right, 0, left, ll + 1, rl);
                if h > 0 {
                    S::<K, V>::move_edges(right, 0, left, ll + 1, rl + 1, C::COUNTED);
                    S::<K, V>::correct_children(left, ll + 1, ll + 1 + rl);
                }
                S::<K, V>::set_len(left, ll + 1 + rl);
                S::<K, V>::set_len(right, 0);
                if h == 0 {
                    self.free_leaf(right);
                } else {
                    self.free_internal(right);
                }
                true
            } else if right_underfull {
                // Rotate right: left's last element -> separator -> right[0].
                S::<K, V>::move_kv(right, 0, right, 1, rl);
                let lk = ptr::read(S::<K, V>::key(left, ll - 1));
                let lv = ptr::read(S::<K, V>::val(left, ll - 1));
                ptr::write(
                    S::<K, V>::key(right, 0),
                    ptr::replace(S::<K, V>::key(p, sep), lk),
                );
                ptr::write(
                    S::<K, V>::val(right, 0),
                    ptr::replace(S::<K, V>::val(p, sep), lv),
                );
                // Elements moving from `left`'s subtree to `right`'s.
                let mut moved = 1;
                if h > 0 {
                    S::<K, V>::move_edges(right, 0, right, 1, rl + 1, C::COUNTED);
                    ptr::write(S::<K, V>::edge_ptr(right, 0), S::<K, V>::edge(left, ll));
                    if C::COUNTED {
                        let c = S::<K, V>::count(left, ll);
                        S::<K, V>::set_count(right, 0, c);
                        moved += c;
                    }
                    S::<K, V>::correct_children(right, 0, rl + 1);
                }
                if C::COUNTED {
                    S::<K, V>::set_count(p, sep, cl - moved);
                    S::<K, V>::set_count(p, sep + 1, cr + moved);
                }
                S::<K, V>::set_len(left, ll - 1);
                S::<K, V>::set_len(right, rl + 1);
                false
            } else {
                // Rotate left: right[0] -> separator -> left's new last slot.
                let rk = ptr::read(S::<K, V>::key(right, 0));
                let rv = ptr::read(S::<K, V>::val(right, 0));
                ptr::write(
                    S::<K, V>::key(left, ll),
                    ptr::replace(S::<K, V>::key(p, sep), rk),
                );
                ptr::write(
                    S::<K, V>::val(left, ll),
                    ptr::replace(S::<K, V>::val(p, sep), rv),
                );
                S::<K, V>::move_kv(right, 1, right, 0, rl - 1);
                // Elements moving from `right`'s subtree to `left`'s.
                let mut moved = 1;
                if h > 0 {
                    ptr::write(S::<K, V>::edge_ptr(left, ll + 1), S::<K, V>::edge(right, 0));
                    if C::COUNTED {
                        let c = S::<K, V>::count(right, 0);
                        S::<K, V>::set_count(left, ll + 1, c);
                        moved += c;
                    }
                    S::<K, V>::move_edges(right, 1, right, 0, rl, C::COUNTED);
                    S::<K, V>::correct_children(left, ll + 1, ll + 1);
                    S::<K, V>::correct_children(right, 0, rl - 1);
                }
                if C::COUNTED {
                    S::<K, V>::set_count(p, sep, cl + moved);
                    S::<K, V>::set_count(p, sep + 1, cr - moved);
                }
                S::<K, V>::set_len(left, ll + 1);
                S::<K, V>::set_len(right, rl - 1);
                false
            }
        }
    }

    /// Move the root leaf's elements into the fresh empty leaf `new` (another
    /// tier) and free `old`. Positions into `old` become invalid.
    ///
    /// # Safety
    /// `old` is the root leaf (`height == 0`); `new` is an initialized empty
    /// leaf of this tree's allocator with `cap(new) >= len(old)`.
    unsafe fn relocate_root_leaf(&mut self, old: NodePtr, new: NodePtr) {
        // SAFETY: caller; distinct blocks, `len` slots initialized in `old`.
        unsafe {
            let len = S::<K, V>::len(old);
            debug_assert!(len <= S::<K, V>::cap(new));
            S::<K, V>::move_kv(old, 0, new, 0, len);
            S::<K, V>::set_len(new, len);
            S::<K, V>::set_len(old, 0);
            self.free_leaf(old);
        }
        self.root = Some(new);
    }

    /// Best-effort shrink (design §4.3, Determ Q13): a root leaf holding
    /// fewer than a quarter of its tier moves down to the smallest tier with
    /// room for twice its length (`Plan::shrink_tier`). If the
    /// allocator refuses, the leaf is kept. Call only when no position into
    /// the tree is held (never inside a [`ReservedInsert`] guard or a
    /// re-key in progress).
    pub(crate) fn maybe_shrink(&mut self) {
        // A reservation expects growth: no shrink while armed (§14.2).
        if self.spares.armed() {
            return;
        }
        let Some(root) = self.root else { return };
        if self.height != 0 {
            return;
        }
        // SAFETY: the root leaf is live.
        let (len, cap) = unsafe { (S::<K, V>::len(root), S::<K, V>::cap(root)) };
        if len >= cap / 4 {
            return;
        }
        // Straight to the smallest tier with room for twice `len`, so a bulk
        // removal settles at once (Determ review D-5).
        let Some(lower) = Plan::<K, V, C>::shrink_tier(cap, len) else {
            return;
        };
        if let Ok(block) = self.alloc.allocate(Plan::<K, V, C>::leaf_layout(lower)) {
            let new: NodePtr = block.cast();
            // SAFETY: a fresh block of `leaf_layout(lower)`; `len < lower`.
            unsafe {
                S::<K, V>::init(new, lower);
                self.relocate_root_leaf(root, new);
            }
        }
    }

    /// Free a leaf the tree no longer uses (kept as a spare while a
    /// reservation wants it, design §14.4).
    unsafe fn free_leaf(&mut self, n: NodePtr) {
        // SAFETY: caller: `n` is a leaf of this tree, no longer referenced;
        // its layout follows from its recorded capacity (I10).
        unsafe {
            let cap = S::<K, V>::cap(n);
            self.give_back_leaf(n, cap);
        }
    }

    /// Free an internal node the tree no longer uses (or keep it as a
    /// spare, as [`Self::free_leaf`]).
    unsafe fn free_internal(&mut self, n: NodePtr) {
        // SAFETY: caller: `n` is an internal node of this tree, no longer
        // referenced (I10).
        unsafe { self.give_back_internal(n) };
    }

    // ------------------------------------------------------------- iteration

    /// The whole tree as a raw range (`None` when empty).
    fn full_range(&self) -> Option<RawRange> {
        // SAFETY: `root` is the root of this valid tree of height `height`.
        self.root
            .map(|r| unsafe { RawRange::full::<K, V>(r, self.height) })
    }

    /// Iterator over `(&K, &V)` in key order. Double-ended, exact-size.
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter::new(self.full_range(), self.len)
    }

    /// Iterator over `(&K, &mut V)` in key order.
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        IterMut::new(self.full_range(), self.len)
    }

    /// Iterator over the keys in order.
    pub fn keys(&self) -> Keys<'_, K, V> {
        Keys::new(self.iter())
    }

    /// Iterator over the values in key order.
    pub fn values(&self) -> Values<'_, K, V> {
        Values::new(self.iter())
    }

    /// Iterator over mutable values in key order.
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
        ValuesMut::new(self.iter_mut())
    }

    /// Iterator over the elements whose keys lie in `range`, in order.
    ///
    /// Every bound combination is accepted, including
    /// `(Bound<&Q>, Bound<&Q>)`. Unlike `std` this never panics: reversed
    /// bounds, or `(Excluded(x), Excluded(x))`, give an empty iterator.
    pub fn range<T, R>(&self, range: R) -> Range<'_, K, V>
    where
        T: ?Sized + Ord,
        K: Borrow<T>,
        R: RangeBounds<T>,
    {
        Range::new(self.find_range(range.start_bound(), range.end_bound()))
    }

    /// Locate both ends of a key range by simultaneous descent (design
    /// §6.5). The result satisfies `front <= back` by tree position, whatever
    /// `Ord` returns, so the walk between the two always terminates. `None`
    /// for an empty tree or an empty range.
    pub(crate) fn find_range<T>(&self, lo: Bound<&T>, hi: Bound<&T>) -> Option<RawRange>
    where
        T: ?Sized + Ord,
        K: Borrow<T>,
    {
        let mut node = self.root?;
        let mut h = self.height;
        // SAFETY: (whole body) every node visited is live at level `h`;
        // indices returned by `locate` are within `[0, len]`.
        unsafe {
            loop {
                let l = locate::<K, V, T>(node, lo, true);
                let u = locate::<K, V, T>(node, hi, false);
                if l.coord() > u.coord() {
                    return None;
                }
                if h > 0 {
                    if let (Loc::Edge(a), Loc::Edge(b)) = (l, u) {
                        if a == b {
                            node = S::<K, V>::edge(node, a);
                            h -= 1;
                            continue;
                        }
                    }
                }
                return Some(RawRange {
                    front: resolve::<K, V, T>(node, h, l, lo, true),
                    back: resolve::<K, V, T>(node, h, u, hi, false),
                });
            }
        }
    }

    // --------------------------------------------------------- bulk removal

    /// Keep only the elements for which `f` returns `true`; the rest are
    /// removed and dropped, in key order. Never allocates.
    ///
    /// If `f` panics, the elements it rejected so far are removed, the rest
    /// kept; the map stays valid.
    pub fn retain<F: FnMut(&K, &mut V) -> bool>(&mut self, f: F) {
        /// Shrinks the root after the walk, also if `f` panics.
        struct Shrink<'m, K, V, A: Allocator, C: Counting>(&'m mut BTreeMap<K, V, A, C>);
        impl<K, V, A: Allocator, C: Counting> Drop for Shrink<'_, K, V, A, C> {
            fn drop(&mut self) {
                self.0.maybe_shrink();
            }
        }
        Shrink(self).0.retain_keep(f);
    }

    fn retain_keep<F: FnMut(&K, &mut V) -> bool>(&mut self, mut f: F) {
        let Some(range) = self.full_range() else {
            return;
        };
        let mut e = range.front;
        loop {
            // SAFETY: `e` is a leaf edge of the current tree: it is either the
            // first edge or was returned by `next_edge`/tracked removal with
            // no change to the tree since.
            let Some(kv) = (unsafe { next_kv::<K, V>(e) }) else {
                return;
            };
            // SAFETY: single-slot references, dead before the next mutation.
            let keep = unsafe { f(kv.key::<K, V>(), kv.val_mut::<K, V>()) };
            if keep {
                // SAFETY: `kv` is an element of the unchanged tree.
                e = unsafe { next_edge::<K, V>(kv) };
            } else {
                // SAFETY: `kv` is an element of the current tree.
                let (pair, next) = unsafe { self.remove_kv_tracking(kv) };
                drop(pair);
                match next {
                    Some(n) => e = n,
                    None => return,
                }
            }
        }
    }

    /// Remove the elements whose keys lie in `range`, yielding them by value
    /// in order. Dropping the iterator early removes (and drops) the rest of
    /// the range in bulk: the tree is cut in O(height² + height · fan-out)
    /// structural steps, not one removal per element. Locating the range
    /// still walks it on `Plain` trees (counting its length, and finding its
    /// end after a partial consumption), so the total is O(k) plus the drops
    /// there; `Counted` trees use ranks instead (O(log n) plus the drops).
    /// Never allocates; never panics on reversed bounds (the range is then
    /// empty).
    ///
    /// The map is valid between calls to `next`, and after `mem::forget` of
    /// the iterator (the forgotten part stays in the map).
    pub fn drain_range<T, R>(&mut self, range: R) -> DrainRange<'_, K, V, A, C>
    where
        T: ?Sized + Ord,
        K: Borrow<T>,
        R: RangeBounds<T>,
    {
        let found = self.find_range(range.start_bound(), range.end_bound());
        // Drop `range` before the iterator exists. A parameter is dropped
        // after the return value is built; if its `Drop` unwound there, the
        // iterator would today be leaked (rust-lang/rust#47949: harmless,
        // like `mem::forget`), but once that is fixed it would be dropped
        // and drain the range during the unwind. Either way, not ours.
        drop(range);
        let count = match found {
            None => 0,
            // Counted: two rank computations, O(log n).
            // SAFETY: the range was just located on this tree.
            Some(r) if C::COUNTED => unsafe {
                super::counted::edge_rank::<K, V>(r.back)
                    - super::counted::edge_rank::<K, V>(r.front)
            },
            Some(mut r) => {
                let mut count = 0;
                // SAFETY: the range was just located on this tree.
                while unsafe { r.next::<K, V>() }.is_some() {
                    count += 1;
                }
                count
            }
        };
        DrainRange::new(self, found, count)
    }

    // ------------------------------------------------------ bulk insertion

    /// A copy of the map in a new tree of the same shape, on a clone of the
    /// allocator. Calls no `Ord`. A [`Self::try_reserve`] in force is not
    /// copied: the clone holds no spares.
    ///
    /// # Errors
    ///
    /// `AllocError` if a node allocation fails; the partial copy is dropped
    /// and freed, `self` is untouched. A panicking `Clone` is handled the
    /// same way.
    pub fn try_clone(&self) -> Result<Self, AllocError>
    where
        K: Clone,
        V: Clone,
        A: Clone + MoveStable,
    {
        let mut out = Self::new_in(self.alloc.clone());
        if let Some(root) = self.root {
            // SAFETY: `root` is this valid tree's root at level `height`.
            let (r, n) = unsafe { clone_subtree::<K, V, A, C>(root, self.height, &out.alloc)? };
            debug_assert_eq!(n, self.len);
            out.root = Some(r);
            out.height = self.height;
            out.len = n;
        }
        Ok(out)
    }

    /// Insert every pair of `iter`, in order; an existing key keeps its
    /// stored key and gets the new value, as with [`Self::insert`].
    /// (Unlike [`Self::try_from_iter_in`], where the last pair wins for both
    /// key and value.)
    ///
    /// # Errors
    ///
    /// **Prefix semantics** (design D3): on an allocation failure the pairs
    /// before the failing one stay inserted, the failing pair comes back in
    /// the error and the rest of the iterator is dropped.
    pub fn try_extend<I: IntoIterator<Item = (K, V)>>(
        &mut self,
        iter: I,
    ) -> Result<(), InsertError<(K, V)>>
    where
        K: Ord,
    {
        let mut iter = iter.into_iter();
        while let Some((k, v)) = iter.next() {
            if let Err(e) = self.insert(k, v) {
                // Drop the rest first, with the error a local: an item
                // `Drop` unwinding at the return would leak the returned
                // pair (rust-lang/rust#47949).
                drop(iter);
                return Err(e);
            }
        }
        Ok(())
    }

    /// Reserve every node one insertion could need, so that removals and a
    /// final insertion can be done with the insertion **guaranteed** (no
    /// allocation failure after this point). Use for "remove, then re-insert
    /// under a new key" without cloning the value.
    ///
    /// **Cost:** the worst case for any key is allocated up front: 1 leaf
    /// plus `height + 1` internal nodes, mostly freed on drop. A single small
    /// root leaf (or an empty map) needs just one block of the next
    /// capacity tier instead. Spares from [`Self::try_reserve`] are used
    /// first and unused nodes go back to them on drop; the guard itself may
    /// still allocate (it reserves the worst case for any key, which can
    /// exceed the spares). The guard's insertion counts as one of the
    /// `additional` insertions of a [`Self::try_reserve`] in force (a guard
    /// dropped without inserting counts as none). Leaking the guard with
    /// `mem::forget` leaks the spares it took, and the reservation then no
    /// longer holds. To move one entry, prefer [`Self::try_replace_key`],
    /// which allocates only what the new position needs (usually nothing).
    ///
    /// ```
    /// use forge_containers::BTreeMap;
    ///
    /// let mut m = BTreeMap::new();
    /// m.insert((1, "a"), "payload")?;
    /// let mut r = m.try_reserve_insert()?;
    /// let v = r.remove(&(1, "a")).unwrap();
    /// assert_eq!(r.insert((2, "a"), v), None); // cannot fail
    /// assert_eq!(m.get(&(2, "a")), Some(&"payload"));
    /// # Ok::<(), forge_containers::btree::AllocError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `AllocError` if the reservation fails; the map is unchanged.
    pub fn try_reserve_insert(&mut self) -> Result<ReservedInsert<'_, K, V, A, C>, AllocError> {
        // Spares first (design §14.5); only the rest is allocated.
        let reserve = match self.root {
            // A first root of tier 0 (or any spare root block).
            None => self.reserve_nodes(Some(None), 0, 0)?,
            // SAFETY: the root is live.
            Some(r)
                if self.height == 0 && unsafe { S::<K, V>::cap(r) } < Plan::<K, V, C>::L_CAP =>
            {
                // A small root grows instead of splitting; removals inside
                // the guard never shrink it, and if they empty the tree the
                // block becomes the new root.
                // SAFETY: as above.
                let cap = unsafe { S::<K, V>::cap(r) };
                self.reserve_nodes(Some(Some(cap)), 0, 0)?
            }
            Some(_) => self.reserve_nodes(None, 1, self.height + 1)?,
        };
        Ok(ReservedInsert::new(self, reserve))
    }

    /// Move the entry stored under `old` to a new key made from it, without
    /// cloning either. This is the re-score operation of a sorted set
    /// (ZADD on an existing member, ZINCRBY).
    ///
    /// `new_cmp(stored)` must say how the **new** key compares to `stored`.
    /// That lets the map find and reserve the new position before `f` runs.
    /// `f` takes the old key and value and returns the new pair.
    ///
    /// **Cost:** a lookup, plus only the node allocations the new position
    /// needs. That is **zero** unless the target leaf is full, and always zero
    /// (the call cannot fail) when the new key stays between the old key's
    /// neighbours, e.g. the same key. Fast cases (design §17), decided before
    /// `f` runs: the new key stays between the old key's neighbours (written
    /// in place, at any level); it moves within the old leaf (a shift, with
    /// no count update in a Counted tree); or it lands in another leaf with
    /// room (an insertion there, then the old slot is removed). A move past
    /// one neighbour within the leaf, the ZINCRBY-by-a-little shape, costs
    /// one lookup plus two
    /// or three `new_cmp` calls. Otherwise the old entry is read out without
    /// rebalancing, so the tree keeps its shape until the new pair is in; then
    /// any underflow is repaired, which never allocates.
    ///
    /// **Comparisons:** before `f`, the `Ord` search for `old`, then up to
    /// three `new_cmp` calls against the old key's neighbours, then (if those
    /// do not settle it) a `new_cmp` descent, and on the slow path possibly a
    /// second one. After `f`, at most two `Ord` calls (the new key against
    /// its two neighbours) plus, with debug assertions on, one `new_cmp` call
    /// for the contract check. Only if `Ord` disagrees with `new_cmp` is the
    /// new key searched again with `Ord`.
    ///
    /// ```
    /// use forge_containers::BTreeMap;
    ///
    /// let mut zset = BTreeMap::new();
    /// zset.insert((10, String::from("alice")), ())?;
    /// // Re-score "alice" from 10 to 25: compare against (25, "alice").
    /// let moved = zset.try_replace_key(
    ///     &(10, String::from("alice")),
    ///     |k| (25, "alice").cmp(&(k.0, k.1.as_str())),
    ///     |(_, name), v| ((25, name), v),
    /// );
    /// assert_eq!(moved, Ok(Some(None)));
    /// assert!(zset.contains_key(&(25, String::from("alice"))));
    /// # Ok::<(), forge_containers::btree::AllocError>(())
    /// ```
    ///
    /// Returns:
    /// - `Ok(None)`: `old` is absent and `f` did not run.
    /// - `Ok(Some(None))`: moved.
    /// - `Ok(Some(Some(v)))`: the new key equals another stored key. That
    ///   entry keeps its key and takes the moved value; its old value `v` is
    ///   returned, as with [`Self::insert`].
    ///
    /// # Errors
    ///
    /// - `InsertError` holding `None`: a node allocation was refused. The map
    ///   is **unchanged**, the old entry is in place and `f` did not run.
    /// - `InsertError` holding `Some((k, v))`: this happens only if the key
    ///   returned by `f` does not compare as `new_cmp` said, and the
    ///   allocation for its real position was refused. The old entry is then
    ///   gone and the new pair comes back.
    ///
    /// If `new_cmp`, `Ord` or `f` panics, the map stays valid. Before `f`
    /// runs, the old entry is restored; after, it is gone, and the pair `f`
    /// holds or returned is dropped by the unwind (each key and value
    /// exactly once). On a collision (`Ok(Some(Some(_)))`) the new key is
    /// dropped after the old entry's slot is repaired, so a panicking
    /// `K::drop` there also leaves the map valid.
    ///
    /// # Panics
    ///
    /// With debug assertions on, panics (leaving the map valid, the old entry
    /// gone) if `new_cmp` does not return `Equal` for the key `f` returned:
    /// a broken contract surfaces in tests instead of as a lost entry.
    pub fn try_replace_key<Q, F>(
        &mut self,
        old: &Q,
        new_cmp: impl FnMut(&K) -> Ordering,
        f: F,
    ) -> ReplaceKeyResult<K, V>
    where
        K: Borrow<Q> + Ord,
        Q: ?Sized + Ord,
        F: FnOnce(K, V) -> (K, V),
    {
        self.replace_key_impl(old, new_cmp, f, cfg!(debug_assertions))
    }

    /// [`Self::try_replace_key`]; `check` asserts the `new_cmp` contract.
    /// Tests pass `false` to exercise a lying comparator.
    pub(crate) fn replace_key_impl<Q, F>(
        &mut self,
        old: &Q,
        mut new_cmp: impl FnMut(&K) -> Ordering,
        f: F,
        check: bool,
    ) -> ReplaceKeyResult<K, V>
    where
        K: Borrow<Q> + Ord,
        Q: ?Sized + Ord,
        F: FnOnce(K, V) -> (K, V),
    {
        let Some(Search::Found(node, height, idx)) = self.search(old) else {
            return Ok(None);
        };
        // Fast cases first (design §17): an in-place overwrite, a move
        // within the leaf, or an insertion into another leaf with room,
        // decided before `f` runs.
        // SAFETY: the position comes from the search above.
        let (f, hint) =
            match unsafe { self.replace_key_fast(node, height, idx, &mut new_cmp, f, check) } {
                rekey::Fast::Done(out) => {
                    // `out` stays a local while `new_cmp` drops (rust-lang/rust#47949).
                    drop(new_cmp);
                    return out;
                }
                rekey::Fast::Slow(f, hint) => (f, hint),
            };
        // SAFETY: the position comes from the search above.
        let mut soft = unsafe { SoftRemoval::new(self, node, height, idx) };
        // If the old entry was internal, its slot now holds the predecessor
        // and the gap it left is the first edge of the leftmost leaf right of
        // it. A key landing there goes into the internal slot (the
        // predecessor returns to its leaf), which never allocates. Without
        // this, a same-key move of an internal entry could need a split.
        // SAFETY: the tree's edges are unchanged by the soft removal.
        let gap = (height > 0).then(|| unsafe {
            let mut n = S::<K, V>::edge(node, idx + 1);
            for _ in 1..height {
                n = S::<K, V>::edge(n, 0);
            }
            n
        });
        let in_gap =
            |s: &Option<Search>| matches!(s, Some(Search::GoDown(l, 0)) if Some(*l) == gap);
        // The new position in the soft-removed tree, whose shape is unchanged.
        // `None`: nothing to reserve (a collision, or the gap).
        // The fast path's descent already found it when it is a full leaf
        // other than the old (leaf) slot's: the soft removal left that leaf
        // unchanged.
        let found = match hint {
            Some((leaf, at)) => Some(Search::GoDown(leaf, at)),
            None => soft.map.search_by(&mut new_cmp),
        };
        let at = match found {
            _ if in_gap(&found) => None,
            Some(Search::Found(..)) => None,
            Some(Search::GoDown(leaf, i)) => Some(Some((leaf, i))),
            None => Some(None),
        };
        // `Reserve` has no `Drop`: overwriting a non-empty one would leak.
        debug_assert!(soft.res.is_empty());
        soft.res = match at {
            None => Reserve::new(),
            Some(at) => match soft.map.reserve_for(at) {
                Ok(r) => r,
                // `soft` drops here and puts the old entry back. (No shrink:
                // a refusal needs a split, so the tree is not a root leaf.)
                Err(AllocError) => return Err(InsertError::new(None)),
            },
        };
        // From here on the old pair is consumed: `soft` repairs underflow on
        // drop instead of restoring, and frees unused reserved nodes on every
        // exit path (including a panic in `f` or `Ord`).
        let (k, v) = soft.take();
        let (k, v) = f(k, v);
        if check {
            assert!(
                new_cmp(&k) == Ordering::Equal,
                "try_replace_key: `new_cmp` disagrees with the key `f` returned"
            );
        }
        // Usually `new_cmp` placed the key right: confirm its position with at
        // most two `Ord` calls against the neighbours instead of a second
        // descent; search again only if they disagree.
        // SAFETY: `found` came from a search of the soft-removed tree, which
        // nothing has changed since (`reserve_for` only allocates; `f` has no
        // access to the map).
        let found = if unsafe { confirms::<K, V>(&found, &k) } {
            found
        } else {
            soft.map.search::<K>(&k)
        };
        if in_gap(&found) {
            // Put the new pair where the old one was: `soft`'s restore path
            // writes it into the internal slot and returns the predecessor
            // to its leaf. Nothing was mutated since the soft removal.
            soft.kv = Some((k, v));
            drop(soft);
            // No shrink: the gap exists only above a leaf (height > 0).
            return Ok(Some(None));
        }
        // The new key of a collision, dropped last (below).
        let mut dead_key = None;
        let out = match found {
            Some(Search::Found(n, _, i)) => {
                dead_key = Some(k);
                // SAFETY: the slot is initialized.
                Ok(Some(Some(unsafe { ptr::replace(S::<K, V>::val(n, i), v) })))
            }
            found => {
                let at2 = match found {
                    Some(Search::GoDown(leaf, i)) => Some((leaf, i)),
                    _ => None,
                };
                let same = matches!((at, at2), (Some(Some((a, _))), Some((b, _))) if a == b)
                    || matches!((at, at2), (Some(None), None));
                if same {
                    // SAFETY: `at2` comes from the search just above, and the
                    // reservation was computed for the same leaf of the same
                    // tree.
                    {
                        let mut res = core::mem::replace(&mut soft.res, Reserve::new());
                        unsafe { soft.map.insert_reserved(at2, k, v, &mut res) };
                        soft.res = res;
                    }
                    Ok(Some(None))
                } else {
                    // `new_cmp` disagreed with `Ord`; insert normally. Free
                    // the reservation for the wrong leaf first, so it does
                    // not compete with the real one near OOM.
                    soft.map.recycle_reserve(&mut soft.res);
                    // SAFETY: `at2` comes from the search just above.
                    match unsafe { soft.map.insert_vacant(at2, k, v) } {
                        Ok(_) => Ok(Some(None)),
                        Err(e) => Err(InsertError::new(Some(e.into_inner()))),
                    }
                }
            }
        };
        drop(soft);
        // A collision removed an entry; no position is held any more.
        self.maybe_shrink();
        // With the map repaired, and `out` still a local so that it is
        // dropped (not leaked, rust-lang/rust#47949) if `K::drop` unwinds.
        drop(dead_key);
        // The same for `new_cmp`: a parameter is dropped after the return
        // value is built, so a capture whose `Drop` unwinds would leak `out`.
        drop(new_cmp);
        out
    }

    // ---------------------------------------------------- memory accounting

    /// Exact heap footprint: the sum of `class(layout)` over every live node
    /// block, where `layout` is the layout the node was allocated with. With
    /// the size-class function of the tree's allocator (for `SpanHeap`,
    /// `SpanHeap::class_size`) this is exactly the bytes the tree holds in
    /// that allocator. Spares of a [`Self::try_reserve`] in force, and the
    /// pool block that holds them, are included; the map owns no other
    /// block. O(number of nodes).
    ///
    /// A live [`ReservedInsert`] guard's blocks are not included; add
    /// [`ReservedInsert::reserved_bytes`].
    pub fn heap_bytes(&self, class: impl Fn(NonZeroLayout) -> usize) -> usize {
        let u = self.node_usage();
        let mut total = u.internals * class(u.internal_layout);
        if let Some(l) = u.leaf_layout {
            total += u.leaves * class(l);
        }
        total + self.spare_bytes(&class)
    }

    /// Node counts and layouts of the tree (see [`NodeUsage`]).
    /// O(number of internal nodes).
    pub fn node_usage(&self) -> NodeUsage {
        let mut u = NodeUsage {
            leaves: 0,
            internals: 0,
            root_leaf_cap: None,
            leaf_layout: None,
            internal_layout: Plan::<K, V, C>::INTERNAL_LAYOUT,
            height: self.height,
            spare_leaves: 0,
            spare_internals: 0,
            spare_root_blocks: 0,
        };
        (u.spare_leaves, u.spare_internals, u.spare_root_blocks) = self.spare_counts();
        let Some(root) = self.root else { return u };
        if self.height == 0 {
            // SAFETY: live root leaf.
            let cap = unsafe { S::<K, V>::cap(root) };
            u.leaves = 1;
            u.root_leaf_cap = Some(cap);
            u.leaf_layout = Some(Plan::<K, V, C>::leaf_layout(cap));
            return u;
        }
        u.leaf_layout = Some(Plan::<K, V, C>::LEAF_LAYOUT);
        // Visit internal nodes depth-first; leaves are counted from the
        // bottom internal level's edges.
        let mut n = root;
        let mut h = self.height;
        let mut idx = 0usize;
        // SAFETY: (whole loop) parent-pointer traversal of live internal
        // nodes; `idx <= len` throughout.
        unsafe {
            loop {
                if idx == 0 {
                    u.internals += 1;
                    if h == 1 {
                        u.leaves += S::<K, V>::len(n) + 1;
                    }
                }
                if h > 1 && idx <= S::<K, V>::len(n) {
                    n = S::<K, V>::edge(n, idx);
                    h -= 1;
                    idx = 0;
                    continue;
                }
                // Done with `n`: go up.
                match S::<K, V>::parent(n) {
                    None => return u,
                    Some(p) => {
                        idx = S::<K, V>::parent_idx(n) + 1;
                        n = p;
                        h += 1;
                    }
                }
            }
        }
    }

    pub(crate) fn raw_parts(&self) -> (Option<NodePtr>, usize) {
        (self.root, self.height)
    }
}

/// Node counts and layouts of a tree, from [`BTreeMap::node_usage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct NodeUsage {
    /// Number of leaf nodes.
    pub leaves: usize,
    /// Number of internal nodes.
    pub internals: usize,
    /// The capacity of the root when it is a leaf.
    pub root_leaf_cap: Option<usize>,
    /// The layout every leaf was allocated with (`None` for an empty tree).
    pub leaf_layout: Option<NonZeroLayout>,
    /// The layout of an internal node.
    pub internal_layout: NonZeroLayout,
    /// Internal levels above the leaves: 0 for a single leaf or an empty
    /// tree. A lookup in a non-empty tree visits `height + 1` nodes.
    pub height: usize,
    /// Spare full-leaf blocks held by a reservation
    /// ([`BTreeMap::try_reserve`]); not counted in `leaves`.
    pub spare_leaves: usize,
    /// Spare internal-node blocks held by a reservation.
    pub spare_internals: usize,
    /// Spare small root-leaf blocks (at most one per capacity tier).
    pub spare_root_blocks: usize,
}

/// Where a range bound falls inside one node.
#[derive(Clone, Copy)]
enum Loc {
    /// Not decided at this level: inside the subtree under edge `e` (at a
    /// leaf, exactly gap `e`).
    Edge(usize),
    /// Right before element `i` (the bound key equals it).
    Before(usize),
    /// Right after element `i`.
    After(usize),
}

impl Loc {
    /// Order of positions within one node: subtree `e` spans
    /// `[4e, 4e + 2]`, element `i` sits at `4i + 3`.
    fn coord(self) -> usize {
        match self {
            Loc::Edge(e) => 4 * e + 1,
            Loc::Before(i) => 4 * i + 2,
            Loc::After(i) => 4 * i + 4,
        }
    }
}

/// Locate bound `b` in node `n` (`lower` selects lower- or upper-bound
/// meaning). Runs `Ord`; the result's indices are within `[0, len]`.
///
/// # Safety
/// `n` is a live node.
unsafe fn locate<K, V, T>(n: NodePtr, b: Bound<&T>, lower: bool) -> Loc
where
    T: ?Sized + Ord,
    K: Borrow<T>,
{
    let (key, included) = match b {
        Bound::Included(k) => (k, true),
        Bound::Excluded(k) => (k, false),
        // SAFETY: live node.
        Bound::Unbounded => {
            return Loc::Edge(if lower {
                0
            } else {
                unsafe { S::<K, V>::len(n) }
            })
        }
    };
    // SAFETY: caller.
    match unsafe { search_node::<K, V>(n, &mut |k: &K| key.cmp(k.borrow())) } {
        (false, e) => Loc::Edge(e),
        (true, i) => {
            if lower == included {
                Loc::Before(i)
            } else {
                Loc::After(i)
            }
        }
    }
}

/// Turn a located bound into a leaf edge, descending alone if needed.
///
/// # Safety
/// `n` is a live node at level `h`; `l` came from `locate(n, b, lower)`.
unsafe fn resolve<K, V, T>(
    mut n: NodePtr,
    mut h: usize,
    mut l: Loc,
    b: Bound<&T>,
    lower: bool,
) -> Edge
where
    T: ?Sized + Ord,
    K: Borrow<T>,
{
    // SAFETY: (whole body) descent through live nodes; indices from
    // `locate` are within `[0, len]`.
    unsafe {
        loop {
            match l {
                Loc::Before(i) => {
                    return prev_edge::<K, V>(Kv {
                        node: n,
                        height: h,
                        idx: i,
                    })
                }
                Loc::After(i) => {
                    return next_edge::<K, V>(Kv {
                        node: n,
                        height: h,
                        idx: i,
                    })
                }
                Loc::Edge(e) if h == 0 => return Edge { node: n, idx: e },
                Loc::Edge(e) => {
                    n = S::<K, V>::edge(n, e);
                    h -= 1;
                    l = locate::<K, V, T>(n, b, lower);
                }
            }
        }
    }
}

/// Clone the subtree under `src` (level `h`) into fresh nodes from `alloc`.
/// Returns the new root (parent unset) and its element count. On failure or
/// panic everything built so far is dropped and freed.
///
/// # Safety
/// `src` is a live node at level `h` of a valid tree.
unsafe fn clone_subtree<K: Clone, V: Clone, A: Allocator, C: Counting>(
    src: NodePtr,
    h: usize,
    alloc: &A,
) -> Result<(NodePtr, usize), AllocError> {
    /// Owns a partially built subtree: `len` and edges are kept consistent,
    /// so the dying traversal can take it apart.
    struct Partial<'a, K, V, A: Allocator, C: Counting> {
        root: NodePtr,
        h: usize,
        count: usize,
        alloc: &'a A,
        _m: PhantomData<(K, V, C)>,
    }
    impl<K, V, A: Allocator, C: Counting> Drop for Partial<'_, K, V, A, C> {
        fn drop(&mut self) {
            // SAFETY: the partial subtree is detached and consistent.
            unsafe {
                DyingRange::<K, V, C>::new(Some(self.root), self.h, self.count)
                    .drop_all(self.alloc);
            }
        }
    }

    // SAFETY: (whole body) `src` is live; new blocks are initialized before
    // use; every slot written is within capacity; `len` is raised only after
    // the slot (and its right edge) is written.
    unsafe {
        let len = S::<K, V>::len(src);
        if h == 0 {
            let cap = S::<K, V>::cap(src);
            let n: NodePtr = alloc.allocate(Plan::<K, V, C>::leaf_layout(cap))?.cast();
            S::<K, V>::init(n, cap);
            let mut g = Partial::<K, V, A, C> {
                root: n,
                h: 0,
                count: 0,
                alloc,
                _m: PhantomData,
            };
            for i in 0..len {
                let k = (*S::<K, V>::key(src, i)).clone();
                let v = (*S::<K, V>::val(src, i)).clone();
                ptr::write(S::<K, V>::key(n, i), k);
                ptr::write(S::<K, V>::val(n, i), v);
                S::<K, V>::set_len(n, i + 1);
                g.count += 1;
            }
            let count = g.count;
            mem::forget(g);
            return Ok((n, count));
        }
        let (c0, n0) = clone_subtree::<K, V, A, C>(S::<K, V>::edge(src, 0), h - 1, alloc)?;
        let first = Partial::<K, V, A, C> {
            root: c0,
            h: h - 1,
            count: n0,
            alloc,
            _m: PhantomData,
        };
        let n: NodePtr = alloc.allocate(Plan::<K, V, C>::INTERNAL_LAYOUT)?.cast();
        S::<K, V>::init(n, Plan::<K, V, C>::I_CAP);
        ptr::write(S::<K, V>::edge_ptr(n, 0), c0);
        if C::COUNTED {
            S::<K, V>::set_count(n, 0, n0);
        }
        S::<K, V>::set_parent(c0, Some(n), 0);
        mem::forget(first);
        let mut g = Partial::<K, V, A, C> {
            root: n,
            h,
            count: n0,
            alloc,
            _m: PhantomData,
        };
        for i in 0..len {
            let k = (*S::<K, V>::key(src, i)).clone();
            let v = (*S::<K, V>::val(src, i)).clone();
            let (c, cn) = clone_subtree::<K, V, A, C>(S::<K, V>::edge(src, i + 1), h - 1, alloc)?;
            ptr::write(S::<K, V>::key(n, i), k);
            ptr::write(S::<K, V>::val(n, i), v);
            ptr::write(S::<K, V>::edge_ptr(n, i + 1), c);
            if C::COUNTED {
                S::<K, V>::set_count(n, i + 1, cn);
            }
            S::<K, V>::set_parent(c, Some(n), i + 1);
            S::<K, V>::set_len(n, i + 1);
            g.count += 1 + cn;
        }
        let count = g.count;
        mem::forget(g);
        Ok((n, count))
    }
}

impl<K, V, A: Allocator + MoveStable, C: Counting> BTreeMap<K, V, A, C> {
    /// Build a map from `iter` on `alloc`. On duplicate keys the last pair
    /// wins (key and value), as in `std`.
    /// ([`Self::try_extend`] instead keeps an existing stored key and
    /// replaces only its value.)
    ///
    /// # Errors
    ///
    /// **All-or-nothing**: if a node allocation fails, everything built so
    /// far is dropped and freed and `AllocError` is returned.
    pub fn try_from_iter_in<I: IntoIterator<Item = (K, V)>>(
        iter: I,
        alloc: A,
    ) -> Result<Self, AllocError>
    where
        K: Ord,
    {
        let mut m = Self::new_in(alloc);
        // The leaf holding the largest element, while known.
        let mut last: Option<NodePtr> = None;
        for (k, v) in iter {
            // Append fast path (design §6.3): one `Ord` call against the
            // largest key, then a direct insert at the end of the last leaf.
            if let Some(leaf) = last.or_else(|| m.last_leaf()) {
                // SAFETY: the last leaf of a non-empty tree is live and
                // holds >= 1 element.
                let len = unsafe { S::<K, V>::len(leaf) };
                // `Ord::cmp`, as every search uses (not `PartialOrd`).
                if k.cmp(unsafe { &*S::<K, V>::key(leaf, len - 1) }) == Ordering::Greater {
                    // SAFETY: `(leaf, len)` is where a search for a key above
                    // the maximum ends.
                    let (n, _) = unsafe { m.insert_vacant(Some((leaf, len)), k, v) }
                        .map_err(|_| AllocError)?;
                    // An appended element never becomes a median, so it
                    // sits in the (possibly new) last leaf.
                    last = Some(n);
                    continue;
                }
            }
            m.replace_entry(k, v)?;
            last = None;
        }
        Ok(m)
    }
}

/// Nodes with at most this many keys are searched linearly (design §13.7).
const LINEAR_SEARCH_MAX: usize = 16;

/// Search for `key` among the initialized keys of `n` (linear up to
/// [`LINEAR_SEARCH_MAX`] keys, binary above). Returns
/// `(true, i)` if found at `i`, else `(false, edge)`; the index is always in
/// `[0, len]` whatever `Ord` returns.
///
/// # Safety
/// `n` is a live node.
pub(crate) unsafe fn search_node<K, V>(
    n: NodePtr,
    cmp: &mut impl FnMut(&K) -> Ordering,
) -> (bool, usize) {
    // SAFETY: keys `[0, len)` are initialized and contiguous (I3); shared
    // references to key slots only (I13).
    let keys = unsafe { core::slice::from_raw_parts(S::<K, V>::key(n, 0), S::<K, V>::len(n)) };
    if keys.len() <= LINEAR_SEARCH_MAX {
        // Short nodes: a linear scan mispredicts once, where a binary
        // search over non-trivial keys mispredicts at every step.
        for (i, k) in keys.iter().enumerate() {
            match cmp(k) {
                Ordering::Greater => {}
                Ordering::Equal => return (true, i),
                Ordering::Less => return (false, i),
            }
        }
        return (false, keys.len());
    }
    // `binary_search_by` leaves its result unspecified for an inconsistent
    // comparator, and callers index edges and slots with it: clamp, so the
    // bound above holds by construction rather than by std's implementation.
    let len = keys.len();
    match keys.binary_search_by(|k| cmp(k).reverse()) {
        Ok(i) if i < len => (true, i),
        Ok(_) => (false, len),
        Err(i) => (false, i.min(len)),
    }
}

/// `true` if `k` belongs exactly at search result `found` of the current
/// tree: equal to the element found, or strictly between the neighbours of
/// the leaf edge. Calls `Ord` at most twice.
///
/// # Safety
/// `found` is a search result for the current, unchanged tree.
unsafe fn confirms<K: Ord, V>(found: &Option<Search>, k: &K) -> bool {
    // SAFETY: caller; neighbour slots are initialized (I3).
    unsafe {
        match *found {
            None => true,
            Some(Search::Found(n, _, i)) => k.cmp(&*S::<K, V>::key(n, i)) == Ordering::Equal,
            Some(Search::GoDown(node, idx)) => {
                let e = Edge { node, idx };
                prev_kv::<K, V>(e).is_none_or(|p| p.key::<K, V>().cmp(k) == Ordering::Less)
                    && next_kv::<K, V>(e).is_none_or(|nx| k.cmp(nx.key::<K, V>()) == Ordering::Less)
            }
        }
    }
}

/// Remap leaf edge `e` across the leaf-level step of
/// [`BTreeMap::rebalance`] on adjacent leaves `left`/`right`, so it keeps
/// naming the same gap of the in-order sequence. Must be called before the
/// step, and must decide merge vs. steal exactly as `rebalance` does.
///
/// # Safety
/// `left` and `right` are adjacent live leaves.
unsafe fn remap_leaf_edge<K, V>(
    e: &mut Edge,
    left: NodePtr,
    right: NodePtr,
    right_underfull: bool,
) {
    // SAFETY: live leaves.
    let (ll, rl, cap) = unsafe {
        (
            S::<K, V>::len(left),
            S::<K, V>::len(right),
            S::<K, V>::cap(left),
        )
    };
    if ll + 1 + rl <= cap {
        // Merge: separator to `left[ll]`, `right[i]` to `left[ll + 1 + i]`.
        if e.node == right {
            *e = Edge {
                node: left,
                idx: ll + 1 + e.idx,
            };
        }
    } else if right_underfull {
        // Rotate right: `left[ll - 1]` up, separator to `right[0]`.
        if e.node == right {
            e.idx += 1;
        } else if e.node == left && e.idx == ll {
            *e = Edge {
                node: right,
                idx: 0,
            };
        }
    } else if e.node == right {
        // Rotate left: separator to `left[ll]`, `right[0]` up.
        if e.idx == 0 {
            *e = Edge {
                node: left,
                idx: ll + 1,
            };
        } else {
            e.idx -= 1;
        }
    }
}

/// `true` if `n` is on the right spine: every ancestor reaches it through
/// its last edge.
///
/// # Safety
/// `n` is a live node.
unsafe fn on_right_spine<K, V>(mut n: NodePtr) -> bool {
    // SAFETY: caller; parent links are valid (I4).
    unsafe {
        while let Some(p) = S::<K, V>::parent(n) {
            if S::<K, V>::parent_idx(n) != S::<K, V>::len(p) {
                return false;
            }
            n = p;
        }
        true
    }
}

/// Counted trees: set the count of `child` (at level `h`) in its parent to
/// its exact subtree size. No-op for the root.
///
/// # Safety
/// `child` is live at level `h` of a counted tree and its own counts are
/// exact.
#[inline]
unsafe fn fix_count<K, V>(child: NodePtr, h: usize) {
    // SAFETY: caller.
    unsafe {
        if let Some(p) = S::<K, V>::parent(child) {
            S::<K, V>::set_count(
                p,
                S::<K, V>::parent_idx(child),
                S::<K, V>::subtree_len(child, h),
            );
        }
    }
}

/// Counted trees: add (`inc`) or subtract one element along the path from
/// `n` to the root: the count of each ancestor edge above `n` changes by 1.
///
/// # Safety
/// `n` is a live node of a counted tree.
#[inline]
unsafe fn add_path<K, V, C: Counting>(mut n: NodePtr, inc: bool) {
    // SAFETY: caller; parent links are valid (I4, I5).
    unsafe {
        while let Some(p) = S::<K, V>::parent(n) {
            let i = S::<K, V>::parent_idx(n);
            let cp = S::<K, V>::count_ptr_ic(p, i, Plan::<K, V, C>::I_CAP);
            let c = *cp;
            // Exact counts (I9) never wrap: a subtree losing an element
            // held one. Catch a broken invariant here, not as a silent wrap
            // that later sends `nth` out of bounds.
            debug_assert!(inc || c > 0, "I9: count underflow at edge {i}");
            *cp = if inc { c + 1 } else { c - 1 };
            n = p;
        }
    }
}

/// Split the full leaf `left` while inserting `(k, v)` at `idx`: `left`
/// keeps `l` elements (`cap / 2`, or `cap - 1` for an append), the median is
/// returned, `right` (fresh, empty) gets the rest.
///
/// # Safety
/// `left` is a full live leaf, `right` an empty leaf of the same capacity,
/// `idx <= len(left)`.
unsafe fn split_leaf<K, V>(
    left: NodePtr,
    right: NodePtr,
    idx: usize,
    k: K,
    v: V,
    l: usize,
) -> (K, V, Side) {
    // SAFETY: (whole body) capacities and indices as in the contract.
    unsafe {
        let c = S::<K, V>::len(left);
        debug_assert!(l >= 1 && l < c);
        if idx < l {
            S::<K, V>::move_kv(left, l, right, 0, c - l);
            S::<K, V>::set_len(right, c - l);
            let mk = ptr::read(S::<K, V>::key(left, l - 1));
            let mv = ptr::read(S::<K, V>::val(left, l - 1));
            S::<K, V>::set_len(left, l - 1);
            S::<K, V>::insert_kv_fit(left, idx, k, v);
            (mk, mv, Side::Left(idx))
        } else if idx == l {
            S::<K, V>::move_kv(left, l, right, 0, c - l);
            S::<K, V>::set_len(right, c - l);
            S::<K, V>::set_len(left, l);
            (k, v, Side::Median)
        } else {
            S::<K, V>::move_kv(left, l + 1, right, 0, c - l - 1);
            S::<K, V>::set_len(right, c - l - 1);
            let mk = ptr::read(S::<K, V>::key(left, l));
            let mv = ptr::read(S::<K, V>::val(left, l));
            S::<K, V>::set_len(left, l);
            S::<K, V>::insert_kv_fit(right, idx - l - 1, k, v);
            (mk, mv, Side::Right(idx - l - 1))
        }
    }
}

/// Split the full internal node `left` while inserting key `(k, v)` at `idx`
/// with right edge `e` at `idx + 1`. Same shape as [`split_leaf`]; children
/// moved to `right` are re-linked. If `counted`, counts move with their
/// edges and `e`'s count is a placeholder 0: the caller sets the exact
/// counts of `e` and of the edge left of it.
///
/// # Safety
/// `left` is a full live internal node, `right` an empty internal node,
/// `idx <= len(left)`, `e` a live node of the level below.
#[allow(clippy::too_many_arguments)] // one call site; a struct would only rename them
unsafe fn split_internal<K, V>(
    left: NodePtr,
    right: NodePtr,
    idx: usize,
    k: K,
    v: V,
    e: NodePtr,
    counted: bool,
    l: usize,
) -> (K, V, Side) {
    // SAFETY: (whole body) capacities and indices as in the contract.
    unsafe {
        let c = S::<K, V>::len(left);
        debug_assert!(l >= 1 && l < c);
        let out = if idx < l {
            S::<K, V>::move_kv(left, l, right, 0, c - l);
            S::<K, V>::move_edges(left, l, right, 0, c - l + 1, counted);
            S::<K, V>::set_len(right, c - l);
            let mk = ptr::read(S::<K, V>::key(left, l - 1));
            let mv = ptr::read(S::<K, V>::val(left, l - 1));
            S::<K, V>::set_len(left, l - 1);
            S::<K, V>::insert_internal_fit(left, idx, k, v, e, counted, 0);
            (mk, mv, Side::Left(idx))
        } else if idx == l {
            S::<K, V>::move_kv(left, l, right, 0, c - l);
            ptr::write(S::<K, V>::edge_ptr(right, 0), e);
            if counted {
                S::<K, V>::set_count(right, 0, 0);
            }
            S::<K, V>::move_edges(left, l + 1, right, 1, c - l, counted);
            S::<K, V>::set_len(right, c - l);
            S::<K, V>::set_len(left, l);
            (k, v, Side::Median)
        } else {
            S::<K, V>::move_kv(left, l + 1, right, 0, c - l - 1);
            S::<K, V>::move_edges(left, l + 1, right, 0, c - l, counted);
            S::<K, V>::set_len(right, c - l - 1);
            let mk = ptr::read(S::<K, V>::key(left, l));
            let mv = ptr::read(S::<K, V>::val(left, l));
            S::<K, V>::set_len(left, l);
            S::<K, V>::insert_internal_fit(right, idx - l - 1, k, v, e, counted, 0);
            (mk, mv, Side::Right(idx - l - 1))
        };
        S::<K, V>::correct_children(right, 0, S::<K, V>::len(right));
        out
    }
}

impl<K, V, A: Allocator, C: Counting> Drop for BTreeMap<K, V, A, C> {
    fn drop(&mut self) {
        // Every element is dropped (and every node freed) here, before the
        // compiler drops `self.alloc` (Determ Q14).
        self.clear();
    }
}

impl<K: fmt::Debug, V: fmt::Debug, A: Allocator, C: Counting> fmt::Debug for BTreeMap<K, V, A, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K: PartialEq, V: PartialEq, A: Allocator, C: Counting> PartialEq for BTreeMap<K, V, A, C> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().zip(other.iter()).all(|(a, b)| a == b)
    }
}

impl<K: Eq, V: Eq, A: Allocator, C: Counting> Eq for BTreeMap<K, V, A, C> {}

// ------------------------------------------------------------ IntoIterator

impl<K, V, A: Allocator, C: Counting> IntoIterator for BTreeMap<K, V, A, C> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V, A, C>;

    /// Consume the map, yielding its pairs in key order. Nodes are freed as
    /// the iteration leaves them.
    fn into_iter(self) -> IntoIter<K, V, A, C> {
        let mut me = mem::ManuallyDrop::new(self);
        me.free_spares();
        let root = me.root.take();
        let dying = {
            // SAFETY: the tree is detached from `me`, which is never dropped;
            // the iterator becomes its only owner.
            unsafe { DyingRange::<K, V, C>::new(root, me.height, me.len) }
        };
        // SAFETY: `me` is never used or dropped again; its allocator moves
        // into the iterator exactly once.
        let alloc = unsafe { ptr::read(&me.alloc) };
        IntoIter::new(dying, alloc)
    }
}

impl<'a, K, V, A: Allocator, C: Counting> IntoIterator for &'a BTreeMap<K, V, A, C> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}

impl<'a, K, V, A: Allocator, C: Counting> IntoIterator for &'a mut BTreeMap<K, V, A, C> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}

// ---------------------------------------------------------- ReservedInsert

/// A map borrowed together with every node one insertion can need, from
/// [`BTreeMap::try_reserve_insert`]. Lookups and removals work as on the
/// map; [`Self::insert`] cannot fail. Unused nodes are freed on drop (or
/// go back to the spares of a [`BTreeMap::try_reserve`] in force).
///
/// **Cost:** the reservation is the worst case for any key: 1 leaf plus
/// `height + 1` internal nodes; for an empty map or a single small root leaf,
/// one root-leaf block of the first or next capacity tier. They are
/// allocated up front and mostly freed again on drop. Dropping the guard
/// also runs the best-effort root-leaf shrink its removals skipped. To move one entry to a new key,
/// [`BTreeMap::try_replace_key`] allocates only what the new position needs,
/// usually nothing. Use the guard for arbitrary remove-then-insert sequences.
///
/// The reserved blocks are not part of [`BTreeMap::heap_bytes`]; see
/// [`Self::reserved_bytes`]. Leaking the guard with `mem::forget` leaks those
/// blocks. The map itself stays valid.
pub struct ReservedInsert<'a, K, V, A: Allocator = Global, C: Counting = Plain> {
    map: &'a mut BTreeMap<K, V, A, C>,
    reserve: Reserve,
}

// SAFETY: like `&mut BTreeMap`; the reserved blocks are owned exclusively
// and are freed through the map's allocator.
unsafe impl<K: Send, V: Send, A: Allocator + Send, C: Counting> Send
    for ReservedInsert<'_, K, V, A, C>
{
}
// SAFETY: `&ReservedInsert` exposes only shared map access.
unsafe impl<K: Sync, V: Sync, A: Allocator + Sync, C: Counting> Sync
    for ReservedInsert<'_, K, V, A, C>
{
}

impl<'a, K, V, A: Allocator, C: Counting> ReservedInsert<'a, K, V, A, C> {
    fn new(map: &'a mut BTreeMap<K, V, A, C>, reserve: Reserve) -> Self {
        Self { map, reserve }
    }

    /// The map, for reading.
    pub fn map(&self) -> &BTreeMap<K, V, A, C> {
        self.map
    }

    /// Bytes held by the reservation: the sum of `class(layout)` over the
    /// reserved blocks, as [`BTreeMap::heap_bytes`] counts the tree's own.
    pub fn reserved_bytes(&self, class: impl Fn(NonZeroLayout) -> usize) -> usize {
        let (leaves, internals) = self.reserve.counts();
        let root = self
            .reserve
            .root
            .map_or(0, |(_, cap)| class(Plan::<K, V, C>::leaf_layout(cap)));
        leaves * class(Plan::<K, V, C>::LEAF_LAYOUT)
            + internals * class(Plan::<K, V, C>::INTERNAL_LAYOUT)
            + root
    }

    /// See [`BTreeMap::get`].
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.map.get(key)
    }

    /// See [`BTreeMap::get_mut`].
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.map.get_mut(key)
    }

    /// See [`BTreeMap::contains_key`].
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.map.contains_key(key)
    }

    /// See [`BTreeMap::remove`]. Removal only lowers the tree, so the
    /// reservation stays sufficient.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        let (k, v) = self.map.remove_entry_keep(key)?;
        // As in `BTreeMap::remove`: the value must not leak if `K::drop`
        // unwinds.
        drop(k);
        Some(v)
    }

    /// See [`BTreeMap::remove_entry`].
    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        self.map.remove_entry_keep(key)
    }

    /// See [`BTreeMap::pop_first`].
    pub fn pop_first(&mut self) -> Option<(K, V)> {
        self.map.pop_first_keep()
    }

    /// See [`BTreeMap::pop_last`].
    pub fn pop_last(&mut self) -> Option<(K, V)> {
        self.map.pop_last_keep()
    }

    /// Insert `value` under `key`, using the reserved nodes; **cannot
    /// fail**. Returns the previous value (the stored key is kept, as in
    /// [`BTreeMap::insert`]). Consumes the guard; leftover nodes are freed.
    pub fn insert(mut self, key: K, value: V) -> Option<V>
    where
        K: Ord,
    {
        let at = match self.map.search(&key) {
            Some(Search::Found(n, _, i)) => {
                // SAFETY: the slot is initialized.
                let old = unsafe { ptr::replace(S::<K, V>::val(n, i), value) };
                // As in `BTreeMap::insert`: the old value must not leak if
                // `K::drop` unwinds (the guard still recycles its nodes).
                drop(key);
                // The same for the guard itself: its drop runs the
                // allocator (recycling, shrink), which may unwind.
                drop(self);
                return Some(old);
            }
            Some(Search::GoDown(leaf, i)) => Some((leaf, i)),
            None => None,
        };
        // SAFETY: `at` comes from the search above. The reservation holds a
        // leaf and `h + 1` internal nodes for the height at reservation time;
        // removals since then only lowered the tree (design §6.2).
        unsafe { self.map.insert_reserved(at, key, value, &mut self.reserve) };
        None
    }
}

impl<K, V, A: Allocator, C: Counting> Drop for ReservedInsert<'_, K, V, A, C> {
    fn drop(&mut self) {
        self.map.recycle_reserve(&mut self.reserve);
        // The guard held no position; removals inside it did not shrink.
        self.map.maybe_shrink();
    }
}

impl<K: fmt::Debug, V: fmt::Debug, A: Allocator, C: Counting> fmt::Debug
    for ReservedInsert<'_, K, V, A, C>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReservedInsert")
            .field("map", &self.map)
            .finish_non_exhaustive()
    }
}

// ------------------------------------------------------------ SoftRemoval

/// An element read out of its slot **without rebalancing**, for
/// [`BTreeMap::try_replace_key`]. The tree keeps its shape, so the read can be
/// undone exactly with no allocation. One leaf may be left one element short
/// (at worst empty when it is the root). On drop: if the pair was not taken,
/// it is put back. Otherwise the deferred underflow repair runs (it never
/// allocates).
struct SoftRemoval<'a, K, V, A: Allocator, C: Counting> {
    map: &'a mut BTreeMap<K, V, A, C>,
    /// Where the element was: `(node, height, idx)`.
    node: NodePtr,
    height: usize,
    idx: usize,
    /// The leaf that lost an element (`node` itself, or the predecessor's
    /// leaf when the element was in an internal node).
    leaf: NodePtr,
    kv: Option<(K, V)>,
    /// Nodes reserved for the insertion; freed on drop if unused.
    res: Reserve,
}

impl<'a, K, V, A: Allocator, C: Counting> SoftRemoval<'a, K, V, A, C> {
    /// # Safety
    /// `(node, height, idx)` is an element of `map`'s current tree.
    unsafe fn new(
        map: &'a mut BTreeMap<K, V, A, C>,
        node: NodePtr,
        height: usize,
        idx: usize,
    ) -> Self {
        // SAFETY: (whole body) live nodes; indices follow I3/I4. This is the
        // first half of `remove_impl`, without `fix_underflow`.
        unsafe {
            let (kv, leaf) = if height == 0 {
                (S::<K, V>::remove_kv(node, idx), node)
            } else {
                let mut n = S::<K, V>::edge(node, idx);
                for _ in 1..height {
                    n = S::<K, V>::edge(n, S::<K, V>::len(n));
                }
                let (pk, pv) = S::<K, V>::remove_kv(n, S::<K, V>::len(n) - 1);
                let k = ptr::replace(S::<K, V>::key(node, idx), pk);
                let v = ptr::replace(S::<K, V>::val(node, idx), pv);
                ((k, v), n)
            };
            map.len -= 1;
            if C::COUNTED {
                add_path::<K, V, C>(leaf, false);
            }
            Self {
                map,
                node,
                height,
                idx,
                leaf,
                kv: Some(kv),
                res: Reserve::new(),
            }
        }
    }

    /// Take the pair; the removal becomes permanent.
    fn take(&mut self) -> (K, V) {
        self.kv.take().expect("taken once")
    }
}

impl<K, V, A: Allocator, C: Counting> Drop for SoftRemoval<'_, K, V, A, C> {
    fn drop(&mut self) {
        // SAFETY: (whole body) nothing but this guard touched the tree's
        // shape since `new` if the pair is still here, so the slots are as
        // `new` left them. Otherwise the tree is valid except for underflow
        // in `leaf` (insertions never free nodes, so `leaf` is live).
        self.map.recycle_reserve(&mut self.res);
        unsafe {
            if let Some((k, v)) = self.kv.take() {
                if self.height == 0 {
                    S::<K, V>::insert_kv_fit(self.node, self.idx, k, v);
                } else {
                    let pk = ptr::replace(S::<K, V>::key(self.node, self.idx), k);
                    let pv = ptr::replace(S::<K, V>::val(self.node, self.idx), v);
                    S::<K, V>::insert_kv_fit(self.leaf, S::<K, V>::len(self.leaf), pk, pv);
                }
                self.map.len += 1;
                if C::COUNTED {
                    add_path::<K, V, C>(self.leaf, true);
                }
            } else {
                self.map.fix_underflow(self.leaf, &mut None);
            }
        }
    }
}
