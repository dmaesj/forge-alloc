//! `BTreeMap`: search, transactional insert, removal, drop (design §6).

use core::borrow::Borrow;
use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
use core::mem;
use core::ptr;

use forge_alloc_core::{AllocError, Allocator, MoveStable};

use super::entry::{Entry, OccupiedEntry, VacantEntry};
use super::node::{NodePtr, Plan, Slots};
use super::{Counting, Global, InsertError, Plain};

/// An ordered map whose nodes come from the allocator `A`.
///
/// Fallible where it can allocate, infallible where it removes; see the
/// [module docs](super) for how it differs from `std`.
///
/// `C` selects the counting mode; only [`Plain`] exists today.
pub struct BTreeMap<K, V, A: Allocator = Global, C: Counting = Plain> {
    /// `None` iff `len == 0` (I1).
    root: Option<NodePtr>,
    len: usize,
    /// Internal levels above the leaves (0 when the root is a leaf).
    height: usize,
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
}

impl Reserve {
    const fn new() -> Self {
        Self {
            leaves: None,
            internals: None,
        }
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

    /// Free every node still reserved.
    pub(crate) fn release<K, V, C: Counting, A: Allocator>(&mut self, alloc: &A) {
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

    /// Guard an existing reservation.
    pub(crate) fn wrap(alloc: &'a A, reserve: Reserve) -> Self {
        Self {
            reserve,
            alloc,
            _m: PhantomData,
        }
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

    /// `true` if the map holds no element (it then owns no node).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Remove every element and free every node. The map keeps its
    /// allocator.
    pub fn clear(&mut self) {
        let root = self.root.take();
        let height = mem::replace(&mut self.height, 0);
        let len = mem::replace(&mut self.len, 0);
        if let Some(root) = root {
            // SAFETY: the tree was detached above, so its nodes are dropped
            // and freed exactly once, through the allocator that issued them.
            unsafe { drop_tree::<K, V, A, C>(root, height, len, &self.alloc) };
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
        let mut node = self.root?;
        let mut height = self.height;
        loop {
            // SAFETY: `node` is live; slots `[0, len)` are initialized (I3).
            let (found, idx) = unsafe { search_node::<K, V, Q>(node, key) };
            if found {
                return Some(Search::Found(node, height, idx));
            }
            if height == 0 {
                return Some(Search::GoDown(node, idx));
            }
            // SAFETY: internal node, `idx <= len` (I4).
            node = unsafe { S::<K, V>::edge(node, idx) };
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
                return Ok(Some(unsafe { ptr::replace(S::<K, V>::val(n, i), value) }));
            }
            Some(Search::GoDown(leaf, i)) => Some((leaf, i)),
            None => None,
        };
        match self.reserve_for(at) {
            Ok(mut res) => {
                // SAFETY: `at` came from the search above with no mutation
                // since; `res` holds exactly the nodes this insert needs.
                unsafe { self.insert_reserved(at, key, value, &mut res) };
                res.release::<K, V, C, A>(&self.alloc);
                Ok(None)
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
        if let Some(Search::Found(n, _, i)) = self.search(&key) {
            // SAFETY: the slot is initialized; the old pair is returned.
            return Ok(Some(unsafe {
                (
                    ptr::replace(S::<K, V>::key(n, i), key),
                    ptr::replace(S::<K, V>::val(n, i), value),
                )
            }));
        }
        self.insert(key, value).map(|_| None)
    }

    /// Allocate exactly the nodes an insertion at leaf edge `at` needs
    /// (design §6.2): none if the leaf has room; otherwise one leaf, one
    /// internal node per consecutive full ancestor, and one more internal
    /// node if the split chain reaches the root. An empty tree needs one
    /// leaf. On failure every node already obtained is freed and the tree
    /// is untouched. Reads headers only; runs no user code.
    pub(crate) fn reserve_for(&self, at: Option<(NodePtr, usize)>) -> Result<Reserve, AllocError> {
        let mut guard = ReserveGuard::<K, V, A, C>::new(&self.alloc);
        match at {
            None => guard.add_leaf()?,
            Some((leaf, _)) => {
                // SAFETY: `leaf` and its ancestors are live nodes (I4, I5).
                unsafe {
                    if S::<K, V>::len(leaf) == S::<K, V>::cap(leaf) {
                        guard.add_leaf()?;
                        let mut n = leaf;
                        loop {
                            match S::<K, V>::parent(n) {
                                None => {
                                    guard.add_internal()?;
                                    break;
                                }
                                Some(p) => {
                                    if S::<K, V>::len(p) < Plan::<K, V, C>::I_CAP {
                                        break;
                                    }
                                    guard.add_internal()?;
                                    n = p;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(guard.into_inner())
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
        let (leaf, idx) = match at {
            Some(x) => x,
            None => {
                let root = res.take_leaf::<K, V, C>();
                self.root = Some(root);
                self.height = 0;
                (root, 0)
            }
        };
        self.len += 1;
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
                        Some(e) => S::<K, V>::insert_internal_fit(node, idx, k, v, e),
                    }
                    return pos.unwrap_or((node, idx));
                }
                let (right, mk, mv, side) = match edge {
                    None => {
                        let right = res.take_leaf::<K, V, C>();
                        let (mk, mv, side) = split_leaf::<K, V>(node, right, idx, k, v);
                        (right, mk, mv, side)
                    }
                    Some(e) => {
                        let right = res.take_internal::<K, V, C>();
                        let (mk, mv, side) = split_internal::<K, V>(node, right, idx, k, v, e);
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
        self.remove_entry(key).map(|(_, v)| v)
    }

    /// Remove `key`, returning the stored key and its value.
    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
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
        let leaf = self.first_leaf()?;
        // SAFETY: a leaf of a non-empty tree holds >= 1 element.
        Some(unsafe { self.remove_at(leaf, 0, 0) })
    }

    /// Remove and return the largest element.
    pub fn pop_last(&mut self) -> Option<(K, V)> {
        let leaf = self.last_leaf()?;
        // SAFETY: as in `pop_first`.
        Some(unsafe { self.remove_at(leaf, 0, S::<K, V>::len(leaf) - 1) })
    }

    /// Remove the element at `(node, height, idx)` (design §6.4). Never
    /// allocates and runs no user code.
    ///
    /// # Safety
    /// The slot exists in the current tree and `height` is `node`'s level.
    pub(crate) unsafe fn remove_at(&mut self, node: NodePtr, height: usize, idx: usize) -> (K, V) {
        // SAFETY: (whole body) every node touched is live; indices follow I3/I4.
        unsafe {
            let (kv, leaf) = if height == 0 {
                (S::<K, V>::remove_kv(node, idx), node)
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
                ((k, v), n)
            };
            self.len -= 1;
            self.fix_underflow(leaf);
            kv
        }
    }

    /// Restore I6 upward from `node` (a leaf) after a removal: merge or steal
    /// with a sibling, collapse an empty root. Only moves data between
    /// existing nodes and frees nodes; works for any `len < MIN`, including 0.
    unsafe fn fix_underflow(&mut self, leaf: NodePtr) {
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
                let merged = if pidx > 0 {
                    let left = S::<K, V>::edge(p, pidx - 1);
                    self.rebalance(p, pidx - 1, left, node, h, true)
                } else {
                    let right = S::<K, V>::edge(p, 1);
                    self.rebalance(p, 0, node, right, h, false)
                };
                if !merged {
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
            if ll + 1 + rl <= S::<K, V>::cap(left) {
                let (sk, sv) = S::<K, V>::remove_internal_kv_right_edge(p, sep);
                ptr::write(S::<K, V>::key(left, ll), sk);
                ptr::write(S::<K, V>::val(left, ll), sv);
                S::<K, V>::move_kv(right, 0, left, ll + 1, rl);
                if h > 0 {
                    S::<K, V>::move_edges(right, 0, left, ll + 1, rl + 1);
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
                if h > 0 {
                    S::<K, V>::move_edges(right, 0, right, 1, rl + 1);
                    ptr::write(S::<K, V>::edge_ptr(right, 0), S::<K, V>::edge(left, ll));
                    S::<K, V>::correct_children(right, 0, rl + 1);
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
                if h > 0 {
                    ptr::write(S::<K, V>::edge_ptr(left, ll + 1), S::<K, V>::edge(right, 0));
                    S::<K, V>::move_edges(right, 1, right, 0, rl);
                    S::<K, V>::correct_children(left, ll + 1, ll + 1);
                    S::<K, V>::correct_children(right, 0, rl - 1);
                }
                S::<K, V>::set_len(left, ll + 1);
                S::<K, V>::set_len(right, rl - 1);
                false
            }
        }
    }

    unsafe fn free_leaf(&self, n: NodePtr) {
        // SAFETY: caller: `n` is a leaf of this tree, no longer referenced;
        // its layout follows from its recorded capacity (I10).
        unsafe {
            let layout = Plan::<K, V, C>::leaf_layout(S::<K, V>::cap(n));
            self.alloc.deallocate(n.cast(), layout);
        }
    }

    unsafe fn free_internal(&self, n: NodePtr) {
        // SAFETY: caller: `n` is an internal node of this tree, no longer
        // referenced (I10).
        unsafe {
            self.alloc
                .deallocate(n.cast(), Plan::<K, V, C>::INTERNAL_LAYOUT)
        };
    }

    /// In-order walk over `(&K, &V)` (the public iterators arrive in B-3).
    pub(crate) fn walk(&self) -> Walk<'_, K, V> {
        Walk {
            front: self.first_leaf().map(|n| (n, 0)),
            remaining: self.len,
            _m: PhantomData,
        }
    }

    #[cfg(test)]
    pub(crate) fn raw_parts(&self) -> (Option<NodePtr>, usize) {
        (self.root, self.height)
    }
}

/// Binary search of `key` among the initialized keys of `n`. Returns
/// `(true, i)` if found at `i`, else `(false, edge)`; the index is always in
/// `[0, len]` whatever `Ord` returns.
///
/// # Safety
/// `n` is a live node.
unsafe fn search_node<K, V, Q>(n: NodePtr, key: &Q) -> (bool, usize)
where
    K: Borrow<Q>,
    Q: ?Sized + Ord,
{
    let (mut lo, mut hi) = (0usize, unsafe { S::<K, V>::len(n) });
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // SAFETY: `mid < len`, the slot is initialized (I3); a shared
        // reference to one key slot (I13).
        let k = unsafe { &*S::<K, V>::key(n, mid) };
        match key.cmp(k.borrow()) {
            Ordering::Less => hi = mid,
            Ordering::Greater => lo = mid + 1,
            Ordering::Equal => return (true, mid),
        }
    }
    (false, lo)
}

/// Split the full leaf `left` while inserting `(k, v)` at `idx`: `left`
/// keeps `cap / 2` elements, the median is returned, `right` (fresh, empty)
/// gets the rest.
///
/// # Safety
/// `left` is a full live leaf, `right` an empty leaf of the same capacity,
/// `idx <= len(left)`.
unsafe fn split_leaf<K, V>(left: NodePtr, right: NodePtr, idx: usize, k: K, v: V) -> (K, V, Side) {
    // SAFETY: (whole body) capacities and indices as in the contract.
    unsafe {
        let c = S::<K, V>::len(left);
        let l = c / 2;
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
/// moved to `right` are re-linked.
///
/// # Safety
/// `left` is a full live internal node, `right` an empty internal node,
/// `idx <= len(left)`, `e` a live node of the level below.
unsafe fn split_internal<K, V>(
    left: NodePtr,
    right: NodePtr,
    idx: usize,
    k: K,
    v: V,
    e: NodePtr,
) -> (K, V, Side) {
    // SAFETY: (whole body) capacities and indices as in the contract.
    unsafe {
        let c = S::<K, V>::len(left);
        let l = c / 2;
        let out = if idx < l {
            S::<K, V>::move_kv(left, l, right, 0, c - l);
            S::<K, V>::move_edges(left, l, right, 0, c - l + 1);
            S::<K, V>::set_len(right, c - l);
            let mk = ptr::read(S::<K, V>::key(left, l - 1));
            let mv = ptr::read(S::<K, V>::val(left, l - 1));
            S::<K, V>::set_len(left, l - 1);
            S::<K, V>::insert_internal_fit(left, idx, k, v, e);
            (mk, mv, Side::Left(idx))
        } else if idx == l {
            S::<K, V>::move_kv(left, l, right, 0, c - l);
            ptr::write(S::<K, V>::edge_ptr(right, 0), e);
            S::<K, V>::move_edges(left, l + 1, right, 1, c - l);
            S::<K, V>::set_len(right, c - l);
            S::<K, V>::set_len(left, l);
            (k, v, Side::Median)
        } else {
            S::<K, V>::move_kv(left, l + 1, right, 0, c - l - 1);
            S::<K, V>::move_edges(left, l + 1, right, 0, c - l);
            S::<K, V>::set_len(right, c - l - 1);
            let mk = ptr::read(S::<K, V>::key(left, l));
            let mv = ptr::read(S::<K, V>::val(left, l));
            S::<K, V>::set_len(left, l);
            S::<K, V>::insert_internal_fit(right, idx - l - 1, k, v, e);
            (mk, mv, Side::Right(idx - l - 1))
        };
        S::<K, V>::correct_children(right, 0, S::<K, V>::len(right));
        out
    }
}

// -------------------------------------------------------------------- walk

/// Forward in-order walk from a leaf edge. Crate-private until the public
/// iterators (B-3).
pub(crate) struct Walk<'a, K, V> {
    /// Current leaf edge `(leaf, idx)`.
    front: Option<(NodePtr, usize)>,
    remaining: usize,
    _m: PhantomData<&'a (K, V)>,
}

impl<'a, K, V> Iterator for Walk<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let (mut node, mut idx) = self.front?;
        let mut h = 0usize;
        // SAFETY: `remaining > 0`, so an element follows the front edge; the
        // ascent stops below the root (I4/I5); slots read are initialized.
        unsafe {
            while idx >= S::<K, V>::len(node) {
                idx = S::<K, V>::parent_idx(node);
                node = S::<K, V>::parent(node)?;
                h += 1;
            }
            let kv = (&*S::<K, V>::key(node, idx), &*S::<K, V>::val(node, idx));
            if h == 0 {
                self.front = Some((node, idx + 1));
            } else {
                let mut n = S::<K, V>::edge(node, idx + 1);
                for _ in 1..h {
                    n = S::<K, V>::edge(n, 0);
                }
                self.front = Some((n, 0));
            }
            self.remaining -= 1;
            Some(kv)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

// -------------------------------------------------------------------- drop

/// Drop every element of a detached tree and free every node, in order.
/// Continues after a panicking element `Drop` (a second panic aborts).
///
/// # Safety
/// `(root, height, len)` describe a whole tree allocated by `alloc` that
/// nothing else references.
unsafe fn drop_tree<K, V, A: Allocator, C: Counting>(
    root: NodePtr,
    height: usize,
    len: usize,
    alloc: &A,
) {
    struct Dying<'a, K, V, A: Allocator, C: Counting> {
        front: NodePtr,
        idx: usize,
        remaining: usize,
        alloc: &'a A,
        _m: PhantomData<(K, V, C)>,
    }

    impl<K, V, A: Allocator, C: Counting> Dying<'_, K, V, A, C> {
        unsafe fn free(&self, n: NodePtr, h: usize) {
            // SAFETY: caller: `n` is a node of the dying tree at level `h`
            // whose elements are all moved out.
            unsafe {
                let layout = if h == 0 {
                    Plan::<K, V, C>::leaf_layout(S::<K, V>::cap(n))
                } else {
                    Plan::<K, V, C>::INTERNAL_LAYOUT
                };
                self.alloc.deallocate(n.cast(), layout);
            }
        }

        /// Read out the next element, freeing every node the front leaves.
        fn next(&mut self) -> Option<(K, V)> {
            if self.remaining == 0 {
                return None;
            }
            let (mut node, mut idx, mut h) = (self.front, self.idx, 0usize);
            // SAFETY: `remaining > 0`, so an element follows; a node is freed
            // only once the front has consumed all of its elements, and its
            // parent link is read before the free.
            unsafe {
                while idx >= S::<K, V>::len(node) {
                    let parent = S::<K, V>::parent(node)?;
                    idx = S::<K, V>::parent_idx(node);
                    self.free(node, h);
                    node = parent;
                    h += 1;
                }
                let k = ptr::read(S::<K, V>::key(node, idx));
                let v = ptr::read(S::<K, V>::val(node, idx));
                if h == 0 {
                    self.idx = idx + 1;
                    self.front = node;
                } else {
                    let mut n = S::<K, V>::edge(node, idx + 1);
                    for _ in 1..h {
                        n = S::<K, V>::edge(n, 0);
                    }
                    self.front = n;
                    self.idx = 0;
                }
                self.remaining -= 1;
                Some((k, v))
            }
        }

        /// Free the front leaf and its ancestors (all that is left once
        /// every element was read).
        fn finish(&mut self) {
            let mut node = Some(self.front);
            let mut h = 0usize;
            while let Some(n) = node {
                // SAFETY: after the last element the remaining nodes are
                // exactly the front leaf's ancestor chain; each freed once.
                unsafe {
                    node = S::<K, V>::parent(n);
                    self.free(n, h);
                }
                h += 1;
            }
        }
    }

    impl<K, V, A: Allocator, C: Counting> Drop for Dying<'_, K, V, A, C> {
        fn drop(&mut self) {
            // Reached normally or while unwinding from a panicking element
            // `Drop`: drop the rest, then free what is left.
            while let Some(kv) = self.next() {
                drop(kv);
            }
            self.finish();
        }
    }

    let mut leaf = root;
    for _ in 0..height {
        // SAFETY: caller: live internal nodes; edge 0 exists.
        leaf = unsafe { S::<K, V>::edge(leaf, 0) };
    }
    let mut dying = Dying::<K, V, A, C> {
        front: leaf,
        idx: 0,
        remaining: len,
        alloc,
        _m: PhantomData,
    };
    while let Some(kv) = dying.next() {
        drop(kv);
    }
    // `dying` drops here: `finish` frees the remaining spine.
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
        f.debug_map().entries(self.walk()).finish()
    }
}

impl<K: PartialEq, V: PartialEq, A: Allocator, C: Counting> PartialEq for BTreeMap<K, V, A, C> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.walk().zip(other.walk()).all(|(a, b)| a == b)
    }
}

impl<K: Eq, V: Eq, A: Allocator, C: Counting> Eq for BTreeMap<K, V, A, C> {}
