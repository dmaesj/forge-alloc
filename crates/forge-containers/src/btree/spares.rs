//! Bulk reservation (design §14): spare nodes held inside the tree so that a
//! batch of insertions can be made infallible up front.
//!
//! The pool is typed by node kind: full leaves, internal nodes, and at most
//! one root-leaf block per small capacity tier. Spares are taken before any
//! allocation. While the pool is *armed* (a target is set), nodes the tree
//! frees go back to it up to the target, which makes the guarantee hold
//! across interleaved removals (design §14.3, §14.4).

use core::mem::{align_of, size_of};
use core::ptr::{self, NonNull};

use forge_alloc_core::{AllocError, Allocator, NonZeroLayout};

use super::{BTreeMap, Reserve, ReserveGuard, S};
use crate::btree::node::{NodePtr, Plan, MAX_TIERS};
use crate::btree::Counting;

/// The spare nodes of one tree and the reservation targets. Lives in one
/// block from the tree's allocator, present exactly while a reservation is
/// armed, so a tree without one pays a single word.
struct Pool {
    /// Full-capacity leaf blocks, chained through their first word.
    leaves: Option<NodePtr>,
    n_leaves: usize,
    /// Keep freed leaves while `n_leaves < t_leaves`.
    t_leaves: usize,
    /// Internal-node blocks, chained the same way.
    internals: Option<NodePtr>,
    n_internals: usize,
    t_internals: usize,
    /// One root-leaf block per small tier, indexed like `Plan::TIERS`.
    tiers: [Option<NodePtr>; MAX_TIERS],
    /// Tiers whose slot is kept filled (bit `i` = `TIERS[i]`).
    mask: u32,
}

impl Pool {
    const EMPTY: Self = Self {
        leaves: None,
        n_leaves: 0,
        t_leaves: 0,
        internals: None,
        n_internals: 0,
        t_internals: 0,
        tiers: [None; MAX_TIERS],
        mask: 0,
    };

    const LAYOUT: NonZeroLayout =
        match NonZeroLayout::from_size_align(size_of::<Self>(), align_of::<Self>()) {
            Ok(l) => l,
            Err(_) => panic!("pool layout"),
        };

    fn tier_blocks(&self) -> usize {
        self.tiers.iter().filter(|t| t.is_some()).count()
    }

    /// `true` if the pool holds a block for every tier in `mask`.
    fn holds_tiers(&self, mask: u32) -> bool {
        (0..MAX_TIERS).all(|i| mask & (1 << i) == 0 || self.tiers[i].is_some())
    }
}

/// A tree's reservation: `None`, or the pool block (design §14.2).
pub(crate) struct Spares(Option<NonNull<Pool>>);

impl Spares {
    pub(crate) const fn new() -> Self {
        Self(None)
    }

    /// `true` while a reservation is in force: freed nodes are recycled and
    /// the root leaf does not shrink.
    pub(crate) fn armed(&self) -> bool {
        self.0.is_some()
    }

    fn get(&self) -> Option<&Pool> {
        // SAFETY: the pool block is owned by this tree and initialized.
        self.0.map(|p| unsafe { &*p.as_ptr() })
    }

    fn get_mut(&mut self) -> Option<&mut Pool> {
        // SAFETY: as above; `&mut self` is exclusive.
        self.0.map(|p| unsafe { &mut *p.as_ptr() })
    }
}

/// Spare-node demand of `n` insertions (design §14.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Need {
    pub(crate) leaves: usize,
    pub(crate) internals: usize,
    /// Tiers (bit `i` = `TIERS[i]`) whose block must be held.
    pub(crate) mask: u32,
}

/// `min(a, b, c)` for the per-level bound.
#[inline(always)]
fn min3<T: Ord>(a: T, b: T, c: T) -> T {
    a.min(b).min(c)
}

/// The largest `len + n` for which [`level_bounds`] may run in `u64`
/// (design §18.1): every intermediate of [`level_bounds_narrow`] then fits.
/// With `D = max(l_cap - l_min, i_cap - i_min, 3)`, the gap count
/// `g = len + n + 1` must satisfy `g <= u64::MAX / D`.
#[inline(always)]
pub(crate) const fn narrow_max(
    (l_cap, l_min): (usize, usize),
    (i_cap, i_min): (usize, usize),
) -> u64 {
    let (dl, di) = ((l_cap - l_min) as u64, (i_cap - i_min) as u64);
    let d = if dl > di { dl } else { di };
    let d = if d > 3 { d } else { 3 };
    u64::MAX / d - 1
}

/// Net node growth bound per level for `n` insertions into any tree with at
/// most `len + n` elements (design §14.3): leaves, then the internal levels'
/// sum. Pure arithmetic, O(height).
///
/// Bit-identical to [`level_bounds_wide`], the `u128` definition, for all
/// inputs with `1 <= min < cap <= u32::MAX` on both levels. `len + n` up to
/// [`narrow_max`] runs in `u64` (design §18.1); inlined with the `Plan`
/// constants, every divisor is a compile-time constant, so the divisions
/// become multiplies and shifts. Larger requests take the `u128` path.
#[inline(always)]
pub(crate) fn level_bounds(
    len: usize,
    n: usize,
    leaf: (usize, usize),
    internal: (usize, usize),
) -> (usize, usize) {
    match len.checked_add(n).map(u64::try_from) {
        Some(Ok(big)) if big <= narrow_max(leaf, internal) => {
            level_bounds_narrow(big, n as u64, leaf, internal)
        }
        _ => level_bounds_wide(len, n, leaf, internal),
    }
}

/// [`level_bounds`] in `u64`, for `big = len + n <= narrow_max(..)`.
/// The same formulas as [`level_bounds_wide`]; no intermediate overflows
/// (design §18.1), so each result is the same integer.
#[inline(always)]
pub(crate) fn level_bounds_narrow(
    big: u64,
    n: u64,
    (l_cap, l_min): (usize, usize),
    (i_cap, i_min): (usize, usize),
) -> (usize, usize) {
    let (lc, lm, ic, im) = (l_cap as u64, l_min as u64, i_cap as u64, i_min as u64);
    let gaps = big + 1;
    let fmax0 = (gaps + lm) / (lm + 1);
    let xmax0 = gaps * (lc - lm) / (lc + 1);
    let b0 = min3(n, fmax0, (xmax0 + n + lm) / (lm + 1));
    let mut internals: u64 = 0;
    let mut fprev = fmax0;
    loop {
        let fmax = (fprev + im - 1) / (im + 1);
        if fmax == 0 {
            break;
        }
        let xmax = fprev * (ic - im) / (ic + 1);
        internals += min3(n, fmax, (xmax + n + im - 1) / (im + 1));
        fprev = fmax;
    }
    let clamp = |x: u64| usize::try_from(x).unwrap_or(usize::MAX);
    (clamp(b0), clamp(internals))
}

/// The `u128` definition of [`level_bounds`] (design §14.3): never
/// overflows, since `len + n < 2^65` and the caps are below `2^32`. The
/// reference for the equivalence tests, and the fallback for requests past
/// [`narrow_max`] (which no allocator could satisfy anyway).
#[cold]
#[inline(never)]
pub(crate) fn level_bounds_wide(
    len: usize,
    n: usize,
    (l_cap, l_min): (usize, usize),
    (i_cap, i_min): (usize, usize),
) -> (usize, usize) {
    let n = n as u128;
    let big = len as u128 + n;
    let (lc, lm, ic, im) = (l_cap as u128, l_min as u128, i_cap as u128, i_min as u128);
    // Level 0: gaps F_-1 = L + 1; the leaf level allows the soft-removal
    // slack (no `+1` in the fill invariant, d_0 = 0).
    let gaps = big + 1;
    let fmax0 = (gaps + lm) / (lm + 1);
    let xmax0 = gaps * (lc - lm) / (lc + 1);
    let b0 = min3(n, fmax0, (xmax0 + n + lm) / (lm + 1));
    let mut internals: u128 = 0;
    let mut fprev = fmax0;
    loop {
        let fmax = (fprev + im - 1) / (im + 1);
        if fmax == 0 {
            break;
        }
        let xmax = fprev * (ic - im) / (ic + 1);
        internals += min3(n, fmax, (xmax + n + im - 1) / (im + 1));
        fprev = fmax;
    }
    let clamp = |x: u128| usize::try_from(x).unwrap_or(usize::MAX);
    (clamp(b0), clamp(internals))
}

impl<K, V, A: Allocator, C: Counting> BTreeMap<K, V, A, C> {
    /// Index of small tier `cap` in `Plan::TIERS` (`None` for `L_CAP`).
    fn tier_index(cap: usize) -> Option<usize> {
        let (t, nt) = Plan::<K, V, C>::TIERS;
        t[..nt]
            .iter()
            .position(|&c| c == cap)
            .filter(|_| cap < Plan::<K, V, C>::L_CAP)
    }

    /// The spares `n` more insertions need from the current tree.
    #[inline]
    pub(crate) fn spare_need(&self, n: usize) -> Need {
        if n == 0 {
            return Need {
                leaves: 0,
                internals: 0,
                mask: 0,
            };
        }
        let (b0, internals) = level_bounds(
            self.len,
            n,
            (Plan::<K, V, C>::L_CAP, Plan::<K, V, C>::L_MIN),
            (Plan::<K, V, C>::I_CAP, Plan::<K, V, C>::I_MIN),
        );
        // Tier blocks: only while the root is absent or a small leaf.
        let small_cap = match self.root {
            None => Some(0),
            // SAFETY: the root is live.
            Some(r) if self.height == 0 => {
                let c = unsafe { S::<K, V>::cap(r) };
                (c < Plan::<K, V, C>::L_CAP).then_some(c)
            }
            Some(_) => None,
        };
        // `+ 1`: turning a small root into a full leaf takes a leaf block
        // without adding a node. A small root can exist during the batch only
        // if it exists now or a tier spare can become one (design §14.3;
        // shrink is off while armed, and an empty armed tree always has a
        // spare leaf or tier block for its first root).
        let tier_spares = self.spares.get().is_some_and(|p| p.mask != 0);
        let leaves = b0.saturating_add(usize::from(small_cap.is_some() || tier_spares));
        let mut mask = 0u32;
        if let Some(c) = small_cap {
            let (t, nt) = Plan::<K, V, C>::TIERS;
            let reach = self.len.saturating_add(n);
            for i in 0..nt {
                if t[i] >= Plan::<K, V, C>::L_CAP || t[i] <= c {
                    continue;
                }
                // Growth into `t[i]` happens when `len` reaches the tier
                // below it (0 for the first root).
                let below = if i == 0 { 0 } else { t[i - 1] };
                if below < reach {
                    mask |= 1 << i;
                }
            }
        }
        Need {
            leaves,
            internals,
            mask,
        }
    }

    /// Reserve spare nodes so that the next `additional` insertions cannot
    /// fail for lack of memory (design §14).
    ///
    /// "Insertions" are `insert`, the entry API's inserting calls,
    /// [`Self::try_replace_key`], each pair of [`Self::try_extend`], and the
    /// insertion of a [`Self::try_reserve_insert`] guard (the guard itself
    /// is not covered: it reserves the worst case for any key and may
    /// allocate). Removals and lookups may be interleaved freely;
    /// [`Self::clear`] is the exception: it frees the spares and ends the
    /// reservation. The spares cover small root-leaf growth, leaf and
    /// internal splits and height growth.
    ///
    /// **Ensure at least, idempotent:** the call makes sure the spares cover
    /// `additional` further insertions from the tree as it is now, and
    /// allocates only what is missing. Calling it twice in a row allocates
    /// nothing the second time; `try_reserve(a)` then `try_reserve(b)`
    /// covers `max(a, b)`. It never frees spares; `try_reserve(0)` does
    /// nothing. Inserting a key that is already present replaces the value
    /// and uses no spare (it still counts as one of the `additional` calls).
    /// A covered call that unwinds (a panic in `Ord`, a value closure,
    /// `Default`, `new_cmp`, the re-key closure or a key or value `Drop`)
    /// also counts as one: it inserts at most one element, every spare it
    /// took goes back to the pool, and the map stays valid, so the rest of
    /// the `additional` calls stay covered.
    ///
    /// **Cost:** O(height) plus one allocation per missing spare. The
    /// spares are a worst case for any keys: up to `additional` leaves, fewer
    /// internal nodes per level as the levels narrow, and never more nodes
    /// per level than a minimum-fill tree of `len + additional` elements has
    /// (design §14.3, §14.6). A call the spares already cover allocates
    /// nothing and costs a few multiplies per level (design §18), so a
    /// standing `try_reserve(1)` may be re-armed after every write.
    /// While spares are held, nodes freed by removals are kept as spares (up
    /// to the reserved count) and the root leaf does not shrink; call
    /// [`Self::release_reserve`] once the batch is done. Spares count in
    /// [`Self::heap_bytes`] and [`Self::node_usage`].
    ///
    /// ```
    /// use forge_containers::BTreeMap;
    ///
    /// let mut m = BTreeMap::new();
    /// m.try_reserve(3)?;
    /// for k in [3, 1, 2] {
    ///     m.insert(k, ()).expect("reserved"); // cannot fail for memory
    /// }
    /// m.release_reserve();
    /// assert_eq!(m.node_usage().spare_leaves, 0);
    /// # Ok::<(), forge_containers::btree::AllocError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `AllocError` if a spare cannot be allocated. The blocks this call
    /// allocated are freed; the spares held before the call are kept,
    /// unchanged and still counted, and the guarantees they gave still hold.
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AllocError> {
        if additional == 0 {
            return Ok(());
        }
        let need = self.spare_need(additional);
        // Already covered (the standing-reservation case, design §18.2):
        // the commit in `reserve_missing` would change nothing, since the
        // targets are never below the counts and every held tier block
        // already has its mask bit.
        if let Some(cur) = self.spares.get() {
            if cur.n_leaves >= need.leaves
                && cur.n_internals >= need.internals
                && (need.mask == 0 || cur.holds_tiers(need.mask))
            {
                debug_assert!(cur.t_leaves >= cur.n_leaves && cur.t_internals >= cur.n_internals);
                debug_assert!(
                    (0..MAX_TIERS).all(|i| cur.tiers[i].is_none() || cur.mask & (1 << i) != 0)
                );
                return Ok(());
            }
        }
        self.reserve_missing(need)
    }

    /// The allocating part of [`Self::try_reserve`]: allocate what the pool
    /// lacks for `need`, then commit it. Out of line, so the covered case
    /// stays a short leaf function.
    #[inline(never)]
    fn reserve_missing(&mut self, need: Need) -> Result<(), AllocError> {
        let empty = Pool::EMPTY;
        let cur = self.spares.get().unwrap_or(&empty);
        let add_l = need.leaves.saturating_sub(cur.n_leaves);
        let add_i = need.internals.saturating_sub(cur.n_internals);
        let mut add_t = 0u32;
        for (i, slot) in cur.tiers.iter().enumerate() {
            if need.mask & (1 << i) != 0 && slot.is_none() {
                add_t |= 1 << i;
            }
        }
        // A request no allocator could satisfy fails before allocating.
        let bytes = |count: usize, l: NonZeroLayout| count.checked_mul(l.size().get());
        let leaf_bytes = bytes(add_l, Plan::<K, V, C>::LEAF_LAYOUT).ok_or(AllocError)?;
        let int_bytes = bytes(add_i, Plan::<K, V, C>::INTERNAL_LAYOUT).ok_or(AllocError)?;
        if leaf_bytes
            .checked_add(int_bytes)
            .is_none_or(|b| b > isize::MAX as usize)
        {
            return Err(AllocError);
        }
        // Allocate everything missing first; on failure the guards free it
        // and the existing pool is untouched.
        let mut guard = ReserveGuard::<K, V, A, C>::new(&self.alloc);
        for _ in 0..add_l {
            guard.add_leaf()?;
        }
        for _ in 0..add_i {
            guard.add_internal()?;
        }
        let mut fresh = FreshGuard::<K, V, A, C> {
            tiers: [None; MAX_TIERS],
            pool: None,
            alloc: &self.alloc,
            _m: core::marker::PhantomData,
        };
        let (t, _) = Plan::<K, V, C>::TIERS;
        for i in 0..MAX_TIERS {
            if add_t & (1 << i) != 0 {
                let b = self.alloc.allocate(Plan::<K, V, C>::leaf_layout(t[i]))?;
                fresh.tiers[i] = Some(b.cast());
            }
        }
        if self.spares.0.is_none() {
            fresh.pool = Some(self.alloc.allocate(Pool::LAYOUT)?.cast());
        }
        // Commit: nothing below can fail.
        let tiers = core::mem::replace(&mut fresh.tiers, [None; MAX_TIERS]);
        let new_pool = fresh.pool.take();
        drop(fresh);
        let mut res = guard.into_inner();
        if let Some(p) = new_pool {
            // SAFETY: a fresh block of `Pool::LAYOUT`.
            unsafe { ptr::write(p.as_ptr(), Pool::EMPTY) };
            self.spares.0 = Some(p);
        }
        let sp = self.spares.get_mut().expect("pool present");
        while res.leaves.is_some() {
            let n = Reserve::pop(&mut res.leaves);
            Reserve::push(&mut sp.leaves, n);
            sp.n_leaves += 1;
        }
        while res.internals.is_some() {
            let n = Reserve::pop(&mut res.internals);
            Reserve::push(&mut sp.internals, n);
            sp.n_internals += 1;
        }
        debug_assert!(res.is_empty());
        for (i, b) in tiers.into_iter().enumerate() {
            if b.is_some() {
                sp.tiers[i] = b;
            }
        }
        // Targets: never below the pool (design §14.3: the pool is at its
        // target right after this call, or the earlier target was higher).
        sp.t_leaves = sp.t_leaves.max(sp.n_leaves);
        sp.t_internals = sp.t_internals.max(sp.n_internals);
        for i in 0..MAX_TIERS {
            if sp.tiers[i].is_some() {
                sp.mask |= 1 << i;
            }
        }
        Ok(())
    }

    /// Free every spare node and end the reservation: freed nodes are no
    /// longer kept, and the root leaf may shrink again (this call runs the
    /// best-effort shrink the reservation suppressed).
    pub fn release_reserve(&mut self) {
        self.free_spares();
        self.maybe_shrink();
    }

    /// Free every spare and clear the targets. Never allocates.
    pub(crate) fn free_spares(&mut self) {
        let Some(p) = self.spares.0.take() else {
            return;
        };
        // SAFETY: the pool block is ours and initialized; it is freed below
        // and no longer reachable from `self.spares`.
        let sp = unsafe { &mut *p.as_ptr() };
        while sp.leaves.is_some() {
            let n = Reserve::pop(&mut sp.leaves);
            // SAFETY: a spare leaf was allocated with the full-leaf layout.
            unsafe {
                self.alloc
                    .deallocate(n.cast(), Plan::<K, V, C>::LEAF_LAYOUT)
            };
        }
        while sp.internals.is_some() {
            let n = Reserve::pop(&mut sp.internals);
            // SAFETY: a spare internal node has the internal layout.
            unsafe {
                self.alloc
                    .deallocate(n.cast(), Plan::<K, V, C>::INTERNAL_LAYOUT)
            };
        }
        let (t, _) = Plan::<K, V, C>::TIERS;
        for (i, slot) in sp.tiers.iter_mut().enumerate() {
            if let Some(n) = slot.take() {
                // SAFETY: slot `i` holds a block of `leaf_layout(TIERS[i])`.
                unsafe {
                    self.alloc
                        .deallocate(n.cast(), Plan::<K, V, C>::leaf_layout(t[i]))
                };
            }
        }
        // SAFETY: allocated with `Pool::LAYOUT` by this allocator.
        unsafe { self.alloc.deallocate(p.cast(), Pool::LAYOUT) };
    }

    /// `true` while the pool block exists (a reservation is armed).
    #[cfg(test)]
    pub(crate) fn reserve_armed(&self) -> bool {
        self.spares.armed()
    }

    /// Spare counts: `(leaves, internal nodes, root tier blocks)`.
    pub(crate) fn spare_counts(&self) -> (usize, usize, usize) {
        self.spares.get().map_or((0, 0, 0), |sp| {
            (sp.n_leaves, sp.n_internals, sp.tier_blocks())
        })
    }

    /// Bytes of the spares under `class` (for `heap_bytes`).
    /// Includes the pool's own block.
    pub(crate) fn spare_bytes(&self, class: &impl Fn(NonZeroLayout) -> usize) -> usize {
        let Some(sp) = self.spares.get() else {
            return 0;
        };
        let (t, _) = Plan::<K, V, C>::TIERS;
        let tiers: usize = (0..MAX_TIERS)
            .filter(|&i| sp.tiers[i].is_some())
            .map(|i| class(Plan::<K, V, C>::leaf_layout(t[i])))
            .sum();
        sp.n_leaves * class(Plan::<K, V, C>::LEAF_LAYOUT)
            + sp.n_internals * class(Plan::<K, V, C>::INTERNAL_LAYOUT)
            + tiers
            + class(Pool::LAYOUT)
    }

    // ------------------------------------------------------- taking spares

    /// A spare full-leaf block (uninitialized), if any.
    pub(crate) fn take_spare_leaf(&mut self) -> Option<NodePtr> {
        let sp = self.spares.get_mut()?;
        sp.leaves?;
        sp.n_leaves -= 1;
        Some(Reserve::pop(&mut sp.leaves))
    }

    /// A spare internal block (uninitialized), if any.
    pub(crate) fn take_spare_internal(&mut self) -> Option<NodePtr> {
        let sp = self.spares.get_mut()?;
        sp.internals?;
        sp.n_internals -= 1;
        Some(Reserve::pop(&mut sp.internals))
    }

    /// A spare root-leaf block with capacity above `above` (any capacity if
    /// `None`): the smallest spare tier block, else a spare full leaf.
    pub(crate) fn take_spare_root(&mut self, above: Option<usize>) -> Option<(NodePtr, usize)> {
        let (t, nt) = Plan::<K, V, C>::TIERS;
        for i in 0..nt {
            if above.is_some_and(|c| t[i] <= c) {
                continue;
            }
            if let Some(n) = self.spares.get_mut().and_then(|sp| sp.tiers[i].take()) {
                return Some((n, t[i]));
            }
        }
        self.take_spare_leaf().map(|n| (n, Plan::<K, V, C>::L_CAP))
    }

    // ------------------------------------------------------ returning nodes

    /// Give back a leaf block of capacity `cap` the tree no longer uses:
    /// kept as a spare if the reservation wants it, else freed.
    ///
    /// # Safety
    /// `n` was allocated by this tree's allocator with `leaf_layout(cap)`
    /// and is referenced nowhere.
    pub(crate) unsafe fn give_back_leaf(&mut self, n: NodePtr, cap: usize) {
        if let Some(sp) = self.spares.get_mut() {
            if cap == Plan::<K, V, C>::L_CAP {
                if sp.n_leaves < sp.t_leaves {
                    Reserve::push(&mut sp.leaves, n);
                    sp.n_leaves += 1;
                    return;
                }
            } else if let Some(i) = Self::tier_index(cap) {
                if sp.mask & (1 << i) != 0 && sp.tiers[i].is_none() {
                    sp.tiers[i] = Some(n);
                    return;
                }
            }
        }
        // SAFETY: caller.
        unsafe {
            self.alloc
                .deallocate(n.cast(), Plan::<K, V, C>::leaf_layout(cap))
        };
    }

    /// Give back an internal block; as [`Self::give_back_leaf`].
    ///
    /// # Safety
    /// `n` was allocated by this tree's allocator with the internal layout
    /// and is referenced nowhere.
    pub(crate) unsafe fn give_back_internal(&mut self, n: NodePtr) {
        if let Some(sp) = self.spares.get_mut() {
            if sp.n_internals < sp.t_internals {
                Reserve::push(&mut sp.internals, n);
                sp.n_internals += 1;
                return;
            }
        }
        // SAFETY: caller.
        unsafe {
            self.alloc
                .deallocate(n.cast(), Plan::<K, V, C>::INTERNAL_LAYOUT)
        };
    }

    /// Return every block of an insertion reservation that was not used:
    /// to the spares if wanted, else to the allocator.
    pub(crate) fn recycle_reserve(&mut self, res: &mut Reserve) {
        if let Some((n, cap)) = res.root.take() {
            // SAFETY: a reserved root block of `leaf_layout(cap)` (I10).
            unsafe { self.give_back_leaf(n, cap) };
        }
        while res.leaves.is_some() {
            let n = Reserve::pop(&mut res.leaves);
            // SAFETY: a reserved full-leaf block.
            unsafe { self.give_back_leaf(n, Plan::<K, V, C>::L_CAP) };
        }
        while res.internals.is_some() {
            let n = Reserve::pop(&mut res.internals);
            // SAFETY: a reserved internal block.
            unsafe { self.give_back_internal(n) };
        }
    }

    /// Build the reservation for one insertion from the spares first,
    /// allocating only the rest: a root-leaf block with capacity above
    /// `root_above` (`Some(None)`: any), or `leaves` leaves and `internals`
    /// internal nodes. On failure nothing is taken from the spares.
    pub(crate) fn reserve_nodes(
        &mut self,
        root: Option<Option<usize>>,
        leaves: usize,
        internals: usize,
    ) -> Result<Reserve, AllocError> {
        let mut out = Reserve::new();
        if let Some(above) = root {
            match self.take_spare_root(above) {
                Some(b) => out.root = Some(b),
                None => {
                    let cap = match above {
                        None => Plan::<K, V, C>::first_tier(),
                        Some(c) => Plan::<K, V, C>::next_tier(c),
                    };
                    let block = self.alloc.allocate(Plan::<K, V, C>::leaf_layout(cap))?;
                    out.root = Some((block.cast(), cap));
                }
            }
            return Ok(out);
        }
        // Allocate the shortfall first, then take the spares.
        let (have_l, have_i, _) = self.spare_counts();
        let add_l = leaves.saturating_sub(have_l);
        let add_i = internals.saturating_sub(have_i);
        let mut guard = ReserveGuard::<K, V, A, C>::new(&self.alloc);
        for _ in 0..add_l {
            guard.add_leaf()?;
        }
        for _ in 0..add_i {
            guard.add_internal()?;
        }
        let mut res = guard.into_inner();
        for _ in add_l..leaves {
            let n = self.take_spare_leaf().expect("counted above");
            Reserve::push(&mut res.leaves, n);
        }
        for _ in add_i..internals {
            let n = self.take_spare_internal().expect("counted above");
            Reserve::push(&mut res.internals, n);
        }
        Ok(res)
    }
}

/// Frees the tier blocks and pool block `try_reserve` allocated if it fails
/// part-way.
struct FreshGuard<'a, K, V, A: Allocator, C: Counting> {
    tiers: [Option<NodePtr>; MAX_TIERS],
    pool: Option<NonNull<Pool>>,
    alloc: &'a A,
    _m: core::marker::PhantomData<(K, V, C)>,
}

impl<K, V, A: Allocator, C: Counting> Drop for FreshGuard<'_, K, V, A, C> {
    fn drop(&mut self) {
        let (t, _) = Plan::<K, V, C>::TIERS;
        for (i, b) in self.tiers.iter_mut().enumerate() {
            if let Some(n) = b.take() {
                // SAFETY: allocated with `leaf_layout(TIERS[i])`.
                unsafe {
                    self.alloc
                        .deallocate(n.cast(), Plan::<K, V, C>::leaf_layout(t[i]))
                };
            }
        }
        if let Some(p) = self.pool.take() {
            // SAFETY: allocated with `Pool::LAYOUT`, never initialized.
            unsafe { self.alloc.deallocate(p.cast(), Pool::LAYOUT) };
        }
    }
}
