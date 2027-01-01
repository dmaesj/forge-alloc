//! Bulk removal of a contiguous range (design §6.4, reviews R-2 of B-3 and
//! B-4): `DrainRange`'s drop path removes everything it has not yielded in
//! O(log n + k) structural work instead of `k` single removals.
//!
//! The elements are dropped first, in order, in place; then the dead slots
//! are cut out of the tree. The cut frees every subtree strictly inside the
//! range, truncates the nodes on the two boundary paths, and joins the two
//! sides at their lowest common ancestor. The boundary nodes may then hold
//! any number of elements down to zero; a top-down repair restores I6 with
//! merges and multi-element moves between siblings. Nothing allocates.

use core::ptr;

use forge_alloc_core::Allocator;

use super::{fix_count, BTreeMap, S};
use crate::btree::node::{NodePtr, Plan};
use crate::btree::raw::Edge;
use crate::btree::Counting;

/// Upper bound on the tree height (fan-out >= 3, so far beyond `usize`).
const MAX_LEVELS: usize = 64;

impl<K, V, A: Allocator, C: Counting> BTreeMap<K, V, A, C> {
    /// Cut the `n` elements between leaf edges `front` and `back` out of the
    /// tree. Their slots are dead: already dropped or moved out, and never
    /// read here. Never allocates and runs no user code.
    ///
    /// # Safety
    /// `front` and `back` are leaf edges of the current tree, `back` is
    /// reached from `front` by stepping over exactly `n` elements, and those
    /// `n` slots hold no live values.
    pub(crate) unsafe fn remove_dead_range(&mut self, front: Edge, back: Edge, n: usize) {
        if n == 0 {
            return;
        }
        let mut lp = [None::<NodePtr>; MAX_LEVELS];
        let mut up = [None::<NodePtr>; MAX_LEVELS];
        // SAFETY: (whole body) every node touched is live and of the level
        // its path slot says; indices stay within `len` / `len + 1`.
        unsafe {
            // The two boundary paths, up to their lowest common ancestor.
            let mut li = [0usize; MAX_LEVELS];
            let mut ui = [0usize; MAX_LEVELS];
            let (mut a, mut b) = (front.node, back.node);
            li[0] = front.idx;
            ui[0] = back.idx;
            lp[0] = Some(a);
            up[0] = Some(b);
            let mut lca = 0;
            while a != b {
                li[lca + 1] = S::<K, V>::parent_idx(a);
                ui[lca + 1] = S::<K, V>::parent_idx(b);
                a = S::<K, V>::parent(a).expect("boundary paths meet below the root");
                b = S::<K, V>::parent(b).expect("boundary paths meet below the root");
                lca += 1;
                lp[lca] = Some(a);
                up[lca] = Some(b);
            }
            let mut t = lca;
            let mut x = a;
            while let Some(p) = S::<K, V>::parent(x) {
                t += 1;
                lp[t] = Some(p);
                up[t] = Some(p);
                x = p;
            }
            debug_assert_eq!(t, self.height);

            if lca == 0 {
                // One leaf: close the gap.
                let (i, j) = (front.idx, back.idx);
                debug_assert_eq!(j - i, n);
                let len = S::<K, V>::len(a);
                S::<K, V>::move_kv(a, j, a, i, len - j);
                S::<K, V>::set_len(a, len - n);
                if C::COUNTED {
                    sub_path::<K, V>(a, n);
                }
            } else {
                self.cut(&mut lp, &mut up, &li, &ui, lca);
                if C::COUNTED {
                    // Bottom-up: each node's own counts are exact before its
                    // count in its parent is recomputed.
                    for t in 0..self.height {
                        fix_count::<K, V>(lp[t].unwrap_or_else(|| up[t].unwrap()), t);
                        if let (Some(l), Some(u)) = (lp[t], up[t]) {
                            if l != u {
                                fix_count::<K, V>(u, t);
                            }
                        }
                    }
                }
            }
            self.len -= n;
            self.repair_paths(&mut lp, &mut up);
        }
    }

    /// The structural cut for boundary paths that diverge below `lca`.
    ///
    /// # Safety
    /// As [`Self::remove_dead_range`], with the paths filled in.
    unsafe fn cut(
        &mut self,
        lp: &mut [Option<NodePtr>; MAX_LEVELS],
        up: &mut [Option<NodePtr>; MAX_LEVELS],
        li: &[usize; MAX_LEVELS],
        ui: &[usize; MAX_LEVELS],
        h: usize,
    ) {
        // SAFETY: (whole body) as in `remove_dead_range`.
        unsafe {
            // Below the common ancestor: the lower path keeps what is left of
            // its edge, the upper path what is right of it; the subtrees in
            // between are entirely dead.
            for t in 0..h {
                let l = lp[t].unwrap();
                let i = li[t];
                if t > 0 {
                    for c in i + 1..=S::<K, V>::len(l) {
                        self.free_subtree(S::<K, V>::edge(l, c), t - 1);
                    }
                }
                S::<K, V>::set_len(l, i);
                let u = up[t].unwrap();
                let j = ui[t];
                let ulen = S::<K, V>::len(u);
                if t > 0 {
                    for c in 0..j {
                        self.free_subtree(S::<K, V>::edge(u, c), t - 1);
                    }
                }
                S::<K, V>::move_kv(u, j, u, 0, ulen - j);
                if t > 0 {
                    S::<K, V>::move_edges(u, j, u, 0, ulen - j + 1, C::COUNTED);
                    S::<K, V>::correct_children(u, 0, ulen - j);
                }
                S::<K, V>::set_len(u, ulen - j);
            }
            // At the common ancestor: keys `e..f` are dead, and so are the
            // subtrees strictly between edges `e` (lower side, `A`) and `f`
            // (upper side, `B`).
            let nd = lp[h].unwrap();
            let (e, f) = (li[h], ui[h]);
            for c in e + 1..f {
                self.free_subtree(S::<K, V>::edge(nd, c), h - 1);
            }
            let nlen = S::<K, V>::len(nd);
            let first_live = |p: &[Option<NodePtr>; MAX_LEVELS]| {
                (0..h).find(|&t| S::<K, V>::len(p[t].unwrap()) > 0)
            };
            let a_live = first_live(lp);
            let b_live = first_live(up).is_some();
            match a_live {
                Some(p) if b_live => {
                    // Both sides keep elements: the largest kept element of
                    // `A` becomes the separator between `A` and `B`.
                    let l = lp[p].unwrap();
                    let pl = S::<K, V>::len(l);
                    let sk = ptr::read(S::<K, V>::key(l, pl - 1));
                    let sv = ptr::read(S::<K, V>::val(l, pl - 1));
                    if p > 0 {
                        // Its right edge is the now-empty path below it.
                        self.free_subtree(S::<K, V>::edge(l, pl), p - 1);
                        lp[..p].fill(None);
                    }
                    S::<K, V>::set_len(l, pl - 1);
                    S::<K, V>::move_kv(nd, f, nd, e + 1, nlen - f);
                    ptr::write(S::<K, V>::key(nd, e), sk);
                    ptr::write(S::<K, V>::val(nd, e), sv);
                    S::<K, V>::move_edges(nd, f, nd, e + 1, nlen - f + 1, C::COUNTED);
                    let len = e + 1 + nlen - f;
                    S::<K, V>::set_len(nd, len);
                    S::<K, V>::correct_children(nd, e + 1, len);
                }
                None if b_live => {
                    // `A` is empty: drop its path, `B` takes edge `e`.
                    self.free_subtree(S::<K, V>::edge(nd, e), h - 1);
                    lp[..h].fill(None);
                    S::<K, V>::move_kv(nd, f, nd, e, nlen - f);
                    S::<K, V>::move_edges(nd, f, nd, e, nlen - f + 1, C::COUNTED);
                    let len = e + nlen - f;
                    S::<K, V>::set_len(nd, len);
                    S::<K, V>::correct_children(nd, e, len);
                }
                _ => {
                    // `B` is empty: drop its path, keep `A` at edge `e` (even
                    // if empty too; the repair then removes it).
                    self.free_subtree(S::<K, V>::edge(nd, f), h - 1);
                    up[..h].fill(None);
                    S::<K, V>::move_kv(nd, f, nd, e, nlen - f);
                    S::<K, V>::move_edges(nd, f + 1, nd, e + 1, nlen - f, C::COUNTED);
                    let len = e + nlen - f;
                    S::<K, V>::set_len(nd, len);
                    S::<K, V>::correct_children(nd, e + 1, len);
                }
            }
        }
    }

    /// Free every node of the subtree under `n` (level `h`) without touching
    /// its slots, which are dead.
    ///
    /// # Safety
    /// `n` is a live node of level `h`, already unlinked from the tree or
    /// about to be.
    unsafe fn free_subtree(&mut self, n: NodePtr, h: usize) {
        // SAFETY: caller; recursion depth is the height.
        unsafe {
            if h == 0 {
                self.free_leaf(n);
            } else {
                for c in 0..=S::<K, V>::len(n) {
                    self.free_subtree(S::<K, V>::edge(n, c), h - 1);
                }
                self.free_internal(n);
            }
        }
    }

    /// Restore I6 after a cut. Only nodes on the two boundary paths (and
    /// parents emptied by merges) can be underfull, by any amount. They are
    /// fixed top-down, so the node being fixed always has a parent with at
    /// least one separator and hence a sibling.
    ///
    /// # Safety
    /// The tree is structurally valid (I2-I5, I8-I11) except for I6/I1 on
    /// the nodes recorded in `lp` / `up` (by level).
    unsafe fn repair_paths(
        &mut self,
        lp: &mut [Option<NodePtr>; MAX_LEVELS],
        up: &mut [Option<NodePtr>; MAX_LEVELS],
    ) {
        let min = |t: usize| {
            if t == 0 {
                Plan::<K, V, C>::L_MIN
            } else {
                Plan::<K, V, C>::I_MIN
            }
        };
        // SAFETY: (whole body) as in the contract; merges update the paths.
        unsafe {
            loop {
                let Some(root) = self.root else { return };
                if S::<K, V>::len(root) == 0 {
                    if self.height == 0 {
                        self.free_leaf(root);
                        self.root = None;
                        return;
                    }
                    let child = S::<K, V>::edge(root, 0);
                    S::<K, V>::set_parent(child, None, 0);
                    self.free_internal(root);
                    self.root = Some(child);
                    self.height -= 1;
                    continue;
                }
                let mut found = None;
                'scan: for t in (0..self.height).rev() {
                    for x in [lp[t], up[t]].into_iter().flatten() {
                        if S::<K, V>::len(x) < min(t) {
                            found = Some((x, t));
                            break 'scan;
                        }
                    }
                }
                let Some((mut x, mut t)) = found else { return };
                // Fix `x`; after a merge its parent lost a separator, so
                // continue upward while that leaves it underfull.
                while let Some(p) = S::<K, V>::parent(x) {
                    if S::<K, V>::len(x) >= min(t) || !self.fix_node(p, x, t, lp, up) {
                        break;
                    }
                    x = p;
                    t += 1;
                }
            }
        }
    }

    /// Merge the underfull non-root `x` (level `t`, parent `p` with at least
    /// one separator) with an adjacent sibling if they fit in one node
    /// (returns `true`), else redistribute so both hold at least the minimum.
    ///
    /// # Safety
    /// As described; the counts in `p` are exact.
    unsafe fn fix_node(
        &mut self,
        p: NodePtr,
        x: NodePtr,
        t: usize,
        lp: &mut [Option<NodePtr>; MAX_LEVELS],
        up: &mut [Option<NodePtr>; MAX_LEVELS],
    ) -> bool {
        // SAFETY: (whole body) caller; siblings of a live node are live.
        unsafe {
            debug_assert!(S::<K, V>::len(p) >= 1);
            let pidx = S::<K, V>::parent_idx(x);
            let (sep, left, right) = if pidx > 0 {
                (pidx - 1, S::<K, V>::edge(p, pidx - 1), x)
            } else {
                (0, x, S::<K, V>::edge(p, 1))
            };
            let (ll, rl) = (S::<K, V>::len(left), S::<K, V>::len(right));
            if ll + 1 + rl <= S::<K, V>::cap(left) {
                let merged = self.rebalance(p, sep, left, right, t, true);
                debug_assert!(merged);
                for path in [&mut *lp, &mut *up] {
                    if path[t] == Some(right) {
                        path[t] = Some(left);
                    }
                }
                return true;
            }
            // Together they hold at least `cap` elements: an even split
            // gives both at least `cap / 2 >= MIN`.
            let nl = (ll + rl) / 2;
            if nl > ll {
                shift_left::<K, V, C>(p, sep, left, right, t, nl - ll);
            } else if nl < ll {
                shift_right::<K, V, C>(p, sep, left, right, t, ll - nl);
            }
            false
        }
    }
}

/// Counted trees: subtract `d` from the count of every ancestor edge above
/// `n`.
///
/// # Safety
/// `n` is a live node of a counted tree.
unsafe fn sub_path<K, V>(mut n: NodePtr, d: usize) {
    // SAFETY: caller; parent links are valid (I4).
    unsafe {
        while let Some(p) = S::<K, V>::parent(n) {
            let i = S::<K, V>::parent_idx(n);
            S::<K, V>::set_count(p, i, S::<K, V>::count(p, i) - d);
            n = p;
        }
    }
}

/// Move the last `m` elements of `left` (and, at level `h > 0`, its last `m`
/// edges) through separator `sep` of `p` to the front of `right`.
///
/// # Safety
/// `left` and `right` are the live children of `p` around `sep` at level
/// `h`, `1 <= m <= len(left)` and `len(right) + m <= cap(right)`.
unsafe fn shift_right<K, V, C: Counting>(
    p: NodePtr,
    sep: usize,
    left: NodePtr,
    right: NodePtr,
    h: usize,
    m: usize,
) {
    // SAFETY: (whole body) caller; all ranges are within capacity.
    unsafe {
        let (ll, rl) = (S::<K, V>::len(left), S::<K, V>::len(right));
        let mut moved = m;
        if C::COUNTED && h > 0 {
            for c in ll - m + 1..=ll {
                moved += S::<K, V>::count(left, c);
            }
        }
        S::<K, V>::move_kv(right, 0, right, m, rl);
        if h > 0 {
            S::<K, V>::move_edges(right, 0, right, m, rl + 1, C::COUNTED);
        }
        ptr::write(
            S::<K, V>::key(right, m - 1),
            ptr::read(S::<K, V>::key(p, sep)),
        );
        ptr::write(
            S::<K, V>::val(right, m - 1),
            ptr::read(S::<K, V>::val(p, sep)),
        );
        S::<K, V>::move_kv(left, ll - m + 1, right, 0, m - 1);
        ptr::write(
            S::<K, V>::key(p, sep),
            ptr::read(S::<K, V>::key(left, ll - m)),
        );
        ptr::write(
            S::<K, V>::val(p, sep),
            ptr::read(S::<K, V>::val(left, ll - m)),
        );
        if h > 0 {
            S::<K, V>::move_edges(left, ll - m + 1, right, 0, m, C::COUNTED);
            S::<K, V>::correct_children(right, 0, rl + m);
        }
        S::<K, V>::set_len(left, ll - m);
        S::<K, V>::set_len(right, rl + m);
        if C::COUNTED {
            S::<K, V>::set_count(p, sep, S::<K, V>::count(p, sep) - moved);
            S::<K, V>::set_count(p, sep + 1, S::<K, V>::count(p, sep + 1) + moved);
        }
    }
}

/// Move the first `m` elements of `right` (and, at level `h > 0`, its first
/// `m` edges) through separator `sep` of `p` to the end of `left`.
///
/// # Safety
/// As [`shift_right`], mirrored: `1 <= m <= len(right)`,
/// `len(left) + m <= cap(left)`.
unsafe fn shift_left<K, V, C: Counting>(
    p: NodePtr,
    sep: usize,
    left: NodePtr,
    right: NodePtr,
    h: usize,
    m: usize,
) {
    // SAFETY: (whole body) caller; all ranges are within capacity.
    unsafe {
        let (ll, rl) = (S::<K, V>::len(left), S::<K, V>::len(right));
        let mut moved = m;
        if C::COUNTED && h > 0 {
            for c in 0..m {
                moved += S::<K, V>::count(right, c);
            }
        }
        ptr::write(S::<K, V>::key(left, ll), ptr::read(S::<K, V>::key(p, sep)));
        ptr::write(S::<K, V>::val(left, ll), ptr::read(S::<K, V>::val(p, sep)));
        S::<K, V>::move_kv(right, 0, left, ll + 1, m - 1);
        ptr::write(
            S::<K, V>::key(p, sep),
            ptr::read(S::<K, V>::key(right, m - 1)),
        );
        ptr::write(
            S::<K, V>::val(p, sep),
            ptr::read(S::<K, V>::val(right, m - 1)),
        );
        if h > 0 {
            S::<K, V>::move_edges(right, 0, left, ll + 1, m, C::COUNTED);
        }
        S::<K, V>::move_kv(right, m, right, 0, rl - m);
        if h > 0 {
            S::<K, V>::move_edges(right, m, right, 0, rl - m + 1, C::COUNTED);
            S::<K, V>::correct_children(left, ll + 1, ll + m);
            S::<K, V>::correct_children(right, 0, rl - m);
        }
        S::<K, V>::set_len(left, ll + m);
        S::<K, V>::set_len(right, rl - m);
        if C::COUNTED {
            S::<K, V>::set_count(p, sep, S::<K, V>::count(p, sep) + moved);
            S::<K, V>::set_count(p, sep + 1, S::<K, V>::count(p, sep + 1) - moved);
        }
    }
}
