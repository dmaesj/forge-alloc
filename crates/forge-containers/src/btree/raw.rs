//! Tree navigation by parent pointers (design §7.1).
//!
//! A position between two elements is a **leaf edge** `(leaf, idx)`: the gap
//! before slot `idx` of a leaf (`idx == len` is the gap after its last
//! element). Every gap of the in-order sequence has exactly one leaf edge,
//! because two in-order neighbours are never both in internal nodes; so two
//! positions are equal iff their edges are equal. All functions here are
//! pure pointer work: no user code, no allocation.

use core::marker::PhantomData;
use core::ptr;

use forge_alloc_core::Allocator;

use super::node::{NodePtr, Plan, Slots};
use super::Counting;

type S<K, V> = Slots<K, V>;

/// A leaf edge (see the module docs).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Edge {
    pub(crate) node: NodePtr,
    pub(crate) idx: usize,
}

/// An element position: slot `idx` of `node`, which sits `height` levels
/// above the leaves.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kv {
    pub(crate) node: NodePtr,
    pub(crate) height: usize,
    pub(crate) idx: usize,
}

impl Kv {
    /// # Safety
    /// The slot is initialized and stays so for `'a`; no `&mut` to it exists.
    #[inline]
    pub(crate) unsafe fn key<'a, K, V>(self) -> &'a K {
        // SAFETY: caller.
        unsafe { &*S::<K, V>::key(self.node, self.idx) }
    }

    /// # Safety
    /// As [`Self::key`], for the value slot.
    #[inline]
    pub(crate) unsafe fn val<'a, K, V>(self) -> &'a V {
        // SAFETY: caller.
        unsafe { &*S::<K, V>::val(self.node, self.idx) }
    }

    /// # Safety
    /// The value slot is initialized and no other reference to it exists
    /// for `'a` (I13: references never cover more than one slot).
    #[inline]
    pub(crate) unsafe fn val_mut<'a, K, V>(self) -> &'a mut V {
        // SAFETY: caller.
        unsafe { &mut *S::<K, V>::val(self.node, self.idx) }
    }
}

/// The leftmost leaf edge under `node` (at level `height`).
///
/// # Safety
/// `node` is a live node of a valid tree at level `height`.
pub(crate) unsafe fn first_edge<K, V>(mut node: NodePtr, height: usize) -> Edge {
    for _ in 0..height {
        // SAFETY: internal node; edge 0 exists (I4).
        node = unsafe { S::<K, V>::edge(node, 0) };
    }
    Edge { node, idx: 0 }
}

/// The rightmost leaf edge under `node` (at level `height`).
///
/// # Safety
/// As [`first_edge`].
pub(crate) unsafe fn last_edge<K, V>(mut node: NodePtr, height: usize) -> Edge {
    // SAFETY: (whole body) internal nodes; edge `len` exists (I4).
    unsafe {
        for _ in 0..height {
            node = S::<K, V>::edge(node, S::<K, V>::len(node));
        }
        Edge {
            node,
            idx: S::<K, V>::len(node),
        }
    }
}

/// The element right after `e`, or `None` at the end of the tree.
///
/// # Safety
/// `e` is a leaf edge of a valid tree.
pub(crate) unsafe fn next_kv<K, V>(e: Edge) -> Option<Kv> {
    let (mut node, mut idx, mut height) = (e.node, e.idx, 0);
    // SAFETY: (whole body) live nodes; the ascent follows parent links (I4).
    unsafe {
        while idx >= S::<K, V>::len(node) {
            idx = S::<K, V>::parent_idx(node);
            node = S::<K, V>::parent(node)?;
            height += 1;
        }
    }
    Some(Kv { node, height, idx })
}

/// The element right before `e`, or `None` at the start of the tree.
///
/// # Safety
/// As [`next_kv`].
pub(crate) unsafe fn prev_kv<K, V>(e: Edge) -> Option<Kv> {
    let (mut node, mut idx, mut height) = (e.node, e.idx, 0);
    // SAFETY: as in `next_kv`.
    unsafe {
        while idx == 0 {
            idx = S::<K, V>::parent_idx(node);
            node = S::<K, V>::parent(node)?;
            height += 1;
        }
    }
    Some(Kv {
        node,
        height,
        idx: idx - 1,
    })
}

/// The leaf edge right after element `kv`.
///
/// # Safety
/// `kv` is an element of a valid tree.
pub(crate) unsafe fn next_edge<K, V>(kv: Kv) -> Edge {
    if kv.height == 0 {
        return Edge {
            node: kv.node,
            idx: kv.idx + 1,
        };
    }
    // SAFETY: internal node; edge `idx + 1` exists (I4).
    unsafe { first_edge::<K, V>(S::<K, V>::edge(kv.node, kv.idx + 1), kv.height - 1) }
}

/// The leaf edge right before element `kv`.
///
/// # Safety
/// As [`next_edge`].
pub(crate) unsafe fn prev_edge<K, V>(kv: Kv) -> Edge {
    if kv.height == 0 {
        return Edge {
            node: kv.node,
            idx: kv.idx,
        };
    }
    // SAFETY: internal node; edge `idx` exists (I4).
    unsafe { last_edge::<K, V>(S::<K, V>::edge(kv.node, kv.idx), kv.height - 1) }
}

/// A non-empty or empty span of the in-order sequence between two leaf
/// edges, `front <= back` by position (established structurally, never by
/// `Ord`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawRange {
    pub(crate) front: Edge,
    pub(crate) back: Edge,
}

impl RawRange {
    /// The whole tree.
    ///
    /// # Safety
    /// `root` is the root of a valid tree of height `height`.
    pub(crate) unsafe fn full<K, V>(root: NodePtr, height: usize) -> Self {
        // SAFETY: caller.
        unsafe {
            Self {
                front: first_edge::<K, V>(root, height),
                back: last_edge::<K, V>(root, height),
            }
        }
    }

    /// Take the front element.
    ///
    /// # Safety
    /// The range describes a live tree that has not changed shape since the
    /// range was made.
    #[inline]
    pub(crate) unsafe fn next<K, V>(&mut self) -> Option<Kv> {
        if self.front == self.back {
            return None;
        }
        // SAFETY: caller; `front < back`, so an element follows `front`.
        unsafe {
            let kv = next_kv::<K, V>(self.front)?;
            self.front = next_edge::<K, V>(kv);
            Some(kv)
        }
    }

    /// Take the back element.
    ///
    /// # Safety
    /// As [`Self::next`].
    #[inline]
    pub(crate) unsafe fn next_back<K, V>(&mut self) -> Option<Kv> {
        if self.front == self.back {
            return None;
        }
        // SAFETY: caller; `front < back`, so an element precedes `back`.
        unsafe {
            let kv = prev_kv::<K, V>(self.back)?;
            self.back = prev_edge::<K, V>(kv);
            Some(kv)
        }
    }
}

/// An owning, node-freeing traversal of a detached tree, from both ends
/// (design §7.3). A node is freed when a handle moves out of it, which
/// happens only after every element in it was read out; the node holding
/// both handles at the end, and its ancestors, are freed by
/// [`DyingRange::finish`].
pub(crate) struct DyingRange<K, V, C> {
    range: Option<RawRange>,
    length: usize,
    _m: PhantomData<(K, V, C)>,
}

impl<K, V, C: Counting> DyingRange<K, V, C> {
    /// Take ownership of a detached tree.
    ///
    /// # Safety
    /// `(root, height, len)` describe a whole valid tree that nothing else
    /// references.
    pub(crate) unsafe fn new(root: Option<NodePtr>, height: usize, len: usize) -> Self {
        Self {
            // SAFETY: caller.
            range: root.map(|r| unsafe { RawRange::full::<K, V>(r, height) }),
            length: len,
            _m: PhantomData,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.length
    }

    /// # Safety
    /// `n` belongs to this traversal's tree, sits at level `h`, holds no
    /// element any more and is not referenced again.
    unsafe fn free<A: Allocator>(n: NodePtr, h: usize, alloc: &A) {
        // SAFETY: caller; the layout follows from the node kind and its
        // recorded capacity (I10).
        unsafe {
            let layout = if h == 0 {
                Plan::<K, V, C>::leaf_layout(S::<K, V>::cap(n))
            } else {
                Plan::<K, V, C>::INTERNAL_LAYOUT
            };
            alloc.deallocate(n.cast(), layout);
        }
    }

    /// Read out the front element, freeing every node the front leaves.
    ///
    /// # Safety
    /// `alloc` is the allocator that issued the tree's nodes.
    pub(crate) unsafe fn next<A: Allocator>(&mut self, alloc: &A) -> Option<(K, V)> {
        if self.length == 0 {
            return None;
        }
        let r = self.range.as_mut()?;
        let (mut node, mut idx, mut h) = (r.front.node, r.front.idx, 0);
        // SAFETY: `length > 0`, so an element follows the front and the back
        // handle lies beyond it: every node the front ascends out of holds
        // no unread element. Parent links are read before each free.
        unsafe {
            while idx >= S::<K, V>::len(node) {
                let parent = S::<K, V>::parent(node)?;
                idx = S::<K, V>::parent_idx(node);
                Self::free(node, h, alloc);
                node = parent;
                h += 1;
            }
            let kv = Kv {
                node,
                height: h,
                idx,
            };
            let k = ptr::read(S::<K, V>::key(node, idx));
            let v = ptr::read(S::<K, V>::val(node, idx));
            r.front = next_edge::<K, V>(kv);
            self.length -= 1;
            Some((k, v))
        }
    }

    /// Read out the back element, freeing every node the back leaves.
    ///
    /// # Safety
    /// As [`Self::next`].
    pub(crate) unsafe fn next_back<A: Allocator>(&mut self, alloc: &A) -> Option<(K, V)> {
        if self.length == 0 {
            return None;
        }
        let r = self.range.as_mut()?;
        let (mut node, mut idx, mut h) = (r.back.node, r.back.idx, 0);
        // SAFETY: mirror image of `next`.
        unsafe {
            while idx == 0 {
                let parent = S::<K, V>::parent(node)?;
                idx = S::<K, V>::parent_idx(node);
                Self::free(node, h, alloc);
                node = parent;
                h += 1;
            }
            let kv = Kv {
                node,
                height: h,
                idx: idx - 1,
            };
            let k = ptr::read(S::<K, V>::key(node, idx - 1));
            let v = ptr::read(S::<K, V>::val(node, idx - 1));
            r.back = prev_edge::<K, V>(kv);
            self.length -= 1;
            Some((k, v))
        }
    }

    /// Free the nodes left once every element was read: the leaf where the
    /// handles met, and its ancestors. Idempotent.
    ///
    /// # Safety
    /// As [`Self::next`], and `self.len() == 0`.
    pub(crate) unsafe fn finish<A: Allocator>(&mut self, alloc: &A) {
        debug_assert_eq!(self.length, 0);
        let Some(r) = self.range.take() else { return };
        let mut node = Some(r.front.node);
        let mut h = 0;
        while let Some(n) = node {
            // SAFETY: caller; each remaining node is freed exactly once.
            unsafe {
                node = S::<K, V>::parent(n);
                Self::free(n, h, alloc);
            }
            h += 1;
        }
    }

    /// Drop every remaining element and free every remaining node. Keeps
    /// going after a panicking element `Drop` (a second panic aborts).
    ///
    /// # Safety
    /// As [`Self::next`].
    pub(crate) unsafe fn drop_all<A: Allocator>(&mut self, alloc: &A) {
        struct Guard<'a, K, V, C: Counting, A: Allocator>(&'a mut DyingRange<K, V, C>, &'a A);
        impl<K, V, C: Counting, A: Allocator> Drop for Guard<'_, K, V, C, A> {
            fn drop(&mut self) {
                // SAFETY: as for `drop_all` (reached while unwinding).
                unsafe {
                    while let Some(kv) = self.0.next(self.1) {
                        drop(kv);
                    }
                    self.0.finish(self.1);
                }
            }
        }
        // SAFETY: caller.
        unsafe {
            while let Some(kv) = self.next(alloc) {
                let guard = Guard(self, alloc);
                drop(kv);
                core::mem::forget(guard);
            }
            self.finish(alloc);
        }
    }
}
