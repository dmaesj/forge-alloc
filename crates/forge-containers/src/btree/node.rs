//! Raw node layout and slot primitives (design §4, invariants §5).
//!
//! Nodes are untyped blocks reached through raw pointers only (I13): no
//! `&Node` / `&mut Node` reference ever covers a whole node. References are
//! created to single key / value slots, and only by the callers in `map.rs`.
//!
//! Layout (offsets rounded up to each field's alignment):
//!
//! ```text
//! leaf:     Header | keys[cap] | vals[cap]
//! internal: Header | keys[I_CAP] | vals[I_CAP] | edges[I_CAP + 1] [| counts[I_CAP + 1]]
//! ```
//!
//! Both kinds record their capacity in `Header::cap` (an internal node stores
//! `I_CAP`), so value and edge offsets are computed from the header alone and
//! do not depend on the counting mode. `counts` (the element count of the
//! subtree under each edge) exists only in `Counted` trees (design §4.4);
//! every primitive that moves edges takes `counted` and moves the counts
//! with them, so for `Plain` (`counted == false`, a constant) it compiles away.

use core::marker::PhantomData;
use core::mem::{align_of, size_of};
use core::ptr::{self, NonNull};

use forge_alloc_core::NonZeroLayout;

use super::Counting;

/// The fixed node header. `#[repr(C)]` so the field offsets are stable.
#[repr(C)]
pub(crate) struct Header {
    /// Owning internal node; `None` for the root (I5). Doubles as the `next`
    /// link while a node sits unused in a reservation chain.
    parent: Option<NodePtr>,
    /// Edge index of this node in its parent (I4).
    parent_idx: u16,
    /// Initialized key/value slots (I3).
    len: u16,
    /// Slot capacity: the leaf's own capacity, or `I_CAP` for an internal node.
    cap: u16,
}

/// A pointer to a live (or reserved) node.
pub(crate) type NodePtr = NonNull<Header>;

/// Nominal node size: full leaves and internal nodes fill the smallest
/// `SpanHeap` class of at least this many bytes that holds `MIN_CAP` slots.
pub(crate) const TARGET: usize = 512;
/// Minimum capacity of any node (fan-out >= 3, design §4.2, I12).
pub(crate) const MIN_CAP: usize = 5;
/// Upper bound on the number of root-leaf tiers (capacities roughly double).
pub(crate) const MAX_TIERS: usize = 20;
/// Capacity used when both `K` and `V` are zero-sized.
const ZST_CAP: usize = 11;

const SMALL_CLASSES: [usize; 20] = [
    16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024,
];

/// The smallest `SpanHeap` size class of at least `n` bytes, or `n` itself
/// above the largest class (1 MiB), where `SpanHeap` serves the exact size.
///
/// Mirrors `forge_alloc::layout::span_heap::class::CLASS_SIZE`; a test checks
/// the two agree.
pub(crate) const fn span_class(n: usize) -> usize {
    let mut i = 0;
    while i < SMALL_CLASSES.len() {
        if SMALL_CLASSES[i] >= n {
            return SMALL_CLASSES[i];
        }
        i += 1;
    }
    let mut e = 10;
    while e < 20 {
        let mut m = 0;
        while m < 4 {
            let c = (1usize << e) + (m + 1) * (1usize << (e - 2));
            if c >= n {
                return c;
            }
            m += 1;
        }
        e += 1;
    }
    n
}

const fn round_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

/// Message of every layout-overflow panic (review R-4). These run in const
/// evaluation, so an oversized `K`/`V` is a compile-time error naming it.
const OVERFLOW: &str =
    "forge-containers BTree: node layout overflows usize (key or value type too large)";

const fn ck_add(a: usize, b: usize) -> usize {
    match a.checked_add(b) {
        Some(x) => x,
        None => panic!("{}", OVERFLOW),
    }
}

const fn ck_mul(a: usize, b: usize) -> usize {
    match a.checked_mul(b) {
        Some(x) => x,
        None => panic!("{}", OVERFLOW),
    }
}

const fn ck_round_up(n: usize, align: usize) -> usize {
    ck_add(n, align - 1) & !(align - 1)
}

const fn max(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

/// Offsets that depend only on `K` and `V` (and the capacity read from a
/// node's header).
pub(crate) struct Slots<K, V>(PhantomData<(K, V)>);

impl<K, V> Slots<K, V> {
    const SK: usize = size_of::<K>();
    const SV: usize = size_of::<V>();
    /// Node alignment.
    pub(crate) const ALIGN: usize =
        max(align_of::<Header>(), max(align_of::<K>(), align_of::<V>()));
    const KEYS_OFF: usize = round_up(size_of::<Header>(), align_of::<K>());

    const fn vals_off(cap: usize) -> usize {
        round_up(Self::KEYS_OFF + cap * Self::SK, align_of::<V>())
    }

    const fn edges_off(cap: usize) -> usize {
        round_up(Self::vals_off(cap) + cap * Self::SV, align_of::<NodePtr>())
    }

    /// End of the value array, overflow-checked (R-4). Every runtime offset
    /// (`vals_off`, `edges_off`, slot pointers) is below a size computed here
    /// for a capacity the plan accepted, so those need no checks.
    const fn vals_end_checked(cap: usize) -> usize {
        let keys_end = ck_add(Self::KEYS_OFF, ck_mul(cap, Self::SK));
        ck_add(
            ck_round_up(keys_end, align_of::<V>()),
            ck_mul(cap, Self::SV),
        )
    }

    /// Byte size of a leaf of capacity `cap`. Panics on overflow.
    pub(crate) const fn leaf_size(cap: usize) -> usize {
        max(Self::vals_end_checked(cap), size_of::<Header>())
    }

    /// Byte size of an internal node of capacity `cap`, with a counts array
    /// if `counted`. Panics on overflow.
    pub(crate) const fn internal_size(cap: usize, counted: bool) -> usize {
        let edges = ck_round_up(Self::vals_end_checked(cap), align_of::<NodePtr>());
        let end = ck_add(edges, ck_mul(ck_add(cap, 1), size_of::<NodePtr>()));
        if counted {
            ck_add(end, ck_mul(ck_add(cap, 1), size_of::<usize>()))
        } else {
            end
        }
    }

    // ---- header access (raw place projections, no references) ----

    /// # Safety
    /// `n` is a live node (all header accessors below share this contract).
    #[inline]
    pub(crate) unsafe fn len(n: NodePtr) -> usize {
        // SAFETY: caller: `n` is live; reading a header field through the
        // raw place creates no reference.
        unsafe { (*n.as_ptr()).len as usize }
    }

    #[inline]
    pub(crate) unsafe fn set_len(n: NodePtr, len: usize) {
        debug_assert!(len <= u16::MAX as usize);
        // SAFETY: caller: `n` is live.
        unsafe { (*n.as_ptr()).len = len as u16 }
    }

    #[inline]
    pub(crate) unsafe fn cap(n: NodePtr) -> usize {
        // SAFETY: caller: `n` is live.
        unsafe { (*n.as_ptr()).cap as usize }
    }

    #[inline]
    pub(crate) unsafe fn parent(n: NodePtr) -> Option<NodePtr> {
        // SAFETY: caller: `n` is live.
        unsafe { (*n.as_ptr()).parent }
    }

    #[inline]
    pub(crate) unsafe fn parent_idx(n: NodePtr) -> usize {
        // SAFETY: caller: `n` is live.
        unsafe { (*n.as_ptr()).parent_idx as usize }
    }

    #[inline]
    pub(crate) unsafe fn set_parent(n: NodePtr, parent: Option<NodePtr>, idx: usize) {
        debug_assert!(idx <= u16::MAX as usize);
        // SAFETY: caller: `n` is live.
        unsafe {
            (*n.as_ptr()).parent = parent;
            (*n.as_ptr()).parent_idx = idx as u16;
        }
    }

    /// Write a fresh header into a newly allocated block.
    ///
    /// # Safety
    /// `n` points to a block of at least `size_of::<Header>()` writable bytes.
    #[inline]
    pub(crate) unsafe fn init(n: NodePtr, cap: usize) {
        debug_assert!(cap <= u16::MAX as usize);
        // SAFETY: caller: the block is writable; `ptr::write` does not read
        // the uninitialized old value.
        unsafe {
            ptr::write(
                n.as_ptr(),
                Header {
                    parent: None,
                    parent_idx: 0,
                    len: 0,
                    cap: cap as u16,
                },
            );
        }
    }

    // ---- slot pointers ----

    /// Pointer to key slot `i`.
    ///
    /// # Safety
    /// `n` is live and `i <= cap(n)` (one past the end is allowed for
    /// pointer arithmetic only).
    #[inline]
    pub(crate) unsafe fn key(n: NodePtr, i: usize) -> *mut K {
        // SAFETY: caller: in bounds of the node block.
        unsafe {
            n.as_ptr()
                .cast::<u8>()
                .add(Self::KEYS_OFF + i * Self::SK)
                .cast()
        }
    }

    /// Pointer to value slot `i`. Same contract as [`Self::key`].
    #[inline]
    pub(crate) unsafe fn val(n: NodePtr, i: usize) -> *mut V {
        // SAFETY: caller: in bounds; the value array offset follows from the
        // capacity recorded in the header.
        unsafe {
            let off = Self::vals_off(Self::cap(n)) + i * Self::SV;
            n.as_ptr().cast::<u8>().add(off).cast()
        }
    }

    /// Pointer to edge slot `i` of an internal node.
    ///
    /// # Safety
    /// `n` is a live internal node and `i <= cap(n) + 1`.
    #[inline]
    pub(crate) unsafe fn edge_ptr(n: NodePtr, i: usize) -> *mut NodePtr {
        // SAFETY: caller: in bounds of an internal node block.
        unsafe {
            let off = Self::edges_off(Self::cap(n)) + i * size_of::<NodePtr>();
            n.as_ptr().cast::<u8>().add(off).cast()
        }
    }

    /// Edge `i` of an internal node.
    ///
    /// # Safety
    /// `n` is a live internal node and `i <= len(n)` (I4).
    #[inline]
    pub(crate) unsafe fn edge(n: NodePtr, i: usize) -> NodePtr {
        // SAFETY: caller: edge `i` is initialized (I4).
        unsafe { *Self::edge_ptr(n, i) }
    }

    /// Pointer to count slot `i` of an internal node of a `Counted` tree
    /// (right after the edge array; `usize` and `NodePtr` share alignment).
    ///
    /// # Safety
    /// `n` is a live internal node of a counted tree and `i <= cap(n) + 1`.
    #[inline]
    pub(crate) unsafe fn count_ptr(n: NodePtr, i: usize) -> *mut usize {
        // SAFETY: caller: in bounds of a counted internal node block.
        unsafe {
            let cap = Self::cap(n);
            let off =
                Self::edges_off(cap) + (cap + 1) * size_of::<NodePtr>() + i * size_of::<usize>();
            n.as_ptr().cast::<u8>().add(off).cast()
        }
    }

    /// [`Self::edge`] for an internal node whose capacity `cap` is known at
    /// compile time (`I_CAP`), so the offset folds to a constant.
    ///
    /// # Safety
    /// As [`Self::edge`]; `cap == Self::cap(n)`.
    #[inline]
    pub(crate) unsafe fn edge_ic(n: NodePtr, i: usize, cap: usize) -> NodePtr {
        // SAFETY: caller.
        unsafe {
            debug_assert_eq!(cap, Self::cap(n));
            let off = Self::edges_off(cap) + i * size_of::<NodePtr>();
            *n.as_ptr().cast::<u8>().add(off).cast::<NodePtr>()
        }
    }

    /// [`Self::count_ptr`] with the capacity known at compile time.
    ///
    /// # Safety
    /// As [`Self::count_ptr`]; `cap == Self::cap(n)`.
    #[inline]
    pub(crate) unsafe fn count_ptr_ic(n: NodePtr, i: usize, cap: usize) -> *mut usize {
        // SAFETY: caller.
        unsafe {
            debug_assert_eq!(cap, Self::cap(n));
            let off =
                Self::edges_off(cap) + (cap + 1) * size_of::<NodePtr>() + i * size_of::<usize>();
            n.as_ptr().cast::<u8>().add(off).cast()
        }
    }

    /// Count `i`: elements in the subtree under edge `i`.
    ///
    /// # Safety
    /// As [`Self::count_ptr`], and the count is initialized (`i <= len`).
    #[inline]
    pub(crate) unsafe fn count(n: NodePtr, i: usize) -> usize {
        // SAFETY: caller.
        unsafe { *Self::count_ptr(n, i) }
    }

    /// # Safety
    /// As [`Self::count_ptr`].
    #[inline]
    pub(crate) unsafe fn set_count(n: NodePtr, i: usize, c: usize) {
        // SAFETY: caller.
        unsafe { *Self::count_ptr(n, i) = c }
    }

    /// Elements in the subtree rooted at `n` (level `h`) of a counted tree:
    /// `len` for a leaf, `len + Σ counts` for an internal node.
    ///
    /// # Safety
    /// `n` is live at level `h` of a counted tree; its counts are exact.
    #[inline]
    pub(crate) unsafe fn subtree_len(n: NodePtr, h: usize) -> usize {
        // SAFETY: caller.
        unsafe {
            let len = Self::len(n);
            if h == 0 {
                return len;
            }
            let mut s = len;
            for i in 0..=len {
                s += Self::count(n, i);
            }
            s
        }
    }

    // ---- slot moves (pure memory work, no user code) ----

    /// Move `count` key/value pairs from `src[si..]` to `dst[di..]` (the
    /// regions may overlap, e.g. a shift inside one node).
    ///
    /// # Safety
    /// Both ranges lie within their nodes' capacities. The source slots are
    /// logically moved out; the caller fixes both nodes' `len`.
    #[inline]
    pub(crate) unsafe fn move_kv(src: NodePtr, si: usize, dst: NodePtr, di: usize, count: usize) {
        // SAFETY: caller: in bounds; `ptr::copy` handles overlap.
        unsafe {
            ptr::copy(Self::key(src, si), Self::key(dst, di), count);
            ptr::copy(Self::val(src, si), Self::val(dst, di), count);
        }
    }

    /// Move `count` edges (and, if `counted`, their counts) from `src[si..]`
    /// to `dst[di..]` (may overlap). The caller re-links the moved children
    /// ([`Self::correct_children`]).
    ///
    /// # Safety
    /// Both are internal nodes and both ranges lie within `cap + 1` edges.
    #[inline]
    pub(crate) unsafe fn move_edges(
        src: NodePtr,
        si: usize,
        dst: NodePtr,
        di: usize,
        count: usize,
        counted: bool,
    ) {
        // SAFETY: caller: in bounds; `ptr::copy` handles overlap.
        unsafe {
            ptr::copy(Self::edge_ptr(src, si), Self::edge_ptr(dst, di), count);
            if counted {
                ptr::copy(Self::count_ptr(src, si), Self::count_ptr(dst, di), count);
            }
        }
    }

    /// Re-link children `from..=to` of internal node `n` to `n` (I4).
    ///
    /// # Safety
    /// `n` is a live internal node and edges `from..=to` are initialized.
    #[inline]
    pub(crate) unsafe fn correct_children(n: NodePtr, from: usize, to: usize) {
        let mut i = from;
        while i <= to {
            // SAFETY: caller: edge `i` is initialized and points to a live child.
            unsafe { Self::set_parent(Self::edge(n, i), Some(n), i) };
            i += 1;
        }
    }

    /// Insert `(k, v)` at slot `idx` of a node with spare capacity, shifting
    /// the tail right. Edges are not touched.
    ///
    /// # Safety
    /// `n` is live, `len(n) < cap(n)` and `idx <= len(n)`.
    #[inline]
    pub(crate) unsafe fn insert_kv_fit(n: NodePtr, idx: usize, k: K, v: V) {
        // SAFETY: caller: room for one more slot; the shift stays in bounds.
        unsafe {
            let len = Self::len(n);
            debug_assert!(len < Self::cap(n) && idx <= len);
            Self::move_kv(n, idx, n, idx + 1, len - idx);
            ptr::write(Self::key(n, idx), k);
            ptr::write(Self::val(n, idx), v);
            Self::set_len(n, len + 1);
        }
    }

    /// Remove and return slot `idx` of a node, shifting the tail left. Edges
    /// are not touched.
    ///
    /// # Safety
    /// `n` is live and `idx < len(n)`.
    #[inline]
    pub(crate) unsafe fn remove_kv(n: NodePtr, idx: usize) -> (K, V) {
        // SAFETY: caller: slot `idx` is initialized; it is read exactly once
        // and the tail shift overwrites it.
        unsafe {
            let len = Self::len(n);
            debug_assert!(idx < len);
            let k = ptr::read(Self::key(n, idx));
            let v = ptr::read(Self::val(n, idx));
            Self::move_kv(n, idx + 1, n, idx, len - idx - 1);
            Self::set_len(n, len - 1);
            (k, v)
        }
    }

    /// Insert `(k, v)` at key index `idx` and `edge` at edge index `idx + 1`
    /// of an internal node with spare capacity; re-links the shifted
    /// children and the new one. If `counted`, the counts shift with the
    /// edges and the new edge's count is `edge_count`.
    ///
    /// # Safety
    /// `n` is a live internal node, `len(n) < cap(n)`, `idx <= len(n)`, and
    /// `edge` is a live node of the level below.
    #[inline]
    pub(crate) unsafe fn insert_internal_fit(
        n: NodePtr,
        idx: usize,
        k: K,
        v: V,
        edge: NodePtr,
        counted: bool,
        edge_count: usize,
    ) {
        // SAFETY: caller: room for one more key and edge.
        unsafe {
            let len = Self::len(n);
            Self::insert_kv_fit(n, idx, k, v);
            Self::move_edges(n, idx + 1, n, idx + 2, len - idx, counted);
            ptr::write(Self::edge_ptr(n, idx + 1), edge);
            if counted {
                Self::set_count(n, idx + 1, edge_count);
            }
            Self::correct_children(n, idx + 1, len + 1);
        }
    }

    /// Remove key `idx` and edge `idx + 1` (and its count, if `counted`) of
    /// an internal node, re-linking the shifted children. Returns the
    /// key/value; the removed edge is the caller's to handle.
    ///
    /// # Safety
    /// `n` is a live internal node and `idx < len(n)`.
    #[inline]
    pub(crate) unsafe fn remove_internal_kv_right_edge(
        n: NodePtr,
        idx: usize,
        counted: bool,
    ) -> (K, V) {
        // SAFETY: caller: key `idx` and edges `idx + 1..=len` exist.
        unsafe {
            let len = Self::len(n);
            let kv = Self::remove_kv(n, idx);
            Self::move_edges(n, idx + 2, n, idx + 1, len - idx - 1, counted);
            if idx + 1 < len {
                Self::correct_children(n, idx + 1, len - 1);
            }
            kv
        }
    }
}

/// Capacities and layouts, which depend on the counting mode (design §4.2).
pub(crate) struct Plan<K, V, C>(PhantomData<(K, V, C)>);

impl<K, V, C: Counting> Plan<K, V, C> {
    const SLOT: usize = ck_add(size_of::<K>(), size_of::<V>());

    /// Full leaf capacity.
    pub(crate) const L_CAP: usize = {
        if Self::SLOT == 0 {
            ZST_CAP
        } else {
            let target = max(TARGET, span_class(Slots::<K, V>::leaf_size(MIN_CAP)));
            let mut c = MIN_CAP;
            while c < u16::MAX as usize && Slots::<K, V>::leaf_size(c + 1) <= target {
                c += 1;
            }
            c
        }
    };

    /// Internal node capacity.
    pub(crate) const I_CAP: usize = {
        if Self::SLOT == 0 {
            ZST_CAP
        } else {
            let target = max(
                TARGET,
                span_class(Slots::<K, V>::internal_size(MIN_CAP, C::COUNTED)),
            );
            let mut c = MIN_CAP;
            while c < (u16::MAX as usize - 1)
                && Slots::<K, V>::internal_size(c + 1, C::COUNTED) <= target
            {
                c += 1;
            }
            c
        }
    };

    /// Minimum fill of a non-root leaf (I6).
    pub(crate) const L_MIN: usize = (Self::L_CAP - 1) / 2;
    /// Minimum fill of a non-root internal node (I6).
    pub(crate) const I_MIN: usize = (Self::I_CAP - 1) / 2;

    /// Layout of a full leaf.
    pub(crate) const LEAF_LAYOUT: NonZeroLayout = match NonZeroLayout::from_size_align(
        Slots::<K, V>::leaf_size(Self::L_CAP),
        Slots::<K, V>::ALIGN,
    ) {
        Ok(l) => l,
        Err(_) => panic!(
            "forge-containers BTree: leaf layout exceeds isize::MAX (key or value type too large)"
        ),
    };

    /// Layout of an internal node.
    pub(crate) const INTERNAL_LAYOUT: NonZeroLayout = match NonZeroLayout::from_size_align(
        Slots::<K, V>::internal_size(Self::I_CAP, C::COUNTED),
        Slots::<K, V>::ALIGN,
    ) {
        Ok(l) => l,
        Err(_) => panic!("forge-containers BTree: internal node layout exceeds isize::MAX (key or value type too large)"),
    };

    /// Root-leaf capacity tiers (design §4.3), ascending, ending at `L_CAP`:
    /// `c0 = maxcap(class(leaf_size(1)))`, `c(t+1) = maxcap(class(leaf_size(2
    /// c(t))))` while below `L_CAP`. Each tier fills its `SpanHeap` class.
    /// `(tiers, count)`.
    pub(crate) const TIERS: ([usize; MAX_TIERS], usize) = {
        let mut t = [0usize; MAX_TIERS];
        let mut n = 0;
        if Self::SLOT == 0 {
            t[0] = Self::L_CAP;
            n = 1;
        } else {
            let mut c = Self::maxcap(span_class(Slots::<K, V>::leaf_size(1)));
            loop {
                if c >= Self::L_CAP || n + 1 == MAX_TIERS {
                    t[n] = Self::L_CAP;
                    n += 1;
                    break;
                }
                t[n] = c;
                n += 1;
                c = Self::maxcap(span_class(Slots::<K, V>::leaf_size(2 * c)));
            }
        }
        (t, n)
    };

    /// The largest leaf capacity whose size fits in `class` bytes (>= 1).
    const fn maxcap(class: usize) -> usize {
        let mut c = 1;
        while c < Self::L_CAP && Slots::<K, V>::leaf_size(c + 1) <= class {
            c += 1;
        }
        c
    }

    /// Capacity of a fresh root leaf (tier 0).
    #[inline]
    pub(crate) const fn first_tier() -> usize {
        Self::TIERS.0[0]
    }

    /// The tier above `cap` (`cap < L_CAP`, a tier).
    #[inline]
    pub(crate) fn next_tier(cap: usize) -> usize {
        let (t, n) = Self::TIERS;
        let mut i = 0;
        while i + 1 < n && t[i] != cap {
            i += 1;
        }
        debug_assert!(t[i] == cap && i + 1 < n, "not a growable tier");
        t[i + 1]
    }

    /// The tier below `cap`, if any.
    #[inline]
    pub(crate) fn prev_tier(cap: usize) -> Option<usize> {
        let (t, n) = Self::TIERS;
        let mut i = 1;
        while i < n {
            if t[i] == cap {
                return Some(t[i - 1]);
            }
            i += 1;
        }
        None
    }

    /// The tier a root leaf of capacity `cap` holding `len >= 1` elements
    /// shrinks to (design §4.3): the smallest tier below `cap` with room for
    /// twice `len`, else the tier just below if `len` stays under it; `None`
    /// if no smaller tier leaves room. A bulk removal settles in one step.
    pub(crate) fn shrink_tier(cap: usize, len: usize) -> Option<usize> {
        let (t, n) = Self::TIERS;
        let mut i = 0;
        while i < n && t[i] < cap {
            if t[i] >= 2 * len {
                return Some(t[i]);
            }
            i += 1;
        }
        Self::prev_tier(cap).filter(|&lower| len < lower)
    }

    /// Layout of a leaf of capacity `cap` (`L_CAP` or a root tier, I10).
    #[inline]
    pub(crate) fn leaf_layout(cap: usize) -> NonZeroLayout {
        if cap == Self::L_CAP {
            return Self::LEAF_LAYOUT;
        }
        debug_assert!(Self::TIERS.0[..Self::TIERS.1].contains(&cap), "not a tier");
        match NonZeroLayout::from_size_align(Slots::<K, V>::leaf_size(cap), Slots::<K, V>::ALIGN) {
            Ok(l) => l,
            // A tier is smaller than `L_CAP`, whose layout exists.
            Err(_) => unreachable!(),
        }
    }
}
