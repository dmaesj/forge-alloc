//! B-tree tests: model-based (vs `std::collections`), fault injection at
//! every allocation, panic injection, allocator accounting, drop order.
//!
//! Tests whose name starts with `miri_` are sized to run under Miri.

use std::boxed::Box;
use std::string::String;
use std::vec::Vec;
use std::{format, vec};

use core::alloc::Layout;
use core::cell::{Cell, RefCell};
use core::cmp::Ordering;
use core::fmt::Debug;
use core::ops::Bound;
use core::ptr::NonNull;
use std::collections::BTreeMap as StdMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

use forge_alloc_core::{AllocError, Allocator, Deallocator, MoveStable, NonZeroLayout};

use super::node::{NodePtr, Plan, Slots};
use super::{BTreeMap, BTreeSet, Counted, Counting, Entry, Global, InsertError, Plain};

// ------------------------------------------------------------ test allocator

#[derive(Default)]
struct State {
    live: Cell<usize>,
    allocs: Cell<usize>,
    /// `Some(n)`: allow `n` more allocations, then refuse.
    budget: Cell<Option<usize>>,
    /// `Some(n)`: refuse while `n` or more blocks are live (a memory cap,
    /// unlike `budget`, which counts allocations).
    cap_live: Cell<Option<usize>>,
    /// Drops of `TestAlloc` handles (the test keeps the `Rc<State>`, not a
    /// handle, so only the tree's handle counts).
    handle_drops: Cell<usize>,
    /// Bytes of the live blocks (layout sizes).
    bytes: Cell<usize>,
    /// `true`: the next `deallocate` frees its block, then unwinds (once).
    dealloc_bomb: Cell<bool>,
}

/// Counts live blocks, can refuse after a budget, and records its own drop.
#[derive(Clone)]
struct TestAlloc(Rc<State>);

impl Drop for TestAlloc {
    fn drop(&mut self) {
        self.0.handle_drops.set(self.0.handle_drops.get() + 1);
    }
}

// SAFETY: forwards to the global allocator with the identical layout.
unsafe impl Deallocator for TestAlloc {
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
        self.0.live.set(self.0.live.get() - 1);
        self.0.bytes.set(self.0.bytes.get() - layout.size().get());
        // SAFETY: allocated below with the same layout.
        unsafe { std::alloc::dealloc(ptr.as_ptr(), layout.to_layout()) }
        if self.0.dealloc_bomb.replace(false) && !std::thread::panicking() {
            unwind();
        }
    }
}

// SAFETY: blocks come from the global allocator; distinct while live.
unsafe impl Allocator for TestAlloc {
    fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
        if let Some(b) = self.0.budget.get() {
            if b == 0 {
                return Err(AllocError);
            }
            self.0.budget.set(Some(b - 1));
        }
        if self
            .0
            .cap_live
            .get()
            .is_some_and(|c| self.0.live.get() >= c)
        {
            return Err(AllocError);
        }
        // SAFETY: non-zero size.
        let p = NonNull::new(unsafe { std::alloc::alloc(layout.to_layout()) }).ok_or(AllocError)?;
        self.0.allocs.set(self.0.allocs.get() + 1);
        self.0.live.set(self.0.live.get() + 1);
        self.0.bytes.set(self.0.bytes.get() + layout.size().get());
        Ok(NonNull::slice_from_raw_parts(p, layout.size().get()))
    }
}

// SAFETY: memory is global-heap memory, not inside the handle; clones share
// the state and free each other's blocks through the same global heap.
unsafe impl MoveStable for TestAlloc {}

fn test_alloc() -> (Rc<State>, TestAlloc) {
    let st = Rc::new(State::default());
    (st.clone(), TestAlloc(st))
}

// ------------------------------------------------------------ key types

/// A 128 B key: nodes hold `MIN_CAP` = 5 elements, so trees get deep fast.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Big(u32, [u64; 15]);

trait MakeKey: Ord + Clone + Debug {
    fn mk(k: u32) -> Self;
}
impl MakeKey for u32 {
    fn mk(k: u32) -> Self {
        k
    }
}
impl MakeKey for Big {
    fn mk(k: u32) -> Self {
        Big(k, [u64::from(k); 15])
    }
}

// ------------------------------------------------------------ inspection

type S<K, V> = Slots<K, V>;

/// Check invariants I1-I8 and I11 (I8 assumes a lawful `Ord`).
fn check<K: Ord + Debug, V, A: Allocator, C: Counting>(m: &BTreeMap<K, V, A, C>) {
    let (root, height) = m.raw_parts();
    let Some(root) = root else {
        assert_eq!(m.len(), 0, "I1: empty root but len > 0");
        assert_eq!(height, 0);
        return;
    };
    assert!(!m.is_empty(), "I1: root present but len == 0");
    // SAFETY: test-only walk over a live tree.
    unsafe {
        assert!(S::<K, V>::parent(root).is_none(), "I5");
        let mut prev: Option<&K> = None;
        let n = check_node::<K, V, C>(root, height, true, true, &mut prev);
        assert_eq!(n, m.len(), "I11");
    }
}

unsafe fn check_node<'a, K: Ord + Debug, V, C: Counting>(
    n: NodePtr,
    h: usize,
    is_root: bool,
    spine: bool,
    prev: &mut Option<&'a K>,
) -> usize {
    // SAFETY: caller: live node of a live tree.
    unsafe {
        let len = S::<K, V>::len(n);
        let cap = S::<K, V>::cap(n);
        assert!(len <= cap, "I3");
        if h == 0 && !is_root {
            assert_eq!(cap, Plan::<K, V, C>::L_CAP, "I7");
        } else if h == 0 {
            // A root leaf has any tier capacity (design §4.3).
            let (t, nt) = Plan::<K, V, C>::TIERS;
            assert!(t[..nt].contains(&cap), "I7: root cap {cap} is not a tier");
        } else {
            assert_eq!(cap, Plan::<K, V, C>::I_CAP);
        }
        if is_root {
            assert!(len >= 1);
        } else {
            let min = if h == 0 {
                Plan::<K, V, C>::L_MIN
            } else {
                Plan::<K, V, C>::I_MIN
            };
            if spine {
                // Append splits leave right-spine nodes underfull (I6).
                assert!(len >= 1, "I6: empty right-spine node at height {h}");
            } else {
                assert!(len >= min, "I6: len {len} < min {min} at height {h}");
            }
        }
        let mut count = len;
        for i in 0..=len {
            if h > 0 {
                let child = S::<K, V>::edge(n, i);
                assert_eq!(S::<K, V>::parent(child), Some(n), "I4 parent");
                assert_eq!(S::<K, V>::parent_idx(child), i, "I4 parent_idx");
                let sub = check_node::<K, V, C>(child, h - 1, false, spine && i == len, prev);
                if C::COUNTED {
                    assert_eq!(
                        S::<K, V>::count(n, i),
                        sub,
                        "I9: count of edge {i} at height {h}"
                    );
                }
                count += sub;
            }
            if i < len {
                let k: &'a K = &*S::<K, V>::key(n, i);
                if let Some(p) = *prev {
                    assert!(p < k, "I8: {p:?} !< {k:?}");
                }
                *prev = Some(k);
            }
        }
        count
    }
}

/// Every node's address, level and header, plus a clone of each node's
/// contents, in pre-order: equal fingerprints mean an unchanged structure.
/// (No string formatting: this runs per attempt in the Miri fault tests.)
#[derive(Debug, PartialEq)]
struct Fingerprint<K, V> {
    len: usize,
    nodes: Vec<[usize; 6]>,
    kvs: Vec<(K, V)>,
}

fn fingerprint<K: Clone, V: Clone, A: Allocator, C: Counting>(
    m: &BTreeMap<K, V, A, C>,
) -> Fingerprint<K, V> {
    let mut fp = Fingerprint {
        len: m.len(),
        nodes: Vec::new(),
        kvs: Vec::new(),
    };
    let (root, height) = m.raw_parts();
    if let Some(root) = root {
        // SAFETY: test-only walk over a live tree.
        unsafe { fp_node::<K, V, C>(root, height, &mut fp) };
    }
    fp
}

unsafe fn fp_node<K: Clone, V: Clone, C: Counting>(
    n: NodePtr,
    h: usize,
    fp: &mut Fingerprint<K, V>,
) {
    // SAFETY: caller: live node.
    unsafe {
        let len = S::<K, V>::len(n);
        fp.nodes.push([
            n.as_ptr() as usize,
            h,
            len,
            S::<K, V>::cap(n),
            S::<K, V>::parent(n).map_or(0, |p| p.as_ptr() as usize),
            S::<K, V>::parent_idx(n),
        ]);
        for i in 0..len {
            fp.kvs.push((
                (*S::<K, V>::key(n, i)).clone(),
                (*S::<K, V>::val(n, i)).clone(),
            ));
        }
        if h > 0 {
            for i in 0..=len {
                if C::COUNTED {
                    // Counts ride along as pseudo-nodes: [count, edge, 0..].
                    fp.nodes
                        .push([S::<K, V>::count(n, i), i, usize::MAX, 0, 0, 0]);
                }
                fp_node::<K, V, C>(S::<K, V>::edge(n, i), h - 1, fp);
            }
        }
    }
}

fn assert_same<K: MakeKey, V: Debug + PartialEq, A: Allocator, C: Counting>(
    m: &BTreeMap<K, V, A, C>,
    model: &StdMap<K, V>,
) {
    assert_eq!(m.len(), model.len());
    assert!(m.iter().eq(model.iter()), "contents differ from the model");
    assert_eq!(m.first_key_value(), model.first_key_value());
    assert_eq!(m.last_key_value(), model.last_key_value());
}

// ------------------------------------------------------------ basics

#[test]
fn miri_basic_map_ops() {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<Big, u64, _>::new_in(a);
    assert_eq!(st.live.get(), 0, "new_in allocates nothing");
    let n: u32 = if cfg!(miri) { 60 } else { 600 };
    let mut model = StdMap::new();
    for i in 0..n {
        let k = (i * 7919) % n;
        assert_eq!(
            m.insert(Big::mk(k), u64::from(i)).unwrap(),
            model.insert(Big::mk(k), u64::from(i))
        );
        check(&m);
    }
    assert!(m.raw_parts().1 >= 2, "test should build a deep tree");
    assert_same(&m, &model);
    for i in 0..n {
        assert_eq!(m.get(&Big::mk(i)), model.get(&Big::mk(i)));
        assert_eq!(m.contains_key(&Big::mk(i)), model.contains_key(&Big::mk(i)));
    }
    *m.get_mut(&Big::mk(3)).unwrap() = 99;
    *model.get_mut(&Big::mk(3)).unwrap() = 99;
    for i in (0..n).rev().step_by(3) {
        assert_eq!(m.remove(&Big::mk(i)), model.remove(&Big::mk(i)));
        check(&m);
    }
    assert_same(&m, &model);
    while let Some(kv) = m.pop_first() {
        assert_eq!(Some(kv), model.pop_first());
        check(&m);
        if let Some(kv) = m.pop_last() {
            assert_eq!(Some(kv), model.pop_last());
            check(&m);
        }
    }
    assert!(m.is_empty());
    assert_eq!(st.live.get(), 0, "an emptied tree owns no node");
}

#[test]
fn empty_tree_allocates_nothing_and_last_removal_frees_root() {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<u32, u32, _>::new_in(a);
    assert_eq!(m.remove(&1), None);
    assert_eq!(m.pop_first(), None);
    assert_eq!(m.first_key_value(), None);
    m.clear();
    assert_eq!(st.allocs.get(), 0);
    m.insert(1, 1).unwrap();
    assert_eq!((st.allocs.get(), st.live.get()), (1, 1));
    assert_eq!(m.remove(&1), Some(1));
    assert_eq!(st.live.get(), 0);
    let mut s = BTreeSet::<u32, _>::new_in(TestAlloc(st.clone()));
    assert!(s.insert(5).unwrap());
    assert_eq!(s.take(&5), Some(5));
    assert_eq!(st.live.get(), 0);
}

#[test]
fn size_and_zst_allocator() {
    use core::mem::size_of;
    assert_eq!(size_of::<BTreeMap<u64, u64>>(), 4 * size_of::<usize>());
    assert_eq!(size_of::<BTreeSet<[u8; 40]>>(), 4 * size_of::<usize>());
    // Default and `new` agree.
    let m: BTreeMap<u8, u8> = BTreeMap::default();
    assert!(m.is_empty());
}

#[test]
fn plan_capacities_land_in_classes() {
    // Design §4.5 (24 B KBytes stand-in = [u8; 24]): full leaf and internal
    // node byte sizes are at most one class and leave no room for one more
    // element.
    fn row<K, V>(l_cap: usize, i_cap: usize) {
        assert_eq!(Plan::<K, V, Plain>::L_CAP, l_cap);
        assert_eq!(Plan::<K, V, Plain>::I_CAP, i_cap);
        use super::node::span_class;
        let leaf = Plan::<K, V, Plain>::LEAF_LAYOUT.size().get();
        let int = Plan::<K, V, Plain>::INTERNAL_LAYOUT.size().get();
        // One more element would not fit in the same class (ZSTs: fixed cap).
        if core::mem::size_of::<K>() + core::mem::size_of::<V>() > 0 {
            assert!(Slots::<K, V>::leaf_size(l_cap + 1) > span_class(leaf));
            assert!(Slots::<K, V>::internal_size(i_cap + 1, false) > span_class(int));
            if l_cap > super::node::MIN_CAP {
                assert_eq!(span_class(leaf), 512);
            }
            if i_cap > super::node::MIN_CAP {
                assert_eq!(span_class(int), 512);
            }
        }
        // Counted: same leaves; internal nodes carry one count per edge and
        // obey the same class rule.
        assert_eq!(Plan::<K, V, Counted>::L_CAP, l_cap);
        let ic = Plan::<K, V, Counted>::I_CAP;
        assert!(ic <= i_cap);
        let intc = Plan::<K, V, Counted>::INTERNAL_LAYOUT.size().get();
        assert_eq!(intc, Slots::<K, V>::internal_size(ic, true));
        if core::mem::size_of::<K>() + core::mem::size_of::<V>() > 0 {
            assert!(Slots::<K, V>::internal_size(ic + 1, true) > span_class(intc));
            if ic > super::node::MIN_CAP {
                assert_eq!(span_class(intc), 512);
            }
        }
    }
    row::<[u64; 4], ()>(15, 12); // zset ZKey 32 B
    row::<(u64, u64), ()>(31, 20); // id / expiry set
    row::<[u64; 3], (u32, u64)>(12, 10); // WATCH (24, 16)
    row::<(u64, u64), [u64; 5]>(8, 7); // PEL (16, 40)
    row::<u64, [u64; 7]>(7, 6); // determ-cache (8, 56)
    row::<Big, u64>(5, 5); // MIN_CAP
    row::<(), ()>(11, 11); // ZST
}

#[test]
#[cfg_attr(miri, ignore)]
fn span_class_matches_span_heap() {
    use forge_alloc::{HeapPages, SpanHeap};
    for n in 1..=(1usize << 20) {
        let l = NonZeroLayout::from_size_align(n, 1).unwrap();
        assert_eq!(
            Some(super::node::span_class(n)),
            SpanHeap::<&HeapPages>::class_size(l),
            "size {n}"
        );
    }
}

#[test]
fn borrowed_query_forms() {
    // `[u8]` lookups on a byte-string key.
    let mut s = BTreeSet::<Vec<u8>>::new();
    for w in ["delta", "alpha", "charlie", "bravo"] {
        assert!(s.insert(w.as_bytes().to_vec()).unwrap());
    }
    assert!(s.contains(&b"bravo"[..]));
    assert_eq!(s.get(&b"alpha"[..]).map(Vec::as_slice), Some(&b"alpha"[..]));
    assert_eq!(s.take(&b"charlie"[..]), Some(b"charlie".to_vec()));
    assert!(!s.remove(&b"charlie"[..]));
    assert_eq!(s.first().map(Vec::as_slice), Some(&b"alpha"[..]));

    // An unsized trait-object query, as determ-kv's `ZKeyView`.
    use core::borrow::Borrow;
    trait View {
        fn id(&self) -> u32;
    }
    impl PartialEq for dyn View + '_ {
        fn eq(&self, o: &Self) -> bool {
            self.id() == o.id()
        }
    }
    impl Eq for dyn View + '_ {}
    impl PartialOrd for dyn View + '_ {
        fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for dyn View + '_ {
        fn cmp(&self, o: &Self) -> Ordering {
            self.id().cmp(&o.id())
        }
    }
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct ZKey(u32, [u64; 3]);
    impl View for ZKey {
        fn id(&self) -> u32 {
            self.0
        }
    }
    impl<'a> Borrow<dyn View + 'a> for ZKey {
        fn borrow(&self) -> &(dyn View + 'a) {
            self
        }
    }
    struct Probe(u32);
    impl View for Probe {
        fn id(&self) -> u32 {
            self.0
        }
    }
    let mut z = BTreeSet::<ZKey>::new();
    for i in 0..100 {
        z.insert(ZKey(i * 2, [0; 3])).unwrap();
    }
    let p: &dyn View = &Probe(40);
    assert!(z.contains(p));
    assert_eq!(z.take(p).map(|k| k.0), Some(40));
    assert!(!z.contains(p));
    assert!(!z.remove(&Probe(41) as &dyn View));
    assert!(z.remove(&Probe(42) as &dyn View));
    assert_eq!(z.len(), 98);
}

#[test]
fn entry_api() {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<u32, String, _>::new_in(a);
    *m.entry(1).or_insert("a".into()).unwrap() += "!";
    assert_eq!(m.entry(1).or_insert("b".into()).unwrap(), "a!");
    m.entry(2).or_default().unwrap().push('x');
    let v = m.entry(3).or_insert_with_key(|k| format!("k{k}")).unwrap();
    assert_eq!(v, "k3");
    let e = m.entry(2).and_modify(|v| v.push('y'));
    assert_eq!(e.key(), &2);
    match m.entry(2) {
        Entry::Occupied(mut o) => {
            assert_eq!(o.get(), "xy");
            assert_eq!(o.insert("z".into()), "xy");
            assert_eq!(o.remove_entry(), (2, "z".into()));
        }
        Entry::Vacant(_) => panic!("present"),
    }
    match m.entry(9) {
        Entry::Vacant(v) => assert_eq!(v.into_key(), 9),
        Entry::Occupied(_) => panic!("absent"),
    }
    assert_eq!(format!("{m:?}"), r#"{1: "a!", 3: "k3"}"#);
    drop(m);
    assert_eq!(st.live.get(), 0);
}

#[test]
fn set_ops_and_traits() {
    let mut s = BTreeSet::<u32>::new();
    let mut model = std::collections::BTreeSet::new();
    for i in 0..500u32 {
        let k = (i * 37) % 211;
        assert_eq!(s.insert(k).unwrap(), model.insert(k));
    }
    assert_eq!(format!("{s:?}"), format!("{model:?}"));
    assert_eq!(s.first(), model.first());
    assert_eq!(s.last(), model.last());
    assert_eq!(s.replace(5).unwrap(), Some(5));
    assert_eq!(s.replace(1000).unwrap(), None);
    model.insert(1000);
    assert_eq!(s.pop_last(), model.pop_last());
    assert_eq!(s.pop_first(), model.pop_first());
    let mut t = BTreeSet::<u32>::new();
    for k in model.iter().rev() {
        t.insert(*k).unwrap();
    }
    assert_eq!(s, t);
    t.remove(&100);
    assert_ne!(s, t);
    s.clear();
    assert!(s.is_empty());
    check(s.as_map());
}

#[test]
fn zst_keys_and_values() {
    let mut s = BTreeSet::<()>::new();
    assert!(s.insert(()).unwrap());
    assert!(!s.insert(()).unwrap());
    assert_eq!(s.len(), 1);
    assert_eq!(s.pop_first(), Some(()));
    assert!(s.is_empty());
}

/// A zero-sized key that compares `Less` than everything, so every insert
/// lands at the front and a ZST-only tree (`SLOT == 0`, header-only leaf
/// blocks) grows to several levels. Counts its drops. With `ALIGN64` the
/// ZST is over-aligned (keys start at offset 64, not 16).
#[derive(Debug)]
struct ZLess<const ALIGN64: bool>;

std::thread_local! {
    static ZDROPS: Cell<usize> = const { Cell::new(0) };
}

impl<const A: bool> PartialEq for ZLess<A> {
    fn eq(&self, _: &Self) -> bool {
        false
    }
}
impl<const A: bool> Eq for ZLess<A> {}
impl<const A: bool> PartialOrd for ZLess<A> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl<const A: bool> Ord for ZLess<A> {
    fn cmp(&self, _: &Self) -> Ordering {
        Ordering::Less
    }
}
impl<const A: bool> Drop for ZLess<A> {
    fn drop(&mut self) {
        ZDROPS.with(|d| d.set(d.get() + 1));
    }
}

#[repr(C, align(64))]
#[derive(Debug)]
struct Z64(ZLess<true>);

impl PartialEq for Z64 {
    fn eq(&self, _: &Self) -> bool {
        false
    }
}
impl Eq for Z64 {}
impl PartialOrd for Z64 {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Z64 {
    fn cmp(&self, _: &Self) -> Ordering {
        Ordering::Less
    }
}

fn zst_deep<K: Ord + Debug, C: Counting>(mk: impl Fn() -> K) {
    assert_eq!(core::mem::size_of::<K>(), 0);
    ZDROPS.with(|d| d.set(0));
    let n = if cfg!(miri) { 150 } else { 3000 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, (), _, C>::new_in(a);
    for i in 0..n {
        assert_eq!(m.insert(mk(), ()).ok(), Some(None));
        if i % 16 == 0 {
            check(&m);
        }
    }
    check(&m);
    assert_eq!(m.len(), n);
    assert!(m.raw_parts().1 >= 2, "ZST tree did not get deep");
    // Fixed-offset edges / counts of a ZST internal node (no key or value
    // bytes before the edges).
    assert!(check_ic_offsets(&m) > 0);
    let (k, ()) = m.first_key_value().unwrap();
    assert_eq!(k as *const K as usize % core::mem::align_of::<K>(), 0);
    for i in 0..n / 2 {
        let kv = if i % 2 == 0 {
            m.pop_first()
        } else {
            m.pop_last()
        };
        assert!(kv.is_some());
        if i % 16 == 0 {
            check(&m);
        }
    }
    check(&m);
    assert_eq!(m.len(), n - n / 2);
    assert_eq!(ZDROPS.with(Cell::get), n / 2);
    drop(m);
    assert_eq!(ZDROPS.with(Cell::get), n, "every ZST key dropped once");
    assert_eq!(st.live.get(), 0);
}

#[test]
fn miri_zst_deep_tree() {
    zst_deep::<_, Plain>(|| ZLess::<false>);
    zst_deep::<_, Plain>(|| Z64(ZLess));
}

#[test]
fn miri_counted_zst_deep_tree() {
    // The counts array of a ZST internal node (`I_CAP = ZST_CAP`, no key or
    // value bytes): `check` verifies every count (I9).
    zst_deep::<_, Counted>(|| ZLess::<false>);
    zst_deep::<_, Counted>(|| Z64(ZLess));
}

#[repr(align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct A64(u32);

fn over_aligned<K: MakeKey, V: Debug + PartialEq, C: Counting>(mkv: impl Fn(u32) -> V, keys: u32) {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, V, _, C>::new_in(a);
    let mut model = StdMap::new();
    let n = if cfg!(miri) { keys.min(60) } else { keys };
    for i in 0..n {
        let k = (i * 37) % n;
        let fresh = m.insert(K::mk(k), mkv(k)).ok().map(|old| old.is_none());
        assert_eq!(fresh, Some(model.insert(K::mk(k), ()).is_none()));
    }
    check(&m);
    assert!(m.raw_parts().1 >= 1);
    let aligned = |k: &K, v: &V| {
        k as *const K as usize % core::mem::align_of::<K>() == 0
            && v as *const V as usize % core::mem::align_of::<V>() == 0
    };
    assert!(m.iter().all(|(k, v)| aligned(k, v)));
    for i in (0..n).step_by(2) {
        assert_eq!(m.remove(&K::mk(i)), Some(mkv(i)));
        model.remove(&K::mk(i));
    }
    check(&m);
    assert!(m.iter().map(|(k, _)| k).eq(model.keys()));
    assert!(m.iter().all(|(k, v)| aligned(k, v)));
    drop(m);
    assert_eq!(st.live.get(), 0);
}

impl MakeKey for u8 {
    fn mk(k: u32) -> Self {
        u8::try_from(k).unwrap()
    }
}

impl MakeKey for A64 {
    fn mk(k: u32) -> Self {
        A64(k)
    }
}

#[test]
fn miri_over_aligned_keys_and_values() {
    over_aligned::<A64, u8, Plain>(|k| k as u8, 200);
    over_aligned::<u8, A64, Plain>(A64, 200);
    over_aligned::<u32, A64, Plain>(A64, 400);
}

#[test]
fn miri_counted_over_aligned_keys_and_values() {
    // Counts after the edges of an over-aligned internal node; `check`
    // verifies every count (I9), Miri every access.
    over_aligned::<A64, u8, Counted>(|k| k as u8, 200);
    over_aligned::<u8, A64, Counted>(A64, 200);
    over_aligned::<u32, A64, Counted>(A64, 400);
}

// ------------------------------------------------------------ model test

#[derive(Clone, Debug)]
enum Op {
    Insert(u32, u64),
    Remove(u32),
    Get(u32),
    GetMut(u32, u64),
    PopFirst,
    PopLast,
    OrInsert(u32, u64),
    OrInsertWith(u32, u64),
    EntryRemove(u32),
    Clear,
    // B-3
    Range(Bnd, Bnd, u8),
    Retain(u64),
    Drain(Bnd, Bnd, usize),
    Move(u32, u32),
    IterMix(u8),
    Rekey(u32, u32),
    // B-4 (`Counted` only; no-ops on `Plain`)
    DrainIdx(usize, usize, usize),
    NthMut(usize, u64),
}

/// A range bound over test keys.
#[derive(Clone, Copy, Debug)]
enum Bnd {
    Inc(u32),
    Exc(u32),
    Unb,
}

impl Bnd {
    fn mk<K: MakeKey>(self) -> Bound<K> {
        match self {
            Bnd::Inc(k) => Bound::Included(K::mk(k)),
            Bnd::Exc(k) => Bound::Excluded(K::mk(k)),
            Bnd::Unb => Bound::Unbounded,
        }
    }
}

fn as_ref_bound<K>(b: &Bound<K>) -> Bound<&K> {
    match b {
        Bound::Included(k) => Bound::Included(k),
        Bound::Excluded(k) => Bound::Excluded(k),
        Bound::Unbounded => Bound::Unbounded,
    }
}

/// Whether `k` lies within `(lo, hi)` (never panics, unlike `std` ranges).
fn in_bounds<K: Ord>(k: &K, lo: &Bound<K>, hi: &Bound<K>) -> bool {
    let above = match lo {
        Bound::Included(x) => k >= x,
        Bound::Excluded(x) => k > x,
        Bound::Unbounded => true,
    };
    let below = match hi {
        Bound::Included(x) => k <= x,
        Bound::Excluded(x) => k < x,
        Bound::Unbounded => true,
    };
    above && below
}

/// Walk `it` taking from the front or back as the bits of `pattern` say,
/// and check against `expect` (in order).
fn check_mixed<T: PartialEq + Debug>(
    mut it: impl DoubleEndedIterator<Item = T>,
    expect: &[T],
    pattern: u64,
) {
    let (mut lo, mut hi) = (0, expect.len());
    let mut bit = 0;
    loop {
        let back = (pattern >> (bit % 64)) & 1 == 1;
        bit += 1;
        let got = if back { it.next_back() } else { it.next() };
        match got {
            None => {
                assert_eq!(lo, hi, "iterator ended early");
                assert!(it.next().is_none() && it.next_back().is_none(), "not fused");
                return;
            }
            Some(x) => {
                assert!(lo < hi, "iterator yielded too much");
                if back {
                    hi -= 1;
                    assert_eq!(x, expect[hi]);
                } else {
                    assert_eq!(x, expect[lo]);
                    lo += 1;
                }
            }
        }
    }
}

fn apply<K: MakeKey, A: Allocator, C: Counting>(
    m: &mut BTreeMap<K, u64, A, C>,
    model: &mut StdMap<K, u64>,
    op: &Op,
) where
    BTreeMap<K, u64, A, C>: IdxOps<K>,
{
    match *op {
        Op::DrainIdx(a, b, take) => m.drain_idx(model, a, b, take),
        Op::NthMut(i, v) => m.nth_mut_set(model, i, v),
        Op::Insert(k, v) => assert_eq!(m.insert(K::mk(k), v).unwrap(), model.insert(K::mk(k), v)),
        Op::Remove(k) => assert_eq!(m.remove_entry(&K::mk(k)), model.remove_entry(&K::mk(k))),
        Op::Get(k) => assert_eq!(m.get_key_value(&K::mk(k)), model.get_key_value(&K::mk(k))),
        Op::GetMut(k, v) => {
            if let Some(x) = m.get_mut(&K::mk(k)) {
                *x = v;
            }
            if let Some(x) = model.get_mut(&K::mk(k)) {
                *x = v;
            }
        }
        Op::PopFirst => assert_eq!(m.pop_first(), model.pop_first()),
        Op::PopLast => assert_eq!(m.pop_last(), model.pop_last()),
        Op::OrInsert(k, v) => {
            assert_eq!(
                *m.entry(K::mk(k)).or_insert(v).unwrap(),
                *model.entry(K::mk(k)).or_insert(v)
            );
        }
        Op::OrInsertWith(k, v) => {
            let got = m.entry(K::mk(k)).or_insert_with(|| v).unwrap();
            *got += 1;
            *model.entry(K::mk(k)).or_insert_with(|| v) += 1;
        }
        Op::EntryRemove(k) => {
            let got = match m.entry(K::mk(k)) {
                Entry::Occupied(o) => Some(o.remove_entry()),
                Entry::Vacant(_) => None,
            };
            assert_eq!(got, model.remove_entry(&K::mk(k)));
        }
        Op::Clear => {
            m.clear();
            model.clear();
        }
        Op::Range(lo, hi, pat) => {
            let (lo, hi) = (lo.mk::<K>(), hi.mk::<K>());
            let expect: Vec<_> = model
                .iter()
                .filter(|(k, _)| in_bounds(*k, &lo, &hi))
                .collect();
            let r = m.range::<K, _>((as_ref_bound(&lo), as_ref_bound(&hi)));
            check_mixed(r, &expect, u64::from(pat) * 0x0101_0101_0101_0101);
        }
        Op::Retain(seed) => {
            let keep = |v: &u64| (v ^ seed) % 3 != 0;
            m.retain(|_, v| {
                *v = v.wrapping_add(1);
                keep(v)
            });
            model.retain(|_, v| {
                *v = v.wrapping_add(1);
                keep(v)
            });
        }
        Op::Drain(lo, hi, take) => {
            let (lo, hi) = (lo.mk::<K>(), hi.mk::<K>());
            let expect: Vec<_> = model
                .iter()
                .filter(|(k, _)| in_bounds(*k, &lo, &hi))
                .map(|(k, v)| (k.clone(), *v))
                .collect();
            let mut d = m.drain_range::<K, _>((as_ref_bound(&lo), as_ref_bound(&hi)));
            assert_eq!(d.len(), expect.len());
            let got: Vec<_> = d.by_ref().take(take).collect();
            assert_eq!(got[..], expect[..take.min(expect.len())]);
            drop(d);
            for (k, _) in &expect {
                model.remove(k);
            }
        }
        Op::Move(from, to) => {
            let mut r = m.try_reserve_insert().unwrap();
            if let Some(v) = r.remove(&K::mk(from)) {
                let old = r.insert(K::mk(to), v);
                let mv = model.remove(&K::mk(from)).unwrap();
                assert_eq!(old, model.insert(K::mk(to), mv));
            } else {
                assert!(!model.contains_key(&K::mk(from)));
            }
        }
        Op::Rekey(from, to) => {
            let probe = K::mk(to);
            let r = m.try_replace_key(&K::mk(from), |k| probe.cmp(k), |_, v| (K::mk(to), v));
            match model.remove(&K::mk(from)) {
                None => assert_eq!(r, Ok(None)),
                Some(v) => assert_eq!(r, Ok(Some(model.insert(K::mk(to), v)))),
            }
        }
        Op::IterMix(pat) => {
            let expect: Vec<_> = model.iter().collect();
            let pat = u64::from(pat) * 0x0101_0101_0101_0101;
            check_mixed(m.iter(), &expect, pat);
            assert_eq!(m.iter().len(), expect.len());
            let keys: Vec<_> = model.keys().collect();
            check_mixed(m.keys(), &keys, !pat);
            let vals: Vec<_> = model.values().collect();
            check_mixed(m.values(), &vals, pat.rotate_left(3));
            for (_, v) in m.iter_mut().rev().step_by(2) {
                *v ^= 1;
            }
            for (_, v) in model.iter_mut().rev().step_by(2) {
                *v ^= 1;
            }
        }
    }
}

fn run_model<K: MakeKey>(ops: &[Op]) {
    run_model_in::<K, Plain>(ops);
}

fn run_model_in<K: MakeKey, C: Counting>(ops: &[Op])
where
    BTreeMap<K, u64, TestAlloc, C>: IdxOps<K> + Stats<K, u64>,
{
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, u64, _, C>::new_in(a);
    let mut model = StdMap::new();
    for op in ops {
        apply(&mut m, &mut model, op);
        check(&m);
        assert_same(&m, &model);
        m.check_stats(&model);
    }
    m.clear();
    assert_eq!(st.live.get(), 0, "clear frees every node");
}

mod model {
    use super::*;
    use proptest::prelude::*;

    /// `Clear` must stay rare (~1 op in 1000): at weight parity it emptied
    /// the tree every ~26 ops, so `u32` trees never grew past one split and
    /// 128 B-key trees past height 2 (deep merges/steals went untested).
    fn op(keys: u32) -> impl Strategy<Value = Op> {
        prop_oneof![
            320 => (0..keys, any::<u64>()).prop_map(|(k, v)| Op::Insert(k, v)),
            200 => (0..keys).prop_map(Op::Remove),
            80 => (0..keys).prop_map(Op::Get),
            40 => (0..keys, any::<u64>()).prop_map(|(k, v)| Op::GetMut(k, v)),
            40 => Just(Op::PopFirst),
            40 => Just(Op::PopLast),
            80 => (0..keys, any::<u64>()).prop_map(|(k, v)| Op::OrInsert(k, v)),
            40 => (0..keys, any::<u64>()).prop_map(|(k, v)| Op::OrInsertWith(k, v)),
            40 => (0..keys).prop_map(Op::EntryRemove),
            1 => Just(Op::Clear),
            20 => (bnd(keys), bnd(keys), any::<u8>()).prop_map(|(a, b, p)| Op::Range(a, b, p)),
            2 => any::<u64>().prop_map(Op::Retain),
            6 => (bnd(keys), bnd(keys), 0..40usize).prop_map(|(a, b, t)| Op::Drain(a, b, t)),
            30 => (0..keys, 0..keys).prop_map(|(a, b)| Op::Move(a, b)),
            30 => (0..keys, 0..keys).prop_map(|(a, b)| Op::Rekey(a, b)),
            5 => any::<u8>().prop_map(Op::IterMix),
            6 => (0..keys as usize, 0..keys as usize, 0..40usize).prop_map(|(a, b, t)| Op::DrainIdx(a, b, t)),
            20 => (0..keys as usize, any::<u64>()).prop_map(|(i, v)| Op::NthMut(i, v)),
        ]
    }

    /// Make every `Insert` key larger than the previous one.
    fn ascending(ops: Vec<Op>) -> Vec<Op> {
        ops.into_iter()
            .enumerate()
            .map(|(i, op)| match op {
                Op::Insert(_, v) => Op::Insert(i as u32, v),
                o => o,
            })
            .collect()
    }

    fn bnd(keys: u32) -> impl Strategy<Value = Bnd> {
        prop_oneof![
            (0..keys + 1).prop_map(Bnd::Inc),
            (0..keys + 1).prop_map(Bnd::Exc),
            Just(Bnd::Unb),
        ]
    }

    fn cfg() -> ProptestConfig {
        ProptestConfig {
            cases: 128,
            failure_persistence: None,
            ..ProptestConfig::default()
        }
    }

    proptest! {
        #![proptest_config(cfg())]

        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_big_keys(ops in prop::collection::vec(op(400), 1..1500)) {
            run_model::<Big>(&ops);
        }

        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_small_keys(ops in prop::collection::vec(op(3000), 1..3000)) {
            run_model::<u32>(&ops);
        }

        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_dense_collisions(ops in prop::collection::vec(op(16), 1..400)) {
            run_model::<Big>(&ops);
        }

        /// Ascending inserts mixed with every other op: append splits and
        /// underfull right-spine nodes under removals, drains and re-keys.
        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_ascending(ops in prop::collection::vec(op(3000), 1..3000)) {
            run_model::<u32>(&ascending(ops));
        }

        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_counted_ascending(ops in prop::collection::vec(op(400), 1..1500)) {
            run_model_in::<Big, Counted>(&ascending(ops));
        }

        /// Small trees around the tier boundaries (grow and shrink).
        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_small_trees(ops in prop::collection::vec(op(48), 1..1500)) {
            run_model::<u32>(&ops);
            run_model_in::<u32, Counted>(&ops);
        }

        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_counted_big_keys(ops in prop::collection::vec(op(400), 1..1500)) {
            run_model_in::<Big, Counted>(&ops);
        }

        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_counted_small_keys(ops in prop::collection::vec(op(3000), 1..3000)) {
            run_model_in::<u32, Counted>(&ops);
        }

        #[test]
        #[cfg_attr(miri, ignore)]
        fn model_counted_dense_collisions(ops in prop::collection::vec(op(16), 1..400)) {
            run_model_in::<Big, Counted>(&ops);
        }
    }
}

/// Deterministic op stream for Miri (no proptest machinery).
fn xorshift_ops(seed: u64, n: usize, keys: u32) -> Vec<Op> {
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    (0..n)
        .map(|_| {
            let r = next();
            let k = (r >> 8) as u32 % keys;
            match r % 21 {
                0..=7 => Op::Insert(k, r),
                8..=12 => Op::Remove(k),
                13 => Op::Get(k),
                14 => Op::GetMut(k, r),
                15 => Op::PopFirst,
                16 => Op::PopLast,
                17 => Op::OrInsert(k, r),
                18 => Op::OrInsertWith(k, r),
                19 => match (r >> 40) % 8 {
                    0 => Op::Range(Bnd::Inc(k), Bnd::Exc((r >> 48) as u32 % keys), r as u8),
                    1 => Op::Range(Bnd::Exc(k), Bnd::Inc((r >> 48) as u32 % keys), r as u8),
                    2 => Op::Drain(Bnd::Inc(k), Bnd::Inc(k + 8), (r >> 50) as usize % 6),
                    3 => Op::Retain(r),
                    4 => Op::IterMix(r as u8),
                    5 => Op::Rekey(k, (r >> 48) as u32 % keys),
                    _ => Op::Move(k, (r >> 48) as u32 % keys),
                },
                _ => Op::EntryRemove(k),
            }
        })
        .collect()
}

#[test]
fn miri_model_deterministic() {
    let n = if cfg!(miri) { 250 } else { 20_000 };
    run_model::<Big>(&xorshift_ops(0x9e37_79b9_7f4a_7c15, n, 120));
    run_model::<u32>(&xorshift_ops(0xdead_beef, n, 200));
}

// ------------------------------------------------------------ fault injection

/// For every probe and every allocation count `n`, refuse the `n`-th
/// allocation: the insert must fail with the tree bit-for-bit unchanged
/// and no block leaked, until it succeeds using exactly `n` allocations.
fn fault_insert_all<K: MakeKey>(size: u32) {
    fault_insert_all_in::<K, Plain>(size);
}

fn fault_insert_all_in<K: MakeKey, C: Counting>(size: u32)
where
    BTreeMap<K, u64, TestAlloc, C>: Stats<K, u64>,
{
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, u64, _, C>::new_in(a);
    let mut model = StdMap::new();
    let mut saw_root_split = false;
    let mut max_used = 0;
    let probes = (0..size)
        .map(|i| (i * 7) % size * 2 + 1)
        .chain((0..size).map(|i| i * 2));
    for p in probes {
        let h_before = m.raw_parts().1;
        let had_root = m.raw_parts().0.is_some();
        let mut n = 0;
        loop {
            let fp = fingerprint(&m);
            let (live, allocs) = (st.live.get(), st.allocs.get());
            st.budget.set(Some(n));
            let r = m.insert(K::mk(p), u64::from(p));
            st.budget.set(None);
            match r {
                Err(e) => {
                    assert_eq!(
                        e.into_inner(),
                        (K::mk(p), u64::from(p)),
                        "input handed back"
                    );
                    assert_eq!(fingerprint(&m), fp, "failed insert changed the tree");
                    assert_eq!(st.live.get(), live, "failed insert leaked");
                    n += 1;
                    assert!(n <= h_before + 2, "insert needs at most h + 2 nodes");
                }
                Ok(old) => {
                    assert_eq!(old, model.insert(K::mk(p), u64::from(p)));
                    let used = st.allocs.get() - allocs;
                    assert_eq!(used, n, "reservation is exact");
                    max_used = max_used.max(used);
                    if had_root && used == h_before + 2 {
                        saw_root_split = true;
                    }
                    break;
                }
            }
        }
        check(&m);
    }
    assert_same(&m, &model);
    m.check_stats(&model);
    assert!(
        saw_root_split,
        "no probe exercised a full split chain to the root"
    );
    assert!(max_used >= 3);
}

#[test]
fn miri_fault_insert_every_allocation_big() {
    fault_insert_all::<Big>(if cfg!(miri) { 24 } else { 400 });
}

#[test]
#[cfg_attr(miri, ignore)]
fn fault_insert_every_allocation_small() {
    fault_insert_all::<u32>(3000);
}

#[test]
fn miri_fault_entry_and_set() {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<Big, u64, _>::new_in(a);
    // One full leaf (Big keys: L_CAP = 5), so every new key needs a split.
    for i in 0..5u32 {
        m.insert(Big::mk(i * 2), 0).unwrap();
    }
    // Refuse every allocation: inserts that need nodes fail cleanly.
    st.budget.set(Some(0));
    let mut called = false;
    let mut failures = 0;
    for p in (1..12).step_by(2) {
        match m.entry(Big::mk(p)).or_insert_with(|| {
            called = true;
            7
        }) {
            Ok(_) => {
                m.remove(&Big::mk(p));
            }
            Err(e) => {
                failures += 1;
                assert_eq!(e.into_inner(), Big::mk(p));
                assert!(!called, "f ran before the reservation succeeded");
            }
        }
        if let Err(e) = m.entry(Big::mk(p)).or_insert(5) {
            assert_eq!(e.into_inner(), (Big::mk(p), 5));
        } else {
            m.remove(&Big::mk(p));
        }
        if let Entry::Vacant(v) = m.entry(Big::mk(p)) {
            if let Err(e) = v.insert(6) {
                assert_eq!(e.into_inner().1, 6);
            } else {
                m.remove(&Big::mk(p));
            }
        }
    }
    assert!(failures > 0);
    st.budget.set(None);
    check(&m);
    assert_eq!(m.len(), 5);

    // A panicking value closure frees the reservation; the map is unchanged.
    let fp = fingerprint(&m);
    let live = st.live.get();
    for p in (1..12).step_by(2) {
        let r = catch_unwind(AssertUnwindSafe(|| {
            let _ = m
                .entry(Big::mk(p))
                .or_insert_with(|| panic!("value closure"));
        }));
        assert!(r.is_err());
        assert_eq!(fingerprint(&m), fp);
        assert_eq!(st.live.get(), live, "reservation leaked on panic");
    }

    // Set insert hands the element back.
    let mut s = BTreeSet::<Big, _>::new_in(TestAlloc(st.clone()));
    st.budget.set(Some(0));
    assert_eq!(s.insert(Big::mk(1)).unwrap_err().into_inner(), Big::mk(1));
    assert_eq!(s.replace(Big::mk(1)).unwrap_err().into_inner(), Big::mk(1));
    st.budget.set(None);
    assert!(s.is_empty());
}

// ------------------------------------------------------------ panic injection

std::thread_local! {
    /// `Some(n)`: the n-th following comparison panics.
    static CMP_FUSE: Cell<Option<usize>> = const { Cell::new(None) };
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Fused(u32, [u64; 15]);

impl PartialOrd for Fused {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Fused {
    fn cmp(&self, o: &Self) -> Ordering {
        CMP_FUSE.with(|f| match f.get() {
            Some(0) => {
                f.set(None);
                panic!("Ord fuse");
            }
            Some(n) => f.set(Some(n - 1)),
            None => {}
        });
        self.0.cmp(&o.0)
    }
}
impl MakeKey for Fused {
    fn mk(k: u32) -> Self {
        Fused(k, [0; 15])
    }
}

#[test]
fn miri_panic_in_ord_leaves_tree_unchanged() {
    panic_in_ord::<Plain>();
}

#[test]
fn miri_counted_panic_in_ord_leaves_tree_unchanged() {
    panic_in_ord::<Counted>();
}

fn panic_in_ord<C: Counting>() {
    let size = if cfg!(miri) { 30 } else { 200 };
    type FusedOp<C> = Box<dyn Fn(&mut BTreeMap<Fused, u64, TestAlloc, C>)>;
    let ops: Vec<FusedOp<C>> = vec![
        Box::new(|m| drop(m.insert(Fused::mk(1001), 1))),
        Box::new(|m| drop(m.insert(Fused::mk(10), 1))),
        Box::new(|m| assert!(m.remove(&Fused::mk(10)).is_some())),
        Box::new(|m| assert!(m.remove(&Fused::mk(1001)).is_none())),
        Box::new(|m| drop(m.entry(Fused::mk(1001)).or_insert(3))),
        Box::new(|m| assert!(m.get(&Fused::mk(20)).is_some())),
    ];
    for (oi, op) in ops.iter().enumerate() {
        for fuse in 0..12 {
            let (st, a) = test_alloc();
            let mut m = BTreeMap::<Fused, u64, _, C>::new_in(a);
            for i in 0..size {
                m.insert(Fused::mk(i * 2), 0).unwrap();
            }
            let fp = fingerprint(&m);
            let live = st.live.get();
            CMP_FUSE.with(|f| f.set(Some(fuse)));
            let r = catch_unwind(AssertUnwindSafe(|| op(&mut m)));
            CMP_FUSE.with(|f| f.set(None));
            check(&m);
            if r.is_err() {
                assert_eq!(fingerprint(&m), fp, "op {oi} fuse {fuse}: tree changed");
                assert_eq!(st.live.get(), live, "op {oi} fuse {fuse}: leak");
            }
            drop(m);
            assert_eq!(st.live.get(), 0);
        }
    }
}

/// A value that logs its drop and can be armed to panic in `Drop`.
struct Tracked {
    id: u32,
    log: Rc<RefCell<Vec<u32>>>,
    panic: bool,
    /// The tree's allocator must still be alive when this drops (Q14).
    alloc_state: Option<Rc<State>>,
    order_ok: Rc<Cell<bool>>,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
        if let Some(st) = &self.alloc_state {
            if st.handle_drops.get() != 0 {
                self.order_ok.set(false);
            }
        }
        if self.panic {
            panic!("Drop fuse");
        }
    }
}

type TrackedMap = (
    Rc<State>,
    BTreeMap<u32, Tracked, TestAlloc>,
    Rc<RefCell<Vec<u32>>>,
    Rc<Cell<bool>>,
);

fn tracked_map(n: u32, panic_at: Option<u32>) -> TrackedMap {
    let (st, a) = test_alloc();
    let log = Rc::new(RefCell::new(Vec::new()));
    let ok = Rc::new(Cell::new(true));
    let mut m = BTreeMap::new_in(a);
    for i in 0..n {
        let t = Tracked {
            id: i,
            log: log.clone(),
            panic: panic_at == Some(i),
            alloc_state: Some(st.clone()),
            order_ok: ok.clone(),
        };
        assert!(m.insert(i, t).is_ok());
    }
    (st, m, log, ok)
}

fn assert_each_dropped_once(log: &RefCell<Vec<u32>>, n: u32) {
    let mut ids = log.borrow().clone();
    ids.sort_unstable();
    assert_eq!(
        ids,
        (0..n).collect::<Vec<_>>(),
        "every element dropped exactly once"
    );
}

#[test]
fn miri_panic_in_drop_clear_and_drop() {
    let n = if cfg!(miri) { 40 } else { 600 };
    // clear(): the panic propagates, every other element is still dropped,
    // every node freed, the map left empty and usable.
    let (st, mut m, log, _) = tracked_map(n, Some(n / 2));
    assert!(catch_unwind(AssertUnwindSafe(|| m.clear())).is_err());
    assert_each_dropped_once(&log, n);
    assert!(m.is_empty());
    assert_eq!(st.live.get(), 0);
    assert!(m.insert(1, plain_tracked()).is_ok());
    drop(m);

    // drop(): same guarantees.
    let (st, m, log, _) = tracked_map(n, Some(3));
    assert!(catch_unwind(AssertUnwindSafe(move || drop(m))).is_err());
    assert_each_dropped_once(&log, n);
    assert_eq!(st.live.get(), 0);
}

fn plain_tracked() -> Tracked {
    Tracked {
        id: u32::MAX,
        log: Rc::new(RefCell::new(Vec::new())),
        panic: false,
        alloc_state: None,
        order_ok: Rc::new(Cell::new(true)),
    }
}

#[test]
fn miri_elements_drop_before_allocator() {
    let n = if cfg!(miri) { 40 } else { 600 };
    let (st, m, log, ok) = tracked_map(n, None);
    drop(m);
    assert!(
        ok.get(),
        "an element was dropped after the tree's allocator"
    );
    assert_eq!(st.handle_drops.get(), 1);
    assert_each_dropped_once(&log, n);
    assert_eq!(st.live.get(), 0);
    // clear keeps the allocator; removed values are returned, not dropped.
    let (st, mut m, log, ok) = tracked_map(n, None);
    let v = m.remove(&5).unwrap();
    m.clear();
    assert!(ok.get());
    assert_eq!(st.handle_drops.get(), 0);
    assert_eq!(log.borrow().len(), n as usize - 1);
    drop(v);
}

// ------------------------------------------------------------ SpanHeap accounting

#[test]
#[cfg_attr(miri, ignore)]
fn span_heap_in_use_returns_to_zero() {
    use forge_alloc::{HeapPages, SpanHeap};
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);
    {
        let mut m = BTreeMap::<u64, [u64; 7], _>::new_in(heap.clone());
        let mut s = BTreeSet::<Big, _>::new_in(heap.clone());
        for i in 0..20_000u64 {
            let k = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            m.insert(k, [i; 7]).unwrap();
            s.insert(Big::mk(k as u32)).unwrap();
        }
        assert!(heap.stats().in_use > 0);
        for i in 0..10_000u64 {
            let k = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            m.remove(&k);
            s.remove(&Big::mk(k as u32));
        }
        check(&m);
        m.clear();
        s.clear();
        assert_eq!(heap.stats().in_use, 0, "clear returns every node");
        for i in 0..5_000u64 {
            m.insert(i, [i; 7]).unwrap();
            s.insert(Big::mk(i as u32)).unwrap();
        }
        assert!(heap.stats().in_use > 0);
    }
    assert_eq!(heap.stats().in_use, 0, "drop returns every node");
}

#[test]
fn layouts_match_allocations() {
    // The tree frees with the exact layout it allocated: a layout check in
    // the deallocator catches any mismatch.
    #[derive(Clone)]
    struct Strict(Rc<RefCell<Vec<(usize, Layout)>>>);
    // SAFETY: global heap; checks the layout on every free.
    unsafe impl Deallocator for Strict {
        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
            let mut v = self.0.borrow_mut();
            let i = v
                .iter()
                .position(|(p, _)| *p == ptr.as_ptr() as usize)
                .expect("unknown block");
            assert_eq!(
                v.swap_remove(i).1,
                layout.to_layout(),
                "freed with a different layout"
            );
            // SAFETY: allocated below with this layout.
            unsafe { std::alloc::dealloc(ptr.as_ptr(), layout.to_layout()) }
        }
    }
    // SAFETY: global heap.
    unsafe impl Allocator for Strict {
        fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
            // SAFETY: non-zero size.
            let p =
                NonNull::new(unsafe { std::alloc::alloc(layout.to_layout()) }).ok_or(AllocError)?;
            self.0
                .borrow_mut()
                .push((p.as_ptr() as usize, layout.to_layout()));
            Ok(NonNull::slice_from_raw_parts(p, layout.size().get()))
        }
    }
    // SAFETY: as `TestAlloc`.
    unsafe impl MoveStable for Strict {}
    let blocks = Rc::new(RefCell::new(Vec::new()));
    let mut m = BTreeMap::<Big, u8, _>::new_in(Strict(blocks.clone()));
    for i in 0..300 {
        m.insert(Big::mk(i), 0).unwrap();
    }
    for i in (0..300).step_by(2) {
        m.remove(&Big::mk(i));
    }
    drop(m);
    assert!(blocks.borrow().is_empty());
}

// ============================================================ B-3

/// A `Big`-keyed map with keys `0, 2, 4, ..` (`n` of them) on a test
/// allocator, plus the std model.
fn even_map(n: u32) -> (Rc<State>, BTreeMap<Big, u64, TestAlloc>, StdMap<Big, u64>) {
    even_map_in::<Plain>(n)
}

/// A `Big`-keyed map on the test allocator, in either counting mode.
type BigMap<C> = BTreeMap<Big, u64, TestAlloc, C>;

/// [`even_map`] for either counting mode.
fn even_map_in<C: Counting>(n: u32) -> (Rc<State>, BigMap<C>, StdMap<Big, u64>) {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _, C>::new_in(a);
    let mut model = StdMap::new();
    for i in 0..n {
        m.insert(Big::mk(2 * i), u64::from(i)).unwrap();
        model.insert(Big::mk(2 * i), u64::from(i));
    }
    (st, m, model)
}

// ------------------------------------------------------------ iterators

#[test]
fn miri_iterators() {
    let n = if cfg!(miri) { 40 } else { 700 };
    let (st, mut m, mut model) = even_map(n);
    assert!(m.raw_parts().1 >= 2, "want a tree of height >= 2");
    let expect: Vec<_> = model.iter().collect();
    for pat in [
        0,
        u64::MAX,
        0xaaaa_aaaa_aaaa_aaaa,
        0x0f0f_0f0f_0f0f_0f0f,
        0x1234_5678_9abc_def1,
    ] {
        check_mixed(m.iter(), &expect, pat);
        check_mixed((&m).into_iter(), &expect, pat);
    }
    let mut it = m.iter();
    assert_eq!(it.len(), n as usize);
    it.next();
    it.next_back();
    assert_eq!(it.len(), n as usize - 2);
    assert_eq!(it.clone().count(), n as usize - 2);
    assert_eq!(it.size_hint(), (n as usize - 2, Some(n as usize - 2)));
    assert_eq!(m.iter().last(), model.iter().last());
    assert!(m.keys().eq(model.keys()));
    assert!(m.keys().rev().eq(model.keys().rev()));
    assert!(m.values().eq(model.values()));
    assert!(m.values().rev().eq(model.values().rev()));
    for (k, v) in &mut m {
        *v += u64::from(k.0);
    }
    for v in m.values_mut().rev() {
        *v *= 3;
    }
    for (k, v) in m.iter_mut().skip(1).step_by(3) {
        *v ^= u64::from(k.0);
    }
    for (k, v) in &mut model {
        *v += u64::from(k.0);
    }
    for v in model.values_mut().rev() {
        *v *= 3;
    }
    for (k, v) in model.iter_mut().skip(1).step_by(3) {
        *v ^= u64::from(k.0);
    }
    assert_same(&m, &model);
    // Mixed-direction mutable iteration hands out each slot once.
    let mut im = m.iter_mut();
    let (a, b) = (im.next().unwrap(), im.next_back().unwrap());
    *a.1 += 1;
    *b.1 += 1;
    assert_eq!(im.len(), n as usize - 2);
    let mut vm = m.values_mut();
    assert_eq!(vm.len(), n as usize);
    *vm.next_back().unwrap() += 1;
    check(&m);
    let empty = BTreeMap::<u32, u32>::new();
    assert_eq!(empty.iter().next(), None);
    assert_eq!(empty.iter().next_back(), None);
    assert_eq!(empty.range(3..).next(), None);
    drop(m);
    assert_eq!(st.live.get(), 0);
}

#[test]
fn miri_into_iter() {
    let n = if cfg!(miri) { 40 } else { 600 };
    // Full consumption in mixed order: every pair once, every node freed.
    for pat in [0u64, u64::MAX, 0x5555_5555_5555_5555, 0x00ff_00ff_00ff_00ff] {
        let (st, m, model) = even_map(n);
        let expect: Vec<_> = model.into_iter().collect();
        let it = m.into_iter();
        assert_eq!(it.len(), n as usize);
        check_mixed(it, &expect, pat);
        assert_eq!(st.live.get(), 0);
        assert_eq!(st.handle_drops.get(), 1);
    }
    // Partial consumption, then drop.
    for (front, back) in [(0, 0), (1, 0), (0, 1), (7, 9), (n as usize - 1, 0)] {
        let (st, m, log, ok) = tracked_map(n, None);
        let mut it = m.into_iter();
        for i in 0..front {
            assert_eq!(it.next().unwrap().0, i as u32);
        }
        for i in 0..back {
            assert_eq!(it.next_back().unwrap().0, n - 1 - i as u32);
        }
        drop(it);
        assert_each_dropped_once(&log, n);
        assert!(ok.get(), "an element was dropped after the allocator");
        assert_eq!(st.live.get(), 0);
    }
    // A panicking element `Drop` while the iterator drops the rest.
    let (st, m, log, _) = tracked_map(n, Some(n / 2));
    let mut it = m.into_iter();
    drop(it.next());
    assert!(catch_unwind(AssertUnwindSafe(move || drop(it))).is_err());
    assert_each_dropped_once(&log, n);
    assert_eq!(st.live.get(), 0);
    // A panic while the caller drops a yielded pair leaves the iterator
    // usable and droppable.
    let (st, m, log, _) = tracked_map(n, Some(2));
    let mut it = m.into_iter();
    let mut seen = 0;
    for kv in it.by_ref() {
        seen += 1;
        if catch_unwind(AssertUnwindSafe(move || drop(kv))).is_err() {
            break;
        }
    }
    assert_eq!(seen, 3);
    drop(it);
    assert_each_dropped_once(&log, n);
    assert_eq!(st.live.get(), 0);
    // Sets.
    let (st, a) = test_alloc();
    let mut s = BTreeSet::<_, _>::new_in(a);
    for i in 0..n {
        s.insert(Big::mk(i)).unwrap();
    }
    assert!(s.iter().rev().map(|k| k.0).eq((0..n).rev()));
    assert!((&s).into_iter().map(|k| k.0).eq(0..n));
    let mut it = s.into_iter();
    assert_eq!(it.next_back().map(|k| k.0), Some(n - 1));
    assert_eq!(it.len(), n as usize - 1);
    assert!(it.map(|k| k.0).eq(0..n - 1));
    assert_eq!(st.live.get(), 0);
}

// ------------------------------------------------------------ range

/// Every bound combination around keys `0, 2, .., 2n-2`, against a filter of
/// the model, in mixed directions. Never panics (unlike `std`).
fn range_all_bounds(n: u32) {
    let (_st, m, model) = even_map(n);
    let probe = |x: u32| -> [Bnd; 3] { [Bnd::Inc(x), Bnd::Exc(x), Bnd::Unb] };
    let top = 2 * n + 1;
    let step = if cfg!(miri) { 7 } else { 1 };
    for x in (0..=top).step_by(step) {
        for y in (0..=top).step_by(step) {
            for lo in probe(x) {
                for hi in probe(y) {
                    let (lo, hi) = (lo.mk::<Big>(), hi.mk::<Big>());
                    let expect: Vec<_> = model
                        .iter()
                        .filter(|(k, _)| in_bounds(*k, &lo, &hi))
                        .collect();
                    let r = m.range::<Big, _>((as_ref_bound(&lo), as_ref_bound(&hi)));
                    check_mixed(r, &expect, u64::from(x * 31 + y));
                }
            }
        }
    }
}

#[test]
fn miri_range_all_bounds() {
    range_all_bounds(if cfg!(miri) { 30 } else { 90 });
}

#[test]
fn range_bound_forms() {
    let (_st, a) = test_alloc();
    let mut m = BTreeMap::<Vec<u8>, u32, _>::new_in(a);
    for i in 0..300u32 {
        m.insert(format!("k{i:03}").into_bytes(), i).unwrap();
    }
    let k = |s: &str| s.as_bytes().to_vec();
    // RangeBounds<[u8]> through `Borrow`, every std range form.
    let lo: &[u8] = b"k010";
    let hi: &[u8] = b"k020";
    assert!(m
        .range::<[u8], _>((Bound::Included(lo), Bound::Excluded(hi)))
        .map(|(_, v)| *v)
        .eq(10..20));
    assert!(m
        .range::<[u8], _>((Bound::Excluded(lo), Bound::Included(hi)))
        .map(|(_, v)| *v)
        .eq(11..21));
    assert!(m.range(k("k010")..k("k020")).map(|(_, v)| *v).eq(10..20));
    assert!(m.range(k("k010")..=k("k020")).map(|(_, v)| *v).eq(10..21));
    assert!(m.range(..k("k003")).map(|(_, v)| *v).eq(0..3));
    assert!(m.range(..=k("k003")).map(|(_, v)| *v).eq(0..4));
    assert!(m.range(k("k297")..).map(|(_, v)| *v).eq(297..300));
    assert_eq!(m.range::<Vec<u8>, _>(..).count(), 300);
    // Where `std` panics: empty instead.
    assert_eq!(m.range(k("k020")..k("k010")).count(), 0);
    assert_eq!(m.range(k("k020")..=k("k010")).count(), 0);
    assert_eq!(
        m.range::<[u8], _>((Bound::Excluded(lo), Bound::Excluded(lo)))
            .count(),
        0
    );
    assert_eq!(
        m.range::<[u8], _>((Bound::Excluded(lo), Bound::Included(lo)))
            .count(),
        0
    );
    assert_eq!(
        m.range::<[u8], _>((Bound::Included(lo), Bound::Excluded(lo)))
            .count(),
        0
    );
    assert_eq!(
        m.range::<[u8], _>((Bound::Included(lo), Bound::Included(lo)))
            .count(),
        1
    );
    let hole: &[u8] = b"k0105";
    assert_eq!(
        m.range::<[u8], _>((Bound::Excluded(hole), Bound::Excluded(hole)))
            .count(),
        0
    );
    assert_eq!(
        m.range::<[u8], _>((Bound::Included(hole), Bound::Included(lo)))
            .count(),
        0
    );
    // Set ranges.
    let (_st, a) = test_alloc();
    let mut s = BTreeSet::<_, _>::new_in(a);
    for i in 0..200u32 {
        s.insert(i * 3).unwrap();
    }
    assert!(s.range(10..=30).copied().eq((12..=30).step_by(3)));
    assert!(s.range(10..=30).rev().copied().eq((12..=30)
        .step_by(3)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()));
    #[allow(clippy::reversed_empty_ranges)] // the point: no panic
    let reversed = 30..10;
    assert_eq!(s.range(reversed).count(), 0);
}

std::thread_local! {
    static LIE: Cell<u64> = const { Cell::new(1) };
}

/// A key whose `Ord` answers at random: ranges and removals must stay
/// memory-safe and terminate.
#[derive(Clone, Debug)]
struct Liar(u32);

impl PartialEq for Liar {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Liar {}
impl PartialOrd for Liar {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Liar {
    fn cmp(&self, o: &Self) -> Ordering {
        LIE.with(|c| {
            if c.get() == 0 {
                return self.0.cmp(&o.0);
            }
            let mut x = c.get();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            c.set(x);
            match x % 3 {
                0 => Ordering::Less,
                1 => Ordering::Equal,
                _ => Ordering::Greater,
            }
        })
    }
}

#[test]
fn miri_lying_ord_range_and_drain() {
    let n = if cfg!(miri) { 40 } else { 500 };
    let rounds = if cfg!(miri) { 12 } else { 400 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _>::new_in(a);
    LIE.with(|c| c.set(0));
    for i in 0..n {
        m.insert(Liar(i), i).unwrap();
    }
    for seed in 1..=rounds {
        LIE.with(|c| c.set(seed * 0x9e37_79b9));
        let (x, y) = (Liar(seed as u32 % n), Liar((seed as u32 * 7) % n));
        let bounds = [
            (Bound::Included(&x), Bound::Included(&y)),
            (Bound::Excluded(&x), Bound::Excluded(&y)),
            (Bound::Included(&x), Bound::Excluded(&x)),
            (Bound::Unbounded, Bound::Excluded(&y)),
        ];
        for b in bounds {
            let r = m.range::<Liar, _>(b);
            let fwd = r.clone().count();
            let back = r.rev().count();
            assert_eq!(fwd, back);
            assert!(fwd <= m.len());
        }
        if seed % 3 == 0 {
            let before = m.len();
            let d = m.drain_range::<Liar, _>((Bound::Included(&x), Bound::Included(&y)));
            let k = d.len();
            drop(d);
            assert_eq!(m.len(), before - k);
        }
        LIE.with(|c| c.set(0));
        // Shape invariants hold even though order may now be scrambled.
        assert_eq!(m.iter().count(), m.len());
        assert_eq!(m.iter().rev().count(), m.len());
    }
    drop(m);
    assert_eq!(st.live.get(), 0);
}

// ------------------------------------------------------------ retain / drain_range

#[test]
fn miri_retain() {
    let n = if cfg!(miri) { 60 } else { 900 };
    for modulus in [1u32, 2, 3, 7, n + 1] {
        let (st, mut m, mut model) = even_map(n);
        m.retain(|k, v| {
            *v += 1;
            k.0 % (2 * modulus) != 0
        });
        model.retain(|k, v| {
            *v += 1;
            k.0 % (2 * modulus) != 0
        });
        check(&m);
        assert_same(&m, &model);
        m.retain(|_, _| false);
        assert!(m.is_empty());
        assert_eq!(st.live.get(), 0, "retain(false) frees every node");
    }
    // Predicate panics: rejected-so-far removed, the rest kept, valid.
    let (_st, mut m, mut model) = even_map(n);
    let mut calls = 0;
    let r = catch_unwind(AssertUnwindSafe(|| {
        m.retain(|k, _| {
            calls += 1;
            if calls == n / 2 {
                panic!("predicate");
            }
            k.0 % 4 != 0
        })
    }));
    assert!(r.is_err());
    let mut seen = 0;
    model.retain(|k, _| {
        seen += 1;
        seen >= n / 2 || k.0 % 4 != 0
    });
    check(&m);
    assert_same(&m, &model);
    // An element `Drop` panics inside retain: the map stays valid; every
    // element is dropped exactly once in the end.
    let (st, mut m, log, _) = tracked_map(n, Some(n / 3));
    assert!(catch_unwind(AssertUnwindSafe(|| m.retain(|k, _| k % 2 == 1))).is_err());
    check(&m);
    assert!(m.keys().all(|k| k % 2 == 1 || *k > n / 3));
    drop(m);
    assert_each_dropped_once(&log, n);
    assert_eq!(st.live.get(), 0);
    // Sets.
    let (_st, a) = test_alloc();
    let mut s = BTreeSet::<_, _>::new_in(a);
    for i in 0..n {
        s.insert(Big::mk(i)).unwrap();
    }
    s.retain(|k| k.0 % 5 == 0);
    check(s.as_map());
    assert!(s.iter().map(|k| k.0).eq((0..n).step_by(5)));
}

#[test]
fn miri_drain_range() {
    let n = if cfg!(miri) { 60 } else { 900 };
    let cuts = [
        (0, 0),
        (0, 2 * n),
        (1, 9),
        (10, 2 * n - 10),
        (n, n + 1),
        (2 * n - 3, 4 * n),
    ];
    for (lo, hi) in cuts {
        for take in [0usize, 1, 5, usize::MAX] {
            let (st, mut m, mut model) = even_map(n);
            let want: Vec<_> = model
                .range(Big::mk(lo)..Big::mk(hi))
                .map(|(k, v)| (k.clone(), *v))
                .collect();
            let mut d = m.drain_range(Big::mk(lo)..Big::mk(hi));
            assert_eq!(d.len(), want.len());
            let got: Vec<_> = d.by_ref().take(take).collect();
            assert_eq!(got[..], want[..take.min(want.len())]);
            drop(d);
            for (k, _) in &want {
                model.remove(k);
            }
            check(&m);
            assert_same(&m, &model);
            if m.is_empty() {
                assert_eq!(st.live.get(), 0);
            }
        }
    }
    // Reversed bounds: empty, no panic.
    let (_st, mut m, model) = even_map(n);
    assert_eq!(m.drain_range(Big::mk(9)..Big::mk(3)).count(), 0);
    assert_same(&m, &model);
    // `mem::forget` leaves a valid map holding the rest of the range.
    let (_st, mut m, mut model) = even_map(n);
    let mut d = m.drain_range(Big::mk(4)..Big::mk(40));
    let first = d.next().unwrap();
    core::mem::forget(d);
    model.remove(&first.0);
    check(&m);
    assert_same(&m, &model);
    // A panicking element `Drop` while the iterator drops the rest: the rest
    // is still removed; every element dropped exactly once.
    let (st, mut m, log, _) = tracked_map(n, Some(n / 2));
    let r = catch_unwind(AssertUnwindSafe(|| {
        let mut d = m.drain_range(n / 4..3 * n / 4);
        drop(d.next());
        drop(d);
    }));
    assert!(r.is_err());
    check(&m);
    assert!(m.keys().copied().eq((0..n / 4).chain(3 * n / 4..n)));
    drop(m);
    assert_each_dropped_once(&log, n);
    assert_eq!(st.live.get(), 0);
    // Sets.
    let (_st, a) = test_alloc();
    let mut s = BTreeSet::<_, _>::new_in(a);
    for i in 0..n {
        s.insert(i).unwrap();
    }
    let mut d = s.drain_range(10..20);
    assert_eq!(d.next(), Some(10));
    drop(d);
    assert!(s.iter().copied().eq((0..10).chain(20..n)));
}

// ------------------------------------------------------------ try_clone

/// Node shape (level, len, cap of every node in pre-order) and contents.
fn shape<K: Clone, V: Clone, A: Allocator, C: Counting>(
    m: &BTreeMap<K, V, A, C>,
) -> (Vec<[usize; 3]>, Vec<(K, V)>) {
    let fp = fingerprint(m);
    (
        fp.nodes.iter().map(|n| [n[1], n[2], n[3]]).collect(),
        fp.kvs,
    )
}

std::thread_local! {
    static CLONE_FUSE: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// A value whose `Clone` panics when the fuse runs out.
#[derive(Debug, PartialEq)]
struct Fuse(u64);

impl Clone for Fuse {
    fn clone(&self) -> Self {
        CLONE_FUSE.with(|f| {
            let left = f.get();
            if left == 0 {
                panic!("Clone fuse");
            }
            f.set(left - 1);
        });
        Fuse(self.0)
    }
}

#[test]
fn miri_try_clone() {
    let n = if cfg!(miri) { 40 } else { 500 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _>::new_in(a);
    for i in 0..n {
        m.insert(Big::mk(i * 7 % n), Fuse(u64::from(i))).unwrap();
    }
    for i in (0..n).step_by(3) {
        m.remove(&Big::mk(i));
    }
    let before = fingerprint(&m);
    let live = st.live.get();
    let c = m.try_clone().unwrap();
    check(&c);
    assert_eq!(shape(&c), shape(&m), "same shape and contents");
    assert_eq!(st.live.get(), 2 * live);
    drop(c);
    // Allocation failure at every point: source untouched, nothing leaked.
    let mut fails = 0;
    for budget in 0.. {
        st.budget.set(Some(budget));
        let r = m.try_clone();
        st.budget.set(None);
        match r {
            Err(AllocError) => {
                fails += 1;
                assert_eq!(st.live.get(), live, "partial clone freed");
            }
            Ok(c) => {
                assert_eq!(budget, live, "a clone allocates one block per node");
                assert_eq!(shape(&c), shape(&m));
                break;
            }
        }
    }
    assert_eq!(fails, live);
    // `Clone` panics at every point: same.
    let step = if cfg!(miri) { 7 } else { 1 };
    for fuse in (0..2 * n as usize).step_by(step) {
        CLONE_FUSE.with(|f| f.set(fuse));
        let r = catch_unwind(AssertUnwindSafe(|| m.try_clone()));
        CLONE_FUSE.with(|f| f.set(usize::MAX));
        if r.is_err() {
            assert_eq!(st.live.get(), live);
        }
    }
    assert_eq!(fingerprint(&m), before);
    // Empty map and set.
    let (st2, a2) = test_alloc();
    let e = BTreeMap::<u32, u32, _>::new_in(a2);
    let c = e.try_clone().unwrap();
    assert!(c.is_empty());
    assert_eq!(st2.live.get(), 0);
    let (_st3, a3) = test_alloc();
    let mut s = BTreeSet::<_, _>::new_in(a3);
    for i in 0..n {
        s.insert(i).unwrap();
    }
    assert!(s.try_clone().unwrap() == s);
}

// ------------------------------------------------------------ from_iter / extend

/// Key compared by `.0` only; `.1` tells duplicates apart.
#[derive(Clone, Debug)]
struct Tagged(u32, u32);
impl PartialEq for Tagged {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for Tagged {}
impl PartialOrd for Tagged {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Tagged {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.cmp(&o.0)
    }
}

#[test]
fn miri_try_from_iter_in_and_try_extend() {
    let n = if cfg!(miri) { 40 } else { 400 };
    // Last pair wins, key and value.
    let (st, a) = test_alloc();
    let items = (0..3 * n).map(|i| (Tagged(i % n, i), i));
    let m = BTreeMap::<_, _, _>::try_from_iter_in(items, a).unwrap();
    check(&m);
    assert_eq!(m.len(), n as usize);
    for (k, v) in &m {
        assert_eq!(k.1, k.0 + 2 * n, "last key kept");
        assert_eq!(*v, k.0 + 2 * n, "last value kept");
    }
    drop(m);
    assert_eq!(st.live.get(), 0);
    // All-or-nothing under allocation failure.
    let (st, a) = test_alloc();
    st.budget.set(Some(3));
    let r = BTreeMap::<_, _, _>::try_from_iter_in((0..n).map(|i| (Big::mk(i), i)), a);
    assert!(r.is_err());
    assert_eq!(st.live.get(), 0, "partial tree freed");
    assert_eq!(st.handle_drops.get(), 1);
    // Sets: last element wins.
    let (_st, a) = test_alloc();
    let s = BTreeSet::<_, _>::try_from_iter_in((0..2 * n).map(|i| Tagged(i % n, i)), a).unwrap();
    assert!(s.iter().all(|k| k.1 == k.0 + n));
    // try_extend: prefix semantics.
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _>::new_in(a);
    m.try_extend((0..n).map(|i| (Big::mk(i), i))).unwrap();
    let live = st.live.get();
    st.budget.set(Some(1));
    let err = m
        .try_extend((n..10 * n).map(|i| (Big::mk(i), i)))
        .unwrap_err();
    st.budget.set(None);
    let (k, v) = err.into_inner();
    check(&m);
    assert!(m.len() > n as usize, "prefix kept");
    assert_eq!(
        k.0,
        n + (m.len() as u32 - n),
        "the first rejected item comes back"
    );
    assert_eq!(v, k.0);
    assert!(st.live.get() > live);
    let mut s = BTreeSet::new();
    s.try_extend([3, 1, 2, 3]).unwrap();
    assert!(s.iter().copied().eq(1..=3));
}

// ------------------------------------------------------------ try_reserve_insert

#[test]
fn miri_try_reserve_insert() {
    let n = if cfg!(miri) { 60 } else { 700 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _>::new_in(a);
    let mut model = StdMap::new();
    // Grow the tree one key at a time; at each size, every insert position
    // must succeed with zero further allocations after the reservation.
    let probes_per_size = if cfg!(miri) { 3 } else { 12 };
    for i in 0..n {
        let key = (i * 37) % n * 2;
        for p in 0..probes_per_size {
            let probe = ((key + 1 + p * 2 * (n / probes_per_size)) % (2 * n)) | 1;
            let live = st.live.get();
            let r = m.try_reserve_insert().unwrap();
            st.budget.set(Some(0));
            assert_eq!(r.insert(Big::mk(probe), 0), None);
            st.budget.set(None);
            check(&m);
            assert!(st.live.get() >= live);
            assert_eq!(m.remove(&Big::mk(probe)), Some(0));
        }
        m.insert(Big::mk(key), u64::from(i)).unwrap();
        model.insert(Big::mk(key), u64::from(i));
    }
    let usage = m.node_usage();
    assert_eq!(st.live.get(), usage.leaves + usage.internals);
    // Remove, then re-insert under another key, with no allocation possible.
    for i in 0..n {
        let (from, to) = (i * 2, 4 * n + i);
        let mut r = m.try_reserve_insert().unwrap();
        st.budget.set(Some(0));
        let v = r.remove(&Big::mk(from)).unwrap();
        assert!(r.contains_key(&Big::mk(from + 2)) || from + 2 >= 2 * n);
        assert_eq!(r.get(&Big::mk(to)), None);
        assert_eq!(r.insert(Big::mk(to), v), None);
        st.budget.set(None);
        let mv = model.remove(&Big::mk(from)).unwrap();
        model.insert(Big::mk(to), mv);
        check(&m);
    }
    assert_same(&m, &model);
    let usage = m.node_usage();
    assert_eq!(
        st.live.get(),
        usage.leaves + usage.internals,
        "unused reservation freed"
    );
    // Emptying the tree inside the guard: the reserved leaf becomes the root.
    let mut r = m.try_reserve_insert().unwrap();
    while r.pop_first().is_some() {}
    st.budget.set(Some(0));
    assert_eq!(r.insert(Big::mk(1), 1), None);
    st.budget.set(None);
    assert_eq!(m.len(), 1);
    assert_eq!(st.live.get(), 1);
    // Existing key: value replaced, stored key kept.
    let r = m.try_reserve_insert().unwrap();
    assert_eq!(r.insert(Big::mk(1), 2), Some(1));
    // Reservation failure leaves the map unchanged and leaks nothing.
    for i in 0..n {
        m.insert(Big::mk(i), 0).unwrap();
    }
    let before = fingerprint(&m);
    let live = st.live.get();
    for budget in 0..=m.raw_parts().1 {
        st.budget.set(Some(budget));
        assert!(m.try_reserve_insert().is_err());
        st.budget.set(None);
        assert_eq!(st.live.get(), live);
        assert_eq!(fingerprint(&m), before);
    }
    // Dropping an unused guard frees the reservation.
    drop(m.try_reserve_insert().unwrap());
    assert_eq!(st.live.get(), live);
    // Sets.
    let (st, a) = test_alloc();
    let mut s = BTreeSet::<_, _>::new_in(a);
    for i in 0..n {
        s.insert(i).unwrap();
    }
    let mut r = s.try_reserve_insert().unwrap();
    st.budget.set(Some(0));
    assert_eq!(r.take(&5), Some(5));
    assert!(!r.contains(&5));
    assert!(r.remove(&6));
    assert_eq!(r.get(&7), Some(&7));
    assert_eq!(r.pop_first(), Some(0));
    assert_eq!(r.pop_last(), Some(n - 1));
    assert!(r.insert(5000));
    st.budget.set(None);
    check(s.as_map());
    assert!(s.contains(&5000) && !s.contains(&5));
}

// ------------------------------------------------------------ heap_bytes

#[test]
fn miri_node_usage_counts_live_blocks() {
    let n = if cfg!(miri) { 60 } else { 2000 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _>::new_in(a);
    let class = |l: NonZeroLayout| l.size().get();
    assert_eq!(m.heap_bytes(class), 0);
    assert_eq!(m.node_usage().leaf_layout, None);
    for i in 0..n {
        m.insert(Big::mk(i * 13 % n), i).unwrap();
        if i % 7 == 0 {
            let u = m.node_usage();
            assert_eq!(u.leaves + u.internals, st.live.get());
        }
    }
    for i in 0..n {
        if i % 3 != 0 {
            m.remove(&Big::mk(i));
        }
        if i % 11 == 0 {
            let u = m.node_usage();
            assert_eq!(u.leaves + u.internals, st.live.get());
            assert_eq!(
                m.heap_bytes(class),
                u.leaves * Plan::<Big, u32, Plain>::LEAF_LAYOUT.size().get()
                    + u.internals * Plan::<Big, u32, Plain>::INTERNAL_LAYOUT.size().get()
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn heap_bytes_matches_span_heap_in_use() {
    use forge_alloc::{HeapPages, SpanHeap};
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);
    let class =
        |l: NonZeroLayout| SpanHeap::<&HeapPages>::class_size(l).expect("node fits a size class");
    fn churn<K: MakeKey, V: Clone, P: forge_alloc_core::PageSource>(
        heap: &SpanHeap<P>,
        keys: u32,
        v: V,
        class: &dyn Fn(NonZeroLayout) -> usize,
    ) {
        let base = heap.stats().in_use;
        let mut m = BTreeMap::<K, V, _>::new_in(heap.clone());
        for i in 0..6000u32 {
            let k = (i.wrapping_mul(0x9e37_79b9) >> 18) % keys;
            m.insert(K::mk(k), v.clone()).unwrap();
            if i % 97 == 0 {
                assert_eq!(m.heap_bytes(class), heap.stats().in_use - base);
            }
        }
        for i in 0..6000u32 {
            let k = (i.wrapping_mul(0x9e37_79b9) >> 18) % keys;
            if i % 4 != 0 {
                m.remove(&K::mk(k));
            }
            if i % 89 == 0 {
                assert_eq!(m.heap_bytes(class), heap.stats().in_use - base);
            }
        }
        let c = m.try_clone().unwrap();
        assert_eq!(
            c.heap_bytes(class) + m.heap_bytes(class),
            heap.stats().in_use - base
        );
        drop(c);
        m.retain(|_, _| false);
        assert_eq!(heap.stats().in_use, base);
    }
    churn::<u32, u64, _>(&heap, 1 << 14, 0, &class);
    churn::<Big, [u8; 24], _>(&heap, 1 << 14, [0; 24], &class);
    churn::<u8, (), _>(&heap, 256, (), &class);
    let mut s = BTreeSet::<u64, _>::new_in(heap.clone());
    for i in 0..3000 {
        s.insert(i).unwrap();
    }
    assert_eq!(s.heap_bytes(class), heap.stats().in_use);
}

// ------------------------------------------------------------ auto traits / variance

#[test]
fn auto_traits_match_std() {
    use super::map::{
        DrainRange, IntoIter, Iter, IterMut, Keys, Range, ReservedInsert, Values, ValuesMut,
    };
    use super::{OccupiedEntry, VacantEntry};
    fn send<T: Send>() {}
    fn sync<T: Sync>() {}
    type G = super::Global;
    send::<BTreeMap<u32, String, G>>();
    sync::<BTreeMap<u32, String, G>>();
    send::<Iter<'_, u32, String>>();
    sync::<Iter<'_, u32, String>>();
    send::<IterMut<'_, u32, String>>();
    sync::<IterMut<'_, u32, String>>();
    send::<Keys<'_, u32, String>>();
    send::<Values<'_, u32, String>>();
    send::<ValuesMut<'_, u32, String>>();
    send::<Range<'_, u32, String>>();
    sync::<Range<'_, u32, String>>();
    send::<IntoIter<u32, String, G>>();
    sync::<IntoIter<u32, String, G>>();
    send::<DrainRange<'_, u32, String, G>>();
    sync::<DrainRange<'_, u32, String, G>>();
    send::<ReservedInsert<'_, u32, String, G>>();
    sync::<ReservedInsert<'_, u32, String, G>>();
    send::<Entry<'_, u32, String, G, Plain>>();
    sync::<Entry<'_, u32, String, G, Plain>>();
    send::<VacantEntry<'_, u32, String, G, Plain>>();
    send::<OccupiedEntry<'_, u32, String, G, Plain>>();
    send::<super::set::Iter<'_, u32>>();
    send::<super::set::IntoIter<u32, G>>();
    send::<super::set::Range<'_, u32>>();
    send::<super::set::DrainRange<'_, u32, G>>();
    send::<super::set::ReservedInsert<'_, u32, G>>();
    // `IterMut` is `Send` for `Send` (not `Sync`) values, like std.
    send::<IterMut<'_, u32, Cell<u32>>>();
    send::<IntoIter<u32, Cell<u32>, G>>();
}

#[test]
fn variance() {
    use super::map::{IntoIter, Iter, Keys, Range, Values};
    fn map<'a>(m: BTreeMap<&'static str, &'static str>) -> BTreeMap<&'a str, &'a str> {
        m
    }
    fn set<'a>(s: BTreeSet<&'static str>) -> BTreeSet<&'a str> {
        s
    }
    fn iter<'a, 'b>(i: Iter<'a, &'static str, &'static str>) -> Iter<'a, &'b str, &'b str> {
        i
    }
    fn keys<'a, 'b>(i: Keys<'a, &'static str, ()>) -> Keys<'a, &'b str, ()> {
        i
    }
    fn values<'a, 'b>(i: Values<'a, (), &'static str>) -> Values<'a, (), &'b str> {
        i
    }
    fn range<'a, 'b>(i: Range<'a, &'static str, &'static str>) -> Range<'a, &'b str, &'b str> {
        i
    }
    fn into_iter<'a>(i: IntoIter<&'static str, &'static str>) -> IntoIter<&'a str, &'a str> {
        i
    }
    fn set_iter<'a, 'b>(i: super::set::Iter<'a, &'static str>) -> super::set::Iter<'a, &'b str> {
        i
    }
    let mut m = BTreeMap::new();
    m.insert("a", "b").unwrap();
    assert_eq!(iter(m.iter()).count(), 1);
    assert_eq!(range(m.range::<&str, _>(..)).count(), 1);
    assert_eq!(map(m).len(), 1);
    let s = set(BTreeSet::new());
    assert_eq!(set_iter(s.iter()).count(), 0);
    let _ = (keys, values, into_iter);
}

/// Review R-4: layout arithmetic is checked. (A type large enough to
/// overflow at `MIN_CAP` exists only on 32-bit targets, where the check makes
/// it a compile-time error; here the helpers are driven directly.)
#[test]
#[should_panic(expected = "node layout overflows usize")]
fn layout_arithmetic_is_checked_leaf() {
    let _ = S::<u64, u64>::leaf_size(usize::MAX / 16);
}

#[test]
#[should_panic(expected = "node layout overflows usize")]
fn layout_arithmetic_is_checked_internal() {
    let _ = S::<u8, [u8; 3]>::internal_size(usize::MAX / 4, false);
}

// ------------------------------------------------------------ random shapes

fn adv_rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// Trees shaped by random insert/remove churn (not just ascending fills):
/// `try_clone` under every allocation fault, `ReservedInsert` under a zero
/// budget after removals, a forgotten `DrainRange`, a panicking `retain`
/// predicate, and a mixed partial `into_iter`, all against the model.
#[test]
fn miri_random_shapes_bulk_ops() {
    let (seeds, max_keys, max_ops) = if cfg!(miri) {
        (3, 60, 200)
    } else {
        (200, 400, 2000)
    };
    for seed in 1..=seeds {
        let mut r = adv_rng(seed * 0x9e37_79b9);
        let (st, a) = test_alloc();
        let mut m = BTreeMap::<Big, u64, _>::new_in(a);
        let mut model = StdMap::new();
        let keys = 20 + (r() % max_keys) as u32;
        for _ in 0..(r() % max_ops) {
            let k = (r() % u64::from(keys)) as u32;
            if r() % 3 == 0 {
                assert_eq!(m.remove(&Big::mk(k)), model.remove(&Big::mk(k)));
            } else {
                m.insert(Big::mk(k), u64::from(k)).unwrap();
                model.insert(Big::mk(k), u64::from(k));
            }
        }
        check(&m);
        // try_clone under every fault.
        let mut b = 0;
        loop {
            let live = st.live.get();
            st.budget.set(Some(b));
            let c = m.try_clone();
            st.budget.set(None);
            match c {
                Err(_) => assert_eq!(st.live.get(), live),
                Ok(c) => {
                    check(&c);
                    assert_eq!(c.node_usage(), m.node_usage());
                    drop(c);
                    assert_eq!(st.live.get(), live);
                    break;
                }
            }
            b += 1;
        }
        // ReservedInsert: remove a few, then insert with zero budget.
        for _ in 0..if cfg!(miri) { 4 } else { 20 } {
            let mut g = m.try_reserve_insert().unwrap();
            st.budget.set(Some(0));
            for _ in 0..(r() % 30) {
                let k = (r() % u64::from(keys)) as u32;
                assert_eq!(g.remove(&Big::mk(k)), model.remove(&Big::mk(k)));
            }
            let k = (r() % u64::from(keys * 2)) as u32;
            assert_eq!(g.insert(Big::mk(k), 7), model.insert(Big::mk(k), 7));
            st.budget.set(None);
            check(&m);
            let u = m.node_usage();
            assert_eq!(st.live.get(), u.leaves + u.internals);
        }
        assert_same(&m, &model);
        // drain then forget at a random point.
        {
            let lo = (r() % u64::from(keys)) as u32;
            let hi = lo + (r() % 200) as u32;
            let take = (r() % 50) as usize;
            let mut d = m.drain_range(Big::mk(lo)..=Big::mk(hi));
            let got: Vec<_> = d.by_ref().take(take).collect();
            core::mem::forget(d);
            for (k, v) in got {
                assert_eq!(model.remove(&k), Some(v));
            }
            check(&m);
            assert_same(&m, &model);
        }
        // retain with a panicking predicate.
        let stop = r() % 300;
        let mut seen = 0;
        let res = catch_unwind(AssertUnwindSafe(|| {
            m.retain(|k, _| {
                seen += 1;
                if seen == stop {
                    panic!("pred");
                }
                k.0 % 3 != 0
            })
        }));
        let mut seen2 = 0;
        model.retain(|k, _| {
            seen2 += 1;
            if seen2 >= stop && res.is_err() {
                return true;
            }
            k.0 % 3 != 0
        });
        check(&m);
        assert_same(&m, &model);
        // into_iter mixed partial then drop.
        let expect: Vec<_> = model.iter().map(|(k, v)| (k.clone(), *v)).collect();
        let mut it = m.into_iter();
        let (mut lo, mut hi) = (0, expect.len());
        let steps = r() as usize % (expect.len() + 2);
        for _ in 0..steps {
            if r() & 1 == 0 {
                match it.next() {
                    Some(x) => {
                        assert_eq!(x, expect[lo]);
                        lo += 1;
                    }
                    None => assert_eq!(lo, hi),
                }
            } else {
                match it.next_back() {
                    Some(x) => {
                        hi -= 1;
                        assert_eq!(x, expect[hi]);
                    }
                    None => assert_eq!(lo, hi),
                }
            }
            assert_eq!(it.len(), hi - lo);
        }
        drop(it);
        assert_eq!(st.live.get(), 0, "seed {seed}");
    }
}

std::thread_local! {
    static ORD_CALLS: Cell<usize> = const { Cell::new(0) };
}

/// A key that counts its `Ord` calls.
#[derive(Debug, PartialEq, Eq)]
struct OrdCounted(u32);

impl PartialOrd for OrdCounted {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for OrdCounted {
    fn cmp(&self, o: &Self) -> Ordering {
        ORD_CALLS.with(|c| c.set(c.get() + 1));
        self.0.cmp(&o.0)
    }
}

/// `last`/`min`/`max` on sorted iterators take one step from an end, with
/// no `Ord` call and no full walk (as std).
#[test]
fn miri_sorted_iter_min_max_last() {
    let n = if cfg!(miri) { 30 } else { 300 };
    let mut m = BTreeMap::new();
    let mut s = BTreeSet::new();
    for i in 0..n {
        m.insert(OrdCounted(i), i).unwrap();
        s.insert(OrdCounted(i)).unwrap();
    }
    let (lo, hi) = (OrdCounted(3), OrdCounted(n - 4));
    ORD_CALLS.with(|c| c.set(0));
    let calls = || ORD_CALLS.with(Cell::get);
    assert_eq!(m.iter().min().map(|(k, _)| k.0), Some(0));
    assert_eq!(m.iter().max().map(|(k, _)| k.0), Some(n - 1));
    assert_eq!(m.keys().min().map(|k| k.0), Some(0));
    assert_eq!(m.keys().max().map(|k| k.0), Some(n - 1));
    assert_eq!(m.iter_mut().min().map(|(k, _)| k.0), Some(0));
    assert_eq!(m.iter_mut().max().map(|(k, _)| k.0), Some(n - 1));
    assert_eq!(s.iter().min().map(|k| k.0), Some(0));
    assert_eq!(s.iter().max().map(|k| k.0), Some(n - 1));
    assert_eq!(s.iter().last().map(|k| k.0), Some(n - 1));
    assert_eq!(calls(), 0, "min/max/last compared keys");
    let r = s.range(&lo..=&hi);
    let mr = m.range(&lo..&hi);
    ORD_CALLS.with(|c| c.set(0));
    assert_eq!(r.clone().min().map(|k| k.0), Some(3));
    assert_eq!(r.clone().max().map(|k| k.0), Some(n - 4));
    assert_eq!(r.last().map(|k| k.0), Some(n - 4));
    assert_eq!(mr.clone().min().map(|(k, _)| k.0), Some(3));
    assert_eq!(mr.max().map(|(k, _)| k.0), Some(n - 5));
    assert_eq!(calls(), 0, "range min/max/last compared keys");
    let mut it = s.iter();
    it.next_back();
    assert_eq!(it.max().map(|k| k.0), Some(n - 2));
}

// ============================================================ try_replace_key

/// Re-score `(score, id)` keys: move `from` to `to`, via `try_replace_key`.
/// The comparator describes the new key without building it.
#[allow(clippy::result_large_err)] // test helper; `Big` is 128 B on purpose
fn rescore<A: Allocator, C: Counting>(
    m: &mut BTreeMap<Big, u64, A, C>,
    from: u32,
    to: u32,
    called: &Cell<bool>,
) -> super::map::ReplaceKeyResult<Big, u64> {
    let probe = Big::mk(to);
    m.try_replace_key(
        &Big::mk(from),
        |k| probe.cmp(k),
        |_, v| {
            called.set(true);
            (Big::mk(to), v)
        },
    )
}

/// `true` if inserting `to` after removing `from` cannot need a node: `from`
/// is in a leaf and `to`'s pre-move leaf is that leaf or not full.
fn no_split_needed(m: &BTreeMap<Big, u64, TestAlloc>, from: u32, to: u32) -> bool {
    use super::map::Search;
    let Some(Search::Found(fnode, 0, _)) = m.search(&Big::mk(from)) else {
        return false;
    };
    match m.search(&Big::mk(to)) {
        // SAFETY: test-only header reads of a live leaf.
        Some(Search::GoDown(leaf, _)) => {
            leaf == fnode || unsafe { S::<Big, u64>::len(leaf) < S::<Big, u64>::cap(leaf) }
        }
        _ => false,
    }
}

#[test]
fn miri_try_replace_key_allocates_nothing_without_split() {
    // Small map: one root leaf with room; re-scoring allocates nothing.
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _>::new_in(a);
    for i in 0..3 {
        m.insert(Big::mk(i * 10), u64::from(i)).unwrap();
    }
    let allocs = st.allocs.get();
    let called = Cell::new(false);
    assert_eq!(rescore(&mut m, 10, 25, &called), Ok(Some(None)));
    assert_eq!(rescore(&mut m, 0, 5, &called), Ok(Some(None)));
    assert_eq!(
        rescore(&mut m, 99, 5, &called),
        Ok(None),
        "absent: f not run"
    );
    assert_eq!(st.allocs.get(), allocs, "no allocation");
    assert!(m.keys().map(|k| k.0).eq([5, 20, 25]));
    // A ZINCRBY workload on a bigger zset: every move whose target leaf has
    // room makes zero allocations, and the rest exactly what they keep.
    let n: u32 = if cfg!(miri) { 60 } else { 1000 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _>::new_in(a);
    let mut model = StdMap::new();
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for i in 0..n {
        let k = (rnd() % (8 * u64::from(n))) as u32;
        m.insert(Big::mk(k), u64::from(i)).unwrap();
        model.insert(Big::mk(k), u64::from(i));
    }
    let (mut zero, mut ops) = (0, 0);
    for _ in 0..(if cfg!(miri) { 40 } else { 4000 }) {
        let keys: Vec<u32> = model.keys().map(|k| k.0).collect();
        let from = keys[(rnd() % keys.len() as u64) as usize];
        let to = from.wrapping_add((rnd() % 64) as u32 + 1);
        if model.contains_key(&Big::mk(to)) {
            continue;
        }
        let expect_zero = no_split_needed(&m, from, to);
        let allocs = st.allocs.get();
        let called = Cell::new(false);
        assert_eq!(rescore(&mut m, from, to, &called), Ok(Some(None)));
        let v = model.remove(&Big::mk(from)).unwrap();
        model.insert(Big::mk(to), v);
        let used = st.allocs.get() - allocs;
        if expect_zero {
            assert_eq!(used, 0, "a move with room in the target leaf allocated");
            zero += 1;
        }
        ops += 1;
    }
    check(&m);
    assert_same(&m, &model);
    assert!(zero * 2 > ops, "most moves need no node ({zero} of {ops})");
    let u = m.node_usage();
    assert_eq!(st.live.get(), u.leaves + u.internals);
}

#[test]
fn miri_fault_try_replace_key_every_allocation() {
    // The Miri-sized run is also run natively, so a shrunk configuration
    // that stops reaching a split fails here, not only in CI Miri.
    fault_try_replace_key_every_allocation(40, 2);
    if !cfg!(miri) {
        fault_try_replace_key_every_allocation(400, 1);
    }
}

fn fault_try_replace_key_every_allocation(n: u32, step: usize) {
    // Ascending inserts leave full leaves, so many moves need splits.
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _>::new_in(a);
    let mut model = StdMap::new();
    for i in 0..n {
        m.insert(Big::mk(4 * i), u64::from(i)).unwrap();
        model.insert(Big::mk(4 * i), u64::from(i));
    }
    let mut saw_split = 0;
    for i in (0..n).step_by(step) {
        let (from, to) = (4 * ((i * 7) % n), 4 * ((i * 13 + 5) % n) + 1 + (i % 3));
        if model.contains_key(&Big::mk(to)) || !model.contains_key(&Big::mk(from)) {
            continue;
        }
        let before = fingerprint(&m);
        let live = st.live.get();
        for budget in 0.. {
            let called = Cell::new(false);
            let allocs = st.allocs.get();
            st.budget.set(Some(budget));
            let r = rescore(&mut m, from, to, &called);
            st.budget.set(None);
            match r {
                Err(e) => {
                    assert!(e.into_inner().is_none());
                    assert!(!called.get(), "f ran before the reservation");
                    assert_eq!(fingerprint(&m), before, "map changed on failure");
                    assert_eq!(st.live.get(), live, "leak on failure");
                }
                Ok(r) => {
                    assert_eq!(r, Some(None));
                    assert_eq!(
                        st.allocs.get() - allocs,
                        budget,
                        "exact reservation: the first budget that succeeds is all it allocates"
                    );
                    if budget > 0 {
                        saw_split += 1;
                    }
                    let v = model.remove(&Big::mk(from)).unwrap();
                    model.insert(Big::mk(to), v);
                    check(&m);
                    let u = m.node_usage();
                    assert_eq!(
                        st.live.get(),
                        u.leaves + u.internals,
                        "unused reservation freed"
                    );
                    break;
                }
            }
        }
    }
    assert!(saw_split > 0, "no move needed a split");
    assert_same(&m, &model);
}

#[test]
fn miri_try_replace_key_edge_cases() {
    try_replace_key_edge_cases::<Plain>();
}

#[test]
fn miri_counted_try_replace_key_edge_cases() {
    try_replace_key_edge_cases::<Counted>();
}

/// Invariants, model contents and (on `Counted`) the order statistics.
fn verify_big<C: Counting>(m: &BTreeMap<Big, u64, TestAlloc, C>, model: &StdMap<Big, u64>)
where
    BTreeMap<Big, u64, TestAlloc, C>: Stats<Big, u64>,
{
    check(m);
    assert_same(m, model);
    m.check_stats(model);
}

/// Collision, same key, internal keys, lying comparators (with and without
/// memory), panics, the last element and sets; `verify_big` (counts
/// included) after every step.
fn try_replace_key_edge_cases<C: Counting>()
where
    BTreeMap<Big, u64, TestAlloc, C>: Stats<Big, u64>,
{
    let n = if cfg!(miri) { 40 } else { 300 };
    let (st, mut m, mut model) = even_map_in::<C>(n);
    let called = Cell::new(false);
    // Onto an existing key: that entry keeps its key, takes the moved value.
    assert_eq!(rescore(&mut m, 2, 4, &called), Ok(Some(Some(2))));
    model.remove(&Big::mk(2));
    model.insert(Big::mk(4), 1);
    verify_big(&m, &model);
    // Same key: a no-op move.
    assert_eq!(rescore(&mut m, 6, 6, &called), Ok(Some(None)));
    verify_big(&m, &model);
    // Internal-node keys (predecessor path), every key once.
    for k in (8..2 * n).step_by(2) {
        if model.contains_key(&Big::mk(k)) {
            assert_eq!(rescore(&mut m, k, k + 1, &called), Ok(Some(None)));
            let v = model.remove(&Big::mk(k)).unwrap();
            model.insert(Big::mk(k + 1), v);
        }
    }
    verify_big(&m, &model);
    // A comparator that disagrees with `Ord` still lands the key correctly
    // (`replace_key_impl` with `check = false` skips the debug assertion).
    let r = m.replace_key_impl(
        &Big::mk(9),
        |_| Ordering::Less,
        |_, v| (Big::mk(10_000), v),
        false,
    );
    assert_eq!(r, Ok(Some(None)));
    let v = model.remove(&Big::mk(9)).unwrap();
    model.insert(Big::mk(10_000), v);
    verify_big(&m, &model);
    // ...and with no allocation possible: an error only if its real position
    // needs a node; then the new pair comes back.
    st.budget.set(Some(0));
    for k in [11, 13, 15] {
        let r = m.replace_key_impl(
            &Big::mk(k),
            |_| Ordering::Less,
            |_, v| (Big::mk(20_000 + k), v),
            false,
        );
        let v = model.remove(&Big::mk(k)).unwrap();
        match r {
            Ok(r) => {
                assert_eq!(r, Some(None));
                model.insert(Big::mk(20_000 + k), v);
            }
            Err(e) => assert_eq!(e.into_inner(), Some((Big::mk(20_000 + k), v))),
        }
        verify_big(&m, &model);
    }
    st.budget.set(None);
    // Panic in the comparator: map unchanged.
    let before = fingerprint(&m);
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _ = m.try_replace_key(&Big::mk(17), |_| panic!("cmp"), |k, v| (k, v));
    }));
    assert!(r.is_err());
    assert_eq!(fingerprint(&m), before);
    verify_big(&m, &model);
    // Panic in `f`: the old entry is gone, the map valid, nothing leaked.
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _ = m.try_replace_key(&Big::mk(19), |k| Big::mk(20).cmp(k), |_, _| panic!("f"));
    }));
    assert!(r.is_err());
    model.remove(&Big::mk(19));
    verify_big(&m, &model);
    let u = m.node_usage();
    assert_eq!(st.live.get(), u.leaves + u.internals);
    // The last element: the root leaf empties and refills.
    let (st, a) = test_alloc();
    let mut one = BTreeMap::<_, _, _, C>::new_in(a);
    one.insert(Big::mk(1), 1).unwrap();
    assert_eq!(rescore(&mut one, 1, 2, &called), Ok(Some(None)));
    assert!(one.keys().map(|k| k.0).eq([2]));
    verify_big(&one, &StdMap::from([(Big::mk(2), 1)]));
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _ = one.try_replace_key(&Big::mk(2), |k| Big::mk(3).cmp(k), |_, _| panic!("f"));
    }));
    assert!(r.is_err());
    assert!(one.is_empty());
    verify_big(&one, &StdMap::new());
    assert_eq!(st.live.get(), 0, "emptied root freed");
    // Sets.
    let (_st, a) = test_alloc();
    let mut s = BTreeSet::<_, _, C>::new_in(a);
    for i in 0..n {
        s.insert(i * 2).unwrap();
    }
    assert_eq!(s.try_replace(&4, |k| 5.cmp(k), |_| 5), Ok(Some(true)));
    assert_eq!(s.try_replace(&6, |k| 8.cmp(k), |_| 8), Ok(Some(false)));
    assert_eq!(s.try_replace(&7, |k| 9.cmp(k), |_| 9), Ok(None));
    check(s.as_map());
    assert!(s.contains(&5) && !s.contains(&4) && !s.contains(&6) && s.contains(&8));
}

#[test]
fn miri_reserved_guard_accounting() {
    let n = if cfg!(miri) { 40 } else { 400 };
    let (st, mut m, _) = even_map(n);
    let live = st.live.get();
    let class = |l: NonZeroLayout| l.size().get();
    let tree = m.heap_bytes(class);
    let r = m.try_reserve_insert().unwrap();
    let reserved = st.live.get() - live;
    assert_eq!(
        reserved,
        r.map().raw_parts().1 + 2,
        "1 leaf + height + 1 internals"
    );
    let bytes = r.reserved_bytes(class);
    assert_eq!(
        bytes,
        Plan::<Big, u64, Plain>::LEAF_LAYOUT.size().get()
            + (reserved - 1) * Plan::<Big, u64, Plain>::INTERNAL_LAYOUT.size().get()
    );
    assert_eq!(
        r.map().heap_bytes(class),
        tree,
        "heap_bytes excludes the reserve"
    );
    drop(r);
    assert_eq!(st.live.get(), live);
    // Set guard: read access and Debug.
    let (_st, a) = test_alloc();
    let mut s = BTreeSet::<_, _>::new_in(a);
    for i in 0..5u32 {
        s.insert(i).unwrap();
    }
    let r = s.try_reserve_insert().unwrap();
    assert_eq!(r.set().len(), 5);
    assert!(r.set().iter().copied().eq(0..5));
    assert!(r.reserved_bytes(class) > 0);
    assert_eq!(
        format!("{r:?}"),
        "ReservedInsert { set: {0, 1, 2, 3, 4}, .. }"
    );
}

// ------------------------------------------- try_replace_key: holes and gaps

std::thread_local! {
    /// Ids of live `DKey` / `DVal` objects. Dropping a dead id (a double
    /// drop) panics; more live ids than the map and model hold is a leak.
    static OBJS: RefCell<std::collections::BTreeSet<u64>> =
        const { RefCell::new(std::collections::BTreeSet::new()) };
    static NEXT_OBJ: Cell<u64> = const { Cell::new(0) };
}

fn new_obj() -> u64 {
    let id = NEXT_OBJ.with(|n| {
        let id = n.get();
        n.set(id + 1);
        id
    });
    OBJS.with(|o| o.borrow_mut().insert(id));
    id
}

fn drop_obj(id: u64) {
    let live = OBJS.with(|o| o.borrow_mut().remove(&id));
    assert!(live, "double drop of object {id}");
}

fn live_objs() -> usize {
    OBJS.with(|o| o.borrow().len())
}

/// A 128 B key like `Big` (nodes of `MIN_CAP` = 5, so trees get deep),
/// drop-tracked. Ordered by `k` through `CMP_FUSE`, so `Ord` can be made to
/// panic.
struct DKey {
    k: u32,
    id: u64,
    _pad: [u64; 14],
}

impl Drop for DKey {
    fn drop(&mut self) {
        drop_obj(self.id);
    }
}
impl Clone for DKey {
    fn clone(&self) -> Self {
        Self::mk(self.k)
    }
}
impl Debug for DKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "K{}", self.k)
    }
}
impl PartialEq for DKey {
    fn eq(&self, o: &Self) -> bool {
        self.k == o.k
    }
}
impl Eq for DKey {}
impl PartialOrd for DKey {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for DKey {
    fn cmp(&self, o: &Self) -> Ordering {
        CMP_FUSE.with(|f| match f.get() {
            Some(0) => {
                f.set(None);
                panic!("Ord fuse");
            }
            Some(n) => f.set(Some(n - 1)),
            None => {}
        });
        self.k.cmp(&o.k)
    }
}
impl MakeKey for DKey {
    fn mk(k: u32) -> Self {
        Self {
            k,
            id: new_obj(),
            _pad: [0; 14],
        }
    }
}

/// A drop-tracked value.
struct DVal {
    v: u64,
    id: u64,
}

impl DVal {
    fn of(v: u64) -> Self {
        Self { v, id: new_obj() }
    }
}
impl Drop for DVal {
    fn drop(&mut self) {
        drop_obj(self.id);
    }
}
impl Clone for DVal {
    fn clone(&self) -> Self {
        Self::of(self.v)
    }
}
impl Debug for DVal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "V{}", self.v)
    }
}
impl PartialEq for DVal {
    fn eq(&self, o: &Self) -> bool {
        self.v == o.v
    }
}

type DMap<C = Plain> = BTreeMap<DKey, DVal, TestAlloc, C>;
type DModel = StdMap<DKey, DVal>;
type DS = S<DKey, DVal>;

/// Every key and value is held exactly once by the map or the model, every
/// node block is in the tree, and the tree is valid and equals the model.
fn assert_clean<C: Counting>(st: &State, m: &DMap<C>, model: &DModel)
where
    DMap<C>: Stats<DKey, DVal>,
{
    assert_clean_with(st, m, model, 0);
}

/// [`assert_clean`] while the caller holds `extra` other live objects.
fn assert_clean_with<C: Counting>(st: &State, m: &DMap<C>, model: &DModel, extra: usize)
where
    DMap<C>: Stats<DKey, DVal>,
{
    check(m);
    assert_same(m, model);
    m.check_stats(model);
    let u = m.node_usage();
    assert_eq!(st.live.get(), u.leaves + u.internals, "node leak");
    assert_eq!(
        live_objs(),
        2 * (m.len() + model.len()) + extra,
        "key/value leaked or dropped twice"
    );
}

/// Move `from` to `to`, value kept, with an honest comparator.
#[allow(clippy::result_large_err)] // test helper; `DKey` is 128 B on purpose
fn rescore_d<C: Counting>(
    m: &mut DMap<C>,
    from: u32,
    to: u32,
    called: &Cell<bool>,
) -> super::map::ReplaceKeyResult<DKey, DVal> {
    m.try_replace_key(
        &DKey::mk(from),
        |k| to.cmp(&k.k),
        |_, v| {
            called.set(true);
            (DKey::mk(to), v)
        },
    )
}

/// Move `from` to `to` (value kept) under every allocation budget from 0 up.
/// Each refusal must leave the map unchanged (contents and shape), leak
/// nothing (nodes, keys, values) and not run `f`. The first success must
/// allocate exactly its budget, leave a valid tree that matches the model,
/// and free the unused reservation. Returns that budget.
fn rekey_every_budget<C: Counting>(
    st: &State,
    m: &mut DMap<C>,
    model: &mut DModel,
    from: u32,
    to: u32,
) -> usize
where
    DMap<C>: Stats<DKey, DVal>,
{
    let before = fingerprint(m);
    let live = st.live.get();
    let objs = live_objs();
    // Objects the caller holds besides the map and model (and `before`).
    let extra = objs - 2 * (m.len() + model.len() + before.kvs.len());
    for budget in 0.. {
        let called = Cell::new(false);
        let allocs = st.allocs.get();
        st.budget.set(Some(budget));
        let r = rescore_d(m, from, to, &called);
        st.budget.set(None);
        match r {
            Err(e) => {
                assert!(e.into_inner().is_none(), "honest comparator: no pair back");
                assert!(!called.get(), "f ran before the reservation");
                assert_eq!(fingerprint(m), before, "map changed on failure");
                assert_eq!(st.live.get(), live, "leak on failure");
                assert_eq!(live_objs(), objs, "key/value leak or double drop");
            }
            Ok(r) => {
                assert_eq!(st.allocs.get() - allocs, budget, "reservation not exact");
                let displaced = model
                    .remove(&DKey::mk(from))
                    .map(|v| model.insert(DKey::mk(to), v));
                assert_eq!(r, displaced, "{from} -> {to}");
                drop((r, displaced, before));
                assert_clean_with(st, m, model, extra);
                return budget;
            }
        }
    }
    unreachable!()
}

/// A map with keys `100 + 8 * i` for `i in 0..n` (value = key), inserted
/// ascending (`order == 0`, leaves left full), descending (1) or shuffled by
/// `seed`.
fn spaced_map(n: u32, order: u8, seed: u64) -> (Rc<State>, DMap, DModel) {
    spaced_map_in::<Plain>(n, order, seed)
}

/// [`spaced_map`] for either counting mode.
fn spaced_map_in<C: Counting>(n: u32, order: u8, seed: u64) -> (Rc<State>, DMap<C>, DModel) {
    let mut ks: Vec<u32> = (0..n).map(|i| 100 + 8 * i).collect();
    match order {
        0 => {}
        1 => ks.reverse(),
        _ => {
            let mut x = seed | 1;
            for i in (1..ks.len()).rev() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ks.swap(i, (x % (i as u64 + 1)) as usize);
            }
        }
    }
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<_, _, _, C>::new_in(a);
    let mut model = StdMap::new();
    for k in ks {
        m.insert(DKey::mk(k), DVal::of(u64::from(k))).unwrap();
        model.insert(DKey::mk(k), DVal::of(u64::from(k)));
    }
    (st, m, model)
}

/// The leftmost leaf right of internal element `(node, height, idx)`.
///
/// # Safety
/// The element exists and `height > 0`.
unsafe fn gap_leaf(node: NodePtr, height: usize, idx: usize) -> NodePtr {
    // SAFETY: caller.
    unsafe {
        let mut n = DS::edge(node, idx + 1);
        for _ in 1..height {
            n = DS::edge(n, 0);
        }
        n
    }
}

/// The leaf that loses an element when `key` (present) is removed: its own
/// leaf, or its predecessor's when it is internal. Also returns its height.
fn hole_leaf<C: Counting>(m: &DMap<C>, key: u32) -> (NodePtr, usize) {
    use super::map::Search;
    let Some(Search::Found(node, h, idx)) = m.search(&DKey::mk(key)) else {
        unreachable!("{key} absent")
    };
    if h == 0 {
        return (node, 0);
    }
    // SAFETY: test-only header reads of live nodes.
    unsafe {
        let mut n = DS::edge(node, idx);
        for _ in 1..h {
            n = DS::edge(n, DS::len(n));
        }
        (n, h)
    }
}

/// The leaf an absent `key` would be inserted into.
fn target_leaf<C: Counting>(m: &DMap<C>, key: u32) -> Option<NodePtr> {
    use super::map::Search;
    match m.search(&DKey::mk(key)) {
        Some(Search::GoDown(l, _)) => Some(l),
        _ => None,
    }
}

/// `true` if node `n` is full.
fn full(n: NodePtr) -> bool {
    // SAFETY: test-only header reads of a live node.
    unsafe { DS::len(n) == DS::cap(n) }
}

/// `true` if inserting into full leaf `t` splits up to a node on the path
/// from `h` to the root (a common ancestor of `t` and `h`, which is `h`'s
/// parent when they are siblings), or splits the root.
fn split_reaches_ancestor(t: NodePtr, h: NodePtr) -> bool {
    // SAFETY: test-only header reads of live nodes.
    unsafe {
        let mut anc = Vec::new();
        let mut p = DS::parent(h);
        while let Some(n) = p {
            anc.push(n);
            p = DS::parent(n);
        }
        let mut n = t;
        while full(n) {
            match DS::parent(n) {
                None => return true, // a new root, above everything
                Some(p) => n = p,
            }
        }
        anc.contains(&n)
    }
}

#[test]
fn miri_try_replace_key_same_key_is_free_and_shape_preserving() {
    // ZINCRBY by 0 / ZADD with the same score: the target is the
    // soft-removed slot itself. Every key, leaf or internal, moves with no
    // allocation and leaves the tree bit-for-bit the same shape, even when
    // the leaf right of an internal key is full.
    use super::map::Search;
    let n = if cfg!(miri) { 8 } else { 300 };
    let mut full_gap = 0;
    let orders: &[u8] = if cfg!(miri) { &[1] } else { &[0, 1, 2] };
    for &order in orders {
        let (st, mut m, mut model) = spaced_map(n, order, 7);
        // Fill the leaf right of every internal key: inserts at its front
        // fit without a split.
        for i in 0..n {
            let k = 100 + 8 * i;
            let Some(Search::Found(node, h, idx)) = m.search(&DKey::mk(k)) else {
                unreachable!()
            };
            if h == 0 {
                continue;
            }
            // SAFETY: test-only header reads of live nodes.
            let g = unsafe { gap_leaf(node, h, idx) };
            let mut j = 7;
            // `g` stays live: no split while it has room.
            while !full(g) {
                m.insert(DKey::mk(k + j), DVal::of(0)).unwrap();
                model.insert(DKey::mk(k + j), DVal::of(0));
                j -= 1;
            }
        }
        assert_clean(&st, &m, &model);
        let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
        for k in keys {
            let Some(Search::Found(node, h, idx)) = m.search(&DKey::mk(k)) else {
                unreachable!()
            };
            // SAFETY: test-only header reads of live nodes.
            if h > 0 && full(unsafe { gap_leaf(node, h, idx) }) {
                full_gap += 1;
            }
            let before = fingerprint(&m);
            assert_eq!(rekey_every_budget(&st, &mut m, &mut model, k, k), 0);
            assert_eq!(fingerprint(&m), before, "same-key move changed the tree");
        }
    }
    assert!(full_gap > 0, "no internal key with a full gap leaf");
}

#[test]
fn miri_try_replace_key_next_to_the_hole() {
    // The new key sorts right before or after the old one, within its
    // neighbours (the hole's leaf, or the gap right of an internal slot),
    // or just past a neighbour (across a leaf boundary, often into a full
    // leaf next to the hole, which then splits before the hole is repaired).
    // Under Miri: fewer keys and starting points, and only one offset per
    // side within the neighbours (`±7` lands in the same gap as `±1`). The
    // native run also runs that reduced configuration, so its coverage
    // assertions are checked on every native test run.
    if cfg!(miri) {
        next_to_the_hole(10, 2, &[-9, -1, 1, 9]);
    } else {
        next_to_the_hole(300, 1, &[-9, -7, -1, 1, 7, 9]);
        next_to_the_hole(10, 2, &[-9, -1, 1, 9]);
    }
}

fn next_to_the_hole(n: u32, step: usize, ds: &[i32]) {
    let (mut full_hole_leaf, mut beside_hole, mut beside_hole_internal) = (0, 0, 0);
    for order in [0, 2] {
        for i in (0..n).step_by(step) {
            for &d in ds {
                let (st, mut m, mut model) = spaced_map(n, order, 11);
                let from = 100 + 8 * i;
                let to = from.wrapping_add_signed(d);
                let (hole, fh) = hole_leaf(&m, from);
                if fh == 0 && d.abs() < 8 && full(hole) {
                    full_hole_leaf += 1;
                }
                // Past a neighbour: `to` is absent and its leaf is the same
                // before and after the soft removal.
                let t = target_leaf(&m, to).unwrap();
                let splits = t != hole && full(t);
                let reaches = splits && split_reaches_ancestor(t, hole);
                let used = rekey_every_budget(&st, &mut m, &mut model, from, to);
                if d.abs() < 8 {
                    assert_eq!(used, 0, "{from} -> {to} within its neighbours allocated");
                } else {
                    assert_eq!(used > 0, splits, "{from} -> {to}: split prediction");
                    if reaches {
                        beside_hole += 1;
                        if fh > 0 {
                            beside_hole_internal += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(full_hole_leaf > 0, "no move within a full leaf");
    assert!(
        beside_hole > 0,
        "no split reached the hole's sibling or ancestor"
    );
    assert!(
        beside_hole_internal > 0,
        "no internal key's move split up to the hole's ancestors"
    );
}

#[test]
fn miri_try_replace_key_internal_to_distant_full_leaf() {
    // An internal old key (the predecessor's leaf is short) moves to a full
    // leaf under another parent: the split runs before the hole is repaired.
    let n = if cfg!(miri) { 40 } else { 300 };
    let mut moved = 0;
    for order in [1, 2] {
        let (st, mut m, mut model) = spaced_map(n, order, 5);
        let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
        for (i, &from) in keys.iter().enumerate() {
            if !model.contains_key(&DKey::mk(from)) {
                continue;
            }
            let (hole, fh) = hole_leaf(&m, from);
            if fh == 0 {
                continue;
            }
            // SAFETY: test-only header reads of live nodes.
            let hp = unsafe { DS::parent(hole) };
            // The farthest full leaf (scan from the other end).
            let far = (0..n)
                .map(|j| if i < keys.len() / 2 { n - 1 - j } else { j })
                .map(|j| 100 + 8 * j + 3)
                .find(|&to| {
                    target_leaf(&m, to)
                        // SAFETY: as above.
                        .is_some_and(|t| full(t) && unsafe { DS::parent(t) } != hp)
                });
            let Some(to) = far else { continue };
            let used = rekey_every_budget(&st, &mut m, &mut model, from, to);
            assert!(used > 0, "{from} -> {to}: a full leaf needs a node");
            moved += 1;
        }
    }
    assert!(moved > 0, "no internal key moved to a distant full leaf");
}

#[test]
fn miri_try_replace_key_panics_drop_each_pair_once() {
    rekey_panics::<Plain>();
}

#[test]
fn miri_counted_try_replace_key_panics() {
    rekey_panics::<Counted>();
}

/// Panics in `new_cmp`, in `f` and in `Ord` after `f`, for leaf and
/// internal old keys: the map stays valid (counts included), nothing
/// leaks, and every key and value is dropped exactly once (`DKey`/`DVal`
/// count natively).
fn rekey_panics<C: Counting>()
where
    DMap<C>: Stats<DKey, DVal>,
{
    let n = if cfg!(miri) { 16 } else { 200 };
    let (st, mut m, mut model) = spaced_map_in::<C>(n, 2, 3);
    let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
    let step = if cfg!(miri) { 2 } else { 1 };
    for (i, &from) in keys.iter().enumerate().step_by(step) {
        let to = from + 1;
        match i % 4 {
            // `new_cmp` panics during the first search: nothing changes.
            0 => {
                let before = fingerprint(&m);
                let objs = live_objs();
                let r = catch_unwind(AssertUnwindSafe(|| {
                    let _ = m.try_replace_key(&DKey::mk(from), |_| panic!("cmp"), |k, v| (k, v));
                }));
                assert!(r.is_err());
                assert_eq!(fingerprint(&m), before);
                assert_eq!(live_objs(), objs);
                drop(before);
                assert_clean(&st, &m, &model);
                continue;
            }
            // `f` panics holding the old pair and a new key.
            1 => {
                let r = catch_unwind(AssertUnwindSafe(|| {
                    let _ = m.try_replace_key(
                        &DKey::mk(from),
                        |k| to.cmp(&k.k),
                        |k, v| {
                            let _held = (k, v, DKey::mk(to));
                            panic!("f")
                        },
                    );
                }));
                assert!(r.is_err());
            }
            // `Ord` panics at the 1st or 2nd comparison after `f` (the
            // neighbour check, then a re-search if it disagrees).
            fuse => {
                // In the soft-removed tree `to` has a neighbour on one side
                // only when `from` is the current minimum or maximum.
                let at_end = model.keys().next().map(|k| k.k) == Some(from)
                    || model.keys().next_back().map(|k| k.k) == Some(from);
                let r = catch_unwind(AssertUnwindSafe(|| {
                    let _ = m.try_replace_key(
                        &DKey::mk(from),
                        |k| to.cmp(&k.k),
                        |_, v| {
                            CMP_FUSE.with(|f| f.set(Some(fuse - 2)));
                            (DKey::mk(to), v)
                        },
                    );
                }));
                let fired = CMP_FUSE.with(|f| f.replace(None)).is_none();
                if !fired {
                    // The new gap is at an end of the tree: one comparison
                    // confirmed it, and the move went through. Anywhere
                    // else the second comparison must have fired.
                    assert!(fuse == 3 && at_end, "{from}: fuse {fuse} did not fire");
                    assert!(matches!(r, Ok(())));
                    let v = model.remove(&DKey::mk(from)).unwrap();
                    model.insert(DKey::mk(to), v);
                    assert_clean(&st, &m, &model);
                    continue;
                }
                assert!(r.is_err());
            }
        }
        model.remove(&DKey::mk(from));
        assert!(m.get(&DKey::mk(from)).is_none());
        assert!(m.get(&DKey::mk(to)).is_none());
        assert_clean(&st, &m, &model);
    }
    drop((m, model));
    assert_eq!(live_objs(), 0);
    assert_eq!(st.live.get(), 0);
}

#[test]
#[cfg(debug_assertions)]
fn miri_try_replace_key_debug_asserts_comparator_contract() {
    // A `new_cmp` that is not `Equal` for `f`'s key trips the assertion; a
    // `new_cmp` that panics inside that check unwinds the same way. Either
    // way the old entry is gone, the map valid, every object dropped once.
    let n = if cfg!(miri) { 16 } else { 200 };
    let (st, mut m, mut model) = spaced_map(n, 0, 0);
    let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
    let step = if cfg!(miri) { 3 } else { 1 };
    for (i, &from) in keys.iter().enumerate().step_by(step) {
        let to = from + 3;
        let r = if i % 2 == 0 {
            catch_unwind(AssertUnwindSafe(|| {
                let _ = m.try_replace_key(
                    &DKey::mk(from),
                    |_| Ordering::Less,
                    |_, v| (DKey::mk(to), v),
                );
            }))
        } else {
            // Stored keys never equal `to`: only the post-`f` check panics.
            catch_unwind(AssertUnwindSafe(|| {
                let _ = m.try_replace_key(
                    &DKey::mk(from),
                    |k| {
                        assert_ne!(k.k, to, "new_cmp panics in the contract check");
                        to.cmp(&k.k)
                    },
                    |_, v| (DKey::mk(to), v),
                );
            }))
        };
        let msg = r.unwrap_err();
        let text = msg
            .downcast_ref::<&str>()
            .map(|s| String::from(*s))
            .or_else(|| msg.downcast_ref::<String>().cloned())
            .unwrap();
        if i % 2 == 0 {
            assert!(text.contains("`new_cmp` disagrees"), "{text}");
        } else {
            assert!(text.contains("contract check"), "{text}");
        }
        model.remove(&DKey::mk(from));
        assert_clean(&st, &m, &model);
    }
}

/// The stored neighbours of `from` (`0` / `u32::MAX` at the ends).
fn neighbours(model: &DModel, from: u32) -> (u32, u32) {
    let pred = model
        .range(..DKey::mk(from))
        .next_back()
        .map_or(0, |(k, _)| k.k);
    let succ = model
        .range((Bound::Excluded(DKey::mk(from)), Bound::Unbounded))
        .next()
        .map_or(u32::MAX, |(k, _)| k.k);
    (pred, succ)
}

/// Fill some leaf not in `skip`, with all its keys outside `avoid` (an open
/// interval), by appending keys after its last one (no split). If
/// `one_leaf`, its parent has room, so an insertion into it needs exactly
/// one node. Returns a vacant key that lands at the end of that full leaf.
fn make_full_leaf<C: Counting>(
    m: &mut DMap<C>,
    model: &mut DModel,
    skip: &[NodePtr],
    one_leaf: bool,
    avoid: (u32, u32),
) -> Option<u32> {
    use super::map::Search;
    let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
    for w in keys.windows(2) {
        let (x, y) = (w[0], w[1]);
        if y - x < 2 || (y > avoid.0 && x < avoid.1) {
            continue;
        }
        let Some(Search::Found(l, 0, idx)) = m.search(&DKey::mk(x)) else {
            continue;
        };
        // SAFETY: test-only header reads of live nodes.
        let ok = unsafe {
            idx + 1 == DS::len(l)
                && !skip.contains(&l)
                && (!one_leaf || DS::parent(l).is_some_and(|p| !full(p)))
        };
        if !ok {
            continue;
        }
        // `x` is last in `l`, `y` is in an ancestor: keys in between are
        // appended to `l`, which has room until full.
        let mut t = x + 1;
        while !full(l) && t + 1 < y {
            m.insert(DKey::mk(t), DVal::of(0)).unwrap();
            model.insert(DKey::mk(t), DVal::of(0));
            t += 1;
        }
        if !full(l) {
            continue; // no room between `x` and `y`; the fillers stay
        }
        assert_eq!(target_leaf(m, t), Some(l));
        return Some(t);
    }
    None
}

#[test]
fn miri_try_replace_key_lying_comparator_refused() {
    lying_comparator_refused::<Plain>();
}

#[test]
fn miri_counted_try_replace_key_lying_comparator_refused() {
    lying_comparator_refused::<Counted>();
}

fn lying_comparator_refused<C: Counting>()
where
    DMap<C>: Stats<DKey, DVal>,
{
    // `new_cmp` points at the hole (never needs a node), the real key needs
    // a split and the allocation is refused: the pair comes back, the old
    // entry is gone, the tree is valid and nothing leaks.
    let n = if cfg!(miri) { 16 } else { 200 };
    let (st, mut m, mut model) = spaced_map_in::<C>(n, 0, 0);
    let mut refused = 0;
    for i in 0..n {
        let from = 100 + 8 * i;
        let to = 100 + 8 * ((i * 7 + 3) % n) + 3;
        st.budget.set(Some(0));
        let r = m.replace_key_impl(
            &DKey::mk(from),
            |k| from.cmp(&k.k),
            |_, v| (DKey::mk(to), v),
            false,
        );
        st.budget.set(None);
        let v = model.remove(&DKey::mk(from)).unwrap();
        match r {
            Ok(r) => assert_eq!(r, Some(model.insert(DKey::mk(to), v))),
            Err(e) => {
                assert_eq!(e.into_inner(), Some((DKey::mk(to), v)));
                refused += 1;
            }
        }
        assert_clean(&st, &m, &model);
    }
    assert!(refused > 0, "no lying move was refused");
}

#[test]
fn miri_try_replace_key_lying_comparator_shapes() {
    lying_comparator_shapes::<Plain>();
}

#[test]
fn miri_counted_try_replace_key_lying_comparator_shapes() {
    lying_comparator_shapes::<Counted>();
}

fn lying_comparator_shapes<C: Counting>()
where
    DMap<C>: Stats<DKey, DVal>,
{
    // `new_cmp` and `Ord` disagree on the kind of position:
    // 0: a full leaf, then the gap (same key, internal): refused at budget 0
    //    with the map unchanged; otherwise the reservation is freed and the
    //    tree keeps its exact shape.
    // 1/2: `Found`, then a full leaf: the fallback insert allocates; refused
    //    at budget 0 (the pair comes back, the old entry is gone) or not.
    // 3: a full leaf, then `Found`: the colliding entry takes the value.
    // 4: one full leaf, then another that also needs one node, under a
    //    memory cap that fits one node: the stale reservation is freed
    //    first, so the real one fits.
    let n = if cfg!(miri) { 40 } else { 200 };
    let mut seen = [0usize; 5];
    let orders: &[u8] = if cfg!(miri) { &[2] } else { &[0, 1, 2] };
    for &order in orders {
        let (st, mut m, mut model) = spaced_map_in::<C>(n, order, 9);
        let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
        for (i, &from) in keys.iter().enumerate() {
            if cfg!(miri) && seen.iter().all(|&s| s > 0) {
                break; // every kind covered: enough under Miri
            }
            if !model.contains_key(&DKey::mk(from)) {
                continue;
            }
            let (hole, fh) = hole_leaf(&m, from);
            let nb = neighbours(&model, from);
            let other = keys[(i + keys.len() / 2) % keys.len()];
            let other_ok = other != from && model.contains_key(&DKey::mk(other));
            let kind = if fh > 0 && (i % 2 == 0 || seen[0] == 0) {
                0
            } else {
                1 + i % 4
            };
            match kind {
                0 => {
                    let Some(far) = make_full_leaf(&mut m, &mut model, &[hole], false, nb) else {
                        continue;
                    };
                    let before = fingerprint(&m);
                    let objs = live_objs();
                    st.budget.set(Some(0));
                    let r = m.replace_key_impl(
                        &DKey::mk(from),
                        |k| far.cmp(&k.k),
                        |k, v| (k, v),
                        false,
                    );
                    st.budget.set(None);
                    assert_eq!(r, Err(InsertError::new(None)));
                    assert_eq!(fingerprint(&m), before);
                    check(&m);
                    let r = m.replace_key_impl(
                        &DKey::mk(from),
                        |k| far.cmp(&k.k),
                        |k, v| (k, v),
                        false,
                    );
                    assert_eq!(r, Ok(Some(None)));
                    assert_eq!(fingerprint(&m), before, "gap undo changed the shape");
                    assert_eq!(live_objs(), objs);
                    seen[0] += 1;
                }
                c @ (1 | 2) if other_ok => {
                    let Some(to) = make_full_leaf(&mut m, &mut model, &[hole], false, nb) else {
                        continue;
                    };
                    let refuse = c == 1;
                    if refuse {
                        st.budget.set(Some(0));
                    }
                    let r = m.replace_key_impl(
                        &DKey::mk(from),
                        |k| other.cmp(&k.k),
                        |_, v| (DKey::mk(to), v),
                        false,
                    );
                    st.budget.set(None);
                    let v = model.remove(&DKey::mk(from)).unwrap();
                    if refuse {
                        assert_eq!(r, Err(InsertError::new(Some((DKey::mk(to), v)))));
                        check(&m);
                    } else {
                        assert_eq!(r, Ok(Some(None)));
                        model.insert(DKey::mk(to), v);
                    }
                    seen[c] += 1;
                }
                3 if other_ok => {
                    let Some(far) = make_full_leaf(&mut m, &mut model, &[hole], false, nb) else {
                        continue;
                    };
                    let r = m.replace_key_impl(
                        &DKey::mk(from),
                        |k| far.cmp(&k.k),
                        |_, v| (DKey::mk(other), v),
                        false,
                    );
                    let v = model.remove(&DKey::mk(from)).unwrap();
                    let old = model.insert(DKey::mk(other), v);
                    assert_eq!(r, Ok(Some(old)));
                    seen[3] += 1;
                }
                4 => {
                    let Some(a) = make_full_leaf(&mut m, &mut model, &[hole], true, nb) else {
                        continue;
                    };
                    let la = target_leaf(&m, a).unwrap();
                    let Some(b) = make_full_leaf(&mut m, &mut model, &[hole, la], true, nb) else {
                        continue;
                    };
                    st.cap_live.set(Some(st.live.get() + 1));
                    let r = m.replace_key_impl(
                        &DKey::mk(from),
                        |k| a.cmp(&k.k),
                        |_, v| (DKey::mk(b), v),
                        false,
                    );
                    st.cap_live.set(None);
                    assert_eq!(r, Ok(Some(None)), "stale reservation not freed first");
                    let v = model.remove(&DKey::mk(from)).unwrap();
                    model.insert(DKey::mk(b), v);
                    seen[4] += 1;
                }
                _ => continue,
            }
            assert_clean(&st, &m, &model);
        }
    }
    assert!(seen.iter().all(|&s| s > 0), "{seen:?}");
}

mod rekey_prop {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: if cfg!(miri) { 4 } else { 256 },
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// [`rekey_fault_injection`] on a `Counted` tree: the counts are
        /// checked after every attempt (I9 and the order statistics).
        #[test]
        #[cfg_attr(miri, ignore)]
        fn rekey_fault_injection_counted(
            n in 1u32..300,
            order in 0u8..3,
            seed in any::<u64>(),
            moves in prop::collection::vec((any::<prop::sample::Index>(), -17i32..=17), 1..8),
        ) {
            let (st, mut m, mut model) = spaced_map_in::<Counted>(n, order, seed);
            for (pick, d) in moves {
                let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
                let from = keys[pick.index(keys.len())];
                let to = from.wrapping_add_signed(d);
                rekey_every_budget(&st, &mut m, &mut model, from, to);
            }
            drop((m, model));
            prop_assert_eq!(st.live.get(), 0);
            prop_assert_eq!(live_objs(), 0);
        }

        /// [`rekey_far_fault_injection`] on a `Counted` tree.
        #[test]
        #[cfg_attr(miri, ignore)]
        fn rekey_far_fault_injection_counted(
            n in 1u32..300,
            order in 1u8..3,
            seed in any::<u64>(),
            moves in prop::collection::vec(
                (any::<prop::sample::Index>(), any::<prop::sample::Index>()),
                1..12,
            ),
        ) {
            let (st, mut m, mut model) = spaced_map_in::<Counted>(n, order, seed);
            for (pick, target) in moves {
                let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
                let from = keys[pick.index(keys.len())];
                let to = 96 + target.index(8 * n as usize + 16) as u32;
                rekey_every_budget(&st, &mut m, &mut model, from, to);
            }
            drop((m, model));
            prop_assert_eq!(st.live.get(), 0);
            prop_assert_eq!(live_objs(), 0);
        }

        /// Same-key and neighbour moves (including onto a neighbour) under
        /// fault injection at every allocation.
        #[test]
        #[cfg_attr(miri, ignore)]
        fn rekey_fault_injection(
            n in 1u32..300,
            order in 0u8..3,
            seed in any::<u64>(),
            moves in prop::collection::vec((any::<prop::sample::Index>(), -17i32..=17), 1..8),
        ) {
            let (st, mut m, mut model) = spaced_map(n, order, seed);
            for (pick, d) in moves {
                let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
                let from = keys[pick.index(keys.len())];
                let to = from.wrapping_add_signed(d);
                rekey_every_budget(&st, &mut m, &mut model, from, to);
            }
            drop((m, model));
            prop_assert_eq!(st.live.get(), 0);
            prop_assert_eq!(live_objs(), 0);
        }

        /// Any key to any target (a vacant key, or onto another key) over
        /// descending and shuffled builds, under fault injection at every
        /// allocation.
        #[test]
        #[cfg_attr(miri, ignore)]
        fn rekey_far_fault_injection(
            n in 1u32..300,
            order in 1u8..3,
            seed in any::<u64>(),
            moves in prop::collection::vec(
                (any::<prop::sample::Index>(), any::<prop::sample::Index>()),
                1..12,
            ),
        ) {
            let (st, mut m, mut model) = spaced_map(n, order, seed);
            for (pick, target) in moves {
                let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
                let from = keys[pick.index(keys.len())];
                // 96..100 + 8n + 12: below, between, onto and past the keys.
                let to = 96 + target.index(8 * n as usize + 16) as u32;
                rekey_every_budget(&st, &mut m, &mut model, from, to);
            }
            drop((m, model));
            prop_assert_eq!(st.live.get(), 0);
            prop_assert_eq!(live_objs(), 0);
        }
    }
}

// ============================================================ B-4: Counted

/// Order-statistics checks against the model: a no-op for `Plain` trees, a
/// sampled check of every `Counted` query for counted ones (the counts
/// themselves are checked exhaustively by [`check`], invariant I9).
trait Stats<K, V> {
    fn check_stats(&self, model: &StdMap<K, V>);
}

impl<K, V, A: Allocator> Stats<K, V> for BTreeMap<K, V, A, Plain> {
    fn check_stats(&self, _: &StdMap<K, V>) {}
}

impl<K: MakeKey, V: Debug + PartialEq, A: Allocator> Stats<K, V> for BTreeMap<K, V, A, Counted> {
    fn check_stats(&self, model: &StdMap<K, V>) {
        let n = model.len();
        assert_eq!(self.len(), n);
        let keys: Vec<&K> = model.keys().collect();
        // Sampled indices: both ends, and a stride.
        let step = (n / 7).max(1);
        let mut idx: Vec<usize> = (0..n).step_by(step).collect();
        idx.extend(n.saturating_sub(2)..n);
        for &i in &idx {
            let (k, v) = self.nth(i).expect("nth in range");
            assert_eq!(k, keys[i], "nth({i})");
            assert_eq!(Some(v), model.get(k));
            assert_eq!(self.rank(k), i, "rank of present key");
            assert_eq!(self.index_of(k), Some(i));
        }
        assert!(self.nth(n).is_none());
        // Absent probes: rank is the lower bound.
        for probe in [0u32, 1, 7, 50, 99, 101, 333, 1001, u32::MAX / 2] {
            let q = K::mk(probe);
            let lower = model.range(..&q).count();
            assert_eq!(self.rank(&q), lower, "rank({probe})");
            assert_eq!(self.index_of(&q), model.contains_key(&q).then_some(lower));
        }
        // count_range on a few bound pairs, including reversed ones.
        if n > 0 {
            let a = keys[n / 3].clone();
            let b = keys[(2 * n) / 3].clone();
            let pairs = [
                (Bound::Included(&a), Bound::Included(&b)),
                (Bound::Excluded(&a), Bound::Excluded(&b)),
                (Bound::Included(&b), Bound::Excluded(&a)),
                (Bound::Excluded(&a), Bound::Excluded(&a)),
                (Bound::Unbounded, Bound::Included(&a)),
                (Bound::Excluded(&b), Bound::Unbounded),
            ];
            for (lo, hi) in pairs {
                let expect = model
                    .keys()
                    .filter(|k| {
                        let lo_ok = match lo {
                            Bound::Included(x) => *k >= x,
                            Bound::Excluded(x) => *k > x,
                            Bound::Unbounded => true,
                        };
                        let hi_ok = match hi {
                            Bound::Included(x) => *k <= x,
                            Bound::Excluded(x) => *k < x,
                            Bound::Unbounded => true,
                        };
                        lo_ok && hi_ok
                    })
                    .count();
                assert_eq!(self.count_range::<K, _>((lo, hi)), expect);
            }
            // An index slice.
            let (s, e) = (n / 4, n / 4 + n.min(5));
            let got = self.range_by_index(s..e);
            assert_eq!(got.len(), e.min(n) - s);
            assert!(got.map(|(k, _)| k).eq(keys[s..e.min(n)].iter().copied()));
        }
        assert_eq!(self.count_range::<K, _>(..), n);
    }
}

/// Index-based model ops: real on `Counted`, no-ops on `Plain`.
trait IdxOps<K> {
    fn drain_idx(&mut self, model: &mut StdMap<K, u64>, a: usize, b: usize, take: usize);
    fn nth_mut_set(&mut self, model: &mut StdMap<K, u64>, i: usize, v: u64);
}

impl<K, A: Allocator> IdxOps<K> for BTreeMap<K, u64, A, Plain> {
    fn drain_idx(&mut self, _: &mut StdMap<K, u64>, _: usize, _: usize, _: usize) {}
    fn nth_mut_set(&mut self, _: &mut StdMap<K, u64>, _: usize, _: u64) {}
}

impl<K: MakeKey, A: Allocator> IdxOps<K> for BTreeMap<K, u64, A, Counted> {
    fn drain_idx(&mut self, model: &mut StdMap<K, u64>, a: usize, b: usize, take: usize) {
        // `a..b` may be reversed or past the end: clamped, never a panic.
        let keys: Vec<K> = model.keys().cloned().collect();
        let (lo, hi) = (a.min(keys.len()), b.min(keys.len()));
        let want: Vec<(K, u64)> = if lo < hi {
            keys[lo..hi].iter().map(|k| (k.clone(), model[k])).collect()
        } else {
            Vec::new()
        };
        let mut d = self.drain_range_by_index(a..b);
        assert_eq!(d.len(), want.len());
        let got: Vec<_> = d.by_ref().take(take).collect();
        assert_eq!(got[..], want[..take.min(want.len())]);
        drop(d);
        for (k, _) in &want {
            model.remove(k);
        }
    }

    fn nth_mut_set(&mut self, model: &mut StdMap<K, u64>, i: usize, v: u64) {
        match self.nth_mut(i) {
            Some((k, x)) => {
                *x = v;
                *model.get_mut(k).unwrap() = v;
            }
            None => assert!(i >= model.len()),
        }
    }
}

/// Brute-force count of model keys in `(lo, hi)`.
fn model_count<K: Ord, V>(model: &StdMap<K, V>, lo: Bound<&K>, hi: Bound<&K>) -> usize {
    model
        .keys()
        .filter(|k| {
            (match lo {
                Bound::Included(x) => *k >= x,
                Bound::Excluded(x) => *k > x,
                Bound::Unbounded => true,
            }) && (match hi {
                Bound::Included(x) => *k <= x,
                Bound::Excluded(x) => *k < x,
                Bound::Unbounded => true,
            })
        })
        .count()
}

fn bounds_of(x: &Big) -> [Bound<&Big>; 3] {
    [Bound::Included(x), Bound::Excluded(x), Bound::Unbounded]
}

#[test]
fn miri_counted_queries() {
    // Empty map: every query answers, nothing panics.
    let (_st, a) = test_alloc();
    let mut e = BTreeMap::<Big, u64, _, Counted>::new_in(a);
    assert_eq!(e.rank(&Big::mk(3)), 0);
    assert_eq!(e.index_of(&Big::mk(3)), None);
    assert!(e.nth(0).is_none() && e.nth_mut(0).is_none());
    assert_eq!(e.count_range::<Big, _>(..), 0);
    assert_eq!(e.range_by_index(..).len(), 0);
    assert_eq!(e.drain_range_by_index(..).len(), 0);

    // Keys 0, 2, .., 2(n-1): deep enough for internal levels with 128 B keys.
    let n = if cfg!(miri) { 36 } else { 700 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<Big, u64, _, Counted>::new_in(a);
    let mut model = StdMap::new();
    for i in 0..n {
        let k = (i * 37) % n * 2;
        m.insert(Big::mk(k), u64::from(k)).unwrap();
        model.insert(Big::mk(k), u64::from(k));
    }
    assert!(m.raw_parts().1 >= 2, "test tree too shallow");
    check(&m);
    // rank / index_of for every present and absent probe; nth for all.
    let qstep = if cfg!(miri) { 5 } else { 1 };
    for q in (0..=2 * n + 1).step_by(qstep) {
        assert_eq!(
            m.rank(&Big::mk(q)) as u32,
            q.div_ceil(2).min(n),
            "rank({q})"
        );
        let want = (q % 2 == 0 && q < 2 * n).then_some((q / 2) as usize);
        assert_eq!(m.index_of(&Big::mk(q)), want);
    }
    for i in (0..n as usize).step_by(qstep) {
        let (k, v) = m.nth(i).unwrap();
        assert_eq!((k.0, *v), (2 * i as u32, 2 * i as u64));
        *m.nth_mut(i).unwrap().1 += 1;
        *model.get_mut(&Big::mk(2 * i as u32)).unwrap() += 1;
    }
    assert!(m.nth(n as usize).is_none());
    assert_same(&m, &model);
    // count_range: every bound kind pair, including reversed and equal.
    let stride = if cfg!(miri) { 23 } else { 29 };
    let probes: Vec<Big> = (0..=2 * n + 1).step_by(stride).map(Big::mk).collect();
    for a in &probes {
        for b in &probes {
            for lo in bounds_of(a) {
                for hi in bounds_of(b) {
                    assert_eq!(
                        m.count_range::<Big, _>((lo, hi)),
                        model_count(&model, lo, hi),
                        "{lo:?}..{hi:?}"
                    );
                }
            }
        }
    }
    // Range syntax forms.
    let (x, y) = (Big::mk(9), Big::mk(30));
    assert_eq!(m.count_range(&x..&y), 10);
    assert_eq!(m.count_range(&x..=&Big::mk(30)), 11);
    assert_eq!(m.count_range(&y..&x), 0);
    assert_eq!(m.count_range(..&x), 5);
    assert_eq!(m.count_range(&x..), n as usize - 5);
    // range_by_index: clamped, exact length, double-ended.
    let len = n as usize;
    let cases: [(Bound<usize>, Bound<usize>); 9] = [
        (Bound::Unbounded, Bound::Unbounded),
        (Bound::Included(3), Bound::Excluded(17)),
        (Bound::Excluded(3), Bound::Included(17)),
        (Bound::Included(17), Bound::Excluded(3)),
        (Bound::Included(5), Bound::Excluded(5)),
        (Bound::Included(len - 1), Bound::Unbounded),
        (Bound::Included(len), Bound::Unbounded),
        (Bound::Excluded(usize::MAX), Bound::Unbounded),
        (Bound::Included(2), Bound::Included(usize::MAX)),
    ];
    let keys: Vec<u32> = model.keys().map(|k| k.0).collect();
    for r in cases {
        let (a, b) = super::counted::index_bounds_for_test(&r, len);
        let want = &keys[a..b];
        let it = m.range_by_index(r);
        assert_eq!(it.len(), want.len(), "{r:?}");
        assert!(it.map(|(k, _)| k.0).eq(want.iter().copied()));
        let back: Vec<u32> = m.range_by_index(r).rev().map(|(k, _)| k.0).collect();
        assert!(back.iter().rev().eq(want.iter()));
        // Meeting in the middle.
        let mut it = m.range_by_index(r);
        let mut got = Vec::new();
        while let Some((k, _)) = it.next() {
            got.push(k.0);
            if let Some((k, _)) = it.next_back() {
                got.push(k.0);
            }
        }
        assert_eq!(got.len(), want.len());
    }
    // drain_range_by_index: partial consumption, the rest removed on drop.
    for (a, b, take) in [(3usize, 9usize, 2usize), (0, 1, 0), (10, 4, 1), (5, 25, 30)] {
        let keys: Vec<Big> = model.keys().cloned().collect();
        let (lo, hi) = (a.min(keys.len()), b.min(keys.len()));
        let gone: Vec<Big> = if lo < hi {
            keys[lo..hi].to_vec()
        } else {
            Vec::new()
        };
        let mut d = m.drain_range_by_index(a..b);
        assert_eq!(d.len(), gone.len());
        let got: Vec<Big> = d.by_ref().take(take).map(|(k, _)| k).collect();
        assert_eq!(got[..], gone[..take.min(gone.len())]);
        drop(d);
        for k in &gone {
            model.remove(k);
        }
        check(&m);
        assert_same(&m, &model);
        m.check_stats(&model);
    }
    drop(m);
    assert_eq!(st.live.get(), 0);

    // Sets.
    let (st, a) = test_alloc();
    let mut s = BTreeSet::<u32, _, Counted>::new_in(a);
    for i in 0..n {
        s.insert(i * 3).unwrap();
    }
    assert_eq!(s.rank(&7), 3);
    assert_eq!(s.index_of(&9), Some(3));
    assert_eq!(s.index_of(&10), None);
    assert_eq!(s.nth(4), Some(&12));
    assert_eq!(s.count_range(3..=12), 4);
    assert_eq!(s.count_range((Bound::Included(12), Bound::Excluded(3))), 0);
    let r = s.range_by_index(2..5);
    assert_eq!(r.len(), 3);
    assert!(r.copied().eq([6, 9, 12]));
    assert!(s.drain_range_by_index(..2).eq([0, 3]));
    assert_eq!(s.len(), n as usize - 2);
    check(s.as_map());
    drop(s);
    assert_eq!(st.live.get(), 0);
}

/// A value whose `Drop` panics when armed.
#[derive(Debug, PartialEq)]
struct Bomb(u64, bool);

impl Drop for Bomb {
    fn drop(&mut self) {
        if self.1 && !std::thread::panicking() {
            panic!("Bomb");
        }
    }
}

#[test]
fn miri_counted_bulk_paths_keep_counts() {
    let n = if cfg!(miri) { 50 } else { 600 };
    let (st, _) = test_alloc();
    // try_from_iter_in with duplicates (later wins).
    let mut m = BTreeMap::<Big, u64, _, Counted>::try_from_iter_in(
        (0..n)
            .map(|i| (Big::mk(i * 7 % n * 2), u64::from(i)))
            .chain((0..5).map(|i| (Big::mk(i * 2), 99))),
        TestAlloc(st.clone()),
    )
    .unwrap();
    let mut model: StdMap<Big, u64> = (0..n)
        .map(|i| (Big::mk(i * 7 % n * 2), u64::from(i)))
        .chain((0..5).map(|i| (Big::mk(i * 2), 99)))
        .collect();
    let verify = |m: &BTreeMap<Big, u64, TestAlloc, Counted>, model: &StdMap<Big, u64>| {
        check(m);
        assert_same(m, model);
        m.check_stats(model);
    };
    verify(&m, &model);
    // try_extend: odd keys.
    m.try_extend((0..n).map(|i| (Big::mk(2 * i + 1), 1)))
        .unwrap();
    model.extend((0..n).map(|i| (Big::mk(2 * i + 1), 1)));
    verify(&m, &model);
    // try_clone copies the counts.
    let c = m.try_clone().unwrap();
    verify(&c, &model);
    drop(c);
    // ReservedInsert: every operation of the guard.
    {
        let mut r = m.try_reserve_insert().unwrap();
        assert!(r.remove(&Big::mk(4)).is_some());
        let first = r.pop_first().unwrap();
        let last = r.pop_last().unwrap();
        assert_eq!(r.insert(Big::mk(10 * n), 5), None);
        model.remove(&Big::mk(4));
        model.remove(&first.0);
        model.remove(&last.0);
        model.insert(Big::mk(10 * n), 5);
    }
    verify(&m, &model);
    // Entry API.
    *m.entry(Big::mk(10 * n + 1)).or_insert(0).unwrap() += 1;
    model.insert(Big::mk(10 * n + 1), 1);
    if let super::Entry::Occupied(o) = m.entry(Big::mk(6)) {
        o.remove();
    }
    model.remove(&Big::mk(6));
    verify(&m, &model);
    // pop_first / pop_last.
    for _ in 0..5 {
        assert_eq!(m.pop_first(), model.pop_first());
        assert_eq!(m.pop_last(), model.pop_last());
    }
    verify(&m, &model);
    // retain, then a predicate that panics halfway.
    m.retain(|k, _| k.0 % 3 != 0);
    model.retain(|k, _| k.0 % 3 != 0);
    verify(&m, &model);
    let mut calls = 0;
    let half = m.len() / 2;
    let r = catch_unwind(AssertUnwindSafe(|| {
        m.retain(|k, _| {
            calls += 1;
            assert!(calls != half, "predicate");
            k.0 % 5 != 0
        })
    }));
    assert!(r.is_err());
    let mut seen = 0;
    model.retain(|k, _| {
        seen += 1;
        seen >= half || k.0 % 5 != 0
    });
    verify(&m, &model);
    // drain_range, partially consumed.
    let (lo, hi) = (Big::mk(n / 2), Big::mk(n));
    let got: Vec<_> = m.drain_range(&lo..&hi).take(3).collect();
    let want: Vec<_> = model
        .range(&lo..&hi)
        .take(3)
        .map(|(k, v)| (k.clone(), *v))
        .collect();
    assert_eq!(got, want);
    let gone: Vec<Big> = model.range(&lo..&hi).map(|(k, _)| k.clone()).collect();
    for k in gone {
        model.remove(&k);
    }
    verify(&m, &model);
    // into_iter teardown from both ends, then dropped half-consumed.
    let mut it = m.into_iter();
    assert_eq!(it.next(), model.pop_first());
    assert_eq!(it.next_back(), model.pop_last());
    drop(it);
    assert_eq!(st.live.get(), 0);

    // A panicking `Drop` inside drain_range_by_index: the map stays valid
    // with exact counts, and the panicking element is gone.
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<u32, Bomb, _, Counted>::new_in(a);
    let mut model = StdMap::new();
    for i in 0..n {
        m.insert(i, Bomb(u64::from(i), i == n / 2)).unwrap();
        model.insert(i, Bomb(u64::from(i), false));
    }
    let r = catch_unwind(AssertUnwindSafe(|| {
        drop(m.drain_range_by_index(n as usize / 4..))
    }));
    assert!(r.is_err());
    check(&m);
    for (k, _) in m.iter() {
        assert!(*k < n / 4 || *k > n / 2, "{k}");
    }
    // Every survivor is counted exactly.
    let ks: Vec<u32> = m.keys().copied().collect();
    for (i, k) in ks.iter().enumerate() {
        assert_eq!(m.rank(k), i);
        assert_eq!(m.nth(i).map(|(k, _)| *k), Some(*k));
    }
    m.retain(|_, v| {
        v.1 = false;
        true
    });
    drop((m, model));
    assert_eq!(st.live.get(), 0);
}

#[test]
fn miri_fault_insert_every_allocation_counted() {
    fault_insert_all_in::<Big, Counted>(if cfg!(miri) { 24 } else { 400 });
}

#[test]
fn miri_counted_rekey_every_budget() {
    // Same-key (gap routing), neighbour, collision and far moves on a
    // counted tree, under fault injection at every allocation: refusals
    // leave counts untouched (fingerprints include them), successes keep
    // them exact.
    let n = if cfg!(miri) { 30 } else { 200 };
    let (st, mut m, mut model) = spaced_map_in::<Counted>(n, 2, 5);
    let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
    let step = if cfg!(miri) { 7 } else { 1 };
    for (i, &from) in keys.iter().enumerate().step_by(step) {
        if !model.contains_key(&DKey::mk(from)) {
            continue;
        }
        let to = match i % 4 {
            0 => from,
            1 => from + 3,
            2 => from + 8,
            _ => 96 + (from * 7) % (8 * n + 16),
        };
        rekey_every_budget(&st, &mut m, &mut model, from, to);
    }
    drop((m, model));
    assert_eq!(st.live.get(), 0);
    assert_eq!(live_objs(), 0);
}

mod counted_prop {
    use super::*;
    use proptest::prelude::*;
    use std::collections::VecDeque;

    fn idx_bound() -> impl Strategy<Value = Bound<usize>> {
        prop_oneof![
            Just(Bound::Unbounded),
            (0usize..720).prop_map(Bound::Included),
            (0usize..720).prop_map(Bound::Excluded),
            Just(Bound::Included(usize::MAX)),
            Just(Bound::Excluded(usize::MAX)),
        ]
    }

    /// `[a, b)` of `(lo, hi)` clamped to `len`, computed without overflow
    /// (independently of `index_bounds`).
    fn expect(lo: Bound<usize>, hi: Bound<usize>, len: usize) -> (usize, usize) {
        let a = match lo {
            Bound::Included(a) => a as u128,
            Bound::Excluded(a) => a as u128 + 1,
            Bound::Unbounded => 0,
        };
        let b = match hi {
            Bound::Included(b) => b as u128 + 1,
            Bound::Excluded(b) => b as u128,
            Bound::Unbounded => len as u128,
        };
        let b = b.min(len as u128) as usize;
        (a.min(b as u128) as usize, b)
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: if cfg!(miri) { 4 } else { 256 },
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// `range_by_index` over wide index ranges of a deep tree (128 B
        /// keys: many internal levels), consumed by an arbitrary mix of
        /// `next` and `next_back`: the same elements as the std model, in
        /// order from both ends, with an exact `len` at every step.
        #[test]
        #[cfg_attr(miri, ignore)]
        fn range_by_index_alternating_ends(
            n in 0u32..700,
            seed in any::<u64>(),
            lo in idx_bound(),
            hi in idx_bound(),
            sides in prop::collection::vec(any::<bool>(), 0..800),
        ) {
            let mut ks: Vec<u32> = (0..n).map(|i| 2 * i).collect();
            let mut x = seed | 1;
            for i in (1..ks.len()).rev() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ks.swap(i, (x % (i as u64 + 1)) as usize);
            }
            let (_st, a) = test_alloc();
            let mut m = BTreeMap::<Big, u64, _, Counted>::new_in(a);
            for &k in &ks {
                m.insert(Big::mk(k), u64::from(k)).unwrap();
            }
            let (a, b) = expect(lo, hi, n as usize);
            let mut want: VecDeque<u32> = (a..b).map(|i| 2 * i as u32).collect();
            let mut it = m.range_by_index((lo, hi));
            prop_assert_eq!(it.len(), want.len());
            for back in sides {
                let (got, exp) = if back {
                    (it.next_back(), want.pop_back())
                } else {
                    (it.next(), want.pop_front())
                };
                prop_assert_eq!(got.map(|(k, v)| (k.0, *v)), exp.map(|k| (k, u64::from(k))));
                prop_assert_eq!(it.len(), want.len());
            }
            prop_assert!(it.map(|(k, _)| k.0).eq(want.iter().copied()));
        }
    }
}

// ============================================================ B-5

/// The root-leaf tiers of a `(K, V)` plan.
fn tiers<K, V, C: Counting>() -> Vec<usize> {
    let (t, n) = Plan::<K, V, C>::TIERS;
    t[..n].to_vec()
}

#[test]
fn small_leaf_tiers_land_in_classes() {
    use super::node::span_class;
    // Design §4.5 table (24 B KBytes stand-in): every row.
    fn row<K, V>(want: &[usize]) {
        let t = tiers::<K, V, Plain>();
        assert_eq!(t, want, "{}", core::any::type_name::<(K, V)>());
        assert_eq!(tiers::<K, V, Counted>(), t, "leaves do not depend on C");
        assert_eq!(*t.last().unwrap(), Plan::<K, V, Plain>::L_CAP);
        for &c in &t[..t.len() - 1] {
            // Each tier fills its class: one more slot would not fit.
            let class = span_class(Slots::<K, V>::leaf_size(c));
            assert!(
                Slots::<K, V>::leaf_size(c + 1) > class,
                "tier {c} leaves room"
            );
            assert!(Plan::<K, V, Plain>::leaf_layout(c).size().get() <= class);
        }
    }
    row::<[u64; 4], ()>(&[1, 2, 4, 9, 15]); // zset ZKey 32 B
    row::<(u64, u64), ()>(&[1, 2, 4, 9, 19, 31]); // id / expiry set
    row::<[u64; 3], [u64; 2]>(&[1, 2, 4, 9, 12]); // WATCH 24 + 16
    row::<(u64, u64), [u64; 5]>(&[1, 2, 4, 8]); // PEL 16 + 40
    row::<u64, [u64; 7]>(&[1, 2, 4, 7]); // determ-cache 8 + 56
    row::<(u64, u64), [u64; 2]>(&[1, 2, 4, 9, 15]); // stream entries 16 + 16
    row::<[u64; 3], [u64; 7]>(&[1, 2, 4, 6]); // consumers 24 + 56
    row::<[u64; 3], [u64; 4]>(&[1, 2, 4, 8]); // pub/sub 24 + 32
                                              // 16 B KBytes variant.
    row::<[u64; 3], ()>(&[1, 2, 4, 8, 18, 20]); // zset 24 B
    row::<(u64, u64), [u64; 4]>(&[1, 2, 4, 9, 10]); // PEL 16 + 32
    row::<(u64, u64), [u64; 7]>(&[1, 2, 4, 6]); // consumers 16 + 56
                                                // ZSTs: one fixed capacity, no tiers.
    assert_eq!(tiers::<(), (), Plain>(), [Plan::<(), (), Plain>::L_CAP]);
}

#[test]
#[cfg_attr(miri, ignore)] // SpanHeap pages; tiers are covered by the miri_tier_* tests
fn small_tree_footprints() {
    // Consequences in §4.5: a 1-member zset is one 48 B block, 3 members
    // one 160 B block; a 1-entry PEL one 80 B block.
    use forge_alloc::{HeapPages, SpanHeap};
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);
    let mut z = BTreeSet::<[u64; 4], _>::new_in(heap.clone());
    z.insert([1; 4]).unwrap();
    assert_eq!(heap.stats().in_use, 48);
    z.insert([2; 4]).unwrap();
    z.insert([3; 4]).unwrap();
    assert_eq!(heap.stats().in_use, 160);
    assert_eq!(z.node_usage().root_leaf_cap, Some(4));
    drop(z);
    let mut pel = BTreeMap::<(u64, u64), [u64; 5], _>::new_in(heap.clone());
    pel.insert((1, 1), [0; 5]).unwrap();
    assert_eq!(heap.stats().in_use, 80);
    drop(pel);
    assert_eq!(heap.stats().in_use, 0);
}

#[test]
fn miri_tier_growth_is_transactional() {
    // Each full small root grows by exactly one allocation; refused, the
    // tree is unchanged and the pair comes back.
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<[u64; 4], u8, _>::new_in(a);
    let t = tiers::<[u64; 4], u8, Plain>();
    assert_eq!(t, [1, 2, 4, 9, 15]);
    let mut k = 0u64;
    st.budget.set(Some(0));
    assert_eq!(m.insert([k; 4], 0).unwrap_err().into_inner(), ([k; 4], 0));
    st.budget.set(None);
    assert!(m.is_empty() && st.live.get() == 0);
    for w in t.windows(2) {
        while m.len() < w[0] {
            m.insert([k; 4], 0).unwrap();
            k += 1;
        }
        assert_eq!(m.node_usage().root_leaf_cap, Some(w[0]));
        let fp = fingerprint(&m);
        st.budget.set(Some(0));
        assert_eq!(m.insert([k; 4], 1).unwrap_err().into_inner(), ([k; 4], 1));
        assert_eq!(fingerprint(&m), fp, "refused growth changed the tree");
        st.budget.set(Some(1));
        m.insert([k; 4], 1).unwrap();
        st.budget.set(None);
        k += 1;
        assert_eq!(m.node_usage().root_leaf_cap, Some(w[1]));
        assert_eq!(st.live.get(), 1, "old tier freed");
        check(&m);
    }
    // try_reserve_insert on a small full root reserves just the next tier.
    let mut s = BTreeMap::<[u64; 4], u8, _>::new_in(TestAlloc(st.clone()));
    for i in 0..t[1] as u64 {
        s.insert([i; 4], 0).unwrap();
    }
    let r = s.try_reserve_insert().unwrap();
    assert_eq!(
        st.live.get(),
        1 + 1 + 1,
        "m's root, s's root, one tier block"
    );
    st.budget.set(Some(0));
    assert_eq!(r.insert([99; 4], 0), None);
    st.budget.set(None);
    assert_eq!(s.node_usage().root_leaf_cap, Some(t[2]));
    check(&s);
}

#[test]
fn miri_tier_shrink_best_effort() {
    // `u32` set: tiers 4, 8, 16, 36, 76, then L_CAP.
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<u32, (), _, Counted>::new_in(a);
    let t = tiers::<u32, (), Counted>();
    let top = t[t.len() - 2];
    let lower = Plan::<u32, (), Counted>::prev_tier(top).unwrap();
    for i in 0..top as u32 {
        m.insert(i, ()).unwrap();
    }
    assert_eq!(m.node_usage().root_leaf_cap, Some(top));
    // Down to below a quarter of the tier with every allocation refused:
    // the removals succeed and the leaf stays.
    st.budget.set(Some(0));
    let mut next = 0u32;
    while m.len() >= top / 4 {
        assert!(m.remove(&next).is_some());
        next += 1;
    }
    st.budget.set(None);
    assert_eq!(
        m.node_usage().root_leaf_cap,
        Some(top),
        "refused shrink keeps the leaf"
    );
    check(&m);
    // Inside a guard nothing shrinks either; dropping it (no position held
    // any more) moves the leaf down (one allocation, the old block freed).
    let allocs = st.allocs.get();
    {
        let mut r = m.try_reserve_insert().unwrap();
        assert!(r.pop_first().is_some());
        assert!(r.remove(&(next + 1)).is_some());
        assert_eq!(r.map().node_usage().root_leaf_cap, Some(top));
    }
    // The reservation's block and the smaller tier.
    assert_eq!(st.allocs.get() - allocs, 2);
    assert_eq!(m.node_usage().root_leaf_cap, Some(lower));
    assert_eq!(st.live.get(), 1);
    check(&m);
    m.clear();
    assert_eq!(st.live.get(), 0);
}

#[test]
#[cfg_attr(miri, ignore)] // as above
fn small_tree_churn_accounting() {
    // 1-, 3- and 10-member churn on SpanHeap: heap_bytes is exact after every
    // operation, the root tier never strays far from the size, and in_use
    // returns to 0.
    use forge_alloc::{HeapPages, SpanHeap};
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);
    let class =
        |l: NonZeroLayout| SpanHeap::<&HeapPages>::class_size(l).expect("node fits a size class");
    let rounds = if cfg!(miri) { 60 } else { 3000 };
    for members in [1u64, 3, 10] {
        let mut z = BTreeSet::<[u64; 4], _>::new_in(heap.clone());
        let mut x = 7u64;
        for i in 0..members {
            z.insert([i; 4]).unwrap();
        }
        for _ in 0..rounds {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let k = x % (2 * members);
            if z.len() as u64 > members || (z.len() as u64 == members && x & 1 == 0) {
                z.remove(&[k; 4]);
            } else {
                z.insert([k; 4]).unwrap();
            }
            assert_eq!(z.heap_bytes(class), heap.stats().in_use);
            check(z.as_map());
        }
        drop(z);
        assert_eq!(heap.stats().in_use, 0, "{members}-member churn leaked");
    }
}

#[test]
#[cfg_attr(miri, ignore)] // size; `miri_append_split_spine` covers the unsafe paths
fn ascending_fill_is_dense() {
    // Append splits keep left nodes full: monotonic inserts and sorted
    // `try_from_iter_in` fill nodes to >= 95% (median splits: ~50%).
    fn fill<K, V, A: Allocator, C: Counting>(m: &BTreeMap<K, V, A, C>) -> f64 {
        let u = m.node_usage();
        let slots = u.leaves * Plan::<K, V, C>::L_CAP + u.internals * Plan::<K, V, C>::I_CAP;
        m.len() as f64 / slots as f64
    }
    let n = if cfg!(miri) { 2000 } else { 200_000 };
    let mut s = BTreeSet::<u64>::new();
    for i in 0..n {
        s.insert(i).unwrap();
    }
    check(s.as_map());
    assert!(fill(s.as_map()) >= 0.95, "set fill {}", fill(s.as_map()));
    let mut m = BTreeMap::<u64, u64, Global, Counted>::default();
    for i in 0..n {
        m.insert(i, i).unwrap();
    }
    check(&m);
    assert!(fill(&m) >= 0.95, "map fill {}", fill(&m));
    let b =
        BTreeMap::<u64, u64>::try_from_iter_in((0..n).map(|i| (i, i)), Global::default()).unwrap();
    check(&b);
    assert!(fill(&b) >= 0.95, "from_iter fill {}", fill(&b));
    // Removing from the end keeps everything valid (underfull spine).
    let mut b = b;
    for _ in 0..n / 3 {
        b.pop_last();
    }
    check(&b);
}

#[test]
fn miri_from_iter_append_fast_path() {
    // Sorted input: one `Ord` call per element after the first. Unsorted
    // and duplicate input falls back to search (later pair wins).
    let n = if cfg!(miri) { 60 } else { 2000 };
    ORD_CALLS.with(|c| c.set(0));
    let (st, a) = test_alloc();
    let m = BTreeMap::<OrdCounted, u32, _>::try_from_iter_in((0..n).map(|i| (OrdCounted(i), i)), a)
        .unwrap();
    assert_eq!(ORD_CALLS.with(Cell::get), n as usize - 1);
    check(&m);
    assert!(m.iter().map(|(k, _)| k.0).eq(0..n));
    drop(m);
    assert_eq!(st.live.get(), 0);
    let input = [(5, 'a'), (1, 'b'), (9, 'c'), (5, 'd'), (10, 'e'), (2, 'f')];
    let m = BTreeMap::<u32, char, _>::try_from_iter_in(input, TestAlloc(st.clone())).unwrap();
    let want: StdMap<u32, char> = input.into_iter().collect();
    assert_same(&m, &want);
    check(&m);
    // All-or-nothing under fault injection.
    for budget in 0..4 {
        st.budget.set(Some(budget));
        let r = BTreeMap::<u32, u32, _>::try_from_iter_in(
            (0..n).map(|i| (i, i)),
            TestAlloc(st.clone()),
        );
        st.budget.set(None);
        if let Ok(m) = r {
            check(&m);
            assert_eq!(m.len(), n as usize);
        }
        assert_eq!(st.live.get(), 1, "partial tree freed");
    }
}

/// Bulk drain over every `(a, b)` index pair of a deep tree (both bounds on
/// a stride), fully dropped or after taking one element, on both counting
/// modes. Elements are drop-tracked: each is dropped exactly once.
fn bulk_drain_shapes<C: Counting>()
where
    DMap<C>: Stats<DKey, DVal>,
{
    let n = if cfg!(miri) { 26 } else { 260 };
    let stride = if cfg!(miri) { 7 } else { 3 };
    let (st, base, model0) = spaced_map_in::<C>(n, 2, 11);
    let keys: Vec<u32> = model0.keys().map(|k| k.k).collect();
    for a in (0..=keys.len()).step_by(stride) {
        for b in (a..=keys.len()).step_by(stride).chain([keys.len()]) {
            for take in [0usize, 1] {
                if cfg!(miri) && take != (a + b) % 2 {
                    continue; // one of the two per pair under Miri
                }
                let mut m = base.try_clone().unwrap();
                let mut model = model0.clone();
                let lo = keys.get(a).map_or(u32::MAX, |&k| k);
                let hi = keys.get(b).map_or(u32::MAX, |&k| k);
                let mut d = m.drain_range(DKey::mk(lo)..DKey::mk(hi));
                assert_eq!(d.len(), b - a);
                let got: Vec<_> = d.by_ref().take(take).collect();
                drop(d);
                for (i, (k, _)) in got.iter().enumerate() {
                    assert_eq!(k.k, keys[a + i]);
                }
                drop(got);
                for &k in &keys[a..b] {
                    model.remove(&DKey::mk(k));
                }
                check(&m);
                assert_same(&m, &model);
                m.check_stats(&model);
                let (ub, um) = (base.node_usage(), m.node_usage());
                assert_eq!(
                    st.live.get(),
                    ub.leaves + ub.internals + um.leaves + um.internals
                );
                assert_eq!(
                    live_objs(),
                    2 * (m.len() + model.len() + base.len() + model0.len())
                );
                drop((m, model));
            }
        }
    }
    drop((base, model0));
    assert_eq!(st.live.get(), 0);
    assert_eq!(live_objs(), 0);
}

#[test]
fn miri_bulk_drain_shapes() {
    bulk_drain_shapes::<Plain>();
}

#[test]
fn miri_bulk_drain_shapes_counted() {
    bulk_drain_shapes::<Counted>();
}

#[test]
fn miri_bulk_drain_drop_panic() {
    // A panicking element `Drop` in the bulk path: the rest is still
    // dropped once and cut out; the tree stays valid.
    let n = if cfg!(miri) { 40 } else { 400 };
    for bomb in [n / 4, n / 2, n - 1] {
        let (st, a) = test_alloc();
        let mut m = BTreeMap::<u32, Bomb, _>::new_in(a);
        for i in 0..n {
            m.insert(i, Bomb(u64::from(i), i == bomb)).unwrap();
        }
        let r = catch_unwind(AssertUnwindSafe(|| drop(m.drain_range(n / 4..))));
        assert!(r.is_err());
        check(&m);
        assert!(m.keys().copied().eq(0..n / 4));
        drop(m);
        assert_eq!(st.live.get(), 0);
    }
}

fn append_split_spine<C: Counting>()
where
    BTreeMap<Big, u64, TestAlloc, C>: Stats<Big, u64>,
{
    // Ascending inserts into a deep tree (128 B keys, caps of 5) split every
    // spine node unevenly; removals from the end then hit the underfull
    // spine nodes.
    let n = if cfg!(miri) { 120 } else { 1200 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<Big, u64, _, C>::new_in(a);
    let mut model = StdMap::new();
    for i in 0..n {
        m.insert(Big::mk(i), u64::from(i)).unwrap();
        model.insert(Big::mk(i), u64::from(i));
        if i % 7 == 0 || cfg!(not(miri)) {
            check(&m);
        }
    }
    assert!(m.raw_parts().1 >= 2);
    m.check_stats(&model);
    for i in 0..n / 2 {
        if i % 3 == 0 {
            assert_eq!(m.pop_last(), model.pop_last());
        } else {
            let k = Big::mk(n - 1 - 2 * i);
            assert_eq!(m.remove(&k), model.remove(&k));
        }
        check(&m);
    }
    assert_same(&m, &model);
    m.check_stats(&model);
    drop(m);
    assert_eq!(st.live.get(), 0);
}

#[test]
fn miri_append_split_spine() {
    append_split_spine::<Plain>();
}

#[test]
fn miri_append_split_spine_counted() {
    append_split_spine::<Counted>();
}

// ============================================================ B-5 review

fn xs(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// `heap_bytes` with exact layout sizes equals the bytes the allocator
/// holds for the tree.
fn assert_bytes<K, V, C: Counting>(st: &State, m: &BTreeMap<K, V, TestAlloc, C>) {
    assert_eq!(
        m.heap_bytes(|l| l.size().get()),
        st.bytes.get(),
        "heap_bytes drift"
    );
}

/// Random-shape bulk drains: trees built from ascending runs (append splits,
/// underfull spine nodes), random inserts and removals, then drained by key
/// and by index with partial consumption. Deep trees (`Big`, caps of 5).
fn bulk_drain_random<C: Counting>()
where
    BTreeMap<Big, u64, TestAlloc, C>: IdxOps<Big> + Stats<Big, u64>,
{
    let (rounds, steps) = if cfg!(miri) { (2, 60) } else { (200, 400) };
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..rounds {
        let (st, a) = test_alloc();
        let mut m = BTreeMap::<Big, u64, _, C>::new_in(a);
        let mut model = StdMap::new();
        let mut top = 0u32;
        for _ in 0..steps {
            let r = xs(&mut x);
            let pick = |r: u64, top: u32| ((r >> 20) % u64::from(top + 2)) as u32;
            let op = match r % 16 {
                0..=6 => {
                    top += 1 + ((r >> 8) % 3) as u32;
                    Op::Insert(top, r)
                }
                7..=9 => Op::Insert(pick(r, top), r),
                10 => Op::Remove(pick(r, top)),
                11 => Op::PopLast,
                12..=14 => {
                    let (a, b) = (pick(r, top), pick(r >> 9, top));
                    let lo = if r & 1 << 40 != 0 {
                        Bnd::Inc(a)
                    } else {
                        Bnd::Exc(a)
                    };
                    let hi = if r & 1 << 41 != 0 {
                        Bnd::Unb
                    } else {
                        Bnd::Exc(b)
                    };
                    Op::Drain(lo, hi, ((r >> 50) % 3) as usize)
                }
                _ => {
                    let n = model.len() + 1;
                    let (a, b) = ((r >> 8) as usize % n, (r >> 30) as usize % n);
                    Op::DrainIdx(a.min(b), a.max(b), ((r >> 50) % 3) as usize)
                }
            };
            apply(&mut m, &mut model, &op);
            check(&m);
            assert_bytes(&st, &m);
            if matches!(op, Op::Drain(..) | Op::DrainIdx(..)) {
                assert_same(&m, &model);
                m.check_stats(&model);
            }
        }
        assert_same(&m, &model);
        drop(m);
        assert_eq!(st.live.get(), 0);
        assert_eq!(st.bytes.get(), 0);
    }
}

#[test]
fn miri_b5r_bulk_drain_random_shapes() {
    bulk_drain_random::<Plain>();
}

#[test]
fn miri_b5r_bulk_drain_random_shapes_counted() {
    bulk_drain_random::<Counted>();
}

/// Small trees through every operation, around all tier boundaries:
/// `heap_bytes` is exact after each one (growth, shrink, guards, re-keys,
/// drains), and the tree is valid.
fn small_tree_bytes<C: Counting>()
where
    BTreeMap<u32, u64, TestAlloc, C>: IdxOps<u32> + Stats<u32, u64>,
{
    let steps = if cfg!(miri) { 400 } else { 20_000 };
    let keys = 40u64;
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<u32, u64, _, C>::new_in(a);
    let mut model = StdMap::new();
    for _ in 0..steps {
        let r = xs(&mut x);
        let k = ((r >> 8) % keys) as u32;
        let k2 = ((r >> 24) % keys) as u32;
        // Biased to grow until large, then to shrink, so the root walks
        // up and down the tiers.
        let grow = (r >> 40) % 64 < 40 || model.len() < 2;
        let op = match (r % 12, grow) {
            (0..=4, true) => Op::Insert(k, r),
            (0..=4, false) => Op::Remove(k),
            (5, _) => Op::Move(k, k2),
            (6, _) => Op::Rekey(k, k2),
            (7, _) => Op::EntryRemove(k),
            (8, _) => Op::OrInsertWith(k, r),
            (9, _) => Op::PopFirst,
            (10, _) => Op::Drain(
                Bnd::Inc(k.min(k2)),
                Bnd::Exc(k.max(k2)),
                (r >> 50) as usize % 2,
            ),
            _ => Op::Retain(r),
        };
        apply(&mut m, &mut model, &op);
        check(&m);
        assert_bytes(&st, &m);
    }
    assert_same(&m, &model);
    m.check_stats(&model);
    drop(m);
    assert_eq!(st.bytes.get(), 0);
}

#[test]
fn miri_b5r_small_tree_bytes() {
    small_tree_bytes::<Plain>();
}

#[test]
fn miri_b5r_small_tree_bytes_counted() {
    small_tree_bytes::<Counted>();
}

#[test]
fn b5r_shrink_tier_leaves_room() {
    // Hysteresis: a shrink always lands strictly above `len` with at least
    // the old `cap / 4` margin, so the next insert never grows right back.
    fn rows<K, V>() {
        let t = tiers::<K, V, Plain>();
        for w in t.windows(2) {
            assert!(4 * w[0] >= w[1], "tier gap {w:?} > 4x");
        }
        for &cap in &t {
            for len in 1..cap.div_ceil(4) {
                if let Some(s) = Plan::<K, V, Plain>::shrink_tier(cap, len) {
                    assert!(s < cap && s > len, "cap {cap} len {len} -> {s}");
                    assert!(t.contains(&s));
                }
            }
        }
    }
    rows::<u8, ()>();
    rows::<u32, ()>();
    rows::<u32, u64>();
    rows::<[u64; 4], ()>();
    rows::<[u64; 4], u8>();
    rows::<(u64, u64), [u64; 5]>();
    rows::<[u64; 3], [u64; 7]>();
    rows::<Big, u64>();
}

// ---- D-1: panicking element `Drop` in the bulk drain, every shape

std::thread_local! {
    static PDROPS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// A 128 B key (caps of 5) that records its drop and can panic in it.
#[derive(Debug)]
struct PK(u32, bool, #[allow(dead_code)] [u64; 14]);
/// A value that records its drop and can panic in it.
#[derive(Debug)]
struct PV(u32, bool);

fn pdrop(slot: usize, bomb: bool) {
    PDROPS.with(|d| d.borrow_mut()[slot] += 1);
    if bomb && !std::thread::panicking() {
        panic!("PBomb");
    }
}
impl Drop for PK {
    fn drop(&mut self) {
        pdrop(2 * self.0 as usize, self.1);
    }
}
impl Drop for PV {
    fn drop(&mut self) {
        pdrop(2 * self.0 as usize + 1, self.1);
    }
}
impl PartialEq for PK {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for PK {}
impl PartialOrd for PK {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for PK {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.cmp(&o.0)
    }
}
impl core::borrow::Borrow<u32> for PK {
    fn borrow(&self) -> &u32 {
        &self.0
    }
}

/// Drain `lo..hi` of `0..n` after taking `take`, with the key or value of
/// element `bomb` panicking in `Drop`: every element drops exactly once,
/// the survivors are `0..lo` and `hi..n`, and the tree is valid.
fn drain_panic_case<C: Counting>(n: u32, lo: u32, hi: u32, take: usize, bomb: u32, key: bool) {
    PDROPS.with(|d| *d.borrow_mut() = vec![0; 2 * n as usize]);
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<PK, PV, _, C>::new_in(a);
    for i in 0..n {
        m.insert(PK(i, key && i == bomb, [0; 14]), PV(i, !key && i == bomb))
            .unwrap();
    }
    let r = catch_unwind(AssertUnwindSafe(|| {
        let mut d = m.drain_range(lo..hi);
        let got: Vec<_> = d.by_ref().take(take).collect();
        drop(got);
        drop(d);
    }));
    assert!(r.is_err(), "the bomb went off");
    check(&m);
    assert_eq!(m.len() as u32, lo + (n - hi));
    assert!(m.keys().map(|k| k.0).eq((0..lo).chain(hi..n)));
    PDROPS.with(|d| {
        let d = d.borrow();
        for i in 0..n as usize {
            let want = u8::from((lo as usize..hi as usize).contains(&i));
            assert_eq!((d[2 * i], d[2 * i + 1]), (want, want), "element {i}");
        }
    });
    assert_bytes(&st, &m);
    drop(m);
    PDROPS.with(|d| assert!(d.borrow().iter().all(|&c| c == 1), "exactly once"));
    assert_eq!(st.live.get(), 0);
}

fn drain_panic_matrix<C: Counting>() {
    let n = if cfg!(miri) { 40 } else { 300 };
    // (n, lo, hi): small root leaf (lca == 0), middle, tail.
    let shapes = [
        (3u32, 1u32, 3u32),
        (4, 1, 3),
        (n, n / 4, 3 * n / 4),
        (n, n / 3, n),
    ];
    for (n, lo, hi) in shapes {
        for take in [0usize, 1] {
            for key in [false, true] {
                let bomb = (lo + take as u32 + hi) / 2;
                drain_panic_case::<C>(n, lo, hi, take, bomb.max(lo + take as u32), key);
            }
        }
    }
}

#[test]
fn miri_b5r_drain_drop_panic_matrix() {
    drain_panic_matrix::<Plain>();
}

#[test]
fn miri_b5r_drain_drop_panic_matrix_counted() {
    drain_panic_matrix::<Counted>();
}

// ---- D-2: tier growth / shrink fault injection, both counting modes

fn tier_faults<C: Counting>() {
    type K = [u64; 4];
    let t = tiers::<K, u8, C>();
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, u8, _, C>::new_in(a);
    let mut k = 0u64;
    for w in t.windows(2) {
        while m.len() < w[0] {
            m.insert([k; 4], 0).unwrap();
            k += 1;
        }
        assert_eq!(m.node_usage().root_leaf_cap, Some(w[0]));
        let fp = fingerprint(&m);
        st.budget.set(Some(0));
        // insert, VacantEntry::insert, or_insert_with, try_reserve_insert:
        // all refused, the tree unchanged.
        assert!(m.insert([k; 4], 1).is_err());
        match m.entry([k; 4]) {
            Entry::Vacant(v) => assert!(v.insert(1).is_err()),
            Entry::Occupied(_) => unreachable!(),
        }
        assert!(m.entry([k; 4]).or_insert_with(|| 1).is_err());
        assert!(m.try_reserve_insert().is_err());
        assert_eq!(fingerprint(&m), fp, "refused growth changed the tree");
        // try_replace_key on a full tier root never allocates.
        let first = [k - w[0] as u64; 4];
        let to = [k + 1000; 4];
        let r = m.try_replace_key(&first, |s| to.cmp(s), |_, v| (to, v));
        assert_eq!(r, Ok(Some(None)));
        assert_eq!(m.node_usage().root_leaf_cap, Some(w[0]));
        assert_eq!(m.len(), w[0]);
        check(&m);
        let r = m.try_replace_key(&to, |s| first.cmp(s), |_, v| (first, v));
        assert_eq!(r, Ok(Some(None)), "moved back without allocating");
        // One allocation grows it.
        st.budget.set(Some(1));
        m.insert([k; 4], 1).unwrap();
        st.budget.set(None);
        k += 1;
        assert_eq!(m.node_usage().root_leaf_cap, Some(w[1]));
        assert_eq!(st.live.get(), 1);
        assert_bytes(&st, &m);
        check(&m);
    }
    // Shrink with every allocation refused keeps the leaf; then it settles.
    let cap = *t.last().unwrap();
    st.budget.set(Some(0));
    while m.len() * 4 >= cap {
        m.pop_first().unwrap();
    }
    m.pop_first().unwrap();
    assert_eq!(m.node_usage().root_leaf_cap, Some(cap));
    st.budget.set(None);
    let len = m.len() - 1;
    m.pop_first().unwrap();
    let want = Plan::<K, u8, C>::shrink_tier(cap, len);
    assert_eq!(m.node_usage().root_leaf_cap, want.or(Some(cap)));
    assert_bytes(&st, &m);
    check(&m);
    drop(m);
    // try_from_iter_in refused at every allocation of a build that grows
    // through every tier and splits: all-or-nothing.
    let n = if cfg!(miri) {
        3 * cap as u64
    } else {
        40 * cap as u64
    };
    let mut budget = 0;
    loop {
        st.budget.set(Some(budget));
        let r = BTreeMap::<K, u8, _, C>::try_from_iter_in(
            (0..n).map(|i| ([i; 4], 0)),
            TestAlloc(st.clone()),
        );
        st.budget.set(None);
        match r {
            Ok(b) => {
                check(&b);
                assert_eq!(b.len() as u64, n);
                break;
            }
            Err(_) => assert_eq!(st.live.get(), 0, "partial tree freed (budget {budget})"),
        }
        budget += 1;
    }
    assert!(budget >= t.len(), "every tier was a refusal point");
}

#[test]
fn miri_b5r_tier_faults() {
    tier_faults::<Plain>();
}

#[test]
fn miri_b5r_tier_faults_counted() {
    tier_faults::<Counted>();
}

// ---- D-3: removals next to every right-spine node of an append-built tree

fn spine_adjacent_removals<C: Counting>()
where
    BTreeMap<Big, u64, TestAlloc, C>: Stats<Big, u64>,
{
    let min_n = if cfg!(miri) { 40 } else { 400 };
    let (st, a) = test_alloc();
    let mut base = BTreeMap::<Big, u64, _, C>::new_in(a);
    // Stop right after an append split that left at least two non-root
    // spine nodes underfull.
    let mut n = 0;
    let probes = loop {
        base.insert(Big::mk(n), u64::from(n)).unwrap();
        n += 1;
        let (probes, underfull) = spine_probes(&base);
        if n >= min_n && underfull >= 2 {
            break probes;
        }
    };
    check(&base);
    let model0: StdMap<Big, u64> = (0..n).map(|i| (Big::mk(i), u64::from(i))).collect();
    for &p in &probes {
        for d in [0u32, 1, 2] {
            let k = p.saturating_sub(d);
            let mut m = base.try_clone().unwrap();
            let mut model = model0.clone();
            assert_eq!(m.remove(&Big::mk(k)), model.remove(&Big::mk(k)));
            check(&m);
            // Then keep removing on the spine side.
            for j in 1..4 {
                let k2 = Big::mk(k + j);
                assert_eq!(m.remove(&k2), model.remove(&k2));
                check(&m);
            }
            assert_same(&m, &model);
            m.check_stats(&model);
        }
    }
    drop(base);
    assert_eq!(st.live.get(), 0);
}

/// Keys around each right-spine node (its first and last key, and the
/// separator left of it), and the number of underfull non-root spine nodes.
fn spine_probes<C: Counting>(base: &BTreeMap<Big, u64, TestAlloc, C>) -> (Vec<u32>, usize) {
    let mut probes = Vec::new();
    let mut underfull = 0;
    let (root, h) = base.raw_parts();
    let mut node = root.unwrap();
    // SAFETY: test-only walk over a live tree.
    unsafe {
        for level in (0..=h).rev() {
            let len = S::<Big, u64>::len(node);
            let min = if level == 0 {
                Plan::<Big, u64, C>::L_MIN
            } else {
                Plan::<Big, u64, C>::I_MIN
            };
            if len < min && level < h {
                underfull += 1;
            }
            probes.push((*S::<Big, u64>::key(node, 0)).0);
            probes.push((*S::<Big, u64>::key(node, len - 1)).0);
            if let Some(p) = S::<Big, u64>::parent(node) {
                probes.push((*S::<Big, u64>::key(p, S::<Big, u64>::len(p) - 1)).0);
            }
            if level > 0 {
                node = S::<Big, u64>::edge(node, len);
            }
        }
    }
    (probes, underfull)
}

#[test]
fn miri_b5r_spine_adjacent_removals() {
    spine_adjacent_removals::<Plain>();
}

#[test]
fn miri_b5r_spine_adjacent_removals_counted() {
    spine_adjacent_removals::<Counted>();
}

// ---- D-4: the append fast path uses `Ord`, not `PartialOrd`

/// `Ord` only: its `PartialOrd` must never be called by the tree.
#[derive(Debug, PartialEq, Eq)]
struct OrdOnly(u32);

#[allow(clippy::non_canonical_partial_ord_impl)]
impl PartialOrd for OrdOnly {
    fn partial_cmp(&self, _: &Self) -> Option<Ordering> {
        panic!("PartialOrd called");
    }
}
impl Ord for OrdOnly {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.cmp(&o.0)
    }
}

#[test]
fn miri_b5r_from_iter_uses_ord() {
    let n = if cfg!(miri) { 40 } else { 400 };
    let (st, a) = test_alloc();
    let input = (0..n).map(|i| (OrdOnly(i), i)).chain([(OrdOnly(3), 99)]);
    let m = BTreeMap::<OrdOnly, u32, _>::try_from_iter_in(input, a).unwrap();
    assert_eq!(m.len(), n as usize);
    assert_eq!(m.get(&OrdOnly(3)), Some(&99));
    assert!(m.keys().map(|k| k.0).eq(0..n));
    drop(m);
    assert_eq!(st.live.get(), 0);
}

// ---- D-5 / D-6: shrink settles at once, runs after guards, not on no-ops

#[test]
fn miri_b5r_shrink_settles_and_guards() {
    let (st, a) = test_alloc();
    let t = tiers::<u32, (), Plain>();
    let top = t[t.len() - 2];
    let mut m = BTreeMap::<u32, (), _>::new_in(a);
    for i in 0..top as u32 {
        m.insert(i, ()).unwrap();
    }
    assert_eq!(m.node_usage().root_leaf_cap, Some(top));
    // A bulk drain down to one element: one step to the smallest tier.
    let allocs = st.allocs.get();
    m.drain_range(1..);
    assert_eq!(st.allocs.get() - allocs, 1);
    assert_eq!(
        m.node_usage().root_leaf_cap,
        Plan::<u32, (), Plain>::shrink_tier(top, 1)
    );
    assert_eq!(m.node_usage().root_leaf_cap, Some(t[0]));
    assert_bytes(&st, &m);
    check(&m);
    // A tree of height >= 1 collapsed by a drain shrinks its full leaf.
    let big = 3 * Plan::<u32, (), Plain>::L_CAP as u32;
    for i in 1..big {
        m.insert(i, ()).unwrap();
    }
    assert!(m.raw_parts().1 >= 1);
    m.drain_range(3..);
    assert_eq!(m.len(), 3);
    assert_eq!(
        m.node_usage().root_leaf_cap,
        Plan::<u32, (), Plain>::shrink_tier(Plan::<u32, (), Plain>::L_CAP, 3)
    );
    assert_bytes(&st, &m);
    check(&m);
    // Refused shrink, then a guard dropped without inserting: it retries.
    m.clear();
    for i in 0..top as u32 {
        m.insert(i, ()).unwrap();
    }
    st.budget.set(Some(0));
    m.drain_range(2..);
    st.budget.set(None);
    assert_eq!(m.node_usage().root_leaf_cap, Some(top), "refused");
    // D-6: an empty drain removes nothing and attempts no allocation.
    let allocs = st.allocs.get();
    m.drain_range(100..200);
    assert_eq!(st.allocs.get(), allocs, "no-op drain allocated");
    // Dropping a guard (no position held) retries the refused shrink.
    {
        let r = m.try_reserve_insert().unwrap();
        drop(r);
    }
    assert_eq!(
        m.node_usage().root_leaf_cap,
        Plan::<u32, (), Plain>::shrink_tier(top, 2)
    );
    assert_bytes(&st, &m);
    check(&m);
    // Inside a guard nothing shrinks; consuming it with an insert does.
    m.clear();
    for i in 0..top as u32 {
        m.insert(i, ()).unwrap();
    }
    {
        let mut r = m.try_reserve_insert().unwrap();
        for i in 1..top as u32 {
            assert!(r.remove(&i).is_some());
        }
        assert_eq!(r.map().node_usage().root_leaf_cap, Some(top));
        assert_eq!(r.insert(1000, ()), None);
    }
    assert_eq!(m.len(), 2);
    assert_eq!(
        m.node_usage().root_leaf_cap,
        Plan::<u32, (), Plain>::shrink_tier(top, 2)
    );
    assert_bytes(&st, &m);
    check(&m);
    // A drain yielded to the end (tracked removals) shrinks on drop.
    m.clear();
    for i in 0..top as u32 {
        m.insert(i, ()).unwrap();
    }
    assert_eq!(m.drain_range(1..).count(), top - 1);
    assert_eq!(m.node_usage().root_leaf_cap, Some(t[0]));
    for i in 1..top as u32 {
        m.insert(i, ()).unwrap();
    }
    let got: Vec<_> = m.drain_range(1..).collect();
    assert_eq!(got.len(), top - 1);
    assert_eq!(m.node_usage().root_leaf_cap, Some(t[0]));
    assert_bytes(&st, &m);
    drop(m);
    assert_eq!(st.live.get(), 0);
}

#[test]
fn miri_b5r_set_drain_count_is_bulk() {
    let n = if cfg!(miri) { 60 } else { 600 };
    let (st, a) = test_alloc();
    let mut s = BTreeSet::<u32, _>::new_in(a);
    for i in 0..n {
        s.insert(i).unwrap();
    }
    assert_eq!(s.drain_range(n / 4..3 * n / 4).count(), (n / 2) as usize);
    check(s.as_map());
    assert!(s.iter().copied().eq((0..n / 4).chain(3 * n / 4..n)));
    drop(s);
    assert_eq!(st.live.get(), 0);
}

// ---- B-5 re-review (rr): settled shrink, guards with many removals

/// A single root leaf that a best-effort shrink (with a willing allocator)
/// would move is a missed shrink.
fn assert_settled<K, V, A: Allocator, C: Counting>(m: &BTreeMap<K, V, A, C>) {
    let (root, h) = m.raw_parts();
    if let (Some(root), 0) = (root, h) {
        // SAFETY: live root leaf.
        let (len, cap) = unsafe { (S::<K, V>::len(root), S::<K, V>::cap(root)) };
        assert!(
            len >= cap / 4 || Plan::<K, V, C>::shrink_tier(cap, len).is_none(),
            "missed shrink: len {len} cap {cap}"
        );
    }
}

/// Random ops (all paths, plus guards holding several removals and
/// sometimes no insert, and `try_from_iter_in` rebuilds) with exact bytes,
/// validity and the settled-shrink property after each.
fn rr_stress<K: MakeKey, C: Counting>(keys: u32, steps: usize, seed: u64)
where
    BTreeMap<K, u64, TestAlloc, C>: IdxOps<K> + Stats<K, u64>,
{
    let mut x = seed;
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, u64, _, C>::new_in(a.clone());
    let mut model = StdMap::new();
    let mut target = 0usize;
    for step in 0..steps {
        let r = xs(&mut x);
        let k = ((r >> 8) % u64::from(keys)) as u32;
        let k2 = ((r >> 24) % u64::from(keys)) as u32;
        if step % 400 == 0 {
            target = (xs(&mut x) % u64::from(keys + 1)) as usize;
        }
        let grow = model.len() < target || model.len() < 2;
        let sel = if grow && (r >> 33) % 4 != 0 {
            0
        } else {
            r % 20
        };
        match sel {
            0..=5 if grow => apply(&mut m, &mut model, &Op::Insert(k, r)),
            0..=5 => apply(&mut m, &mut model, &Op::Remove(k)),
            6 => apply(&mut m, &mut model, &Op::Rekey(k, k2)),
            7 => apply(&mut m, &mut model, &Op::Move(k, k2)),
            8 => apply(&mut m, &mut model, &Op::PopLast),
            9 => apply(&mut m, &mut model, &Op::EntryRemove(k)),
            10 => apply(
                &mut m,
                &mut model,
                &Op::Drain(
                    Bnd::Inc(k.min(k2)),
                    if r & 1 << 60 != 0 {
                        Bnd::Unb
                    } else {
                        Bnd::Exc(k.max(k2))
                    },
                    (r >> 50) as usize % 4,
                ),
            ),
            11 => {
                let n = model.len() + 1;
                let (i, j) = ((r >> 8) as usize % n, (r >> 30) as usize % n);
                apply(
                    &mut m,
                    &mut model,
                    &Op::DrainIdx(i.min(j), i.max(j), (r >> 50) as usize % 3),
                );
            }
            12 => apply(&mut m, &mut model, &Op::Retain(r)),
            13..=15 => {
                // A guard: several removals (maybe all), maybe one insert.
                let removes = (r >> 44) as usize % 6;
                let all = r & 7 << 58 == 0;
                let mut g = m.try_reserve_insert().unwrap();
                let mut i = 0;
                while (all || i < removes) && !model.is_empty() {
                    let which = (xs(&mut x) >> 7) % 3;
                    match which {
                        0 => assert_eq!(g.pop_first(), model.pop_first()),
                        1 => assert_eq!(g.pop_last(), model.pop_last()),
                        _ => {
                            let kk = K::mk((xs(&mut x) % u64::from(keys)) as u32);
                            assert_eq!(g.remove_entry(&kk), model.remove_entry(&kk));
                        }
                    }
                    i += 1;
                }
                if r & 1 << 62 != 0 {
                    assert_eq!(g.insert(K::mk(k), r), model.insert(K::mk(k), r));
                } else {
                    drop(g);
                }
            }
            16 => {
                // Rebuild: an ascending run with a few out-of-order and
                // duplicate keys mixed in.
                let mut v: Vec<(K, u64)> = model.iter().map(|(k, v)| (k.clone(), *v)).collect();
                if r & 1 != 0 && !v.is_empty() {
                    let d = v[(r >> 9) as usize % v.len()].clone();
                    v.push((d.0.clone(), d.1 ^ 7));
                    model.insert(d.0, d.1 ^ 7);
                    v.insert(0, (K::mk(k), 1));
                    // The model: later pairs win.
                    let mut mm = StdMap::new();
                    for (kk, vv) in &v {
                        mm.insert(kk.clone(), *vv);
                    }
                    model = mm;
                }
                m = BTreeMap::try_from_iter_in(v, a.clone()).unwrap();
            }
            _ => apply(&mut m, &mut model, &Op::Insert(keys + (r % 7) as u32, r)),
        }
        check(&m);
        assert_bytes(&st, &m);
        assert_settled(&m);
        assert_same(&m, &model);
    }
    m.check_stats(&model);
    drop(m);
    assert_eq!(st.live.get(), 0);
    assert_eq!(st.bytes.get(), 0);
}

#[test]
fn miri_rr_stress_settled() {
    let (n, seeds) = if cfg!(miri) { (120, 1) } else { (20_000, 3) };
    for s in 0..seeds {
        let seed = 0x9E37_79B9_7F4A_7C15u64 ^ (s * 0x1234_5678_9ABC);
        rr_stress::<u32, Plain>(60, n, seed);
        rr_stress::<u32, Counted>(60, n, seed);
        rr_stress::<Big, Plain>(200, n, seed);
        rr_stress::<Big, Counted>(200, n, seed);
        if !cfg!(miri) {
            rr_stress::<u32, Plain>(3000, n, seed);
            rr_stress::<u32, Counted>(1500, n, seed);
        }
    }
}

/// Hysteresis, amortized: from any shrink, getting back to the next shrink
/// (inserts until the root grows, then removals until it would shrink again)
/// takes at least half the landing tier's capacity in operations, so the
/// copies of a grow/shrink pair cost O(1) per operation. A tier gap of 4x
/// or more would allow a 4-operation cycle around a fallback shrink.
#[test]
fn rr_grow_shrink_cycle_is_amortized() {
    fn rows<K, V>() {
        type P<K, V> = Plan<K, V, Plain>;
        let shrinks =
            |cap: usize, len: usize| len < cap / 4 && P::<K, V>::shrink_tier(cap, len).is_some();
        for &cap in &tiers::<K, V, Plain>() {
            for len in 1..cap.div_ceil(4) {
                let Some(s) = P::<K, V>::shrink_tier(cap, len) else {
                    continue;
                };
                let n = P::<K, V>::next_tier(s);
                let ins = s - len + 1;
                let mut l = s + 1;
                while l > 1 && !shrinks(n, l) {
                    l -= 1;
                }
                if !shrinks(n, l) {
                    continue;
                }
                let cycle = ins + (s + 1 - l);
                assert!(
                    2 * cycle >= s,
                    "cap {cap} len {len} -> tier {s}: cycle of {cycle} ops"
                );
            }
        }
    }
    macro_rules! all { ($($k:ty, $v:ty);*) => {{ $( rows::<$k, $v>(); )* }} }
    all!(u8, (); u8, u8; u16, u8; [u8; 3], (); u32, (); [u8; 5], (); [u8; 6], (); [u8; 7], ();
         u64, (); u32, u16; [u8; 9], (); [u8; 10], (); [u8; 11], (); [u8; 12], (); [u8; 13], ();
         [u8; 14], (); [u8; 15], (); u128, (); [u8; 17], (); [u8; 20], (); [u8; 24], ();
         [u8; 28], (); [u8; 32], (); [u8; 40], (); [u8; 48], (); [u8; 64], (); [u8; 100], ();
         [u8; 250], (); (u64, u64), u64; [u64; 3], u64; [u64; 5], u8; Big, u64);
}

// ------------------------------------------------------------ B-6 review

/// Walk every internal node of `m`: the fixed-offset accessors used by
/// descent and `add_path` (`edge_ic` / `count_ptr_ic` at `I_CAP`) must
/// address exactly what the header-driven ones do, inside the internal
/// layout; and `node_usage().height` is the tree's height. Returns the
/// number of internal nodes seen.
fn check_ic_offsets<K, V, A: Allocator, C: Counting>(m: &BTreeMap<K, V, A, C>) -> usize {
    let (root, height) = m.raw_parts();
    assert_eq!(m.node_usage().height, height, "NodeUsage::height");
    let Some(root) = root else { return 0 };
    let i_cap = Plan::<K, V, C>::I_CAP;
    let size = Plan::<K, V, C>::INTERNAL_LAYOUT.size().get();
    let mut internals = 0;
    let mut stack = vec![(root, height)];
    while let Some((n, h)) = stack.pop() {
        if h == 0 {
            continue;
        }
        internals += 1;
        // SAFETY: test-only walk over the live internal nodes of a live tree;
        // every index is `<= len` (I4).
        unsafe {
            assert_eq!(S::<K, V>::cap(n), i_cap, "internal node cap");
            let base = n.as_ptr() as usize;
            for i in 0..=S::<K, V>::len(n) {
                let e = S::<K, V>::edge(n, i);
                assert_eq!(S::<K, V>::edge_ic(n, i, i_cap), e, "edge {i}");
                if C::COUNTED {
                    let p = S::<K, V>::count_ptr_ic(n, i, i_cap);
                    assert_eq!(p, S::<K, V>::count_ptr(n, i), "count {i}");
                    assert_eq!(p as usize % core::mem::align_of::<usize>(), 0);
                }
                stack.push((e, h - 1));
            }
            // The last slot of the fixed-offset arrays ends inside the block.
            let end = if C::COUNTED {
                S::<K, V>::count_ptr_ic(n, i_cap, i_cap) as usize + core::mem::size_of::<usize>()
            } else {
                S::<K, V>::edge_ptr(n, i_cap) as usize + core::mem::size_of::<NodePtr>()
            };
            assert!(end - base <= size, "fixed offsets overrun the node");
        }
    }
    internals
}

/// A 3-byte, align-1 key (big-endian, so byte order is numeric order).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Odd3([u8; 3]);
impl MakeKey for Odd3 {
    fn mk(k: u32) -> Self {
        let b = k.to_be_bytes();
        Odd3([b[1], b[2], b[3]])
    }
}

#[repr(align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct A16(u32);
impl MakeKey for A16 {
    fn mk(k: u32) -> Self {
        A16(k)
    }
}
impl MakeKey for u128 {
    fn mk(k: u32) -> Self {
        u128::from(k) << 64 | u128::from(k)
    }
}

/// Grow a tree of `K -> V` from a small-tier root leaf to height >= 1 in a
/// scrambled order, then shrink it back to one leaf, checking the fixed
/// offsets, every lookup and the invariants along the way.
fn ic_layout<K: MakeKey, V: PartialEq + Debug, C: Counting>(mkv: impl Fn(u32) -> V, n: u32) {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, V, _, C>::new_in(a);
    let order = |i: u32| (i * 7919 + 13) % n;
    assert_ne!(n % 7919, 0);
    let mut saw_small_root = false;
    for i in 0..n {
        let k = order(i);
        assert_eq!(m.insert(K::mk(k), mkv(k)).ok(), Some(None));
        // SAFETY: test-only header read of the live root.
        if m.raw_parts().1 == 0
            && unsafe { S::<K, V>::cap(m.raw_parts().0.unwrap()) } < Plan::<K, V, C>::L_CAP
        {
            saw_small_root = true;
            // A small-tier root leaf: lookups never take the internal path.
            assert_eq!(check_ic_offsets(&m), 0);
            assert_eq!(m.get(&K::mk(k)), Some(&mkv(k)));
        }
    }
    assert!(saw_small_root || Plan::<K, V, C>::TIERS.1 == 1);
    assert!(m.raw_parts().1 >= 1, "tree did not get internal nodes");
    assert!(check_ic_offsets(&m) > 0);
    check(&m);
    for k in 0..n {
        assert_eq!(m.get(&K::mk(k)), Some(&mkv(k)));
    }
    for i in 0..n {
        let k = order(i);
        assert_eq!(m.remove(&K::mk(k)), Some(mkv(k)));
        assert_eq!(m.get(&K::mk(k)), None);
        if i % 16 == 0 {
            check_ic_offsets(&m);
        }
    }
    assert!(m.is_empty());
    assert_eq!(check_ic_offsets(&m), 0);
    drop(m);
    assert_eq!(st.live.get(), 0);
}

fn ic_layouts<C: Counting>() {
    let s = |native: u32, miri: u32| if cfg!(miri) { miri } else { native };
    ic_layout::<u32, (), C>(|_| (), s(3000, 300));
    ic_layout::<u8, u8, C>(|k| k as u8, 256);
    ic_layout::<Odd3, [u8; 5], C>(|k| [k as u8; 5], s(3000, 200));
    ic_layout::<u32, [u8; 33], C>(|k| [k as u8; 33], s(2000, 60));
    ic_layout::<A16, u8, C>(|k| k as u8, s(2000, 150));
    ic_layout::<u128, [u8; 3], C>(|k| [k as u8; 3], s(2000, 150));
    ic_layout::<u8, A64, C>(A64, 256);
    ic_layout::<A64, u16, C>(|k| k as u16, s(2000, 60));
    ic_layout::<Big, [u8; 7], C>(|k| [k as u8; 7], s(600, 40));
}

#[test]
fn miri_fixed_offsets_match_runtime_layout() {
    ic_layouts::<Plain>();
}

#[test]
fn miri_counted_fixed_offsets_match_runtime_layout() {
    ic_layouts::<Counted>();
}

#[test]
fn miri_search_node_in_bounds_for_any_comparator() {
    // Nodes above `LINEAR_SEARCH_MAX` keys take the binary path, whose
    // result std leaves unspecified for an inconsistent comparator: every
    // index must still address an initialized key (`Found`) or an edge.
    use super::map::Search;
    let n = if cfg!(miri) { 300 } else { 5000 };
    let mut m = BTreeMap::<u32, u32>::default();
    for i in 0..n {
        m.insert(i, i).unwrap();
    }
    let (root, h) = m.raw_parts();
    assert!(h >= 1);
    // SAFETY: test-only header read of the live root.
    assert!(unsafe { S::<u32, u32>::len(root.unwrap()) } >= 1);
    let mut rng = adv_rng(0x5eed);
    let rounds = if cfg!(miri) { 60 } else { 20_000 };
    for r in 0..rounds {
        let bias = r % 4;
        let res = m.search_by(|_| match (rng() % 4, bias) {
            (0, _) | (_, 1) => Ordering::Less,
            (1, 2) => Ordering::Equal,
            (_, 3) => Ordering::Greater,
            _ => Ordering::Greater,
        });
        // SAFETY: test-only header reads of live nodes.
        unsafe {
            match res.unwrap() {
                Search::Found(nd, _, i) => assert!(i < S::<u32, u32>::len(nd)),
                Search::GoDown(nd, i) => {
                    assert!(i <= S::<u32, u32>::len(nd));
                    assert_eq!(S::<u32, u32>::cap(nd), Plan::<u32, u32, Plain>::L_CAP);
                }
            }
        }
    }
    // Leaves of `u32 -> u32` hold far more than the linear-scan limit.
    const { assert!(Plan::<u32, u32, Plain>::L_CAP > 16) };
}

#[test]
fn miri_insert_into_leaf_with_room_never_allocates() {
    // The insert fast path skips `reserve_for`: with the allocator refusing
    // everything, an insert into a leaf with room (small-tier root, full-size
    // root, or a leaf under internal nodes, counted or not) still succeeds,
    // and an insert into a full leaf is refused with the map unchanged.
    fn run<C: Counting>()
    where
        DMap<C>: Stats<DKey, DVal>,
    {
        let n = if cfg!(miri) { 12 } else { 120 };
        let (st, mut m, mut model) = spaced_map_in::<C>(n, 2, 3);
        let mut fit = 0;
        let mut refused = 0;
        for i in 0..n {
            let k = 100 + 8 * i + 1;
            let leaf = target_leaf(&m, k).unwrap();
            let room = !full(leaf);
            let allocs = st.allocs.get();
            // `allocs` counts granted blocks only, so a refusing budget would
            // make an "allocated nothing" check vacuous. With room the
            // allocator grants everything and must see no request at all;
            // a full leaf gets a zero budget and must be refused.
            st.budget.set(if room { None } else { Some(0) });
            let r = m.insert(DKey::mk(k), DVal::of(u64::from(k)));
            st.budget.set(None);
            assert_eq!(st.allocs.get(), allocs, "{k}: insert allocated");
            match r {
                Ok(None) => {
                    assert!(room, "{k}: a full leaf took an insert without a node");
                    model.insert(DKey::mk(k), DVal::of(u64::from(k)));
                    fit += 1;
                }
                Ok(Some(_)) => unreachable!(),
                Err(e) => {
                    assert!(!room, "{k}: a leaf with room was refused");
                    drop(e);
                    refused += 1;
                }
            }
            assert_clean(&st, &m, &model);
        }
        assert!(fit > 0 && refused > 0);
        // A fresh tree: every root-leaf tier takes inserts at budget 0 until
        // full; then the next insert needs a node (the next tier, finally a
        // split). After the split, appends into the right leaf fit again and
        // update the counts on the path.
        let (st2, a) = test_alloc();
        let mut t = BTreeMap::<u32, u32, _, C>::new_in(a);
        t.insert(0, 0).unwrap();
        let mut next = 1u32;
        let mut tiers_seen = 0;
        while t.raw_parts().1 == 0 {
            let root = t.raw_parts().0.unwrap();
            // SAFETY: test-only header reads of the live root.
            let (len, cap) = unsafe { (S::<u32, u32>::len(root), S::<u32, u32>::cap(root)) };
            tiers_seen += 1;
            for _ in len..cap {
                st2.budget.set(Some(0));
                assert_eq!(t.insert(next, next), Ok(None), "room, yet refused");
                st2.budget.set(None);
                next += 1;
            }
            st2.budget.set(Some(0));
            let r = t.insert(next, next);
            st2.budget.set(None);
            assert!(r.is_err(), "a full root leaf took an insert without a node");
            t.insert(next, next).unwrap();
            next += 1;
            check(&t);
        }
        assert!(tiers_seen >= 2, "no small tier");
        for _ in 0..4 {
            st2.budget.set(Some(0));
            assert_eq!(t.insert(next, next), Ok(None));
            st2.budget.set(None);
            next += 1;
            check(&t);
        }
        assert_eq!(t.len(), next as usize);
        drop(t);
        assert_eq!(st2.live.get(), 0);
    }
    run::<Plain>();
    run::<Counted>();
}

#[test]
fn miri_try_replace_key_lying_comparator_research_panics() {
    rekey_research_panics::<Plain>();
}

#[test]
fn miri_counted_try_replace_key_lying_comparator_research_panics() {
    rekey_research_panics::<Counted>();
}

/// `new_cmp` points at the old key's own position, `f` returns a key far
/// away: the neighbour check disagrees and `Ord` searches again. A panic at
/// every comparison after `f` (the neighbour check first, then the second
/// descent) leaves the map valid with the old entry gone, nothing leaked or
/// dropped twice; past the last comparison the move goes through.
#[allow(clippy::result_large_err)] // `DKey` is 128 B on purpose
fn rekey_research_panics<C: Counting>()
where
    DMap<C>: Stats<DKey, DVal>,
{
    let n: u32 = if cfg!(miri) { 16 } else { 120 };
    let picks: Vec<u32> = if cfg!(miri) {
        // One leaf key and one internal key.
        let (_, m, _) = spaced_map_in::<C>(n, 2, 5);
        let is_internal = |i: u32| hole_leaf(&m, 100 + 8 * i).1 > 0;
        let leaf = (0..n).find(|&i| !is_internal(i)).unwrap();
        let int = (0..n).find(|&i| is_internal(i)).unwrap();
        vec![leaf, int]
    } else {
        (0..n).collect()
    };
    let (mut in_research, mut internal) = (0, 0);
    for i in picks {
        let from = 100 + 8 * i;
        let to = 100 + 8 * ((i + n / 2) % n) + 3;
        for fuse in 0.. {
            let (st, mut m, mut model) = spaced_map_in::<C>(n, 2, 5);
            if hole_leaf(&m, from).1 > 0 {
                internal += 1;
            }
            let r = catch_unwind(AssertUnwindSafe(|| {
                m.replace_key_impl(
                    &DKey::mk(from),
                    |k| from.cmp(&k.k),
                    |_, v| {
                        CMP_FUSE.with(|f| f.set(Some(fuse)));
                        (DKey::mk(to), v)
                    },
                    false,
                )
            }));
            let fired = CMP_FUSE.with(|f| f.replace(None)).is_none();
            let v = model.remove(&DKey::mk(from)).unwrap();
            if fired {
                assert!(r.is_err());
                // Two comparisons at most in the neighbour check.
                if fuse >= 2 {
                    in_research += 1;
                }
                drop(v);
                assert!(m.get(&DKey::mk(to)).is_none());
                assert_clean(&st, &m, &model);
                continue;
            }
            let r = r.unwrap();
            assert_eq!(r, Ok(Some(None)));
            model.insert(DKey::mk(to), v);
            assert_clean(&st, &m, &model);
            assert!(fuse >= 3, "the re-search ran no comparison");
            break;
        }
    }
    assert!(in_research > 0 && internal > 0);
}

// ------------------------------------------------------------ bulk reservation (B-7)

/// `(spare leaves, spare internals, spare root blocks)`.
fn spares_of<K, V, A: Allocator, C: Counting>(m: &BTreeMap<K, V, A, C>) -> (usize, usize, usize) {
    let u = m.node_usage();
    (u.spare_leaves, u.spare_internals, u.spare_root_blocks)
}

/// Live blocks are exactly the tree's nodes, its spares and the pool block;
/// `heap_bytes` under identity classes is exactly the live bytes.
fn assert_exact<K, V, C: Counting>(st: &State, m: &BTreeMap<K, V, TestAlloc, C>) {
    let u = m.node_usage();
    let spares = u.spare_leaves + u.spare_internals + u.spare_root_blocks;
    let pool = usize::from(m.reserve_armed());
    assert_eq!(
        st.live.get(),
        u.leaves + u.internals + spares + pool,
        "live blocks"
    );
    assert_eq!(
        m.heap_bytes(|l| l.size().get()),
        st.bytes.get(),
        "heap_bytes"
    );
}

/// Run `f` with the Miri sizes always, and with the full sizes natively.
fn sized(miri: &[u32], full: &[u32], f: impl Fn(&[u32])) {
    f(miri);
    if !cfg!(miri) {
        f(full);
    }
}

/// Random tree of `size` keys from `0..space`, random `n`, `try_reserve(n)`,
/// then `n` random insertions (insert, entry insert, re-key; duplicates
/// included) mixed with removals and range drains, under a zero budget.
fn reserve_covers<K: MakeKey, C: Counting>(sizes: &[u32], rounds: u64, max_n: u64) {
    for &size in sizes {
        for seed in 0..rounds {
            let mut rng = adv_rng(seed.wrapping_mul(0x9e37_79b9) ^ u64::from(size));
            let space = 4 * size + 64;
            let (st, a) = test_alloc();
            let mut m = BTreeMap::<K, u64, _, C>::new_in(a);
            let mut model = StdMap::<u32, u64>::new();
            while (m.len() as u32) < size {
                let k = (rng() % u64::from(space)) as u32;
                m.insert(K::mk(k), 0).unwrap();
                model.insert(k, 0);
            }
            // Thin it sometimes, so fills vary between minimal and full.
            if rng() % 2 == 0 {
                let keep = rng() % 4 + 1;
                m.retain(|_, _| rng() % 5 < keep);
                let kept: StdMap<u32, u64> = model
                    .keys()
                    .filter(|&&k| m.get(&K::mk(k)).is_some())
                    .map(|&k| (k, 0))
                    .collect();
                model = kept;
            }
            let n = (rng() % (max_n + 1)) as usize;
            m.try_reserve(n).unwrap();
            assert_exact(&st, &m);
            let allocs = st.allocs.get();
            st.budget.set(Some(0));
            let mut done = 0;
            let mut tick = 0u64;
            while done < n {
                tick += 1;
                let k = (rng() % u64::from(space + 2 * n as u32)) as u32;
                match rng() % 10 {
                    0 => {
                        m.remove(&K::mk(k));
                        model.remove(&k);
                    }
                    1 if tick % 5 == 0 => {
                        let hi = k + (rng() % 24) as u32;
                        drop(m.drain_range(K::mk(k)..K::mk(hi)));
                        model.retain(|&x, _| !(k..hi).contains(&x));
                    }
                    2 | 3 => {
                        // Re-key an existing member to a fresh key.
                        done += 1;
                        let Some(&from) = model
                            .range(k..)
                            .next()
                            .or(model.iter().next())
                            .map(|(f, _)| f)
                        else {
                            assert!(m.insert(K::mk(k), tick).unwrap().is_none());
                            model.insert(k, tick);
                            continue;
                        };
                        let mut to = k;
                        while model.contains_key(&to) {
                            to += 1;
                        }
                        let probe = K::mk(to);
                        let r = m.try_replace_key(
                            &K::mk(from),
                            |x| probe.cmp(x),
                            |_, v| (K::mk(to), v),
                        );
                        assert!(matches!(r, Ok(Some(None))), "re-key refused");
                        let v = model.remove(&from).unwrap();
                        model.insert(to, v);
                    }
                    4 => {
                        done += 1;
                        match m.entry(K::mk(k)) {
                            Entry::Vacant(e) => {
                                e.insert(tick).expect("reserved");
                            }
                            Entry::Occupied(mut e) => {
                                e.insert(tick);
                            }
                        }
                        model.insert(k, tick);
                    }
                    _ => {
                        done += 1;
                        m.insert(K::mk(k), tick).expect("reserved");
                        model.insert(k, tick);
                    }
                }
            }
            st.budget.set(None);
            assert_eq!(st.allocs.get(), allocs, "covered calls allocated");
            check(&m);
            assert_eq!(m.len(), model.len());
            assert!(m
                .iter()
                .map(|(k, v)| (k.clone(), *v))
                .eq(model.iter().map(|(&k, &v)| (K::mk(k), v))));
            assert_exact(&st, &m);
            m.release_reserve();
            assert_eq!(spares_of(&m), (0, 0, 0));
            assert!(!m.reserve_armed());
            assert_exact(&st, &m);
            drop(m);
            assert_eq!(st.live.get(), 0);
        }
    }
}

#[test]
fn miri_try_reserve_covers_inserts() {
    sized(&[0, 1, 3, 9, 40], &[0, 2, 5, 16, 60, 300, 2000], |s| {
        let rounds = if cfg!(miri) { 2 } else { 12 };
        reserve_covers::<Big, Plain>(s, rounds, 30);
        reserve_covers::<u32, Plain>(s, rounds, 70);
    });
}

#[test]
fn miri_counted_try_reserve_covers_inserts() {
    sized(&[0, 1, 3, 9, 40], &[0, 2, 5, 16, 60, 300, 2000], |s| {
        let rounds = if cfg!(miri) { 2 } else { 12 };
        reserve_covers::<Big, Counted>(s, rounds, 30);
        reserve_covers::<u32, Counted>(s, rounds, 70);
    });
}

/// Pure insertions (the ZADD shape): the worst case for splits.
#[test]
#[cfg_attr(miri, ignore)]
fn try_reserve_covers_ascending_and_descending_runs() {
    for size in [0u32, 1, 7, 100, 1000, 5000] {
        for n in [1usize, 2, 10, 100, 500] {
            for dir in 0..3 {
                let (st, a) = test_alloc();
                let mut m = BTreeMap::<Big, u32, _, Counted>::new_in(a);
                for i in 0..size {
                    m.insert(Big::mk(i * 2 + 1_000_000), i).unwrap();
                }
                m.try_reserve(n).unwrap();
                st.budget.set(Some(0));
                for i in 0..n as u32 {
                    let k = match dir {
                        0 => 3_000_000 + i,
                        1 => 999_999 - i,
                        _ => 1_000_000 + 2 * (i % size.max(1)) + 1 + 2 * size * (i / size.max(1)),
                    };
                    m.insert(Big::mk(k), i).expect("reserved");
                }
                st.budget.set(None);
                check(&m);
                assert_exact(&st, &m);
            }
        }
    }
}

/// `try_reserve` under every allocation budget: each refusal keeps the tree
/// and the spares exactly as they were (counts, bytes, no leak); the
/// existing reservation still holds.
fn reserve_faults<C: Counting>(sizes: &[u32]) {
    for &size in sizes {
        for pre in [0usize, 3] {
            let (st, mut m, _) = even_map_in::<C>(size);
            m.try_reserve(pre).unwrap();
            let before = fingerprint(&m);
            let spares = spares_of(&m);
            let (live, bytes) = (st.live.get(), st.bytes.get());
            let n = 25;
            let mut budget = 0;
            loop {
                st.budget.set(Some(budget));
                let r = m.try_reserve(n);
                st.budget.set(None);
                if r.is_ok() {
                    break;
                }
                assert!(fingerprint(&m) == before, "tree changed");
                assert_eq!(spares_of(&m), spares, "spares changed");
                assert_eq!((st.live.get(), st.bytes.get()), (live, bytes), "leak");
                assert_exact(&st, &m);
                budget += 1;
            }
            assert!(budget > 0);
            assert_exact(&st, &m);
            // After a refusal the earlier reservation is intact: `pre`
            // inserts still cannot fail (checked on a failed top-up).
            let (st2, mut m2, _) = even_map_in::<C>(size);
            m2.try_reserve(pre).unwrap();
            st2.budget.set(Some(0));
            assert!(m2.try_reserve(n.max(pre + 20)).is_err() || pre == 0 && size == 0);
            for i in 0..pre as u32 {
                m2.insert(Big::mk(2 * i + 1), 0).expect("reserved");
            }
            st2.budget.set(None);
            check(&m2);
            m2.release_reserve();
            assert_exact(&st2, &m2);
            assert_eq!(
                st2.live.get(),
                m2.node_usage().leaves + m2.node_usage().internals
            );
            // Determ's error path: release after a refused top-up.
            m.release_reserve();
            assert_eq!(
                st.live.get(),
                m.node_usage().leaves + m.node_usage().internals
            );
            drop(m);
            assert_eq!(st.live.get(), 0);
        }
    }
}

#[test]
fn miri_try_reserve_fault_injection() {
    sized(&[0, 4, 30], &[1, 100, 700], reserve_faults::<Plain>);
}

#[test]
fn miri_counted_try_reserve_fault_injection() {
    sized(&[0, 4, 30], &[1, 100, 700], reserve_faults::<Counted>);
}

#[test]
fn try_reserve_overflow_fails_without_allocating() {
    let (st, mut m, _) = even_map(50);
    m.try_reserve(5).unwrap();
    let (allocs, spares) = (st.allocs.get(), spares_of(&m));
    assert!(m.try_reserve(usize::MAX).is_err());
    assert!(m.try_reserve(usize::MAX / 2).is_err());
    assert_eq!((st.allocs.get(), spares_of(&m)), (allocs, spares));
    assert_exact(&st, &m);
}

/// "Ensure at least": a repeat allocates nothing; a smaller request
/// nothing; a larger one only the difference, landing on the same pool as
/// a fresh reservation of the larger count.
#[test]
fn miri_try_reserve_is_idempotent() {
    sized(&[0, 3, 40], &[1000], |sizes| {
        for &size in sizes {
            let (st, mut m, _) = even_map(size);
            assert!(m.try_reserve(0).is_ok());
            assert_eq!(spares_of(&m), (0, 0, 0));
            assert!(!m.reserve_armed());
            m.try_reserve(10).unwrap();
            let (allocs, s10) = (st.allocs.get(), spares_of(&m));
            m.try_reserve(10).unwrap();
            m.try_reserve(4).unwrap();
            m.try_reserve(0).unwrap();
            assert_eq!((st.allocs.get(), spares_of(&m)), (allocs, s10));
            m.try_reserve(30).unwrap();
            let s30 = spares_of(&m);
            let (st2, mut fresh, _) = even_map(size);
            fresh.try_reserve(30).unwrap();
            assert_eq!(s30, spares_of(&fresh));
            assert_eq!(
                st.allocs.get() - allocs,
                s30.0 + s30.1 + s30.2 - s10.0 - s10.1 - s10.2
            );
            assert_exact(&st, &m);
            assert_exact(&st2, &fresh);
        }
    });
}

/// A value replace (duplicate key, map or set) and a re-key with room take
/// no spare.
#[test]
fn miri_try_reserve_duplicate_takes_no_spare() {
    let (st, mut m, _) = even_map(40);
    m.try_reserve(5).unwrap();
    let spares = spares_of(&m);
    let allocs = st.allocs.get();
    st.budget.set(Some(0));
    for i in 0..40 {
        assert_eq!(m.insert(Big::mk(2 * i), 7).unwrap(), Some(u64::from(i)));
    }
    st.budget.set(None);
    assert_eq!((spares_of(&m), st.allocs.get()), (spares, allocs));
    let (st, a) = test_alloc();
    let mut s = BTreeSet::<u32, _, Counted>::new_in(a);
    for i in 0..100 {
        s.insert(i).unwrap();
    }
    s.try_reserve(3).unwrap();
    let spares = s.node_usage();
    st.budget.set(Some(0));
    for i in 0..100 {
        assert!(!s.insert(i).unwrap());
        assert_eq!(s.replace(i).unwrap(), Some(i));
    }
    st.budget.set(None);
    let after = s.node_usage();
    assert_eq!(
        (
            after.spare_leaves,
            after.spare_internals,
            after.spare_root_blocks
        ),
        (
            spares.spare_leaves,
            spares.spare_internals,
            spares.spare_root_blocks
        )
    );
}

/// `release_reserve`, `clear`, `Drop` and `into_iter` return every spare.
#[test]
fn miri_try_reserve_release_clear_drop() {
    sized(&[0, 2, 50], &[900], |sizes| {
        for &size in sizes {
            for end in 0..4 {
                let (st, mut m, _) = even_map_in::<Counted>(size);
                let nodes = st.live.get();
                m.try_reserve(20).unwrap();
                assert!(st.live.get() > nodes);
                assert_exact(&st, &m);
                match end {
                    0 => {
                        m.release_reserve();
                        assert_eq!(st.live.get(), nodes);
                        m.release_reserve();
                        assert_eq!(st.live.get(), nodes);
                    }
                    1 => {
                        m.clear();
                        assert_eq!(st.live.get(), 0);
                        assert_eq!(spares_of(&m), (0, 0, 0));
                    }
                    2 => {
                        drop(m);
                        assert_eq!(st.live.get(), 0);
                        continue;
                    }
                    _ => {
                        assert_eq!(m.into_iter().count(), size as usize);
                        assert_eq!(st.live.get(), 0);
                        continue;
                    }
                }
                assert_exact(&st, &m);
                drop(m);
                assert_eq!(st.live.get(), 0);
            }
        }
    });
}

/// Removals while armed keep freed nodes (up to the reservation) and never
/// shrink the root leaf; `release_reserve` frees them and shrinks. Guards
/// and re-keys draw from the spares and give unused nodes back.
#[test]
fn miri_try_reserve_shrink_and_guards() {
    // Small root leaf: growth uses the tier spares; removals do not shrink.
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<u32, u32, _>::new_in(a);
    m.try_reserve(Plan::<u32, u32, Plain>::L_CAP + 3).unwrap();
    assert!(spares_of(&m).2 > 0, "tier spares for an empty tree");
    assert_exact(&st, &m);
    let allocs = st.allocs.get();
    st.budget.set(Some(0));
    for i in 0..Plan::<u32, u32, Plain>::L_CAP as u32 + 3 {
        m.insert(i, i).expect("reserved");
    }
    st.budget.set(None);
    assert_eq!(st.allocs.get(), allocs);
    check(&m);
    assert_exact(&st, &m);
    let live = st.live.get();
    for i in 3..Plan::<u32, u32, Plain>::L_CAP as u32 + 3 {
        m.remove(&i);
    }
    check(&m);
    // Nodes freed by the collapse are kept, not returned.
    assert_eq!(st.live.get(), live);
    let cap = m.node_usage().root_leaf_cap;
    assert_eq!(
        cap,
        Some(Plan::<u32, u32, Plain>::L_CAP),
        "no shrink while armed"
    );
    assert_exact(&st, &m);
    m.release_reserve();
    let u = m.node_usage();
    assert!(
        u.root_leaf_cap < Some(Plan::<u32, u32, Plain>::L_CAP),
        "release shrinks"
    );
    assert_eq!(st.live.get(), u.leaves + u.internals);
    assert_exact(&st, &m);

    // Guards draw from the spares and give unused nodes back (10 guard
    // insertions + 20 re-keys: 30 of the 40 reserved calls). The Miri size
    // also runs natively.
    sized(&[60], &[800], |s| {
        s.iter().for_each(|&size| guards_within(size))
    });
}

fn guards_within(size: u32) {
    let (st, mut m, _) = even_map_in::<Counted>(size);
    m.try_reserve(40).unwrap();
    let spares = spares_of(&m);
    let u0 = m.node_usage();
    let (live, allocs) = (st.live.get(), st.allocs.get());
    st.budget.set(Some(0));
    for i in 0..10 {
        let before = spares_of(&m);
        let u = m.node_usage();
        let g = m.try_reserve_insert().expect("from spares");
        assert_eq!(g.insert(Big::mk(4 * i + 1), 0), None);
        // The guard's unused nodes all went back: the pool lost exactly
        // what the tree gained, per kind.
        let after = spares_of(&m);
        let v = m.node_usage();
        assert_eq!(before.0 - after.0, v.leaves - u.leaves, "leaves");
        assert_eq!(before.1 - after.1, v.internals - u.internals, "internals");
    }
    // A guard dropped unused returns everything it took.
    let before = spares_of(&m);
    let g = m.try_reserve_insert().expect("from spares");
    drop(g);
    assert_eq!(spares_of(&m), before, "an unused guard returns every node");
    st.budget.set(None);
    assert_eq!(st.allocs.get(), allocs);
    // B-7 third review: exact conservation, not just `now <= spares`.
    // Nothing was allocated or freed; every node the tree gained came out
    // of the pool (per kind; no root tier block is involved).
    assert_eq!(st.live.get(), live, "no block freed");
    let now = spares_of(&m);
    let u1 = m.node_usage();
    assert_eq!(spares.2, 0);
    assert_eq!(now.2, 0);
    assert_eq!(now.0 + u1.leaves, spares.0 + u0.leaves, "leaves conserved");
    assert_eq!(
        now.1 + u1.internals,
        spares.1 + u0.internals,
        "internal nodes conserved"
    );
    assert!(
        u1.leaves > u0.leaves,
        "non-vacuous: the guards split leaves"
    );
    check(&m);
    assert_exact(&st, &m);
    // Re-keys within the reservation: removals inside give nodes back.
    st.budget.set(Some(0));
    let called = Cell::new(false);
    for i in 0..20u32 {
        let r = rescore(&mut m, 2 * i, 100_001 + 2 * i, &called);
        assert!(matches!(r, Ok(Some(None))));
    }
    st.budget.set(None);
    check(&m);
    assert_exact(&st, &m);
    m.release_reserve();
    let u = m.node_usage();
    assert_eq!(st.live.get(), u.leaves + u.internals);
    drop(m);
    assert_eq!(st.live.get(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn try_reserve_heap_bytes_matches_span_heap() {
    use forge_alloc::{HeapPages, SpanHeap};
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);
    let class =
        |l: NonZeroLayout| SpanHeap::<&HeapPages>::class_size(l).expect("node fits a size class");
    for size in [0u32, 5, 60, 3000] {
        let mut s = BTreeSet::<[u64; 4], _, Counted>::new_in(heap.clone());
        for i in 0..u64::from(size) {
            s.insert([i * 7 % 10_007, i, 0, 0]).unwrap();
        }
        for n in [1, 10, 100, 1000] {
            s.try_reserve(n).unwrap();
            assert_eq!(s.heap_bytes(class), heap.stats().in_use);
            for i in 0..n as u64 / 2 {
                s.insert([20_000 + i, i, 0, 0]).unwrap();
            }
            assert_eq!(s.heap_bytes(class), heap.stats().in_use);
        }
        s.release_reserve();
        assert_eq!(s.heap_bytes(class), heap.stats().in_use);
        drop(s);
        assert_eq!(heap.stats().in_use, 0);
    }
}

/// Memory cost of a reservation on the ZKey (32 B) Counted set, against the
/// naive `n * (height + 2)`. Printed with `--nocapture`; the design note
/// (§14.6) quotes this table.
#[test]
#[cfg_attr(miri, ignore)]
fn try_reserve_cost_table() {
    type Z = BTreeSet<[u64; 4], Global, Counted>;
    let leaf = Plan::<[u64; 4], (), Counted>::LEAF_LAYOUT.size().get();
    let int = Plan::<[u64; 4], (), Counted>::INTERNAL_LAYOUT.size().get();
    std::println!(
        "L_CAP {}, I_CAP {}, leaf {leaf} B, internal {int} B",
        Plan::<[u64; 4], (), Counted>::L_CAP,
        Plan::<[u64; 4], (), Counted>::I_CAP
    );
    std::println!(
        "| members | height | n | spare leaves | spare internals | bytes | naive nodes |"
    );
    for size in [1_000u64, 100_000] {
        let mut s = Z::default();
        let mut x = 0x2545_f491_4f6c_dd1du64;
        while s.len() < size as usize {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.insert([x % (size * 10), x, 0, 0]).unwrap();
        }
        let h = s.node_usage().height;
        for n in [1usize, 10, 100] {
            s.try_reserve(n).unwrap();
            let u = s.node_usage();
            let bytes = s.heap_bytes(|l| l.size().get()) - u.leaves * leaf - u.internals * int;
            std::println!(
                "| {size} | {h} | {n} | {} | {} | {bytes} | {} |",
                u.spare_leaves,
                u.spare_internals,
                n * (h + 2)
            );
            assert!(u.spare_leaves + u.spare_internals <= n * (h + 2) + 1);
            s.release_reserve();
        }
    }
}

/// `(first key, len, cap)` of every leaf, in key order.
fn leaves_of<K: Clone, V, A: Allocator, C: Counting>(
    m: &BTreeMap<K, V, A, C>,
) -> Vec<(K, usize, usize)> {
    unsafe fn walk<K: Clone, V>(n: NodePtr, h: usize, out: &mut Vec<(K, usize, usize)>) {
        // SAFETY: caller: a live node of a live tree.
        unsafe {
            if h == 0 {
                out.push((
                    (*S::<K, V>::key(n, 0)).clone(),
                    S::<K, V>::len(n),
                    S::<K, V>::cap(n),
                ));
                return;
            }
            for c in 0..=S::<K, V>::len(n) {
                walk::<K, V>(S::<K, V>::edge(n, c), h - 1, out);
            }
        }
    }
    let mut out = Vec::new();
    let (root, h) = m.raw_parts();
    if let Some(r) = root {
        // SAFETY: test-only walk of a live tree.
        unsafe { walk::<K, V>(r, h, &mut out) };
    }
    out
}

/// The worst case the bound is tight for: every leaf full, and each
/// insertion lands in a different full leaf, so each one splits a leaf (and
/// cascades up full ancestors). Keys are `1000 * i`; a leaf is filled with
/// `first + 1, first + 2, ..`, and visit `r` of leaf `l` inserts
/// `first + 500 + r`.
fn reserve_full_tree<C: Counting>(sizes: &[u32], ns: &[u32]) {
    for &size in sizes {
        for &n in ns {
            for order in 0..3u32 {
                let (st, a) = test_alloc();
                let mut m = BTreeMap::<Big, u64, _, C>::new_in(a);
                for i in 0..size {
                    m.insert(Big::mk(1000 * i), 0).unwrap();
                }
                let mut leaves = leaves_of(&m);
                // The last leaf is on the right spine; fill the others.
                leaves.pop();
                for (first, len, cap) in &leaves {
                    for d in 1..=(cap - len) as u32 {
                        m.insert(Big::mk(first.0 + d), 0).unwrap();
                    }
                }
                let firsts: Vec<u32> = leaves.iter().map(|l| l.0 .0).collect();
                assert!(leaves_of(&m)
                    .iter()
                    .rev()
                    .skip(1)
                    .all(|(_, len, cap)| len == cap));
                m.try_reserve(n as usize).unwrap();
                let before = m.node_usage().leaves;
                st.budget.set(Some(0));
                let nl = firsts.len().max(1) as u32;
                for j in 0..n {
                    let pick = match order {
                        0 => j,
                        1 => n - 1 - j,
                        // 7919 is a prime above every `n`: a permutation.
                        _ => j * 7919 % n,
                    };
                    let (l, r) = (pick % nl, pick / nl);
                    let k = firsts
                        .get(l as usize)
                        .map_or(1000 * size + r, |f| f + 500 + r);
                    m.insert(Big::mk(k), 1).expect("reserved");
                }
                st.budget.set(None);
                if n <= firsts.len() as u32 {
                    // Non-vacuous: every insertion split a leaf.
                    assert_eq!(
                        m.node_usage().leaves,
                        before + n as usize,
                        "size {size} n {n} order {order} firsts {firsts:?}"
                    );
                }
                check(&m);
                assert_exact(&st, &m);
            }
        }
    }
}

#[test]
fn miri_try_reserve_full_tree_worst_case() {
    // Miri: every `n` up to the leaf count of the 50-key tree.
    reserve_full_tree::<Plain>(&[0, 1, 7, 50], &[1, 2, 5, 9, 17]);
    reserve_full_tree::<Counted>(&[1, 50], &[1, 3, 9]);
    sized(&[], &[3, 200, 1000, 6000], |s| {
        let ns = [1, 2, 3, 5, 9, 17, 40, 130, 400];
        reserve_full_tree::<Plain>(s, &ns);
        reserve_full_tree::<Counted>(s, &ns);
    });
}

/// A small root that grows, empties and regrows under a reservation keeps
/// using the small tier blocks (recycled into their slots), not full leaves.
#[test]
fn miri_try_reserve_tier_blocks_recycle() {
    type P = Plan<u32, u32, Plain>;
    let (t, nt) = P::TIERS;
    assert!(nt >= 3, "want two small tiers");
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<u32, u32, _>::new_in(a);
    let grow = t[0] as u32 + 1; // into tier 1
    m.try_reserve(3 * grow as usize).unwrap();
    let spares = spares_of(&m);
    assert!(spares.2 >= 2);
    let allocs = st.allocs.get();
    st.budget.set(Some(0));
    for round in 0..3 {
        for i in 0..grow {
            m.insert(i, round).expect("reserved");
        }
        assert_eq!(m.node_usage().root_leaf_cap, Some(t[1]), "round {round}");
        for i in 0..grow {
            m.remove(&i);
        }
        assert!(m.is_empty());
        assert_eq!(spares_of(&m), spares, "blocks back in their slots");
        assert_exact(&st, &m);
    }
    st.budget.set(None);
    assert_eq!(st.allocs.get(), allocs);
    m.release_reserve();
    assert_eq!(st.live.get(), 0);
}

/// Adversarial search for counterexamples to the §14 guarantee: long random
/// histories with several overlapping `try_reserve` calls (each one an
/// obligation of `n` insertion calls), guards, re-keys (collisions
/// included), removals down to empty, range drains, `retain`, and tier
/// growth. While any obligation is open the allocator refuses everything
/// and every insertion call must succeed. `RESERVE_FUZZ_ITERS` scales it.
fn reserve_fuzz<K: MakeKey, C: Counting>(seed: u64, steps: usize, space: u32) -> (usize, usize) {
    // (covered insertion calls, of which drew on the spares)
    let mut stats = (0usize, 0usize);
    let mut rng = adv_rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ 0x5eed);
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, u64, _, C>::new_in(a);
    let mut model = StdMap::<u32, u64>::new();
    // Remaining insertion calls of every open guarantee.
    let mut owed: Vec<usize> = Vec::new();
    let lcap = Plan::<K, u64, C>::L_CAP as u64;
    for step in 0..steps {
        owed.retain(|&r| r > 0);
        let armed = !owed.is_empty();
        st.budget.set(armed.then_some(0));
        let tick = step as u64;
        let pick = rng() % 100;
        let sp0 = spares_of(&m);
        // A key: random, past either end, or right next to a present key
        // (fills one leaf to force splits).
        let key = |rng: &mut dyn FnMut() -> u64, model: &StdMap<u32, u64>| -> u32 {
            let lo = model.keys().next().copied().unwrap_or(space / 2);
            let hi = model.keys().next_back().copied().unwrap_or(space / 2);
            match rng() % 4 {
                0 => (rng() % u64::from(space)) as u32,
                1 => hi.saturating_add(1 + (rng() % 3) as u32),
                2 => lo.saturating_sub(1 + (rng() % 3) as u32),
                _ => {
                    let at = (rng() % u64::from(space)) as u32;
                    model.range(at..).next().map_or(at, |(&k, _)| k) ^ 1
                }
            }
        };
        let mut counted = false;
        match pick {
            0..=7 => {
                // A new guarantee (the allocator may refuse a top-up:
                // then the spares are unchanged).
                st.budget.set(None);
                let n = match rng() % 6 {
                    0 => 0,
                    1 => (rng() % (4 * lcap + 4)) as usize,
                    _ => (rng() % 12) as usize,
                };
                let before = spares_of(&m);
                let fault = rng() % 4 == 0;
                if fault {
                    st.budget.set(Some((rng() % 4) as usize));
                }
                match m.try_reserve(n) {
                    Ok(()) => owed.push(n),
                    Err(_) => {
                        assert!(fault);
                        assert_eq!(spares_of(&m), before, "refused top-up changed spares");
                    }
                }
                st.budget.set(None);
                assert_exact(&st, &m);
            }
            8 if rng() % 4 == 0 => {
                m.release_reserve();
                owed.clear();
                assert_eq!(spares_of(&m), (0, 0, 0));
            }
            9..=12 => {
                let k = key(&mut rng, &model);
                model.remove(&k);
                m.remove(&K::mk(k));
            }
            13..=14 => {
                if rng() % 2 == 0 {
                    if let Some((k, _)) = m.pop_first() {
                        let f = *model.keys().next().unwrap();
                        assert_eq!(k, K::mk(f));
                        model.remove(&f);
                    }
                } else if let Some((k, _)) = m.pop_last() {
                    let l = *model.keys().next_back().unwrap();
                    assert_eq!(k, K::mk(l));
                    model.remove(&l);
                }
            }
            15..=17 => {
                let lo = key(&mut rng, &model);
                let hi = lo.saturating_add((rng() % (3 * lcap + 3)) as u32);
                drop(m.drain_range(K::mk(lo)..K::mk(hi)));
                model.retain(|&x, _| !(lo..hi).contains(&x));
            }
            18 => {
                // Empty it (recycles everything), keeping the reservation.
                while let Some((k, _)) = m.pop_last() {
                    drop(k);
                }
                model.clear();
            }
            19 => {
                let keep = rng() % 4 + 1;
                let mut r2 = adv_rng(rng());
                let mut gone = Vec::new();
                m.retain(|k, _| {
                    let keep_it = r2() % 5 < keep;
                    if !keep_it {
                        gone.push(k.clone());
                    }
                    keep_it
                });
                model.retain(|&x, _| !gone.contains(&K::mk(x)));
            }
            20..=27 => {
                // Re-key (possibly onto a present key).
                counted = true;
                let to = key(&mut rng, &model);
                let from = model
                    .range(key(&mut rng, &model)..)
                    .next()
                    .or(model.iter().next())
                    .map(|(&f, _)| f);
                match from {
                    None => {
                        m.insert(K::mk(to), tick).expect("covered insert");
                        model.insert(to, tick);
                    }
                    Some(from) => {
                        let probe = K::mk(to);
                        let r = m.try_replace_key(
                            &K::mk(from),
                            |x| probe.cmp(x),
                            |_, v| (K::mk(to), v),
                        );
                        let r = match r {
                            Ok(x) => x,
                            Err(_) if !armed => {
                                panic!("unbudgeted re-key refused")
                            }
                            Err(_) => panic!("covered re-key refused (seed {seed} step {step})"),
                        };
                        assert!(r.is_some());
                        let v = model.remove(&from).unwrap();
                        model.insert(to, v);
                    }
                }
            }
            28..=31 if rng() % 3 == 0 => {
                // A value closure that panics after the nodes were taken
                // (re-review F-1): not an insertion, and it must not cost
                // the reservation anything. `resume_unwind` skips the hook.
                let k = key(&mut rng, &model);
                let r = catch_unwind(AssertUnwindSafe(|| {
                    let _ = m
                        .entry(K::mk(k))
                        .or_insert_with(|| std::panic::resume_unwind(Box::new(())));
                }));
                assert_eq!(r.is_err(), !model.contains_key(&k));
                if r.is_err() && armed {
                    // Nothing could be allocated: exactly the same spares.
                    assert_eq!(spares_of(&m), sp0, "a panicking entry kept spares");
                }
            }
            28..=31 if rng() % 2 == 0 => {
                counted = true;
                let k = key(&mut rng, &model);
                *m.entry(K::mk(k))
                    .or_insert_with(|| tick)
                    .unwrap_or_else(|_| panic!("covered entry (seed {seed} step {step})")) = tick;
                model.insert(k, tick);
            }
            28..=31 => {
                counted = true;
                let k = key(&mut rng, &model);
                match m.entry(K::mk(k)) {
                    Entry::Vacant(e) => {
                        e.insert(tick)
                            .unwrap_or_else(|_| panic!("covered entry (seed {seed} step {step})"));
                    }
                    Entry::Occupied(mut e) => {
                        e.insert(tick);
                    }
                }
                model.insert(k, tick);
            }
            32..=36 => {
                // Guard: not covered itself (may be refused), but its
                // insertion is an insertion call.
                let k = key(&mut rng, &model);
                let rk = key(&mut rng, &model);
                let spares = spares_of(&m);
                let refused = match m.try_reserve_insert() {
                    Err(_) => true,
                    Ok(mut g) => {
                        if rng() % 2 == 0 {
                            g.remove(&K::mk(rk));
                            model.remove(&rk);
                        }
                        if rng() % 3 != 0 {
                            counted = true;
                            g.insert(K::mk(k), tick);
                            model.insert(k, tick);
                        }
                        false
                    }
                };
                if refused {
                    assert!(armed);
                    assert_eq!(spares_of(&m), spares, "refused guard took spares");
                }
            }
            _ => {
                counted = true;
                let k = key(&mut rng, &model);
                m.insert(K::mk(k), tick)
                    .unwrap_or_else(|_| panic!("covered insert (seed {seed} step {step})"));
                model.insert(k, tick);
            }
        }
        if counted && armed {
            stats.0 += 1;
            let (a0, b0, c0) = sp0;
            let (a1, b1, c1) = spares_of(&m);
            if a1 + b1 + c1 < a0 + b0 + c0 {
                stats.1 += 1;
            }
        }
        if counted {
            for r in &mut owed {
                *r = r.saturating_sub(1);
            }
        }
        st.budget.set(None);
        if step % 16 == 0 {
            check(&m);
            assert!(m
                .keys()
                .eq(model.keys().map(|&k| K::mk(k)).collect::<Vec<_>>().iter()));
        }
        assert_eq!(m.len(), model.len());
        assert_exact(&st, &m);
    }
    check(&m);
    drop(m);
    assert_eq!(st.live.get(), 0);
    stats
}

#[test]
#[cfg_attr(miri, ignore)]
fn try_reserve_adversarial_search() {
    let iters: u64 = std::env::var("RESERVE_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let mut total = (0, 0);
    for seed in 0..iters {
        for s in [
            reserve_fuzz::<Big, Plain>(seed, 600, 120),
            reserve_fuzz::<Big, Counted>(seed, 600, 400),
            reserve_fuzz::<u32, Plain>(seed, 600, 300),
            reserve_fuzz::<u32, Counted>(seed, 400, 2000),
        ] {
            total = (total.0 + s.0, total.1 + s.1);
        }
    }
    std::eprintln!(
        "covered insertion calls {}, drew on spares {}",
        total.0,
        total.1
    );
    // Non-vacuous: many covered calls needed spares.
    assert!(total.1 * 20 > total.0, "{total:?}");
}

/// Brute force over small trees: every size, every `n`, insertion runs
/// ascending or descending into every gap (min-fill splits), Plain and
/// Counted, with and without a thinning pass before the reservation.
fn reserve_sweep<K: MakeKey, C: Counting>(max_size: u32, max_n: u32) {
    for size in 0..=max_size {
        for thin in [false, true] {
            for n in 1..=max_n {
                for gap in 0..=size {
                    for desc in [false, true] {
                        let (st, a) = test_alloc();
                        let mut m = BTreeMap::<K, u64, _, C>::new_in(a);
                        for i in 0..size {
                            m.insert(K::mk(1000 * i), 0).unwrap();
                        }
                        if thin {
                            m.retain(|k, _| k.clone() < K::mk(1000 * gap) || size % 3 == 0);
                        }
                        m.try_reserve(n as usize).unwrap();
                        st.budget.set(Some(0));
                        for j in 0..n {
                            let k = if desc {
                                1000 * gap + 999 - j
                            } else {
                                1000 * gap + 1 + j
                            };
                            m.insert(K::mk(k), 1).unwrap_or_else(|_| {
                                panic!("size {size} thin {thin} n {n} gap {gap} desc {desc} j {j}")
                            });
                        }
                        st.budget.set(None);
                        check(&m);
                        assert_exact(&st, &m);
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn try_reserve_small_tree_sweep() {
    reserve_sweep::<Big, Plain>(40, 50);
    reserve_sweep::<Big, Counted>(40, 50);
    reserve_sweep::<u32, Plain>(24, 40);
    reserve_sweep::<u32, Counted>(24, 40);
}

/// B-7 review R-1: a guard's insertion takes nodes like any insertion, so
/// it counts as one of the reserved calls. After `try_reserve(2)` on a tree
/// whose leaves are all full, a guard insertion plus one `insert`, each
/// splitting a different full leaf, cannot fail; after `try_reserve(1)` the
/// guard insertion alone uses the spare leaf.
fn guard_insert_counts<C: Counting>(size: u32) {
    for n in [1usize, 2] {
        let (st, a) = test_alloc();
        let mut m = BTreeMap::<Big, u64, _, C>::new_in(a);
        for i in 0..size {
            m.insert(Big::mk(1000 * i), 0).unwrap();
        }
        let mut leaves = leaves_of(&m);
        leaves.pop();
        for (first, len, cap) in &leaves {
            for d in 1..=(cap - len) as u32 {
                m.insert(Big::mk(first.0 + d), 0).unwrap();
            }
        }
        assert!(leaves.len() >= 2);
        m.try_reserve(n).unwrap();
        assert_eq!(spares_of(&m).0, n, "one spare leaf per insertion");
        let before = m.node_usage().leaves;
        st.budget.set(Some(0));
        let g = m.try_reserve_insert().expect("the guard fits the spares");
        assert_eq!(g.insert(Big::mk(leaves[0].0 .0 + 500), 1), None);
        assert_eq!(m.node_usage().leaves, before + 1, "the guard split a leaf");
        if n == 2 {
            m.insert(Big::mk(leaves[1].0 .0 + 500), 1)
                .expect("second reserved insertion");
            assert_eq!(m.node_usage().leaves, before + 2);
        } else {
            assert_eq!(spares_of(&m).0, 0, "the guard used the reservation");
        }
        st.budget.set(None);
        check(&m);
        assert_exact(&st, &m);
    }
}

#[test]
fn miri_try_reserve_guard_insert_counts() {
    sized(&[40], &[40, 400], |s| {
        for &size in s {
            guard_insert_counts::<Plain>(size);
            guard_insert_counts::<Counted>(size);
        }
    });
}

/// `n` far above `len`: each level is capped by `Fmax_j(len + n)`, the
/// node count of a minimum-fill tree (design §14.6), and the reservation
/// holds for `n` insertions in min-fill orders.
#[test]
#[cfg_attr(miri, ignore)]
fn try_reserve_large_n_small_tree() {
    type P = Plan<[u64; 4], (), Counted>;
    const N: usize = 100_000;
    for size in [0u64, 10] {
        let l = size as usize + N;
        let f0 = (l + 1 + P::L_MIN) / (P::L_MIN + 1);
        let (mut f, mut ints) = (f0, 0);
        loop {
            f = (f + P::I_MIN - 1) / (P::I_MIN + 1);
            if f == 0 {
                break;
            }
            ints += f;
        }
        for order in 0..3u64 {
            let (st, a) = test_alloc();
            let mut s = BTreeSet::<[u64; 4], _, Counted>::new_in(a);
            for i in 0..size {
                s.insert([i * 1_000_000, 0, 0, 0]).unwrap();
            }
            s.try_reserve(N).unwrap();
            let u = s.node_usage();
            // Empty: the `+1` leaf and the tier blocks of a small root.
            let (want_l, want_t) = if size == 0 {
                (f0 + 1, P::TIERS.1 - 1)
            } else {
                (f0, 0)
            };
            assert_eq!(
                (u.spare_leaves, u.spare_internals, u.spare_root_blocks),
                (want_l, ints, want_t)
            );
            st.budget.set(Some(0));
            let mut x = 0x2545_f491_4f6c_dd1du64 ^ order;
            for i in 0..N as u64 {
                let k = match order {
                    // Into the middle, ascending: min-fill splits.
                    0 => i + 1,
                    1 => u64::MAX - i,
                    _ => {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    }
                };
                s.insert([k, i, 0, 0]).expect("reserved");
            }
            st.budget.set(None);
            if size == 10 && order == 0 {
                // Near-tight: all but a couple of spare leaves used.
                assert!(s.node_usage().spare_leaves <= 2);
            }
        }
    }
}

// ------------------------------------------------ level_bounds in u64 (B-9)

/// `(leaf, internal)` `(cap, min)` pairs: the real plans of a spread of key
/// sizes and both counting modes, plus synthetic extremes (smallest caps,
/// `min = 1`, `min = cap - 1`, the `u16` cap limit, and `D = 1`, where only
/// the `D >= 3` floor of `narrow_max` keeps `xmax0 + n + l_min` in range).
fn bound_caps() -> Vec<((usize, usize), (usize, usize))> {
    fn plan<K, V, C: Counting>() -> ((usize, usize), (usize, usize)) {
        (
            (Plan::<K, V, C>::L_CAP, Plan::<K, V, C>::L_MIN),
            (Plan::<K, V, C>::I_CAP, Plan::<K, V, C>::I_MIN),
        )
    }
    vec![
        plan::<u64, u64, Plain>(),
        plan::<u64, u64, Counted>(),
        plan::<[u64; 4], (), Plain>(),
        plan::<[u64; 4], (), Counted>(),
        plan::<u8, (), Plain>(),
        plan::<(), (), Counted>(),
        plan::<[u8; 1000], u64, Counted>(),
        ((5, 2), (5, 2)),
        ((2, 1), (3, 1)),
        ((2, 1), (2, 1)),
        ((100, 1), (7, 6)),
        ((7, 6), (100, 1)),
        ((65_535, 32_767), (65_533, 32_766)),
    ]
}

fn check_bounds(len: usize, n: usize, l: (usize, usize), i: (usize, usize)) {
    assert_eq!(
        super::map::spares::level_bounds(len, n, l, i),
        super::map::spares::level_bounds_wide(len, n, l, i),
        "len {len}, n {n}, leaf {l:?}, internal {i:?}"
    );
}

/// The `u64` fast path of `level_bounds` is bit-identical to the `u128`
/// definition (design §18.1) on a dense grid of small `len`, `n`.
#[test]
fn miri_level_bounds_narrow_matches_wide_grid() {
    sized(&[12], &[400], |side| {
        let side = side[0] as usize;
        for (l, i) in bound_caps() {
            for len in 0..side {
                for n in 0..side {
                    check_bounds(len, n, l, i);
                }
            }
        }
    });
}

/// The same at the edges: `len + n` at `narrow_max - 1`, `narrow_max` and
/// `narrow_max + 1` (the narrow path called directly at the limit, where a
/// debug build would trap on overflow), near `usize::MAX`, and random
/// values of every magnitude.
#[test]
fn miri_level_bounds_narrow_matches_wide_edges() {
    use super::map::spares::{level_bounds_narrow, level_bounds_wide, narrow_max};
    let rounds = if cfg!(miri) { 200 } else { 200_000 };
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let m = usize::MAX;
    for (l, i) in bound_caps() {
        let b = narrow_max(l, i);
        for big in [b - 1, b, b + 1] {
            let Ok(big) = usize::try_from(big) else {
                continue;
            };
            for n in [0, 1, 2, big / 3, big / 2, big - 1, big] {
                check_bounds(big - n, n, l, i);
            }
        }
        // At the limit itself, the narrow path directly: the largest
        // intermediates are at `n = big` (len 0) and `n = 0`.
        for n in [0, 1, b / 2, b] {
            let (lb, ib) = level_bounds_narrow(b, n, l, i);
            if let (Ok(bu), Ok(nu)) = (usize::try_from(b), usize::try_from(n)) {
                assert_eq!((lb, ib), level_bounds_wide(bu - nu, nu, l, i));
            }
        }
        for (len, n) in [
            (m, 0),
            (m, 1),
            (m - 1, 1),
            (0, m),
            (1, m),
            (m, m),
            (m / 2, m / 2),
            (m / 2, m / 2 + 1),
            (m / 2 + 1, m / 2 + 1),
        ] {
            check_bounds(len, n, l, i);
        }
        for _ in 0..rounds {
            // A random magnitude for each operand, so small, mid and
            // full-width values all occur.
            let len = (rnd() >> (rnd() % 64)) as usize;
            let n = (rnd() >> (rnd() % 64)) as usize;
            check_bounds(len, n, l, i);
            let s = (rnd() % 32) as usize;
            let n2 = (rnd() % 64) as usize;
            let len2 = usize::try_from(b)
                .unwrap_or(m)
                .saturating_sub(n2)
                .wrapping_add(s)
                .wrapping_sub(16);
            check_bounds(len2, n2, l, i);
        }
    }
}

/// The standing-reservation shape (design §18.2): a `try_reserve(1)` re-armed
/// after every insert or removal. Each re-arm allocates exactly what a fresh
/// reservation from the same tree would lack, and an already-satisfied call
/// allocates nothing and leaves the pool as it was.
#[test]
fn miri_try_reserve_standing_one() {
    sized(&[60], &[3000], |steps| {
        let steps = steps[0] as u64;
        let (st, a) = test_alloc();
        let mut s = BTreeSet::<[u64; 4], _, Counted>::new_in(a);
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for step in 0..steps {
            s.try_reserve(1).unwrap();
            let (allocs, spares) = (st.allocs.get(), spares_of(s.as_map()));
            s.try_reserve(1).unwrap();
            assert_eq!((st.allocs.get(), spares_of(s.as_map())), (allocs, spares));
            // What a reservation of 1 needs is what the pool holds at least.
            let need = s.as_map().spare_need(1);
            assert!(spares.0 >= need.leaves && spares.1 >= need.internals);
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            st.budget.set(Some(0));
            if step % 4 == 3 && !s.is_empty() {
                let k = *s.iter().nth((x % s.len() as u64) as usize).unwrap();
                assert!(s.remove(&k));
            } else {
                s.insert([x % 100_000, step, 0, 0]).expect("reserved");
            }
            st.budget.set(None);
            assert_exact(&st, s.as_map());
        }
    });
}

/// The covered check of `try_reserve` also requires the tier blocks
/// (design §18.2): a pool whose leaves and internals already cover `n` but
/// that lacks a tier block `spare_need(n)` asks for still allocates that
/// block, as the 0.2.2 body did. (The batch would succeed without it, on
/// the `+1` full leaf, so only the pool contents show the difference.)
#[test]
fn miri_try_reserve_covered_leaves_missing_tier() {
    type P = Plan<[u64; 4], (), Counted>;
    let (t, nt) = P::TIERS;
    assert!(nt >= 3, "needs two small tiers");
    let (st, a) = test_alloc();
    let mut s = BTreeSet::<[u64; 4], _, Counted>::new_in(a);
    s.try_reserve(1).unwrap();
    assert_eq!(spares_of(s.as_map()).2, 1, "tier 0 only");
    // The first root takes the tier-0 block.
    s.insert([0; 4]).unwrap();
    let (l, i, r) = spares_of(s.as_map());
    assert_eq!(r, 0);
    let need = s.as_map().spare_need(t[0]);
    assert!(l >= need.leaves && i >= need.internals, "nodes covered");
    let missing = need.mask.count_ones() as usize;
    assert!(missing >= 1, "a tier block is missing");
    let allocs = st.allocs.get();
    s.try_reserve(t[0]).unwrap();
    assert_eq!(st.allocs.get(), allocs + missing);
    assert_eq!(spares_of(s.as_map()), (l, i, missing));
    assert_exact(&st, s.as_map());
    st.budget.set(Some(0));
    for k in 1..=t[0] as u64 {
        s.insert([k, 0, 0, 0]).expect("reserved");
    }
    st.budget.set(None);
    assert_exact(&st, s.as_map());
}

/// A map whose leaves are all full except the right-spine one, and the
/// first keys of the full leaves (an insertion after one of them splits it).
fn full_leaves_map<C: Counting>(
    size: u32,
) -> (Rc<State>, BTreeMap<Big, u64, TestAlloc, C>, Vec<u32>) {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<Big, u64, _, C>::new_in(a);
    for i in 0..size {
        m.insert(Big::mk(1000 * i), 0).unwrap();
    }
    let mut leaves = leaves_of(&m);
    leaves.pop();
    for (first, len, cap) in &leaves {
        for d in 1..=(cap - len) as u32 {
            m.insert(Big::mk(first.0 + d), 0).unwrap();
        }
    }
    let firsts = leaves.iter().map(|l| l.0 .0).collect();
    (st, m, firsts)
}

/// B-7 re-review F-1: `or_insert_with` runs its closure after the
/// insertion's nodes were taken from the spares. A panic there must give
/// them back to the pool; freeing them left the reservation short, and the
/// next reserved insertion (a split) had to allocate.
fn entry_panic_keeps_spares<C: Counting>(size: u32) {
    let (st, mut m, firsts) = full_leaves_map::<C>(size);
    assert!(firsts.len() >= 2);
    m.try_reserve(1).unwrap();
    let spares = spares_of(&m);
    assert_eq!(spares.0, 1, "one spare leaf");
    let k = Big::mk(firsts[0] + 500);
    st.budget.set(Some(0));
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _ = m.entry(k.clone()).or_insert_with(|| panic!("value"));
    }));
    assert!(r.is_err());
    assert_eq!(spares_of(&m), spares, "the spares came back");
    assert_exact(&st, &m);
    let leaves = m.node_usage().leaves;
    m.insert(k.clone(), 1).expect("reserved");
    // Non-vacuous: the insertion split a full leaf.
    assert_eq!(m.node_usage().leaves, leaves + 1);
    st.budget.set(None);
    check(&m);
    assert_exact(&st, &m);
    // Unarmed, the reservation is freed as before: no leak.
    m.release_reserve();
    let live = st.live.get();
    let k2 = Big::mk(firsts[1] + 500);
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _ = m.entry(k2.clone()).or_insert_with(|| panic!("value"));
    }));
    assert!(r.is_err());
    assert_eq!(st.live.get(), live);
    assert_exact(&st, &m);
    drop(m);
    assert_eq!(st.live.get(), 0);
}

#[test]
fn miri_try_reserve_entry_panic_keeps_spares() {
    sized(&[40], &[40, 400], |s| {
        for &size in s {
            entry_panic_keeps_spares::<Plain>(size);
            entry_panic_keeps_spares::<Counted>(size);
        }
    });
}

/// B-7 re-review: `try_clone` of an armed map copies the tree only. The
/// clone holds no spares and frees exactly its own nodes; the original's
/// reservation is untouched and still covers its insertions.
#[test]
fn miri_try_reserve_try_clone_copies_no_spares() {
    sized(&[40], &[400], |s| {
        for &size in s {
            let (st, mut m, firsts) = full_leaves_map::<Counted>(size);
            m.try_reserve(2).unwrap();
            let spares = spares_of(&m);
            assert!(spares.0 >= 2);
            let live = st.live.get();
            let c = m.try_clone().unwrap();
            assert_eq!(spares_of(&c), (0, 0, 0));
            assert!(!c.reserve_armed());
            assert_eq!(spares_of(&m), spares);
            let u = c.node_usage();
            assert_eq!(st.live.get(), live + u.leaves + u.internals);
            drop(c);
            assert_eq!(st.live.get(), live);
            st.budget.set(Some(0));
            for f in &firsts[..2] {
                m.insert(Big::mk(f + 500), 1).expect("reserved");
            }
            st.budget.set(None);
            check(&m);
            assert_exact(&st, &m);
        }
    });
}

// ------------------------------- B-7 third review: panic windows under §14

std::thread_local! {
    /// `Some(n)`: the n-th following `Pk` comparison unwinds.
    static PK_CMP: Cell<Option<usize>> = const { Cell::new(None) };
    /// `Some(n)`: the n-th following `Pk` / `Pv` drop unwinds (unless the
    /// thread is already unwinding).
    static PK_DROP: Cell<Option<usize>> = const { Cell::new(None) };
    /// `Pv::default` unwinds while set.
    static PV_DEFAULT_BOMB: Cell<bool> = const { Cell::new(false) };
    /// Live `Pk` and `Pv` objects.
    static PK_LIVE: Cell<usize> = const { Cell::new(0) };
}

/// Unwind without the panic hook (the fuzz unwinds thousands of times).
fn unwind() -> ! {
    std::panic::resume_unwind(Box::new(()))
}

/// Count `fuse` down; `true` (and disarmed) when it fires.
fn burn(fuse: &'static std::thread::LocalKey<Cell<Option<usize>>>) -> bool {
    fuse.with(|f| match f.get() {
        Some(0) => {
            f.set(None);
            true
        }
        Some(n) => {
            f.set(Some(n - 1));
            false
        }
        None => false,
    })
}

fn pk_born() {
    PK_LIVE.with(|l| l.set(l.get() + 1));
}

fn pk_dies() {
    PK_LIVE.with(|l| l.set(l.get().checked_sub(1).expect("double drop")));
    if burn(&PK_DROP) && !std::thread::panicking() {
        unwind();
    }
}

fn pk_live() -> usize {
    PK_LIVE.with(Cell::get)
}

fn pk_fuses(cmp: Option<usize>, drop: Option<usize>) {
    PK_CMP.with(|f| f.set(cmp));
    PK_DROP.with(|f| f.set(drop));
}

fn pk_disarm() {
    pk_fuses(None, None);
    PV_DEFAULT_BOMB.with(|b| b.set(false));
}

std::thread_local! {
    /// A covered call refused inside [`unwinds`] (a counterexample).
    static REFUSED: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Inside [`unwinds`]: record a refused covered call and unwind; `unwinds`
/// then fails the test (a plain `panic!` there would be caught).
fn refuse(what: &str) -> ! {
    REFUSED.with(|r| *r.borrow_mut() = Some(what.into()));
    unwind()
}

/// `true` if `f` unwound; fails the test if `f` called [`refuse`].
fn unwinds(f: impl FnOnce()) -> bool {
    let r = catch_unwind(AssertUnwindSafe(f)).is_err();
    pk_disarm();
    if let Some(what) = REFUSED.with(|r| r.borrow_mut().take()) {
        panic!("{what}");
    }
    r
}

/// A key whose `Ord` and `Drop` unwind on a fuse. `W = 15`: 128 B, caps
/// of 5 (deep trees); `W = 0`: small, with root-leaf tiers.
#[derive(Debug)]
struct Pk<const W: usize>(u32, [u64; W]);

impl<const W: usize> Clone for Pk<W> {
    fn clone(&self) -> Self {
        Self::mk(self.0)
    }
}
impl<const W: usize> Drop for Pk<W> {
    fn drop(&mut self) {
        pk_dies();
    }
}
impl<const W: usize> PartialEq for Pk<W> {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl<const W: usize> Eq for Pk<W> {}
impl<const W: usize> PartialOrd for Pk<W> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl<const W: usize> Ord for Pk<W> {
    fn cmp(&self, o: &Self) -> Ordering {
        if burn(&PK_CMP) {
            unwind();
        }
        self.0.cmp(&o.0)
    }
}
impl<const W: usize> MakeKey for Pk<W> {
    fn mk(k: u32) -> Self {
        pk_born();
        Pk(k, [0; W])
    }
}

/// A value whose `Drop` (and `Default`) can unwind.
#[derive(Debug, PartialEq)]
struct Pv(u64);

impl Pv {
    fn of(v: u64) -> Self {
        pk_born();
        Pv(v)
    }
}
impl Drop for Pv {
    fn drop(&mut self) {
        pk_dies();
    }
}
/// The value `or_default` inserts.
const PV_DEFAULT: u64 = u64::MAX;
impl Default for Pv {
    fn default() -> Self {
        if PV_DEFAULT_BOMB.with(Cell::get) {
            unwind();
        }
        Pv::of(PV_DEFAULT)
    }
}

type PMap<const W: usize, C> = BTreeMap<Pk<W>, Pv, TestAlloc, C>;

fn pval<const W: usize, C: Counting>(m: &PMap<W, C>, k: u32) -> Option<u64> {
    m.get(&Pk::mk(k)).map(|v| v.0)
}

/// `full_leaves_map` with `Pk` keys: every leaf full except the right-spine
/// one, and the first key of each full leaf.
fn full_pk_map<C: Counting>(size: u32) -> (Rc<State>, PMap<15, C>, Vec<u32>) {
    let (st, a) = test_alloc();
    let mut m = PMap::<15, C>::new_in(a);
    for i in 0..size {
        m.insert(Pk::mk(1000 * i), Pv::of(0)).unwrap();
    }
    let mut leaves = leaves_of(&m);
    leaves.pop();
    for (first, len, cap) in &leaves {
        for d in 1..=(cap - len) as u32 {
            m.insert(Pk::mk(first.0 + d), Pv::of(0)).unwrap();
        }
    }
    let firsts = leaves.iter().map(|l| l.0 .0).collect();
    (st, m, firsts)
}

/// Every window in which user code runs while a covered call holds nodes
/// taken from the spares (design §14.1, B-7 third review): the call
/// unwinds, the nodes go back to the pool exactly, the map stays valid and
/// the reservation still covers a splitting insertion.
fn panic_windows_keep_spares<C: Counting>(size: u32) {
    const WINDOWS: usize = 11;
    for w in 0..WINDOWS {
        let (st, mut m, firsts) = full_pk_map::<C>(size);
        assert!(firsts.len() >= 3);
        // `try_reserve(1)` on a large tree holds exactly one insertion's
        // worst case, which is also what a guard takes.
        m.try_reserve(1).unwrap();
        let spares = spares_of(&m);
        let len = m.len();
        // `t` lands in a full leaf (a split); `from` is in another full
        // leaf, so removing it frees no node.
        let t = firsts[0] + 500;
        let from = firsts[1];
        st.budget.set(Some(0));
        let mut removed = false;
        let panicked = unwinds(|| match w {
            0 => {
                let _ = m.entry(Pk::mk(t)).or_insert_with(|| unwind());
            }
            1 => {
                let _ = m.entry(Pk::mk(t)).or_insert_with_key(|_| unwind());
            }
            2 => {
                PV_DEFAULT_BOMB.with(|b| b.set(true));
                let _ = m.entry(Pk::mk(t)).or_default();
            }
            3..=6 => {
                removed = true;
                let probe = Pk::<15>::mk(t);
                let _ = m.replace_key_impl(
                    &Pk::mk(from),
                    |x| {
                        // 6: the debug check of `new_cmp` unwinds.
                        if w == 6 && x.0 == t {
                            unwind();
                        }
                        probe.cmp(x)
                    },
                    |old, v| match w {
                        3 => unwind(),
                        4 => {
                            // The old key's `Drop` unwinds inside `f`.
                            pk_fuses(None, Some(0));
                            drop(old);
                            (Pk::mk(t), v)
                        }
                        5 => {
                            // `Ord` unwinds in the neighbour check.
                            pk_fuses(Some(0), None);
                            (Pk::mk(t), v)
                        }
                        _ => (Pk::mk(t), v),
                    },
                    true,
                );
            }
            7 => {
                // The guard's own search unwinds.
                let g = m.try_reserve_insert().expect("from spares");
                let k = Pk::mk(t);
                pk_fuses(Some(0), None);
                g.insert(k, Pv::of(1));
            }
            8 => {
                // A removal inside the guard unwinds in the key's `Drop`.
                removed = true;
                let mut g = m.try_reserve_insert().expect("from spares");
                let probe = Pk::<15>::mk(from);
                pk_fuses(None, Some(0));
                let _ = g.remove(&probe);
            }
            9 => {
                // The guard's insertion onto a present key: the key passed
                // in is dropped while the guard still holds the spares.
                let g = m.try_reserve_insert().expect("from spares");
                let k = Pk::mk(from);
                let v = Pv::of(1);
                pk_fuses(None, Some(0));
                let _ = g.insert(k, v);
            }
            _ => {
                // A plain insertion's search (nothing taken yet).
                let k = Pk::mk(t);
                let v = Pv::of(1);
                pk_fuses(Some(3), None);
                let _ = m.insert(k, v);
            }
        });
        pk_disarm();
        assert!(panicked, "window {w} did not unwind");
        assert_eq!(spares_of(&m), spares, "window {w}: the spares came back");
        assert_eq!(m.len(), len - usize::from(removed), "window {w}");
        check(&m);
        assert_exact(&st, &m);
        assert_eq!(pk_live(), 2 * m.len(), "window {w}: leak or double drop");
        let leaves = m.node_usage().leaves;
        m.insert(Pk::mk(t), Pv::of(2))
            .unwrap_or_else(|_| panic!("window {w}: reservation short"));
        // Non-vacuous: the insertion split a full leaf.
        assert_eq!(m.node_usage().leaves, leaves + 1, "window {w}");
        st.budget.set(None);
        check(&m);
        assert_exact(&st, &m);
        drop(m);
        assert_eq!(st.live.get(), 0);
        assert_eq!(pk_live(), 0);
    }
}

#[test]
fn miri_try_reserve_panic_windows_keep_spares() {
    sized(&[40], &[40, 400], |s| {
        for &size in s {
            panic_windows_keep_spares::<Plain>(size);
            panic_windows_keep_spares::<Counted>(size);
        }
    });
}

/// F-2, `try_extend`: on a refused insertion the rest of the iterator is
/// dropped; an item `Drop` unwinding there must not leak the pair the error
/// was carrying (map and set).
#[test]
fn miri_try_extend_unwinding_rest_leaks_no_pair() {
    let (st, a) = test_alloc();
    let mut m = PMap::<15, Plain>::new_in(a);
    st.budget.set(Some(0));
    let items = vec![(Pk::mk(1), Pv::of(1)), (Pk::mk(2), Pv::of(2))];
    let panicked = unwinds(|| {
        pk_fuses(None, Some(0));
        let _ = m.try_extend(items);
    });
    assert!(panicked);
    assert!(m.is_empty());
    assert_eq!(pk_live(), 0, "the refused pair leaked");
    let mut s = BTreeSet::<Pk<15>, _>::new_in(TestAlloc(st.clone()));
    let keys = vec![Pk::mk(1), Pk::mk(2)];
    let panicked = unwinds(|| {
        pk_fuses(None, Some(0));
        let _ = s.try_extend(keys);
    });
    assert!(panicked);
    assert_eq!(pk_live(), 0, "the refused key leaked");
    st.budget.set(None);
    drop((m, s));
    assert_eq!(st.live.get(), 0);
}

/// B-7 third review F-2: a key `Drop` that unwinds as a call returns must
/// not leak the value being returned (rust-lang/rust#47949: a return value
/// is not dropped when a later local's drop unwinds). Every site that drops
/// a key after computing its owned result: `remove` (map, entry, guard),
/// `insert` onto a present key (map, guard) and the re-key collision.
#[test]
fn miri_unwinding_key_drop_leaks_no_value() {
    fn map(n: u32) -> (Rc<State>, PMap<15, Plain>) {
        let (st, a) = test_alloc();
        let mut m = PMap::<15, Plain>::new_in(a);
        for i in 0..n {
            m.insert(Pk::mk(i), Pv::of(u64::from(i))).unwrap();
        }
        (st, m)
    }
    for site in 0..6 {
        let (st, mut m) = map(20);
        let probe = Pk::<15>::mk(7);
        let mut gone = 0;
        let panicked = unwinds(|| match site {
            0 => {
                gone = 1;
                pk_fuses(None, Some(0));
                drop(m.remove(&probe));
            }
            1 => {
                gone = 1;
                let e = m.entry(Pk::mk(7));
                pk_fuses(None, Some(0));
                if let Entry::Occupied(e) = e {
                    drop(e.remove());
                }
            }
            2 => {
                gone = 1;
                let mut g = m.try_reserve_insert().unwrap();
                pk_fuses(None, Some(0));
                drop(g.remove(&probe));
            }
            3 => {
                let (k, v) = (Pk::mk(7), Pv::of(100));
                pk_fuses(None, Some(0));
                drop(m.insert(k, v));
            }
            4 => {
                let g = m.try_reserve_insert().unwrap();
                let (k, v) = (Pk::mk(7), Pv::of(100));
                pk_fuses(None, Some(0));
                drop(g.insert(k, v));
            }
            _ => {
                // Move 3 onto 7: the new key is dropped last.
                gone = 1;
                let _ = m.try_replace_key(
                    &Pk::mk(3),
                    |x| probe.cmp(x),
                    |k, v| {
                        drop(k);
                        let nk = Pk::mk(7);
                        pk_fuses(None, Some(0));
                        (nk, v)
                    },
                );
            }
        });
        pk_disarm();
        assert!(panicked, "site {site} did not unwind");
        drop(probe);
        assert_eq!(m.len(), 20 - gone, "site {site}");
        let want = match site {
            3 | 4 => Some(100),
            5 => Some(3),
            _ => None,
        };
        assert_eq!(pval(&m, 7), want, "site {site}");
        check(&m);
        assert_eq!(pk_live(), 2 * m.len(), "site {site}: a value leaked");
        drop(m);
        assert_eq!(st.live.get(), 0);
        assert_eq!(pk_live(), 0, "site {site}");
    }
}

/// B-7 final review: the same leak through a closure parameter. A closure
/// that is not called (or not consumed) is dropped after the return value
/// is built; if a capture's `Drop` unwinds there, the value being returned
/// leaks (rust-lang/rust#47949). Sites: `try_replace_key`'s `new_cmp` on a
/// collision (the displaced value), `or_insert_with` refused (the key in the
/// error), `and_modify` on a vacant entry (the entry's key).
#[test]
fn miri_unwinding_closure_drop_leaks_nothing() {
    for site in 0..3 {
        let (st, a) = test_alloc();
        let mut m = PMap::<15, Plain>::new_in(a);
        let n = if site == 1 { 0 } else { 20 };
        for i in 0..n {
            m.insert(Pk::mk(i), Pv::of(u64::from(i))).unwrap();
        }
        let cap = Pk::<15>::mk(99);
        let panicked = unwinds(|| match site {
            0 => {
                // Move 3 onto 7: `dead_key` drops first (fuse 1 -> 0), then
                // `new_cmp`'s capture unwinds.
                let _ = m.try_replace_key(
                    &Pk::mk(3),
                    move |x| {
                        std::hint::black_box(&cap);
                        7.cmp(&x.0)
                    },
                    |k, v| {
                        drop(k);
                        let nk = Pk::mk(7);
                        pk_fuses(None, Some(1));
                        (nk, v)
                    },
                );
            }
            1 => {
                st.budget.set(Some(0));
                let e = m.entry(Pk::mk(1));
                pk_fuses(None, Some(0));
                let _ = e.or_insert_with(move || {
                    std::hint::black_box(&cap);
                    Pv::of(1)
                });
            }
            _ => {
                let e = m.entry(Pk::mk(50));
                pk_fuses(None, Some(0));
                drop(e.and_modify(move |_| {
                    std::hint::black_box(&cap);
                }));
            }
        });
        pk_disarm();
        st.budget.set(None);
        assert!(panicked, "site {site} did not unwind");
        let len = match site {
            0 => 19,
            1 => 0,
            _ => 20,
        };
        assert_eq!(m.len(), len, "site {site}");
        if site == 0 {
            assert_eq!(pval(&m, 7), Some(3));
        }
        check(&m);
        assert_eq!(pk_live(), 2 * m.len(), "site {site}: leaked");
        drop(m);
        assert_eq!(st.live.get(), 0);
        assert_eq!(pk_live(), 0, "site {site}");
    }
}

/// Unwind-leak sweep: the rust-lang/rust#47949 window through a guard's own
/// drop and through a `RangeBounds` argument. The guard of
/// `ReservedInsert::insert` onto a present key, dropped after the old value
/// was built, leaked that value when the allocator unwound in its
/// recycling (site 2). A range argument whose `Drop` unwinds must leave the
/// map untouched (sites 0, 1: `drain_range`, `drain_range_by_index`); the
/// argument is dropped before the iterator exists, so this holds whether
/// or not the compiler drops a built return value on unwind.
#[test]
fn miri_unwinding_range_or_guard_drop_leaks_nothing() {
    /// `lo..=hi`, whose `Drop` unwinds (unless already unwinding).
    struct BombRange<T>(T, T);
    impl<T> core::ops::RangeBounds<T> for BombRange<T> {
        fn start_bound(&self) -> Bound<&T> {
            Bound::Included(&self.0)
        }
        fn end_bound(&self) -> Bound<&T> {
            Bound::Included(&self.1)
        }
    }
    impl<T> Drop for BombRange<T> {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                unwind();
            }
        }
    }
    for site in 0..3 {
        let (st, a) = test_alloc();
        let panicked;
        if site < 2 {
            let mut m = PMap::<15, Counted>::new_in(a);
            for i in 0..20 {
                m.insert(Pk::mk(i), Pv::of(u64::from(i))).unwrap();
            }
            panicked = unwinds(|| {
                if site == 0 {
                    drop(m.drain_range(BombRange(Pk::mk(3), Pk::mk(12))));
                } else {
                    drop(m.drain_range_by_index(BombRange(3usize, 12)));
                }
            });
            // The call unwound before handing out the iterator: nothing
            // may have been drained.
            assert_eq!(m.len(), 20, "site {site}: drained by the unwind");
            check(&m);
            assert_eq!(pk_live(), 2 * m.len(), "site {site}");
            drop(m);
        } else {
            let mut m = PMap::<0, Plain>::new_in(a);
            for i in 0..3 {
                m.insert(Pk::mk(i), Pv::of(u64::from(i))).unwrap();
            }
            let mut old = None;
            panicked = unwinds(|| {
                let g = m.try_reserve_insert().unwrap();
                let (k, v) = (Pk::mk(1), Pv::of(100));
                // Recycling the unused reservation unwinds in `deallocate`.
                st.dealloc_bomb.set(true);
                old = Some(g.insert(k, v));
            });
            st.dealloc_bomb.set(false);
            assert!(old.is_none());
            assert_eq!(m.len(), 3);
            assert_eq!(pval(&m, 1), Some(100));
            check(&m);
            assert_eq!(pk_live(), 2 * m.len(), "site {site}: the old value leaked");
            drop(m);
        }
        assert!(panicked, "site {site} did not unwind");
        assert_eq!(st.live.get(), 0, "site {site}");
        assert_eq!(pk_live(), 0, "site {site}");
    }
}

/// [`reserve_fuzz`] with every covered call also run in a panicking
/// variant: `Ord` and element `Drop` unwinding at a random point, value
/// closures, `Default`, `new_cmp`, re-key closures, guard searches and
/// removals, `try_extend` iterators. A covered call that unwinds counts as
/// one of the `n` (design §14.1); removals and drains unwind too. After
/// every step the map equals the model (each outcome checked against what
/// the unwinding call may legally have done), the accounting is exact and
/// no key or value leaked or dropped twice. Returns (covered calls while
/// armed, of which unwound).
#[allow(clippy::too_many_lines)]
fn reserve_panic_fuzz<const W: usize, C: Counting>(
    seed: u64,
    steps: usize,
    space: u32,
) -> (usize, usize) {
    let mut stats = (0usize, 0usize);
    let mut rng = adv_rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xfa11);
    let (st, a) = test_alloc();
    let mut m = PMap::<W, C>::new_in(a);
    let mut model = StdMap::<u32, u64>::new();
    let mut owed: Vec<usize> = Vec::new();
    let lcap = Plan::<Pk<W>, Pv, C>::L_CAP as u64;
    // `RESERVE_FUZZ_TRACE=1`: log every step (with `RESERVE_FUZZ_SEED`).
    let trace = std::env::var("RESERVE_FUZZ_TRACE").is_ok();
    if trace {
        std::eprintln!("fuzz seed {seed} W {W} counted {}", C::COUNTED);
    }
    for step in 0..steps {
        owed.retain(|&r| r > 0);
        let armed = !owed.is_empty();
        st.budget.set(armed.then_some(0));
        let tick = 8 * step as u64;
        let sp0 = spares_of(&m);
        let len0 = m.len();
        let keys0: Vec<u32> = model.keys().copied().collect();
        // The step released the reservation, or may have removed and
        // re-inserted a key (exempt from the "no insertion" check).
        let mut released = false;
        let key = |rng: &mut dyn FnMut() -> u64, model: &StdMap<u32, u64>| -> u32 {
            let lo = model.keys().next().copied().unwrap_or(space / 2);
            let hi = model.keys().next_back().copied().unwrap_or(space / 2);
            match rng() % 4 {
                0 => (rng() % u64::from(space)) as u32,
                1 => hi.saturating_add(1 + (rng() % 3) as u32),
                2 => lo.saturating_sub(1 + (rng() % 3) as u32),
                _ => {
                    let at = (rng() % u64::from(space)) as u32;
                    model.range(at..).next().map_or(at, |(&k, _)| k) ^ 1
                }
            }
        };
        // This step's fuses: none, or one of the next few comparisons or
        // drops.
        let cmp = (rng() % 3 == 0).then(|| (rng() % 10) as usize);
        let drp = (rng() % 3 == 0).then(|| (rng() % 4) as usize);
        let who = format!("seed {seed} step {step}");
        // Covered calls made this step (an unwinding one included).
        let mut counted = 0usize;
        let mut panicked = false;
        // A panicking call that changed nothing must cost no spare.
        let mut must_be_pristine = false;
        let pick = rng() % 100;
        if trace {
            let h = m.node_usage().height;
            std::eprintln!(
                "step {step} pick {pick} cmp {cmp:?} drop {drp:?} len {len0} h {h} spares {sp0:?} owed {owed:?}"
            );
        }
        match pick {
            0..=7 => {
                st.budget.set(None);
                let n = match rng() % 6 {
                    0 => 0,
                    1 => (rng() % (4 * lcap + 4)) as usize,
                    _ => (rng() % 12) as usize,
                };
                let before = spares_of(&m);
                let fault = rng() % 4 == 0;
                if fault {
                    st.budget.set(Some((rng() % 4) as usize));
                }
                match m.try_reserve(n) {
                    Ok(()) => owed.push(n),
                    Err(_) => {
                        assert!(fault);
                        assert_eq!(spares_of(&m), before, "refused top-up changed spares");
                    }
                }
            }
            8 if rng() % 4 == 0 => {
                m.release_reserve();
                owed.clear();
                released = true;
            }
            9..=12 => {
                // Removal: `Ord` or the removed key's `Drop` may unwind.
                let k = key(&mut rng, &model);
                let probe = Pk::<W>::mk(k);
                panicked = unwinds(|| {
                    pk_fuses(cmp, drp);
                    let _ = m.remove(&probe);
                });
                pk_disarm();
                drop(probe);
                if pval(&m, k).is_none() {
                    model.remove(&k);
                } else {
                    assert!(panicked, "{who}: remove kept the key");
                }
            }
            13..=14 => {
                let first = rng() % 2 == 0;
                panicked = unwinds(|| {
                    let p = if first { m.pop_first() } else { m.pop_last() };
                    pk_fuses(None, drp);
                    drop(p);
                });
                let k = if first {
                    model.keys().next()
                } else {
                    model.keys().next_back()
                };
                if let Some(&k) = k {
                    model.remove(&k);
                }
            }
            15..=17 => {
                // Drain; element drops may unwind (yielded or in bulk).
                let lo = key(&mut rng, &model);
                let hi = lo.saturating_add((rng() % (3 * lcap + 3)) as u32);
                let take = (rng() % 3) as usize;
                let (plo, phi) = (Pk::<W>::mk(lo), Pk::<W>::mk(hi));
                panicked = unwinds(|| {
                    let mut d = m.drain_range(&plo..&phi);
                    pk_fuses(None, drp);
                    for _ in 0..take {
                        drop(d.next());
                    }
                    drop(d);
                });
                pk_disarm();
                drop((plo, phi));
                model.retain(|&x, _| !(lo..hi).contains(&x));
            }
            18 => {
                while let Some(p) = m.pop_last() {
                    drop(p);
                }
                model.clear();
            }
            19 => {
                // `retain`: the predicate or an element `Drop` may unwind.
                let keep = rng() % 4 + 1;
                let bomb = (rng() % 2 == 0).then(|| rng() % 8);
                let mut r2 = adv_rng(rng());
                let gone = RefCell::new(Vec::new());
                let calls = Cell::new(0u64);
                panicked = unwinds(|| {
                    pk_fuses(None, drp);
                    m.retain(|k, _| {
                        calls.set(calls.get() + 1);
                        if bomb == Some(calls.get()) {
                            unwind();
                        }
                        let keep_it = r2() % 5 < keep;
                        if !keep_it {
                            gone.borrow_mut().push(k.0);
                        }
                        keep_it
                    });
                });
                for k in gone.into_inner() {
                    model.remove(&k);
                }
            }
            20..=27 => {
                // Re-key, with `new_cmp`, `f`, `Ord` and drops unwinding.
                counted = 1;
                let to = key(&mut rng, &model);
                let from = model
                    .range(key(&mut rng, &model)..)
                    .next()
                    .or(model.iter().next())
                    .map(|(&f, _)| f);
                let Some(from) = from else {
                    let v = tick;
                    let (pk, pvv) = (Pk::mk(to), Pv::of(v));
                    panicked = unwinds(|| {
                        pk_fuses(cmp, None);
                        m.insert(pk, pvv)
                            .unwrap_or_else(|_| refuse(&format!("covered insert ({who})")));
                    });
                    if !panicked {
                        model.insert(to, v);
                    }
                    must_be_pristine = panicked;
                    pk_disarm();
                    finish_step(&mut owed, counted, panicked, armed, &mut stats);
                    settle(
                        &st,
                        &m,
                        &model,
                        step,
                        armed,
                        (sp0, must_be_pristine, len0),
                        (&keys0, released),
                    );
                    continue;
                };
                let mode = rng() % 5;
                // A re-key onto its own key adds no key but may take spares.
                released |= to == from;
                let f_ran = Cell::new(false);
                let probe = Pk::<W>::mk(to);
                let old = Pk::<W>::mk(from);
                let mut out = None;
                panicked = unwinds(|| {
                    pk_fuses(cmp, None);
                    out = Some(m.replace_key_impl(
                        &old,
                        |x| {
                            if mode == 1 && x.0 == to {
                                unwind();
                            }
                            probe.cmp(x)
                        },
                        |k, v| {
                            f_ran.set(true);
                            match mode {
                                2 => unwind(),
                                3 => {
                                    pk_fuses(None, drp.or(Some(0)));
                                    drop(k);
                                }
                                4 => {
                                    // Drop `k` first: unwinding out of a
                                    // closure with a return value built
                                    // leaks it (rust-lang/rust#47949).
                                    drop(k);
                                    pk_fuses(cmp.or(Some(1)), drp);
                                }
                                _ => drop(k),
                            }
                            (Pk::mk(to), v)
                        },
                        true,
                    ));
                });
                pk_disarm();
                drop((probe, old));
                let moved = model[&from];
                match out {
                    Some(Ok(r)) => {
                        assert!(!panicked);
                        assert!(r.is_some());
                        model.remove(&from);
                        model.insert(to, moved);
                    }
                    Some(Err(_)) if armed => panic!("covered re-key refused ({who})"),
                    Some(Err(_)) => panic!("unbudgeted re-key refused ({who})"),
                    None if !f_ran.get() => must_be_pristine = true,
                    None => {
                        // The old entry is gone; the new pair went in only
                        // onto a present key (the collision's key drop).
                        model.remove(&from);
                        match (model.get(&to).copied(), pval(&m, to)) {
                            (Some(was), Some(now)) if now == was || now == moved => {
                                model.insert(to, now);
                            }
                            (None, None) => {}
                            (was, now) => panic!("{who}: re-key left {to}: {was:?} -> {now:?}"),
                        }
                    }
                }
            }
            28..=33 => {
                // Entry API.
                counted = 1;
                let k = key(&mut rng, &model);
                let v = tick;
                let mode = rng() % 7;
                let pk = Pk::<W>::mk(k);
                panicked = unwinds(|| {
                    pk_fuses(cmp, drp);
                    match mode {
                        0 => {
                            let _ = m.entry(pk).or_insert_with(|| unwind());
                        }
                        1 => {
                            let _ = m.entry(pk).or_insert_with_key(|_| unwind());
                        }
                        2 => {
                            PV_DEFAULT_BOMB.with(|b| b.set(true));
                            let _ = m.entry(pk).or_default();
                        }
                        3 => {
                            *m.entry(pk)
                                .or_insert_with(|| Pv::of(v))
                                .unwrap_or_else(|_| refuse(&format!("covered entry ({who})"))) =
                                Pv::of(v);
                        }
                        4 => {
                            let _ = m.entry(pk).and_modify(|_| unwind());
                        }
                        5 => {
                            let _ = m
                                .entry(pk)
                                .or_default()
                                .unwrap_or_else(|_| refuse(&format!("covered entry ({who})")));
                        }
                        _ => match m.entry(pk) {
                            Entry::Vacant(e) => {
                                e.insert(Pv::of(v))
                                    .unwrap_or_else(|_| refuse(&format!("covered entry ({who})")));
                            }
                            Entry::Occupied(mut e) => drop(e.insert(Pv::of(v))),
                        },
                    }
                });
                pk_disarm();
                let now = pval(&m, k);
                let was = model.get(&k).copied();
                if !panicked {
                    let want = match mode {
                        3 | 6 => Some(v),
                        4 => was,
                        _ => Some(was.unwrap_or(PV_DEFAULT)),
                    };
                    assert_eq!(now, want, "{who}: entry mode {mode}");
                } else {
                    // Either nothing happened, or the value was written and
                    // an old value's drop unwound.
                    assert!(
                        now == was || now == Some(v),
                        "{who}: entry {was:?} -> {now:?}"
                    );
                    must_be_pristine = now == was;
                }
                if let Some(now) = now {
                    model.insert(k, now);
                }
            }
            34..=38 => {
                // Guard: a removal and an insertion inside it may unwind.
                let k = key(&mut rng, &model);
                let rk = key(&mut rng, &model);
                let do_remove = rng() % 2 == 0;
                let do_insert = rng() % 3 != 0;
                // Removing a key and inserting it again adds no key but
                // takes spares.
                released |= do_remove && do_insert && k == rk;
                let v = tick + 1;
                let mut refused = false;
                let called = Cell::new(false);
                let (pk, prk) = (Pk::<W>::mk(k), Pk::<W>::mk(rk));
                let pv = Pv::of(v);
                panicked = unwinds(|| match m.try_reserve_insert() {
                    Err(_) => refused = true,
                    Ok(mut g) => {
                        pk_fuses(cmp, drp);
                        if do_remove {
                            let _ = g.remove(&prk);
                        }
                        if do_insert {
                            called.set(true);
                            drop(g.insert(pk, pv));
                        }
                    }
                });
                pk_disarm();
                drop(prk);
                if refused {
                    assert!(armed);
                    assert_eq!(spares_of(&m), sp0, "refused guard took spares");
                }
                counted = usize::from(called.get());
                if do_remove && pval(&m, rk).is_none() {
                    model.remove(&rk);
                }
                let (was, now) = (model.get(&k).copied(), pval(&m, k));
                if called.get() && !panicked {
                    assert_eq!(now, Some(v), "{who}: guard insert");
                } else {
                    assert!(
                        now == was || now == Some(v),
                        "{who}: guard {was:?} -> {now:?}"
                    );
                }
                if let Some(now) = now {
                    model.insert(k, now);
                }
                must_be_pristine = panicked && m.len() == len0 && now == was;
            }
            39..=44 => {
                // `try_extend`: the iterator, `Ord` or an old value's drop
                // may unwind; each yielded item is a covered call. Armed,
                // at most as many items as some open guarantee still owes.
                let most = owed.iter().max().map_or(4, |&r| r.min(4)) as u64;
                let items: Vec<(u32, u64)> = (0..rng() % most + 1)
                    .map(|i| (key(&mut rng, &model), tick + i))
                    .collect();
                let stop = (rng() % 2 == 0).then(|| (rng() % items.len() as u64) as usize);
                let yielded = Cell::new(0usize);
                let src = items.clone();
                panicked = unwinds(|| {
                    pk_fuses(cmp, drp);
                    let it = src.into_iter().map(|(k, v)| {
                        if stop == Some(yielded.get()) {
                            unwind();
                        }
                        yielded.set(yielded.get() + 1);
                        (Pk::mk(k), Pv::of(v))
                    });
                    m.try_extend(it)
                        .unwrap_or_else(|_| refuse(&format!("covered extend ({who})")));
                });
                pk_disarm();
                let y = yielded.get();
                counted = y;
                for &(k, v) in &items[..y.saturating_sub(1)] {
                    model.insert(k, v);
                }
                if let Some(&(k, v)) = y.checked_sub(1).map(|i| &items[i]) {
                    let (was, now) = (model.get(&k).copied(), pval(&m, k));
                    assert!(
                        now == was || now == Some(v),
                        "{who}: extend {was:?} -> {now:?}"
                    );
                    if !panicked {
                        assert_eq!(now, Some(v));
                    }
                    if let Some(now) = now {
                        model.insert(k, now);
                    }
                }
            }
            45..=49 => {
                // Set-style replace: `Ord` or the old pair's drop unwinds.
                counted = 1;
                let k = key(&mut rng, &model);
                let v = tick;
                let (pk, pv) = (Pk::<W>::mk(k), Pv::of(v));
                panicked = unwinds(|| {
                    pk_fuses(cmp, None);
                    let r = m
                        .replace_entry(pk, pv)
                        .unwrap_or_else(|_| refuse(&format!("covered replace ({who})")));
                    pk_fuses(None, drp);
                    drop(r);
                });
                pk_disarm();
                let (was, now) = (model.get(&k).copied(), pval(&m, k));
                assert!(
                    now == was || now == Some(v),
                    "{who}: replace {was:?} -> {now:?}"
                );
                if let Some(now) = now {
                    model.insert(k, now);
                }
                must_be_pristine = panicked && now == was;
            }
            _ => {
                counted = 1;
                let k = key(&mut rng, &model);
                let v = tick;
                let (pk, pv) = (Pk::<W>::mk(k), Pv::of(v));
                panicked = unwinds(|| {
                    pk_fuses(cmp, drp);
                    let old = m
                        .insert(pk, pv)
                        .unwrap_or_else(|_| refuse(&format!("covered insert ({who})")));
                    drop(old);
                });
                pk_disarm();
                let (was, now) = (model.get(&k).copied(), pval(&m, k));
                assert!(
                    now == was || now == Some(v),
                    "{who}: insert {was:?} -> {now:?}"
                );
                if let Some(now) = now {
                    model.insert(k, now);
                }
                must_be_pristine = panicked && now == was;
            }
        }
        pk_disarm();
        finish_step(&mut owed, counted, panicked, armed, &mut stats);
        settle(
            &st,
            &m,
            &model,
            step,
            armed,
            (sp0, must_be_pristine, len0),
            (&keys0, released),
        );
    }
    check(&m);
    drop(m);
    assert_eq!(st.live.get(), 0);
    assert_eq!(pk_live(), 0);
    stats
}

/// Count this step's covered calls against every open guarantee (an
/// unwinding call counts as one).
fn finish_step(
    owed: &mut [usize],
    counted: usize,
    panicked: bool,
    armed: bool,
    stats: &mut (usize, usize),
) {
    for r in owed.iter_mut() {
        *r = r.saturating_sub(counted);
    }
    if armed && counted > 0 {
        stats.0 += counted;
        stats.1 += usize::from(panicked);
    }
}

/// End-of-step checks for [`reserve_panic_fuzz`]: `before` is the spares,
/// the "must be pristine" flag and the length at the start of the step;
/// `keys` the keys then, and whether the step released the reservation.
fn settle<const W: usize, C: Counting>(
    st: &State,
    m: &PMap<W, C>,
    model: &StdMap<u32, u64>,
    step: usize,
    armed: bool,
    (sp0, pristine, len0): ((usize, usize, usize), bool, usize),
    (keys0, released): (&[u32], bool),
) {
    st.budget.set(None);
    if pristine && armed {
        assert_eq!(m.len(), len0);
        assert_eq!(
            spares_of(m),
            sp0,
            "step {step}: an unwound call kept spares"
        );
    }
    // Only an insertion takes spares: a step that added no key (removals,
    // drains, unwound calls, value replaces) leaves every kind at least
    // where it was, whatever unwound.
    if !released && model.keys().all(|k| keys0.binary_search(k).is_ok()) {
        let sp = spares_of(m);
        assert!(
            sp.0 >= sp0.0 && sp.1 >= sp0.1 && sp.2 >= sp0.2,
            "step {step}: spares lost without an insertion: {sp0:?} -> {sp:?}"
        );
    }
    assert_eq!(m.len(), model.len(), "step {step}");
    assert_eq!(pk_live(), 2 * m.len(), "step {step}: leak or double drop");
    assert_exact(st, m);
    if step % 8 == 0 {
        check(m);
    }
    assert!(
        m.iter()
            .map(|(k, v)| (k.0, v.0))
            .eq(model.iter().map(|(&k, &v)| (k, v))),
        "step {step}: map differs from the model"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn try_reserve_panic_adversarial_search() {
    let iters: u64 = std::env::var("RESERVE_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let mut total = (0, 0);
    let only: Option<u64> = std::env::var("RESERVE_FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok());
    for seed in only.map_or(0..iters, |s| s..s + 1) {
        for s in [
            reserve_panic_fuzz::<15, Plain>(seed, 500, 120),
            reserve_panic_fuzz::<15, Counted>(seed, 500, 400),
            reserve_panic_fuzz::<0, Plain>(seed, 500, 300),
            reserve_panic_fuzz::<0, Counted>(seed, 400, 2000),
        ] {
            total = (total.0 + s.0, total.1 + s.1);
        }
    }
    std::eprintln!("covered calls {}, unwound {}", total.0, total.1);
    // Non-vacuous: a good share of the covered calls unwound.
    assert!(total.1 * 10 > total.0, "{total:?}");
}

// ------------------------------------------------------------ re-key fast paths (B-8)

/// Re-key path counts so far on this thread: in place, shift, room, slow.
fn rekey_paths() -> [usize; 4] {
    super::map::rekey::PATHS.with(|p| p.get())
}

/// Counts taken since `before`.
fn paths_since(before: [usize; 4]) -> [usize; 4] {
    let now = rekey_paths();
    core::array::from_fn(|i| now[i] - before[i])
}

/// Apply a re-key to the model and check the result against it: a
/// collision hands the displaced value back, else the move goes through.
fn rekey_model(
    model: &mut DModel,
    from: u32,
    to: u32,
    res: super::map::ReplaceKeyResult<DKey, DVal>,
) {
    let v = model.remove(&DKey::mk(from)).expect("present");
    match model.get_mut(&DKey::mk(to)) {
        Some(slot) => {
            let old = core::mem::replace(slot, v);
            match res {
                Ok(Some(Some(got))) => assert_eq!(got, old, "{from} -> {to}"),
                _ => panic!("{from} -> {to}: expected a collision"),
            }
        }
        None => {
            assert!(matches!(res, Ok(Some(None))), "{from} -> {to}: not moved");
            model.insert(DKey::mk(to), v);
        }
    }
}

/// A target for a re-key of `keys[r]` (sorted keys), drawn from the shapes
/// the fast paths distinguish: the same gap, one neighbour up or down, a
/// few neighbours, past either end of the tree, onto a stored key, anywhere.
fn rekey_target(keys: &[u32], r: usize, rng: &mut impl FnMut() -> u64) -> u32 {
    let from = keys[r];
    let last = keys.len() - 1;
    let small = (rng() % 3) as u32;
    match rng() % 9 {
        0 => from,
        1 => keys
            .get(r + 1)
            .map_or(from + 1 + small, |&x| from + 1 + small % (x - from)),
        2 => keys.get(r + 1).map_or(from + 3, |&x| x + 1),
        3 if r > 0 => keys[r - 1].saturating_sub(1),
        4 => keys
            .get(r + 2 + small as usize)
            .map_or(from + 7, |&x| x + 1),
        5 => keys[last] + 1 + small,
        6 => keys[0].saturating_sub(1 + small),
        7 => keys[(rng() % keys.len() as u64) as usize],
        _ => (rng() % u64::from(keys[last] + 50)) as u32,
    }
}

/// Random re-keys of every shape against the model, with the tree, the
/// counts and the object accounting checked after each step.
fn rekey_fast_model<C: Counting>(sizes: &[u32], ops: usize, seeds: u64) -> [usize; 4]
where
    DMap<C>: Stats<DKey, DVal>,
{
    let before = rekey_paths();
    for &n in sizes {
        for seed in 0..seeds {
            let (st, mut m, mut model) = spaced_map_in::<C>(n, 2, seed + 1);
            let mut rng = adv_rng(seed ^ (u64::from(n) << 8));
            for _ in 0..ops {
                let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
                if keys.is_empty() {
                    break;
                }
                let r = (rng() % keys.len() as u64) as usize;
                let to = rekey_target(&keys, r, &mut rng);
                let called = Cell::new(false);
                let res = rescore_d(&mut m, keys[r], to, &called);
                assert!(called.get());
                rekey_model(&mut model, keys[r], to, res);
                assert_clean(&st, &m, &model);
            }
            drop((m, model));
            assert_eq!(st.live.get(), 0);
        }
    }
    assert_eq!(live_objs(), 0);
    paths_since(before)
}

/// Run `f(true)`, the Miri-sized config, everywhere and `f(false)`, the
/// full one, only natively: the small config's coverage asserts must hold
/// outside Miri too, or they would break only in the Miri CI job.
fn small_then_full(f: impl Fn(bool)) {
    f(true);
    if !cfg!(miri) {
        f(false);
    }
}

/// `(sizes, ops, seeds)` runs of [`rekey_fast_model`]: the Miri-sized one,
/// or the full ones (which also cover the small sizes with more ops).
fn rekey_model_runs(small: bool, miri_ops: usize) -> Vec<(&'static [u32], usize, u64)> {
    if small {
        vec![(&[1, 3, 12, 40], miri_ops, 2)]
    } else {
        vec![(&[1, 3, 12, 40], 400, 3), (&[2, 5, 30, 300], 400, 3)]
    }
}

#[test]
fn miri_rekey_fast_model() {
    small_then_full(|small| {
        for (s, ops, seeds) in rekey_model_runs(small, 16) {
            let p = rekey_fast_model::<Plain>(s, ops, seeds);
            assert!(p.iter().all(|&c| c > 0), "every path taken: {p:?}");
        }
    });
}

#[test]
fn miri_counted_rekey_fast_model() {
    small_then_full(|small| {
        for (s, ops, seeds) in rekey_model_runs(small, 12) {
            let p = rekey_fast_model::<Counted>(s, ops, seeds);
            assert!(p.iter().all(|&c| c > 0), "every path taken: {p:?}");
        }
    });
}

/// `k` values of every leaf, in order, and of the root.
fn dleaves(m: &DMap<impl Counting>) -> (Vec<Vec<u32>>, Vec<u32>) {
    unsafe fn walk(n: NodePtr, h: usize, out: &mut Vec<Vec<u32>>) {
        // SAFETY: caller: a live node of a live tree.
        unsafe {
            if h == 0 {
                out.push((0..DS::len(n)).map(|i| (*DS::key(n, i)).k).collect());
                return;
            }
            for c in 0..=DS::len(n) {
                walk(DS::edge(n, c), h - 1, out);
            }
        }
    }
    let (root, h) = m.raw_parts();
    let mut out = Vec::new();
    let Some(r) = root else {
        return (out, Vec::new());
    };
    // SAFETY: test-only walk of a live tree.
    let rk = unsafe {
        walk(r, h, &mut out);
        (0..DS::len(r)).map(|i| (*DS::key(r, i)).k).collect()
    };
    (out, rk)
}

/// One re-key that must take path `want` (0 in place, 1 shift, 2 room),
/// allocate nothing, keep every node (except `room` merges) and match the
/// model.
fn expect_path<C: Counting>(
    st: &State,
    m: &mut DMap<C>,
    model: &mut DModel,
    from: u32,
    to: u32,
    want: usize,
) where
    DMap<C>: Stats<DKey, DVal>,
{
    let before = rekey_paths();
    let allocs = st.allocs.get();
    let nodes = m.node_usage();
    let res = rescore_d(m, from, to, &Cell::new(false));
    rekey_model(model, from, to, res);
    let mut p = [0; 4];
    p[want] = 1;
    assert_eq!(paths_since(before), p, "{from} -> {to}");
    assert_eq!(st.allocs.get(), allocs, "{from} -> {to} allocated");
    if want < 2 {
        let now = m.node_usage();
        assert_eq!((now.leaves, now.internals), (nodes.leaves, nodes.internals));
    }
    assert_clean(st, m, model);
}

/// Each fast case on purpose: internal and leaf in place, tree ends, a
/// shift up and down, a descent into the same leaf, a room move, and a
/// single-leaf (small tier) root.
fn rekey_fast_cases<C: Counting>()
where
    DMap<C>: Stats<DKey, DVal>,
{
    let (st, mut m, mut model) = spaced_map_in::<C>(60, 0, 0);
    assert!(m.raw_parts().1 >= 1);
    // Internal key, in place (keys are 8 apart).
    let (_, root) = dleaves(&m);
    expect_path(&st, &mut m, &mut model, root[0], root[0] + 3, 0);
    // Tree ends.
    let (min, max) = (
        model.keys().next().unwrap().k,
        model.keys().next_back().unwrap().k,
    );
    expect_path(&st, &mut m, &mut model, max, max + 1000, 0);
    expect_path(&st, &mut m, &mut model, min, 1, 0);
    // A leaf with at least 4 keys: shift up and down by one neighbour, then
    // across it (found by the descent).
    let (leaves, _) = dleaves(&m);
    let l = leaves
        .iter()
        .find(|l| l.len() >= 4)
        .expect("a leaf of 4")
        .clone();
    expect_path(&st, &mut m, &mut model, l[0], l[1] + 1, 1);
    let (leaves, _) = dleaves(&m);
    let l = leaves
        .iter()
        .find(|x| x.contains(&(l[1] + 1)))
        .unwrap()
        .clone();
    let i = l.iter().position(|&k| k == l[1]).unwrap();
    expect_path(&st, &mut m, &mut model, l[i], l[i - 1] - 1, 1);
    let (leaves, _) = dleaves(&m);
    let l = leaves.iter().find(|l| l.len() >= 4).unwrap().clone();
    expect_path(&st, &mut m, &mut model, l[0], l[3] - 1, 1);
    // Room: from a leaf into another leaf that has room, placed after its
    // first key (so not next to the old slot).
    let (leaves, _) = dleaves(&m);
    let t = leaves
        .iter()
        .position(|l| l.len() < Plan::<DKey, DVal, C>::L_CAP && l.len() >= 2)
        .expect("a leaf with room");
    let s = if t == 0 { leaves.len() - 1 } else { 0 };
    let src = leaves[s].clone();
    expect_path(
        &st,
        &mut m,
        &mut model,
        src[src.len() / 2],
        leaves[t][0] + 1,
        2,
    );
    drop((m, model));
    assert_eq!(st.live.get(), 0);

    // A single small root leaf: in place and shifts.
    let (st, mut m, mut model) = spaced_map_in::<C>(3, 0, 0);
    assert_eq!(m.raw_parts().1, 0);
    expect_path(&st, &mut m, &mut model, 108, 109, 0);
    expect_path(&st, &mut m, &mut model, 100, 110, 1);
    expect_path(&st, &mut m, &mut model, 116, 50, 1);
    drop((m, model));
    assert_eq!((st.live.get(), live_objs()), (0, 0));
}

#[test]
fn miri_rekey_fast_cases() {
    rekey_fast_cases::<Plain>();
}

#[test]
fn miri_counted_rekey_fast_cases() {
    rekey_fast_cases::<Counted>();
}

/// One comparison-counting step shared by `Ord` (`DKey`'s fuse) and the
/// test's `new_cmp`.
fn fuse_tick() {
    CMP_FUSE.with(|f| match f.get() {
        Some(0) => {
            f.set(None);
            panic!("cmp fuse");
        }
        Some(n) => f.set(Some(n - 1)),
        None => {}
    });
}

/// Panic injection at every comparison (`Ord` and `new_cmp`, before and
/// after `f`) and in `f`, for re-keys of each shape, with and without a
/// reservation in force: the map stays valid with exact counts, the old
/// entry is back if `f` had not run and gone if it had, every key and value
/// is dropped exactly once, and spares are exact. Returns how many
/// injections fired after `f` (in the fast paths' `Ord` confirmation or
/// later).
#[allow(clippy::result_large_err)] // `DKey` is 128 B on purpose
fn rekey_fast_panics<C: Counting>(n: u32, reserve: bool, step: usize) -> usize
where
    DMap<C>: Stats<DKey, DVal>,
{
    let (_, proto, _) = spaced_map_in::<C>(n, 0, 0);
    let keys: Vec<u32> = proto.iter().map(|(k, _)| k.k).collect();
    drop(proto);
    let mut after_f = 0;
    let mut rng = adv_rng(u64::from(n));
    let cases: Vec<(u32, u32)> = (0..keys.len())
        .step_by(step)
        .map(|r| (keys[r], rekey_target(&keys, r, &mut rng)))
        .collect();
    for (from, to) in cases {
        for fuse in 0.. {
            let (st, mut m, mut model) = spaced_map_in::<C>(n, 0, 0);
            if reserve {
                m.try_reserve(2).unwrap();
            }
            let called = Cell::new(false);
            CMP_FUSE.with(|f| f.set(Some(fuse)));
            let r = catch_unwind(AssertUnwindSafe(|| {
                m.try_replace_key(
                    &DKey::mk(from),
                    |k| {
                        fuse_tick();
                        to.cmp(&k.k)
                    },
                    |_, v| {
                        called.set(true);
                        (DKey::mk(to), v)
                    },
                )
            }));
            let fired = CMP_FUSE.with(|f| f.replace(None)).is_none();
            match r {
                Ok(res) => {
                    assert!(!fired, "{from} -> {to}: fuse {fuse} fired without a panic");
                    rekey_model(&mut model, from, to, res);
                }
                Err(_) => {
                    assert!(fired);
                    if called.get() {
                        after_f += 1;
                        model.remove(&DKey::mk(from));
                    }
                }
            }
            check(&m);
            assert_same(&m, &model);
            m.check_stats(&model);
            let u = m.node_usage();
            let pool = usize::from(m.reserve_armed());
            assert_eq!(
                st.live.get(),
                u.leaves
                    + u.internals
                    + u.spare_leaves
                    + u.spare_internals
                    + u.spare_root_blocks
                    + pool,
                "{from} -> {to}: fuse {fuse}: node leak"
            );
            assert_eq!(live_objs(), 2 * (m.len() + model.len()));
            let done = !fired;
            drop((m, model));
            assert_eq!(st.live.get(), 0);
            assert_eq!(live_objs(), 0);
            if done {
                break;
            }
        }
        // `f` itself panics, holding the old pair and a new key.
        let (st, mut m, mut model) = spaced_map_in::<C>(n, 0, 0);
        if reserve {
            m.try_reserve(2).unwrap();
        }
        let r = catch_unwind(AssertUnwindSafe(|| {
            m.try_replace_key(
                &DKey::mk(from),
                |k| to.cmp(&k.k),
                |k, v| {
                    let _held = (k, v, DKey::mk(to));
                    panic!("f")
                },
            )
        }));
        assert!(r.is_err());
        model.remove(&DKey::mk(from));
        check(&m);
        assert_same(&m, &model);
        m.check_stats(&model);
        assert_eq!(live_objs(), 2 * (m.len() + model.len()));
        drop((m, model));
        assert_eq!((st.live.get(), live_objs()), (0, 0));
    }
    after_f
}

/// `(n, step)` runs of [`rekey_fast_panics`]: the Miri-sized one (every
/// third key of 8), or every key of 8, 60 and 200.
fn rekey_panic_runs(small: bool) -> &'static [(u32, usize)] {
    if small {
        &[(8, 3)]
    } else {
        &[(8, 1), (60, 1), (200, 1)]
    }
}

#[test]
fn miri_rekey_fast_panics() {
    small_then_full(|small| {
        for &(n, step) in rekey_panic_runs(small) {
            assert!(rekey_fast_panics::<Plain>(n, false, step) > 0);
            assert!(rekey_fast_panics::<Plain>(n, true, step) > 0);
        }
    });
}

#[test]
fn miri_counted_rekey_fast_panics() {
    small_then_full(|small| {
        for &(n, step) in rekey_panic_runs(small) {
            assert!(rekey_fast_panics::<Counted>(n, false, step) > 0);
            assert!(rekey_fast_panics::<Counted>(n, true, step) > 0);
        }
    });
}

/// `try_reserve(n)`, then `n` re-keys of every shape (fast and slow paths
/// mixed) under a zero allocation budget: all succeed, and the fast paths
/// take no spare.
fn rekey_reserved<C: Counting>(sizes: &[u32], n_ops: usize) -> [usize; 4]
where
    DMap<C>: Stats<DKey, DVal>,
{
    let before = rekey_paths();
    for &n in sizes {
        for seed in 0..4u64 {
            let (st, mut m, mut model) = spaced_map_in::<C>(n, 2, seed + 7);
            let mut rng = adv_rng(seed * 31 + u64::from(n));
            m.try_reserve(n_ops).unwrap();
            let allocs = st.allocs.get();
            st.budget.set(Some(0));
            for _ in 0..n_ops {
                let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
                let r = (rng() % keys.len() as u64) as usize;
                let to = rekey_target(&keys, r, &mut rng);
                let spares = spares_of(&m);
                let p0 = rekey_paths();
                let res = rescore_d(&mut m, keys[r], to, &Cell::new(false));
                assert!(
                    res.is_ok(),
                    "{} -> {to}: refused under the reservation",
                    keys[r]
                );
                let (now, path) = (spares_of(&m), paths_since(p0));
                if path[3] == 0 && path[2] == 0 {
                    // In place or shift: no spare taken or given.
                    assert_eq!(now, spares);
                } else if path[2] == 1 {
                    // Room: no spare taken; a merge may give a node back.
                    assert!(
                        now.0 >= spares.0 && now.1 >= spares.1 && now.2 >= spares.2,
                        "room took a spare: {spares:?} -> {now:?}"
                    );
                }
                rekey_model(&mut model, keys[r], to, res);
            }
            st.budget.set(None);
            assert_eq!(st.allocs.get(), allocs);
            check(&m);
            assert_same(&m, &model);
            m.check_stats(&model);
            m.release_reserve();
            assert_clean(&st, &m, &model);
            drop((m, model));
            assert_eq!(st.live.get(), 0);
        }
    }
    paths_since(before)
}

#[test]
fn miri_rekey_fast_under_reserve() {
    small_then_full(|small| {
        let runs: &[(&[u32], usize)] = if small {
            &[(&[5, 40], 12)]
        } else {
            &[(&[5, 40], 150), (&[100, 800], 150)]
        };
        for &(s, n_ops) in runs {
            let p = rekey_reserved::<Plain>(s, n_ops);
            assert!(
                p[0] + p[1] + p[2] > 0 && p[3] > 0,
                "fast and slow mixed: {p:?}"
            );
            let p = rekey_reserved::<Counted>(s, n_ops);
            assert!(
                p[0] + p[1] + p[2] > 0 && p[3] > 0,
                "fast and slow mixed: {p:?}"
            );
        }
    });
}

/// A 128 B key whose `Ord` refuses a retired copy: `f` marks the old key
/// dead and keeps it alive, so an `Ord` call on the vacated slot's leftover
/// bits panics (natively too) instead of reading them unnoticed.
struct PKey {
    k: u32,
    dead: Rc<Cell<bool>>,
    _pad: [u64; 14],
}

impl PKey {
    fn mk(k: u32) -> Self {
        Self {
            k,
            dead: Rc::new(Cell::new(false)),
            _pad: [0; 14],
        }
    }
}
impl Debug for PKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "P{}", self.k)
    }
}
impl PartialEq for PKey {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for PKey {}
impl PartialOrd for PKey {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for PKey {
    fn cmp(&self, o: &Self) -> Ordering {
        assert!(
            !self.dead.get() && !o.dead.get(),
            "compared the vacated slot"
        );
        self.k.cmp(&o.k)
    }
}

/// A `new_cmp` whose first two calls lie (both say "below") while its
/// descent is honest, for a move into the gap right after the old key: the
/// descent lands next to the vacated slot, which the fast path must leave to
/// the slow path instead of comparing the new key against the slot's bits.
/// Every key is tried, so leaf slot 0 (probes miss, the descent ends in the
/// same leaf) and internal slots (the descent ends in the successor's leaf)
/// are both covered.
fn rekey_lying_probes_next_to_old<C: Counting>() {
    let n = 40u32;
    let spaced = |j: u32| 100 + 8 * j;
    for i in 0..n {
        let (st, a) = test_alloc();
        let mut m = BTreeMap::<PKey, u32, _, C>::new_in(a);
        for j in 0..n {
            m.insert(PKey::mk(spaced(j)), j).unwrap();
        }
        assert!(m.raw_parts().1 >= 1);
        let (from, to) = (spaced(i), spaced(i) + 1);
        let calls = Cell::new(0u32);
        let grave = RefCell::new(Vec::new());
        let r = m.try_replace_key(
            &PKey::mk(from),
            |k| {
                calls.set(calls.get() + 1);
                if calls.get() <= 2 && grave.borrow().is_empty() {
                    Ordering::Less
                } else {
                    to.cmp(&k.k)
                }
            },
            |old, v| {
                old.dead.set(true);
                grave.borrow_mut().push(old);
                (PKey::mk(to), v)
            },
        );
        assert_eq!(r, Ok(Some(None)), "{from} -> {to}");
        check(&m);
        assert_eq!(m.len(), n as usize);
        let got: Vec<(u32, u32)> = m.iter().map(|(k, &v)| (k.k, v)).collect();
        let want: Vec<(u32, u32)> = (0..n)
            .map(|j| (if j == i { to } else { spaced(j) }, j))
            .collect();
        assert_eq!(got, want);
        drop(m);
        drop(grave);
        assert_eq!(st.live.get(), 0);
    }
}

#[test]
fn miri_rekey_lying_probes_next_to_old() {
    rekey_lying_probes_next_to_old::<Plain>();
}

#[test]
fn miri_counted_rekey_lying_probes_next_to_old() {
    rekey_lying_probes_next_to_old::<Counted>();
}

/// A lying `new_cmp` on every fast path. `new_cmp` steers the plan to a
/// target of each shape: one neighbour up or down (the probe shifts), the
/// same key (in place), or any shape of [`rekey_target`] (the same gap, a
/// few neighbours, another leaf, past the tree ends). Then `f` returns a
/// key that `Ord` places elsewhere: just past the planned upper or lower
/// neighbour, or anywhere. The `Ord` confirmation has to catch each one and
/// land the key where `Ord` says. Dropping either neighbour of any fast
/// target from the plan fails this test.
fn rekey_fast_lying_confirm<C: Counting>(n: u32, ops: usize) -> [usize; 4]
where
    DMap<C>: Stats<DKey, DVal>,
{
    let before = rekey_paths();
    for seed in 0..2u64 {
        let (st, mut m, mut model) = spaced_map_in::<C>(n, 2, seed + 3);
        let mut rng = adv_rng(u64::from(n) * 7 + seed);
        for op in 0..ops {
            let keys: Vec<u32> = model.keys().map(|k| k.k).collect();
            let r = (rng() % keys.len() as u64) as usize;
            let from = keys[r];
            // Every (shape, real) pair in turn, not left to the generator.
            let lie = match op % 4 {
                0 => keys.get(r + 1).map_or(from + 1, |&x| x + 1),
                1 if r > 0 => keys[r - 1].saturating_sub(1),
                2 => from,
                _ => rekey_target(&keys, r, &mut rng),
            };
            // The planned neighbours of `lie` (the old key is out).
            let above = keys.iter().copied().find(|&k| k > lie && k != from);
            let below = keys.iter().rev().copied().find(|&k| k < lie && k != from);
            let real = match (op / 4) % 4 {
                0 => above.map_or(lie + 1, |k| k + 1),
                1 => below.map_or(lie / 2, |k| k.saturating_sub(1)),
                2 => (rng() % u64::from(keys[keys.len() - 1] + 50)) as u32,
                // Honest, so that every path is also taken.
                _ => lie,
            };
            let res = m.replace_key_impl(
                &DKey::mk(from),
                |k| lie.cmp(&k.k),
                |_, v| (DKey::mk(real), v),
                false,
            );
            rekey_model(&mut model, from, real, res);
            assert_clean(&st, &m, &model);
        }
        drop((m, model));
        assert_eq!(st.live.get(), 0);
    }
    assert_eq!(live_objs(), 0);
    paths_since(before)
}

#[test]
fn miri_rekey_fast_lying_confirm() {
    small_then_full(|small| {
        let runs: &[(u32, usize)] = if small {
            &[(24, 16)]
        } else {
            &[(40, 320), (300, 320)]
        };
        for &(n, ops) in runs {
            let p = rekey_fast_lying_confirm::<Plain>(n, ops);
            assert!(p.iter().all(|&c| c > 0), "every path taken: {p:?}");
            let p = rekey_fast_lying_confirm::<Counted>(n, ops);
            assert!(p.iter().all(|&c| c > 0), "every path taken: {p:?}");
        }
    });
}
