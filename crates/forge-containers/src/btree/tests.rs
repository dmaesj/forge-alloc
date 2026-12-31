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
use core::ptr::NonNull;
use std::collections::BTreeMap as StdMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

use forge_alloc_core::{AllocError, Allocator, Deallocator, MoveStable, NonZeroLayout};

use super::node::{NodePtr, Plan, Slots};
use super::{BTreeMap, BTreeSet, Counting, Entry, Plain};

// ------------------------------------------------------------ test allocator

#[derive(Default)]
struct State {
    live: Cell<usize>,
    allocs: Cell<usize>,
    /// `Some(n)`: allow `n` more allocations, then refuse.
    budget: Cell<Option<usize>>,
    /// Drops of `TestAlloc` handles (the test keeps the `Rc<State>`, not a
    /// handle, so only the tree's handle counts).
    handle_drops: Cell<usize>,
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
        // SAFETY: allocated below with the same layout.
        unsafe { std::alloc::dealloc(ptr.as_ptr(), layout.to_layout()) }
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
        // SAFETY: non-zero size.
        let p = NonNull::new(unsafe { std::alloc::alloc(layout.to_layout()) }).ok_or(AllocError)?;
        self.0.allocs.set(self.0.allocs.get() + 1);
        self.0.live.set(self.0.live.get() + 1);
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
        let n = check_node::<K, V, C>(root, height, true, &mut prev);
        assert_eq!(n, m.len(), "I11");
    }
}

unsafe fn check_node<'a, K: Ord + Debug, V, C: Counting>(
    n: NodePtr,
    h: usize,
    is_root: bool,
    prev: &mut Option<&'a K>,
) -> usize {
    // SAFETY: caller: live node of a live tree.
    unsafe {
        let len = S::<K, V>::len(n);
        let cap = S::<K, V>::cap(n);
        assert!(len <= cap, "I3");
        if h == 0 {
            assert_eq!(cap, Plan::<K, V, C>::L_CAP, "I7");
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
            assert!(len >= min, "I6: len {len} < min {min} at height {h}");
        }
        let mut count = len;
        for i in 0..=len {
            if h > 0 {
                let child = S::<K, V>::edge(n, i);
                assert_eq!(S::<K, V>::parent(child), Some(n), "I4 parent");
                assert_eq!(S::<K, V>::parent_idx(child), i, "I4 parent_idx");
                count += check_node::<K, V, C>(child, h - 1, false, prev);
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
        unsafe { fp_node::<K, V>(root, height, &mut fp) };
    }
    fp
}

unsafe fn fp_node<K: Clone, V: Clone>(n: NodePtr, h: usize, fp: &mut Fingerprint<K, V>) {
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
                fp_node::<K, V>(S::<K, V>::edge(n, i), h - 1, fp);
            }
        }
    }
}

fn assert_same<K: MakeKey, V: Debug + PartialEq, A: Allocator, C: Counting>(
    m: &BTreeMap<K, V, A, C>,
    model: &StdMap<K, V>,
) {
    assert_eq!(m.len(), model.len());
    assert!(m.walk().eq(model.iter()), "contents differ from the model");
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
    assert_eq!(size_of::<BTreeMap<u64, u64>>(), 3 * size_of::<usize>());
    assert_eq!(size_of::<BTreeSet<[u8; 40]>>(), 3 * size_of::<usize>());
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
            assert!(Slots::<K, V>::internal_size(i_cap + 1) > span_class(int));
            if l_cap > super::node::MIN_CAP {
                assert_eq!(span_class(leaf), 512);
            }
            if i_cap > super::node::MIN_CAP {
                assert_eq!(span_class(int), 512);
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

fn zst_deep<K: Ord + Debug>(mk: impl Fn() -> K) {
    assert_eq!(core::mem::size_of::<K>(), 0);
    ZDROPS.with(|d| d.set(0));
    let n = if cfg!(miri) { 150 } else { 3000 };
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, (), _>::new_in(a);
    for i in 0..n {
        assert_eq!(m.insert(mk(), ()).ok(), Some(None));
        if i % 16 == 0 {
            check(&m);
        }
    }
    check(&m);
    assert_eq!(m.len(), n);
    assert!(m.raw_parts().1 >= 2, "ZST tree did not get deep");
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
    zst_deep(|| ZLess::<false>);
    zst_deep(|| Z64(ZLess));
}

#[repr(align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct A64(u32);

fn over_aligned<K: MakeKey, V: Debug + PartialEq>(mkv: impl Fn(u32) -> V, keys: u32) {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, V, _>::new_in(a);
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
    assert!(m.walk().all(|(k, v)| aligned(k, v)));
    for i in (0..n).step_by(2) {
        assert_eq!(m.remove(&K::mk(i)), Some(mkv(i)));
        model.remove(&K::mk(i));
    }
    check(&m);
    assert!(m.walk().map(|(k, _)| k).eq(model.keys()));
    assert!(m.walk().all(|(k, v)| aligned(k, v)));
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
    over_aligned::<A64, u8>(|k| k as u8, 200);
    over_aligned::<u8, A64>(A64, 200);
    over_aligned::<u32, A64>(A64, 400);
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
}

fn apply<K: MakeKey, A: Allocator>(
    m: &mut BTreeMap<K, u64, A>,
    model: &mut StdMap<K, u64>,
    op: &Op,
) {
    match *op {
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
    }
}

fn run_model<K: MakeKey>(ops: &[Op]) {
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, u64, _>::new_in(a);
    let mut model = StdMap::new();
    for op in ops {
        apply(&mut m, &mut model, op);
        check(&m);
        assert_same(&m, &model);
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
            match r % 20 {
                0..=7 => Op::Insert(k, r),
                8..=12 => Op::Remove(k),
                13 => Op::Get(k),
                14 => Op::GetMut(k, r),
                15 => Op::PopFirst,
                16 => Op::PopLast,
                17 => Op::OrInsert(k, r),
                18 => Op::OrInsertWith(k, r),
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
    let (st, a) = test_alloc();
    let mut m = BTreeMap::<K, u64, _>::new_in(a);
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
    let size = if cfg!(miri) { 30 } else { 200 };
    type FusedOp = Box<dyn Fn(&mut BTreeMap<Fused, u64, TestAlloc>)>;
    let ops: Vec<FusedOp> = vec![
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
            let mut m = BTreeMap::<Fused, u64, _>::new_in(a);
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
