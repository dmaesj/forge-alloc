#![no_main]
//! Fuzz target: differential test of `forge_containers::BTreeMap` against
//! `std::collections::BTreeMap`, for both counting types (`Plain`,
//! `Counted`) and two key sizes (`u16`, and a 128-byte key whose nodes hold
//! few elements so trees get deep fast), over a fault-injecting allocator.
//!
//! Every mutating op may run with an allocation budget (the next `n`
//! allocations succeed, then every one fails). Invariants:
//! - contents (forward and reverse), `len`, first / last match the model
//!   after every op while the map is small, after every failed op, and
//!   every 8 ops otherwise;
//! - an `Err` happens only if the allocator actually refused something
//!   during the op, never for an op documented as infallible in that state
//!   (an insert over an existing key, a `try_replace_key` whose new key
//!   stays between the old key's neighbours, an insertion covered by
//!   `try_reserve`), and leaves the map equal to the model;
//! - `heap_bytes` (plus a live guard's `reserved_bytes`) equals the bytes
//!   the allocator holds; the allocator checks every free's layout and
//!   catches double / foreign frees; nothing leaks at the end;
//! - values are drop-tracked: live `Val`s always equal the model's length,
//!   so a double drop or a leaked value is caught;
//! - `range` / `drain_range` / `count_range` with every bound combination,
//!   reversed and `(Excluded(x), Excluded(x))` included (documented as
//!   empty, never a panic);
//! - Counted: `rank`, `index_of`, `nth`, `count_range`, `range_by_index`,
//!   `drain_range_by_index` against the model.

use arbitrary::Arbitrary;
use core::ops::Bound;
use core::ptr::NonNull;
use forge_alloc::{AllocError, Allocator, Deallocator, MoveStable, NonZeroLayout};
use forge_containers::btree::{Counted, Counting, Plain};
use forge_containers::BTreeMap;
use libfuzzer_sys::fuzz_target;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap as Std, HashMap};
use std::fmt::Debug;
use std::rc::Rc;

const MAX_OPS: usize = 512;

// ------------------------------------------------------------ allocator

#[derive(Default)]
struct St {
    bytes: Cell<usize>,
    blocks: RefCell<HashMap<usize, NonZeroLayout>>,
    budget: Cell<Option<usize>>,
    refused: Cell<usize>,
}

#[derive(Clone)]
struct FA(Rc<St>);

// SAFETY: forwards to the global allocator with the identical layout
// (checked against the recorded one).
unsafe impl Deallocator for FA {
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: NonZeroLayout) {
        let rec = self.0.blocks.borrow_mut().remove(&ptr.as_ptr().addr());
        match rec {
            Some(l) if l == layout => {}
            Some(l) => panic!("free of {ptr:p} with layout {layout:?}, allocated as {l:?}"),
            None => panic!("free of {ptr:p} that is not live (double or foreign free)"),
        }
        self.0.bytes.set(self.0.bytes.get() - layout.size().get());
        unsafe { std::alloc::dealloc(ptr.as_ptr(), layout.to_layout()) }
    }
}

// SAFETY: blocks come from the global allocator; distinct while live.
unsafe impl Allocator for FA {
    fn allocate(&self, layout: NonZeroLayout) -> Result<NonNull<[u8]>, AllocError> {
        if let Some(b) = self.0.budget.get() {
            if b == 0 {
                self.0.refused.set(self.0.refused.get() + 1);
                return Err(AllocError);
            }
            self.0.budget.set(Some(b - 1));
        }
        let p = NonNull::new(unsafe { std::alloc::alloc(layout.to_layout()) }).ok_or(AllocError)?;
        // Garbage, so a read of an uninitialised slot is not silently 0.
        unsafe { p.as_ptr().write_bytes(0xA5, layout.size().get()) };
        self.0.blocks.borrow_mut().insert(p.as_ptr().addr(), layout);
        self.0.bytes.set(self.0.bytes.get() + layout.size().get());
        Ok(NonNull::slice_from_raw_parts(p, layout.size().get()))
    }
}

// SAFETY: the memory is global-heap memory, not inside the handle.
unsafe impl MoveStable for FA {}

// ------------------------------------------------------------ values, keys

thread_local! {
    static LIVE_VALS: Cell<isize> = const { Cell::new(0) };
}

fn live_vals() -> isize {
    LIVE_VALS.with(Cell::get)
}

#[derive(Debug, PartialEq, Eq)]
struct Val(u32);
impl Val {
    fn new(v: u32) -> Self {
        LIVE_VALS.with(|c| c.set(c.get() + 1));
        Val(v)
    }
}
impl Clone for Val {
    fn clone(&self) -> Self {
        Val::new(self.0)
    }
}
impl Drop for Val {
    fn drop(&mut self) {
        LIVE_VALS.with(|c| c.set(c.get() - 1));
    }
}

trait Key: Ord + Clone + Debug {
    fn mk(k: u16) -> Self;
    fn id(&self) -> u16;
}
impl Key for u16 {
    fn mk(k: u16) -> Self {
        k
    }
    fn id(&self) -> u16 {
        *self
    }
}
/// 128 bytes: few elements per node, so trees get deep with few keys.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Big(u16, [u64; 15]);
impl Key for Big {
    fn mk(k: u16) -> Self {
        Big(k, [u64::from(k); 15])
    }
    fn id(&self) -> u16 {
        self.0
    }
}

// ------------------------------------------------------------ input

#[derive(Arbitrary, Debug, Clone, Copy)]
enum B {
    Inc(u16),
    Exc(u16),
    Unb,
}

/// How `try_replace_key` moves a key: by a small step (the neighbour fast
/// paths) or to any key (the allocating slow path).
#[derive(Arbitrary, Debug, Clone, Copy)]
enum Delta {
    Small(i8),
    To(u16),
}

#[derive(Arbitrary, Debug)]
enum CountOp {
    Rank(u16),
    IndexOf(u16),
    Nth(u16),
    CountRange(B, B),
    RangeByIndex(u16, u16),
    DrainByIndex(u16, u16, u8, u8),
}

#[derive(Arbitrary, Debug)]
enum Op {
    Insert(u16, u16, u8),
    Remove(u16, u8),
    Get(u16),
    PopFirst(u8),
    PopLast(u8),
    Range(B, B, bool),
    Retain(u8, u8, u8),
    DrainRange(B, B, u8, u8),
    ReplaceKey(u16, Delta, u8),
    ReserveInsert { remove: Option<u16>, pop: u8, insert: Option<(u16, u16)>, fault: u8 },
    TryClone(bool, u8),
    TryReserve(u8, u8),
    ReleaseReserve(u8),
    Entry(u16, u16, u8),
    Extend(Vec<u16>, u8),
    /// `try_extend` with ascending keys: leaves split append-style and end
    /// up full, which the allocating re-key and insert paths need.
    FillAscending(u16, u8, u8, u8),
    Clear,
    IterMut(u8),
    Counted(CountOp),
}

#[derive(Arbitrary, Debug)]
struct Input {
    variant: u8,
    key_space: u8,
    ops: Vec<Op>,
}

// ------------------------------------------------------------ harness

type Model = Std<u16, u32>;
type Map<K, C> = BTreeMap<K, Val, FA, C>;

struct Ctx {
    fa: FA,
    space: u32,
    next_val: u32,
    /// Insertions still guaranteed by `try_reserve`.
    covered: usize,
}

impl Ctx {
    fn key(&self, k: u16) -> u16 {
        (u32::from(k) % self.space) as u16
    }
    fn bound<K: Key>(&self, b: B) -> (Bound<K>, Bound<u16>) {
        match b {
            B::Inc(k) => (Bound::Included(K::mk(self.key(k))), Bound::Included(self.key(k))),
            B::Exc(k) => (Bound::Excluded(K::mk(self.key(k))), Bound::Excluded(self.key(k))),
            B::Unb => (Bound::Unbounded, Bound::Unbounded),
        }
    }
    /// Arm the fault budget for one op: `fault < 128` means none, then half
    /// the armed values refuse the first allocation (most ops need only one).
    fn arm(&self, fault: u8) -> usize {
        self.fa.0.budget.set(match fault {
            0..128 => None,
            128..192 => Some(0),
            _ => Some(usize::from(fault % 8)),
        });
        self.fa.0.refused.get()
    }
    fn disarm(&self) {
        self.fa.0.budget.set(None);
    }
    fn refused_since(&self, r0: usize) -> bool {
        self.fa.0.refused.get() > r0
    }
}

fn in_bounds(k: u16, lo: Bound<u16>, hi: Bound<u16>) -> bool {
    let a = match lo {
        Bound::Included(x) => k >= x,
        Bound::Excluded(x) => k > x,
        Bound::Unbounded => true,
    };
    let b = match hi {
        Bound::Included(x) => k <= x,
        Bound::Excluded(x) => k < x,
        Bound::Unbounded => true,
    };
    a && b
}

fn model_range(m: &Model, lo: Bound<u16>, hi: Bound<u16>) -> Vec<(u16, u32)> {
    m.iter().filter(|(k, _)| in_bounds(**k, lo, hi)).map(|(k, v)| (*k, *v)).collect()
}

fn index_range(a: u16, b: u16) -> (Bound<usize>, Bound<usize>) {
    let b2 = |x: u16| match x % 4 {
        0 => Bound::Unbounded,
        1 => Bound::Included(usize::from(x / 4)),
        _ => Bound::Excluded(usize::from(x / 4)),
    };
    (b2(a), b2(b))
}

fn index_slice(len: usize, r: (Bound<usize>, Bound<usize>)) -> core::ops::Range<usize> {
    let s = match r.0 {
        Bound::Included(x) => x,
        Bound::Excluded(x) => x.saturating_add(1),
        Bound::Unbounded => 0,
    }
    .min(len);
    let e = match r.1 {
        Bound::Included(x) => x.saturating_add(1),
        Bound::Excluded(x) => x,
        Bound::Unbounded => len,
    }
    .min(len);
    s..e.max(s)
}

/// Extra checks only a `Counted` tree supports.
trait Cx: Counting + Sized {
    fn full<K: Key>(_m: &Map<K, Self>, _model: &Model) {}
    fn op<K: Key>(_c: &mut Ctx, _m: &mut Map<K, Self>, _model: &mut Model, _op: &CountOp) {}
}
impl Cx for Plain {}
impl Cx for Counted {
    fn full<K: Key>(m: &Map<K, Self>, model: &Model) {
        let n = model.len();
        let stepn = (n / 8).max(1);
        for (i, (k, v)) in model.iter().enumerate().step_by(stepn) {
            let got = m.nth(i).map(|(k, v)| (k.id(), v.0));
            assert_eq!(got, Some((*k, *v)), "nth({i})");
            assert_eq!(m.index_of(&K::mk(*k)), Some(i), "index_of({k})");
        }
        assert!(m.nth(n).is_none());
    }

    fn op<K: Key>(c: &mut Ctx, m: &mut Map<K, Self>, model: &mut Model, op: &CountOp) {
        match *op {
            CountOp::Rank(k) => {
                let k = c.key(k);
                assert_eq!(m.rank(&K::mk(k)), model.range(..k).count(), "rank({k})");
            }
            CountOp::IndexOf(k) => {
                let k = c.key(k);
                let want = model.contains_key(&k).then(|| model.range(..k).count());
                assert_eq!(m.index_of(&K::mk(k)), want, "index_of({k})");
            }
            CountOp::Nth(i) => {
                let i = usize::from(i) % (model.len() + 2);
                let want = model.iter().nth(i).map(|(k, v)| (*k, *v));
                assert_eq!(m.nth(i).map(|(k, v)| (k.id(), v.0)), want, "nth({i})");
            }
            CountOp::CountRange(lo, hi) => {
                let (l, ml) = c.bound::<K>(lo);
                let (h, mh) = c.bound::<K>(hi);
                assert_eq!(m.count_range((l, h)), model_range(model, ml, mh).len(), "count_range");
            }
            CountOp::RangeByIndex(a, b) => {
                let r = index_range(a, b);
                let s = index_slice(model.len(), r);
                let want: Vec<_> = model.iter().skip(s.start).take(s.len()).map(|(k, v)| (*k, *v)).collect();
                let got: Vec<_> = m.range_by_index(r).map(|(k, v)| (k.id(), v.0)).collect();
                assert_eq!(got, want, "range_by_index({r:?})");
            }
            CountOp::DrainByIndex(a, b, take, fault) => {
                let r = index_range(a, b);
                let s = index_slice(model.len(), r);
                let want: Vec<_> = model.iter().skip(s.start).take(s.len()).map(|(k, v)| (*k, *v)).collect();
                let r0 = c.arm(fault);
                let _ = r0;
                {
                    let mut d = m.drain_range_by_index(r);
                    assert_eq!(d.len(), want.len(), "drain_range_by_index len");
                    for w in want.iter().take(usize::from(take)) {
                        let (k, v) = d.next().expect("drain ended early");
                        assert_eq!((k.id(), v.0), *w);
                    }
                }
                c.disarm();
                for (k, _) in want {
                    model.remove(&k);
                }
            }
        }
    }
}

fn full_compare<K: Key, C: Cx>(m: &Map<K, C>, model: &Model) {
    assert_eq!(m.len(), model.len(), "len");
    assert_eq!(m.is_empty(), model.is_empty());
    let got: Vec<_> = m.iter().map(|(k, v)| (k.id(), v.0)).collect();
    let want: Vec<_> = model.iter().map(|(k, v)| (*k, *v)).collect();
    assert_eq!(got, want, "contents");
    let rev: Vec<_> = m.iter().rev().map(|(k, v)| (k.id(), v.0)).collect();
    assert!(rev.iter().eq(want.iter().rev()), "reverse contents");
    assert_eq!(m.first_key_value().map(|(k, v)| (k.id(), v.0)), want.first().copied());
    assert_eq!(m.last_key_value().map(|(k, v)| (k.id(), v.0)), want.last().copied());
    C::full(m, model);
}

fn run<K: Key, C: Cx>(input: &Input) {
    let fa = FA(Rc::new(St::default()));
    let space = [8u32, 64, 512, 65536][usize::from(input.key_space % 4)];
    let mut c = Ctx { fa: fa.clone(), space, next_val: 0, covered: 0 };
    let mut map: Map<K, C> = BTreeMap::new_in(fa.clone());
    let mut model = Model::new();
    let v0 = live_vals();

    for (step, op) in input.ops.iter().take(MAX_OPS).enumerate() {
        let mut failed = false;
        match op {
            &Op::Insert(k, v, fault) => {
                let k = c.key(k);
                let v = u32::from(v);
                let present = model.contains_key(&k);
                let r0 = c.arm(fault);
                let r = map.insert(K::mk(k), Val::new(v));
                c.disarm();
                match r {
                    Ok(old) => {
                        assert_eq!(old.map(|v| v.0), model.insert(k, v), "insert({k}) old value");
                    }
                    Err(e) => {
                        assert!(c.refused_since(r0), "insert failed with no refusal");
                        assert!(!present, "insert over an existing key failed");
                        assert_eq!(c.covered, 0, "insert covered by try_reserve failed");
                        let (ek, ev) = e.into_inner();
                        assert_eq!((ek.id(), ev.0), (k, v), "InsertError hands back the input");
                        failed = true;
                    }
                }
                c.covered = c.covered.saturating_sub(1);
            }
            &Op::Remove(k, fault) => {
                let k = c.key(k);
                c.arm(fault);
                let r = map.remove(&K::mk(k)).map(|v| v.0);
                c.disarm();
                assert_eq!(r, model.remove(&k), "remove({k})");
            }
            &Op::Get(k) => {
                let k = c.key(k);
                let want = model.get(&k).copied();
                assert_eq!(map.get(&K::mk(k)).map(|v| v.0), want, "get({k})");
                assert_eq!(map.contains_key(&K::mk(k)), want.is_some());
                assert_eq!(map.get_key_value(&K::mk(k)).map(|(k, v)| (k.id(), v.0)), want.map(|v| (k, v)));
            }
            &Op::PopFirst(fault) => {
                c.arm(fault);
                let r = map.pop_first().map(|(k, v)| (k.id(), v.0));
                c.disarm();
                assert_eq!(r, model.pop_first(), "pop_first");
            }
            &Op::PopLast(fault) => {
                c.arm(fault);
                let r = map.pop_last().map(|(k, v)| (k.id(), v.0));
                c.disarm();
                assert_eq!(r, model.pop_last(), "pop_last");
            }
            &Op::Range(lo, hi, rev) => {
                let (l, ml) = c.bound::<K>(lo);
                let (h, mh) = c.bound::<K>(hi);
                let want = model_range(&model, ml, mh);
                let it = map.range((l, h));
                let got: Vec<_> = if rev {
                    let mut g: Vec<_> = it.rev().map(|(k, v)| (k.id(), v.0)).collect();
                    g.reverse();
                    g
                } else {
                    it.map(|(k, v)| (k.id(), v.0)).collect()
                };
                assert_eq!(got, want, "range({ml:?}, {mh:?}) rev={rev}");
            }
            &Op::Retain(md, r, fault) => {
                let md = 1 + u16::from(md % 8);
                let r = u16::from(r) % md;
                c.arm(fault);
                map.retain(|k, v| {
                    let keep = k.id() % md != r;
                    if keep {
                        v.0 = v.0.wrapping_add(1);
                    }
                    keep
                });
                c.disarm();
                model.retain(|k, v| {
                    let keep = *k % md != r;
                    if keep {
                        *v = v.wrapping_add(1);
                    }
                    keep
                });
            }
            &Op::DrainRange(lo, hi, take, fault) => {
                let (l, ml) = c.bound::<K>(lo);
                let (h, mh) = c.bound::<K>(hi);
                let want = model_range(&model, ml, mh);
                c.arm(fault);
                {
                    let mut d = map.drain_range((l, h));
                    assert_eq!(d.len(), want.len(), "drain_range len");
                    for w in want.iter().take(usize::from(take)) {
                        let (k, v) = d.next().expect("drain ended early");
                        assert_eq!((k.id(), v.0), *w, "drain_range item");
                    }
                }
                c.disarm();
                for (k, _) in want {
                    model.remove(&k);
                }
            }
            &Op::ReplaceKey(k, d, fault) => {
                let old = c.key(k);
                let new = match d {
                    Delta::Small(d) => (i32::from(old) + i32::from(d)).clamp(0, 65535) as u16,
                    Delta::To(n) => c.key(n),
                };
                let present = model.get(&old).copied();
                let pred = model.range(..old).next_back().map(|(k, _)| *k);
                let succ = model
                    .range((Bound::Excluded(old), Bound::Unbounded))
                    .next()
                    .map(|(k, _)| *k);
                let between = new == old
                    || (pred.is_none_or(|p| p < new) && succ.is_none_or(|s| new < s));
                let newk = K::mk(new);
                let r0 = c.arm(fault);
                let ran = Cell::new(false);
                let r = map.try_replace_key(
                    &K::mk(old),
                    |s: &K| newk.cmp(s),
                    |_, v| {
                        ran.set(true);
                        (K::mk(new), Val::new(v.0 ^ 0x55))
                    },
                );
                c.disarm();
                match (present, r) {
                    (None, Ok(None)) => assert!(!ran.get(), "f ran for an absent key"),
                    (None, r) => panic!("replace_key of absent {old}: {r:?}"),
                    (Some(_), Ok(None)) => panic!("replace_key lost present key {old}"),
                    (Some(v), Ok(Some(displaced))) => {
                        model.remove(&old);
                        let prev = model.insert(new, v ^ 0x55);
                        if new == old {
                            assert_eq!(displaced.map(|v| v.0), None);
                        } else {
                            assert_eq!(displaced.map(|v| v.0), prev, "displaced value");
                        }
                    }
                    (Some(_), Err(e)) => {
                        assert!(e.value().is_none(), "InsertError(Some) with a lawful new_cmp");
                        assert!(!ran.get(), "f ran on a failed replace_key");
                        assert!(c.refused_since(r0), "replace_key failed with no refusal");
                        assert!(!between, "replace_key within the neighbours failed ({old}->{new})");
                        assert_eq!(c.covered, 0, "replace_key covered by try_reserve failed");
                        failed = true;
                    }
                }
                if present.is_some() {
                    c.covered = c.covered.saturating_sub(1);
                }
            }
            Op::ReserveInsert { remove, pop, insert, fault } => {
                let r0 = c.arm(*fault);
                match map.try_reserve_insert() {
                    Err(_) => {
                        assert!(c.refused_since(r0), "try_reserve_insert failed with no refusal");
                        failed = true;
                    }
                    Ok(mut g) => {
                        let held = g.map().heap_bytes(|l| l.size().get())
                            + g.reserved_bytes(|l| l.size().get());
                        assert_eq!(held, c.fa.0.bytes.get(), "map + guard bytes != allocator bytes");
                        if let Some(k) = *remove {
                            let k = c.key(k);
                            assert_eq!(g.remove(&K::mk(k)).map(|v| v.0), model.remove(&k), "guard remove");
                        }
                        match pop % 3 {
                            1 => assert_eq!(g.pop_first().map(|(k, v)| (k.id(), v.0)), model.pop_first()),
                            2 => assert_eq!(g.pop_last().map(|(k, v)| (k.id(), v.0)), model.pop_last()),
                            _ => {}
                        }
                        if let Some((k, v)) = *insert {
                            let k = c.key(k);
                            let v = u32::from(v);
                            let old = g.insert(K::mk(k), Val::new(v)).map(|v| v.0);
                            assert_eq!(old, model.insert(k, v), "guard insert old value");
                            c.covered = c.covered.saturating_sub(1);
                        }
                    }
                }
                c.disarm();
            }
            &Op::TryClone(swap, fault) => {
                let (b0, v_before) = (c.fa.0.bytes.get(), live_vals());
                let r0 = c.arm(fault);
                let r = map.try_clone();
                c.disarm();
                match r {
                    Err(_) => {
                        assert!(c.refused_since(r0), "try_clone failed with no refusal");
                        assert_eq!(c.fa.0.bytes.get(), b0, "failed try_clone leaked nodes");
                        assert_eq!(live_vals(), v_before, "failed try_clone leaked values");
                        failed = true;
                    }
                    Ok(cl) => {
                        full_compare(&cl, &model);
                        assert_eq!(
                            cl.heap_bytes(|l| l.size().get()),
                            c.fa.0.bytes.get() - b0,
                            "clone heap_bytes"
                        );
                        if swap {
                            map = cl;
                            c.covered = 0;
                        }
                    }
                }
            }
            &Op::TryReserve(n, fault) => {
                let n = usize::from(n % 16);
                let r0 = c.arm(fault);
                let r = map.try_reserve(n);
                c.disarm();
                match r {
                    Ok(()) => c.covered = c.covered.max(n),
                    Err(_) => {
                        assert!(c.refused_since(r0), "try_reserve failed with no refusal");
                        failed = true;
                    }
                }
            }
            &Op::ReleaseReserve(fault) => {
                c.arm(fault);
                map.release_reserve();
                c.disarm();
                c.covered = 0;
                assert_eq!(map.node_usage().spare_leaves, 0);
            }
            &Op::Entry(k, v, fault) => {
                let k = c.key(k);
                let v = u32::from(v);
                let present = model.contains_key(&k);
                let r0 = c.arm(fault);
                let r = map.entry(K::mk(k)).or_insert(Val::new(v)).map(|r| r.0);
                c.disarm();
                match r {
                    Ok(got) => {
                        let want = *model.entry(k).or_insert(v);
                        assert_eq!(got, want, "entry({k}).or_insert");
                    }
                    Err(_) => {
                        assert!(c.refused_since(r0), "or_insert failed with no refusal");
                        assert!(!present, "or_insert on a present key failed");
                        assert_eq!(c.covered, 0, "or_insert covered by try_reserve failed");
                        failed = true;
                    }
                }
                c.covered = c.covered.saturating_sub(1);
            }
            Op::Extend(..) | Op::FillAscending(..) => {
                let (keys, fault): (Vec<u16>, u8) = match op {
                    Op::Extend(keys, fault) => (keys.clone(), *fault),
                    Op::FillAscending(start, n, step, fault) => (
                        (0..u16::from(*n))
                            .map(|i| start.wrapping_add(i.wrapping_mul(1 + u16::from(*step % 4))))
                            .collect(),
                        *fault,
                    ),
                    _ => unreachable!(),
                };
                let fault = &fault;
                let pairs: Vec<(u16, u32)> = keys
                    .iter()
                    .take(256)
                    .map(|&k| {
                        c.next_val += 1;
                        (c.key(k), c.next_val)
                    })
                    .collect();
                let covered0 = c.covered;
                let r0 = c.arm(*fault);
                let r = map.try_extend(pairs.iter().map(|&(k, v)| (K::mk(k), Val::new(v))));
                c.disarm();
                let done = match r {
                    Ok(()) => pairs.len(),
                    Err(e) => {
                        let (ek, ev) = e.into_inner();
                        let i = pairs.iter().position(|p| p.1 == ev.0).expect("failing pair");
                        assert_eq!(ek.id(), pairs[i].0);
                        assert!(c.refused_since(r0), "try_extend failed with no refusal");
                        assert!(i >= covered0, "try_extend pair {i} covered by try_reserve failed");
                        assert!(
                            !pairs[..i].iter().any(|p| p.0 == pairs[i].0) && !model.contains_key(&pairs[i].0),
                            "try_extend failed on an existing key"
                        );
                        failed = true;
                        i
                    }
                };
                for &(k, v) in &pairs[..done] {
                    model.insert(k, v);
                }
                c.covered = c.covered.saturating_sub(done + usize::from(done < pairs.len()));
            }
            Op::Clear => {
                map.clear();
                model.clear();
                c.covered = 0;
            }
            &Op::IterMut(a) => {
                let a = u32::from(a);
                for (_, v) in map.iter_mut() {
                    v.0 = v.0.wrapping_add(a);
                }
                for v in model.values_mut() {
                    *v = v.wrapping_add(a);
                }
            }
            Op::Counted(cop) => C::op(&mut c, &mut map, &mut model, cop),
        }
        assert_eq!(live_vals() - v0, model.len() as isize, "live values != model length");
        assert_eq!(map.heap_bytes(|l| l.size().get()), c.fa.0.bytes.get(), "heap_bytes != allocator bytes");
        if failed || model.len() <= 64 || step % 8 == 7 {
            full_compare(&map, &model);
        }
    }
    full_compare(&map, &model);
    drop(map);
    assert_eq!(fa.0.bytes.get(), 0, "bytes leaked after drop");
    assert!(fa.0.blocks.borrow().is_empty(), "blocks leaked after drop");
    assert_eq!(live_vals(), v0, "values leaked or double-dropped");
}

fuzz_target!(|input: Input| {
    match input.variant % 4 {
        0 => run::<u16, Plain>(&input),
        1 => run::<u16, Counted>(&input),
        2 => run::<Big, Plain>(&input),
        _ => run::<Big, Counted>(&input),
    }
});
