//! B-tree report (design BTREE.md §13.7): wall-clock ns/op vs
//! `std::collections::BTreeMap`, memory per element, small-tree churn,
//! ZINCRBY re-score, and tree shape. Prints Markdown tables.
//!
//! `cargo run -p forge-bench --example btree_report --release [-- quick]`
//!
//! Timing: the minimum over repetitions of the mean per operation (each
//! repetition rebuilds its input), so one noisy run does not count. The
//! criterion bench `benches/btree.rs` covers the same workloads for CI.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap as StdMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use forge_alloc::{Allocator, MoveStable};
use forge_alloc::{HeapPages, SpanHeap};
use forge_containers::btree::{BTreeMap, Counted, Counting, Global, Plain};

#[path = "../benches/common/zkey.rs"]
mod zkey;

// ---------------------------------------------------------------- memory

/// System allocator that tracks the bytes currently requested.
struct Tracking;
static LIVE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to `System`, only adding bookkeeping.
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: forwarded with the caller's layout.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            LIVE.fetch_add(l.size(), Ordering::Relaxed);
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: forwarded; `p` came from `alloc` / `realloc` with `l`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        // SAFETY: forwarded with the caller's block, layout and size.
        let q = unsafe { System.realloc(p, l, n) };
        // On failure the old block stays allocated: count nothing.
        if !q.is_null() {
            LIVE.fetch_sub(l.size(), Ordering::Relaxed);
            LIVE.fetch_add(n, Ordering::Relaxed);
        }
        q
    }
}

#[global_allocator]
static GA: Tracking = Tracking;

fn live() -> usize {
    LIVE.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------- maps

trait Bench {
    fn ins(&mut self, k: u64);
    fn get(&self, k: u64) -> bool;
    fn rem(&mut self, k: u64) -> bool;
    fn iter_sum(&self) -> u64;
    fn range100(&self, lo: u64) -> usize;
    fn pop(&mut self) -> bool;
}

/// Benchmark key: `u64`, or the 32 B ZKey shape `[score, id, 0, 0]`.
trait Key: Ord + Copy {
    fn mk(k: u64) -> Self;
}
impl Key for u64 {
    fn mk(k: u64) -> Self {
        k
    }
}
impl Key for [u64; 4] {
    fn mk(k: u64) -> Self {
        [k, !k, 0, 0]
    }
}

impl<K: Key> Bench for StdMap<K, u64> {
    fn ins(&mut self, k: u64) {
        self.insert(K::mk(k), k);
    }
    fn get(&self, k: u64) -> bool {
        self.get(&K::mk(k)).is_some()
    }
    fn rem(&mut self, k: u64) -> bool {
        self.remove(&K::mk(k)).is_some()
    }
    fn iter_sum(&self) -> u64 {
        self.values().sum()
    }
    fn range100(&self, lo: u64) -> usize {
        self.range(K::mk(lo)..).take(100).count()
    }
    fn pop(&mut self) -> bool {
        self.pop_first().is_some()
    }
}

impl<K: Key, A: Allocator, C: Counting> Bench for BTreeMap<K, u64, A, C> {
    fn ins(&mut self, k: u64) {
        self.insert(K::mk(k), k).unwrap();
    }
    fn get(&self, k: u64) -> bool {
        self.get(&K::mk(k)).is_some()
    }
    fn rem(&mut self, k: u64) -> bool {
        self.remove(&K::mk(k)).is_some()
    }
    fn iter_sum(&self) -> u64 {
        self.values().sum()
    }
    fn range100(&self, lo: u64) -> usize {
        self.range(K::mk(lo)..).take(100).count()
    }
    fn pop(&mut self) -> bool {
        self.pop_first().is_some()
    }
}

/// `n` distinct keys `0, 2, 4, ..` in a fixed pseudo-random order.
fn shuffled(n: usize, seed: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (0..n as u64).map(|i| 2 * i).collect();
    let mut x = seed | 1;
    for i in (1..v.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.swap(i, (x % (i as u64 + 1)) as usize);
    }
    v
}

/// Interleaved passes over all implementations.
const PASSES: usize = 4;

fn reps(n: usize) -> usize {
    match n {
        0..=10_000 => 40,
        10_001..=200_000 => 3,
        _ => 1,
    }
}

/// Min over repetitions of ns per op; `run` returns (elapsed ns, ops).
fn time(n: usize, mut run: impl FnMut() -> (u128, usize)) -> f64 {
    (0..reps(n))
        .map(|_| {
            let (ns, ops) = run();
            ns as f64 / ops as f64
        })
        .fold(f64::INFINITY, f64::min)
}

const WORKLOADS: [&str; 8] = [
    "insert random",
    "insert ascending",
    "get hit",
    "get miss",
    "remove random",
    "iter (per elem)",
    "range 100",
    "pop_first",
];

fn suite<M: Bench>(n: usize, make: &dyn Fn() -> M) -> [f64; 8] {
    let keys = shuffled(n, 0x9e37_79b9);
    let probes = shuffled(n, 0x1234_5678);
    let build = |ks: &[u64]| {
        let mut m = make();
        for &k in ks {
            m.ins(k);
        }
        m
    };
    let timed = |f: &mut dyn FnMut()| {
        let t = Instant::now();
        f();
        t.elapsed().as_nanos()
    };
    let mut out = [0.0; 8];
    out[0] = time(n, || {
        let mut m = make();
        let ns = timed(&mut || {
            for &k in &keys {
                m.ins(k);
            }
        });
        black_box(&m);
        (ns, n)
    });
    let asc: Vec<u64> = (0..n as u64).map(|i| 2 * i).collect();
    out[1] = time(n, || {
        let mut m = make();
        let ns = timed(&mut || {
            for &k in &asc {
                m.ins(k);
            }
        });
        black_box(&m);
        (ns, n)
    });
    let m = build(&keys);
    out[2] = time(n, || {
        let mut hits = 0;
        let ns = timed(&mut || {
            for &k in &probes {
                hits += usize::from(m.get(black_box(k)));
            }
        });
        assert_eq!(hits, n);
        (ns, n)
    });
    out[3] = time(n, || {
        let mut hits = 0;
        let ns = timed(&mut || {
            for &k in &probes {
                hits += usize::from(m.get(black_box(k + 1)));
            }
        });
        assert_eq!(hits, 0);
        (ns, n)
    });
    out[5] = time(n, || {
        let mut s = 0;
        let ns = timed(&mut || s = m.iter_sum());
        black_box(s);
        (ns, n)
    });
    let starts: Vec<u64> = probes.iter().take(1000.min(n)).copied().collect();
    out[6] = time(n, || {
        let mut c = 0;
        let ns = timed(&mut || {
            for &k in &starts {
                c += m.range100(black_box(k));
            }
        });
        black_box(c);
        (ns, starts.len())
    });
    drop(m);
    out[4] = time(n, || {
        let mut m = build(&keys);
        let ns = timed(&mut || {
            for &k in &probes {
                m.rem(k);
            }
        });
        (ns, n)
    });
    out[7] = time(n, || {
        let mut m = build(&keys);
        let ns = timed(&mut || while m.pop() {});
        (ns, n)
    });
    out
}

fn new_global<K, C: Counting>() -> BTreeMap<K, u64, Global, C> {
    BTreeMap::default()
}

fn new_in<K, A: Allocator + MoveStable + Clone, C: Counting>(a: &A) -> BTreeMap<K, u64, A, C> {
    BTreeMap::new_in(a.clone())
}

fn main() {
    let quick = std::env::args().any(|a| a == "quick");
    if std::env::args().any(|a| a == "tiers") {
        tiers();
        return;
    }
    let arg = |p: &str| std::env::args().find_map(|a| a.strip_prefix(p).map(String::from));
    if arg("only=").as_deref() == Some("rekey") {
        rescore();
        rekey();
        return;
    }
    if arg("only=").as_deref() == Some("reserve") {
        reserve();
        return;
    }
    let custom: Vec<usize> = arg("sizes=")
        .map(|s| {
            s.split(',')
                .map(|x| x.parse().expect("sizes=N,N"))
                .collect()
        })
        .unwrap_or_default();
    let sizes: &[usize] = if !custom.is_empty() {
        &custom
    } else if quick {
        &[1_000, 100_000]
    } else {
        &[1_000, 100_000, 1_000_000]
    };
    let keys = arg("keys=").unwrap_or_else(|| "both".into());
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);

    if keys != "zkey" {
        timings::<u64>("u64 -> u64", sizes, &heap);
    }
    if keys != "u64" {
        timings::<[u64; 4]>("ZKey (32 B) -> u64", sizes, &heap);
    }
    if arg("only=").as_deref() == Some("timing") {
        return;
    }

    memory(&heap, sizes);
    churn(&heap);
    rescore();
    rekey();
    reserve();
    shape(sizes);
}

fn timings<K: Key>(name: &str, sizes: &[usize], heap: &SpanHeap<&HeapPages>) {
    println!("## ns/op, {name} (min over repetitions and passes)\n");
    for &n in sizes {
        // Implementations interleaved over several passes; the minimum per
        // cell, so machine drift hits every column alike.
        let mut r = [[f64::INFINITY; 8]; 5];
        for _ in 0..PASSES {
            let pass = [
                suite(n, &|| StdMap::<K, u64>::new()),
                suite(n, &new_global::<K, Plain>),
                suite(n, &new_global::<K, Counted>),
                suite(n, &|| new_in::<K, _, Plain>(heap)),
                suite(n, &|| new_in::<K, _, Counted>(heap)),
            ];
            for (acc, p) in r.iter_mut().zip(pass) {
                for (a, b) in acc.iter_mut().zip(p) {
                    *a = a.min(b);
                }
            }
        }
        let [std_, pg, cg, ps, cs] = r;
        println!("### n = {n}\n");
        println!("| workload | std | Plain/Global | Counted/Global | Plain/SpanHeap | Counted/SpanHeap | Plain÷std (Global) | Counted÷Plain (Global) | Counted÷Plain (SpanHeap) |");
        println!("|---|---|---|---|---|---|---|---|---|");
        for (i, w) in WORKLOADS.iter().enumerate() {
            println!(
                "| {w} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} |",
                std_[i],
                pg[i],
                cg[i],
                ps[i],
                cs[i],
                pg[i] / std_[i],
                cg[i] / pg[i],
                cs[i] / ps[i]
            );
        }
        println!();
    }
}

// ---------------------------------------------------------------- memory

fn memory(heap: &SpanHeap<&HeapPages>, sizes: &[usize]) {
    println!("## bytes per element (requested from the allocator; SpanHeap: class bytes)\n");
    println!(
        "| tree | n | order | std | Plain/Global | Counted/Global | Plain/SpanHeap | Plain÷std |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for &n in sizes {
        for (order, keys) in [
            ("random", shuffled(n, 7)),
            ("ascending", (0..n as u64).map(|i| 2 * i).collect()),
        ] {
            let measure = |f: &dyn Fn() -> Box<dyn std::any::Any>| {
                let before = live();
                let m = f();
                let b = live() - before;
                drop(m);
                b as f64 / n as f64
            };
            let std_ = measure(&|| {
                let mut m = StdMap::new();
                for &k in &keys {
                    m.insert(k, k);
                }
                Box::new(m)
            });
            let pg = measure(&|| {
                let mut m = new_global::<u64, Plain>();
                for &k in &keys {
                    m.insert(k, k).unwrap();
                }
                Box::new(m)
            });
            let cg = measure(&|| {
                let mut m = new_global::<u64, Counted>();
                for &k in &keys {
                    m.insert(k, k).unwrap();
                }
                Box::new(m)
            });
            let base = heap.stats().in_use;
            let mut m = new_in::<u64, _, Plain>(heap);
            for &k in &keys {
                m.insert(k, k).unwrap();
            }
            let ps = (heap.stats().in_use - base) as f64 / n as f64;
            drop(m);
            println!(
                "| u64 -> u64 | {n} | {order} | {std_:.2} | {pg:.2} | {cg:.2} | {ps:.2} | {:.2} |",
                pg / std_
            );
        }
    }
    // ZKey (32 B) sorted set, the Determ zset shape.
    for &n in sizes {
        for (order, keys) in [
            ("random", shuffled(n, 9)),
            ("ascending", (0..n as u64).map(|i| 2 * i).collect()),
        ] {
            let before = live();
            let mut s = std::collections::BTreeSet::new();
            for &k in &keys {
                s.insert([k, 1, 2, 3]);
            }
            let std_ = (live() - before) as f64 / n as f64;
            drop(s);
            let before = live();
            let mut z = BTreeMap::<[u64; 4], (), Global, Counted>::default();
            for &k in &keys {
                z.insert([k, 1, 2, 3], ()).unwrap();
            }
            let cg = (live() - before) as f64 / n as f64;
            drop(z);
            println!(
                "| ZKey set (Counted) | {n} | {order} | {std_:.2} | - | {cg:.2} | - | {:.2} |",
                cg / std_
            );
        }
    }
    println!();
}

// ---------------------------------------------------------------- churn

fn churn(heap: &SpanHeap<&HeapPages>) {
    println!("## small-tree churn on SpanHeap (1M ops: remove one member, insert another)\n");
    println!("| members | ns/op | in_use during | in_use after drop |");
    println!("|---|---|---|---|");
    let ops = 1_000_000u64;
    for members in [1u64, 3, 10] {
        let base = heap.stats().in_use;
        let mut z = BTreeMap::<[u64; 4], (), _, Plain>::new_in(heap.clone());
        let mut cur: Vec<u64> = (0..members).collect();
        for &k in &cur {
            z.insert([k, 0, 0, 0], ()).unwrap();
        }
        let t = Instant::now();
        let mut x = 1u64;
        for i in 0..ops {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let slot = (x % members) as usize;
            z.remove(&[cur[slot], 0, 0, 0]);
            cur[slot] = members + i;
            z.insert([cur[slot], 0, 0, 0], ()).unwrap();
        }
        let ns = t.elapsed().as_nanos() as f64 / (2 * ops) as f64;
        let during = heap.stats().in_use - base;
        drop(z);
        println!(
            "| {members} | {ns:.1} | {during} B | {} B |",
            heap.stats().in_use - base
        );
        assert_eq!(heap.stats().in_use, base);
    }
    println!("\n(ns/op counts the remove and the insert as one op each.)\n");
    println!("Build an n-member set and drop it, 1M times (ns per build + drop):\n");
    println!("| members | std (System) | forge Plain/SpanHeap | forge÷std | in_use after |");
    println!("|---|---|---|---|---|");
    for members in [1u64, 3, 10] {
        let reps = 1_000_000;
        let t = Instant::now();
        for r in 0..reps {
            let mut s = std::collections::BTreeSet::new();
            for k in 0..members {
                s.insert(black_box([k + r, 0, 0, 0]));
            }
            drop(black_box(s));
        }
        let std_ = t.elapsed().as_nanos() as f64 / reps as f64;
        let base = heap.stats().in_use;
        let t = Instant::now();
        for r in 0..reps {
            let mut s = BTreeMap::<[u64; 4], (), _, Plain>::new_in(heap.clone());
            for k in 0..members {
                s.insert(black_box([k + r, 0, 0, 0]), ()).unwrap();
            }
            drop(black_box(s));
        }
        let f = t.elapsed().as_nanos() as f64 / reps as f64;
        println!(
            "| {members} | {std_:.1} | {f:.1} | {:.2} | {} B |",
            f / std_,
            heap.stats().in_use - base
        );
        assert_eq!(heap.stats().in_use, base);
    }
    println!();
}

// ---------------------------------------------------------------- ZINCRBY

fn rescore() {
    println!("## ZINCRBY re-score, 1k-member ZKey (32 B) tree, Global\n");
    println!("| method | Plain ns/op | Counted ns/op | Counted÷Plain | allocations/op (Counted) |");
    println!("|---|---|---|---|---|");
    for method in ["try_replace_key", "remove + insert"] {
        let (mut p, mut c, mut a) = (f64::INFINITY, f64::INFINITY, 0.0);
        for _ in 0..5 {
            p = p.min(rescore_run::<Plain>(method).0);
            let (ns, al) = rescore_run::<Counted>(method);
            c = c.min(ns);
            a = al;
        }
        println!("| {method} | {p:.1} | {c:.1} | {:.2} | {a:.4} |", c / p);
    }
    println!();
}

fn rescore_run<C: Counting>(method: &str) -> (f64, f64) {
    let n = 1000u64;
    let ops = 1_000_000u64;
    let mut z = BTreeMap::<[u64; 4], u64, Global, C>::default();
    let mut score: Vec<u64> = (0..n).map(|i| i * 1000).collect();
    for i in 0..n {
        z.insert([score[i as usize], i, 0, 0], i).unwrap();
    }
    let allocs = ALLOCS.load(Ordering::Relaxed);
    let t = Instant::now();
    let mut x = 3u64;
    for _ in 0..ops {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let m = (x % n) as usize;
        let old = [score[m], m as u64, 0, 0];
        let new = [score[m] + (x >> 40) % 3000, m as u64, 0, 0];
        if method == "try_replace_key" {
            let r = z.try_replace_key(&old, |k| new.cmp(k), |_, v| (new, v));
            debug_assert_eq!(r, Ok(Some(None)));
            black_box(r).ok();
        } else {
            let v = z.remove(&old).unwrap();
            z.insert(new, v).unwrap();
        }
        score[m] = new[0];
    }
    let ns = t.elapsed().as_nanos() as f64 / ops as f64;
    let a = (ALLOCS.load(Ordering::Relaxed) - allocs) as f64 / ops as f64;
    assert_eq!(z.len(), n as usize);
    (ns, a)
}

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

/// Determ's ZINCRBY shape (BTREE.md §17): a 10k-member ZKey set, each
/// re-score moving one member past exactly one neighbour, and random moves.
fn rekey() {
    use zkey::Method;
    println!("## Re-score, 10k-member ZKey set (f64 score + 6 B member), Global\n");
    println!("| workload | method | Plain ns/op | Counted ns/op |");
    println!("|---|---|---|---|");
    let ops = 2_000_000;
    type Timer = fn(usize, Method, u64) -> f64;
    let workloads: [(&str, Timer, Timer); 2] = [
        (
            "one neighbour",
            zkey::time_step::<Plain>,
            zkey::time_step::<Counted>,
        ),
        (
            "random",
            zkey::time_random::<Plain>,
            zkey::time_random::<Counted>,
        ),
    ];
    for (w, p, c) in workloads {
        for m in [Method::TryReplace, Method::RemoveInsert, Method::Std] {
            let (mut bp, mut bc) = (f64::INFINITY, f64::INFINITY);
            for _ in 0..5 {
                bp = bp.min(p(10_000, m, ops));
                if m != Method::Std {
                    bc = bc.min(c(10_000, m, ops));
                }
            }
            let bc = if m == Method::Std {
                "-".to_string()
            } else {
                format!("{bc:.1}")
            };
            println!("| {w} | {m:?} | {bp:.1} | {bc} |");
        }
    }
    println!();
}

// ---------------------------------------------------------------- reserve

/// Determ's expiry-tree shape (BTREE.md §18): a standing `try_reserve(1)`
/// on a 10k-member Counted ZKey set, re-armed on every write.
fn reserve() {
    println!("## Standing reservation, 10k-member Counted ZKey set, Global\n");
    println!("| workload | ns/op |");
    println!("|---|---|");
    type Timer = fn(u64) -> std::time::Duration;
    let cases: [(&str, u64, Timer); 3] = [
        ("try_reserve(1), already armed", 20_000_000, |o| {
            zkey::reserve_armed_duration(10_000, o)
        }),
        ("try_reserve(1) + insert", 2_000_000, |o| {
            zkey::reserve_insert_duration(10_000, o)
        }),
        ("try_reserve(100) on an empty set (+ drop)", 200_000, |o| {
            zkey::reserve_empty_duration(100, o)
        }),
    ];
    for (w, ops, f) in cases {
        let best = (0..5)
            .map(|_| f(ops).as_nanos() as f64 / ops as f64)
            .fold(f64::INFINITY, f64::min);
        println!("| {w} | {best:.1} |");
    }
    println!();
}

// ---------------------------------------------------------------- shape

fn shape(sizes: &[usize]) {
    println!("## ZKey (32 B) tree shape (random inserts)\n");
    println!("| n | Plain height | Plain leaves + internals | Counted height | Counted leaves + internals |");
    println!("|---|---|---|---|---|");
    for &n in sizes {
        let keys = shuffled(n, 5);
        let mut p = BTreeMap::<[u64; 4], (), Global, Plain>::default();
        let mut c = BTreeMap::<[u64; 4], (), Global, Counted>::default();
        for &k in &keys {
            p.insert([k, 0, 0, 0], ()).unwrap();
            c.insert([k, 0, 0, 0], ()).unwrap();
        }
        let (up, uc) = (p.node_usage(), c.node_usage());
        println!(
            "| {n} | {} | {} + {} | {} | {} + {} |",
            up.height, up.leaves, up.internals, uc.height, uc.leaves, uc.internals
        );
    }
    println!();
}

// ---------------------------------------------------------------- tiers (R-1)

/// Bytes held and ns to build a tree of `n` elements, for every `n` up to
/// one past the first split, on `SpanHeap`. Shows where the root-leaf tiers
/// sit and what each growth step costs (BTREE.md §13.7, R-1).
fn tier_curve<K: Ord + Copy, V: Copy>(
    name: &str,
    mk: impl Fn(u64) -> (K, V),
    upto: usize,
    ns_all: bool,
) {
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);
    println!("### {name}\n");
    println!("| n | bytes held | build ns (n inserts + drop) |");
    println!("|---|---|---|");
    let mut last = 0;
    for n in 1..=upto {
        let mut m = BTreeMap::<K, V, _, Plain>::new_in(heap.clone());
        for i in 0..n as u64 {
            let (k, v) = mk(i);
            m.insert(k, v).unwrap();
        }
        let bytes = heap.stats().in_use;
        drop(m);
        let ns = (0..30)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..1000 {
                    let mut m = BTreeMap::<K, V, _, Plain>::new_in(heap.clone());
                    for i in 0..n as u64 {
                        let (k, v) = mk(i);
                        m.insert(black_box(k), v).unwrap();
                    }
                    drop(black_box(m));
                }
                t.elapsed().as_nanos() as f64 / 1000.0
            })
            .fold(f64::INFINITY, f64::min);
        if bytes != last || n == upto || ns_all {
            println!("| {n} | {bytes} | {ns:.0} |");
            last = bytes;
        }
    }
    println!();
}

fn tiers() {
    println!("## root-leaf tiers: bytes held where the size changes (R-1)\n");
    tier_curve("(u64, u64) -> [u64; 4]", |i| ((i, i), [i; 4]), 12, true);
    tier_curve("[u64; 3] -> ()", |i| ([i, 0, 0], ()), 22, true);
    tier_curve(
        "[u64; 4] -> () (ZKey set)",
        |i| ([i, 0, 0, 0], ()),
        17,
        false,
    );
}
