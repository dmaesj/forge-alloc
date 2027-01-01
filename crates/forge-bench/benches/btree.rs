//! `forge_containers::BTreeMap` vs `std::collections::BTreeMap` (design
//! BTREE.md §13.7). The same workloads as `examples/btree_report.rs`, which
//! prints the summary tables; this target feeds criterion / CodSpeed.
//!
//! Sizes 1k and 100k; 1M natively only (skipped under CodSpeed, where the
//! instruction-counting harness would make it slow without adding signal).

use std::collections::BTreeMap as StdMap;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use forge_alloc::{Allocator, HeapPages, MoveStable, SpanHeap};
use forge_containers::btree::{BTreeMap, Counted, Counting, Global, Plain};

#[path = "common/zkey.rs"]
mod zkey;

fn sizes() -> Vec<usize> {
    if std::env::var_os("CODSPEED_ENV").is_some() {
        vec![1_000, 100_000]
    } else {
        vec![1_000, 100_000, 1_000_000]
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

trait Map: Sized {
    fn ins(&mut self, k: u64);
    fn get(&self, k: u64) -> bool;
    fn rem(&mut self, k: u64) -> bool;
    fn iter_sum(&self) -> u64;
    fn range100(&self, lo: u64) -> usize;
    fn pop(&mut self) -> bool;
}

impl Map for StdMap<u64, u64> {
    fn ins(&mut self, k: u64) {
        self.insert(k, k);
    }
    fn get(&self, k: u64) -> bool {
        self.get(&k).is_some()
    }
    fn rem(&mut self, k: u64) -> bool {
        self.remove(&k).is_some()
    }
    fn iter_sum(&self) -> u64 {
        self.values().sum()
    }
    fn range100(&self, lo: u64) -> usize {
        self.range(lo..).take(100).count()
    }
    fn pop(&mut self) -> bool {
        self.pop_first().is_some()
    }
}

impl<A: Allocator, C: Counting> Map for BTreeMap<u64, u64, A, C> {
    fn ins(&mut self, k: u64) {
        self.insert(k, k).unwrap();
    }
    fn get(&self, k: u64) -> bool {
        self.get(&k).is_some()
    }
    fn rem(&mut self, k: u64) -> bool {
        self.remove(&k).is_some()
    }
    fn iter_sum(&self) -> u64 {
        self.values().sum()
    }
    fn range100(&self, lo: u64) -> usize {
        self.range(lo..).take(100).count()
    }
    fn pop(&mut self) -> bool {
        self.pop_first().is_some()
    }
}

fn workloads<M: Map>(c: &mut Criterion, name: &str, make: &dyn Fn() -> M) {
    let mut g = c.benchmark_group(format!("btree/{name}"));
    g.sample_size(10);
    for n in sizes() {
        let keys = shuffled(n, 0x9e37_79b9);
        let probes = shuffled(n, 0x1234_5678);
        let asc: Vec<u64> = (0..n as u64).map(|i| 2 * i).collect();
        // The insert benches time the build only: `iter_batched` drops each
        // map outside the measurement (`iter` would time its drop too), and
        // `PerIteration` keeps one map alive at a time, so the allocator sees
        // the same build-then-free cycle as before.
        let build = |ks: &[u64]| {
            let mut m = make();
            for &k in ks {
                m.ins(k);
            }
            m
        };
        g.bench_function(BenchmarkId::new("insert_random", n), |b| {
            b.iter_batched(|| (), |()| build(black_box(&keys)), BatchSize::PerIteration)
        });
        g.bench_function(BenchmarkId::new("insert_ascending", n), |b| {
            b.iter_batched(|| (), |()| build(black_box(&asc)), BatchSize::PerIteration)
        });
        let m = build(&keys);
        g.bench_function(BenchmarkId::new("get_hit", n), |b| {
            b.iter(|| probes.iter().filter(|&&k| m.get(black_box(k))).count())
        });
        g.bench_function(BenchmarkId::new("get_miss", n), |b| {
            b.iter(|| probes.iter().filter(|&&k| m.get(black_box(k + 1))).count())
        });
        g.bench_function(BenchmarkId::new("iter", n), |b| b.iter(|| m.iter_sum()));
        let starts = &probes[..1000.min(n)];
        g.bench_function(BenchmarkId::new("range100", n), |b| {
            b.iter(|| {
                starts
                    .iter()
                    .map(|&k| m.range100(black_box(k)))
                    .sum::<usize>()
            })
        });
        drop(m);
        g.bench_function(BenchmarkId::new("remove_random", n), |b| {
            b.iter_batched(
                || build(&keys),
                |mut m| {
                    for &k in &probes {
                        m.rem(k);
                    }
                    m
                },
                BatchSize::PerIteration,
            )
        });
        g.bench_function(BenchmarkId::new("pop_first", n), |b| {
            b.iter_batched(
                || build(&keys),
                |mut m| {
                    while m.pop() {}
                    m
                },
                BatchSize::PerIteration,
            )
        });
    }
    g.finish();
}

fn in_heap<C: Counting, A: Allocator + MoveStable + Clone>(a: &A) -> BTreeMap<u64, u64, A, C> {
    BTreeMap::new_in(a.clone())
}

fn maps(c: &mut Criterion) {
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);
    workloads(c, "std", &StdMap::<u64, u64>::new);
    workloads(
        c,
        "plain_global",
        &BTreeMap::<u64, u64, Global, Plain>::default,
    );
    workloads(
        c,
        "counted_global",
        &BTreeMap::<u64, u64, Global, Counted>::default,
    );
    workloads(c, "plain_spanheap", &|| in_heap::<Plain, _>(&heap));
    workloads(c, "counted_spanheap", &|| in_heap::<Counted, _>(&heap));
}

/// 1/3/10-member sorted sets on `SpanHeap`: remove one member, insert
/// another (the tier grow/shrink path).
fn churn(c: &mut Criterion) {
    let hp = HeapPages::new();
    let heap = SpanHeap::new(&hp);
    let mut g = c.benchmark_group("btree/churn_spanheap");
    for members in [1u64, 3, 10] {
        g.bench_function(BenchmarkId::from_parameter(members), |b| {
            let mut z = BTreeMap::<[u64; 4], (), _, Plain>::new_in(heap.clone());
            let mut cur: Vec<u64> = (0..members).collect();
            for &k in &cur {
                z.insert([k, 0, 0, 0], ()).unwrap();
            }
            let mut next = members;
            let mut slot = 0usize;
            b.iter(|| {
                z.remove(&[cur[slot], 0, 0, 0]);
                cur[slot] = next;
                z.insert([next, 0, 0, 0], ()).unwrap();
                next += 1;
                slot = (slot + 1) % members as usize;
            });
        });
    }
    g.finish();
}

/// ZINCRBY on a 1k-member ZKey (32 B) Counted tree.
fn rescore(c: &mut Criterion) {
    let mut g = c.benchmark_group("btree/zincrby_1k");
    for method in ["try_replace_key", "remove_insert"] {
        g.bench_function(method, |b| {
            let n = 1000u64;
            let mut z = BTreeMap::<[u64; 4], u64, Global, Counted>::default();
            let mut score: Vec<u64> = (0..n).map(|i| i * 1000).collect();
            for i in 0..n {
                z.insert([score[i as usize], i, 0, 0], i).unwrap();
            }
            let mut x = 3u64;
            b.iter(|| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let m = (x % n) as usize;
                let old = [score[m], m as u64, 0, 0];
                let new = [score[m] + (x >> 40) % 3000, m as u64, 0, 0];
                if method == "try_replace_key" {
                    let r = z.try_replace_key(&old, |k| new.cmp(k), |_, v| (new, v));
                    assert!(r.is_ok());
                } else {
                    let v = z.remove(&old).unwrap();
                    z.insert(new, v).unwrap();
                }
                score[m] = new[0];
            });
        });
    }
    g.finish();
}

/// Determ's ZINCRBY shape (BTREE.md §17): a 10k-member ZKey set (an f64
/// score and 6 member bytes), each re-score moving one member past exactly
/// one neighbour, and random moves: `try_replace` against remove and
/// insert, and against std.
fn rekey_10k(c: &mut Criterion) {
    use zkey::Method;
    let mut g = c.benchmark_group("btree/rekey_10k");
    for m in [Method::TryReplace, Method::RemoveInsert, Method::Std] {
        g.bench_function(format!("one_neighbour/{m:?}/Counted"), |b| {
            b.iter_custom(|iters| zkey::step_duration::<Counted>(10_000, m, iters))
        });
        g.bench_function(format!("random/{m:?}/Counted"), |b| {
            b.iter_custom(|iters| zkey::random_duration::<Counted>(10_000, m, iters))
        });
        if m != Method::Std {
            g.bench_function(format!("one_neighbour/{m:?}/Plain"), |b| {
                b.iter_custom(|iters| zkey::step_duration::<Plain>(10_000, m, iters))
            });
            g.bench_function(format!("random/{m:?}/Plain"), |b| {
                b.iter_custom(|iters| zkey::random_duration::<Plain>(10_000, m, iters))
            });
        }
    }
    g.finish();
}

/// Determ's expiry-tree shape (BTREE.md §18): `try_reserve(1)` on an armed
/// 10k-member Counted ZKey set (already satisfied), the same plus one
/// insert, and `try_reserve(100)` on an empty set (with its drop).
fn reserve_10k(c: &mut Criterion) {
    let mut g = c.benchmark_group("btree/reserve_10k");
    g.bench_function("armed_reserve_1", |b| {
        b.iter_custom(|iters| zkey::reserve_armed_duration(10_000, iters))
    });
    g.bench_function("reserve_1_insert", |b| {
        b.iter_custom(|iters| zkey::reserve_insert_duration(10_000, iters))
    });
    g.bench_function("empty_reserve_100", |b| {
        b.iter_custom(|iters| zkey::reserve_empty_duration(100, iters))
    });
    g.finish();
}

criterion_group!(benches, maps, churn, rescore, rekey_10k, reserve_10k);
criterion_main!(benches);
