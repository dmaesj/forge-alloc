//! `SpanHeap<OsPages>` against `System` (the platform allocator: glibc
//! malloc on Linux, the Windows heap on Windows) on mixed 16..=1024 B
//! requests. The design's M-D gate is to come within 1.2x of glibc here.
//!
//! Workloads (sizes uniform in 16..=1024, from a fixed xorshift seed, so
//! every run and both allocators see the same sequence):
//! - `lifo`: allocate `BATCH` blocks, free them newest first.
//! - `random_free`: allocate `BATCH` blocks, free them in a fixed random
//!   order.
//! - `churn`: a working set of `LIVE` blocks; each op frees a random slot
//!   and refills it with a new size.
//! - `pingpong`: allocate and free one block in a class that holds no
//!   other live block (the run empties every cycle; `SpanHeap` keeps it as
//!   the class's cached run and reuses it), for 64 B and 64 KiB, on an
//!   otherwise empty allocator and on one
//!   pre-filled with `PREFILL` 1 KiB blocks (1 GiB, 256 full segments: the
//!   run search walks every segment).
//! - `fill`: from a fresh allocator, allocate `FILL` 1 KiB blocks (512 MiB,
//!   128 segments), then free them; measures the run-creation path as the
//!   heap grows.
//! - `release`: a heap of `RELEASE_SEGS` full segments of 64 KiB blocks;
//!   inside a bulk-free guard, free every block of the `RELEASE_K` oldest
//!   segments (the front of the segment table), then end the guard, which
//!   decommits them and releases all but `keep_empty_segments`. Only the
//!   frees and the guard's end are timed; the refill after each iteration
//!   is not. Measures segment release out of a large table.
//!
//! Every block gets one byte written, as a real caller would.

use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use forge_alloc::{Allocator, Deallocator, NonZeroLayout, OsPages, SpanHeap, System};
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::time::{Duration, Instant};

const BATCH: usize = 4096;
const LIVE: usize = 100_000;
const CHURN_OPS: usize = 4096;
const FILL: usize = 512 * 1024;
const PREFILL: usize = 1024 * 1024;
const PINGPONG: usize = 1024;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn layouts(rng: &mut Rng, n: usize) -> Vec<NonZeroLayout> {
    (0..n)
        .map(|_| NonZeroLayout::from_size_align(16 + rng.below(1024 - 16 + 1), 8).unwrap())
        .collect()
}

#[inline(always)]
fn alloc<A: Allocator>(a: &A, l: NonZeroLayout) -> NonNull<u8> {
    let p = a.allocate(l).unwrap().cast::<u8>();
    // SAFETY: a fresh block of at least `l.size() >= 16` bytes.
    unsafe { p.as_ptr().write(1) };
    black_box(p)
}

fn lifo<A: Allocator>(a: &A, ls: &[NonZeroLayout], ptrs: &mut Vec<NonNull<u8>>) {
    for &l in ls {
        ptrs.push(alloc(a, black_box(l)));
    }
    for &l in ls.iter().rev() {
        let p = ptrs.pop().unwrap();
        // SAFETY: allocated above with `l`.
        unsafe { a.deallocate(p, l) };
    }
}

fn random_free<A: Allocator>(
    a: &A,
    ls: &[NonZeroLayout],
    order: &[usize],
    ptrs: &mut Vec<NonNull<u8>>,
) {
    ptrs.clear();
    for &l in ls {
        ptrs.push(alloc(a, black_box(l)));
    }
    for &i in order {
        // SAFETY: slot `i` was allocated above with `ls[i]`, freed once.
        unsafe { a.deallocate(ptrs[i], ls[i]) };
    }
}

fn bench_mixed(c: &mut Criterion) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let ls = layouts(&mut rng, BATCH);
    let mut order: Vec<usize> = (0..BATCH).collect();
    for i in (1..BATCH).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let heap = SpanHeap::new(OsPages::new());
    let sys = System;
    let mut ptrs = Vec::with_capacity(BATCH);

    // One element = one allocate + one deallocate.
    let mut g = c.benchmark_group("span_heap_mixed_16_1024");
    g.throughput(Throughput::Elements(BATCH as u64));
    g.bench_function("lifo/span_heap", |b| b.iter(|| lifo(&heap, &ls, &mut ptrs)));
    g.bench_function("lifo/system", |b| b.iter(|| lifo(&sys, &ls, &mut ptrs)));
    g.bench_function("random_free/span_heap", |b| {
        b.iter(|| random_free(&heap, &ls, &order, &mut ptrs))
    });
    g.bench_function("random_free/system", |b| {
        b.iter(|| random_free(&sys, &ls, &order, &mut ptrs))
    });
    g.finish();
}

/// `LIVE` blocks stay allocated; each op frees one slot and refills it.
struct Churn {
    live: Vec<(NonNull<u8>, NonZeroLayout)>,
    slots: Vec<usize>,
    sizes: Vec<NonZeroLayout>,
    at: usize,
}

impl Churn {
    fn new<A: Allocator>(a: &A) -> Self {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let live = layouts(&mut rng, LIVE)
            .into_iter()
            .map(|l| (alloc(a, l), l))
            .collect();
        let n = 1 << 20;
        let slots = (0..n).map(|_| rng.below(LIVE)).collect();
        let sizes = layouts(&mut rng, n);
        Self {
            live,
            slots,
            sizes,
            at: 0,
        }
    }

    fn run<A: Allocator>(&mut self, a: &A) {
        for _ in 0..CHURN_OPS {
            let i = self.at & (self.slots.len() - 1);
            self.at += 1;
            let s = self.slots[i];
            let (p, l) = self.live[s];
            // SAFETY: slot `s` holds a live block with layout `l`.
            unsafe { a.deallocate(p, l) };
            let l = black_box(self.sizes[i]);
            self.live[s] = (alloc(a, l), l);
        }
    }

    fn free_all<A: Allocator>(self, a: &A) {
        for (p, l) in self.live {
            // SAFETY: every slot holds a live block.
            unsafe { a.deallocate(p, l) };
        }
    }
}

fn bench_churn(c: &mut Criterion) {
    let mut g = c.benchmark_group("span_heap_churn_100k");
    // One element = one deallocate + one allocate.
    g.throughput(Throughput::Elements(CHURN_OPS as u64));
    let heap = SpanHeap::new(OsPages::new());
    let mut ch = Churn::new(&heap);
    g.bench_function("span_heap", |b| b.iter(|| ch.run(&heap)));
    ch.free_all(&heap);
    let sys = System;
    let mut ch = Churn::new(&sys);
    g.bench_function("system", |b| b.iter(|| ch.run(&sys)));
    ch.free_all(&sys);
    g.finish();
}

fn pingpong<A: Allocator>(a: &A, l: NonZeroLayout) {
    for _ in 0..PINGPONG {
        let p = alloc(a, black_box(l));
        // SAFETY: allocated just above with `l`.
        unsafe { a.deallocate(p, l) };
    }
}

fn bench_pingpong(c: &mut Criterion) {
    let mut g = c.benchmark_group("span_heap_pingpong");
    // One element = one allocate + one deallocate.
    g.throughput(Throughput::Elements(PINGPONG as u64));
    let small = NonZeroLayout::from_size_align(64, 8).unwrap();
    let big = NonZeroLayout::from_size_align(64 << 10, 8).unwrap();
    let fill_l = NonZeroLayout::from_size_align(1024, 8).unwrap();
    let cases = [("64b", small), ("64k", big)];
    for prefill in [0, PREFILL] {
        let tag = if prefill == 0 {
            "empty"
        } else {
            "prefilled_1gib"
        };
        let heap = SpanHeap::new(OsPages::new());
        let held: Vec<_> = (0..prefill).map(|_| alloc(&heap, fill_l)).collect();
        for (name, l) in cases {
            g.bench_function(format!("{tag}/{name}/span_heap"), |b| {
                b.iter(|| pingpong(&heap, l))
            });
        }
        for p in held {
            // SAFETY: allocated above with `fill_l`.
            unsafe { heap.deallocate(p, fill_l) };
        }
        drop(heap);
        let held: Vec<_> = (0..prefill).map(|_| alloc(&System, fill_l)).collect();
        for (name, l) in cases {
            g.bench_function(format!("{tag}/{name}/system"), |b| {
                b.iter(|| pingpong(&System, l))
            });
        }
        for p in held {
            // SAFETY: allocated above with `fill_l`.
            unsafe { System.deallocate(p, fill_l) };
        }
    }
    g.finish();
}

fn fill<A: Allocator>(a: &A, ptrs: &mut Vec<NonNull<u8>>) {
    let l = NonZeroLayout::from_size_align(1024, 8).unwrap();
    for _ in 0..FILL {
        ptrs.push(alloc(a, black_box(l)));
    }
    for p in ptrs.drain(..) {
        // SAFETY: allocated above with `l`.
        unsafe { a.deallocate(p, l) };
    }
}

fn bench_fill(c: &mut Criterion) {
    let mut g = c.benchmark_group("span_heap_fill_512mib");
    g.sample_size(10);
    // One element = one allocate (plus its later deallocate).
    g.throughput(Throughput::Elements(FILL as u64));
    let mut ptrs = Vec::with_capacity(FILL);
    g.bench_function("span_heap", |b| {
        b.iter_batched(
            || SpanHeap::new(OsPages::new()),
            |heap| fill(&heap, &mut ptrs),
            BatchSize::PerIteration,
        )
    });
    g.bench_function("system", |b| b.iter(|| fill(&System, &mut ptrs)));
    g.finish();
}

const RELEASE_SEGS: usize = 256;
const RELEASE_K: usize = 8;
/// Data spans per 4 MiB segment: 63 one-span (64 KiB) blocks fill one.
const PER_SEG: usize = 63;
const SEG: usize = 4 << 20;

/// Allocate `n` blocks of `l` and append them to `segs`, one group per
/// segment, in the order each segment is first used.
fn alloc_grouped<A: Allocator>(
    a: &A,
    l: NonZeroLayout,
    n: usize,
    segs: &mut VecDeque<Vec<NonNull<u8>>>,
) {
    let mut fresh: Vec<(usize, Vec<NonNull<u8>>)> = Vec::new();
    for _ in 0..n {
        let p = alloc(a, l);
        let base = p.as_ptr() as usize & !(SEG - 1);
        match fresh.iter_mut().find(|(b, _)| *b == base) {
            Some((_, g)) => g.push(p),
            None => fresh.push((base, vec![p])),
        }
    }
    segs.extend(fresh.into_iter().map(|(_, g)| g));
}

fn bench_release(c: &mut Criterion) {
    let mut g = c.benchmark_group("span_heap_release_256seg");
    g.sample_size(30);
    let l = NonZeroLayout::from_size_align(64 << 10, 8).unwrap();
    let heap = SpanHeap::new(OsPages::new());
    let mut segs = VecDeque::new();
    alloc_grouped(&heap, l, RELEASE_SEGS * PER_SEG, &mut segs);
    assert_eq!(heap.stats().segments, RELEASE_SEGS);
    g.bench_function(format!("front_{RELEASE_K}/span_heap"), |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let victims: Vec<_> = segs.drain(..RELEASE_K).collect();
                let t = Instant::now();
                {
                    let _guard = heap.bulk_free();
                    for p in victims.iter().flatten() {
                        // SAFETY: allocated with `l`, freed once.
                        unsafe { heap.deallocate(*p, l) };
                    }
                }
                total += t.elapsed();
                let n = victims.iter().map(Vec::len).sum();
                alloc_grouped(&heap, l, n, &mut segs);
            }
            total
        })
    });
    for p in segs.into_iter().flatten() {
        // SAFETY: allocated with `l`, freed once.
        unsafe { heap.deallocate(p, l) };
    }
    g.finish();
}

criterion_group!(
    benches,
    bench_mixed,
    bench_churn,
    bench_pingpong,
    bench_fill,
    bench_release
);
criterion_main!(benches);
