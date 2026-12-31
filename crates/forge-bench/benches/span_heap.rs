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
//!   run search reads the segment index, not a scan). `64k_pair` allocates two 64 KiB
//!   blocks and frees both: the second needs a new run every cycle, so
//!   it measures the segment search itself.
//! - `fill`: allocate `FILL` 1 KiB blocks (512 MiB, 128 segments), then
//!   free them, in two memory states. The first touch of a fresh page
//!   dominates this workload (about 2 µs per 4 KiB page on WSL2, so about
//!   500 ns per 1 KiB block, whatever the allocator), so the two
//!   allocators must start in the same state:
//!   - `fresh`: no free memory resident at the start. `SpanHeap` gets a new
//!     heap per iteration; `System` starts after `malloc_trim(0)` on Linux
//!     glibc (elsewhere it starts as the previous iteration left it; the
//!     Windows heap decommits large free ranges by itself).
//!   - `retained`: the allocator still holds the memory of an earlier
//!     fill. `System` keeps it because one block allocated after that fill
//!     stays live and pins the top of the heap, as any long-lived later
//!     allocation does in a real program. `SpanHeap` keeps it only with
//!     `keep_committed_spans = usize::MAX` (`span_heap_keep_all`). The
//!     default `SpanHeap` returns the memory as it is freed, so its refill
//!     pays the faults again (`span_heap_default`): that is the RSS policy
//!     at work, not allocator overhead.
//!
//!   Before M-D this bench timed a new `SpanHeap` per iteration against a
//!   `System` still warm from the 1 GiB `pingpong` prefill, which compared
//!   a faulting fill with a non-faulting one (605 vs 99 ns on WSL2).
//! - `flush`: the design's flush measurement (§7). A heap holding 1400 MiB
//!   of mixed 16..=1024 B blocks frees them all inside a bulk-free guard
//!   (`span_heap`), against `System` freeing the same blocks (`system`).
//!   Only the frees and the guard's end are timed; the refill is not. The
//!   heap's decommit and release calls for one flush are printed once.
//! - `release`: a heap of `RELEASE_SEGS` full segments of 64 KiB blocks;
//!   inside a bulk-free guard, free every block of the `RELEASE_K` oldest
//!   segments (the front of the segment table), then end the guard, which
//!   decommits them and releases all but `keep_empty_segments`. Only the
//!   frees and the guard's end are timed; the refill after each iteration
//!   is not. Measures segment release out of a large table.
//!
//! Every block gets one byte written, as a real caller would.

use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, Criterion, SamplingMode, Throughput,
};
use forge_alloc::{
    Allocator, Deallocator, NonZeroLayout, OsPages, SpanHeap, SpanHeapConfig, System,
};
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

/// True under CodSpeed (`CODSPEED_ENV` is set by its runner; the
/// `codspeed` crate checks the same variable). CodSpeed counts
/// instructions under Valgrind, so the GiB-scale cases (the 1 GiB
/// prefill, the 512 MiB fills, the 1400 MiB flush, the 1 GiB release
/// heap), which measure page faults and syscalls, would only add minutes
/// of setup and numbers it cannot see; it also skips `iter_custom` cases
/// after their setup has run. Under CodSpeed they are not registered; the
/// hot-path cases (mixed, churn, the empty-heap cycles) still gate
/// regressions.
fn under_codspeed() -> bool {
    std::env::var_os("CODSPEED_ENV").is_some()
}

#[inline(always)]
fn alloc<A: Allocator>(a: &A, l: NonZeroLayout) -> NonNull<u8> {
    let p = a
        .allocate(l)
        .unwrap_or_else(|_| panic!("span_heap bench: allocation of {} B failed", l.size()))
        .cast::<u8>();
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

/// Allocate two blocks of `l` and free both. For a class with one object
/// per run (64 KiB), the first takes the class's cached run and the second
/// needs a new run: `SpanHeap` searches its segments for free spans every
/// cycle (the retired span of the previous cycle, in the newest segment).
fn pair<A: Allocator>(a: &A, l: NonZeroLayout) {
    for _ in 0..PINGPONG / 2 {
        let p = alloc(a, black_box(l));
        let q = alloc(a, black_box(l));
        // SAFETY: allocated just above with `l`.
        unsafe {
            a.deallocate(p, l);
            a.deallocate(q, l);
        }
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
    let prefills: &[usize] = if under_codspeed() {
        &[0]
    } else {
        &[0, PREFILL]
    };
    for &prefill in prefills {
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
        g.bench_function(format!("{tag}/64k_pair/span_heap"), |b| {
            b.iter(|| pair(&heap, big))
        });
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
        g.bench_function(format!("{tag}/64k_pair/system"), |b| {
            b.iter(|| pair(&System, big))
        });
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

/// Give glibc's free memory back to the OS, so the next `System` fill
/// starts with no resident free memory, as a fresh `SpanHeap` does.
fn system_release_free() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: a plain libc call with no pointer arguments.
    unsafe {
        libc::malloc_trim(0);
    }
}

fn bench_fill(c: &mut Criterion) {
    if under_codspeed() {
        return;
    }
    let mut g = c.benchmark_group("span_heap_fill_512mib");
    g.sample_size(10);
    // One element = one allocate (plus its later deallocate).
    g.throughput(Throughput::Elements(FILL as u64));
    let mut ptrs = Vec::with_capacity(FILL);
    g.bench_function("fresh/span_heap", |b| {
        b.iter_batched(
            || SpanHeap::new(OsPages::new()),
            // Return the heap so criterion drops it (releasing its segments)
            // outside the timed routine; `System` pays no such teardown.
            |heap| {
                fill(&heap, &mut ptrs);
                heap
            },
            BatchSize::PerIteration,
        )
    });
    g.bench_function("fresh/system", |b| {
        b.iter_batched(
            system_release_free,
            |()| fill(&System, &mut ptrs),
            BatchSize::PerIteration,
        )
    });
    // Retained: each allocator starts from one earlier fill.
    let heap = SpanHeap::new(OsPages::new());
    fill(&heap, &mut ptrs);
    g.bench_function("retained/span_heap_default", |b| {
        b.iter(|| fill(&heap, &mut ptrs))
    });
    drop(heap);
    let heap = SpanHeap::with_config(
        OsPages::new(),
        SpanHeapConfig {
            keep_committed_spans: usize::MAX,
            ..SpanHeapConfig::default()
        },
    );
    fill(&heap, &mut ptrs);
    g.bench_function("retained/span_heap_keep_all", |b| {
        b.iter(|| fill(&heap, &mut ptrs))
    });
    drop(heap);
    let l = NonZeroLayout::from_size_align(1024, 8).unwrap();
    let pin_l = NonZeroLayout::from_size_align(16, 8).unwrap();
    for _ in 0..FILL {
        ptrs.push(alloc(&System, l));
    }
    // Allocated after the fill, so it sits above it and the freed fill
    // cannot be trimmed from the top of the heap.
    let pin = alloc(&System, pin_l);
    for p in ptrs.drain(..) {
        // SAFETY: allocated above with `l`.
        unsafe { System.deallocate(p, l) };
    }
    g.bench_function("retained/system", |b| b.iter(|| fill(&System, &mut ptrs)));
    // SAFETY: allocated above with `pin_l`.
    unsafe { System.deallocate(pin, pin_l) };
    system_release_free();
    g.finish();
}

const FLUSH_BYTES: usize = 1400 << 20;

/// Allocate mixed 16..=1024 B blocks (cycling through `ls`) until their
/// requested sizes sum to `FLUSH_BYTES`.
fn flush_fill<A: Allocator>(
    a: &A,
    ls: &[NonZeroLayout],
    out: &mut Vec<(NonNull<u8>, NonZeroLayout)>,
) {
    let mut bytes = 0;
    for &l in ls.iter().cycle() {
        if bytes >= FLUSH_BYTES {
            break;
        }
        bytes += l.size().get();
        out.push((alloc(a, l), l));
    }
}

fn bench_flush(c: &mut Criterion) {
    if under_codspeed() {
        return;
    }
    let mut g = c.benchmark_group("span_heap_flush_1400mib");
    g.sample_size(10);
    g.sampling_mode(SamplingMode::Flat);
    g.warm_up_time(Duration::from_millis(1));
    let mut rng = Rng(0x5851_F42D_4C95_7F2D);
    let ls = layouts(&mut rng, 1 << 16);
    let mut live = Vec::with_capacity(3 << 20);
    let heap = SpanHeap::new(OsPages::new());
    let mut reported = false;
    g.bench_function("span_heap", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                flush_fill(&heap, &ls, &mut live);
                let before = heap.stats();
                let t = Instant::now();
                {
                    let _guard = heap.bulk_free();
                    for (p, l) in live.drain(..) {
                        // SAFETY: allocated by `flush_fill` with `l`.
                        unsafe { heap.deallocate(p, l) };
                    }
                }
                total += t.elapsed();
                if !reported {
                    reported = true;
                    let s = heap.stats();
                    eprintln!(
                        "flush 1400 MiB: {} segments, {} decommit calls, {} release calls, \
                         {} KiB still committed",
                        before.segments,
                        s.decommit_calls - before.decommit_calls,
                        s.release_calls - before.release_calls,
                        s.committed >> 10,
                    );
                }
            }
            total
        })
    });
    drop(heap);
    g.bench_function("system", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                flush_fill(&System, &ls, &mut live);
                let t = Instant::now();
                for (p, l) in live.drain(..) {
                    // SAFETY: allocated by `flush_fill` with `l`.
                    unsafe { System.deallocate(p, l) };
                }
                total += t.elapsed();
            }
            total
        })
    });
    system_release_free();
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
    if under_codspeed() {
        return;
    }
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
    bench_flush,
    bench_release
);
criterion_main!(benches);
