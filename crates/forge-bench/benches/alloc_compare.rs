//! Allocator comparison baseline: each forge allocator against mimalloc
//! and the system allocator on the same workload code
//! (`benches/common/alloc_compare.rs`; the table and the reading of it are
//! in docs/design/ALLOC_BASELINE.md, printed by
//! `examples/alloc_report.rs`).
//!
//! Groups (`alloc_cmp/<workload>`, one function per contender):
//! - `fixed_churn_32b`, `fixed_churn_512b`: (a) allocate 1024 blocks of
//!   one size, free them in a fixed random order.
//! - `kv_churn`: (b) 4096 live blocks of a KV-store size mix (mostly
//!   16..=256 B, a tail to 64 KiB); each op frees a random one and
//!   allocates a replacement.
//! - `phase`: (c) allocate 4096 small mixed blocks, then release them all
//!   (one by one, inside a `SpanHeap` bulk-free guard, or by an arena reset).
//! - `frag`: (d) 32k long-lived KV blocks scattered among short-lived ones,
//!   plus a 1024-block short-lived ring churning (resident memory for this
//!   workload is in the report, not here).
//! - `cross_thread`: (e) one thread allocates 64 B blocks, a second frees
//!   them. Not registered under CodSpeed: its cost is thread handoff and
//!   spin-waiting, which an instruction count under Valgrind (which runs
//!   one thread at a time) does not measure and does not repeat.
//! - `grow_1buf`, `grow_16buf`: (f) `Vec`-style doubling from 16 B to
//!   16 KiB, one buffer or 16 grown round robin.
//!
//! Throughput elements are the workload's unit ops (see each workload's doc),
//! so criterion's per-element time is ns/op.
//!
//! Contenders: `system` (`std::alloc::System`), `mimalloc` (`MiMalloc`
//! through `GlobalAlloc`, not installed as the global allocator), `slab`,
//! `slab_owner`, `size_classed`, `span_heap`, `span_heap_bulk`, `bump`,
//! wherever the workload fits the allocator.

use criterion::measurement::WallTime;
use criterion::{criterion_group, criterion_main, BenchmarkGroup, Criterion, Throughput};

#[path = "common/alloc_compare.rs"]
mod ac;

use ac::Contender;

const FIXED_N: usize = 1024;
const KV_LIVE: usize = 4096;
const KV_OPS: usize = 4096;
const PHASE_N: usize = 4096;
const FRAG_LONG: usize = 32 << 10;
const FRAG_SHORT: usize = 1024;
const FRAG_OPS: usize = 4096;
const XT_OPS: usize = 16 << 10;
const GROW_STEPS: usize = 10;

fn group<'a>(c: &'a mut Criterion, name: &str, elems: usize) -> BenchmarkGroup<'a, WallTime> {
    let mut g = c.benchmark_group(format!("alloc_cmp/{name}"));
    g.throughput(Throughput::Elements(elems as u64));
    g
}

fn fixed_one<C: Contender>(g: &mut BenchmarkGroup<'_, WallTime>, name: &str, size: usize, c: C) {
    let mut w = ac::FixedChurn::new(size, FIXED_N);
    g.bench_function(name, |b| b.iter(|| w.run(&c)));
}

fn fixed<const N: usize>(c: &mut Criterion) {
    let mut g = group(c, &format!("fixed_churn_{N}b"), FIXED_N);
    fixed_one(&mut g, "system", N, ac::Sys);
    fixed_one(&mut g, "mimalloc", N, ac::Mi);
    fixed_one(&mut g, "slab", N, ac::slab::<N>(FIXED_N));
    fixed_one(&mut g, "slab_owner", N, ac::slab_owner::<N>(FIXED_N));
    fixed_one(
        &mut g,
        "size_classed",
        N,
        ac::size_classed_8(FIXED_N as u32),
    );
    fixed_one(&mut g, "span_heap", N, ac::span_heap());
    g.finish();
}

fn bench_fixed(c: &mut Criterion) {
    fixed::<32>(c);
    fixed::<512>(c);
}

fn kv_one<C: Contender>(g: &mut BenchmarkGroup<'_, WallTime>, name: &str, mut c: C) {
    let mut w = ac::KvChurn::new(&c, KV_LIVE);
    g.bench_function(name, |b| b.iter(|| w.run(&c, KV_OPS)));
    w.finish(&mut c);
}

fn bench_kv(c: &mut Criterion) {
    let mut g = group(c, "kv_churn", KV_OPS);
    kv_one(&mut g, "system", ac::Sys);
    kv_one(&mut g, "mimalloc", ac::Mi);
    kv_one(&mut g, "size_classed", ac::size_classed_13_sized(KV_LIVE));
    kv_one(&mut g, "span_heap", ac::span_heap());
    g.finish();
}

fn phase_one<C: Contender>(g: &mut BenchmarkGroup<'_, WallTime>, name: &str, mut c: C) {
    let mut w = ac::Phase::new(PHASE_N);
    g.bench_function(name, |b| b.iter(|| w.run(&mut c)));
}

fn bench_phase(c: &mut Criterion) {
    let mut g = group(c, "phase", PHASE_N);
    let bytes = ac::Phase::new(PHASE_N).bytes();
    phase_one(&mut g, "system", ac::Sys);
    phase_one(&mut g, "mimalloc", ac::Mi);
    phase_one(&mut g, "size_classed", ac::size_classed_8(PHASE_N as u32));
    phase_one(&mut g, "span_heap", ac::span_heap());
    phase_one(&mut g, "span_heap_bulk", ac::span_bulk());
    phase_one(&mut g, "bump", ac::bump(bytes + (64 << 10)));
    g.finish();
}

fn frag_one<C: Contender>(g: &mut BenchmarkGroup<'_, WallTime>, name: &str, mut c: C) {
    let mut w = ac::Frag::new(&c, FRAG_LONG, FRAG_SHORT);
    g.bench_function(name, |b| b.iter(|| w.run(&c, FRAG_OPS)));
    w.finish(&mut c);
}

fn bench_frag(c: &mut Criterion) {
    let mut g = group(c, "frag", FRAG_OPS);
    frag_one(&mut g, "system", ac::Sys);
    frag_one(&mut g, "mimalloc", ac::Mi);
    frag_one(
        &mut g,
        "size_classed",
        ac::size_classed_13_sized(FRAG_LONG + FRAG_SHORT),
    );
    frag_one(&mut g, "span_heap", ac::span_heap());
    g.finish();
}

fn bench_cross_thread(c: &mut Criterion) {
    if ac::under_codspeed() {
        return;
    }
    let mut g = group(c, "cross_thread", XT_OPS);
    g.sample_size(20);
    g.bench_function("system", |b| b.iter(|| ac::xt_global(&ac::Sys, XT_OPS)));
    g.bench_function("mimalloc", |b| b.iter(|| ac::xt_global(&ac::Mi, XT_OPS)));
    let slab = ac::XtSlab::new();
    g.bench_function("slab_owner", |b| b.iter(|| slab.run(XT_OPS)));
    g.finish();
}

fn grow_one<C: Contender>(g: &mut BenchmarkGroup<'_, WallTime>, name: &str, bufs: usize, mut c: C) {
    let mut w = ac::Growth::new(bufs, GROW_STEPS);
    g.bench_function(name, |b| b.iter(|| w.run(&mut c)));
}

fn grow(c: &mut Criterion, bufs: usize) {
    let mut g = group(c, &format!("grow_{bufs}buf"), bufs * GROW_STEPS);
    let bytes = ac::Growth::new(bufs, GROW_STEPS).bytes();
    grow_one(&mut g, "system", bufs, ac::Sys);
    grow_one(&mut g, "mimalloc", bufs, ac::Mi);
    grow_one(
        &mut g,
        "size_classed",
        bufs,
        ac::size_classed_13(2 * bufs as u32),
    );
    grow_one(&mut g, "span_heap", bufs, ac::span_heap());
    grow_one(&mut g, "bump", bufs, ac::bump(bytes + (64 << 10)));
    g.finish();
}

fn bench_grow(c: &mut Criterion) {
    grow(c, 1);
    grow(c, 16);
}

criterion_group!(
    benches,
    bench_fixed,
    bench_kv,
    bench_phase,
    bench_frag,
    bench_cross_thread,
    bench_grow
);
criterion_main!(benches);
