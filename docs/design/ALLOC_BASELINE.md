# Allocator comparison baseline

Status: **first baseline, 2027-01-01.** Measurement only; no allocator code
changed. Later performance work (huge pages for `SpanHeap`, batched
cross-thread frees, ...) is judged against these numbers and against the
CodSpeed history of the `alloc_compare` bench.

## What is measured

Each forge allocator, on the workloads it fits, against mimalloc
(`mimalloc::MiMalloc` 3.7.3, called through `GlobalAlloc`, not installed as
the global allocator) and `std::alloc::System` (on Windows, the Windows heap).
Every contender runs the same workload code
(`crates/forge-bench/benches/common/alloc_compare.rs`) through one
`Contender` trait of `#[inline]` forwards (allocate / free / grow / release
all), so the harness costs the same for each. Inputs come from fixed xorshift
seeds and are drawn before timing. Every block gets one byte written per
4 KiB; a grown block gets one byte at its new end.

| workload | shape | unit op |
|---|---|---|
| (a) fixed churn 32 B / 512 B | allocate 1024 blocks, free them in a fixed random order (so the free list ends up shuffled) | allocate + free |
| (b) KV churn | 4096 live blocks, sizes 90% 16..=256 B, 9% 257 B..=4 KiB, 1% to 64 KiB (mean about 690 B); free a random one, allocate a replacement | free + allocate |
| (c) phase | allocate 4096 blocks of 16..=256 B, then release all (one by one; `SpanHeap` in a bulk-free guard; `BumpArena::reset`) | allocate (+ share of the release) |
| (d) frag | 32k long-lived KV blocks, each allocated among short-lived ones that are freed soon after; then a 1024-block short-lived ring churns and every 64th op replaces a random long-lived block | free + allocate |
| (e) cross-thread | one thread allocates 64 B blocks and sends them (64 per message, 4-message channel) to a second thread that reads and frees them; includes one thread spawn + join per 16k (bench) / 64k (report) ops | allocate + remote free |
| (f) grow | `Vec`-style doubling 16 B -> 16 KiB (10 grows), 1 buffer or 16 grown round robin; then release | grow |

Contenders per workload:

- `slab` (`Slab<Block<N>, MmapBacked>`), `slab_owner` (`SlabOwner`, local
  allocate and free; in (e), frees through `SlabRemote`, default batch
  policy, 1024-entry queue): fixed-size only.
- `size_classed`: 8 default classes (to 1 KiB) in (a) and (c); 13
  power-of-two classes to 64 KiB in (b) and (f). Every class gets the same
  slot count, so (b) reserves 4096 x 128 KiB = 512 MiB (committed on
  Windows) for 2.8 MiB of live data. Not in (d): sized for (d)'s worst case it
  would need several GiB, and with fewer slots its overflow goes to the
  `MmapBacked` bump backing, which never reuses memory.
- `span_heap` (`OsSpanHeap`), `span_heap_bulk` (same, releasing (c) inside
  `bulk_free`).
- `bump` (`BumpArena<MmapBacked>`): (c) and (f) only (it cannot free).
- `GenerationalSlab` is not a contender: it is a handle map that moves the
  value in, so against `alloc` + one-byte write it would measure a different
  operation.
- `SpanHeap` is `!Send`, so it is not in (e).

## How to run

```text
# human-readable table (this document), about 1 minute
cargo run -p forge-bench --example alloc_report --release [-- quick]

# criterion / CodSpeed
cargo bench -p forge-bench --bench alloc_compare
```

The report keeps each contender's allocator and workload state for the whole
run, times repetitions of about 20 ms with the contenders interleaved, and
reports the minimum over 15 repetitions of the mean ns/op. Memory is measured
in a fresh child process per contender (working set on Windows,
`VmRSS`/`VmHWM` on Linux, above the resident set before the workload), so no
contender inherits memory another retained.

Under CodSpeed (Valgrind instruction counting) all groups run except
`cross_thread`: its cost is thread handoff and spin-waiting, which an
instruction count under Valgrind (one thread at a time) neither measures
nor repeats. The other groups are small (at most 32k live blocks) and
allocate no more than 512 MiB of address space.

## Baseline

Machine: AMD Ryzen 7 3700X (8 cores / 16 threads), 32 GB RAM, Windows 11 Pro
10.0.26200, rustc 1.101.0, release profile (thin LTO, 1 codegen unit).
`System` is the Windows heap here; on Linux it would be glibc malloc, which
is much faster than the Windows heap on small blocks, so the `/ system`
ratios do not carry over.

First run, verbatim:

```text
# Allocator comparison (windows x86_64, 16 threads available; min of 15 repetitions)

## ns/op (lower is better; `-`: the workload does not fit the allocator)
```

| workload | system | mimalloc | slab | slab_owner | size_classed | span_heap | span_heap_bulk | bump | best forge / mimalloc | best forge / system |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) fixed churn 32 B | 39.3 | 9.4 | 5.0 | 9.3 | 9.2 | 9.7 | - | - | 0.53x | 0.13x |
| (a) fixed churn 512 B | 194.7 | 13.5 | 7.1 | 10.4 | 10.9 | 10.3 | - | - | 0.52x | 0.04x |
| (b) KV churn, 4096 live | 98.9 | 14.6 | - | - | 15.1 | 18.4 | - | - | 1.03x | 0.15x |
| (c) phase: 4096 small, free all | 51.3 | 10.1 | - | - | 10.4 | 11.2 | 11.3 | 3.1 | 0.31x | 0.06x |
| (d) frag: 32k long-lived + churn | 54.7 | 15.3 | - | - | - | 19.6 | - | - | 1.28x | 0.36x |
| (e) cross-thread free, 64 B | 55.2 | 16.9 | - | 31.8 | - | - | - | - | 1.88x | 0.58x |
| (f) grow 16 B -> 16 KiB, 1 buffer | 128.0 | 56.3 | - | - | 28.6 | 39.1 | - | 3.9 | 0.07x | 0.03x |
| (f) grow 16 B -> 16 KiB, 16 buffers | 102.3 | 75.3 | - | - | 35.4 | 41.8 | - | 30.2 | 0.40x | 0.30x |

(d) resident memory: 32k long-lived + 1024 short-lived KV blocks, 1M churn
ops. Fresh process per contender; bytes above the resident set before the
workload.

| contender | requested live | resident at end | peak resident | end / requested |
|---|---:|---:|---:|---:|
| system | 22.9 MiB | 28.4 MiB | 28.4 MiB | 1.24x |
| mimalloc | 22.9 MiB | 31.8 MiB | 31.8 MiB | 1.39x |
| span_heap | 22.9 MiB | 29.6 MiB | 29.6 MiB | 1.29x |

"best forge" is the fastest forge column in the row. A second run right
after agreed within about 10% on every forge and mimalloc cell except
mimalloc on (a) 32 B (7.5 ns, which moves `slab`'s ratio to 0.83x) and
`slab` on (a) 32 B (6.3 ns). `System`'s 1-buffer grow moved most (128 ->
93 ns). Read differences under about 10% as ties.

## Where forge wins, loses, ties

**Wins**

- Fixed-size blocks, single thread: `Slab` is the fastest contender, about
  0.5x mimalloc at 512 B and 0.5-0.8x at 32 B. It is a LIFO free list with
  no size-class lookup and no per-block header. `SizeClassed`, `SpanHeap`
  and `SlabOwner` are 9-11 ns here: level with mimalloc at 32 B, about 20%
  faster at 512 B.
- Arena phases: `BumpArena` + `reset` is 3.1 ns per allocation, 0.31x
  mimalloc, because freeing 4096 blocks costs one cursor store.
- Growth: every forge contender beats mimalloc's `realloc` (56-75 ns) here.
  `BumpArena` grows a lone buffer in place (3.9 ns) but relocates when 16
  buffers interleave (30 ns, and the old blocks are dead until `reset`).
  `SizeClassed` (28-35 ns) and `SpanHeap` (39-42 ns) allocate, copy and
  free, like the default `grow`. Why `mi_realloc` costs this much more for
  the same copy was not investigated; do not read this row as "forge
  reallocs fast" without a profile.
- Against the Windows heap, every forge allocator wins everywhere, 3-30x.
  That is the Windows heap being slow, not forge being special.

**Ties**

- (b) KV churn: `SizeClassed` with 13 classes is level with mimalloc (15.1
  vs 14.6 ns), but only by reserving every class for the worst case (512
  MiB for 2.8 MiB of live data).
- (c) phase freed block by block: `SizeClassed` and `SpanHeap` are within
  about 10% of mimalloc. The bulk-free guard gives `SpanHeap` nothing at
  this scale, as expected: it batches decommits, and a 1.3 MiB phase
  decommits nothing.
- (d) memory: `SpanHeap`'s resident set (1.29x the requested bytes) is
  between the Windows heap (1.24x) and mimalloc (1.39x).

**Losses**

- General-purpose mixed sizes: `SpanHeap` is 1.26x mimalloc on (b) (18.4 vs
  14.6 ns) and 1.28x on (d) (19.6 vs 15.3 ns). These are the workloads
  `SpanHeap` exists for (a KV store's per-database heap), and it loses there,
  even though it ties or wins on one size. What differs is the size mix:
  more classes in play, a 1% tail of blocks above 4 KiB, and a larger,
  scattered working set.
- Cross-thread free: `SlabOwner`/`SlabRemote` is 1.9x mimalloc (32 vs 17
  ns per allocate + remote free). Every remote free takes the queue's
  `Mutex` and pushes one entry onto a `VecDeque`; the owner then drains
  under the same lock. mimalloc pushes onto the owning page's atomic
  free list, with no lock.
- `SlabOwner` on its own thread costs about 4 ns per op more than the
  `Slab` it wraps (9.3 vs 5.0 ns at 32 B), for the `maybe_drain` check on
  every allocate and the access through the shared `Arc`.

## Top 3 performance opportunities

1. **Cross-thread frees** (`SlabOwner`/`SlabRemote`, 1.9x mimalloc). Replace
   the mutex-guarded `VecDeque` with a lock-free push: an atomic intrusive
   free list the owner takes with one swap, or per-remote batches handed
   over in one push. That would also take some of the 4 ns owner-side tax
   off the local path, whose `maybe_drain` check could become one relaxed
   load of the list head. This is the largest forge/mimalloc gap in the
   table, and it is the planned "batched cross-thread frees" work.
2. **`SpanHeap`'s mixed-size path** (1.26-1.28x mimalloc on (b) and (d)).
   `SpanHeap` is level with mimalloc on one size and behind on the KV mix,
   so the cost comes from the mix: class selection, moving between runs and
   spans when several classes churn, the above-4 KiB tail, or cache misses
   on span metadata across a 23 MiB working set. Profile (b) and (d) before
   changing anything. Huge pages would mostly affect (d)'s TLB misses; this
   bench shows whether they help.
3. **`SizeClassed` capacity** (it matches mimalloc on (b) but needs 512 MiB
   reserved for 2.8 MiB live, and cannot run (d) at all). Per-class slot
   counts, or a freeing fallback for overflow (for example a `SpanHeap`;
   today the only `FixedRange` fallbacks are bump-style and leak), would
   make its speed usable on heavy-tailed mixes without worst-case sizing
   of every class.

## Limits of this baseline

- One machine, Windows only. The Linux numbers (glibc `System`, `OsPages`
  over `mmap`/`madvise`) come from CodSpeed's instruction counts, which
  track regressions but are not ns/op.
- Single-size and KV-mix distributions are synthetic; the KV mix is uniform
  within each band.
- (e) includes one thread spawn and join per run (about 1-2 ns per op at
  64k ops) and a channel handoff, identical for all three contenders.
- Memory is measured only for (d). mimalloc's and the Windows heap's
  resident sets include memory they keep after frees. `SpanHeap`'s
  includes its default `keep_committed_spans` policy.
