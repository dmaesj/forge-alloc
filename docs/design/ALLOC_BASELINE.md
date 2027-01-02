# Allocator comparison baseline

Status: **first baseline, 2027-01-01.** Measurement only; no allocator code
changed. **Update, same day:** `SpanHeap` 0.4.2 closes the mixed-size gap
on (d) and narrows it on (b); new rows in
[SpanHeap after 0.4.2](#spanheap-after-042). Later performance work (huge pages for `SpanHeap`, batched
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

## SpanHeap after 0.4.2

Profile and changes in `docs/design/SPAN_HEAP.md` §12: no decommit or
other syscall runs in (b) or (d); the cost was a free into a full run
pushing that run at the head of its class list, where the next allocation
filled it again (13% of (b)'s frees, 35% of (d)'s), plus the multiply in
the free-list arithmetic. Runs that regain a free object now queue at the
tail, and free-list links are segment offsets. Same machine and
toolchain; two runs of 0.4.1 and of 0.4.2 alternated; cells are run 1 /
run 2 (ns/op; resident memory for (d) in MiB).

| workload | mimalloc | span_heap 0.4.1 | span_heap 0.4.2 | 0.4.2 / mimalloc |
|---|---:|---:|---:|---:|
| (a) fixed churn 32 B | 7.8 / 7.7 | 9.7 / 9.7 | 9.1 / 9.1 | 1.17-1.18x |
| (a) fixed churn 512 B | 13.5 / 13.5 | 10.3 / 10.1 | 9.6 / 9.8 | 0.71-0.73x |
| (b) KV churn, 4096 live | 13.6 / 14.0 | 18.6 / 17.4 | 15.0 / 16.6 | 1.10-1.19x |
| (c) phase: 4096 small, free all | 9.3 / 9.4 | 11.3 / 11.1 | 10.9 / 10.8 | 1.15-1.17x |
| (c) same, `span_heap_bulk` | 9.3 / 9.4 | 11.4 / 11.4 | 10.7 / 10.8 | 1.15x |
| (d) frag: 32k long-lived + churn | 14.6 / 14.8 | 18.9 / 18.6 | 13.0 / 13.0 | 0.88-0.89x |
| (f) grow 16 B -> 16 KiB, 1 buffer | 55.6 / 52.1 | 37.3 / 38.0 | 36.4 / 37.5 | 0.65-0.72x |
| (f) grow 16 B -> 16 KiB, 16 buffers | 73.0 / 72.3 | 53.0 / 43.8 | 42.7 / 42.6 | 0.58-0.59x |
| (d) resident at end (MiB) | 31.8 / 31.8 | 29.6 / 29.6 | 29.7 / 29.7 | |

The mimalloc column is from the 0.4.2 runs (the 0.4.1 runs read 7.9-8.0,
13.1-13.2, 14.3 (and one outlier of 21.1), 9.4-10.3, 15.1-15.3, 56.8-57.4,
71.2-75.8). The (f) 16-buffer 53.0 is an outlier of the same kind. With
these, `SpanHeap` is the fastest forge contender on (d) and level with
`SizeClassed` on (b) (15.1-15.3 in the same runs) without reserving every
class for the worst case.

## Linux (WSL2) baseline

Same machine, WSL2 Ubuntu (kernel 6.18.58.1-microsoft-standard-WSL2, a VM
with 9 GB), rustc 1.96.0, release profile; `System` is glibc malloc here. Pinned to two cores
(`taskset -c 2,3`, so the report says 2 threads); four runs each of the
baseline code (`50bf2cd`, `SpanHeap` 0.4.1) and of 0.4.2, alternated; the
quietest pair is shown verbatim (the other runs agree within about 10% on
every forge and mimalloc cell except one noisy run of each version). WSL2
timings are noisier than native Windows; (e) on two cores is mostly
scheduling and varies most.

Baseline (`SpanHeap` 0.4.1):

| workload | system | mimalloc | slab | slab_owner | size_classed | span_heap | span_heap_bulk | bump | best forge / mimalloc | best forge / system |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) fixed churn 32 B | 14.4 | 6.2 | 5.1 | 9.3 | 9.7 | 10.1 | - | - | 0.82x | 0.36x |
| (a) fixed churn 512 B | 48.6 | 11.4 | 8.3 | 13.1 | 13.4 | 10.7 | - | - | 0.73x | 0.17x |
| (b) KV churn, 4096 live | 41.6 | 17.3 | - | - | 16.6 | 19.2 | - | - | 0.96x | 0.40x |
| (c) phase: 4096 small, free all | 36.9 | 7.6 | - | - | 12.4 | 10.9 | 10.9 | 2.8 | 0.37x | 0.08x |
| (d) frag: 32k long-lived + churn | 38.9 | 13.6 | - | - | - | 20.6 | - | - | 1.51x | 0.53x |
| (e) cross-thread free, 64 B | 72.8 | 201.8 | - | 115.1 | - | - | - | - | 0.57x | 1.58x |
| (f) grow 16 B -> 16 KiB, 1 buffer | 66.2 | 49.7 | - | - | 26.5 | 34.2 | - | 3.2 | 0.06x | 0.05x |
| (f) grow 16 B -> 16 KiB, 16 buffers | 84.7 | 63.8 | - | - | 38.0 | 45.8 | - | 31.9 | 0.50x | 0.38x |

`SpanHeap` 0.4.2:

| workload | system | mimalloc | slab | slab_owner | size_classed | span_heap | span_heap_bulk | bump | best forge / mimalloc | best forge / system |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) fixed churn 32 B | 14.4 | 6.2 | 5.1 | 9.4 | 9.5 | 9.3 | - | - | 0.82x | 0.36x |
| (a) fixed churn 512 B | 48.5 | 11.3 | 8.7 | 13.4 | 12.7 | 10.0 | - | - | 0.77x | 0.18x |
| (b) KV churn, 4096 live | 39.8 | 16.5 | - | - | 16.2 | 16.5 | - | - | 0.98x | 0.41x |
| (c) phase: 4096 small, free all | 36.4 | 7.4 | - | - | 12.2 | 10.0 | 10.1 | 2.8 | 0.38x | 0.08x |
| (d) frag: 32k long-lived + churn | 38.8 | 13.5 | - | - | - | 14.0 | - | - | 1.04x | 0.36x |
| (e) cross-thread free, 64 B | 61.1 | 201.6 | - | 102.1 | - | - | - | - | 0.51x | 1.67x |
| (f) grow 16 B -> 16 KiB, 1 buffer | 61.3 | 46.8 | - | - | 26.0 | 34.1 | - | 3.1 | 0.07x | 0.05x |
| (f) grow 16 B -> 16 KiB, 16 buffers | 81.1 | 66.4 | - | - | 37.7 | 43.7 | - | 30.3 | 0.46x | 0.37x |

(d) resident memory (`VmRSS` / `VmHWM` above the pre-workload resident
set; the same in both versions within 0.1 MiB):

| contender | requested live | resident at end | peak resident | end / requested |
|---|---:|---:|---:|---:|
| system (glibc) | 22.9 MiB | 26.0 MiB | 26.4 MiB | 1.13x |
| mimalloc | 22.9 MiB | 38.1 MiB | 38.1 MiB | 1.66x |
| span_heap 0.4.1 | 22.9 MiB | 29.3 MiB | 29.3 MiB | 1.28x |
| span_heap 0.4.2 | 22.9 MiB | 29.4 MiB | 29.4 MiB | 1.28x |

What differs from Windows: glibc is 2-4x faster than the Windows heap,
so the `/ system` ratios shrink, but every forge allocator still beats it
everywhere except cross-thread free, where glibc's per-thread caches win.
mimalloc is slower here than natively on (e) (201 ns on two pinned cores;
the report's Windows run used all 16). On Linux the baseline's
mixed-size gap was larger in (d) (1.51x mimalloc) and smaller in (b)
(1.11x); with 0.4.2 both are level with mimalloc. The Linux-only memory
code of the report (`/proc/self/status`) compiled and ran unchanged; this
was its first build.

## SlabOwner after 0.4.3

forge-alloc 0.4.3 replaces `SlabOwner`'s `Mutex<VecDeque>` remote-free
queue with a lock-free intrusive one (as in mimalloc's thread-free list): a
remote free writes the previous queue head into the freed slot and
publishes the slot with one compare-and-swap on a 64-bit word that holds
the newest slot's index and the queue depth; the owner takes the whole
queue with one swap and walks it. No lock, no allocation per drain, and the
owner's `maybe_drain` check reads the depth from the same word.

Windows, `alloc_report`, two runs (min of 15):

| row | 0.4.2 slab_owner | 0.4.3 slab_owner | mimalloc (same runs) | 0.4.3 / mimalloc |
|---|---:|---:|---:|---:|
| (e) cross-thread free, 64 B | 31.8 | 15.8 / 14.9 | 17.1 / 17.0 | 0.92x / 0.88x |
| (a) fixed churn 32 B (owner thread only) | 9.3 | 6.9 / 7.0 | 7.6 / 7.2 | 0.91x / 0.97x |
| (a) fixed churn 512 B (owner thread only) | 10.4 | 8.7 / 8.7 | 13.4 / 13.4 | 0.65x / 0.65x |

The owner-only rows were not a target; `maybe_drain` is now `#[inline]`
and reads one word, which is the likely cause (not profiled).

On WSL2 Linux, row (e) got *slower* in `alloc_report`: pinned to two cores
and alternated with 0.4.2 binaries, 0.4.2 read 80-154 ns and 0.4.3 207-213
ns (mimalloc 176-194 in the same runs). (e) hands blocks over a blocking
channel, and on WSL2 a thread that blocks pays a slow wake-up; a faster
producer fills the channel sooner and blocks more. mimalloc, the fastest
remote free here, sits at the same ~200 ns. To measure the queue itself,
`examples/remote_free_probe.rs` replaces the channel with a spin ring, so
neither thread sleeps (median of 7, two runs each, alternated):

| WSL2 Linux | 0.4.2 | 0.4.3 |
|---|---:|---:|
| allocate + cross-thread free, spin ring, 2 threads unpinned (16 cores) | 66-68 ns | 39-44 ns |
| same, 2 threads pinned to two cores | 66-70 ns | 40 ns |
| remote free, no contention | 13-25 ns | 6-7 ns |
| owner drain, per slot | 5-6 ns | 5-7 ns |

So the Linux (e) row measures scheduling, not the allocator; the probe is
the number to track for `SlabOwner`.

## SizeClassed per-class counts

`SizeClassed::with_class_slots` takes one slot count per class. The (b)
and (d) rows now size each of the 13 classes (16 B to 64 KiB) to the KV
mix: expected live count `mu` plus `8 * sqrt(mu) + 16`
(`kv_class_slots` in the bench). Windows, `alloc_report`, one run, min
of 15:

| | ns/op | reserved | resident at end / requested |
|---|---:|---:|---:|
| (b) uniform counts (before) | 14.6 | 512 MiB | - |
| (b) per-class counts | 14.7 | 11.0 MiB | - |
| (b) mimalloc / `SpanHeap` | 13.6 / 14.6 | - | - |
| (d) per-class counts | 14.5 | 44.3 MiB | 1.42x |
| (d) mimalloc / `SpanHeap` | 14.5 / 12.6 | - | 1.38x / 1.30x |

Speed is unchanged and the reservation drops 46x on (b). (d), which
uniform counts could not run, is now level with mimalloc. Most of its
resident overhead (1.42x) is the power-of-two class rounding, about 1.33x
for this mix; the rest is each class's high-water mark, since slots
touched at a class's peak stay resident. `SpanHeap` remains
faster on (d) and is the choice when the mix is not known up front.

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
  MiB for 2.8 MiB of live data). *(Unreleased: with per-class counts from
  `with_class_slots`, sized to the KV mix, it reserves 11 MiB at the same
  speed, 14.7 vs 13.6 ns; see [SizeClassed per-class
  counts](#sizeclassed-per-class-counts).)*
- (c) phase freed block by block: `SizeClassed` and `SpanHeap` are within
  about 10% of mimalloc. The bulk-free guard gives `SpanHeap` nothing at
  this scale, as expected: it batches decommits, and a 1.3 MiB phase
  decommits nothing.
- (d) memory: `SpanHeap`'s resident set (1.29x the requested bytes) is
  between the Windows heap (1.24x) and mimalloc (1.39x).

**Losses**

- General-purpose mixed sizes: `SpanHeap` is 1.26x mimalloc on (b) (18.4 vs
  14.6 ns) and 1.28x on (d) (19.6 vs 15.3 ns). *(0.4.2: 1.10-1.19x on (b),
  0.88-0.89x on (d); see [SpanHeap after 0.4.2](#spanheap-after-042).)* These are the workloads
  `SpanHeap` exists for (a KV store's per-database heap), and it loses there,
  even though it ties or wins on one size. What differs is the size mix:
  more classes in play, a 1% tail of blocks above 4 KiB, and a larger,
  scattered working set.
- Cross-thread free: `SlabOwner`/`SlabRemote` is 1.9x mimalloc (32 vs 17
  ns per allocate + remote free). Every remote free takes the queue's
  `Mutex` and pushes one entry onto a `VecDeque`; the owner then drains
  under the same lock. mimalloc pushes onto the owning page's atomic
  free list, with no lock. *(0.4.3: lock-free, 0.88-0.92x mimalloc on
  Windows; see [SlabOwner after 0.4.3](#slabowner-after-043).)*
- `SlabOwner` on its own thread costs about 4 ns per op more than the
  `Slab` it wraps (9.3 vs 5.0 ns at 32 B), for the `maybe_drain` check on
  every allocate and the access through the shared `Arc`. *(Unreleased:
  the drain point is precomputed and the drain is out of line. In
  criterion fixed churn at 32 B (Windows, same run) `SlabOwner` went from
  1.49x to 1.39x `Slab` (7.41 to 6.90 us against 4.96 us per batch); at
  512 B it is 9% faster. The remaining gap is not profiled; the
  candidates are the `Arc` indirection and the queue-word load.)*

## Top 3 performance opportunities

1. **Cross-thread frees** (`SlabOwner`/`SlabRemote`, 1.9x mimalloc). Replace
   the mutex-guarded `VecDeque` with a lock-free push: an atomic intrusive
   free list the owner takes with one swap, or per-remote batches handed
   over in one push. That would also take some of the 4 ns owner-side tax
   off the local path, whose `maybe_drain` check could become one relaxed
   load of the list head. This is the largest forge/mimalloc gap in the
   table, and it is the planned "batched cross-thread frees" work.
   *Done in 0.4.3: the atomic intrusive list; (e) is now 0.88-0.92x
   mimalloc on Windows.*
2. **`SpanHeap`'s mixed-size path** (1.26-1.28x mimalloc on (b) and (d)).
   *Done in 0.4.2 (SPAN_HEAP.md §12): the cause was full-run list churn,
   not the decommit policy, huge pages or metadata misses; (d) is now
   0.88x and (b) 1.10-1.19x.*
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
   *Done (unreleased): per-class counts (`with_class_slots`); (b) reserves
   11 MiB instead of 512 and (d) now runs, level with mimalloc. A freeing
   overflow was not built: `SpanHeap` alone is within 2% of `SizeClassed`
   on (b), so for mixes that cannot be bounded the answer is `SpanHeap`.*

## Limits of this baseline

- One machine: native Windows, plus WSL2 Linux (a VM on the same
  machine, noisier) for glibc and `OsPages` over `mmap`/`madvise`. CodSpeed's
  instruction counts track Linux regressions but are not ns/op.
- Single-size and KV-mix distributions are synthetic; the KV mix is uniform
  within each band.
- (e) includes one thread spawn and join per run (about 1-2 ns per op at
  64k ops) and a channel handoff, identical for all three contenders.
- Memory is measured only for (d). mimalloc's and the Windows heap's
  resident sets include memory they keep after frees. `SpanHeap`'s
  includes its default `keep_committed_spans` policy.
