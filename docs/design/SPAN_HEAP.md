# Design: `PageSource` + `SpanHeap` — a growable, decommitting size-classed heap

Status: **r1: reviewed by Determ 2026-12-29; PageSource (§1) approved; M-A done; M-B (SpanHeap small/medium path, counters, §4.1-4.2 policy) implemented 2026-12-29, pending adversarial review** (consumer: Determ / determ-kv per-database heaps).
Date: 2026-12-29.

## 0. Problem and requirements

Determis (on determ-kv) keeps 100-730 MB RSS after `FLUSHALL` because glibc
keeps freed small chunks. The fix is one heap per database. No forge-alloc
primitive fits today: `SizeClassed` has fixed capacity, `ExtendableSlab` holds
one type and takes a `Mutex` plus a linear segment scan on every free, and
nothing decommits (Windows `release_pages` is `MEM_RESET`, which keeps the
commit charge).

Requirements, as agreed with the Determ session:

| # | Requirement | Where addressed |
|---|---|---|
| R1 | Growable, individually freeable, size-classed, single-threaded (no atomics on the hot path); usable as `allocator_api2::Allocator`; hot path comparable to glibc for 16-1024 B | §3, §5, §6 |
| R2 | Empty memory goes back to the OS: Linux `MADV_DONTNEED`, Windows `MEM_DECOMMIT`. Count-based hysteresis, no clocks | §1, §4 |
| R3 | Bulk-free mode: no per-span syscalls while a whole structure is torn down, then one pass per segment | §4.3 |
| R4 | Exact plain counters: `in_use` (class-rounded, deterministic), `committed`, `reserved` | §5 |
| R5 | Free finds the owning span AND the heap from the pointer in O(1) (bare `(ptr, len)` elements need no allocator handle) | §2.2 |
| R6 | Exact classes for 16K / 64K / 256K / 1M log pages; no mmap/munmap per page | §3 |
| R7 | Every failure is `AllocError`; never abort | throughout |

## 1. Layer 1 addition: `PageSource` (forge-alloc-core trait)

`OsBacked` models *one* region with a monotonic commit watermark. A heap that
commits and decommits arbitrary spans inside many aligned reservations needs
a different capability, so this is a new trait. Like `FixedRange`, it is
decoupled from `Allocator`.

```rust
/// Hands out aligned virtual-memory reservations and commits/decommits pages
/// inside them. Implementors own no allocator state.
///
/// # Safety
/// Implementors guarantee: `reserve` returns `len` bytes of address space
/// aligned to `align`, disjoint from every other live reservation; a
/// committed range is readable and writable until decommitted or released;
/// `decommit` and `release` never affect bytes outside the given range.
pub unsafe trait PageSource {
    /// Commit granularity in bytes (OS page size). Power of two.
    fn page_size(&self) -> usize;
    /// Reserve `len` bytes aligned to `align`. `align` is a power of two and
    /// at least `page_size()`; `len` is a multiple of `page_size()`. Not committed.
    fn reserve(&self, len: usize, align: usize) -> Result<NonNull<u8>, AllocError>;
    /// Commit `[ptr, ptr+len)` (page-aligned, inside one live reservation).
    /// Idempotent. `Err` means the range must not be touched.
    unsafe fn commit(&self, ptr: NonNull<u8>, len: usize) -> Result<(), AllocError>;
    /// Give the physical pages (and on Windows the commit charge) of
    /// `[ptr, ptr+len)` back. The range stays reserved; contents are lost.
    /// Returns `false` if the OS refused (e.g. a `VirtualFree` failure): the
    /// caller must then treat the range as still committed.
    unsafe fn decommit(&self, ptr: NonNull<u8>, len: usize) -> bool;
    /// Release a whole reservation previously returned by `reserve(len, _)`.
    /// Returns `false` if the OS refused (the reservation is leaked).
    unsafe fn release(&self, ptr: NonNull<u8>, len: usize) -> bool;
    /// True if `commit` is a no-op (commit happens on first touch). Lets the
    /// heap skip the call entirely on the hot path.
    fn commit_is_implicit(&self) -> bool { false }
}
```

### 1.1 `OsPages` (forge-alloc, `std`, Unix + Windows)

| op | Linux / Unix | Windows |
|---|---|---|
| reserve | `mmap(PROT_READ\|PROT_WRITE, MAP_PRIVATE\|MAP_ANONYMOUS\|MAP_NORESERVE)` of `len + align`, then `munmap` the unaligned head and tail | `VirtualAlloc(NULL, len+align, MEM_RESERVE)`, compute the aligned address, `VirtualFree(MEM_RELEASE)`, `VirtualAlloc(aligned, len, MEM_RESERVE)`; retry up to 8 times if another thread takes the address in between |
| commit | no-op (`commit_is_implicit = true`): demand paging | `VirtualAlloc(ptr, len, MEM_COMMIT, PAGE_READWRITE)` |
| decommit | Linux: `madvise(MADV_DONTNEED)` (RSS drops immediately). macOS / BSD: `MADV_FREE` (lazy; RSS drops under memory pressure). `MADV_FREE_REUSABLE` was rejected: it needs an explicit reuse step, which would make commit explicit on macOS, and Linux is the RSS-sensitive target. Other Unix: `MADV_DONTNEED` | `VirtualFree(ptr, len, MEM_DECOMMIT)`: drops the commit charge |
| release | `munmap` | `VirtualFree(base, 0, MEM_RELEASE)` |

Why not `PROT_NONE` + `mprotect` on Linux: every commit/decommit would split a
VMA. With ~22k spans per 1.4 GB heap that approaches `vm.max_map_count`
(65530). Decommit via `MADV_DONTNEED` keeps one VMA per segment. Caveat: with
`vm.overcommit_memory = 2`, `MAP_NORESERVE` is ignored and the whole
reservation is charged.

OS errors are recorded through the existing `mmap_last_os_error` probe.

### 1.2 `HeapPages` (forge-alloc, `alloc` only)

`reserve` = `alloc::alloc` with the requested layout; `commit` = no-op;
`decommit` = fill with a poison byte (so a use-after-decommit shows up in
tests); `release` = `dealloc`. This is the MIRI and no-syscall test backing.
It also makes `SpanHeap` testable on `no_std + alloc` targets. As a test oracle it checks every range against the live reservations (panicking on a contract violation), counts calls (`PageCalls`), injects reserve / commit / decommit / release failures, and with `explicit_commit()` reports `commit_is_implicit = false` and tracks per-page commit state.

## 2. Address space

### 2.1 Segments and spans

- `SEG = 4 MiB`, reserved aligned to `SEG`. `SPAN = 64 KiB`, so 64 spans per segment.
- **Span 0 is the segment header.** Only its first `round_up(size_of::<SegmentHeader>(), page)`
  bytes are committed (~4-8 KiB), and the rest of span 0 is never used. Cost:
  ≤ 8 KiB committed and 64 KiB of address space per 4 MiB (0.2% committed).
  In return, the data spans are exactly 64 KiB aligned and the class math has
  no special case.
- Spans 1..=63 are data. A **run** is `k ∈ 1..=16` contiguous data spans in one
  segment, holding objects of a single class.

### 2.2 Pointer → span → heap, O(1) (R5)

```
seg  = ptr & !(SEG - 1)          // SegmentHeader
idx  = (ptr - seg) / SPAN        // 1..=63
head = idx - header.span[idx].head_offset   // first span of the run
heap = header.heap               // back-pointer to HeapInner
```

```rust
#[repr(C)]
struct SegmentHeader {
    magic_kind: u32,       // SEGMENT or LARGE (see §3.4); debug-checked
    heap: NonNull<HeapInner>,
    next / prev: Option<NonNull<SegmentHeader>>,   // heap's segment list (creation order)
    free_spans: u64,       // bit i = span i is not in a run
    committed_free: u64,   // bit i = span i is free AND still committed
    span: [SpanMeta; 64],
}
#[repr(C)]
struct SpanMeta {          // ≤ 32 bytes (header ≤ ~2.1 KiB, one 4 KiB page);
                           // only the head span's fields are meaningful
    class: u8,             // index into CLASS table
    head_offset: u8,       // 0 for a head span; i - head for continuation spans
    run_spans: u8,
    _pad: u8,
    live: u16,             // objects allocated
    bump: u16,             // objects ever carved (lazy carving)
    free_head: u16,        // 1-based object index, 0 = empty (same scheme as Slab)
    next_run / prev_run: u16 + segment link   // intrusive non-full list (encoding TBD)
}
```

`HeapInner` lives inside an `Rc` (§6). `SpanHeap` *is* the cheap clonable
handle, so the back-pointer targets the `Rc` interior, which never moves, and
the hot path has one pointer chase (review note 2).

The free path is **`unsafe fn SpanHeap::deallocate_unowned(ptr, layout)`**, an
associated function with no `&self`. It reaches the heap through the header, so
determ-kv's bare `(ptr, len)` elements need no handle. The safety contract is
that the heap must still be alive. The normal `Deallocator::deallocate(&self, …)`
calls the same code. A debug build checks the header's `magic_kind`, so a
pointer from another allocator panics in tests instead of corrupting memory.

**`deallocate_unowned` skips every wrapper** (review note 1). It is sound only
if each wrapper between the caller and the heap is *free-transparent*: its
`deallocate` is a pure forward with no per-free bookkeeping.

| wrapper | free-transparent? |
|---|---|
| `Faulty` | **yes**: `deallocate` forwards unconditionally (it faults only on allocate) |
| `Statistics`, `Watermark` | no: their live/peak counters would drift |
| `PoisonOnFree`, `Canary` | no: the poison / canary check is skipped |
| `Quarantine` | no: the pointer bypasses quarantine, so reuse becomes immediate |
| `CacheJitter`, `SplitMetadata`, `GuardPage` | no: they change the pointer or the layout |

This table goes into the `deallocate_unowned` rustdoc.

## 3. Size classes (R6)

60 classes, stepping 4 per doubling (≤ 25% internal waste, ≤ 12.5% above 2 KiB).
**Every power of two from 16 B to 1 MiB is an exact class**, so 16K / 64K / 256K / 1M
log pages waste nothing.

| range | classes |
|---|---|
| 16..=1024 | 16,32,48,64,80,96,112,128,160,192,224,256,320,384,448,512,640,768,896,1024 (20) |
| 1 KiB..=1 MiB | `2^n · {1.25, 1.5, 1.75, 2}` for n = 10..19 (40) |
| > 1 MiB | LARGE (§3.4) |

Lookup: for ≤ 1024 a 64-entry `u8` table indexed by `(size + 15) >> 4`. Above
that, use `n = usize::BITS - 1 - (size-1).leading_zeros()` plus two mantissa
bits. Branch-light; no loop.

### 3.1 Run size per class

At build time (a `const fn` table) choose the smallest `k ∈ 1..=16` with
`(k·SPAN) mod class ≤ (k·SPAN)/8`. That gives ≤ 12.5% tail waste and keeps the
object count per run ≤ 4096, which fits `u16`. Examples: 40 KiB → k = 5
(8 objects, 0 waste). 1 MiB → k = 16 (1 object). The table is checked by a unit
test and a Kani proof.

### 3.2 Alignment

An object at run base + `i·class` has alignment
`min(largest_pow2_dividing(class), SPAN)`. A request with `align` greater than its
class's natural alignment takes the next class whose natural alignment is
enough. `align > SPAN` takes the LARGE path. `align ≥ SEG` → `AllocError`,
because a LARGE object must start strictly inside the first `SEG` window (§3.4).

### 3.3 Small/medium hot path

```
alloc(size):   c = class(size); r = heap.nonfull[c]
               if r: pop r.free_head, else carve at r.bump; live += 1
                     if live == capacity: unlink r from nonfull[c]
               else: new_run(c)  (cold)
free(ptr):     locate (§2.2); push onto free list; live -= 1
               if live was capacity: link r into nonfull[c]
               if live == 0: retire_run(r)  (cold, §4)
```

No atomics, no locks, no searching. Free-list links are `u16` object indices
written into the freed object (every class is ≥ 16 B).

### 3.4 LARGE (> 1 MiB)

The heap reserves its own `SEG`-aligned mapping of `round_up(HEADER + size, page)`
bytes and commits all of it. The first page holds a `SegmentHeader` with
`magic_kind = LARGE` (back-pointer, length). The object starts at
`base + max(page, align)`, which is `< base + SEG` because `align ≤ SEG/2`
and `page ≤ SEG/2`. A Kani proof and a unit test check this for every
power-of-two alignment up to `SEG/2` (review note 6). The free and pointer paths are identical: `ptr & !(SEG-1)`
always lands on a header, because the object *start* is always inside the first
`SEG` window. Free = `release` (one syscall). Rare by construction: Determ's
largest page is 1 MiB, which is a segment class. No large-object cache in v1.

### 3.5 `grow` / `shrink`

- If the new size maps to the same class, the change is in place (only `requested` changes).
- If a LARGE object's new size fits in its committed mapping, it is in place.
- Otherwise allocate, copy `min(old, new)`, free. On allocation failure the
  original stays valid and the call returns `AllocError`.
- `mremap` for LARGE growth on Linux is deferred.

## 4. Release policy (R2, R3): deterministic, count-based

### 4.1 Span reuse

`new_run(k)` looks through segments in **creation order** (never by address,
so the choice is ASLR-independent):
1. first-fit `k` contiguous bits in `free_spans & committed_free` (already committed, no syscall);
2. else first-fit `k` contiguous bits in `free_spans`, then `commit` that range
   **plus commit-ahead**: extend the commit to the end of that contiguous free
   range, capped at `commit_ahead_spans` (default 16 = 1 MiB) in total. The
   extra spans go into `committed_free` as *prefetched*, not into the retire
   FIFO of §4.2, so the keep budget does not decommit them straight away. This
   is count-based, so still deterministic. Loading 1.4 GB on Windows then costs
   ~1.4k commit calls, not ~22k (review note 3). On Unix, commit is a no-op either way;
3. else reserve a new segment (`reserve` + commit the header page).
   Failure → `AllocError`, with heap state unchanged.

Bit search is a few word operations per segment, done only on the cold path,
over a dense segment table (segment pointer plus a copy of its two bitmaps,
in creation order) rather than the headers themselves: one scan answers both
steps 1 and 2, and touches no header 4 MiB apart. On a 1 GiB heap (256
segments) this took a new-run alloc/free cycle from ~7.8 µs to ~0.3 µs.

### 4.2 Retiring an emptied run

The run's spans return to `free_spans` and stay committed, and the heap counts
`committed_free_spans`. While that count is above `keep_committed_spans`
(default 16 = 1 MiB), the **oldest** retired spans are decommitted: a FIFO
of span ids. Each decommit covers a maximal contiguous range, one syscall.
A segment whose data spans are all free and decommitted is released if more than
`keep_empty_segments` (default 1) such segments exist.

If the OS refuses a decommit or release (the call returns `false`), the span
stays counted as committed (or the segment as reserved), `os_failures` is
incremented, and a debug assertion fires (review note 5).

This depends only on operation counts, never on time, so the same op
sequence gives the same syscalls and the same counters. A store that keeps
flipping between 0 and 1 keys keeps reusing one committed span with no syscalls.

### 4.3 Bulk free (flush)

```rust
let guard = heap.bulk_free();   // RAII, owns a handle clone, nestable (depth counter)
drop(keyspace);                 // runs retire; NO decommit / release syscalls
drop(guard);                    // one pass: per segment, release it if fully
                                // empty, else decommit maximal free ranges,
                                // then apply the keep budgets of §4.2
```

**The cost of ending a guard is O(segments touched during the guard), not
O(all segments)** (Determ r2: the guard is taken on every eviction pass,
DEL/UNLINK/overwrite of a collection, expiry sweep, and compaction drain).
While a guard is active, retiring a run pushes its segment onto a dirty list
(an intrusive link plus a `dirty` flag in `SegmentHeader`, so each segment is
pushed at most once). Ending the guard walks only that list. A guard with no
retired run costs one branch. **Panic-safe**: the pass runs in `BulkFree::drop`,
so it also runs during unwinding. It must not panic itself: debug assertions
inside the pass are skipped while `thread::panicking()`, and OS refusals only
count toward `os_failures`. The heap stays consistent at every step, because a
retired run's spans are already in `free_spans`/`committed_free` before the
pass starts.

A 1.4 GB flush costs ≈ one syscall per segment (~350) instead of ~22k per span.
`heap.trim()` forces the same pass with keep budgets of 0 (decommit
everything free and release every empty segment).

## 5. Counters (R4): plain `Cell<usize>`, exact

| counter | definition | deterministic? |
|---|---|---|
| `in_use` | Σ class size of live small/medium objects + Σ `round_up(size, 4096)` of live LARGE objects (**fixed 4096 constant, not the OS page size**) | yes: depends only on the op sequence and the class table |
| `requested` | Σ `layout.size()` of live objects | yes |
| `committed` | committed data spans · SPAN + header pages + LARGE mappings | yes for a given page size (the header page is OS page-rounded) |
| `reserved` | segments · SEG + LARGE reservations | yes |
| `segments`, `commit_calls`, `decommit_calls`, `release_calls`, `os_failures` | diagnostics (prove the batching works; surface OS refusals) | yes |

`stats()` returns a `SpanHeapStats` snapshot by value.

## 6. Public API

```rust
/// Cheap clonable handle: an `Rc<HeapInner>`, so a clone is a refcount bump.
/// Implements forge `Allocator` and `allocator_api2::alloc::Allocator`
/// directly, so hashbrown, allocator_api2 `Vec` and the forge BTreeMap can
/// all take it. `!Send`, `!Sync`.
#[derive(Clone)]
pub struct SpanHeap<P: PageSource = OsPages> { /* Rc<HeapInner<P>> */ }

impl<P: PageSource> SpanHeap<P> {
    pub fn new(pages: P) -> Self;                         // reserves nothing yet
    pub fn with_config(pages: P, cfg: SpanHeapConfig) -> Self;
    pub fn stats(&self) -> SpanHeapStats;
    /// Owned guard: holds a clone of the handle, no lifetime, so it can live
    /// across `&mut Engine` calls (an eviction pass spanning many victims).
    pub fn bulk_free(&self) -> BulkFree<P>;
    pub fn trim(&self);
    /// `layout` must be the exact `NonZeroLayout` the allocation used.
    pub unsafe fn deallocate_unowned(ptr: NonNull<u8>, layout: NonZeroLayout);
    /// The class-rounded size `layout` gets: exactly what it adds to `in_use`
    /// (4096-rounded for LARGE). `None` if the layout is unsatisfiable
    /// (`align >= SEG`). Pure function of the class table.
    pub fn class_size(layout: NonZeroLayout) -> Option<usize>;
    /// Process-unique heap id (from a global counter, so deterministic in
    /// heap-creation order).
    pub fn id(&self) -> u64;
    /// Id of the heap owning `ptr`, read from its segment header.
    /// Safety: `ptr` was allocated by a live SpanHeap.
    pub unsafe fn owner_id(ptr: NonNull<u8>) -> u64;
}
unsafe impl<P: PageSource> Allocator for SpanHeap<P> { /* + grow/shrink/usable_size */ }


pub struct SpanHeapConfig {
    pub keep_committed_spans: usize,   // default 16
    pub keep_empty_segments: usize,    // default 1
    pub commit_ahead_spans: usize,     // default 16
}
```

`SpanHeap` needs `alloc`; `OsPages` needs `std`. Dropping the last handle
releases every segment. In debug builds, dropping with `in_use != 0` panics
with the counts, except while `std::thread::panicking()`, so an unwinding test
teardown doesn't abort (review note 4). In release
builds the drop proceeds, which leaves any still-held pointers dangling; that is
the contract `deallocate_unowned` documents.

Composition: wrapping it in `Faulty`, `Statistics` or `PoisonOnFree` works as for
any `Allocator`, because `SpanHeap<P>` is itself an `Allocator` (needed for
determ-kv's faulty-allocator DST).

## 7. Verification plan (per CONTRIBUTING + adversarial-review loop)

- **Unit**: the class table (exactness of every power of two, waste ≤ 12.5%,
  object count ≤ 4096), alignment selection, run-size table, the §4 policy
  (exact syscall counts via a counting `PageSource`), bulk-free batching
  (decommit calls = O(segments)), `AllocError` on every injected `PageSource`
  failure with state unchanged.
- **proptest vs a model**: random alloc/free/grow/shrink/bulk/trim sequences.
  Checks: no overlap, alignment holds, contents preserved across grow,
  `in_use`/`requested` equal the model, `committed` equals the model of §4.
- **MIRI**: the whole proptest battery over `HeapPages`.
- **Kani**: pointer → (segment, span, head, object index) arithmetic; class
  lookup ≥ request and alignment-correct.
- **fuzz**: a `fuzz_span_heap` target (operation byte stream).
- **bench** (`forge-bench`): 16-1024 B mixed alloc/free vs `System`. Gate:
  within 1.2× of glibc. Also measure flush of 1.4 GB: wall time and syscall count.
- **RSS proof** (Linux CI, ignored elsewhere): allocate 256 MiB of small objects, free all,
  `trim()`, then assert RSS from `/proc/self/statm` drops to within a small bound.

## 8. Milestones

1. **M-A** `PageSource` trait + `OsPages` + `HeapPages` + tests → adversarial review loop.
2. **M-B** `SpanHeap` small/medium path + counters + policy §4.1-4.2 → review loop. **Implemented** (`crates/forge-alloc/src/layout/span_heap/`); deviations in §10.
3. **M-C** LARGE path, grow/shrink, bulk free, `trim`, allocator_api2 impl → review loop.
4. **M-D** bench + RSS proof + docs (ARCHITECTURE, COMPOSITION_RECIPES, CHANGELOG) → release 0.3.8 (publish only with user confirmation).
5. Then forge-containers `BTreeMap`/`BTreeSet` (separate design).
## 8a. Known platform limits (from the M-A review)

- **Linux overcommit**: with demand paging, physical memory arrives on first touch. Under overcommit that touch can hit the OOM killer instead of returning `AllocError`, so R7 holds for every failure the OS *reports* (refused reserve or commit; on Windows the commit charge is taken up front). Documented on `PageSource` and `OsPages`.
- **Transparent huge pages**: with THP `always`, 4 MiB segments may be backed by 2 MiB huge pages, so residency grows in 2 MiB steps and 64 KiB decommits split them. Resolved in M-A with an optional hint method, `PageSource::advise(ptr, len, PageHint::NoHugePages)` (default no-op; `OsPages` issues `madvise(MADV_NOHUGEPAGE)` on Linux). **Decided in M-B: SpanHeap advises every segment (`SpanHeapConfig::no_huge_pages`, default `true`).** Measured on WSL2 Linux (THP `enabled = madvise`, `defrag = madvise`, `max_ptes_none = 511`), release build, ~256 MiB of 16..=1024 B objects, then ~90% freed in a scattered pattern, then the rest; RSS above the pre-fill baseline, identical over three runs (`tests/span_heap_os.rs`, `thp_rss_*`). THP `always` is emulated without touching the system setting: the page source issues `madvise(MADV_HUGEPAGE)` on each reservation, which makes it eligible exactly as `always` does; the heap's `MADV_NOHUGEPAGE` overrides it as it overrides `always`.

  | mode | advise | full | `AnonHugePages` | after 90% free | all freed |
  |---|---|---|---|---|---|
  | `madvise` (system) | no | 267.7 MiB | 0 | 268.9 MiB | 11.6 MiB |
  | `madvise` (system) | yes | 267.7 MiB | 0 | 268.9 MiB | 11.6 MiB |
  | `always` (emulated) | no | 272.9 MiB | 262 MiB | 274.1 MiB | 13.0 MiB |
  | `always` (emulated) | yes | 267.7 MiB | 0 | 268.9 MiB | 11.6 MiB |

  (`committed` was 257 MiB full and 1 MiB after all frees in every row; the ~11.6 MiB floor is the test's own pointer vector.) Under `always` without the advice every segment is huge-page backed, which costs ~2% (the unused 60 KiB of each header span becomes resident) and ~1.4 MiB more after everything is freed; `MADV_DONTNEED` of 64 KiB spans did split the huge pages and return the memory, so the loss is bounded in this run. Not measured: `khugepaged` re-collapsing a range with decommitted holes (with `max_ptes_none = 511` it may refill up to half of a 2 MiB range), which the advice also rules out. The advice costs one `madvise` per 4 MiB segment and never helps RSS, so it is on by default. Also visible in the data: freeing 90% of objects in a scattered pattern returns nothing (25 MiB `in_use`, 257 MiB committed), because almost every run keeps a live object; only empty runs go back to the OS.
- **macOS**: decommit is lazy (`MADV_FREE`), so `committed` counts what was handed back, not what the OS has reclaimed yet.


## 9. Review resolutions (Determ, 2026-12-29)

- Q1, per-database overrides: not needed; the defaults are fine.
- Q2: `deallocate_unowned` is enough. `KBytes` are immutable (replaced, never grown), so there is no `grow_unowned`.
- Q3: no LARGE cache in v1. Collections grow >1 MiB buffers by doubling (amortized); revisit `mremap` if the bench shows a cost.
- Q4: debug panic on drop with live objects, skipped while `thread::panicking()`.
- Q5: Windows release-and-re-reserve loop.
- Review notes 1-6 are folded in: free-transparency table (§2.2), one-indirection `Rc` handle (§2.2, §6), commit-ahead (§4.1), panicking guard (§6), fallible decommit/release plus `os_failures` (§1, §4.2), LARGE start bound (§3.2, §3.4).
- Determ will require SpanHeap-backed engine allocators once elements are `KBytes`.
- r3 (Determ): owned `BulkFree<P>` guard (no lifetime); `class_size(layout)` for per-category accounting and MEMORY USAGE; `id()` / `owner_id(ptr)` for adoption debug asserts; `deallocate_unowned` takes the exact allocation layout (confirmed: determ-kv frees with the same `Layout(len, 1)`, `len > 22`). The B-tree gets `heap_bytes()` (class-rounded node bytes).

## 10. M-B implementation notes and deviations (2026-12-29)

Built in `crates/forge-alloc/src/layout/span_heap/` (`class.rs`, `segment.rs`, `heap.rs`, `mod.rs`, unit tests in `tests.rs`); integration tests `tests/span_heap_model.rs` (proptest vs a model, Miri-safe), `tests/span_heap_std_compat.rs` (allocator_api2 `Vec` / `Box`, Miri-safe), `tests/span_heap_os.rs` (`OsPages`, THP measurement).

Deviations from the text above, and choices where it left room:

1. **No `P = OsPages` default.** `OsPages` exists only with `std` on Unix / Windows, so a default would not compile elsewhere. `pub type OsSpanHeap = SpanHeap<OsPages>` under that cfg instead.
2. **Gate.** forge-alloc has no `alloc` feature (it always links `alloc`), so `SpanHeap` is compiled wherever `target_has_atomic = "ptr"` holds (the heap id comes from a global atomic counter; `AtomicU64` where available, else `AtomicUsize`). It builds on `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`.
3. **§3 numbers.** The run rule of §3.1 gives 40 KiB → k = 2 (3 objects, 8 KiB = 6.25% tail), not the k = 5 of the example. Four classes per doubling bound internal waste by 20% (e.g. 2049 B → 2560 B), not the 12.5% "above 2 KiB" of §3; ≤ 12.5% is the run tail bound. The tables follow the rules; the unit tests pin both.
4. **`SpanMeta` encoding.** The list links are `Option<NonNull<SpanMeta>>` (the "encoding TBD"); a span also stores its own index (`idx`) and a `flags` word (retire-FIFO membership). Still 32 bytes (`align(32)`, const-asserted); the header is 2112 bytes. `SegmentHeader` adds `heap_id` and an `empty` flag; `magic_kind` is a single `SEGMENT` magic until LARGE exists.
5. **Commit-ahead only with explicit commit.** With an implicit-commit source (Unix) there is no syscall to batch, and counting untouched spans as committed would inflate `committed` and cost `MADV_DONTNEED` calls on memory never touched. So the run alone is counted. If an ahead commit is refused, the heap retries with exactly the run's spans before giving up.
6. **Prefetched spans when a segment empties.** When a retire leaves every data span of a segment free, its prefetched (committed-ahead, never used) spans are queued in the retire FIFO too, so the keep budget can return them and the segment can be released. Otherwise they would stay committed until the heap drops.
7. **Which spans a decommit covers.** Each decommit takes the oldest queued span and extends it over queued neighbours in the same segment (right, then left), up to the number of spans over budget: one syscall per contiguous range, never below the budget. A neighbour may be younger than other queued spans.
8. **Refused decommit.** The spans leave the FIFO and stay committed-free (like prefetched spans; reusable without a commit, re-queued only when a later retire empties their segment). This keeps the loop finite; the spans stay counted in `committed`. If the segment was already fully free when the decommit was refused, nothing re-queues them until a run is placed there and retired again, so that segment keeps those spans committed and is not released before the heap drops.
9. **Release choice.** When a segment becomes empty and more than `keep_empty_segments` are empty, that segment is released. A refused release leaves it linked, empty and counted.
10. **Counters.** `commit_calls` / `decommit_calls` / `release_calls` count successful calls only, so a failed allocation leaves `stats()` unchanged. `os_failures` counts refused `decommit` / `release` calls, including the cleanup release of a fresh segment after a refused commit (the only case where a failed allocation changes `stats()`). `SpanHeapStats` is `#[non_exhaustive]`.
11. **`class_size`** returns `None` for anything this build cannot serve (size above 1 MiB or alignment above 64 KiB) until LARGE exists, rather than the 4096-rounded LARGE size.
12. **Extra API.** `SpanHeapConfig::no_huge_pages` (§8a), `SpanHeap::config()`, `SpanHeap::page_source()`, a `Debug` impl. A page source with a page size above 64 KiB makes every allocation fail (spans must be page multiples).
13. **Free path provenance.** `free` and `owner_id` reach the segment header through `with_exposed_provenance` (the segment base is exposed when reserved), so a pointer with narrower provenance (an `allocator_api2::boxed::Box`, which Miri retags) still reaches the header. Miri runs it clean.
14. **Drop check placement.** The debug "live objects" panic runs in the handle's `Drop` when it is the last one; the `Rc` field is dropped afterwards (also during that panic's unwind), so the segments are still released.
15. **Not done in M-B:** Kani proofs (§7) and the `fuzz_span_heap` target; the class / pointer properties they cover are checked exhaustively by unit tests instead.
