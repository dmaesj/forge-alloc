# Design: `PageSource` + `SpanHeap` — a growable, decommitting size-classed heap

Status: **r1: reviewed by Determ 2026-12-29; PageSource (§1) approved; M-A done; M-B (SpanHeap small/medium path, counters, §4.1-4.2 policy) implemented 2026-12-29; §4.2 policy revised and §4.4 added 2026-12-30 after a performance audit (§11); M-C (LARGE path, bulk free, `trim`, direct allocator_api2 impl) implemented 2026-12-30, pending adversarial review (deviations in §10, M-C); eviction order and segment release revised after Determ's M-C review (§10, notes 25-27); M-D (bench gate, RSS proof, docs) done 2026-12-30: results in §11.1, notes 28-32 in §10; mixed-size churn profiled and the fast path changed for 0.4.2 on 2027-01-01 (§12)** (consumer: Determ / determ-kv per-database heaps).
Date: 2026-12-29 (revised 2026-12-30, 2027-01-01).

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
free(ptr):     locate (§2.2); check r.class == c (every build, §4.4)
               push onto free list; live -= 1
               if live was capacity: link r into nonfull[c] at the tail
                             (ahead of a run cached in place; §12)
               if live == 0: cache r as class c's empty run, or
                             retire_run(r) if c already has one  (cold, §4)
```

No atomics, no locks, no searching. Free-list links are written into the
freed object (every class is ≥ 16 B): `u16` object indices until 0.4.2,
`u32` offsets from the segment base since (§12).

### 3.4 LARGE (> 1 MiB)

*As built in M-C (§10, notes 18-20, 22): the object starts at `round_up(header pages, align)`; a LARGE layout is also any alignment above `SPAN`; a refused release keeps the reservation for `trim` / drop.*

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

- If the new size maps to the same class, the change is in place (only `requested` changes), after the free path's checks on the old block and layout (§4.4).
- If a LARGE object's new size fits in its committed mapping, it is in place.
- Otherwise allocate, copy `min(old, new)`, free. On allocation failure the
  original stays valid and the call returns `AllocError`.
- `mremap` for LARGE growth on Linux is deferred.

## 4. Release policy (R2, R3): deterministic, count-based

### 4.1 Span reuse

`new_run(k)` for class `c` first takes `c`'s **cached empty run** if it has
one (§4.2): the run is reset (`bump = 0`, empty free list) and goes back on
`nonfull[c]`, with no search, no carve of new spans and no syscall.
Otherwise it looks through segments in **creation order** (never by address,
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

The search runs only on the cold path, over a dense segment table
(segment pointer, creation sequence number `seq` and a copy of its two
bitmaps, sorted by `seq`, which is creation order)
rather than the headers themselves, and it touches no header 4 MiB apart. A
linear scan of that table took a new-run alloc/free cycle on a 1 GiB heap
(256 segments) from ~7.8 µs to ~0.3 µs; since M-D, above 16 segments
(`LINEAR_SCAN_MAX`; up to that the scan is cheaper), a two-level bitmap
index per run length answers steps 1 and 2 with the same choice in a few
word operations (one summary word covers 4096 segments, 16 GiB; note 32).
The index is refreshed lazily (`sync` marks the entry dirty; the search
recomputes dirty entries before reading it) and shifted on `Vec::remove`
(O(segments / 64)).

A segment finds its own entry by binary search on the `seq` in its header,
so releasing a segment is that search plus one contiguous `Vec::remove`,
with no other header written (§10, note 26).

### 4.2 An emptied run: the class cache, the retire FIFO, the keep budget

*Revised 2026-12-30 (performance audit P-1 / P-2); the M-B rule was "decommit
the oldest retired span as soon as the count exceeds a 16-span budget".
Eviction order revised again 2026-12-30 after Determ's review (§10, note
25): queued spans before cached runs; it was cached runs first.*

**Class cache.** When a run's last object is freed and its class has no
cached run, the run stays whole as that class's **cached empty run**
(at most one per class). The next `new_run` of the class reuses it (§4.1).
So a transient object in an otherwise empty class costs no run creation,
no retire and no syscall per cycle. While cached, the run head records
`FREE_CLASS`, so a free into it fails the free path's class check (§4.4).

**Retire FIFO.** Otherwise the run is *retired*: its spans return to
`free_spans`, stay committed, and are queued, oldest first, in the heap's
retire FIFO (a per-segment `queued` bitmap mirrors membership).

**Keep budget.** `held` = queued spans + spans of cached runs. When `held`
exceeds `keep_committed_spans` (default **64 = 4 MiB**), one pass decommits
until `held` is at most **`keep_committed_spans / 2`** (the target):

1. **Queued spans first, by segment:** take the segment of the oldest
   queued span (the FIFO head) and decommit that segment's queued spans in
   **address order**, lowest first, one call per maximal contiguous range,
   until the target is reached or the segment has none left; repeat with
   the new FIFO head.
2. **Then, only if nothing is queued and `held` is still over the target,
   cached runs, oldest cached first** (by a per-class caching stamp; note 30).
   An evicted run is freed and its spans queued (after any spans of its
   segment that become queued because the segment is now unused, note 6),
   and step 1 decommits them, merged with adjacent queued spans of that
   segment.

FIFO order picks the segment; address order picks the spans inside it and
merges them. Queued spans go before cached runs because a burst that
retires many runs of one class should pay for itself out of its own
retired spans: evicting the other classes' cached runs first would make
each of them pay `new_run` (and on a large heap the segment-table scan)
again on its next allocation, for no saving in memory. Cached runs still
count toward `held`, so the bound on committed free memory is unchanged.
The cost is at most one more call in a pass that must also evict a cached
run: its spans can no longer share a call with queued neighbours
decommitted earlier in the pass (a teardown to zero pays one extra call
for the class's cached run). Decommitting down to half the budget is what makes merging
possible: a pass returns many spans at once, so adjacent ones share a call,
where a rule that only removes the one-retire excess pays a call per retire
(the audit measured ~33 calls per 4096-object burst at the old 16-span
budget). A burst that frees up to `keep_committed_spans` spans of runs makes
no syscall at all.

A segment whose data spans are all free and decommitted is released if more
than `keep_empty_segments` (default 1) such segments exist. A cached run
keeps its segment in use, so a segment is released only after its cached
run is evicted (or when the heap drops: dropping releases every segment,
cached runs included).

If the OS refuses a decommit or release (the call returns `false`), the span
stays counted as committed (or the segment as reserved), `os_failures` is
incremented, and a debug assertion fires (review note 5).

**Determinism.** Every choice above is a function of the operation sequence
(cache order, FIFO order, span indices inside a segment, segment creation
order), never of time or of addresses across segments, so the same op
sequence gives the same placement (segment slot and offset), the same
syscalls and the same counters. A store that keeps flipping between 0 and 1
keys keeps reusing one cached run with no syscalls.

### 4.3 Bulk free (flush)

*As built in M-C (§10, notes 16, 17, 21, 24): the end-of-guard pass is the §4.2 keep pass run once (no dirty list); `trim` releases down to `keep_empty_segments`.*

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
everything free and release every empty segment). Both must handle the
class cache of §4.2: a retire during a guard may still cache its run
(caching makes no syscall), the end-of-guard pass applies the keep budget
(queued spans first, cached runs only if still over), and `trim` evicts every cached run before
decommitting.

### 4.4 Free-path class check

`free` compares the run head's recorded class with the class computed from
the `deallocate` layout, in every build (one compare and a predicted
branch; measured at 0-0.8 ns). A mismatch panics with "SpanHeap: deallocate
layout does not match the allocation's size class" before any counter
changes, instead of corrupting `in_use` and the run's free list. A free or
cached run records `FREE_CLASS`, so a free into one (a double free of a run's
last object) also panics ("... whose run is empty or free (double free?)"),
until those spans are reused by another run or the segment is released.
A layout that maps to no class is a LARGE layout (§3.4): its free checks the
LARGE header instead (note 19), and a LARGE layout for a size-class block, or
one no block can have, panics with the mismatch message too.
The magic, object-start and live-count checks stay debug-only.

`grow` / `shrink` make the same checks on `(ptr, old)` before any change,
on every path: an in-place resize within a class runs the free path's
lookup (class check in every build; re-entry, magic, object start and live
count in debug builds), an in-place LARGE resize the LARGE header check,
and a move runs all of the free's checks before it allocates (so none can
fire once the new block exists). A wrong `old` layout, a block of another
heap (debug builds) or a double-freed last object therefore panics with
nothing changed, as it would in a free. The in-place check adds one
header lookup and a compare to a path that otherwise only updates a
counter.

## 5. Counters (R4): plain `Cell<usize>`, exact

| counter | definition | deterministic? |
|---|---|---|
| `in_use` | Σ class size of live small/medium objects + Σ `round_up(size, 4096)` of live LARGE objects (**fixed 4096 constant, not the OS page size**) | yes: depends only on the op sequence and the class table |
| `requested` | Σ `layout.size()` of live objects | yes |
| `committed` | committed data spans · SPAN + header pages + LARGE mappings | yes for a given page size (the header page is OS page-rounded) |
| `reserved` | segments · SEG + LARGE reservations | yes |
| `segments` (LARGE not included), `large_reservations`, `commit_calls`, `decommit_calls`, `release_calls`, `os_failures` | diagnostics (prove the batching works; surface OS refusals) | yes |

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
    /// Process-unique heap id (from a global counter). Identity only: the
    /// value depends on the process-wide, cross-thread order of heap
    /// creation, so it must never feed hashing, ordering or any
    /// replay-visible state; compare ids for equality only.
    pub fn id(&self) -> u64;
    /// Id of the heap owning `ptr`, read from its segment header.
    /// Safety: `ptr` was allocated by a live SpanHeap.
    pub unsafe fn owner_id(ptr: NonNull<u8>) -> u64;
}
unsafe impl<P: PageSource> Allocator for SpanHeap<P> { /* + grow/shrink/usable_size */ }


pub struct SpanHeapConfig {
    pub keep_committed_spans: usize,   // default 64 (4 MiB; was 16 in M-B)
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
3. **M-C** LARGE path, grow/shrink, bulk free, `trim`, allocator_api2 impl → review loop. **Implemented** 2026-12-30; deviations in §10 (M-C).
4. **M-D** bench + RSS proof + docs (ARCHITECTURE, COMPOSITION_RECIPES, CHANGELOG) → release 0.3.8 (publish only with user confirmation). **Done** 2026-12-30 (not released): gate table and RSS results in §11.1, implementation notes 28-32 in §10.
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
4. **`SpanMeta` encoding.** The list links are `Option<NonNull<SpanMeta>>` (the "encoding TBD"); a span also stores its own index (`idx`) and a `flags` word (`FLAG_CACHED` on a cached run's head, which then keeps its class index in `bump`). Still 32 bytes (`align(32)`, const-asserted); the header is 2112 bytes. `SegmentHeader` adds `heap_id`, an `empty` flag, its segment-table `slot` (replaced by a creation `seq`, note 26) and a `queued` bitmap (retire-FIFO membership, a subset of `committed_free`); `magic_kind` is a single `SEGMENT` magic until LARGE exists.
5. **Commit-ahead only with explicit commit.** With an implicit-commit source (Unix) there is no syscall to batch, and counting untouched spans as committed would inflate `committed` and cost `MADV_DONTNEED` calls on memory never touched. So the run alone is counted. If an ahead commit is refused, the heap retries with exactly the run's spans before giving up.
6. **Prefetched spans when a segment empties.** When a retire (or a cached-run eviction) leaves every data span of a segment free, its prefetched (committed-ahead, never used) spans are queued in the retire FIFO too, so the keep budget can return them and the segment can be released. Otherwise they would stay committed until the heap drops.
7. **Which spans a decommit covers.** Superseded on 2026-12-30 by the rule of §4.2 (per segment chosen by the FIFO head, queued spans in address order down to half the budget; cached runs then, or, before note 25, first). M-B's rule took the oldest queued span and extended it over queued neighbours only up to the excess, so each retire over budget paid its own call.
8. **Refused decommit.** The spans leave the FIFO and stay committed-free (like prefetched spans; reusable without a commit, re-queued only when a later retire or eviction empties their segment). This keeps the loop finite; the spans stay counted in `committed`. If the segment was already fully free when the decommit was refused, nothing re-queues them until a run is placed there and retired again, so that segment keeps those spans committed and is not released before the heap drops.
9. **Release choice.** When a segment becomes empty and more than `keep_empty_segments` are empty, that segment is released. A refused release leaves it linked, empty and counted.
10. **Counters.** `commit_calls` / `decommit_calls` / `release_calls` count successful calls only, so a failed allocation leaves `stats()` unchanged. `os_failures` counts refused `decommit` / `release` calls, including the cleanup release of a fresh segment after a refused commit (the only case where a failed allocation changes `stats()`). `SpanHeapStats` is `#[non_exhaustive]`.
11. **`class_size`** returned `None` for anything M-B could not serve (size above 1 MiB or alignment above 64 KiB). Superseded in M-C: it returns the 4096-rounded LARGE size, and `None` only for an alignment of `SEG` or more.
12. **Extra API.** `SpanHeapConfig::no_huge_pages` (§8a), `SpanHeap::config()`, `SpanHeap::page_source()`, a `Debug` impl. A page source with a page size above 64 KiB makes every allocation fail (spans must be page multiples).
13. **Free path provenance.** `free` and `owner_id` reach the segment header through `with_exposed_provenance` (the segment base is exposed when reserved), so a pointer with narrower provenance (an `allocator_api2::boxed::Box`, which Miri retags) still reaches the header. Miri runs it clean.
14. **Drop check placement.** The debug "live objects" panic runs in the handle's `Drop` when it is the last one; the `Rc` field is dropped afterwards (also during that panic's unwind), so the segments are still released.
15. **Not done in M-B:** Kani proofs (§7) and the `fuzz_span_heap` target; the class / pointer properties they cover are checked exhaustively by unit tests instead.

### M-C implementation notes and deviations (2026-12-30)

Built in the same module (`heap.rs`: LARGE path, guard, `trim`; `mod.rs`: `BulkFree`, `trim`, the direct `allocator_api2` impl); tests in `tests.rs`, `tests/span_heap_model.rs` (LARGE blocks, guards and `trim` against the model), `tests/span_heap_std_compat.rs` (direct impl), `tests/span_heap_os.rs` (LARGE, guard and `trim` over `OsPages`).

16. **End of a guard = the §4.2 keep pass, no dirty list.** §4.3 said: per dirty segment, release it if empty, else decommit its maximal free ranges, then apply the budgets. As built, retires inside a guard skip the budget, and ending the last guard runs the §4.2 pass once: queued spans segment by segment (the segment of the FIFO head), in address order (cached runs, oldest first, only if still over the target; cached runs first until note 25), one call per maximal contiguous range, down to `keep_committed_spans / 2`; segments left fully decommitted are released beyond `keep_empty_segments`. Why: the retire FIFO already lists exactly the spans retired (in retire order) and the pass costs O(calls it makes), never O(all segments), so a dirty list adds nothing. And Determ takes a guard on every eviction pass, DEL and expiry sweep (r2): decommitting *everything* a small guarded DEL freed would refault on the next insert, the P-1 cost of §11. A flush still returns all but `keep/2` spans (2 MiB by default) in about one call per segment; `trim()` returns the rest. A guard with nothing over budget costs one branch.
17. **`trim` keeps `keep_empty_segments`.** §4.3 said `trim` uses keep budgets of 0 and releases every empty segment. As agreed with Determ, it ignores `keep_committed_spans` but releases fully decommitted segments only down to `keep_empty_segments`, and it decommits every committed free span, not only queued ones: cached runs, retired spans, spans committed ahead (§4.1) and spans left by an earlier refused decommit. So afterwards only spans of runs with live objects, header pages (at most `keep_empty_segments` segments with nothing live) and live LARGE blocks stay committed. Order: segments in creation order, ranges in address order. A refusal is counted and the pass goes on; the debug assertion fires once, after the pass. `trim` inside a guard returns what the guard has let accumulate; later frees in that guard wait for its end. It also retries the release of LARGE reservations whose release was refused (note 20).
18. **LARGE geometry.** The object starts at `round_up(header pages, align)` (§3.4 said `max(page, align)`; the same for page ≥ 4 KiB, but the 2144-byte header needs several pages on a smaller page size). The reservation is `round_up(offset + round_up(size, 4096), page)` bytes, so the reported length (`round_up(size, 4096)`, also `class_size` and the `in_use` share) always fits, whatever the page size. `align >= SEG` is refused (`AllocError`, `class_size = None`); a page size above `SPAN` fails LARGE too. A LARGE header is a `SegmentHeader` with magic `LARGE` whose 64 span entries record a `LARGE_CLASS` marker, so a free of a LARGE block with a size-class layout fails the ordinary class check (§4.4) with no extra branch, and LARGE detection on the free and allocate paths is the branch that used to reject an unserved layout: the size-class path gains no instruction. The header grew from 2112 to 2144 bytes (`large_freed`, `large_len`, `large_size`); LARGE reservations live in a separate table (swap-remove, `large_slot` in the header), not in the segment table, and are not counted in `segments` (new `SpanHeapStats::large_reservations`). No `NoHugePages` advice: a LARGE block is never partly decommitted. With an implicit-commit source the whole reservation still counts in `committed`.
19. **LARGE free check.** In every build: the header must be a LARGE header (a LARGE or unservable layout for a size-class block panics with the class-mismatch message), its 4096-rounded size must equal the layout's, and the object offset must equal the one the layout's alignment gives; all before any counter changes. `requested` subtracts the caller's size, like the size-class path.
20. **Refused LARGE release** (clause 7). The block is freed (counters updated), the reservation is kept, still counted in `committed` / `reserved`, flagged `large_freed`, and `os_failures` counts it (debug assertion as usual). `trim` and the heap's drop retry the release. A second free of that block panics ("double free"); once the reservation is released, a double free is undefined behaviour like any other.
21. **LARGE free inside a guard is released at once.** Each LARGE block is its own reservation, so deferring its release batches nothing.
22. **LARGE resize (§3.5).** In place iff the new size needs the same reservation length (only `in_use` / `requested` change). For growth that is the design's "fits in its committed mapping"; a shrink that would free pages moves instead (allocate, copy, release), so shrinking a 100 MiB buffer to 2 MiB gives 98 MiB back rather than keeping it committed. Moves between LARGE and a size class copy as before.
23. **Direct `allocator_api2::Allocator` impl.** Every method forwards to `StdCompat<&SpanHeap<P>>`, so blocks report exactly `layout.size()` and behave as `StdCompat<SpanHeap>` does, except an alignment-changing `grow` / `shrink` / `grow_zeroed`: it moves the block the same way, but through the heap's own move, which runs every free-path check before it allocates and frees the old block with the debug refusal assertion off (as the forge `grow` / `shrink` do), so nothing but a panicking `PageSource` can panic once the new block exists. `StdCompat<SpanHeap>`'s generic move frees with a plain `deallocate` and keeps the assertion. Not feature-gated: `allocator-api2` is an unconditional dependency of both crates and the existing `StdCompat` impl is not gated, so there is no gate to follow. With both traits in scope, method calls on a `SpanHeap` are ambiguous; call through the trait path.
24. **Guard API.** `SpanHeap::bulk_free(&self) -> BulkFree<P>` (`#[must_use]`, owns a handle, nests via a depth counter, `BulkFree::heap()`), `SpanHeap::trim(&self)`. The depth is decremented before the pass, so a panic in it leaves the heap out of bulk mode. Leaking a guard leaks its handle, so the heap is never dropped and its segments and LARGE reservations are never released (the budget also stays suspended; `trim` still works). The end-of-guard pass skips its refusal assertion while unwinding only with `std`; without it the panic state cannot be queried.

`forge-bench` `span_heap` before M-C (`94b3bad`, criterion medians per alloc + free pair, Windows 11 native): (a) LIFO 13.9 ns, (b) random free 15.3 ns, (c) churn 81 ns. The size-class paths gain no branch (LARGE takes the branch that rejected unserved layouts); the after-M-C run is pending.

### Revision after Determ's M-C review (2026-12-30)

25. **Eviction order: queued spans before cached runs** (§4.2). The pass used to evict every cached run, oldest first and across all classes, before touching the retire FIFO, so one large free burst in a single class cost every other class its cached run, and each of them paid `new_run` again on its next allocation. Now the pass decommits queued spans first (FIFO picks the segment, address order and merging inside it, as before) and evicts cached runs, oldest first, only if `held` is still over the target. Cached runs still count toward `held`, so the cap on committed free memory is unchanged; `trim` is unchanged (it returns everything). The old eviction's own merge (decommit the evicted run's lowest spans in one call, extended over adjacent queued spans once the last cached run went) is gone rather than reworked: an eviction now only happens with the FIFO empty, so it frees the run and queues its spans (after any of the segment's spans that become queued because the segment is now unused, note 6), and the queued pass decommits them in address order, which merges the run with those neighbours in one call. Cost: a pass that has to evict a cached run cannot merge it with queued neighbours decommitted earlier in the same pass, so a teardown to zero pays one more call for the class's cached run (`bulk_free_defers_to_one_call_per_segment`: 3 segments now 4 calls, not 3). Placement and syscalls still depend only on the operation sequence.
26. **Segment release in O(log segments), placement unchanged.** The header's `slot: u32` (the entry's index in the segment table, rewritten in every later header when a segment was released: O(segments) scattered header writes per release) is replaced by a creation sequence number `seq: u64`, stored in the header and in the table entry; LARGE headers keep their LARGE-table index in a separate `large_slot: u32`. The table stays sorted by `seq`, which is creation order, so the run search and therefore placement are exactly as before. A segment finds its entry with `binary_search_by_key` on `seq` (`sync`, release); release is that search plus `Vec::remove` (one contiguous move), with no header written. `check_invariants` and the debug table check verify the sort order and `seq` against each header. The header stays 2144 bytes on 64-bit targets (`seq` takes `slot`'s place and its padding; `large_slot` fits in the padding before the 32-byte-aligned span array). Every `sync` (once per run built, retired or decommitted, all cold paths) is now a binary search instead of an index.
27. **Doc and test items.** `class_size` documents that it can return `Some` for a layout allocation still refuses (page size above 64 KiB, so no header fits; a LARGE reservation length that overflows), which no live block can have. `SpanHeapStats::committed` documents that a LARGE block counts its whole reservation (header pages, alignment gap, untouched pages), so `committed` is not `in_use` plus a constant. New test `trim_with_survivors_keeps_live_runs_and_returns_the_rest`.

`forge-bench` `span_heap`, Windows 11 native, criterion medians (before = `4fe382b`, after = this revision, same machine, run back to back): two alternating before/after runs, ns per alloc + free pair (per iteration for the release case).

| workload | before (run 1 / run 2) | after (run 1 / run 2) |
|---|---|---|
| (a) mixed 16-1024 B, 4096 LIFO | 16.0 / 17.0 | 16.0 / 15.9 |
| (b) mixed 16-1024 B, 4096 random free | 18.2 / 19.0 | 18.9 / 18.9 |
| (c) churn, 100k live | 119 / 153 | 144 / 143 |
| one-object cycle, empty heap, 64 B | 27.0 / 27.8 | 26.7 / 26.9 |
| one-object cycle, empty heap, 64 KiB | 27.3 / 27.8 | 27.5 / 27.6 |
| one-object cycle, 1 GiB pre-filled, 64 B | 26.4 / 27.1 | 27.2 / 26.2 |
| one-object cycle, 1 GiB pre-filled, 64 KiB | 27.7 / 28.2 | 27.4 / 27.4 |
| release: empty the 8 oldest of 256 segments in a guard, end it (µs per iteration) | 757 / 790 | 672 / 689 |

(a), (b) and the one-object cycles make no budget pass and do not touch the changed code; they are unchanged within noise. Churn (c) varies run to run as before (§11). The release case is ~12% faster: the guard's end makes ~8 decommits and 6 releases, whose syscalls dominate; what went is the renumbering of up to ~250 headers 4 MiB apart per release.

### M-D implementation notes (2026-12-30)

28. **The Linux 1 KiB fill gap was the bench, not the heap.** The `fill` bench (512 MiB of 1 KiB blocks, then free) read 605 ns per allocation for `SpanHeap` against 99 ns for glibc on WSL2. Measured with a probe (`getrusage` fault counts, `strace -c`; `perf` is not available in this WSL2 kernel): the fill is page-fault bound for every allocator. A fresh fill takes ~131k minor faults (one per 4 KiB page) for both `SpanHeap` and glibc, at ~2 µs each on WSL2 (the VM backing guest memory; a write fault, a refault after `MADV_DONTNEED` and `MADV_POPULATE_WRITE` in 64 KiB, 1 MiB or 4 MiB batches all cost the same ~2 µs per page), so ~500 ns per 1 KiB object whoever allocates it. Syscalls are not the cost: the `SpanHeap` fill makes 128 `mmap` reservations (plus the trims), 128 `MADV_NOHUGEPAGE` and ~380 `MADV_DONTNEED` while freeing, about 0.1 s in all; glibc makes ~4k `brk` calls. `MADV_NOHUGEPAGE` is not the cost either (THP is `madvise` here, so glibc gets no huge pages; letting THP back the segments cut the faults to 261 but the fill still cost 210-540 ns per object, the cost being the fresh memory itself). The bench gave `SpanHeap` a new heap per iteration (all faults) and glibc the memory retained from the preceding 1 GiB `pingpong` prefill, which criterion's later allocations pinned below the top of the heap (no faults). Run alone, the old bench read `SpanHeap` 383 ms against glibc 443 ms. With retained memory on both sides, the hot path fills at ~50 ns per object against glibc's ~68 ns. The bench now measures both states explicitly (`fresh`: new heap / glibc after `malloc_trim(0)`; `retained`: the default heap, a heap with `keep_committed_spans = usize::MAX`, and glibc with a pinned top); the default heap's refill pays the faults again because it gave the memory back, which is the RSS policy and not overhead. Nothing in the heap changed for this.
29. **SpanMeta: `live`, `bump`, `free_head` are `u32`; `flags` is gone.** As adjacent `u16`s, the allocation path stored `bump` with a 2-byte store and LLVM loaded `live` with a 4-byte load covering it, a store-forwarding stall on every carve from a fresh or reset run (`new_run` also reset `bump` + `free_head` with one 4-byte store that crossed an 8-byte boundary). Each field now has its own aligned 4-byte slot; the struct is still 32 bytes (the 4 bytes of padding and `flags` paid for it). `flags` held only `FLAG_CACHED`, which only debug checks read: a run is cached iff it is `cached[c]`. In-object free-list links stay `u16` (at most 4096 objects per run).
30. **Cached runs: an age stamp instead of a list, and caching in place.** The transient-object cycle (allocate and free one object in a class that holds nothing else, the `pingpong` bench) cost 26 ns against glibc's 15.6 on WSL2 (1.7×), all of it in the cached-run transition: free unlinked the run from `nonfull[c]` and appended it to a cross-class cache list, the next allocation unlinked it and pushed it back. Now (a) eviction order (oldest cached first) comes from a per-class `cache_age` stamp, taken from a heap counter when the run is cached; eviction and `trim` scan the 60 classes for the smallest (cold paths), so caching and reusing a run touch no links. (b) A run that empties while it is the tail of `nonfull[c]` (in particular the only run on it) stays there as the cached run, reset to object 0 (`class = FREE_CLASS`, so the free path's class check still catches a double free into it). The allocation that reaches it revives it (one branch on the allocation path, `live == 1`, plus a class load only for a run's first object). Placement is unchanged: a tail is reached only after every run ahead of it is full, exactly when `new_run` would have taken it off the list; eviction and `trim` unlink it first. The free fast path gains nothing; `retire_run` is a small leaf (the FIFO case and the budget pass are out of line, the pass behind a `held > keep` check). New tests: `cached_in_place_keeps_placement_and_list_order`, `cached_in_place_run_leaves_its_list_on_eviction_and_trim`, `double_free_into_run_cached_in_place_panics`; every existing placement, syscall-count and model test passes unchanged.
31. **RSS proof** (§7): `tests/span_heap_rss.rs`, one test in its own binary (Linux statm, Windows working set via `K32GetProcessMemoryInfo`; not on macOS, whose `MADV_FREE` is lazy; not under Miri). It fills 256 MiB of mixed 16..=1024 B objects, frees everything, trims, for one heap (plain frees) and for 17 heaps (one bulk-free guard each, as Determ flushes), and asserts that `committed` after `trim` is exactly one header page per heap and that RSS is back within that plus 4 MiB of slack. It prints the system allocator's numbers for the same sequence (free all, then `malloc_trim(0)`; with and without a block allocated after the fill pinning the top). Results in §11.1.
32. **Run search: a segment index above 16 segments, the same choice.** `new_run` scanned the segment table in creation order (about ten instructions per segment), so on a 1 GiB heap (256 segments) a 64 KiB alloc/alloc/free/free cycle that needs a fresh run every time cost ~210-250 µs per 1000 allocations on WSL2. `fit.rs` adds a two-level bitmap per run length `k` (1..=16) and kind (committed free, free): bit `i` is set iff table entry `i` has `k` contiguous spans of that kind, plus one summary bit per 64-entry word. The lowest set bit is the entry the creation-order scan picks, so placement and syscalls are unchanged. The words of all 32 maps are interleaved (`Vec<[u64; 32]>`, one row per 64 entries), so the segment push reserves two vectors (before the `PageSource` reserve) and a bit flip touches one row. `Vec::remove` of a released segment shifts every map down one bit with carry, O(segments / 64), on that cold path. Maintenance is lazy: `sync` (every run take and retire) only ORs the entry's bit into a dirty bitmap, and the search recomputes the dirty entries' run lengths (a branch-light binary search over doubled masks) before reading the index. The first, eager version recomputed them in every `sync` and slowed the same cycle on a one-segment heap from ~26 to ~38-44 µs. Callgrind put the refresh plus lookup at ~160 instructions more than a one-segment scan, so up to 16 segments (`LINEAR_SCAN_MAX`, 64 MiB) `new_run` still scans; test builds always do both and assert the same choice. Results (WSL2, `pingpong/*/64k_pair`, µs per 1000 allocations, interleaved runs): one segment 24-28 before, 27-29 after; 1 GiB 207-250 before, ~62 after. Most of the rest on the large heap is the existing O(log n) `seg_index` search in `take_run` and `retire_to_fifo` (~90 instructions each at 256 segments). Checks: `check_invariants` and the debug table check verify every bitmap, summary bit and stored run length against the table; `fit` unit tests check the index against a model with removals at the front, the middle and word boundaries, and `longest_run` against the shift-and-AND loop; `segment_search_index_matches_linear_scan` drives a heap past 64 and 128 segments with front, middle and word-boundary releases and compares the two choices at every `new_run`.

## 11. Policy revision after the performance audit (2026-12-30)

The audit found two policy costs. **P-1:** at the old 16-span budget, a free
burst over 1 MiB decommitted and the next burst refaulted; retire order
interleaves spans, so each 4096-object batch made ~33 barely merged
decommit calls (161-194 ns per alloc/free pair, against 11.7 ns with a large
budget). **P-2:** the 1 → 0 free retired the run at once, so a transient
object in an otherwise empty class paid `new_run` + `retire_run` every cycle
(worst in the 64 KiB-1 MiB classes, and on a large heap, where `new_run`
scans the segment table).

Changes (§4.1, §4.2, §4.4, §6): default `keep_committed_spans` 16 → 64;
decommit down to half the budget, cached runs first, then queued spans per
segment in address order with adjacent spans merged; one cached empty run
per class, counted in the budget; the free-path class check in every build;
heap ids documented as identity-only.

`forge-bench` `span_heap` (criterion medians, ns per alloc + free pair;
before = `a212730`, after = this revision, same machine, run back to back;
Windows 11 native, and WSL2 Ubuntu on the same machine):

| workload | Windows before | Windows after | WSL2 before | WSL2 after |
|---|---|---|---|---|
| (a) mixed 16-1024 B, 4096 LIFO | 241 | 16 | 294 | 16 |
| (b) mixed 16-1024 B, 4096 random free | 225 | 19 | 338 | 19 |
| (c) churn, 100k live | 177 | 153 | 155-161 | 157-161 |
| one-object cycle, empty heap, 64 B | 49 | 27 | 32 | 24 |
| one-object cycle, empty heap, 64 KiB | 49 | 27 | 33 | 24 |
| one-object cycle, 1 GiB pre-filled, 64 B | 327 | 27 | 344 | 23 |
| one-object cycle, 1 GiB pre-filled, 64 KiB | 330 | 28 | 343 | 24 |

(a) and (b) now fit the 4 MiB budget and make no syscall per batch; the
one-object cycles reuse the class's cached run, so the 1 GiB heap no longer
pays the segment-table scan. Churn (c) rarely empties a run and is unchanged within noise (one WSL2 run read 181 ns; reruns read 157 and 161).

### 11.1 M-D bench gate and RSS (2026-12-30)

Gate: `SpanHeap` within 1.2× of the system allocator on every
`forge-bench` `span_heap` workload. Criterion medians, after M-D
(`6d2bb49` + `d573742`), WSL2 Ubuntu pinned to one core and Windows 11
native on the same machine; ratio = SpanHeap / System.

| workload | WSL2 SpanHeap | WSL2 glibc | ratio | Windows SpanHeap | Windows heap | ratio |
|---|---|---|---|---|---|---|
| (a) mixed 16-1024 B, 4096 LIFO | 42.5 µs | 171.3 µs | 0.25 | 43.0 µs | 374.2 µs | 0.11 |
| (b) mixed 16-1024 B, 4096 random free | 56.9 µs | 361.5 µs | 0.16 | 48.5 µs | 360.5 µs | 0.13 |
| (c) churn, 100k live | 389 µs | 1069 µs | 0.36 | 317 µs | 1189 µs | 0.27 |
| one-object cycle, empty, 64 B (1000 ops) | 11.7 µs | 9.8 µs | 1.10-1.25 | 10.9 µs | 45.4 µs | 0.24 |
| one-object cycle, empty, 64 KiB | 14.0 µs | 154.0 µs | 0.09 | 14.1 µs | 677 µs | 0.02 |
| one-object cycle, 1 GiB pre-filled, 64 B | 11.8 µs | 9.4 µs | 1.10-1.25 | 13.2 µs | 45.9 µs | 0.29 |
| one-object cycle, 1 GiB pre-filled, 64 KiB | 13.9 µs | 42.3 µs | 0.33 | 17.9 µs | 1003 µs | 0.02 |
| 64 KiB pair cycle, empty (new run each cycle) | 27-29 µs | 47-137 µs | 0.2-0.62 | | | |
| 64 KiB pair cycle, 1 GiB pre-filled | 62-69 µs | 46-61 µs | 1.0-1.5 | | | |
| fill 512 MiB of 1 KiB, fresh memory | 294.6 ms | 274.8 ms | 1.07 | 179.2 ms | 439.5 ms | 0.41 |
| fill, retained memory, `keep_committed_spans = MAX` | 22.3 ms | 53.6 ms | 0.42 | 20.7 ms | 372.1 ms | 0.06 |
| fill, retained memory, default budget | 320.9 ms | 53.6 ms | (policy) | 170.4 ms | 372.1 ms | 0.46 |
| flush 1400 MiB in a guard | 221.6 ms | 407.0 ms | 0.54 | 398.6 ms | 826.6 ms | 0.48 |

Every workload passes except these three, which are explained rather than
fixed:

- **The 64 B one-object cycle on WSL2** reads 1.10-1.25× glibc across
  reruns (SpanHeap steady at 11.5-11.9 µs per 1000 ops; glibc's tcache
  moves between 9.4 and 10.7). Before M-D it was 1.67-1.79× (note 30).
  tcache's push/pop of one thread-local slot is the floor; SpanHeap pays
  the class lookup, the run's counters and the in-object link.
- **The retained fill with the default budget** refaults every page
  because the heap gave the memory back after the previous iteration
  (`keep_committed_spans` 64 spans); that is the RSS policy (R2), not
  overhead. With the budget lifted, the same fill is 0.42× glibc.
- The pair cycle on the 1 GiB heap (new in M-D, note 32) is a new-run
  stress case without a pre-M-D gate; it is 1.0-1.5× glibc after the
  search index (3.5-4× before). Its residue is the O(log n) table search
  in `take_run` and `retire_to_fifo`.

Before M-D (WSL2, HEAD `d684fea`, unpinned): (a) 68.0 vs 306.5 µs, (b) 72.0
vs 453.6, (c) 659 vs 1643, 64 B cycle 26.6 vs 15.9 (1.67×) and 25.8 vs 14.4
pre-filled (1.79×), and the old fill read 630.5 vs 80.2 ms because it
compared fresh memory with glibc's warm memory (note 28).

**RSS** (`tests/span_heap_rss.rs`, note 31; 256 MiB of mixed 16..=1024 B
blocks, every byte written; MiB of resident memory above the baseline):

| | full | after frees | after `trim` (System: `malloc_trim(0)`) |
|---|---|---|---|
| WSL2 SpanHeap, 1 heap, plain frees | 278.0 | 1.8 | 0.02 (committed: one 4 KiB header page) |
| WSL2 SpanHeap, 17 heaps, a guard each | 278.8 | 26.2 (34.2 committed) | 0.13 (17 header pages) |
| WSL2 glibc | 263.6 | 263.6 | 0.38 |
| WSL2 glibc, top pinned by a later block | 263.2 | 263.2 | 0.00 |
| Windows SpanHeap, 1 heap | 278.1 | 1.8 | 0.05 |
| Windows SpanHeap, 17 heaps | 278.8 | 17.7 (34.2 committed) | 0.16 |
| Windows heap | 272.2 | 2.1 | 2.08 (no trim) |

Against Determ's G2 (flushed RSS ≤ 2× Redis, 10-20 MB): after a guarded
flush that went over the budget each heap keeps half its budget committed
(2 MiB at the default 64 spans; a heap whose flush stayed within the
budget keeps up to all of it, 4 MiB), so 17 heaps hold 34-68 MiB, over
the target; `trim` after the flush (or `keep_committed_spans` ≤ 16:
0.5-1 MiB per heap after a guard, 8.5-17 MiB for 17) brings it under. glibc returns nothing to the OS until
`malloc_trim`.

## 12. Mixed-size churn profile and fast-path changes (0.4.2, 2027-01-01)

The allocator comparison baseline (`docs/design/ALLOC_BASELINE.md`, commit
`50bf2cd`) had `SpanHeap` at 1.26x mimalloc on (b) KV churn (18.4 vs 14.6
ns per free + allocate) and 1.28x on (d) fragmentation (19.6 vs 15.3),
while it tied or won on a single size. This section is the profile of (b)
and (d), the two changes it led to, and the numbers. Windows 11 native,
Ryzen 7 3700X, rustc 1.101.0, release profile.

### 12.1 Method

`samply record` did not run without elevation on Windows (it waits for
the UAC prompt), so the Windows profile is instrumented counters plus
targeted timings; a sampling profile on WSL2 Linux follows in §12.5:

- a throwaway build with a relaxed atomic counter on every branch of the
  allocation and free paths (free-list pop, bump carve, run filled and
  taken off its list, free into a full run, `new_run` and which source it
  used, `retire_run` and whether it cached, `revive`, the keep-budget
  pass), run for 2^20 operations of each workload after a warm-up;
- `stats()` deltas over 10^6 operations for the syscall counts;
- the same workloads timed with the default heap, with
  `keep_committed_spans` lifted, and over `HeapPages` (no syscalls at all);
- the KV churn loop timed on four size bands (the full mix, at most 4 KiB,
  at most 1 KiB, 16-256 B) to separate the mix's large tail from the fast
  path.

### 12.2 Findings

**No decommit cost.** In steady state neither workload makes a single
`commit`, `decommit` or `release` call per 10^6 operations (2 segments,
6.9 MiB committed for (b); 8 segments, 29.6 MiB for (d)), and the default
heap, a heap with `keep_committed_spans` lifted and a `HeapPages` heap time
the same within noise (16.2 / 16.6 / 16.6 ns on (b), 17.6 / 17.7 / 17.4 ns
on (d)). So neither the keep budget nor span coalescing before decommit (a
lever Determ suggested from its scattered-eviction field data) can move
these two rows; that suggestion was left alone.

**Slow paths are rare.** Per 1000 operations (one free + one allocate):

| event | (b) before | (b) after | (d) before | (d) after |
|---|---:|---:|---:|---:|
| allocation from a free list | 993 | 992 | 993 | 996 |
| allocation carving a new object | 7.0 | 7.8 | 6.8 | 3.6 |
| **run filled, taken off its list** | **134** | **10.5** | **353** | **44** |
| **free into a full run, relinked** | **132** | **8.0** | **350** | **41** |
| `new_run` (cache hit + span take) | 3.1 | 3.2 | 3.0 | 3.1 |
| `retire_run` (cached + retired) | 4.5 | 4.4 | 4.3 | 3.4 |
| keep-budget pass | 0 | 0 | 0 | 0 |

**The cost was the full-run churn.** A free into a full run pushed that
run at the head of its class's non-full list with one free object; the
next allocation of the class took that object, filled the run and took it
off again. In the random-victim steady state most runs of a busy class are
full, so 13% of (b)'s frees and 35% of (d)'s paid two list changes (four
metadata writes, two of them on another run's `SpanMeta`) on branches taken
at random. (d) has more, because its 32k long-lived blocks keep almost
every run full. That matches the rows: (d) lost more than (b).

**Then the fast path itself.** With the list churn gone (change 1), the
KV loop on the four size bands (min of 15, ns per free + allocate):

| band | mimalloc | change 1 only | changes 1 + 2 |
|---|---:|---:|---:|
| full KV mix | 13.9-14.4 | 13.8-15.6 | 13.0-16.0 |
| at most 4 KiB | 12.6-12.7 | 13.2-13.8 | 12.3-13.2 |
| at most 1 KiB | 10.7-11.2 | 12.7-13.3 | 11.1-11.2 |
| 16-256 B | 10.6-11.5 | 12.1-12.2 | 11.0-11.4 |

So the mix's 1% tail above 4 KiB costs `SpanHeap` no more than it costs
mimalloc; what was left was 1.5-2 ns on the small classes, the fast path's
own arithmetic: the allocation reached a freed object as `run base +
(index - 1) * class size` (a load of the span index, the base, a multiply
on the load-to-load chain) and the free computed the object index with a
reciprocal multiply.

### 12.3 Changes

1. **A run that regains a free object goes to the tail of its class's
   non-full list** (`push_nonfull`), ahead of the class's run cached in
   place, which stays last (§4.2, note 30: it is still reached only when
   every other run is full, so the cached-in-place argument is unchanged).
   The head run serves allocations until it is full, while the runs behind
   it collect frees; when the head reaches one, it has several free objects
   rather than one. Each class keeps a `tail` next to its `head` (one cache
   line per class for both); the tail is meaningful only while the list is
   non-empty, so taking the last run off a list writes nothing extra on the
   allocation path. This is the same queueing mimalloc uses for pages that
   leave its full queue. Placement is still a function of the operation
   sequence only (no addresses, no time), so determinism (§4.2) holds; the
   function changed, and one placement test (`run_fill_and_free_list`)
   asserted the old head push and was updated. Resident memory on (d) is
   unchanged (29.7 vs 29.6 MiB).
2. **Free-list links are segment offsets.** `SpanMeta::free_head` and the
   link in a freed object's first 4 bytes (was 2) are `u32` offsets from
   the segment base (0 = none; no object starts in span 0). The allocation
   path reaches the object as `segment + offset`, with no multiply and no
   run base; the free stores `addr & (SEG - 1)` and no longer computes the
   object index (the reciprocal multiply stays in the debug object-start
   check). Every class is at least 16 bytes and 16-aligned, so the 4-byte
   link stays inside the object, aligned. The heap still writes nothing
   into an object between `allocate` and `deallocate`.

No documented contract changed: counters, the keep budget and eviction
order, `BulkFree`, `trim`, the `PageSource` calls and their counts, the
class table and the free-path checks are as before, and every existing
syscall-count, model and Miri test passes unchanged. Besides
`run_fill_and_free_list`, one test fixture changed: `two_runs_tail_cached`
now frees B's object before A's hole (with the tail append, the old order
leaves B ahead of A, so B emptied off the tail and was not cached in
place); the state it returns is the same.

Tests: `regained_runs_queue_ahead_of_run_cached_in_place` (list order with
a run cached in place, LIFO inside each run, revival last);
`free_list_offsets_cover_continuation_and_last_spans` (objects in a 2-span
run's second span and in a segment's last span, and that a free writes only
the 4-byte link); `corrupt_free_link_is_caught_in_debug` (the debug check
on a popped link: mid-object, past the bump cursor, below the run, outside
the segment); `check_invariants` checks every non-empty list's tail.

Tried and dropped: taking the list operations out of line
(`#[inline(never)]`, as they are now rare) gave nothing on (b) or (d) and
cost the 64 KiB pair cycle (below) another ~10%; a separate tail array
that was cleared whenever a list emptied cost that cycle ~12%, against
~5% with the tail beside the head and left stale on an empty list.

### 12.4 Numbers

`alloc_report` (min of 15 interleaved repetitions, ns per op), two runs
each of the 0.4.1 code and this change, alternated (before 1, after 1,
before 2, after 2); `SpanHeap` rows and the mimalloc column of the same
run:

| workload | mimalloc | before 1 | before 2 | mimalloc | after 1 | after 2 | after / mimalloc |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) fixed churn 32 B | 7.9 / 8.0 | 9.7 | 9.7 | 7.8 / 7.7 | 9.1 | 9.1 | 1.17-1.18x |
| (a) fixed churn 512 B | 13.2 / 13.1 | 10.3 | 10.1 | 13.5 / 13.5 | 9.6 | 9.8 | 0.71-0.73x |
| (b) KV churn, 4096 live | 21.1 / 14.3 | 18.6 | 17.4 | 13.6 / 14.0 | 15.0 | 16.6 | 1.10-1.19x |
| (c) phase, freed one by one | 10.3 / 9.4 | 11.3 | 11.1 | 9.3 / 9.4 | 10.9 | 10.8 | 1.15-1.17x |
| (c) phase, `span_heap_bulk` | | 11.4 | 11.4 | | 10.7 | 10.8 | |
| (d) frag: 32k long-lived + churn | 15.3 / 15.1 | 18.9 | 18.6 | 14.6 / 14.8 | 13.0 | 13.0 | 0.88-0.89x |
| (f) grow, 1 buffer | 57.4 / 56.8 | 37.3 | 38.0 | 55.6 / 52.1 | 36.4 | 37.5 | 0.65-0.72x |
| (f) grow, 16 buffers | 71.2 / 75.8 | 53.0 | 43.8 | 73.0 / 72.3 | 42.7 | 42.6 | 0.58-0.59x |
| (d) resident at end | | 29.6 MiB | 29.6 MiB | | 29.7 MiB | 29.7 MiB | |

(mimalloc's 21.1 on (b) in before 1 is an outlier; its other three runs
read 13.6-14.3; before 1's 53.0 on (f) 16 buffers is one too.) (d) goes
from 1.23-1.24x mimalloc to 0.88-0.89x; (b) from 1.22x (before 2; the
baseline read 1.26x) to 1.10-1.19x. Every other `SpanHeap` row moved by
less than 10%, the noise threshold of the baseline.

`forge-bench` `span_heap` (criterion medians, Windows; two runs each,
before = 0.4.1, after = this change; µs unless noted):

| workload | before | after |
|---|---:|---:|
| mixed 16-1024 B, 4096 LIFO | 55.3 / 51.4 | 52.0 / 48.4 |
| mixed 16-1024 B, 4096 random free | 61.0 / 57.8 | 61.0 / 52.5 |
| churn, 100k live | 403 / 326 | 297 / 286 |
| one-object cycle, empty, 64 B | 12.7 / 12.7 | 12.1 / 12.1 |
| one-object cycle, empty, 64 KiB | 17.2 / 16.7 | 16.9 / 16.8 |
| 64 KiB pair cycle, empty | 26.6 / 25.2 | 26.9 / 27.2 |
| one-object cycle, 1 GiB pre-filled, 64 B | 12.8 / 13.1 | 12.0 / 12.0 |
| one-object cycle, 1 GiB pre-filled, 64 KiB | 16.4 / 16.1 | 17.3 / 16.9 |
| 64 KiB pair cycle, 1 GiB pre-filled | 64.7 / 62.3 | 60.0 / 58.0 |
| fill 512 MiB of 1 KiB, fresh (ms) | 123.9 / 129.7 | 126.7 / 123.7 |
| fill, retained, default budget (ms) | 152.9 / 124.5 | 123.9 / 125.8 |
| fill, retained, `keep_committed_spans = MAX` (ms) | 17.5 / 15.5 | 16.7 / 15.1 |
| flush 1400 MiB in a guard (ms) | 243 / 227 | 277 / 254 |
| release 8 of 256 segments in a guard | 535 / 514 | 540 / 505 |

Churn (100k live) gains most, as (d) does. Two rows needed a closer look.
The empty 64 KiB pair cycle (every allocation needs a run: one cache hit,
one span take) read 26-31 µs against 25-28 µs in six more alternated
Windows runs while the variants of §12.3 were compared (the kept layout
is the ~5% one), and 20.1 / 25.3 before against 23.3 / 24.7 after on
WSL2; a small cost on a run-creation stress case, inside the noise of the
pair. The flush read 211 / 259 before against 270 / 280 after in a second
Windows pair, with confidence intervals of ±25 ms; on WSL2 (pinned to one
core) it read 232 / 244 before and 223 / 236 after, so the Windows
difference is not reproduced: its timed part is 3M frees in allocation
order plus the end-of-guard decommit pass, whose syscalls dominate and
vary run to run.

A follow-up on Windows (eight rounds alternating 0.4.1 and 0.4.2, with the
page-release calls counted) closed both rows as not regressions of this
change. The flush makes the same 386 release calls (1,518 MiB, one per
4 MiB segment, in address order) in both versions; the median differs by
about 5% (222 vs 234 ms), per round from -4% to +13%, and the same calls
alone take 118 to 364 ms. The empty 64 KiB pair cycle is slower in all
eight rounds (about 6%), but it makes no OS calls and never reaches the
list code this change touched (a 64 KiB run holds one object and is
retired at once); the same code in another benchmark binary is 12% faster
after the change, so the difference is code layout in that one binary,
not extra work.

### 12.5 Linux (WSL2) profile and numbers

On WSL2 Ubuntu (same machine, rustc 1.96.0, glibc `System`), `samply` works (run as
root, at 400 Hz, since `perf_event_paranoid` is 2 there). Self time by
source line over 10 s of each loop, inlined frames resolved with
`addr2line`, before / after (percent of all samples; "under" = not among the top lines, which end there):

| line | (b) before | (b) after | (d) before | (d) after |
|---|---:|---:|---:|---:|
| reading a freed object's link (the object's cache miss) | 14.3 | 20.2 | 14.0 | 23.7 |
| free: class check (`(*m).class`, the run head's metadata) | 9.2 | 9.6 | 5.7 | 5.8 |
| free: `free_head = idx + 1` after the reciprocal multiply / now `= offset` | 4.6 | 5.1 | 4.3 | 5.8 |
| `push_nonfull` / `pop_nonfull` link writes | 2.5 + under 2 | under 1.7 | 5.1 + 4.8 | under 1.9 |
| `run_base` / `span_base` address arithmetic | 2.5 | under 1.7 | 4.3 | under 1.9 |
| free: `head_offset` load (span metadata) | 3.5 | 3.5 | 3.4 | 2.3 |
| class lookup (`class_index`) | 5.0 | 5.3 | 4.1 | 2.1 |

The list writes and the run-base arithmetic leave the profile; what is
left is dominated by the same miss mimalloc has (the freed object's next
link) and the run metadata the free path reads.

`alloc_report` on WSL2, pinned to two cores (`taskset -c 2,3`), the
quietest before / after pair of four (the others agree within the
noise on every `SpanHeap` row except one noisy run each); ns per op:

| workload | glibc | mimalloc | before | after | after / mimalloc |
|---|---:|---:|---:|---:|---:|
| (a) fixed churn 32 B | 14.4 | 6.2 | 10.1 | 9.3 | 1.50x |
| (a) fixed churn 512 B | 48.5 | 11.3 | 10.7 | 10.0 | 0.88x |
| (b) KV churn, 4096 live | 39.8 | 16.5 | 19.2 | 16.5 | 1.00x |
| (c) phase, freed one by one | 36.4 | 7.4 | 10.9 | 10.0 | 1.35x |
| (c) phase, `span_heap_bulk` | | | 10.9 | 10.1 | |
| (d) frag: 32k long-lived + churn | 38.8 | 13.5 | 20.6 | 14.0 | 1.04x |
| (f) grow, 1 buffer | 61.3 | 46.8 | 34.2 | 34.1 | 0.73x |
| (f) grow, 16 buffers | 81.1 | 66.4 | 45.8 | 43.7 | 0.66x |

(glibc and mimalloc columns from the after run; the before run read
within 10% of them except glibc 512 B churn, 48.6.) Before, (d) was
1.51x mimalloc on Linux; after, 1.04x. (d) resident memory is unchanged
(29.3 MiB before, 29.4 MiB after; mimalloc 38.1, glibc 26.0).
