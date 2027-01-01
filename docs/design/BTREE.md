# Design: fallible, allocator-parametric `BTreeMap` / `BTreeSet` (forge-containers 0.2.3)

Status: **r1, 2026-12-30: reviewed by Determ; D1-D3 accepted, Q3-Q15
answered (§16, binding); B-2 (plain map/set core) implemented 2026-12-30, notes in §13.1, pending adversarial review.** Consumer:
Determ / determ-kv (zset, expiry, WATCH, streams), determ-cache.
Supersedes: `docs/design/BTREE_API_SUBSET_DETERM.md` (2026-12-29). Where the
two disagree, **this document wins**; §15 lists every difference.

Conventions: "height" `h` = number of internal levels above the leaves (a
tree whose root is a leaf has `h = 0`; a tree has `h + 1` levels). Sizes are
for 64-bit targets. "Class" = a `SpanHeap` size class
(`crates/forge-alloc/src/layout/span_heap/class.rs`). Every point where this
design departs from the agreed spec is tagged **[D#]**; every point Determ
decided is cited as "Determ Q#"; the answers are collected in §16.

---

## 0. Requirements (agreed spec, binding)

| # | Requirement | Where |
|---|---|---|
| C1 | Nodes allocated through `A: forge_alloc_core::Allocator`, stored per tree; ZST allocator costs 0 B; `Api2Compat` allocators work; require nothing else | §3 (**[D1]**: `MoveStable` on constructors) |
| C2 | Every allocating mutation is fallible and leaves the tree **unchanged** on failure; exact reservation count | §6.2, §6.3, §9 (**[D2]** error type, **[D3]** `try_extend`) |
| C3 | `remove`/`take`/`pop_*` infallible, by value, no `Clone`; proof removal never requires an allocation | §6.4 |
| C4 | No `Clone`/`FromIterator`/`Extend` impls; `try_clone`, `try_from_iter_in`, `try_extend`; `Debug`, `PartialEq`, `Eq`, `Default` (A: Default) | §2, §6.8 |
| C5 | `len`, `is_empty`, `clear`; `new`/`new_in`/empty trees allocate nothing | §2, §5 (I1) |
| C6 | Lookups generic over `Q: ?Sized + Ord`, `K: Borrow<Q>`; works for `dyn Trait` and `[u8]` | §2.3 |
| C7 | Iterators: `iter`, `iter_mut`, `keys`, `values`, `values_mut`, `IntoIterator` (value, `&`, `&mut`); `iter/keys/values/range` double-ended; `iter` exact-size; by-value iteration frees as it goes and is panic-safe | §7 |
| C8 | `range` over every `RangeBounds<Q>` incl. `(Bound<&Q>, Bound<&Q>)`; double-ended; **never panics** (lo > hi, `(Excluded(x), Excluded(x))` -> empty) | §6.5 |
| C9 | `first`/`last`, `first_key_value`/`last_key_value`, `pop_first`/`pop_last`, `retain`, range drain | §2, §6.6 |
| C10 | Opt-in counted variant (type parameter, default `Plain`): `rank`, `nth`, index-range iteration in O(log n); plain pays nothing | §4.4, §6.7 |
| C11 | Small trees: one small leaf; reduced-capacity root leaf grows fallibly to full and shrinks best-effort (Q13); node sizes land in a class | §4.3, §4.5 |
| C12 | `no_std` + `alloc` | §2 |

Non-goals (not requested, not built): `range_mut`, `split_off`, `append`,
`Hash`/`PartialOrd`/`Ord` impls, cursors, `Clone`/`Extend`/`FromIterator`
trait impls, concurrent access, node shrinking on removal (§4.3).

## 1. Consumers and element sizes

Sizes measured from Determ's source (`E:\Determ\crates\determ-kv`,
`determ-cache`), not assumed:

| Container | K | V | K B | V B | Notes |
|---|---|---|---|---|---|
| zset `by_score` | `ZKey { score: Score(f64), member: KBytes }` | - | 32 | 0 | lookups via `Q = dyn ZKeyView + 'a`; **Counted** |
| expiry `slots` | `(u64, u64)` | - | 16 | 0 | Copy; mostly ascending inserts, `pop_first` |
| WATCH registry | `KBytes` | `Watched { refs: u32, version: u64 }` | 24 | 16 | `is_empty` per write |
| stream `entries` | `StreamEntryId { ms, seq }` | `Box<[KBytes]>`-like | 16 | 16 | append-only ascending ids |
| stream `groups` | `KBytes` | `Group` | 24 | >100 | few per stream |
| stream `pel` | `StreamEntryId` | `Pending { consumer: KBytes, delivery_ms, count }` | 16 | 40 | |
| stream `consumers` | `KBytes` | `Consumer { seen_ms, active_ms: Option<u64>, pending: BTreeSet<Id> }` | 24 | 56 | V = 24 + tree header (32 B with an 8 B allocator handle) |
| consumer `pending` | `StreamEntryId` | - | 16 | 0 | |
| determ-cache | `u64` | `CacheEntry<u64>` | 8 | 56 | |
| pub/sub | `KBytes` | `BTreeSet<KBytes>` | 24 | 32 | V = tree header with `KvHeap` |

Every stored byte string becomes determ-kv's `KBytes` (Determ answer to Q3):
**24 B**, inline up to 22 bytes, `!Send`/`!Sync`, its `Drop` frees through a
static call. A 16 B / 14-byte-inline variant is being measured; §4.5 gives
both tables. Nothing in the design depends on the exact size; only the
capacity table does.

Determ's allocator: `KvHeap = OsSpanHeap` (an `Rc` handle, 8 B, `Clone`,
`!Send`, implements both the forge `Allocator` and `MoveStable`), tests use
`allocator_api2::Global` and `determ_fault::FaultyAllocator<A>` (an
`allocator_api2` allocator, reached via `Api2Compat`).

## 2. Public API

Module `forge_containers::btree`, re-exported at the crate root. `#![no_std]`,
needs `alloc` only through `allocator-api2`'s `Global` default.

### 2.1 Types

```rust
/// Default allocator: the global heap through the api2 bridge. A ZST.
pub type Global = forge_alloc_core::Api2Compat<allocator_api2::alloc::Global>;

pub trait Counting: sealed::Sealed { const COUNTED: bool; }
pub enum Plain {}     // no subtree counts (default)
pub enum Counted {}   // per-edge subtree counts in internal nodes

pub struct BTreeMap<K, V, A: Allocator = Global, C: Counting = Plain> {
    root: Option<NonNull<u8>>, // I1
    len: usize,
    height: usize,             // <= MAX_HEIGHT (I12)
    alloc: A,
    _m: PhantomData<(K, V, C)>,
}
pub struct BTreeSet<K, A: Allocator = Global, C: Counting = Plain> {
    map: BTreeMap<K, (), A, C>,
}

/// An insertion failed for lack of memory. Carries back what was passed in.
pub struct InsertError<T> { value: T }
impl<T> InsertError<T> { pub fn into_inner(self) -> T; pub fn value(&self) -> &T; }
impl<T> From<InsertError<T>> for AllocError { .. }     // `?` into AllocError
impl<T> Debug, Display ("memory allocation failed"), core::error::Error
```

`size_of::<BTreeMap<K, V, Global, C>>() == 24` for every `K`, `V`, `C`
(asserted in tests); with `KvHeap` it is 32. Parameter order is
`<K, V, A, C>` for the map and `<K, A, C>` for the set (Determ Q12): Determ always
names `A`, so `C` last keeps the plain case short.

`A` carries only `A: Allocator` at the type level (needed by `Drop`). `Clone`
is required only by `try_clone` — a relaxation of C1, not a deviation.

### 2.2 Map

```rust
impl<K, V> BTreeMap<K, V, Global, Plain> { pub const fn new() -> Self; }
impl<K, V, A: Allocator + MoveStable, C: Counting> BTreeMap<K, V, A, C> {
    pub const fn new_in(alloc: A) -> Self;                          // [D1]
    pub fn try_from_iter_in<I: IntoIterator<Item = (K, V)>>(iter: I, alloc: A)
        -> Result<Self, AllocError> where K: Ord;
}
impl<K, V, A: Allocator, C: Counting> BTreeMap<K, V, A, C> {
    pub fn allocator(&self) -> &A;
    pub fn len(&self) -> usize;  pub fn is_empty(&self) -> bool;
    pub fn clear(&mut self);                                        // frees every node
    // lookups (§2.3 bounds)
    pub fn get<Q>(&self, k: &Q) -> Option<&V>;
    pub fn get_mut<Q>(&mut self, k: &Q) -> Option<&mut V>;
    pub fn get_key_value<Q>(&self, k: &Q) -> Option<(&K, &V)>;
    pub fn contains_key<Q>(&self, k: &Q) -> bool;
    pub fn first_key_value(&self) -> Option<(&K, &V)>;
    pub fn last_key_value(&self) -> Option<(&K, &V)>;
    // allocating mutations
    pub fn insert(&mut self, k: K, v: V) -> Result<Option<V>, InsertError<(K, V)>>;  // [D2]
    pub fn entry(&mut self, k: K) -> Entry<'_, K, V, A, C>;         // never allocates
    pub fn try_reserve_insert(&mut self) -> Result<ReservedInsert<'_, K, V, A, C>, AllocError>; // §6.2
    pub fn try_extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I)
        -> Result<(), InsertError<(K, V)>>;                         // [D3]
    pub fn try_clone(&self) -> Result<Self, AllocError> where K: Clone, V: Clone, A: Clone;
    // removals: infallible, never allocate (§6.4)
    pub fn remove<Q>(&mut self, k: &Q) -> Option<V>;
    pub fn remove_entry<Q>(&mut self, k: &Q) -> Option<(K, V)>;
    pub fn pop_first(&mut self) -> Option<(K, V)>;
    pub fn pop_last(&mut self) -> Option<(K, V)>;
    pub fn retain<F: FnMut(&K, &mut V) -> bool>(&mut self, f: F);
    pub fn drain_range<Q, R: RangeBounds<Q>>(&mut self, r: R) -> DrainRange<'_, K, V, A, C>; // drop removes the rest
    // iteration
    pub fn iter(&self) -> Iter<'_, K, V>;          pub fn iter_mut(&mut self) -> IterMut<'_, K, V>;
    pub fn keys(&self) -> Keys<'_, K, V>;          pub fn values(&self) -> Values<'_, K, V>;
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V>;
    pub fn range<Q, R: RangeBounds<Q>>(&self, r: R) -> Range<'_, K, V>;
    // memory accounting (§4.6)
    pub fn node_usage(&self) -> NodeUsage;
    pub fn heap_bytes(&self, class: impl Fn(NonZeroLayout) -> usize) -> usize;
}
impl<K, V, A: Allocator> BTreeMap<K, V, A, Counted> {               // §6.7
    pub fn rank<Q>(&self, k: &Q) -> usize;                  // # of keys < k
    pub fn index_of<Q>(&self, k: &Q) -> Option<usize>;      // rank if present
    pub fn nth(&self, i: usize) -> Option<(&K, &V)>;
    pub fn nth_mut(&mut self, i: usize) -> Option<(&K, &mut V)>;
    pub fn range_by_index<R: RangeBounds<usize>>(&self, r: R) -> Iter<'_, K, V>; // clamped, never panics
    pub fn count_range<Q: ?Sized + Ord, R: RangeBounds<Q>>(&self, r: R) -> usize; // O(log n), lo > hi -> 0
}
```

Entry API (`entry` only searches; allocation happens in the `or_*` call):

```rust
pub enum Entry<'a, K, V, A, C> { Vacant(VacantEntry<'a, ..>), Occupied(OccupiedEntry<'a, ..>) }
Entry::key(&self) -> &K
Entry::and_modify(self, f: impl FnOnce(&mut V)) -> Self
Entry::or_insert(self, v: V)                         -> Result<&'a mut V, InsertError<(K, V)>>
Entry::or_insert_with(self, f: impl FnOnce() -> V)   -> Result<&'a mut V, InsertError<K>>
Entry::or_insert_with_key(self, f: impl FnOnce(&K) -> V) -> Result<&'a mut V, InsertError<K>>
Entry::or_default(self)                              -> Result<&'a mut V, InsertError<K>>  where V: Default
VacantEntry::{key, into_key, insert(v) -> Result<&'a mut V, InsertError<(K, V)>>}
OccupiedEntry::{key, get, get_mut, into_mut, insert(v) -> V, remove() -> V, remove_entry() -> (K, V)}
```

`or_insert_with*` / `or_default` reserve nodes **before** calling `f`: on
failure `f` is never called and the key comes back; if `f` panics the
reservation is freed and the tree is unchanged.

Traits: `Debug` (`{k: v, ..}`), `PartialEq` / `Eq` (same `K, V, A, C`; length
check then lock-step iteration; no allocation), `Default` where
`A: Default + MoveStable`, `IntoIterator` for `Self`, `&Self`, `&mut Self`,
`Send`/`Sync` (§7.4). **Not** `Clone`, `FromIterator`, `Extend`.

Note for Determ: `KvHeap` is not `Default`, so `#[derive(Default)]` on
`StreamValue` (and anything else holding a `KvHeap` tree) will not compile;
those types need a constructor taking the heap. That is a consequence of C1,
not a choice here.

### 2.3 Lookup bounds

Every key-taking lookup/removal/range method is

```rust
fn get<Q: ?Sized + Ord>(&self, key: &Q) -> Option<&V> where K: Borrow<Q>;
```

and compares as `key.cmp(stored.borrow())`, exactly like std. Works for
`Q = [u8]` with `K = Bytes` and for `Q = dyn ZKeyView + 'a` with
`ZKey: Borrow<dyn ZKeyView + 'a>` (both are compile+run tests in B-2).
`insert`/`entry` need `K: Ord`. `range` accepts any `R: RangeBounds<Q>`,
including `(Bound<&Q>, Bound<&Q>)` (std implements that for `Q: ?Sized`).

### 2.4 Set

`BTreeSet<K, A, C>` is a thin wrapper over `BTreeMap<K, (), A, C>`:
`new`, `new_in`, `try_from_iter_in`, `len`, `is_empty`, `clear`,
`insert(k) -> Result<bool, InsertError<K>>`,
`replace(k) -> Result<Option<K>, InsertError<K>>`, `contains`, `get`,
`take(&Q) -> Option<K>`, `remove(&Q) -> bool`, `first`, `last`, `pop_first`,
`pop_last`, `retain(FnMut(&K) -> bool)`, `drain_range`, `iter`, `range`,
`into_iter`, `try_clone`, `try_extend`, `try_reserve_insert`, `node_usage`,
`heap_bytes`; for `Counted`: `rank`, `index_of`, `nth`, `range_by_index`, `count_range`.
`V = ()` is a ZST, so sets store no value array (§4.2).

## 3. Allocator contract

The tree stores one `A` by value and allocates/frees every node through it.
No `Send`, no `Sync`, no `Clone` (except for `try_clone`) is required.

**[D1] `MoveStable` is required on the constructors** (`new_in`,
`try_from_iter_in`, `Default`; `new()` uses `Global`, which is move-stable).
Reason: the tree owns `A` by value and safe code moves the tree (and
`into_iter` moves `A` into the iterator). The forge `Allocator` contract says
nothing about moves; an allocator whose memory lives inside the value
(`InlineBacked<N>` and anything stacked on it) would leave every node dangling
after a move. That is exactly the unsoundness `MoveStable` exists for
(`move_stable.rs`, used by `StdCompat`). Clause 2 of `MoveStable` ("clones are
the same allocator") additionally makes `try_clone` and `ReservedInsert`
well-defined. Cost to Determ: none — `SpanHeap` (so `KvHeap`), every
`Api2Compat<_>` (so `Global` and `FaultyAllocator`), `&A`, and forge `System`
are all `MoveStable`. Alternative if Determ objects: an
`unsafe fn new_in_unchecked(alloc)` whose caller promises the tree is never
moved while non-empty; I recommend against it.

ZST allocator: `A = Global` adds 0 bytes (asserted). The `Counting` marker is
phantom (0 bytes).

Allocator calls the tree makes: `allocate(layout)` and `deallocate(ptr,
layout)` only, always with the exact layout recomputed from the node header
(§4.1). No `grow` (§4.3 explains), no `reset`, no `allocate_zeroed`.

## 4. Node layout

### 4.1 Decisions

- **Classic B-tree, separate leaf and internal node types.** Key/value pairs
  live in both (a B+-tree needs separator copies, i.e. `K: Clone`, which the
  spec rules out). Leaves carry no edges; internal nodes have their own
  capacity `I_CAP`, chosen independently of the leaf capacity `L_CAP`
  (siblings are always the same kind, so splits/merges never mix them).
- **Parent pointers + parent index in every node** (like std). Needed for:
  O(1)-size iterators that advance without a stack (`Iter` is two handles +
  a length); freeing nodes as a by-value iterator ascends; removal and
  rebalancing walking upward; counted-tree count propagation (§6.7); exact
  split-chain counting before allocating (§6.2). Cost: 10 B per node, and on a
  split the moved children get their parent pointer rewritten (O(I_CAP),
  amortized O(1) per insert).
- **Untyped raw blocks with computed offsets, not Rust structs.** Capacities
  depend on `size_of::<K>()`/`size_of::<V>()` (§4.2), and arrays of
  computed length are not expressible on stable Rust (no
  `generic_const_exprs`). Each `(K, V, C)` gets a `Plan` of associated consts
  (capacities, field offsets, layouts) evaluated at monomorphization; all
  offsets constant-fold. `const { assert!(..) }` blocks (stable since 1.79;
  MSRV is 1.84) check the plan post-monomorphization.
- **Struct-of-arrays**: keys contiguous, then values (better search locality;
  for sets the value array is empty).
- `MaybeUninit` semantics throughout: slots `[0, len)` are initialized,
  `[len, cap)` are not; nothing is zeroed.
- Search within a node: **binary search** (comparisons are the cost that
  matters for `dyn ZKeyView` and `Bytes`; at most 5 compares per node for
  `L_CAP = 31`). A linear search for small `Copy` keys is a B-5 benchmark
  question, not a design commitment.

Header (16 B on 64-bit, both kinds):

| offset | field | type | meaning |
|---|---|---|---|
| 0 | `parent` | `Option<NonNull<u8>>` | owning internal node; `None` for the root |
| 8 | `parent_idx` | `u16` | edge index in the parent |
| 10 | `len` | `u16` | initialized KV slots |
| 12 | `cap` | `u16` | leaf: this leaf's capacity (tier, §4.3); internal: `I_CAP` (so the value offset is computed the same way for both kinds) |
| 14 | - | pad | |

Leaf: `header | keys[cap] | vals[cap]`.
Internal: `header | keys[I_CAP] | vals[I_CAP] | edges[I_CAP+1] | counts[I_CAP+1]`
(`counts` only for `Counted`, `usize` each).
Offsets are rounded up to each field's alignment; node alignment is
`max(8, align_of::<K>(), align_of::<V>())`. A leaf's value array offset
depends on its `cap` (`16 + cap * size_of::<K>()`, rounded): one multiply per
leaf access; for full leaves `cap == L_CAP` is the common case.

Free-node chains (reservations, §6.2) reuse the first word of an unused node
as a `next` pointer; every node is ≥ 16 B.

### 4.2 Capacity rule

With `slot = size_of::<K>() + size_of::<V>()` (no padding between arrays for
the 8-aligned types in §1), `H = 16`, `E = 8` (edge), and
`class(n)` = the smallest `SpanHeap` class ≥ `n`:

- `L_CLASS = max(TARGET, class(H + 5·slot))`, `L_CAP = (L_CLASS - H) / slot`.
- `I_CLASS = max(TARGET, class(H + 5·slot + 6·E·k))` with `k = 2` if counted
  else 1; `I_CAP` = the largest `c` with `H + c·slot + (c+1)·E·k ≤ I_CLASS`.
- `TARGET = 512` B (one constant, Determ Q4). `MIN_CAP = 5` (so `I_MIN ≥ 2` keys, fan-out ≥ 3,
  which bounds height, I12).
- `slot == 0` (ZST keys and values): `L_CAP = I_CAP = 11`.
- `slot` so large that `H + 5·slot > 1 MiB`: the node is a `SpanHeap` LARGE
  block of the exact size; caps stay 5.
- Min fill: `L_MIN = (L_CAP - 1) / 2`, `I_MIN = (I_CAP - 1) / 2`.

The requested layout size is the computed byte size (≤ the class, with tail
slack smaller than one more element: one slot for a leaf, one slot plus its
edge (and count) for an internal node), not the class size: `SpanHeap` charges the class either
way, other allocators (`Global`) get the smaller request. "Lands exactly on a
class" therefore means: the node fills its class with less than one slot of
slack and never spills into the next class.

The class table (60 classes: 16..1024 step table, then 4 per doubling to
1 MiB) is copied as a `const fn` into forge-containers (no runtime dependency
on forge-alloc; the Cargo comment's "when the first backing-parametric
container lands" does not apply — the tree is allocator-generic, not
backing-specific). A dev-dependency test asserts it equals
`SpanHeap::class_size` for every size 1..=1 MiB+1. Alternative: move the table
to forge-alloc-core (one source of truth, touches a second crate) — open to
either.

### 4.3 Small leaves (tiers)

Only the **root leaf** (`h = 0`) may have `cap < L_CAP`. Tier capacities:

```
c0      = maxcap(class(H + slot))
c(t+1)  = maxcap(class(H + 2 · c(t) · slot))   while < L_CAP, then L_CAP
maxcap(cls) = (cls - H) / slot
```

i.e. roughly doubling, each tier filling its class. A fresh tree allocates
tier 0 on the first insert. When the root leaf is full and `cap < L_CAP`, the
insert first **grows** it to the next tier: allocate the new block, copy keys
and values (values move to the new `vals` offset), free the old block, set
`root`. One allocation; on failure nothing has changed. `Allocator::grow` is
not used: the value array must move to a new offset anyway, and the
allocate/copy/free sequence makes the failure point unambiguous.

A root leaf at `L_CAP` splits normally; every non-root leaf has
`cap == L_CAP` (I7), so small leaves never take part in merges or steals.
When `len` reaches 0 the root is freed (I1), so a tree emptied and refilled
starts at tier 0 again (Determ Q9: accepted).

**Best-effort automatic shrink** (Determ Q13; no `try_shrink_to_fit`). After a
removal has fully completed, if the tree is a single root leaf (`h = 0`) and
`len < cap / 4` and a smaller tier exists, the leaf is moved to the smallest
tier with room for `2 · len` (else the next lower tier, if `len` stays under
it), in one step: allocate the smaller block, copy, free the old block, set `root`. If the
allocator refuses, the current leaf is kept and the removal still succeeds.
`remove`/`take`/`pop_*` stay infallible (`Option`). Because the attempt starts
only once the tree is consistent and the removed `(K, V)` is held in a local,
an allocator panic there unwinds with the tree valid (the element is then
dropped during unwinding, never double-dropped). Hysteresis: after a shrink
`len <= new_cap / 2` (or, in the fallback to the tier just below, `len <
new_cap`), and growth happens only at `len == cap`. With tier gaps below 4x,
getting from one shrink back to the next takes at least half the landing
tier in operations, so the tiers cannot thrash
(`rr_grow_shrink_cycle_is_amortized`). Removals inside a `ReservedInsert` guard (§6.2) do not shrink,
so the reservation stays sufficient. Internal nodes and non-root leaves are
freed on merge as usual and never resized.

### 4.4 Counted variant

`C = Counted` adds `counts[I_CAP + 1]: usize` to internal nodes:
`counts[i]` = number of KVs in the subtree under edge `i`. Leaves carry no
counts (their `len` is the count). `C::COUNTED` is a const; every count
update is `if C::COUNTED { .. }` and vanishes for `Plain`, whose node layout
has no counts region and whose `I_CAP` is unaffected. Per-edge counts in the
parent (rather than a size in each child's header) keep `rank`/`nth` to one
contiguous array per level instead of touching every sibling's header.

### 4.5 Node sizes for Determ's types (TARGET = 512, 64-bit)

Format: `cap : bytes -> class`. Tiers are the reduced-capacity root leaves,
in growth order. `KBytes` = 24 B (current determ-kv main):

| Tree | K+V B | small-leaf tiers | full leaf | internal (Plain) | internal (Counted) |
|---|---|---|---|---|---|
| zset `BTreeSet<ZKey>` (f64 + KBytes) | 32+0 | 1:48->48, 2:80->80, 4:144->160, 9:304->320 | 15:496->512 | 12:504->512 | 10:512->512 |
| stream id set / expiry `(u64,u64)` | 16+0 | 1:32->32, 2:48->48, 4:80->80, 9:160->160, 19:320->320 | 31:512->512 | 20:504->512 | 15:512->512 |
| WATCH `BTreeMap<KBytes, Watched>` | 24+16 | 1:56->64, 2:96->96, 4:176->192, 9:376->384 | 12:496->512 | 10:504->512 | 8:480->512 |
| PEL `BTreeMap<Id, Pending>` | 16+40 | 1:72->80, 2:128->128, 4:240->256 | 8:464->512 | 7:472->512 | 6:464->512 |
| determ-cache `BTreeMap<u64, CacheEntry>` | 8+56 | 1:80->80, 2:144->160, 4:272->320 | 7:464->512 | 6:456->512 | 6:512->512 |
| stream `entries` `BTreeMap<Id, Box<[KBytes]>>` | 16+16 | 1:48->48, 2:80->80, 4:144->160, 9:304->320 | 15:496->512 | 12:504->512 | 10:512->512 |
| `consumers` `BTreeMap<KBytes, Consumer>` | 24+56 | 1:96->96, 2:176->192, 4:336->384 | 6:496->512 | 5:464->512 | 5:512->512 |
| pub/sub `BTreeMap<KBytes, BTreeSet<KBytes>>` | 24+32 | 1:72->80, 2:128->128, 4:240->256 | 8:464->512 | 7:472->512 | 6:464->512 |

Variant with a 16 B `KBytes` (rows that change):

| Tree | K+V B | small-leaf tiers | full leaf | internal (Plain) | internal (Counted) |
|---|---|---|---|---|---|
| zset `BTreeSet<ZKey>` | 24+0 | 1:40->48, 2:64->64, 4:112->112, 8:208->224, 18:448->448 | 20:496->512 | 15:504->512 | 12:512->512 |
| WATCH | 16+16 | 1:48->48, 2:80->80, 4:144->160, 9:304->320 | 15:496->512 | 12:504->512 | 10:512->512 |
| PEL | 16+32 | 1:64->64, 2:112->112, 4:208->224, 9:448->448 | 10:496->512 | 8:472->512 | 7:480->512 |
| `consumers` | 16+56 | 1:88->96, 2:160->160, 4:304->320 | 6:448->512 | 6:504->512 | 5:472->512 |
| pub/sub | 16+32 | 1:64->64, 2:112->112, 4:208->224, 9:448->448 | 10:496->512 | 8:472->512 | 7:480->512 |

Consequences (24 B): a 1-member zset is one 48 B block, a 3-member zset one
160 B block (std: one ~360 B leaf); a 1-entry PEL one 80 B block. Every node
lands in its class with too little slack for one more element (leaf: one
slot; internal: one slot plus its edge and count). `TARGET = 512` is one
constant (Determ Q4); B-6 evaluated 1024 for large zsets and kept 512
(§13.7). The table is
regenerated by a test (B-5) that asserts every row.

### 4.6 Memory accounting

`heap_bytes(class)` (Determ Q8) walks the tree and returns Σ over the tree's
live nodes of `class(layout)`, where `layout` is exactly the layout the node
was allocated with (the root leaf's tier included). The tree owns no other
block, so with `class = KvAlloc::class_size` it equals **exactly** the sum of
the heap's class sizes over the tree's live blocks; Determ's property test
checks `in_use` against it. Cost: one visit per internal node (leaves are
counted from the bottom internal level's edges plus the root leaf's `cap`),
O(n / L_CAP); no per-tree counter. `node_usage()` returns the same walk as
`{ leaves, internals, root_leaf_cap, leaf_layout, internal_layout }`.

## 5. Invariants (the unsafe code relies on these)

- **I1** `root.is_none() ⇔ len == 0`. An empty tree owns no node. (`height`
  is 0 when empty.)
- **I2** Every leaf is at depth `height`; every internal node at depth
  `< height`.
- **I3** For every node, `len ≤ cap` (leaf: header `cap`; internal: `I_CAP`);
  key and value slots `[0, len)` are initialized, `[len, cap)` are not.
- **I4** An internal node with `len = k` has `k + 1` initialized, non-null
  edges; child `i` has `parent == this` and `parent_idx == i`, and is a node
  of the level below.
- **I5** The root's `parent` is `None`.
- **I6** Every non-root node has `len ≥ 1`. Every non-root node **not on the
  right spine** (the path of last edges from the root) has `len ≥ L_MIN` /
  `I_MIN`. (The right-spine relaxation is what the append split, §6.2, needs;
  at most one underfull node per level, so I12 still holds.)
- **I7** Only a root leaf may have `cap < L_CAP`; its `cap` is one of the
  tier capacities of §4.3.
- **I8** (logical, *not* relied on for safety) in-order keys are strictly
  increasing under `Ord`. An inconsistent `Ord` can break I8; it may give
  wrong answers, but no unsafe code depends on I8 (every index comes from
  structure: `len`, edge indices, counts).
- **I9** (`Counted`) `counts[i]` equals the number of KVs under edge `i`.
  Maintained structurally only (no user code involved); `nth` additionally
  bounds-checks `i < len` before descending and clamps each step to
  `[0, len]`.
- **I10** Every node was allocated by `self.alloc` (or a clone of it, same
  allocator by `MoveStable` clause 2) with the layout recomputed from
  `(kind, cap)`; it is freed exactly once, with that layout.
- **I11** `self.len` equals the number of initialized KV slots in the tree.
- **I12** `height ≤ MAX_HEIGHT = 48`. Non-spine internal nodes have ≥ 3
  children, so `n ≤ usize::MAX` gives height ≤ log3(2^64) + spine ≈ 42.
  Reservation arrays/chains are sized by this bound.
- **I13** No `&Node` / `&mut Node` reference ever covers a whole node.
  Nodes are reached through raw pointers with field projections; references
  are created only to single key/value slots (for `Ord` calls and for values
  handed to the user). This is what makes `iter_mut` sound (§7.2).

A test-only `check_invariants()` validates I1-I7, I9, I11 (and I8 for
well-behaved `Ord`) after every operation in the model tests.

## 6. Algorithms

### 6.1 Search

Descend from the root; in each node search keys `[0, len)` with
`q.cmp(k.borrow())`, yielding `Found(i)` or `GoDown(i)` (edge `i`): a linear
scan when `len <= 16`, otherwise `slice::binary_search_by` (B-6, §13.7). The
result index is always in `[0, len]` whatever `Ord` returns. User code
(`Ord`, `Borrow`) runs only here, before any mutation.

### 6.2 Insert (transactional, exact reservation)

1. Empty tree: allocate a tier-0 leaf (1 allocation). On failure return
   `Err(InsertError((k, v)))`; the tree is still empty.
2. Search. `Found` -> swap the value in place, return `Ok(Some(old))`. No
   allocation, no structural change.
3. `GoDown` reaches leaf edge `(leaf, i)`. If `leaf.len < leaf.cap`: shift and
   write, update counts, `len += 1`. Done (0 allocations).
4. Full root leaf with `cap < L_CAP`: grow to the next tier (§4.3,
   1 allocation), then step 3.
5. Otherwise count the **split chain** by walking up parent pointers (reads
   headers only, no user code): `s` = the leaf plus every consecutive full
   ancestor. If the chain includes the root, one more node is needed for the
   new root. Required nodes:
   `need = s + [chain reaches root]` = 1 leaf + `(s - 1)` internal
   `+ [1 internal]`.
   The maximum is `h + 2` (leaf split, all `h` internal levels split, new
   root). In the spec's convention (height = number of levels = `h + 1`)
   that is exactly "height + 1", the `+1` being the new root.
   Allocate exactly `need` nodes into a free chain; if any
   allocation fails, free the ones already obtained (`deallocate` cannot
   fail) and return `Err(InsertError((k, v)))`. **Nothing has been mutated
   at that point**, so the tree is unchanged.
6. Perform the splits bottom-up, consuming the chain; every step is
   infallible and runs no user code. Return the handle of the inserted
   slot (needed by `Entry`).

Exactness matters: worst-case reservation would allocate (and could fail on)
`h + 2` nodes for an insert that needs none.

**Split point.** Normal case: median (`left = ⌊cap/2⌋`, median up,
`right = rest`; both ≥ MIN). **Append case**: if the insertion is at the end
of the rightmost leaf (tracked during descent: every edge taken was the last
edge), split so the left keeps `cap - 1`, the median goes up and the right
holds the new element; internal nodes on the spine split the same way
(left `I_CAP - 1` keys). This gives ~`(cap-1)/cap` fill for monotonic
inserts (stream ids, `try_from_iter_in` of sorted input, ascending
deadlines) instead of 50%. I6 allows the underfull spine nodes. Lands in B-5;
removal (§6.4) is written for any `len < MIN` from B-2 so the invariant is
not retrofitted.

**`try_reserve_insert`** (Determ Q5: confirmed) generalizes step 5 for
"remove, then re-insert" sequences: ZADD re-score and ZINCRBY move a member
without cloning it. Flow: `let mut r = tree.try_reserve_insert()?;` (an
`AllocError` here leaves the old entry in place), `let old = r.take(&probe);`,
mutate, `r.insert(new_key, v);` — the insert is **guaranteed**. The guard
reserves the worst case: 1 tier-0 leaf if the tree is empty; the next tier's
leaf if the root is a small leaf; otherwise 1 full leaf + `h + 1` internal
nodes. The chain is held by a `ReservedInsert<'a>` guard that borrows the
tree mutably and offers `get`, `contains_key`, `remove`, `remove_entry`,
`take` (set), `pop_first`, `pop_last`, and `insert(self, k, v) -> Option<V>`
(**infallible**). Removals can only lower `h` and, inside the guard, never
shrink the root leaf (§4.3), so the reservation stays sufficient; if they
empty the tree, any reserved leaf becomes the new root. Unused nodes are
freed when the guard drops. No per-tree field is needed (the chain lives in
the guard, 24 B), and nodes cannot cross trees because the guard holds `&mut`
to its tree. Milestone B-3.

**Superseded for the re-score path (§13.3):** `try_replace_key` /
`try_replace` move one entry with only the allocations its new position
needs, usually none. `try_reserve_insert` stays for general sequences, at
worst-case cost.

### 6.3 Other allocating operations

- `try_clone`: structural copy, node by node, preserving shapes and the root
  tier; no `Ord` calls, order trivially preserved. A guard records the
  partially built tree; on allocation failure or a `Clone` panic it drops the
  cloned KVs and frees the nodes. Source untouched. New tree uses
  `self.alloc.clone()`.
- `try_from_iter_in(iter, alloc)`: insert one by one, with an O(1) append
  fast path when the item compares greater than the current last key (one
  `Ord` call). On failure the partial tree is dropped and `Err(AllocError)`
  returned — **all-or-nothing**. Duplicates: **the last pair wins** (key and
  value, as in std; Determ Q15). It costs nothing: on `Found` the build path
  swaps both the stored key and value and drops the old pair.
- **[D3]** `try_extend(iter)`: **prefix semantics**. Items before the failing
  one stay inserted; the failing `(K, V)` comes back in the error; the rest of
  the iterator is dropped. All-or-nothing would require recording every
  replaced value (an allocation itself). The old subset doc lists `extend` as
  not needed, so this should cost nothing.

### 6.4 Removal never requires an allocation (proof)

Removal of a KV found by search, `pop_first`/`pop_last`, `retain`,
`drain_range`, `OccupiedEntry::remove`:

1. If the KV is in an internal node, swap it with its in-order predecessor
   (the last KV of the rightmost leaf of its left subtree): two `ptr::swap`s.
2. Remove from the leaf: `ptr::read` the KV, shift the tail left.
3. If the leaf is the root: if `len == 0`, free it, `root = None` (I1). Done.
4. If the node (non-root) has `len < MIN` and is off the spine — or is on the
   spine with `len == 0` — rebalance with an adjacent sibling `s` through the
   parent separator: **merge** if `node.len + 1 + s.len ≤ cap` (move separator
   and all of the right node into the left, fix moved children's parent
   pointers, remove separator and edge from the parent, **free** the right
   node), otherwise **steal** one KV (and one edge for internal nodes)
   through the separator. One of the two always applies: merge fails only if
   `s.len > cap - 1 - node.len ≥ MIN`, so `s` can give one.
5. If a merge left the parent underfull, repeat step 4 one level up.
6. If the root is an internal node with `len == 0` (one edge), make its only
   child the root (`parent = None`), free the old root, `height -= 1`.
7. (Best effort, §4.3) if `h == 0` and `len < cap / 4` and a smaller tier
   exists, try to move the root leaf to a lower tier (§4.3).

Every step moves KVs/edges between nodes that already exist or frees a node.
No step calls `allocate`. Small leaves (§4.3) are only ever roots, which have
no siblings, so merges never meet a non-`L_CAP` leaf, and step 6 always
promotes a full-capacity node. Hence **removal never requires an
allocation**: `remove`, `take`, `pop_*`, `retain`, `drain_range` are
infallible. They also run no user code after the initial search
(`retain`'s predicate runs between removals, §8).

The one allocation removal may *attempt* is the optional root-leaf shrink of
§4.3 (step 7, single-root-leaf trees only), made after steps 1-6 have left
the tree fully consistent. Its failure (refusal or panic) is not a removal
failure: on refusal the current leaf is kept; on panic the tree is valid and
the removed element is dropped during unwinding.

### 6.5 Range (never panics)

Find the front and back leaf edges in one simultaneous descent:

```
node = root
loop:
    lo = lower_edge(node, start)   // Included(x): first i with k[i] >= x; Excluded(x): first i with k[i] > x; Unbounded: 0
    hi = upper_edge(node, end)     // Included(x): first i with k[i] > x;  Excluded(x): first i with k[i] >= x; Unbounded: len
    if lo > hi       -> empty range
    if lo < hi       -> diverge: descend the front alone along `start`, the back alone along `end`; KV `lo` lies between, non-empty
    if node is leaf  -> empty range (front == back)
    node = child(lo)
```

`lo > hi` covers `start > end` and `(Excluded(x), Excluded(x))`, so there is
no bound-vs-bound comparison and no panic. The front ≤ back ordering is
established by edge positions, not by `Ord`, so a lying `Ord` produces a
wrong but structurally valid range. `Range::next` stops when front == back;
`next_back` symmetric. `Range` is double-ended and fused, not exact-size
(like std).

### 6.6 `retain`, `drain_range`

Both walk the tree with a leaf-edge handle and remove through the
"remove-and-return-next-position" form of §6.4 (std's
`remove_kv_tracking`), amortized O(1) per step plus rebalancing.

`drain_range(r)` -> `DrainRange`, a forward iterator yielding `(K, V)` by
value. Each `next` completes one full removal before returning, so the tree
is valid between calls and after `mem::forget`. **Drop removes and drops the
rest of the range** (`Vec::drain` semantics, convenient for ZREMRANGEBYSCORE,
XTRIM) with a guard so a panicking element `Drop` still finishes the job
(Determ Q7). Infallible: removal never requires an allocation (§6.4). For
`Counted`, also
`drain_range_by_index` (ZREMRANGEBYRANK).

### 6.7 Counted operations

- Insert: after the KV is placed and splits are done, the halves of each
  split internal node get counts recomputed from their edges (counts move
  with their edges); every ancestor above the topmost split gets
  `counts[parent_idx] += 1`, walking parent pointers. O(h + split work).
- Removal: `-= 1` along the path from the physical leaf; steal adjusts the
  two siblings' parent counts by `±(1 + moved edge's count)`; merge sets
  `counts[left] += 1 + counts[right]` and removes `counts[right]`.
- `rank(q)`: the number of elements `< q` (lower bound), defined whether or
  not `q` is in the tree (Determ Q10). Descend; at an internal node with
  result index `i`, `rank += Σ counts[0..i] + i`; `Found(i)` in an internal
  node adds `Σ counts[0..=i] + i` and stops; in a leaf `rank += i`.
  O(h · I_CAP).
- `count_range(r)` (Determ Q10): `upper(end).saturating_sub(lower(start))`
  with two rank descents: `lower` = `rank(x)` for `Included(x)`,
  `rank_le(x)` (number `≤ x`) for `Excluded(x)`, 0 for `Unbounded`; `upper`
  = `rank_le(x)` for `Included(x)`, `rank(x)` for `Excluded(x)`, `len` for
  `Unbounded`. Every bound kind works, `lo > hi` (and `(Excluded(x),
  Excluded(x))`) gives 0 through the saturation, never a panic. O(log n).
- `nth(i)`: bounds-check `i < len`; at each internal node scan edges,
  subtracting `counts[e] + 1` until `i ≤ counts[e]` (descend, or hit KV `e`).
- `range_by_index(a..b)`: clamp to `[0, len]`, locate both ends with the `nth`
  descent, return an `Iter` with exact length `b - a` (empty if `a ≥ b`).

Expected cost: one extra word write per level on insert/remove — within the
accepted ~5%; measured in B-6 (§13.7).

### 6.8 `clear`, `Drop`, `Debug`, `PartialEq`

`clear` detaches `(root, height, len)` first (the tree is empty from that
moment), then runs the dying traversal of §7.3 with `&self.alloc`; no `Clone`
of `A` is needed. `Drop` does the same. `Debug`/`PartialEq` iterate; no
allocation.

## 7. Iterators: soundness

### 7.1 Shape

`Iter`/`Keys`/`Values`/`Range` hold two leaf-edge handles `(node, height,
idx)` and (for `Iter`) a remaining length; `Iter` descends lazily on first
use so `iter()` is O(1). `Iter`, `Keys`, `Values`, `IterMut`, `ValuesMut`,
`IntoIter` are double-ended and exact-size; `Range` double-ended. All fused.

### 7.2 `iter_mut` aliasing and variance

`IterMut` yields `(&'a K, &'a mut V)`. Soundness rests on I13: values handed
out are references to individual value slots; navigation reads only headers
and edge arrays (and never writes), through raw pointers derived from the
root pointer (whose provenance covers the whole block). The front and back
handles never yield the same slot (the remaining length stops them). Hence
no yielded `&mut V` is ever aliased by a reference or a write, under both
Stacked and Tree Borrows (checked with Miri, both models).

Variance (compile tests in B-3): `BTreeMap`, `BTreeSet`, `Iter`, `Keys`,
`Values`, `Range`, `IntoIter` are covariant in `K` and `V`
(`PhantomData<(K, V)>`, `PhantomData<&'a (K, V)>`); `IterMut`, `ValuesMut`,
`Entry`, `DrainRange`, `ReservedInsert` are invariant in `V` (`&'a mut`).
`A` is stored by value (covariant).

### 7.3 By-value iteration and dropck

`IntoIter` owns the nodes and `A`. It uses dying handles: when the front
moves out of a node (all of its KVs consumed), that node is freed; the back
end frees symmetrically. A node is never freed while the other handle is
inside it, because front == back terminates iteration. `Drop` reads out and
drops the remaining KVs, then frees the nodes still on the front-back path.
Panic safety: the drop loop is wrapped in a guard; if a `K`/`V` `Drop`
panics, the guard continues dropping the rest and freeing nodes (a second
panic aborts, as with every Rust container). No double drop: a KV is
`ptr::read` exactly once, and the handle advances before the read value is
dropped.

**dropck without `#[may_dangle]`** (unstable): `BTreeMap` and `IntoIter`
implement `Drop`, so the compiler assumes their destructors may use any
`K`/`V`, and requires borrowed data in `K`/`V` to strictly outlive the
container. Practical effect: `let m = ..; let s = String::new();
m.insert(&s, ..)` does not compile (std accepts it). Determ stores owned keys
and values only (Determ Q14), so this restricts nothing there. `PhantomData<(K,
V)>` supplies covariance and the auto-trait behaviour of owning `K` and `V`;
it would also matter for dropck if `may_dangle` were ever adopted.

**Elements drop before the allocator** (Determ Q14: `KBytes` frees through a
static call into the heap, so the heap must outlive every element). The tree's
`Drop::drop` body drops every `K`/`V` and frees every node; the `alloc` field
is dropped by the compiler only after `Drop::drop` returns. `IntoIter` (which
owns `A` after `into_iter`) and `clear` follow the same order; `clear` keeps
`A` in the tree. The guard that continues dropping after a panicking element
runs inside `Drop::drop` too, so the order also holds on unwind. Tested from
B-2 with an allocator whose `Drop` sets a flag that every element `Drop`
asserts is still clear.

### 7.4 Send / Sync

Raw pointers make everything `!Send + !Sync` by default; restored by
`unsafe impl`s mirroring std plus the allocator:
`BTreeMap`/`BTreeSet`/`IntoIter`: `Send` if `K, V, A: Send`, `Sync` if
`K, V, A: Sync`. `Iter`/`Range`/`Keys`/`Values`: `Send + Sync` if
`K, V: Sync`. `IterMut`/`ValuesMut`: `Send` if `K, V: Send` (std's bounds); `Sync` if
`K, V: Sync`. With `KvHeap` (`!Send`) every tree is `!Send`, as it must be.

## 8. Panic safety

User code that can run inside an operation: `Ord::cmp`, `Borrow::borrow`,
`K`/`V` `Drop`, `Clone` (`try_clone`), closures (`retain`, `or_insert_with*`,
`and_modify`), `Iterator::next` (`try_extend`, `try_from_iter_in`), and the
allocator's `allocate`/`deallocate`.

**Principle: user code only runs while the tree satisfies every invariant.**
Structural mutation (shifts, splits, merges, steals, count updates) is
pure pointer and `ptr::copy` work with no user callbacks, so a panic can
never observe or abandon a half-done rebalance.

| Panic site | Tree state afterwards |
|---|---|
| `Ord`/`Borrow` during search (any op) | unchanged (search precedes mutation; reserved nodes, if any, freed by guard) |
| `allocate` panics during reservation | unchanged; nodes already reserved freed by guard |
| `or_insert_with` closure | unchanged; reservation freed; key dropped |
| `retain` predicate | valid; elements already rejected are removed, the rest kept |
| `try_extend` / `try_from_iter_in` source iterator or `Ord` | `try_extend`: valid, prefix inserted; `try_from_iter_in`: partial tree dropped |
| `Clone` in `try_clone` | source unchanged; partial clone dropped and freed |
| `K`/`V` `Drop` in `clear`/`Drop`/`IntoIter`/`DrainRange` drop | tree already detached (empty) or range-removal continues via guard; remaining elements dropped; no double drop |
| `Drop` of an old value returned by `insert` | runs in the caller, not inside the tree |

Values displaced by `insert` (old `V`), `OccupiedEntry::insert` and removals
are always returned, never dropped inside the tree. Leaking instead of UB is
the fallback anywhere a second panic aborts.

## 9. Error type **[D2]**

The spec lists `insert -> Result<Option<V>, AllocError>` and asks whether to
hand back the key/value. Decision: **hand them back** with
`InsertError<T>`:

- map `insert`, `VacantEntry::insert`, `Entry::or_insert`: `InsertError<(K, V)>`;
- set `insert`/`replace`: `InsertError<T>`;
- `or_insert_with*`/`or_default`: `InsertError<K>` (the value was never made);
- `try_extend`: the failing item;
- `try_clone`, `try_from_iter_in`, `try_reserve_insert`: plain `AllocError`
  (nothing to hand back).

Compatibility with Determ's `AllocError` expectation: `From<InsertError<T>>
for AllocError` (allowed by the orphan rules: `InsertError` is local) means
every `tree.insert(k, v)?` inside a function returning `Result<_,
AllocError>` compiles unchanged and drops `(k, v)` exactly as an
`AllocError`-returning `insert` would. Code that needs the data (avoiding a
`Bytes` clone to retry or restore) calls `into_inner()`. The only code that
changes is an explicit `Err(AllocError)` pattern match. Cost: the `Err`
variant is `size_of::<(K, V)>()`, returned by value (moves, no
allocation).

Re-inserting a just-removed element can itself need an allocation (removal
may have merged nodes), so handing the element back does not by itself make
"remove then insert" atomic; that is what `try_reserve_insert` (§6.2) is for.

## 10. Unsafe surface summary

All unsafe code sits in one `node` module (raw layout, slot access, handle
navigation, split/merge/steal primitives) plus `Send`/`Sync` impls. Every
`unsafe` block carries a `// SAFETY:` comment naming the invariant(s) of §5
it relies on. Public API is entirely safe. `#![deny(unsafe_op_in_unsafe_fn)]`
is already on.

## 11. Testing plan

- **Model-based proptest** against `std::collections::BTreeMap`/`BTreeSet`:
  random op sequences (insert, remove, get, get_mut, entry variants,
  pop_first/last, first/last, retain, drain_range (full and partially
  consumed, then dropped), range with random `Bound` pairs including
  `lo > hi` and `(Excluded(x), Excluded(x))`, interleaved `next`/`next_back`,
  iter_mut writes, clear, try_clone, try_extend, into_iter partially
  consumed then dropped, rank/nth/range_by_index vs the model's index).
  `check_invariants()` after every op. Key types: `u8` (heavy collisions),
  `u64`, a 40 B ZKey-like key compared through `dyn` (`Borrow<dyn View>`),
  `Bytes`-like with `[u8]` lookups, a 128 B key (forces `MIN_CAP = 5` nodes,
  so trees are deep at a few hundred elements). Both `Plain` and `Counted`.
  A test-only switch forces the append split everywhere to stress I6's spine
  relaxation.
- **Fault injection at every allocation**: a counting allocator (`Faulty<_,
  FailAfter>` from forge-alloc as a dev-dependency, plus a local one counting
  live blocks). For each allocating op on a range of tree shapes (empty, each
  root tier, full root leaf, full split chains to the root at h = 1, 2, 3),
  for `n in 0..needed`: fail the `n`-th allocation, assert `Err`, assert the
  tree is **bit-for-bit unchanged** (structural fingerprint: node pointers,
  heights, lens, caps, keys, values, counts, `len`) and live blocks ==
  nodes. Also assert success after `needed` allocations uses exactly
  `needed` (exactness of §6.2).
- **Panic injection**: keys/values whose `Ord`/`Clone`/`Drop` panic on the
  n-th call (thread-local countdown) and closures that panic; assert the
  §8 table, no leaks (live-block count), and no double drop (drop counters).
- **Miri** (Stacked and Tree Borrows) on small cases only: a few hundred
  operations, 128 B keys for depth, iter_mut + next_back interleavings,
  IntoIter partial drop, panic paths. No byte loops over 64 KiB under Miri.
  loom not needed (single-threaded structure).
- **Compile tests**: `size_of` of `BTreeMap<_, _, Global, _>` == 24;
  variance fns (`fn f<'a>(m: BTreeMap<&'static str, u8>) -> BTreeMap<&'a
  str, u8>`); Send/Sync assertions; `compile_fail` doctests: a tree over
  `KvHeap`-like `!Send` allocator is `!Send`; constructing over a
  non-`MoveStable` allocator fails; `Clone`/`FromIterator` not implemented.
- **Class landing**: a test regenerates §4.5's table and asserts each row
  against `SpanHeap::class_size`.
- **Fuzz** (B-6): a `forge-fuzz` target driving the model test from bytes.

## 12. Benchmarks (`forge-bench`, criterion)

vs `std::collections::BTreeMap` (same element types), `A = Global` and
`A = SpanHeap`, n = 1e2 / 1e4 / 1e6, keys `u64`, 40 B ZKey-like, `(Id, 48 B)`:
insert random / ascending, get hit / miss, remove random, `pop_first` drain,
full `iter`, short `range` (10 elements), `try_clone`; Counted vs Plain on
insert/remove/rank/nth. Memory: bytes per element after random and ascending
inserts (std measured with a counting global allocator).

Gates (confirmed by Determ): Plain/`Global` within 1.15x of std on
get/insert/remove; Counted ≤ 1.08x Plain on insert/remove; bytes/element ≤
std for random inserts and ≤ 0.65x std for ascending inserts. Plus a
small-set churn report: a 1-, 3- and 10-member set built and dropped 1M
times on a `SpanHeap`, reported against std.

## 13. Milestones

Each milestone ends with an adversarial review loop (review -> fix -> fresh
re-review until only low findings).

| | Scope |
|---|---|
| B-1 | This document; Determ review (done, r1). |
| B-2 | `node` module (plan consts, raw layout incl. `cap` header, full-cap leaves only), Plain map/set core: constructors, `len`/`is_empty`/`clear`/`Drop` (elements before allocator), lookups (`dyn` and `[u8]` Q), transactional `insert` with exact reservation, `entry`, `InsertError`, removal (`remove`, `take`, `pop_*`, `first`/`last`) written for any `len < MIN`, `Debug`/`PartialEq`/`Eq`/`Default`, `check_invariants`, model proptest, fault + panic injection, `SpanHeap` `in_use == 0` after clear/drop, Miri. |
| B-3 | `iter`, `iter_mut`, `keys`, `values`, `values_mut`, `IntoIterator` x3 (dying), `range` (§6.5), `retain`, `drain_range` (drop removes the rest), `try_clone`, `try_from_iter_in` (last pair wins), `try_extend`, `try_reserve_insert` / `ReservedInsert`, `heap_bytes(class_fn)` + `node_usage`; variance/dropck/Send compile tests. |
| B-4 | `Counted`: count maintenance, `rank` (lower bound), `index_of`, `nth`, `nth_mut`, `range_by_index`, `count_range`, `drain_range_by_index`; model tests vs indices. |
| B-5 | Small-leaf tiers (growth on insert, best-effort shrink on removal, §4.3), append split, bulk `drain_range` by tree split (§13.3), class-landing test (§4.5), search tuning by benchmark. |
| B-6 | Benchmarks + gates incl. the 1/3/10-member churn report, Counted ≤ 1.08x Plain reported with ZKey Counted tree height and node count at 1k/100k/1M (§13.4), re-score bench (ZINCRBY on 1k members: `try_replace_key` vs remove + insert, §13.3), 1024 B target evaluation for large zsets, fuzz target, rustdoc/README/CHANGELOG, forge-containers 0.2.0 (full CI sequence locally before push, including `cargo doc -D warnings`). Done, results and the gate misses in §13.7; the fuzz target is deferred. |
| B-7 | Bulk reservation for all-or-nothing multi-member commands: `try_reserve(n)` / `release_reserve()` on map and set, spares held in the tree, forge-containers 0.2.1. Design, bound and proof in §14. |
| B-8 | Re-key fast paths for `try_replace_key` / `try_replace`: in place, shift within the leaf, insert into another leaf with room; Determ ZINCRBY bench; forge-containers 0.2.2. Design and numbers in §17. |
| B-9 | Cheap `try_reserve` when the spares already cover the request: `level_bounds` in `u64` with constant divisors, an inlined covered check; Determ standing-reservation bench; forge-containers 0.2.3. Design, proof and numbers in §18. |

### 13.1 B-2 implementation notes (2026-12-30)

Code: `crates/forge-containers/src/btree/` (`node.rs` raw layout and slot
primitives, `map.rs`, `set.rs`, `entry.rs`, `tests.rs`). As designed, with
these specifics:

- `height` is a `usize` (the struct was 3 words with a ZST allocator; 4 since the §14 spare-pool pointer).
- Internal nodes record `cap = I_CAP` in the header, so value and edge offsets
  come from the header alone and do not depend on `C`; the public iterators
  (B-3) can therefore be generic over `K, V` only.
- Removal of an internal element reads it out and writes the predecessor into
  its slot (equivalent to the swap in §6.4).
- Only `Plain` exists; `Counting` is sealed so `Counted` (B-4) is additive.
  All leaves are full-capacity until the tiers of B-5 (`Header::cap` and the
  cap-derived offsets are already in place).
- A crate-private in-order `Walk` backs `Debug` / `PartialEq` until the public
  iterators.
- `forge-alloc` is a **dev**-dependency only (`SpanHeap` + `HeapPages` for the
  `in_use == 0` test and the class-table cross-check). The normal
  dependencies are unchanged.

Tests (`btree::tests`): proptest model tests against `std` (128 B keys for
depth, `u32` keys, a 16-key collision-heavy space; `check_invariants` and a
full content comparison after every op); fault injection refusing the n-th
allocation for every n on every probe (tree fingerprint and live-block count
unchanged on failure, success uses exactly the refused count, a root split
is observed); entry `or_insert_with` reserving before `f` and freeing on a
panicking `f`; `Ord` panic injection at every comparison index (tree
unchanged, no leak); panicking element `Drop` in `clear` and `drop` (every
other element dropped exactly once, every node freed); elements drop before
the allocator (Q14); `SpanHeap::stats().in_use == 0` after `clear` and after
drop; frees use the exact allocation layout; `[u8]` and `dyn Trait` queries;
the plan-capacity rows of §4.5. Tests named `miri_*` (and the small unit
tests) are sized for Miri and were run one at a time.

### 13.2 B-3 implementation notes (2026-12-30)

New files: `raw.rs` (leaf-edge navigation and the dying traversal),
`iter.rs` (map iterators and `DrainRange`), `compile_tests.rs` (doctests,
`cfg(doctest)` only). `btree::map` and `btree::set` are now public modules
holding the iterator and guard types (as in `std::collections::btree_map` /
`btree_set`); `BTreeMap`, `BTreeSet`, `NodeUsage` and the entry types are
also re-exported from `btree`. As designed, with these specifics:

- **Positions** are leaf edges `(leaf, idx)`. Each gap of the in-order
  sequence has exactly one, so `front == back` ends a walk without `Ord`.
  The handles descend eagerly: `iter()` is O(height), not O(1) as §7.1 says.
  This does not change asymptotics and keeps the handle types plain `Copy`.
- **`range`** descends with both bounds at once (§6.5). Within one node a
  bound is located as "inside edge e", "just before element i" or "just
  after element i"; these have a total order, so reversed bounds are found
  at the first node where the bounds diverge and give an empty range. Below
  that node each bound descends alone, and subtree order keeps
  `front <= back` even if `Ord` lies. Never panics. Tested on every
  bound-kind combination around every key, and with an `Ord` that answers at
  random (Miri).
- **Tracked removal** (`remove_kv_tracking`, used by `retain` and
  `drain_range`): only the leaf-level rebalance step moves elements between
  leaves. Higher levels move whole subtrees, which leaves leaf edges intact.
  So the tracked edge is remapped once (`remap_leaf_edge`, mirroring
  `rebalance`'s merge, rotate-left and rotate-right choices), and it becomes
  `None` when the tree empties.
- `drain_range` counts the range once up front (pure navigation, no `Ord`),
  then removes `count` elements from the tracked front. So `DrainRange` is
  `ExactSizeIterator`. It is forward-only, as §6.6 specifies.
- `try_clone` clones bottom-up: each subtree is built in isolation under a
  guard that owns the partial subtree (with `len` and edges kept consistent)
  and takes it apart with the dying traversal on error or panic. Nothing is
  attached to a parent until it is complete. It needs `A: Clone + MoveStable`
  (`MoveStable` because it builds a new tree, D1).
- `try_from_iter_in` uses `replace_entry` per item (last pair wins, key and
  value). The O(1) append fast path of §6.3 is left to B-5 with the append
  split.
- `try_reserve_insert` reserves 1 leaf, plus `height + 1` internal nodes if
  the tree is non-empty. `ReservedInsert` offers `map`, `get`, `get_mut`,
  `contains_key`, `remove`, `remove_entry`, `pop_first`, `pop_last` and
  `insert(self, ..) -> Option<V>`. The set variant offers `contains`, `get`,
  `remove`, `take`, `pop_first`, `pop_last` and `insert(self, k) -> bool`.
- `heap_bytes(class)` and `node_usage()` share one walk over internal nodes;
  leaves are counted from the bottom internal level's edges.
- `IntoIter`, `clear` and `Drop` share one dying traversal (`DyingRange`),
  which replaces B-2's `drop_tree`. It is double-ended and frees a node when
  either end leaves it.
- Review fixes: **R-1** `Entry` / `VacantEntry` / `OccupiedEntry` are
  `Send`/`Sync` exactly when `&mut BTreeMap` is. New iterators mirror std:
  `Iter` / `Range` / `Keys` / `Values` need `Sync` elements; `IterMut` /
  `ValuesMut` / `IntoIter` need `Send` elements for `Send`. `DrainRange` and
  `ReservedInsert` follow `&mut BTreeMap`. **R-2** `replace_entry` (and
  `insert`, `VacantEntry::insert`) share `insert_vacant`, which reuses the
  one search position. **R-4** node sizes are computed with checked
  arithmetic (`ck_add` / `ck_mul` / `ck_round_up`, message "node layout
  overflows usize"). It runs in const evaluation, so an oversized `K`/`V`
  becomes a compile-time error. This is reachable only on 32-bit targets,
  because rustc limits type sizes on 64-bit. The runtime slot offsets stay
  unchecked: each one is below a size validated this way. **R-3** (debug
  node-kind marker) is not done. It would change the header, and so the
  capacity tables, between debug and release builds.
- Variance as §7.2. `IterMut` is invariant in `K` too (as std, because of
  `PhantomData<&'a mut (K, V)>`).

Tests added: the model proptests gained `Range` (mixed front/back against a
filter of the model), `Retain`, `Drain` (partial take, then drop), `Move`
(`try_reserve_insert` remove + insert) and `IterMix`. There are also
dedicated tests:

- iterators in mixed directions, `ExactSize`, `iter_mut` / `values_mut`;
- `into_iter` full, partial and panicking (every element dropped once,
  elements before the allocator, every node freed);
- all range bound combinations, including `(Bound<&[u8]>, Bound<&[u8]>)`;
- a lying `Ord`;
- `retain` with a panicking predicate and a panicking `Drop`;
- `drain_range` partial, forgotten, reversed and with a panicking `Drop`;
- `try_clone` with every allocation refused and every `Clone` panicking;
- `try_from_iter_in` duplicates and all-or-nothing;
- `try_extend` prefix;
- `try_reserve_insert` at every size, with insertion under a zero
  allocation budget, emptying inside the guard, and every reservation
  failure;
- `node_usage` against live blocks, and `heap_bytes` equal to the
  `SpanHeap` `in_use` delta (with `SpanHeap::class_size`) through churn,
  clone and retain;
- auto-trait assertions, and variance (positive tests plus compile-fail
  doctests, including dropck).

Deferred: `range_mut` (non-goal); the `Iter` lazy descent; the
`try_from_iter_in` append fast path (B-5); R-3.

### 13.3 B-3 review fixes (2026-12-30)

Both reviews (ours and Determ's) found the same MEDIUM: `try_reserve_insert`
always reserves the worst case. That is 1 leaf plus `h + 1` internal nodes,
mostly freed again, so every re-score costs 2 to 6 allocate/free pairs. Near
OOM it can also fail where take-then-insert would have succeeded.

**Chosen design: option (a), a combined operation.**
`BTreeMap::try_replace_key(old, new_cmp, f)` and `BTreeSet::try_replace(old,
new_cmp, f)`:

1. Search `old`. If it is absent, return `Ok(None)`; `f` does not run.
2. **Soft-remove** the old entry: read it out of its slot (the predecessor
   moves up if it was internal) **without rebalancing**. The tree keeps its
   shape, so this is exactly undoable with no allocation. At most one leaf
   is one element short, and only the root can be empty.
3. Find the new position with `new_cmp` (how the new key compares to a
   stored key) and reserve exactly what an insertion there needs
   (`reserve_for`). That is **zero** nodes unless the target leaf is full. On
   `AllocError`, undo step 2: the map is unchanged, the old entry is in
   place, and `f` has not run.
4. Run `f(old_k, old_v) -> (new_k, new_v)`, re-search `new_k` with `Ord` and
   insert it using the reservation. Then repair the deferred underflow, which
   never allocates. Unused reserved nodes are freed.

The design note warned that merges on the removal path can fill nodes on the
insert path. That is avoided by construction: nothing is merged until the
insert is done. Insertion never frees a node, so the short leaf is still
live when the repair runs. Splits above it leave its ancestors at
`>= MIN`, so `fix_underflow`'s precondition holds.

Contract on `new_cmp`: it must agree with `Ord` for the key `f` returns. If
it does not, the key is still inserted at its real position. If that
position needs a node and the allocation is refused, the error carries the
new pair back. The old entry is gone at that point, but the result is still
safe: no leak, no undefined behaviour. A closure is used rather than
`K: Borrow<R>`, so Determ can describe `(new_score, member)` from the
command arguments without building a key. If the new key equals another
stored key, that entry keeps its key and takes the value, and its old value
is returned, as with `insert`.

B-3 re-review (2026-12-30): if the old entry was internal, its slot holds
the predecessor after the soft removal, and a new key between the old
key's neighbours lands either at the end of the short leaf (which has room)
or in the **gap**: edge 0 of the leftmost leaf right of the slot. That leaf
may be full, so a same-key move (ZINCRBY by 0) could allocate and fail. A
key whose `Ord` position is the gap is now written into the internal slot
and the predecessor returns to its leaf (the undo path with the new pair):
no node, no split, no repair. So any move that stays between the old key's
neighbours, including the same key, allocates nothing and cannot fail. With
debug assertions on, `try_replace_key` asserts that `new_cmp` returns
`Equal` for the key `f` returned (the map stays valid; the old entry is
gone); tests exercise a lying comparator through an internal entry point
with the check off. Tests: same-key moves of every key, including internal
keys whose gap leaf is full (no allocation, identical shape); moves to just
before or after the old key and just past a neighbour; `Ord` panicking in
the re-search after `f`; a lying comparator refused at budget 0; and a
proptest of these moves with fault injection at every allocation (unchanged
fingerprint and no leak on refusal; valid, model-equal and leak-free on
success).

Third pass (with Determ's read review): the re-key tests use drop-tracked
128 B keys and values, so a leaked or twice-dropped key or value fails
natively, not only under Miri. Added: a far-move proptest (any key to any
target, descending and shuffled builds); internal keys moved to distant
full leaves; split chains that reach the hole leaf's sibling or a shared
ancestor, counted and asserted for leaf and internal old keys; `new_cmp`
panicking inside the debug contract check; lying comparators of every kind
(full leaf then gap, `Found` then full leaf, full leaf then `Found`); and a
memory cap showing that the stale reservation is freed before the fallback
allocates. `replace_key_impl` debug-asserts that the reservation it
overwrites is empty. No behaviour change.

Panics: if `new_cmp` or the search panics, the soft removal is undone. If
`f` or `Ord` panics after `f`, the old entry is gone, the underflow is
repaired and the reservation freed. A guard (`SoftRemoval`) owns the
pending state and the reservation.

`ReservedInsert` is kept for arbitrary remove-then-insert sequences, with its
cost documented. A lazy version cannot guarantee the insert without knowing
the key. It also gained `reserved_bytes(class)`. `heap_bytes` documents that
it excludes a live guard's reserve, and `mem::forget` on a guard is
documented to leak the reserve while the map stays valid. The set guard
gained `set()` (via `repr(transparent)` on `BTreeSet`), `reserved_bytes` and
a `Debug` that shows the set. Set `Range` already passes `size_hint` through.
`try_extend` (stored key kept, value replaced) and `try_from_iter_in` (last
pair wins for both) now document their duplicate handling against each
other. `InsertError<T>` gained `PartialEq`/`Eq` (comparing the input).

Tests:
- Zero allocations when no split is needed: a small map, and a ZINCRBY-style
  workload in which every move whose target leaf has room is asserted to
  allocate nothing.
- Fault injection at every allocation over moves into full leaves (built
  from ascending inserts). For each refused budget, `f` did not run, the
  fingerprint is unchanged and nothing leaked. The first budget that
  succeeds equals the blocks allocated, so the reservation is exact.
- A `Rekey` op in the model proptests.
- Edge cases: moving onto an existing key, a no-op move, internal-node
  (predecessor) keys, a lying `new_cmp` with and without an allocation
  budget, a panic in `new_cmp` and in `f`, and emptying the root leaf.
- Accounting for `reserved_bytes` and the set guard.

**B-6 bench (added):** a re-score on a 1k-member zset, comparing ZINCRBY via
`try_replace_key` against `remove` + `insert` (and against
`try_reserve_insert`), with allocations per operation reported.

**Deferred to B-5:** review R-2, a bulk `drain_range` that splits the tree
at the bounds (O(log n + k) instead of k tracked removals). It belongs with
the append-split work.

### 13.4 B-4 implementation notes (2026-12-30)

**Layout.** Counted internal nodes are
`header | keys | vals | edges[I_CAP+1] | counts[I_CAP+1]`, with one `usize`
per edge: `counts[i]` is the element count of the subtree under edge `i`.
`I_CAP` is planned with the counts included (§4.2), so a counted internal
node still fits its 512 B class (checked in `plan_capacities_land_in_classes`).
Leaves are unchanged. `Plain` keeps its layout exactly: `internal_size(cap,
false)` adds nothing, and every count update sits under `if C::COUNTED`, a
constant that is compiled out.

**Count maintenance (I9).** The edge primitives (`move_edges`,
`insert_internal_fit`, `remove_internal_kv_right_edge`) carry the counts
with the edges. Two helpers do the rest:
- `add_path(n, ±)` walks the parent links from `n` to the root and adjusts
  each ancestor edge by one.
- `fix_count(child, h)` sets a child's count from its exact
  `subtree_len`.

Per path:
- **Insert** (plain, vacant, reserved, guard; so also `try_extend`,
  `try_from_iter_in` and the entry API). A fit at a leaf does `add_path`.
  After a split, `fix_count` sets the two halves (left and new right). A
  new root sets both of its edges.
- **Remove** (remove, pop, retain, `drain_range`, `drain_range_by_index`,
  and the guard's remove/pop). `add_path(leaf, -)` runs on the physical
  leaf before `fix_underflow`.
  - Merge: `count[left] = cl + 1 + cr`.
  - Rotation: moves 1 + the moved edge's count between the two sibling
    counts.
  - Root collapse: no change needed.
- **`try_replace_key`** (R-1). The soft removal does `add_path(leaf, -)`
  when it reads the pair out, so the tree is count-exact while it is soft
  removed. Every path after that is an ordinary count-exact operation: the
  reserved or vacant insert, the collision overwrite (no count change), and
  the deferred `fix_underflow` repair. The undo path, which gap routing also
  uses, puts the pair back into the same leaf and does `add_path(leaf, +)`.
  The predecessor returns to the same leaf it left.
- **`try_clone`** copies each edge's count.
- **`into_iter` teardown** frees the tree and never reads counts.

**Queries** (`counted.rs`).
- `rank` and the `<=` variant: one descent that sums the counts left of the
  path. `count_range = upper - lower` (saturating), so `lo > hi` gives 0
  and every bound kind is handled.
- `index_of` is `rank` plus a check of the element at that index.
- `nth` / `nth_mut`: a descent by counts (`kv_at`).
- `range_by_index` / `drain_range_by_index`: the index bounds are clamped to
  `[0, len]` and reversed bounds give empty. `edge_at` finds the two leaf
  edges, which gives an exact length. `drain_range_by_index` reuses
  `DrainRange` (tracked removals, never allocates).

The set has `rank`, `index_of`, `nth`, `range_by_index`, `count_range` and
`drain_range_by_index`. It has no `nth_mut`: set elements are immutable.

**Tests.**
- `check()` verifies I9 at every edge of every tree it is given.
- `fingerprint` includes the counts, so a refusal that leaves the tree
  "unchanged" must also leave the counts unchanged.
- The `Stats` checker compares `nth`, `rank`, `index_of`, `count_range` and
  `range_by_index` against the model. It is a no-op for `Plain`.
- Model proptests `model_counted_{big_keys,small_keys,dense_collisions}`
  check I9 and the order statistics after every op. They add the
  `DrainIdx` and `NthMut` ops.
- Counted rekey proptests `rekey_fault_injection_counted` and
  `rekey_far_fault_injection_counted`.
- Deterministic and Miri-sized tests:
  - `miri_counted_queries`: every bound kind pair, clamped and reversed
    index ranges, and sets.
  - `miri_counted_bulk_paths_keep_counts`: `try_from_iter_in`,
    `try_extend`, `try_clone`, `ReservedInsert`, entry, pop, retain
    (including a panicking predicate), `drain_range`, `into_iter`
    teardown, and a panicking `Drop` inside `drain_range_by_index`.
  - `miri_fault_insert_every_allocation_counted`.
  - `miri_counted_rekey_every_budget`: same key and gap, neighbour,
    collision, and far.
  - `miri_counted_try_replace_key_panics`.
  - `miri_counted_panic_in_ord_leaves_tree_unchanged`.
- Mutation check: disabling the removal decrement, or the soft-removal
  undo increment, makes the I9 checks fail.
- Review mutation sweep (22 mutants): rotate counts both ways, split
  `fix_count` (left child, new edge, root), merge `+ 1`, counts moved with
  edges, predecessor-swap `add_path`, soft-removal decrement and undo,
  clone, `rank` and `edge_at` off-by-ones are all caught. An off-by-one in
  the index-range clamp (`Excluded` start) survived until
  `range_by_index_alternating_ends` checked it against an independent
  clamp. The lying-comparator and edge-case `try_replace_key` tests, ZST
  and over-aligned trees now also run on `Counted`.

**Bench gate prep (B-6).** Counted must stay within 1.08× Plain on the
insert, remove and re-score benches. It will be measured in B-6 against
`BTreeMap<_, _, _, Plain>` on the same keys. The expected cost is one
`add_path` walk per insert or remove (O(height) writes), and fewer edges
per internal node. Next to the 1.08× result, B-6 reports the tree height
and node count (leaves, internal nodes) of a ZKey `Counted` tree and its
`Plain` twin at 1k, 100k and 1M members, so a gate miss can be traced to
a taller tree or to the count walk.

**Deferred.**
- To B-5: a bulk `drain_range_by_index` (split at both indices,
  O(log n + k)). It goes together with R-2's bulk `drain_range`.
- `rank` scans the counts left of the path linearly (O(fan-out) per level,
  as §6.7 plans). Prefix sums per node were not added, because they would
  make every update O(fan-out).

### 13.5 B-5 implementation notes (2026-12-30)

**Tiers (§4.3).**
- `Plan::TIERS` computes the root-leaf capacities at compile time. It
  starts from `maxcap(class(leaf_size(1)))` and each step doubles into the
  next class, until it reaches `L_CAP`. ZSTs have the single capacity
  `L_CAP`.
- `small_leaf_tiers_land_in_classes` asserts every row of the §4.5 tables
  (24 B and 16 B `KBytes`). It also checks that each tier fills its class:
  one more slot would not fit.
- `small_tree_footprints` pins the stated consequences: a 1-member zset
  uses 48 B, a 3-member zset 160 B, and a 1-entry PEL 80 B of `SpanHeap`
  `in_use`.

**Growth.**
- A `Reserve` can hold one root-leaf block of a given tier.
- `reserve_for` asks for:
  - tier 0 for an empty tree;
  - the next tier for a full small root;
  - otherwise the split chain, as before.
- `insert_reserved` grows the root before inserting (allocate, copy, free).
  A refused allocation leaves the tree unchanged and hands the pair back.
- `try_reserve_insert` reserves only the next tier for a small root (or
  tier 0 for an empty tree). Removals inside the guard never shrink, so
  the reservation stays sufficient. If those removals empty the tree, the
  reserved block becomes the new root.
- `try_replace_key` never grows: on a single leaf, the soft removal has
  already freed a slot.

**Shrink (Determ Q13).** `maybe_shrink` runs only once no position into
the tree is held:
- at the end of `remove` / `remove_entry` / `take` / `pop_*`;
- at the end of `OccupiedEntry::remove`;
- after `retain` (including when its predicate panics), through a drop
  guard;
- at the end of a `DrainRange`;
- after `try_replace_key` has dropped its soft-removal guard.

`ReservedInsert`'s removals use non-shrinking internal variants; dropping
the guard (also after its `insert`) runs the shrink. The leaf moves down
when `len < cap / 4`, straight to the smallest tier with room for
`2 · len` (`Plan::shrink_tier`; B-5 review D-5).
If the allocation is refused, the leaf is kept and the removal still
succeeds. `heap_bytes` stays exact because it reads each root's recorded
capacity (`small_tree_churn_accounting` checks it after every operation
of 1-, 3- and 10-member churn, and that `in_use` returns to 0).

**Append split (§6.2).** At the first split of an insertion,
`insert_reserved` checks whether the insertion is at the end of a leaf on
the right spine. If so, every split on that chain keeps `cap - 1` on the
left; the old last element goes up as the median, and the new node starts
with only the new element. The checker now allows right-spine nodes down
to `len >= 1` (I6). Removal already handled any `len < MIN`.
`ascending_fill_is_dense` measures at least 95% fill for ascending
inserts, Counted ascending inserts and sorted `try_from_iter_in`. No
prepend mirror: the design has none, and Determ's monotonic workloads
(stream ids, deadlines) are ascending.

**`try_from_iter_in` fast path (§6.3).** The method keeps the last leaf
while it is known. A key greater than the current maximum (one `Ord` call)
is inserted directly at the end of that leaf, which takes the append-split
path. An appended element never becomes a median, so the leaf returned is
the new last leaf. Anything else falls back to `replace_entry`, so the
last pair still wins. Sorted input costs `n - 1` `Ord` calls in total.

**Bulk drain (R-2 of B-3 and of B-4; `bulk.rs`).** `DrainRange` keeps the
range's `back` edge until its first `next`. Its drop works in two steps:
1. Drop every remaining element in place, in order. A guard finishes the
   job if an element `Drop` panics; a second panic aborts, as in `std`.
2. Cut the dead slots out of the tree with `remove_dead_range`:
   - Free every subtree strictly between the two boundary paths.
   - Truncate the lower-path nodes on the right and the upper-path nodes on
     the left.
   - Join the two sides at the lowest common ancestor. If both sides keep
     elements, the largest kept element of the lower side becomes the
     separator, and its empty path is freed. If one side is empty, its
     path is freed.
   - Recompute the boundary-path counts bottom-up (Counted).
   - Repair I6 top-down: take the highest underfull node on either
     boundary path, merge it with a sibling if they fit, otherwise split
     their elements evenly with a multi-element shift. After a merge,
     continue to the parent. Collapse an empty root.

Top-down order guarantees that the node being fixed has a parent with a
separator. A shift keeps both nodes at or above `MIN`, because a failed
merge means they hold at least `cap` elements together.

Cost: O(k) drops plus O(height² + height · cap) structural work. Nothing
is allocated. `count()` returns the length and lets the drop do the bulk
removal. For Counted, `drain_range` computes the length from two edge
ranks (O(log n)). The back edge is found by `edge_at` after a partial
consumption, or by a walk on Plain trees. The single-element `next` path
is unchanged (tracked removal).

**Tests.**
- Model proptests now include an ascending-insert variant (right-spine
  relaxation under removals, drains and re-keys) and Counted runs. The
  existing ones cross tier boundaries.
- `miri_tier_growth_is_transactional`: every tier boundary, including a
  refused growth and growth through a guard.
- `miri_tier_shrink_best_effort`: a refused shrink, no shrink inside a
  guard, then a shrink of one tier.
- `miri_bulk_drain_shapes{,_counted}`: every index pair on a stride, fully
  dropped or after taking one element, with drop-tracked keys and values.
- `miri_bulk_drain_drop_panic`.
- `miri_from_iter_append_fast_path`.
- Mutation checks on `bulk.rs`.

**Deferred.**
- Search tuning by benchmark (linear search for small `Copy` keys) goes to
  B-6, with the benches.
- A bulk path for `retain` is not planned.
- Prepend-aware split: not in the design.

### 13.6 B-5 review (2026-12-30)

Own adversarial pass plus Determ's findings (D-1..D-7).
- The bulk cut, the repair, the cached last leaf of `try_from_iter_in`, the
  growth relocation and the shrink were traced; no unsoundness found. Only
  a split frees the right-spine status of a node, and a split needs a full
  node, so the right-spine relaxation of I6 never leaves an underfull node
  off the spine.
- D-4: the append fast path compares with `Ord::cmp` (was `PartialOrd`).
- D-5: the shrink goes straight to `Plan::shrink_tier` (smallest tier with
  room for `2 · len`) and also runs when a `ReservedInsert` guard drops.
  Not added after `try_replace_key`'s early returns: both happen only on
  trees of height >= 1, where the shrink does nothing.
- D-6: a `DrainRange` that removed nothing does not try to shrink.
- D-7: the `drain_range` doc states the Plain O(k) locating cost.
- `set::DrainRange::count` forwards to the map's bulk `count`.
- Tests (`b5r` in the name): random-shape bulk drains with exact byte
  accounting (a byte counter in the test allocator), small-tree churn
  through every operation with exact bytes, the shrink hysteresis for many
  layouts, the drop-panic matrix (key or value bomb, take 0/1, tier root,
  middle, tail; Plain and Counted), tier faults for both counting modes
  (insert, `VacantEntry`, `or_insert_with`, `try_reserve_insert`, re-key on a
  full tier root, `try_from_iter_in` at every budget), removals next to every
  right-spine node right after a multi-level append split.
### 13.7 B-6 benchmarks and tuning (2026-12-31)

**Harness.** `crates/forge-bench`: the criterion target `benches/btree.rs`
(CodSpeed runs 1k and 100k; 1M only natively) and the report example
`examples/btree_report.rs`, which prints the tables below
(`cargo run -p forge-bench --example btree_report --release`; `quick`,
`sizes=..`, `keys=u64|zkey`, `only=timing` and `tiers` narrow it). Each
cell is the minimum over repetitions and over four passes that interleave
the five implementations, so machine drift hits every column alike. Keys
are `2i` in a fixed pseudo-random or ascending order; misses probe `2i+1`;
`range 100` takes 100 elements from 1000 random starts. Memory is the bytes
requested from the allocator (std through a counting global allocator).
Machine: Windows 11, x86-64, one thread. Repeated runs move single cells
by up to about ±10% (allocator placement on `Global` in particular); the
tables are one complete run, unedited.

**Tuning.** B-5 searched every node with a branchy binary search. The first
runs put get at 1.4-1.9x std for 32 B keys. Four changes:
- `search_node`: a linear scan when `len <= 16` (`LINEAR_SEARCH_MAX`),
  else `slice::binary_search_by`. The scan mispredicts once per node,
  where the binary search over 32 B keys mispredicted at every step.
- Descent reads the child edge (and `add_path` the count slot) at an
  offset computed from the compile-time `I_CAP`, not from the header's
  `cap`.
- `insert` into a leaf with room writes the slot directly, without the
  reservation step.
- `try_replace_key` checks the position `new_cmp` found against its two
  neighbours (at most two `Ord` calls) instead of a second descent; a
  disagreement still falls back to the full search.

**Regression check against the pre-comparator commit.** The comparator
refactor (`search_by`) landed in 6bc79fe, so cf34db8 is the commit before
it. The same example was built at cf34db8, at 53bde43 (B-5) and at B-6,
and the three runs were interleaved. ns/op, `Global`, min of two runs:

| keys | n | insert cf34db8 / B-5 / B-6 | get hit cf34db8 / B-5 / B-6 | get miss cf34db8 / B-5 / B-6 |
|---|---|---|---|---|
| u64 | 1k | 76.8 / 82.0 / 59.5 | 50.2 / 50.9 / 22.2 | 56.5 / 56.6 / 22.1 |
| u64 | 100k | 142.1 / 150.8 / 107.2 | 110.8 / 112.1 / 68.9 | 116.1 / 117.9 / 67.6 |
| ZKey | 1k | 84.9 / 87.8 / 66.0 | 57.5 / 55.9 / 35.9 | 67.8 / 68.0 / 42.3 |
| ZKey | 100k | 193.4 / 191.8 / 139.7 | 166.1 / 166.4 / 94.5 | 185.1 / 180.2 / 100.1 |

The refactor did not slow get. Insert at B-5 is -1% to +7% against
cf34db8; that includes B-5's tier and append checks, not only the
comparator.

**ns/op, `u64 -> u64`.** Ratios: Plain/`Global` over std; Counted over
Plain.

| n | workload | std | Plain/Global | Counted/Global | Plain/SpanHeap | Counted/SpanHeap | Plain÷std | Counted÷Plain (Global) | Counted÷Plain (SpanHeap) |
|---|---|---|---|---|---|---|---|---|---|
| 1k | insert random | 47.5 | 55.9 | 58.1 | 52.3 | 54.2 | **1.18** | 1.04 | 1.04 |
| 1k | insert ascending | 34.8 | 25.2 | 25.0 | 23.4 | 25.7 | 0.72 | 0.99 | 1.10 |
| 1k | get hit | 22.6 | 17.5 | 14.1 | 17.2 | 14.8 | 0.77 | 0.81 | 0.86 |
| 1k | get miss | 27.6 | 17.9 | 15.0 | 17.9 | 15.8 | 0.65 | 0.84 | 0.88 |
| 1k | remove random | 61.5 | 57.9 | 62.1 | 57.6 | 58.5 | 0.94 | 1.07 | 1.02 |
| 1k | iter (per elem) | 1.4 | 1.3 | 1.4 | 1.5 | 1.3 | 0.93 | 1.08 | 0.87 |
| 1k | range 100 | 155.2 | 146.8 | 156.9 | 156.5 | 176.3 | 0.95 | 1.07 | 1.13 |
| 1k | pop_first | 29.5 | 28.5 | 33.0 | 27.5 | 29.5 | 0.97 | 1.16 | 1.07 |
| 100k | insert random | 117.1 | 115.1 | 113.0 | 107.1 | 109.2 | 0.98 | 0.98 | 1.02 |
| 100k | insert ascending | 78.5 | 44.2 | 47.7 | 38.9 | 41.6 | 0.56 | 1.08 | 1.07 |
| 100k | get hit | 87.6 | 80.6 | 73.9 | 78.1 | 70.8 | 0.92 | 0.92 | 0.91 |
| 100k | get miss | 93.1 | 82.2 | 75.5 | 76.4 | 82.0 | 0.88 | 0.92 | 1.07 |
| 100k | remove random | 132.5 | 107.3 | 111.1 | 107.2 | 106.5 | 0.81 | 1.04 | 0.99 |
| 100k | iter (per elem) | 2.7 | 1.9 | 2.0 | 1.9 | 1.9 | 0.68 | 1.06 | 0.98 |
| 100k | range 100 | 379.4 | 216.2 | 278.0 | 229.0 | 251.1 | 0.57 | 1.29 | 1.10 |
| 100k | pop_first | 36.6 | 38.7 | 45.9 | 34.9 | 39.1 | 1.06 | 1.18 | 1.12 |
| 1M | insert random | 283.4 | 304.0 | 312.2 | 265.7 | 267.5 | 1.07 | 1.03 | 1.01 |
| 1M | insert ascending | 91.9 | 60.5 | 61.6 | 56.4 | 57.6 | 0.66 | 1.02 | 1.02 |
| 1M | get hit | 287.3 | 253.0 | 291.2 | 258.8 | 274.2 | 0.88 | 1.15 | 1.06 |
| 1M | get miss | 347.3 | 237.0 | 294.5 | 259.1 | 259.9 | 0.68 | 1.24 | 1.00 |
| 1M | remove random | 401.4 | 319.5 | 340.0 | 280.4 | 300.5 | 0.80 | 1.06 | 1.07 |
| 1M | iter (per elem) | 20.3 | 10.3 | 9.6 | 9.5 | 8.7 | 0.51 | 0.93 | 0.92 |
| 1M | range 100 | 2013.6 | 1061.5 | 1119.3 | 924.0 | 964.7 | 0.53 | 1.05 | 1.04 |
| 1M | pop_first | 60.4 | 51.5 | 58.4 | 50.4 | 52.8 | 0.85 | 1.13 | 1.05 |

**ns/op, ZKey (`[u64; 4]`, 32 B) `-> u64`.**

| n | workload | std | Plain/Global | Counted/Global | Plain/SpanHeap | Counted/SpanHeap | Plain÷std | Counted÷Plain (Global) | Counted÷Plain (SpanHeap) |
|---|---|---|---|---|---|---|---|---|---|
| 1k | insert random | 71.6 | 65.4 | 70.2 | 63.5 | 66.7 | 0.91 | 1.07 | 1.05 |
| 1k | insert ascending | 40.8 | 36.3 | 37.3 | 44.3 | 35.2 | 0.89 | 1.03 | 0.79 |
| 1k | get hit | 24.0 | 27.1 | 25.6 | 25.1 | 28.8 | 1.13 | 0.94 | 1.15 |
| 1k | get miss | 35.5 | 36.9 | 36.9 | 33.9 | 35.5 | 1.04 | 1.00 | 1.05 |
| 1k | remove random | 69.1 | 64.4 | 65.9 | 66.0 | 64.6 | 0.93 | 1.02 | 0.98 |
| 1k | iter (per elem) | 1.9 | 1.3 | 1.5 | 1.6 | 1.5 | 0.68 | 1.15 | 0.94 |
| 1k | range 100 | 158.9 | 163.1 | 161.9 | 170.3 | 167.8 | 1.03 | 0.99 | 0.99 |
| 1k | pop_first | 41.2 | 36.8 | 38.8 | 39.4 | 41.0 | 0.89 | 1.05 | 1.04 |
| 100k | insert random | 183.8 | 171.7 | 186.0 | 146.0 | 158.5 | 0.93 | 1.08 | 1.09 |
| 100k | insert ascending | 101.2 | 74.0 | 77.9 | 64.9 | 64.5 | 0.73 | 1.05 | 0.99 |
| 100k | get hit | 115.4 | 121.2 | 120.6 | 110.8 | 105.8 | 1.05 | 0.99 | 0.95 |
| 100k | get miss | 118.8 | 145.4 | 126.8 | 108.3 | 123.5 | **1.22** | 0.87 | 1.14 |
| 100k | remove random | 184.3 | 165.8 | 182.1 | 147.7 | 171.6 | 0.90 | **1.10** | **1.16** |
| 100k | iter (per elem) | 4.1 | 5.8 | 3.8 | 4.9 | 5.0 | 1.41 | 0.66 | 1.02 |
| 100k | range 100 | 445.2 | 396.0 | 445.8 | 402.7 | 415.1 | 0.89 | 1.13 | 1.03 |
| 100k | pop_first | 70.7 | 61.4 | 73.3 | 58.6 | 71.7 | 0.87 | 1.19 | 1.22 |
| 1M | insert random | 457.3 | 517.2 | 518.4 | 420.5 | 442.3 | 1.13 | 1.00 | 1.05 |
| 1M | insert ascending | 125.6 | 94.0 | 86.5 | 77.4 | 81.3 | 0.75 | 0.92 | 1.05 |
| 1M | get hit | 412.7 | 484.7 | 453.2 | 441.2 | 468.8 | **1.17** | 0.94 | 1.06 |
| 1M | get miss | 452.9 | 516.4 | 474.5 | 453.3 | 470.6 | 1.14 | 0.92 | 1.04 |
| 1M | remove random | 568.8 | 599.5 | 617.1 | 544.5 | 546.8 | 1.05 | 1.03 | 1.00 |
| 1M | iter (per elem) | 22.3 | 31.0 | 30.0 | 23.9 | 24.8 | 1.39 | 0.97 | 1.04 |
| 1M | range 100 | 2791.4 | 2564.5 | 2389.2 | 2574.7 | 2302.8 | 0.92 | 0.93 | 0.89 |
| 1M | pop_first | 93.4 | 87.7 | 94.7 | 79.5 | 85.4 | 0.94 | 1.08 | 1.07 |

**Gates (§12), this run.**
- Plain/`Global` ≤ 1.15x std on get/insert/remove: 27 of 30 cells pass
  (insert random/ascending, get hit/miss, remove; two key types; three
  sizes). Misses (bold): u64 1k random insert 1.18 (1.12-1.18 across runs
  since the insert fast path; 1.04-1.10 on `SpanHeap`), ZKey 100k get miss
  1.22 and ZKey 1M get hit 1.17. The ZKey 100k get cells moved between
  0.92 and 1.26 across runs; in this run the same cells on `SpanHeap` are
  0.91-1.07. **Not met as stated.**
- Counted ≤ 1.08x Plain on insert/remove/re-score: 32 of 36 insert/remove
  cells pass (both allocators). Misses: ZKey 100k remove (1.10 `Global`,
  1.16 `SpanHeap`), ZKey 100k random insert on `SpanHeap` (1.09), u64 1k
  ascending insert on `SpanHeap` (1.10). ZKey 100k remove on `Global` read
  1.04, 1.39 and 0.98 in earlier runs: that cell is mostly noise, but not
  provably under 1.08. Re-score: 1.02 (pass). **Not met as stated.**
- Memory: met (table below).
- Not gated: iteration (`values()`) over 32 B-key trees is 1.4x std at
  100k and 1M on `Global` (1.0-1.2x on `SpanHeap`); not investigated.
  Ranges and `pop_first` are mostly at or below std.

**Tree shape, ZKey (random inserts).** Height counts internal levels (a
lookup visits `height + 1` nodes).

| n | Plain height | Plain leaves + internals | Counted height | Counted leaves + internals |
|---|---|---|---|---|
| 1k | 2 | 90 + 10 | 3 | 90 + 15 |
| 100k | 4 | 8890 + 1101 | 5 | 8890 + 1309 |
| 1M | 6 | 88694 + 10716 | 6 | 88694 + 12984 |

Counted internal nodes give room to the count array and hold fewer
edges, so the tree is one level taller at 1k and 100k; at 1M both are 6.

**Memory per element.**

| tree | n | order | std | Plain/Global | Counted/Global | Plain/SpanHeap | Plain÷std |
|---|---|---|---|---|---|---|---|
| u64 -> u64 | 1k | random | 27.19 | 24.06 | 24.60 | 24.06 | 0.88 |
| u64 -> u64 | 1k | ascending | 34.39 | 18.43 | 18.97 | 18.43 | 0.54 |
| u64 -> u64 | 100k | random | 26.98 | 24.45 | 25.14 | 24.48 | 0.91 |
| u64 -> u64 | 100k | ascending | 34.28 | 17.38 | 17.70 | 17.40 | 0.51 |
| u64 -> u64 | 1M | random | 27.12 | 24.51 | 25.06 | 24.53 | 0.90 |
| u64 -> u64 | 1M | ascending | 34.28 | 17.37 | 17.70 | 17.39 | 0.51 |
| ZKey set (Counted) | 1k | random | 50.85 | - | 49.78 | - | 0.98 |
| ZKey set (Counted) | 1k | ascending | 63.76 | - | 37.33 | - | 0.59 |
| ZKey set (Counted) | 100k | random | 50.73 | - | 50.57 | - | 1.00 |
| ZKey set (Counted) | 100k | ascending | 63.62 | - | 36.87 | - | 0.58 |
| ZKey set (Counted) | 1M | random | 50.64 | - | 50.54 | - | 1.00 |
| ZKey set (Counted) | 1M | ascending | 63.62 | - | 36.86 | - | 0.58 |

Random ≤ std everywhere (ZKey Counted is level with std); ascending
0.51-0.59x, under the 0.65x gate.

**Small-tree churn on `SpanHeap`** (ZKey set, Plain). 1M operations,
each removing one member and inserting another:

| members | ns/op | `in_use` held | `in_use` after drop |
|---|---|---|---|
| 1 | 29.4 | 48 B | 0 |
| 3 | 19.2 | 160 B | 0 |
| 10 | 27.3 | 512 B | 0 |

Build an n-member set and drop it, 1M times (§12's churn, against std):

| members | std (System) ns | forge Plain/SpanHeap ns | forge÷std | `in_use` after |
|---|---|---|---|---|
| 1 | 67.2 | 51.2 | 0.76 | 0 |
| 3 | 100.6 | 155.9 | 1.55 | 0 |
| 10 | 206.9 | 385.9 | 1.86 | 0 |

Build-from-empty pays one relocation per tier crossed (3 members: two;
10 members: three); std allocates one 11-slot leaf once. That is the
price of the 48 / 160 / 512 B footprints (std: about 360 B for any of
these). Steady-state churn on a live small set relocates nothing.

**ZINCRBY re-score** (1k-member ZKey tree, `Global`, 1M re-scores by a
random delta):

| method | Plain ns/op | Counted ns/op | Counted÷Plain | allocations/op (Counted) |
|---|---|---|---|---|
| `try_replace_key` | 204.8 | 209.3 | 1.02 | 0.0121 |
| remove + insert | 160.7 | 164.5 | 1.02 | 0.0234 |

`try_replace_key` allocates half as often and cannot fail halfway, but is
about 25% slower: the soft removal, the reservation check and the
repair on drop cost more than a plain remove and insert. Further work
would merge those steps; not done here.

**1024 B target (Determ Q4), ZKey.** `TARGET` = 1024 in a scratch build,
run back to back with a 512 build (`keys=zkey sizes=100000,1000000`);
values for 512 in parentheses:
- Shape at 1M (both counting modes): height 4 (6), 44697 leaves (88694).
- Memory, Counted/`Global`: random 48.3 B/element, 0.95x std (50.5,
  1.00x); ascending 34.2 (36.9).
- Time, Plain/`Global` over std at 1M: range 0.56 (0.82), iter 0.75
  (1.23), get hit 1.07 (1.05), insert random 1.10 (1.06). At 100k: get
  hit 1.31 (1.12), insert random 1.20 (1.07). A 1024 B ZKey leaf holds
  more than `LINEAR_SEARCH_MAX` keys, so leaves take the binary path,
  which is the likely cause.
- A 10-member set holds 640 B (512 B); re-score allocations fall to
  0.0027/op (0.0121).

Decision: keep 512 as the one constant. 1024 helps scans and memory on
large sorted sets and is neutral to worse for point lookups under 1M. A
per-tree knob would let Determ pick it for large zsets; that is an API
addition for a later release.

**R-1 (last small tier just below `L_CAP`).** Measured with
`btree_report tiers` (bytes held and build time per n on `SpanHeap`):
- `(u64, u64) -> [u64; 4]`, tiers ..., 9, 10. For n = 5..9 the tree holds
  448 B, against 512 B without the 9 tier (+14%). Growing 9 -> 10 costs
  about 35 ns once (build to 10: 323 ns, to 9: 268 ns; a plain insert
  adds about 20 ns).
- `[u64; 3] -> ()`, tiers ..., 18, 20. For n = 9..18 the tree holds 448 B
  against 512 B (+14%). The 18 -> 20 step costs about 30 ns once.
Decision: keep the tiers. They save 64 B for every tree in the band for
its whole life; dropping them would save one relocation per growth. Shrink
hysteresis (`len < cap / 4`) already keeps churn at the boundary from
relocating. No code change, so the §4.5 table and the B-5 hysteresis
tests are unchanged.

**R-2 (skip shrink while panicking).** `forge-containers` has no `std`
feature (it is `no_std` + `alloc`), so `std::thread::panicking()` is not
available. Documented in the module docs instead: a drop-path shrink may
run during unwinding; it is one allocation attempt, never panics, and a
refusal is ignored.

**Miri** (each alone, `timeout 120`, wall time including the build):
`miri_try_replace_key_panics_drop_each_pair_once` 16 s,
`miri_counted_try_replace_key_panics` 25 s,
`miri_counted_try_replace_key_lying_comparator_shapes` 45 s,
`miri_tier_growth_is_transactional` 7 s, `miri_counted_queries` 27 s,
`miri_try_replace_key_edge_cases` 10 s (Tree Borrows: 15 s),
`miri_counted_try_replace_key_edge_cases` 26 s.
`miri_try_replace_key_next_to_the_hole` exceeded 120 s at its B-5 Miri
size; the B-6 review shrank it (10 keys, every other start, `±1`/`±9`,
both orders; the native run also checks that configuration's coverage)
to about 40 s (times from here on are test time, without the build).
The B-6 review also added
`miri_[counted_]fixed_offsets_match_runtime_layout` (34 / 36 s),
`miri_[counted_]try_replace_key_lying_comparator_research_panics`
(21 / 33 s), `miri_insert_into_leaf_with_room_never_allocates` (13 s) and
`miri_search_node_in_bounds_for_any_comparator` (2 s).

**Deferred.**
- Fuzz target (milestone row): not in this round.
- Per-tree `TARGET` (1024 for large zsets).
- A cheaper `try_replace_key` (see above).
- Closing the u64 1k random insert gap on `Global` (1.18x; `SpanHeap`
  1.04-1.10x).


## 14. Bulk reservation (B-7)

**Problem.** A multi-member ZADD / ZINCRBY stages its members, then
applies them. Today member k can hit `AllocError` after members
`0..k-1` were applied. Determ needs a reserve step that can fail, then a
commit that cannot.

### 14.1 API

```rust
impl<K, V, A: Allocator, C: Counting> BTreeMap<K, V, A, C> {
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AllocError>;
    pub fn release_reserve(&mut self);
}
// BTreeSet: the same two methods.
```

- **Guarantee.** After `try_reserve(n)` returns `Ok`, the next `n`
  insertion calls cannot fail for lack of memory. Insertion calls are:
  `insert` (map and set), `VacantEntry::insert` and the `Entry::or_*`
  family, `BTreeSet::replace`, `try_replace_key` / `BTreeSet::try_replace`,
  each item of `try_extend`, and `ReservedInsert::insert` (a guard's
  insertion takes nodes like any other; B-7 review R-1: uncounted, a
  guard insertion after `try_reserve(1)` left the next `insert` short).
  This covers small root-leaf tier growth, leaf and internal splits and
  height growth, on Plain and Counted trees. Removals and lookups may be
  interleaved freely (14.4); they never consume the guarantee. `clear` is
  the exception: it frees the spares and ends the reservation. Leaking a
  `ReservedInsert` with `mem::forget` leaks the spares it took, and the
  guarantee with them.
- **Ensure-at-least, idempotent.** `try_reserve(n)` means "make sure the
  spares cover `n` further insertions from the tree as it is now". It
  computes the requirement `R(len, n)` per node kind (14.3) and allocates
  only the shortfall against the spares already held. Calling it twice in
  a row allocates nothing the second time; `try_reserve(a)` then
  `try_reserve(b)` covers `max(a, b)`. It never frees spares (like
  `Vec::reserve`, it never shrinks). `try_reserve(0)` does nothing.
- **Err is transactional.** On `Err` the blocks this call allocated are
  freed and the spares are exactly as before the call, still counted by
  `node_usage` / `heap_bytes`. Earlier guarantees still hold. Determ's
  error path calls `release_reserve` to return everything.
- **Not consumed:** an insert of a key already present (a value replace)
  and a `try_replace_key` whose new position has room allocate nothing
  and take no spare. The guarantee counts calls, so such calls still count
  toward `n`; the spares they did not use stay for later.
- **Unwinding calls count.** A covered call that panics (in `Ord`, a value
  closure, `V::default`, `new_cmp`, the re-key closure `f`, or a key or
  value `Drop`) counts as one of the `n`. The bound holds under that
  definition: such a call inserts at most one element (14.3 counts
  insertions, `m <= n`), and no node is lost on the way out. Every window
  in which user code runs while a call holds nodes taken from the spares
  returns them through `recycle_reserve` (to the pool while armed):
  `or_insert_with` / `or_insert_with_key` / `or_default` (the `Recycle`
  guard), `try_replace_key` (`SoftRemoval`'s drop, before it repairs the
  underflow) and `ReservedInsert` (its drop, also when its search, a
  removal's key `Drop` or the dropped key of a present-key insertion
  unwinds). `insert`, `VacantEntry::insert`, `BTreeSet::replace` and each
  `try_extend` item run user code only before taking spares (the search)
  or after the insertion (the old value's or unused key's `Drop`). Nodes
  that removals, drains and `retain` free go to the pool as they are
  unlinked, before any element `Drop` that can unwind (a bulk drain drops
  the elements in place and cuts the range out even while unwinding).
  The `reserve_panic_fuzz` search exercises each of these windows.
- **`release_reserve`** frees every spare and disarms recycling (14.4),
  then runs the best-effort root-leaf shrink that the reservation
  suppressed. `clear` and `Drop` (and `into_iter`) release the spares too.
- **Accounting.** `heap_bytes` includes the spares; `NodeUsage` gains
  `spare_leaves`, `spare_internals` and `spare_root_blocks`.
- **Guards and re-keys draw from the pool first.** `try_reserve_insert`,
  `try_replace_key` and every single insertion take the nodes they need
  from the spares and allocate only the rest. Unused nodes of a
  `ReservedInsert` guard, or of a re-key that changed its mind, go back to
  the spares (14.4). `try_reserve_insert` is not itself covered: it
  reserves the worst case for any key (1 leaf + `height + 1` internal
  nodes), which can exceed the spares.
- **Cost of the call:** O(height) arithmetic plus one allocation per
  missing spare. No tree walk.

### 14.2 The pool

Held in the tree, typed by node kind:

- **Leaves:** full-capacity (`L_CAP`) leaf blocks, a linked chain
  through the unused block's first word (as `Reserve`).
- **Internal nodes:** `I_CAP` blocks, the same way.
- **Root tier blocks:** at most one block per small tier (`TIERS` below
  `L_CAP`), in a fixed array indexed by tier, plus a bit mask of the tiers
  the reservation asked for.

For each kind the tree also keeps a **target**: the pool size right
after the last `try_reserve` (leaves, internal nodes, the tier mask;
a later `try_reserve` only raises it).

The chains, counts, targets and tier slots live in one small block
(`Pool`, about 220 B on 64-bit) from the tree's own allocator, allocated
by the first `try_reserve` that needs a spare and freed by
`release_reserve` / `clear` / `Drop`. The map itself gains one word
(`Option<NonNull<Pool>>`): 4 words with a ZST allocator, up from 3. The
pool is **armed** exactly while that block exists. The block is counted
by `heap_bytes` (not by the `NodeUsage` node counts).

Taking from the pool:
- A split takes a spare leaf / internal node before allocating.
- A small root leaf that is full grows into the **smallest spare tier
  block above its capacity**; failing that, a spare full leaf (the root
  becomes `L_CAP`, a valid tier); failing both, it allocates the next
  tier as before. An empty tree's first root takes the smallest spare
  tier block, else a spare leaf, else allocates tier 0. Skipping tiers is
  allowed: I7 only needs the root capacity to be a tier.
- Shrink never takes spares, and does not run at all while the pool is
  armed: the reservation expects growth.

When the root leaves the small state (it reaches `L_CAP` or the tree
gains height), tier spares left over are of no further use unless the
tree empties again; they stay in their slots, are counted, and are freed
by `release_reserve`, `clear` or `Drop`. (They are at most one block per
tier, a few hundred bytes.) They are not converted: a tier block cannot
serve as a leaf or internal node, and converting would mean freeing and
allocating, which a reservation must not do.

Tier slots are a memory optimisation, not a correctness need: a spare
full leaf can always stand in for a root block, and the bound keeps one
for that (the `+1`, 14.3). Without tier spares a 3-member zset reserving
2 more would grow straight into a full leaf (496 B for ZKey) instead of
the next tier.

### 14.3 The bound

Notation: level `j` (0 = leaves); `cap_j`, `min_j` are `L_CAP`, `L_MIN`
for `j = 0` and `I_CAP`, `I_MIN` above. `F_j` is the number of nodes on
level `j`, `E_j` the number of elements in them. Define `F_-1 = len + 1`
(the gaps between leaf elements). Then `E_j = F_{j-1} - F_j` at every
level (a node with `e` elements has `e + 1` children; the leaf level
holds `len` minus the `F_0 - 1` internal elements).

**Fill invariant.** By I6 (relaxed for the right spine, §13.5) every node
holds at least `min_j` elements except the one right-spine node of each
level, which holds at least 1. During `try_replace_key` the
soft-removed leaf may be one short (14.5), so on the leaf level at most
the spine node and that leaf are below `min`, and together they are
short by at most `min_0`:

- leaves: `E_0 >= min_0 * (F_0 - 1)`
- internal: `E_j >= min_j * (F_j - 1) + 1` (if `F_j >= 1`)

With `E_j = F_{j-1} - F_j` these give upper bounds on the node count of
any valid tree with at most `L` elements:

- `Fmax_0 = floor((L + 1 + min_0) / (min_0 + 1))`
- `Fmax_j = floor((Fmax_{j-1} + min_j - 1) / (min_j + 1))` for `j >= 1`,
  stopping at the first level where this is 0 (no node can exist there,
  so the tree cannot grow that tall).

**Lemma (net growth per level).** Take any sequence of operations in
which at most `m` insertion calls happen, with any removals in between.
Let `G_j = F_j(end) - F_j(start)`. Then

1. `G_j <= m`: a node on level `j` is created only by a split of a level-`j`
   node, or as a new root; each insertion call splits at most one node per
   level and adds at most one root.
2. `G_j <= Fmax_j(L)` where `L` bounds `len` throughout (`G_j <= F_j(end)`).
3. `G_j <= floor((X_j + m + min_j - d_j) / (min_j + 1))`, with
   `X_j = E_j(start) - min_j * F_j(start)` (the excess over minimum fill
   at the start), `d_0 = 0` and `d_j = 1` above.

*Proof of 3.* Elements enter level `j` only as the element an insertion
places (leaves) or the median a split below pushes up: at most `m`
(each insertion's split chain passes a level once). Each split of a
level-`j` node (`S` of them) sends one element up. A merge on level `j`
frees one node and pulls at most one separator down into level `j`;
whole-subtree frees (bulk drain) and root collapses free nodes without
adding elements; rotations and multi-element shifts move elements
sideways with no net change per level; removals only take elements
out. The bulk-drain cut moves one element up: the largest kept element
of the lower side becomes the separator in the lowest common ancestor of
the two boundary paths. But the paths leave that ancestor through
different edges `e < f`, so its keys `e..f` lie in the range, at least
one of them, and the cut removes them there. The ancestor's level
changes by `1 - (f - e) <= 0` elements and the level the element left
only loses one, so the cut adds no element to any level. So with `fr`
nodes freed on level `j`:
`E_j(end) <= E_j(start) + m - S + fr` and `F_j(end) = F_j(start) + S - fr`,
i.e. `G_j = S - fr`. The fill invariant at the end,
`E_j(end) >= min_j * (F_j(end) - 1) + d_j`, gives
`E_j(start) + m - G_j >= min_j * (F_j(start) + G_j - 1) + d_j`,
which rearranges to 3. (`d_j` is the `+1` of the internal invariant,
absent on the leaf level because of the soft-removal slack.) ∎

The end state may be mid-operation (the node being requested is the
last one the insertion needs); the count is taken as if that insertion
had completed, which only adds the requested node.

`X_j` is not known without a walk, so it is bounded from `L` alone:
`F_j >= F_{j-1} / (cap_j + 1)` (no node holds more than `cap_j`), hence
`X_j = F_{j-1} - (min_j + 1) F_j <= F_{j-1} * (cap_j - min_j) / (cap_j + 1)
<= Fmax_{j-1} * (cap_j - min_j) / (cap_j + 1)`, with `Fmax_-1 = L + 1`.

**Requirement `R(len, n)`.** With `L = len + n` and `m = n`, per level

`b_j = min(n, Fmax_j, floor((Xmax_j + n + min_j - d_j) / (min_j + 1)))`

- spare leaves: `b_0`, plus 1 if the tree is empty, its root is a small
  tier, or the pool holds tier slots (see below);
- spare internal nodes: `sum_{j >= 1} b_j`;
- tier blocks: if the tree is empty or its root is a small leaf of
  capacity `c`: every tier `t < L_CAP`, `t > c`, whose predecessor tier
  (0 for the first) is below `len + n` (growth into `t` happens only when
  `len` reaches the tier below it).

Everything depends on `(len, n)` and the root state only, so
`try_reserve` is O(height).

**Why the pool never runs dry (with recycling).** While the pool is
armed, a node the tree frees (merge, root collapse, emptying, a bulk
drain, an unused guard node, the old block of a tier growth) goes back
to the pool if that kind is below its target (tier blocks: if the tier
is in the mask and its slot is empty); otherwise it is freed. Consider
a covered insertion that needs a node of some kind at time `t`, and the
last time `s <= t` at which the pool of that kind was at its target `T`
(at the latest, right after `try_reserve`). Between `s` and `t` no node
of that kind was freed to the allocator, so the pool lost exactly the
net growth of the tree in that kind: `T - pool(t) = G(s, t)`. By the
lemma applied from the state at `s` (at most `n` insertions, `len <= L`,
and the bounds above depend only on `L` and `n`), `G(s, t) <= b <= T`
including the node being requested. Hence `pool(t) >= 1`.

*Several reservations.* A guarantee made at time `r` with count `n`
uses the anchor `s = max(r, last time at target)`. If `s = r`, the pool
has not been at its target since `r`, so nothing was freed to the
allocator and `pool(t) >= pool(r) - G(r, t) >= b(len_r + n, n) - G(r, t)`.
Otherwise `pool(s) = T`, and `T >= b(len_r + n, n)` because a target only
grows and right after `r` the pool held at least that (a later
`try_reserve` only adds spares in between). The `b_j` are monotone in `L`
and `m`, so the remaining `<= n` insertions of an older guarantee are
covered whatever later calls did. Nodes a `ReservedInsert` guard holds
are in neither the pool nor the tree, but no covered insertion other
than the guard's own runs while it lives, and its drop returns them.

*The leaf `+1`.* Full-leaf blocks in the tree number `F_0 - [root is
small]`, so their growth from `s` to `t` is at most `G_0 + [root small
at s]`. A small root can exist in the window only if it exists at
reserve time (the tree is empty, or its root is small) or is made from a
tier spare: shrink is off while armed, and an empty armed tree's first
root comes from the pool (an empty tree has returned all its leaves, so
the leaf pool is at its target, at least 1). Otherwise no `+1` is
reserved: `try_reserve(1)` on a large tree holds 1 leaf and `height + 1`
internal nodes, exactly what one insertion can need.

A later `try_reserve` on the emptied tree can add tier spares inside the
window of an earlier guarantee made without the `+1`. A small root in
that window then comes after an emptying `e` inside it, so at any `t`
afterwards `len(t) <= n` and the full leaves number at most
`F_0(t) <= Fmax_0(n)`; with a small root at the anchor `s` the tree held
no full leaf there, so the loss is at most `Fmax_0(n)`. And `Fmax_0(n) <=
b_0(L, n)` for `L >= n + 1`: it is at most `n` and `Fmax_0(L)`, and the
fill term with `Xmax_0 >= 1` is at least `Fmax_0(n)`.

*Tier blocks.* The tier-`t` block is always either in its slot or the
current root (a growth returns the old block, an emptying returns the
root). A growth from a full root of capacity `c` happens with
`len = c < len0 + n`, so `next(c)` is in the mask (or is `L_CAP`, served
by a leaf, the `+1`). When a slot is empty anyway, a spare leaf stands
in.

**Tightness.** Per level the bound is the minimum of three true limits;
`b_0 = n` is reached by a tree whose leaves are all full, with each
insertion landing in a different leaf (the
`miri_try_reserve_full_tree_worst_case` test builds this and checks that
every insertion split a leaf). On the internal levels, `n` is reached
while a level holds at least `n` full nodes, as on the lower levels of a
large tree. A tighter bound would need the tree's actual fill (`X_j`),
which costs a walk of the tree. Mutation checks: lowering the leaf bound
by one, the internal bound by one per level, or halving the fill term
each makes the tests fail. So does disabling recycling. Disabling tier
recycling fails only the memory test (`..._tier_blocks_recycle`), as
expected from 14.2.

### 14.4 Recycling and removals

Recycling makes the guarantee independent of interleaved removals (a
re-key's own removal, ZREM between members, a collapse of the root and a
regrowth). Without it, a remove + insert pair could cost a split per
level each time (merge two minimal nodes into a full one, then split it
again) while the net node count stays flat. The cost: while armed, the
tree keeps up to its target of freed nodes instead of returning them.
Call `release_reserve` after the commit to return them.

### 14.5 Interplay

- `try_replace_key`: the soft removal happens before the position is
  reserved, so the reservation sees a leaf one short; the bound allows for
  it (the leaf-level slack above). Nodes freed by its repair are recycled.
- `ReservedInsert`: built from spares first; its unused nodes return to
  the pool on drop. Removals inside it never shrink (as before).
- Shrink: suppressed while armed; `release_reserve` runs it once.
- `try_clone` / `try_from_iter_in` build a new tree without spares.

### 14.6 Cost (ZKey, 32 B `Counted` set)

`BTreeSet<[u64; 4], Global, Counted>`, random members (the
`try_reserve_cost_table` test, `--nocapture`). `L_CAP` 15, `I_CAP` 10,
leaf 496 B, internal node 512 B. Bytes are layout sizes of the spares
plus the pool block (216 B). "Naive" is `n * (height + 2)` nodes.

| members | height | n | spare leaves | spare internal | spare bytes | naive nodes |
|---|---|---|---|---|---|---|
| 1k | 2 | 1 | 1 | 3 | 2,248 | 4 |
| 1k | 2 | 10 | 10 | 16 | 13,368 | 40 |
| 1k | 2 | 100 | 82 | 35 | 58,808 | 400 |
| 100k | 5 | 1 | 1 | 6 | 3,784 | 7 |
| 100k | 5 | 10 | 10 | 45 | 28,216 | 70 |
| 100k | 5 | 100 | 100 | 300 | 203,416 | 700 |

At `n = 1` the reservation is exactly the one-insertion worst case (the
naive count). It falls to 65 % (1k, n = 10) and 29 % (1k, n = 100) of naive
(79 % and 57 % at 100k): the upper levels are too narrow to split `n`
times. The lower levels of a large tree are wide enough for `n` splits
each, so there the saving comes from the top levels only.

For `n` far above `len` the `Fmax_j` cap takes over: the spares never
exceed the node count of a minimum-fill tree of `len + n` elements (plus
the `+1` leaf and tier blocks for a small root, and the pool block).
ZKey set, `n = 100k`: empty tree 12,502 leaves + 3,125 internal + 4
tier blocks, 10 members 12,502 + 3,126 (`Fmax_0 = 12,502` for
`L = 100,010`; about 7.8 MB, against 200k nodes naive). Ascending
insertions into the middle of the 10-member tree (every split leaves
minimum-fill leaves) end with 2 spare leaves left: the cap is close to
tight (`try_reserve_large_n_small_tree`).

**Determ usage note.** A single-member ZADD does not need `try_reserve`:
`insert` already fails atomically. Reserving for `n = 1` allocates and
frees `height + 2` nodes plus the pool block per command. For a
multi-member command, call `try_reserve(members)` once, apply, then
`release_reserve()`.

## 15. Reconciliation with `BTREE_API_SUBSET_DETERM.md`

| Old subset doc (2026-12-29) | This design | Winner |
|---|---|---|
| `pop_first`/`pop_last` not needed | provided (agreed spec C9) | spec |
| `retain`, `extend` not needed | `retain` provided; `try_extend` provided (prefix semantics, [D3]) | spec |
| set `contains`, `entry().or_insert`, `and_modify` not needed | provided (cheap, std-shaped) | this doc |
| `Default` "where the allocator handle is available" | `Default` where `A: Default + MoveStable`; `KvHeap` has no `Default` (§2.2 note) | spec |
| `FromIterator` -> `try_from_iter_in` | same, all-or-nothing | same |
| `Clone` -> `try_clone`, same order | same, structural copy | same |
| `range` panics in std; non-panicking preferred | never panics (C8) | spec |
| node sizes "fixed per (K, V) so each is one size class" | plus small root-leaf tiers, each in a class (C11) | spec |
| `heap_bytes()` (Determ r3) | `heap_bytes(class_fn)`, exact sum of class sizes (Q8) | both |
| `try_*` returning `AllocError` | `InsertError<T>` converting into `AllocError` [D2] | this doc (accepted) |
| keys become determ-kv's own byte type | table uses `KBytes` = 24 B (and a 16 B variant) | same |

## 16. Deviations and Determ's answers (r1, binding)

Deviations from the agreed spec, **all accepted by Determ**:

- **[D1]** `A: MoveStable` on constructors (soundness; `KvHeap`,
  `Api2Compat<_>`, `Global` all satisfy it).
- **[D2]** Insertion errors are `InsertError<T>` carrying the input back,
  with `From<InsertError<T>> for AllocError` so `?` keeps working.
- **[D3]** `try_extend` has prefix semantics on failure;
  `try_from_iter_in` is all-or-nothing.

Answers:

| Q | Answer | Where |
|---|---|---|
| Q3 | `KBytes` 24 B (inline ≤ 22 B); 16 B variant measured. ZKey 32 B, WATCH 24+16, names are `KBytes`, stream values `Box<[KBytes]>`-like | §1, §4.5 (both tables) |
| Q4 | 512 B, one constant; 1024 evaluated for large zsets in B-6 | §4.2, §4.5, §13 |
| Q5 | Add `try_reserve_insert`: reserve, take/remove, guaranteed insert; `AllocError` at reserve leaves the old entry | §6.2, B-3 |
| Q7 | `drain_range` dropped early removes the rest (`Vec::drain`) | §6.6 |
| Q8 | Walk the tree; named `heap_bytes(class_fn)`; must equal exactly Σ class sizes of the tree's live blocks | §4.6, B-3 |
| Q9 | Freeing the root on empty is fine | §4.3 |
| Q10 | Counted for `by_score` only; method list confirmed; add `count_range` (O(log n), all bound kinds, `lo > hi` -> 0); `rank` = number of elements `< q`, defined for absent `q` | §6.7, B-4 |
| Q12 | Map `<K, V, A = Global, C = Plain>`, set `<K, A = Global, C = Plain>` | §2.1 |
| Q13 | No `try_shrink_to_fit`; best-effort automatic shrink of a single root leaf below 1/4 of its tier; refusal keeps the leaf; removal stays infallible; proof now "removal never requires an allocation" | §4.3, §6.4, B-5 |
| Q14 | No borrowed `K`/`V`. `KBytes` is `!Send`/`!Sync` and frees through a static call: every element must drop before the tree's `A` | §7.3 (verified by test from B-2) |
| Q15 | Last pair wins in `try_from_iter_in` (it costs nothing) | §6.3 |
| gates | 1.15x std, Counted 1.08x Plain, memory ≤ std random / ≤ 0.65x std ascending, plus the 1/3/10-member churn report on `SpanHeap` | §12 |

---

## 17. Re-key fast paths (B-8)

**Problem.** Determ measured ZINCRBY on a 10k-member Counted
`BTreeSet<ZKey>`, each call moving the key up past exactly one neighbour:
`try_replace` cost 2.46 µs per request against 2.35 µs for std's
remove + insert (+5 %), and our micro-bench had `try_replace_key` at 209 ns
against 165 ns for remove + insert. The slow path always does a soft
removal, a second descent with `new_cmp`, a reservation step and an
insertion, then repairs underflow. Target: at or below remove + insert on
that workload, and at most about 1.1× in general.

### 17.1 Cases

`replace_key_impl` searches `old` as before, then tries the fast cases
(`btree/rekey.rs`). **Planning** runs before `f` and only calls `new_cmp`;
the tree is untouched, so a panic there changes nothing.

| # | Case | Decided by | Write | Counts (Counted) | Allocates |
|---|---|---|---|---|---|
| 1 | **In place**: new key strictly between the old slot's in-order predecessor and successor (any level, tree ends included) | `new_cmp(succ) == Less`, `new_cmp(pred) == Greater` (1–2 calls) | overwrite the slot | none | no |
| 2 | **Shift, one neighbour**: old slot in a leaf, new key past its in-leaf neighbour but before the next in-leaf key | `succ`/`pred`, then one probe of `leaf[idx ± 2]` (2–3 calls) | shift the slots between, write | none: a move within one leaf changes no subtree size | no |
| 3 | **Shift, found by descent**: a `new_cmp` descent ends elsewhere in the old leaf | probes miss, descent | shift, write | none | no |
| 4 | **Room**: the descent ends in another leaf with room | probes miss, descent | insert into that leaf, then remove the old slot as `remove` does (predecessor swap if internal, `fix_underflow`; freed nodes go to the spares) | the two `add_path` walks | no |
| – | Slow path (unchanged): a probe or the descent meets an equal key (collision), the target leaf is full, or the descent lands next to the old slot | | soft removal, reserve, insert, repair | as before | only for a full target leaf |

An old key in an internal node takes case 1 or 4, never a shift: its
neighbours are in leaves. A single small root leaf takes cases 1–3. When the
descent found a full target leaf other than the old slot's leaf, and the old
slot is a leaf slot, the slow path reuses that edge (the soft removal does
not touch that leaf) instead of descending again.

**Commit.** After planning, the old pair is read out of its slot: the slot
is *vacated* and its bits are never read again, since `f` may free the old
pair's resources (a later typed read of, say, a freed `Box` would be
undefined behaviour). `f` runs. With debug assertions, `new_cmp(&new_key)`
must be `Equal`, as before. Then `Ord` confirms the new key against the
target's two neighbours (at most two calls, `None` at a tree end skipped).
If `Ord` disagrees (a lying `new_cmp`), the vacated slot is removed
structurally and the pair is inserted where `Ord` says: a collision
replaces the value, and a refused allocation returns `Err(Some(pair))`.
These are the existing semantics. Otherwise the pair is written; no user
code runs during the write.

**Panics.** A guard (`Vacated`) holds the vacated position from the read
until the commit. If `f`, `new_cmp` (the contract check) or `Ord` (the
confirmation) unwinds, the guard removes the slot structurally
(`remove_vacated`: a raw shift or a predecessor swap, the count walk and
`fix_underflow`, with freed nodes recycled to the spares), and the unwind
drops the pair `f` holds or returned. So the old entry is gone after `f`
ran, and kept (untouched) if the unwind came before `f`, exactly as
documented for the slow path. Every key and value is dropped once. The
existing drop-order fixes for rust-lang/rust#47949 are kept: `new_cmp` is
dropped while the result is still a local, and a collision's key is dropped
last.

**Reservations.** The fast cases never allocate and never take a spare. Only
case 4's removal and the guard's removal free nodes, which go to the spares
of a reservation in force. A fast re-key still counts as one of the `n`
insertions of `try_reserve(n)` and consumes nothing. The bound of §14.3
covers it: a fast re-key makes no split, and its removal only frees nodes.

### 17.2 Comparator calls

| | before (0.2.1) | after (0.2.2) |
|---|---|---|
| `old` lookup | one `Ord` descent | same |
| before `f` | one `new_cmp` descent | 1–3 `new_cmp` probes; if they miss, a `new_cmp` descent; on the slow path possibly a second descent (skipped when the first found a full leaf other than the old leaf) |
| after `f` | ≤ 2 `Ord` (neighbour check), + 1 `new_cmp` with debug assertions | same |
| `new_cmp` disagrees with `Ord` | a full `Ord` search | same |

"At most two `Ord` calls after `f`" still holds, so the existing
panic-injection tests, which place the fuse at the first and second
comparison after `f`, are unchanged. The probes add at most three
`new_cmp` calls before `f`. That is the price of the one-neighbour case,
and it is paid on every move that leaves the leaf.

### 17.3 Measurements

`cargo run -p forge-bench --release --example btree_report -- only=rekey`
(the new `benches/common/zkey.rs` workload, also criterion group
`btree/rekey_10k`). ZKey is an `f64` score followed by 6 member bytes
(32 B), Global allocator, ns per re-score, the minimum of 5 runs of 2M
operations. "One neighbour" moves a random member up past exactly its
successor; "random" moves a random member to a random score. Measured on
the same machine before the change (`dbcc161`) and after. The "after"
numbers are the range over two runs.

| workload (10k members) | method | Plain before | Plain after | Counted before | Counted after |
|---|---|---|---|---|---|
| one neighbour | `try_replace` | 248.8 | 134–136 | 260.8 | 135 |
| one neighbour | remove + insert | 192.9 | 199 | 207.1 | 202–208 |
| one neighbour | std remove + insert | 205.3 | 202–203 | – | – |
| random | `try_replace` | 227.5 | 235–236 | 244.7 | 238–240 |
| random | remove + insert | 205.9 | 208–211 | 218.3 | 215–224 |
| random | std remove + insert | 217.2 | 215 | – | – |

| B-6 workload (1k members, move by 0–3 neighbours) | Plain before | Plain after | Counted before | Counted after |
|---|---|---|---|---|
| `try_replace_key` | 149.3 | 98–99 | 160.2 | 101 |
| remove + insert | 144.0 | 129–130 | 134.0 | 134–135 |

Against the target:
- **One neighbour (Determ's case), Counted:** 0.65–0.67× remove + insert,
  and 0.67× std. It was 1.26×.
- **B-6 1k workload:** 0.75×. It was 1.20×.
- **Random, Counted:** 1.07–1.11×. **Random, Plain:** 1.12–1.13×. It was
  1.10–1.12×. The remaining gap is the 2–3 wasted probe calls plus the two
  confirming `Ord` calls, against remove + insert's none.
  The gap is about 25 ns, at the edge of the 1.1× target. A move into a
  full leaf still takes the slow path.

### 17.4 Tests

- `miri_rekey_fast_model` / `miri_counted_…`: random re-keys of every shape
  (the same gap, one neighbour up or down, a few neighbours, past either
  end, onto a stored key, anywhere) against a model. They run on trees of
  1 to 300 drop-tracked 128 B keys: single small root leaf, one level, deep.
  After each step they check the tree, the counts, the node blocks and that
  every key and value is held exactly once. They assert that every path
  (in place, shift, room, slow) was taken.
- `miri_rekey_fast_cases` / counted: each case on purpose: an internal key
  in place, both tree ends, a shift up and down, a shift found by the
  descent, a room move, and a single small root leaf. Each asserts the path
  taken, zero allocations, and unchanged node counts for cases 1–3.
- `miri_rekey_fast_panics` / counted: an `Ord`/`new_cmp` fuse at **every**
  comparison of the call (before and after `f`), and a panic in `f`, for
  re-keys of every shape, with and without a reservation in force. They
  check validity, exact counts, that the old entry is back iff `f` had not
  run, exactly-once drops, and exact spares.
- `miri_rekey_fast_under_reserve`: `try_reserve(n)`, then `n` re-keys of
  every shape under a zero allocation budget. All succeed, fast and slow
  paths mix, and cases 1–3 leave the spares untouched.
- Mutation checks:
  - a wrong shift length: caught;
  - a guard that does not remove the slot: caught;
  - a missing count walk on room: caught;
  - skipping the `Ord` confirmation: caught (by the existing
    lying-comparator tests).
- `miri_rekey_fast_lying_confirm`: a lying `new_cmp` steers the plan to
  every fast target (one neighbour up or down, the other shapes above),
  and `f` returns a key just past the planned upper or lower neighbour,
  or anywhere. Dropping either neighbour of any target from the plan
  (in place, both probe shifts, the descent shift, room) is caught. Before
  this test, dropping one neighbour of a probe shift or of a descent
  shift went unnoticed (B-8 review).

## 18. Cheap `try_reserve` when already covered (B-9)

**Problem.** Determ keeps a standing `try_reserve(1)` on an expiry tree and
calls it again after every write, so nearly every call finds the spares
already sufficient. Each call still cost about 0.3 µs on their machine
(+8 % CPU on SET EX), with `__udivti3` in the profile: `spare_need`
evaluated the §14.3 bound in `u128`, a loop of 128-bit divisions per level,
before finding that nothing was missing. Target: a covered call costs a
few tens of ns at most, the uncovered path gets cheaper too, and the bound
is unchanged, bit for bit.

### 18.1 `level_bounds` in `u64`

`level_bounds(len, n, leaf, internal)` (`btree/spares.rs`) now takes a
`u64` path when `big = len + n` does not overflow and
`big <= narrow_max(leaf, internal)`, and otherwise calls the unchanged
`u128` code (`level_bounds_wide`, `#[cold]`, out of line). The `u64` path
runs the same formulas on the same integers, so if no intermediate
overflows, each result is the same number, and the final clamp to
`usize` is the same too.

**The limit.** Let `g = big + 1` (the gap count `F_-1`), `dl = l_cap -
l_min`, `di = i_cap - i_min`, `D = max(dl, di, 3)`, and
`narrow_max = u64::MAX / D - 1`, so `big <= narrow_max` gives
`g <= u64::MAX / D`. The domain is `1 <= min < cap <= u32::MAX` on both
levels (the plans have `cap <= u16::MAX` and `min >= 2`). Then:

- `g * dl` and `fprev * di` are at most `g * D <= u64::MAX`, given
  `fprev <= g` (below).
- Every sum is below `2g + 2^32`: `gaps + l_min`, `xmax0 + n + l_min`
  (`xmax0 = g * dl / (l_cap + 1) < g`, `n < g`), `fprev + i_min - 1`,
  `xmax + n + i_min - 1` (`xmax < fprev <= g`). Since `D >= 3`,
  `2g <= 2 * u64::MAX / 3`, and `2g + 2^32` fits.
- `fmax0 = (g + l_min) / (l_min + 1) <= g` for `g >= 1`.
  Each internal level has `fmax_j = (f + i_min - 1) / (i_min + 1)` with
  `f = fmax_{j-1}`. It is at least 1 only if `f >= 2`. For `f >= 2` and
  `i_min >= 1`, `fmax_j <= f / 2`: `2(f + i_min - 1) <= f (i_min + 1)`
  rearranges to `f (i_min - 1) >= 2 (i_min - 1)`. So `fprev <= g` at every
  level, and the running sum `internals <= sum_{j>=1} fmax_j < fmax0 <= g`.

So nothing overflows below the limit. The tests check the limit itself
in a debug build, where an overflow would trap: `level_bounds_narrow` is
called at `big = narrow_max` with `n = big`, where the sums are largest.
For the ZKey Counted plan, `D` is 8 and the limit is about `2^61`. On
32-bit targets, `len + n < 2^33` always takes the `u64` path. A request
past the limit needs at least about `u64::MAX / D / (l_min + 1)` spare
leaves, which no allocator can supply. For most plans that is past
`isize::MAX` bytes, so the byte check fails it before any allocation. For
small slots it is not: just past its limit, the `u8` plan (`D = 249`)
needs about `2^57` bytes, so it allocates until the allocator fails, as
0.2.2 did. Only such requests pay for `u128`.

**Constant divisors.** `level_bounds` and the `u64` body are
`#[inline(always)]`, and `spare_need` is `#[inline]`. `spare_need` passes
the `Plan::<K, V, C>` constants, so after monomorphization every divisor
(`l_min + 1`, `l_cap + 1`, `i_min + 1`, `i_cap + 1`) and `narrow_max` are
compile-time constants. LLVM turns the divisions into multiply-high and
shift. `narrow_max` is a `const fn` and folds to an immediate.

### 18.2 Covered check

`try_reserve` is now a short front: `additional == 0` → `Ok`; compute
`spare_need`; if a pool exists and
`n_leaves >= need.leaves && n_internals >= need.internals` and every tier
in `need.mask` has a block, return `Ok`. Otherwise it calls
`reserve_missing` (`#[inline(never)]`), the old body unchanged. The early
`Ok` is exactly what the old body did in this case. It allocated nothing
(every `add_*` is 0). The commit then changed nothing: `t = max(t, n)`
is a no-op, because a target is never below its count (counts only grow
up to the target in `give_back_*`, and `try_reserve` raises the target
to the count). The mask update is a no-op too, because a tier block is
put in the pool only by `try_reserve`, which sets its bit, or by
`give_back_leaf`, which requires the bit. Debug builds assert both. An
unarmed tree never takes the early exit: `need.leaves >= 1` for `n >= 1`.

**Why no looser early exit.** The suggested cheap over-approximation
(`n + 1` leaves, and `n` per possible level for internals) would only help
when the pool is well above the exact need. A standing `try_reserve(1)`
holds exactly the need (one leaf, one internal per level), so the loose
bound would never pass, and the exact bound now costs a few multiplies
per level. Not added.

**Public query.** Not added. Determ offered to call an "is the pool
sufficient for `n` more" query instead. It would run the same check as
the covered path, so it could save only the call overhead, a few ns.
`try_reserve(n)` on a covered pool is now that query, plus its guarantee.

### 18.3 Evidence: the divisions are gone

`cargo rustc -p forge-bench --example btree_report --release -- --emit asm`
(1.101, x86-64 Windows), the monomorphized
`BTreeMap<ZKey, (), _, Counted>::try_reserve`:

- 0 `div` / `idiv` instructions and no `__udivti3` call. The internal
  level loop is `mul` by `0xCCCC_CCCC_CCCC_CCCD` and `0x2E8B_A2E8_BA2E_8BA3`
  with shifts: the reciprocals of 5 and 11, that is `i_min + 1` and
  `i_cap + 1` for `I_CAP = 10`, `I_MIN = 4`. The leaf divisors
  (`L_CAP = 15`, `L_MIN = 7`: 8 and 16) are powers of two, so they are
  plain shifts.
- `narrow_max` is the immediate `2305843009213693950` (`u64::MAX / 8 - 1`).
- The only calls are `level_bounds_wide` (past the limit),
  `Pool::holds_tiers` (only when `need.mask != 0`) and `reserve_missing`.
  The front's frame is 6 pushes and 72 B. With the allocating body inline (as in 0.2.2)
  the function had an 840 B frame and saved XMM registers.

### 18.4 Numbers

`btree_report only=reserve` (min of 5 runs; Windows, x86-64, Global). Each
range spans two separate runs; the first "after" row was 13.3 in both:

| workload (10k-member Counted ZKey set) | before (0.2.2) | after (0.2.3) |
|---|---|---|
| `try_reserve(1)`, already armed | 115.6–124.8 | 13.3 |
| `try_reserve(1)` + one random insert | 238.9–258.0 | 132.6–134.4 |
| `try_reserve(100)` on an empty set (+ drop) | 941–1064 | 917–938 |

The first row is Determ's standing case: about 9× faster. With the `u64`
path alone it was 24.4 ns; splitting the allocating body out of line
brought it to 13.3. The second row is the armed write: an insert that
splits a node takes spares, and the next re-arm allocates their
replacements; every re-arm computes the bound.
`try_reserve(100)` from empty is dominated by its roughly 20 allocations
and frees.

### 18.5 Tests

- `miri_level_bounds_narrow_matches_wide_grid`: `level_bounds` (the
  dispatcher) equals `level_bounds_wide` for every `len, n < 400` (12 under
  Miri; the Miri grid also runs natively) on 13 cap pairs: the real plans
  of 1 B, 8 B, 32 B, ZST and 1008 B slots, Plain and Counted, and synthetic
  extremes: `(2, 1)`, `min = 1`, `min = cap - 1`, caps at the `u16`
  limit, and `D = 1` (`(2, 1)` on both levels), which relies on the
  `D >= 3` floor.
- `miri_try_reserve_covered_leaves_missing_tier`: a pool whose leaves and
  internals already cover the request, but which lacks a tier block in
  `need.mask`, still allocates that block. This pins the tier clause of the
  covered check: without it the batch would still succeed on the `+1`
  leaf, so only the pool contents show the difference.
- `miri_level_bounds_narrow_matches_wide_edges`: for each pair, `len + n`
  at `narrow_max - 1`, `narrow_max` and `narrow_max + 1`, split 7 ways
  between `len` and `n`. The `u64` body is also called directly at the
  limit. The test covers `len`, `n` and both near `usize::MAX`, 200 000
  random pairs of random magnitude, and random pairs within ±16 of the
  limit (200 each under Miri).
- `miri_try_reserve_standing_one`: a Counted `[u64; 4]` set re-arms
  `try_reserve(1)` after every insert or removal, 3000 steps (60 under
  Miri). A repeat call allocates nothing and leaves the spares unchanged;
  the pool covers `spare_need(1)`; each insert succeeds under a zero
  allocation budget; live blocks and `heap_bytes` are exact.
- The existing `try_reserve` tests all pass unchanged. They cover the
  idempotence, the covered paths, fault injection, overflow and the
  worst-case sweeps.
