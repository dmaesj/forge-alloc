# Changelog

All notable changes to `forge-containers` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.3] - 2027-01-01

### Changed

- `BTreeMap::try_reserve` / `BTreeSet::try_reserve` are cheap when the
  spares already cover the request (milestone B-9, `docs/design/BTREE.md`
  §18). This is the standing-reservation case, where `try_reserve(1)` is
  called again after every write.
  - The §14.3 bound is now computed in `u64`, with the plan's capacities as
    compile-time divisors, so the divisions become multiplies and shifts.
    It falls back to the unchanged `u128` code only for `len + n` past
    `u64::MAX / D - 1`, where `D` comes from the node capacities (8 for a
    32 B key, up to 249 for 1 B keys): requests that fail anyway. The result is
    bit-identical for every input.
  - A covered call returns before the allocating part, which is now out
    of line.

  The contract, the bound and the spares held are unchanged. On a
  10k-member Counted ZKey set:
  - an armed `try_reserve(1)`: 116–125 to 13 ns;
  - `try_reserve(1)` plus one insert: 239–258 to 133–134 ns.

### Added

- forge-bench: the `btree/reserve_10k` criterion group and `btree_report
  only=reserve`: an armed `try_reserve(1)`, the same plus one insert, and
  `try_reserve(100)` on an empty set.

## [0.2.2] - 2026-12-31

### Changed

- `BTreeMap::try_replace_key` / `BTreeSet::try_replace` fast paths (milestone
  B-8, `docs/design/BTREE.md` §17). Before `f` runs, the new position is
  found by probing `new_cmp` against the old key's neighbours, then by a
  descent. The fast cases:
  - the new key stays between the old key's neighbours: written in place, at
    any level;
  - it moves within the old leaf: a shift, with no count update in a Counted
    tree;
  - it lands in another leaf with room: inserted there, then the old slot is
    removed.

  None of them allocates or takes a spare. Everything else (a full target
  leaf, a collision) keeps the soft-removal path. Semantics are unchanged:
  results, panic and drop behaviour, the debug `new_cmp` contract check, and
  at most two `Ord` calls after `f`. Before `f`, up to three extra `new_cmp`
  calls are made.
  - On Determ's ZINCRBY shape (10k-member Counted ZKey set, each re-score
    passing one neighbour) `try_replace` goes from 261 to 135 ns, against
    about 205 ns for remove + insert. On random moves it is about 1.1x
    remove + insert (Counted 1.07–1.11x, Plain 1.12–1.13x); Plain random
    moves are about 3.5% slower than in 0.2.1 (228 to 235 ns).

### Added

- forge-bench: the `btree/rekey_10k` criterion group and `btree_report
  only=rekey`, Determ's ZINCRBY shape (one-neighbour and random re-scores,
  `try_replace` vs remove + insert vs std, Plain and Counted).

## [0.2.1] - 2026-12-31

### Added

- Bulk reservation (milestone B-7, `docs/design/BTREE.md` §14):
  `BTreeMap::try_reserve(n)` / `BTreeSet::try_reserve(n)` and
  `release_reserve()`. After `Ok`, the next `n` insertions (`insert`, entry
  inserts, `BTreeSet::replace`, `try_replace_key` / `try_replace`, `try_extend`
  items, and the insertion of a `try_reserve_insert` guard) cannot fail for
  lack of memory, with removals interleaved freely (`clear` ends the
  reservation). This covers root-leaf
  tier growth, leaf and internal splits and height growth, on `Plain` and
  `Counted` trees. The call means "ensure at least `n`" and is idempotent, like
  `Vec::reserve`. On `Err` the spares held before the call are kept unchanged.
  Inserting a key that is already present takes no spare.
  - Spares are held in the tree, typed by node kind: full leaves, internal
    nodes, small root-tier blocks. Insertions, `try_reserve_insert` guards and
    re-keys draw from them before allocating. While spares are held, freed
    nodes are kept up to the reserved count and the root leaf does not
    shrink. `release_reserve`, `clear`, `Drop` and `into_iter` free them.
  - The bound is a provable worst case per level, computed from `len` and `n`
    in O(height), with no tree walk. On a 1k-member ZKey set it is 117 nodes
    for `n = 100`, against 400 for the naive `n * (height + 2)`.
- `NodeUsage::spare_leaves`, `spare_internals` and `spare_root_blocks`;
  `heap_bytes` counts the spares and the pool block.

### Changed

- `BTreeMap` / `BTreeSet` are one word larger: 4 words with a ZST allocator.
  The new word points to the spare pool and is null when no reservation is
  held.
- Internal: node frees go through the spare pool. No behaviour change when no
  reservation is held.

### Fixed

- A key `Drop` that panicked as a call returned leaked the value being
  returned (rustc does not drop a return value when a later local's drop
  unwinds, rust-lang/rust#47949): `remove` (map, `OccupiedEntry`,
  `ReservedInsert`), `insert` onto a present key (map and `ReservedInsert`),
  the `try_replace_key` collision, and the refused pair of `try_extend` (map
  and set) when dropping the rest of the iterator panicked. The same leak
  through an unused closure whose captures' `Drop` panicked: `new_cmp` of a
  `try_replace_key` collision or refusal (the value or pair being returned),
  `or_insert_with` / `or_insert_with_key` when the allocation
  was refused (the key in the error), and `and_modify` on a vacant entry (the
  entry's key). Also through the guard itself: `ReservedInsert::insert`
  onto a present key leaked the old value if the allocator panicked while
  the guard recycled its reservation. The unused key, the rest of the
  iterator, the closure or the guard is now dropped while the result is
  still a local. `drain_range` / `drain_range_by_index` drop the range
  argument before building the iterator, so a panicking range `Drop` never
  drains anything.

## [0.2.0] - 2026-12-31

### Added

- `btree` module (milestone B-2 of `docs/design/BTREE.md`): `BTreeMap<K, V, A, C>`
  and `BTreeSet<K, A, C>` over a forge `Allocator` (`A: MoveStable` on the
  constructors; default `Global`, a ZST). Transactional `insert` (exact node
  reservation; on failure the tree is unchanged and `InsertError<T>` hands the
  input back, converting into `AllocError` with `?`), entry API, `get` /
  `get_mut` / `get_key_value` / `contains_key` with `Q: ?Sized` borrowed
  queries (`[u8]`, trait objects), infallible `remove` / `remove_entry` /
  `take` / `pop_first` / `pop_last`, `first` / `last`, `len` / `is_empty` /
  `clear`, `Debug` / `PartialEq` / `Eq` / `Default`. Empty trees own no node;
  elements drop before the allocator. Iterators, ranges, `try_clone`,
  counted trees and small-leaf tiers follow in B-3..B-5.
- B-tree milestone B-3:
  - Iterators: `iter`, `iter_mut`, `keys`, `values`, `values_mut` and
    `IntoIterator` (by value, `&`, `&mut`). They are double-ended and
    exact-size. By-value iteration frees nodes as it goes and is panic-safe.
  - `range`: every bound form, including `(Bound<&Q>, Bound<&Q>)`. It never
    panics; reversed bounds give an empty range.
  - `retain`.
  - `drain_range`: dropping the iterator early removes the rest.
  - `try_clone`.
  - `try_from_iter_in`: all-or-nothing; the last duplicate wins.
  - `try_extend`: keeps the prefix on failure.
  - `try_reserve_insert` / `ReservedInsert`: remove, then a guaranteed
    insert.
  - `heap_bytes(class_fn)` (exact) and `node_usage`.
  - Set equivalents.
  - `btree::map` and `btree::set` modules for the iterator and guard types.
  - Entries are now `Send`/`Sync` like `&mut BTreeMap`.
  - Node-layout arithmetic is overflow-checked.
- B-3 review fixes:
  - `BTreeMap::try_replace_key` / `BTreeSet::try_replace` move an entry to a
    new key without cloning it. They allocate only what the new position
    needs, which is zero unless its leaf is full. A move that keeps the key
    between its neighbours (including the same key) never allocates. If an
    allocation is refused, the map is unchanged. With debug assertions on,
    a `new_cmp` that disagrees with the key `f` returns panics.
  - `ReservedInsert::reserved_bytes`. The set guard gains `set()` and a
    useful `Debug`. The guard's cost and its `mem::forget` behaviour are
    documented.
  - `InsertError: PartialEq + Eq`.
- B-tree milestone B-4, counted trees (`C = btree::Counted`): internal
  nodes keep one subtree count per edge, so these queries run in O(log n)
  and never allocate:
  - `rank(&q)`: the number of elements `< q`, defined for absent `q`.
  - `index_of`, `nth`, `nth_mut`.
  - `range_by_index` (double-ended, exact-size) and `drain_range_by_index`.
    Index ranges are clamped; reversed ranges are empty.
  - `count_range`: every bound kind; `lo > hi` gives 0.

  The set has the same queries except `nth_mut`. Every mutating path keeps
  the counts exact. `Plain` trees are unchanged: same node layout, and no
  count code is compiled in.
- B-tree milestone B-5:
  - **Small root-leaf tiers:** a single-leaf tree starts at the smallest
    capacity that fills a `SpanHeap` size class. It grows one tier at a
    time; growth is one allocation and is transactional, like a split. A
    1-member zset now takes 48 B and a 3-member zset 160 B.
  - **Best-effort shrink:** after a removal leaves a single root leaf
    under 1/4 full, it moves down to the smallest tier with room for
    twice its length, in one step. If the allocation is refused,
    the leaf is kept and the removal still succeeds. A live
    `ReservedInsert` guard or an in-progress re-key never shrinks.
    `heap_bytes` stays exact.
  - **Append-aware split:** inserting past the current maximum keeps the
    left node full, so ascending fills pack nodes to about 95–98%.
    `try_from_iter_in` uses a one-comparison append fast path for sorted
    input.
  - **Bulk removal for `drain_range` / `drain_range_by_index`:** dropping
    the iterator removes what is left in bulk: the middle subtrees are
    freed and the two boundary paths are repaired, without allocating.
    `count()` uses the same path. A counted `drain_range` gets its length
    in O(log n).
- B-tree milestone B-6:
  - Node search scans short nodes linearly (up to 16 keys) and binary
    searches longer ones over the key slice; descent reads child edges at
    a compile-time offset. Against B-5: lookups 1.6-2.6x faster, random
    inserts 25-30% faster (`u64` and 32 B keys, 1k and 100k elements).
  - `insert` into a leaf with room skips the reservation step.
  - `try_replace_key` confirms the position `new_cmp` found with at most
    two `Ord` calls against its neighbours instead of a second descent.
  - `NodeUsage::height`. `NodeUsage` is `#[non_exhaustive]`, so later fields are not breaking.
  - Benchmarks against `std::collections::BTreeMap` (`forge-bench`: the
    `btree` criterion target and the `btree_report` example); results in
    `docs/design/BTREE.md` §13.7.
  - Crate and module docs: overview, fallibility model, allocator example.

## [0.1.0]

### Added

- `AlignedColBuffer<const ALIGN: usize = 64>` — an owned, over-aligned, growable
  byte buffer for zero-copy columnar / FFI interop. Const-generic alignment
  (default 64, Arrow's recommended SIMD alignment) preserved across every
  growth; `Send + Sync` with a stable data address so it can serve as a
  zero-copy owner (e.g. `arrow_buffer::Buffer::from_custom_allocation`). Typed
  `extend_from_typed` / `as_typed`, byte `push` / `extend_from_slice`,
  `reserve` / `with_capacity` / `clear`. Dependency-free — no Arrow dependency;
  the consumer performs the zero-copy handoff with its own arrow-rs version.

[Unreleased]: https://github.com/dmaesj/forge-alloc/compare/forge-containers-v0.2.0...HEAD
[0.2.0]: https://github.com/dmaesj/forge-alloc/compare/forge-containers-v0.1.0...forge-containers-v0.2.0
[0.1.0]: https://github.com/dmaesj/forge-alloc/releases/tag/forge-containers-v0.1.0
