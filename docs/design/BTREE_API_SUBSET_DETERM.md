# BTreeMap/BTreeSet API subset determ-kv needs (production code, 2026-12-29)

> **Superseded (2026-12-30) by [`BTREE.md`](BTREE.md)**, which folds this list
> into the agreed spec. Where they differ, `BTREE.md` wins; its §14 lists
> every difference (notably: `pop_first`/`pop_last`, `retain` and a fallible
> `try_extend` are now provided; insertion errors are `InsertError<T>`, which
> converts into `AllocError`; `heap_bytes()` becomes `heap_bytes_by`). Kept
> unchanged below as the historical record.

Containers: zset `by_score: BTreeSet<ZKey>`; TTL `slots: BTreeSet<(Deadline,u64)>`;
WATCH `BTreeMap<Bytes, Watched>`; streams `entries: BTreeMap<Id, Box<[Bytes]>>`,
`groups: BTreeMap<Bytes, Group>`, `pel: BTreeMap<Id, Pending>`,
`consumers: BTreeMap<Bytes, Consumer>`, `pending: BTreeSet<Id>`; determ-cache
`BTreeMap<K, CacheEntry<K>>`. (Keys/values will become determ-kv's own byte
type instead of `Bytes`; Id and Slot are Copy.)

## Methods (mutating ones must be fallible: try_* returning AllocError, structure unchanged)
- construct: `new_in(alloc)`, `Default` (where the allocator handle is available)
- size: `len`, `is_empty`, `clear`
- insert: set -> bool result used; map -> Option<V> (old value) used
- `remove`, `get`, `get_mut`, `contains_key`; set `take` (returns the stored key)
- entry: `entry(k).or_insert_with(f)` returning &mut V; `entry(k).or_default()`
- ends: set `first`/`last`; map `first_key_value`/`last_key_value`
  (pop_first/pop_last NOT needed)
- iteration: `iter`, `iter_mut`, `keys`, `values`, `values_mut`, `&map`/`&set`
  IntoIterator, by-value `into_iter` on a set
- double-ended: `.rev()` / `.next_back()` on Iter, Keys and Range
- range (no range_mut): `R: RangeBounds<Q>` incl. `a..=b`, `a..`, `..`, and
  `(Bound, Bound)` with Included/Excluded/Unbounded in every combination;
  results consumed with count/take/peekable/flat_map/last/rev
- `FromIterator` (collect into a map) -- with an allocator this becomes a
  fallible `try_from_iter_in(iter, alloc)`
- whole-container `Clone` (zset, every stream container, determ-cache) ->
  fallible `try_clone`; must reproduce the same order
- derives used on containing types: `Debug`; `PartialEq`/`Eq` (stream
  containers, determ-cache); `Default` (stream entries/groups)

## Borrow with a different query type (important)
- `Bytes`-keyed map looked up by `&[u8]` (`K: Borrow<[u8]>`)
- zset: `take`, `remove`, `range` with `Q = dyn ZKeyView + 'a` (an UNSIZED
  trait-object query: `ZKey: Borrow<dyn ZKeyView + 'a>`, `Q: ?Sized + Ord`);
  range bounds are `(Bound<&dyn ZKeyView>, Bound<&dyn ZKeyView>)`.
  So lookup/range must be generic over `Q: ?Sized + Ord` where `K: Borrow<Q>`,
  exactly like std.

## Not needed
retain, split_off, append, extend, pop_first, pop_last, range_mut, Hash,
set `contains`, entry().and_modify / or_insert.

## Order and semantics
- Iteration order must be exactly `Ord` order (it is observable in replies,
  snapshots and stream encodings).
- No iterator is held across a mutation.
- std's `range` panics on lo > hi / equal-excluded; callers pre-check, but a
  non-panicking range (empty iterator) is preferred (no panics in production).
- Node allocation goes through the engine's SpanHeap (forge `Allocator`);
  node sizes fixed per (K,V) so each is one size class.
- **heap_bytes()** (Determ r3): class-rounded bytes held by the tree's nodes, for MEMORY USAGE of a zset or stream.
