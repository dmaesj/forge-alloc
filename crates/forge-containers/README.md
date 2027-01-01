# forge-containers

Container and interop primitives for the [forge-alloc](https://docs.rs/forge-alloc)
memory family.

`forge-alloc` gives you **allocators** — things that *hand out* memory and
implement the `Allocator` / `FixedRange` / `OsBacked` contracts so they compose
into bump / slab / hardening stacks. `forge-containers` gives you **containers**
— data structures that *hold* memory, built for the same foundation.

## Contents

- **`AlignedColBuffer<const ALIGN = 64>`** — an owned, over-aligned, growable
  byte buffer for zero-copy columnar / FFI interop. The const-generic alignment
  (default 64, Arrow's recommended SIMD alignment) is preserved across every
  growth, and the buffer is `Send + Sync` with a stable data address, so it can
  serve directly as a zero-copy owner (e.g.
  `arrow_buffer::Buffer::from_custom_allocation`). **Dependency-free** — it
  ships no Arrow dependency; the consumer performs the one-line zero-copy
  handoff with its own arrow-rs version.

- **`BTreeMap` / `BTreeSet`** (module `btree`): ordered map and set whose
  nodes come from any forge `Allocator` held by the tree (default: the global
  heap). Built for engines that must survive allocation failure:
  - every insertion is fallible and leaves the tree **unchanged** on `Err`,
    handing the rejected key and value back; lookup and iteration never
    allocate, and removal never fails (a small tree may try, best effort,
    to move to a smaller leaf);
  - `try_replace_key` re-keys one entry (a sorted-set re-score) allocating
    only what the new position needs, and `try_reserve_insert` reserves an
    insertion up front so remove-then-insert cannot fail halfway;
  - `try_reserve(n)` makes the next `n` insertions infallible (a
    multi-member ZADD reserves once, then applies every member with no
    failure path); `release_reserve` returns the spares;
  - `Counted` trees add O(log n) `rank`, `nth`, `index_of`, `count_range`,
    `range_by_index` and `drain_range_by_index`; `Plain` trees (the default)
    pay nothing for them;
  - small trees live in one right-sized leaf (a 1-member set of 32-byte keys
    holds 48 bytes), ascending inserts fill leaves densely, and
    `heap_bytes` reports the exact bytes the tree holds in a size-class
    allocator.

  ```rust
  use forge_containers::btree::{AllocError, BTreeMap, Counted, Global};

  fn main() -> Result<(), AllocError> {
      let mut m: BTreeMap<u64, &str, Global, Counted> = BTreeMap::default();
      m.insert(10, "a")?;
      m.insert(20, "b")?;
      assert_eq!(m.rank(&15), 1);
      assert_eq!(m.nth(1), Some((&20, &"b")));
      Ok(())
  }
  ```

  Performance against `std::collections::BTreeMap` (lookups, ranges,
  iteration, memory) is measured in `docs/design/BTREE.md` §13.7.

`#![no_std]` (requires `alloc`). Licensed under MIT OR Apache-2.0.
