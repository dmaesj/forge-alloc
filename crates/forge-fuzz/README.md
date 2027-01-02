# forge-fuzz

`cargo-fuzz` targets for the forge-alloc family. Nightly Rust only — the
libfuzzer-sys dependency requires nightly-specific build configuration.

This crate is **excluded from the default workspace** (see root `Cargo.toml`)
so that `cargo build --workspace` on stable does not fail. To run any target:

```bash
rustup toolchain install nightly
cargo +nightly install cargo-fuzz
cd crates/forge-fuzz
cargo +nightly fuzz run --fuzz-dir . fuzz_bump_arena
cargo +nightly fuzz run --fuzz-dir . fuzz_slab
cargo +nightly fuzz run --fuzz-dir . fuzz_with_fallback
cargo +nightly fuzz run --fuzz-dir . fuzz_span_heap -- -rss_limit_mb=2048
cargo +nightly fuzz run --fuzz-dir . fuzz_size_classed
cargo +nightly fuzz run --fuzz-dir . fuzz_slab_owner
cargo +nightly fuzz run --fuzz-dir . fuzz_btree
```

libFuzzer works best on Linux (or WSL). `--fuzz-dir .` is needed because the
crate is not in the `fuzz/` directory cargo-fuzz looks for by default.

| target | what it drives | what it checks |
|---|---|---|
| `fuzz_bump_arena`, `fuzz_slab`, `fuzz_with_fallback` | alloc / free interleavings | no duplicate live pointer, alignment |
| `fuzz_span_heap` | `SpanHeap<&HeapPages>`: allocate (small, medium, LARGE, over-aligned), free, grow, shrink, `bulk_free` guards, `trim`; small `SpanHeapConfig`; page size, explicit commit and reserve / commit / decommit / release fault injection from the input | tag-pattern integrity of every live block, alignment, `owner_id`, `usable_size`, `is_committed` of every live block, `stats()` against a model and against `HeapPages`, failed allocations leave the heap unchanged, nothing left after free-all + `trim` + drop |
| `fuzz_size_classed` | `SizeClassed` over `InlineBacked` or `BumpArena<HeapBytes>`, default or input-chosen classes: allocate, free, grow, shrink | tag integrity, alignment, no overlap, class routing against a per-class slot model, resize keeps contents, no corruption events |
| `fuzz_slab_owner` | `SlabOwner` / `SlabRemote` on one thread: allocate, owner free, remote `try_deallocate` / `deallocate`, `drain`, clone / drop remotes; input-chosen capacity, queue capacity, batch policy | exact model of the queue depth and the (adaptive) drain policy, tag integrity, no duplicate slots, allocate-until-failure after `drain` gives `capacity - live`, owner drop with a non-empty queue (slab leak check) or with live slots (closed queue) |
| `fuzz_btree` | differential `forge_containers::BTreeMap` (`Plain` and `Counted`, small and 128-byte keys) vs `std::collections::BTreeMap`, over a fault-injecting allocator | contents after every op, fallible ops leave the map unchanged on `Err`, documented infallible cases never fail, `heap_bytes` vs allocator, free layouts, no leaked or double-dropped values, order statistics |

A failing case is minimized into `crates/forge-fuzz/artifacts/<target>/`
and can be replayed for debugging:

```bash
cargo +nightly fuzz run --fuzz-dir . fuzz_bump_arena artifacts/fuzz_bump_arena/crash-<hash>
```

CI should run each target for a fixed wall-clock budget (e.g. 5 minutes per
target on every PR) and block merges on new findings.
