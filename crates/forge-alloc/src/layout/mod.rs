//! # layout
//!
//! Layer 2 layout primitives for the forge-alloc family. These consume any
//! [`forge_alloc_core::Allocator`] backing (typically from the `backing` module) and impose
//! their own structure on the memory.
//!
//! Ships:
//!
//! - [`BumpArena<B>`] + [`BumpDeallocator<'a>`] — single-threaded bump arena.
//! - [`SharedBumpArena<B>`] — atomic-cursor bump arena (`Sync` where `B: Send`).
//!   Requires `target_has_atomic = "ptr"`.
//! - [`Slab<T, B, M>`] — typed fixed-stride slab with pluggable freelist MAC.
//! - [`SizeClassed<B, CLASSES>`] — array of untyped slabs by size class;
//!   ships with [`DEFAULT_CLASS_SIZES_8`] for the spec 8/16/.../1024 set.
//! - [`StackAlloc<B>`] — frame-stack allocator over a backing buffer; frees in
//!   any order, reclaimed from the top.
//! - [`GenerationalSlab<T, B, G>`] + [`Handle<T, G>`] — ABA-safe handles
//!   over a slab; stale handles return `None` rather than dereferencing a
//!   reused slot.
//! - [`SpanHeap<P>`] — growable, decommitting, size-classed heap over a
//!   [`PageSource`](forge_alloc_core::PageSource) (needs `alloc` and pointer
//!   atomics).
//! - [`WithFallback<P, S>`] — try-primary-then-secondary router with
//!   `FixedRange`-based deallocation routing; [`WithFallback::try_new`]
//!   verifies range disjointness when both halves are `FixedRange`.
//!
//! `std`-only:
//!
//! - [`ExtendableSlab<T, M>`] — growable typed allocator backed by a list of
//!   `Slab<T, MmapBacked, M>` segments.
//! - [`SlabOwner<T, B>`] + [`SlabRemote<T, B>`] — cross-thread typed
//!   allocator with ownership-return remote frees; configurable batch
//!   drain via [`BatchPolicy`] (Fixed / Adaptive).

mod arena_pool;
mod bump;
mod fallback;
mod generational;
mod size_classed;
mod slab;
mod stack_alloc;

pub use arena_pool::ArenaPool;
pub use bump::{BumpArena, BumpDeallocator, Scope};
pub use fallback::WithFallback;
pub use generational::{GenerationInt, GenerationalSlab, Handle};
pub use size_classed::{SizeClassed, DEFAULT_CLASS_SIZES_8};
pub use slab::Slab;
pub use stack_alloc::StackAlloc;

// ExtendableSlab uses `MmapBacked` for its growable segments and so
// inherits the same `unix || windows` constraint MmapBacked imposes.
#[cfg(all(feature = "std", any(unix, windows)))]
mod extendable_slab;
#[cfg(all(feature = "std", any(unix, windows)))]
pub use extendable_slab::ExtendableSlab;

#[cfg(feature = "std")]
mod slab_owner;
#[cfg(feature = "std")]
pub use slab_owner::{
    BatchPolicy, SlabOwner, SlabRemote, ADAPTIVE_COOLDOWN_TICKS, ADAPTIVE_LEVELS,
};

// SpanHeap draws heap ids from a global atomic counter.
#[cfg(target_has_atomic = "ptr")]
mod span_heap;
#[cfg(all(target_has_atomic = "ptr", feature = "std", any(unix, windows)))]
pub use span_heap::OsSpanHeap;
#[cfg(target_has_atomic = "ptr")]
pub use span_heap::{BulkFree, SpanHeap, SpanHeapConfig, SpanHeapStats};

#[cfg(target_has_atomic = "ptr")]
mod shared_bump;
#[cfg(target_has_atomic = "ptr")]
pub use shared_bump::SharedBumpArena;
