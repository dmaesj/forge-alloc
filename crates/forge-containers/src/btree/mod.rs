//! Fallible, allocator-parametric ordered map and set.
//!
//! [`BTreeMap`] and [`BTreeSet`] are B-trees whose nodes come from a forge
//! [`Allocator`](forge_alloc_core::Allocator) stored in the tree. Every
//! operation that can allocate is fallible and leaves the tree **unchanged**
//! when the allocator refuses; removal never requires an allocation. Design:
//! `docs/design/BTREE.md`.
//!
//! # Overview
//!
//! | Type | What it is |
//! |---|---|
//! | [`BTreeMap<K, V, A, C>`](BTreeMap) | Ordered map; `A` defaults to [`Global`], `C` to [`Plain`]. |
//! | [`BTreeSet<K, A, C>`](BTreeSet) | Ordered set over the same tree. |
//! | [`Plain`] / [`Counted`] | Without / with subtree counts. [`Counted`] adds O(log n) `rank`, `nth`, `index_of`, `count_range`, `range_by_index` and `drain_range_by_index`. |
//! | [`InsertError`] | A refused insertion; hands the input back, converts into [`AllocError`]. |
//! | [`NodeUsage`] | Node counts, capacities and height, for memory accounting. |
//!
//! Nodes are sized to about 512 bytes. A tree that fits in one leaf uses a
//! smaller leaf from a short ladder of capacity tiers, so a 1-member set of
//! 32-byte keys holds a 48-byte block, not a full node. Ascending inserts
//! split append-style and fill leaves densely.
//!
//! # Fallibility model
//!
//! - **Insertion** (`insert`, `entry(..).or_insert*`, `try_extend`,
//!   `try_from_iter_in`, `try_clone`) returns `Result`. On `Err` the tree is
//!   exactly as before: nodes a split needs are allocated **before** the
//!   tree is touched. The error carries the rejected key and value.
//! - **Lookup and iteration** never allocate. **Removal** (`remove`,
//!   `pop_*`, `retain`, `drain_range`) never fails and never needs an
//!   allocation: it frees nodes, and when a single-leaf tree drops below a
//!   quarter of its leaf it makes one best-effort attempt to move to a
//!   smaller leaf tier, skipped without error if the allocator refuses.
//!   Dropping a tree only frees memory.
//! - **Re-keying** without a window of failure: [`BTreeMap::try_replace_key`]
//!   moves one entry and allocates only what the new position needs
//!   (usually nothing); [`BTreeMap::try_reserve_insert`] reserves the nodes
//!   of one insertion up front, after which removals plus one insertion
//!   cannot fail.
//! - **Bulk reservation** for all-or-nothing batches:
//!   [`BTreeMap::try_reserve`]`(n)` holds spare nodes in the tree so the next
//!   `n` insertions cannot fail for memory; [`BTreeMap::release_reserve`]
//!   returns them (design §14).
//! - **Panics** in `Ord`, `Drop` or user closures leave the tree valid and
//!   drop each element at most once; no memory is lost beyond what the
//!   panicking code itself held.
//!
//! What differs from `std::collections`:
//!
//! - `insert` returns `Result<_, InsertError<_>>`. The error hands the
//!   rejected key (and value) back, and converts into
//!   [`AllocError`] with `?`.
//! - The `entry` call itself never allocates; `or_insert*` / `or_default` /
//!   `VacantEntry::insert` do, fallibly.
//! - No `Clone`, `FromIterator` or `Extend` impls: `try_clone`,
//!   `try_from_iter_in` and `try_extend` instead.
//! - `range` and `drain_range` never panic: reversed bounds give an empty
//!   range.
//! - `drain_range` removes a key range; `try_reserve_insert` reserves the
//!   nodes of one insertion up front so a remove-then-insert cannot fail
//!   halfway.
//! - Constructors require the allocator to be
//!   [`MoveStable`](forge_alloc_core::MoveStable): the tree owns its allocator
//!   by value and is moved freely.
//! - An empty tree owns no node; the last removal frees the root.
//! - Borrowed data in keys or values must outlive the tree (stable Rust has
//!   no `#[may_dangle]`). Every element is dropped before the tree's
//!   allocator.
//! - The crate is `no_std`, so drop paths cannot ask whether the thread is
//!   already panicking. A removal-time shrink attempt (one allocation, which
//!   may be refused) can therefore run during unwinding; it never panics.
//!
//! ```
//! use forge_containers::{BTreeMap, BTreeSet};
//!
//! let mut m = BTreeMap::new();
//! assert_eq!(m.insert(2, "two")?, None);
//! assert_eq!(m.insert(1, "one")?, None);
//! assert_eq!(m.insert(2, "deux")?, Some("two"));
//! assert_eq!(m.first_key_value(), Some((&1, &"one")));
//! assert_eq!(m.remove(&1), Some("one"));
//! *m.entry(3).or_insert("trois")? = "drei";
//! assert_eq!(m.get(&3), Some(&"drei"));
//!
//! let mut s = BTreeSet::new();
//! assert!(s.insert(b"key".to_vec())?);
//! assert!(s.contains(&b"key"[..])); // lookup by a borrowed form
//! # Ok::<(), forge_containers::btree::AllocError>(())
//! ```
//!
//! # Allocators
//!
//! Any forge allocator that is [`MoveStable`](forge_alloc_core::MoveStable)
//! works; a refusal surfaces as an `Err`, never as an abort. A sorted set on
//! a size-class heap, with exact accounting of the bytes it holds:
//!
//! ```
//! use forge_alloc::{HeapPages, SpanHeap};
//! use forge_containers::btree::{BTreeSet, Counted};
//!
//! let pages = HeapPages::new();
//! let heap = SpanHeap::new(&pages);
//! let mut zset: BTreeSet<(u64, u64), _, Counted> = BTreeSet::new_in(heap.clone());
//! for member in 0..1000u64 {
//!     zset.insert((member % 97, member))?;
//! }
//! assert_eq!(zset.rank(&(10, 0)), 110); // scores 0..=9 hold 110 members
//! let held = zset.heap_bytes(|l| SpanHeap::<&HeapPages>::class_size(l).unwrap());
//! assert_eq!(held, heap.stats().in_use);
//! drop(zset);
//! assert_eq!(heap.stats().in_use, 0);
//! # Ok::<(), forge_containers::btree::AllocError>(())
//! ```

use core::fmt;

pub use forge_alloc_core::AllocError;

mod counted;
mod entry;
mod iter;
pub mod map;
mod node;
mod raw;
pub mod set;

#[cfg(doctest)]
mod compile_tests;
#[cfg(test)]
mod tests;

pub use entry::{Entry, OccupiedEntry, VacantEntry};
pub use map::{BTreeMap, NodeUsage};
pub use set::BTreeSet;

/// The default allocator: the global heap through the `allocator_api2`
/// bridge. A zero-sized type, so it adds nothing to a tree.
pub type Global = forge_alloc_core::Api2Compat<allocator_api2::alloc::Global>;

mod sealed {
    pub trait Sealed {}
}

/// Selects whether a tree maintains subtree counts (order statistics).
///
/// Sealed: [`Plain`] (the default) or [`Counted`].
pub trait Counting: sealed::Sealed {
    #[doc(hidden)]
    const COUNTED: bool;
}

/// A tree without subtree counts: no per-node cost. The default.
#[derive(Debug)]
pub enum Plain {}

impl sealed::Sealed for Plain {}
impl Counting for Plain {
    const COUNTED: bool = false;
}

/// A tree that keeps, in every internal node, the element count of the
/// subtree under each edge. Adds `rank`, `index_of`, `nth`, `nth_mut`,
/// `range_by_index`, `count_range` and `drain_range_by_index`, all
/// O(log n). Costs one word per edge in internal nodes and an O(height)
/// count walk per insertion or removal; [`Plain`] trees pay nothing.
///
/// ```
/// use forge_containers::btree::{BTreeMap, Counted, Global};
///
/// let mut m: BTreeMap<u32, &str, Global, Counted> = BTreeMap::default();
/// for (k, v) in [(10, "a"), (20, "b"), (30, "c")] {
///     m.insert(k, v)?;
/// }
/// assert_eq!(m.rank(&25), 2); // 10 and 20 are below 25
/// assert_eq!(m.nth(1), Some((&20, &"b")));
/// assert_eq!(m.count_range(15..=30), 2);
/// assert_eq!(m.count_range(30..15), 0); // reversed: empty, no panic
/// assert!(m.range_by_index(1..).map(|(k, _)| *k).eq([20, 30]));
/// # Ok::<(), forge_containers::btree::AllocError>(())
/// ```
#[derive(Debug)]
pub enum Counted {}

impl sealed::Sealed for Counted {}
impl Counting for Counted {
    const COUNTED: bool = true;
}

/// An insertion failed because the allocator refused memory. The tree is
/// unchanged; the rejected input is handed back.
///
/// `T` is `(K, V)` for map insertions, `K` for set insertions and for
/// `Entry::or_insert_with*` / `or_default` (whose value was never made).
/// Converts into [`AllocError`] so `?` works in functions returning it.
pub struct InsertError<T> {
    value: T,
}

impl<T> InsertError<T> {
    pub(crate) fn new(value: T) -> Self {
        Self { value }
    }

    /// The input that was not inserted.
    pub fn into_inner(self) -> T {
        self.value
    }

    /// A reference to the input that was not inserted.
    pub fn value(&self) -> &T {
        &self.value
    }
}

impl<T> From<InsertError<T>> for AllocError {
    fn from(_: InsertError<T>) -> Self {
        AllocError
    }
}

impl<T: PartialEq> PartialEq for InsertError<T> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<T: Eq> Eq for InsertError<T> {}

impl<T> fmt::Debug for InsertError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InsertError").finish_non_exhaustive()
    }
}

impl<T> fmt::Display for InsertError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("memory allocation failed")
    }
}

impl<T> core::error::Error for InsertError<T> {}
