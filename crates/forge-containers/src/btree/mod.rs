//! Fallible, allocator-parametric ordered map and set.
//!
//! [`BTreeMap`] and [`BTreeSet`] are B-trees whose nodes come from a forge
//! [`Allocator`](forge_alloc_core::Allocator) stored in the tree. Every
//! operation that can allocate is fallible and leaves the tree **unchanged**
//! when the allocator refuses; removal never requires an allocation. Design:
//! `docs/design/BTREE.md`.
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
