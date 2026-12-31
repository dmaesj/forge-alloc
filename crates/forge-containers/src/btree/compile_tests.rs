//! Compile-time tests (design §7.2, §7.3), run as doctests. Each
//! `compile_fail` block has a passing twin so it fails for the stated
//! reason only.
//!
//! **dropck**: without `#[may_dangle]`, borrowed data in keys must outlive
//! the map.
//!
//! ```
//! use forge_containers::BTreeMap;
//! let s = String::from("k");
//! let mut m = BTreeMap::new();
//! m.insert(&s, 1).unwrap();
//! ```
//!
//! ```compile_fail,E0597
//! use forge_containers::BTreeMap;
//! let mut m = BTreeMap::new();
//! let s = String::from("k");
//! m.insert(&s, 1).unwrap();
//! ```
//!
//! **Variance**: `IterMut`, `ValuesMut`, `Entry`, `DrainRange` and
//! `ReservedInsert` are invariant in `V`.
//!
//! ```
//! use forge_containers::btree::map::Iter;
//! fn f<'a, 'b>(i: Iter<'a, u8, &'static str>) -> Iter<'a, u8, &'b str> { i }
//! ```
//!
//! The same signatures without the lifetime change compile (so the
//! failures below are variance, not paths):
//!
//! ```
//! use forge_containers::btree::map::{DrainRange, IterMut, ReservedInsert, ValuesMut};
//! use forge_containers::btree::{Entry, Global, Plain};
//! fn a<'a>(i: IterMut<'a, u8, &'static str>) -> IterMut<'a, u8, &'static str> { i }
//! fn b<'a>(i: ValuesMut<'a, u8, &'static str>) -> ValuesMut<'a, u8, &'static str> { i }
//! fn c<'a>(e: Entry<'a, u8, &'static str, Global, Plain>) -> Entry<'a, u8, &'static str, Global, Plain> { e }
//! fn d<'a>(d: DrainRange<'a, u8, &'static str>) -> DrainRange<'a, u8, &'static str> { d }
//! fn e<'a>(r: ReservedInsert<'a, u8, &'static str>) -> ReservedInsert<'a, u8, &'static str> { r }
//! fn send<T: Send>() {}
//! fn sync<T: Sync>() {}
//! send::<forge_containers::btree::map::Iter<'static, u8, u8>>();
//! send::<forge_containers::btree::map::IntoIter<u8, u8>>();
//! send::<forge_containers::btree::Entry<'static, u8, u8, Global, Plain>>();
//! sync::<forge_containers::btree::map::IterMut<'static, u8, u8>>();
//! ```
//!
//! ```compile_fail
//! use forge_containers::btree::map::IterMut;
//! fn f<'a, 'b>(i: IterMut<'a, u8, &'static str>) -> IterMut<'a, u8, &'b str> { i }
//! ```
//!
//! ```compile_fail
//! use forge_containers::btree::map::ValuesMut;
//! fn f<'a, 'b>(i: ValuesMut<'a, u8, &'static str>) -> ValuesMut<'a, u8, &'b str> { i }
//! ```
//!
//! ```compile_fail
//! use forge_containers::btree::{Entry, Global, Plain};
//! fn f<'a, 'b>(e: Entry<'a, u8, &'static str, Global, Plain>) -> Entry<'a, u8, &'b str, Global, Plain> { e }
//! ```
//!
//! ```compile_fail
//! use forge_containers::btree::map::DrainRange;
//! fn f<'a, 'b>(d: DrainRange<'a, u8, &'static str>) -> DrainRange<'a, u8, &'b str> { d }
//! ```
//!
//! ```compile_fail
//! use forge_containers::btree::map::ReservedInsert;
//! fn f<'a, 'b>(r: ReservedInsert<'a, u8, &'static str>) -> ReservedInsert<'a, u8, &'b str> { r }
//! ```
//!
//! **Auto traits** follow std: shared iterators need `Sync` elements to be
//! `Send`; owning ones need `Send` elements.
//!
//! ```
//! fn send<T: Send>() {}
//! send::<forge_containers::btree::map::Iter<'static, u8, u8>>();
//! send::<forge_containers::btree::map::IntoIter<u8, u8>>();
//! ```
//!
//! ```compile_fail,E0277
//! fn send<T: Send>() {}
//! send::<forge_containers::btree::map::Iter<'static, u8, core::cell::Cell<u8>>>();
//! ```
//!
//! ```compile_fail,E0277
//! fn send<T: Send>() {}
//! send::<forge_containers::btree::map::IntoIter<u8, std::rc::Rc<u8>>>();
//! ```
//!
//! ```compile_fail,E0277
//! fn send<T: Send>() {}
//! send::<forge_containers::btree::Entry<'static, std::rc::Rc<u8>, u8, forge_containers::btree::Global, forge_containers::btree::Plain>>();
//! ```
//!
//! ```compile_fail,E0277
//! fn sync<T: Sync>() {}
//! sync::<forge_containers::btree::map::IterMut<'static, u8, core::cell::Cell<u8>>>();
//! ```
