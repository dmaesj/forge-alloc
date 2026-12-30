//! # forge-alloc-core
//!
//! Core trait contracts and primitive layout type for the `forge-alloc`
//! family of composable allocator crates.
//!
//! Defines the foundation that the higher layers depend on:
//!
//! - [`Allocator`] / [`Deallocator`] — the split allocation trait
//! - [`NonZeroLayout`] — non-zero-size, power-of-two-align layout contract
//! - [`StdCompat`] — bridge to [`allocator_api2::alloc::Allocator`]
//! - [`MoveStable`] — marker for allocators whose memory is not stored inline
//!   (required by [`StdCompat`])
//! - [`OsBacked`] / [`FixedRange`] — structural traits for backings and ranges
//! - [`FreelistProtection`] (+ [`NoProtection`], optional `SipHashMAC` / `PacMAC`)
//! - [`AllocFaultPolicy`] — the OOM fault-injection seam for the
//!   `hardening` `Faulty` wrapper (+ built-in policies)
//! - [`CachePadded`] — target-aware cache-line alignment wrapper for
//!   contended atomics
//!
//! Higher layers (the `backing`, `layout`, `hardening` modules) consume these
//! traits to produce primitive types; the `forge-alloc` crate re-exports
//! everything for convenience.
//!
//! # `testing` module
//!
//! Conformance helpers ([`testing::assert_fixed_range_invariants`],
//! [`testing::assert_allocator_basic_round_trip`], etc.) live under
//! [`testing`] for downstream crates that implement [`FixedRange`] or
//! [`Allocator`] and want a ready-made trait-contract validator in
//! their `#[test]` suite.

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

extern crate alloc;

pub mod cache_padded;
pub mod testing;
pub mod traits;

pub use cache_padded::{CachePadded, CACHE_LINE};

pub use traits::{
    AllocError, AllocFaultPolicy, Allocator, AlwaysFail, Api2Compat, Deallocator, FailAfter,
    FailEveryNth, FailOnSize, FixedRange, FreelistCorruption, FreelistProtection, MoveStable,
    NeverFail, NoProtection, NonZeroLayout, OsBacked, PageHint, PageSource, ProtectFlags,
    StdCompat,
};

#[cfg(feature = "siphasher")]
pub use traits::SipHashMAC;

#[cfg(all(target_arch = "aarch64", feature = "pac-stub"))]
#[allow(deprecated)] // re-exporting the deprecated PacMAC stub is intentional
pub use traits::PacMAC;
