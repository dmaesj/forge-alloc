//! Foundation traits.
//!
//! These traits define the contracts that all backing primitives, layout
//! primitives, and hardening wrappers compose against. They are intentionally
//! small — each captures one structural property.

mod alloc_fault_policy;
mod allocator;
mod api2_compat;
mod fixed_range;
mod freelist_protection;
mod move_stable;
mod non_zero_layout;
mod os_backed;
mod page_source;

pub use alloc_fault_policy::{
    AllocFaultPolicy, AlwaysFail, FailAfter, FailEveryNth, FailOnSize, NeverFail,
};
pub use allocator::{Allocator, Deallocator};
pub use api2_compat::Api2Compat;
pub use fixed_range::FixedRange;
pub use freelist_protection::{FreelistCorruption, FreelistProtection, NoProtection};
pub use move_stable::MoveStable;
pub use non_zero_layout::{AllocError, LayoutError, NonZeroLayout, StdCompat};
pub use os_backed::{OsBacked, ProtectFlags};
pub use page_source::{PageHint, PageSource};

#[cfg(feature = "siphasher")]
pub use freelist_protection::SipHashMAC;

#[cfg(all(target_arch = "aarch64", feature = "pac-stub"))]
#[allow(deprecated)] // re-exporting the deprecated PacMAC stub is intentional
pub use freelist_protection::PacMAC;
