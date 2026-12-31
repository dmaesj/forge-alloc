//! Benchmark scaffolding for the forge-alloc family.
//!
//! This crate exists only to host `[[bench]]` targets — all the actual
//! benchmark code lives under `benches/`. The lib.rs is intentionally empty
//! so Cargo can resolve the bench target without compiling unrelated code.

// `forge-alloc` is a normal dependency (not a dev-dependency) only so the
// `siphasher` feature can forward to it; the benches use it, the lib does not.
use forge_alloc as _;
