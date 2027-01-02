//! Helpers shared by the invariant-checking fuzz targets (included with
//! `#[path = "common.rs"] mod common;`; not a target itself).
#![allow(dead_code)]

use core::ptr::NonNull;
use std::cell::Cell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Once;

/// The tag pattern: a 64-bit little-endian word stream relative to the
/// block start, word `w` of block `id` being a bijective mix of
/// `(id << 32) | w`. Each (block, offset) pair has its own value and every
/// byte depends on both, so an overlap, a stray write (of any byte value),
/// a shifted copy or a copy from the wrong block all show up.
#[inline]
fn word(id: u32, w: usize) -> u64 {
    // Multiplication by an odd constant and xor-shift are both bijective.
    let mut x = (u64::from(id) << 32) | (w as u64 & 0xFFFF_FFFF);
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    x.wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

/// Fill `[p, p + len)` with block `id`'s pattern.
///
/// # Safety
/// `p` is valid for writes of `len` bytes.
pub unsafe fn fill(p: NonNull<u8>, len: usize, id: u32) {
    let p = p.as_ptr();
    let words = len / 8;
    for w in 0..words {
        unsafe { p.add(w * 8).cast::<u64>().write_unaligned(word(id, w).to_le()) };
    }
    let tail = word(id, words).to_le_bytes();
    for (i, b) in tail.iter().enumerate().take(len % 8) {
        unsafe { p.add(words * 8 + i).write(*b) };
    }
}

/// Check `[p, p + len)` still holds block `id`'s pattern; panic with the
/// first bad offset otherwise.
///
/// # Safety
/// `p` is valid for reads of `len` bytes.
pub unsafe fn verify(p: NonNull<u8>, len: usize, id: u32, what: &str) {
    let base = p.as_ptr();
    let words = len / 8;
    for w in 0..words {
        let got = unsafe { base.add(w * 8).cast::<u64>().read_unaligned() };
        let want = word(id, w).to_le();
        if got != want {
            panic!(
                "{what}: block {id} at {base:p} (len {len}) corrupted at word {w}: \
                 got {:#018x}, want {:#018x}",
                u64::from_le(got),
                u64::from_le(want)
            );
        }
    }
    let tail = word(id, words).to_le_bytes();
    for (i, want) in tail.iter().enumerate().take(len % 8) {
        let got = unsafe { base.add(words * 8 + i).read() };
        if got != *want {
            panic!(
                "{what}: block {id} at {base:p} (len {len}) corrupted at byte {}: \
                 got {got:#04x}, want {want:#04x}",
                words * 8 + i
            );
        }
    }
}

thread_local! {
    static CATCHING: Cell<bool> = const { Cell::new(false) };
}
static HOOK: Once = Once::new();

/// Run `f`, catching a panic and returning its message. While `f` runs the
/// panic hook stays quiet; outside it the previous hook (libFuzzer's, which
/// aborts) runs as usual, so every other panic is still a crash.
pub fn catch<R>(f: impl FnOnce() -> R) -> Result<R, String> {
    HOOK.call_once(|| {
        let prev = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            if CATCHING.with(Cell::get) {
                return;
            }
            prev(info);
        }));
    });
    let was = CATCHING.with(|c| c.replace(true));
    let r = panic::catch_unwind(AssertUnwindSafe(f));
    CATCHING.with(|c| c.set(was));
    r.map_err(|e| {
        if let Some(s) = e.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = e.downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".to_string()
        }
    })
}

/// Half-open intervals `[a, a + la)` and `[b, b + lb)` intersect.
pub fn overlaps(a: usize, la: usize, b: usize, lb: usize) -> bool {
    a < b + lb && b < a + la
}
