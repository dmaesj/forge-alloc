//! Size classes (design §3): the class table, the run size per class, the
//! object capacity per run, and the request → class lookup.
//!
//! Every table is built by a `const fn` at compile time; a construction
//! error (a class with no valid run size, say) is a compile error.

use super::segment::SPAN;

/// Number of size classes.
pub(crate) const NUM_CLASSES: usize = 60;

/// Largest request served from a size class (1 MiB). Larger requests are
/// the LARGE path (design §3.4).
pub(crate) const MAX_SMALL: usize = 1 << 20;

/// Every class is a multiple of this, so every object is at least this
/// aligned.
pub(crate) const MIN_ALIGN: usize = 16;

/// Largest run, in spans.
pub(crate) const MAX_RUN_SPANS: usize = 16;

/// Most objects one run may hold ([`object_index`]'s reciprocal multiply is
/// exact up to this many; the in-object free-list links were `u16` object
/// indices until 0.4.2).
pub(crate) const MAX_OBJECTS: usize = 4096;

/// Classes up to and including 1024 B.
const SMALL_CLASSES: usize = 20;

const SMALL: [u32; SMALL_CLASSES] = [
    16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024,
];

/// Class sizes in bytes: the 20 classes up to 1 KiB, then
/// `2^n · {1.25, 1.5, 1.75, 2}` for `n = 10..=19`.
pub(crate) const CLASS_SIZE: [u32; NUM_CLASSES] = build_sizes();

/// Spans per run for each class (design §3.1).
pub(crate) const RUN_SPANS: [u8; NUM_CLASSES] = build_run_spans();

/// Objects per run for each class.
pub(crate) const CAPACITY: [u32; NUM_CLASSES] = build_capacity();

/// `ceil(2^32 / class)`: turns "byte offset in the run" into "object index"
/// with a multiply and a shift instead of a division (see [`object_index`]).
pub(crate) const RECIP: [u32; NUM_CLASSES] = build_recip();

/// Natural alignment of each class: `min(largest power of two dividing the
/// class, SPAN)`. Runs start on a `SPAN` boundary, so object `i` at
/// `run + i·class` has at least this alignment.
pub(crate) const NATURAL_ALIGN: [u32; NUM_CLASSES] = build_natural_align();

/// `(size - 1) >> 4` → class, for `size` in `1..=1024`.
const SMALL_LOOKUP: [u8; 64] = build_small_lookup();

/// Alignments with an `ALIGN_UP` column: `2^5 ..= 2^16` (`MIN_ALIGN`
/// already holds for every class, and `SPAN` is the largest).
const ALIGN_COLS: usize = 12;
const _: () = assert!(1 << (5 + ALIGN_COLS - 1) == SPAN);

/// `ALIGN_UP[c][log2(align) - 5]`: the first class `>= c` whose natural
/// alignment is at least `align` (design §3.2).
const ALIGN_UP: [[u8; ALIGN_COLS]; NUM_CLASSES] = build_align_up();

/// Every class the lookup tables can return is in range; `class_index`
/// relies on this to drop the bounds checks of the per-class tables.
const _: () = {
    let mut i = 0;
    while i < SMALL_LOOKUP.len() {
        assert!((SMALL_LOOKUP[i] as usize) < NUM_CLASSES);
        i += 1;
    }
    let mut c = 0;
    while c < NUM_CLASSES {
        let mut col = 0;
        while col < ALIGN_COLS {
            assert!((ALIGN_UP[c][col] as usize) < NUM_CLASSES);
            col += 1;
        }
        c += 1;
    }
    // The computed branch: `size - 1 < MAX_SMALL`, so `n <= log2(MAX_SMALL)
    // - 1`; quarter step <= 3. Derived from `MAX_SMALL` rather than a
    // literal, so raising it without adding classes fails to compile here
    // instead of making the `assert_unchecked` in `class_index` UB.
    assert!(MAX_SMALL.is_power_of_two());
    let n_max = MAX_SMALL.trailing_zeros() as usize - 1;
    assert!(SMALL_CLASSES + (n_max - 10) * 4 + 3 < NUM_CLASSES);
};

const fn build_sizes() -> [u32; NUM_CLASSES] {
    let mut t = [0u32; NUM_CLASSES];
    let mut i = 0;
    while i < SMALL_CLASSES {
        t[i] = SMALL[i];
        i += 1;
    }
    let mut n = 10;
    while n < 20 {
        let mut m = 0;
        while m < 4 {
            t[SMALL_CLASSES + (n - 10) * 4 + m] = (1u32 << n) + (m as u32 + 1) * (1u32 << (n - 2));
            m += 1;
        }
        n += 1;
    }
    t
}

/// Smallest `k ∈ 1..=16` with tail waste `(k·SPAN) mod class <= (k·SPAN)/8`
/// and at most `MAX_OBJECTS` objects.
const fn run_spans_for(class: usize) -> usize {
    let mut k = 1;
    while k <= MAX_RUN_SPANS {
        let bytes = k * SPAN;
        if bytes >= class && bytes % class <= bytes / 8 && bytes / class <= MAX_OBJECTS {
            return k;
        }
        k += 1;
    }
    panic!("SpanHeap: a size class has no valid run size");
}

const fn build_run_spans() -> [u8; NUM_CLASSES] {
    let mut t = [0u8; NUM_CLASSES];
    let mut c = 0;
    while c < NUM_CLASSES {
        t[c] = run_spans_for(CLASS_SIZE[c] as usize) as u8;
        c += 1;
    }
    t
}

const fn build_capacity() -> [u32; NUM_CLASSES] {
    let mut t = [0u32; NUM_CLASSES];
    let mut c = 0;
    while c < NUM_CLASSES {
        t[c] = (RUN_SPANS[c] as usize * SPAN / CLASS_SIZE[c] as usize) as u32;
        c += 1;
    }
    t
}

const fn build_recip() -> [u32; NUM_CLASSES] {
    let mut t = [0u32; NUM_CLASSES];
    let mut c = 0;
    while c < NUM_CLASSES {
        let d = CLASS_SIZE[c] as u64;
        t[c] = (1u64 << 32).div_ceil(d) as u32;
        c += 1;
    }
    t
}

const fn build_natural_align() -> [u32; NUM_CLASSES] {
    let mut t = [0u32; NUM_CLASSES];
    let mut c = 0;
    while c < NUM_CLASSES {
        let low = 1u32 << CLASS_SIZE[c].trailing_zeros();
        t[c] = if low < SPAN as u32 { low } else { SPAN as u32 };
        c += 1;
    }
    t
}

const fn build_small_lookup() -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut i = 0;
    let mut c = 0;
    while i < 64 {
        // Largest size mapped to entry `i` is `16 * (i + 1)`.
        while (CLASS_SIZE[c] as usize) < 16 * (i + 1) {
            c += 1;
        }
        t[i] = c as u8;
        i += 1;
    }
    t
}

const fn build_align_up() -> [[u8; ALIGN_COLS]; NUM_CLASSES] {
    let mut t = [[0u8; ALIGN_COLS]; NUM_CLASSES];
    let mut c = 0;
    while c < NUM_CLASSES {
        let mut col = 0;
        while col < ALIGN_COLS {
            let align = 1u32 << (5 + col);
            let mut d = c;
            // Terminates: the 1 MiB class has natural alignment SPAN.
            while NATURAL_ALIGN[d] < align {
                d += 1;
            }
            t[c][col] = d as u8;
            col += 1;
        }
        c += 1;
    }
    t
}

/// The class for a request of `size` bytes aligned to `align`, or `None`
/// if no class serves it (`size > 1 MiB` or `align > SPAN`: the LARGE
/// path, design §3.4).
///
/// `size` must be non-zero and `align` a power of two.
#[inline(always)]
pub(crate) fn class_index(size: usize, align: usize) -> Option<usize> {
    debug_assert!(size > 0 && align.is_power_of_two());
    let c = if size <= 1024 {
        SMALL_LOOKUP[(size - 1) >> 4] as usize
    } else if size <= MAX_SMALL {
        // `s` in 1024..2^20, so `n` in 10..=19: two mantissa bits below
        // the leading one pick the quarter step.
        let s = size - 1;
        let n = (usize::BITS - 1 - s.leading_zeros()) as usize;
        SMALL_CLASSES + (n - 10) * 4 + ((s >> (n - 2)) & 3)
    } else {
        return None;
    };
    // SAFETY: see the same assertion below (the `ALIGN_UP` row index).
    unsafe { core::hint::assert_unchecked(c < NUM_CLASSES) };
    let c = if align <= MIN_ALIGN {
        c
    } else if align <= SPAN {
        ALIGN_UP[c][align.trailing_zeros() as usize - 5] as usize
    } else {
        return None;
    };
    // SAFETY: every value either lookup table holds, and the largest the
    // computed branch can give (size <= MAX_SMALL), is below
    // NUM_CLASSES (checked at compile time above). Lets the callers index
    // `[_; NUM_CLASSES]` tables without a bounds check.
    unsafe { core::hint::assert_unchecked(c < NUM_CLASSES) };
    Some(c)
}

/// Index of the object at byte offset `off` of a class-`c` run. Exact for
/// every offset that is a multiple of the class: with `r = ceil(2^32/d)`,
/// `q·d·r / 2^32 = q + q·e/2^32` where `e = r·d - 2^32 < d`, and
/// `q·e < 4096 · 2^20 = 2^32`.
#[inline(always)]
pub(crate) fn object_index(off: usize, c: usize) -> usize {
    let i = ((off as u64 * RECIP[c] as u64) >> 32) as usize;
    debug_assert_eq!(i, off / CLASS_SIZE[c] as usize);
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixty_increasing_classes_multiple_of_16() {
        assert_eq!(CLASS_SIZE.len(), 60);
        for w in CLASS_SIZE.windows(2) {
            assert!(w[0] < w[1]);
        }
        for &s in &CLASS_SIZE {
            assert_eq!(s % 16, 0);
        }
        assert_eq!(CLASS_SIZE[0], 16);
        assert_eq!(CLASS_SIZE[59] as usize, MAX_SMALL);
    }

    #[test]
    fn every_power_of_two_is_exact() {
        let mut p = 16usize;
        while p <= MAX_SMALL {
            let c = class_index(p, 1).unwrap();
            assert_eq!(CLASS_SIZE[c] as usize, p, "2^{}", p.trailing_zeros());
            p <<= 1;
        }
    }

    /// Worst-case internal waste `(class - smallest request) / class`, for
    /// the smallest request mapping to each class: < 50% for the 16 B
    /// steps at the bottom, < 25% from 64 B, < 20% from 80 B. (Four steps
    /// per doubling bound the waste by 20%, not the 12.5% the design's §3
    /// prose says; 12.5% is the run *tail* waste bound, checked in
    /// `run_table`.)
    #[test]
    fn internal_waste_bounds() {
        for c in 1..NUM_CLASSES {
            let lo = CLASS_SIZE[c - 1] as usize + 1;
            let hi = CLASS_SIZE[c] as usize;
            let waste = (hi - lo) * 100;
            assert!(waste < 50 * hi, "class {hi}");
            if hi >= 64 {
                assert!(waste < 25 * hi, "class {hi}");
            }
            if hi >= 80 {
                assert!(waste < 20 * hi, "class {hi}");
            }
        }
    }

    #[test]
    fn run_table() {
        for c in 0..NUM_CLASSES {
            let d = CLASS_SIZE[c] as usize;
            let k = RUN_SPANS[c] as usize;
            let bytes = k * SPAN;
            assert!((1..=MAX_RUN_SPANS).contains(&k));
            assert!(bytes % d <= bytes / 8, "class {d}: tail waste");
            let n = CAPACITY[c] as usize;
            assert_eq!(n, bytes / d);
            assert!((1..=MAX_OBJECTS).contains(&n));
            // Smallest such k.
            for j in 1..k {
                let b = j * SPAN;
                assert!(
                    b < d || b % d > b / 8 || b / d > MAX_OBJECTS,
                    "class {d}: k={j} fits"
                );
            }
        }
        // The design (§3.1) gives 40 KiB → k = 5 as an example, but its own
        // rule picks k = 2: 128 KiB holds 3 objects with 8 KiB (6.25%) tail.
        let c40k = class_index(40 << 10, 1).unwrap();
        assert_eq!(CLASS_SIZE[c40k], 40 << 10);
        assert_eq!((RUN_SPANS[c40k], CAPACITY[c40k]), (2, 3));
        let c1m = class_index(1 << 20, 1).unwrap();
        assert_eq!((RUN_SPANS[c1m], CAPACITY[c1m]), (16, 1));
        assert_eq!(CAPACITY[0], 4096);
    }

    /// The lookup gives the smallest class `>= size` (alignment ≤ 16).
    #[test]
    fn lookup_is_smallest_fitting_class() {
        let reference = |size: usize| CLASS_SIZE.iter().position(|&s| s as usize >= size);
        let mut sizes: alloc::vec::Vec<usize> = (1..=4096).collect();
        for &s in &CLASS_SIZE {
            let s = s as usize;
            sizes.extend([s - 1, s, s + 1]);
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..if cfg!(miri) { 200 } else { 20_000 } {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            sizes.push(1 + (x % (MAX_SMALL as u64 + 64)) as usize);
        }
        for size in sizes {
            assert_eq!(class_index(size, 1), reference(size), "size {size}");
            assert_eq!(class_index(size, 16), reference(size), "size {size}");
        }
    }

    /// For every class × alignment up to SPAN, the chosen class fits the
    /// size, has the alignment, and is the smallest such class.
    #[test]
    fn alignment_selection() {
        for &size in &CLASS_SIZE {
            let size = size as usize;
            for size in [size, size - 15] {
                let mut align = 1;
                while align <= SPAN {
                    let got = class_index(size, align).unwrap();
                    let want = (0..NUM_CLASSES)
                        .find(|&d| {
                            CLASS_SIZE[d] as usize >= size && NATURAL_ALIGN[d] as usize >= align
                        })
                        .unwrap();
                    assert_eq!(got, want, "size {size} align {align}");
                    assert_eq!(CLASS_SIZE[got] as usize % align, 0);
                    align <<= 1;
                }
                assert_eq!(class_index(size, SPAN * 2), None);
            }
        }
        assert_eq!(class_index(MAX_SMALL + 1, 1), None);
    }

    #[test]
    fn natural_alignment_holds_for_every_object() {
        for c in 0..NUM_CLASSES {
            let d = CLASS_SIZE[c] as usize;
            let a = NATURAL_ALIGN[c] as usize;
            for i in 0..CAPACITY[c] as usize {
                // Run base is SPAN-aligned.
                assert_eq!((i * d) % a, 0);
            }
        }
    }

    #[test]
    fn object_index_is_exact() {
        for c in 0..NUM_CLASSES {
            let d = CLASS_SIZE[c] as usize;
            for i in 0..CAPACITY[c] as usize {
                assert_eq!(object_index(i * d, c), i);
            }
        }
    }
}
