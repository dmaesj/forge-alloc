//! Segments and spans (design §2): the in-memory layout of a segment's
//! header, and the pointer arithmetic from an object to its segment, span
//! and run.
//!
//! A segment is a `SEG`-aligned reservation of `SEG` bytes split into 64
//! spans of `SPAN` bytes. Span 0 holds the [`SegmentHeader`] (only its
//! first `round_up(size_of::<SegmentHeader>(), page)` bytes are ever
//! committed); spans 1..=63 hold runs.
//!
//! A LARGE block (design §3.4) is its own `SEG`-aligned reservation, also
//! headed by a [`SegmentHeader`] (magic [`MAGIC_LARGE`]), so the same
//! `ptr & !(SEG - 1)` reaches it from the object pointer.
//!
//! Every header access goes through raw place expressions
//! (`(*seg).field`), never through a `&`/`&mut SegmentHeader`, so no
//! reference ever covers memory that a concurrent raw pointer also uses.

use core::mem::size_of;
use core::ptr::{addr_of_mut, NonNull};

/// Segment size and alignment (4 MiB).
pub(crate) const SEG: usize = 1 << SEG_SHIFT;
pub(crate) const SEG_SHIFT: u32 = 22;
/// Span size (64 KiB): the commit / decommit unit and the run granule.
pub(crate) const SPAN: usize = 1 << SPAN_SHIFT;
pub(crate) const SPAN_SHIFT: u32 = 16;
/// Spans per segment.
pub(crate) const SPANS: usize = SEG / SPAN;
const _: () = assert!(SPANS == 64);

/// Bits of the data spans (1..=63) in a span bitmap.
pub(crate) const DATA_MASK: u64 = !1;

/// `SegmentHeader::magic` of a small/medium segment.
pub(crate) const MAGIC_SEGMENT: u32 = 0x5350_4E31; // "SPN1"

/// `SegmentHeader::magic` of a LARGE block's reservation.
pub(crate) const MAGIC_LARGE: u32 = 0x5350_4E4C; // "SPNL"

/// `SpanMeta::class` of a span that is not part of a run.
pub(crate) const FREE_CLASS: u8 = 0xFF;

/// `SpanMeta::class` of every span entry in a LARGE header: no size class
/// matches it, so a free of a LARGE block with a small-class layout fails
/// the free path's class check (design §4.4).
pub(crate) const LARGE_CLASS: u8 = 0xFE;

/// LARGE in-use granule: a LARGE block counts `round_up(size, 4096)` in
/// `in_use` (a fixed constant, not the page size, so the counter does not
/// depend on the platform; design §5).
pub(crate) const LARGE_GRAIN: usize = 4096;

/// Per-span metadata. Only a run's head span carries the run fields; a
/// continuation span carries `head_offset` (and `idx`); a free span
/// carries `idx` and, while queued in the retire FIFO, the links.
///
/// The `next` / `prev` links serve two lists that never overlap: a run
/// head with a free object sits in its class's non-full list; a free span
/// sits in the retire FIFO. A cached empty run is on no list, or stays the
/// tail of its class's non-full list (cached in place, design §10 note 30).
#[repr(C, align(32))]
pub(crate) struct SpanMeta {
    /// Class index of the run ([`FREE_CLASS`] for a free span).
    pub class: u8,
    /// `idx - head idx` for a continuation span; 0 for a head or free span.
    pub head_offset: u8,
    /// Spans in the run (head only).
    pub run_spans: u8,
    /// This span's index in its segment (fixed at segment creation).
    pub idx: u8,
    /// Objects allocated (head only).
    ///
    /// `live`, `bump` and `free_head` are `u32` (`live` and `bump` never
    /// exceed [`MAX_OBJECTS`](super::class::MAX_OBJECTS), `free_head` is
    /// below `SEG`) so each has its own aligned 4-byte slot. As `u16`s
    /// next to each other, the allocation path stored `bump` with a 2-byte
    /// store and LLVM then loaded `live`
    /// with a 4-byte load covering it, which cannot be store-forwarded and
    /// stalled every carve from a fresh run (~16 ns per cycle in the
    /// transient-object case, design §11).
    pub live: u32,
    /// Objects ever carved (lazy carving; head only). A cached empty run
    /// (its `class` is then [`FREE_CLASS`], so a free into it fails the
    /// free path's class check) is reset: `bump` and `free_head` are 0.
    pub bump: u32,
    /// Offset from the segment base of the first free object, 0 = none
    /// (no object starts at offset 0: span 0 is the header; head only).
    /// Each free object's first 4 bytes hold the next link the same way.
    /// An offset rather than an object index, so the allocation path
    /// reaches the object with an add, not a multiply by the class size
    /// plus the run base (design §12).
    pub free_head: u32,
    pub next: Option<NonNull<SpanMeta>>,
    pub prev: Option<NonNull<SpanMeta>>,
}
const _: () = assert!(size_of::<SpanMeta>() == 32);

/// Header at the base of every segment, inside span 0, and of every LARGE
/// reservation.
#[repr(C)]
pub(crate) struct SegmentHeader {
    /// [`MAGIC_SEGMENT`] or [`MAGIC_LARGE`]. A small free checks it in
    /// debug builds; a LARGE free checks it in every build.
    pub magic: u32,
    /// All data spans free and decommitted (design §4.2). Segments only.
    pub empty: bool,
    /// LARGE only: the block was freed but the source refused to release
    /// its reservation (retried by `trim` and on drop).
    pub large_freed: bool,
    /// The owning `HeapInner<P>` (type-erased; it lives in an `Rc` and
    /// never moves).
    pub heap: *const (),
    /// The owning heap's [`id`](super::SpanHeap::id).
    pub heap_id: u64,
    /// Segments only: creation sequence number, unique in the heap and
    /// increasing in creation order. The segment table is sorted by it, so
    /// a binary search finds the segment's entry, and releasing a segment
    /// rewrites no other header. 0 in a LARGE header.
    pub seq: u64,
    /// Bit `i`: span `i` is not part of a run.
    pub free_spans: u64,
    /// Bit `i`: span `i` is free *and* committed.
    pub committed_free: u64,
    /// Bit `i`: span `i` is queued in the heap's retire FIFO (a subset of
    /// `committed_free`; the rest of `committed_free` was committed ahead
    /// of need, design §4.1, or had its decommit refused).
    pub queued: u64,
    /// LARGE only: bytes of the reservation (header and object, all
    /// committed).
    pub large_len: usize,
    /// LARGE only: the block's in-use size, `round_up(size, LARGE_GRAIN)`.
    pub large_size: usize,
    /// LARGE only: this reservation's index in the heap's LARGE table
    /// (which swap-removes, so it changes for at most one other header).
    pub large_slot: u32,
    /// Span metadata. In a LARGE header every entry is a [`LARGE_CLASS`]
    /// marker.
    pub span: [SpanMeta; SPANS],
}
const _: () = assert!(size_of::<SegmentHeader>() <= 4096);
const _: () = assert!(size_of::<SegmentHeader>() <= SPAN);
/// The segment containing `p` (any pointer into a segment, including into
/// its header), keeping `p`'s provenance.
#[inline(always)]
pub(crate) fn seg_of<T>(p: *mut T) -> *mut SegmentHeader {
    p.cast::<u8>().map_addr(|a| a & !(SEG - 1)).cast()
}

/// Metadata of span `i` of `seg`.
///
/// # Safety
///
/// `seg` points to a live segment header and `i < SPANS`.
#[inline(always)]
pub(crate) unsafe fn meta(seg: *mut SegmentHeader, i: usize) -> *mut SpanMeta {
    debug_assert!(i < SPANS);
    // SAFETY: in bounds of the header's `span` array (caller).
    unsafe { addr_of_mut!((*seg).span).cast::<SpanMeta>().add(i) }
}

/// First byte of span `i` of `seg`.
///
/// # Safety
///
/// `seg` points to a live segment and `i < SPANS`.
#[inline(always)]
pub(crate) unsafe fn span_base(seg: *mut SegmentHeader, i: usize) -> *mut u8 {
    debug_assert!(i < SPANS);
    // SAFETY: inside the `SEG`-byte reservation (caller).
    unsafe { seg.cast::<u8>().add(i << SPAN_SHIFT) }
}

/// First byte of the run whose head span is `m`.
///
/// # Safety
///
/// `m` points to a span's metadata in a live segment header.
#[inline(always)]
pub(crate) unsafe fn run_base(m: *mut SpanMeta) -> *mut u8 {
    // SAFETY: `idx < SPANS` is fixed at segment creation.
    unsafe { span_base(seg_of(m), (*m).idx as usize) }
}

/// Bits `lo .. lo + n` (`lo + n <= 64`, `n < 64`; empty if `n == 0`, even
/// at `lo == 64`).
#[inline]
pub(crate) fn range_mask(lo: usize, n: usize) -> u64 {
    debug_assert!(lo + n <= SPANS && n < SPANS);
    ((1u64 << n) - 1).checked_shl(lo as u32).unwrap_or(0)
}

/// Lowest `j` such that bits `j .. j + k` of `mask` are all set.
#[inline]
pub(crate) fn first_fit(mask: u64, k: usize) -> Option<usize> {
    debug_assert!((1..SPANS).contains(&k));
    // After step `i`, bit `j` of `x` is set iff bits `j ..= j + i` of `mask`
    // are; bits shifted in from above 63 are 0.
    let mut x = mask;
    let mut i = 1;
    while i < k && x != 0 {
        x &= mask >> i;
        i += 1;
    }
    (x != 0).then(|| x.trailing_zeros() as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_sizes() {
        assert_eq!(size_of::<SpanMeta>(), 32);
        assert!(size_of::<SegmentHeader>() <= 4096);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<SegmentHeader>(), 2144);
    }

    #[test]
    fn first_fit_matches_scan() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        for step in 0..if cfg!(miri) { 300 } else { 20_000 } {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let mask = match step % 4 {
                0 => x & DATA_MASK,
                1 => (x | x >> 1 | x >> 2) & DATA_MASK,
                2 => DATA_MASK,
                _ => (x & x >> 3) & DATA_MASK,
            };
            let k = 1 + (x >> 58) as usize % 16;
            let want = (1..=SPANS - k).find(|&j| (j..j + k).all(|b| mask & (1 << b) != 0));
            assert_eq!(first_fit(mask, k), want, "{mask:#x} k={k}");
        }
        assert_eq!(first_fit(DATA_MASK, 16), Some(1));
        assert_eq!(first_fit(1 << 63, 1), Some(63));
        assert_eq!(first_fit(1 << 63, 2), None);
        assert_eq!(first_fit(0, 1), None);
    }

    #[test]
    fn range_masks() {
        assert_eq!(range_mask(1, 63), DATA_MASK);
        assert_eq!(range_mask(5, 0), 0);
        assert_eq!(range_mask(63, 1), 1 << 63);
        assert_eq!(range_mask(64, 0), 0);
        assert_eq!(range_mask(3, 2), 0b11000);
    }

    /// Pointer → segment → span arithmetic for every span and both ends of
    /// it, on addresses only (no memory needed).
    #[test]
    fn pointer_to_span_math() {
        for seg_no in [1usize, 7, 1000] {
            let base = seg_no * SEG;
            for i in 0..SPANS {
                for off in [0, 1, SPAN / 2, SPAN - 1] {
                    let addr = base + i * SPAN + off;
                    let p = core::ptr::without_provenance_mut::<u8>(addr);
                    assert_eq!(seg_of(p).addr(), base);
                    assert_eq!((addr & (SEG - 1)) >> SPAN_SHIFT, i);
                }
            }
        }
    }
}
