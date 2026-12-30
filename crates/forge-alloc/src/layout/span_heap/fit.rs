//! Segment search index (design §4.1, note 32): for each run length `k`
//! and each kind (committed free spans, free spans), a two-level bitmap
//! over segment-table indices with bit `i` set iff segment `i` has `k`
//! contiguous spans of that kind. The lowest set bit is exactly the entry
//! the creation-order linear scan would pick (the table is sorted by
//! creation `seq`), so placement is unchanged; finding it takes two
//! `trailing_zeros` (plus a scan over the summary words, one word up to
//! 4096 segments = 16 GiB).
//!
//! Level 1: one `u64` word per 64 table indices. Level 2: one summary bit
//! per level-1 word, set iff the word is non-zero.

use alloc::vec::Vec;

use super::class::MAX_RUN_SPANS;

/// Bitmap kinds.
pub(crate) const COMMITTED: usize = 0;
pub(crate) const FREE: usize = 1;
const KINDS: usize = 2;
const MAPS: usize = KINDS * MAX_RUN_SPANS;

/// Length of the longest run of set bits in `x`, capped at
/// `MAX_RUN_SPANS` (the longest run a class needs). `x` has `k`
/// contiguous set bits iff this is `>= k`, for every `k <= MAX_RUN_SPANS`.
///
/// `x_s` (bit `p` set iff bits `p..p+s` of `x` are all set) is built by
/// doubling for `s` = 1, 2, 4, 8, 16; then a greedy binary search finds the
/// largest `n`: a run of `n + s` starts at `p` iff one of `n` starts at
/// `p` and one of `s` at `p + n`. A fixed dozen operations, where the
/// shift-and-AND loop took one dependent step per span (this is on
/// `sync`, which every run take and retire calls).
#[inline]
pub(crate) fn longest_run(x: u64) -> usize {
    const _: () = assert!(MAX_RUN_SPANS == 16);
    let x2 = x & (x >> 1);
    let x4 = x2 & (x2 >> 2);
    let x8 = x4 & (x4 >> 4);
    if x8 & (x8 >> 8) != 0 {
        return MAX_RUN_SPANS;
    }
    // `cur`: the starts of runs of `n` (every position for `n` = 0).
    let (mut cur, mut n) = (u64::MAX, 0);
    for (s, xs) in [(8, x8), (4, x4), (2, x2), (1, x)] {
        let t = cur & (xs >> n);
        if t != 0 {
            cur = t;
            n += s;
        }
    }
    n
}

/// The shift-and-AND reference for [`longest_run`].
#[cfg(test)]
fn longest_run_ref(mut x: u64) -> usize {
    let mut n = 0;
    while x != 0 && n < MAX_RUN_SPANS {
        x &= x >> 1;
        n += 1;
    }
    n
}

/// A segment's run lengths, by kind (each at most `MAX_RUN_SPANS`).
pub(crate) type Lens = [u8; KINDS];

/// The two run lengths that index a segment: (committed free, free).
#[inline]
pub(crate) fn lens(free: u64, cfree: u64) -> Lens {
    let mut l = [0; KINDS];
    l[COMMITTED] = longest_run(free & cfree) as u8;
    l[FREE] = longest_run(free) as u8;
    l
}

/// Remove bit `i` from the bitmap `words`: the bits above it move down one,
/// carrying across words (the last bit becomes 0).
fn shift_down(words: &mut [u64], i: usize) {
    let w0 = i / 64;
    let low = (1u64 << (i % 64)) - 1;
    for w in w0..words.len() {
        let carry = words.get(w + 1).map_or(0, |x| x << 63);
        let x = words[w];
        words[w] = if w == w0 {
            (x & low) | ((x >> 1) & !low) | carry
        } else {
            (x >> 1) | carry
        };
    }
}

/// One bit per map (kind, `k`), in a fixed slot order.
type Row = [u64; MAPS];

#[inline]
fn slot(kind: usize, k: usize) -> usize {
    debug_assert!(kind < KINDS && (1..=MAX_RUN_SPANS).contains(&k));
    kind * MAX_RUN_SPANS + k - 1
}

/// The search index: a bitmap per (kind, `k`), interleaved so that one
/// table index's bits for every map sit in one `Row`. Level 1: `words[w]`
/// holds table indices `64w..64w+64`; level 2: `summary[s]` bit `b` is set
/// iff `words[64s + b]` is non-zero, per map.
///
/// The index is refreshed lazily: `sync` only marks a table index dirty
/// (its bitmaps changed); the search refreshes the dirty entries first.
/// The bitmaps always match the run lengths stored in the table entries,
/// and those are exact for every entry that is not dirty.
#[derive(Default)]
pub(crate) struct FitIndex {
    words: Vec<Row>,
    summary: Vec<Row>,
    /// Bit `i`: table index `i` changed since its run lengths were last
    /// computed.
    dirty: Vec<u64>,
}

impl FitIndex {
    /// Set or clear index `i`'s bit in map `s`, and its summary bit.
    #[inline]
    fn set(&mut self, s: usize, i: usize, on: bool) {
        let (w, bit) = (i / 64, 1u64 << (i % 64));
        let x = &mut self.words[w][s];
        if on {
            *x |= bit;
        } else {
            *x &= !bit;
        }
        let nz = *x != 0;
        let (y, sbit) = (&mut self.summary[w / 64][s], 1u64 << (w % 64));
        if nz {
            *y |= sbit;
        } else {
            *y &= !sbit;
        }
    }

    /// Lowest table index whose segment has `k` contiguous spans of `kind`.
    #[inline]
    pub(crate) fn first(&self, kind: usize, k: usize) -> Option<usize> {
        let s = slot(kind, k);
        let si = self.summary.iter().position(|r| r[s] != 0)?;
        let w = si * 64 + self.summary[si][s].trailing_zeros() as usize;
        Some(w * 64 + self.words[w][s].trailing_zeros() as usize)
    }

    /// Make room for a table of `n` entries, so [`push`](Self::push) does
    /// not allocate. On `Err` nothing changed that matters (capacity only).
    pub(crate) fn try_reserve(&mut self, n: usize) -> Result<(), ()> {
        let words = n.div_ceil(64);
        self.words
            .try_reserve(words.saturating_sub(self.words.len()))
            .map_err(|_| ())?;
        self.summary
            .try_reserve(words.div_ceil(64).saturating_sub(self.summary.len()))
            .map_err(|_| ())?;
        self.dirty
            .try_reserve(words.saturating_sub(self.dirty.len()))
            .map_err(|_| ())
    }

    /// Mark table index `i` dirty: its bitmaps changed.
    #[inline]
    pub(crate) fn mark(&mut self, i: usize) {
        self.dirty[i / 64] |= 1u64 << (i % 64);
    }

    /// Whether table index `i` is dirty.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn is_dirty(&self, i: usize) -> bool {
        (self.dirty[i / 64] >> (i % 64)) & 1 != 0
    }

    /// Number of dirty-bitmap words.
    #[inline]
    pub(crate) fn dirty_words(&self) -> usize {
        self.dirty.len()
    }

    /// Take (and clear) dirty-bitmap word `w`.
    #[inline]
    pub(crate) fn take_dirty(&mut self, w: usize) -> u64 {
        core::mem::take(&mut self.dirty[w])
    }

    /// Append index `i` (the table's new last entry) with run lengths
    /// `l`. Capacity was reserved by [`try_reserve`](Self::try_reserve).
    pub(crate) fn push(&mut self, i: usize, l: Lens) {
        if self.words.len() * 64 <= i {
            self.words.push([0; MAPS]);
            self.dirty.push(0);
            if self.summary.len() * 64 < self.words.len() {
                self.summary.push([0; MAPS]);
            }
        }
        self.update(i, [0; KINDS], l);
    }

    /// Index `i`'s run lengths changed from `old` to `new`: flip only the
    /// bits of the `k`s in between.
    #[inline]
    pub(crate) fn update(&mut self, i: usize, old: Lens, new: Lens) {
        for kind in 0..KINDS {
            let (o, n) = (usize::from(old[kind]), usize::from(new[kind]));
            for k in o.min(n) + 1..=o.max(n) {
                self.set(slot(kind, k), i, n > o);
            }
        }
    }

    /// Remove index `i` from a table of `n` entries (before removal): the
    /// bits above `i` move down one, carrying across words. O(n / 64).
    pub(crate) fn remove(&mut self, i: usize, n: usize) {
        shift_down(&mut self.dirty, i);
        let w0 = i / 64;
        let low = (1u64 << (i % 64)) - 1;
        for w in w0..self.words.len() {
            let next = self.words.get(w + 1).copied();
            for s in 0..MAPS {
                let carry = next.map_or(0, |r| r[s] << 63);
                let x = self.words[w][s];
                self.words[w][s] = if w == w0 {
                    (x & low) | ((x >> 1) & !low) | carry
                } else {
                    (x >> 1) | carry
                };
            }
        }
        let words = (n - 1).div_ceil(64);
        if words < self.words.len() {
            // The dropped (now empty) last word's summary bits.
            self.summary[words / 64]
                .iter_mut()
                .for_each(|y| *y &= !(1u64 << (words % 64)));
        }
        self.words.truncate(words);
        self.dirty.truncate(words);
        self.summary.truncate(words.div_ceil(64));
        for w in w0..self.words.len() {
            let sbit = 1u64 << (w % 64);
            for s in 0..MAPS {
                let y = &mut self.summary[w / 64][s];
                if self.words[w][s] != 0 {
                    *y |= sbit;
                } else {
                    *y &= !sbit;
                }
            }
        }
    }

    /// Whether the index matches a table whose entries have the run
    /// lengths `lens` (in table order), bit for bit, summaries and lengths
    /// included. For debug and test checks; allocation-free.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn matches(&self, lens: impl Iterator<Item = Lens> + Clone) -> bool {
        let n = lens.clone().count();
        let words = n.div_ceil(64);
        if self.words.len() != words || self.summary.len() != words.div_ceil(64) {
            return false;
        }
        for kind in 0..KINDS {
            for k in 1..=MAX_RUN_SPANS {
                let s = slot(kind, k);
                let mut w = 0u64;
                for (i, l) in lens.clone().enumerate() {
                    w |= u64::from(usize::from(l[kind]) >= k) << (i % 64);
                    if i % 64 == 63 || i + 1 == n {
                        if self.words[i / 64][s] != w {
                            return false;
                        }
                        w = 0;
                    }
                }
                for (wi, r) in self.words.iter().enumerate() {
                    let x = r[s];
                    if (self.summary[wi / 64][s] >> (wi % 64)) & 1 != u64::from(x != 0) {
                        return false;
                    }
                }
                // No stray summary bits past the last word.
                if let Some(r) = self.summary.last() {
                    let last = r[s];
                    let used = words - (self.summary.len() - 1) * 64;
                    if used < 64 && last >> used != 0 {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_run_caps_and_counts() {
        assert_eq!(longest_run(0), 0);
        assert_eq!(longest_run(1), 1);
        assert_eq!(longest_run(0b1011_0111), 3);
        assert_eq!(longest_run(u64::MAX), MAX_RUN_SPANS);
        assert_eq!(longest_run(0xFFFF << 40), 16);
        assert_eq!(longest_run(0x7FFF << 3), 15);
        // Every run length at every offset, alone and next to others, and
        // pseudo-random words, against the shift-and-AND loop.
        for len in 0..=64u32 {
            let run = if len == 64 {
                u64::MAX
            } else {
                (1u64 << len) - 1
            };
            for off in (0..64 - len.min(63)).step_by(if cfg!(miri) { 7 } else { 1 }) {
                for noise in [0, 0b1011, 0x8000_0000_0000_0001] {
                    let x = (run << off) | noise;
                    assert_eq!(longest_run(x), longest_run_ref(x), "{x:#x}");
                }
            }
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..if cfg!(miri) { 2000 } else { 200_000 } {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            for y in [x, x | x >> 1, x | x >> 1 | x >> 2 | x >> 3, x & x >> 1] {
                assert_eq!(longest_run(y), longest_run_ref(y), "{y:#x}");
            }
        }
    }

    /// `push` / `update` / `remove` against a plain vector of lengths,
    /// across several words and summary bits, removing at the front, the
    /// middle, word boundaries and the end.
    #[test]
    fn index_tracks_a_model_across_words() {
        let mut idx = FitIndex::default();
        let mut model: Vec<Lens> = Vec::new();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let n_max = if cfg!(miri) { 140 } else { 300 };
        for step in 0..if cfg!(miri) { 600 } else { 4000 } {
            let op = rnd(10);
            if (op < 4 && model.len() < n_max) || model.is_empty() {
                let l = [rnd(17) as u8, rnd(17) as u8];
                idx.try_reserve(model.len() + 1).unwrap();
                idx.push(model.len(), l);
                model.push(l);
            } else if op < 8 {
                let i = rnd(model.len());
                let l = [rnd(17) as u8, rnd(17) as u8];
                idx.update(i, model[i], l);
                model[i] = l;
            } else {
                let i = match rnd(4) {
                    0 => 0,
                    1 => model.len() - 1,
                    2 => (rnd(model.len().div_ceil(64)) * 64).min(model.len() - 1),
                    _ => rnd(model.len()),
                };
                idx.remove(i, model.len());
                model.remove(i);
            }
            if step % 7 == 0 || cfg!(not(miri)) {
                assert!(idx.matches(model.iter().copied()), "step {step}");
            }
            for kind in 0..KINDS {
                for k in 1..=MAX_RUN_SPANS {
                    assert_eq!(
                        idx.first(kind, k),
                        model.iter().position(|l| usize::from(l[kind]) >= k),
                        "step {step} kind {kind} k {k}"
                    );
                }
            }
        }
    }
}
