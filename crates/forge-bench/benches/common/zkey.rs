//! Determ's ZINCRBY shape (BTREE.md §17): a Counted (or Plain) set of a
//! 32 B `ZKey` (an `f64` score, then 6 member bytes), re-scored in place.
//! Shared by `benches/btree.rs` and `examples/btree_report.rs`.
//! Each uses part of it.
#![allow(dead_code)]

use std::cmp::Ordering;
use std::collections::BTreeSet as StdSet;

use forge_containers::btree::{BTreeSet, Counted, Counting, Global};

/// 32 B: the score, the member length, up to 23 member bytes.
#[derive(Clone, Copy, Debug)]
pub struct ZKey {
    pub score: f64,
    len: u8,
    member: [u8; 23],
}

impl ZKey {
    /// Member `id` as 6 big-endian bytes.
    pub fn new(score: f64, id: u64) -> Self {
        let mut member = [0; 23];
        member[..6].copy_from_slice(&id.to_be_bytes()[2..]);
        Self {
            score,
            len: 6,
            member,
        }
    }

    fn member(&self) -> &[u8] {
        &self.member[..usize::from(self.len)]
    }
}

impl Ord for ZKey {
    fn cmp(&self, o: &Self) -> Ordering {
        self.score
            .total_cmp(&o.score)
            .then_with(|| self.member().cmp(o.member()))
    }
}
impl PartialOrd for ZKey {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl PartialEq for ZKey {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for ZKey {}

/// Initial score spacing: scores stay exact integers in an `f64` (10k ranks
/// times 2^39 is below 2^53), and a gap can be halved 39 times.
pub const GAP: f64 = (1u64 << 39) as f64;

/// How one re-score is done.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    /// `BTreeSet::try_replace`.
    TryReplace,
    /// `remove` then `insert`.
    RemoveInsert,
    /// `std::collections::BTreeSet` remove then insert.
    Std,
}

/// The sets under test, one per method.
pub enum Set<C: Counting> {
    Forge(BTreeSet<ZKey, Global, C>),
    Std(StdSet<ZKey>),
}

impl<C: Counting> Set<C> {
    fn new(m: Method) -> Self {
        match m {
            Method::Std => Set::Std(StdSet::new()),
            _ => Set::Forge(BTreeSet::default()),
        }
    }

    fn insert(&mut self, k: ZKey) {
        match self {
            Set::Forge(s) => assert!(s.insert(k).unwrap()),
            Set::Std(s) => assert!(s.insert(k)),
        }
    }

    #[inline]
    fn rescore(&mut self, m: Method, old: ZKey, new: ZKey) {
        match self {
            Set::Forge(s) if m == Method::TryReplace => {
                let r = s.try_replace(&old, |k| new.cmp(k), |_| new);
                debug_assert_eq!(r, Ok(Some(true)));
                std::hint::black_box(r).ok();
            }
            Set::Forge(s) => {
                assert!(s.remove(&old));
                s.insert(new).unwrap();
            }
            Set::Std(s) => {
                assert!(s.remove(&old));
                s.insert(new);
            }
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Set::Forge(s) => s.len(),
            Set::Std(s) => s.len(),
        }
    }
}

fn xorshift(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// Each re-score moves a random member up past exactly one neighbour (the
/// ZINCRBY-by-a-little shape). Ranks are tracked outside the tree, so the
/// workload does no lookups of its own.
pub struct Step<C: Counting> {
    pub set: Set<C>,
    method: Method,
    /// Score and member id by rank.
    sc: Vec<f64>,
    id: Vec<u64>,
    x: u64,
}

impl<C: Counting> Step<C> {
    pub fn new(n: usize, method: Method) -> Self {
        let mut set = Set::new(method);
        let sc: Vec<f64> = (0..n).map(|r| r as f64 * GAP).collect();
        let id: Vec<u64> = (0..n as u64)
            .map(|r| r.wrapping_mul(0x9e37_79b9) & 0xffff_ffff_ffff)
            .collect();
        for r in 0..n {
            set.insert(ZKey::new(sc[r], id[r]));
        }
        Self {
            set,
            method,
            sc,
            id,
            x: 0x2545_f491_4f6c_dd1d,
        }
    }

    /// One re-score. `false`: the gap above the chosen rank is exhausted;
    /// rebuild with [`Self::new`] (outside the timed region).
    #[inline]
    pub fn step(&mut self) -> bool {
        let n = self.sc.len();
        let r = (xorshift(&mut self.x) % (n as u64 - 1)) as usize;
        let b = self.sc[r + 1];
        let new_score = if r + 2 < n {
            let c = self.sc[r + 2];
            if c - b < 2.0 {
                return false;
            }
            b + ((c - b) / 2.0).floor()
        } else {
            b + GAP
        };
        let old = ZKey::new(self.sc[r], self.id[r]);
        let new = ZKey::new(new_score, self.id[r]);
        self.set.rescore(self.method, old, new);
        self.sc[r] = b;
        self.id.swap(r, r + 1);
        self.sc[r + 1] = new_score;
        true
    }
}

/// Each re-score moves a random member to a random score.
pub struct Random<C: Counting> {
    pub set: Set<C>,
    method: Method,
    score: Vec<f64>,
    x: u64,
}

impl<C: Counting> Random<C> {
    pub fn new(n: usize, method: Method) -> Self {
        let mut set = Set::new(method);
        let score: Vec<f64> = (0..n).map(|r| r as f64 * GAP).collect();
        for (m, &s) in score.iter().enumerate() {
            set.insert(ZKey::new(s, m as u64));
        }
        Self {
            set,
            method,
            score,
            x: 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    pub fn step(&mut self) {
        let n = self.score.len() as u64;
        let m = (xorshift(&mut self.x) % n) as usize;
        let s = (xorshift(&mut self.x) % (n << 39)) as f64;
        let old = ZKey::new(self.score[m], m as u64);
        let new = ZKey::new(s, m as u64);
        self.set.rescore(self.method, old, new);
        self.score[m] = s;
    }
}

/// Nanoseconds per re-score over `ops` steps of the one-neighbour
/// workload, rebuilding (untimed) when a gap runs out.
pub fn time_step<C: Counting>(n: usize, method: Method, ops: u64) -> f64 {
    step_duration::<C>(n, method, ops).as_nanos() as f64 / ops as f64
}

/// Time of `ops` one-neighbour re-scores (setup and rebuilds untimed).
pub fn step_duration<C: Counting>(n: usize, method: Method, ops: u64) -> std::time::Duration {
    let mut w = Step::<C>::new(n, method);
    let mut total = std::time::Duration::ZERO;
    let mut done = 0;
    while done < ops {
        let t = std::time::Instant::now();
        while done < ops && w.step() {
            done += 1;
        }
        total += t.elapsed();
        if done < ops {
            w = Step::new(n, method);
        }
    }
    assert_eq!(w.set.len(), n);
    total
}

/// Nanoseconds per re-score over `ops` random moves.
pub fn time_random<C: Counting>(n: usize, method: Method, ops: u64) -> f64 {
    random_duration::<C>(n, method, ops).as_nanos() as f64 / ops as f64
}

/// Time of `ops` random re-scores (setup untimed).
pub fn random_duration<C: Counting>(n: usize, method: Method, ops: u64) -> std::time::Duration {
    let mut w = Random::<C>::new(n, method);
    let t = std::time::Instant::now();
    for _ in 0..ops {
        w.step();
    }
    let d = t.elapsed();
    assert_eq!(w.set.len(), n);
    d
}

// ------------------------------------------------ standing reservation (B-9)

/// Determ's expiry-tree shape (BTREE.md §18): a 10k-member Counted ZKey set
/// with a standing `try_reserve(1)`, re-armed on every write.
fn armed_set(n: usize) -> BTreeSet<ZKey, Global, Counted> {
    let mut s = BTreeSet::<ZKey, Global, Counted>::default();
    for r in 0..n as u64 {
        assert!(s.insert(ZKey::new(r as f64 * GAP, r)).unwrap());
    }
    s.try_reserve(1).unwrap();
    s
}

/// Time of `ops` calls of `try_reserve(1)` on an armed `n`-member set:
/// the already-satisfied case (setup untimed).
pub fn reserve_armed_duration(n: usize, ops: u64) -> std::time::Duration {
    let mut s = armed_set(n);
    let t = std::time::Instant::now();
    for _ in 0..ops {
        std::hint::black_box(&mut s).try_reserve(1).unwrap();
    }
    let d = t.elapsed();
    assert_eq!(s.len(), n);
    d
}

/// Time of `ops` rounds of `try_reserve(1)` then one insert of a fresh
/// random-score member, starting from an armed `n`-member set; rebuilt
/// (untimed) every `n` inserts, so the set stays between `n` and `2n`.
pub fn reserve_insert_duration(n: usize, ops: u64) -> std::time::Duration {
    let mut x = 0x2545_f491_4f6c_dd1d_u64;
    let mut total = std::time::Duration::ZERO;
    let mut done = 0;
    while done < ops {
        let mut s = armed_set(n);
        let chunk = (ops - done).min(n as u64);
        let t = std::time::Instant::now();
        for i in 0..chunk {
            s.try_reserve(1).unwrap();
            // Odd ids: disjoint from the initial members.
            let k = ZKey::new(
                (xorshift(&mut x) % ((n as u64) << 39)) as f64,
                2 * i + 1 + (1 << 40),
            );
            std::hint::black_box(s.insert(k).unwrap());
        }
        total += t.elapsed();
        done += chunk;
    }
    total
}

/// Time of `ops` rounds of `try_reserve(additional)` on a fresh empty
/// Counted ZKey set, including the set's drop (which frees the spares).
pub fn reserve_empty_duration(additional: usize, ops: u64) -> std::time::Duration {
    let t = std::time::Instant::now();
    for _ in 0..ops {
        let mut s = BTreeSet::<ZKey, Global, Counted>::default();
        std::hint::black_box(&mut s)
            .try_reserve(additional)
            .unwrap();
        drop(std::hint::black_box(s));
    }
    t.elapsed()
}
