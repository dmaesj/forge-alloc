//! Allocator comparison workloads (docs/design/ALLOC_BASELINE.md): every
//! forge allocator that fits a workload, against mimalloc and the system
//! allocator, through one [`Contender`] trait so each pays the same harness.
//!
//! Shared by `benches/alloc_compare.rs` (criterion / CodSpeed),
//! `examples/alloc_report.rs` (the human-readable table) and
//! `tests/alloc_compare.rs` (a debug-build smoke run). Each uses part of it.
//!
//! Every input sequence (sizes, free orders, victim slots) is drawn from a
//! fixed xorshift seed before timing starts, so all contenders see the same
//! operations and the RNG is not timed. Every allocated block gets one byte
//! written per 4 KiB (see [`take`]), and a grown block one byte at its new
//! end, as a real caller would.
#![allow(dead_code)]

use std::alloc::{GlobalAlloc, System as StdSystem};
use std::hint::black_box;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;

use forge_alloc::{
    Allocator, BatchPolicy, BumpArena, Deallocator, MmapBacked, NonZeroLayout, OsPages, OsSpanHeap,
    SizeClassed, Slab, SlabOwner, SlabRemote, SpanHeap,
};
use mimalloc::MiMalloc;

/// Live blocks with the layout each was allocated with.
pub type Live = Vec<(NonNull<u8>, NonZeroLayout)>;

// ------------------------------------------------------------- contenders

/// "Allocate / free / grow this layout", the same shape for every
/// contender. All methods are `#[inline]` forwards, so the harness costs
/// the same whatever sits behind it.
pub trait Contender {
    /// `None` when the allocator refuses (exhausted, or the layout does not
    /// fit it).
    fn alloc(&self, l: NonZeroLayout) -> Option<NonNull<u8>>;

    /// # Safety
    /// `p` is live, from this contender, allocated (or last grown) with `l`.
    unsafe fn free(&self, p: NonNull<u8>, l: NonZeroLayout);

    /// # Safety
    /// `p` is live, from this contender, with layout `old`;
    /// `new.size() >= old.size()` and `new.align() == old.align()`.
    unsafe fn grow(
        &self,
        p: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Option<NonNull<u8>>;

    /// Free every block of `live` and empty it: one `free` each, unless the
    /// allocator has a cheaper way (an arena reset, a bulk-free guard).
    ///
    /// # Safety
    /// Every entry of `live` is a live block of this contender.
    unsafe fn release_all(&mut self, live: &mut Live) {
        for (p, l) in live.drain(..) {
            // SAFETY: caller's contract.
            unsafe { self.free(p, l) };
        }
    }
}

/// A `GlobalAlloc` called directly (never installed as the
/// `#[global_allocator]`).
macro_rules! global_contender {
    ($name:ident, $alloc:expr, $doc:literal) => {
        #[doc = $doc]
        pub struct $name;

        impl Contender for $name {
            #[inline]
            fn alloc(&self, l: NonZeroLayout) -> Option<NonNull<u8>> {
                // SAFETY: `l` has a non-zero size.
                NonNull::new(unsafe { $alloc.alloc(l.to_layout()) })
            }
            #[inline]
            unsafe fn free(&self, p: NonNull<u8>, l: NonZeroLayout) {
                // SAFETY: caller's contract.
                unsafe { $alloc.dealloc(p.as_ptr(), l.to_layout()) }
            }
            #[inline]
            unsafe fn grow(
                &self,
                p: NonNull<u8>,
                old: NonZeroLayout,
                new: NonZeroLayout,
            ) -> Option<NonNull<u8>> {
                // SAFETY: caller's contract; `new.size()` is non-zero.
                NonNull::new(unsafe {
                    $alloc.realloc(p.as_ptr(), old.to_layout(), new.size().get())
                })
            }
        }
    };
}

global_contender!(
    Sys,
    StdSystem,
    "`std::alloc::System`: the Windows heap, glibc malloc, ..."
);
global_contender!(Mi, MiMalloc, "`mimalloc::MiMalloc` through `GlobalAlloc`.");

/// Any forge [`Allocator`].
pub struct Forge<A>(pub A);

impl<A: Allocator> Contender for Forge<A> {
    #[inline]
    fn alloc(&self, l: NonZeroLayout) -> Option<NonNull<u8>> {
        self.0.allocate(l).ok().map(NonNull::cast)
    }
    #[inline]
    unsafe fn free(&self, p: NonNull<u8>, l: NonZeroLayout) {
        // SAFETY: caller's contract.
        unsafe { self.0.deallocate(p, l) }
    }
    #[inline]
    unsafe fn grow(
        &self,
        p: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Option<NonNull<u8>> {
        // SAFETY: caller's contract.
        unsafe { self.0.grow(p, old, new) }.ok().map(NonNull::cast)
    }
}

/// `BumpArena`: `free` is a no-op, `release_all` is a `reset`.
pub struct Bump(pub BumpArena<MmapBacked>);

impl Contender for Bump {
    #[inline]
    fn alloc(&self, l: NonZeroLayout) -> Option<NonNull<u8>> {
        self.0.allocate(l).ok().map(NonNull::cast)
    }
    #[inline]
    unsafe fn free(&self, p: NonNull<u8>, l: NonZeroLayout) {
        // SAFETY: caller's contract (a no-op for a bump arena).
        unsafe { self.0.deallocate(p, l) }
    }
    #[inline]
    unsafe fn grow(
        &self,
        p: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Option<NonNull<u8>> {
        // SAFETY: caller's contract.
        unsafe { self.0.grow(p, old, new) }.ok().map(NonNull::cast)
    }
    unsafe fn release_all(&mut self, live: &mut Live) {
        live.clear();
        self.0.reset();
    }
}

/// `SpanHeap` whose `release_all` frees inside a `bulk_free` guard.
pub struct SpanBulk(pub OsSpanHeap);

impl Contender for SpanBulk {
    #[inline]
    fn alloc(&self, l: NonZeroLayout) -> Option<NonNull<u8>> {
        self.0.allocate(l).ok().map(NonNull::cast)
    }
    #[inline]
    unsafe fn free(&self, p: NonNull<u8>, l: NonZeroLayout) {
        // SAFETY: caller's contract.
        unsafe { self.0.deallocate(p, l) }
    }
    #[inline]
    unsafe fn grow(
        &self,
        p: NonNull<u8>,
        old: NonZeroLayout,
        new: NonZeroLayout,
    ) -> Option<NonNull<u8>> {
        // SAFETY: caller's contract.
        unsafe { Allocator::grow(&self.0, p, old, new) }
            .ok()
            .map(NonNull::cast)
    }
    unsafe fn release_all(&mut self, live: &mut Live) {
        let _guard = self.0.bulk_free();
        for (p, l) in live.drain(..) {
            // SAFETY: caller's contract.
            unsafe { self.0.deallocate(p, l) };
        }
    }
}

/// A block type for the typed slabs: `N` bytes, 8-aligned, like the
/// `from_size_align(N, 8)` layouts the workloads request.
#[repr(C, align(8))]
pub struct Block<const N: usize>(pub [u8; N]);

/// `Slab<Block<N>>` with room for `cap` blocks.
pub fn slab<const N: usize>(cap: usize) -> Forge<Slab<Block<N>, MmapBacked>> {
    let backing = MmapBacked::new(cap * (N + 16) + (64 << 10)).unwrap();
    Forge(Slab::new(cap, backing).unwrap())
}

/// `SlabOwner<Block<N>>` with room for `cap` blocks and a 1024-entry
/// remote queue (the default policy).
pub fn slab_owner<const N: usize>(cap: usize) -> Forge<SlabOwner<Block<N>, MmapBacked>> {
    let backing = MmapBacked::new(cap * (N + 16) + (64 << 10)).unwrap();
    Forge(SlabOwner::with_batch_policy(cap, backing, BatchPolicy::default(), 1024).unwrap())
}

/// `SizeClassed` with the 8 default classes (8 B ..= 1 KiB), `slots` per
/// class. Larger requests fall through to the `MmapBacked` bump backing,
/// which never reuses memory: only for workloads whose sizes all fit.
pub fn size_classed_8(slots: u32) -> Forge<SizeClassed<MmapBacked, 8>> {
    let backing = MmapBacked::new(slots as usize * 2048 + 2048).unwrap();
    Forge(SizeClassed::with_default_classes(backing, slots).unwrap())
}

/// Power-of-two classes 16 B ..= 64 KiB, so every workload size has a class.
pub const CLASSES_13: [usize; 13] = [
    16,
    32,
    64,
    128,
    256,
    512,
    1 << 10,
    2 << 10,
    4 << 10,
    8 << 10,
    16 << 10,
    32 << 10,
    64 << 10,
];

/// `SizeClassed` over [`CLASSES_13`], `slots` per class: every class is
/// sized for the worst case, so it reserves (and on Windows commits)
/// `slots` x 128 KiB.
pub fn size_classed_13(slots: u32) -> Forge<SizeClassed<MmapBacked, 13>> {
    let backing = MmapBacked::new(slots as usize * (128 << 10) + (128 << 10)).unwrap();
    Forge(SizeClassed::with_class_sizes(backing, CLASSES_13, slots).unwrap())
}

/// Per-class slot counts for [`CLASSES_13`] sized to `live` blocks of
/// [`kv_size`]: each class gets its expected live count `mu` plus
/// `8 * sqrt(mu) + 16` of headroom, so a random churn essentially never
/// overflows a class into the (non-reusing) backing.
pub fn kv_class_slots(live: usize) -> [u32; 13] {
    // Probability of each class: walk every size in each band of kv_size.
    let bands = [
        (16usize, 256usize, 0.900f64),
        (257, 4096, 0.090),
        (4097, 65536, 0.010),
    ];
    let mut p = [0f64; 13];
    for (lo, hi, mass) in bands {
        let each = mass / (hi - lo + 1) as f64;
        for s in lo..=hi {
            let class = CLASSES_13.iter().position(|&c| c >= s).unwrap();
            p[class] += each;
        }
    }
    p.map(|p| {
        let mu = live as f64 * p;
        (mu + 8.0 * mu.sqrt()).ceil() as u32 + 16
    })
}

/// `SizeClassed` over [`CLASSES_13`] with per-class counts from
/// [`kv_class_slots`]. The backing holds the class regions, one stride of
/// alignment padding per class, and 1 MiB for any spill.
pub fn size_classed_13_sized(live: usize) -> Forge<SizeClassed<MmapBacked, 13>> {
    let slots = kv_class_slots(live);
    let backing = MmapBacked::new(size_classed_13_sized_bytes(live)).unwrap();
    Forge(SizeClassed::with_class_slots(backing, CLASSES_13, slots).unwrap())
}

/// Bytes [`size_classed_13_sized`] reserves for `live` blocks.
pub fn size_classed_13_sized_bytes(live: usize) -> usize {
    let class_bytes: usize = CLASSES_13
        .iter()
        .zip(kv_class_slots(live))
        .map(|(&size, n)| size * (n as usize + 1))
        .sum();
    class_bytes + (1 << 20)
}

/// `SpanHeap<OsPages>`.
pub fn span_heap() -> Forge<OsSpanHeap> {
    Forge(SpanHeap::new(OsPages::new()))
}

/// `SpanHeap<OsPages>` freeing phases inside a bulk-free guard.
pub fn span_bulk() -> SpanBulk {
    SpanBulk(SpanHeap::new(OsPages::new()))
}

/// `BumpArena<MmapBacked>` of `bytes`.
pub fn bump(bytes: usize) -> Bump {
    Bump(BumpArena::new(MmapBacked::new(bytes).unwrap()).unwrap())
}

// ------------------------------------------------------------- inputs

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub fn layout(size: usize) -> NonZeroLayout {
    NonZeroLayout::from_size_align(size, 8).unwrap()
}

/// A KV-store value mix: 90% 16..=256 B, 9% 257 B..=4 KiB, 1%
/// 4 KiB + 1 ..= 64 KiB (mean about 690 B), uniform within each band.
pub fn kv_size(rng: &mut Rng) -> usize {
    let r = rng.below(1000);
    if r < 900 {
        16 + rng.below(241)
    } else if r < 990 {
        257 + rng.below(3840)
    } else {
        4097 + rng.below(61440)
    }
}

/// Small node sizes, 16..=256 B (a parser's AST, a request's scratch).
pub fn small_size(rng: &mut Rng) -> usize {
    16 + rng.below(241)
}

fn shuffled(n: usize, rng: &mut Rng) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        v.swap(i, rng.below(i + 1));
    }
    v
}

/// Allocate `l`, write one byte per 4 KiB of it (a single byte for a block
/// of up to 4 KiB; enough that a large block is resident, as a caller that
/// fills it would make it), hide the pointer from the optimizer.
#[inline(always)]
pub fn take<C: Contender>(c: &C, l: NonZeroLayout) -> NonNull<u8> {
    let p = c
        .alloc(black_box(l))
        .unwrap_or_else(|| panic!("alloc_compare: allocation of {} B failed", l.size()));
    let mut at = 0;
    while at < l.size().get() {
        // SAFETY: `at` is inside the fresh block of `l.size()` bytes.
        unsafe { p.as_ptr().add(at).write(1) };
        at += 4096;
    }
    black_box(p)
}

// ------------------------------------------------------------- (a) fixed

/// (a) Fixed-size churn: allocate `n` blocks of one size, free them in a
/// fixed random order. From the second run on the allocator's free list is
/// in that random order too, so allocation walks scattered addresses.
/// One element = one allocate + one free.
pub struct FixedChurn {
    pub l: NonZeroLayout,
    order: Vec<usize>,
    ptrs: Vec<NonNull<u8>>,
}

impl FixedChurn {
    pub fn new(size: usize, n: usize) -> Self {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ size as u64);
        Self {
            l: layout(size),
            order: shuffled(n, &mut rng),
            ptrs: Vec::with_capacity(n),
        }
    }

    pub fn ops(&self) -> usize {
        self.order.len()
    }

    #[inline(never)]
    pub fn run<C: Contender>(&mut self, c: &C) {
        self.ptrs.clear();
        for _ in 0..self.order.len() {
            self.ptrs.push(take(c, self.l));
        }
        for &i in &self.order {
            // SAFETY: slot `i` was allocated above with `self.l`, freed once.
            unsafe { c.free(self.ptrs[i], self.l) };
        }
    }
}

// ------------------------------------------------------------- (b) kv churn

/// (b) KV-store churn: `live` blocks of [`kv_size`] stay allocated; each op
/// frees a random one and allocates its replacement with a new size.
/// One element = one free + one allocate.
pub struct KvChurn {
    live: Live,
    /// (slot, replacement layout), cycled.
    seq: Vec<(u32, NonZeroLayout)>,
    at: usize,
}

const SEQ: usize = 1 << 16;

impl KvChurn {
    pub fn new<C: Contender>(c: &C, live: usize) -> Self {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let live = (0..live)
            .map(|_| {
                let l = layout(kv_size(&mut rng));
                (take(c, l), l)
            })
            .collect::<Live>();
        let seq = (0..SEQ)
            .map(|_| (rng.below(live.len()) as u32, layout(kv_size(&mut rng))))
            .collect();
        Self { live, seq, at: 0 }
    }

    #[inline(never)]
    pub fn run<C: Contender>(&mut self, c: &C, ops: usize) {
        for _ in 0..ops {
            let (s, nl) = self.seq[self.at & (SEQ - 1)];
            self.at += 1;
            let (p, l) = self.live[s as usize];
            // SAFETY: slot `s` holds a live block with layout `l`.
            unsafe { c.free(p, l) };
            self.live[s as usize] = (take(c, nl), nl);
        }
    }

    pub fn finish<C: Contender>(mut self, c: &mut C) {
        // SAFETY: every entry is live.
        unsafe { c.release_all(&mut self.live) };
    }
}

// ------------------------------------------------------------- (c) phase

/// (c) Phase / arena pattern: allocate `n` small mixed blocks
/// ([`small_size`]), then release them all (in allocation order, or by the
/// allocator's reset / bulk-free). One element = one allocate (plus its
/// share of the release).
pub struct Phase {
    ls: Vec<NonZeroLayout>,
    live: Live,
}

impl Phase {
    pub fn new(n: usize) -> Self {
        let mut rng = Rng(0x5851_F42D_4C95_7F2D);
        Self {
            ls: (0..n).map(|_| layout(small_size(&mut rng))).collect(),
            live: Vec::with_capacity(n),
        }
    }

    pub fn ops(&self) -> usize {
        self.ls.len()
    }

    /// Bytes a bump arena needs for one phase.
    pub fn bytes(&self) -> usize {
        self.ls
            .iter()
            .map(|l| l.size().get().next_multiple_of(8))
            .sum()
    }

    #[inline(never)]
    pub fn run<C: Contender>(&mut self, c: &mut C) {
        for &l in &self.ls {
            self.live.push((take(c, l), l));
        }
        // SAFETY: every entry was allocated just above.
        unsafe { c.release_all(&mut self.live) };
    }
}

// ------------------------------------------------------------- (d) frag

/// (d) Fragmentation pressure: `long` long-lived [`kv_size`] blocks, each
/// allocated among short-lived ones that are freed soon after (so the
/// long-lived set ends up scattered, with holes between), plus a ring of
/// `short` short-lived blocks. Each op frees the oldest short-lived block
/// and allocates a new one; every 64th op also replaces a random long-lived
/// block. One element = one free + one allocate.
pub struct Frag {
    long: Live,
    short: Live,
    pos: usize,
    sizes: Vec<NonZeroLayout>,
    victims: Vec<u32>,
    at: usize,
}

/// Short-lived churn ops per long-lived allocation while building.
const FRAG_BUILD_CHURN: usize = 4;

impl Frag {
    pub fn new<C: Contender>(c: &C, long: usize, short: usize) -> Self {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let sizes: Vec<_> = (0..SEQ).map(|_| layout(kv_size(&mut rng))).collect();
        let victims = (0..SEQ).map(|_| rng.below(long) as u32).collect();
        let mut f = Self {
            long: Vec::with_capacity(long),
            short: Vec::with_capacity(short),
            pos: 0,
            sizes,
            victims,
            at: 0,
        };
        for _ in 0..short {
            let l = f.next_size();
            f.short.push((take(c, l), l));
        }
        for _ in 0..long {
            f.churn_short(c, FRAG_BUILD_CHURN);
            let l = f.next_size();
            f.long.push((take(c, l), l));
        }
        f
    }

    #[inline(always)]
    fn next_size(&mut self) -> NonZeroLayout {
        let l = self.sizes[self.at & (SEQ - 1)];
        self.at += 1;
        l
    }

    #[inline(always)]
    fn churn_short<C: Contender>(&mut self, c: &C, ops: usize) {
        for _ in 0..ops {
            let (p, l) = self.short[self.pos];
            // SAFETY: the ring slot holds a live block with layout `l`.
            unsafe { c.free(p, l) };
            let nl = self.next_size();
            self.short[self.pos] = (take(c, nl), nl);
            self.pos += 1;
            if self.pos == self.short.len() {
                self.pos = 0;
            }
        }
    }

    #[inline(never)]
    pub fn run<C: Contender>(&mut self, c: &C, ops: usize) {
        for _ in 0..ops / 64 {
            self.churn_short(c, 63);
            let v = self.victims[self.at & (SEQ - 1)] as usize;
            let (p, l) = self.long[v];
            // SAFETY: slot `v` holds a live block with layout `l`.
            unsafe { c.free(p, l) };
            let nl = self.next_size();
            self.long[v] = (take(c, nl), nl);
        }
    }

    /// Σ requested bytes of the live blocks.
    pub fn requested(&self) -> usize {
        self.long
            .iter()
            .chain(&self.short)
            .map(|(_, l)| l.size().get())
            .sum()
    }

    pub fn finish<C: Contender>(mut self, c: &mut C) {
        // SAFETY: every entry is live.
        unsafe {
            c.release_all(&mut self.long);
            c.release_all(&mut self.short);
        }
    }
}

// ------------------------------------------------------------- (e) threads

/// Pointers per message in [`cross_thread`].
pub const XT_BATCH: usize = 64;

/// (e) Producer / consumer: this thread allocates `ops` blocks of `l` from
/// `c` and sends them, `XT_BATCH` per message over a 4-message channel, to
/// a second thread, which reads each block and frees it with `free`.
/// `drain` runs whenever an allocation is refused and while waiting for
/// the consumer to finish (`SlabOwner::drain`; a no-op for the global
/// allocators). One element = one allocate + one cross-thread free,
/// including this iteration's thread spawn and join.
pub fn cross_thread<C, F, D>(c: &C, free: &F, drain: &D, l: NonZeroLayout, ops: usize)
where
    C: Contender,
    F: Fn(NonNull<u8>, NonZeroLayout) + Sync,
    D: Fn(),
{
    let (tx, rx) = sync_channel::<([usize; XT_BATCH], usize)>(4);
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            for (batch, n) in rx {
                for &a in &batch[..n] {
                    let p = NonNull::new(a as *mut u8).unwrap();
                    // SAFETY: the producer wrote this byte before sending.
                    black_box(unsafe { p.as_ptr().read() });
                    free(p, l);
                }
            }
            done.store(true, Ordering::Release);
        });
        let mut left = ops;
        while left > 0 {
            let n = left.min(XT_BATCH);
            let mut batch = [0usize; XT_BATCH];
            for slot in &mut batch[..n] {
                let p = loop {
                    if let Some(p) = c.alloc(black_box(l)) {
                        break p;
                    }
                    drain();
                    std::hint::spin_loop();
                };
                // SAFETY: a fresh block of at least one byte.
                unsafe { p.as_ptr().write(1) };
                *slot = p.as_ptr() as usize;
            }
            tx.send((batch, n)).unwrap();
            left -= n;
        }
        drop(tx);
        while !done.load(Ordering::Acquire) {
            drain();
            std::thread::yield_now();
        }
    });
    drain();
}

// ------------------------------------------------------------- (f) growth

/// (f) Growth by reallocation, `Vec`-style: `bufs` buffers, grown round
/// robin (so a grown block is rarely the newest allocation) from 16 B by
/// doubling `steps` times, each grow writing one byte at the new end; then
/// all are released. One element = one grow.
pub struct Growth {
    bufs: usize,
    steps: usize,
    live: Live,
}

impl Growth {
    pub fn new(bufs: usize, steps: usize) -> Self {
        Self {
            bufs,
            steps,
            live: Vec::with_capacity(bufs),
        }
    }

    pub fn ops(&self) -> usize {
        self.bufs * self.steps
    }

    /// Bytes a bump arena needs for one run (every grow relocating).
    pub fn bytes(&self) -> usize {
        self.bufs * (16 << (self.steps + 1))
    }

    #[inline(never)]
    pub fn run<C: Contender>(&mut self, c: &mut C) {
        let l0 = layout(16);
        for _ in 0..self.bufs {
            self.live.push((take(c, l0), l0));
        }
        for _ in 0..self.steps {
            for e in &mut self.live {
                let (p, old) = *e;
                let new = layout(old.size().get() * 2);
                // SAFETY: `p` is live with `old`; same alignment, larger size.
                let q = unsafe { c.grow(black_box(p), old, new) }
                    .unwrap_or_else(|| panic!("alloc_compare: grow to {} B failed", new.size()));
                // SAFETY: `q` holds `new.size()` bytes.
                unsafe { q.as_ptr().add(new.size().get() - 1).write(1) };
                *e = (black_box(q), new);
            }
        }
        // SAFETY: every entry is live.
        unsafe { c.release_all(&mut self.live) };
    }
}

/// True under CodSpeed (`CODSPEED_ENV` is set by its runner); see
/// `benches/span_heap.rs`.
pub fn under_codspeed() -> bool {
    std::env::var_os("CODSPEED_ENV").is_some()
}

/// Block size of the (e) workload.
pub const XT_SIZE: usize = 64;

/// (e) for a thread-safe global allocator: the consumer frees through it.
pub fn xt_global<C: Contender + Sync>(c: &C, ops: usize) {
    let free = |p: NonNull<u8>, l: NonZeroLayout| {
        // SAFETY: `p` was allocated by `c` with `l` and is freed once.
        unsafe { c.free(p, l) }
    };
    cross_thread(c, &free, &|| {}, layout(XT_SIZE), ops);
}

/// (e) for `SlabOwner` / `SlabRemote`: the owner allocates, the consumer
/// frees through a remote handle, the owner drains. Long-lived, so the
/// slab recycles slots across runs (4096 slots; at most about 1.4k are in
/// flight or queued at once).
pub struct XtSlab {
    owner: Forge<SlabOwner<Block<XT_SIZE>, MmapBacked>>,
    remote: SlabRemote<Block<XT_SIZE>, MmapBacked>,
}

impl XtSlab {
    pub fn new() -> Self {
        let owner = slab_owner::<XT_SIZE>(4096);
        let remote = owner.0.remote();
        Self { owner, remote }
    }

    pub fn run(&self, ops: usize) {
        let r = &self.remote;
        let free = |p: NonNull<u8>, l: NonZeroLayout| {
            // SAFETY: `p` came from the owner with `l` and is freed once.
            unsafe { r.deallocate(p, l) }
        };
        cross_thread(
            &self.owner,
            &free,
            &|| self.owner.0.drain(),
            layout(XT_SIZE),
            ops,
        );
    }
}
