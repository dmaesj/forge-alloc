//! Adaptive vs Fixed batch-policy throughput benchmark.
//!
//! Workload: one owner thread that allocates + frees on its own local
//! freelist, plus 2 remote threads that free, through `SlabRemote`, slots
//! the owner hands them. The benchmark measures owner throughput (the
//! allocate / free hot path, including the drains the policy triggers)
//! under each policy.
//!
//! This benchmark is the validation gate for the Adaptive policy:
//! a new batch-size control law lands only if it consistently beats
//! the Fixed-policy baselines measured here.
//!
//! # Measurement design
//!
//! 1. Build the owner and remote threads ONCE per `bench_with_input`
//!    invocation; thread spawn is outside the measurement.
//! 2. Each measured iteration is one allocate + local free, plus one more
//!    allocate whose block is handed to a remote thread over a
//!    single-producer / single-consumer spin ring (no locks, no sleeping).
//!    The remote frees it with `SlabRemote::deallocate`. Every slot is freed
//!    exactly once, so the remote queue sees a steady stream of legitimate
//!    frees. (Until forge-alloc 0.4.3 the remotes re-freed a fixed pool of
//!    128 slots in a loop: a repeated double free, which the intrusive
//!    remote-free queue turns into cross-thread corruption.)
//! 3. After the group finishes, the remotes are told to stop; each frees
//!    what is left in its ring and exits.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

use forge_alloc::MmapBacked;
use forge_alloc::{Allocator, Deallocator, NonZeroLayout};
use forge_alloc::{BatchPolicy, SlabOwner};

/// Slots a ring holds before the owner frees locally instead.
const RING: usize = 512;

/// Single-producer (owner) / single-consumer (one remote) spin ring of
/// slot addresses.
struct Ring {
    slots: Vec<AtomicUsize>,
    /// Next position the owner writes.
    head: AtomicUsize,
    /// Next position the remote reads.
    tail: AtomicUsize,
}

impl Ring {
    fn new() -> Self {
        Self {
            slots: (0..RING).map(|_| AtomicUsize::new(0)).collect(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    /// Owner side. `false` when the ring is full.
    fn push(&self, addr: usize) -> bool {
        let h = self.head.load(Ordering::Relaxed);
        if h - self.tail.load(Ordering::Acquire) >= RING {
            return false;
        }
        self.slots[h % RING].store(addr, Ordering::Relaxed);
        self.head.store(h + 1, Ordering::Release);
        true
    }

    /// Remote side.
    fn pop(&self) -> Option<usize> {
        let t = self.tail.load(Ordering::Relaxed);
        if self.head.load(Ordering::Acquire) == t {
            return None;
        }
        let addr = self.slots[t % RING].load(Ordering::Relaxed);
        self.tail.store(t + 1, Ordering::Release);
        Some(addr)
    }
}

/// Run a single policy with a long-lived owner + 2 remote threads.
fn run_policy(c: &mut Criterion, group_name: &str, policy: BatchPolicy) {
    const SLAB_CAP: usize = 4096;
    const QUEUE_CAP: usize = 1024;

    let backing = MmapBacked::new(SLAB_CAP * 64).unwrap();
    let owner: SlabOwner<u64, MmapBacked> =
        SlabOwner::with_batch_policy(SLAB_CAP, backing, policy, QUEUE_CAP).unwrap();
    let layout = NonZeroLayout::for_type::<u64>().unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let rings: Vec<Arc<Ring>> = (0..2).map(|_| Arc::new(Ring::new())).collect();
    let mut handles = Vec::new();
    for ring in &rings {
        let ring = Arc::clone(ring);
        let remote = owner.remote();
        let stop = Arc::clone(&stop);
        handles.push(thread::spawn(move || loop {
            // Read `stop` before looking at the ring: once it reads true,
            // every push the owner made is visible, so an empty ring
            // really is empty for good.
            let stopping = stop.load(Ordering::Acquire);
            match ring.pop() {
                Some(addr) => {
                    // SAFETY: the owner allocated this slot with `layout`
                    // and handed it to this thread alone; freed once.
                    unsafe { remote.deallocate(NonNull::new(addr as *mut u8).unwrap(), layout) };
                }
                None if stopping => return,
                None => std::hint::spin_loop(),
            }
        }));
    }

    let mut group = c.benchmark_group(group_name);
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(50);
    group.throughput(Throughput::Elements(1));
    let mut next = 0usize;
    group.bench_with_input(
        BenchmarkId::from_parameter(format!("{policy:?}")),
        &policy,
        |b, _| {
            b.iter(|| {
                // Local allocate + free.
                if let Ok(block) = owner.allocate(layout) {
                    // SAFETY: block came from owner.allocate above.
                    unsafe { owner.deallocate(block.cast(), layout) };
                }
                // One block for a remote to free.
                if let Ok(block) = owner.allocate(layout) {
                    let p = block.cast::<u8>();
                    next = next.wrapping_add(1);
                    if !rings[next % 2].push(p.as_ptr() as usize) {
                        // Ring full: free locally instead.
                        // SAFETY: as above.
                        unsafe { owner.deallocate(p, layout) };
                    }
                }
            });
        },
    );
    group.finish();

    // Stop the remotes once their rings are empty, then join. Drain while
    // waiting so a remote spinning on a full queue can finish.
    stop.store(true, Ordering::Release);
    while !handles.iter().all(|h| h.is_finished()) {
        owner.drain();
        thread::yield_now();
    }
    for h in handles {
        let _ = h.join();
    }
    owner.drain();
}

fn owner_throughput(c: &mut Criterion) {
    // Each policy runs in its own group so the long-lived setup
    // doesn't conflate metrics across policies.
    run_policy(c, "slab_owner_fixed_8", BatchPolicy::Fixed(8));
    run_policy(c, "slab_owner_fixed_64", BatchPolicy::Fixed(64));
    run_policy(c, "slab_owner_fixed_128", BatchPolicy::Fixed(128));
    run_policy(c, "slab_owner_adaptive", BatchPolicy::Adaptive);
}

criterion_group!(adaptive_batch_benches, owner_throughput);
criterion_main!(adaptive_batch_benches);
