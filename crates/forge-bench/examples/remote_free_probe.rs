//! Remote-free probe: the cost of `SlabOwner` cross-thread frees without a
//! blocking channel (`cargo run -p forge-bench --example remote_free_probe
//! --release`). See `docs/design/ALLOC_BASELINE.md`.
//!
//! Workload (e) of `alloc_report` hands blocks over a blocking channel, so
//! on a machine where thread wake-ups are slow (WSL2) its time is mostly
//! sleeping and waking. Here the owner allocates 64 B blocks into a spin
//! ring and a second thread reads each and frees it through `SlabRemote`;
//! neither side ever sleeps, so the time is allocator work and cache traffic.
//! Also reported: one thread freeing 1000 blocks through the remote with no
//! contention, then the owner draining them (ns per free, ns per slot).

use std::hint::black_box;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use forge_alloc::{Allocator, BatchPolicy, Deallocator, MmapBacked, NonZeroLayout, SlabOwner};

#[repr(align(8))]
#[allow(dead_code)] // only its size and alignment matter
struct Block([u8; 64]);

const RING: usize = 256;
const OPS: usize = 2_000_000;

fn spin_ring(owner: &SlabOwner<Block, MmapBacked>) -> f64 {
    let l = NonZeroLayout::from_size_align(64, 8).unwrap();
    let ring: Vec<AtomicUsize> = (0..RING).map(|_| AtomicUsize::new(0)).collect();
    let head = AtomicUsize::new(0); // producer position
    let tail = AtomicUsize::new(0); // consumer position
    let remote = owner.remote();
    let t = Instant::now();
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut pos = 0;
            while pos < OPS {
                while head.load(Ordering::Acquire) == pos {
                    std::hint::spin_loop();
                }
                let a = ring[pos % RING].load(Ordering::Relaxed);
                let p = NonNull::new(a as *mut u8).unwrap();
                black_box(unsafe { p.as_ptr().read() });
                unsafe { remote.deallocate(p, l) };
                pos += 1;
                tail.store(pos, Ordering::Release);
            }
        });
        for pos in 0..OPS {
            while pos - tail.load(Ordering::Acquire) >= RING {
                std::hint::spin_loop();
            }
            let p = loop {
                match owner.allocate(l) {
                    Ok(p) => break p.cast::<u8>(),
                    Err(_) => owner.drain(),
                }
            };
            unsafe { p.as_ptr().write(1) };
            ring[pos % RING].store(p.as_ptr() as usize, Ordering::Relaxed);
            head.store(pos + 1, Ordering::Release);
        }
    });
    owner.drain();
    t.elapsed().as_nanos() as f64 / OPS as f64
}

/// One thread frees `n` blocks through the remote (no contention), then
/// the owner drains them. Returns (ns per remote free, ns per drained slot).
///
/// `n` must not exceed the owner's queue capacity: the owner only drains
/// after the join, so a remote `deallocate` spinning on a full queue would
/// wait forever.
fn uncontended(owner: &SlabOwner<Block, MmapBacked>, n: usize, rounds: usize) -> (f64, f64) {
    let l = NonZeroLayout::from_size_align(64, 8).unwrap();
    let remote = owner.remote();
    assert!(
        n <= QUEUE_CAPACITY,
        "n above the queue capacity would deadlock"
    );
    let (mut free_ns, mut drain_ns) = (0u128, 0u128);
    for _ in 0..rounds {
        let ptrs: Vec<usize> = (0..n)
            .map(|_| owner.allocate(l).unwrap().cast::<u8>().as_ptr() as usize)
            .collect();
        let t = std::thread::scope(|s| {
            s.spawn(|| {
                let t = Instant::now();
                for &a in &ptrs {
                    unsafe { remote.deallocate(NonNull::new(a as *mut u8).unwrap(), l) };
                }
                t.elapsed().as_nanos()
            })
            .join()
            .unwrap()
        });
        free_ns += t;
        let t = Instant::now();
        owner.drain();
        drain_ns += t.elapsed().as_nanos();
    }
    let total = (n * rounds) as f64;
    (free_ns as f64 / total, drain_ns as f64 / total)
}

/// Remote-free queue capacity of the probe's owner.
const QUEUE_CAPACITY: usize = 1024;

fn main() {
    let owner: SlabOwner<Block, MmapBacked> = SlabOwner::with_batch_policy(
        4096,
        MmapBacked::new(4096 * 80 + (64 << 10)).unwrap(),
        BatchPolicy::default(),
        QUEUE_CAPACITY,
    )
    .unwrap();
    let mut spin = Vec::new();
    let mut unc = Vec::new();
    for _ in 0..7 {
        spin.push(spin_ring(&owner));
        unc.push(uncontended(&owner, 1000, 200));
    }
    spin.sort_by(f64::total_cmp);
    unc.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!(
        "spin-ring alloc+remote free: min {:.1} median {:.1} ns/op | uncontended remote free {:.1} ns, drain {:.1} ns/slot (median run)",
        spin[0], spin[3], unc[3].0, unc[3].1
    );
}
