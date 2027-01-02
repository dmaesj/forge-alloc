#![no_main]
//! Fuzz target: `SlabOwner` / `SlabRemote` driven from one thread, with an
//! input-chosen capacity, queue capacity and batch policy.
//!
//! The harness keeps an exact model of the owner's state: live user slots,
//! the remote-queue depth, and (for `Adaptive`) the stepped threshold and
//! its cooldown, mirroring the private `maybe_drain` that runs at the start
//! of every owner `allocate` / `deallocate`. Invariants:
//! - allocate succeeds exactly when the model has a free or queued slot;
//! - `try_deallocate` is refused exactly when the modelled queue is full,
//!   and then hands back the same address;
//! - `adaptive_threshold_snapshot` follows the model;
//! - every live slot keeps its tag pattern (a slot is never verified after
//!   it is freed: the queue writes its first 4 bytes), pointers are aligned,
//!   inside the slab, on a slot boundary, and never handed out twice;
//! - after `drain`, allocating until failure yields exactly
//!   `capacity - live` slots;
//! - `corruption_events() == 0`;
//! - end, mode A (`T: Drop`): every slot is freed (some still queued), the
//!   owner is dropped with a non-empty queue, remotes drop last; the slab's
//!   debug leak check then proves the drop-time drain reclaimed the queue.
//! - end, mode B (`T: !Drop`): some slots stay live; after the owner drops,
//!   `try_deallocate` is refused (closed queue), the spinning `deallocate`
//!   returns at once, and the live slots' bytes are untouched while a
//!   remote keeps the slab alive.
//!
//! The spinning `SlabRemote::deallocate` is only called when the model says
//! the queue has room (on one thread a full queue would spin forever).

#[path = "common.rs"]
mod common;

use arbitrary::Arbitrary;
use core::ptr::NonNull;
use forge_alloc::{
    Allocator, BatchPolicy, Deallocator, FixedRange, InlineBacked, NonZeroLayout, SlabOwner,
    SlabRemote, ADAPTIVE_COOLDOWN_TICKS, ADAPTIVE_LEVELS,
};
use libfuzzer_sys::fuzz_target;

const MAX_OPS: usize = 1024;
type Backing = InlineBacked<{ 64 * 64 }>;

/// A slot type with drop glue, so the slab's debug drop check (every carved
/// slot back on the freelist) is active. Never constructed.
#[allow(dead_code)]
struct Tracked([u64; 3]);
impl Drop for Tracked {
    fn drop(&mut self) {}
}

#[derive(Arbitrary, Debug)]
enum Policy {
    Fixed(u8),
    Adaptive,
}

#[derive(Arbitrary, Debug)]
enum Op {
    Alloc,
    OwnerFree(u16),
    RemoteTryFree(u8, u16),
    RemoteFree(u8, u16),
    Drain,
    Exhaust,
    CloneRemote,
    DropRemote(u8),
    VerifyAll,
}

#[derive(Arbitrary, Debug)]
struct Input {
    capacity: u8,
    queue_capacity: u8,
    policy: Policy,
    /// `true`: mode B (leave slots live, exercise the closed queue).
    leave_live: bool,
    ops: Vec<Op>,
}

#[derive(Clone, Copy)]
struct Slot {
    ptr: NonNull<u8>,
    id: u32,
}

struct Model {
    capacity: usize,
    qcap: usize,
    policy: BatchPolicy,
    live: usize,
    depth: usize,
    step: usize,
    cooldown: u32,
}

impl Model {
    fn drain(&mut self) {
        self.depth = 0;
    }

    /// Mirror of `SlabOwner::maybe_drain` (+ `adaptive_threshold`).
    fn maybe_drain(&mut self) {
        let pending = self.depth;
        let threshold = match self.policy {
            BatchPolicy::Fixed(n) => n,
            BatchPolicy::Adaptive => {
                if self.cooldown > 0 {
                    self.cooldown -= 1;
                } else if pending * 4 > self.qcap * 3 && self.step > 0 {
                    self.step -= 1;
                    self.cooldown = ADAPTIVE_COOLDOWN_TICKS;
                } else if pending * 4 < self.qcap && self.step < 4 {
                    self.step += 1;
                    self.cooldown = ADAPTIVE_COOLDOWN_TICKS;
                }
                ADAPTIVE_LEVELS[self.step]
            }
        };
        if pending >= threshold.min(self.qcap).max(1) {
            self.drain();
        }
    }

    /// Owner allocate: `true` if it must succeed.
    fn alloc(&mut self) -> bool {
        self.maybe_drain();
        if self.capacity - self.live - self.depth == 0 {
            self.drain();
        }
        if self.capacity - self.live - self.depth == 0 {
            return false;
        }
        self.live += 1;
        true
    }

    fn owner_free(&mut self) {
        self.maybe_drain();
        self.live -= 1;
    }

    /// Remote push: `true` if it must be accepted.
    fn push(&mut self) -> bool {
        if self.depth >= self.qcap {
            return false;
        }
        self.depth += 1;
        self.live -= 1;
        true
    }
}

struct H<T> {
    owner: SlabOwner<T, Backing>,
    remotes: Vec<SlabRemote<T, Backing>>,
    model: Model,
    live: Vec<Slot>,
    layout: NonZeroLayout,
    stride: usize,
    next_id: u32,
}

impl<T> H<T> {
    fn check_snapshot(&self) {
        let want = match self.model.policy {
            BatchPolicy::Adaptive => Some(ADAPTIVE_LEVELS[self.model.step]),
            BatchPolicy::Fixed(_) => None,
        };
        assert_eq!(self.owner.adaptive_threshold_snapshot(), want, "adaptive model diverged");
    }

    fn take_new(&mut self, p: NonNull<[u8]>) {
        let p = p.cast::<u8>();
        let (base, size) = (self.owner.base().as_ptr().addr(), self.owner.size());
        let a = p.as_ptr().addr();
        assert!(a >= base && a + self.layout.size().get() <= base + size, "slot outside slab");
        assert_eq!((a - base) % self.stride, 0, "not on a slot boundary");
        assert_eq!(a % self.layout.align().get(), 0, "misaligned slot");
        assert!(
            self.live.iter().all(|s| s.ptr != p),
            "slot {a:#x} handed out twice"
        );
        let id = self.next_id;
        self.next_id += 1;
        unsafe { common::fill(p, self.layout.size().get(), id) };
        self.live.push(Slot { ptr: p, id });
    }

    fn alloc(&mut self) -> bool {
        let want = self.model.alloc();
        let r = self.owner.allocate(self.layout);
        assert_eq!(r.is_ok(), want, "allocate result diverged from model");
        if let Ok(p) = r {
            self.take_new(p);
        }
        want
    }

    fn pick(&mut self, i: u16) -> Option<Slot> {
        if self.live.is_empty() {
            return None;
        }
        let s = self.live.swap_remove(usize::from(i) % self.live.len());
        unsafe { common::verify(s.ptr, self.layout.size().get(), s.id, "before free") };
        Some(s)
    }

    fn step(&mut self, op: &Op) {
        match *op {
            Op::Alloc => {
                self.alloc();
            }
            Op::OwnerFree(i) => {
                if let Some(s) = self.pick(i) {
                    self.model.owner_free();
                    unsafe { self.owner.deallocate(s.ptr, self.layout) };
                }
            }
            Op::RemoteTryFree(r, i) => {
                if self.remotes.is_empty() {
                    return;
                }
                let r = usize::from(r) % self.remotes.len();
                if let Some(s) = self.pick(i) {
                    let want = self.model.push();
                    match unsafe { self.remotes[r].try_deallocate(s.ptr, self.layout) } {
                        Ok(()) => assert!(want, "push accepted on a full queue"),
                        Err(back) => {
                            assert!(!want, "push refused with room in the queue");
                            assert_eq!(back.as_ptr().addr(), s.ptr.as_ptr().addr());
                            // Still ours, bytes untouched.
                            let s = Slot { ptr: back, id: s.id };
                            unsafe {
                                common::verify(s.ptr, self.layout.size().get(), s.id, "after refused push")
                            };
                            self.live.push(s);
                        }
                    }
                }
            }
            Op::RemoteFree(r, i) => {
                // Only when it cannot spin.
                if self.remotes.is_empty() || self.model.depth >= self.model.qcap {
                    return;
                }
                let r = usize::from(r) % self.remotes.len();
                if let Some(s) = self.pick(i) {
                    assert!(self.model.push());
                    unsafe { self.remotes[r].deallocate(s.ptr, self.layout) };
                }
            }
            Op::Drain => {
                self.owner.drain();
                self.model.drain();
            }
            Op::Exhaust => {
                self.owner.drain();
                self.model.drain();
                let expect = self.model.capacity - self.model.live;
                let mut got = 0;
                while self.alloc() {
                    got += 1;
                }
                assert_eq!(got, expect, "allocations after drain != capacity - live");
            }
            Op::CloneRemote => {
                // `SlabRemote: Clone` is derived, so it needs `B: Clone`,
                // which `InlineBacked` is not; a new handle from the owner
                // is the same `Arc` clone.
                if self.remotes.len() < 8 {
                    self.remotes.push(self.owner.remote());
                }
            }
            Op::DropRemote(r) => {
                if !self.remotes.is_empty() {
                    let n = self.remotes.len();
                    self.remotes.swap_remove(usize::from(r) % n);
                }
            }
            Op::VerifyAll => {
                for s in &self.live {
                    unsafe { common::verify(s.ptr, self.layout.size().get(), s.id, "verify-all") };
                }
            }
        }
        self.check_snapshot();
        assert_eq!(self.owner.corruption_events(), 0, "corruption event recorded");
        assert_eq!(self.live.len(), self.model.live);
    }
}

fn run<T>(input: &Input) {
    let capacity = 1 + usize::from(input.capacity % 64);
    let qcap = 1 + usize::from(input.queue_capacity % 80);
    let policy = match input.policy {
        Policy::Fixed(n) => BatchPolicy::Fixed(usize::from(n % 80)),
        Policy::Adaptive => BatchPolicy::Adaptive,
    };
    let Ok(owner) = SlabOwner::<T, Backing>::with_batch_policy(capacity, Backing::new(), policy, qcap)
    else {
        return;
    };
    let layout = NonZeroLayout::for_type::<T>().unwrap();
    let stride = owner.size() / capacity;
    let mut h = H {
        remotes: vec![owner.remote()],
        owner,
        model: Model {
            capacity,
            qcap,
            policy,
            live: 0,
            depth: 0,
            step: 3,
            cooldown: 0,
        },
        live: Vec::new(),
        layout,
        stride,
        next_id: 1,
    };
    assert!(stride >= layout.size().get());
    for op in input.ops.iter().take(MAX_OPS) {
        h.step(op);
    }

    let H { owner, mut remotes, mut model, mut live, layout, .. } = h;
    for s in &live {
        unsafe { common::verify(s.ptr, layout.size().get(), s.id, "final verify") };
    }
    if remotes.is_empty() {
        remotes.push(owner.remote());
    }
    if !input.leave_live {
        // Mode A: free everything, pushing to the queue while it has room,
        // then drop the owner with the queue (possibly) non-empty.
        for s in live.drain(..) {
            if model.depth < model.qcap {
                assert!(unsafe { remotes[0].try_deallocate(s.ptr, layout) }.is_ok());
                model.depth += 1;
            } else {
                unsafe { owner.deallocate(s.ptr, layout) };
                model.maybe_drain();
            }
            model.live -= 1;
        }
        drop(owner);
        // The slab (and its debug leak check) drops with the last remote.
        drop(remotes);
    } else {
        // Mode B: the owner goes away with slots still live.
        drop(owner);
        let mut kept = Vec::new();
        for (n, s) in live.drain(..).enumerate() {
            if n % 2 == 0 {
                match unsafe { remotes[0].try_deallocate(s.ptr, layout) } {
                    Ok(()) => panic!("push accepted after the owner dropped"),
                    Err(back) => {
                        assert_eq!(back.as_ptr().addr(), s.ptr.as_ptr().addr());
                        kept.push(Slot { ptr: back, id: s.id });
                    }
                }
            } else {
                // Must return at once (closed queue), not spin.
                unsafe { remotes[0].deallocate(s.ptr, layout) };
            }
        }
        for s in &kept {
            unsafe { common::verify(s.ptr, layout.size().get(), s.id, "after owner drop") };
        }
        drop(remotes);
    }
}

fuzz_target!(|input: Input| {
    if input.leave_live {
        run::<[u64; 3]>(&input);
    } else {
        run::<Tracked>(&input);
    }
});
