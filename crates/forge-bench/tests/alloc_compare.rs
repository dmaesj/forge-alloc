//! Smoke run of the allocator comparison workloads
//! (`benches/common/alloc_compare.rs`) at small sizes, in a debug build:
//! every contender completes every workload it is benchmarked on, and
//! `SpanHeap`'s debug drop check confirms the workloads free what they
//! allocate.

#[path = "../benches/common/alloc_compare.rs"]
mod ac;

use ac::Contender;

fn fixed<const N: usize>() {
    fn one<C: Contender>(size: usize, c: C) {
        let mut w = ac::FixedChurn::new(size, 64);
        w.run(&c);
        w.run(&c);
    }
    one(N, ac::Sys);
    one(N, ac::Mi);
    one(N, ac::slab::<N>(64));
    one(N, ac::slab_owner::<N>(64));
    one(N, ac::size_classed_8(64));
    one(N, ac::span_heap());
}

#[test]
fn fixed_churn() {
    fixed::<32>();
    fixed::<512>();
}

#[test]
fn kv_churn() {
    fn one<C: Contender>(mut c: C) {
        let mut w = ac::KvChurn::new(&c, 256);
        w.run(&c, 1024);
        w.finish(&mut c);
    }
    one(ac::Sys);
    one(ac::Mi);
    one(ac::size_classed_13(256));
    one(ac::span_heap());
}

#[test]
fn phase() {
    fn one<C: Contender>(mut c: C) {
        let mut w = ac::Phase::new(256);
        w.run(&mut c);
        w.run(&mut c);
    }
    let bytes = ac::Phase::new(256).bytes();
    one(ac::Sys);
    one(ac::Mi);
    one(ac::size_classed_8(256));
    one(ac::span_heap());
    one(ac::span_bulk());
    one(ac::bump(bytes));
}

#[test]
fn frag() {
    fn one<C: Contender>(mut c: C) {
        let mut w = ac::Frag::new(&c, 512, 64);
        w.run(&c, 1024);
        assert!(w.requested() > 0);
        w.finish(&mut c);
    }
    one(ac::Sys);
    one(ac::Mi);
    one(ac::span_heap());
}

#[test]
fn cross_thread() {
    ac::xt_global(&ac::Sys, 2000);
    ac::xt_global(&ac::Mi, 2000);
    let slab = ac::XtSlab::new();
    // More than the slab's 4096 slots: only recycling gets through.
    for _ in 0..3 {
        slab.run(2000);
    }
}

#[test]
fn growth() {
    fn one<C: Contender>(mut c: C, bufs: usize) {
        let mut w = ac::Growth::new(bufs, 6);
        w.run(&mut c);
        w.run(&mut c);
    }
    for bufs in [1, 4] {
        let bytes = ac::Growth::new(bufs, 6).bytes();
        one(ac::Sys, bufs);
        one(ac::Mi, bufs);
        one(ac::size_classed_13(2 * bufs as u32), bufs);
        one(ac::span_heap(), bufs);
        one(ac::bump(bytes), bufs);
    }
}
