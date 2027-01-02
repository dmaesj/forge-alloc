//! Allocator comparison report (docs/design/ALLOC_BASELINE.md): wall-clock
//! ns/op of every contender on every workload of
//! `benches/common/alloc_compare.rs`, and resident memory of the
//! fragmentation workload. Prints Markdown tables.
//!
//! `cargo run -p forge-bench --example alloc_report --release [-- quick]`
//!
//! Timing: each contender keeps its allocator and workload state for the
//! whole run, as in the criterion bench. A repetition times enough runs of
//! the workload to last about 20 ms; the cell is the minimum over
//! repetitions of the mean per op, with the contenders interleaved
//! repetition by repetition so machine drift hits every column alike.
//!
//! Memory: each contender runs the fragmentation workload in a fresh child
//! process (`alloc_report mem=<contender>`), which reports its resident set
//! (working set on Windows, `VmRSS` / `VmHWM` on Linux) above what it held
//! before the workload started, so no contender inherits another's retained
//! memory. Not measured on other platforms.

use std::hint::black_box;
use std::process::Command;
use std::time::{Duration, Instant};

#[path = "../benches/common/alloc_compare.rs"]
mod ac;

use ac::Contender;

const COLS: [&str; 8] = [
    "system",
    "mimalloc",
    "slab",
    "slab_owner",
    "size_classed",
    "span_heap",
    "span_heap_bulk",
    "bump",
];
/// Forge contenders: the columns after the two baselines.
const FORGE: std::ops::Range<usize> = 2..8;

const FIXED_N: usize = 1024;
const KV_LIVE: usize = 4096;
const KV_OPS: usize = 4096;
const PHASE_N: usize = 4096;
const FRAG_LONG: usize = 32 << 10;
const FRAG_SHORT: usize = 1024;
const FRAG_OPS: usize = 4096;
/// Ops the memory child runs after building the fragmentation set.
const FRAG_MEM_OPS: usize = 1 << 20;
const XT_OPS: usize = 64 << 10;
const GROW_STEPS: usize = 10;

const REP_TARGET: Duration = Duration::from_millis(20);

/// One contender on one workload: runs the workload once.
struct Case {
    col: usize,
    ops: usize,
    run: Box<dyn FnMut()>,
}

fn case(col: &str, ops: usize, run: impl FnMut() + 'static) -> Case {
    Case {
        col: COLS.iter().position(|c| *c == col).unwrap(),
        ops,
        run: Box::new(run),
    }
}

/// Frees a churn workload's live set when its case is dropped.
struct Owned<C: Contender, W> {
    c: C,
    w: Option<W>,
    fin: fn(W, &mut C),
}

impl<C: Contender, W> Drop for Owned<C, W> {
    fn drop(&mut self) {
        if let Some(w) = self.w.take() {
            (self.fin)(w, &mut self.c);
        }
    }
}

fn fixed<C: Contender + 'static>(col: &str, size: usize, c: C) -> Case {
    let mut w = ac::FixedChurn::new(size, FIXED_N);
    case(col, FIXED_N, move || w.run(&c))
}

fn fixed_cases<const N: usize>() -> Vec<Case> {
    vec![
        fixed("system", N, ac::Sys),
        fixed("mimalloc", N, ac::Mi),
        fixed("slab", N, ac::slab::<N>(FIXED_N)),
        fixed("slab_owner", N, ac::slab_owner::<N>(FIXED_N)),
        fixed("size_classed", N, ac::size_classed_8(FIXED_N as u32)),
        fixed("span_heap", N, ac::span_heap()),
    ]
}

fn kv<C: Contender + 'static>(col: &str, c: C) -> Case {
    let w = ac::KvChurn::new(&c, KV_LIVE);
    let mut o = Owned {
        c,
        w: Some(w),
        fin: ac::KvChurn::finish,
    };
    case(col, KV_OPS, move || {
        let o = &mut o;
        o.w.as_mut().unwrap().run(&o.c, KV_OPS)
    })
}

fn phase<C: Contender + 'static>(col: &str, mut c: C) -> Case {
    let mut w = ac::Phase::new(PHASE_N);
    case(col, PHASE_N, move || w.run(&mut c))
}

fn frag<C: Contender + 'static>(col: &str, c: C) -> Case {
    let w = ac::Frag::new(&c, FRAG_LONG, FRAG_SHORT);
    let mut o = Owned {
        c,
        w: Some(w),
        fin: ac::Frag::finish,
    };
    case(col, FRAG_OPS, move || {
        let o = &mut o;
        o.w.as_mut().unwrap().run(&o.c, FRAG_OPS)
    })
}

fn grow<C: Contender + 'static>(col: &str, bufs: usize, mut c: C) -> Case {
    let mut w = ac::Growth::new(bufs, GROW_STEPS);
    case(col, bufs * GROW_STEPS, move || w.run(&mut c))
}

fn grow_cases(bufs: usize) -> Vec<Case> {
    let bytes = ac::Growth::new(bufs, GROW_STEPS).bytes();
    vec![
        grow("system", bufs, ac::Sys),
        grow("mimalloc", bufs, ac::Mi),
        grow("size_classed", bufs, ac::size_classed_13(2 * bufs as u32)),
        grow("span_heap", bufs, ac::span_heap()),
        grow("bump", bufs, ac::bump(bytes + (64 << 10))),
    ]
}

type Build = fn() -> Vec<Case>;

/// Each workload's cases, built only when it is timed.
fn workloads() -> Vec<(&'static str, Build)> {
    vec![
        ("(a) fixed churn 32 B", fixed_cases::<32>),
        ("(a) fixed churn 512 B", fixed_cases::<512>),
        ("(b) KV churn, 4096 live", || {
            vec![
                kv("system", ac::Sys),
                kv("mimalloc", ac::Mi),
                kv("size_classed", ac::size_classed_13_sized(KV_LIVE)),
                kv("span_heap", ac::span_heap()),
            ]
        }),
        ("(c) phase: 4096 small, free all", || {
            let phase_bytes = ac::Phase::new(PHASE_N).bytes();
            vec![
                phase("system", ac::Sys),
                phase("mimalloc", ac::Mi),
                phase("size_classed", ac::size_classed_8(PHASE_N as u32)),
                phase("span_heap", ac::span_heap()),
                phase("span_heap_bulk", ac::span_bulk()),
                phase("bump", ac::bump(phase_bytes + (64 << 10))),
            ]
        }),
        ("(d) frag: 32k long-lived + churn", || {
            vec![
                frag("system", ac::Sys),
                frag("mimalloc", ac::Mi),
                frag(
                    "size_classed",
                    ac::size_classed_13_sized(FRAG_LONG + FRAG_SHORT),
                ),
                frag("span_heap", ac::span_heap()),
            ]
        }),
        ("(e) cross-thread free, 64 B", || {
            let slab = ac::XtSlab::new();
            vec![
                case("system", XT_OPS, || ac::xt_global(&ac::Sys, XT_OPS)),
                case("mimalloc", XT_OPS, || ac::xt_global(&ac::Mi, XT_OPS)),
                case("slab_owner", XT_OPS, move || slab.run(XT_OPS)),
            ]
        }),
        ("(f) grow 16 B -> 16 KiB, 1 buffer", || grow_cases(1)),
        ("(f) grow 16 B -> 16 KiB, 16 buffers", || grow_cases(16)),
    ]
}

/// Minimum over `reps` interleaved repetitions of the mean ns/op.
fn time(cases: &mut [Case], reps: usize) -> Vec<f64> {
    let iters: Vec<u32> = cases
        .iter_mut()
        .map(|c| {
            (c.run)(); // warm-up
            let t = Instant::now();
            (c.run)();
            let one = t.elapsed().max(Duration::from_nanos(1));
            (REP_TARGET.as_nanos() / one.as_nanos()).clamp(1, 1 << 20) as u32
        })
        .collect();
    let mut best = vec![f64::INFINITY; cases.len()];
    for _ in 0..reps {
        for (i, c) in cases.iter_mut().enumerate() {
            let t = Instant::now();
            for _ in 0..iters[i] {
                (c.run)();
            }
            let ns = t.elapsed().as_nanos() as f64 / (f64::from(iters[i]) * c.ops as f64);
            best[i] = best[i].min(ns);
        }
    }
    best
}

// ---------------------------------------------------------------- memory

/// (current, peak) resident bytes of this process.
#[cfg(windows)]
fn rss() -> Option<(usize, usize)> {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut Counters,
            cb: u32,
        ) -> i32;
    }
    let mut c = Counters {
        cb: size_of::<Counters>() as u32,
        ..Counters::default()
    };
    // SAFETY: a pseudo-handle for this process and a correctly sized,
    // writable PROCESS_MEMORY_COUNTERS.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (ok != 0).then_some((c.working_set_size, c.peak_working_set_size))
}

#[cfg(target_os = "linux")]
fn rss() -> Option<(usize, usize)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib = |key: &str| -> Option<usize> {
        let line = s.lines().find(|l| l.starts_with(key))?;
        line[key.len()..]
            .trim()
            .trim_end_matches("kB")
            .trim()
            .parse::<usize>()
            .ok()
            .map(|k| k << 10)
    };
    Some((kib("VmRSS:")?, kib("VmHWM:")?))
}

#[cfg(not(any(windows, target_os = "linux")))]
fn rss() -> Option<(usize, usize)> {
    None
}

/// Child process: build the fragmentation set, churn, print
/// `requested current peak` in bytes above the starting resident set.
fn mem_child<C: Contender>(mut c: C) {
    let (base, _) = rss().expect("no RSS on this platform");
    let mut w = ac::Frag::new(&c, FRAG_LONG, FRAG_SHORT);
    w.run(&c, FRAG_MEM_OPS);
    let (cur, peak) = rss().unwrap();
    println!(
        "{} {} {}",
        w.requested(),
        cur.saturating_sub(base),
        peak.saturating_sub(base)
    );
    w.finish(&mut c);
}

fn memory() {
    if rss().is_none() {
        println!("(resident memory not measured on this platform)\n");
        return;
    }
    println!(
        "## (d) resident memory: 32k long-lived + 1024 short-lived KV blocks, \
         {}M churn ops\n",
        FRAG_MEM_OPS >> 20
    );
    println!("Fresh process per contender; bytes above the resident set before the workload.\n");
    println!("| contender | requested live | resident at end | peak resident | end / requested |");
    println!("|---|---:|---:|---:|---:|");
    let exe = std::env::current_exe().unwrap();
    for name in ["system", "mimalloc", "size_classed", "span_heap"] {
        let out = Command::new(&exe)
            .arg(format!("mem={name}"))
            .output()
            .unwrap();
        assert!(out.status.success(), "mem child {name} failed");
        let v: Vec<usize> = String::from_utf8(out.stdout)
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let mib = |b: usize| b as f64 / f64::from(1 << 20);
        println!(
            "| {name} | {:.1} MiB | {:.1} MiB | {:.1} MiB | {:.2}x |",
            mib(v[0]),
            mib(v[1]),
            mib(v[2]),
            v[1] as f64 / v[0] as f64
        );
    }
    println!();
}

// ---------------------------------------------------------------- main

fn main() {
    let arg = |p: &str| std::env::args().find_map(|a| a.strip_prefix(p).map(String::from));
    if let Some(m) = arg("mem=") {
        match m.as_str() {
            "system" => mem_child(ac::Sys),
            "mimalloc" => mem_child(ac::Mi),
            "span_heap" => mem_child(ac::span_heap()),
            "size_classed" => mem_child(ac::size_classed_13_sized(FRAG_LONG + FRAG_SHORT)),
            _ => panic!("unknown contender {m}"),
        }
        return;
    }
    let quick = std::env::args().any(|a| a == "quick");
    let reps = if quick { 3 } else { 15 };

    println!(
        "# Allocator comparison ({} {}, {} threads available; min of {reps} repetitions)\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(0, |n| n.get()),
    );
    println!("## ns/op (lower is better; `-`: the workload does not fit the allocator)\n");
    let mut header = String::from("| workload |");
    let mut rule = String::from("|---|");
    for c in COLS {
        header += &format!(" {c} |");
        rule += "---:|";
    }
    println!("{header} best forge / mimalloc | best forge / system |");
    println!("{rule}---:|---:|");
    for (name, build) in workloads() {
        let mut cases = build();
        let t = time(&mut cases, reps);
        let mut cells = [None; COLS.len()];
        for (c, ns) in cases.iter().zip(&t) {
            cells[c.col] = Some(*ns);
        }
        drop(black_box(cases));
        let best_forge = cells[FORGE]
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut line = format!("| {name} |");
        for c in cells {
            line += &match c {
                Some(ns) => format!(" {ns:.1} |"),
                None => " - |".into(),
            };
        }
        let ratio = |base: Option<f64>| match base {
            Some(b) if best_forge.is_finite() => format!(" {:.2}x |", best_forge / b),
            _ => " - |".into(),
        };
        line += &ratio(cells[1]);
        line += &ratio(cells[0]);
        println!("{line}");
    }
    println!();
    memory();
    println!(
        "`size_classed` uses per-class slot counts sized to the KV mix \
         (`with_class_slots`): it reserves {:.1} MiB for (b) and {:.1} MiB for (d). \
         With one count for every class, (b) needed {} MiB.",
        ac::size_classed_13_sized_bytes(KV_LIVE) as f64 / (1 << 20) as f64,
        ac::size_classed_13_sized_bytes(FRAG_LONG + FRAG_SHORT) as f64 / (1 << 20) as f64,
        (KV_LIVE * (128 << 10) + (128 << 10)) >> 20,
    );
}
