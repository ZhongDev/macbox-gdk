//! What synchronising compute work costs on the Metal backend, with no title
//! running: barriers, encoder changes, indirect dispatches and command
//! buffers, recorded through the real [`Stream`] and run by the real bridge,
//! with title memory reached through the page table.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib sync_bench -- --ignored --nocapture`
//!
//! Three parts: 1,000 small dispatches with one thing between each two of
//! them; phases of four dispatches of which one runs longer, with and
//! without a barrier between phases; and a made-up frame with the counts a
//! busy open-world frame has (about 1,350 direct and 1,350 indirect
//! dispatches, 700 barriers, 100 compute encoders, 18 command buffers), as
//! it is and with one kind of synchronisation taken out. The bridge's own
//! switches (`MACBOX_METAL_SERIAL_COMPUTE`, `MACBOX_METAL_STATS`) are set for
//! a whole run: compare the frame's first line between runs. What a barrier
//! orders in the made-up frame is not known from it: leaving barriers out
//! shows the most that could be won, not what a title allows.
//!
//! Times are the GPU's own (`GPUStartTime` to `GPUEndTime`, summed over the
//! command buffers), a figure the median over the rounds, each round running
//! every variant once, forwards and backwards in turn.
//! `MACBOX_BENCH_ROUNDS` sets the rounds (30); `MACBOX_BENCH_PART=frame`
//! runs the made-up frame alone.

use std::time::{Duration, Instant};

use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

use crate::metal::stream::{Attachment, Indirect, Stream};
use crate::metal::{ComputePipeline, Handle, Metal, TextureArgs, memory, pages};

const PROGRAMS: [&[u8]; 8] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/metal-sync-bench-0.dxil")),
    include_bytes!(concat!(env!("OUT_DIR"), "/metal-sync-bench-1.dxil")),
    include_bytes!(concat!(env!("OUT_DIR"), "/metal-sync-bench-2.dxil")),
    include_bytes!(concat!(env!("OUT_DIR"), "/metal-sync-bench-3.dxil")),
    include_bytes!(concat!(env!("OUT_DIR"), "/metal-sync-bench-4.dxil")),
    include_bytes!(concat!(env!("OUT_DIR"), "/metal-sync-bench-5.dxil")),
    include_bytes!(concat!(env!("OUT_DIR"), "/metal-sync-bench-6.dxil")),
    include_bytes!(concat!(env!("OUT_DIR"), "/metal-sync-bench-7.dxil")),
];
/// Bytes a dispatch reads or writes at most (16,384 dwords).
const SPAN: usize = 64 << 10;
/// Spans of memory the dispatches write, in turn.
const SPANS: usize = 64;

/// Committed memory the GPU reads as title memory, kept to the process's end.
fn title_memory(len: usize) -> &'static mut [u32] {
    // SAFETY: a plain allocation of fresh pages, never freed.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!at.is_null(), "no {len} bytes");
    memory::wrap(at as usize, len);
    pages::name_buffer(at as u64, len as u64);
    // SAFETY: those pages; the CPU writes them only while the GPU is done.
    unsafe { std::slice::from_raw_parts_mut(at.cast(), len / 4) }
}

/// One dispatch: its program, its groups, the turns of its threads and of
/// its first group's, and whether it is indirect.
#[derive(Clone, Copy)]
struct Work {
    program: usize,
    groups: u32,
    turns: u32,
    slow: u32,
    indirect: bool,
}

struct Bench {
    m: &'static Metal,
    pipelines: Vec<ComputePipeline>,
    heap: Handle,
    table: u64,
    from: u64,
    to: u64,
    /// Indirect records: record n has n groups in x.
    records: Handle,
    small: Handle,
    target: Handle,
    /// Dispatches recorded, for the next one's place.
    count: usize,
}

const RECORDS: u32 = 4096;

impl Bench {
    fn new() -> Bench {
        // Only ever run on purpose: no skipping.
        let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
        let layout = RootLayout {
            params: vec![
                Param { kind: ParamKind::Constants { dwords: 8 }, register: 0, space: 0, visibility: Visibility::All },
                Param { kind: ParamKind::Srv, register: 0, space: 2, visibility: Visibility::All },
            ],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        }
        .serialize();
        let pipelines = PROGRAMS
            .iter()
            .map(|code| m.compute_pipeline(&with_root_signature(code, &layout).expect("container"), true).expect("pipeline"))
            .collect();
        let from = title_memory(SPAN).as_ptr() as u64;
        let to = title_memory(SPAN * SPANS).as_ptr() as u64;
        // Kept to the process's end, as the memory is.
        let heap = Box::leak(Box::new(crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin")));
        let (table, _) = heap.memory().expect("the twin's page table");
        let records = m.new_buffer(SPAN).expect("records");
        // SAFETY: the buffer's own shared memory, before any use of it.
        let words = unsafe { std::slice::from_raw_parts_mut(records.cpu as *mut u32, SPAN / 4) };
        for (n, r) in words.chunks_exact_mut(4).enumerate() {
            r.copy_from_slice(&[n as u32, 1, 1, 0]);
        }
        let small = m.new_buffer(SPAN).expect("a small buffer").handle;
        let target = m
            .texture(TextureArgs { kind: 2, format: crate::metal::format::mtl::RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 2, ..Default::default() })
            .expect("target")
            .handle;
        Bench { m, pipelines, heap: heap.handle(), table, from, to, records: records.handle, small, target, count: 0 }
    }

    fn dispatch(&mut self, s: &mut Stream, w: Work) {
        let to = self.to + (self.count % SPANS * SPAN) as u64;
        self.count += 1;
        let mut arguments = Vec::with_capacity(40);
        for v in [self.from as u32, (self.from >> 32) as u32, to as u32, (to >> 32) as u32, w.turns, w.slow, 0, 0] {
            arguments.extend(v.to_le_bytes());
        }
        arguments.extend(self.table.to_le_bytes());
        let p = &self.pipelines[w.program % self.pipelines.len()];
        if w.indirect {
            assert!(w.groups < RECORDS);
            let what = Indirect::Dispatch { pipeline: p.handle, threads: p.threads, heaps: (self.heap, 0), arguments: &arguments };
            s.indirect(what, (self.records, u64::from(w.groups) * 16), 16, 1, None, 1 << 20);
        } else {
            s.dispatch(p.handle, p.threads, (self.heap, 0), &arguments, [w.groups, 1, 1]);
        }
    }

    fn fill(&self, s: &mut Stream) {
        s.fill(self.small, 0, 256, 1);
    }

    fn pass(&self, s: &mut Stream) {
        let a = Attachment { texture: self.target, load: 1, ..Default::default() };
        s.pass(&[(a, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.end_pass();
    }

    /// Runs the streams, one command buffer each; the GPU's microseconds.
    fn run(&self, streams: &mut [Stream]) -> f64 {
        crate::metal::take_gpu_ns();
        let mut serial = 0;
        for s in streams.iter_mut() {
            serial = self.m.submit(s).expect("submit");
        }
        assert!(self.m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        assert_eq!(self.m.errors(), 0, "a command buffer ended in an error");
        let since = Instant::now();
        // The library adds each buffer's time before it is counted as done.
        loop {
            match crate::metal::take_gpu_ns() {
                0 if since.elapsed() < Duration::from_secs(2) => std::thread::yield_now(),
                0 => panic!("no GPU time came back"),
                ns => return ns as f64 / 1e3,
            }
        }
    }

    /// The median time of each set of streams, in microseconds, and of each
    /// round's difference to the first set.
    fn compare(&self, sets: &mut [Vec<Stream>], rounds: usize) -> Vec<(f64, f64)> {
        let mut times = vec![Vec::new(); sets.len()];
        for r in 0..rounds {
            for k in 0..sets.len() {
                let k = if r % 2 == 0 { k } else { sets.len() - 1 - k };
                times[k].push(self.run(&mut sets[k]));
            }
        }
        let first = times[0].clone();
        times
            .iter()
            .map(|t| (median(t.clone()), median(t.iter().zip(&first).map(|(a, b)| a - b).collect())))
            .collect()
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32 % n
    }
}

/// What stands between two dispatches of the first part.
#[derive(Clone, Copy, PartialEq)]
enum Between {
    Nothing,
    Barrier,
    Pipeline,
    Fill,
    BarrierFill,
    Pass,
    Submit,
}

const BETWEEN: [(&str, Between, bool, bool); 12] = [
    ("nothing (us a dispatch)", Between::Nothing, false, false),
    ("a barrier", Between::Barrier, false, false),
    ("another pipeline: the automatic barrier", Between::Pipeline, false, false),
    ("a fill: blit encoder, two fences", Between::Fill, false, false),
    ("a barrier, then a fill", Between::BarrierFill, false, false),
    ("a 64x64 clear pass, two fences", Between::Pass, false, false),
    ("a new command buffer", Between::Submit, false, false),
    ("indirect, nothing", Between::Nothing, true, false),
    ("indirect, another pipeline (no barrier)", Between::Pipeline, true, false),
    ("indirect, a barrier", Between::Barrier, true, false),
    ("indirect of 0 groups, nothing", Between::Nothing, true, true),
    ("indirect of 0 groups, a barrier", Between::Barrier, true, true),
];

/// One dispatch of the made-up frame and what comes before it.
struct Step {
    work: Work,
    barrier: bool,
    /// A blit, a pass or a command buffer before it, and a barrier before those.
    split: Option<Between>,
}

/// The frame: 100 compute encoders of 27 dispatches; a barrier before 23 in
/// 100 and before every encoder's end; 24 long dispatches; `empty` in ten of
/// the indirect ones have no groups; the direct ones change pipeline one
/// time in six.
fn frame(empty: u32) -> Vec<Step> {
    let mut rng = Rng(0xF2A3E);
    let mut program = 0;
    (0..2700u32)
        .map(|n| {
            let indirect = rng.below(2) == 0;
            if indirect || rng.below(6) == 0 {
                program = rng.below(8) as usize;
            }
            let long = n % 112 == 50;
            let groups = if long {
                2048
            } else if indirect && rng.below(10) < empty {
                0
            } else {
                1 << rng.below(8)
            };
            let turns = if long { 2000 + rng.below(8000) } else { 20 << rng.below(5) };
            let split = (n > 0 && n.is_multiple_of(27)).then(|| match n / 27 % 6 {
                0 => Between::Submit,
                1 | 2 => Between::Fill,
                _ => Between::Pass,
            });
            Step { work: Work { program, groups, turns, slow: turns, indirect: indirect && !long }, barrier: rng.below(100) < 23, split }
        })
        .collect()
}

/// What a variant of the frame leaves out or changes.
#[derive(Clone, Copy, PartialEq)]
enum Cut {
    None,
    BeforeEncoderEnd,
    EveryTenth,
    EveryBarrier,
    Blits,
    Indirect,
    Buffers,
}

const CUTS: [(&str, Cut); 8] = [
    ("the frame", Cut::None),
    ("the frame again", Cut::None),
    ("no barrier right before an encoder ends", Cut::BeforeEncoderEnd),
    ("one barrier in ten left out", Cut::EveryTenth),
    ("no explicit barrier (a bound, not allowed)", Cut::EveryBarrier),
    ("no blits between dispatches", Cut::Blits),
    ("indirect dispatches as direct ones, with their automatic barriers", Cut::Indirect),
    ("one command buffer", Cut::Buffers),
];

/// The barriers the bridge runs in compute encoders, as its default mode
/// decides: explicit ones where a dispatch came since the last, automatic
/// ones where a direct dispatch then changes the pipeline.
#[derive(Default)]
struct Count {
    explicit: usize,
    automatic: usize,
    dirty: bool,
    program: Option<usize>,
}

impl Count {
    fn barrier(&mut self) {
        self.explicit += usize::from(std::mem::take(&mut self.dirty));
    }

    fn encoder_ends(&mut self) {
        (self.dirty, self.program) = (false, None);
    }

    fn dispatch(&mut self, w: &Work) {
        if !w.indirect && self.dirty && self.program.is_some_and(|p| p != w.program) {
            self.automatic += 1;
        }
        (self.dirty, self.program) = (true, Some(w.program));
    }
}

fn record(b: &mut Bench, steps: &[Step], cut: Cut) -> (Vec<Stream>, Count) {
    let mut out = vec![Stream::default()];
    let (mut seen, mut count) = (0, Count::default());
    for step in steps {
        let mut s = out.pop().expect("a stream");
        if let Some(split) = step.split {
            // As the title's copies and passes come: after a barrier.
            if cut != Cut::BeforeEncoderEnd && cut != Cut::EveryBarrier {
                s.barrier();
                count.barrier();
            }
            if !(split == Between::Fill && cut == Cut::Blits || split == Between::Submit && cut == Cut::Buffers) {
                count.encoder_ends();
            }
            match split {
                Between::Fill if cut != Cut::Blits => b.fill(&mut s),
                Between::Pass => b.pass(&mut s),
                Between::Submit if cut != Cut::Buffers => {
                    out.push(std::mem::take(&mut s));
                }
                _ => {}
            }
        }
        if step.barrier {
            seen += 1;
            if cut != Cut::EveryBarrier && !(cut == Cut::EveryTenth && seen % 10 == 0) {
                s.barrier();
                count.barrier();
            }
        }
        let mut w = step.work;
        if cut == Cut::Indirect && w.groups > 0 {
            w.indirect = false;
        }
        count.dispatch(&w);
        b.dispatch(&mut s, w);
        out.push(s);
    }
    (out, count)
}

/// The third part.
fn made_up_frame(b: &mut Bench, rounds: usize) {
    for empty in [0, 5, 9] {
        let steps = frame(empty);
        let mut sets = Vec::new();
        let mut counts = Vec::new();
        for (_, cut) in CUTS {
            let (streams, count) = record(b, &steps, cut);
            counts.push((streams.len(), count));
            sets.push(streams);
        }
        println!("the made-up frame, {empty} in ten indirect dispatches empty: ms, ms against the frame");
        for (((what, _), (buffers, count)), (time, less)) in CUTS.iter().zip(counts).zip(b.compare(&mut sets, rounds)) {
            println!(
                "  {:7.2} {:+7.2}  {what} ({}+{} barriers, {buffers} command buffers)",
                time / 1e3,
                less / 1e3,
                count.explicit,
                count.automatic
            );
        }
    }
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn compute_synchronisation() {
    let mut b = Bench::new();
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(30usize).max(1);

    let small = |groups, turns| Work { program: 0, groups, turns, slow: turns, indirect: false };
    // Two seconds of work bring the clocks up.
    let mut s = Stream::default();
    for _ in 0..200 {
        b.dispatch(&mut s, small(1024, 400));
    }
    let mut warm = [s];
    let since = Instant::now();
    while since.elapsed() < Duration::from_secs(2) {
        b.run(&mut warm);
    }

    if std::env::var("MACBOX_BENCH_PART").is_ok_and(|v| v == "frame") {
        return made_up_frame(&mut b, rounds);
    }
    const N: usize = 1000;
    let sizes = [(1, 1), (16, 50), (64, 50), (256, 100)];
    println!("{N} dispatches, us added a dispatch by what stands between them; groups/turns {sizes:?}");
    let mut columns = Vec::new();
    for (groups, turns) in sizes {
        let mut sets = Vec::new();
        for (_, between, indirect, empty) in BETWEEN {
            let mut streams = vec![Stream::default()];
            for n in 0..N {
                let mut s = streams.pop().expect("a stream");
                if n > 0 {
                    match between {
                        Between::Barrier => s.barrier(),
                        Between::Fill => b.fill(&mut s),
                        Between::BarrierFill => {
                            s.barrier();
                            b.fill(&mut s);
                        }
                        Between::Pass => b.pass(&mut s),
                        // A tenth as often: a buffer costs the CPU far more.
                        Between::Submit if n % 10 == 0 => streams.push(std::mem::take(&mut s)),
                        _ => {}
                    }
                }
                let program = if between == Between::Pipeline { n % 2 } else { 0 };
                b.dispatch(&mut s, Work { program, indirect, groups: if empty { 0 } else { groups }, ..small(groups, turns) });
                streams.push(s);
            }
            sets.push(streams);
        }
        columns.push(b.compare(&mut sets, rounds));
    }
    for (k, (what, between, ..)) in BETWEEN.iter().enumerate() {
        let times = if *between == Between::Submit { (N / 10 - 1) as f64 } else { (N - 1) as f64 };
        let row: String =
            columns.iter().map(|c| if k == 0 { format!("{:9.2}", c[0].0 / N as f64) } else { format!("{:+9.2}", c[k].1 / times) }).collect();
        println!("  {row}  {what}");
    }

    println!("250 phases of 4 dispatches of 64 groups, one group of one of them longer: us a barrier between phases adds");
    for slow in [50, 1000, 2000, 4000, 8000, 16000] {
        let mut sets = Vec::new();
        for barrier in [false, true] {
            let mut s = Stream::default();
            for n in 0..N {
                if barrier && n > 0 && n % 4 == 0 {
                    s.barrier();
                }
                b.dispatch(&mut s, Work { slow: if n % 4 == 1 { slow } else { 50 }, ..small(64, 50) });
            }
            sets.push(vec![s]);
        }
        // The long group with nothing beside it.
        let mut s = Stream::default();
        for _ in 0..100 {
            s.barrier();
            b.dispatch(&mut s, small(1, slow));
        }
        sets.push(vec![s]);
        let t = b.compare(&mut sets, rounds);
        println!("  the long group alone {:7.2} us: {:+7.2} us", t[2].0 / 100.0, t[1].1 / 249.0);
    }

    made_up_frame(&mut b, rounds);
}
