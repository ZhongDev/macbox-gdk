//! What recording a draw and a dispatch costs a title's threads on the Metal
//! backend, and what naming memory again costs at submission, with no title
//! running.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib record_bench -- --ignored --nocapture`
//!
//! One, four and eight threads record a list each, through the method slots
//! a title calls: per draw a table of 13 views and one of a texture, root
//! constants, a root view, a vertex and an index buffer, the draw, and every
//! fourth draw a pipeline; after the draws dispatches with a table of three
//! views. The pipelines are real (`list_bench::gfx10`): the pixel shader reads
//! all of these, through six root parameters of its own (four tables, root
//! constants, a root view), the vertex shader two tables. There are 64 of each
//! kind, as a frame goes from one to the next.
//!
//! Each count of threads runs four ways in turn: the draws' tables written
//! anew before each draw or unchanged since an earlier frame, and the
//! processor's caches as the draw before left them or with 32 KiB of other
//! memory read in between, as a title does between two draws. Neither the
//! writes nor the reads are in the times. The new views are half constant
//! buffer views and half placed buffers of a pool, written as bytes, as the
//! title copies them.
//!
//! The times come from the processor's time stamp around each call, some 10
//! ns a call too many; the binding (`Recording::arguments_into`) is timed
//! inside the draw and the dispatch.
//!
//! Then a list as recorded above has its addresses named again
//! (`Stream::resolved`), with nothing moved, one address in a hundred moved,
//! and all.
//!
//! Not modelled: indirect draws and dispatches, mesh shaders, barriers and
//! copies between draws, and pipelines of many shapes. The logs of a title
//! have about 5,400 draws and 900 dispatches a frame, and 52 to 86 lists a
//! frame named again in 0.2 ms (0.8 in the upper quartile).
//!
//! `RECORD_BENCH_ROUNDS` (100) frames of each way, `RECORD_BENCH_DRAWS` (300)
//! draws a list. Less than a minute. `MACBOX_SPLIT_LOCKS=0` and
//! `MACBOX_STREAM_REUSE=0` go back to one lock for all threads each time, and
//! to new memory for each list; both show most with four and eight threads.

use std::cell::Cell;
use std::sync::Barrier;
use std::time::{Duration, Instant};

use crate::list_bench::*;
use crate::metal::memory;
use crate::object::{Iid, S_OK, This};

/// The processor's time stamp: a few ns to read where the clock costs a call
/// of Wine's.
fn stamp() -> u64 {
    // SAFETY: every x86-64 processor has it.
    unsafe { core::arch::x86_64::_rdtsc() }
}

thread_local! {
    /// Ticks spent in `arguments_into`, and its calls.
    static ARGUMENTS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Times a call of `arguments_into` until dropped.
pub(crate) struct Arguments(u64);

impl Arguments {
    pub(crate) fn start() -> Arguments {
        Arguments(stamp())
    }
}

impl Drop for Arguments {
    fn drop(&mut self) {
        let took = stamp() - self.0;
        ARGUMENTS.with(|a| a.set((a.get().0 + took, a.get().1 + 1)));
    }
}

/// The calls timed, then what of the draws and dispatches was binding.
const CALLS: [&str; 10] = [
    "SetPipelineState (every 4th draw)",
    "SetGraphicsRootDescriptorTable, two",
    "IASetVertexBuffers",
    "IASetIndexBuffer",
    "SetGraphicsRoot32BitConstants",
    "SetGraphicsRootConstantBufferView",
    "DrawIndexedInstanced",
    "  of it arguments_into, two stages",
    "a dispatch, its table and constants",
    "  of it arguments_into",
];
const DRAW: usize = 6;
const DRAW_ARGUMENTS: usize = 7;
const DISPATCH: usize = 8;
const DISPATCH_ARGUMENTS: usize = 9;

/// Ticks by call.
type Times = [u64; CALLS.len()];

const THREADS: [u32; 3] = [1, 4, 8];
const MOST: u32 = 8;
const PIPELINES: usize = 64;
/// More views in a draw's table, after its own constants: constant buffers,
/// then buffers.
const MORE: (u32, u32) = (6, 6);
const VIEWS: u32 = 1 + MORE.0 + MORE.1;
/// Slots of a draw's table, the texture's at its end.
const TABLE: u32 = 16;
/// Slots of each thread, and its records to copy from.
const RING: u32 = 32768;
const POOL: u32 = 4096;
const DISPATCHES: u32 = 50;
type Record = [u32; 8];

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// What all threads read.
struct Shared {
    heaps: [This; 2],
    view_cpu: u64,
    view_gpu: u64,
    sampler_gpu: u64,
    graphics: Vec<This>,
    compute: Vec<This>,
    vertices: u64,
    indices: u64,
    texture: Record,
}

/// One title thread's list, memory and records.
struct Thread {
    n: u32,
    allocator: This,
    list: This,
    rtv: u64,
    dsv: u64,
    constants: u64,
    made: Vec<Record>,
    placed: Vec<Record>,
    other: Vec<u64>,
}

// SAFETY: addresses of objects that live for the whole run, only read; each
// thread records its own list.
unsafe impl Sync for Shared {}
// SAFETY: as above.
unsafe impl Sync for Thread {}

#[derive(Clone, Copy)]
struct Way {
    fresh: bool,
    cold: bool,
}

const WAYS: [(&str, Way); 4] = [
    (
        "new tables, cold",
        Way {
            fresh: true,
            cold: true,
        },
    ),
    (
        "new, warm",
        Way {
            fresh: true,
            cold: false,
        },
    ),
    (
        "same, cold",
        Way {
            fresh: false,
            cold: true,
        },
    ),
    (
        "same, warm",
        Way {
            fresh: false,
            cold: false,
        },
    ),
];

impl Thread {
    /// Slot `i` of this thread's part of the heap.
    fn slot(&self, i: u32) -> u64 {
        u64::from(16 + self.n * RING + i) * VIEW
    }

    /// Writes the table of draw `turn` as a title does, by copying records.
    fn write_table(&self, s: &Shared, first: u32, turn: u32) {
        let at = (s.view_cpu + self.slot(first)) as *mut Record;
        for k in 0..VIEWS {
            let record = if k <= MORE.0 {
                self.made[((turn * (MORE.0 + 1) + k) % POOL) as usize]
            } else {
                self.placed[((turn * 7 + k * 61) % POOL) as usize]
            };
            // SAFETY: a slot of this thread's part of our heap.
            unsafe { at.add(k as usize).write_unaligned(record) };
        }
        // SAFETY: as above.
        unsafe { at.add(TABLE as usize - 1).write_unaligned(s.texture) };
    }

    /// Records a frame's list.
    fn record(&self, s: &Shared, way: Way, frame: u32, draws: u32) -> Times {
        let mut t = Times::default();
        let list = self.list;
        let mut time = |call: usize, f: &mut dyn FnMut()| {
            let a = stamp();
            f();
            t[call] += stamp() - a;
        };
        call!(self.allocator, 0x40, fn() -> i32,);
        assert_eq!(
            call!(
                list,
                0x50,
                fn(This, This) -> i32,
                self.allocator,
                std::ptr::null()
            ),
            S_OK
        );
        call!(list, 0x100, fn(u32, *const This), 2, s.heaps.as_ptr());
        call!(list, 0x110, fn(This), std::ptr::null());
        call!(
            list,
            0x190,
            fn(u32, *const u64, i32, *const u64),
            1,
            &self.rtv,
            0,
            &self.dsv
        );
        let viewport = [0.0, 0.0, SIZE as f32, SIZE as f32, 0.0, 1.0f32];
        call!(list, 0xa8, fn(u32, *const [f32; 6]), 1, &viewport);
        call!(
            list,
            0xb0,
            fn(u32, *const [i32; 4]),
            1,
            &[0, 0, SIZE as i32, SIZE as i32]
        );
        call!(list, 0xa0, fn(u32), 4);
        call!(list, 0x120, fn(u32, u64), 0, s.view_gpu);
        call!(list, 0x120, fn(u32, u64), 3, s.sampler_gpu);
        // A table's slots are written again some frames later.
        let tables = RING / TABLE - 1;
        let same = tables - draws;
        ARGUMENTS.set((0, 0));
        let mut seed = self.n * 7919 + frame;
        let other = |from: u32| {
            if way.cold {
                let words = 32 * 1024 / 8;
                let from = (frame * draws + from) as usize * words % (self.other.len() - words);
                std::hint::black_box(
                    self.other[from..from + words]
                        .iter()
                        .step_by(8)
                        .sum::<u64>(),
                );
            }
        };
        for d in 0..draws {
            let turn = frame * draws + d;
            // Each thread is somewhere else in its part, as a title's are:
            // slots 16,384 apart share a lock.
            let table = if way.fresh {
                (turn + self.n * same / MOST) % same
            } else {
                same + d
            } * TABLE;
            if way.fresh {
                self.write_table(s, table, turn);
            }
            other(d);
            if d % 4 == 0 {
                seed = seed.wrapping_mul(0x915f_77f5).wrapping_add(1);
                let pipeline = s.graphics[(seed >> 16) as usize % PIPELINES];
                time(0, &mut || call!(list, 0xc8, fn(This), pipeline));
            }
            let at = s.view_gpu + self.slot(table);
            time(1, &mut || {
                call!(list, 0x120, fn(u32, u64), 1, at);
                call!(
                    list,
                    0x120,
                    fn(u32, u64),
                    2,
                    at + u64::from(TABLE - 1) * VIEW
                );
            });
            let place = u64::from(turn % 256) * 4096;
            let vertices = BufferView {
                address: s.vertices + place,
                size: 96,
                stride_or_format: 32,
            };
            time(2, &mut || {
                call!(
                    list,
                    0x180,
                    fn(u32, u32, *const BufferView),
                    0,
                    1,
                    &vertices
                )
            });
            let indices = BufferView {
                address: s.indices + place,
                size: 6,
                stride_or_format: R16U,
            };
            time(3, &mut || {
                call!(list, 0x178, fn(*const BufferView), &indices)
            });
            let values = [d, frame, 0x3f80_0000, 0];
            time(4, &mut || {
                call!(
                    list,
                    0x140,
                    fn(u32, u32, *const u32, u32),
                    4,
                    4,
                    values.as_ptr(),
                    0
                )
            });
            let view = self.constants + u64::from(turn % POOL) * CONSTANTS;
            time(5, &mut || call!(list, 0x150, fn(u32, u64), 5, view));
            time(DRAW, &mut || {
                call!(list, 0x68, fn(u32, u32, u32, i32, u32), 3, 1, 0, 0, 0)
            });
        }
        let binding = ARGUMENTS.replace((0, 0));
        call!(list, 0x108, fn(This), std::ptr::null());
        let table = s.view_gpu + self.slot(RING - 8);
        for d in 0..DISPATCHES {
            other(draws + d);
            let pipeline = s.compute[(seed as usize + d as usize) % PIPELINES];
            call!(list, 0xc8, fn(This), pipeline);
            time(DISPATCH, &mut || {
                call!(list, 0x118, fn(u32, u64), 0, table);
                call!(
                    list,
                    0x138,
                    fn(u32, u32, *const u32, u32),
                    1,
                    2,
                    [d, 1].as_ptr(),
                    0
                );
                call!(list, 0x70, fn(u32, u32, u32), 1, 1, 1);
            });
        }
        t[DRAW_ARGUMENTS] = binding.0;
        t[DISPATCH_ARGUMENTS] = ARGUMENTS.get().0;
        assert_eq!(call!(list, 0x48, fn() -> i32,), S_OK);
        t
    }
}

/// What `make` puts at the address it is given.
fn made(make: impl FnOnce(*mut This) -> i32) -> This {
    let mut out = std::ptr::null();
    assert_eq!(make(&mut out), S_OK);
    out
}

/// A buffer whose memory Metal has, as it has the title's.
fn wrapped(bytes: u64) -> u64 {
    let at = address(resource(2, buffer(bytes, 0), GENERIC_READ, None));
    memory::wrap(at as usize, bytes as usize);
    assert!(
        memory::translate(at, bytes).is_some(),
        "the buffer is wrapped"
    );
    at
}

fn new_thread(n: u32, s: &Shared, staging: u64, rtv: u64, dsv: u64) -> Thread {
    let device = crate::device::device();
    let allocator = made(|out| {
        call!(
            device,
            0x48,
            fn(u32, *const Iid, *mut This) -> i32,
            0,
            &ALLOCATOR,
            out
        )
    });
    let list = made(|out| {
        call!(
            device,
            0x60,
            fn(u32, u32, This, This, *const Iid, *mut This) -> i32,
            0,
            0,
            allocator,
            std::ptr::null(),
            &LIST,
            out
        )
    });
    assert_eq!(call!(list, 0x48, fn() -> i32,), S_OK);
    let clear = |format, value| Some(ClearValue { format, value });
    let target = resource(1, texture(RGBA8, 1), RENDER_TARGET, clear(RGBA8, [0.0; 4]));
    let depth = resource(
        1,
        texture(D32, 2),
        DEPTH_WRITE,
        clear(D32, [1.0, 0.0, 0.0, 0.0]),
    );
    call!(
        device,
        0xa0,
        fn(This, *const u8, u64),
        target,
        std::ptr::null(),
        rtv
    );
    call!(
        device,
        0xa8,
        fn(This, *const u8, u64),
        depth,
        std::ptr::null(),
        dsv
    );
    // The records it copies: constant buffer views of its own memory, and
    // views of buffers placed in 64 pieces of memory.
    let read = |at: u64| {
        // SAFETY: a slot of our heap.
        unsafe { (at as *const Record).read_unaligned() }
    };
    let constants = wrapped(u64::from(POOL) * CONSTANTS);
    let pieces: Vec<u64> = (0..64).map(|_| wrapped(1 << 16)).collect();
    let at = staging + u64::from(n * 2 * POOL) * VIEW;
    let mut t = Thread {
        n,
        allocator,
        list,
        rtv,
        dsv,
        constants,
        made: Vec::new(),
        placed: Vec::new(),
        other: vec![1; (32 << 20) / 8],
    };
    for k in 0..u64::from(POOL) {
        let desc = [constants + k * CONSTANTS, CONSTANTS];
        call!(device, 0x88, fn(*const [u64; 2], u64), &desc, at + k * VIEW);
        t.made.push(read(at + k * VIEW));
        let place = pieces[k as usize % pieces.len()] + (k / 64) * 1024;
        let mut words = [0u32; 14];
        (words[0], words[4]) = (1, 1024);
        let mut desc = [0u32; 16];
        // 600 kinds of view.
        desc[..10].copy_from_slice(&[0, 1, 0x1688, 0, 0, 0, 1 + (k % 60) as u32, 16, 0, 0]);
        desc[4] = (k % 10) as u32;
        (desc[10], desc[11]) = (place as u32, (place >> 32) as u32);
        let slot = at + (u64::from(POOL) + k) * VIEW;
        crate::descriptor::create_placed_srv(device, &words, &desc, slot);
        t.placed.push(read(slot));
    }
    // The dispatches' table.
    let table = s.view_cpu + t.slot(RING - 8);
    let srv = [RGBA8, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
    let shown = resource(1, texture(RGBA8, 4), UNORDERED, None);
    let output = resource(1, buffer(u64::from(SIZE * SIZE * 16), 4), UNORDERED, None);
    let input = resource(1, texture(RGBA8, 0), PIXEL, None);
    call!(
        device,
        0x90,
        fn(This, *const [u32; 10], u64),
        input,
        &srv,
        table
    );
    let uav = [RGBA8, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    call!(
        device,
        0x98,
        fn(This, This, *const [u32; 10], u64),
        shown,
        std::ptr::null(),
        &uav,
        table + VIEW
    );
    let raw = [R32_TYPELESS, 1, 0, 0, SIZE * SIZE * 4, 0, 0, 0, 1, 0];
    call!(
        device,
        0x98,
        fn(This, This, *const [u32; 10], u64),
        output,
        std::ptr::null(),
        &raw,
        table + 2 * VIEW
    );
    // Every draw's table once, for the way that leaves them.
    for table in 0..RING / TABLE - 1 {
        t.write_table(s, table * TABLE, table);
    }
    t
}

/// The addresses a recorded list names, found again: as submissions do, and
/// by a list of them all, as they did.
fn named_again(list: This, tick: f64) {
    let segments = crate::list::metal::segments(list);
    let stream = &segments
        .iter()
        .max_by_key(|s| s.stream.commands())
        .expect("a recorded list")
        .stream;
    const TIMES: usize = 4000;
    let asked = Cell::new(0u64);
    println!(
        "naming a list's addresses again at submission (us a list, medians of {TIMES} in turn)"
    );
    println!("  {:>8} {:>8}", "by list", "as it is");
    for (name, one_in) in [
        ("nothing moved", u64::MAX),
        ("one address in 100 moved", 100),
        ("all moved", 1),
    ] {
        let mut took = [const { Vec::new() }; 2];
        for n in 0..2 * TIMES {
            let in_place = (n + n / 2) % 2;
            asked.set(0);
            let resolve = |va: u64, len: u64, root: bool| {
                asked.set(asked.get() + 1);
                let mut place = if root {
                    memory::resolve_root_view(va)
                } else {
                    memory::resolve(va, len)
                };
                if asked.get().is_multiple_of(one_in) {
                    // As if in another buffer now.
                    (place.0, place.2, place.3) = (place.0 ^ 8, place.2 + 64, place.3 + 64);
                }
                place
            };
            let _building = memory::BUILDING.read();
            let _cache = memory::WrapCacheGuard::enter();
            let a = stamp();
            let (found, pins) = memory::collecting(|| {
                if in_place == 1 {
                    stream.resolved(resolve)
                } else {
                    stream.resolved_by_list(resolve)
                }
            });
            took[in_place].push((stamp() - a) as f64 * tick / 1e3);
            assert_eq!(found.is_some(), one_in <= asked.get(), "{name}");
            drop((found, pins));
        }
        let [before, now] = took.map(median);
        println!("  {before:8.1} {now:8.1}  {name}");
    }
    println!(
        "  ({} commands, {} addresses)",
        stream.commands(),
        asked.get()
    );
}

#[test]
#[ignore = "a benchmark: an idle machine, in release, run alone"]
fn recording() {
    // What a title runs with (`tools/macos/run.sh`); off in tests.
    if std::env::var_os("MACBOX_VIEW_INLINE").is_none() {
        // SAFETY: run alone, before any other thread of ours is there.
        unsafe { std::env::set_var("MACBOX_VIEW_INLINE", "all") };
    }
    if !crate::metal::on() || crate::metal::metal().is_none() {
        println!("SKIPPED recording: no Metal bridge");
        return;
    }
    let rounds = env("RECORD_BENCH_ROUNDS", 100).max(1);
    let draws = env("RECORD_BENCH_DRAWS", 300).clamp(4, 900) / 4 * 4;
    let device = crate::device::device();
    let (views, view_cpu, view_gpu) = heap(0, 16 + RING * MOST, true);
    let (samplers, sampler_cpu, sampler_gpu) = heap(1, 16, true);
    let (_, staging, _) = heap(0, 2 * POOL * MOST, false);
    let (_, rtvs, _) = heap(2, MOST, false);
    let (_, dsvs, _) = heap(3, MOST, false);
    let scene = wrapped(1 << 16);
    call!(
        device,
        0x88,
        fn(*const [u64; 2], u64),
        &[scene, CONSTANTS],
        view_cpu
    );
    let tex = resource(1, texture(RGBA8, 0), PIXEL, None);
    let srv = [RGBA8, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
    call!(
        device,
        0x90,
        fn(This, *const [u32; 10], u64),
        tex,
        &srv,
        staging
    );
    // SAFETY: the slot just written.
    let shown = unsafe { (staging as *const Record).read_unaligned() };
    let sampler = [0x15u32, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, f32::MAX.to_bits()];
    call!(
        device,
        0xb0,
        fn(*const [u32; 13], u64),
        &sampler,
        sampler_cpu
    );
    let (vertex, pixel) = (
        gfx10::vertex_container(),
        gfx10::pixel_container(MORE.0, MORE.1),
    );
    let shader = gfx10::compute_container();
    let s = Shared {
        heaps: [views, samplers],
        view_cpu,
        view_gpu,
        sampler_gpu,
        graphics: (0..PIPELINES)
            .map(|_| graphics_pipeline(&vertex, &pixel))
            .collect(),
        compute: (0..PIPELINES).map(|_| compute_pipeline(&shader)).collect(),
        vertices: wrapped(1 << 20),
        indices: wrapped(1 << 20),
        texture: shown,
    };
    let workers: Vec<Thread> = (0..MOST)
        .map(|n| {
            new_thread(
                n,
                &s,
                staging,
                rtvs + u64::from(n) * 128,
                dsvs + u64::from(n) * 128,
            )
        })
        .collect();
    let queue = made(|out| {
        call!(
            device,
            0x40,
            fn(*const u32, *const Iid, *mut This) -> i32,
            [0u32; 4].as_ptr(),
            &QUEUE,
            out
        )
    });
    let fence = made(|out| {
        call!(
            device,
            0x120,
            fn(u64, u32, *const Iid, *mut This) -> i32,
            0,
            0,
            &FENCE,
            out
        )
    });
    let mut value = 0;
    // Submits the first `n` lists and waits for the GPU: us in the call.
    let mut submit = |n: u32| {
        let lists: Vec<This> = workers[..n as usize].iter().map(|w| w.list).collect();
        let began = Instant::now();
        call!(queue, 0x50, fn(u32, *const This), n, lists.as_ptr());
        let took = began.elapsed().as_secs_f64() * 1e6;
        value += 1;
        call!(queue, 0x70, fn(This, u64) -> i32, fence, value);
        call!(
            fence,
            0x48,
            fn(u64, *mut u8) -> i32,
            value,
            std::ptr::null_mut()
        );
        took
    };
    // Unmeasured, until every pipeline is there.
    let began = Instant::now();
    let mut frame = 0;
    loop {
        for w in &workers {
            w.record(&s, WAYS[0].1, frame, draws);
        }
        frame += 1;
        submit(MOST);
        let missing = s
            .graphics
            .iter()
            .chain(&s.compute)
            .filter(|&&p| crate::pipeline::metal_pipeline(p).is_none())
            .count();
        if missing == 0 && frame > 2 {
            break;
        }
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "{missing} pipelines are not made"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let commands: usize = crate::list::metal::segments(workers[0].list)
        .iter()
        .map(|s| s.stream.commands())
        .sum();
    assert!(
        commands > (draws + DISPATCHES) as usize,
        "the draws are recorded ({commands} commands)"
    );
    let (a, at) = (stamp(), Instant::now());
    std::thread::sleep(Duration::from_millis(100));
    let tick = at.elapsed().as_nanos() as f64 / (stamp() - a) as f64;

    println!(
        "recording: ns a draw or dispatch (medians of {rounds} frames of {draws} draws and {DISPATCHES} dispatches a thread)"
    );
    for threads in THREADS {
        // By way: each thread's times of each frame, and the submissions'.
        let mut all = vec![(Vec::<Times>::new(), Vec::new()); WAYS.len()];
        for round in 0..rounds {
            for k in 0..WAYS.len() {
                let k = if round % 2 == 0 {
                    k
                } else {
                    WAYS.len() - 1 - k
                };
                let start = Barrier::new(threads as usize);
                let took: Vec<Times> = std::thread::scope(|scope| {
                    let handles: Vec<_> = workers[..threads as usize]
                        .iter()
                        .map(|w| {
                            let (s, start) = (&s, &start);
                            scope.spawn(move || {
                                start.wait();
                                w.record(s, WAYS[k].1, frame, draws)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                frame += 1;
                all[k].0.extend(took);
                all[k].1.push(submit(threads));
            }
        }
        print!(
            "  {threads} thread{:<33}",
            if threads == 1 { "" } else { "s" }
        );
        WAYS.iter().for_each(|(name, _)| print!(" {name:>17}"));
        println!();
        let row = |name: &str, value: &dyn Fn(&Times) -> f64| {
            print!("    {name:<38}");
            all.iter()
                .for_each(|(t, _)| print!(" {:>17.0}", median(t.iter().map(value).collect())));
            println!();
        };
        let per = |t: u64, n: u32| t as f64 * tick / f64::from(n);
        for (k, name) in CALLS.iter().enumerate() {
            let n = match k {
                0 => draws / 4,
                DISPATCH | DISPATCH_ARGUMENTS => DISPATCHES,
                _ => draws,
            };
            row(name, &|t| per(t[k], n));
        }
        row("all calls of a draw", &|t| {
            per(t[..=DRAW].iter().sum(), draws)
        });
        print!("    {:<38}", "us to submit the lists");
        all.iter()
            .for_each(|(_, us)| print!(" {:>17.0}", median(us.clone())));
        println!();
    }
    named_again(workers[0].list, tick);
}
