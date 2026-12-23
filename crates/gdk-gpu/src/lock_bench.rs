//! What the locks shared by all threads cost those that write views and
//! record lists, on the Metal backend, with no title running.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib lock_bench -- --ignored --nocapture`
//!
//! One, two, four and eight threads make the same call over and over, each on
//! views, slots and memory of its own, so that they meet only at what all
//! share: `SHADER_HEAPS`, `BUILDING`, `VIEWS`, `SHAPE_TABLE`, `WRAPS` and
//! `PINNED`, and the counts beside them. Then the same with a thread that
//! maps and unmaps a piece of memory 200 times a second, as the logs of a
//! title that streams have it (500 to 1,100 wraps come or go in 5 s), and
//! names a texture no view named before 1,000 times a second. A call that
//! costs with eight threads what it costs with one needs no change.
//!
//! The second part has the locks alone: one that all threads share against
//! one in parts (`crate::parts`), for who reads and for who writes, and the
//! pins of wraps in one map against 64, with the standard library's hash and
//! a short one.
//!
//! The third is what a thread that maps memory pays, which takes some of the
//! locks alone: 64 pieces of a heap mapped one by one and unmapped together,
//! while no, four or eight threads write constant views.
//!
//! `MACBOX_SPLIT_LOCKS=0` runs the first part with one lock for all threads,
//! as it was. The second part's lock in parts is then one lock too, and who
//! takes one alone still pays for all its parts, some 80 ns more than for the
//! lock there was before.
//!
//! Not modelled: what a title does between two calls (here nothing, so the
//! threads meet at the locks far more often than a title's do), and how many
//! calls it makes: the logs do not say. A row's cost is the most a call can
//! wait, not what a frame would save.
//!
//! `LOCK_BENCH_ROUNDS` (60): rounds of each row, of which the median is
//! shown. Less than a minute.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex, RwLock};
use std::time::{Duration, Instant};

use crate::list_bench::{
    CONSTANTS, GENERIC_READ, PIXEL, RGBA8, VIEW, address, buffer, call, env, heap, resource,
    texture,
};
use crate::metal::memory;
use crate::parts::{Apart, PartLock, ShortHash};

const THREADS: [usize; 4] = [1, 2, 4, 8];
const MOST: usize = 8;
/// Slots and views of each thread.
const SLOTS: usize = 4096;
/// Buffers of 64 KiB each thread's views lie in.
const BUFFERS: usize = 64;
/// Kinds of placed view each thread makes: more than a thread's own cache of
/// them holds (128).
const SHAPES: usize = 600;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Nanoseconds one of `calls` calls of `f(thread, n)` takes with `threads`
/// threads making them at once: the mean over the threads. `n` goes on from
/// one time to the next: a slot written with the view it has costs nothing.
fn at_once(threads: usize, calls: usize, f: &(dyn Fn(usize, usize) + Sync)) -> f64 {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let from = MADE.fetch_add(calls + 64, Ordering::Relaxed);
    let start = Barrier::new(threads);
    let took: f64 = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let start = &start;
                s.spawn(move || {
                    // Its caches filled.
                    (from..from + 64).for_each(|n| f(t, n));
                    start.wait();
                    let began = Instant::now();
                    (from + 64..from + 64 + calls).for_each(|n| f(t, n));
                    began.elapsed().as_nanos() as f64
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    took / (threads * calls) as f64
}

/// What the calls work on. Addresses of objects that stay to the end.
struct World {
    device: usize,
    /// First slots of a heap shaders see, and of one they do not.
    seen: u64,
    unseen: u64,
    buffers: Vec<u64>,
    /// Slots of `unseen` with views of textures, a thread's after another's.
    pictures: u64,
    /// Memory no wrap holds, for who maps and unmaps: 64 KiB, and `PIECES` of them.
    spare: usize,
    pieces: usize,
    textures: Vec<usize>,
}

/// The slots of [`World::unseen`] each thread's copies are made from.
const PICTURES: usize = 64;
/// Pieces of a heap mapped one by one and unmapped together.
const PIECES: usize = 64;

impl World {
    fn new() -> World {
        let device = crate::device::device();
        let (seen_heap, seen, _) = heap(0, (MOST * SLOTS) as u32, true);
        assert!(
            crate::descriptor::heap(seen_heap).metal().is_some(),
            "the heap's Metal twin"
        );
        let (_, unseen, _) = heap(0, (MOST * (SLOTS + PICTURES)) as u32, false);
        let wrapped = |bytes: u64| {
            let at = address(resource(2, buffer(bytes, 0), GENERIC_READ, None));
            memory::wrap(at as usize, bytes as usize);
            assert!(
                memory::translate(at, bytes).is_some(),
                "the buffer is wrapped"
            );
            at
        };
        let buffers = (0..MOST * BUFFERS).map(|_| wrapped(1 << 16)).collect();
        let pictures = unseen + (MOST * SLOTS) as u64 * VIEW;
        let srv = [RGBA8, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
        let made: Vec<usize> = (0..MOST * PICTURES)
            .map(|_| resource(1, texture(RGBA8, 0), PIXEL, None) as usize)
            .collect();
        for (k, &p) in made.iter().enumerate() {
            crate::descriptor::create_srv(device, p as _, &srv, pictures + k as u64 * VIEW);
            // Rendered, say: a view of one that waits for its upload goes
            // another way.
            crate::metal::texture::texture(p as _)
                .expect("made")
                .gpu_wrote();
        }
        // Views of these are the writer's.
        let textures = (0..32)
            .map(|_| resource(1, texture(RGBA8, 0), PIXEL, None) as usize)
            .collect();
        let unwrapped = |bytes: usize| {
            let at = address(resource(2, buffer(bytes as u64, 0), GENERIC_READ, None)) as usize;
            memory::unwrap(at, bytes);
            at
        };
        let (spare, pieces) = (unwrapped(1 << 16), unwrapped(PIECES << 16));
        World {
            device: device as usize,
            seen,
            unseen,
            buffers,
            pictures,
            spare,
            pieces,
            textures,
        }
    }

    /// Slot `n` of thread `t` in the heap at `heap`: no two threads at slots
    /// 16,384 apart, which share a lock.
    fn slot(&self, heap: u64, t: usize, n: usize) -> u64 {
        heap + (t * SLOTS + (n + t / 4 * SLOTS / 2) % SLOTS) as u64 * VIEW
    }

    /// The `n`th address of thread `t`: in turn in each of its buffers.
    fn place(&self, t: usize, n: usize) -> u64 {
        self.buffers[t * BUFFERS + n % BUFFERS] + (n / BUFFERS % 256) as u64 * CONSTANTS
    }

    fn constants(&self, heap: u64, t: usize, n: usize) {
        // Another view than the one the slot had last.
        let desc = [self.place(t, n + n / SLOTS), CONSTANTS];
        call!(
            self.device as _,
            0x88,
            fn(*const [u64; 2], u64),
            &desc,
            self.slot(heap, t, n)
        );
    }

    fn placed(&self, heap: u64, t: usize, n: usize) {
        let place = self.place(t, n + n / SLOTS);
        let count = 1 + (t * SHAPES + n * 7 % SHAPES) as u32;
        self.placed_of(self.slot(heap, t, n), place, count);
    }

    /// A placed view of a kind there was none of before, in `unseen`.
    fn placed_new(&self, t: usize, n: usize) {
        static MADE: [Apart<AtomicU32>; MOST] = [const { Apart(AtomicU32::new(0)) }; MOST];
        let count = (1 + t as u32) << 20 | MADE[t].0.fetch_add(1, Ordering::Relaxed);
        self.placed_of(self.slot(self.unseen, t, n), self.place(t, n), count);
    }

    /// A placed view of `count` structures at `place`; the count makes its
    /// kind, the place does not.
    fn placed_of(&self, slot: u64, place: u64, count: u32) {
        let mut words = [0u32; 14];
        (words[0], words[4]) = (1, 256);
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&[0, 1, 0x1688, 0, 0, 0, count, 16, 0, 0]);
        (desc[10], desc[11]) = (place as u32, (place >> 32) as u32);
        crate::descriptor::create_placed_srv(self.device as _, &words, &desc, slot);
    }

    /// Copies `count` views of `whose` textures to slots of thread `t`.
    fn copy(&self, heap: u64, t: usize, whose: usize, n: usize, count: usize) {
        // Not the same views at the same slots the next time around.
        let views = (n * 5 + n * count / SLOTS) % (PICTURES - count);
        let from = self.pictures + (whose * PICTURES + views) as u64 * VIEW;
        let to = self.slot(heap, t, n * count % (SLOTS - count));
        let device = self.device as _;
        call!(
            device,
            0xc0,
            fn(u32, u64, u64, u32),
            count as u32,
            to,
            from,
            0
        );
    }

    /// The thread that maps, unmaps and names new textures, until `done`.
    /// Its unmappings' median time in us.
    fn write(&self, done: &AtomicBool) -> Vec<f64> {
        let mut took = Vec::new();
        let srv = |mips: u32| [RGBA8, 4, 0x1688, 0, mips, 1, 0, 0, 0, 0];
        let mut n = 0usize;
        while !done.load(Ordering::Relaxed) {
            // 1,000 turns a second.
            let next = Instant::now() + Duration::from_millis(1);
            let mut own = [0u32; 8];
            let slot = own.as_mut_ptr() as u64;
            // A view of these words is a new one once: what it was is forgotten.
            let texture = self.textures[n % self.textures.len()];
            crate::descriptor::create_srv(
                self.device as _,
                texture as _,
                &srv(n as u32 % 1024),
                slot,
            );
            crate::descriptor::forget(texture);
            if n.is_multiple_of(10) {
                memory::wrap(self.spare, 1 << 16);
                let began = Instant::now();
                memory::unwrap(self.spare, 1 << 16);
                took.push(began.elapsed().as_nanos() as f64 / 1e3);
            }
            n += 1;
            while Instant::now() < next {
                std::hint::spin_loop();
            }
        }
        took
    }

    /// Maps [`PIECES`] pieces of a heap one by one and unmaps them together,
    /// as a title that streams: nanoseconds a piece, and for the unmapping.
    fn stream(&self) -> (f64, f64) {
        let heap = memory::translate(self.buffers[0], 1).expect("wrapped");
        let ranges: Vec<_> = (0..PIECES)
            .map(|k| (self.pieces + (k << 16), 1 << 16))
            .collect();
        let began = Instant::now();
        for &(at, len) in &ranges {
            memory::wrap_slice(at, len, heap.handle, 0, heap.gpu);
        }
        let mapped = began.elapsed().as_nanos() as f64 / PIECES as f64;
        let began = Instant::now();
        std::hint::black_box(memory::unwrap_deferred_batch(&ranges));
        (mapped, began.elapsed().as_nanos() as f64)
    }
}

type Rows<'a> = Vec<(&'a str, usize, Box<dyn Fn(usize, usize) + Sync + 'a>)>;

#[test]
#[ignore = "a benchmark: an idle machine, in release, run alone"]
fn recording_locks() {
    // What a title runs with (`tools/macos/run.sh`); off in tests.
    if std::env::var_os("MACBOX_VIEW_INLINE").is_none() {
        // SAFETY: run alone, before any other thread of ours is there.
        unsafe { std::env::set_var("MACBOX_VIEW_INLINE", "all") };
    }
    if !crate::metal::on() || crate::metal::metal().is_none() {
        println!("SKIPPED recording_locks: no Metal bridge");
        return;
    }
    let rounds = env("LOCK_BENCH_ROUNDS", 60).max(1) as usize;
    let w = World::new();
    let w = &w;
    let rows: Rows = vec![
        (
            "constant view, heap no shader sees",
            4000,
            Box::new(|t, n| w.constants(w.unseen, t, n)),
        ),
        (
            "constant view, heap shaders see",
            2000,
            Box::new(|t, n| w.constants(w.seen, t, n)),
        ),
        (
            "placed view, heap no shader sees",
            4000,
            Box::new(|t, n| w.placed(w.unseen, t, n)),
        ),
        (
            "  of a kind not seen before",
            100,
            Box::new(|t, n| w.placed_new(t, n)),
        ),
        (
            "placed view, heap shaders see",
            1000,
            Box::new(|t, n| w.placed(w.seen, t, n)),
        ),
        (
            "copy of 1 view, heap no shader sees",
            4000,
            Box::new(|t, n| w.copy(w.unseen, t, t, n, 1)),
        ),
        (
            "copy of 1 view, heap shaders see",
            2000,
            Box::new(|t, n| w.copy(w.seen, t, t, n, 1)),
        ),
        (
            "  of textures all threads show",
            2000,
            Box::new(|t, n| w.copy(w.seen, t, 0, n, 1)),
        ),
        (
            "copy of 8 views, heap shaders see",
            500,
            Box::new(|t, n| w.copy(w.seen, t, t, n, 8)),
        ),
        (
            "a texture's view looked up",
            4000,
            Box::new(|t, n| {
                let at = w.pictures + (t * PICTURES + n % PICTURES) as u64 * VIEW;
                std::hint::black_box(crate::descriptor::view(at).is_some());
            }),
        ),
        (
            "an address found in its wrap",
            4000,
            Box::new(|t, n| {
                std::hint::black_box(memory::translate(w.place(t, n), CONSTANTS).is_some());
            }),
        ),
        (
            "a list's 64 wraps, pinned and let go",
            60,
            Box::new(|t, _| {
                let pins = memory::collecting(|| {
                    (0..BUFFERS).for_each(|n| {
                        std::hint::black_box(memory::translate(w.place(t, n), CONSTANTS).is_some());
                    })
                });
                drop(pins);
            }),
        ),
    ];
    println!(
        "1. calls made by n threads at once, each on views and memory of its own (ns a call, median of {rounds} rounds)"
    );
    println!(
        "  {:<38} {:>31} | {:>31}",
        "", "no writer", "with one that maps and names"
    );
    print!("  {:<38}", "threads");
    for half in 0..2 {
        THREADS.iter().for_each(|n| print!(" {n:>7}"));
        print!("{}", if half == 0 { " |" } else { "" });
    }
    println!(" {:>12}", "its unmap us");
    for (name, calls, f) in &rows {
        let mut took = vec![Vec::new(); 2 * THREADS.len()];
        let mut unmaps = Vec::new();
        for _ in 0..rounds {
            for writing in 0..2 {
                let done = AtomicBool::new(false);
                std::thread::scope(|s| {
                    let writer = (writing == 1).then(|| s.spawn(|| w.write(&done)));
                    for (k, &threads) in THREADS.iter().enumerate() {
                        took[writing * THREADS.len() + k].push(at_once(threads, *calls, f));
                    }
                    done.store(true, Ordering::Relaxed);
                    unmaps.extend(writer.map(|h| h.join().unwrap()).unwrap_or_default());
                });
            }
        }
        print!("  {name:<38}");
        for (k, v) in took.into_iter().enumerate() {
            print!(
                "{} {:>7.0}",
                if k == THREADS.len() { " |" } else { "" },
                median(v)
            );
        }
        println!(
            " {:>12.1}",
            if unmaps.is_empty() {
                0.0
            } else {
                median(unmaps)
            }
        );
    }

    let one = RwLock::new(0u64);
    let parts = PartLock::new(0u64);
    let count = Apart(AtomicUsize::new(0));
    let counts: Vec<Apart<AtomicUsize>> = (0..MOST).map(|_| Apart(AtomicUsize::new(0))).collect();
    let slow: Mutex<HashMap<u64, u32>> = Mutex::default();
    type Pins = HashMap<u64, u32, ShortHash>;
    let quick: Mutex<Pins> = Mutex::default();
    let split: Vec<Apart<Mutex<Pins>>> = (0..64).map(|_| Apart(Mutex::default())).collect();
    // As many as the wraps a frame's lists name, each named by two threads.
    let handle = |t: usize, n: usize| 0x6000_0000_0000 + ((t / 2 * 2000 + n % 2000) * 0x140) as u64;
    fn pin<H: std::hash::BuildHasher>(map: &Mutex<HashMap<u64, u32, H>>, h: u64) {
        *map.lock().unwrap().entry(h).or_default() += 1;
        let mut map = map.lock().unwrap();
        if let Some(n) = map.get_mut(&h) {
            *n -= 1;
            if *n == 0 {
                map.remove(&h);
            }
        }
    }
    let rows: Rows = vec![
        (
            "one lock, read",
            20_000,
            Box::new(|_, _| {
                std::hint::black_box(*one.read().unwrap());
            }),
        ),
        (
            "a lock in parts, read",
            20_000,
            Box::new(|_, _| {
                std::hint::black_box(*parts.read());
            }),
        ),
        (
            "one lock, taken alone by one thread",
            2000,
            Box::new(|t, _| {
                if t == 0 {
                    *one.write().unwrap() += 1;
                } else {
                    std::hint::black_box(*one.read().unwrap());
                }
            }),
        ),
        (
            "a lock in parts, taken alone by one thread",
            2000,
            Box::new(|t, _| {
                if t == 0 {
                    *parts.write() += 1;
                } else {
                    std::hint::black_box(*parts.read());
                }
            }),
        ),
        (
            "one count",
            20_000,
            Box::new(|_, _| {
                count.0.fetch_add(1, Ordering::Relaxed);
            }),
        ),
        (
            "a count for each thread",
            20_000,
            Box::new(|t, _| {
                counts[t].0.fetch_add(1, Ordering::Relaxed);
            }),
        ),
        (
            "a pin and its end, one map",
            5000,
            Box::new(|t, n| pin(&slow, handle(t, n))),
        ),
        (
            "  with a short hash",
            5000,
            Box::new(|t, n| pin(&quick, handle(t, n))),
        ),
        (
            "  with a short hash, in 64 parts",
            5000,
            Box::new(|t, n| {
                let h = handle(t, n);
                pin(
                    &split[(h.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize].0,
                    h,
                );
            }),
        ),
    ];
    println!("2. the locks alone (ns, median of {rounds} rounds)");
    print!("  {:<42}", "threads");
    THREADS.iter().for_each(|n| print!(" {n:>7}"));
    println!();
    for (name, calls, f) in &rows {
        print!("  {name:<42}");
        for threads in THREADS {
            print!(
                " {:>7.0}",
                median((0..rounds).map(|_| at_once(threads, *calls, f)).collect())
            );
        }
        println!();
    }

    println!(
        "3. what a thread that maps memory pays (us, median of {} times)",
        rounds * 10
    );
    println!(
        "  {:<42} {:>16} {:>16}",
        "threads that write views meanwhile",
        "64 KiB mapped",
        format!("{PIECES} unmapped")
    );
    for threads in [0, 4, 8] {
        let done = AtomicBool::new(false);
        let (mapped, unmapped) = std::thread::scope(|s| {
            for t in 0..threads {
                let done = &done;
                s.spawn(move || {
                    let mut n = 0;
                    while !done.load(Ordering::Relaxed) {
                        w.constants(w.seen, t, n);
                        n += 1;
                    }
                });
            }
            let took = (0..rounds * 10).map(|_| {
                std::thread::sleep(Duration::from_micros(200));
                w.stream()
            });
            let took = took.unzip::<_, _, Vec<_>, Vec<_>>();
            done.store(true, Ordering::Relaxed);
            took
        });
        println!(
            "  {threads:<42} {:>16.2} {:>16.1}",
            median(mapped) / 1e3,
            median(unmapped) / 1e3
        );
    }
}
