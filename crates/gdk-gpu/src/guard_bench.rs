//! What guarding title memory costs the threads that write it and the one
//! that submits, with no title running: real pages, real write faults, real
//! takes ([`super`]).
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib guard_bench -- --ignored --nocapture`
//!
//! Six parts:
//! 1. one guarded write from end to end, nothing else running: the way to
//!    our handler (macOS, Rosetta, Wine), the handler with its lock and its
//!    protection call, the way back;
//! 2. the lock itself: how long the standard library spins before it sleeps,
//!    how long a sleeper needs to wake, and a thread that spins to have it;
//! 3. several threads writing guarded pages as fast as they can, alone and
//!    beside a thread that takes them again without a pause;
//! 4. a made-up frame at a busy frame's rate, the threads writing each at
//!    times of its own, then all at once;
//! 5. the set of guarded pages, a table of bits (`crate::page_bits`), against
//!    the tree it was;
//! 6. mappings of 16 to 1,024 pages told to the guards in one hold of their
//!    lock and in several, and takes of up to 4,096 pages that are changed but
//!    still guarded: what another thread waits for the lock then.
//!
//! Parts 3 and 4 run each way of waiting in turn: asleep at once
//! (`MACBOX_GUARD_SPIN=0`), and after a spin of 10 or of 50 us, which is what
//! runs unless the switch says otherwise.
//!
//! The made-up frame has the counts of 108 windows of 5 s in 19 play logs in
//! which the GPU waited 4 ms a frame or more for the CPU (medians; upper
//! quartile in brackets), a frame taking 46 ms (52): 255 write faults on
//! guarded pages (375), four in five on descriptor heap pages and the rest
//! on pages guarded for another address, 217 pages guarded by takes (317),
//! 40 looks at the heaps of which 12 find something, 20 submissions, some
//! 40 changes to what is mapped and texture copies written back, 116,000
//! pages guarded, 90,000 of them held by trackers. Those logs say 4.0 ms
//! (8.2) a frame of waits for the guard lock, 1.9 (5.0) of them in write
//! faults, and 579 protection calls (862) in 4.4 ms (7.5). Over all 1,694
//! windows a write fault waited 6 us for the locks (3.4 to 11).
//!
//! Not modelled: what the title's threads do beside their writes (they are
//! busy here, but touch no other memory), when in a frame they write, the
//! locks of Wine other threads take, and memory that is really mapped
//! elsewhere (a remap here is only told). The made-up frame waits for the
//! locks a quarter as long as the logs say or less, part 3 with takes as long
//! or longer: the title is between them. So compare the ways with each other,
//! and take what a frame would save from the logs' waits.
//!
//! `GUARD_BENCH_ROUNDS` (30) are the rounds of part 3, `GUARD_BENCH_FRAMES`
//! (100) the frames of each way in part 4, `GUARD_BENCH_WRITERS` (5) its
//! writing threads. About a minute.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use super::{BTreeMap, BTreeSet, PAGE, TIMES, Tracked, stamp};

/// Who waits for the lock or holds it.
#[derive(Clone, Copy, PartialEq)]
#[repr(usize)]
enum Role {
    Other,
    Writer,
    Taker,
    Streamer,
}
const ROLES: usize = 4;

thread_local! {
    static ROLE: Cell<Role> = const { Cell::new(Role::Other) };
    /// When a handler ahead of ours saw this thread's last fault, and when
    /// ours was done with it.
    static SEEN: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// By role: waits that ended while the lock's own spin still ran and their
/// nanoseconds, waits that slept and theirs, holds shared and theirs, holds
/// alone and theirs.
static METER: [[AtomicU64; 8]; ROLES] = [const { [const { AtomicU64::new(0) }; 8] }; ROLES];
/// A wait longer than this slept (nanoseconds; part 2 measures it), and our
/// own spin before that ([`spin`]).
static SPINS_FOR: AtomicU64 = AtomicU64::new(1000);
static SPIN: AtomicU64 = AtomicU64::new(0);
/// By role: the longest hold and the longest wait, nanoseconds.
static LONGEST: [[AtomicU64; 2]; ROLES] = [const { [const { AtomicU64::new(0) }; 2] }; ROLES];

/// Threads spin `us` before they sleep on a lock, as with
/// `MACBOX_GUARD_SPIN=us`.
fn spin(us: u64) {
    SPIN.store(us * 1000, Relaxed);
    super::SPIN.store(us * super::ticks_a_ms() / 1000, Relaxed);
}

fn meter(at: usize, took: Duration) {
    let m = &METER[ROLE.get() as usize];
    m[at].fetch_add(1, Relaxed);
    m[at + 1].fetch_add(took.as_nanos() as u64, Relaxed);
}

/// A wait for the guard lock or a stripe's is over.
pub(super) fn waited(took: Duration) {
    let slept = took.as_nanos() as u64 > SPINS_FOR.load(Relaxed) + SPIN.load(Relaxed);
    meter(if slept { 2 } else { 0 }, took);
    LONGEST[ROLE.get() as usize][1].fetch_max(took.as_nanos() as u64, Relaxed);
}

/// The guard lock was held.
pub(super) fn held(alone: bool, took: Duration) {
    meter(if alone { 6 } else { 4 }, took);
    LONGEST[ROLE.get() as usize][0].fetch_max(took.as_nanos() as u64, Relaxed);
}

/// The handler opened a page and is about to return.
pub(super) fn opened() {
    let now = stamp();
    SEEN.with(|s| s.set((s.get().0, now)));
}

fn take_meter() -> [[u64; 8]; ROLES] {
    METER
        .each_ref()
        .map(|m| m.each_ref().map(|n| n.swap(0, Relaxed)))
}

/// Nanoseconds a tick of [`stamp`].
fn tick() -> f64 {
    let (a, at) = (stamp(), Instant::now());
    std::thread::sleep(Duration::from_millis(100));
    at.elapsed().as_nanos() as f64 / (stamp() - a) as f64
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
        .max(1)
}

/// The median and the 99th percentile.
fn mid(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[(v.len() * 99 / 100).min(v.len() - 1)])
}

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as usize % n
    }
}

/// Views of 32 bytes in a page, and how many of them a writer writes there at
/// a time (36,000 changed slots over 217 pages a frame).
const VIEW: usize = 32;
const VIEWS_A_VISIT: usize = 165;
/// The view heap: a million views.
const HEAP_PAGES: usize = 512;
const TEXTURES: usize = 2800;
const TEXTURE_PAGES: usize = 32;
/// Texture pages shown at a second address too.
const TWICE: usize = 26_000;

struct World {
    heap: usize,
    heap_tracker: Tracked,
    textures: Vec<Tracked>,
    texture_memory: usize,
    second: usize,
}

/// Pages of our own that count as the runtime's physical memory, kept to the
/// process's end. Untouched ones cost no memory.
fn memory(pages: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    // SAFETY: a fresh allocation.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert!(at != 0 && at.is_multiple_of(PAGE), "no {pages} pages");
    super::metal_physical_reserved(at, pages * PAGE);
    at
}

impl World {
    fn new() -> World {
        let heap = memory(HEAP_PAGES);
        // SAFETY: our own memory, touched before it is guarded.
        unsafe { std::ptr::write_bytes(heap as *mut u8, 0, HEAP_PAGES * PAGE) };
        let texture_memory = memory(TEXTURES * TEXTURE_PAGES);
        let second = memory(TWICE);
        for k in 0..TWICE {
            // SAFETY: as above; a page the writers write.
            unsafe { ((second + k * PAGE) as *mut u8).write(0) };
        }
        let items: Vec<(usize, Vec<usize>)> = (0..TWICE)
            .map(|k| (second + k * PAGE, vec![texture_memory + k * PAGE]))
            .collect();
        super::title_memory_aliased_many(&items);
        let heap_tracker = super::track_heap(heap, HEAP_PAGES * PAGE, true).expect("tracked");
        let len = TEXTURE_PAGES * PAGE;
        let reqs: Vec<_> = (0..TEXTURES)
            .map(|t| (texture_memory + t * len, len, true))
            .collect();
        let textures = super::track_many(&reqs)
            .into_iter()
            .map(|t| t.expect("tracked"))
            .collect();
        let world = World {
            heap,
            heap_tracker,
            textures,
            texture_memory,
            second,
        };
        world.take_heap();
        world.take_textures();
        world
    }

    fn take_heap(&self) {
        if !self.heap_tracker.clean() {
            std::hint::black_box(self.heap_tracker.take(self.heap, usize::MAX));
        }
    }

    fn take_textures(&self) {
        let reqs: Vec<(&Tracked, usize, usize)> = self
            .textures
            .iter()
            .filter(|t| !t.clean())
            .map(|t| (t, 0, usize::MAX))
            .collect();
        if !reqs.is_empty() {
            std::hint::black_box(Tracked::take_many(&reqs));
        }
    }

    /// Writes a visit's views on page `page` of the heap from view `from` on.
    fn write_views(&self, page: usize, from: usize) {
        let at =
            self.heap + (page % HEAP_PAGES) * PAGE + from % (PAGE / VIEW - VIEWS_A_VISIT) * VIEW;
        for k in 0..VIEWS_A_VISIT {
            // SAFETY: inside the heap's memory; the handler opens it.
            unsafe { ((at + k * VIEW) as *mut [u32; 8]).write_volatile([k as u32; 8]) };
        }
    }
}

/// Registered ahead of the guards' handler: notes when a fault arrives.
unsafe extern "system" fn arrived(
    _: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    let now = stamp();
    SEEN.with(|s| s.set((now, 0)));
    0 // EXCEPTION_CONTINUE_SEARCH
}

/// Microseconds in protection calls, and their number.
fn protects() -> (f64, f64) {
    (us(&TIMES[2]), TIMES[3].load(Relaxed) as f64)
}

/// A sum of nanoseconds in us.
fn us(ns: &AtomicU64) -> f64 {
    ns.load(Relaxed) as f64 / 1e3
}

/// Part 1.
fn one_write(world: &World, tick: f64) {
    ROLE.set(Role::Writer);
    let mut r = Rounds::default();
    let mut again = Vec::new();
    for round in 0..20 {
        take_meter();
        let before = protects();
        for k in 0..HEAP_PAGES {
            // Every fifth page, so that none is read ahead.
            let at = (world.heap + (k * 5 + round) % HEAP_PAGES * PAGE) as *mut u32;
            // SAFETY: the heap's memory; the handler opens it.
            r.writes.push(
                timed(tick, || unsafe { at.write_volatile(k as u32) })
                    .expect("a fault on every page"),
            );
            let a = stamp();
            // SAFETY: as above, open now.
            unsafe { at.write_volatile(k as u32) };
            again.push((stamp() - a) as f64 * tick);
        }
        let (after, m) = (protects(), take_meter()[Role::Writer as usize]);
        r.each.push(vec![
            m[7] as f64 / m[6] as f64 / 1e3,
            (after.0 - before.0) / (after.1 - before.1),
        ]);
        world.take_heap();
    }
    ROLE.set(Role::Other);
    let started = Instant::now();
    for _ in 0..10_000 {
        std::hint::black_box(Instant::now());
    }
    let clock = started.elapsed().as_micros() as f64 / 10_000.0;
    println!(
        "1. one write to a guarded page, nothing else running ({} writes; us, median and 99th percentile)",
        r.writes.len()
    );
    for (part, name) in [
        "from end to end",
        "  until our handler has it",
        "  in our handler",
        "  until the write is done",
    ]
    .iter()
    .enumerate()
    {
        let (m, p) = r.write(part);
        println!("  {m:8.2} {p:8.2}  {name}");
    }
    println!(
        "  {:8.2}           the guard lock's hold in it (with a look at the clock or two)",
        r.median(0)
    );
    println!("  {:8.2}           its protection call", r.median(1));
    println!(
        "  {:8.3}           a write to the page once it is open",
        mid(again).0 / 1e3
    );
    println!("  {clock:8.3}           a look at the clock");
}

/// Part 2: also sets [`SPINS_FOR`].
fn sleeping(tick: f64) {
    // What the standard library's own spin takes: 100 looks at a taken lock.
    let word = AtomicU32::new(1);
    let word = std::hint::black_box(&word);
    let spins = mid((0..1000)
        .map(|_| {
            let a = stamp();
            for _ in 0..100 {
                if word.load(Relaxed) == 0 {
                    break;
                }
                std::hint::spin_loop();
            }
            (stamp() - a) as f64 * tick / 1e3
        })
        .collect());
    SPINS_FOR.store(((spins.0 + 1.0) * 1e3) as u64, Relaxed);
    println!("2. the lock (us, median and 99th percentile)");
    println!(
        "  {:8.2} {:8.2}  its own spin before it sleeps",
        spins.0, spins.1
    );
    let row = |of: Vec<f64>, name: &str| {
        let (m, p) = mid(of);
        println!("  {m:8.2} {p:8.2}  {name}");
    };
    let (wakes, lets_go) = handed_over(tick, &|lock| lock.write().unwrap());
    row(wakes, "from its release until a thread asleep on it has it");
    row(lets_go, "that release, for the thread that wakes the other");
    let minute = super::ticks_a_ms() * 60_000;
    let (has, lets_go) = handed_over(tick, &|lock| {
        super::spun_for(minute, || lock.try_write().ok()).unwrap()
    });
    row(has, "from its release until a thread that spins has it");
    row(lets_go, "that release");
}

type Lock = std::sync::RwLock<()>;

/// A lock let go 300 times while another thread waits for it by `take`: us
/// until that one has it, and us to let it go.
fn handed_over(
    tick: f64,
    take: &(dyn Fn(&Lock) -> std::sync::RwLockWriteGuard<'_, ()> + Sync),
) -> (Vec<f64>, Vec<f64>) {
    let lock = Lock::new(());
    let (freed, asks) = (AtomicU64::new(0), AtomicUsize::new(0));
    let got = AtomicUsize::new(0);
    let mut lets_go = Vec::new();
    let has = std::thread::scope(|s| {
        let waiter = s.spawn(|| {
            let mut v = Vec::new();
            for n in 1..=300 {
                while asks.load(Ordering::Acquire) < n {
                    std::hint::spin_loop();
                }
                let guard = take(&lock);
                let now = stamp();
                drop(guard);
                v.push(now.saturating_sub(freed.load(Ordering::Acquire)) as f64 * tick / 1e3);
                got.store(n, Ordering::Release);
            }
            v
        });
        for n in 1..=300 {
            let guard = lock.write().unwrap();
            asks.store(n, Ordering::Release);
            // Long enough for the other to be asleep.
            until(Instant::now() + Duration::from_micros(200));
            let a = stamp();
            freed.store(a, Ordering::Release);
            drop(guard);
            lets_go.push((stamp() - a) as f64 * tick / 1e3);
            while got.load(Ordering::Acquire) < n {
                std::hint::spin_loop();
            }
        }
        waiter.join().unwrap()
    });
    (has, lets_go)
}

/// `MACBOX_GUARD_SPIN`, the last the default.
const WAYS: [(&str, u64); 3] = [("no spin", 0), ("spin 10 us", 10), ("spin 50 us", 50)];

/// A guarded write by its parts, in us: all of it, until our handler has it,
/// in our handler, until the write is done.
type Write = [f64; 4];

/// Times `write`; none if it did not fault.
fn timed(tick: f64, write: impl FnOnce()) -> Option<Write> {
    SEEN.set((0, 0));
    let a = stamp();
    write();
    let d = stamp();
    let (b, c) = SEEN.get();
    // No `opened`: another thread had opened the page by then.
    (b != 0 && c != 0).then(|| [d - a, b - a, c - b, d - c].map(|ticks| ticks as f64 * tick / 1e3))
}

/// The rounds of one way: every guarded write, and what else was measured in
/// each round, of which the median is shown (a round in which the system had
/// other work for the cores counts no more than another).
#[derive(Default, Clone)]
struct Rounds {
    writes: Vec<Write>,
    each: Vec<Vec<f64>>,
}

impl Rounds {
    fn median(&self, column: usize) -> f64 {
        mid(self.each.iter().map(|r| r[column]).collect()).0
    }

    fn write(&self, part: usize) -> (f64, f64) {
        mid(self.writes.iter().map(|w| w[part]).collect())
    }
}

/// Microseconds waited for a stripe's lock and for the guard lock.
fn waits_by_lock() -> (f64, f64) {
    (us(&super::DIAG[0]), us(&super::DIAG[1]))
}

const BURST_PAGES: usize = 48;
/// Pages between two of a thread's writes, more than threads: so none is
/// read ahead.
const APART: usize = 8;

/// Part 3.
fn flat_out(world: &World, tick: f64, rounds: usize) {
    println!(
        "3. each of n threads writes {BURST_PAGES} guarded pages as fast as it can ({rounds} rounds; us a write)"
    );
    println!(
        "  {:>2} {:5} {:<11} {:>7} {:>7} {:>9} {:>8} {:>6} | {:>7} {:>7} {:>7} {:>6} | {:>9} {:>7} {:>7}",
        "n",
        "takes",
        "waiting",
        "median",
        "99th",
        "to handler",
        "in it",
        "back",
        "waits",
        "stripes",
        "slept %",
        "held",
        "faults/ms",
        "a take",
        "waits"
    );
    for threads in [1usize, 2, 4, 6, 8] {
        for taking in [false, true] {
            let mut ways = vec![Rounds::default(); WAYS.len()];
            for round in 0..rounds {
                for way in 0..WAYS.len() {
                    let way = if round % 2 == 0 {
                        way
                    } else {
                        WAYS.len() - 1 - way
                    };
                    spin(WAYS[way].1);
                    world.take_heap();
                    take_meter();
                    let before = waits_by_lock();
                    let (ready, go, left) = (
                        AtomicUsize::new(0),
                        AtomicBool::new(false),
                        AtomicUsize::new(threads),
                    );
                    let (ready, go, left) = (&ready, &go, &left);
                    let (mut takes, mut taken) = (0.0f64, 0.0);
                    let mut writes = Vec::new();
                    let mut wall = 0.0;
                    std::thread::scope(|s| {
                        let writers: Vec<_> = (0..threads)
                            .map(|w| {
                                s.spawn(move || {
                                    ROLE.set(Role::Writer);
                                    ready.fetch_add(1, Ordering::AcqRel);
                                    while !go.load(Ordering::Acquire) {
                                        std::hint::spin_loop();
                                    }
                                    let mut took = Vec::with_capacity(BURST_PAGES);
                                    for k in 0..BURST_PAGES {
                                        let page = (k * APART + w + round * 7) % HEAP_PAGES;
                                        // SAFETY: the heap's memory; the handler opens it.
                                        took.extend(timed(tick, || unsafe {
                                            ((world.heap + page * PAGE) as *mut u32)
                                                .write_volatile(k as u32);
                                        }));
                                    }
                                    left.fetch_sub(1, Ordering::AcqRel);
                                    took
                                })
                            })
                            .collect();
                        while ready.load(Ordering::Acquire) < threads {
                            std::hint::spin_loop();
                        }
                        ROLE.set(Role::Taker);
                        let started = stamp();
                        go.store(true, Ordering::Release);
                        while left.load(Ordering::Acquire) > 0 {
                            if taking && !world.heap_tracker.clean() {
                                let a = stamp();
                                world.take_heap();
                                takes += 1.0;
                                taken += (stamp() - a) as f64 * tick / 1e3;
                            }
                            std::hint::spin_loop();
                        }
                        wall = (stamp() - started) as f64 * tick / 1e6;
                        ROLE.set(Role::Other);
                        for w in writers {
                            writes.extend(w.join().unwrap());
                        }
                    });
                    let (after, meter) = (waits_by_lock(), take_meter());
                    let n = writes.len().max(1) as f64;
                    let [w, t] =
                        [Role::Writer, Role::Taker].map(|r| meter[r as usize].map(|v| v as f64));
                    ways[way].each.push(vec![
                        (w[1] + w[3]) / n / 1e3,
                        (after.0 - before.0) / n,
                        w[2] / n * 100.0,
                        w[7] / w[6].max(1.0) / 1e3,
                        n / wall,
                        taken / takes.max(1.0),
                        (t[1] + t[3]) / takes.max(1.0) / 1e3,
                    ]);
                    ways[way].writes.append(&mut writes);
                }
            }
            for ((name, _), r) in WAYS.iter().zip(ways) {
                let (m, p) = r.write(0);
                println!(
                    "  {threads:>2} {:5} {name:<11} {m:>7.1} {p:>7.1} {:>10.1} {:>8.1} {:>6.1} | {:>7.1} {:>7.1} {:>7.1} {:>6.2} | {:>9.0} {:>7.1} {:>7.1}",
                    if taking { "yes" } else { "no" },
                    r.write(1).0,
                    r.write(2).0,
                    r.write(3).0,
                    r.median(0),
                    r.median(1),
                    r.median(2),
                    r.median(3),
                    r.median(4),
                    r.median(5),
                    r.median(6),
                );
            }
        }
    }
    spin(0);
    println!(
        "  (waits: a writer's for both locks. stripes: everybody's for stripes' locks, the taking thread's too, us a write.\n   \
         The threads write in the same few stripes, so most of the wait here is for those; the title waits mostly for the guard lock, as in part 4.)"
    );
}

/// The made-up frame. More visits than faults: some find their page open.
const FRAME: Duration = Duration::from_millis(46);
const VISITS: usize = 330;
const SUBMISSIONS: usize = 20;
const HEAP_LOOKS: usize = 12;
const REMAPS: usize = 20;
const REMAP_PAGES: usize = 7;
const COPIES_BACK: usize = 18;
const COPY_PAGES: usize = 5;
/// When the title's threads write: each at times of its own, a few pages at a
/// time, or all at once.
#[derive(Clone, Copy, PartialEq)]
enum When {
    Apart = 4,
    Together = 11,
}

/// Waits, busy, until `at`.
fn until(at: Instant) {
    while Instant::now() < at {
        for _ in 0..64 {
            std::hint::spin_loop();
        }
    }
}

/// One of the title's threads: bursts of visits to pages of its own of the
/// heap, the first of a burst often one the last burst wrote too, and one in
/// four to a page guarded for its other address.
fn title_thread(
    world: &World,
    tick: f64,
    start: Instant,
    turns: usize,
    w: (usize, usize),
    when: When,
    seed: u64,
) -> Vec<Write> {
    ROLE.set(Role::Writer);
    let (w, writers) = w;
    let mut rng = Rng(seed);
    let bursts = VISITS / writers / when as usize;
    let slot = FRAME.as_nanos() as usize / bursts;
    let own = HEAP_PAGES / writers;
    let mut took = Vec::new();
    for b in 0..bursts {
        let turn = turns * bursts + b;
        let late = rng.below(if when == When::Together { 30_000 } else { slot });
        until(start + Duration::from_nanos((b * slot + late) as u64));
        for k in 0..when as usize {
            took.extend(timed(tick, || {
                if k % 4 == 3 {
                    let page = rng.below(TWICE);
                    // SAFETY: that memory; the handler opens it.
                    unsafe { ((world.second + page * PAGE) as *mut u32).write_volatile(b as u32) };
                } else {
                    world.write_views(
                        w * own + (turn * when as usize + 2 * k) % own,
                        turn * VIEWS_A_VISIT,
                    );
                }
            }));
        }
    }
    took
}

/// What the title maps, and copies back, on another of its threads.
fn streamer(world: &World, start: Instant, seed: u64) {
    ROLE.set(Role::Streamer);
    let mut rng = Rng(seed);
    let steps = REMAPS + COPIES_BACK;
    // Textures shown at one address.
    let first = TWICE.div_ceil(TEXTURE_PAGES);
    for step in 0..steps {
        until(start + FRAME * step as u32 / steps as u32);
        let texture = first + rng.below(TEXTURES - first);
        let at = world.texture_memory
            + (texture * TEXTURE_PAGES + rng.below(TEXTURE_PAGES - REMAP_PAGES)) * PAGE;
        if step % 2 == 0 && step / 2 < COPIES_BACK {
            drop(super::writing(at, COPY_PAGES * PAGE));
        } else if step % 4 == 1 {
            // Memory shown twice, and shown there again.
            let page = rng.below(TWICE - REMAP_PAGES);
            super::title_memory_remapped(world.second + page * PAGE, REMAP_PAGES * PAGE);
            let items: Vec<_> = (page..page + REMAP_PAGES)
                .map(|k| {
                    (
                        world.second + k * PAGE,
                        vec![world.texture_memory + k * PAGE],
                    )
                })
                .collect();
            super::title_memory_aliased_many(&items);
        } else {
            super::title_memory_remapped(at, REMAP_PAGES * PAGE);
            let pages: Vec<usize> = (0..REMAP_PAGES).map(|k| at + k * PAGE).collect();
            super::title_memory_written_pages(&pages);
        }
    }
}

/// Part 4.
fn made_up_frame(world: &World, tick: f64, frames: usize, writers: usize, when: When) {
    let mut ways = vec![Rounds::default(); WAYS.len()];
    let mut rng = Rng(0x5EED);
    for frame in 0..frames {
        crate::frame::advance_for_test();
        for way in 0..WAYS.len() {
            let way = if frame % 2 == 0 {
                way
            } else {
                WAYS.len() - 1 - way
            };
            spin(WAYS[way].1);
            take_meter();
            let (before, locks_before) = (protects(), waits_by_lock());
            let start = Instant::now() + Duration::from_micros(500);
            let mut taken = 0.0;
            let mut writes = Vec::new();
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..writers)
                    .map(|w| {
                        let seed = rng.below(1 << 30) as u64 + 1;
                        s.spawn(move || {
                            title_thread(world, tick, start, frame, (w, writers), when, seed)
                        })
                    })
                    .collect();
                let seed = rng.below(1 << 30) as u64 + 1;
                s.spawn(move || streamer(world, start, seed));
                ROLE.set(Role::Taker);
                for n in 0..SUBMISSIONS {
                    until(start + FRAME * (n + 1) as u32 / SUBMISSIONS as u32);
                    let a = stamp();
                    if (n + 1) * HEAP_LOOKS / SUBMISSIONS != n * HEAP_LOOKS / SUBMISSIONS {
                        world.take_heap();
                    }
                    world.take_textures();
                    taken += (stamp() - a) as f64 * tick / 1e6;
                }
                ROLE.set(Role::Other);
                for h in handles {
                    writes.extend(h.join().unwrap());
                }
            });
            let (meter, after, locks) = (take_meter(), protects(), waits_by_lock());
            let ms = |ns: u64| ns as f64 / 1e6;
            let wait = |r: Role| ms(meter[r as usize][1] + meter[r as usize][3]);
            let hold = |r: Role| ms(meter[r as usize][5] + meter[r as usize][7]);
            let all = [Role::Writer, Role::Taker, Role::Streamer];
            ways[way].each.push(vec![
                writes.len() as f64,
                writes.iter().map(|w| w[0]).sum::<f64>() / 1e3,
                all.iter().map(|&r| wait(r)).sum(),
                (locks.0 - locks_before.0) / 1e3,
                wait(Role::Writer),
                wait(Role::Taker),
                meter.iter().map(|m| m[2]).sum::<u64>() as f64,
                hold(Role::Writer),
                hold(Role::Taker),
                hold(Role::Streamer),
                after.1 - before.1,
                (after.0 - before.0) / 1e3,
                taken,
            ]);
            ways[way].writes.append(&mut writes);
        }
    }
    spin(0);
    println!(
        "4. the made-up frame, {writers} threads writing {} ({frames} frames each way; medians)",
        if when == When::Together {
            "at once"
        } else {
            "each at its own times"
        }
    );
    print!("  {:<44}", "");
    WAYS.iter().for_each(|(name, _)| print!(" {name:>11}"));
    println!();
    let row = |name: &str, value: &dyn Fn(&Rounds) -> f64| {
        print!("  {name:<44}");
        ways.iter().for_each(|r| print!(" {:>11.2}", value(r)));
        println!();
    };
    row("us waited for the locks, by a write fault", &|r| {
        mid(r.each.iter().map(|e| e[4] * 1e3 / e[0].max(1.0)).collect()).0
    });
    row("us a guarded write", &|r| r.write(0).0);
    row("  99th percentile", &|r| r.write(0).1);
    row("  until our handler has it", &|r| r.write(1).0);
    row("  in our handler", &|r| r.write(2).0);
    row("  until the write is done", &|r| r.write(3).0);
    for (n, name) in [
        "write faults a frame",
        "ms of them, all threads",
        "ms waited for the locks",
        "  for stripes' (else the guard lock)",
        "  in write faults",
        "  by the submitting thread",
        "waits that slept",
        "ms the guard lock is held in write faults",
        "  by the submitting thread",
        "  by the mapping thread",
        "protection calls",
        "  ms",
        "ms the submitting thread takes",
    ]
    .iter()
    .enumerate()
    {
        row(name, &|r| r.median(n));
    }
}

/// Part 5.
fn sets(tick: f64) {
    let (pages, holders) = {
        let g = super::guards();
        (
            g.protected.range(0..usize::MAX).collect::<Vec<usize>>(),
            g.holders
                .iter()
                .map(|(&p, h)| (p, h.len()))
                .collect::<BTreeMap<usize, usize>>(),
        )
    };
    let mut tree: BTreeSet<usize> = pages.iter().copied().collect();
    let mut bits = crate::page_bits::PageBits::new();
    for &p in &pages {
        bits.insert(p);
    }
    let mut rng = Rng(77);
    let asked: Vec<usize> = (0..200_000)
        .map(|_| pages[rng.below(pages.len())])
        .collect();
    // In the title the caches hold other things between two looks: other
    // memory read in between, not counted.
    let cold: Vec<u64> = vec![1; 32 << 20 >> 3];
    let time = |cold_reads: bool, f: &mut dyn FnMut(usize) -> usize| -> f64 {
        let mut ns = Vec::new();
        let mut all = 0;
        for (n, chunk) in asked
            .chunks(if cold_reads { 8 } else { 1000 })
            .take(if cold_reads { 1500 } else { 200 })
            .enumerate()
        {
            if cold_reads {
                let from = n * 4099 % (cold.len() / 32768 - 1) * 32768;
                all += cold[from..from + 32768].iter().step_by(8).sum::<u64>() as usize;
            }
            let a = stamp();
            for &p in chunk {
                all += f(p);
            }
            ns.push((stamp() - a) as f64 * tick / chunk.len() as f64);
        }
        std::hint::black_box(all);
        mid(ns).0
    };
    println!(
        "5. {} guarded pages in a tree and in a table of bits (ns each; and with 256 KiB of other reads between)",
        pages.len()
    );
    let row = |name: &str, f: &mut dyn FnMut(usize) -> usize| {
        println!("  {:8.1} {:8.1}  {name}", time(false, f), time(true, f));
    };
    row("tree: is a page in it", &mut |p| {
        usize::from(tree.contains(&p))
    });
    row("bits: is a page in it", &mut |p| {
        usize::from(bits.contains(&p))
    });
    row("tree: out and in again", &mut |p| {
        let had = tree.remove(&p);
        tree.insert(p);
        usize::from(had)
    });
    row("bits: out and in again", &mut |p| {
        let had = bits.remove(&p);
        bits.insert(p);
        usize::from(had)
    });
    row("tree: the pages of a 4 MiB stripe", &mut |p| {
        tree.range(p & !63..(p & !63) + 64).count()
    });
    row("bits: the pages of a 4 MiB stripe", &mut |p| {
        bits.range(p & !63..(p & !63) + 64).count()
    });
    row("the holders' tree: who holds a page", &mut |p| {
        holders.get(&p).copied().unwrap_or(0)
    });
}

/// `work` done while another thread wants the guard lock every 2 us: what it
/// gives, and the other's waits in all and the longest, in us.
fn beside_another(tick: f64, work: impl FnOnce() -> Vec<f64>) -> Vec<f64> {
    let (ready, done) = (AtomicBool::new(false), AtomicBool::new(false));
    let other = Role::Writer as usize;
    std::thread::scope(|s| {
        s.spawn(|| {
            ROLE.set(Role::Writer);
            while !done.load(Ordering::Acquire) {
                drop(super::guards());
                ready.store(true, Ordering::Release);
                let a = stamp();
                while (stamp() - a) as f64 * tick < 2000.0 {
                    std::hint::spin_loop();
                }
            }
        });
        while !ready.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        take_meter();
        LONGEST[other][1].store(0, Relaxed);
        let mut row = work();
        let waits = take_meter()[other];
        row.push((waits[1] + waits[3]) as f64 / 1e3);
        row.push(LONGEST[other][1].load(Relaxed) as f64 / 1e3);
        done.store(true, Ordering::Release);
        row
    })
}

/// Part 6.
fn mappings(world: &World, tick: f64) {
    const ROUNDS: usize = 40;
    /// `work`'s us and its longest hold.
    fn held_by(tick: f64, work: impl FnOnce()) -> [f64; 2] {
        LONGEST[Role::Streamer as usize][0].store(0, Relaxed);
        ROLE.set(Role::Streamer);
        let a = stamp();
        work();
        let took = (stamp() - a) as f64 * tick / 1e3;
        ROLE.set(Role::Other);
        [
            took,
            LONGEST[Role::Streamer as usize][0].load(Relaxed) as f64 / 1e3,
        ]
    }
    let us = |k: usize, r: &Rounds| {
        print!(" {:>8.1}", r.median(k));
    };
    println!(
        "6. while another thread wants the guard lock every 2 us ({ROUNDS} rounds; us, medians)"
    );
    println!(
        "  pages mapped anew where another address shows them: {:>14} {:>17} {:>17}",
        "remapped", "linked", "the other waits"
    );
    println!(
        "  {:>5} {:<12} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "pages", "told in", "all", "a hold", "all", "a hold", "all", "longest"
    );
    spin(50);
    for pages in [16usize, 64, 256, 1024] {
        let mut ways = vec![Rounds::default(); 2];
        for round in 0..2 * ROUNDS {
            let way = (round + round / 2) % 2;
            let at_once = [usize::MAX, super::pages_a_hold()][way];
            let from = round * 311 % (TWICE - pages);
            let items: Vec<_> = (from..from + pages)
                .map(|k| {
                    (
                        world.second + k * PAGE,
                        vec![world.texture_memory + k * PAGE],
                    )
                })
                .collect();
            let row = beside_another(tick, || {
                let remapped = held_by(tick, || {
                    super::remapped(world.second + from * PAGE, pages * PAGE, at_once);
                });
                let linked = held_by(tick, || super::aliased_many(&items, at_once));
                [remapped, linked].concat()
            });
            ways[way].each.push(row);
            world.take_textures();
        }
        for (r, name) in ways.iter().zip(["one hold", "pieces"]) {
            print!("  {pages:>5} {name:<12}");
            (0..6).for_each(|k| us(k, r));
            println!();
        }
    }
    println!("  a take of pages changed and still guarded:");
    println!(
        "  {:>5} {:<12} {:>8} {:>8} {:>8} {:>8}",
        "pages", "waiting", "all", "a hold", "waits", "longest"
    );
    for pages in [256usize, 1024, 4096] {
        let changed: Vec<usize> = (0..pages)
            .map(|k| world.texture_memory + (TWICE + 64 + k) * PAGE)
            .collect();
        let mut ways = vec![Rounds::default(); WAYS.len()];
        for round in 0..WAYS.len() * ROUNDS {
            let way = (round + round / WAYS.len()) % WAYS.len();
            spin(WAYS[way].1);
            super::title_memory_written_pages(&changed);
            let row = beside_another(tick, || held_by(tick, || world.take_textures()).to_vec());
            ways[way].each.push(row);
        }
        for (r, (name, _)) in ways.iter().zip(WAYS) {
            print!("  {pages:>5} {name:<12}");
            (0..4).for_each(|k| us(k, r));
            println!();
        }
    }
    spin(0);
}

#[test]
#[ignore = "a benchmark: an idle machine, in release, run alone"]
fn guarded_pages() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    if !super::fault_tracking() {
        println!("SKIPPED guarded_pages: MACBOX_FAULT_TRACKING=0");
        return;
    }
    // The switches a title runs with on the Metal backend, off in tests, and
    // the clock of the lock's holds.
    for (name, value) in [
        ("MACBOX_VETTED_PAGES", "1"),
        ("MACBOX_OPENED_FAULTS", "1"),
        ("MACBOX_WATCH_RUNS", "1"),
        ("MACBOX_NMT_COPIES", "locks"),
        ("MACBOX_NMT_PAGES", "copies,views"),
        ("MACBOX_HOT_OPEN", "4"),
        ("MACBOX_METAL_STATS", "1"),
    ] {
        if std::env::var_os(name).is_none() {
            // SAFETY: run alone, before any other thread of ours is there.
            unsafe { std::env::set_var(name, value) };
        }
    }
    let world = World::new();
    // SAFETY: a handler that only reads the time stamp.
    unsafe { AddVectoredExceptionHandler(1, Some(arrived)) };
    let tick = tick();
    let (guarded, held) = super::guarded_now().expect("the lock is free");
    println!("{guarded} pages guarded, {held} held by a tracker");
    one_write(&world, tick);
    sleeping(tick);
    flat_out(&world, tick, env("GUARD_BENCH_ROUNDS", 30));
    for when in [When::Apart, When::Together] {
        made_up_frame(
            &world,
            tick,
            env("GUARD_BENCH_FRAMES", 100),
            env("GUARD_BENCH_WRITERS", 5),
            when,
        );
    }
    println!(
        "The statistics' line of all that, as one frame{}",
        super::frame_line(1.0)
    );
    sets(tick);
    mappings(&world, tick);
}
