//! mac: what the GPU waited for each time it stood idle for more than a
//! millisecond (`MACBOX_METAL_STATS`, log only: nothing here changes what
//! runs or when).
//!
//! The bridge hands over the gaps between two command buffers with the times
//! the later one was committed, taken up by the driver and started ([`Gap`]).
//! After the commit the driver or the GPU was late. Before it the CPU had not
//! given the work yet, and [`split`] says what it was at instead. It goes back
//! along the way the work came: the submit thread encoding or presenting; the
//! work queued and that thread not yet at it; the stage of
//! `ExecuteCommandLists` the title's thread was in ([`Stage`]); or that thread
//! outside of it, where the title records, thinks or waits.
//!
//! Which stage is blamed says what ran, not what would be won without it: work
//! made faster there only moves the commit forward by as much if the title has
//! nothing else to wait for.
//!
//! Cost: a stage is noted with the clock reads its timer made already (five
//! relaxed stores, no lock, no allocation: a write fault notes its wait too)
//! and only past 5 us. `ExecuteCommandLists` asks for its thread's CPU time
//! twice (0.6 us each), and a present sorts out a few gaps.

#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::Release, Ordering::SeqCst};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// What a thread was at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Stage {
    /// `ExecuteCommandLists`, none of the parts below.
    Execute,
    /// Paying what finished work owes (`metal::queue::complete`).
    Complete,
    /// The descriptor heaps' sync.
    Sync,
    /// Uploads: finding the textures that changed, reading them, the rest.
    Take,
    Detile,
    Upload,
    /// Title addresses resolved again.
    Resolve,
    /// Waiting for a lock another thread held.
    Lock,
    /// A title thread waiting to present, two presents queued before it.
    PresentWait,
    /// The guard lock (`crate::watch`), outside `ExecuteCommandLists`: in a
    /// write fault, on a texture worker, elsewhere.
    FaultWait,
    WorkerWait,
    OtherWait,
    /// `macbox metal submit`: in the bridge with a submission, or a present.
    Encode,
    Present,
    // What [`split`] finds, never noted.
    /// The title's thread was in none of these.
    Outside,
    /// Work held behind a wait, let go by a thread of ours.
    Held,
    /// Queued, the submit thread not at it yet.
    Queued,
    /// No submission was noted at the commit.
    Unknown,
}
const STAGES: usize = 18;
const NAMES: [&str; STAGES] = [
    "execute, other",
    "complete",
    "heap sync",
    "upload take",
    "detile",
    "upload, other",
    "resolve",
    "lock wait",
    "present wait",
    "guard lock in a write fault",
    "guard lock on a texture worker",
    "guard lock elsewhere",
    "encode",
    "present",
    "outside execute",
    "held behind a wait",
    "queued",
    "unknown",
];

/// Whether stages are noted (`MACBOX_METAL_STATS`).
#[cfg(windows)]
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if seam::NOTED.load(Relaxed) {
        return true;
    }
    crate::metal::queue::stats_timing_on()
}
#[cfg(not(windows))]
pub(crate) fn on() -> bool {
    false
}

/// `at` in ns since the first call.
fn ns(at: Instant) -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    // An hour back: a wait may have begun before the first call.
    let start = START.get_or_init(|| at.checked_sub(Duration::from_secs(3600)).unwrap_or(at));
    at.saturating_duration_since(*start).as_nanos() as u64
}

thread_local! {
    static THREAD: Cell<u32> = const { Cell::new(0) };
    /// This thread is in `ExecuteCommandLists`.
    static EXECUTING: Cell<bool> = const { Cell::new(false) };
    /// When it last left it, and its CPU time then.
    static LEFT: Cell<Option<(Instant, u64)>> = const { Cell::new(None) };
}

/// A small number for this thread, from 1.
fn thread() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    if THREAD.get() == 0 {
        THREAD.set(NEXT.fetch_add(1, Relaxed));
    }
    THREAD.get()
}

/// Who queued a submission (0: a thread of ours, for work that was held), and
/// when.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Asked {
    by: u32,
    at: u64,
}

impl Asked {
    /// Lists, by this thread if it is in `ExecuteCommandLists`.
    pub(crate) fn lists() -> Asked {
        if !on() {
            return Asked::default();
        }
        Asked { by: if EXECUTING.get() { thread() } else { 0 }, at: ns(Instant::now()) }
    }

    /// A present, by this thread.
    pub(crate) fn present() -> Asked {
        if on() { Asked { by: thread(), at: ns(Instant::now()) } } else { Asked::default() }
    }
}

/// A time a thread was at `stage`; of the submit thread's, who asked for it.
#[derive(Clone, Copy, Debug)]
struct Span {
    stage: Stage,
    thread: u32,
    from: u64,
    to: u64,
    asked: Asked,
}

/// Spans too short to explain a gap are left out.
const LEAST: Duration = Duration::from_micros(5);

const RING: usize = 8192;
/// A span on its way to [`Account`]: `seq` is 1 + its place, written last.
struct Slot {
    seq: AtomicU64,
    /// Stage, thread and who asked: 8, 28 and 28 bits.
    who: AtomicU64,
    from: AtomicU64,
    to: AtomicU64,
    asked: AtomicU64,
}
static SLOTS: [Slot; RING] = [const {
    Slot { seq: AtomicU64::new(0), who: AtomicU64::new(0), from: AtomicU64::new(0), to: AtomicU64::new(0), asked: AtomicU64::new(0) }
}; RING];
static WRITTEN: AtomicU64 = AtomicU64::new(0);

const STAGE_OF: [Stage; STAGES] = {
    use Stage::*;
    [
        Execute, Complete, Sync, Take, Detile, Upload, Resolve, Lock, PresentWait, FaultWait, WorkerWait, OtherWait, Encode,
        Present, Outside, Held, Queued, Unknown,
    ]
};

fn write(stage: Stage, since: Instant, took: Duration, asked: Asked) {
    if took < LEAST {
        return;
    }
    let from = ns(since);
    let at = WRITTEN.fetch_add(1, Relaxed);
    let slot = &SLOTS[at as usize % RING];
    slot.seq.store(0, SeqCst);
    let who = u64::from(thread()) << 8 | u64::from(asked.by) << 36 | stage as u64;
    for (to, x) in [(&slot.who, who), (&slot.from, from), (&slot.to, from + took.as_nanos() as u64), (&slot.asked, asked.at)] {
        to.store(x, Release);
    }
    slot.seq.store(at + 1, SeqCst);
}

/// This thread was at `stage` from `since` until now: how long, in ns.
pub(crate) fn note(stage: Stage, since: Instant) -> u64 {
    let took = since.elapsed();
    if on() {
        write(stage, since, took, Asked::default());
    }
    took.as_nanos() as u64
}

/// The submit thread was at `stage` for what `asked` says, from `since` until
/// now.
pub(crate) fn did(stage: Stage, since: Option<Instant>, asked: Asked) {
    if let Some(since) = since {
        write(stage, since, since.elapsed(), asked);
    }
}

/// This thread waited for the guard lock from `since` for `took`: `role` is
/// [`Stage::FaultWait`], [`Stage::WorkerWait`] or [`Stage::OtherWait`].
pub(crate) fn guard_wait(role: Stage, since: Instant, took: Duration) {
    if on() {
        write(if EXECUTING.get() { Stage::Lock } else { role }, since, took, Asked::default());
    }
}

/// Whether this thread is in `ExecuteCommandLists` (known with the
/// statistics on only).
pub(crate) fn executing() -> bool {
    EXECUTING.get()
}

/// `free`, or what `wait` waits for, the wait noted as [`Stage::Lock`].
pub(crate) fn locked<T>(free: Option<T>, wait: impl FnOnce() -> T) -> T {
    free.unwrap_or_else(|| {
        let since = Instant::now();
        let got = wait();
        note(Stage::Lock, since);
        got
    })
}

/// The threads' time in `ExecuteCommandLists` and from one to the next, and of
/// each what they had on the CPU (ns).
static WALL_CPU: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// This thread enters `ExecuteCommandLists` at `at`, having had `cpu` ns.
pub(crate) fn enter(at: Instant, cpu: u64) {
    EXECUTING.set(true);
    if let Some((left, had)) = LEFT.get() {
        WALL_CPU[2].fetch_add(at.saturating_duration_since(left).as_nanos() as u64, Relaxed);
        WALL_CPU[3].fetch_add(cpu.saturating_sub(had), Relaxed);
    }
    LEFT.set(Some((at, cpu)));
}

/// It leaves it: how long that took, in ns.
pub(crate) fn leave(cpu: u64) -> u64 {
    EXECUTING.set(false);
    let Some((entered, had)) = LEFT.get() else { return 0 };
    let took = note(Stage::Execute, entered);
    WALL_CPU[0].fetch_add(took, Relaxed);
    WALL_CPU[1].fetch_add(cpu.saturating_sub(had), Relaxed);
    LEFT.set(Some((entered + Duration::from_nanos(took), cpu)));
    took
}

/// A gap as the bridge gives it (`struct gpu_gap` there), in ns.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Gap {
    /// 0: before a submission, 1: before a present; its serial or frame.
    pub(crate) kind: u64,
    pub(crate) serial: u64,
    /// The GPU was through with all before it.
    pub(crate) from: u64,
    pub(crate) commit: u64,
    /// The driver took it up and was done with it, 0 if it does not say.
    pub(crate) driver: u64,
    pub(crate) driven: u64,
    pub(crate) start: u64,
    pub(crate) end: u64,
}

/// What a gap was spent on (ns).
#[derive(Clone, Debug, Default, PartialEq)]
struct Split {
    /// Before the commit, by [`Stage`].
    host: [u64; STAGES],
    /// From the commit to the driver, in the driver, from it to the GPU.
    after: [u64; 3],
    /// Before the commit, waits of other threads for the guard lock (thread
    /// time, in none of the above).
    elsewhere: u64,
}

/// `gap`, its times on the clock of `spans`, split by what was waited for.
fn split<'a>(gap: &Gap, spans: impl Iterator<Item = &'a Span> + Clone) -> Split {
    let mut out = Split::default();
    let committed = gap.commit.clamp(gap.from, gap.start);
    let driver = gap.driver.clamp(committed, gap.start);
    let driven = gap.driven.clamp(driver, gap.start);
    out.after = [driver - committed, driven - driver, gap.start - driven];

    // The submit thread's span the commit was made in.
    let gives = |s: &&Span| matches!(s.stage, Stage::Encode | Stage::Present);
    let Some(given) = spans.clone().filter(gives).find(|s| (s.from..=s.to).contains(&gap.commit)) else {
        out.host[Stage::Unknown as usize] = committed - gap.from;
        return out;
    };
    let mut near = Vec::new();
    let mut edges = vec![gap.from, committed, given.asked.at.clamp(gap.from, committed)];
    for s in spans {
        let (from, to) = (s.from.max(gap.from), s.to.min(committed));
        if from >= to {
            continue;
        }
        if s.thread == given.thread || s.thread == given.asked.by {
            near.push(s);
            edges.extend([from, to]);
        } else if matches!(s.stage, Stage::FaultWait | Stage::WorkerWait | Stage::OtherWait) {
            out.elsewhere += to - from;
        }
    }
    edges.sort_unstable();
    // The innermost span of `thread` at `at`: the one begun last.
    let innermost = |thread: u32, at: u64| {
        let there = near.iter().filter(|s| s.thread == thread && s.from <= at && at < s.to);
        there.max_by_key(|s| (s.from, std::cmp::Reverse(s.to))).map(|s| s.stage)
    };
    for piece in edges.windows(2).filter(|p| p[0] < p[1]) {
        let at = piece[0];
        let stage = match innermost(given.thread, at) {
            Some(stage) => stage,
            None if at >= given.asked.at => Stage::Queued,
            None if given.asked.by == 0 => Stage::Held,
            None => innermost(given.asked.by, at).unwrap_or(Stage::Outside),
        };
        out.host[stage as usize] += piece[1] - at;
    }
    out
}

/// The gaps of a report's frames.
struct Account {
    spans: VecDeque<Span>,
    /// Of [`WRITTEN`], how many were read, and how many came too fast.
    read: u64,
    lost: u64,
    /// The last present's gaps: looked at when the next has the spans that
    /// were still open then.
    late: Vec<Gap>,
    gaps: u64,
    ns: u64,
    sum: Split,
    /// The longest, for level 2.
    worst: Vec<(Gap, Split)>,
}

const WORST: usize = 8;
/// Spans are kept this long, for want of a gap to go by.
const KEPT: u64 = 2_000_000_000;

static ACCOUNT: Mutex<Account> = Mutex::new(Account {
    spans: VecDeque::new(),
    read: 0,
    lost: 0,
    late: Vec::new(),
    gaps: 0,
    ns: 0,
    sum: Split { host: [0; STAGES], after: [0; 3], elsewhere: 0 },
    worst: Vec::new(),
});

impl Account {
    fn read_ring(&mut self) {
        let written = WRITTEN.load(SeqCst);
        if written - self.read > RING as u64 {
            self.lost += written - self.read - RING as u64;
            self.read = written - RING as u64;
        }
        for at in self.read..written {
            let slot = &SLOTS[at as usize % RING];
            let whole = slot.seq.load(SeqCst) == at + 1;
            let [who, from, to, asked] = [&slot.who, &slot.from, &slot.to, &slot.asked].map(|x| x.load(SeqCst));
            if !whole || slot.seq.load(SeqCst) != at + 1 {
                self.lost += 1;
                continue;
            }
            self.spans.push_back(Span {
                stage: STAGE_OF[(who & 0xff) as usize],
                thread: (who >> 8) as u32 & 0xfff_ffff,
                from,
                to,
                asked: Asked { by: (who >> 36) as u32, at: asked },
            });
        }
        self.read = written;
    }

    fn take_in(&mut self, gaps: Vec<Gap>) {
        self.read_ring();
        for gap in std::mem::replace(&mut self.late, gaps) {
            let split = split(&gap, self.spans.iter());
            let long = gap.start - gap.from;
            self.gaps += 1;
            self.ns += long;
            for (sum, x) in self.sum.host.iter_mut().zip(split.host).chain(self.sum.after.iter_mut().zip(split.after)) {
                *sum += x;
            }
            self.sum.elsewhere += split.elsewhere;
            let at = self.worst.partition_point(|(w, _)| w.start - w.from >= long);
            if at < WORST {
                self.worst.truncate(WORST - 1);
                self.worst.insert(at, (gap, split));
            }
        }
        // Gaps come in order: none still to come begins before these.
        let newest = self.spans.back().map_or(0, |s| s.to);
        let done = self.late.first().map_or(newest.saturating_sub(KEPT), |g| g.from);
        self.spans.retain(|s| s.to >= done);
    }
}

fn account() -> std::sync::MutexGuard<'static, Account> {
    ACCOUNT.lock().unwrap_or_else(|e| e.into_inner())
}

/// At a present: the gaps noted since the last, in the bridge's clock, which
/// showed `now` when ours showed `at`.
pub(crate) fn frame(gaps: &[Gap], now: u64, at: Instant) {
    let ours = ns(at);
    let to_ours = |x: u64| if x == 0 { 0 } else { (ours + x).saturating_sub(now) };
    account().take_in(gaps.iter().map(|g| g.on_clock(to_ours)).collect());
}

impl Gap {
    fn on_clock(&self, to: impl Fn(u64) -> u64) -> Gap {
        Gap {
            from: to(self.from),
            commit: to(self.commit),
            driver: to(self.driver),
            driven: to(self.driven),
            start: to(self.start),
            end: to(self.end),
            ..*self
        }
    }
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

/// The stages of `split`, the longest first; `per`: frames to share it among.
fn host_parts(split: &Split, per: f64) -> String {
    let mut parts: Vec<(u64, &str)> = split.host.iter().copied().zip(NAMES).filter(|p| ms(p.0) / per >= 0.005).collect();
    parts.sort_by_key(|p| std::cmp::Reverse(p.0));
    let mut out = String::new();
    for (ns, name) in parts {
        let _ = write!(out, "{}{name} {:.2}", if out.is_empty() { "" } else { ", " }, ms(ns) / per);
    }
    out
}

/// The report over `frames` frames: a line, then with `detail` one for each of
/// the longest gaps.
pub(crate) fn take_lines(frames: f64, detail: bool) -> Vec<String> {
    let f = frames.max(1.0);
    let mut a = account();
    let [wall, cpu, out_wall, out_cpu] = WALL_CPU.each_ref().map(|x| ms(x.swap(0, Relaxed)) / f);
    let [to_driver, in_driver, to_gpu] = a.sum.after.map(|x| ms(x) / f);
    let mut lines = vec![format!(
        "GPU gaps over 1 ms, per frame: {:.1} in all {:.2} ms, longest {:.1}; not committed {:.2} ({}); committed, driver after {to_driver:.2}, \
         in driver {in_driver:.2}, GPU after {to_gpu:.2}; guard lock waits of other threads meanwhile {:.2}; submitting threads: execute {wall:.2} ms, \
         {cpu:.2} on the CPU, between {out_wall:.2} ms, {out_cpu:.2} on the CPU{}",
        a.gaps as f64 / f,
        ms(a.ns) / f,
        a.worst.first().map_or(0.0, |(g, _)| ms(g.start - g.from)),
        ms(a.sum.host.iter().sum()) / f,
        host_parts(&a.sum, f),
        ms(a.sum.elsewhere) / f,
        if a.lost > 0 { format!("; {} stages lost", a.lost) } else { String::new() },
    )];
    if detail {
        lines.extend(a.worst.iter().map(|(g, s)| {
            format!(
                "GPU idle {:.2} ms before {} {}: not committed {:.2} ({}), driver after {:.2}, in driver {:.2}, GPU after {:.2}; it ran {:.2} ms",
                ms(g.start - g.from),
                if g.kind == 1 { "the present of frame" } else { "serial" },
                g.serial,
                ms(s.host.iter().sum()),
                host_parts(s, 1.0),
                ms(s.after[0]),
                ms(s.after[1]),
                ms(s.after[2]),
                ms(g.end.saturating_sub(g.start)),
            )
        }));
    }
    (a.gaps, a.ns, a.lost, a.sum) = (0, 0, 0, Split::default());
    a.worst.clear();
    lines
}

/// Tests: held by those that turn the notes on or read what was noted, as
/// all threads write to one ring.
#[cfg(test)]
fn noting_alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Tests: stages noted without the switch, and what came of them.
#[cfg(all(windows, test))]
pub(crate) mod seam {
    use super::*;

    pub(super) static NOTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// While it lives, every thread notes its stages.
    pub(crate) struct Noting(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    pub(crate) fn note_all() -> Noting {
        let alone = noting_alone();
        NOTED.store(true, Relaxed);
        Noting(alone)
    }

    impl Drop for Noting {
        fn drop(&mut self) {
            NOTED.store(false, Relaxed);
        }
    }

    /// The gap before submission `serial`: its length and what of it was
    /// before the commit, by stage (ns), if it is among the longest.
    pub(crate) fn before(serial: u64) -> Option<(u64, Vec<(Stage, u64)>)> {
        let a = account();
        let (g, s) = a.worst.iter().find(|(g, _)| g.kind == 0 && g.serial == serial)?;
        Some((g.start - g.from, STAGE_OF.into_iter().zip(s.host).filter(|p| p.1 > 0).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TITLE: u32 = 1;
    const SUBMIT: u32 = 2;
    const WORKER: u32 = 3;

    fn span(stage: Stage, thread: u32, from: u64, to: u64) -> Span {
        Span { stage, thread, from, to, asked: Asked::default() }
    }

    fn given(stage: Stage, by: u32, at: u64, from: u64, to: u64) -> Span {
        Span { asked: Asked { by, at }, ..span(stage, SUBMIT, from, to) }
    }

    /// Checks that `split` leaves nothing of the gap out, and gives the parts
    /// that are not 0.
    fn parts(gap: &Gap, spans: &[Span]) -> (Vec<(Stage, u64)>, [u64; 3]) {
        let s = split(gap, spans.iter());
        assert_eq!(s.host.iter().chain(&s.after).sum::<u64>(), gap.start - gap.from);
        (STAGE_OF.into_iter().zip(s.host).filter(|p| p.1 > 0).collect(), s.after)
    }

    fn gap(from: u64, commit: u64, start: u64) -> Gap {
        Gap { from, commit, start, end: start + 10, ..Default::default() }
    }

    #[test]
    fn each_stage_has_its_name_and_number() {
        for (i, stage) in STAGE_OF.into_iter().enumerate() {
            assert_eq!(stage as usize, i);
        }
        assert_eq!(NAMES[Stage::Unknown as usize], "unknown");
        assert_eq!(NAMES[Stage::Encode as usize], "encode");
        assert_eq!(NAMES[Stage::PresentWait as usize], "present wait");
    }

    /// The commit is late because the title's thread detiled: that is blamed,
    /// not the upload it was part of, nor what ran before the GPU ran dry.
    #[test]
    fn a_late_submission_is_blamed_on_the_stage_that_ran() {
        let spans = [
            span(Stage::Sync, TITLE, 40, 95),
            span(Stage::Take, TITLE, 100, 110),
            span(Stage::Detile, TITLE, 110, 180),
            span(Stage::Upload, TITLE, 98, 185),
            span(Stage::Execute, TITLE, 30, 200),
            given(Stage::Encode, TITLE, 190, 192, 230),
        ];
        let (host, after) = parts(&gap(100, 225, 230), &spans);
        use Stage::*;
        assert_eq!(host, [(Execute, 5), (Take, 10), (Detile, 70), (Upload, 5), (Encode, 33), (Queued, 2)]);
        assert_eq!(after, [0, 0, 5]);
    }

    /// The submit thread is what counts while it is at something, whatever
    /// the title's thread does beside it.
    #[test]
    fn the_submit_thread_comes_first() {
        let spans = [
            given(Stage::Present, TITLE, 90, 95, 140),
            span(Stage::Sync, TITLE, 100, 160),
            given(Stage::Encode, TITLE, 165, 170, 200),
        ];
        let (host, _) = parts(&gap(100, 190, 190), &spans);
        assert_eq!(host, [(Stage::Sync, 20), (Stage::Encode, 20), (Stage::Present, 40), (Stage::Outside, 5), (Stage::Queued, 5)]);
    }

    #[test]
    fn a_title_that_records_is_outside_and_a_wait_is_held() {
        let given_at = |by| [span(Stage::Execute, TITLE, 0, 90), given(Stage::Encode, by, 150, 150, 170)];
        assert_eq!(parts(&gap(100, 160, 160), &given_at(TITLE)).0, [(Stage::Encode, 10), (Stage::Outside, 50)]);
        assert_eq!(parts(&gap(100, 160, 160), &given_at(0)).0, [(Stage::Encode, 10), (Stage::Held, 50)]);
        // Nothing noted at the commit: no guess.
        assert_eq!(parts(&gap(100, 180, 180), &given_at(TITLE)).0, [(Stage::Unknown, 80)]);
    }

    /// A wait for a lock is blamed inside the stage it was in; those of other
    /// threads are told beside the parts.
    #[test]
    fn lock_waits_are_told_apart() {
        let spans = [
            span(Stage::Lock, TITLE, 110, 130),
            span(Stage::Sync, TITLE, 100, 140),
            span(Stage::WorkerWait, WORKER, 90, 120),
            span(Stage::WorkerWait, WORKER + 1, 100, 150),
            given(Stage::Encode, TITLE, 140, 140, 150),
        ];
        let g = gap(100, 140, 145);
        assert_eq!(parts(&g, &spans).0, [(Stage::Sync, 20), (Stage::Lock, 20)]);
        assert_eq!(split(&g, spans.iter()).elsewhere, 20 + 40);
    }

    /// Committed in time: the driver and the GPU have the gap.
    #[test]
    fn after_the_commit_it_is_the_drivers_and_the_gpus() {
        let spans = [given(Stage::Encode, TITLE, 10, 10, 60)];
        let g = Gap { driver: 120, driven: 150, ..gap(100, 50, 190) };
        assert_eq!(parts(&g, &spans), (vec![], [20, 30, 40]));
        // The driver does not say.
        assert_eq!(parts(&gap(100, 50, 190), &spans), (vec![], [0, 0, 90]));
        // It was at it before the commit, or after the start.
        let g = Gap { driver: 40, driven: 500, ..gap(100, 50, 190) };
        assert_eq!(parts(&g, &spans), (vec![], [0, 90, 0]));
    }

    /// From the ring to the report: spans noted here, a gap on another clock.
    #[test]
    fn a_report_names_the_stage() {
        let _alone = noting_alone();
        let read = WRITTEN.load(SeqCst);
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let took = Duration::from_millis;
        write(Stage::Resolve, at(3), took(6), Asked::default());
        // Too short to matter.
        write(Stage::Sync, at(3), Duration::from_micros(4), Asked::default());
        write(Stage::Encode, at(10), took(4), Asked { by: thread(), at: ns(at(9)) });
        let mut a = Account {
            spans: VecDeque::new(),
            read,
            lost: 0,
            late: Vec::new(),
            gaps: 0,
            ns: 0,
            sum: Split::default(),
            worst: Vec::new(),
        };
        let clock = |ms: u64| ns(at(ms));
        a.take_in(vec![gap(clock(1), clock(13), clock(14))]);
        assert_eq!(a.gaps, 0, "not before the spans open then are closed");
        a.take_in(Vec::new());
        assert_eq!((a.gaps, a.lost), (1, 0));
        assert_eq!(host_parts(&a.sum, 1.0), "resolve 6.00, encode 3.00, outside execute 2.00, queued 1.00");
        assert_eq!(host_parts(&a.sum, 2.0), "resolve 3.00, encode 1.50, outside execute 1.00, queued 0.50");
        assert_eq!(a.sum.after, [0, 0, 1_000_000]);
        assert_eq!(a.worst.len(), 1);
    }

    #[test]
    fn only_the_longest_gaps_are_kept() {
        let mut a = Account {
            spans: VecDeque::new(),
            read: WRITTEN.load(SeqCst),
            lost: 0,
            late: (1..=20).map(|i| gap(100, 100, 100 + i * 7 % 23)).collect(),
            gaps: 0,
            ns: 0,
            sum: Split::default(),
            worst: Vec::new(),
        };
        a.take_in(Vec::new());
        let long: Vec<u64> = a.worst.iter().map(|(g, _)| g.start - g.from).collect();
        let mut all: Vec<u64> = (1..=20).map(|i| i * 7 % 23).collect();
        all.sort_unstable_by_key(|&x| std::cmp::Reverse(x));
        assert_eq!(long, all[..WORST]);
        assert_eq!(a.gaps, 20);
    }
}
