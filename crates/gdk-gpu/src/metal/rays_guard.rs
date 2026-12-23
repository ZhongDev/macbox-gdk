//! mac (`MACBOX_HW_RAYS=1`): keeps programs whose ray queries are slow from
//! asking them.
//!
//! A ray query can take 50 times as long as the title's own walk and no
//! number the program could count shows it: the time goes inside Metal, in a
//! structure built from a tree that was read half old, say. So the GPU time
//! of every dispatch of a program with a query is taken (`Times`; the bridge
//! gives such dispatches encoders of their own), and compared with the same
//! program's time without queries, for each thread group. The host can send
//! a program to its own walk at any time (`gdk_shader::rays::AT_HELD`), and
//! does so where that is faster ([`crate::ray_rule`]).
//!
//! The rule sees times of finished frames alone, two to four frames late.
//! What it writes is seen by thread groups that have not started yet, so of
//! a program's frames only those count that were submitted after the last
//! change and were through before the next.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use gdk_shader::rays::{AT_HELD, AT_SCORES, AT_TALLIES, HELD, HwRays, SCORES, TALLY};

use super::queue;
use crate::ray_rule::{Doing, Note, Rule, Time, Told, What};

/// Entries of [`Times`] (`TIMED_ENTRIES` in tools/macos/metal-bridge.sh).
const ENTRIES: usize = 1024;

/// The time of an encoder in a command buffer that ended in an error
/// (`TIMED_GAVE_UP` there): to the rule one without end.
const GAVE_UP_ON: u64 = u64::MAX;

/// One encoder's time.
#[repr(C)]
struct Entry {
    /// 1 + how many entries came before it, written last.
    seq: AtomicU64,
    tag: AtomicU64,
    number: AtomicU64,
    groups: AtomicU64,
    ns: AtomicU64,
}

/// What the bridge writes (`timed_ring` there).
#[repr(C)]
pub(crate) struct Times {
    /// The frame whose work is being submitted.
    tag: AtomicU64,
    written: AtomicU64,
    lost: AtomicU64,
    entries: [Entry; ENTRIES],
}

static TIMES: Times = Times {
    tag: AtomicU64::new(0),
    written: AtomicU64::new(0),
    lost: AtomicU64::new(0),
    entries: [const {
        Entry { seq: AtomicU64::new(0), tag: AtomicU64::new(0), number: AtomicU64::new(0), groups: AtomicU64::new(0), ns: AtomicU64::new(0) }
    }; ENTRIES],
};

/// The address of [`Times`] for the bridge, 0 without the guard: then no
/// dispatch is timed.
pub(crate) fn times() -> u64 {
    if on() || cfg!(test) { &raw const TIMES as u64 } else { 0 }
}

/// Whether the guard runs: with `MACBOX_HW_RAYS=1`, unless
/// `MACBOX_HW_RAYS_GUARD=0`. (With `first` and `all` a program has no walk of
/// its own to go to.)
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if seam::HERE.get() {
        return true;
    }
    crate::mac_switches::hw_rays() == HwRays::Auto && crate::mac_switches::hw_rays_guard()
}

/// Tests: the guard without its switch, for one program.
#[cfg(test)]
pub(crate) mod seam {
    use super::*;

    thread_local! {
        /// This thread's frames are the guard's.
        pub(super) static HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    /// The program that is guarded, whatever thread translates it.
    pub(super) static ONLY: Mutex<Vec<u8>> = Mutex::new(Vec::new());

    /// The guard is for the program of `container`, with this thread's
    /// frames. The number it goes by.
    pub(crate) fn guard_only(container: &[u8]) -> u32 {
        HERE.set(true);
        *ONLY.lock().unwrap() = container.to_vec();
        gdk_shader::rays::score_of_container(container).expect("a compute program")
    }

    /// A frame of a test that submits by itself, up to serial `last`.
    pub(crate) fn frame(m: &crate::metal::Metal, last: u64) {
        guard().frame(last, |serial| m.completed() >= serial);
    }

    /// As the bridge says it of a dispatch submitted now. (None is at the GPU.)
    pub(crate) fn gave_up_on(k: u32) {
        let n = TIMES.written.load(Ordering::Acquire);
        let e = &TIMES.entries[n as usize % ENTRIES];
        for (to, x) in [(&e.tag, TIMES.tag.load(Ordering::SeqCst)), (&e.number, k.into()), (&e.groups, 0), (&e.ns, GAVE_UP_ON), (&e.seq, n + 1)] {
            to.store(x, Ordering::Release);
        }
        TIMES.written.store(n + 1, Ordering::Release);
    }

    /// Whether it is in a hold of the rule's, not told so for a look.
    pub(crate) fn holds(k: u32) -> bool {
        guard().rule.programs.get(&(k as usize)).is_some_and(|p| p.doing == Doing::Hold)
    }

    /// What the rule is told of a program instead of the GPU's times.
    struct Told {
        number: u64,
        ns_a_group: u64,
        /// The GPU's times: thread groups and nanoseconds of each encoder.
        real: Vec<(u64, u64)>,
    }
    static TOLD: Mutex<Option<Told>> = Mutex::new(None);

    /// From now on a thread group of program `k` takes `ns` for the rule,
    /// whatever the GPU says: that has in it what else the GPU does. All else
    /// is as ever: which dispatches are timed, for what frame, how many
    /// thread groups they had.
    pub(crate) fn takes(k: u32, ns: u64) {
        let mut told = TOLD.lock().unwrap();
        let real = told.take().map(|t| t.real).unwrap_or_default();
        *told = Some(Told { number: k.into(), ns_a_group: ns, real });
    }

    /// The GPU's times of it since the last call: thread groups and
    /// nanoseconds of each encoder.
    pub(crate) fn real() -> Vec<(u64, u64)> {
        TOLD.lock().unwrap().as_mut().map(|t| std::mem::take(&mut t.real)).unwrap_or_default()
    }

    /// The time the rule is told for one of the GPU's.
    pub(super) fn time(number: u64, groups: u64, ns: u64) -> u64 {
        match &mut *TOLD.lock().unwrap() {
            Some(t) if t.number == number && ns != GAVE_UP_ON => {
                t.real.push((groups, ns));
                groups * t.ns_a_group
            }
            _ => ns,
        }
    }

    /// The times since the last lines, by what the program was told (free,
    /// held, tried): frames and thread groups.
    pub(crate) fn seen(k: u32) -> [(u32, u64); 3] {
        guard().rule.programs[&(k as usize)].windows.map(|w| (w.frames, w.groups))
    }
}

// The host: the bridge's times to the rule, what it says to the GPU.

/// The programs with a query, by the number of their score: their hashes.
static NAMES: Mutex<BTreeMap<usize, Vec<String>>> = Mutex::new(BTreeMap::new());

fn names() -> std::sync::MutexGuard<'static, BTreeMap<usize, Vec<String>>> {
    NAMES.lock().unwrap_or_else(|e| e.into_inner())
}

/// A program of the title's (`container`) was translated with a query. It
/// starts held, for its first software times.
pub(crate) fn note_program(hash: &str, container: &[u8]) {
    let ours = on();
    #[cfg(test)]
    let ours = ours || *seam::ONLY.lock().unwrap() == container;
    if !ours {
        return;
    }
    let Some(k) = gdk_shader::rays::score_of_container(container) else { return };
    let mut names = names();
    let of = names.entry(k as usize).or_default();
    if of.is_empty()
        && !GAVE_UP.load(Ordering::Relaxed)
        && let Some(w) = word(AT_HELD, k)
    {
        w.store(HELD, Ordering::Relaxed);
    }
    if !of.iter().any(|h| h == hash) {
        of.push(hash.to_owned());
    }
}

/// The number the dispatches of a program go by, if they are timed.
pub(crate) fn number_of(hash: &str) -> Option<u8> {
    names().iter().find(|(_, of)| of.iter().any(|h| h == hash)).map(|(&k, _)| k as u8)
}

const _: () = assert!(SCORES == 256);

/// Dword `k` of one of the ray data's tables.
fn word(table: u32, k: u32) -> Option<&'static AtomicU32> {
    super::rays::choice_word(table + 4 * k)
}

/// No times came: everything is as without the guard.
static GAVE_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Default)]
struct Guard {
    rule: Rule,
    frame: u64,
    /// Entries of [`Times`] read.
    read: u64,
    /// Frames submitted, with what tells that the GPU is through with them.
    open: VecDeque<(u64, u64)>,
    /// Their times so far.
    sums: BTreeMap<u64, BTreeMap<usize, Time>>,
    /// The tallies at the last lines.
    tallies: BTreeMap<usize, [u32; TALLY as usize]>,
}

static GUARD: OnceLock<Mutex<Guard>> = OnceLock::new();

fn guard() -> std::sync::MutexGuard<'static, Guard> {
    GUARD.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

impl Guard {
    /// Takes the entries written since the last time.
    fn drain(&mut self) {
        let written = TIMES.written.load(Ordering::Acquire);
        self.read = self.read.max(written.saturating_sub(ENTRIES as u64));
        while self.read < written {
            let e = &TIMES.entries[self.read as usize % ENTRIES];
            match e.seq.load(Ordering::Acquire) {
                seq if seq == self.read + 1 => {
                    let [tag, number, groups, ns] = [&e.tag, &e.number, &e.groups, &e.ns].map(|x| x.load(Ordering::Relaxed));
                    #[cfg(test)]
                    let ns = seam::time(number, groups, ns);
                    // How many thread groups a record asked for may not be known.
                    let (ms, groups) = if ns == GAVE_UP_ON { (f64::INFINITY, groups.max(1)) } else { (ns as f64 * 1e-6, groups) };
                    let t = self.sums.entry(tag).or_default().entry(number as usize).or_default();
                    *t = Time { ms: t.ms + ms, groups: t.groups + groups };
                }
                // Not written to its end yet: next time.
                seq if seq <= self.read => break,
                _ => {}
            }
            self.read += 1;
        }
    }

    /// `token` stands for all that was submitted so far; `is_through` says
    /// whether the GPU is through with what a token stands for.
    fn frame(&mut self, token: u64, is_through: impl Fn(u64) -> bool) {
        // What was submitted since the last call carries `self.frame`.
        self.open.push_back((self.frame, token));
        let mut through = Vec::new();
        while let Some(&(frame, token)) = self.open.front()
            && is_through(token)
        {
            through.push(frame);
            self.open.pop_front();
        }
        // A command buffer's times are written before it counts as through.
        self.drain();
        let finished: Vec<_> = through.iter().map(|f| (*f, self.sums.remove(f).unwrap_or_default().into_iter().collect())).collect();
        if let Some(&last) = through.last() {
            self.sums.retain(|f, _| *f > last);
        }
        self.decide(&finished);
    }

    fn decide(&mut self, finished: &[(u64, Vec<(usize, Time)>)]) {
        let now = self.frame + 1;
        for (k, told) in self.rule.frame(now, finished) {
            if let Some(w) = word(AT_HELD, k as u32) {
                w.store(told as u32, Ordering::Relaxed);
            }
        }
        // Before anything is submitted under the new number.
        self.frame = now;
        TIMES.tag.store(now, Ordering::SeqCst);
        for n in self.rule.notes() {
            tracing::info!(frame = now, "hardware rays: {}", said(&n));
        }
    }
}

/// Once a frame, after its last submission.
pub(crate) fn frame() {
    if !on() || GAVE_UP.load(Ordering::Relaxed) {
        return;
    }
    let lost = TIMES.lost.load(Ordering::Relaxed);
    if lost >= 64 && TIMES.written.load(Ordering::Relaxed) == 0 {
        tracing::warn!(lost, "hardware rays: the GPU gives no times: programs choose by their scores alone");
        GAVE_UP.store(true, Ordering::Relaxed);
        for k in 0..SCORES {
            if let Some(w) = word(AT_HELD, k) {
                w.store(0, Ordering::Relaxed);
            }
        }
        return;
    }
    guard().frame(queue::pending_token(), queue::token_finished);
}

fn name(k: usize) -> String {
    names().get(&k).map_or_else(|| format!("score {k}"), |of| of.join(" and "))
}

fn said(n: &Note) -> String {
    let who: Vec<_> = n
        .who
        .iter()
        .map(|&(k, ms, soft)| match n.what {
            What::First => format!("{} ({ms:.2} ms in software)", name(k)),
            _ if ms.is_infinite() => format!("{} (the GPU gave up on it, or on what ran with it; {soft:.2} ms in software)", name(k)),
            _ => format!("{} ({ms:.2} ms, {soft:.2} ms in software)", name(k)),
        })
        .collect();
    let (who, frames) = (who.join(", "), n.frames);
    match n.what {
        What::First => format!("programs that ask queries from now on: {who}"),
        What::Slow => format!("slow with queries, {} programs held: {who}", n.programs),
        What::Confirmed => format!("it was the queries, tried again in {frames} frames: {who}"),
        What::FalseAlarm => format!("software is as slow, {} programs let go after {frames} frames: {who}", n.programs),
        What::Gone => format!("not run since, {} programs let go after {frames} frames: {who}", n.programs),
        What::StillSlow => format!("tried and still slow, held for {frames} frames more: {who}"),
        What::Loses => format!("slower with queries each time, held for {frames} frames: {who}"),
        What::Released => format!("tried and not slow, {} programs let go after {frames} frames: {who}", n.programs),
    }
}

/// What each program took since the last call, a line each. Empty without
/// the guard.
pub(crate) fn lines() -> Vec<String> {
    if !on() {
        return Vec::new();
    }
    let mut g = guard();
    let g = &mut *g;
    let mut lines = Vec::new();
    for (&k, p) in &mut g.rule.programs {
        let [asks, soft, tried] = std::mem::take(&mut p.windows).map(|w| {
            if w.frames == 0 { "-".to_owned() } else { format!("{:.2} ms ({} frames, {:.2} us a group)", w.ms / f64::from(w.frames), w.frames, w.ms * 1e3 / w.groups as f64) }
        });
        let score = word(AT_SCORES, k as u32).map_or(0, |w| w.load(Ordering::Relaxed) as i32);
        let now: [u32; TALLY as usize] = std::array::from_fn(|i| word(AT_TALLIES, TALLY * k as u32 + i as u32).map_or(0, |w| w.load(Ordering::Relaxed)));
        let was = std::mem::replace(g.tallies.entry(k).or_default(), now);
        let [walks, given, dropped, many] = std::array::from_fn(|i| now[i].wrapping_sub(was[i]));
        let state = match (p.doing, p.told) {
            (Doing::New, _) => "waits for software times",
            (Doing::Hold, Told::Held) => "held",
            (Doing::Hold, _) => "held, being tried",
            _ => "asks",
        };
        lines.push(format!(
            "{}: {state}; a frame with queries {asks}, in software {soft}, tried {tried}; score {score}; \
             of {walks} walks looked at: triangles given beside the nearest {given}, left out {dropped}, walks over the limit {many}",
            name(k)
        ));
    }
    let lost = TIMES.lost.swap(0, Ordering::Relaxed);
    if lost != 0 {
        lines.push(format!("{lost} encoders without a time"));
    }
    lines
}
