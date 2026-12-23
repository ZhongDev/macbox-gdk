//! mac (`MACBOX_HW_RAYS=1`): which programs may ask ray queries, by the GPU
//! time they take with and without. `crate::metal::rays_guard` brings the
//! times and passes on what the rule says; there is no clock and no GPU here.
//!
//! A program is timed without queries before it asks any, and again now and
//! then. Where queries take more than twice as long in two of eight frames it
//! goes to its own walk, and all others with it where they take more than
//! four times as long, or are slow in several programs: they walk the same
//! structures. (At once where the GPU gave up on it.) Then new software times say whether it was the queries. If
//! so, one thread group in 128 tries them again after a pause (a query 30
//! times slower than software shows there), then one in 8 (3 times), then one
//! whole program, then all; each time it is still slow the pause doubles.
//! Where some of the programs held are slow then and the others are not, those
//! go on without them: each of the slow ones has a hold of its own. A
//! program that is a little slower with queries at every look goes to its own
//! walk by itself, for longer.

use std::collections::{BTreeMap, VecDeque};

use gdk_shader::rays::{HELD, TRIED, TRIED_MORE};

/// What a program is told: the values of `AT_HELD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Told {
    /// It does as its own score says.
    Free = 0,
    Held = HELD,
    /// One thread group in 128 asks, or one in 8.
    Tried = TRIED,
    TriedMore = TRIED_MORE,
}

/// The GPU time of a program's dispatches of one frame; without end where the
/// GPU gave up on one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Time {
    pub(crate) ms: f64,
    pub(crate) groups: u64,
}

impl Time {
    fn each(self) -> f64 {
        self.ms / self.groups as f64
    }
}

/// Clean times a verdict needs, of the program without queries.
const ENOUGH: usize = 2;
/// Times kept to compare with, and of the program as it asks.
const KEPT: usize = 6;
const RECENT: usize = 8;
/// A frame is slow at this many times what software would take, and so much
/// more in ms.
pub(crate) const SLOW: f64 = 2.0;
const SLOW_MS: f64 = 0.5;
/// So many slow frames of the last 8 are a blow-up: it need not be there in
/// every frame, as where a top level is refused every other time. So are as
/// many of the last 32 that are very slow.
const SLOW_FRAMES: u32 = 2;
const LATELY: u32 = 0xFF;
const VERY: f64 = 10.0;
const VERY_MS: f64 = 5.0;
/// From this on all programs are held, not the one alone: they walk the same
/// structures.
const BLOWN: f64 = 4.0;
/// Against software times taken after it, a blow-up must still be this slow.
const STILL: f64 = 1.5;
const STILL_MS: f64 = 0.3;
/// The same where only some thread groups asked; and what one takes at most
/// that is surely not slow there.
const TRIED_SLOW: f64 = 1.25;
const TRIED_MS: f64 = 0.1;
const TRIED_WELL: f64 = 1.1;
/// A program this much slower with queries at so many looks in a row is
/// better off without.
const LOSES: f64 = 1.1;
const LOSES_MS: f64 = 0.05;
const LOOKS: u32 = 3;
/// Frames between looks at a program's software time: the first, the most.
const LOOK: u64 = 32;
const LOOK_MOST: u64 = 256;
/// Frames until a hold is tried again: after a blow-up and for a program that
/// loses; each doubles up to the second.
const REST: [u64; 2] = [60, 960];
const REST_LOSER: [u64; 2] = [1024, 8192];
/// Frames of calm after which the next hold starts with a short rest again.
const CALM: u64 = 600;
/// Frames of a trial, and how long is waited for times of a program that may
/// not run any more.
const TRIAL: usize = 3;
const PATIENCE: u64 = 30;
/// For one that runs only now and then, as many frames as this many of its
/// runs take, if those are no more than so many frames apart.
const RUNS: u64 = 3;
const RARE: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Doing {
    /// No software times yet: held until there are.
    New,
    Asks,
    /// Held for a few frames for its software time.
    Look,
    /// In one of the rule's holds.
    Hold,
}

/// Clean times of a window of the log: ms, thread groups, frames.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Window {
    pub(crate) ms: f64,
    pub(crate) groups: u64,
    pub(crate) frames: u32,
}

#[derive(Debug)]
pub(crate) struct Program {
    pub(crate) told: Told,
    pub(crate) doing: Doing,
    /// Held by itself, whatever all others do.
    alone: bool,
    /// The first frame submitted under `told`.
    since: u64,
    /// The last frame it ran in, and how many after the one before.
    seen: u64,
    every: u64,
    soft: VecDeque<Time>,
    asking: VecDeque<Time>,
    /// Clean times since `since`.
    fresh: usize,
    /// The slow ones of the last 32 since then, a bit each, the last lowest;
    /// the very slow ones.
    slow: u32,
    very: u32,
    look_at: u64,
    look_gap: u64,
    lost: u32,
    /// The last rest of a hold of its own, and when that ended.
    rest: u64,
    ended: u64,
    pub(crate) windows: [Window; 3],
}

impl Program {
    fn new() -> Program {
        Program {
            told: Told::Held,
            doing: Doing::New,
            alone: false,
            since: 0,
            seen: 0,
            every: 1,
            soft: VecDeque::new(),
            asking: VecDeque::new(),
            fresh: 0,
            slow: 0,
            very: 0,
            look_at: 0,
            look_gap: LOOK,
            lost: 0,
            rest: 0,
            ended: 0,
            windows: Default::default(),
        }
    }

    /// Tells it `told` from frame `now` on.
    fn tell(&mut self, told: Told, now: u64) {
        (self.told, self.since, self.fresh) = (told, now, 0);
        (self.slow, self.very) = (0, 0);
        if told != Told::Held {
            self.asking.clear();
        }
    }

    fn slow_lately(&self) -> bool {
        self.slow & LATELY != 0
    }

    fn blown(&self) -> bool {
        (self.slow & LATELY).count_ones() >= SLOW_FRAMES || self.very.count_ones() >= SLOW_FRAMES
    }

    /// As [`Self::tell`], for a look at its software time: the slow frames
    /// before that still count after it.
    fn tell_for_look(&mut self, told: Told, now: u64) {
        let was = (self.slow, self.very);
        self.tell(told, now);
        (self.slow, self.very) = was;
    }

    /// How many frames are waited for times of it.
    fn patience(&self) -> u64 {
        PATIENCE.max(RUNS * self.every.min(RARE))
    }

    /// What `groups` thread groups take in software, by the times kept: the
    /// slowest of them, and the mean. Those of much smaller dispatches say
    /// nothing of a large one.
    fn software(&self, groups: u64) -> Option<(f64, f64)> {
        cost(&self.soft, groups).map(|(most, mean)| (most * groups as f64, mean * groups as f64))
    }
}

/// The most and the mean time of a thread group in `times`, but for those of
/// far fewer than `groups`.
fn cost(times: &VecDeque<Time>, groups: u64) -> Option<(f64, f64)> {
    let of: Vec<f64> = times.iter().filter(|t| t.groups.saturating_mul(8) >= groups).map(|t| t.each()).collect();
    (!of.is_empty()).then(|| (of.iter().copied().fold(0.0, f64::max), of.iter().sum::<f64>() / of.len() as f64))
}

fn push(to: &mut VecDeque<Time>, t: Time, most: usize) {
    if to.len() == most {
        to.pop_front();
    }
    to.push_back(t);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Software times are waited for that say whether it was the queries.
    Check,
    Rest { until: u64 },
    /// Some thread groups of the slow programs ask.
    Try(Told),
    /// One of the slow programs asks as it likes.
    Scout(usize),
}

/// Programs held together.
#[derive(Debug)]
struct Hold {
    /// All there are, those that come later too, but for those held alone;
    /// else those of `who`, which are.
    all: bool,
    /// The slow ones, with a slow time.
    who: BTreeMap<usize, Time>,
    step: Step,
    since: u64,
    began: u64,
    rest: u64,
    most: u64,
}

/// A hold or a release, for the log.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Note {
    pub(crate) what: What,
    /// Programs with the time they took and what software takes for as much.
    pub(crate) who: Vec<(usize, f64, f64)>,
    /// How many programs it holds or lets go.
    pub(crate) programs: usize,
    /// Frames: until the next try, or that it was held.
    pub(crate) frames: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum What {
    /// The first software times of a program are there: it asks.
    First,
    Slow,
    Confirmed,
    FalseAlarm,
    /// None of the slow ones has run since.
    Gone,
    StillSlow,
    Loses,
    Released,
}

/// Decides from the times of finished frames which programs may ask.
#[derive(Debug, Default)]
pub(crate) struct Rule {
    pub(crate) programs: BTreeMap<usize, Program>,
    holds: Vec<Hold>,
    /// The last rest of a hold of all, and when it ended.
    rest: u64,
    ended: u64,
    notes: Vec<Note>,
}

/// The next rest: twice the last one, if that is not long past.
fn next_rest(last: u64, ended: u64, now: u64, [first, most]: [u64; 2]) -> u64 {
    if last == 0 || now.saturating_sub(ended) > CALM.max(last) { first } else { (last * 2).clamp(first, most) }
}

impl Rule {
    /// Takes the times of `finished` frames, in order, and says what programs
    /// are told from frame `now` on, where that changes. A program not heard
    /// of before was held from its start.
    pub(crate) fn frame(&mut self, now: u64, finished: &[(u64, Vec<(usize, Time)>)]) -> Vec<(usize, Told)> {
        let before: BTreeMap<usize, Told> = self.programs.iter().map(|(&k, p)| (k, p.told)).collect();
        let mut blown: BTreeMap<usize, Time> = BTreeMap::new();
        for (frame, times) in finished {
            for &(k, t) in times {
                if t.groups != 0 {
                    let p = self.programs.entry(k).or_insert_with(Program::new);
                    if p.seen != 0 {
                        p.every = frame.saturating_sub(p.seen);
                    }
                    p.seen = *frame;
                    if *frame >= p.since && take(p, t, now) {
                        blown.insert(k, t);
                    }
                }
            }
        }
        self.scouts(now, &mut blown);
        self.hold_slow(now, blown);
        let mut holds = std::mem::take(&mut self.holds);
        // One held alone waits while all others are held.
        let all = holds.iter().any(|h| h.all);
        holds.retain_mut(|h| (all && !h.all) || self.step(now, h));
        // Those that a step made.
        holds.append(&mut self.holds);
        self.holds = holds;
        self.look(now);
        self.programs
            .iter()
            .filter(|(k, p)| *before.get(k).unwrap_or(&Told::Held) != p.told)
            .map(|(&k, p)| (k, p.told))
            .collect()
    }

    /// Holds and releases since the last call.
    pub(crate) fn notes(&mut self) -> Vec<Note> {
        std::mem::take(&mut self.notes)
    }

    fn note(&mut self, what: What, who: &BTreeMap<usize, Time>, programs: usize, frames: u64) {
        let who = who.iter().map(|(&k, &t)| (k, t.ms, self.programs[&k].software(t.groups).map_or(0.0, |s| s.1))).collect();
        self.notes.push(Note { what, who, programs, frames });
    }

    /// A scout that is slow ends its trial, and is no blow-up of its own.
    fn scouts(&mut self, now: u64, blown: &mut BTreeMap<usize, Time>) {
        let mut holds = std::mem::take(&mut self.holds);
        for h in &mut holds {
            if let Step::Scout(k) = h.step
                && let Some(t) = blown.remove(&k)
            {
                h.who.insert(k, t);
                self.again(now, h);
            }
        }
        self.holds = holds;
    }

    /// Hold `h` goes on, for longer.
    fn again(&mut self, now: u64, h: &mut Hold) {
        h.rest = (h.rest * 2).min(h.most);
        (h.step, h.since) = (Step::Rest { until: now + h.rest }, now);
        for k in h.who.keys() {
            let p = self.programs.get_mut(k).expect("known");
            if p.told != Told::Held {
                p.tell(Told::Held, now);
            }
        }
        self.note(What::StillSlow, &h.who, h.who.len(), h.rest);
    }

    /// In a trial of hold `h` some of its programs are slow. True if it goes on
    /// without them: they were held with others that surely are not, or that
    /// were not tried yet.
    fn part(&mut self, now: u64, h: &mut Hold) -> bool {
        if !h.all {
            return false;
        }
        let slow: Vec<usize> = h.who.keys().copied().filter(|k| self.programs[k].blown()).collect();
        let well = |k: &usize| {
            let p = &self.programs[k];
            p.asking.back().is_some_and(|t| match (cost(&p.asking, t.groups), cost(&p.soft, t.groups)) {
                (Some((_, asks)), Some((_, soft))) => p.asking.len() >= ENOUGH && asks < TRIED_WELL * soft,
                _ => false,
            })
        };
        if !h.who.keys().all(|k| slow.contains(k) || well(k)) {
            return false;
        }
        let others = |r: &Rule, k: usize| r.programs[&k].doing == Doing::Hold && !r.programs[&k].alone && !h.who.contains_key(&k);
        let untried: Vec<usize> = self.programs.keys().copied().filter(|&k| others(self, k)).collect();
        if slow.len() == h.who.len() && untried.is_empty() {
            return false;
        }
        let rest = (h.rest * 2).min(h.most);
        for k in slow {
            let t = h.who.remove(&k).expect("one of them");
            let p = self.programs.get_mut(&k).expect("known");
            let t = p.asking.back().copied().unwrap_or(t);
            p.alone = true;
            p.tell(Told::Held, now);
            let who = BTreeMap::from([(k, t)]);
            self.note(What::StillSlow, &who, 1, rest);
            self.holds.push(Hold { all: false, who, step: Step::Rest { until: now + rest }, since: now, began: h.began, rest, most: h.most });
        }
        if h.who.is_empty() {
            for k in untried {
                let p = self.programs.get_mut(&k).expect("known");
                p.tell(Told::Tried, now);
                h.who.insert(k, p.soft.back().copied().unwrap_or_default());
            }
            (h.step, h.since) = (Step::Try(Told::Tried), now);
        }
        true
    }

    fn hold_slow(&mut self, now: u64, mut who: BTreeMap<usize, Time>) {
        if who.is_empty() {
            return;
        }
        // One after the other within a few frames is one blow-up.
        let near = |h: &Hold| !h.all && h.step == Step::Check;
        let all = who.len() > 1
            || self.holds.iter().any(near)
            || who.iter().any(|(k, t)| t.ms.is_infinite() || self.programs[k].software(t.groups).is_some_and(|(most, _)| t.ms > BLOWN * most));
        if all {
            for h in self.holds.extract_if(.., |h| near(h)) {
                for k in h.who.keys() {
                    self.programs.get_mut(k).expect("known").alone = false;
                }
                who.extend(h.who);
            }
            // What else is held alone stays so, but is not tried now.
            for h in self.holds.iter_mut().filter(|h| !h.all) {
                for k in h.who.keys() {
                    let p = self.programs.get_mut(k).expect("known");
                    if p.told != Told::Held {
                        p.tell(Told::Held, now);
                        (h.step, h.since) = (Step::Rest { until: now + h.rest }, now);
                    }
                }
            }
        }
        let mut held = 0;
        for (k, p) in &mut self.programs {
            if p.doing != Doing::New && if all { !p.alone } else { who.contains_key(k) } {
                p.doing = Doing::Hold;
                p.alone = !all;
                held += 1;
                if p.told != Told::Held {
                    p.tell(Told::Held, now);
                }
            }
        }
        self.note(What::Slow, &who, held, 0);
        self.holds.push(Hold { all, who, step: Step::Check, since: now, began: now, rest: 0, most: REST[1] });
    }

    /// Takes hold `h` a step on, if it is time; false once it is over.
    fn step(&mut self, now: u64, h: &mut Hold) -> bool {
        let late = now.saturating_sub(h.since) > h.who.keys().map(|k| self.programs[k].patience()).max().unwrap_or(PATIENCE);
        let fresh = |r: &Rule, k: &usize| r.programs[k].fresh;
        match h.step {
            Step::Check => {
                if !late && h.who.iter().any(|(k, t)| t.ms.is_finite() && fresh(self, k) < ENOUGH) {
                    return true;
                }
                // Against the times since: the view may have changed, and
                // the GPU's clock.
                let slow = |k: &usize, t: &Time| {
                    if t.ms.is_infinite() {
                        return true;
                    }
                    let p = &self.programs[k];
                    let since = p.soft.iter().rev().take(p.fresh).copied().collect();
                    cost(&since, t.groups).is_some_and(|(_, mean)| {
                        let soft = mean * t.groups as f64;
                        t.ms > STILL * soft && t.ms > soft + STILL_MS
                    })
                };
                let (is, not): (BTreeMap<_, _>, BTreeMap<_, _>) = h.who.iter().map(|(&k, &t)| (k, t)).partition(|(k, t)| slow(k, t));
                if is.is_empty() {
                    let ran = not.keys().any(|k| fresh(self, k) != 0);
                    self.release(now, h, if ran { What::FalseAlarm } else { What::Gone }, &not);
                    return false;
                }
                h.rest = match h.all {
                    true => next_rest(self.rest, self.ended, now, REST),
                    false => is.keys().map(|k| (self.programs[k].rest, self.programs[k].ended)).map(|(r, e)| next_rest(r, e, now, REST)).max().unwrap_or(REST[0]),
                };
                h.who = is;
                (h.step, h.since) = (Step::Rest { until: now + h.rest }, now);
                self.note(What::Confirmed, &h.who, h.who.len(), h.rest);
            }
            Step::Rest { until } => {
                if now < until {
                    return true;
                }
                for k in h.who.keys() {
                    self.programs.get_mut(k).expect("known").tell(Told::Tried, now);
                }
                (h.step, h.since) = (Step::Try(Told::Tried), now);
            }
            Step::Try(told) => {
                if h.who.keys().any(|k| self.programs[k].blown()) {
                    if self.part(now, h) {
                        return true;
                    }
                    for (k, t) in &mut h.who {
                        *t = self.programs[k].asking.back().copied().unwrap_or(*t);
                    }
                    self.again(now, h);
                    return true;
                }
                if !late && h.who.keys().any(|k| fresh(self, k) < TRIAL || self.programs[k].slow_lately()) {
                    return true;
                }
                if told == Told::Tried {
                    for k in h.who.keys() {
                        self.programs.get_mut(k).expect("known").tell(Told::TriedMore, now);
                    }
                    (h.step, h.since) = (Step::Try(Told::TriedMore), now);
                    return true;
                }
                // The one that takes the least goes first.
                let ms = |k: &usize| self.programs[k].soft.back().map_or(0.0, |t| t.ms);
                let scout = *h.who.keys().min_by(|a, b| ms(a).total_cmp(&ms(b))).expect("a hold is of some");
                for k in h.who.keys() {
                    let told = if *k == scout { Told::Free } else { Told::Held };
                    self.programs.get_mut(k).expect("known").tell(told, now);
                }
                (h.step, h.since) = (Step::Scout(scout), now);
            }
            Step::Scout(k) => {
                let p = &self.programs[&k];
                if !late && (p.fresh < TRIAL || p.slow_lately()) {
                    return true;
                }
                if let Some(&t) = p.asking.back() {
                    h.who.insert(k, t);
                }
                self.release(now, h, What::Released, &h.who);
                return false;
            }
        }
        true
    }

    fn release(&mut self, now: u64, h: &Hold, what: What, who: &BTreeMap<usize, Time>) {
        let mut programs = 0;
        for (k, p) in &mut self.programs {
            if p.doing != Doing::Hold || !(if h.all { !p.alone } else { h.who.contains_key(k) }) {
                continue;
            }
            programs += 1;
            (p.doing, p.alone) = (Doing::Asks, false);
            if p.told != Told::Free {
                p.tell(Told::Free, now);
            }
            (p.look_at, p.look_gap) = (now + LOOK, LOOK);
            if !h.all && what == What::Released {
                (p.rest, p.ended) = (h.rest, now);
            }
        }
        if h.all && what == What::Released {
            (self.rest, self.ended) = (h.rest, now);
        }
        self.note(what, who, programs, now - h.began);
    }

    /// Lets new programs ask once their software times are there, and takes
    /// one program's anew now and then.
    fn look(&mut self, now: u64) {
        if self.holds.iter().any(|h| h.all) {
            return;
        }
        let mut first = BTreeMap::new();
        for (&k, p) in &mut self.programs {
            if p.doing == Doing::New && p.fresh >= ENOUGH {
                first.insert(k, *p.soft.back().expect("just counted"));
                p.doing = Doing::Asks;
                p.tell(Told::Free, now);
                p.look_at = now + LOOK;
            }
        }
        if !first.is_empty() {
            self.note(What::First, &first, first.len(), 0);
        }
        if let Some((&k, p)) = self.programs.iter_mut().find(|(_, p)| p.doing == Doing::Look) {
            if p.fresh < ENOUGH && now.saturating_sub(p.since) <= p.patience() {
                return;
            }
            let loses = looked(p);
            p.doing = Doing::Asks;
            if let Some(t) = loses
                && p.lost >= LOOKS
            {
                // Once more, and it is held again.
                p.lost = LOOKS - 1;
                (p.doing, p.alone) = (Doing::Hold, true);
                p.asking.clear();
                let rest = next_rest(p.rest, p.ended, now, REST_LOSER);
                let who = BTreeMap::from([(k, t)]);
                self.note(What::Loses, &who, 1, rest);
                self.holds.push(Hold { all: false, who, step: Step::Rest { until: now + rest }, since: now, began: now, rest, most: REST_LOSER[1] });
                return;
            }
            p.look_at = now + p.look_gap;
            p.tell_for_look(Told::Free, now);
            return;
        }
        // Of those that run at all, the one that has waited longest.
        let due = |p: &Program| p.doing == Doing::Asks && p.look_at <= now && p.seen + RECENT as u64 >= now;
        if let Some((_, p)) = self.programs.iter_mut().filter(|(_, p)| due(p)).min_by_key(|(_, p)| p.look_at) {
            p.doing = Doing::Look;
            p.tell_for_look(Told::Held, now);
        }
    }
}

/// A clean time of a program: kept, and whether it makes a blow-up.
fn take(p: &mut Program, t: Time, now: u64) -> bool {
    if t.ms.is_infinite() {
        // In software it was another's fault. In a trial it is blown up.
        if p.told != Told::Held {
            (p.slow, p.very) = (u32::MAX, u32::MAX);
            push(&mut p.asking, t, RECENT);
        }
        return p.told == Told::Free;
    }
    p.fresh += 1;
    let w = &mut p.windows[(p.told as usize).min(2)];
    (w.ms, w.groups, w.frames) = (w.ms + t.ms, w.groups + t.groups, w.frames + 1);
    let (times, more) = match p.told {
        Told::Held => {
            push(&mut p.soft, t, KEPT);
            return false;
        }
        Told::Free => (SLOW, SLOW_MS),
        Told::Tried | Told::TriedMore => (TRIED_SLOW, TRIED_MS),
    };
    push(&mut p.asking, t, RECENT);
    let Some((most, _)) = p.software(t.groups) else {
        // Nothing to compare so large a dispatch with.
        p.look_at = p.look_at.min(now);
        return false;
    };
    let slow = t.ms > times * most && t.ms > most + more;
    p.slow = p.slow << 1 | u32::from(slow);
    p.very = p.very << 1 | u32::from(slow && t.ms > VERY * most && t.ms > most + VERY_MS);
    p.told == Told::Free && slow && p.blown()
}

/// After a look: whether the program lost, and what it took as it asked.
/// Sets when to look again.
fn looked(p: &mut Program) -> Option<Time> {
    if p.fresh < ENOUGH {
        return None;
    }
    let new: VecDeque<Time> = p.soft.iter().rev().take(p.fresh).copied().collect();
    let old: VecDeque<Time> = p.soft.iter().take(p.soft.len() - new.len().min(p.soft.len())).copied().collect();
    let last = p.asking.back().copied();
    let lost = last.filter(|_| p.asking.len() >= TRIAL).and_then(|t| {
        let ((_, asks), (_, soft)) = (cost(&p.asking, t.groups)?, cost(&new, t.groups)?);
        let [asks, soft] = [asks, soft].map(|x| x * t.groups as f64);
        (asks > LOSES * soft && asks > soft + LOSES_MS).then_some(Time { ms: asks, groups: t.groups })
    });
    p.lost = if lost.is_some() { p.lost + 1 } else { 0 };
    let far = match (cost(&old, 0), cost(&new, 0)) {
        (Some((_, a)), Some((_, b))) => a > STILL * b || b > STILL * a,
        _ => true,
    };
    p.look_gap = if far || lost.is_some() { LOOK } else { (p.look_gap * 2).min(LOOK_MOST) };
    lost
}

#[cfg(test)]
#[path = "ray_rule_tests.rs"]
mod tests;
