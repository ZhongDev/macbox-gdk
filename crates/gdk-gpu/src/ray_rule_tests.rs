use super::*;

/// A made-up GPU: what each program takes with queries and without, and
/// frames that are through some frames after they were submitted.
struct Gpu {
    rule: Rule,
    now: u64,
    late: u64,
    told: BTreeMap<usize, Told>,
    /// Programs that go by their score to software, but for 1 thread group in
    /// 128.
    scored: Vec<usize>,
    /// What each frame's programs were told when it ran.
    running: VecDeque<(u64, Vec<(usize, Time)>)>,
    rng: u64,
    notes: Vec<(u64, Note)>,
    /// All programs' time, of all frames.
    ms: f64,
}

/// ms a frame with queries and in software, and thread groups.
type Costs = Vec<(usize, f64, f64, u64)>;

impl Gpu {
    fn new(late: u64) -> Gpu {
        Gpu { rule: Rule::default(), now: 0, late, told: BTreeMap::new(), scored: Vec::new(), running: VecDeque::new(), rng: 0x9E37_79B9_7F4A_7C15, notes: Vec::new(), ms: 0.0 }
    }

    /// Between 0 and 1.
    fn any(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64
    }

    fn told(&self, k: usize) -> Told {
        *self.told.get(&k).unwrap_or(&Told::Held)
    }

    /// One frame of programs that cost so much, by up to `noise` more or less.
    fn frame(&mut self, costs: &Costs, noise: f64) {
        let times = costs
            .iter()
            .map(|&(k, asks, soft, groups)| {
                let by = 1.0 + noise * (2.0 * self.any() - 1.0);
                let ms = match self.told(k) {
                    Told::Free if self.scored.contains(&k) => soft + (asks - soft) / 128.0,
                    Told::Free => asks,
                    Told::Held => soft,
                    Told::Tried => soft + (asks - soft) / 128.0,
                    Told::TriedMore => soft + (asks - soft) / 8.0,
                };
                (k, Time { ms: ms * by, groups })
            })
            .collect::<Vec<_>>();
        self.ms += times.iter().map(|t| t.1.ms).sum::<f64>();
        self.running.push_back((self.now, times));
        self.now += 1;
        let mut done = Vec::new();
        while self.running.front().is_some_and(|f| f.0 + self.late < self.now) {
            done.extend(self.running.pop_front());
        }
        for (k, told) in self.rule.frame(self.now, &done) {
            assert_ne!(self.told.insert(k, told), Some(told), "said though it did not change");
        }
        let now = self.now;
        self.notes.extend(self.rule.notes().into_iter().map(|n| (now, n)));
    }

    fn frames(&mut self, n: usize, costs: &Costs, noise: f64) {
        (0..n).for_each(|_| self.frame(costs, noise));
    }

    fn said(&self, what: What) -> usize {
        self.notes.iter().filter(|n| n.1.what == what).count()
    }

    /// Frames until `is`, at most 2000.
    fn until(&mut self, costs: &Costs, noise: f64, is: impl Fn(&Gpu) -> bool) -> usize {
        (0..2000)
            .find(|_| {
                let there = is(self);
                if !there {
                    self.frame(costs, noise);
                }
                there
            })
            .expect("within 2000 frames")
    }
}

/// Ten programs that are twice as fast with queries.
fn ten() -> Costs {
    (0..10).map(|k| (k, 0.5 + 0.1 * k as f64, 1.0 + 0.2 * k as f64, 8000)).collect()
}

fn by(costs: &Costs, times: f64) -> Costs {
    costs.iter().map(|&(k, asks, soft, groups)| (k, asks * times, soft, groups)).collect()
}

#[test]
fn a_new_program_asks_once_its_software_times_are_there() {
    let mut g = Gpu::new(3);
    let costs = ten();
    let n = g.until(&costs, 0.05, |g| (0..10).all(|k| g.told(k) == Told::Free));
    assert!(n <= 6, "{n} frames");
    assert_eq!(g.said(What::First), 1);
    // One that comes later too, and by itself.
    let more = [ten(), vec![(77, 1.0, 2.0, 500)]].concat();
    g.frame(&more, 0.05);
    assert_eq!((g.told(77), g.told(3)), (Told::Held, Told::Free));
    assert!(g.until(&more, 0.05, |g| g.told(77) == Told::Free) <= 6);
}

/// Queries 50, 10 and 7 times as slow all at once: no program asks a few
/// frames later, however late times come.
#[test]
fn a_blow_up_ends_within_a_few_frames() {
    for (late, times) in [(1, 50.0), (3, 50.0), (3, 10.0), (4, 14.0)] {
        let mut g = Gpu::new(late);
        g.frames(400, &ten(), 0.1);
        let before = g.notes.len();
        let n = g.until(&by(&ten(), times), 0.1, |g| (0..10).all(|k| g.told(k) == Told::Held));
        // The first slow frame and the next, and they come late. One more
        // where the program was being looked at.
        assert!(n as u64 <= late + 3, "{n} frames, {late} late");
        g.frames(20, &by(&ten(), times), 0.1);
        let what: Vec<_> = g.notes[before..].iter().map(|n| n.1.what).collect();
        assert_eq!(what, [What::Slow, What::Confirmed], "{late} late, {times} times");
        assert_eq!(g.notes[before].1.programs, 10);
    }
}

/// Queries are slow in some frames only, as where the top level is refused in
/// the others: held as soon as the second of them is known.
#[test]
fn a_blow_up_of_some_frames_only_ends_too() {
    for (every, times) in [(2, 50.0), (3, 50.0), (4, 50.0), (7, 50.0), (2, 300.0), (3, 7.0), (12, 50.0), (30, 50.0)] {
        let mut g = Gpu::new(3);
        g.frames(400, &ten(), 0.1);
        let (before, ms) = (g.notes.len(), g.ms);
        let slow = by(&ten(), times);
        let at = |n: usize| if n.is_multiple_of(every) { slow.clone() } else { ten() };
        let n = (0..300).find(|&n| {
            g.frame(&at(n), 0.1);
            (0..10).all(|k| g.told(k) == Told::Held)
        });
        let n = n.expect("held");
        // The second slow frame's time comes late. (One more where a program
        // was being looked at.)
        assert!(n <= 2 * every + 3, "1 of {every} frames {times} times as slow: {n} frames");
        (n + 1..300).for_each(|n| g.frame(&at(n), 0.1));
        assert_eq!(g.notes[before].1.what, What::Slow);
        assert!(g.said(What::Confirmed) >= 1 && g.said(What::Loses) == 0, "{every} {times}: {:?}", &g.notes[before..]);
        let asks = slow.iter().map(|c| c.1).sum::<f64>();
        let soft = 300.0 * ten().iter().map(|c| c.2).sum::<f64>();
        let whole = (g.ms - ms - soft).max(0.0) / asks;
        // A rare one may be missed when it is tried again.
        assert!(whole < 8.0, "1 of {every} frames {times} times as slow: {whole:.1} of them in 300 frames");
        println!("1 of {every} frames {times} times as slow: held from frame {n} on, {whole:.1} slow frames in all");
    }
}

/// One program's queries alone are slow, by far: the others walk the same
/// structures and are held too. Not by far: that one only.
#[test]
fn a_slow_program_takes_the_others_along_only_when_it_is_far_slower() {
    for (times, all) in [(40.0, true), (5.0, false)] {
        let mut g = Gpu::new(3);
        g.frames(400, &ten(), 0.05);
        let mut costs = ten();
        costs[4].1 *= times;
        g.until(&costs, 0.05, |g| g.said(What::Confirmed) == 1);
        let held = (0..10).filter(|&k| g.told(k) == Told::Held).count();
        assert!(if all { held == 10 } else { (1..=2).contains(&held) }, "{times} times: {held} held");
        assert_eq!(g.told(4), Told::Held);
    }
}

/// While it lasts, a blow-up is tried again ever less often, and in some
/// thread groups: no program asks in all of them. Once it is over, all ask
/// again.
#[test]
fn a_blow_up_is_tried_again_with_growing_pauses() {
    for times in [8.0, 25.0, 60.0, 500.0] {
        tried_again(times);
    }
}

fn tried_again(times: f64) {
    let mut g = Gpu::new(3);
    g.frames(400, &ten(), 0.05);
    let slow = by(&ten(), times);
    g.until(&slow, 0.05, |g| g.said(What::Confirmed) == 1);
    let before = g.ms;
    for _ in 0..3600 {
        g.frame(&slow, 0.05);
        assert!((0..10).all(|k| g.told(k) != Told::Free), "frame {}", g.now);
    }
    let soft: f64 = ten().iter().map(|c| c.2).sum();
    let over = (g.ms - before) / (3600.0 * soft);
    println!("{times} times slower: {over:.4} times software while it lasts");
    assert!(over < 1.04, "{times} times slower: {over} times software");
    let rests: Vec<_> = g.notes.iter().filter(|n| n.1.what == What::StillSlow).map(|n| n.1.frames).collect();
    assert_eq!(rests[..5], [120, 240, 480, 960, 960]);
    let n = g.until(&ten(), 0.05, |g| g.said(What::Released) == 1);
    assert!(n <= 960 + 20, "{n} frames");
    assert!((0..10).all(|k| g.told(k) == Told::Free));
}

/// Some thread groups do not show it, all of them do.
#[test]
fn a_program_slow_only_when_all_ask_is_held_again_after_a_few_frames() {
    let mut g = Gpu::new(3);
    let one = vec![(5, 1.0, 2.0, 8000)];
    g.frames(200, &one, 0.05);
    let slow = vec![(5, 4.8, 2.0, 8000)];
    g.until(&slow, 0.05, |g| g.said(What::Confirmed) == 1);
    let mut asked = 0;
    for _ in 0..2000 {
        g.frame(&slow, 0.05);
        asked += usize::from(g.told(5) == Told::Free);
    }
    assert_eq!(g.said(What::Released), 0);
    assert!((1..40).contains(&asked), "{asked} of 2000 frames");
}

/// What a title does all the time: other views, other resolutions, a lower
/// GPU clock, one frame another program held up. It goes for software as
/// well as for queries, and holds nothing for long.
#[test]
fn what_is_normal_trips_nothing() {
    // Noise of a third, a slow swing by half, dispatches of other sizes.
    let mut g = Gpu::new(3);
    g.frames(50, &ten(), 0.05);
    for n in 0..5000 {
        let swing = 1.0 + 0.5 * (n as f64 / 90.0).sin();
        let size = [1.0, 0.25, 0.5625][n / 700 % 3];
        let costs = ten().iter().map(|&(k, a, s, groups)| (k, a * swing * size, s * swing * size, (groups as f64 * size) as u64)).collect();
        g.frame(&costs, 0.3);
        // A frame that something else held up.
        if n % 97 == 0 {
            g.frame(&ten().iter().map(|&(k, a, s, groups)| (k, a * 9.0, s * 9.0, groups)).collect(), 0.0);
        }
    }
    let bad: Vec<_> = g.notes.iter().filter(|n| n.1.what != What::First).collect();
    assert!(bad.is_empty(), "{bad:?}");
}

/// All of it three times as slow from one frame to the next, software too:
/// held for the few frames software takes to say so.
#[test]
fn a_scene_that_is_slow_for_software_too_is_let_go_at_once() {
    let mut g = Gpu::new(3);
    g.frames(400, &ten(), 0.05);
    let heavy: Costs = ten().iter().map(|&(k, a, s, groups)| (k, a * 6.0, s * 6.0, groups)).collect();
    let n = g.until(&heavy, 0.05, |g| g.said(What::FalseAlarm) == 1);
    assert!(n <= 14, "{n} frames");
    assert!((0..10).all(|k| g.told(k) == Told::Free));
    g.frames(1000, &heavy, 0.05);
    assert_eq!((g.said(What::Slow), g.said(What::Confirmed)), (1, 0));
}

/// Three looks in a row at a program that queries make a little slower: it
/// ends in software. One a little faster stays.
#[test]
fn a_program_that_always_loses_ends_in_software() {
    let costs = vec![(1, 2.6, 2.0, 8000), (2, 1.9, 2.0, 8000), (3, 0.2, 0.17, 8000)];
    let mut g = Gpu::new(3);
    let n = g.until(&costs, 0.02, |g| g.said(What::Loses) == 1);
    assert!(n < 200, "{n} frames");
    let mut asked = [0; 3];
    for _ in 0..12_000 {
        g.frame(&costs, 0.02);
        (0..3).for_each(|k| asked[k] += usize::from(g.told(k + 1) == Told::Free));
    }
    assert!(asked[0] < 400, "{asked:?}");
    assert!(asked[1] > 11_500 && asked[2] > 11_500, "{asked:?}");
}

/// Looking costs little: a program is held a few frames in some hundred.
#[test]
fn looks_are_rare() {
    let mut g = Gpu::new(3);
    g.frames(1000, &ten(), 0.05);
    let before = g.ms;
    g.frames(5000, &ten(), 0.05);
    let asks: f64 = ten().iter().map(|c| c.1).sum();
    let over = (g.ms - before) / (5000.0 * asks);
    assert!(over < 1.025, "{over} times what queries take");
}

/// A program that stops running, for a while or for good, keeps no other
/// from being looked at or let go.
#[test]
fn a_program_that_stops_holds_nothing_up() {
    let mut g = Gpu::new(3);
    g.frames(400, &ten(), 0.05);
    let some = ten()[..5].to_vec();
    g.frames(600, &some, 0.05);
    // A blow-up of one that runs no more.
    g.frames(3, &by(&ten(), 50.0), 0.05);
    g.frames(3, &some, 0.05);
    let n = g.until(&some, 0.05, |g| (0..5).all(|k| g.told(k) == Told::Free));
    assert!(n < 200, "{n} frames");
    assert_eq!(g.rule.holds.len(), 0);
    // And of the only one there is.
    let mut g = Gpu::new(3);
    g.frames(100, &ten()[..1].to_vec(), 0.05);
    g.frames(3, &vec![(0, 50.0, 1.0, 8000)], 0.05);
    let n = g.until(&Vec::new(), 0.05, |g| g.said(What::Gone) == 1);
    assert!(n < 40 && g.told(0) == Told::Free, "{n} frames");
}

/// One program is slower with queries for good. Whether its score says so and
/// it was held with the others in a blow-up of all, or it does not and all
/// were held for it alone: the others ask again soon, and it does not.
#[test]
fn a_program_that_stays_slow_does_not_hold_the_others_for_good() {
    for (scored, times) in [(true, 4.0), (false, 4.6), (false, 9.0), (false, 60.0)] {
        let mut g = Gpu::new(3);
        let of = |times: f64| [by(&ten(), times), vec![(77, 2.0 * if scored { 4.0 * times } else { 1.0 }, 2.0, 8000)]].concat();
        if scored {
            g.scored.push(77);
        }
        g.frames(400, &of(1.0), 0.05);
        let mut normal = of(1.0);
        if scored {
            g.frames(10, &of(150.0), 0.05);
        } else {
            normal[10].1 = 2.0 * times;
            g.until(&normal, 0.05, |g| g.said(What::Slow) == 1);
        }
        assert!((0..10).all(|k| g.told(k) == Told::Held), "{times}");
        let n = g.until(&normal, 0.05, |g| (0..10).all(|k| g.told(k) == Told::Free));
        assert!(n < 120, "{times} times: {n} frames");
        let (mut asked, mut its) = (0, 0);
        for _ in 0..20_000 {
            g.frame(&normal, 0.05);
            asked += (0..10).filter(|&k| g.told(k) == Told::Free).count();
            its += usize::from(g.told(77) == Told::Free);
        }
        println!("{times} times as slow for good: the others ask again after {n} frames, then in {:.2}% of the time", asked as f64 / 2000.0);
        assert!(asked > 194_000 && its < 100, "{times} times: {asked} of 200000, {its} of 20000; {:?}", g.notes);
        // A blow-up of all is still seen, and leaves that one where it is.
        let slow: Costs = normal.iter().map(|&(k, a, s, groups)| (k, if k == 77 { a } else { a * 50.0 }, s, groups)).collect();
        let n = g.until(&slow, 0.05, |g| (0..10).all(|k| g.told(k) == Told::Held));
        assert!(n <= 6, "{n} frames");
        g.frames(500, &slow, 0.05);
        assert!((0..10).all(|k| g.told(k) != Told::Free));
        g.until(&normal, 0.05, |g| (0..10).all(|k| g.told(k) == Told::Free));
    }
}

/// The GPU gives up on a command buffer: no program asks from the next frame
/// on, and only some thread groups do after a while. Where software was at it,
/// nothing changes.
#[test]
fn a_program_the_gpu_gave_up_on_is_held_at_once() {
    let mut g = Gpu::new(3);
    g.frames(400, &ten(), 0.05);
    let mut costs = ten();
    costs[4].1 = f64::INFINITY;
    let before = g.notes.len();
    let n = g.until(&costs, 0.05, |g| (0..10).all(|k| g.told(k) == Told::Held));
    // One more where it is being looked at.
    assert!(n <= 5 || n < 12 && g.notes.len() == before + 2, "{n} frames");
    g.frames(1000, &costs, 0.05);
    assert_eq!(g.notes[before..][..2].iter().map(|n| (n.1.what, n.1.frames)).collect::<Vec<_>>(), [(What::Slow, 0), (What::Confirmed, 60)]);
    assert!(g.said(What::StillSlow) >= 3 && g.told(4) != Told::Free, "{:?}", g.notes);
    // The others go on without it.
    assert!(g.said(What::Released) == 1 && (0..10).filter(|&k| g.told(k) == Told::Free).count() >= 8);
    assert!(g.notes.iter().filter(|n| n.1.what == What::StillSlow).all(|n| n.1.who.len() == 1 && n.1.who[0].0 == 4 && n.1.who[0].1.is_infinite()));
    g.until(&ten(), 0.05, |g| (0..10).all(|k| g.told(k) == Told::Free));
    // What the log sums up stays a number.
    assert!(g.rule.programs[&4].windows.iter().all(|w| w.ms.is_finite()));

    let mut g = Gpu::new(3);
    g.frames(400, &ten(), 0.05);
    let costs: Costs = ten().iter().map(|&(k, a, s, groups)| (k, a, if k == 4 { f64::INFINITY } else { s }, groups)).collect();
    g.frames(300, &costs, 0.05);
    assert_eq!(g.said(What::Slow), 0);
}

/// A program that runs only every so many frames, 25 times slower with
/// queries: its software time is waited for.
#[test]
fn a_program_that_runs_now_and_then_is_held_too() {
    for every in [2, 12, 16, 20, 32, 50] {
        let mut g = Gpu::new(3);
        let one = vec![(5, 50.0, 2.0, 8000)];
        let mut slow = 0;
        for n in 0..4000 {
            let runs = n % every == 0;
            slow += usize::from(runs && g.told(5) == Told::Free);
            g.frame(&if runs { one.clone() } else { Vec::new() }, 0.05);
        }
        println!("every {every} frames: slow in {slow} of {} runs", 4000 / every);
        assert!(slow <= 4, "every {every} frames: slow in {slow} of {} runs", 4000 / every);
        assert_eq!((g.said(What::FalseAlarm), g.said(What::Gone)), (0, 0));
    }
}

/// Whatever comes, for some hundred frames each: once all is well, every
/// program asks again, but for the looks at its software time. (60 seeds were
/// run.)
#[test]
fn no_program_is_left_held() {
    for seed in 1..=15 {
        let mut g = Gpu::new(1 + seed % 4);
        g.rng ^= seed << 32;
        for _ in 0..12 {
            let frames = 5 + (g.any() * 400.0) as usize;
            let all = [1.0, 1.0, 6.0, 60.0, f64::INFINITY][(g.any() * 5.0) as usize];
            let costs: Vec<(Costs, usize)> = (0..10)
                .map(|k| {
                    let own = [1.0, 1.0, 1.0, 3.0, 9.0, 200.0][(g.any() * 6.0) as usize];
                    let every = [1, 1, 1, 2, 5, 20, 90][(g.any() * 7.0) as usize];
                    (by(&ten()[k..=k].to_vec(), own * all), every)
                })
                .collect();
            for n in 0..frames {
                let of: Costs = costs.iter().filter(|c| n % c.1 == 0).flat_map(|c| c.0.clone()).collect();
                g.frame(&of, 0.2);
            }
        }
        // Longer than the longest rest.
        g.frames(9000, &ten(), 0.05);
        let mut asks = [0; 10];
        for _ in 0..1000 {
            g.frame(&ten(), 0.05);
            (0..10).for_each(|k| asks[k] += usize::from(g.told(k) == Told::Free));
        }
        assert!(asks.iter().all(|n| *n > 900) && g.rule.holds.is_empty(), "seed {seed}: {asks:?}");
    }
}

/// Times of frames in which what a program was told changed are not taken
/// for either.
#[test]
fn frames_across_a_change_count_for_nothing() {
    let mut r = Rule::default();
    let t = |ms| Time { ms, groups: 100 };
    let at = |frame, ms| (frame, vec![(0, t(ms))]);
    assert_eq!(r.frame(3, &[at(0, 2.0), at(1, 2.0)]), [(0, Told::Free)]);
    // Submitted before: held when it started, free before it ended.
    assert_eq!(r.frame(4, &[at(2, 1.5)]), []);
    assert_eq!((r.programs[&0].soft.len(), r.programs[&0].asking.len()), (2, 0));
    assert_eq!(r.frame(5, &[at(3, 1.0)]), []);
    assert_eq!((r.programs[&0].soft.len(), r.programs[&0].asking.len()), (2, 1));
}
