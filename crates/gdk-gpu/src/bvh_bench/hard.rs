//! Scenes made to be slow for a ray query and not for the program's own walk
//! (`MACBOX_HW_RAYS`): one city of a title's size, 5,000 bottom levels of its
//! own each, and one thing at a time done to it. Every scene is walked
//! without queries, with [`HwRays::First`], and with [`HwRays::Auto`] as it
//! is and with `hw_rays_mask`; Metal's traversal is timed alone too, which
//! tells a slow structure from a slow program.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib bvh_bench::hard:: -- --ignored --nocapture`
//!
//! `MACBOX_HARD=text,text` runs only the scenes whose name has one of the
//! texts (and the plain one). A scene may be hundreds of times slower than the plain one:
//! each program starts with a few rays and gets more while they stay
//! far below a second, and its time is put as if for all of them.

use super::*;
use crate::metal::rays::{self, Ask};
use gdk_shader::rays::scene::{Halves, Instance, Leaf, Part, Scene, placed};
use gdk_shader::rays::walk;

/// The eye, in a street.
const EYE: V3 = [1.3, 1.7, -410.0];
/// The mask bits of what the rays are after, and of what they are not.
const SEEN: u8 = 2;
const HIDDEN: u8 = 1;
/// Which of the city's models are cars; buildings before, trees after.
const CARS: std::ops::Range<usize> = 3300..4200;

/// The ray's mask as a constant with a bit more that no instance has: not
/// proven to be the ray's, so a query is not given it.
const UNPROVEN: [u32; 8] = {
    let [.., save, branch] = walk::MASK_TEST;
    [0xBF80_0000, 0xBF80_0000, 0x3658_6CFF, (SEEN as u32) << 24 | 1 << 23, 0x7D8A_5880, 0xBF80_0000, save, branch]
};

/// What is done to the city.
#[derive(Default)]
struct Case {
    name: &'static str,
    /// Instances beside the city's.
    more: Vec<Instance>,
    /// The city's own are cut in four nodes each, but for cars and ground.
    split: bool,
    /// Everything is moved, the rays too.
    shift: V3,
    /// The rays' farthest distance, in place of their own.
    far: Option<f32>,
    /// The program's mask is not proven, as none is in the title programs seen.
    unproven: bool,
    refuse: u32,
    /// So many triangle nodes of the city's bottom levels have a corner as far
    /// away, in any direction, while Metal builds, and no longer when they are
    /// walked. (To a walk it is the same where a node's triangle is not
    /// in the box its parent has for it: it never comes to that.)
    torn: Option<(usize, f32)>,
    /// The matrix to the node of the instances `more`, by this: the boxes of
    /// the title's tree stay as they were.
    shrunk: Option<f32>,
    /// In so many of the city's bottom levels the second half of the triangle
    /// nodes is still another model's, at the same offsets, while Metal
    /// builds: what the kernels read where the title's builder wrote a tree
    /// through another buffer over the same memory and the GPU has not
    /// written its caches back (`metal::memory::doubled_in`).
    old: Option<usize>,
}

fn pairs(q: &[Quad]) -> Vec<Leaf> {
    q.iter().map(|q| Leaf::Pair(*q)).collect()
}

/// Models that only the hard scenes have, by kind.
struct Models {
    far: Vec<usize>,
    cable: Vec<usize>,
    slab: Vec<usize>,
    exploded: Vec<usize>,
    cloud: Vec<usize>,
    wall: usize,
    point: Vec<usize>,
}

fn models(s: &mut Scene, rng: &mut Rng) -> Models {
    let mut add_all = |n: usize, rng: &mut Rng, make: &mut dyn FnMut(&mut Rng) -> Vec<Quad>| -> Vec<usize> {
        (0..n).map(|_| s.model(&pairs(&make(rng)), Halves::Lowest)).collect()
    };
    let far = add_all(200, rng, &mut |rng| {
        let mut q = car(rng);
        let to = [rng.within(-3000.0, 3000.0), rng.within(0.0, 300.0), rng.within(-3000.0, 3000.0)];
        let a = q[0][0];
        q[0] = [a, add(a, [0.0, 0.01, 0.0], 1.0), to, add(to, [0.0, 0.01, 0.0], 1.0)];
        q
    });
    let cable = add_all(200, rng, &mut |rng| {
        let mut q = Vec::new();
        let h = rng.within(10.0, 60.0);
        for side in [[0.03, 0.0, 0.0], [0.0, 0.03, 0.0]] {
            patch(&mut q, [-100.0, 0.0, -100.0], [200.0, h, 200.0], side, [200, 1], |p| p);
        }
        q
    });
    let slab = add_all(40, rng, &mut |rng| {
        let (mut q, y) = (Vec::new(), rng.within(-6.0, -1.0));
        patch(&mut q, [-1000.0, y, -1000.0], [2000.0, 0.0, 0.0], [0.0, 0.0, 2000.0], [16, 16], |p| {
            [p[0], p[1] + (p[0] * 0.01).sin() * (p[2] * 0.013).cos(), p[2]]
        });
        q
    });
    let exploded = add_all(100, rng, &mut |rng| {
        let mut any = || [rng.within(-200.0, 200.0), rng.within(0.0, 100.0), rng.within(-200.0, 200.0)];
        (0..500).map(|_| [any(), any(), any(), any()]).collect()
    });
    let cloud = add_all(20, rng, &mut |rng| {
        let mut any = |r: f32| -> V3 { std::array::from_fn(|_| rng.within(-r, r)) };
        (0..3000)
            .map(|_| {
                let (at, u, v) = (any(100.0), any(0.6), any(0.6));
                [at, add(at, u, 1.0), add(at, v, 1.0), add(add(at, u, 1.0), v, 1.0)]
            })
            .collect()
    });
    let wall = add_all(1, rng, &mut |_| vec![[[-30.0, 0.0, 0.0], [30.0, 0.0, 0.0], [-30.0, 30.0, 0.0], [30.0, 30.0, 0.0]]; 1000])[0];
    let point = add_all(100, rng, &mut |_| vec![[[0.0; 3]; 4]; 1500]);
    Models { far, cable, slab, exploded, cloud, wall, point }
}

fn cases(m: &Models, city: &[Instance], rng: &mut Rng) -> Vec<Case> {
    let mut index = city.len() as u16;
    let mut one = |model: usize, to_world, mask: u8| {
        index = index.wrapping_add(1);
        Instance { model, to_world, mask, index, part: Part::Whole }
    };
    let of = |models: &[usize], k: usize| models[k % models.len()];
    // Somewhere near the street that is looked down.
    let near = |rng: &mut Rng| [rng.within(-60.0, 60.0), 0.0, EYE[2] + rng.within(-20.0, 200.0)];
    let any = |rng: &mut Rng| [rng.within(-900.0, 900.0), 0.0, rng.within(-900.0, 900.0)];
    let turned = |rng: &mut Rng, at: fn(&mut Rng) -> V3| {
        let at = at(rng);
        placed(rng.within(0.0, 6.3), 0.0, [1.0; 3], at)
    };
    let mut list = vec![Case { name: "plain", ..Default::default() }];
    let mut put = |name, more: Vec<Instance>, rest: Case| list.push(Case { name, more, ..rest });
    let d = Case::default;

    // (a) Boxes that are huge or lie over each other.
    put("a1 one far corner, 2000", (0..2000).map(|k| one(of(&m.far, k), turned(rng, any), SEEN)).collect(), d());
    put("a2 diagonal cables, 3000", (0..3000).map(|k| one(of(&m.cable, k), turned(rng, any), SEEN)).collect(), d());
    put("a3 sheets of 2 km, 400", (0..400).map(|k| one(of(&m.slab, k), turned(rng, near), SEEN)).collect(), d());
    put("a4 any corners in 400 m, 100", (0..100).map(|k| one(of(&m.exploded, k), turned(rng, near), SEEN)).collect(), d());
    put("a5 5000 cars in one place", (0..5000).map(|k| one(CARS.start + k % CARS.len(), placed(0.0, 0.0, [0.5; 3], [5.0, 0.0, -390.0]), SEEN)).collect(), d());

    // (b) What the program refuses by its mask, which the query is not told.
    let doubles = |unproven| {
        let name = if unproven { "b1 a masked double of each, mask not proven" } else { "b1 a masked double of each, mask proven" };
        let grown = city.iter().filter(|i| i.model != city[0].model);
        let more = grown.zip(city.len() as u16 + 1..).map(|(i, index)| {
            let to_world = i.to_world.map(|r| [r[0] * 1.02, r[1] * 1.02, r[2] * 1.02, r[3]]);
            Instance { model: i.model, to_world, mask: HIDDEN, index, part: Part::Whole }
        });
        (name, more.collect::<Vec<_>>(), Case { unproven, ..Case::default() })
    };
    for unproven in [false, true] {
        let (name, more, rest) = doubles(unproven);
        put(name, more, rest);
    }
    for (name, models, n, unproven) in [
        ("b2 inside masked leaves, 200, mask proven", &m.cloud, 200, false),
        ("b2 inside masked leaves, 200, mask not proven", &m.cloud, 200, true),
        ("b2 inside masked leaves, 1000, mask not proven", &m.cloud, 1000, true),
        ("b3 inside masked any corners, 1, not proven", &m.exploded, 1, true),
        ("b3 inside masked any corners, 10, not proven", &m.exploded, 10, true),
        ("b3 inside masked any corners, 100, not proven", &m.exploded, 100, true),
    ] {
        put(name, (0..n).map(|k| one(of(models, k), turned(rng, near), HIDDEN)).collect(), Case { unproven, ..d() });
    }

    // (c) Triangles exactly on each other.
    let wall = placed(0.0, 0.0, [1.0; 3], [0.0, 0.0, -300.0]);
    put("c1 a wall 1000 deep, taken", vec![one(m.wall, wall, SEEN)], d());
    put("c2 a wall 1000 deep, 7 in 8 refused", vec![one(m.wall, wall, SEEN)], Case { refuse: 7, ..d() });
    put("c3 a wall 1000 deep, masked, not proven", vec![one(m.wall, wall, HIDDEN)], Case { unproven: true, ..d() });
    put("c3 a wall 10000 deep, masked, not proven", (0..10).map(|_| one(m.wall, wall, HIDDEN)).collect(), Case { unproven: true, ..d() });

    // (d) An instance is several nodes of the title's tree.
    put("d split instances", Vec::new(), Case { split: true, ..d() });

    // (e) Collapsed to a point.
    let points = |one: &mut dyn FnMut(usize, scene::M34, u8) -> Instance, at: V3| -> Vec<Instance> {
        (0..2000).map(|k| one(of(&m.point, k), placed(0.0, 0.0, [1.0; 3], at), SEEN)).collect()
    };
    put("e1 6 million triangles in a point in view", points(&mut one, [1.3, 1.7, -400.0]), d());
    put("e2 6 million triangles in the eye", points(&mut one, EYE), d());

    // (f) Far from the origin, rays without an end.
    put("f1 20 km away", Vec::new(), Case { shift: [20480.0, 0.0, 20480.0], ..d() });
    put("f2 rays without an end", Vec::new(), Case { far: Some(f32::INFINITY), ..d() });
    put("f3 both, half refused", Vec::new(), Case { shift: [20480.0, 0.0, 20480.0], far: Some(f32::INFINITY), refuse: 1, ..d() });

    // (g) Corners Metal's builder saw and nobody else.
    for (name, count, within) in [
        ("g1 torn: 50000 corners at 0", 50000, 0.0),
        ("g2 torn: 10000 corners within 100 m", 10000, 100.0),
        ("g2 torn: 100 corners within 1 km", 100, 1e3),
        ("g2 torn: 1000 corners within 1 km", 1000, 1e3),
        ("g2 torn: 10000 corners within 1 km", 10000, 1e3),
        ("g3 torn: 10 corners within 10 km", 10, 1e4),
        ("g3 torn: 100 corners within 10 km", 100, 1e4),
        ("g3 torn: 1000 corners within 10 km", 1000, 1e4),
        ("g4 torn: 1 corner within 1e12", 1, 1e12),
        ("g4 torn: 10 corners within 1e12", 10, 1e12),
        ("g4 torn: 100 corners within 1e12", 100, 1e12),
    ] {
        put(name, Vec::new(), Case { torn: Some((count, within)), ..d() });
    }

    // (i) The same from an older tree at the same address.
    for (name, count) in [("i old triangles in 2 trees", 2), ("i old triangles in 10 trees", 10), ("i old triangles in 50 trees", 50)] {
        put(name, Vec::new(), Case { old: Some(count), ..d() });
    }

    // (h) A matrix that makes the instance huge, in a small box of the tree.
    for (name, n, by) in [
        ("h1 10 matrices a thousandth", 10, 1e-3),
        ("h1 100 matrices a thousandth", 100, 1e-3),
        ("h1 500 matrices a thousandth", 500, 1e-3),
        ("h2 10 matrices a millionth", 10, 1e-6),
        ("h2 100 matrices a millionth", 100, 1e-6),
        ("h2 500 matrices a millionth", 500, 1e-6),
    ] {
        let more = (0..n).map(|k| one(CARS.start + k % CARS.len(), turned(rng, any), SEEN)).collect();
        put(name, more, Case { shrunk: Some(by), ..d() });
    }
    list
}

/// The milliseconds `run` takes for all rays: of as many as stay below a
/// second (that many too), the median of a few.
fn time(mut run: impl FnMut(usize) -> f64) -> (f64, usize) {
    let mut n = 1 << 8;
    loop {
        let t = run(n);
        if t > 700.0 {
            return (t * (RAYS / n) as f64, n);
        }
        if n == RAYS || t * 4.0 > 700.0 {
            break;
        }
        n = (n * 4).min(RAYS);
    }
    let t: Vec<f64> = (0..5).map(|_| run(n)).collect();
    (median(&t)[0] * (RAYS / n) as f64, n)
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn hardware_walks_of_hard_scenes() {
    let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    assert!(rays::turn_on_for_tests(), "Metal's structures");
    let only = std::env::var("MACBOX_HARD").unwrap_or_default();
    let since = Instant::now();

    // The scene: every model first, then a top level a case.
    let mut rng = Rng(0x4A2D);
    let memory = title_memory(3 << 30);
    let (_, quads, places) = plan_of([CARS.start, CARS.len(), 300]);
    let mut s = Scene::new(address(memory));
    for q in &quads {
        s.model(&pairs(q), Halves::Lowest);
    }
    let own = s.models.len();
    let more = models(&mut s, &mut rng);
    let city: Vec<Instance> = places
        .iter()
        .zip(0..)
        .map(|(i, index)| Instance { model: i.tree, to_world: placed(i.turn, 0.0, [i.scale; 3], i.at), mask: SEEN, index, part: Part::Whole })
        .collect();
    memory[..s.words.len()].copy_from_slice(&s.words);
    let list = cases(&more, &city, &mut rng);

    let [of, out] = [32, 32].map(|each| title_memory(RAYS * each));
    // The rays and results of the kernel that only traces, by GPU address.
    let [traced_at, met_at] = [32, 16].map(|each| m.new_buffer(RAYS * each).expect("a buffer"));
    // SAFETY: shared buffers of ours, kept to the process's end; the CPU looks
    // at them only between runs, which it waits for.
    let [traced, met] = [(traced_at, 8), (met_at, 4)].map(|(b, each)| unsafe { std::slice::from_raw_parts_mut(b.cpu as *mut u32, RAYS * each) });
    let header = title_memory(64);
    let hits = title_memory(65536 * 4);
    hits.fill_with(|| rng.next());
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let tables = heap.table_and_entries().expect("tables");
    let build = |asks: &[Ask]| {
        let (mut s, mut keep) = (Stream::default(), Vec::new());
        rays::record(&mut s, &mut keep, tables, asks);
        let ms = timed(m, &mut s);
        drop(keep);
        rays::frame();
        ms
    };
    let ask = |s: &Scene, k: usize| Ask::Bottom { dest: s.models[k].base, triangles: s.models[k].triangles.len() as u32 };
    let bottoms: Vec<Ask> = (0..s.models.len()).map(|k| ask(&s, k)).collect();
    let ms: f64 = bottoms.chunks(250).map(build).sum();
    let c = rays::counts();
    println!(
        "{} bottom levels ({own} the city's), {} thousand triangles, {} MiB of nodes, {} MiB for Metal, built in {ms:.0} ms; {} s so far",
        s.models.len(),
        s.models.iter().map(|m| m.triangles.len()).sum::<usize>() / 1000,
        s.words.len() >> 18,
        c.bytes >> 20,
        since.elapsed().as_secs()
    );
    assert_eq!(c.bottoms_invalid, 0, "{c:?}");

    let (table, _) = heap.memory().expect("the twin's page table");
    let now = Options { bvh_record_lookup: true, bvh_wide_shift: true, ..settings() };
    let plain = walk::walk(1, false);
    let programs = [plain.clone(), walk::with(&plain, 0, &walk::MASK_TEST, &UNPROVEN)]
        .map(|native| [(HwRays::Off, false), (HwRays::First, false), (HwRays::Auto, false), (HwRays::Auto, true)].map(|(hw_rays, hw_rays_mask)| translated(m, &native, Options { hw_rays, hw_rays_mask, ..now }, false, address(header), table)));
    let args = m.new_buffer(1 << 16).expect("a buffer");

    let mut sets: Vec<(&str, Vec<u32>)> = Vec::new();
    let mut base: Vec<[f64; 6]> = Vec::new();
    let mut standing = None;
    println!("ms for {RAYS} rays, (times the plain scene's); 'alone': Metal's traversal with no program, to the nearest and one triangle at a time");
    println!("{:<48}{:<8}{:>16}{:>18}{:>18}{:>18}{:>18}{:>18}{:>7}{:>8}{:>16}{:>9}", "", "", "off", "first", "auto", "auto + masks", "alone, nearest", "alone, in turn", "met", "differ", "steps off/first", "top ms");
    for case in list {
        if case.name != "plain" && !only.split(',').any(|o| case.name.contains(o)) {
            continue;
        }
        // Its top level.
        let copy = |i: &Instance, part| {
            let mut to_world = i.to_world;
            (0..3).for_each(|k| to_world[k][3] += case.shift[k]);
            Instance { model: i.model, to_world, mask: i.mask, index: i.index, part }
        };
        let mut on = Vec::new();
        for i in &city {
            let whole = !case.split || CARS.contains(&i.model) || i.model == own - 1;
            if whole {
                on.push(copy(i, Part::Whole));
            } else {
                on.extend((0..4).map(|k| copy(i, Part::Child(k))));
            }
        }
        let firsts = on.len();
        on.extend(case.more.iter().map(|i| copy(i, i.part)));
        let from = s.words.len();
        let t = s.top(&on, Halves::None);
        let (dest, root) = (s.tops[t].base, s.tops[t].root);
        memory[from..s.words.len()].copy_from_slice(&s.words[from..]);
        if let Some(by) = case.shrunk {
            let nodes = (dest - address(memory)) as usize / 4 + 32;
            for n in firsts..on.len() {
                let w = &mut memory[nodes + 32 * n..][..32];
                w[..12].fill(0);
                w[16..28].iter_mut().for_each(|x| *x = (f32::from_bits(*x) * by).to_bits());
            }
        }
        if let Some(old) = standing.replace(dest) {
            build(&[Ask::Forget { dest: old }]);
        }
        let mut torn = std::collections::BTreeSet::new();
        if let Some((count, within)) = case.torn {
            for _ in 0..count {
                let model = rng.next() as usize % own;
                torn.insert(model);
                let of = &s.models[model];
                let node = rng.next() as usize % (of.triangles.len() / 2);
                let at = (of.base - address(memory)) as usize / 4 + 32 + 16 * node;
                memory[at + 3..at + 6].fill_with(|| rng.within(-within, within).to_bits());
            }
        }
        while torn.len() < case.old.unwrap_or(0) {
            let (model, other) = (rng.next() as usize % own, rng.next() as usize % own);
            let (a, b) = (&s.models[model], &s.models[other]);
            // The triangle nodes come first, the box nodes after them.
            let end = 32 + 16 * (a.triangles.len() / 2);
            let half = ((32 + end) / 2) & !31;
            if model == other || b.bytes / 4 < end {
                continue;
            }
            torn.insert(model);
            let [to, from] = [a, b].map(|m| (m.base - address(memory)) as usize / 4);
            memory[to + half..to + end].copy_from_slice(&s.words[from + half..from + end]);
        }
        let again: Vec<Ask> = torn.iter().map(|&k| ask(&s, k)).collect();
        again.chunks(250).for_each(|a| _ = build(a));
        for &k in &torn {
            let at = (s.models[k].base - address(memory)) as usize / 4;
            let words = at..at + s.models[k].bytes / 4;
            memory[words.clone()].copy_from_slice(&s.words[words]);
        }
        let was = rays::counts();
        let top_ms = build(&[Ask::Top { dest, instances: (on.len() as u32).min(65_536) }]);
        let c = rays::counts();
        if c.tops_invalid != was.tops_invalid || !rays::any_top() {
            println!("{:<48}the top level is not valid: {:?}", case.name, c.tops_not);
            continue;
        }

        let programs = &programs[usize::from(case.unproven)];
        let flags = mask(SEEN.into()) | refuse(case.refuse);
        let two = |x: u64| [x as u32, (x >> 32) as u32];
        let table_of = two(address(hits));
        let parts = [two(dest >> 3), two(address(of)), two(address(out)), [root, flags], two(dest >> 3), [root, 1], table_of, table_of];
        header[..16].copy_from_slice(&parts.concat());
        if sets.is_empty() {
            // The rays, once, from the plain scene. Groups in no order, so
            // that the first few are as all of them.
            camera(of);
            let mixed: Vec<u32> = (0..RAYS / 32).flat_map(|g| of[g * 40503 % (RAYS / 32) * 256..][..256].to_vec()).collect();
            of.copy_from_slice(&mixed);
            sets.push(("camera", mixed));
            run(m, heap.handle(), &programs[0]);
            bounced(of, out, 8);
            sets.push(("bounced", of.to_vec()));
        }
        for (n, (set, rays_of)) in sets.iter().enumerate() {
            of.copy_from_slice(rays_of);
            for r in of.as_chunks_mut::<8>().0 {
                (0..3).for_each(|k| r[k] = (f32::from_bits(r[k]) + case.shift[k]).to_bits());
                if let Some(far) = case.far {
                    r[3] = far.to_bits();
                }
            }
            traced.copy_from_slice(of);
            traced.iter_mut().skip(7).step_by(8).for_each(|x| *x = if case.unproven { 0xFF } else { SEEN.into() });
            let mut took = [0.0; 6];
            let mut took_rays = 0;
            let mut found = Vec::new();
            let mut steps = [0.0; 4];
            for (k, p) in programs.iter().enumerate() {
                if k >= 2 {
                    // Until the score has come to rest.
                    let since = Instant::now();
                    while since.elapsed() < Duration::from_millis(500) {
                        run_some(m, heap.handle(), p, took_rays);
                    }
                }
                let (ms, rays) = time(|n| run_some(m, heap.handle(), p, n));
                (took[k], took_rays) = (ms, rays);
                steps[k] = out[..8 * rays].as_chunks::<8>().0.iter().map(|o| u64::from(o[3])).sum::<u64>() as f64 / rays as f64;
                found.push(out[..8 * rays].to_vec());
            }
            let mut sum = 0;
            for all in [false, true] {
                let (ms, rays) = time(|n| {
                    let mut s = Stream::default();
                    rays::trace(&mut s, args, dest, [traced_at.gpu, met_at.gpu], n as u32, all);
                    timed(m, &mut s)
                });
                took[4 + usize::from(all)] = ms;
                sum = met[..4 * rays].as_chunks::<4>().0.iter().map(|o| u64::from(o[3])).sum::<u64>() * 100 / rays as u64;
            }
            // Another distance by a thousandth.
            let compared = found[0].len().min(found[1].len()) / 8;
            let t = |f: &[u32; 8]| if f[1] == NONE { f32::MAX } else { f32::from_bits(f[0]) };
            let differ = found[0].as_chunks::<8>().0.iter().zip(found[1].as_chunks::<8>().0).filter(|(a, b)| (t(a) - t(b)).abs() > 1e-3 * t(a).min(t(b)) + 1e-3).count();
            if base.len() == n {
                base.push(took);
            }
            let cell = |k: usize| format!("{:.2} ({:.1}x)", took[k], took[k] / base[n][k]);
            println!(
                "{:<48}{set:<8}{:>16}{:>18}{:>18}{:>18}{:>18}{:>18}{:>7.2}{:>7.2}%{:>16}{:>9.2}",
                case.name,
                cell(0),
                cell(1),
                cell(2),
                cell(3),
                cell(4),
                cell(5),
                sum as f64 / 100.0,
                100.0 * differ as f64 / compared as f64,
                format!("{:.0}/{:.0}", steps[0], steps[1]),
                top_ms
            );
        }
        if case.old.is_some_and(|n| n >= 10) {
            of.copy_from_slice(&sets[0].1);
            let native = if case.unproven { unreachable!() } else { &plain };
            guarded(m, heap.handle(), native, [&programs[0], &programs[2]], out, || again.chunks(250).for_each(|a| _ = build(a)));
        }
        again.chunks(250).for_each(|a| _ = build(a));
    }
    println!("{} s", since.elapsed().as_secs());
}

/// The guard (`crate::metal::rays_guard`) over the camera's rays: frames of
/// one dispatch of `auto`, three of them on the way at a time as in a title.
/// When it asks, when it is held, and with what hits against `off`; then
/// `mend` makes the structures right, and when it asks again.
fn guarded(m: &Metal, heap: u64, native: &NativeProgram, [off, auto]: [&Program; 2], out: &mut [u32], mend: impl FnOnce()) {
    use crate::metal::rays_guard::{self, seam};
    use gdk_shader::rays::AT_HELD;
    let container = gdk_shader::native::compute_container(native);
    let k = seam::guard_only(&container);
    rays_guard::note_program("the walk", &container);
    let told = || rays::choice_word(AT_HELD + 4 * k).expect("the ray data").load(std::sync::atomic::Ordering::Relaxed);
    run(m, heap, off);
    let plain = out[..8 * RAYS].to_vec();
    let mut on_the_way = std::collections::VecDeque::new();
    let mut frames = |n: usize, until: &dyn Fn(u32) -> bool| {
        let (since, mut line) = (Instant::now(), String::new());
        for f in 0..n {
            if until(told()) {
                return (f, since.elapsed(), line);
            }
            let mut s = Stream::default();
            s.dispatch(auto.pipeline.handle, auto.pipeline.threads, (heap, 0), &auto.arguments, [RAYS as u32 / 32, 1, 1]);
            s.time_last(k as u8);
            let serial = m.submit(&mut s).expect("submit");
            on_the_way.push_back(serial);
            if on_the_way.len() == 3 {
                let first = on_the_way.pop_front().expect("three");
                assert!(m.wait(first, Duration::from_secs(20)) >= first, "the GPU did not finish");
            }
            seam::frame(m, serial);
            line.push(['q', 's', 't', 'T'][told() as usize]);
        }
        (n, since.elapsed(), line)
    };
    let (first, ..) = frames(100, &|t| t == 0);
    // (Now and then it is told so for a look at its software time alone.)
    let (slow, took, line) = frames(100, &|_| seam::holds(k));
    if !seam::holds(k) {
        // The structures were made right already (`MACBOX_HW_RAYS_ROOT_BOX=0`: they are not).
        println!("  guard: asks after {first} frames, not held in the {slow} after that ({:.0} ms, {line})", took.as_secs_f64() * 1e3);
        // The next scene is timed as it asks.
        frames(100, &|t| t == 0);
        return;
    }
    println!("  guard: asks after {first} frames, held after {slow} more ({:.0} ms, {line})", took.as_secs_f64() * 1e3);
    let (_, took, line) = frames(300, &|_| false);
    println!("  guard: 300 frames after that in {:.0} ms: {line}", took.as_secs_f64() * 1e3);
    rays_guard::lines().iter().for_each(|l| println!("  guard: {l}"));
    // To where it is held for sure.
    let (_, _, _) = frames(100, &|t| t == 1);
    run(m, heap, auto);
    let differ = out[..8 * RAYS].as_chunks::<8>().0.iter().zip(plain.as_chunks::<8>().0).filter(|(a, b)| a != b).count();
    println!("  guard: {differ} of {RAYS} results of a held program are not software's");
    assert_eq!(differ, 0);
    mend();
    let (again, ..) = frames(4000, &|t| t == 0);
    let (_, took, line) = frames(60, &|_| false);
    println!("  guard: structures right: asks after {again} frames; 60 frames then {:.0} ms: {line}", took.as_secs_f64() * 1e3);
    frames(100, &|t| t == 0);
}
