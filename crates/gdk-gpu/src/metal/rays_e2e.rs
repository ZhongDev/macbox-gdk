//! The whole of `MACBOX_HW_RAYS`: made-up trees that the title's builder
//! (`crate::rays::seam`), called through its tapped exports, copies into
//! title memory, and compute programs that walk them, made and dispatched as
//! a title's are, all in lists of ours. Each program runs without ray
//! queries and with them, and both find the same.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use gdk_shader::emit::Options;
use gdk_shader::native::compute_container;
use gdk_shader::rays::cases::{self, *};
use gdk_shader::rays::scene::{Halves, Instance, Leaf, Part, Rng, Scene, add, placed};
use gdk_shader::rays::{HwRays, walk};

use super::tests::{World, valid};
use super::turn_on_for_tests;
use crate::list::metal as lists;
use crate::metal::tests::bridge;
use crate::metal::queue;
use crate::object::{S_OK, This, slot};
use crate::rays::seam::{self, Builder};

const NULL: This = std::ptr::null();
const NONE: u32 = u32::MAX;

/// What a program of the title's is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Plain,
    /// With 96 dwords held through the walk.
    Live,
    /// The walk twice, each a loop of its own.
    Two,
    /// None of the translator's other options.
    Bare,
    /// A walk that goes on in a second loop after 6 or 9 steps.
    Parted,
    PartedLater,
    /// Its mask is not proven to be the ray's, so a query is not told.
    Masked,
}

/// How it is translated.
const VARIANTS: [(&str, HwRays, bool); 5] =
    [("off", HwRays::Off, false), ("first", HwRays::First, false), ("all", HwRays::All, false), ("masks", HwRays::First, true), ("auto", HwRays::Auto, false)];
const OFF: usize = 0;

/// What the builder's next call does.
#[derive(Default)]
struct Script {
    /// Its dispatches run; without any, what it builds is not known.
    runs: bool,
    /// To, from, bytes.
    copies: Vec<(u64, u64, u64)>,
}

/// A walk recorded: where its results go.
struct Walk {
    out: u64,
    rays: usize,
}

/// Rays, and where they lie in title memory.
#[derive(Clone)]
struct Placed<'a> {
    of: &'a [Ray],
    at: u64,
}

#[derive(Clone, Copy)]
struct Start {
    /// The top levels a walk starts from: address and root pointer.
    tops: [(u64, u32); 2],
    flags: u32,
    walks: u32,
}

/// How a title dispatches a program.
#[derive(Clone, Copy, Debug)]
enum How {
    Groups,
    /// Counted in threads, which another form of the program runs.
    Threads,
    /// By a record in memory.
    Record,
}

struct Title {
    w: World,
    allocator: This,
    list: This,
    /// A view heap, and one with no room for the ray data's entries.
    views: [This; 2],
    builder: Builder,
    script: Rc<RefCell<Script>>,
    programs: HashMap<(Kind, usize), This>,
    ours: Vec<This>,
    /// A dispatch's record, and its memory.
    record: (This, *mut u8),
    signature: This,
    hits: u64,
    zeros: u64,
    outs: Vec<u64>,
    recorded: Vec<Walk>,
    /// Is given what the walks found before the frame is over.
    found: Option<Box<dyn Fn(&[Vec<Found>])>>,
}

/// The most rays of one walk, and walks of one list.
const MOST_RAYS: usize = 1 << 17;
const MOST_WALKS: usize = 8;

/// A walk that keeps to instances with mask bit 2 (as `mask(2)` has it) and
/// some bit no instance has.
fn masked() -> gdk_shader::native::NativeProgram {
    let [.., save, branch] = walk::MASK_TEST;
    let test = [0xBF80_0000, 0xBF80_0000, 0x3658_6CFF, 2 << 24 | 1 << 23, 0x7D8A_5880, 0xBF80_0000, save, branch];
    walk::with(&walk::walk(1, false), 0, &walk::MASK_TEST, &test)
}

fn count() -> usize {
    1 << std::env::var("RAYS").map_or(14, |n| n.parse().expect("a power of two up to 17"))
}

fn made(p: This) -> &'static crate::pipeline::metal::MetalPipeline {
    (0..6000)
        .find_map(|_| {
            let made = crate::pipeline::metal_pipeline(p);
            if made.is_none() {
                std::thread::sleep(Duration::from_millis(10));
            }
            made
        })
        .expect("a pipeline")
}

/// Where a list has a method, by its place in the older table.
fn method(list: This, at: usize) -> usize {
    8 * if crate::list::has_newer_table(list) { crate::list::newer_slot(at) } else { at }
}

impl Title {
    /// `trees`: room for what is walked.
    fn new(name: &str, trees: usize, kinds: &[Kind]) -> Option<Title> {
        let m = bridge(name)?;
        assert!(turn_on_for_tests());
        // In several wraps, over which trees and rays lie.
        let mut w = World::new(m, (trees + (MOST_WALKS + 6) * MOST_RAYS * 32 + (2 << 20)).next_multiple_of(1 << 20));
        let runs = {
            let code = crate::pipeline::texel_per_thread_container();
            crate::pipeline::compute_with(&code, crate::runtime_options())
        };
        let mut programs = HashMap::new();
        for &kind in kinds {
            let native = match kind {
                Kind::Plain | Kind::Bare => walk::walk(1, false),
                Kind::Live => walk::walk(1, true),
                Kind::Two => walk::walk(2, false),
                Kind::Parted => walk::parted(6),
                Kind::PartedLater => walk::parted(9),
                Kind::Masked => masked(),
            };
            let code = compute_container(&native);
            for (v, (_, hw_rays, hw_rays_mask)) in VARIANTS.into_iter().enumerate() {
                let plain = if kind == Kind::Bare { Options::default() } else { crate::runtime_options() };
                let options = Options { hw_rays, hw_rays_mask, ..plain };
                programs.insert((kind, v), crate::pipeline::compute_with(&code, options));
            }
        }
        made(runs);
        for ((kind, v), p) in &programs {
            assert_eq!(made(*p).ray_query, *v != OFF, "{kind:?} {v}");
            // The form for dispatches in threads is made at the first.
            if *kind == Kind::Plain {
                let counted = (0..6000).find_map(|_| {
                    let made = crate::pipeline::metal_counted(*p);
                    if made.is_none() {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    made
                });
                let (form, group) = counted.expect("a form for threads");
                assert_eq!((form.ray_query, group), (*v != OFF, [32, 1, 1]), "{v}");
            }
        }
        let (mut allocator, mut list) = (NULL, NULL);
        assert_eq!(crate::list::create_allocator(NULL, 0, &crate::list::ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(NULL, 0, 0, allocator, NULL, &crate::list::LIST_IIDS[1], &mut list), S_OK);
        assert!(lists::is_list(list));
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        let views = [4, crate::descriptor::metal::TOO_LARGE_FOR_RAYS].map(|count| {
            let desc: [u32; 8] = [0, count, 1, 0, 0, 0, 0, 0];
            let mut heap = NULL;
            assert_eq!(crate::descriptor::create_heap(NULL, desc.as_ptr().cast(), &iid, &mut heap), S_OK);
            heap
        });
        let script = Rc::new(RefCell::new(Script::default()));
        let builder = seam::builder({
            let script = script.clone();
            move |a| {
                let list = a[1] as usize as This;
                let script = script.borrow();
                if script.runs {
                    slot::<extern "system" fn(This, This)>(list, 25 * 8)(list, runs);
                    slot::<extern "system" fn(This, u32, u32, u32)>(list, 14 * 8)(list, 1, 1, 1);
                }
                for &(to, from, bytes) in &script.copies {
                    slot::<extern "system" fn(This, u64, u64, u64, u32)>(list, method(list, 60))(list, to, from, bytes, 0);
                }
                0
            }
        });
        let hits = w.block(65536 * 4);
        let zeros = w.block(1 << 16);
        let outs = (0..MOST_WALKS).map(|_| w.block(MOST_RAYS * 32)).collect();
        let mut ours: Vec<This> = programs.values().copied().collect();
        ours.extend([runs, list, allocator, views[0], views[1]]);
        let buffer = crate::resource::test_buffer(1 << 16);
        let (memory, len) = crate::resource::buffer_bytes(buffer).expect("buffer memory");
        crate::metal::memory::wrap(memory as usize, len as usize);
        ours.push(buffer);
        let (record, signature) = ((buffer, memory), crate::signature::test_signature(12, 2));
        let t = Title { w, allocator, list, views, builder, script, programs, ours, record, signature, hits, zeros, outs, recorded: Vec::new(), found: None };
        t.heap(0);
        Some(t)
    }

    /// Binds view heap `n`.
    fn heap(&self, n: usize) {
        slot::<extern "system" fn(This, u32, *const This)>(self.list, 32 * 8)(self.list, 1, &self.views[n]);
    }

    fn barrier(&self) {
        slot::<extern "system" fn(This, u32, *const u8)>(self.list, 26 * 8)(self.list, 0, std::ptr::null());
    }

    /// Room for the trees `scene` makes at the address it is given, and a
    /// copy of them the builder's commands bring there.
    fn scene(&mut self, room: usize, scene: impl FnOnce(u64) -> Scene) -> (Scene, u64) {
        let s = scene(self.w.block(room));
        assert!(s.words.len() * 4 <= room, "{} bytes", s.words.len() * 4);
        // What the builder does not write: the tables of parents.
        self.w.write(s.at, &s.words);
        let copy = self.w.block(s.words.len() * 4);
        self.w.write(copy, &s.words);
        self.w.write(self.hits, &table(&s));
        (s, copy)
    }

    /// Over what the builder will write: nothing that is a tree.
    fn blank(&self, s: &Scene) {
        for (at, bytes) in s.models.iter().map(|m| (m.base, m.bytes)).chain(s.tops.iter().map(|t| (t.base, t.bytes))) {
            self.w.write(at, &vec![NONE; bytes / 4]);
        }
    }

    /// The builder builds, in one call, some models of `scene` (whose copy
    /// lies at `copy`) and then some top levels; or, not `known`, is called
    /// for them and records no dispatch.
    fn build(&self, scene: &Scene, copy: u64, models: &[usize], tops: &[usize], known: bool) {
        let from = |at: u64| copy + (at - scene.at);
        let models: Vec<_> = models.iter().map(|&m| &scene.models[m]).collect();
        let tops: Vec<_> = tops.iter().map(|&t| &scene.tops[t]).collect();
        let copies = models.iter().map(|m| (m.base, m.bytes)).chain(tops.iter().map(|t| (t.base, t.bytes)));
        *self.script.borrow_mut() = Script { runs: known, copies: copies.map(|(at, n)| (at, from(at), n as u64)).collect() };
        let of: Vec<_> = models.iter().map(|m| seam::geometry(0, 0, 3 * m.triangles.len() as u32, 0)).collect();
        let bottoms = models.iter().zip(&of).map(|(m, g)| seam::entry(80, m.base, 1, 1, 0, g.as_ptr() as u64));
        let tops = tops.iter().map(|t| seam::entry(80, t.base, 0, t.nodes().count() as u32, 0, 0));
        let entries: Vec<_> = bottoms.chain(tops).collect();
        self.barrier();
        (self.builder.build)(1, self.list as usize, entries.len() as u32, entries.concat().as_ptr() as usize);
        self.barrier();
    }

    fn put_rays<'a>(&mut self, of: &'a [Ray]) -> Placed<'a> {
        assert!(of.len() <= MOST_RAYS && of.len().is_multiple_of(32));
        let words: Vec<u32> = of.iter().zip(0..).flat_map(|(r, n)| r.words(n)).collect();
        Placed { of, at: self.w.put(&words) }
    }

    /// Records a dispatch of a program that walks for `rays`.
    fn walk(&mut self, program: (Kind, usize), rays: &Placed, start: Start) {
        self.walk_as(How::Groups, program, rays, start);
    }

    fn walk_as(&mut self, how: How, program: (Kind, usize), rays: &Placed, start: Start) {
        let out = self.outs[self.recorded.len()];
        let two = |x: u64| [x as u32, (x >> 32) as u32];
        let [(a, a_root), (b, b_root)] = start.tops;
        let header = [
            two(a >> 3),
            two(rays.at),
            two(out),
            [a_root, start.flags],
            two(b >> 3),
            [b_root, start.walks],
            two(self.hits),
            two(self.zeros),
        ];
        let header = two(self.w.put(&header.concat()));
        slot::<extern "system" fn(This, This)>(self.list, 25 * 8)(self.list, self.programs[&program]);
        slot::<extern "system" fn(This, u32, u32, *const u32, u32)>(self.list, 39 * 8)(self.list, 0, 2, header.as_ptr(), 0);
        let threads = rays.of.len() as u32;
        match how {
            How::Groups => slot::<extern "system" fn(This, u32, u32, u32)>(self.list, 14 * 8)(self.list, threads / 32, 1, 1),
            How::Threads => slot::<extern "system" fn(This, u32, u32, u32, u32)>(self.list, method(self.list, 78))(self.list, threads, 1, 1, 0x20),
            How::Record => {
                type Execute = extern "system" fn(This, This, u32, This, u64, This, u64);
                // The same for every walk.
                // SAFETY: the buffer's memory, of 64 KiB.
                unsafe { self.record.1.cast::<[u32; 3]>().write_volatile([threads / 32, 1, 1]) };
                slot::<Execute>(self.list, method(self.list, 59))(self.list, self.signature, 1, self.record.0, 0, NULL, 0);
            }
        }
        self.recorded.push(Walk { out, rays: rays.of.len() });
    }

    /// Closes the list and opens it for the next; its segments.
    fn close(&self) -> Vec<Arc<lists::Segment>> {
        assert_eq!(slot::<extern "system" fn(This) -> i32>(self.list, 9 * 8)(self.list), S_OK);
        let segments = lists::segments(self.list);
        assert_eq!(slot::<extern "system" fn(This, This, This) -> i32>(self.list, 10 * 8)(self.list, self.allocator, NULL), S_OK);
        self.heap(0);
        segments
    }

    /// Runs lists in this order and gives what the walks recorded found.
    fn run(&mut self, lists: &[Vec<Arc<lists::Segment>>]) -> Vec<Vec<Found>> {
        let m = self.w.m;
        for s in lists.iter().flatten() {
            let serial = m.submit_words(s.stream.words()).expect("submit");
            assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        }
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let found: Vec<_> = self.recorded.drain(..).map(|r| self.w.words(r.out, 8 * r.rays).as_chunks::<8>().0.to_vec()).collect();
        self.found.iter().for_each(|f| f(&found));
        crate::rays::frame();
        found
    }

    fn finish(&mut self) -> Vec<Vec<Found>> {
        let list = self.close();
        self.run(&[list])
    }
}

impl Drop for Title {
    fn drop(&mut self) {
        crate::metal::memory::unwrap(self.record.1 as usize, 0);
        for &o in &self.ours {
            slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        }
    }
}

#[derive(Clone, Copy)]
struct Case<'a> {
    name: &'static str,
    rays: &'a Placed<'a>,
    tops: [usize; 2],
    flags: u32,
    walks: u32,
    /// The top levels that stand.
    known: &'a [usize],
    /// The heap bound has none of the ray data.
    no_data: bool,
    program: Kind,
    same: Same,
}

impl<'a> Case<'a> {
    fn of(rays: &'a Placed<'a>, known: &'a [usize]) -> Self {
        Case { name: "all taken", rays, tops: [0, 0], flags: EVERY, walks: 1, known, no_data: false, program: Kind::Plain, same: Same::Hits }
    }

    /// The top level of ray `n`'s last walk: odd ones start with the second,
    /// and each walk but a loop's last changes over.
    fn last_top(&self, n: usize) -> usize {
        let loops = if self.program == Kind::Two { 2 } else { 1 };
        self.tops[(n + loops * (self.walks as usize - 1)) % 2]
    }

    fn start(&self, s: &Scene) -> Start {
        Start { tops: self.tops.map(|t| (s.tops[t].base, s.tops[t].root)), flags: self.flags, walks: self.walks }
    }
}

fn steps(of: &[Found]) -> f64 {
    of.iter().map(|o| f64::from(o[3])).sum::<f64>() / of.len() as f64
}

/// Builds `s` through the builder, runs `cases` and says what differs; the
/// steps a ray takes, by variant.
fn check(t: &mut Title, s: &Scene, copy: u64, cases: &[Case]) -> HashMap<&'static str, [f64; 5]> {
    let r = super::rays().expect("the switch");
    t.blank(s);
    let all: Vec<usize> = (0..s.tops.len()).filter(|&k| !s.tops[k].rows.is_empty()).collect();
    let every_model: Vec<usize> = (0..s.models.len()).collect();
    t.build(s, copy, &every_model, &all, true);
    t.finish();
    let places = Places::new(s);
    let mut known = all.clone();
    let mut wrong = Vec::new();
    let mut took = HashMap::new();
    for c in cases {
        if known != c.known {
            for &k in &all {
                t.build(s, copy, &[], &[k], c.known.contains(&k));
            }
            t.finish();
            known = c.known.to_vec();
        }
        for &k in &all {
            assert_eq!(valid(r, s.tops[k].base), known.contains(&k), "{}: top level {k}: {:?}", c.name, r.counts());
        }
        t.heap(c.no_data.into());
        for v in 0..VARIANTS.len() {
            t.walk((c.program, v), c.rays, c.start(s));
        }
        let found = t.finish();
        println!("{}", c.name);
        let top = |n: usize| c.last_top(n);
        for (g, (what, ..)) in found.iter().zip(VARIANTS) {
            let d = places.compare(c.rays.of, c.flags, top, &found[OFF], g);
            println!("  {what:<5} {:.1} steps, {d:?}", steps(g));
            if !c.same.holds(&d, &places, c.rays.of, top, &found[OFF], g) {
                wrong.push(format!("{} ({what}): {d:?}", c.name));
            }
        }
        took.insert(c.name, std::array::from_fn(|v| steps(&found[v])));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    took
}

/// Every kind of tree and instance, all the ways a program can accept and
/// refuse hits, and every way back to the title's nodes.
#[test]
fn walks_on_built_structures_find_what_the_walk_finds() {
    let name = "walks_on_built_structures_find_what_the_walk_finds";
    let every = [Kind::Plain, Kind::Live, Kind::Two, Kind::Bare, Kind::Parted, Kind::PartedLater];
    let Some(mut t) = Title::new(name, 16 << 20, &every) else { return };
    let (side, n) = (120.0, count());
    let (s, copy) = t.scene(2 << 20, |at| town(at, side, 1500, Split::Some));
    let [all, eye] = [cases::rays(n, side, 9), camera(n, side)];
    let (odd, any_length, edges) = (odd_rays(n / 4, side), lengths(&all), at_edges(&s, n));
    let rays = t.put_rays(&all);
    // Rays that end at the distance of their nearest hit.
    let first = Case::of(&rays, &[]);
    t.walk((Kind::Plain, OFF), &rays, first.start(&s));
    let found = t.finish();
    let mut ends = all.clone();
    for (x, o) in ends.iter_mut().zip(&found[0]).filter(|(_, o)| o[1] != NONE) {
        x.far = f32::from_bits(o[0]);
    }
    let [eye, odd, any_length, edges, ends] = [&eye, &odd, &any_length, &edges, &ends].map(|r| t.put_rays(r));
    let walks = crate::rays::dispatches();
    let base = Case::of(&rays, &[0, 1]);
    let took = check(&mut t, &s, copy, &[
        Case { ..base },
        Case { name: "1 in 2 refused", flags: EVERY | refuse(1), ..base },
        Case { name: "7 in 8 refused", flags: EVERY | refuse(7), ..base },
        Case { name: "all refused at the ray's end", rays: &ends, ..base },
        Case { name: "any hit", flags: EVERY | ANY, ..base },
        Case { name: "any hit, 7 in 8 refused", flags: EVERY | ANY | refuse(7), ..base },
        Case { name: "half of the instances", flags: mask(1), ..base },
        Case { name: "the other half, 1 in 2 refused", flags: mask(2) | refuse(1), ..base },
        Case { name: "the ground alone", flags: mask(4), ..base },
        Case { name: "no back faces", flags: EVERY | NO_BACK, ..base },
        Case { name: "no front faces, 1 in 2 refused", flags: EVERY | NO_FRONT | refuse(1), ..base },
        Case { name: "values held", program: Kind::Live, ..base },
        Case { name: "values held, 7 in 8 refused", program: Kind::Live, flags: EVERY | refuse(7), ..base },
        Case { name: "two walks in a row, 1 in 2 refused", program: Kind::Two, flags: EVERY | refuse(1), ..base },
        Case { name: "no other option, 1 in 2 refused", program: Kind::Bare, flags: EVERY | refuse(1), ..base },
        Case { name: "a walk of two loops", program: Kind::Parted, ..base },
        Case { name: "a walk of two loops, 1 in 2 refused", program: Kind::Parted, flags: EVERY | refuse(1), ..base },
        Case { name: "a walk of two loops, the second later", program: Kind::PartedLater, flags: EVERY | refuse(1), ..base },
        Case { name: "at edges, the ground alone", rays: &edges, flags: mask(4), same: Same::Edges, ..base },
        Case { name: "the other top level", tops: [1, 1], ..base },
        Case { name: "four walks in turn", tops: [1, 0], walks: 4, ..base },
        Case { name: "from one eye", rays: &eye, ..base },
        Case { name: "from one eye, 7 in 8 refused", rays: &eye, flags: EVERY | refuse(7), ..base },
        Case { name: "any length, along axes", rays: &any_length, ..base },
        Case { name: "any length, along axes, 1 in 2 refused", rays: &any_length, flags: EVERY | refuse(1), ..base },
        Case { name: "not a ray", rays: &odd, same: Same::Bits, ..base },
        Case { name: "no ray data", no_data: true, same: Same::Bits, ..base },
        Case { name: "two walks each, the first's tree unknown", program: Kind::Two, tops: [1, 0], walks: 2, known: &[0], ..base },
        Case { name: "four walks, the other unknown", tops: [1, 0], walks: 4, known: &[0], ..base },
        Case { name: "four walks, one tree unknown", tops: [1, 0], walks: 4, known: &[1], ..base },
        Case { name: "another known", known: &[1], same: Same::Bits, ..base },
        Case { name: "a walk of two loops, unknown", program: Kind::Parted, known: &[1], same: Same::Bits, ..base },
        Case { name: "unknown", known: &[], same: Same::Bits, ..base },
        Case { name: "unknown, any hit, 1 in 2 refused", flags: EVERY | ANY | refuse(1), known: &[], same: Same::Bits, ..base },
    ]);
    let less = |name: &str, by: f64| {
        let [off, first, ..] = took[name];
        assert!(first < by * off, "{name}: a query answers ({off} steps, {first} with it)");
    };
    less("all taken", 0.3);
    less("two walks each, the first's tree unknown", 0.8);
    // Each walk with a query is counted, and those with a valid top level.
    let now = crate::rays::dispatches();
    assert!(now[2] - walks[2] >= 3 * 34 && now[3] - walks[3] >= 3 * 32, "{walks:?} {now:?}");
    let line = crate::rays::line().expect("a line");
    println!("{line}");
    assert!(!line.contains("programs: none") && line.contains(" with a query"), "{line}");

    // The last of 16 top levels known, the others copies of the second.
    let r = super::rays().expect("the switch");
    let (from, bytes) = (s.tops[1].base, s.tops[1].bytes as u64);
    t.build(&s, copy, &[], &[1], true);
    let mut copies = Vec::new();
    for _ in 0..15 {
        let to = t.w.block(bytes as usize);
        *t.script.borrow_mut() = Script { runs: false, copies: vec![(to, from, bytes)] };
        t.barrier();
        (t.builder.copy)(1, t.list as usize, to, from, 0);
        copies.push(to);
    }
    t.build(&s, copy, &[], &[0], true);
    t.finish();
    assert!(valid(r, s.tops[0].base) && copies.iter().all(|&to| valid(r, to)), "{:?}", r.counts());
    let places = Places::new(&s);
    let one_more = (copies[14], s.tops[1].root);
    let first = (s.tops[0].base, s.tops[0].root);
    // From the first and a copy in turn.
    let start = Start { tops: [first, one_more], flags: EVERY | refuse(1), walks: 1 };
    for v in 0..VARIANTS.len() {
        t.walk((Kind::Plain, v), &rays, start);
    }
    let found = t.finish();
    for (g, (what, ..)) in found.iter().zip(VARIANTS).skip(1) {
        let d = places.compare(rays.of, start.flags, |n| n % 2, &found[OFF], g);
        assert!(Same::Hits.holds(&d, &places, rays.of, |n| n % 2, &found[OFF], g), "{d:?}");
        // By its score, "auto" does without where half of the hits are refused.
        assert!(what == "auto" || steps(g) < 0.8 * steps(&found[OFF]), "a copy is known as what it was made from");
    }
}

/// A walk that takes every hit and leaves its extent as it is meets each
/// triangle once; two triangle nodes of one bottom level are two instances
/// of all of it, and each gives its own part.
#[test]
fn each_triangle_of_a_built_structure_comes_once() {
    let name = "each_triangle_of_a_built_structure_comes_once";
    let Some(mut t) = Title::new(name, 16 << 20, &[Kind::Plain]) else { return };
    for (side, split, seed) in [(120.0, Split::None, 11), (40.0, Split::Leaves, 13)] {
        let (s, copy) = t.scene(2 << 20, |at| town(at, side, 1500, split));
        let of = cases::rays(count(), side, seed);
        let rays = t.put_rays(&of);
        let base = Case { same: Same::Ways, ..Case::of(&rays, &[0, 1]) };
        check(&mut t, &s, copy, &[
            Case { name: "all counted", flags: EVERY | EXTENT_STAYS, ..base },
            Case { name: "half of them", flags: EVERY | EXTENT_STAYS | refuse(1), ..base },
            Case { name: "half of the instances", flags: mask(1) | EXTENT_STAYS, ..base },
            Case { name: "7 in 8 refused", flags: EVERY | refuse(7), same: Same::Hits, ..base },
        ]);
    }
}

/// More triangles on a ray than one test asks a query for, and triangles
/// that lie on each other of which the program may take but one.
#[test]
fn layers_and_coplanar_triangles_are_all_looked_at() {
    let name = "layers_and_coplanar_triangles_are_all_looked_at";
    let Some(mut t) = Title::new(name, 16 << 20, &[Kind::Plain]) else { return };
    let (s, copy) = t.scene(1 << 20, |at| layers(at, 6000));
    let mut rng = Rng(3);
    let down: Vec<Ray> = (0..2048)
        .map(|_| Ray { origin: [rng.within(-2.0, 2.0), 1.0, rng.within(-3.0, 2.0)], far: 1000.0, dir: [rng.within(-0.01, 0.01), -1.0, rng.within(-0.01, 0.01)] })
        .collect();
    let rays = t.put_rays(&down);
    let base = Case::of(&rays, &[0]);
    check(&mut t, &s, copy, &[
        Case { ..base },
        Case { name: "1 in 4096 taken", flags: EVERY | refuse(0xFFF), ..base },
        Case { name: "1 in 65536 taken", flags: EVERY | refuse(0xFFFF), ..base },
        Case { name: "the last alone", flags: mask(2), ..base },
    ]);
    let (s, copy) = t.scene(1 << 20, coplanar);
    let mut of = cases::rays(count(), 8.0, 17);
    of.iter_mut().for_each(|x| x.far = 2000.0);
    let rays = t.put_rays(&of);
    let base = Case::of(&rays, &[0]);
    check(&mut t, &s, copy, &[
        Case { name: "1 in 2 refused", flags: EVERY | refuse(1), ..base },
        Case { name: "7 in 8 refused", flags: EVERY | refuse(7), ..base },
    ]);
}

/// The guard, from the builder's call to the GPU's times: a program whose
/// queries meet a wall of 10,000 triangles that it refuses is sent to its own
/// walk within a few frames, however its score stands, and finds what it
/// finds there. It asks again some time after the wall is gone.
///
/// The GPU's times have in them what else it does, of other programs too, and
/// what its clock is. So the rule is told times made from what the thread
/// groups did, in place of the real ones, which must have come all the same.
/// The least of those, which load does not make less, must say of the queries
/// what the rule was told.
#[test]
fn a_program_slow_with_queries_is_held_within_a_few_frames() {
    use crate::metal::rays_guard;
    use gdk_shader::rays::{AT_HELD, AT_SCORES, HELD};
    let name = "a_program_slow_with_queries_is_held_within_a_few_frames";
    if bridge(name).is_none() {
        return;
    }
    assert!(turn_on_for_tests());
    let k = rays_guard::seam::guard_only(&compute_container(&masked()));
    let Some(mut t) = Title::new(name, 16 << 20, &[Kind::Masked]) else { return };
    let auto = VARIANTS.len() - 1;
    assert_eq!((0..=auto).map(|v| made(t.programs[&(Kind::Masked, v)]).ray_time.is_some()).collect::<Vec<_>>(), [false, false, false, false, true]);
    let word = |table: u32| super::choice_word(table + 4 * k).expect("the ray data");
    let held = || word(AT_HELD).load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(held(), HELD, "it starts with its software time");

    let (s, copy) = t.scene(3 << 20, |at| layers(at, 10_000));
    t.build(&s, copy, &[0, 1], &[0], true);
    t.finish();
    assert!(valid(super::rays().expect("the switch"), s.tops[0].base));
    let mut rng = Rng(3);
    let down: Vec<Ray> = (0..MOST_RAYS)
        .map(|_| Ray { origin: [rng.within(-2.0, 2.0), 1.0, rng.within(-3.0, 2.0)], far: 1000.0, dir: [rng.within(-0.01, 0.01), -1.0, rng.within(-0.01, 0.01)] })
        .collect();
    let rays = t.put_rays(&down);
    let start = |flags| Start { tops: [(s.tops[0].base, s.tops[0].root); 2], flags, walks: 1 };
    t.walk((Kind::Masked, OFF), &rays, start(mask(2)));
    let off = t.finish().remove(0);
    // Nanoseconds of a thread group in software, and of one whose queries meet
    // the wall.
    const SOFTWARE: u64 = 100;
    const WALL: u64 = 30 * SOFTWARE;
    t.found = Some(Box::new({
        let off = off.clone();
        move |found| {
            let groups = found.iter().flat_map(|f| f.chunks(32).zip(off.chunks(32)));
            let (asked, all) = groups.fold((0, 0), |(asked, all), (f, off)| (asked + u64::from(f != off), all + 1));
            rays_guard::seam::takes(k, (asked * WALL + (all - asked) * SOFTWARE) / all);
        }
    }));
    // The GPU's times, with queries and without.
    let mut real = [Vec::new(), Vec::new()];
    // One frame: whether no thread group asked.
    let mut frame = |t: &mut Title, n: usize| {
        // As good as one can be: what a score does not see.
        word(AT_SCORES).store(1 << 14, std::sync::atomic::Ordering::Relaxed);
        for _ in 0..2 {
            t.walk_as([How::Groups, How::Record][n % 2], (Kind::Masked, auto), &rays, start(mask(2)));
        }
        let found = t.finish();
        assert!(found.iter().all(|f| f.iter().zip(&off).all(|(a, b)| a[..3] == b[..3])), "frame {n}: other hits");
        let software = found.iter().all(|f| *f == off);
        let took = rays_guard::seam::real();
        assert_eq!(took.iter().map(|t| t.0).sum::<u64>(), 2 * MOST_RAYS as u64 / 32, "frame {n}: {took:?}");
        assert!(took.iter().all(|t| t.1 != 0), "frame {n}: {took:?}");
        real[usize::from(software)].extend(took);
        software
    };
    let software: Vec<bool> = (0..60).map(|n| frame(&mut t, n)).collect();
    println!("{}", software.iter().map(|s| if *s { 's' } else { 'q' }).collect::<String>());
    // Each clean frame's thread groups, whichever way they were asked for.
    for (frames, groups) in rays_guard::seam::seen(k) {
        assert_eq!(groups, u64::from(frames) * 2 * MOST_RAYS as u64 / 32);
    }
    rays_guard::lines().iter().for_each(|l| println!("{l}"));
    let first = software.iter().position(|s| !s).expect("it asks once its software time is known");
    assert!((2..8).contains(&first), "asks from frame {first} on");
    let queries = software.iter().filter(|s| !**s).count();
    assert!(queries <= 6, "{queries} slow frames");
    assert_eq!(held(), HELD);

    // Below the wall a query meets one triangle: the rule is told no longer time
    // for it than for software.
    let below: Vec<Ray> = down.iter().map(|r| Ray { origin: [r.origin[0], -150.0, r.origin[2]], ..*r }).collect();
    let below = t.put_rays(&below);
    t.found = Some(Box::new(move |_| rays_guard::seam::takes(k, SOFTWARE)));
    let mut n = 0;
    while held() != 0 {
        t.walk((Kind::Masked, auto), &below, start(mask(2)));
        t.finish();
        rays_guard::seam::real();
        n += 1;
        assert!(n < 100, "it does not ask again after its first rest");
    }
    println!("asks again after {n} frames");

    // The GPU gives up on a command buffer it is in.
    rays_guard::seam::gave_up_on(k);
    t.finish();
    assert!(held() == HELD && rays_guard::seam::holds(k));

    // At the wall again, by turns whatever the rule says, for more of the GPU's
    // times: its clock makes four times of them, and may have been another for
    // the few frames that asked.
    for n in 60..68 {
        for told in [HELD, 0] {
            word(AT_HELD).store(told, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(frame(&mut t, n), told == HELD);
        }
    }
    let [queries, software] = real.map(|of| of.iter().map(|t| t.1 as f64 / t.0 as f64).fold(f64::INFINITY, f64::min));
    println!("a thread group takes {queries:.0} ns at least with queries, {software:.0} in software");
    assert!(queries > crate::ray_rule::SLOW * software, "{queries} ns, {software} in software");
}

/// The builder's copy of what the same list has just written through one
/// buffer over several wraps, and a copy of that copy: both are what was
/// written, as without the switch. (Read at the wraps' addresses, which the
/// builder's copies once were, both were the older bytes each time.)
#[test]
fn the_builders_copy_takes_what_the_list_has_just_written() {
    let name = "the_builders_copy_takes_what_the_list_has_just_written";
    let Some(mut t) = Title::new(name, 40 << 20, &[]) else { return };
    const BYTES: usize = 128 << 10;
    // Each over a border between two wraps, which are 4 MiB apart.
    let [source, first, second] = [(); 3].map(|()| {
        let at = t.w.block(5 << 20);
        let border = at + crate::metal::memory::translate(at, 1).expect("in a wrap").left as u64;
        assert!(border > at && border + (BYTES as u64) < at + (5 << 20));
        border.max(at + BYTES as u64) - BYTES as u64 / 2
    });
    let from = t.w.block(BYTES);
    let copy = slot::<extern "system" fn(This, u64, u64, u64, u32)>(t.list, method(t.list, 60));
    let mut wrong = [0; 3];
    for round in 0..20u32 {
        let words: Vec<u32> = (0..BYTES as u32 / 4).map(|i| i ^ round << 20 ^ 0x5A5A).collect();
        t.w.write(from, &words);
        for at in [source, first, second] {
            t.w.write(at, &vec![NONE; BYTES / 4]);
        }
        copy(t.list, source, from, BYTES as u64, 0);
        for (to, from) in [(first, source), (second, first)] {
            t.barrier();
            *t.script.borrow_mut() = Script { runs: false, copies: vec![(to, from, BYTES as u64)] };
            (t.builder.copy)(1, t.list as usize, to, from, 0);
        }
        t.barrier();
        t.finish();
        for (n, at) in wrong.iter_mut().zip([source, first, second]) {
            *n += usize::from(t.w.words(at, BYTES / 4) != words);
        }
    }
    assert_eq!(wrong, [0; 3], "of 20: what the title wrote, its copy, the copy's");
}

/// Three loose heaps of triangles, 40 instances of them; the second heap has
/// other triangles for each `round`, and as many.
fn heaps(at: u64, round: u64) -> Scene {
    let mut s = Scene::new(at);
    for (k, n) in [(0u64, 300), (1, 500), (2, 60)] {
        let mut rng = Rng(100 + k + if k == 1 { 10 * round } else { 0 });
        let leaves: Vec<Leaf> = (0..n)
            .map(|_| {
                let a = add([0.0, 3.0, 0.0], rng.unit(), rng.within(0.1, 3.0));
                let (b, c) = (add(a, rng.unit(), 0.9), add(a, rng.unit(), 0.9));
                Leaf::Pair([a, b, c, add(b, rng.unit(), 0.9)])
            })
            .collect();
        s.model(&leaves, Halves::Lowest);
    }
    let mut rng = Rng(7);
    let on: Vec<Instance> = (0..40)
        .map(|k| {
            let at = [rng.within(-20.0, 20.0), 0.0, rng.within(-20.0, 20.0)];
            let to_world = placed(rng.within(0.0, 6.0), rng.within(-0.4, 0.4), [rng.within(0.7, 1.5); 3], at);
            Instance { model: k % 3, to_world, mask: 0xFF, index: k as u16, part: Part::Whole }
        })
        .collect();
    s.top(&on, Halves::None);
    s
}

/// A bottom level is built again between two dispatches, without the top
/// level it is in: the second walk reads the nodes as they are, to the bit
/// as without queries, whether they are in one list or in two, in whatever
/// order those were recorded, and however the program is dispatched. Built
/// with the top level again, a query answers for the new triangles.
#[test]
fn a_tree_built_again_between_two_walks() {
    let name = "a_tree_built_again_between_two_walks";
    let Some(mut t) = Title::new(name, 16 << 20, &[Kind::Plain]) else { return };
    let r = super::rays().expect("the switch");
    let (old, old_copy) = t.scene(1 << 20, |at| heaps(at, 0));
    // The same place, so the same addresses.
    let new = heaps(old.at, 1);
    let new_copy = t.w.block(new.words.len() * 4);
    t.w.write(new_copy, &new.words);
    let bases = |s: &Scene| s.models.iter().map(|m| m.base).chain([s.tops[0].base]).collect::<Vec<_>>();
    assert!(bases(&old) == bases(&new) && old.words != new.words);
    let of = cases::rays(count(), 20.0, 23);
    let rays = t.put_rays(&of);
    let start = |s: &Scene| Start { tops: [(s.tops[0].base, s.tops[0].root); 2], flags: EVERY, walks: 1 };
    let start = start(&old);
    let (was, is) = (Places::new(&old), Places::new(&new));
    let answered = |places: &Places, found: &[Vec<Found>], what: &str| {
        for g in &found[1..] {
            let d = places.compare(rays.of, EVERY, |_| 0, &found[OFF], g);
            assert!(Same::Hits.holds(&d, places, rays.of, |_| 0, &found[OFF], g), "{what}: {d:?}");
            assert!(steps(g) < 0.5 * steps(&found[OFF]), "{what}: a query answers");
        }
    };
    let read = |found: &[Vec<Found>], what: &str| {
        assert!(found[1..].iter().all(|g| *g == found[OFF]), "{what}: not as without queries");
    };
    for (v, how) in [(1, How::Groups), (2, How::Groups), (3, How::Groups), (1, How::Threads), (1, How::Record)] {
        println!("{} {how:?}", VARIANTS[v].0);
        let both = |t: &mut Title| [OFF, v].into_iter().for_each(|v| t.walk_as(how, (Kind::Plain, v), &rays, start));
        // One list: before, built again without its top level, with it.
        t.blank(&old);
        t.build(&old, old_copy, &[0, 1, 2], &[0], true);
        both(&mut t);
        t.build(&new, new_copy, &[1], &[], true);
        both(&mut t);
        t.build(&new, new_copy, &[], &[0], true);
        both(&mut t);
        t.build(&old, old_copy, &[1], &[0], true);
        both(&mut t);
        let found = t.finish();
        answered(&was, &found[0..2], "before");
        read(&found[2..4], "a bottom level alone built again");
        assert!(found[2] != found[0], "other triangles");
        answered(&is, &found[4..6], "with its top level");
        answered(&was, &found[6..8], "both in one call");

        // Two lists: the walks recorded first, or the build; the build is
        // run first, or the walks.
        for (walks_first, build_runs_first) in [(true, true), (false, true), (true, false), (false, false)] {
            t.build(&old, old_copy, &[1], &[0], true);
            t.finish();
            assert!(valid(r, old.tops[0].base));
            let (walks, build);
            if walks_first {
                both(&mut t);
                walks = t.close();
                t.build(&new, new_copy, &[1], &[], true);
                build = t.close();
            } else {
                t.build(&new, new_copy, &[1], &[], true);
                build = t.close();
                both(&mut t);
                walks = t.close();
            }
            let found = if build_runs_first { t.run(&[build, walks]) } else { t.run(&[walks, build]) };
            let what = format!("two lists, walks recorded first {walks_first}, the build run first {build_runs_first}");
            if build_runs_first {
                read(&found, &what);
            } else {
                answered(&was, &found, &what);
            }
            assert!(!valid(r, old.tops[0].base), "{what}: the top level stands again");
        }
    }
}

/// Lists of one thread's that are at the GPU together, with their results.
const LISTS: usize = 3;
const SETS: usize = 2;

struct Sent {
    /// Its place and round, and the variant of its second walk.
    of: (usize, usize, usize),
    walks: Vec<Walk>,
    runs: usize,
}

/// One of the threads of `threads_build_and_walk_at_once`; the walks that
/// ran with a query, and those of them it answered.
fn busy(name: &str, thread: usize, frames: usize) -> [usize; 2] {
    let headers = frames * LISTS * 2 * 256;
    let mut t = Title::new(name, (24 << 20) + headers, &[Kind::Plain]).expect("the bridge");
    let mut rng = Rng(900 + thread as u64);
    let mut below = |n: usize| (rng.within(0.0, n as f32) as usize).min(n - 1);
    // Two places, and the trees each may hold by turns.
    let scenes: [Vec<(Scene, u64)>; 2] = std::array::from_fn(|place| {
        let first = t.scene(1 << 20, |at| heaps(at, 10 * place as u64));
        let at = first.0.at;
        t.blank(&first.0);
        let more = (1..3).map(|round| {
            let s = heaps(at, 10 * place as u64 + round);
            let copy = t.w.block(s.words.len() * 4);
            t.w.write(copy, &s.words);
            (s, copy)
        });
        let more: Vec<_> = more.collect();
        std::iter::once(first).chain(more).collect()
    });
    let places: Vec<Vec<Places>> = scenes.iter().map(|of| of.iter().map(|(s, _)| Places::new(s)).collect()).collect();
    let of = cases::rays(512, 20.0, 31 + thread as u64);
    let rays = t.put_rays(&of);
    // A list and an allocator for each that is at the GPU.
    let first = (t.allocator, t.list);
    let sets: Vec<Vec<_>> = (0..SETS)
        .map(|_| {
            let one = |_| {
                let (mut allocator, mut list) = (NULL, NULL);
                assert_eq!(crate::list::create_allocator(NULL, 0, &crate::list::ALLOCATOR_IIDS[0], &mut allocator), S_OK);
                assert_eq!(crate::list::create_list(NULL, 0, 0, allocator, NULL, &crate::list::LIST_IIDS[1], &mut list), S_OK);
                assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 9 * 8)(list), S_OK);
                t.ours.extend([list, allocator]);
                (allocator, list, [(); 2].map(|()| t.w.block(of.len() * 32)))
            };
            (0..LISTS).map(one).collect()
        })
        .collect();
    let mut sent: Vec<Option<(u64, Vec<Sent>)>> = (0..SETS).map(|_| None).collect();
    let mut answered = [0; 2];
    for frame in 0..frames + SETS {
        let set = frame % SETS;
        if let Some((token, lists)) = sent[set].take() {
            let until = std::time::Instant::now() + Duration::from_secs(20);
            while !queue::token_finished(token) {
                assert!(std::time::Instant::now() < until, "the GPU did not finish");
                queue::run_ready();
                std::thread::sleep(Duration::from_micros(200));
            }
            assert_eq!(t.w.m.errors(), 0, "a command buffer ended in an error");
            for l in lists.iter().filter(|l| l.runs > 0) {
                let (place, round, v) = l.of;
                let [off, g] = [0, 1].map(|k| t.w.words(l.walks[k].out, 8 * l.walks[k].rays).as_chunks::<8>().0.to_vec());
                let places = &places[place][round];
                let d = places.compare(rays.of, EVERY, |_| 0, &off, &g);
                assert!(Same::Hits.holds(&d, places, rays.of, |_| 0, &off, &g), "thread {thread}, frame {frame}, {}: {d:?}", VARIANTS[v].0);
                answered[0] += 1;
                answered[1] += usize::from(steps(&g) < 0.6 * steps(&off));
            }
        }
        if frame >= frames {
            continue;
        }
        let mut lists = Vec::new();
        for (allocator, list, outs) in &sets[set] {
            (t.allocator, t.list, t.outs) = (*allocator, *list, outs.to_vec());
            assert_eq!(slot::<extern "system" fn(This, This, This) -> i32>(t.list, 10 * 8)(t.list, t.allocator, NULL), S_OK);
            t.heap(0);
            // Whole in itself, whatever ran before it.
            let of = (below(2), below(3), 1 + below(VARIANTS.len() - 1));
            let (s, copy) = &scenes[of.0][of.1];
            if below(2) == 0 {
                t.build(s, *copy, &[0, 1, 2], &[0], true);
            } else {
                t.build(s, *copy, &[1], &[], true);
                t.build(s, *copy, &[2, 0], &[], true);
                t.build(s, *copy, &[], &[0], true);
            }
            let start = Start { tops: [(s.tops[0].base, s.tops[0].root); 2], flags: EVERY, walks: 1 };
            t.walk((Kind::Plain, OFF), &rays, start);
            t.walk((Kind::Plain, of.2), &rays, start);
            assert_eq!(slot::<extern "system" fn(This) -> i32>(t.list, 9 * 8)(t.list), S_OK);
            lists.push(Sent { of, walks: std::mem::take(&mut t.recorded), runs: [0, 1, 1, 1, 1, 1, 1, 2][below(8)] });
        }
        // In any order, on two queues.
        let mut order: Vec<usize> = lists.iter().enumerate().flat_map(|(i, l)| vec![i; l.runs]).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, below(i + 1));
        }
        for i in order {
            queue::execute((0x1000 * (2 * thread + 1 + below(2))) as This, &[sets[set][i].1]);
        }
        queue::flush_submits();
        sent[set] = Some((queue::pending_token(), lists));
        // Memory goes while the GPU is at it; what stood there is forgotten.
        if below(16) == 0 {
            super::unmapped(scenes[below(2)][0].0.at, 1 << 16);
        }
        if thread == 0 {
            crate::rays::frame();
        }
    }
    (t.allocator, t.list) = first;
    answered
}

/// As a title with several queues: threads record lists at once, which run
/// in another order than they were recorded in, once, twice or never, some
/// frames at the GPU together, while memory goes. Every list builds other
/// trees over the last ones and walks them, with queries and without.
/// `FRAMES` says how many frames (2000 were run).
#[test]
fn threads_build_and_walk_at_once() {
    let name = "threads_build_and_walk_at_once";
    if bridge(name).is_none() {
        return;
    }
    let frames = std::env::var("FRAMES").map_or(60, |n| n.parse().expect("a number of frames"));
    let all = std::thread::scope(|s| {
        let threads: Vec<_> = (0..4).map(|k| s.spawn(move || busy(name, k, frames))).collect();
        threads.into_iter().map(|t| t.join().expect("a thread")).fold([0; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
    });
    println!("{} of {} walks answered by queries; {}", all[1], all[0], super::counts().line());
    assert!(all[1] * 2 > all[0], "{all:?}");
}
