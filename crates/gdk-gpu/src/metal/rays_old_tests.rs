//! Trees that the GPU has written through another buffer over their memory,
//! or that were only half there when they were read, and triangles outside
//! their tree's root box.

use super::*;

/// How a tree is written through its span.
#[derive(Clone, Copy, Debug)]
enum By {
    Copy,
    Compute,
}

/// A tree's place over two wraps with a span over both, and memory to write
/// models there from.
struct Spanned {
    w: World,
    at: u64,
    span: memory::Place,
    models: [Model; 2],
    from: [SharedBuffer; 2],
    args: SharedBuffer,
    /// Memory that nothing else uses.
    traffic: SharedBuffer,
}

const TRAFFIC: usize = 32 << 20;

/// The model with its box nodes before its triangles.
fn boxes_first(m: &Model, nodes: usize) -> Model {
    let boxes = m.words.len() - 32 - nodes * 16;
    let to = |p: u32| {
        let at = (p & LEAF_POINTER) as usize >> 3;
        let new = if p & 4 != 0 { at - nodes } else { at + boxes / 16 };
        p & !(LEAF_POINTER & !7) | (new as u32) << 3
    };
    let mut words = m.words[..32].to_vec();
    words[12] = to(words[12]);
    for b in m.words[32 + nodes * 16..].chunks(32) {
        words.extend(b[..4].iter().map(|&p| if p == NONE { p } else { to(p) }));
        words.extend(&b[4..]);
    }
    words.extend(&m.words[32..32 + nodes * 16]);
    Model { words, root: to(m.root), ..m.clone() }
}

impl Spanned {
    fn new(m: &'static Metal, swap: bool) -> Spanned {
        const NODES: usize = 3000;
        let mut rng = Rng(77);
        let mut w = World::new(m, 16 << 20);
        let models = [0, 1].map(|_| {
            let of = model(&mut rng, NODES, false);
            if swap { boxes_first(&of, NODES) } else { of }
        });
        let len = models.iter().map(|m| m.words.len()).max().unwrap();
        // Over the first wrap's end.
        w.used = (1 << 16) - 4096;
        let at = w.room(len);
        let from = models.each_ref().map(|of| {
            let b = m.new_buffer((len * 4).next_multiple_of(1 << 16)).expect("a buffer");
            // SAFETY: a new shared buffer.
            unsafe { std::slice::from_raw_parts_mut(b.cpu as *mut u32, of.words.len()) }.copy_from_slice(&of.words);
            b
        });
        let span = memory::translate(at, len as u64 * 4).expect("a span");
        assert!(memory::doubled_in(at, 1) && span.left >= len * 4);
        let [args, traffic] = [1 << 16, 2 * TRAFFIC].map(|n| m.new_buffer(n).expect("a buffer"));
        Spanned { w, at, span, models, from, args, traffic }
    }

    fn ask(&self, k: usize) -> Ask {
        Ask::Bottom { dest: self.at, triangles: self.models[k].triangles }
    }

    /// Model `k`'s words at the tree's place, by the GPU through the span.
    fn put(&self, s: &mut Stream, k: usize, by: By) {
        let (from, words) = (self.from[k], self.models[k].words.len());
        match by {
            By::Copy => s.copy((from.handle, 0), (self.span.handle, self.span.offset), words as u64 * 4),
            By::Compute => {
                let two = |x: u64| [x as u32, (x >> 32) as u32];
                let args = [two(from.gpu), two(self.span.gpu), [0; 2], [0; 2], [0; 2], [0; 2]].concat();
                // SAFETY: ours; the GPU is done with what was there.
                unsafe { std::ptr::copy_nonoverlapping(args.as_ptr(), self.args.cpu as *mut u32, args.len()) };
                s.ray_kernels((self.args.handle, 0), (0, 0), &[beside(Kernel::Put, words as u32)]);
            }
        }
        s.barrier();
    }

    fn traffic(&self, s: &mut Stream, bytes: u64) {
        if bytes != 0 {
            s.copy((self.traffic.handle, 0), (self.traffic.handle, TRAFFIC as u64), bytes);
            s.barrier();
        }
    }

    /// What the last build, of this tree alone, was given: triangles whose
    /// corners are not model `k`'s, and whether there were as many as it has.
    fn wrong(&self, r: &Rays, k: usize) -> (usize, bool) {
        let s = r.state();
        let b = &s.bottoms[&self.at];
        let live = b.live.as_ref().unwrap();
        let count = r.rec_word(b.rec, std::mem::offset_of!(Rec, count));
        let n = count.min(live.most) as usize;
        let room = BatchRoom::of(1, live.most);
        let work = s.work.as_ref().unwrap().0;
        // SAFETY: shared memory that the GPU is done with.
        let (corners, leaves) = unsafe {
            (
                std::slice::from_raw_parts((work.cpu + room.corners as usize) as *const u32, n * 9),
                std::slice::from_raw_parts((r.data.cpu + live.leaves as usize) as *const u32, n),
            )
        };
        let words = &self.models[k].words;
        let same = |i: usize| {
            let p = leaves[i];
            let node = words.get(((p & LEAF_POINTER) >> 3) as usize * 16..).unwrap_or_default();
            node.len() >= 16 && (0..9).all(|c| corners[9 * i + c] == node[3 * CORNERS[(p & 3) as usize][c / 3] + c % 3])
        };
        ((0..n).filter(|&i| !same(i)).count(), count == self.models[k].triangles)
    }

    /// `rounds` builds, each right after the tree was written through the span
    /// and `between` bytes more elsewhere; those read wrong.
    fn builds(&self, r: &Rays, by: By, between: u64, rounds: usize) -> usize {
        let mut wrong = 0;
        for round in 0..rounds {
            let (old, new) = (round % 2, (round + 1) % 2);
            self.w.write(self.at, &self.models[old].words);
            self.w.build(r, &[self.ask(old)]);
            let (mut s, mut keep) = (Stream::default(), Vec::new());
            // The older tree is in the caches at the wraps' addresses.
            r.record(&mut s, &mut keep, self.w.tables(), &[self.ask(old)]);
            self.put(&mut s, new, by);
            self.traffic(&mut s, between);
            r.record(&mut s, &mut keep, self.w.tables(), &[self.ask(new)]);
            self.w.run(&mut s);
            wrong += usize::from(self.wrong(r, new) != (0, true));
            drop(keep);
            r.frame();
        }
        wrong
    }
}

impl Drop for Spanned {
    fn drop(&mut self) {
        for b in [self.from[0], self.from[1], self.args, self.traffic] {
            memory::bury(b.handle);
        }
    }
}

const ROOM: Limits = Limits { data: 32 << 20, ..SMALL };

fn with(m: &'static Metal, limits: Limits, set: impl FnOnce(&mut Rays)) -> Rays {
    let mut r = small(m, limits);
    set(&mut r);
    r
}

/// The title's builder may write through another buffer than the kernels
/// read. Without the caches pushed out all of these were the older tree. (In
/// a command buffer of its own the push held beside other work on the GPU too:
/// [`FLUSH`].)
#[test]
fn a_tree_written_through_another_buffer_is_read_as_written() {
    let Some(m) = bridge("a_tree_written_through_another_buffer_is_read_as_written") else { return };
    let r = small(m, ROOM);
    let t = Spanned::new(m, false);
    for by in [By::Copy, By::Compute] {
        let flushes = r.counts().old.flushes;
        assert_eq!(t.builds(&r, by, 0, 40), 0, "{by:?}");
        let c = r.counts();
        assert_eq!((c.old.flushes - flushes, c.bottoms_invalid), (120, 0), "{c:?}");
        // To compare with: not a rule, but what the GPU does.
        let without = with(m, ROOM, |r| (r.flush, r.root_box) = (false, false));
        println!("{by:?}: read wrong without it {} of 40", t.builds(&without, by, 0, 40));
        assert_eq!(without.counts().old.flushes, 0);
    }
}

/// The same with as much written between that part of the tree is in memory
/// by then, box nodes or triangles first.
#[test]
fn a_tree_half_in_the_caches_is_read_as_written() {
    let Some(m) = bridge("a_tree_half_in_the_caches_is_read_as_written") else { return };
    let r = small(m, ROOM);
    let without = with(m, ROOM, |r| (r.flush, r.root_box) = (false, false));
    for swap in [false, true] {
        let t = Spanned::new(m, swap);
        for kib in [3328, 3584, 3840, 4096, 4224] {
            assert_eq!(t.builds(&r, By::Copy, kib << 10, 8), 0, "{kib} KiB between, box nodes first: {swap}");
            println!("{kib} KiB between, box nodes first {swap}: read wrong without it {} of 8", t.builds(&without, By::Copy, kib << 10, 8));
        }
    }
    assert_eq!(r.counts().bottoms_invalid, 0);
}

/// Words of `m` whose triangle nodes `of` have the corner that every type of
/// triangle has at `to`, and how many triangles they are.
fn strayed(m: &Model, of: std::ops::Range<usize>, to: f32) -> (Vec<u32>, u32) {
    let (mut words, mut n) = (m.words.clone(), 0);
    let nodes: Vec<usize> = (32..words.len()).step_by(16).filter(|&at| words[at + 15] == 0x0909).collect();
    for &at in &nodes[of] {
        words[at + 6..at + 9].fill(to.to_bits());
        n += 1 + u32::from(pairs_at(m, at));
    }
    (words, n)
}

/// Whether the triangle node at word `at` is pointed to as two triangles.
fn pairs_at(m: &Model, at: usize) -> bool {
    let p = (at as u32 * 4) >> 3;
    let boxes = m.words.len() - 32;
    let named = |ty: u32| (32..32 + boxes).step_by(16).filter(|&n| m.words[n + 15] != 0x0909).any(|n| m.words[n..n + 4].iter().any(|&c| c != NONE && c & LEAF_POINTER == p | ty));
    named(0) && m.words[at + 12] & 0x80 != 0
}

/// A triangle with a corner far outside its tree's root box is left out and
/// counted; everything else is hit as before. (The walk itself meets it only
/// inside its leaf's box; to Metal it would be a box over all between.)
#[test]
fn a_triangle_outside_its_trees_root_box_is_left_out() {
    let Some(m) = bridge("a_triangle_outside_its_trees_root_box_is_left_out") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(91);
    let mut w = World::new(m, 2 << 20);
    for halves in [false, true] {
        let of = model(&mut rng, 700, halves);
        let at = w.put(&of.words);
        let on: Vec<_> = (0..6).map(|i| Instance::of(&of, at, placed(&mut rng, 5.0), i)).collect();
        let top_at = w.put(&top(&on, &mut rng));
        let asks = [Ask::Bottom { dest: at, triangles: of.triangles }, Ask::Top { dest: top_at, instances: 6 }];
        let to = rays(&mut rng, 2000, 5.0);
        for far in [30f32, 1e4, 1e20] {
            let before = r.counts().old;
            let (words, n) = strayed(&of, 5..7, far);
            w.write(at, &words);
            w.build(&r, &asks);
            let c = r.counts();
            let old = c.old.since(&before);
            assert!(valid(&r, top_at) && c.bottoms_invalid == 0, "{c:?}");
            assert_eq!(old.outside, [[n, 1], [0, 0]], "{halves} {far}");
            assert!(f32::from_bits(old.farthest[0]) >= far && old.no_box == 0, "{old:?}");
            // As a walk of the tree without it.
            let (gone, _) = strayed(&of, 5..7, f32::NAN);
            w.write(at, &gone);
            w.same(&r, top_at, &to, &w.walks(top_at, &to));
            w.write(at, &words);
        }
        // Not to be held against the box: nothing is left out.
        let without = with(m, SMALL, |r| r.root_box = false);
        w.build(&without, &asks);
        assert_eq!(without.counts().old.outside, [[0; 2]; 2]);
    }
    let (frames, old) = r.window();
    assert_eq!((frames, old.outside), (0, r.counts().old.outside));
    assert!(old.farthest[0] != 0 && r.window().1 == Old { farthest: [0; 2], ..Default::default() }, "each window has its own");
    println!("{}", old.line());
}

/// A child of the root that no walk enters, its box NaN or the wrong way
/// round, adds nothing to the root's box and takes nothing from it; a root
/// with no other is counted, and everything under it stays.
#[test]
fn a_root_box_that_is_none_takes_no_triangle_away() {
    let Some(m) = bridge("a_root_box_that_is_none_takes_no_triangle_away") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(92);
    let mut w = World::new(m, 1 << 20);
    let of = model(&mut rng, 300, false);
    let at = w.put(&of.words);
    let ask = Ask::Bottom { dest: at, triangles: of.triangles };
    let root = (of.root as usize >> 3) * 16;
    let outside = |r: &Rays, of: &[u32]| {
        let before = r.counts();
        w.write(at, of);
        w.build(r, &[ask]);
        let now = r.counts();
        let old = now.old.since(&before.old);
        (now.bottoms - before.bottoms, old.outside[0], old.no_box)
    };
    assert_eq!(outside(&r, &of.words), (1, [0, 0], 0));
    let slots: Vec<usize> = (0..4).filter(|&k| of.words[root + k] != NONE).collect();
    assert_eq!(slots.len(), 4);
    let nan = f32::NAN.to_bits();
    for flip in [false, true] {
        let mut words = of.words.clone();
        for (i, &k) in slots.iter().enumerate() {
            let its = &mut words[root + 4 + 6 * k..][..6];
            if flip { its.rotate_left(3) } else { its[i % 6] = nan }
        }
        assert_eq!(outside(&r, &words), (1, [0, 0], 1), "no child is entered ({flip})");
    }
    // Endless boxes hold everything.
    let mut words = of.words.clone();
    for k in slots {
        words[root + 4 + 6 * k..][..3].fill(f32::NEG_INFINITY.to_bits());
        words[root + 7 + 6 * k..][..3].fill(f32::INFINITY.to_bits());
    }
    assert_eq!(outside(&r, &words), (1, [0, 0], 0));
    // All in one plane, and in one point.
    for keep in [1, 0] {
        let mut words = of.words.clone();
        for n in (32..words.len()).step_by(16) {
            if words[n + 15] == 0x0909 {
                (0..12).filter(|c| c % 3 >= keep).for_each(|c| words[n + c] = 7.7f32.to_bits());
            }
        }
        for k in 0..4 {
            (0..6).filter(|c| c % 3 >= keep).for_each(|c| words[root + 4 + 6 * k + c] = 7.7f32.to_bits());
        }
        // Type 2 and 3 have a corner over the flags, which stays as it was.
        let fifth = (32..words.len()).step_by(16).any(|n| words[n + 15] == 0x0909 && words[n + 12] & 0x80 == 0);
        let (valid, [_, trees], none) = outside(&r, &words);
        assert!(none == 0 && (fifth || trees == 0) && valid <= 1, "flat in {} axes", 3 - keep);
    }
}

/// A tree of which half was another's when it was read is refused, with the
/// top level that names it, and both are built again once the work of then is
/// done, whoever builds what.
#[test]
fn a_tree_read_half_old_is_built_again_and_right() {
    let Some(m) = bridge("a_tree_read_half_old_is_built_again_and_right") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(93);
    let mut w = World::new(m, 2 << 20);
    let of = model(&mut rng, 700, false);
    let at = w.put(&of.words);
    let on: Vec<_> = (0..6).map(|i| Instance::of(&of, at, placed(&mut rng, 5.0), i)).collect();
    let top_at = w.put(&top(&on, &mut rng));
    let asks = [Ask::Bottom { dest: at, triangles: of.triangles }, Ask::Top { dest: top_at, instances: 6 }];
    let to = rays(&mut rng, 2000, 5.0);
    let want = w.walks(top_at, &to);
    let bit = WHY.iter().position(|x| *x == "outside its root box").unwrap();
    // As another tree's: a model three times as large.
    let (torn, n) = strayed(&of, 100..400, 6.5);
    w.write(at, &torn);
    w.build(&r, &asks);
    let c = r.counts();
    assert!(!valid(&r, top_at));
    assert_eq!((c.bottoms_not[bit], c.tops_not[bit], c.old.outside), (1, 1, [[n, 1], [0, 0]]), "{c:?}");
    // The rest of it gets there; no one asks for it again.
    w.write(at, &of.words);
    let mut frames = 0;
    while !valid(&r, top_at) {
        frames += 1;
        assert!(frames < 10, "{:?}", r.counts());
        r.frame();
        w.build(&r, &[]);
    }
    println!("right after {frames} frames");
    w.same(&r, top_at, &to, &want);
    assert_eq!(r.counts().old.again, [1, 1]);

    // One of which that is the truth is taken as it is the second time, and
    // while the title goes on building it.
    let r = small(m, SMALL);
    w.write(at, &torn);
    for frame in 0..12 {
        w.build(&r, &asks);
        r.frame();
        assert!(frame < 2 || valid(&r, top_at), "{frame}: {:?}", r.counts());
    }
    let c = r.counts();
    assert!(c.bottoms_invalid <= 2 && c.old.again[1] == 0, "{c:?}");
    // Built once and left alone.
    let r = small(m, SMALL);
    w.build(&r, &asks);
    for _ in 0..10 {
        r.frame();
        w.build(&r, &[]);
    }
    let c = r.counts();
    assert!(valid(&r, top_at) && c.old.again == [1, 0] && c.bottoms_invalid == 1, "{c:?}");
}

/// Of a tree of a few triangles a few are much: it is not taken for whole
/// without them.
#[test]
fn a_small_tree_read_half_old_is_built_again_too() {
    let Some(m) = bridge("a_small_tree_read_half_old_is_built_again_too") else { return };
    let mut rng = Rng(96);
    let mut w = World::new(m, 2 << 20);
    for nodes in [2, 2, 2, 2, 3, 4, 6, 9] {
        let r = small(m, SMALL);
        let of = model(&mut rng, nodes, false);
        let at = w.put(&of.words);
        let on: Vec<_> = (0..40).map(|i| Instance::of(&of, at, placed(&mut rng, 2.0), i)).collect();
        let top_at = w.put(&top(&on, &mut rng));
        let asks = [Ask::Bottom { dest: at, triangles: of.triangles }, Ask::Top { dest: top_at, instances: 40 }];
        let to = rays(&mut rng, 1000, 2.0);
        let (torn, n) = strayed(&of, 0..nodes.div_ceil(2), 1e3);
        w.write(at, &torn);
        w.build(&r, &asks);
        let c = r.counts();
        assert_eq!((c.old.outside[0], c.bottoms_invalid, valid(&r, top_at)), ([n, 1], 1, false), "{nodes} nodes: {c:?}");
        w.write(at, &of.words);
        for _ in 0..8 {
            r.frame();
            w.build(&r, &[]);
        }
        assert!(valid(&r, top_at) && r.counts().old.again == [1, 1], "{nodes} nodes: {:?}", r.counts());
        w.same(&r, top_at, &to, &w.walks(top_at, &to));
    }
}

/// Another tree is built where one was read half old, and is read half old
/// too: it is refused as the first. Where the first had such triangles of its
/// own, the other is taken for as good at first, and is right soon after.
#[test]
fn another_tree_in_the_same_place_is_not_taken_for_the_first() {
    let Some(m) = bridge("another_tree_in_the_same_place_is_not_taken_for_the_first") else { return };
    let mut rng = Rng(99);
    let mut w = World::new(m, 2 << 20);
    let of = [700, 690].map(|n| model(&mut rng, n, false));
    let at = w.put(&of[0].words);
    let to = rays(&mut rng, 2000, 5.0);
    let tops = of.each_ref().map(|of| {
        let on: Vec<_> = (0..6).map(|i| Instance::of(of, at, placed(&mut rng, 5.0), i)).collect();
        let words = top(&on, &mut rng);
        (w.put(&words), words)
    });
    let top_at = tops[0].0;
    let torn = of.each_ref().map(|of| strayed(of, 100..400, 6.5).0);
    let asks = |k: usize| [Ask::Bottom { dest: at, triangles: of[k].triangles }, Ask::Top { dest: top_at, instances: 6 }];
    for own in [false, true] {
        let r = small(m, SMALL);
        w.write(top_at, &tops[0].1);
        w.write(at, &torn[0]);
        w.build(&r, &asks(0));
        assert!(!valid(&r, top_at));
        if !own {
            w.write(at, &of[0].words);
        }
        idle(&w, &r, 8);
        assert!(valid(&r, top_at) && r.counts().old.again == [1, u32::from(!own)], "{:?}", r.counts());
        w.write(top_at, &tops[1].1);
        w.write(at, &torn[1]);
        w.build(&r, &asks(1));
        assert_eq!(valid(&r, top_at), own, "{:?}", r.counts());
        w.write(at, &of[1].words);
        let mut frames = 0;
        while r.counts().old.again[1] != 1 + u32::from(!own) || !valid(&r, top_at) {
            frames += 1;
            assert!(frames <= if own { 2 * SEEK_AGAIN as usize + 10 } else { 8 }, "{own}: {:?}", r.counts());
            idle(&w, &r, 1);
        }
        println!("own triangles outside: {own}, right after {frames} frames");
        w.same(&r, top_at, &to, &w.walks(top_at, &to));
        let again = r.counts().old.again;
        idle(&w, &r, 3 * SEEK_AGAIN as usize);
        assert_eq!((r.counts().old.again, r.state().wanting), (again, false));
    }
}

/// `n` frames without an ask of the title's.
fn idle(w: &World, r: &Rays, n: usize) {
    for _ in 0..n {
        r.frame();
        w.build(r, &[]);
    }
}

/// Frames until a tree refused is due to be built again by the next recording.
fn until_due(r: &Rays) {
    let until = std::time::Instant::now() + Duration::from_secs(10);
    // What other tests submitted has to be done too.
    while r.state().again.is_empty() {
        assert!(std::time::Instant::now() < until, "never due");
        r.frame();
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// While a tree waits to be built again by us its memory goes, or another is
/// built over it: it is forgotten, and not built again.
#[test]
fn a_tree_that_waits_to_be_built_again_can_be_forgotten() {
    let Some(m) = bridge("a_tree_that_waits_to_be_built_again_can_be_forgotten") else { return };
    let mut rng = Rng(97);
    let mut w = World::new(m, 2 << 20);
    let [of, small_one] = [700, 40].map(|n| model(&mut rng, n, false));
    let at = w.put(&of.words);
    let (torn, _) = strayed(&of, 100..400, 6.5);
    let ask = Ask::Bottom { dest: at, triangles: of.triangles };
    for over in [false, true] {
        let r = small(m, SMALL);
        w.write(at, &torn);
        w.build(&r, &[ask]);
        until_due(&r);
        let more = if over {
            // Over its second half.
            let dest = at + (of.words.len() as u64 * 2).next_multiple_of(256);
            w.write(dest, &small_one.words);
            vec![Ask::Bottom { dest, triangles: small_one.triangles }]
        } else {
            r.unmapped(at, 1 << 12);
            Vec::new()
        };
        w.build(&r, &more);
        let c = r.counts();
        assert_eq!((r.known(at), c.forgotten, c.standing), (None, 1, more.len() as u32), "{over}: {c:?}");
        assert_eq!((c.old.again, c.bottoms_invalid), ([0, 0], 1), "{over}: {c:?}");
        idle(&w, &r, 6);
        assert_eq!((r.known(at), r.counts().old.again), (None, [0, 0]));
    }
}

/// The recording that was to build a tree again never runs: another does.
#[test]
fn a_rebuild_that_never_ran_is_asked_for_again() {
    let Some(m) = bridge("a_rebuild_that_never_ran_is_asked_for_again") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(98);
    let mut w = World::new(m, 2 << 20);
    let of = model(&mut rng, 700, false);
    let at = w.put(&of.words);
    let on: Vec<_> = (0..6).map(|i| Instance::of(&of, at, placed(&mut rng, 5.0), i)).collect();
    let top_at = w.put(&top(&on, &mut rng));
    let asks = [Ask::Bottom { dest: at, triangles: of.triangles }, Ask::Top { dest: top_at, instances: 6 }];
    w.write(at, &strayed(&of, 100..400, 6.5).0);
    w.build(&r, &asks);
    w.write(at, &of.words);
    until_due(&r);
    // No recording for a while, and then one that is dropped.
    (0..5).for_each(|_| r.frame());
    drop(w.list(&r, &[]));
    assert!(r.state().again.is_empty());
    let mut frames = 0;
    while !valid(&r, top_at) {
        frames += 1;
        assert!(frames <= SEEK_AGAIN as usize + 10, "{:?}", r.counts());
        r.frame();
        // The title builds its top level each frame.
        w.build(&r, &asks[1..]);
    }
    println!("right after {frames} frames");
    assert_eq!(r.counts().old.again, [1, 1]);
    // And nothing is looked for once all are right.
    idle(&w, &r, 2 * SEEK_AGAIN as usize);
    assert!(!r.state().wanting && r.counts().old.again == [1, 1]);
}

/// What the looks tell of a tree in memory with a second buffer: nothing
/// where it stays as it was read, and one that has other words under the same
/// root once its work is done is built again; another tree by then is not
/// taken for it.
#[test]
fn looks_tell_a_tree_that_was_read_half_old() {
    let Some(m) = bridge("looks_tell_a_tree_that_was_read_half_old") else { return };
    let r = with(m, ROOM, |r| r.looks = true);
    let mut t = Spanned::new(m, false);
    let mut rng = Rng(94);
    let on: Vec<_> = (0..4).map(|i| Instance::of(&t.models[0], t.at, placed(&mut rng, 5.0), i)).collect();
    let top_at = t.w.put(&top(&on, &mut rng));
    let ask = Ask::Top { dest: top_at, instances: 4 };
    let to = rays(&mut rng, 1000, 10.0);
    let later = |then: &dyn Fn()| {
        let before = r.counts().old;
        let (mut s, mut keep) = (Stream::default(), Vec::new());
        t.w.write(t.at, &t.models[1].words);
        t.put(&mut s, 0, By::Copy);
        r.record(&mut s, &mut keep, t.w.tables(), &[t.ask(0), ask]);
        t.w.run(&mut s);
        then();
        for _ in 0..8 {
            r.frame();
            t.w.build(&r, &[]);
        }
        r.counts().old.since(&before)
    };
    let same = later(&|| ());
    // The top level lies in the same span; the CPU wrote that long before.
    assert_eq!((same.looked, same.before[1], same.later, same.again), ([1, 1], 0, [1, 0, 0], [0, 0]), "{same:?}");
    println!("old before the caches were pushed out: {} of 1", same.before[0]);
    // A triangle is another now, as if it had come late.
    let mut words = t.models[0].words.clone();
    words[32 + 16 * 1000] ^= 1;
    let late = later(&|| t.w.write(t.at, &words));
    assert_eq!((late.later, late.again), ([1, 1, 0], [1, 1]), "{late:?}");
    assert_eq!(r.counts().bottoms_invalid, 0);
    assert!(valid(&r, top_at), "the top level is built again too: {:?}", r.counts());
    t.w.same(&r, top_at, &to, &t.w.walks(top_at, &to));
    let other = later(&|| t.w.write(t.at, &t.models[1].words));
    assert_eq!((other.later, other.again), ([0, 0, 1], [0, 0]), "{other:?}");
    assert!(r.state().looked.is_empty() && r.state().due.is_empty());
    // Nothing of that without the stats.
    let r = with(m, ROOM, |r| r.looks = false);
    t.w.write(t.at, &t.models[0].words);
    t.w.build(&r, &[t.ask(0)]);
    r.frame();
    let s = r.state();
    assert!(s.looked.is_empty() && s.due.is_empty() && s.again.is_empty());
    drop(s);
    assert_eq!((r.counts().old.looked, r.counts().old.doubled), ([0, 0], 1));
}
