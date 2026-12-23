//! Mac: box nodes answered by a Metal ray query (`emit::Options::hw_rays`).
//!
//! A program's walk of a BVH hands nodes to the intersection instruction
//! (`lower::bvh`) and follows the pointers it gets. Where the host has built
//! Metal structures of the same triangles (`crate::rays`), the walk is given
//! a short tree in place of the console's: at the top level's root one
//! instance, whose root gives one triangle, each with the root itself again
//! behind it ("ask me again"), until the query has no more. The program's
//! own instance and triangle nodes are read as ever: its masks, culling and
//! alpha tests, its transform and the distance it keeps are its own. "Ask me
//! again" is the root's pointer with the other box type (`ptr ^ 1`, 4 to 5):
//! the true pointer always starts a walk.
//!
//! Which tests: a compute program of 32 lanes, a test that lies in one
//! natural loop alone, which holds no other ([`plan`]), and whose nodes are
//! read from title memory. The others are translated as without the option,
//! and none of them may come after a loop that is served: they would not
//! know an "ask me again" pointer the program still has.
//!
//! State ([`Made`]) is each lane's own thread memory, changed only where the
//! instruction runs. `w` holds
//!
//! | Bits | |
//! |---|---|
//! | 0-1 | mode: 0 no walk yet, 1 hardware, 2 software, 3 software after hardware |
//! | 2-3 | phase: 1 a nearest hit was asked for, 2 the triangles come in turn, 3 no more |
//! | 4 | the instance handed out reached its root box |
//! | 5 | its triangle was handed out |
//! | 6 | the loop was entered since the last test |
//! | 7 | the program was given a triangle that did not bring its extent down |
//! | 8-15 | the top level's entry in the ray data |
//! | 16-31 | how often the walk has asked the query for a triangle |
//!
//! Where a loop was entered (bit 6, set on the edges into it) a walk may
//! start whatever the mode was, or one go on that left an earlier loop with
//! pointers on its stack: only "ask me again" says so. A triangle handed
//! out counts as accepted when the extent has come down to its distance; the
//! query is then told (or, after a nearest hit, done). Software is right
//! from any node on, since the extent is the program's: an unknown root, a
//! ray with no sound direction, a node not handed out or a walk of too many
//! steps ([`MOST_STEPS`]) go there, with "ask me again" pointers still on
//! the program's stack read as the roots they stand for (mode 3).
//!
//! # Masks
//!
//! A program goes past the instances whose mask byte shares no bit with the
//! ray's. Where that is proven from its code ([`skipped`]) the query has the
//! ray's mask and never finds them; else its mask is all bits, and the
//! program refuses them itself.
//!
//! # Where queries do not pay
//!
//! A program that refuses much of what a query finds (an alpha test, a mask)
//! can be slower with one: every further triangle is a step of the query and a turn
//! of the program's loop, which takes about as long as the whole search for
//! a nearest one, and many of them are refused too. No way of handing them out
//! made up for that (several triangles an answer, the nearest few traced
//! for again, software from the first refusal on: 0.7 to 0.95 of the plain
//! walk's speed). So with [`HwRays::Auto`] a program finds out for itself:
//!
//! * it has each walk twice ([`fork`], [`crate::ir::fork`]), one as here and
//!   one as without the option, and goes to the second at no more cost than
//!   a compare. Within one loop the same choice costs 5 to 8 of 100, for
//!   the state that is looked at in each step and the registers it is in;
//! * it keeps a score in the ray data ([`crate::rays::AT_SCORES`]):
//!   [`Choice`], [`WALK`]. Whole thread groups go one way, so the lanes
//!   of a wave do not wait for each other, and 1 group in [`SAMPLED`] asks
//!   queries whatever the score is, so that it can change again. Only those
//!   write to it. A score is one of [`crate::rays::SCORES`], by the
//!   program's code: two programs that share one choose alike, and lose
//!   time at worst. No other memory is written, but for a few counts beside
//!   it: without [`crate::rays::MARK`] a lane asks and counts nothing;
//! * the host can hold a program back ([`crate::rays::AT_HELD`]): it times
//!   them, and sees what no score does, a query that is slow inside Metal.
//!   Then no group asks, or a few that try.
//!
//! What the score does not see: a program with many values to hold through
//! its walk pays for them at each step of a query. With 96 dwords held, near
//! and coherent rays that take their first hit were slower by a third with
//! one, where rays in all directions were faster by more than twice.
//!
//! What a walk finds is the same either way.

use super::bvh::Ray;
use super::*;
use crate::emit::{EmitInput, HostShader, Options, emit_form};
use crate::structure::skipped::{self, Mask};
use crate::rays::{
    AT_HELD, AT_LIMIT, AT_MARK, AT_SCORES, AT_TALLIES, AT_TOPS, HELD, HwRays, LEAF_PAIR, LEAF_POINTER, MARK,
    RAY_DATA, RAY_TOPS, ROW_BYTES, TALLY, TOP_BYTES, TRIED_MORE, score_of,
};

// Read with one load.
const _: () = assert!(AT_MARK == AT_LIMIT + 4);

/// What stands for the score where the host says something else: this and
/// what it says ([`crate::rays::HELD`] and on).
const TOLD: u32 = 1 << 31;
/// One in so many asks where the host says [`TRIED_MORE`].
const MORE: u32 = 8;

/// The dwords of [`crate::rays::AT_TALLIES`].
#[derive(Clone, Copy)]
enum Tally {
    Walks = 0,
    Given = 1,
    Dropped = 2,
    TooMany = 3,
}

/// No instance, primitive or node.
const NONE: u32 = u32::MAX;

/// How often a walk asks a query for a triangle, at most. Most ask once or a
/// few times. One that meets thousands the program never sees (an instance it
/// refuses for its mask) was 50 times slower than the plain walk.
const MOST_STEPS: u32 = 64;
/// The same of a walk that was given a triangle and kept its extent (bit 7),
/// and where every triangle comes in turn ([`HwRays::All`]). Software starts
/// at the root again: what such a program counted, it would count twice.
const MOST_IN_TURN: u32 = 4096;

/// Nodes of two triangles that are remembered, so that one is given once:
/// the program visits both, and Metal finds the second now and then after
/// others. Where it comes later still, the program has the node twice: no
/// other hit, but a second look (no ray of 2^20 in the tests).
const SEEN: usize = 4;

/// A program's score ([`HwRays::Auto`]): this much for a walk that asks a
/// query, and off it for each triangle it is given after one it refused, as
/// the turns of its loop go: back to the root of the instance it is in, or
/// out of that and through another one's.
///
/// Refusals alone do not tell where a query pays: with 1 in 2 refused it
/// was 1.4 times as fast as the plain walk where the next triangle was
/// often the last, and 0.8 times where several followed. By these weights
/// the mixes of both benchmarks (`emit::rays_tests::metal::speed` and
/// `hardware_walks_of_a_synthetic_city` in gdk-gpu) go the faster way, or
/// come within 7 of 100 of it, but for two: bounced rays of the city, 7 in
/// 8 refused, which a query would serve a fifth faster (with a `WALK` of 6
/// it does, and others lose as much), and the one the module notes name.
const WALK: i32 = 5;
const SAME_INSTANCE: i32 = 2;
const OTHER_INSTANCE: i32 = 6;
/// Off the score for a walk that came to [`MOST_STEPS`] and goes on in
/// software. (Each triangle a query found and the program was not given takes
/// 1 off.)
const TOO_MANY: u32 = 4 * MOST_STEPS;
/// How far a score goes: with every hit taken it turns within 420,000
/// walks, and sooner where many are refused. (Much less, and it turns
/// within one image, as the sky takes all and the trees refuse.)
const MOST_SCORE: u32 = 1 << 14;
/// One thread group in so many asks queries whatever the score is. (With 1
/// in 32 the rays from one eye, half of their hits refused, took 6 of 100
/// longer than the plain walk, with 1 in 128 3.)
const SAMPLED: u32 = 128;

const FORCE_OPAQUE: u32 = 1;
const FORCE_NON_OPAQUE: u32 = 2;

const MODE: u32 = 3;
const PHASE: u32 = 3 << 2;
const NEAREST: u32 = 1 << 2;
const IN_TURN: u32 = 2 << 2;
const NO_MORE: u32 = 3 << 2;
const ENTERED: u32 = 1 << 4;
const TAKEN: u32 = 1 << 5;
const AFRESH: u32 = 1 << 6;
const GIVEN: u32 = 1 << 7;
const ENTRY_SHIFT: u32 = 8;
const ENTRY: u32 = 0xFF;
const STEPS_SHIFT: u32 = 16;

/// The tests a query may answer, and what they share once one is lowered.
#[derive(Clone, Default)]
pub(super) struct Rays {
    sites: Set<Site>,
    /// The headers of their loops.
    headers: Set<usize>,
    /// The masks those hold against an instance's own, as far as proven
    /// ([`skipped`]).
    masks: Map<Site, Mask>,
    /// DXIL blocks of the edges into those.
    entries: Vec<usize>,
    made: Option<Made>,
    choice: Option<Choice>,
}

/// Whether walks ask queries in this lane, made on entry ([`HwRays::Auto`]).
#[derive(Clone, Copy)]
struct Choice {
    /// 1 or 0, as a number.
    on: V,
    /// Whether the lane's walks count for the score.
    counts: V,
    /// The score on entry.
    score: V,
    /// The ray data to write to.
    data: V,
}

/// The query and the lane state, made in the entry block.
#[derive(Clone, Copy)]
struct Made {
    /// The query's handle, and the ray data's.
    q: V,
    data: V,
    /// Mode and phase (the module notes).
    w: V,
    /// The pending triangle: instance (or [`NONE`]), primitive, distance.
    ci: V,
    cp: V,
    ct: V,
    /// The instance handed out, or [`NONE`]; the extent at the last hand-out.
    hi: V,
    he: V,
    /// The triangle handed out, until the next box node: the low dword of its
    /// address with its type, or [`NONE`].
    tk: V,
    /// The last nodes of two triangles handed out of that instance, or
    /// [`NONE`].
    seen: [V; SEEN],
    /// The nearest hit the program refused: instance, and leaf word
    /// ([`NONE`]: all of the instance).
    ri: V,
    rp: V,
    /// The ray's mask.
    im: V,
    /// Not kept: values of one test. The answer's two pointers; whether the
    /// node is tested in software, and as which type.
    a0: V,
    a1: V,
    soft: V,
    ty: V,
    /// The root's pointer and rows of the top level's entry.
    root: V,
    rows: V,
    /// Whether to look for a candidate, after a trace first; the trace's
    /// flags, nearest distance and ray.
    go: V,
    trace: V,
    flags: V,
    tmin: V,
    ray: [V; 6],
    /// The instance just refused before its root, or [`NONE`].
    old: V,
    /// Counts of the two searches: entries looked at, and steps of the walk.
    n: V,
}

/// Whether a box test goes to software, the type it is tested as there, and
/// the answer's first two pointers otherwise.
pub(super) struct Answer {
    pub(super) soft: V,
    pub(super) ty: V,
    pub(super) pointers: [V; 2],
}

/// The node tests of `p` that a query may answer, with their loop's header:
/// those in one natural loop alone that holds no other, and from which no
/// test is reached that is not one of them. `order` is its reverse
/// postorder. None where a cycle has two ways in. The tests in a forked
/// program's copies ([`crate::ir::fork`]) are none: no lane that a query
/// served gets to them.
pub(in crate::emit) fn plan(p: &Program, order: &[usize]) -> Vec<(Site, usize)> {
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let tests: Vec<Site> = order
        .iter()
        .flat_map(|&b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .filter(|&(b, i)| p.forked.is_none_or(|n| b < n) && is_node_test(&p.blocks[b].insts[i]))
        .collect();
    if tests.is_empty() {
        return Vec::new();
    }
    let idom = crate::ir::idoms(&p.blocks, order, &index);
    let dominates = |a: usize, mut b: usize| {
        while index[b] > index[a] {
            b = idom[b];
        }
        a == b
    };
    // The loops: a header and the blocks its back edges are reached from.
    let mut loops: Vec<(usize, Set<usize>)> = Vec::new();
    for &h in order {
        let mut body = Set::default();
        let mut work = Vec::new();
        for &q in p.blocks[h].preds.iter().filter(|&&q| index[q] != usize::MAX) {
            if index[q] < index[h] {
                continue;
            }
            if !dominates(h, q) {
                return Vec::new();
            }
            body.insert(h);
            work.push(q);
        }
        while let Some(b) = work.pop() {
            if body.insert(b) {
                work.extend(p.blocks[b].preds.iter().filter(|&&q| index[q] != usize::MAX));
            }
        }
        if !body.is_empty() {
            loops.push((h, body));
        }
    }
    let mut found: Vec<(Site, usize)> = tests
        .iter()
        .filter_map(|&(b, i)| {
            let mut around = loops.iter().filter(|l| l.1.contains(&b));
            let (h, body) = around.next()?;
            let alone = around.next().is_none()
                && tests.iter().filter(|t| body.contains(&t.0)).count() == 1;
            alone.then_some(((b, i), *h))
        })
        .collect();
    // The blocks a test that is none of them is reached from.
    let mut before: Set<usize> = Set::default();
    let mut work: Vec<usize> = Vec::new();
    work.extend(tests.iter().filter(|t| found.iter().all(|f| f.0 != **t)).map(|t| t.0));
    while let Some(b) = work.pop() {
        if before.insert(b) {
            work.extend(p.blocks[b].preds.iter().filter(|&&q| index[q] != usize::MAX));
        }
    }
    found.retain(|f| !before.contains(&f.0.0));
    found
}

fn is_node_test(inst: &Inst) -> bool {
    matches!(
        inst.name(),
        "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
    )
}

/// The program of `input` with its walks there twice ([`crate::ir::fork`]),
/// one with queries and one as without the option, translated; `None`
/// where that is not asked for or cannot be.
pub(in crate::emit) fn fork(
    input: &EmitInput<'_>,
    options: Options,
) -> Option<HostShader> {
    let (p, native) = (input.p, input.native);
    if options.hw_rays != HwRays::Auto || p.forked.is_some() || !served(native, options.bvh_miss) {
        return None;
    }
    let headers: Vec<usize> = plan(p, &crate::ir::reverse_postorder(&p.blocks)).into_iter().map(|s| s.1).collect();
    if headers.is_empty() {
        return None;
    }
    let f = crate::ir::fork::forked(p, &headers)?;
    let st = crate::structure::structure(&f.p).ok()?;
    let res = crate::resource::track(&f.p, &native.layout, native.stage, Some(&st)).ok()?;
    let mut io = crate::io::raise(&f.p, native).ok()?;
    let choice = f.p.inputs.iter().find(|i| i.0 == f.reg)?.1;
    io.inputs.retain(|i| i.0 != choice);
    io.inputs.push((choice, Input::RayChoice));
    let form = EmitInput { p: &f.p, st: &st, io: &io, res: &res, ..*input };
    emit_form(&form, options, None).ok()
}

/// Whether queries can answer walks of such a program at all.
fn served(native: &NativeProgram, bvh_miss: bool) -> bool {
    native.stage == HwStage::Cs && !native.wave64 && !bvh_miss
}

impl Lower<'_> {
    /// Finds the tests a query may answer ([`plan`]); none unless
    /// `Mac::hw_rays` asks.
    pub(super) fn plan_rays(&mut self) {
        let x = self.x;
        if x.mac.hw_rays == HwRays::Off
            || !served(x.native, x.mac.bvh_miss)
            || self.paired
            || self.halves
        {
            return;
        }
        let walks = plan(x.p, &self.order);
        let masks = skipped::masks(x.p, x.st, &self.order, &walks);
        for ((site, header), mask) in walks.into_iter().zip(masks) {
            self.rays.sites.insert(site);
            self.rays.headers.insert(header);
            self.rays.masks.extend(mask.map(|m| (site, m)));
        }
    }

    /// Whether a query answers the box nodes of the test at `site`, whose
    /// nodes are read by their address.
    pub(super) fn ray_site(&self, site: Site) -> bool {
        self.rays.sites.contains(&site)
    }

    /// A forward edge into loop header `to`, from DXIL block `via`.
    pub(super) fn ray_loop_entry(&mut self, to: usize, via: usize) {
        if self.rays.headers.contains(&to) {
            self.rays.entries.push(via);
        }
    }

    /// Notes in the state that a loop is entered, on the edges into them,
    /// once all blocks are lowered.
    pub(super) fn enter_rays(&mut self) {
        let Some(m) = self.rays.made else { return };
        let (afresh, none) = (self.s.m.i32(AFRESH), self.s.m.i32(NONE));
        for via in std::mem::take(&mut self.rays.entries) {
            let w = self.s.m.load(via, m.w);
            let w = self.s.m.bin(via, Bin::Or, w, afresh);
            self.s.m.store(via, m.w, w);
            self.s.m.store(via, m.tk, none);
        }
    }

    fn rays_made(&mut self) -> Made {
        if let Some(m) = self.rays.made {
            return m;
        }
        self.s.flags |= flags::RAY_QUERY;
        self.heap[0] = true;
        let e = self.s.entry;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let zero = self.s.m.i32(0);
        let q = self
            .s
            .op(e, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[zero]);
        let slot = self.s.m.i32(RAY_DATA);
        let data = self.s.heap_handle(e, slot, false, false, (11, 0));
        let mut int = || self.s.m.alloca(e, i32t);
        let [w, ci, cp, hi, tk, ri, rp, im] = std::array::from_fn(|_| int());
        let [a0, a1, ty, root, rows, flags, old, n] = std::array::from_fn(|_| int());
        let [soft, go, trace] = std::array::from_fn(|_| int());
        let seen = std::array::from_fn(|_| int());
        let mut float = || self.s.m.alloca(e, f32t);
        let [ct, he, tmin] = std::array::from_fn(|_| float());
        let ray = std::array::from_fn(|_| float());
        let afresh = self.s.m.i32(AFRESH);
        self.s.m.store(e, w, afresh);
        let none = self.s.m.i32(NONE);
        self.s.m.store(e, tk, none);
        let m = Made {
            q,
            data,
            w,
            ci,
            cp,
            ct,
            hi,
            he,
            tk,
            seen,
            ri,
            rp,
            im,
            a0,
            a1,
            soft,
            ty,
            root,
            rows,
            go,
            trace,
            flags,
            tmin,
            ray,
            old,
            n,
        };
        self.forget(&m, e);
        self.rays.made = Some(m);
        m
    }

    /// Clears what is not kept between tests, before the first and after
    /// each: a value that seems to live round the loop takes a register, in
    /// a walk in software too.
    fn forget(&mut self, m: &Made, block: usize) {
        let (zero, nil) = (self.k(0), self.fk(0.0));
        for slot in [m.root, m.rows, m.go, m.trace, m.flags, m.old, m.n] {
            self.s.m.store(block, slot, zero);
        }
        for slot in [m.tmin].into_iter().chain(m.ray) {
            self.s.m.store(block, slot, nil);
        }
    }

    fn k(&mut self, x: u32) -> V {
        self.s.m.i32(x)
    }

    fn fk(&mut self, x: f32) -> V {
        self.s.m.f32(x.to_bits())
    }

    fn b2(&mut self, op: Bin, a: V, b: V) -> V {
        self.s.m.bin(self.cur, op, a, b)
    }

    fn is(&mut self, p: u8, a: V, b: V) -> V {
        self.s.m.cmp(self.cur, p, a, b)
    }

    fn and2(&mut self, a: V, b: V) -> V {
        self.b2(Bin::And, a, b)
    }

    fn or2(&mut self, a: V, b: V) -> V {
        self.b2(Bin::Or, a, b)
    }

    fn not(&mut self, a: V) -> V {
        let t = self.s.m.bool(true);
        self.b2(Bin::Xor, a, t)
    }

    fn get_slot(&mut self, slot: V) -> V {
        self.s.m.load(self.cur, slot)
    }

    fn set_slot(&mut self, slot: V, x: V) {
        self.s.m.store(self.cur, slot, x);
    }

    fn set_k(&mut self, slot: V, x: u32) {
        let x = self.k(x);
        self.set_slot(slot, x);
    }

    /// A slot that is 0 or not, as a bit (DXIL keeps no `i1` in memory).
    fn get_bit(&mut self, slot: V) -> V {
        let x = self.get_slot(slot);
        let zero = self.k(0);
        self.is(pred::NE, x, zero)
    }

    /// `w` with the bits `clear` gone and `set` there.
    fn change_w(&mut self, m: &Made, clear: u32, set: u32) {
        let w = self.get_slot(m.w);
        let keep = self.k(!clear);
        let set = self.k(set);
        let w = self.and2(w, keep);
        let w = self.or2(w, set);
        self.set_slot(m.w, w);
    }

    /// Whether `x`'s bits `mask` are `value`.
    fn bits_are(&mut self, x: V, mask: u32, value: u32) -> V {
        let mask = self.k(mask);
        let value = self.k(value);
        let x = self.and2(x, mask);
        self.is(pred::EQ, x, value)
    }

    fn when(&mut self, cond: V, then: impl FnOnce(&mut Self)) {
        let at = self.begin_guarded(Some(cond));
        then(self);
        self.end_guarded(at, &[]);
    }

    fn when_else(
        &mut self,
        cond: V,
        then: impl FnOnce(&mut Self),
        other: impl FnOnce(&mut Self),
    ) {
        let (a, b, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(self.cur, Term::CondBr(cond, a, b));
        self.cur = a;
        then(self);
        self.s.m.terminate(self.cur, Term::Br(join));
        self.cur = b;
        other(self);
        self.s.m.terminate(self.cur, Term::Br(join));
        self.cur = join;
    }

    /// `N` dwords of the ray data at byte `at` + `offset`.
    fn ray_data<const N: usize>(&mut self, m: &Made, at: V, offset: u32) -> [V; N] {
        let offset = self.k(offset);
        let at = self.b2(Bin::Add, at, offset);
        let (u, mask, align) = (
            self.s.m.undef(self.s.t.i32),
            self.s.m.i8((1 << N) - 1),
            self.k(4),
        );
        let c = self.cur;
        let r = self.raw_buffer_load(c, &[m.data, at, u, mask, align]);
        std::array::from_fn(|j| {
            let x = self.s.m.extract(c, r, j as u32);
            self.as_int(x)
        })
    }

    /// Whether this lane's walks ask queries (1 or 0): not where the host has
    /// nothing to ask, and by the program's score, all but one in
    /// [`SAMPLED`] thread groups, which ask and count whatever it is. The
    /// same in all lanes of a wave.
    pub(super) fn ray_choice(&mut self) -> V {
        self.choice().on
    }

    fn choice(&mut self) -> Choice {
        if let Some(c) = self.rays.choice {
            return c;
        }
        let m = self.rays_made();
        let e = self.s.entry;
        let back = std::mem::replace(&mut self.cur, e);
        let slot = self.k(RAY_DATA);
        let data = self.s.heap_handle(e, slot, false, false, (11 | 0x1000, 0));
        self.s.view_index.remove(&data);
        let code = &self.x.native.code;
        let (zero, at) = (self.k(0), self.k(4 * score_of(code)));
        let [limit, mark] = self.ray_data(&m, zero, AT_LIMIT);
        let [score] = self.ray_data(&m, at, AT_SCORES);
        let [held] = self.ray_data(&m, at, AT_HELD);
        let (free, told) = (self.is(pred::EQ, held, zero), self.k(TOLD));
        let told = self.or2(told, held);
        let score = self.s.m.select(e, free, score, told);
        // One value for the wave, whatever is added meanwhile.
        self.s.flags |= flags::WAVE_OPS;
        let t = self.s.t.i32;
        let score = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, t, 118, &[score]);
        // Other groups as the score moves.
        let k = self.k(0x27D4_EB2F);
        let mut x = self.b2(Bin::Mul, score, k);
        for (d, k) in [0x9E37_79B1, 0x85EB_CA77, 0xC2B2_AE3D].into_iter().enumerate() {
            let Val::I32(id) = self.compute_id("groupId.i32", 94, d as u8) else {
                unreachable!("compute ids are numbers")
            };
            let k = self.k(k);
            let id = self.b2(Bin::Mul, id, k);
            x = self.b2(Bin::Xor, x, id);
        }
        // Mixed down, so that groups in a row are not sampled together.
        let (by, k) = (self.k(15), self.k(0x2C1B_3C6D));
        let y = self.b2(Bin::LShr, x, by);
        let x = self.b2(Bin::Xor, x, y);
        let x = self.b2(Bin::Mul, x, k);
        let [sampled, more] = [SAMPLED, MORE].map(|n| {
            let by = self.k(32 - n.trailing_zeros());
            let x = self.b2(Bin::LShr, x, by);
            self.is(pred::EQ, x, zero)
        });
        let k = self.k(TOLD + TRIED_MORE);
        let tried = self.is(pred::EQ, score, k);
        let more = self.and2(more, tried);
        let good = self.is(pred::SGE, score, zero);
        let on = self.or2(good, sampled);
        let on = self.or2(on, more);
        // Nothing to ask, or the slot names something else.
        let some = self.is(pred::NE, limit, zero);
        let k = self.k(MARK);
        let ours = self.is(pred::EQ, mark, k);
        let some = self.and2(some, ours);
        let k = self.k(TOLD + HELD);
        let may = self.is(pred::NE, score, k);
        let on = self.and2(on, some);
        let on = self.and2(on, may);
        // No score is below this.
        let k = self.k(TOLD + 0xFF);
        let free = self.is(pred::SGT, score, k);
        let counts = self.and2(sampled, some);
        let counts = self.and2(counts, free);
        let on = self.s.m.cast(e, Cast::ZExt, on, t);
        self.cur = back;
        let c = Choice { on, counts, score, data };
        self.rays.choice = Some(c);
        c
    }

    /// Adds `x` to the program's score (`up`: it is above 0) where the score
    /// has not come to its end on that side, and to its tallies, if the lane
    /// counts.
    fn count_walk(&mut self, x: V, up: bool, tallies: &[(Tally, V)]) {
        let c = self.choice();
        let k = score_of(&self.x.native.code);
        self.when(c.counts, |l| {
            let end = l.k(if up { MOST_SCORE } else { MOST_SCORE.wrapping_neg() });
            let within = l.is(if up { pred::SLT } else { pred::SGT }, c.score, end);
            l.when(within, |l| l.add_to(c.data, AT_SCORES + 4 * k, x));
            for &(of, x) in tallies {
                l.add_to(c.data, AT_TALLIES + 4 * (TALLY * k + of as u32), x);
            }
        });
    }

    fn add_to(&mut self, data: V, at: u32, x: V) {
        let (sum, at, u) = (self.k(0), self.k(at), self.s.m.undef(self.s.t.i32));
        let b = self.cur;
        self.atomic_bin_op(b, &[data, sum, at, u, u, x]);
    }

    /// The entry of the top levels that `w` names.
    fn entry_of(&mut self, w: V) -> V {
        let (shift, entry) = (self.k(ENTRY_SHIFT), self.k(ENTRY));
        let k = self.b2(Bin::LShr, w, shift);
        self.and2(k, entry)
    }

    /// The byte an entry of the top levels starts at.
    fn entry_at(&mut self, k: V) -> V {
        let size = self.k(TOP_BYTES);
        let at = self.b2(Bin::Mul, k, size);
        let first = self.k(AT_TOPS);
        self.b2(Bin::Add, at, first)
    }

    /// The byte the row of instance `i` starts at.
    fn row_at(&mut self, rows: V, i: V) -> V {
        let size = self.k(ROW_BYTES);
        let at = self.b2(Bin::Mul, i, size);
        self.b2(Bin::Add, rows, at)
    }

    fn query_int(&mut self, m: &Made, op: u32) -> V {
        let c = self.cur;
        let t = self.s.t.i32;
        self.s
            .op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, t, op, &[m.q])
    }

    fn query_float(&mut self, m: &Made, op: u32) -> V {
        let c = self.cur;
        let t = self.s.t.f32;
        self.s
            .op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, t, op, &[m.q])
    }

    /// `node address`'s low and high dword (bits 32-47).
    pub(super) fn node_halves(&mut self, address: V) -> [V; 2] {
        let i64t = self.s.m.int(64);
        let c = self.cur;
        let lo = self.s.m.cast(c, Cast::Trunc, address, self.s.t.i32);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.b2(Bin::LShr, address, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        let mask = self.k(0xFFFF);
        [lo, self.and2(hi, mask)]
    }

    /// Whether the triangle node of type `ty` at `address` is the one the
    /// query has just found in this lane: the ray meets it, though it may
    /// run along its edge and the exact test say otherwise.
    pub(super) fn ray_found(&mut self, address: V, ty: V) -> V {
        let m = self.rays_made();
        let lo = self.s.m.cast(self.cur, Cast::Trunc, address, self.s.t.i32);
        let this = self.or2(lo, ty);
        let given = self.get_slot(m.tk);
        self.is(pred::EQ, this, given)
    }

    /// The box node of type `ty` at `address`, in the lanes `is_box`: from
    /// the query, or what is to be tested in software.
    pub(super) fn ray_box(&mut self, address: V, ty: V, is_box: V, ray: &Ray, site: Site) -> Answer {
        let m = self.rays_made();
        self.set_k(m.soft, 0);
        self.set_slot(m.ty, ty);
        self.set_k(m.a0, NONE);
        self.set_k(m.a1, NONE);
        let at = self.begin_guarded(Some(is_box));
        // Software from the start of the walk: no pointer it has is new.
        let w = self.get_slot(m.w);
        let plain = self.bits_are(w, MODE | AFRESH, 2);
        self.when_else(
            plain,
            |l| l.set_k(m.soft, 1),
            |l| {
                l.ray_step(&m, address, ty, ray, site);
                let c = l.cur;
                l.forget(&m, c);
            },
        );
        self.end_guarded(at, &[]);
        Answer {
            soft: self.get_bit(m.soft),
            ty: self.get_slot(m.ty),
            pointers: [self.get_slot(m.a0), self.get_slot(m.a1)],
        }
    }

    fn ray_step(&mut self, m: &Made, address: V, ty: V, ray: &Ray, site: Site) {
        let node = self.node_halves(address);
        self.set_k(m.tk, NONE);
        let seven = self.k(7);
        let none = self.k(NONE);
        let no = self.s.m.bool(false);
        self.set_k(m.go, 0);
        self.set_k(m.trace, 0);
        self.set_k(m.old, NONE);

        // The top level's entry and the row handed out, once there is one
        // (modes 1 and 3): whether the node is their root, and of its type.
        let w = self.get_slot(m.w);
        let known = self.bits_are(w, 1, 1);
        let hi = self.get_slot(m.hi);
        let zero = self.k(0);
        let at = self.begin_guarded(Some(known));
        let k = self.entry_of(w);
        let top = self.entry_at(k);
        let [lo, high, ptr, rows] = self.ray_data(m, top, 0);
        self.set_slot(m.root, ptr);
        self.set_slot(m.rows, rows);
        let at_top = self.same_node(node, [lo, high]);
        let t = self.and2(ptr, seven);
        let top_type = self.is(pred::EQ, t, ty);
        let given = self.is(pred::NE, hi, none);
        let row_at = self.begin_guarded(Some(given));
        let row = self.row_at(rows, hi);
        let [root, lo, high] = self.ray_data(m, row, 4);
        let in_root = self.same_node(node, [lo, high]);
        let t = self.and2(root, seven);
        let root_type = self.is(pred::EQ, t, ty);
        let r = self.end_guarded(
            row_at,
            &[(in_root, no), (root_type, no), (root, zero), (lo, zero)],
        );
        let pairs: Vec<(V, V)> = [at_top, top_type, r[0], r[1]]
            .into_iter()
            .map(|x| (x, no))
            .chain([r[2], r[3]].map(|x| (x, zero)))
            .collect();
        let r = self.end_guarded(at, &pairs);
        let [at_top, top_type, in_root, root_type] = [r[0], r[1], r[2], r[3]];
        let row_root = [r[4], r[5]];

        // A walk starts at a true root, and where the loop was entered
        // unless it goes on from an earlier one. (In that one's instance at
        // the true root it may be either: software.)
        let hardware = self.bits_are(w, MODE, 1);
        let afresh = self.bits_are(w, AFRESH, AFRESH);
        let true_top = self.and2(at_top, top_type);
        let true_root = self.and2(in_root, root_type);
        let is_true = self.or2(true_top, true_root);
        let ours = self.or2(at_top, in_root);
        let asked = self.not(is_true);
        let asked = self.and2(ours, asked);
        let asked = self.and2(hardware, asked);
        let again = self.and2(hardware, true_top);
        let not_asked = self.not(asked);
        let anew = self.and2(afresh, not_asked);
        let start = self.or2(anew, again);
        // The instance's root by its true pointer once more: another walk,
        // of that bottom level alone.
        let entered = self.bits_are(w, ENTERED, ENTERED);
        let other = self.and2(true_root, entered);
        let same_walk = self.not(other);
        let ours = self.and2(ours, same_walk);
        self.when_else(
            start,
            |l| l.ray_start(m, node, ty, ray, w, site),
            |l| {
                l.when(hardware, |l| {
                    l.when_else(
                        ours,
                        |l| l.ray_next(m, at_top, row_root, ray),
                        |l| l.change_w(m, MODE, 3),
                    );
                });
            },
        );
        let go = self.get_bit(m.go);
        self.when(go, |l| l.ray_search(m, ray));

        // The answer.
        let w = self.get_slot(m.w);
        let hardware = self.bits_are(w, MODE, 1);
        self.when_else(
            hardware,
            |l| {
                let inside = l.not(at_top);
                let inside = l.and2(inside, in_root);
                l.when_else(
                    inside,
                    |l| l.answer_inside(m, row_root, ray),
                    |l| l.answer_top(m, ray),
                );
            },
            |l| {
                l.set_k(m.soft, 1);
                // "Ask me again" pointers the program still has.
                let after = l.bits_are(w, MODE, 3);
                let other = l.not(top_type);
                let top = l.and2(at_top, other);
                let other = l.not(root_type);
                let root = l.and2(in_root, other);
                let flipped = l.or2(top, root);
                let flipped = l.and2(after, flipped);
                let one = l.k(1);
                let t = l.b2(Bin::Xor, ty, one);
                let t = l.s.m.select(l.cur, flipped, t, ty);
                l.set_slot(m.ty, t);
            },
        );
    }

    fn same_node(&mut self, a: [V; 2], b: [V; 2]) -> V {
        let lo = self.is(pred::EQ, a[0], b[0]);
        let hi = self.is(pred::EQ, a[1], b[1]);
        self.and2(lo, hi)
    }

    /// A walk's first test: hardware where the root is an entry's and the
    /// ray is sound, software otherwise.
    fn ray_start(&mut self, m: &Made, node: [V; 2], ty: V, ray: &Ray, w: V, site: Site) {
        let (zero, seven) = (self.k(0), self.k(7));
        let limit = self.ray_data::<1>(m, zero, AT_LIMIT)[0];
        let most = self.k(RAY_TOPS);
        let over = self.is(pred::IUGT, limit, most);
        let limit = self.s.m.select(self.cur, over, most, limit);
        self.set_slot(m.n, zero);
        let (head, body, found, next, missing, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(self.cur, Term::Br(head));
        self.cur = head;
        let n = self.get_slot(m.n);
        let more = self.is(pred::IULT, n, limit);
        self.s.m.terminate(head, Term::CondBr(more, body, missing));
        self.cur = body;
        let at = self.entry_at(n);
        let [lo, hi, ptr, rows] = self.ray_data(m, at, 0);
        let same = self.same_node(node, [lo, hi]);
        let t = self.and2(ptr, seven);
        let typed = self.is(pred::EQ, t, ty);
        let same = self.and2(same, typed);
        self.s.m.terminate(self.cur, Term::CondBr(same, found, next));
        self.cur = next;
        let one = self.k(1);
        let up = self.b2(Bin::Add, n, one);
        self.set_slot(m.n, up);
        self.s.m.terminate(next, Term::Br(head));

        self.cur = found;
        let mut sound = self.sound_ray(ray);
        if self.x.mac.hw_rays == HwRays::Auto {
            let on = self.ray_choice();
            let on = self.is(pred::NE, on, zero);
            sound = self.and2(sound, on);
        }
        let begin = self.s.m.new_block();
        self.s
            .m
            .terminate(self.cur, Term::CondBr(sound, begin, missing));
        self.cur = begin;
        if self.x.mac.hw_rays == HwRays::Auto {
            let x = self.k(WALK as u32);
            self.count_walk(x, true, &[(Tally::Walks, one)]);
        }
        let (phase, flags) = if self.x.mac.hw_rays == HwRays::All {
            (IN_TURN, FORCE_NON_OPAQUE)
        } else {
            (NEAREST, FORCE_OPAQUE)
        };
        let shift = self.k(ENTRY_SHIFT);
        let state = self.b2(Bin::Shl, n, shift);
        let mode = self.k(1 | phase);
        let state = self.or2(state, mode);
        self.set_slot(m.w, state);
        self.set_slot(m.root, ptr);
        self.set_slot(m.rows, rows);
        for slot in [m.ci, m.hi, m.ri, m.rp] {
            self.set_k(slot, NONE);
        }
        let mask = self.ray_mask(site);
        self.set_slot(m.im, mask);
        self.set_k(m.go, 1);
        self.set_k(m.trace, 1);
        self.set_k(m.flags, flags);
        let near = self.fk(0.0);
        self.set_slot(m.tmin, near);
        let ends = [ray.origin, ray.dir].concat();
        for (slot, x) in m.ray.into_iter().zip(ends) {
            self.set_slot(slot, x);
        }
        self.s.m.terminate(self.cur, Term::Br(join));

        // 0 to 2 and 1 to 3.
        self.cur = missing;
        if self.x.mac.hw_rays == HwRays::Auto {
            let x = self.k(-WALK as u32);
            self.count_walk(x, false, &[]);
        }
        let (two, keep) = (self.k(2), self.k(!AFRESH));
        let state = self.or2(w, two);
        let state = self.and2(state, keep);
        self.set_slot(m.w, state);
        self.s.m.terminate(self.cur, Term::Br(join));
        self.cur = join;
    }

    /// The mask of a walk of the loop round `site`: all where the loop's is
    /// not proven.
    fn ray_mask(&mut self, site: Site) -> V {
        let all = self.k(0xFF);
        let Some(mask) = self.rays.masks.get(&site).cloned() else { return all };
        let x = self.mask_bits(&mask);
        self.and2(x, all)
    }

    fn mask_bits(&mut self, of: &Mask) -> V {
        match of {
            Mask::Is(k) => self.k(*k),
            Mask::Value(v) => self.i32_of(*v).expect("a value of before the loop"),
            Mask::And(of) => {
                let [a, b] = [self.mask_bits(&of[0]), self.mask_bits(&of[1])];
                self.and2(a, b)
            }
            Mask::Bits { of, at, width } => {
                let (x, at, low) = (self.mask_bits(of), self.k(*at), self.k(u32::MAX >> (32 - width)));
                let x = self.b2(Bin::LShr, x, at);
                self.and2(x, low)
            }
        }
    }

    /// Whether a query takes the ray: finite, with a direction (not of
    /// denormals alone, which are 0 to the GPU), and an extent of 0 or more.
    fn sound_ray(&mut self, ray: &Ray) -> V {
        let (magnitude, inf) = (self.k(0x7FFF_FFFF), self.k(0x7F80_0000));
        let least = self.k(f32::MIN_POSITIVE.to_bits());
        let nil = self.fk(0.0);
        let mut sound = self.is(pred::OGE, ray.extent, nil);
        let mut some = self.s.m.bool(false);
        for (k, x) in [ray.origin, ray.dir].concat().into_iter().enumerate() {
            let x = self.as_int(x);
            let x = self.and2(x, magnitude);
            let finite = self.is(pred::IULT, x, inf);
            sound = self.and2(sound, finite);
            if k >= 3 {
                let not_zero = self.is(pred::IUGE, x, least);
                some = self.or2(some, not_zero);
            }
        }
        self.and2(sound, some)
    }

    /// The program is back at a root it was given (the top level's, or that
    /// of the instance in `row_root`: pointer and address): what it made of
    /// the pending triangle, and whether another is to be looked for.
    fn ray_next(&mut self, m: &Made, at_top: V, row_root: [V; 2], ray: &Ray) {
        let none = self.k(NONE);
        let w = self.get_slot(m.w);
        let ci = self.get_slot(m.ci);
        let hi = self.get_slot(m.hi);
        let taken = self.bits_are(w, TAKEN, TAKEN);
        let outside = self.bits_are(w, ENTERED, 0);
        let pending = self.is(pred::NE, ci, none);
        let same = self.is(pred::EQ, ci, hi);
        // The instance was refused before its root box.
        let skip = self.and2(pending, same);
        let skip = self.and2(skip, outside);
        let skip = self.and2(skip, at_top);
        let not_taken = self.not(taken);
        let skip = self.and2(skip, not_taken);
        let go_on = self.or2(taken, skip);
        let (entered, zero) = (self.k(ENTERED), self.k(0));
        let entered = self.s.m.select(self.cur, at_top, zero, entered);
        let keep = self.k(!(TAKEN | AFRESH));
        let state = self.and2(w, keep);
        let state = self.or2(state, entered);
        self.set_slot(m.w, state);
        self.when(go_on, |l| {
            let old = l.s.m.select(l.cur, skip, ci, none);
            l.set_slot(m.old, old);
            // Accepted: the extent came down to the triangle's distance.
            let (ct, he) = (l.get_slot(m.ct), l.get_slot(m.he));
            let (rel, abs) = (l.fk(1.0 + 1e-5), l.fk(1e-6));
            let far = l.b2(Bin::Mul, ct, rel);
            let far = l.b2(Bin::Add, far, abs);
            let lower = l.is(pred::OLT, ray.extent, he);
            let near = l.is(pred::OLE, ray.extent, far);
            let accepted = l.and2(lower, near);
            // An instance refused before its root box showed no triangle,
            // unless its root is one.
            let (four, seven, given) = (l.k(4), l.k(7), l.k(GIVEN));
            let kind = l.and2(row_root[0], seven);
            let leaf_root = l.is(pred::IULT, kind, four);
            let unseen = l.not(leaf_root);
            let unseen = l.and2(skip, unseen);
            let harmless = l.or2(accepted, unseen);
            let given = l.s.m.select(l.cur, harmless, zero, given);
            let state = l.or2(state, given);
            l.set_slot(m.w, state);
            let in_turn = l.bits_are(w, PHASE, IN_TURN);
            l.when_else(
                in_turn,
                |l| {
                    l.when(accepted, |l| {
                        let (c, void) = (l.cur, l.s.t.void);
                        l.s.op(
                            c,
                            "rayQuery_CommitNonOpaqueTriangleHit",
                            Attr::NoUnwind,
                            void,
                            182,
                            &[m.q],
                        );
                    });
                    l.set_k(m.go, 1);
                },
                |l| {
                    let nearest = l.bits_are(w, PHASE, NEAREST);
                    let not = l.not(accepted);
                    let refused = l.and2(nearest, not);
                    l.when_else(
                        refused,
                        |l| {
                            l.ray_refused(m, skip, row_root[0], ct);
                        },
                        |l| {
                            l.change_w(m, PHASE, NO_MORE);
                            l.set_k(m.ci, NONE);
                        },
                    );
                },
            );
        });
    }

    /// The nearest hit, at `ct` in the instance whose root is `root`, was
    /// refused (`skip`: with its whole instance): the triangles from there
    /// on come in turn.
    fn ray_refused(&mut self, m: &Made, skip: V, root: V, ct: V) {
        let none = self.k(NONE);
        let (ci, cp) = (self.get_slot(m.ci), self.get_slot(m.cp));
        let four = self.k(4);
        let seven = self.k(7);
        let t = self.and2(root, seven);
        let leaf_root = self.is(pred::IULT, t, four);
        // All of an instance refused before its root box: where its root is
        // a triangle node, the program has been to that.
        let rows = self.get_slot(m.rows);
        let row = self.row_at(rows, ci);
        let [leaves, mask] = self.ray_data(m, row, 16);
        let leaf = self.leaf(m, leaves, cp);
        let rp = self.s.m.select(self.cur, skip, none, leaf);
        let start = |l: &mut Self, flags: u32, phase: u32| {
            l.set_k(m.flags, flags);
            l.change_w(m, PHASE, phase);
        };
        if self.x.mac.hw_rays_mask {
            // Taken to be refused for its mask: no instance the ray shares
            // only those bits with is looked at, and the next one is the
            // nearest again.
            let box_root = self.not(leaf_root);
            let all = self.k(0xFF);
            let mask = self.and2(mask, all);
            let some = self.is(pred::NE, mask, all);
            let learn = self.and2(skip, box_root);
            let learn = self.and2(learn, some);
            self.when_else(
                learn,
                |l| {
                    let im = l.get_slot(m.im);
                    let not = l.b2(Bin::Xor, mask, none);
                    let im = l.and2(im, not);
                    l.set_slot(m.im, im);
                    start(l, FORCE_OPAQUE, NEAREST);
                },
                |l| {
                    l.set_slot(m.ri, ci);
                    l.set_slot(m.rp, rp);
                    start(l, FORCE_NON_OPAQUE, IN_TURN);
                },
            );
        } else {
            self.set_slot(m.ri, ci);
            self.set_slot(m.rp, rp);
            start(self, FORCE_NON_OPAQUE, IN_TURN);
        }
        self.set_k(m.go, 1);
        self.set_k(m.trace, 1);
        // Left out by `ri` where all of it is.
        self.set_k(m.old, NONE);
        let rel = self.fk(1.0 - 1e-5);
        let tmin = self.b2(Bin::Mul, ct, rel);
        self.set_slot(m.tmin, tmin);
        // The program's ray may be the instance's by now: the query has the
        // one it started with.
        for (k, slot) in m.ray.into_iter().enumerate() {
            let (c, t) = (self.cur, self.s.t.f32);
            let axis = self.s.m.i8((k % 3) as u8);
            let x = self.s.op(
                c,
                "rayQuery_StateVector.f32",
                Attr::ReadOnly,
                t,
                196 + (k / 3) as u32,
                &[m.q, axis],
            );
            self.set_slot(slot, x);
        }
    }

    /// The leaf word of primitive `p` in the leaf table at byte `leaves`.
    fn leaf(&mut self, m: &Made, leaves: V, p: V) -> V {
        let two = self.k(2);
        let at = self.b2(Bin::Shl, p, two);
        let at = self.b2(Bin::Add, leaves, at);
        self.ray_data::<1>(m, at, 0)[0]
    }

    /// Whether the leaf word's node is the one `pointer` names.
    fn same_leaf(&mut self, leaf: V, pointer: V) -> V {
        let node = self.k(LEAF_POINTER & !7);
        let a = self.and2(leaf, node);
        let b = self.and2(pointer, node);
        self.is(pred::EQ, a, b)
    }

    /// Traces if asked to, then asks the query for the next triangle worth
    /// handing out: the pending one, or none.
    fn ray_search(&mut self, m: &Made, ray: &Ray) {
        let trace = self.get_bit(m.trace);
        self.when(trace, |l| {
            let w = l.get_slot(m.w);
            let k = l.entry_of(w);
            let top = l.entry_at(k);
            let [slot] = l.ray_data(m, top, 20);
            let most = l.fk(f32::MAX);
            let over = l.is(pred::OGT, ray.extent, most);
            let tmax = l.s.m.select(l.cur, over, most, ray.extent);
            let c = l.cur;
            let tree = l.s.heap_handle(c, slot, false, true, (16, 0));
            let (flags, mask, tmin) = (l.get_slot(m.flags), l.get_slot(m.im), l.get_slot(m.tmin));
            let r = m.ray.map(|x| l.get_slot(x));
            let void = l.s.t.void;
            l.s.op(
                c,
                "rayQuery_TraceRayInline",
                Attr::NoUnwind,
                void,
                179,
                &[
                    m.q, tree, flags, mask, r[0], r[1], r[2], tmin, r[3], r[4], r[5], tmax,
                ],
            );
        });
        let none = self.k(NONE);
        let zero = self.k(0);
        let ri = self.get_slot(m.ri);
        let rp = self.get_slot(m.rp);
        let (hi, old) = (self.get_slot(m.hi), self.get_slot(m.old));
        let given = m.seen.map(|x| self.get_slot(x));
        let rows = self.get_slot(m.rows);
        let (rel, abs) = (self.fk(1.0 + 1e-4), self.fk(1e-4));
        let far = self.b2(Bin::Mul, ray.extent, rel);
        let far = self.b2(Bin::Add, far, abs);
        // The walk's steps go on from test to test, in `w`.
        let w = self.get_slot(m.w);
        let shift = self.k(STEPS_SHIFT);
        let before = self.b2(Bin::LShr, w, shift);
        self.set_slot(m.n, before);
        let most = self.k(MOST_IN_TURN);
        let most = if self.x.mac.hw_rays == HwRays::All {
            most
        } else {
            let given = self.bits_are(w, GIVEN, GIVEN);
            let few = self.k(MOST_STEPS);
            self.s.m.select(self.cur, given, most, few)
        };
        let [head, ask, some, look, take, over, end, join] =
            std::array::from_fn(|_| self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::Br(head));

        // What each way out counts: one add where they meet, as an add in
        // each cost 5% where nearly all hits are taken.
        let mut counts = Vec::new();
        self.cur = head;
        let n = self.get_slot(m.n);
        let one = self.k(1);
        let up = self.b2(Bin::Add, n, one);
        self.set_slot(m.n, up);
        let below = self.is(pred::IULT, n, most);
        self.s.m.terminate(head, Term::CondBr(below, ask, over));

        self.cur = ask;
        let i1 = self.s.t.i1;
        let more = self
            .s
            .op(ask, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[m.q]);
        self.s.m.terminate(ask, Term::CondBr(more, some, end));

        // A candidate: cheap reasons to leave it first.
        self.cur = some;
        let t = self.query_float(m, 199);
        let i = self.query_int(m, 201);
        let p = self.query_int(m, 204);
        let beyond = self.is(pred::OGT, t, far);
        let in_refused = self.is(pred::EQ, i, ri);
        let whole = self.is(pred::EQ, rp, none);
        let refused = self.and2(in_refused, whole);
        let skipped = self.is(pred::EQ, i, old);
        let drop = self.or2(beyond, refused);
        let drop = self.or2(drop, skipped);
        self.s.m.terminate(some, Term::CondBr(drop, head, look));

        // Then those its leaf tells: the nearest one refused; the other
        // triangle of a node handed out, whose two the program visits; a
        // triangle the program cannot reach, as the instance's root is
        // another one.
        self.cur = look;
        let row = self.row_at(rows, i);
        let [root, _, _, leaves] = self.ray_data(m, row, 4);
        let leaf = self.leaf(m, leaves, p);
        let pair = self.bits_are(leaf, LEAF_PAIR, LEAF_PAIR);
        let visiting = self.is(pred::EQ, i, hi);
        let mut node = self.s.m.bool(false);
        for n in given {
            let same = self.same_leaf(leaf, n);
            node = self.or2(node, same);
        }
        let seen = self.and2(pair, visiting);
        let seen = self.and2(seen, node);
        let that = self.is(pred::EQ, leaf, rp);
        let beside = self.same_leaf(leaf, rp);
        let beside = self.and2(pair, beside);
        let that = self.or2(that, beside);
        let that = self.and2(in_refused, that);
        let seen = self.or2(seen, that);
        let (seven, four) = (self.k(7), self.k(4));
        let kind = self.and2(root, seven);
        let leaf_root = self.is(pred::IULT, kind, four);
        let own = self.same_leaf(leaf, root);
        let not_own = self.not(own);
        let other = self.and2(leaf_root, not_own);
        let drop = self.or2(seen, other);
        self.s.m.terminate(self.cur, Term::CondBr(drop, head, take));

        self.cur = take;
        self.set_slot(m.ci, i);
        self.set_slot(m.cp, p);
        self.set_slot(m.ct, t);
        let dropped = self.keep_steps(m, before);
        if self.x.mac.hw_rays == HwRays::Auto {
            let [same, other] = [SAME_INSTANCE, OTHER_INSTANCE].map(|x| self.k(-x as u32));
            let x = self.s.m.select(take, visiting, same, other);
            let x = self.b2(Bin::Sub, x, dropped);
            counts.push((self.cur, [x, one, dropped, zero]));
        }
        self.s.m.terminate(self.cur, Term::Br(join));

        // Too many: software from this node on.
        self.cur = over;
        if self.x.mac.hw_rays == HwRays::Auto {
            let x = self.k(TOO_MANY.wrapping_neg());
            counts.push((self.cur, [x, zero, zero, one]));
        }
        self.change_w(m, MODE, 3);
        self.set_k(m.ci, NONE);
        self.s.m.terminate(self.cur, Term::Br(join));

        // The query is through: a nearest hit asked for, or none left.
        self.cur = end;
        let dropped = self.keep_steps(m, before);
        let off = self.b2(Bin::Sub, zero, dropped);
        let w = self.get_slot(m.w);
        let nearest = self.bits_are(w, PHASE, NEAREST);
        let at = self.begin_guarded(Some(nearest));
        let status = self.query_int(m, 184);
        let hit = self.is(pred::EQ, status, one);
        let no = self.s.m.bool(false);
        let hit = self.end_guarded(at, &[(hit, no)])[0];
        self.when_else(
            hit,
            |l| {
                for (slot, op) in [(m.ci, 207), (m.cp, 210)] {
                    let x = l.query_int(m, op);
                    l.set_slot(slot, x);
                }
                let t = l.query_float(m, 200);
                l.set_slot(m.ct, t);
            },
            |l| {
                l.change_w(m, PHASE, NO_MORE);
                l.set_k(m.ci, NONE);
            },
        );
        self.s.m.terminate(self.cur, Term::Br(join));
        counts.push((self.cur, [off, zero, dropped, zero]));
        self.cur = join;
        if self.x.mac.hw_rays == HwRays::Auto {
            let i32t = self.s.t.i32;
            let [x, given, dropped, many] = std::array::from_fn(|k| {
                let of: Vec<_> = counts.iter().map(|c| (c.1[k], c.0)).collect();
                let phi = self.s.m.phi(join, i32t);
                self.s.m.set_phi(phi, of);
                phi
            });
            let some = self.is(pred::NE, x, zero);
            let tallies = [(Tally::Given, given), (Tally::Dropped, dropped), (Tally::TooMany, many)];
            self.when(some, |l| l.count_walk(x, false, &tallies));
        }
    }

    /// The steps so far, `before` this search and in it, put into the state;
    /// how many triangles the search left out before its last step.
    fn keep_steps(&mut self, m: &Made, before: V) -> V {
        let (n, one, shift) = (self.get_slot(m.n), self.k(1), self.k(STEPS_SHIFT));
        let (w, low) = (self.get_slot(m.w), self.k((1 << STEPS_SHIFT) - 1));
        let w = self.and2(w, low);
        let steps = self.b2(Bin::Shl, n, shift);
        let w = self.or2(w, steps);
        self.set_slot(m.w, w);
        let all = self.b2(Bin::Sub, n, before);
        self.b2(Bin::Sub, all, one)
    }

    /// At the top level's root: the pending triangle's instance, and the
    /// root again behind it.
    fn answer_top(&mut self, m: &Made, ray: &Ray) {
        let none = self.k(NONE);
        let ci = self.get_slot(m.ci);
        self.set_slot(m.hi, ci);
        self.set_slot(m.he, ray.extent);
        self.change_w(m, ENTERED | TAKEN, 0);
        for slot in m.seen {
            self.set_slot(slot, none);
        }
        let pending = self.is(pred::NE, ci, none);
        self.when(pending, |l| {
            let rows = l.get_slot(m.rows);
            let row = l.row_at(rows, ci);
            let [node] = l.ray_data(m, row, 0);
            l.set_slot(m.a0, node);
            let (root, one) = (l.get_slot(m.root), l.k(1));
            let again = l.b2(Bin::Xor, root, one);
            l.set_slot(m.a1, again);
        });
    }

    /// At the root of the instance handed out (`row_root`: its pointer and
    /// address): the pending triangle if it is that instance's, and the
    /// root again behind it.
    fn answer_inside(&mut self, m: &Made, [root, lo]: [V; 2], ray: &Ray) {
        let none = self.k(NONE);
        let (ci, hi) = (self.get_slot(m.ci), self.get_slot(m.hi));
        let pending = self.is(pred::NE, ci, none);
        let same = self.is(pred::EQ, ci, hi);
        let here = self.and2(pending, same);
        self.when(here, |l| {
            let rows = l.get_slot(m.rows);
            let row = l.row_at(rows, ci);
            let [leaves] = l.ray_data(m, row, 16);
            let cp = l.get_slot(m.cp);
            let leaf = l.leaf(m, leaves, cp);
            let pointer = l.k(LEAF_POINTER);
            let p = l.and2(leaf, pointer);
            let not7 = l.k(!7);
            let node = l.and2(p, not7);
            // A node of two is given by its first: the program goes on to
            // the second itself.
            let pair = l.bits_are(leaf, LEAF_PAIR, LEAF_PAIR);
            let given = l.s.m.select(l.cur, pair, node, p);
            l.set_slot(m.a0, given);
            let one = l.k(1);
            let again = l.b2(Bin::Xor, root, one);
            l.set_slot(m.a1, again);
            l.when(pair, |l| {
                for k in (1..SEEN).rev() {
                    let x = l.get_slot(m.seen[k - 1]);
                    l.set_slot(m.seen[k], x);
                }
                l.set_slot(m.seen[0], node);
            });
            // The triangle's address: the root's, and how far it is from
            // that (the pointers count in 8 bytes).
            let from = l.and2(root, not7);
            let past = l.b2(Bin::Sub, node, from);
            let (three, seven) = (l.k(3), l.k(7));
            let past = l.b2(Bin::Shl, past, three);
            let at = l.b2(Bin::Add, lo, past);
            let kind = l.and2(p, seven);
            let tk = l.or2(at, kind);
            l.set_slot(m.tk, tk);
            l.set_slot(m.he, ray.extent);
            l.change_w(m, 0, TAKEN);
        });
    }
}
