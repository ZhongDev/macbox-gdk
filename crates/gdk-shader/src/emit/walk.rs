//! Hand-overs across the 32-lane halves in code only some lanes ran
//! (`Options::halves_walk`, with `Options::halves_exchange`).
//!
//! A console wave64 that runs as two host waves can hand a value across its
//! halves only in a block every lane runs exactly once
//! (`lower::exchange`). The title's tiled sun-shadow programs count lane
//! masks ("does any lane of the wave still need the wide filter?", "did any
//! lane see a caster?") behind their early-out and inside `if` bodies,
//! where the per-lane form sends the lanes outside EXEC round the code. So
//! each half answered for itself: refused, or with half-local reads two
//! answers where the console has one.
//!
//! Here such a program is translated a second way: with the skips around
//! those places left out ([`crate::ir::walk`]), so every lane walks the
//! skipped code, EXEC bit clear, and the places are blocks every lane runs.
//! The second way is taken only if it is the same program for every lane
//! and exact across the halves:
//!
//! 1. Only skips the console takes when no lane of the wave is left
//!    (`s_cbranch_execz`, and the early-out's long form), around a region
//!    with one way in and one way out whose scalars nothing after it reads
//!    (`ir::walk::skip`).
//! 2. A lane outside the EXEC the skip tested does nothing in the region
//!    ([`idle`], checked on the new program's lane masks): no vector
//!    instruction of the region can run in it, and it leaves the region
//!    outside EXEC. Its registers, the memory and the masks it is counted
//!    in are then what they were when it went round.
//! 3. The new program translates with no read across the halves answered
//!    by a half alone (half-local reads off): every such read is handed
//!    over, or was exact before.
//!
//! If any of the three fails the program is translated as before, bit for
//! bit. So is a program that is exact already, and one that reads nothing
//! across its halves where not every lane runs.
//!
//! What it costs the GPU: the walked code's scalar instructions and its
//! unguarded arithmetic run in every lane of the group, where the lanes
//! outside EXEC used to leave. Regions that hold no hand-over are still
//! gone round.
//!
//! The first round opens the places the program as it stands asks for; a
//! hand-over made there can uncover the next (a count that decided a branch
//! around another count), so the rounds repeat a few times.
//!
//! # Whole-wave code
//!
//! Mac (`Options::halves_whole_wave`, off unless asked for;
//! `internal notes`). The console's compiler writes a wave's sum or
//! prefix sum inside an `if` with EXEC set to every lane
//! (`s_or_saveexec_b64 s, -1` ... `s_mov_b64 exec, s`): the lanes outside
//! the `if` run that code too, adding nothing (`v_cndmask_b32` of the saved
//! EXEC gives them 0). The title's ray and shader bin offsets
//! (`a whole-wave binning shader`, `a shader-binning offset shader`) count their
//! packets that way, one bin per lane, and rule 2 refuses them: a lane
//! outside the tested EXEC runs vector code there. With the switch rule 2
//! lets such a lane run vector arithmetic (no memory, no LDS) of the
//! region, where no lane reads what that left in its VGPRs after the region
//! ([`unread_after`]). Why each lane then does what it did on the console:
//!
//! * a console wave with some lane inside ran the region in every lane, the
//!   whole-wave code included: the walked program is that program with a
//!   branch left out that this wave did not take;
//! * a console wave with no lane inside went round the region. Walked, its
//!   lanes run only the region's whole-wave arithmetic (rule 2's other
//!   instructions need a lane inside), which changes their VGPRs and
//!   scalars only: no lane reads those VGPRs after the region before
//!   writing them, and no scalar the region changed is read after it
//!   (rule 1). EXEC leaves as it came (rule 2's last check).
//!
//! What a whole-wave instruction left in a VGPR counts as read where a later
//! instruction names the register as an operand ([`ir::walk::operand_vgprs`]:
//! not the old value a vector write keeps in the lanes it skips), and as
//! gone where an instruction every lane that reaches it runs writes it; a
//! write under a guard ends it only for a later read under the same guard.
//! Over the program's edges and its per-lane form's, so over every way a
//! lane goes.
//!
//! LDS that a group of one console wave shares with no barrier the halves
//! can use (the title's ray budgeting with ray bins,
//! `a wave-compaction compute shader`: threads 0 to 7 clear eight
//! counters, every lane with a ray adds to one, threads 0 to 7 read them;
//! all behind the early-out) asks for its blocks to be opened as a
//! hand-over does (`lower::exchange::want_lds`). In the walked form the
//! accesses are in blocks every lane runs, where `split_wave_barriers`
//! orders them. The form the walk keeps must then order its LDS: it is
//! lowered without the race (`Options::halves_shared_lds`), and only the
//! lowering that finds the places to open may race.
//!
//! The reads across the halves in such code are then handed over where the
//! group runs together (`lower::exchange`): with the switch also in blocks
//! every thread runs as often as every other on a loop's body
//! (`lower::lds_rounds::met_with`), and a first-lane read under a narrowed
//! EXEC (the base the bin's atomic returned) by the console's EXEC as a
//! ballot and that lane's value.
//!
//! # Loops a lane outside EXEC never leaves
//!
//! Mac (after larp's walk guard, 9a4287153 and 5cb448713). In the walked
//! form a lane outside the tested EXEC goes through the region taking the
//! empty-EXEC way at every branch on a lane mask: `s_cbranch_vccz` taken,
//! `s_cbranch_vccnz` not, a mask operation's SCC clear. A loop of the
//! region whose way out needs a lane in EXEC then holds that lane until
//! `lower::LOOP_LIMIT` stops it ([`stalls`]). Where the loop goes back by
//! a conditional branch the limit stops the branch being taken, and the
//! lane goes on, late but doing what it did (a dispatch lasts as long as
//! its slowest lane: 1 to 3 ms): such a loop is only counted. Where it goes
//! back unconditionally (`s_branch` to the loop's head) the limit ends the
//! lane's program: it misses the region's way out, the hand-overs after it
//! and its own work past the join, which the console ran. So the walk
//! declines that form, and the program is translated as without the walk,
//! unless `Options::walk_keeps_stalls` (`MACBOX_WALK_STALL_GUARD=0`).
//! Both are counted for the log ([`take_stalls`]).

use super::*;
use crate::gfx10::Fields;
use crate::ir::walk::Skip;
use crate::ir::{EXEC, Reg};
use crate::structure::{Atom, Bool, LaneExit, Map, Set, Structured};

/// How often a program is opened further before it is left as it was.
const ROUNDS: usize = 4;

thread_local! {
    /// What the walks on this thread found since [`take_stalls`] last
    /// asked: loops left by an unconditional back edge, by a conditional
    /// one.
    static STALLS: std::cell::Cell<Option<[u32; 2]>> = const { std::cell::Cell::new(None) };
}

/// The loops a lane outside a walked skip's EXEC never leaves that the
/// walks on this thread met since the last call (the module notes): those
/// ending in an unconditional back edge (their form declined unless
/// `Options::walk_keeps_stalls`) and those ending in a conditional one
/// (kept). `None`: none.
pub(crate) fn take_stalls() -> Option<[u32; 2]> {
    STALLS.take()
}

/// A program in another form, with everything the emitter needs of it.
pub(super) struct Form {
    pub p: ir::Program,
    pub st: Structured,
    pub io: io::Io,
    pub res: resource::Resources,
}

/// `input`'s program translated with the skips around its hand-overs left
/// out, if that makes every read across the halves exact (the module
/// notes); `None`: translate it as it is.
pub(super) fn exact(input: &EmitInput<'_>, options: Options, asked: &mut Asked) -> Option<HostShader> {
    let native = input.native;
    if !(options.halves_walk
        && options.halves_exchange
        && options.host_wave32
        && native.wave64
        && native.stage == HwStage::Cs)
    {
        return None;
    }
    let start = (input.p, input.st, input.io, input.res);
    let guard = !options.walk_keeps_stalls;
    open(native, start, options.halves_whole_wave, guard, |(p, st, io, res), local| {
        let form = EmitInput {
            c: input.c,
            native,
            p,
            st,
            io,
            res,
        };
        // Mac (`whole_wave`): the form the walk keeps (translated without
        // half-local reads) must not leave LDS to race between the halves
        // either; the one that only finds the places to open (with them,
        // never kept) may, so that it gets to every place (the module
        // notes, "Whole-wave code").
        let race = if options.halves_whole_wave && !options.halves_whole_wave_no_lds {
            local
        } else {
            options.halves_shared_lds
        };
        let options = Options {
            halves_local: local,
            halves_shared_lds: race,
            ..options
        };
        // The program as it stands is asked for again after the walk.
        if std::ptr::eq(p, input.p) {
            return asked.get(input, options).clone();
        }
        emit_form(&form, options, None)
    })
}

/// A program as the stages before the emitter leave it.
pub(super) type Stages<'a> = (
    &'a ir::Program,
    &'a Structured,
    &'a io::Io,
    &'a resource::Resources,
);

/// [`exact`] with the lowering given: `lower` translates a form of the
/// program, with half-local reads (its second argument) or without.
///
/// With `whole_wave` (`Options::halves_whole_wave`) it also opens a region
/// whose whole-wave code runs in lanes outside the tested EXEC ([`idle`]).
/// With `guard` (unless `Options::walk_keeps_stalls`) it declines a form
/// in which such a lane is held in a loop it can only leave by ending
/// ([`stalls`]).
pub(super) fn open<T>(
    native: &NativeProgram,
    start: Stages<'_>,
    whole_wave: bool,
    guard: bool,
    mut lower: impl FnMut(Stages<'_>, bool) -> Result<T, ShaderError>,
) -> Option<T> {
    let mut form: Option<Form> = None;
    for _ in 0..ROUNDS {
        let next = {
            let cur = match &form {
                Some(f) => (&f.p, &f.st, &f.io, &f.res),
                None => start,
            };
            // Where this form asks for a hand-over and not every lane runs.
            let (made, wanted) = lower::exchanges_wanted(|| lower(cur, true));
            made.ok()?;
            // Nothing to open, or the program is exact as it stands (what
            // was asked for there is a value nothing ends up needing).
            if wanted.is_empty() || form.is_none() && lower(cur, false).is_ok() {
                return None;
            }
            let mut around = vec![false; cur.0.blocks.len()];
            for b in wanted {
                around[b] = true;
            }
            let (p, skips) = ir::walk::walked(cur.0, &around)?;
            let st = structure::structure(&p).ok()?;
            if !idle(&p, &st, cur.0, cur.1, &skips, whole_wave) {
                return None;
            }
            let [ending, late] = stalls(&p, &st, &skips);
            if ending + late > 0 {
                let [e, l] = STALLS.take().unwrap_or_default();
                STALLS.set(Some([e + ending, l + late]));
            }
            if guard && ending > 0 {
                return None;
            }
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
            let io = io::raise(&p, native).ok()?;
            Form { p, st, io, res }
        };
        if let Ok(made) = lower((&next.p, &next.st, &next.io, &next.res), false) {
            return Some(made);
        }
        form = Some(next);
    }
    None
}

/// A use of a VGPR value: by a phi (its value) or by an instruction (its
/// block and index).
#[derive(Clone, Copy)]
enum VgprUse {
    Phi(ir::Value),
    Inst(usize, usize),
}

/// The uses of every VGPR value of `p`.
fn vgpr_uses(p: &ir::Program) -> Map<ir::Value, Vec<VgprUse>> {
    let mut uses: Map<ir::Value, Vec<VgprUse>> = Map::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in block.phis.iter().filter(|f| matches!(f.reg, Reg::V(_))) {
            for &a in &phi.args {
                uses.entry(a).or_default().push(VgprUse::Phi(phi.value));
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(reg, v) in &inst.reads {
                if matches!(reg, Reg::V(_)) {
                    uses.entry(v).or_default().push(VgprUse::Inst(b, i));
                }
            }
        }
    }
    uses
}

/// Whether the VGPR value `w` a `v_writelane_b32` in the region of `s`
/// writes only parks SGPRs: every use of it, through phis, is another
/// `v_writelane_b32`'s VGPR (parking more) or a `v_readlane_b32` that reads
/// a parked SGPR back (`Structured::restored`, which `lower` answers with
/// the SGPR itself, never the lane). A read back after the region must
/// have been one before the skip was left out too (`prev_p`, `prev_st`):
/// else the lane it reads is one the region's write changed, which the
/// console, gone round the region, did not.
fn pure_spill_write(
    (p, st): (&ir::Program, &Structured),
    (prev_p, prev_st): (&ir::Program, &Structured),
    s: &Skip,
    uses: &Map<ir::Value, Vec<VgprUse>>,
    w: ir::Value,
) -> bool {
    let restored = |inst: &ir::Inst, st: &Structured| {
        inst.writes
            .first()
            .is_some_and(|w| st.restored.contains_key(&w.1))
    };
    let mut seen = Set::default();
    let mut stack = vec![w];
    seen.insert(w);
    while let Some(cur) = stack.pop() {
        for &u in uses.get(&cur).into_iter().flatten() {
            let (b, i) = match u {
                VgprUse::Phi(v) => {
                    if seen.insert(v) {
                        stack.push(v);
                    }
                    continue;
                }
                VgprUse::Inst(b, i) => (b, i),
            };
            let inst = &p.blocks[b].insts[i];
            match inst.name() {
                "v_writelane_b32" => {
                    let Fields::Valu(v) = &inst.fields else {
                        return false;
                    };
                    let Some(crate::gfx10::Operand::Vector { reg, .. }) = v.dst else {
                        return false;
                    };
                    // `cur` only as the VGPR the lane is written into.
                    if inst.read(Reg::V(reg)) != Some(cur)
                        || inst
                            .reads
                            .iter()
                            .any(|&(r, x)| x == cur && r != Reg::V(reg))
                    {
                        return false;
                    }
                    let Some(next) = inst.write(Reg::V(reg)) else {
                        return false;
                    };
                    if seen.insert(next) {
                        stack.push(next);
                    }
                }
                "v_readlane_b32" => {
                    if !restored(inst, st) {
                        return false;
                    }
                    if !s.inside[b] {
                        let before = prev_p.blocks.get(b).and_then(|x| x.insts.get(i));
                        let same = before.filter(|x| x.machine.offset == inst.machine.offset);
                        if !same.is_some_and(|x| restored(x, prev_st)) {
                            return false;
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// Whether, in the program `p` that [`ir::walk::walked`] made from
/// `prev_p`, a lane outside the EXEC a left-out skip tested does nothing in
/// the skip's region (the module notes, 2).
///
/// A loop in the region joins EXEC at its head, and the join is a mask of
/// its own to the structure pass. Such joins are taken by induction over
/// the lane's steps ([`inside`]): a join holds no lane outside the tested
/// EXEC if no mask it takes in does, the other joins being granted.
///
/// With `whole_wave` (`Options::halves_whole_wave`; the module notes,
/// "Whole-wave code") such a lane may also run vector arithmetic of the
/// region, where nothing after the region reads what it leaves in its
/// VGPRs ([`unread_after`]).
///
/// `v_writelane_b32` writes its lane whatever EXEC is, on the console and
/// in `lower`, so it is judged as running in every lane, unless it only
/// parks SGPRs ([`pure_spill_write`]).
pub(super) fn idle(
    p: &ir::Program,
    st: &Structured,
    prev_p: &ir::Program,
    prev_st: &Structured,
    skips: &[Skip],
    whole_wave: bool,
) -> bool {
    let mask = |v| {
        let known = st.masks.get(&v).or_else(|| st.other.get(&v));
        known.or_else(|| st.joined.get(&v)).copied()
    };
    let mut uses: Option<Map<ir::Value, Vec<VgprUse>>> = None;
    skips.iter().all(|s| {
        let Some(tested) = mask(s.exec) else {
            return false;
        };
        let joins = inside(p, st, s, tested, &mask);
        // Whether a lane at block `at` can meet `runs` outside that EXEC.
        let outside = |at: usize, runs: Bool| {
            let mut all = vec![(st.reach[at], true), (runs, true), (tested, false)];
            all.extend(joins.iter().map(|j| (*j, false)));
            st.bools.meet(&all)
        };
        // VGPRs whole-wave code of the region writes in such a lane.
        let mut written = Vgprs::default();
        for (x, block) in p.blocks.iter().enumerate().filter(|(x, _)| s.inside[*x]) {
            for (i, inst) in block.insts.iter().enumerate() {
                if matches!(
                    inst.fields,
                    Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
                ) {
                    continue;
                }
                if inst.name() == "v_writelane_b32" {
                    let vgprs = inst.writes.iter().filter(|w| matches!(w.0, Reg::V(_)));
                    let parks = vgprs.clone().all(|&(_, w)| {
                        let u = uses.get_or_insert_with(|| vgpr_uses(p));
                        pure_spill_write((p, st), (prev_p, prev_st), s, u, w)
                    });
                    if parks {
                        continue;
                    }
                    if outside(x, Bool::TRUE) {
                        if !whole_wave {
                            return false;
                        }
                        for &(reg, _) in vgprs {
                            if let Reg::V(v) = reg {
                                written.insert(v);
                            }
                        }
                    }
                    continue;
                }
                if inst.read(Reg::S(EXEC)).is_none() {
                    if inst.writes.iter().any(|w| matches!(w.0, Reg::V(_))) {
                        return false;
                    }
                    continue;
                }
                if outside(x, st.guards[x][i].unwrap_or(Bool::TRUE)) {
                    // Only arithmetic: no memory, no LDS.
                    if !(whole_wave && matches!(inst.fields, Fields::Valu(_))) {
                        return false;
                    }
                    for &(reg, _) in &inst.writes {
                        if let Reg::V(v) = reg {
                            written.insert(v);
                        }
                    }
                }
            }
        }
        let unread = written.is_empty()
            || s.join.is_none_or(|j| unread_after(p, st, j, &written));
        unread
            && s.leaves
                .iter()
                .all(|&(x, e)| mask(e).is_some_and(|m| !outside(x, m)))
    })
}

/// The loops of the skips' regions in the walked program `p` that a lane
/// outside the EXEC its skip tested enters and never leaves (the module
/// notes): sets of blocks it goes round with no way out it can take, as
/// far as `st.bools` can tell (where it cannot, a way counts as one).
/// Counted as those it would leave by the iteration limit on an
/// unconditional back edge (`s_branch` to a block before it, so ending the
/// lane's program) and those with only conditional back edges.
fn stalls(p: &ir::Program, st: &Structured, skips: &[Skip]) -> [u32; 2] {
    let mask = |v| {
        let known = st.masks.get(&v).or_else(|| st.other.get(&v));
        known.or_else(|| st.joined.get(&v)).copied()
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        rpo[b] = n;
    }
    let mut found = [0u32; 2];
    for s in skips {
        let Some(tested) = mask(s.exec) else {
            continue;
        };
        let joins = inside(p, st, s, tested, &mask);
        // The blocks a lane outside `tested` can go to from `x` (`None`:
        // out of the program).
        let ways = |x: usize| -> Vec<Option<usize>> {
            let can = |when: Bool, holds: bool| {
                let mut all = vec![(st.reach[x], true), (when, holds), (tested, false)];
                all.extend(joins.iter().map(|j| (*j, false)));
                st.bools.meet(&all)
            };
            match st.exits[x] {
                LaneExit::Jump(t) => vec![Some(t)],
                LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } => [(true, taken), (false, not_taken)]
                    .into_iter()
                    .filter(|&(holds, _)| can(when, holds))
                    .map(|(_, t)| Some(t))
                    .collect(),
                LaneExit::End | LaneExit::Indirect => vec![None],
            }
        };
        // The region's blocks such a lane reaches from the skip.
        let n = p.blocks.len();
        let mut reached = vec![false; n];
        let mut out: Vec<Vec<Option<usize>>> = vec![Vec::new(); n];
        let mut stack: Vec<usize> = ways(s.at).into_iter().flatten().filter(|&t| s.inside[t]).collect();
        while let Some(x) = stack.pop() {
            if std::mem::replace(&mut reached[x], true) {
                continue;
            }
            out[x] = ways(x);
            stack.extend(out[x].iter().flatten().filter(|&&t| s.inside[t] && !reached[t]));
        }
        for c in components(&reached, &out) {
            let held = c.iter().all(|&x| {
                out[x].iter().all(|t| t.is_some_and(|t| c.contains(&t)))
            });
            let cycle = c.len() > 1 || out[c[0]].contains(&Some(c[0]));
            if !(held && cycle) {
                continue;
            }
            let ending = c.iter().any(|&x| {
                matches!(st.exits[x], LaneExit::Jump(t) if c.contains(&t) && rpo[t] <= rpo[x])
            });
            found[usize::from(!ending)] += 1;
        }
    }
    found
}

/// The strongly connected components of the blocks `reached`, over the
/// ways `out` (a way out of the program, or to a block not reached, joins
/// none), each as its blocks (Kosaraju's, without recursion).
fn components(reached: &[bool], out: &[Vec<Option<usize>>]) -> Vec<Vec<usize>> {
    let n = reached.len();
    let next = |x: usize| out[x].iter().flatten().copied().filter(|&t| reached[t]);
    // Finishing order of a depth-first search over the ways.
    let mut seen = vec![false; n];
    let mut finished = Vec::new();
    for root in (0..n).filter(|&b| reached[b]) {
        if std::mem::replace(&mut seen[root], true) {
            continue;
        }
        let mut stack = vec![(root, next(root).collect::<Vec<_>>())];
        while let Some((x, todo)) = stack.last_mut() {
            if let Some(t) = todo.pop() {
                if !std::mem::replace(&mut seen[t], true) {
                    let ways = next(t).collect();
                    stack.push((t, ways));
                }
            } else {
                finished.push(*x);
                stack.pop();
            }
        }
    }
    // Then over the ways reversed, latest finished first.
    let mut back = vec![Vec::new(); n];
    for x in (0..n).filter(|&b| reached[b]) {
        for t in next(x) {
            back[t].push(x);
        }
    }
    let mut taken = vec![false; n];
    let mut all = Vec::new();
    for &root in finished.iter().rev() {
        if std::mem::replace(&mut taken[root], true) {
            continue;
        }
        let mut c = vec![root];
        let mut stack = vec![root];
        while let Some(x) = stack.pop() {
            for &q in &back[x] {
                if !std::mem::replace(&mut taken[q], true) {
                    c.push(q);
                    stack.push(q);
                }
            }
        }
        all.push(c);
    }
    all
}

/// The lane-mask joins in the region of `s` (each as its own mask, an
/// [`Atom::Phi`]) that hold no lane outside `tested`: all of them taken to
/// hold first, then those taken out one of whose incoming masks is unknown
/// or can, on its edge and with the others still granted, hold a lane
/// outside `tested`, until none is. What is left holds at every step of a
/// lane: a join's value is one of its incoming masks, made of masks that
/// held it before.
fn inside(
    p: &ir::Program,
    st: &Structured,
    s: &Skip,
    tested: Bool,
    mask: &dyn Fn(ir::Value) -> Option<Bool>,
) -> Vec<Bool> {
    let own = |f: &ir::Phi| {
        mask(f.value).filter(|m| {
            matches!(st.bools.node(*m), Some((Atom::Phi(v), Bool::FALSE, Bool::TRUE)) if v == f.value)
        })
    };
    let mut joins: Vec<(usize, &ir::Phi, Bool)> = (0..p.blocks.len())
        .filter(|b| s.inside[*b])
        .flat_map(|b| p.blocks[b].phis.iter().map(move |f| (b, f)))
        .filter_map(|(b, f)| own(f).map(|m| (b, f, m)))
        .collect();
    loop {
        let granted: Vec<(Bool, bool)> = joins.iter().map(|j| (j.2, false)).collect();
        let holds = |(b, f, _): &(usize, &ir::Phi, Bool)| {
            p.blocks[*b].preds.iter().zip(&f.args).all(|(&q, &a)| {
                mask(a).is_some_and(|m| {
                    let mut all = vec![(st.reach[q], true), (m, true), (tested, false)];
                    all.extend(&granted);
                    !st.bools.meet(&all)
                })
            })
        };
        let kept: Vec<_> = joins.iter().filter(|j| holds(j)).copied().collect();
        if kept.len() == joins.len() {
            return joins.iter().map(|j| j.2).collect();
        }
        joins = kept;
    }
}

/// A set of VGPRs, by number.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Vgprs([u64; 4]);

impl Vgprs {
    fn insert(&mut self, v: u8) {
        self.0[usize::from(v / 64)] |= 1 << (v % 64);
    }

    fn contains(&self, v: u8) -> bool {
        self.0[usize::from(v / 64)] >> (v % 64) & 1 == 1
    }

    fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }
}

/// Whether a lane that runs `inst` may keep some of the VGPRs it writes, or
/// makes their new value of the old one: a MAC, a 16-bit result, a byte or
/// word (SDWA), a lane whose DPP source is not there.
fn keeps_some(inst: &ir::Inst) -> bool {
    lower::halves::reads_destination(inst.name())
        || inst.name().contains("d16")
        || matches!(&inst.fields, Fields::Valu(v) if v.sdwa.is_some_and(|s| s.dst_sel < 6) || v.dpp.is_some())
}

/// Whether no lane reads, from block `join` on, a VGPR of `written` before
/// it writes it again itself (the module notes, "Whole-wave code"): what
/// whole-wave code left there in a lane that went round the region before
/// is never seen. A VGPR is read where an instruction names it as an
/// operand ([`ir::walk::operand_vgprs`]) or makes its new value of the old
/// one ([`keeps_some`]); a lane writes it where an
/// instruction runs in every lane that reaches it (no guard). A guarded
/// write keeps the old value in the lanes it skips, so it ends nothing; nor
/// does `v_writelane_b32`, which writes one lane whatever its guard.
/// Over every edge of the program and of its per-lane form, so over every
/// way a lane can go.
fn unread_after(p: &ir::Program, st: &Structured, join: usize, written: &Vgprs) -> bool {
    use crate::structure::LaneExit;
    let n = p.blocks.len();
    let mut uses = vec![Vgprs::default(); n];
    let mut ends = vec![Vgprs::default(); n];
    for (b, block) in p.blocks.iter().enumerate() {
        // VGPRs last written in this block under a guard, with the guard: a
        // read under the same guard reads what those lanes wrote.
        let mut by: Map<u8, Bool> = Map::default();
        for (i, inst) in block.insts.iter().enumerate() {
            if matches!(
                inst.fields,
                Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
            ) {
                continue;
            }
            let Some(mut operands) = ir::walk::operand_vgprs(inst, p.wave64) else {
                return false;
            };
            if keeps_some(inst) {
                operands.extend(inst.writes.iter().filter_map(|w| match w.0 {
                    Reg::V(v) => Some(v),
                    _ => None,
                }));
            }
            let guard = st.guards[b][i].filter(|g| *g != Bool::TRUE);
            for v in operands {
                if !ends[b].contains(v) && (guard.is_none() || by.get(&v) != guard.as_ref()) {
                    uses[b].insert(v);
                }
            }
            if inst.name() == "v_writelane_b32" {
                continue;
            }
            for &(reg, _) in &inst.writes {
                if let Reg::V(v) = reg {
                    match guard {
                        None => {
                            ends[b].insert(v);
                            by.remove(&v);
                        }
                        Some(g) => {
                            by.insert(v, g);
                        }
                    }
                }
            }
        }
    }
    let successors = |b: usize| {
        let mut s = p.blocks[b].exit.successors();
        match st.exits.get(b) {
            Some(LaneExit::Jump(t)) => s.push(*t),
            Some(LaneExit::Branch {
                taken, not_taken, ..
            }) => s.extend([*taken, *not_taken]),
            _ => {}
        }
        s
    };
    let mut live = vec![Vgprs::default(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut out = Vgprs::default();
            for t in successors(b) {
                for (o, l) in out.0.iter_mut().zip(live[t].0) {
                    *o |= l;
                }
            }
            let mut inn = Vgprs::default();
            for w in 0..4 {
                inn.0[w] = uses[b].0[w] | out.0[w] & !ends[b].0[w];
            }
            if inn != live[b] {
                live[b] = inn;
                changed = true;
            }
        }
    }
    (0..4).all(|w| live[join].0[w] & written.0[w] == 0)
}
