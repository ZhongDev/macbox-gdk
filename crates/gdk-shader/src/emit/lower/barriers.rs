//! Where group barriers can go when the host splits a compute group into
//! waves the console's lockstep did not have: the blocks every lane of the
//! group runs together ([`in_step`]), and the barriers a group that is one
//! console wave needs between its lanes' LDS accesses
//! ([`split_wave_barriers`]).

use super::*;

/// Where a compute group that is one console wave needs group barriers
/// when the host splits it into narrower waves: (block, instruction) to
/// sync before, instruction index = the block's length for its end.
///
/// The console runs such a group in lockstep, so its compiler leaves out
/// the barriers between one lane's LDS access and another's. Here a read
/// (or atomic) of LDS that a write or atomic may have changed since the last
/// barrier gets one before it, and so does a write (or atomic) after a read
/// or atomic since then, so that it cannot overwrite what another lane has
/// yet to read. A write after a write, which the console orders too (the
/// later one is what stays), gets one as `mode` asks ([`LdsBarriers`]):
/// none with [`LdsBarriers::Needed`], as before; otherwise the two halves
/// could land their writes to one dword in either order. Barriers need
/// every lane of the group, so they go only in blocks every lane runs
/// together, the same number of times ([`in_step`]): once, or in a loop on
/// a count every host wave computes alike. Such a block that leads into
/// code only some lanes run syncs at its end where that code could
/// otherwise read a write, or overwrite a read or a write, made before it.
///
/// `None`: a read in divergent code may see a write made in divergent code
/// since the last barrier. A write in divergent code after a read or a
/// write there gets no barrier, as before, in every mode.
///
/// `step`: the program's [`in_step`], which a lowering keeps across its
/// retries.
pub(crate) fn split_wave_barriers(
    p: &Program,
    step: &[bool],
    mode: LdsBarriers,
) -> Option<Set<(usize, usize)>> {
    split_wave_barriers_in(p, step, false, mode)
}

/// [`split_wave_barriers`] with the blocks barriers may go in given
/// (`step`: every thread of the group that runs on runs them as often as
/// every other, [`super::lds_rounds`]); `strict`: also `None` where a write
/// in divergent code may overwrite what a read there has yet to see (never
/// for a write after a write, so that no `mode` refuses a program another
/// orders).
pub(crate) fn split_wave_barriers_in(
    p: &Program,
    step: &[bool],
    strict: bool,
    mode: LdsBarriers,
) -> Option<Set<(usize, usize)>> {
    /// LDS accesses since the last barrier.
    #[derive(Clone, Copy, Default, PartialEq)]
    struct Since {
        read: bool,
        written: bool,
    }
    impl Since {
        fn or(self, o: Since) -> Since {
            Since {
                read: self.read || o.read,
                written: self.written || o.written,
            }
        }
    }
    // (reads, writes) of an LDS access; an atomic does both.
    let access = |inst: &Inst| {
        let name = inst.name();
        if !matches!(inst.fields, Fields::Ds { .. })
            || name.starts_with("ds_swizzle")
            || name.contains("permute")
        {
            return None;
        }
        Some((
            !name.starts_with("ds_write"),
            !name.starts_with("ds_read"),
        ))
    };
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    let divergent_writes = (0..n).any(|b| {
        !step[b]
            && p.blocks[b]
                .insts
                .iter()
                .any(|i| access(i).is_some_and(|(_, w)| w))
    });
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out = vec![Since::default(); n];
    loop {
        let mut at = Set::default();
        let mut changed = false;
        for &b in &order {
            let mut since = p.blocks[b]
                .preds
                .iter()
                .fold(Since::default(), |a, &q| a.or(out[q]));
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.name() == "s_barrier" {
                    since = Since::default();
                }
                let Some((reads, writes)) = access(inst) else {
                    continue;
                };
                // A read of what another lane may have written; a write over
                // what another lane may have yet to read.
                let stale = reads && since.written;
                let early = writes && since.read;
                // A write over what another lane may have written (the
                // console keeps the later one); with `All`, any access after
                // another. Where no barrier can go, as before.
                let more = match mode {
                    LdsBarriers::Needed => false,
                    LdsBarriers::WriteAfterWrite => writes && since.written,
                    LdsBarriers::All => since.read || since.written,
                };
                if stale || early || (more && step[b]) {
                    if step[b] {
                        at.insert((b, i));
                        since = Since::default();
                    } else if stale || strict {
                        return None;
                    }
                }
                since = since.or(Since {
                    read: reads,
                    written: writes,
                });
            }
            // Open reads matter where divergent code may write over them;
            // with `All`, whatever follows.
            let open = match mode {
                LdsBarriers::All => since.read,
                _ => since.read && divergent_writes,
            };
            if step[b] && succ(b).iter().any(|&s| !step[s]) && (since.written || open) {
                at.insert((b, p.blocks[b].insts.len()));
                since = Since::default();
            }
            // What reaches a block only grows, so this ends; barriers placed
            // for more than reaches it are still right.
            let since = out[b].or(since);
            changed |= std::mem::replace(&mut out[b], since) != since;
        }
        if !changed {
            return Some(at);
        }
    }
}

/// Per block, whether every lane of the group runs it together, the same
/// number of times, however the host splits the group into waves, so that a
/// group barrier can go there: outside the region of every branch whose
/// condition may differ between waves ([`halves::branch_regions`]). That is
/// a per-lane branch, or one on a scalar not computed alike in every wave.
/// Every block each lane runs once ([`once_per_lane`]) is one; so is a loop
/// whose count every wave computes alike, from the group's inputs,
/// constants and scalar loads through scalar code (not from lane masks,
/// other lanes' values or hardware state). Such a scalar is the same in
/// every console wave of the group too.
///
/// Scalars are assumed alike until shown otherwise (a loop counter needs
/// itself), and the regions and the scalars are narrowed together to a
/// fixed point. With an indirect branch, the blocks each lane runs once.
pub(crate) fn in_step(p: &Program, st: &Structured) -> Vec<bool> {
    let step = in_step_sweeps(p, st).0;
    // Tests: every program a test lowers gets the reference's answer (the
    // small ones: the reference is quadratic, and the benchmarks are large).
    #[cfg(test)]
    if p.blocks
        .iter()
        .map(|b| b.insts.len() + b.phis.len())
        .sum::<usize>()
        <= 400
    {
        assert_eq!(
            step,
            in_step_reference(p, st),
            "in_step differs from its reference"
        );
    }
    step
}

/// [`in_step`], and the sweeps over the program it took.
///
/// The greatest fixed point, worked out in place over tables indexed by
/// value: a value leaves `alike` once its definition fails, and the sweeps
/// go in reverse postorder, so a chain of scalar code from a value not alike
/// falls in one sweep (one more per loop that feeds it back). Narrowing the
/// whole set once per round ([`in_step_reference`]) took a round per link of
/// such a chain, quadratic in a long unrolled one. The start (every scalar
/// input and phi, and the scalar writes of instructions that read scalars
/// only, no lane masks, and compute what every wave can) holds the fixed
/// point; a value leaves only when its definition fails under a set that
/// still holds it (`step` only grows with `alike`); and the sweeps stop when
/// one changes nothing. So the answer is the reference's.
pub(crate) fn in_step_sweeps(p: &Program, st: &Structured) -> (Vec<bool>, usize) {
    let Some(regions) = halves::branch_regions(st) else {
        return (once_per_lane(p), 0);
    };
    let n = p.blocks.len();
    let scalar = |r: Reg| matches!(r, Reg::S(_) | Reg::Scc);
    // Not EXEC or VCC: lane masks.
    let mask = |r: Reg| matches!(r, Reg::S(k) if [EXEC, EXEC + 1, VCC, VCC + 1].contains(&k));
    // Scalar writes no host wave can compute alike: other lanes' values,
    // hardware state, atomics, coherent loads (the group may write them).
    let own = |inst: &Inst| {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { .. } => {
                name.starts_with("s_getreg")
                    || name.starts_with("s_sendmsg")
                    || name.contains("waveid")
            }
            Fields::Smem { cache, .. } => {
                !(name.starts_with("s_load") || name.starts_with("s_buffer_load")) || cache.glc
            }
            _ => true,
        }
    };
    // Values are numbered densely from 0 (`ir`), each written once.
    let mut values = 0;
    let mut bump = |v: Value| values = values.max(v.0 as usize + 1);
    for &(_, v) in &p.inputs {
        bump(v);
    }
    for block in &p.blocks {
        for phi in &block.phis {
            bump(phi.value);
            phi.args.iter().for_each(|&a| bump(a));
        }
        for inst in &block.insts {
            inst.reads
                .iter()
                .chain(&inst.writes)
                .for_each(|&(_, v)| bump(v));
        }
    }
    // Regions of branches on a lane or on something no scalar code computes
    // are never in step; the rest are while their scalars are alike.
    let mut divergent = vec![false; n];
    let mut on_scalars: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for (d, region) in &regions {
        let LaneExit::Branch { when, .. } = st.exits[*d] else {
            continue;
        };
        let scalars: Option<Vec<usize>> = st
            .bools
            .support(when)
            .into_iter()
            .map(|a| match a {
                Atom::Uniform(v) => {
                    bump(v);
                    Some(v.0 as usize)
                }
                _ => None,
            })
            .collect();
        let blocks = region
            .iter()
            .enumerate()
            .filter_map(|(b, &r)| r.then_some(b));
        match scalars {
            None => blocks.for_each(|b| divergent[b] = true),
            Some(scalars) => {
                let blocks: Vec<usize> = blocks.collect();
                if !blocks.is_empty() {
                    on_scalars.push((scalars, blocks));
                }
            }
        }
    }
    let mut input = vec![false; values];
    let mut alike = vec![false; values];
    for &(r, v) in &p.inputs {
        if scalar(r) {
            input[v.0 as usize] = true;
            alike[v.0 as usize] = true;
        }
    }
    // Per block, the instructions that can write a value alike.
    let mut kept: Vec<Vec<usize>> = Vec::with_capacity(n);
    for block in &p.blocks {
        for phi in block.phis.iter().filter(|f| scalar(f.reg)) {
            alike[phi.value.0 as usize] = true;
        }
        let mut can = Vec::new();
        for (i, inst) in block.insts.iter().enumerate() {
            if !own(inst)
                && inst.reads.iter().all(|&(r, _)| scalar(r) && !mask(r))
                && inst.writes.iter().any(|&(r, _)| scalar(r))
            {
                for &(r, w) in &inst.writes {
                    if scalar(r) {
                        alike[w.0 as usize] = true;
                    }
                }
                can.push(i);
            }
        }
        kept.push(can);
    }
    // Unreachable blocks last.
    let mut order = crate::ir::reverse_postorder(&p.blocks);
    if order.len() < n {
        let mut listed = vec![false; n];
        order.iter().for_each(|&b| listed[b] = true);
        order.extend((0..n).filter(|&b| !listed[b]));
    }
    let mut step = vec![true; n];
    let mut sweeps = 0;
    loop {
        sweeps += 1;
        for (s, &d) in step.iter_mut().zip(&divergent) {
            *s = !d;
        }
        for (scalars, blocks) in &on_scalars {
            if !scalars.iter().all(|&v| alike[v]) {
                blocks.iter().for_each(|&b| step[b] = false);
            }
        }
        let mut changed = false;
        let mut narrow = |v: Value, alike: &mut [bool]| {
            let v = v.0 as usize;
            if alike[v] && !input[v] {
                alike[v] = false;
                changed = true;
            }
        };
        for &b in &order {
            let block = &p.blocks[b];
            // Every host wave enters by the same edge.
            let entered = step[b] && block.preds.iter().all(|&q| step[q]);
            for phi in &block.phis {
                if !entered || !phi.args.iter().all(|a| alike[a.0 as usize]) {
                    narrow(phi.value, &mut alike);
                }
            }
            for &i in &kept[b] {
                let inst = &block.insts[i];
                if !inst.reads.iter().all(|&(_, v)| alike[v.0 as usize]) {
                    for &(r, w) in &inst.writes {
                        if scalar(r) {
                            narrow(w, &mut alike);
                        }
                    }
                }
            }
        }
        if !changed {
            return (step, sweeps);
        }
    }
}

/// [`in_step`] as it was worked out before [`in_step_sweeps`]: the whole
/// set narrowed once per round, a round per link of a chain. Kept for the
/// tests, which check that both give the same answer.
#[cfg(test)]
pub(crate) fn in_step_reference(p: &Program, st: &Structured) -> Vec<bool> {
    let Some(regions) = halves::branch_regions(st) else {
        return once_per_lane(p);
    };
    let n = p.blocks.len();
    let scalar = |r: Reg| matches!(r, Reg::S(_) | Reg::Scc);
    // Not EXEC or VCC: lane masks.
    let mask = |r: Reg| matches!(r, Reg::S(k) if [EXEC, EXEC + 1, VCC, VCC + 1].contains(&k));
    // Scalar writes no host wave can compute alike: other lanes' values,
    // hardware state, atomics, coherent loads (the group may write them).
    let own = |inst: &Inst| {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { .. } => {
                name.starts_with("s_getreg")
                    || name.starts_with("s_sendmsg")
                    || name.contains("waveid")
            }
            Fields::Smem { cache, .. } => {
                !(name.starts_with("s_load") || name.starts_with("s_buffer_load")) || cache.glc
            }
            _ => true,
        }
    };
    let mut alike: Set<Value> = p
        .inputs
        .iter()
        .filter(|(r, _)| scalar(*r))
        .map(|(_, v)| *v)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis
                .iter()
                .filter(|f| scalar(f.reg))
                .map(|f| f.value)
                .chain(
                    b.insts
                        .iter()
                        .flat_map(|i| i.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1)),
                )
        }))
        .collect();
    loop {
        let mut step = vec![true; n];
        for (d, region) in &regions {
            let LaneExit::Branch { when, .. } = st.exits[*d] else {
                continue;
            };
            let together = st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(v) if alike.contains(v)));
            if !together {
                for (b, &r) in region.iter().enumerate() {
                    step[b] &= !r;
                }
            }
        }
        let mut next: Set<Value> = p
            .inputs
            .iter()
            .filter(|(r, _)| scalar(*r))
            .map(|(_, v)| *v)
            .collect();
        for (b, block) in p.blocks.iter().enumerate() {
            // Every host wave enters by the same edge.
            let entered = step[b] && block.preds.iter().all(|&q| step[q]);
            for phi in &block.phis {
                if scalar(phi.reg) && entered && phi.args.iter().all(|a| alike.contains(a)) {
                    next.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let from = inst
                    .reads
                    .iter()
                    .all(|&(r, v)| scalar(r) && !mask(r) && alike.contains(&v));
                if from && !own(inst) {
                    next.extend(inst.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
                }
            }
        }
        if next.len() == alike.len() {
            return step;
        }
        alike = next;
    }
}

/// Per block, whether each lane of the group runs it exactly once: no cycle
/// passes through it, and every path from the entry to an end does. A group
/// barrier needs every lane of the group, so it can go only in these.
pub(crate) fn once_per_lane(p: &Program) -> Vec<bool> {
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    // Blocks reachable from `from`'s successors (or from `from` itself when
    // `start`), never entering `avoid`.
    let reach = |from: usize, start: bool, avoid: Option<usize>| {
        let mut seen = vec![false; n];
        let mut stack = if start { vec![from] } else { succ(from) };
        while let Some(b) = stack.pop() {
            if Some(b) == avoid || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            stack.extend(succ(b));
        }
        seen
    };
    (0..n)
        .map(|b| {
            let ends_around = b != 0
                && reach(0, true, Some(b))
                    .iter()
                    .enumerate()
                    .any(|(q, &r)| r && succ(q).is_empty());
            !reach(b, false, None)[b] && !ends_around
        })
        .collect()
}
