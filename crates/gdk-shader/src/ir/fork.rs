//! A program with some of its loops there twice, and a register that says
//! which of the two its lanes run (`emit::Options::hw_rays`, mac).
//!
//! What a loop is translated to can cost the lanes that have no use for it:
//! a walk that a ray query may answer (`emit::lower::rays`) looks at its
//! state in every step, and is slower than the plain one where no query
//! does. Here each such loop gets a copy, before SSA as the copies of
//! [`split_irreducible`] are, and in front of the two a block that goes to
//! one or the other by an SGPR the program does not have ([`Fork::reg`]),
//! which the emitter gives its value on entry. That value is the same all
//! through the program, so a lane is in copies only, or in none.

use super::*;

/// The program made, and what the emitter has to know of it.
pub(crate) struct Fork {
    /// Its first blocks are those of the program it was made of, in their
    /// order; [`Program::forked`] says how many.
    pub p: Program,
    /// The register that is not 0 where the loops themselves run, and 0
    /// where their copies do.
    pub reg: Reg,
}

/// `p` with each loop entered at one of `headers` forked. `None` where a
/// header is none, SCC lives into one, a loop has a group barrier (the waves
/// of a group may be sent different ways, and would wait at two), or no SGPR
/// is left.
pub(crate) fn forked(p: &Program, headers: &[usize]) -> Option<Fork> {
    let mut used: RegSet = [0; REGS.div_ceil(64)];
    p.inputs.iter().for_each(|i| insert(&mut used, i.0));
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let both = inst.reads.iter().chain(&inst.writes);
        both.for_each(|r| insert(&mut used, r.0));
    }
    // Past those a dispatch sets up (32 user SGPRs and what follows them).
    let code = (40..=105).rev().find(|&c| !contains(&used, Reg::S(c)))?;
    let reg = Reg::S(code);
    let order = reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let (live_in, _) = liveness(&p.blocks, &order);
    let n = p.blocks.len();
    let mut blocks = p.blocks.clone();
    for &h in headers {
        if contains(&live_in[h], Reg::Scc) {
            return None;
        }
        // The loop: what its back edges are reached from.
        let back = |b: usize| index[b] != usize::MAX && index[b] >= index[h];
        let mut copy = vec![usize::MAX; n];
        let mut copied = vec![h];
        copy[h] = blocks.len();
        let mut stack: Vec<usize> = p.blocks[h].preds.iter().copied().filter(|&b| back(b)).collect();
        if stack.is_empty() {
            return None;
        }
        while let Some(b) = stack.pop() {
            if copy[b] == usize::MAX {
                copy[b] = blocks.len() + copied.len();
                copied.push(b);
                stack.extend(p.blocks[b].preds.iter().filter(|&&q| index[q] != usize::MAX));
            }
        }
        if copied.iter().any(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier")) {
            return None;
        }
        // From the blocks as they are by now: a loop's way out may lead to
        // another one's fork.
        for &b in &copied {
            let mut block = blocks[b].clone();
            retarget(&mut block.exit, |s| match copy.get(s) {
                Some(&c) if c != usize::MAX => c,
                _ => s,
            });
            blocks.push(block);
        }
        let fork = blocks.len();
        for b in (0..fork).filter(|&b| b < n && copy[b] == usize::MAX || b >= n && b < copy[h]) {
            retarget(&mut blocks[b].exit, |s| if s == h { fork } else { s });
        }
        blocks.push(Block {
            offset: p.blocks[h].offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: choose(code, p.blocks[h].offset)?,
            exit: Exit::Branch { taken: h, not_taken: copy[h] },
        });
    }
    blocks.iter_mut().for_each(|b| b.phis.clear());
    link(&mut blocks);
    let before = blocks.len();
    split_irreducible(&mut blocks).ok()?;
    if blocks.len() != before {
        return None;
    }
    let mut q = walk::rename(blocks, p.wave64);
    q.thread_counts = p.thread_counts;
    q.per_lane_branches = p.per_lane_branches;
    q.forked = Some(n);
    Some(Fork { p: q, reg })
}

fn retarget(exit: &mut Exit, to: impl Fn(usize) -> usize) {
    match exit {
        Exit::Jump(s) => *s = to(*s),
        Exit::Branch { taken, not_taken } => {
            *taken = to(*taken);
            *not_taken = to(*not_taken);
        }
        Exit::End | Exit::Indirect => {}
    }
}

/// `s_cmp_lg_u32 s<code>, 0` and `s_cbranch_scc1`, at `offset`.
fn choose(code: u8, offset: usize) -> Option<Vec<Inst>> {
    let words = [0xBF07_8000 | u32::from(code), 0xBF85_0001, 0xBF81_0000, 0xBF81_0000];
    let bytes: Vec<u8> = words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
    let list = gfx10::decode(&bytes).ok()?;
    list.into_iter()
        .take(2)
        .map(|mut machine| {
            machine.offset = offset;
            let fields = machine.fields(false);
            let name = machine.name()?;
            let (reads, writes) = effects(&machine, &fields, name, 1, 256, None).ok()??;
            Some(Inst { machine, fields, reads, writes })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;
    /// `s_sub_u32 s8, s8, 1`, and `s_cbranch_scc0` back over it.
    const LOOP: [u32; 2] = [0x8088_8108, 0xBF84_FFFE];
    /// `s_cmp_eq_u32 s0, s1`, and `s_cselect_b32 s2, s2, s3`.
    const COMPARE: u32 = 0xBF06_0100;
    const SELECT: u32 = 0x8502_0302;

    fn build_words(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        build(&code, false, 16).unwrap()
    }

    /// The headers of `p`'s loops.
    fn headers(p: &Program) -> Vec<usize> {
        let order = reverse_postorder(&p.blocks);
        let at = |b| order.iter().position(|&o| o == b);
        (0..p.blocks.len()).filter(|&b| p.blocks[b].preds.iter().any(|&q| at(q) >= at(b))).collect()
    }

    /// The blocks a lane may run where `reg` is set (`chosen`) or 0.
    fn run(f: &Fork, chosen: bool) -> Vec<usize> {
        let (mut seen, mut stack) = (vec![false; f.p.blocks.len()], vec![0]);
        while let Some(b) = stack.pop() {
            if std::mem::replace(&mut seen[b], true) {
                continue;
            }
            let block = &f.p.blocks[b];
            match block.exit {
                Exit::Branch { taken, not_taken } if block.insts.iter().any(|i| i.read(f.reg).is_some()) => {
                    stack.push(if chosen { taken } else { not_taken });
                }
                exit => stack.extend(exit.successors()),
            }
        }
        (0..seen.len()).filter(|&b| seen[b]).collect()
    }

    /// Two loops in a row: a lane runs both as they are, or the copies of
    /// both, and either way the instructions it ran before.
    #[test]
    fn a_lane_runs_the_loops_or_their_copies() {
        let p = build_words(&[&[COMPARE, SELECT][..], &LOOP, &[COMPARE, SELECT], &LOOP, &[S_ENDPGM]].concat());
        let h = headers(&p);
        assert_eq!(h.len(), 2);
        let f = forked(&p, &h).expect("a fork");
        let n = p.blocks.len();
        assert_eq!(f.p.forked, Some(n));
        assert_eq!(f.p.blocks.len(), n + 4, "a copy and a choice for each loop of one block");
        assert_eq!(f.p.inputs.iter().filter(|i| i.0 == f.reg).count(), 1);
        let code = |of: &[usize]| -> Vec<usize> {
            let insts = of.iter().flat_map(|&b| f.p.blocks[b].insts.iter());
            let own = |i: &&Inst| !matches!(i.name(), "s_cmp_lg_u32" | "s_cbranch_scc1");
            let mut at: Vec<usize> = insts.filter(own).map(|i| i.machine.offset).collect();
            at.sort_unstable();
            at
        };
        let (with, without) = (run(&f, true), run(&f, false));
        assert!(h.iter().all(|b| with.contains(b) && !without.contains(b)));
        assert_eq!(code(&with), code(&without));
        let all: Vec<usize> = (0..n).collect();
        assert_eq!(code(&with), code(&all));
        assert!(with.iter().filter(|b| **b >= n).all(|b| !without.contains(b) || f.p.blocks[*b].insts.len() == 2));
        // One loop alone.
        let f = forked(&p, &h[1..]).expect("a fork");
        assert_eq!(f.p.blocks.len(), n + 2);
        assert!(run(&f, false).contains(&h[0]) && !run(&f, false).contains(&h[1]));
    }

    /// Not where the choice would change what the program has: SCC lives
    /// into the loop, or every SGPR is its own. Nor of what is no loop.
    #[test]
    fn what_is_not_forked() {
        // The loop's first instruction reads SCC.
        let body = [SELECT, LOOP[0], 0xBF84_FFFD];
        let p = build_words(&[&[COMPARE][..], &body, &[S_ENDPGM]].concat());
        assert!(forked(&p, &headers(&p)).is_none());
        let p = build_words(&[&[COMPARE, SELECT][..], &LOOP, &[S_ENDPGM]].concat());
        assert!(forked(&p, &headers(&p)).is_some());
        assert!(forked(&p, &[0]).is_none());
        // s_barrier in the loop, and before it.
        let p = build_words(&[&[COMPARE, SELECT, 0xBF8A_0000, LOOP[0], 0xBF84_FFFD][..], &[S_ENDPGM]].concat());
        assert!(forked(&p, &headers(&p)).is_none());
        let p = build_words(&[&[COMPARE, SELECT, 0xBF8A_0000][..], &LOOP, &[S_ENDPGM]].concat());
        assert!(forked(&p, &headers(&p)).is_some());
        // s_mov_b32 s<n>, 0
        let all: Vec<u32> = (40..=105).map(|n| 0xBE80_0380 | n << 16).collect();
        let but = |left: usize| {
            let some = [&all[..left], &all[left + 1..]].concat();
            build_words(&[&some[..], &LOOP, &[S_ENDPGM]].concat())
        };
        let p = but(7);
        assert_eq!(forked(&p, &headers(&p)).expect("one left").reg, Reg::S(47));
        let p = build_words(&[&all[..], &LOOP, &[S_ENDPGM]].concat());
        assert!(forked(&p, &headers(&p)).is_none());
    }
}
