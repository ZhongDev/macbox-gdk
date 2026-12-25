//! The mask a program holds against an instance's own, proven from its code
//! (`emit::lower::rays` gives it to the ray query).
//!
//! A walk reads an instance node, ands its mask byte with the ray's and goes
//! past the instance where nothing is left. A query given the ray's mask
//! never finds such an instance, so the program does not come to it at all.
//! That is the same only if coming to it leaves no trace, which is what is
//! shown here, over one turn of the walk's loop:
//!
//! * the ray's mask ([`Mask`]) is a constant, or made of values from before
//!   the loop;
//! * the dword it is held against is dword `j` of a load at the node, and
//!   dword `j + 2` of the same load goes into what the program walks next
//!   where the test passes. That is the instance's root, at +56, so the
//!   first is the one at +48 with the mask in its top byte;
//! * the turn is followed from its start through the node test to the first
//!   block (`J`) that every lane comes to whose node is an instance and
//!   refused, and every lane whose node is a box with no child the ray
//!   meets. Nothing is stored on the refused lane's way. What it has at `J`
//!   is what it had at the node test, or what the other has: a box like that
//!   is what a query does not come to either;
//! * no store, address or branch after `J`, in this turn or any later, reads
//!   anything else ([`Rest`]): registers left over that are written before
//!   they are read again. What depends on the node's pointer counts as such.
//!
//! What is not understood is different from everything, itself in the other
//! lane included, and so ends in a refusal wherever it matters.
//!
//! Not looked for: a program that keeps the pointer a node was popped by,
//! and reads the root from there later without the test.

use super::*;
use crate::ir::{Block, M0};

/// How deep a [`Mask`] may be made of others.
const DEEP: usize = 4;
/// Blocks a loop may have.
const LONG: usize = 1024;

/// A ray's mask: its low 8 bits.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Mask {
    Is(u32),
    /// A value from before the loop.
    Value(Value),
    And(Box<[Mask; 2]>),
    /// `width` (1 to 32) bits of another from bit `at` on.
    Bits { of: Box<Mask>, at: u32, width: u32 },
}

/// What is known of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Of {
    Nothing,
    Is(u32),
    NotZero,
    /// A node's pointer, of this type.
    Node(u32),
    /// Dword `.1` of the load `.0`.
    Dword((usize, usize), usize),
    /// Its top byte.
    Top((usize, usize), usize),
    /// Made of what is there before the loop.
    Mask(Mask),
}

/// A value in one of the lanes followed: two with the same `id` are equal.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Val {
    id: u64,
    of: Of,
    /// Made of the node's pointer.
    node: bool,
    /// Made of the load dword [`Lane::root`] names.
    root: bool,
}

fn hash(of: &[u64]) -> u64 {
    let mut h = Fx::default();
    of.iter().for_each(|&x| h.write_u64(x));
    let x = h.finish();
    (x ^ x >> 32).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ x >> 29
}

fn known(x: u32) -> Val {
    Val { id: hash(&[1, u64::from(x)]), of: Of::Is(x), node: false, root: false }
}

/// The lane followed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// At an instance, as far as is known by its type.
    Instance,
    /// Where this value is 0, or is not.
    Masked(Value, bool),
    /// At a box none of whose children the ray meets.
    Missed,
}

struct Loop<'a> {
    p: &'a Program,
    st: &'a Structured,
    /// The loop's blocks in reverse postorder, its header first.
    order: Vec<usize>,
    idom: Vec<usize>,
    /// The node test, and the node's pointer.
    site: (usize, usize),
    node: Value,
    /// The values made in the loop.
    inside: Set<Value>,
}

/// One turn, as a lane of one kind takes it.
struct Lane<'a> {
    l: &'a Loop<'a>,
    kind: Kind,
    root: Option<((usize, usize), usize)>,
    vals: Map<Value, Val>,
    /// The ways it may go.
    edges: Set<(usize, usize)>,
    /// Blocks it may leave more than one way, and by what.
    forks: Map<usize, u64>,
    /// Blocks with a store it may do after the node test.
    stores: Set<usize>,
}

/// The registers `op` names.
fn regs(op: &Operand) -> Vec<Reg> {
    match *op {
        Operand::Scalar { code: NULL, .. } => Vec::new(),
        Operand::Scalar { code, dwords } => (0..dwords).map(|k| Reg::S(code + k)).collect(),
        Operand::Vector { reg, dwords } => (0..dwords).map(|k| Reg::V(reg.wrapping_add(k))).collect(),
        _ => Vec::new(),
    }
}

/// Whether `inst` does no more than write its registers, in each lane from
/// that lane's.
fn plain(inst: &Inst) -> bool {
    let name = inst.name();
    let load = name.contains("_load_") && !name.contains("_lds_");
    match &inst.fields {
        Fields::Valu(v) => v.dpp.is_none() && !crosses(name),
        Fields::Sop { .. } | Fields::Smem { .. } => !crosses(name),
        Fields::Flat { lds, .. } => load && !lds,
        Fields::Buffer { lds, tfe, .. } => load && !lds && !tfe,
        Fields::Ds { gds, .. } => name.starts_with("ds_read") && !gds,
        Fields::Image { .. } => name.starts_with("image_load") || name.starts_with("image_bvh"),
        _ => false,
    }
}

/// Instructions that look at other lanes, or do what no register says.
fn crosses(name: &str) -> bool {
    ["lane", "movrel", "permute", "interp", "gpr_idx", "_set", "getreg", "memtime", "swappc", "getpc", "pops", "wqm", "quadmask"]
        .iter()
        .any(|x| name.contains(x))
}

/// A vector instruction with nothing on its operands.
fn bare(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Valu(v) => {
            v.neg | v.abs | v.neg_hi | v.opsel | v.omod == 0 && !v.clamp && v.sdwa.is_none() && v.dpp.is_none()
        }
        Fields::Sop { .. } => true,
        _ => false,
    }
}

/// The operands read, but for EXEC and the old values of what is written.
fn operands(inst: &Inst) -> Vec<Operand> {
    let some = |x: &[&Option<Operand>]| x.iter().filter_map(|x| **x).collect::<Vec<_>>();
    match &inst.fields {
        Fields::Sop { src, .. } => src.clone(),
        Fields::Smem { base, soffset, .. } => vec![*base, *soffset],
        Fields::Valu(v) => v.src.clone(),
        Fields::Ds { addr, data, .. } => [some(&[addr]), data.clone()].concat(),
        Fields::Buffer { addr, rsrc, soffset, .. } => vec![*addr, *rsrc, *soffset],
        Fields::Image { addr, rsrc, sampler, .. } => [&addr[..], &[*rsrc], &some(&[sampler])].concat(),
        Fields::Flat { addr, saddr, .. } => some(&[addr, saddr]),
        _ => Vec::new(),
    }
}

/// The values of `inst`'s operands, and those it has unseen: SCC, M0, and a
/// scalar's own old value. All it reads but for EXEC, where it does more
/// than write its registers and is no LDS access.
fn read(inst: &Inst) -> Vec<Value> {
    let exec = |r: Reg| r == Reg::S(EXEC) || r == Reg::S(EXEC + 1);
    if !plain(inst) && !matches!(inst.fields, Fields::Ds { .. }) {
        return inst.reads.iter().filter(|r| !exec(r.0)).map(|r| r.1).collect();
    }
    let mut of: Vec<Value> = operands(inst).iter().flat_map(regs).filter_map(|r| inst.read(r)).collect();
    for &(reg, v) in &inst.reads {
        if !matches!(reg, Reg::V(_)) && !exec(reg) && !of.contains(&v) {
            of.push(v);
        }
    }
    of
}

impl Lane<'_> {
    fn val(&self, v: Value) -> Val {
        self.vals.get(&v).cloned().unwrap_or_else(|| self.outside(v))
    }

    /// A value from before the loop, or a turn's beginning.
    fn outside(&self, v: Value) -> Val {
        let mask = self.l.st.masks.contains_key(&v) || self.l.st.other.contains_key(&v);
        let of = if mask || self.l.inside.contains(&v) { Of::Nothing } else { Of::Mask(Mask::Value(v)) };
        Val { id: hash(&[2, u64::from(v.0)]), of, node: false, root: false }
    }

    fn operand(&self, inst: &Inst, op: &Operand) -> Option<Val> {
        if let Some(x) = lane_of(*op) {
            return Some(known(x));
        }
        match regs(op)[..] {
            [reg] => inst.read(reg).map(|v| self.val(v)),
            _ => None,
        }
    }

    /// What `b` is in this lane.
    fn bit(&self, b: Bool) -> Val {
        self.bit_in(b, &mut Map::default())
    }

    fn bit_in(&self, b: Bool, memo: &mut Map<Bool, Val>) -> Val {
        let Some((atom, lo, hi)) = self.l.st.bools.node(b) else {
            return known(u32::from(b == Bool::TRUE));
        };
        if let Some(v) = memo.get(&b) {
            return v.clone();
        }
        let at = match atom {
            Atom::Lane(v) | Atom::Uniform(v) => self.val(v),
            // Joined masks and the like: the same as itself, until the
            // lanes part.
            Atom::Phi(v) | Atom::Quad(v) | Atom::Opaque(v) => {
                let mut x = self.vals.get(&v).cloned().unwrap_or_else(|| self.outside(v));
                x.id = hash(&[3, x.id]);
                x.of = Of::Nothing;
                x
            }
            Atom::Constant(x) => Val { id: hash(&[4, x]), of: Of::Nothing, node: false, root: false },
        };
        let r = match at.of {
            Of::Is(0) => self.bit_in(lo, memo),
            Of::Is(_) => self.bit_in(hi, memo),
            _ => {
                let (lo, hi) = (self.bit_in(lo, memo), self.bit_in(hi, memo));
                if lo.id == hi.id {
                    lo
                } else {
                    join(&[5], &[at, lo, hi])
                }
            }
        };
        memo.insert(b, r.clone());
        r
    }

    /// The lane's bit of the mask in `v`, or what `v` is.
    fn mask_or_val(&self, v: Value) -> Val {
        let st = self.l.st;
        match st.masks.get(&v).or_else(|| st.other.get(&v)) {
            Some(&b) => self.bit(b),
            None => self.val(v),
        }
    }

    /// What `inst` at `at` writes to its first register, where that is
    /// known.
    fn fold(&self, inst: &Inst) -> Option<Val> {
        if !bare(inst) {
            return None;
        }
        let src = operands(inst);
        let name = inst.name();
        if name == "v_cndmask_b32" {
            let bit = self.mask_or_val(inst.read(*regs(src.get(2)?).first()?)?);
            let [no, yes] = [self.operand(inst, &src[0])?, self.operand(inst, &src[1])?];
            return match bit.of {
                Of::Is(0) => Some(no),
                Of::Is(_) => Some(yes),
                _ if no.id == yes.id => Some(no),
                _ => None,
            };
        }
        let of: Vec<Val> = src.iter().map(|op| self.operand(inst, op)).collect::<Option<_>>()?;
        if let ("v_mov_b32" | "s_mov_b32", [x]) = (name, &of[..]) {
            return Some(x.clone());
        }
        let [a, b] = &of[..] else { return None };
        let bits = |f: &dyn Fn(u32, u32) -> u32| match (&a.of, &b.of) {
            (&Of::Is(a), &Of::Is(b)) => Some(known(f(a, b))),
            _ => None,
        };
        let made = |m: Mask| (m.depth() <= DEEP).then(|| Val { of: Of::Mask(m), ..join(&[name_id(name)], &of) });
        let mask = |x: &Val| match &x.of {
            Of::Mask(m) => Some(m.clone()),
            Of::Is(k) => Some(Mask::Is(*k)),
            _ => None,
        };
        let some = |at: u32, width: u32| match &a.of {
            Of::Mask(of) if width > 0 => made(Mask::Bits { of: Box::new(of.clone()), at, width: width.min(32 - at) }),
            _ => None,
        };
        match name {
            "v_and_b32" | "s_and_b32" => match (&a.of, &b.of) {
                (&Of::Is(k), &Of::Node(t)) | (&Of::Node(t), &Of::Is(k)) if k < 8 => Some(known(k & t)),
                _ => bits(&|a, b| a & b).or_else(|| made(Mask::And(Box::new([mask(a)?, mask(b)?])))),
            },
            "v_or_b32" => bits(&|a, b| a | b),
            "s_lshr_b32" => match b.of {
                Of::Is(at) => bits(&|a, b| a >> (b & 31)).or_else(|| some(at & 31, 32)),
                _ => None,
            },
            "s_bfe_u32" => match b.of {
                Of::Is(b) => some(b & 31, b >> 16 & 0x7F),
                _ => None,
            },
            "v_lshrrev_b32" => match (&a.of, &b.of) {
                (Of::Is(24), &Of::Dword(site, j)) => {
                    Some(Val { of: Of::Top(site, j), ..join(&[name_id(name)], &[a.clone(), b.clone()]) })
                }
                _ => bits(&|a, b| b >> (a & 31)),
            },
            _ => compare(name, a, b).map(|x| known(u32::from(x))),
        }
    }

    /// Takes `inst`, the `i`th of block `b`; `seen`: after the node test.
    fn step(&mut self, b: usize, i: usize, inst: &Inst, seen: bool) {
        let st = self.l.st;
        if matches!(inst.fields, Fields::Sopp { .. }) {
            if seen && !inst.name().starts_with("s_cbranch") && inst.name() != "s_branch" {
                self.stores.insert(b);
            }
            return;
        }
        let guard = st.guards[b][i].map(|g| self.bit(g));
        if guard.as_ref().is_some_and(|g| g.of == Of::Is(0)) {
            for &(reg, w) in &inst.writes {
                let old = match reg {
                    Reg::V(_) => inst.read(reg).map(|o| self.val(o)),
                    // Another lane's, or no bit of this one's.
                    _ if !st.masks.contains_key(&w) => Some(join(&[11, self.salt(), u64::from(w.0)], &[])),
                    _ => Some(known(0)),
                };
                if let Some(old) = old {
                    self.vals.insert(w, old);
                }
            }
            return;
        }
        let plain = plain(inst);
        if !plain && seen {
            self.stores.insert(b);
        }
        // Its operands, and what tells two such instructions apart: which
        // it is, what it reads. Nothing does once the lanes have parted
        // where others are looked at.
        let of = read(inst);
        // A mask read as data is the wave's.
        let data = matches!(inst.fields, Fields::Sop { .. })
            && inst.reads.iter().any(|(_, v)| st.masks.contains_key(v));
        let lost = seen && (!plain || data);
        let of: Vec<Val> = of.into_iter().map(|v| self.mask_or_val(v)).collect();
        let who = [6, (b as u64) << 32 | i as u64, if lost { self.salt() } else { 0 }];
        let fold = self.fold(inst);
        let missed = self.kind == Kind::Missed && (b, i) == self.l.site;
        let load = plain && matches!(inst.fields, Fields::Flat { .. } | Fields::Buffer { .. });
        for (k, &(reg, w)) in inst.writes.iter().enumerate() {
            let mut new = join(&[&who[..], &[k as u64]].concat(), &of);
            if load {
                new.of = Of::Dword((b, i), k);
                new.root = self.root == Some(((b, i), k));
            }
            if k == 0
                && (reg != Reg::Scc || inst.name().starts_with("s_cmp"))
                && let Some(x) = &fold
            {
                new = x.clone();
            }
            if missed {
                new = known(u32::MAX);
            }
            if w == self.l.node {
                new = self.the_node();
            }
            if let Kind::Masked(v, zero) = self.kind
                && v == w
            {
                if zero {
                    new = known(0);
                } else {
                    new.of = Of::NotZero;
                }
            }
            if let (Some(g), Reg::V(_)) = (&guard, reg)
                && !matches!(g.of, Of::Is(_))
            {
                let old = inst.read(reg).map_or(known(0), |o| self.val(o));
                if old.id != new.id {
                    new = join(&[7], &[g.clone(), new, old]);
                }
            }
            self.vals.insert(w, new);
        }
    }

    fn salt(&self) -> u64 {
        match self.kind {
            Kind::Instance => 1,
            Kind::Masked(_, zero) => 2 + u64::from(zero),
            Kind::Missed => 4,
        }
    }

    /// The node's pointer: another in each lane.
    fn the_node(&self) -> Val {
        let t = if self.kind == Kind::Missed { 5 } else { 6 };
        Val { id: hash(&[9, self.salt()]), of: Of::Node(t), node: true, root: false }
    }

    /// Follows the lane; `false` where the loop is none this can follow.
    fn follow(&mut self) -> bool {
        let l = self.l;
        let (p, st) = (l.p, l.st);
        let place = |b: usize| l.order.iter().position(|&o| o == b);
        // The blocks the node test is reached from: it is, in all lanes.
        let before = l.reaching(l.site.0);
        let mut seen: Set<usize> = Set::default();
        for (n, &b) in l.order.iter().enumerate() {
            let block = &p.blocks[b];
            let preds: Vec<usize> = (0..block.preds.len()).filter(|&k| self.edges.contains(&(block.preds[k], b))).collect();
            if n > 0 && preds.is_empty() {
                continue;
            }
            // No loop inside.
            if n > 0 && block.preds.iter().any(|&q| place(q).is_some_and(|q| q >= n)) {
                return false;
            }
            let mut after = preds.iter().any(|&k| seen.contains(&block.preds[k]));
            for phi in block.phis.iter().filter(|_| n > 0) {
                let of: Vec<Val> = preds.iter().map(|&k| self.mask_or_val(phi.args[k])).collect();
                let mut new = match &of[..] {
                    [x, rest @ ..] if rest.iter().all(|r| r.id == x.id) => x.clone(),
                    _ => {
                        let ways: Vec<u64> = preds.iter().map(|&k| block.preds[k] as u64).collect();
                        let forks = self.forks_to(b);
                        join(&[&[10, b as u64][..], &ways, &forks].concat(), &of)
                    }
                };
                if phi.value == l.node {
                    new = self.the_node();
                }
                self.vals.insert(phi.value, new);
            }
            if n == 0 {
                for phi in block.phis.iter().filter(|f| f.value == l.node) {
                    let node = self.the_node();
                    self.vals.insert(phi.value, node);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                self.step(b, i, inst, after);
                after |= (b, i) == l.site;
            }
            if after {
                seen.insert(b);
            }
            let to: Vec<usize> = match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { when, taken, not_taken } => {
                    let when = self.bit(when);
                    match when.of {
                        Of::Is(0) => vec![not_taken],
                        Of::Is(_) => vec![taken],
                        _ => {
                            self.forks.insert(b, when.id);
                            vec![taken, not_taken]
                        }
                    }
                }
                LaneExit::End => Vec::new(),
                LaneExit::Indirect => return false,
            };
            let on = |t: &usize| after || before.contains(t);
            self.edges.extend(to.into_iter().filter(on).map(|t| (b, t)));
        }
        true
    }

    /// What decides by which way block `b` is come to.
    fn forks_to(&self, b: usize) -> Vec<u64> {
        let from = self.l.idom[b];
        let (mut seen, mut work) = (vec![b], vec![b]);
        while let Some(x) = work.pop() {
            for &q in &self.l.p.blocks[x].preds {
                if self.edges.contains(&(q, x)) && !seen.contains(&q) {
                    seen.push(q);
                    if q != from {
                        work.push(q);
                    }
                }
            }
        }
        seen.sort_unstable();
        seen.iter().filter_map(|q| self.forks.get(q).map(|&w| hash(&[*q as u64, w]))).collect()
    }

    /// The ways it may go from `b` on.
    fn on(&self, b: usize) -> Set<(usize, usize)> {
        let (blocks, _) = self.ways(b, None);
        self.edges.iter().copied().filter(|e| blocks.contains(&e.0)).collect()
    }

    /// The blocks the lane may come to from `from` without `not`; whether
    /// that is out of the loop, or round it.
    fn ways(&self, from: usize, not: Option<usize>) -> (Set<usize>, bool) {
        let (mut seen, mut work, mut out) = (Set::default(), vec![from], false);
        while let Some(b) = work.pop() {
            if Some(b) == not || !seen.insert(b) {
                continue;
            }
            for t in self.l.p.blocks[b].exit.successors() {
                if self.edges.contains(&(b, t)) {
                    if t == self.l.order[0] || !self.l.order.contains(&t) {
                        out = true;
                    } else {
                        work.push(t);
                    }
                }
            }
        }
        (seen, out)
    }
}

/// A value made of others.
fn join(who: &[u64], of: &[Val]) -> Val {
    let ids: Vec<u64> = who.iter().copied().chain(of.iter().map(|x| x.id)).collect();
    Val {
        id: hash(&ids),
        of: Of::Nothing,
        node: of.iter().any(|x| x.node),
        root: of.iter().any(|x| x.root),
    }
}

fn name_id(name: &str) -> u64 {
    let of: Vec<u64> = name.bytes().map(u64::from).collect();
    hash(&of)
}

/// The compare `name` of `a` and `b`, where it is known.
fn compare(name: &str, a: &Val, b: &Val) -> Option<bool> {
    let (op, ty) = ["v_cmp_", "v_cmpx_", "s_cmp_"].iter().find_map(|x| name.strip_prefix(x))?.rsplit_once('_')?;
    if !matches!(ty, "u32" | "i32") {
        return None;
    }
    let signed = ty == "i32";
    let order = match (&a.of, &b.of) {
        (&Of::Is(a), &Of::Is(b)) if signed => (a as i32).cmp(&(b as i32)),
        (&Of::Is(a), &Of::Is(b)) => a.cmp(&b),
        (&Of::Is(k), &Of::Node(t)) | (&Of::Node(t), &Of::Is(k)) if k & 7 != t => {
            return match op {
                "eq" => Some(false),
                "ne" | "lg" => Some(true),
                _ => None,
            };
        }
        (Of::Is(0), Of::NotZero) if !signed => std::cmp::Ordering::Less,
        (Of::NotZero, Of::Is(0)) if !signed => std::cmp::Ordering::Greater,
        (Of::Is(0), Of::NotZero) | (Of::NotZero, Of::Is(0)) => {
            return match op {
                "eq" => Some(false),
                "ne" | "lg" => Some(true),
                _ => None,
            };
        }
        _ if a.id == b.id => std::cmp::Ordering::Equal,
        _ => return None,
    };
    Some(match op {
        "eq" => order.is_eq(),
        "ne" | "lg" => order.is_ne(),
        "lt" => order.is_lt(),
        "le" => order.is_le(),
        "gt" => order.is_gt(),
        "ge" => order.is_ge(),
        _ => return None,
    })
}

impl Mask {
    fn depth(&self) -> usize {
        match self {
            Mask::And(of) => 1 + of[0].depth().max(of[1].depth()),
            Mask::Bits { of, .. } => 1 + of.depth(),
            _ => 0,
        }
    }
}

impl<'a> Loop<'a> {
    fn new(p: &'a Program, st: &'a Structured, order: &[usize], site: (usize, usize), header: usize) -> Option<Self> {
        let mut index = vec![usize::MAX; p.blocks.len()];
        order.iter().enumerate().for_each(|(n, &b)| index[b] = n);
        let mut body: Set<usize> = [header].into_iter().collect();
        let back = |q: &usize| index[*q] != usize::MAX && index[*q] >= index[header];
        let mut work: Vec<usize> = p.blocks[header].preds.iter().copied().filter(back).collect();
        while let Some(b) = work.pop() {
            if body.insert(b) {
                work.extend(p.blocks[b].preds.iter().copied().filter(|&q| index[q] != usize::MAX));
            }
        }
        if body.len() > LONG || !body.contains(&site.0) {
            return None;
        }
        let mut l = Loop {
            p,
            st,
            order: order.iter().copied().filter(|b| body.contains(b)).collect(),
            idom: crate::ir::idoms(&p.blocks, order, &index),
            site,
            node: Value(u32::MAX),
            inside: Set::default(),
        };
        l.inside = l.insts().flat_map(|i| &i.writes).map(|w| w.1).collect();
        l.inside.extend(l.order.iter().flat_map(|&b| &p.blocks[b].phis).map(|f| f.value));
        l.node = l.the_node()?;
        Some(l)
    }

    fn block(&self, b: usize) -> &'a Block {
        &self.p.blocks[b]
    }

    fn insts(&self) -> impl Iterator<Item = &'a Inst> {
        let p = self.p;
        self.order.iter().flat_map(move |&b| &p.blocks[b].insts)
    }

    /// The one value the node test's address is a sum of and whose low 3
    /// bits the loop looks at.
    fn the_node(&self) -> Option<Value> {
        let test = &self.block(self.site.0).insts[self.site.1];
        let Fields::Image { addr, .. } = &test.fields else { return None };
        let low = test.read(*regs(addr.first()?).first()?)?;
        let sum = self.insts().find(|i| i.writes.iter().any(|w| w.1 == low))?;
        if !sum.name().contains("add_co_u32") && !sum.name().contains("add_nc_u32") {
            return None;
        }
        let of = read(sum);
        let typed = |v: &Value| {
            self.insts().any(|i| {
                i.name() == "v_and_b32"
                    && bare(i)
                    && operands(i).iter().any(|op| lane_of(*op) == Some(7))
                    && operands(i).iter().flat_map(regs).any(|r| i.read(r) == Some(*v))
            })
        };
        let mut found = of.into_iter().filter(typed);
        let one = found.next()?;
        found.all(|v| v == one).then_some(one)
    }

    /// The blocks of the loop `to` is come to from, and it, within a turn.
    fn reaching(&self, to: usize) -> Set<usize> {
        let (mut seen, mut work) = (Set::default(), vec![to]);
        while let Some(b) = work.pop() {
            if self.order.contains(&b) && seen.insert(b) && b != self.order[0] {
                work.extend(&self.block(b).preds);
            }
        }
        seen
    }

    fn lane(&self, kind: Kind, root: Option<((usize, usize), usize)>) -> Option<Lane<'_>> {
        let mut lane = Lane {
            l: self,
            kind,
            root,
            vals: Map::default(),
            edges: Set::default(),
            forks: Map::default(),
            stores: Set::default(),
        };
        lane.follow().then_some(lane)
    }

    /// What `reg` holds at the node test.
    fn at_test(&self, reg: Reg) -> Option<Value> {
        let (b, i) = self.site;
        let wrote = |b: usize, n: usize| self.block(b).insts[..n].iter().rev().find_map(|x| x.write(reg));
        let phi = |b: usize| self.block(b).phis.iter().find(|f| f.reg == reg).map(|f| f.value);
        let (mut b, mut n) = (b, i);
        loop {
            if let Some(v) = wrote(b, n).or_else(|| phi(b)) {
                return Some(v);
            }
            if b == self.order[0] {
                return None;
            }
            b = self.idom[b];
            n = self.block(b).insts.len();
        }
    }
}

/// The masks of `walks` (node test and loop header), where each is proven.
///
/// A walk that goes on in a second loop has been past what the first one's
/// mask leaves out, and may have come to its end by it: such loops have a
/// mask only if it is the same.
pub(crate) fn masks(p: &Program, st: &Structured, order: &[usize], walks: &[((usize, usize), usize)]) -> Vec<Option<Mask>> {
    let mut of: Vec<_> = walks.iter().map(|&(site, header)| mask(p, st, order, site, header)).collect();
    if of.iter().all(|m| *m == of[0]) {
        return of;
    }
    let loops: Vec<_> = walks.iter().map(|&(site, header)| Loop::new(p, st, order, site, header)).collect();
    if loops.len() > 64 {
        return vec![None; loops.len()];
    }
    let made = made_by(p, st, order, &loops);
    // From which walks each goes on: any, where its nodes are not known.
    let from = |b: usize| loops[b].as_ref().map_or(u64::MAX, |l| made.get(&l.node).copied().unwrap_or(0));
    let mut on: Vec<(usize, usize)> = Vec::new();
    for b in 0..loops.len() {
        on.extend((0..loops.len()).filter(|&a| a != b && from(b) >> a & 1 != 0).map(|a| (a, b)));
    }
    while let Some(&(a, b)) = on.iter().find(|&&(a, b)| of[a] != of[b]) {
        (of[a], of[b]) = (None, None);
    }
    of
}

/// By which of `loops` each value is made, itself or what it is made of.
///
/// Not by what it was chosen: a walk of its own may start at one of several
/// roots by what an earlier one found, but those were there before.
fn made_by(p: &Program, st: &Structured, order: &[usize], loops: &[Option<Loop>]) -> Map<Value, u64> {
    let mut made: Map<Value, u64> = Map::default();
    for (n, l) in loops.iter().enumerate() {
        for &v in l.iter().flat_map(|l| &l.inside) {
            *made.entry(v).or_default() |= 1 << n;
        }
    }
    let of = |made: &Map<Value, u64>, v: Value| made.get(&v).copied().unwrap_or(0);
    loop {
        let mut more = false;
        let mut add = |made: &mut Map<Value, u64>, v: Value, x: u64| {
            if x & !of(made, v) != 0 {
                *made.entry(v).or_default() |= x;
                more = true;
            }
        };
        for &b in order {
            for phi in &p.blocks[b].phis {
                let x = phi.args.iter().fold(0, |x, &v| x | of(&made, v));
                add(&mut made, phi.value, x);
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                let choice = (inst.name() == "v_cndmask_b32").then(|| operands(inst));
                let x = match choice {
                    Some(op) => op.iter().take(2).flat_map(regs).filter_map(|r| inst.read(r)).fold(0, |x, v| x | of(&made, v)),
                    None => read(inst).into_iter().fold(0, |x, v| x | of(&made, v)),
                };
                for &(reg, w) in &inst.writes {
                    let old = inst.read(reg).filter(|_| matches!(reg, Reg::V(_)) && (st.guards[b][i].is_some() || part(inst)));
                    let x = x | old.map_or(0, |o| of(&made, o));
                    add(&mut made, w, x);
                }
            }
        }
        if !more {
            return made;
        }
    }
}

/// Whether `inst` leaves a part of the VGPRs it writes as it was.
pub(crate) fn part(inst: &Inst) -> bool {
    matches!(&inst.fields, Fields::Valu(v) if v.sdwa.is_some_and(|s| s.dst_sel < 6) || v.opsel != 0) || inst.name().contains("d16")
}

/// The mask the loop at `header`, whose node test is `site`, holds against
/// an instance's own, if it goes past the instances that share no bit of it
/// and leaves no trace of them.
fn mask(p: &Program, st: &Structured, order: &[usize], site: (usize, usize), header: usize) -> Option<Mask> {
    let l = Loop::new(p, st, order, site, header)?;
    let any = l.lane(Kind::Instance, None)?;
    let missed = l.lane(Kind::Missed, None)?;
    // The tests: a dword of the node, or its top byte, and a mask.
    for inst in l.insts().filter(|i| i.name() == "v_and_b32" && bare(i)) {
        let Some(tested) = inst.writes.first().map(|w| w.1).filter(|v| any.vals.contains_key(v)) else {
            continue;
        };
        let of: Vec<Val> = operands(inst).iter().filter_map(|op| any.operand(inst, op)).collect();
        let [a, b] = &of[..] else { continue };
        let [found] = &[(a, b), (b, a)]
            .into_iter()
            .filter(|(x, _)| x.node)
            .filter_map(|(x, m)| match (&x.of, &m.of) {
                (&Of::Dword(at, j), &Of::Is(k)) if k != 0 && k & 0x00FF_FFFF == 0 => Some((at, j, Mask::Is(k >> 24))),
                (&Of::Top(at, j), &Of::Is(k)) => Some((at, j, Mask::Is(k & 0xFF))),
                (&Of::Top(at, j), Of::Mask(m)) => Some((at, j, m.clone())),
                _ => None,
            })
            .collect::<Vec<_>>()[..]
        else {
            continue;
        };
        let (at, j, mask) = found;
        if l.skips(tested, (*at, j + 2), &missed) == Some(true) {
            return Some(mask.clone());
        }
    }
    None
}

impl Loop<'_> {
    /// Whether an instance for which `tested` is 0 leaves no trace, and
    /// others' `root` is walked.
    fn skips(&self, tested: Value, root: ((usize, usize), usize), missed: &Lane) -> Option<bool> {
        let masked = self.lane(Kind::Masked(tested, true), None)?;
        let entered = self.lane(Kind::Masked(tested, false), Some(root))?;
        let from = self.site.0;
        // Where the two come together for good.
        let (ways, _) = masked.ways(from, None);
        let (others, _) = missed.ways(from, None);
        let place = |b: usize| self.order.iter().position(|&o| o == b);
        let meet = *self.order.iter().filter(|&&b| Some(place(b)) > Some(place(from))).find(|&&b| {
            let past = |x: &Lane| x.ways(from, Some(b)).1;
            ways.contains(&b) && others.contains(&b) && !past(&masked) && !past(missed) && masked.on(b) == missed.on(b)
        })?;
        let (way, _) = masked.ways(from, Some(meet));
        if way.iter().any(|b| masked.stores.contains(b)) {
            return None;
        }
        // What is there then.
        let same = |v: Value| {
            let (a, b) = (masked.vals.get(&v), missed.vals.get(&v));
            matches!((a, b), (Some(a), Some(b)) if a.id == b.id && !a.node)
        };
        let kept = |reg: Reg, v: Value| {
            let then = self.at_test(reg).map(|w| masked.mask_or_val(w).id);
            masked.vals.get(&v).is_some_and(|now| Some(now.id) == then && !now.node)
        };
        let next = self.block(meet).phis.iter().any(|f| {
            same(f.value)
                && matches!(masked.val(f.value).of, Of::Is(_))
                && entered.vals.get(&f.value).is_some_and(|x| x.root)
        });
        if !next {
            return None;
        }
        // All this turn has made by then.
        let mut lost: Set<Value> = Set::default();
        let (_, i) = self.site;
        for &b in self.order.iter().filter(|&&b| Some(place(b)) <= Some(place(meet))) {
            let block = self.block(b);
            let on = b == meet || way.contains(&b);
            let phis = block.phis.iter().map(|f| (f.reg, f.value, on && b != from));
            let insts = block.insts.iter().enumerate().filter(|_| b != meet);
            let insts = insts.flat_map(|(n, x)| x.writes.iter().map(move |w| (w.0, w.1, on && (b != from || n > i))));
            for (reg, v, after) in phis.chain(insts) {
                let node = masked.vals.get(&v).is_some_and(|x| x.node);
                if node || after && !same(v) && !kept(reg, v) {
                    lost.insert(v);
                }
            }
        }
        Some(Rest::new(self, meet, lost).unread())
    }
}

/// Whether anything reads the values a lane is left with that it should not
/// have, from a block of the loop on. In the loop each value has a condition
/// under which it is sound; after it, it is or is not.
struct Rest<'a> {
    l: &'a Loop<'a>,
    b: Bools,
    meet: usize,
    /// The values that are not, once `meet` is come to.
    lost: Set<Value>,
    /// The blocks of the loop from there on in the same turn.
    rest: Set<usize>,
    /// The values of the loop's headers that are not.
    headers: Set<Value>,
    sound: Map<Value, Bool>,
}

impl<'a> Rest<'a> {
    fn new(l: &'a Loop<'a>, meet: usize, lost: Set<Value>) -> Self {
        let (mut rest, mut work) = (Set::default(), vec![meet]);
        while let Some(b) = work.pop() {
            if b != l.order[0] && l.order.contains(&b) && rest.insert(b) {
                work.extend(l.p.blocks[b].exit.successors());
            }
        }
        Rest { l, b: l.st.bools.clone(), meet, lost, rest, headers: Set::default(), sound: Map::default() }
    }

    fn of(&self, v: Value, at: usize) -> Bool {
        if self.lost.contains(&v) && self.rest.contains(&at) {
            return Bool::FALSE;
        }
        self.sound.get(&v).copied().unwrap_or(Bool::TRUE)
    }

    /// Where all of `of` are sound.
    fn all(&mut self, of: &[Value], at: usize) -> Bool {
        of.iter().fold(Bool::TRUE, |r, &v| {
            let x = self.of(v, at);
            self.b.and(r, x)
        })
    }

    /// Where `b` is.
    fn cond(&mut self, b: Bool, at: usize) -> Bool {
        let of = atoms(&self.b, b);
        self.all(&of, at)
    }

    /// The condition of the edge from `q` to `b`.
    fn edge(&mut self, q: usize, b: usize) -> Bool {
        let reach = self.l.st.reach[q];
        match self.l.st.exits[q] {
            LaneExit::Branch { when, taken, not_taken } if taken != not_taken => {
                let when = if taken == b { when } else { self.b.not(when) };
                self.b.and(reach, when)
            }
            _ => reach,
        }
    }

    fn unread(mut self) -> bool {
        let l = self.l;
        let blocks = &l.p.blocks;
        let place: Map<usize, usize> = l.order.iter().enumerate().map(|(n, &b)| (b, n)).collect();
        let back = |q: usize, b: usize| place.get(&q).is_some_and(|q| *q >= place[&b]);
        // Sound until shown not to be; a header's value once and for all.
        loop {
            self.sound.clear();
            let headers = self.headers.len();
            for &b in &l.order {
                let header = blocks[b].preds.iter().any(|&q| back(q, b));
                for phi in &blocks[b].phis {
                    let mut ok = Bool::TRUE;
                    if header {
                        if self.headers.contains(&phi.value) {
                            ok = Bool::FALSE;
                        }
                    } else if b == self.meet && self.lost.contains(&phi.value) {
                        ok = Bool::FALSE;
                    } else {
                        for (&q, &v) in blocks[b].preds.iter().zip(&phi.args) {
                            let x = self.of(v, q);
                            if x != Bool::TRUE {
                                let edge = self.edge(q, b);
                                let not = self.b.not(edge);
                                let x = self.b.or(not, x);
                                ok = self.b.and(ok, x);
                            }
                        }
                    }
                    self.sound.insert(phi.value, ok);
                }
                for (i, inst) in blocks[b].insts.iter().enumerate() {
                    if !self.step(b, i, inst) {
                        return false;
                    }
                }
                if let LaneExit::Branch { when, .. } = l.st.exits[b] {
                    let ok = self.cond(when, b);
                    if !self.b.implies(l.st.reach[b], ok) {
                        return false;
                    }
                }
                if self.b.overflow {
                    return false;
                }
            }
            for &b in &l.order {
                let header = blocks[b].preds.iter().any(|&q| back(q, b));
                for phi in blocks[b].phis.iter().filter(|_| header) {
                    for (&q, &v) in blocks[b].preds.iter().zip(&phi.args) {
                        // The last block of a turn is one of its rest.
                        if !self.sound_on(q, b, v) {
                            self.headers.insert(phi.value);
                        }
                    }
                }
            }
            if self.b.overflow {
                return false;
            }
            if self.headers.len() == headers {
                return self.unread_after(&place);
            }
        }
    }

    /// Whether `v` is sound on the edge from `q` to `b`.
    fn sound_on(&mut self, q: usize, b: usize, v: Value) -> bool {
        let x = self.of(v, q);
        x == Bool::TRUE || {
            let edge = self.edge(q, b);
            self.b.implies(edge, x)
        }
    }

    /// The same of what comes after the loop.
    fn unread_after(mut self, place: &Map<usize, usize>) -> bool {
        let (l, st) = (self.l, self.l.st);
        let blocks = &l.p.blocks;
        let (mut after, mut work) = (Vec::new(), vec![l.order[0]]);
        let mut seen: Set<usize> = work.iter().copied().collect();
        while let Some(b) = work.pop() {
            if !place.contains_key(&b) {
                after.push(b);
            }
            work.extend(blocks[b].exit.successors().into_iter().filter(|t| seen.insert(*t)));
        }
        let mut bad: Set<Value> = l.inside.iter().copied().filter(|v| self.lost.contains(v) || self.sound.get(v).is_some_and(|x| *x != Bool::TRUE)).collect();
        // Joins at the loop's ways out, by the edge.
        let mut out: Set<(Value, usize)> = Set::default();
        for &b in &after {
            for phi in &blocks[b].phis {
                for (k, (&q, &v)) in blocks[b].preds.iter().zip(&phi.args).enumerate() {
                    if place.contains_key(&q) && bad.contains(&v) && self.sound_on(q, b, v) {
                        out.insert((phi.value, k));
                    }
                }
            }
        }
        if self.b.overflow {
            return false;
        }
        loop {
            let n = bad.len();
            for &b in &after {
                for phi in &blocks[b].phis {
                    if phi.args.iter().enumerate().any(|(k, v)| bad.contains(v) && !out.contains(&(phi.value, k))) {
                        bad.insert(phi.value);
                    }
                }
                for (i, inst) in blocks[b].insts.iter().enumerate() {
                    let guard = st.guards[b][i];
                    let reads = |bad: &Set<Value>| {
                        read(inst).iter().any(|v| bad.contains(v)) || guard.is_some_and(|g| atoms(&st.bools, g).iter().any(|v| bad.contains(v)))
                    };
                    let old = guard.is_some() || part(inst);
                    let keeps = |bad: &Set<Value>| old && inst.writes.iter().any(|w| matches!(w.0, Reg::V(_)) && inst.read(w.0).is_some_and(|o| bad.contains(&o)));
                    if reads(&bad) {
                        if !plain(inst) || matches!(inst.fields, Fields::Sopp { .. }) {
                            return false;
                        }
                        bad.extend(inst.writes.iter().map(|w| w.1));
                    } else if keeps(&bad) {
                        bad.extend(inst.writes.iter().map(|w| w.1));
                    }
                }
                if let LaneExit::Branch { when, .. } = st.exits[b]
                    && atoms(&st.bools, when).iter().any(|v| bad.contains(v))
                {
                    return false;
                }
            }
            if bad.len() == n {
                return true;
            }
        }
    }

    /// Where a `v_cndmask_b32` is sound: where what it takes is.
    fn chosen(&mut self, inst: &Inst, at: usize) -> Option<Bool> {
        if inst.name() != "v_cndmask_b32" || !bare(inst) {
            return None;
        }
        let Fields::Valu(v) = &inst.fields else { return None };
        let st = self.l.st;
        let mask = inst.read(*regs(v.src.get(2)?).first()?)?;
        let bit = *st.masks.get(&mask).or_else(|| st.other.get(&mask))?;
        let arm = |k: usize| match regs(&v.src[k])[..] {
            [reg] => inst.read(reg).map(|x| self.of(x, at)),
            _ => lane_of(v.src[k]).map(|_| Bool::TRUE),
        };
        let (no, yes) = (arm(0)?, arm(1)?);
        let by = self.cond(bit, at);
        let of = self.b.ite(bit, yes, no);
        Some(self.b.and(of, by))
    }

    /// Takes one instruction; `false` where it lets something out.
    fn step(&mut self, b: usize, i: usize, inst: &Inst) -> bool {
        if matches!(inst.fields, Fields::Sopp { .. }) {
            // A branch is the block's exit. A message has M0.
            return inst.read(Reg::S(M0)).is_none_or(|v| self.of(v, b) == Bool::TRUE);
        }
        let st = self.l.st;
        let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. });
        let guard = st.guards[b][i].unwrap_or(Bool::TRUE);
        let here = self.b.and(st.reach[b], guard);
        let guarded = self.cond(guard, b);
        let mut ok = match self.chosen(inst, b) {
            Some(ok) => ok,
            None => self.all(&read(inst), b),
        };
        ok = self.b.and(ok, guarded);
        if !plain(inst) {
            // What it does is done: with sound values, in every lane.
            if !self.b.implies(here, ok) {
                return false;
            }
            ok = Bool::TRUE;
        }
        for &(reg, w) in &inst.writes {
            let mask = st.masks.contains_key(&w);
            let x = match reg {
                Reg::V(_) => {
                    let old = inst.read(reg).map_or(Bool::TRUE, |o| self.of(o, b));
                    let new = if part(inst) { self.b.and(ok, old) } else { ok };
                    let x = self.b.ite(guard, new, old);
                    self.b.and(x, guarded)
                }
                // One for the wave: sound if no lane's part is not.
                _ if scalar && !mask => {
                    if ok == Bool::TRUE { ok } else { Bool::FALSE }
                }
                _ if scalar || ok == Bool::TRUE => ok,
                _ => {
                    let not = self.b.not(here);
                    self.b.or(not, ok)
                }
            };
            self.sound.insert(w, x);
        }
        true
    }
}

/// The values `b` is of.
fn atoms(of: &Bools, b: Bool) -> Vec<Value> {
    let value = |a| match a {
        Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::Opaque(v) => Some(v),
        Atom::Constant(_) => None,
    };
    of.support(b).into_iter().filter_map(value).collect()
}
