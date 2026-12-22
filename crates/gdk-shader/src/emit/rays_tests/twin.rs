//! The proof of a walk's mask (`structure::skipped`) against programs run:
//! the test walk with a few of its instructions changed at random, by a small
//! interpreter of the console's instructions. Where the changed program's
//! mask is still proven, a walk that comes to instances the mask leaves out
//! must do, store by store, what one does that comes to a box with nothing
//! in it instead: that is what the proof says.

use std::collections::HashMap;

use super::*;
use crate::gfx10::{self, Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use crate::rays::scene::Rng;
use skipped::Mask;

const LANES: usize = 1;
/// Turns of the loop a run may take.
const TURNS: usize = 200;
const NONE: u32 = u32::MAX;

const HEADER: u64 = 0x10_0000_0000;
const RAYS: u64 = 0x11_0000_0000;
const TOP: u64 = 0x14_0000_0000;
/// The box node with nothing in it.
const EMPTY: u32 = 0x7000 | 5;

fn mix(x: u64) -> u32 {
    let x = (x ^ x >> 31).wrapping_mul(0x7FB5_D329_728E_A185);
    ((x ^ x >> 27).wrapping_mul(0x81DA_DEF4_BC2D_D44D) >> 32) as u32
}

/// What one lane's rays meet: instances by their node's number, with a mask,
/// a root's box type and how many triangles.
struct Tree {
    instances: Vec<(u32, u32, u32)>,
}

impl Tree {
    fn root(&self) -> u32 {
        0x100 | 5
    }

    fn node(&self, g: usize) -> u32 {
        (0x200 + 16 * g as u32) | 6
    }

    fn base(&self, g: usize) -> u64 {
        TOP + 0x100_0000 * (1 + g as u64)
    }
}

/// Whether a run hands out the instances the mask leaves out, and the
/// lanes' states: which instance, which triangle.
struct Wave<'a> {
    p: &'a Program,
    trees: &'a [Tree; LANES],
    /// The walks' masks, by the block of the node test; `None` for all of
    /// them: the query is given none.
    masks: Option<&'a [Walk]>,
    /// What is left out is not come to, where else a box takes its place.
    gone: bool,
    seed: u64,
    flags: u32,
    s: [u32; 128],
    v: Vec<[u32; LANES]>,
    scc: bool,
    lds: HashMap<u32, u32>,
    values: HashMap<Value, [u32; LANES]>,
    at: [(usize, usize); LANES],
    /// The mask the query is given, from each walk's start on.
    given: [u32; LANES],
    log: [Vec<(u64, u32)>; LANES],
    /// A node was read where there is none: the program is no walk any more,
    /// and the proof takes it that a node's pointer makes a node's address.
    astray: bool,
}

/// The block of a walk's node test, and its mask if proven.
type Walk = (usize, Option<Mask>);

/// How a run ended: by its end, and the lanes' stores and exchanges.
type Done = (bool, [Vec<(u64, u32)>; LANES]);

impl Wave<'_> {
    fn memory(&mut self, lane: usize, at: u64) -> u32 {
        let word = |of: u64| ((at - of) / 4) as usize;
        if (HEADER..HEADER + 64).contains(&at) {
            let two = |x: u64| [x as u32, (x >> 32) as u32];
            let root = self.trees[0].root();
            let h = [two(TOP >> 3), two(RAYS), two(0x12_0000_0000), [root, self.flags], two(TOP >> 3), [root, 1], two(0x13_0000_0000), two(0x15_0000_0000)];
            return h.concat()[word(HEADER)];
        }
        if (RAYS..RAYS + 32 * LANES as u64).contains(&at) {
            let k = word(RAYS);
            return if k % 8 == 7 { 0 } else { (1.0 + (k * 7 % 5) as f32).to_bits() };
        }
        let tree = &self.trees[lane];
        for (g, &(mask, kind, _)) in tree.instances.iter().enumerate() {
            let node = TOP + u64::from(tree.node(g) & !7) * 8;
            if (node..node + 128).contains(&at) {
                return match word(node) {
                    12 => mask << 24 | mix(at ^ self.seed) >> 8,
                    14 => 0x80 | 4 | kind,
                    15 => (tree.base(g) >> 8) as u32,
                    16..28 => (0.5 + (mix(at) >> 28) as f32).to_bits(),
                    _ => mix(at ^ self.seed),
                };
            }
            // Its root and triangles.
            let own = |p: u64| (tree.base(g) + p * 8..tree.base(g) + p * 8 + 64).contains(&at);
            self.astray |= node <= at && at < tree.base(g) + 0x1000 && at >= tree.base(g) && !own(0x80) && !(0..4).any(|t| own(0x400 + 8 * t));
        }
        let boxes = [tree.root() & !7, EMPTY & !7].map(|p| TOP + u64::from(p) * 8);
        let table = at >> 32 == 0x13;
        let known = table || boxes.iter().any(|b| (*b..b + 128).contains(&at)) || at >= tree.base(0);
        self.astray |= !known;
        mix(at ^ self.seed)
    }

    fn mask(&self, of: &Mask, lane: usize) -> u32 {
        match of {
            Mask::Is(k) => *k,
            Mask::Value(v) => self.values[v][lane],
            Mask::And(of) => self.mask(&of[0], lane) & self.mask(&of[1], lane),
            Mask::Bits { of, at, width } => self.mask(of, lane) >> at & u32::MAX >> (32 - width),
        }
    }

    /// The node test: a query's answers for a box, a made-up triangle's.
    fn test(&mut self, lane: usize, b: usize, address: u64) -> [u32; 4] {
        let ty = address as u32 & 7;
        let at = (address & !7) << 3;
        let nothing = [NONE; 4];
        if ty < 4 {
            let r = mix(address);
            let det = if r & 1 == 0 { 1.0f32 } else { -1.0 };
            return [(det * (1 + (r >> 8) % 400) as f32 / 64.0).to_bits(), det.to_bits(), r, r];
        }
        let trees = self.trees;
        let tree = &trees[lane];
        let own = |root: u32| at == TOP + u64::from(root & !7) * 8;
        if own(tree.root()) {
            let begins = ty == tree.root() & 7;
            let g = if begins { 0 } else { self.at[lane].0 + 1 };
            if begins {
                let mask = self.masks.and_then(|m| m.iter().find(|m| m.0 == b)?.1.as_ref());
                let given = mask.map_or(0xFF, |m| self.mask(m, lane) & 0xFF);
                self.given[lane] = given;
            }
            self.at[lane] = (g, 0);
            let Some(&(mask, ..)) = tree.instances.get(g) else { return nothing };
            let out = |m: u32| m & self.given[lane] == 0;
            if self.gone && out(mask) {
                let next = tree.instances[g..].iter().position(|i| !out(i.0));
                let Some(g) = next.map(|n| g + n) else { return nothing };
                self.at[lane] = (g, 0);
                return [tree.node(g), tree.root() ^ 1, NONE, NONE];
            }
            let node = if out(mask) { EMPTY } else { tree.node(g) };
            return [node, tree.root() ^ 1, NONE, NONE];
        }
        for (g, &(_, kind, n)) in tree.instances.iter().enumerate() {
            if at == tree.base(g) + 0x80 * 8 {
                let t = if ty == 4 | kind { 0 } else { self.at[lane].1 + 1 };
                self.at[lane].1 = t;
                return if t < n as usize { [0x400 + 8 * t as u32, 0x80 | 4 | kind ^ 1, NONE, NONE] } else { nothing };
            }
        }
        nothing
    }

    fn read(&self, op: &Operand, k: u8, lane: usize) -> u32 {
        match *op {
            Operand::Scalar { code: 125, .. } => 0,
            Operand::Scalar { code, .. } => self.s[(code + k) as usize],
            Operand::Vector { reg, .. } => self.v[reg.wrapping_add(k) as usize][lane],
            Operand::Literal(x) => if k == 0 { x } else { 0 },
            Operand::Const(c) => {
                let float = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
                match c {
                    128..=192 => u32::from(c) - 128,
                    193..=208 if k > 0 => u32::MAX,
                    193..=208 => (192 - i32::from(c)) as u32,
                    240..=247 => float[usize::from(c) - 240].to_bits(),
                    _ => 0,
                }
            }
            Operand::Attr { .. } => 0,
        }
    }

    /// The lanes that run.
    fn on(&self) -> impl Iterator<Item = usize> + use<> {
        let exec = self.s[126];
        (0..LANES).filter(move |l| exec >> l & 1 != 0)
    }

    /// Runs `inst`; `None` for one that is not known here.
    fn step(&mut self, b: usize, inst: &Inst) -> Option<()> {
        let name = inst.name();
        match &inst.fields {
            Fields::Sopp { .. } => {}
            Fields::Sop { dst, src, .. } => {
                let of: Vec<u32> = src.iter().map(|o| self.read(o, 0, 0)).collect();
                let bfe = |x: u32, by: u32| {
                    let width = by >> 16 & 0x7F;
                    if width == 0 { 0 } else { x >> (by & 31) & u32::MAX >> 32u32.saturating_sub(width).min(31) }
                };
                let x = match (name, &of[..]) {
                    ("s_mov_b32", &[a]) => a,
                    ("s_and_saveexec_b32", &[a]) => {
                        let old = self.s[126];
                        self.s[126] &= a;
                        self.scc = self.s[126] != 0;
                        old
                    }
                    ("s_and_b32", &[a, b]) => a & b,
                    ("s_or_b32", &[a, b]) => a | b,
                    ("s_lshr_b32", &[a, b]) => a >> (b & 31),
                    ("s_lshl_b32", &[a, b]) => a << (b & 31),
                    ("s_bfe_u32", &[a, b]) => bfe(a, b),
                    _ => return None,
                };
                if !matches!(name, "s_mov_b32" | "s_and_saveexec_b32") {
                    self.scc = x != 0;
                }
                let Some(Operand::Scalar { code, .. }) = dst else { return None };
                self.s[*code as usize] = x;
            }
            Fields::Smem { data: Some(Operand::Scalar { code, dwords }), base, offset, .. } => {
                let at = u64::from(self.read(base, 0, 0)) | u64::from(self.read(base, 1, 0)) << 32;
                for k in 0..*dwords {
                    self.s[(code + k) as usize] = self.memory(0, at.wrapping_add_signed(i64::from(*offset)) + 4 * u64::from(k));
                }
            }
            Fields::Valu(v) => self.valu(name, v)?,
            Fields::Ds { dst, addr, data, .. } => {
                for lane in self.on() {
                    let at = self.read(addr.as_ref()?, 0, lane);
                    let x = self.read(data.first()?, 0, lane);
                    let old = self.lds.insert(at, x).unwrap_or(mix(u64::from(at)));
                    self.log[lane].push((u64::from(at), x));
                    match (name, dst) {
                        ("ds_write_b32", _) => {}
                        ("ds_wrxchg_rtn_b32", Some(Operand::Vector { reg, .. })) => self.v[*reg as usize][lane] = old,
                        _ => return None,
                    }
                }
            }
            Fields::Image { data: Operand::Vector { reg, .. }, addr, .. } => {
                for lane in self.on() {
                    let [lo, hi] = [&addr[0], &addr[1]].map(|o| self.read(o, 0, lane));
                    let r = self.test(lane, b, u64::from(lo) | u64::from(hi) << 32);
                    (0..4).for_each(|k| self.v[*reg as usize + k][lane] = r[k]);
                }
            }
            Fields::Flat { dst, addr, data, saddr, offset, .. } => {
                for lane in self.on() {
                    let addr = addr.as_ref()?;
                    let lo = u64::from(self.read(addr, 0, lane));
                    let base = match saddr {
                        Some(s) if !matches!(s, Operand::Scalar { code: 125, .. }) => u64::from(self.read(s, 0, 0)) | u64::from(self.read(s, 1, 0)) << 32,
                        _ => u64::from(self.read(addr, 1, lane)) << 32,
                    };
                    let at = base.wrapping_add(lo).wrapping_add_signed(i64::from(*offset));
                    if name.starts_with("global_store") {
                        let Some(d @ Operand::Vector { dwords, .. }) = data else { return None };
                        for k in 0..*dwords {
                            let x = self.read(d, k, lane);
                            self.log[lane].push((at + 4 * u64::from(k), x));
                        }
                    } else {
                        let Some(Operand::Vector { reg, dwords }) = dst else { return None };
                        for k in 0..*dwords {
                            self.v[reg.wrapping_add(k) as usize][lane] = self.memory(lane, at + 4 * u64::from(k));
                        }
                    }
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn valu(&mut self, name: &str, i: &gfx10::Valu) -> Option<()> {
        if i.sdwa.is_some() || i.dpp.is_some() || i.neg | i.abs | i.opsel | i.omod != 0 || i.clamp {
            return None;
        }
        if name == "v_readfirstlane_b32" {
            let first = self.on().next().unwrap_or(0);
            let Some(Operand::Scalar { code, .. }) = i.dst else { return None };
            self.s[code as usize] = self.read(i.src.first()?, 0, first);
            return Some(());
        }
        let (mut bits, mut carry) = (0u32, 0u32);
        let mut out = [[0u32; 2]; LANES];
        for lane in self.on() {
            let of: Vec<u32> = i.src.iter().map(|o| self.read(o, 0, lane)).collect();
            let bit = |k: usize| of.get(k).is_some_and(|x| x >> lane & 1 != 0);
            let f = |k: usize| f32::from_bits(of[k]);
            let float = |x: f32| if x.is_nan() { 0x7FC0_0000 } else { x.to_bits() };
            if let Some((op, ty)) = name.strip_prefix("v_cmp_").and_then(|x| x.rsplit_once('_')) {
                let order = match ty {
                    "u32" => Some(of[0].cmp(&of[1])),
                    "i32" => Some((of[0] as i32).cmp(&(of[1] as i32))),
                    "f32" => f(0).partial_cmp(&f(1)),
                    _ => return None,
                };
                let yes = order.is_some_and(|o| match op {
                    "eq" => o.is_eq(),
                    "ne" => o.is_ne(),
                    "lt" => o.is_lt(),
                    "le" => o.is_le(),
                    "gt" => o.is_gt(),
                    "ge" => o.is_ge(),
                    _ => false,
                });
                bits |= u32::from(yes) << lane;
                continue;
            }
            let x = match name {
                "v_mov_b32" => of[0],
                "v_cndmask_b32" => of[usize::from(bit(2))],
                "v_and_b32" => of[0] & of[1],
                "v_or_b32" => of[0] | of[1],
                "v_xor_b32" => of[0] ^ of[1],
                "v_lshlrev_b32" => of[1] << (of[0] & 31),
                "v_lshrrev_b32" => of[1] >> (of[0] & 31),
                "v_min_u32" => of[0].min(of[1]),
                "v_add_nc_u32" => of[0].wrapping_add(of[1]),
                "v_sub_nc_u32" => of[0].wrapping_sub(of[1]),
                "v_lshl_add_u32" => (of[0] << (of[1] & 31)).wrapping_add(of[2]),
                "v_mul_lo_u32" => of[0].wrapping_mul(of[1]),
                "v_mul_u32_u24" => (of[0] & 0xFF_FFFF).wrapping_mul(of[1] & 0xFF_FFFF),
                "v_add_f32" => float(f(0) + f(1)),
                "v_mul_f32" => float(f(0) * f(1)),
                "v_rcp_f32" => float(1.0 / f(0)),
                "v_fmac_f32" => {
                    let Some(Operand::Vector { reg, .. }) = i.dst else { return None };
                    float(f(0).mul_add(f(1), f32::from_bits(self.v[reg as usize][lane])))
                }
                "v_add_co_u32" | "v_add_co_ci_u32" => {
                    let x = u64::from(of[0]) + u64::from(of[1]) + u64::from(name == "v_add_co_ci_u32" && bit(2));
                    carry |= ((x >> 32) as u32) << lane;
                    x as u32
                }
                "v_lshlrev_b64" => {
                    let x = (u64::from(of[1]) | u64::from(self.read(&i.src[1], 1, lane)) << 32) << (of[0] & 63);
                    out[lane][1] = (x >> 32) as u32;
                    x as u32
                }
                _ => return None,
            };
            out[lane][0] = x;
        }
        match i.dst? {
            Operand::Scalar { code, .. } => self.s[code as usize] = bits,
            Operand::Vector { reg, dwords } => {
                for lane in self.on() {
                    (0..dwords.min(2)).for_each(|k| self.v[(reg + k) as usize][lane] = out[lane][k as usize]);
                }
            }
            _ => return None,
        }
        if let Some(Operand::Scalar { code, .. }) = i.carry {
            self.s[code as usize] = carry;
        }
        Some(())
    }

    fn held(&self, reg: Reg) -> [u32; LANES] {
        match reg {
            Reg::S(c) => [self.s[c as usize]; LANES],
            Reg::V(r) => self.v[r as usize],
            _ => [u32::from(self.scc); LANES],
        }
    }

    /// Runs the program, up to [`TURNS`] of the loops at `headers`.
    fn run(mut self, headers: &[usize]) -> Option<Done> {
        let (mut b, mut turns) = (0, 0);
        loop {
            turns += usize::from(headers.contains(&b));
            if turns > TURNS {
                return Some((false, self.log));
            }
            let p = self.p;
            for f in &p.blocks[b].phis {
                let x = self.held(f.reg);
                self.values.insert(f.value, x);
            }
            for inst in &p.blocks[b].insts {
                self.step(b, inst)?;
                if self.astray {
                    return None;
                }
                for &(reg, w) in &inst.writes {
                    let x = self.held(reg);
                    self.values.insert(w, x);
                }
            }
            b = match p.blocks[b].exit {
                Exit::Jump(t) => t,
                Exit::End => return Some((true, self.log)),
                Exit::Indirect => return None,
                Exit::Branch { taken, not_taken } => {
                    let yes = match p.blocks[b].insts.last()?.name() {
                        "s_cbranch_execz" => self.s[126] == 0,
                        "s_cbranch_execnz" => self.s[126] != 0,
                        "s_cbranch_vccz" => self.s[106] == 0,
                        "s_cbranch_vccnz" => self.s[106] != 0,
                        "s_cbranch_scc0" => !self.scc,
                        "s_cbranch_scc1" => self.scc,
                        _ => return None,
                    };
                    if yes { taken } else { not_taken }
                }
            };
        }
    }
}

/// The stores of `p` over made-up trees, with `masks` given to the queries.
fn run(p: &Program, headers: &[usize], masks: Option<&[Walk]>, gone: bool, seed: u64) -> Option<Done> {
    let mut rng = Rng(seed);
    let trees: [Tree; LANES] = std::array::from_fn(|_| Tree {
        instances: (0..1 + rng.next() % 5).map(|_| (1 << (rng.next() % 8) | 1 << (rng.next() % 8), rng.next() & 1, 1 + rng.next() % 3)).collect(),
    });
    let mut s = [0; 128];
    (s[0], s[1], s[126]) = (HEADER as u32, (HEADER >> 32) as u32, (1 << LANES) - 1);
    let mut v = vec![[0; LANES]; 256];
    v[0] = std::array::from_fn(|l| l as u32);
    let ray = rng.next() & 0xFF;
    let flags = [0, 1, 2][rng.next() as usize % 3] | ray << 8 | (rng.next() & 1) << 16;
    let mut w = Wave {
        p, trees: &trees, masks, gone, seed, flags, s, v, scc: false,
        lds: HashMap::new(), values: HashMap::new(), at: [(0, 0); LANES], given: [0xFF; LANES],
        log: Default::default(), astray: false,
    };
    for &(reg, x) in &p.inputs {
        let held = w.held(reg);
        w.values.insert(x, held);
    }
    w.run(headers)
}

/// Not the ring of pointers, nor how a node's address is made, or an
/// instance's dwords come from it: a walk that loses its pointers is none,
/// with a mask or without. Nor what a box does but for that: a sum over the
/// boxes a walk comes to is another with a query anyway. `from`: the loops.
fn may_change(at: usize, from: &[usize]) -> bool {
    let Some(from) = from.iter().rfind(|f| **f <= at) else { return false };
    ![4..72, 78..96, 152..216, 220..222].iter().any(|r| r.contains(&(at - from)))
}

/// `words` with one instruction from `from` on changed: a register of it
/// another, a constant another, or all of it another one of the program's.
fn change(rng: &mut Rng, words: &mut [u32], from: &[usize]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let list = gfx10::decode(&bytes).expect("instructions");
    let some: Vec<_> = list.iter().filter(|i| may_change(i.offset / 4, from) && !i.name().is_some_and(|n| n.starts_with("s_cbranch") || n.starts_with("image") || n == "s_endpgm")).collect();
    let i = some[rng.next() as usize % some.len()];
    let (at, len) = (i.offset / 4, i.words.len());
    let other = |rng: &mut Rng| {
        let of = [6, 10, 11, 20, 21, 22, 23, 30, 31, 32, 33, 34, 37, 38, 39, 42, 43, 44, 45, 46, 47, 48, 49, 51, 52, 54, 55, 56, 57];
        of[rng.next() as usize % of.len()]
    };
    match rng.next() % 8 {
        0 => words[at..at + len].fill(0xBF80_0000),
        1 | 2 => {
            let of: Vec<_> = some.iter().filter(|o| o.words.len() == len).collect();
            let o = of[rng.next() as usize % of.len()].offset / 4;
            let new = words[o..o + len].to_vec();
            words[at..at + len].copy_from_slice(&new);
        }
        // Something more: `v_mov_b32`, `v_cndmask_b32` by VCC, `v_and_b32`,
        // `v_readfirstlane_b32` in place of a wait or of itself.
        3 if len == 1 => {
            let (a, b, d) = (other(rng), other(rng), other(rng));
            words[at] = match rng.next() % 5 {
                0 => 0x7E00_0300 | d << 17 | a,
                1 => 0x0200_0100 | d << 17 | b << 9 | a,
                2 => 0x3600_0100 | d << 17 | b << 9 | a,
                3 => 0x7E00_0500 | 36 << 17 | a,
                _ => 0x7D8A_0100 | b << 9 | a,
            };
        }
        _ => {
            let r = other(rng);
            let first = words[at];
            let part = rng.next() % 3;
            let to = |w: &mut u32, shift: u32| *w = *w & !(0xFF << shift) | r << shift;
            match first >> 26 {
                // VOP3: destination, first and second source.
                0x35 if part == 0 => to(&mut words[at], 0),
                0x35 if part == 1 => words[at + 1] = words[at + 1] & !0x1FF | 0x100 | r,
                0x35 => words[at + 1] = words[at + 1] & !(0x1FF << 9) | (0x100 | r) << 9,
                // DS and FLAT.
                0x36 | 0x37 => to(&mut words[at + 1], [0, 8, 24][part as usize]),
                _ if first >> 31 != 0 => {
                    // Scalar: a source.
                    let of = [30, 31, 33, 34, 35, 36, 106, 128];
                    if first >> 23 != 0x17F {
                        to(&mut words[at], 0);
                        words[at] = words[at] & !0xFF | of[rng.next() as usize % of.len()];
                    }
                }
                // VOP1, VOP2, VOPC.
                _ if part == 0 && first >> 25 != 0x3E => to(&mut words[at], 17),
                _ if part == 1 && first >> 25 != 0x3F => to(&mut words[at], 9),
                _ if first & 0x1FF != 0xFF => words[at] = first & !0x1FF | 0x100 | r,
                _ => {}
            }
        }
    }
}

/// Whether a program of these words has a proven mask, and if so a scene
/// where it tells instances that leaves out from empty boxes.
fn judge(words: &[u32], vgprs: u16) -> Option<Option<String>> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, vgprs).ok()?;
    let (headers, masks) = masks_of(&p)?;
    if masks.iter().all(|m| m.1.is_none()) {
        return None;
    }
    for scene in 1..=12u64 {
        let seed = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(scene);
        let with = |masks, gone| run(&p, &headers, masks, gone, seed);
        let (Some(a), Some(b)) = (with(None, false), with(Some(&masks), false)) else { break };
        // What is stored in the end, but for the count of turns.
        let end = |x: &Done| (x.0, x.1.clone().map(|l| l.into_iter().filter(|w| w.0 >> 32 != 0 && w.0 % 32 != 12).collect::<Vec<_>>()));
        if a != b && with(Some(&masks), true).is_none_or(|c| end(&a) != end(&c)) {
            return Some(Some(format!("{masks:?}, scene {scene}")));
        }
    }
    Some(None)
}

/// The headers of `p`'s walks, and their masks by the node tests' blocks.
fn masks_of(p: &Program) -> Option<(Vec<usize>, Vec<Walk>)> {
    let st = crate::structure::structure(p).ok()?;
    let order = ir::reverse_postorder(&p.blocks);
    let walks = lower::rays::plan(p, &order);
    if walks.is_empty() {
        return None;
    }
    let masks = skipped::masks(p, &st, &order, &walks);
    Some((walks.iter().map(|w| w.1).collect(), walks.iter().map(|w| w.0.0).zip(masks).collect()))
}

/// How many of `n` changed programs have a proven mask, and what is wrong
/// with those where it is not true, each with as few changes as show it.
fn hunt(plain: &NativeProgram, seed: u64, n: usize) -> (usize, Vec<String>) {
    let words: Vec<u32> = plain.code.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
    // From the loops on.
    let from: Vec<usize> = (0..words.len()).filter(|&k| words[k] == 0x4A4C_4C81).collect();
    let mut rng = Rng(seed);
    let (mut proven, mut wrong) = (0, Vec::new());
    for _ in 0..n {
        let mut changed = words.clone();
        for _ in 0..1 + rng.next() % 4 {
            change(&mut rng, &mut changed, &from);
        }
        let Some(found) = judge(&changed, plain.vgprs) else { continue };
        proven += 1;
        if found.is_none() {
            continue;
        }
        for k in from[0]..words.len() {
            let mut less = changed.clone();
            less[k] = words[k];
            if less != changed && judge(&less, plain.vgprs).is_some_and(|x| x.is_some()) {
                changed = less;
            }
        }
        let what = judge(&changed, plain.vgprs).flatten().expect("wrong as before");
        let bytes = |of: &[u32]| of.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let (was, is) = (gfx10::decode(&bytes(&words)).unwrap(), gfx10::decode(&bytes(&changed)).unwrap());
        let of = |list: &[gfx10::Instruction], at: usize| list.iter().find(|i| i.offset == at).map(|i| format!("{} {:x?}", i.name().unwrap_or("?"), i.words));
        let differs: Vec<String> = is
            .iter()
            .filter(|i| i.words != words[i.offset / 4..i.offset / 4 + i.words.len()])
            .map(|i| format!("    dword {}: {:?} for {:?}", i.offset / 4, of(&is, i.offset), of(&was, i.offset)))
            .collect();
        wrong.push(format!("{what}:\n{}", differs.join("\n")));
    }
    (proven, wrong)
}

/// The interpreter runs the walks: every lane's result is stored, some have
/// a hit, and what the mask leaves out makes no difference.
#[test]
fn walks_are_their_own_twins() {
    for native in [walk::walk(1, false), walk::walk(2, false), walk::parted(6)] {
        let p = ir::build(&native.code, false, native.vgprs).expect("ir");
        let (headers, masks) = masks_of(&p).expect("walks");
        assert!(masks.iter().all(|m| m.1.is_some()));
        let mut hits = 0;
        for seed in 1..200 {
            let a = run(&p, &headers, None, false, seed).expect("known instructions");
            assert!(a.0, "seed {seed}: no end");
            assert_eq!(Some(&a), run(&p, &headers, Some(&masks), false, seed).as_ref(), "seed {seed}");
            hits += a.1.iter().filter(|l| l.iter().any(|w| w.0 >> 32 == 0x12 && w.0 % 32 == 4 && w.1 != NONE)).count();
        }
        assert!(hits > 30, "{hits}");
        // A mask too small leaves out what the program takes.
        let small: Vec<_> = masks.iter().map(|m| (m.0, Some(Mask::Is(1)))).collect();
        let other = |&seed: &u64| run(&p, &headers, None, false, seed) != run(&p, &headers, Some(&small), false, seed);
        assert!((1..200).filter(other).count() > 50);
    }
}

/// Of changed walks (`PROGRAMS` of them from `SEED` on), those whose masks
/// are still proven.
#[test]
fn proven_masks_leave_no_trace() {
    let number = |name: &str, or: usize| std::env::var(name).map_or(or, |n| n.parse().expect("a number"));
    let n = number("PROGRAMS", if cfg!(debug_assertions) { 60 } else { 400 });
    for native in [walk::walk(1, false), walk::walk(2, false), walk::parted(6)] {
        let (proven, wrong) = hunt(&native, number("SEED", 1) as u64, n);
        println!("{proven} of {n} programs have a proven mask");
        assert!(wrong.is_empty(), "{} wrong: {}", wrong.len(), wrong.join("\n"));
        assert!(proven > n / 8, "{proven}");
    }
}
