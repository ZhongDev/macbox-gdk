//! Random programs in the shape the lowering makes, before and after the
//! pass, on made-up inputs ([`check`]): the same effects, branches and
//! reads of memory, with the same operands. Then programs of a few
//! instructions, one for each rule.

use super::super::check::{self, SEEDS};
use super::super::{ALL, Attr, Cast, Ty};
use super::cached::barriers;
use super::*;

/// A small random number generator (splitmix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

/// `main` and the operations its instructions call.
struct Kit {
    m: Module,
    b: usize,
    i32t: Ty,
    f32t: Ty,
    bit: Ty,
    input: V,
    unary: V,
    binary: V,
    load: V,
    sample: V,
    wave: V,
    lane_at: V,
    ballot: V,
    quad: V,
    helper: V,
    store: V,
    atomic: V,
    barrier: V,
    discard: V,
    shared: V,
}

impl Kit {
    fn new() -> Kit {
        let mut m = Module::default();
        let (i32t, f32t, bit, void) = (m.int(32), m.float(), m.int(1), m.void());
        let mut f = |name: &str, ret, params: &[Ty], attr| {
            let ty = m.func_ty(ret, params.to_vec());
            m.ptr(ty);
            m.function(name, ty, attr, name == "main")
        };
        let (none, only, some) = (Some(Attr::ReadNone), Some(Attr::ReadOnly), Some(Attr::NoUnwind));
        let i = i32t;
        let mut kit = Kit {
            input: f("dx.op.loadInput.i32", i, &[i, i], none),
            unary: f("dx.op.unary.f32", f32t, &[i, f32t], none),
            binary: f("dx.op.binary.i32", i, &[i, i, i], none),
            load: f("dx.op.rawBufferLoad.i32", i, &[i, i], only),
            sample: f("dx.op.sample.f32", f32t, &[i, f32t], only),
            wave: f("dx.op.waveReadLaneFirst.i32", i, &[i, i], some),
            lane_at: f("dx.op.waveReadLaneAt.i32", i, &[i, i], some),
            ballot: f("dx.op.waveActiveBallot", i, &[i, bit], some),
            quad: f("dx.op.quadOp.i32", i, &[i, i], some),
            helper: f("dx.op.isHelperLane.i1", bit, &[i], only),
            store: f("dx.op.rawBufferStore.i32", void, &[i, i, i], some),
            atomic: f("dx.op.atomicBinOp.i32", i, &[i, i, i], some),
            barrier: f("dx.op.barrier", void, &[i], Some(Attr::NoDuplicate)),
            discard: f("dx.op.discard", void, &[i, bit], some),
            shared: V::Const(0),
            b: 0,
            m: Module::default(),
            i32t,
            f32t,
            bit,
        };
        f("main", void, &[], None);
        let array = m.array(64, i32t);
        kit.shared = m.global("lds", array, 3);
        m.ptr_in(i32t, 3);
        kit.b = m.new_block();
        kit.m = m;
        kit
    }

    /// `f`, a `dx.op` operation, of `args`.
    fn op(&mut self, f: V, op: u32, args: &[V]) -> V {
        let op = self.m.i32(op);
        self.m.call(self.b, f, [&[op], args].concat())
    }
    fn input(&mut self, k: u32) -> V {
        let k = self.m.i32(k);
        self.op(self.input, 4, &[k])
    }
    fn bin(&mut self, op: Bin, a: V, b: V) -> V {
        self.m.bin(self.b, op, a, b)
    }
    fn cmp(&mut self, p: u8, a: V, b: V) -> V {
        self.m.cmp(self.b, p, a, b)
    }
    fn select(&mut self, c: V, t: V, f: V) -> V {
        self.m.select(self.b, c, t, f)
    }
    fn not(&mut self, c: V) -> V {
        let yes = self.m.bool(true);
        self.bin(Bin::Xor, c, yes)
    }
    /// A bit of `x`.
    fn bit_of(&mut self, x: V, k: u32) -> V {
        let (k, zero) = (self.m.i32(1 << k), self.m.i32(0));
        let x = self.bin(Bin::And, x, k);
        self.cmp(pred::NE, x, zero)
    }
    fn float(&mut self, x: V) -> V {
        self.m.cast(self.b, Cast::Bitcast, x, self.f32t)
    }
    fn int(&mut self, x: V) -> V {
        self.m.cast(self.b, Cast::Bitcast, x, self.i32t)
    }
    fn store(&mut self, at: u32, x: V) {
        let at = self.m.i32(at);
        self.op(self.store, 140, &[at, x]);
    }
    /// The place of `x` in the thread-group memory.
    fn shared(&mut self, x: V) -> V {
        let mask = self.m.i32(63);
        let x = self.bin(Bin::And, x, mask);
        self.m.element(self.b, self.shared, x)
    }
    fn end(mut self) -> Module {
        self.m.terminate(self.b, Term::Ret);
        self.m
    }
}

const REGISTERS: usize = 6;
const MASKS: usize = 4;

/// A console program's state: registers, lane masks, and EXEC.
#[derive(Clone)]
struct State {
    regs: [V; REGISTERS],
    masks: [V; MASKS],
    exec: V,
}

struct Program {
    k: Kit,
    r: Random,
    s: State,
    /// The conditions of the branches around the block.
    around: Vec<V>,
    places: u32,
    left: usize,
    /// It is to be cleaned up first. The clean-up knows no entry for two
    /// edges ([`Program::leave_for`]), and the lowering makes none.
    clean: bool,
}

impl Program {
    /// Program number `seed`: every other one cleaned up first, as the
    /// translator does.
    fn of(seed: u64) -> Module {
        let clean = seed & 1 != 0;
        let (mut k, mut r) = (Kit::new(), Random(seed));
        let regs = std::array::from_fn(|i| k.input(i as u32));
        let bits = k.input(99);
        let masks = std::array::from_fn(|i| k.bit_of(bits, i as u32));
        let exec = if r.one_in(3) { k.m.bool(true) } else { masks[0] };
        let left = 20 + r.below(60);
        let s = State { regs, masks, exec };
        let mut p = Program { k, r, s, around: Vec::new(), places: 0, left, clean };
        p.block(0);
        for i in 0..REGISTERS {
            let x = p.s.regs[i];
            p.store_guarded(x);
        }
        let mut m = p.k.end();
        if clean {
            m.optimise(ALL);
        }
        m
    }

    fn reg(&mut self) -> V {
        self.s.regs[self.r.below(REGISTERS)]
    }
    fn mask(&mut self) -> V {
        match self.r.below(8) {
            0..4 => self.s.exec,
            4 if !self.around.is_empty() => self.around[self.r.below(self.around.len())],
            _ => self.s.masks[self.r.below(MASKS)],
        }
    }
    fn place(&mut self) -> u32 {
        self.places += 1;
        self.places
    }

    /// A store in the lanes of a mask, as the lowering makes one, or of a
    /// value chosen there.
    fn store_guarded(&mut self, x: V) {
        let at = self.place();
        let c = self.mask();
        if self.r.one_in(3) {
            let zero = self.k.m.i32(0);
            let x = self.k.select(c, x, zero);
            self.k.store(at, x);
            return;
        }
        let from = self.k.b;
        let (then, next) = (self.k.m.new_block(), self.k.m.new_block());
        self.k.m.terminate(from, Term::CondBr(c, then, next));
        self.k.b = then;
        self.k.store(at, x);
        self.k.m.terminate(then, Term::Br(next));
        self.k.b = next;
    }

    /// `x` where `c` holds, or the register's old value.
    fn write(&mut self, c: V, x: V) {
        let r = self.r.below(REGISTERS);
        self.s.regs[r] = self.k.select(c, x, self.s.regs[r]);
    }

    fn value(&mut self) -> V {
        let (a, b) = (self.reg(), self.reg());
        match self.r.below(16) {
            0..4 => {
                let op = [Bin::Add, Bin::Mul, Bin::Xor, Bin::Sub][self.r.below(4)];
                self.k.bin(op, a, b)
            }
            4..6 => {
                let (a, b) = (self.k.float(a), self.k.float(b));
                let x = self.k.bin([Bin::Add, Bin::Mul][self.r.below(2)], a, b);
                self.k.int(x)
            }
            6 => {
                let a = self.k.float(a);
                let x = self.k.op(self.k.unary, 24, &[a]);
                self.k.int(x)
            }
            7 => self.k.op(self.k.binary, 38, &[a, b]),
            8..10 => self.k.op(self.k.load, 139, &[a]),
            10 => {
                let at = self.k.shared(a);
                self.k.m.load(self.k.b, at)
            }
            11 => self.k.op(self.k.wave, 118, &[a]),
            12 => {
                let c = self.mask();
                self.k.op(self.k.ballot, 116, &[c])
            }
            // Of the quad: a difference, a sample's coordinate, a neighbour.
            13 => match self.r.below(4) {
                0 => self.k.op(self.k.quad, 123, &[a]),
                3 => self.k.op(self.k.lane_at, 117, &[a]),
                n => {
                    let a = self.k.float(a);
                    let x = if n == 1 {
                        let op = 83 + self.r.below(4) as u32;
                        self.k.op(self.k.unary, op, &[a])
                    } else {
                        self.k.op(self.k.sample, 60, &[a])
                    };
                    self.k.int(x)
                }
            },
            // A division by a value guarded against zero.
            14 => {
                let (zero, one) = (self.k.m.i32(0), self.k.m.i32(1));
                let c = self.k.cmp(pred::EQ, b, zero);
                let b = self.k.select(c, one, b);
                let c = self.mask();
                let b = self.k.select(c, b, one);
                self.k.bin(Bin::UDiv, a, b)
            }
            _ => {
                let c = self.mask();
                self.k.select(c, a, b)
            }
        }
    }

    fn condition(&mut self) -> V {
        let (a, b) = (self.reg(), self.reg());
        let (x, y) = (self.mask(), self.mask());
        match self.r.below(9) {
            0 => {
                let bit = self.r.below(4) as u32;
                self.k.bit_of(a, bit)
            }
            1 => {
                let p = [pred::IULT, pred::IUGE, pred::EQ, pred::NE][self.r.below(4)];
                self.k.cmp(p, a, b)
            }
            2 => {
                let (a, b) = (self.k.float(a), self.k.float(b));
                self.k.cmp([pred::OLT, pred::UGE][self.r.below(2)], a, b)
            }
            3 | 4 => self.k.bin(Bin::And, x, y),
            5 => self.k.bin(Bin::Or, x, y),
            6 => self.k.bin(Bin::Xor, x, y),
            7 => {
                let z = self.mask();
                self.k.select(x, y, z)
            }
            _ => self.k.not(x),
        }
    }

    fn block(&mut self, depth: usize) {
        let n = 2 + self.r.below(8);
        for _ in 0..n {
            if self.left == 0 {
                return;
            }
            self.left -= 1;
            match self.r.below(20) {
                0..9 => {
                    let (c, x) = (self.mask(), self.value());
                    self.write(c, x);
                }
                9..11 => {
                    let c = self.condition();
                    let m = self.r.below(MASKS);
                    self.s.masks[m] = c;
                }
                11 => {
                    // EXEC narrowed, or one of the masks.
                    let c = self.mask();
                    self.s.exec = if self.r.one_in(2) { self.k.bin(Bin::And, self.s.exec, c) } else { c };
                }
                12..14 => {
                    let x = self.reg();
                    self.store_guarded(x);
                }
                14 => {
                    let (x, y, c) = (self.reg(), self.reg(), self.mask());
                    match self.r.below(5) {
                        0 => {
                            self.k.op(self.k.barrier, 80, &[]);
                        }
                        1 => {
                            self.k.op(self.k.discard, 82, &[c]);
                            self.s.masks[0] = self.k.op(self.k.helper, 221, &[]);
                        }
                        2 => {
                            let x = self.k.op(self.k.atomic, 78, &[x, y]);
                            self.write(c, x);
                        }
                        _ => {
                            let at = self.k.shared(x);
                            self.k.m.store(self.k.b, at, y);
                        }
                    }
                }
                15..18 if depth < 4 => self.branch(depth),
                18.. if depth < 3 => self.rounds(depth),
                _ => {}
            }
        }
    }

    /// Everything that differs between two ways into `b` joined there.
    fn join(&mut self, b: usize, ways: &[(State, usize)]) {
        let (i32t, bit) = (self.k.i32t, self.k.bit);
        let one = |k: &mut Kit, ty: Ty, get: &dyn Fn(&State) -> V| {
            let first = get(&ways[0].0);
            if ways.iter().all(|w| get(&w.0) == first) {
                return first;
            }
            let x = k.m.phi(b, ty);
            k.m.set_phi(x, ways.iter().map(|w| (get(&w.0), w.1)).collect());
            x
        };
        for r in 0..REGISTERS {
            self.s.regs[r] = one(&mut self.k, i32t, &|s| s.regs[r]);
        }
        for n in 0..MASKS {
            self.s.masks[n] = one(&mut self.k, bit, &|s| s.masks[n]);
        }
        self.s.exec = one(&mut self.k, bit, &|s| s.exec);
        self.k.b = b;
    }

    /// `if`, with or without an `else`, on a mask EXEC is then narrowed to.
    fn branch(&mut self, depth: usize) {
        let c = self.mask();
        let (from, before) = (self.k.b, self.s.clone());
        let then = self.k.m.new_block();
        let mut ways = Vec::new();
        let join;
        match self.r.below(4) {
            // The other side goes straight on, or through an empty block
            // (whose entries in the joins are the branching block's).
            n @ 0..2 => {
                join = self.k.m.new_block();
                let to = if n == 0 {
                    join
                } else {
                    let empty = self.k.m.new_block();
                    self.k.m.terminate(empty, Term::Br(join));
                    empty
                };
                let (yes, no) = if self.r.one_in(2) { (then, to) } else { (to, then) };
                self.k.m.terminate(from, Term::CondBr(c, yes, no));
                ways.push((before.clone(), from));
            }
            // The mask's other lanes run the block.
            2 => {
                join = self.k.m.new_block();
                self.k.m.terminate(from, Term::CondBr(c, join, then));
                ways.push((before.clone(), from));
            }
            _ => {
                let other = self.k.m.new_block();
                self.k.m.terminate(from, Term::CondBr(c, then, other));
                self.k.b = other;
                self.around.push(c);
                self.block(depth + 1);
                self.around.pop();
                ways.push((self.s.clone(), self.k.b));
                join = self.k.m.new_block();
                self.leave_for(join);
            }
        }
        self.s = before;
        self.k.b = then;
        if self.r.one_in(2) {
            self.s.exec = c;
        }
        self.around.push(c);
        self.block(depth + 1);
        self.around.pop();
        ways.push((self.s.clone(), self.k.b));
        self.leave_for(join);
        self.join(join, &ways);
    }

    /// The block's end: on to `join`, now and then by either side of a
    /// branch, one of them an empty block, with one entry in the joins for
    /// both.
    fn leave_for(&mut self, join: usize) {
        if self.clean || !self.r.one_in(4) {
            self.k.m.terminate(self.k.b, Term::Br(join));
            return;
        }
        let (c, empty) = (self.mask(), self.k.m.new_block());
        let (yes, no) = if self.r.one_in(2) { (join, empty) } else { (empty, join) };
        self.k.m.terminate(self.k.b, Term::CondBr(c, yes, no));
        self.k.m.terminate(empty, Term::Br(join));
    }

    /// A loop of a few rounds, that lanes leave by a mask.
    fn rounds(&mut self, depth: usize) {
        let (from, before) = (self.k.b, self.s.clone());
        let head = self.k.m.new_block();
        self.k.m.terminate(from, Term::Br(head));
        let (i32t, bit) = (self.k.i32t, self.k.bit);
        let count = self.k.m.phi(head, i32t);
        self.s = State {
            regs: before.regs.map(|_| self.k.m.phi(head, i32t)),
            masks: before.masks.map(|_| self.k.m.phi(head, bit)),
            exec: self.k.m.phi(head, bit),
        };
        let joins = self.s.clone();
        self.k.b = head;
        self.block(depth + 1);
        let (one, most) = (self.k.m.i32(1), self.k.m.i32(1 + self.r.below(4) as u32));
        let next = self.k.bin(Bin::Add, count, one);
        let more = self.k.cmp(pred::IULT, next, most);
        let c = self.mask();
        let more = self.k.bin(Bin::And, more, c);
        let (latch, exit) = (self.k.b, self.k.m.new_block());
        self.k.m.terminate(latch, Term::CondBr(more, head, exit));
        let zero = self.k.m.i32(0);
        self.k.m.set_phi(count, vec![(zero, from), (next, latch)]);
        for r in 0..REGISTERS {
            self.k.m.set_phi(joins.regs[r], vec![(before.regs[r], from), (self.s.regs[r], latch)]);
        }
        for n in 0..MASKS {
            self.k.m.set_phi(joins.masks[n], vec![(before.masks[n], from), (self.s.masks[n], latch)]);
        }
        self.k.m.set_phi(joins.exec, vec![(before.exec, from), (self.s.exec, latch)]);
        self.k.b = exit;
    }
}

/// Per instruction: whether `m`, which holds nothing unread, has it.
fn has(m: &Module) -> Vec<bool> {
    let mut has = vec![false; m.insts.len()];
    m.blocks.iter().flat_map(|b| b.phis.iter().chain(&b.body)).for_each(|&i| has[i as usize] = true);
    has
}

/// What a module's instructions that read memory, other lanes or could trap
/// read, as [`check::run_watching`] asks: only those `after` still has.
fn watch(after: &Module) -> impl Fn(u32, &Op) -> Option<usize> {
    let (live, effects) = (has(after), after.effects());
    let floats: Vec<bool> = after.insts.iter().map(|i| matches!(after.types[i.ty.0 as usize], TypeDef::Float)).collect();
    let names: Vec<String> = after.funcs.iter().map(|f| f.name.clone()).collect();
    move |i, op| match op {
        _ if !live[i as usize] => None,
        Op::Load(_) => Some(0),
        Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) if !floats[i as usize] => Some(1),
        Op::Call(f, _) if matches!(effects[*f as usize], Effect::Reads | Effect::Lanes) => Some(0),
        // The differences too; other arithmetic may read anything.
        Op::Call(f, _) if names[*f as usize] == "dx.op.loadInput.i32" => Some(0),
        _ => None,
    }
}

/// Operands of the operations of `m` that look at other lanes.
fn of_other_lanes(m: &Module) -> Vec<(u32, usize, V)> {
    let (live, effects) = (has(m), m.effects());
    let mut found = Vec::new();
    for (i, inst) in m.insts.iter().enumerate().filter(|(i, _)| live[*i]) {
        if let Op::Call(f, args) = &inst.op
            && call_reads(&m.funcs[*f as usize].name, m.int_value(args[0]), effects[*f as usize]) == Reads::OtherLanes
        {
            found.extend(args.iter().enumerate().map(|(k, &v)| (i as u32, k, v)));
        }
    }
    found
}

/// How `new` differs from `old`, which it was made from, if it does.
pub(super) fn differs(old: &Module, new: &Module, seeds: &[u64]) -> Option<String> {
    if let Err(e) = check::ssa(new) {
        return Some(e);
    }
    let (watch, others) = (watch(new), of_other_lanes(new));
    // The register it reads: a cast has none of its own.
    let operand = |m: &Module, i: u32, k: usize| {
        let Op::Call(_, args) = &m.insts[i as usize].op else { unreachable!() };
        let mut v = args[k];
        while let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, x) = m.insts[j as usize].op
        {
            v = x;
        }
        v
    };
    for &seed in seeds {
        let (was, is) = (check::run_watching(old, seed, &watch), check::run_watching(new, seed, &watch));
        if was.trace != is.trace || was.cut != is.cut {
            let (a, b) = (&was.trace, &is.trace);
            let at = a.iter().zip(b).position(|(a, b)| a != b).unwrap_or(a.len().min(b.len()));
            return Some(format!("input {seed:#x}, effect {at}: {:?} became {:?}", a.get(at), b.get(at)));
        }
        // What a lane that never got to such an operation holds in the
        // register it reads: another lane of the quad may read it. (Not
        // where it is left over from a round of a loop before this one.)
        for &(i, k, _) in &others {
            if let (V::Inst(a), V::Inst(b)) = (operand(old, i, k), operand(new, i, k))
                && was.times[a as usize] >= was.times[b as usize]
                && let Some(x) = was.vals[a as usize]
                && is.vals[b as usize] != Some(x)
            {
                let y = is.vals[b as usize];
                return Some(format!("input {seed:#x}: operand {k} of %{i} holds {y:x?}, not {x:#x}"));
            }
        }
    }
    None
}

/// Runs the pass on random programs until `stop` of them differ.
fn random_programs(count: u64, first: u64, stop: usize) -> (Vec<String>, [usize; 4]) {
    let mut wrong = Vec::new();
    let mut seen = [0; 4];
    for seed in first..first + count {
        let old = Program::of(seed);
        assert_eq!(check::ssa(&old), Ok(()), "program {seed}");
        let mut new = old.clone();
        let (gone, undefined) = new.drop_unneeded();
        // A wave operation nothing reads any more goes with it.
        new.drop_dead();
        let seeds: Vec<u64> = SEEDS.into_iter().chain((1..8).map(|k| k * 0x1234_5679)).collect();
        if let Some(how) = differs(&old, &new, &seeds) {
            wrong.push(format!("program {seed}: {how}"));
        }
        for (n, x) in seen.iter_mut().zip([1, gone, undefined, old.written_shape().1 - new.written_shape().1]) {
            *n += x;
        }
        // Read back, it is the program written (the second time: the first
        // may hold what only blocks nothing reaches read).
        let again = |m: &Module| Module::read(&m.write()).unwrap_or_else(|| panic!("program {seed} does not read"));
        let read = again(&new);
        assert!(again(&read).write() == read.write(), "program {seed}");
        if wrong.len() >= stop {
            break;
        }
    }
    (wrong, seen)
}

#[test]
fn random_programs_do_what_they_did() {
    let (wrong, [programs, gone, undefined, instructions]) = random_programs(3000, 0, 5);
    println!(
        "{programs} programs: {gone} selects and joins gone, {undefined} entries undefined, {instructions} fewer instructions"
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(gone > programs && undefined > programs / 20, "the pass finds something to do");
}

/// Each way of getting it wrong is found (the last,
/// [`a_part_of_a_condition_of_no_consequence_still_reads_what_it_did`]).
#[test]
fn a_broken_pass_is_caught() {
    for how in [
        Broken::FirstReader,
        Broken::LastRound,
        Broken::Reads,
        Broken::OtherLanes,
        Broken::Divisor,
        Broken::EmptyBlock,
        Broken::Sides,
    ] {
        BROKEN.set(how);
        let (wrong, [programs, ..]) = random_programs(4000, 0, 1);
        BROKEN.set(Broken::No);
        println!("{how:?}: found in program {programs}: {wrong:?}");
        assert!(!wrong.is_empty(), "{how:?} goes unseen");
    }
}

/// A program: the pass, then what is unread dropped. Checked as the random
/// ones are.
fn settled(make: impl FnOnce(&mut Kit)) -> Module {
    let mut k = Kit::new();
    make(&mut k);
    let old = k.end();
    let mut new = old.clone();
    new.drop_unneeded();
    new.drop_dead();
    let seeds: Vec<u64> = (1..40).collect();
    assert_eq!(differs(&old, &new, &seeds), None);
    new
}

fn selects(m: &Module) -> usize {
    m.blocks.iter().flat_map(|b| &b.body).filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..))).count()
}

impl Kit {
    /// `then` in the lanes of `c`.
    fn when(&mut self, c: V, then: impl FnOnce(&mut Kit)) {
        let (from, inside, next) = (self.b, self.m.new_block(), self.m.new_block());
        self.m.terminate(from, Term::CondBr(c, inside, next));
        self.b = inside;
        then(self);
        self.m.terminate(self.b, Term::Br(next));
        self.b = next;
    }
    /// Two inputs, a mask, and the first where it holds, else the second.
    fn guarded(&mut self) -> (V, V) {
        let (x, y, z) = (self.input(0), self.input(1), self.input(2));
        let c = self.bit_of(z, 0);
        (c, self.select(c, x, y))
    }
}

#[test]
fn an_old_value_nothing_reads_is_not_kept() {
    // Read behind a branch on the mask, and by the next guarded write.
    assert_eq!(
        selects(&settled(|k| {
            let (c, r) = k.guarded();
            k.when(c, |k| k.store(1, r));
            let (y, zero) = (k.bin(Bin::Mul, r, r), k.m.i32(0));
            let r = k.select(c, y, zero);
            k.store(2, r);
        })),
        1
    );
    // And once more by all.
    assert_eq!(
        selects(&settled(|k| {
            let (c, r) = k.guarded();
            k.when(c, |k| k.store(1, r));
            k.store(2, r);
        })),
        1
    );
    // Under the opposite comparison: the old value alone.
    let m = settled(|k| {
        let (x, y) = (k.input(0), k.input(1));
        let (below, not) = (k.cmp(pred::IULT, x, y), k.cmp(pred::IUGE, x, y));
        let r = k.select(below, x, y);
        k.when(not, |k| k.store(1, r));
    });
    assert_eq!(selects(&m), 0);
}

/// Something that reads memory reads it whether or not the result matters,
/// and a division is by what it was.
#[test]
fn addresses_and_divisors_are_what_they_were() {
    for how in 0..3 {
        let m = settled(|k| {
            let (c, r) = k.guarded();
            let x = match how {
                0 => k.op(k.load, 139, &[r]),
                1 => {
                    let at = k.shared(r);
                    k.m.load(k.b, at)
                }
                _ => {
                    let one = k.m.i32(1);
                    let r = k.bin(Bin::Or, r, one);
                    k.bin(Bin::UDiv, one, r)
                }
            };
            k.when(c, |k| k.store(1, x));
        });
        assert_eq!(selects(&m), 1, "{how}");
    }
}

/// Behind a branch on the mask a store reads the new value alone. A
/// difference to a neighbour does not: the neighbour, a helper lane of a
/// pixel program too, may have gone another way, with the old value in its
/// register. What is made behind the branch it never had. Nor do wave
/// operations: the host may count lanes that never entered the branch.
#[test]
fn what_other_lanes_may_read_is_what_it_was() {
    for how in 0..7 {
        for (made_behind, selects_left) in [(None, 1), (Some(false), 1), (Some(true), 0)] {
            let m = settled(|k| {
                let (c, r) = k.guarded();
                let three = k.m.i32(3);
                let r = if made_behind == Some(false) { k.bin(Bin::Mul, r, three) } else { r };
                let bit = k.bit_of(r, 0);
                k.when(c, |k| {
                    let (r, bit) = if made_behind == Some(true) {
                        let r = k.bin(Bin::Mul, r, three);
                        (r, k.bit_of(r, 0))
                    } else {
                        (r, bit)
                    };
                    let x = match how {
                        0 => {
                            let f = k.float(r);
                            k.op(k.unary, 83, &[f])
                        }
                        1 => {
                            let f = k.float(r);
                            k.op(k.sample, 60, &[f])
                        }
                        2 => k.op(k.lane_at, 117, &[r]),
                        3 => k.op(k.quad, 123, &[r]),
                        4 => k.op(k.wave, 118, &[r]),
                        5 => k.op(k.ballot, 116, &[bit]),
                        _ => r,
                    };
                    k.store(1, x);
                });
            });
            let left = if how == 6 { 0 } else { selects_left };
            assert_eq!(selects(&m), left, "{how} {made_behind:?}");
        }
    }
}

/// A lane mask made behind a branch and false on the other way, counted
/// behind the same branch again: the lanes of the other way are not to be
/// counted, so their false stays.
#[test]
fn a_mask_of_lanes_elsewhere_stays_false_for_a_ballot() {
    let mut no = None;
    let m = settled(|k| {
        let (x, z) = (k.input(0), k.input(2));
        let c = k.bit_of(z, 0);
        let (from, inside, next) = (k.b, k.m.new_block(), k.m.new_block());
        k.m.terminate(from, Term::CondBr(c, inside, next));
        k.b = inside;
        let mask = k.bit_of(x, 1);
        k.m.terminate(inside, Term::Br(next));
        k.b = next;
        let r = k.m.phi(next, k.bit);
        let f = k.m.bool(false);
        k.m.set_phi(r, vec![(mask, inside), (f, from)]);
        k.when(c, |k| {
            let n = k.op(k.ballot, 116, &[r]);
            k.store(1, n);
        });
        no = Some((f, from));
    });
    let joins: Vec<&Op> = m.blocks.iter().flat_map(|b| &b.phis).map(|&i| &m.insts[i as usize].op).collect();
    assert!(matches!(joins[..], [Op::Phi(of)] if of.contains(&no.unwrap())), "{joins:?}");
}

/// A register a loop writes in the lanes of a mask made each round: after
/// the loop the last write is read, which may be an earlier round's.
#[test]
fn a_loops_register_keeps_the_value_of_a_round_before() {
    let m = settled(|k| {
        let (x, from) = (k.input(0), k.b);
        let head = k.m.new_block();
        k.m.terminate(from, Term::Br(head));
        k.b = head;
        let (r, n) = (k.m.phi(head, k.i32t), k.m.phi(head, k.i32t));
        let y = k.op(k.load, 139, &[n]);
        let c = k.bit_of(y, 0);
        let new = k.select(c, y, r);
        // Read under this round's mask only: not enough.
        k.when(c, |k| k.store(1, new));
        let (one, four) = (k.m.i32(1), k.m.i32(4));
        let next = k.bin(Bin::Add, n, one);
        let more = k.cmp(pred::IULT, next, four);
        let (latch, exit) = (k.b, k.m.new_block());
        k.m.terminate(latch, Term::CondBr(more, head, exit));
        k.m.set_phi(r, vec![(x, from), (new, latch)]);
        let zero = k.m.i32(0);
        k.m.set_phi(n, vec![(zero, from), (next, latch)]);
        k.b = exit;
        k.when(c, |k| k.store(2, new));
        k.when(c, |k| k.store(3, r));
    });
    assert_eq!(selects(&m), 1);
}

#[test]
fn a_join_whose_other_way_nothing_reads_is_the_value_left() {
    let m = settled(|k| {
        let (x, y, z) = (k.input(0), k.input(1), k.input(2));
        let c = k.bit_of(z, 0);
        let (from, inside) = (k.b, k.m.new_block());
        let next = k.m.new_block();
        k.m.terminate(from, Term::CondBr(c, inside, next));
        k.b = inside;
        k.store(1, x);
        k.m.terminate(inside, Term::Br(next));
        k.b = next;
        let r = k.m.phi(next, k.i32t);
        k.m.set_phi(r, vec![(x, inside), (y, from)]);
        k.when(c, |k| k.store(2, r));
    });
    assert!(m.blocks.iter().all(|b| b.phis.is_empty()));
}

/// `p and (q or p)` is `p`: nothing comes of `q`. But it is there, and the
/// load it is made of still runs, for an address that may only be read
/// where `p` holds.
#[test]
fn a_part_of_a_condition_of_no_consequence_still_reads_what_it_did() {
    let make = |k: &mut Kit| {
        let (p, at) = k.guarded();
        let (x, zero) = (k.op(k.load, 139, &[at]), k.m.i32(0));
        let q = k.cmp(pred::NE, x, zero);
        let q = k.bin(Bin::Or, q, p);
        let c = k.bin(Bin::And, p, q);
        k.when(c, |k| k.store(1, at));
    };
    assert_eq!(selects(&settled(make)), 1, "the address");
    BROKEN.set(Broken::Kept);
    let caught = std::panic::catch_unwind(|| settled(make));
    BROKEN.set(Broken::No);
    assert!(caught.is_err());
}

/// [`barriers`]: a value handed over that is loaded, in a later block too,
/// one that is not, and a barrier right after another.
#[test]
fn barriers_nothing_needs_are_counted() {
    let mut k = Kit::new();
    let (x, zero) = (k.input(0), k.m.i32(0));
    let array = k.m.array(2, k.i32t);
    let [read, unread, own] = ["exchange0", "exchange1", "lds"].map(|name| match name {
        "lds" => k.shared,
        _ => k.m.global(name, array, 3),
    });
    for slots in [read, unread, own] {
        let at = k.m.element(k.b, slots, zero);
        k.m.store(k.b, at, x);
        k.op(k.barrier, 80, &[]);
    }
    k.op(k.barrier, 80, &[]);
    let c = k.bit_of(x, 0);
    k.when(c, |k| {
        let at = k.m.element(k.b, read, zero);
        let x = k.m.load(k.b, at);
        k.store(1, x);
        k.op(k.barrier, 80, &[]);
    });
    assert_eq!(barriers(&k.end()), [5, 1, 1]);
}
