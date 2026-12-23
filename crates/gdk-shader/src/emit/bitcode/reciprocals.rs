//! Mac: which short reciprocals (`lower::ops`, `Lower::rcp`: the host's
//! estimate and one step from its error) go back to the plain division,
//! decided once the whole module is there.
//!
//! The short form is the rounded reciprocal where the estimate is the
//! hardware's own. Two kinds of operand get another one from Apple's
//! compiler (measured over all 2^32 floats on a family 10 GPU):
//!
//! - a square root: an estimate of `1 / sqrt(x)` made from `x`, more than a
//!   step off in places. The short form is then a step off for some 640
//!   operands, and longer than the division;
//! - a half widened to a float: the compiler takes the hardware's estimate
//!   for the plain division, one instruction. The short form would be nearer
//!   (the estimate is a step off for one half in fourteen), but longer, and
//!   not what the division gives.
//!
//! The compiler sees through selects, joins and signs as it cleans up, so
//! they are looked through here.

use super::{Bin, Cast, Const, Module, Op, V};

/// `dx.op.unary.f32` operations: FAbs, Sqrt. `dx.op.binary.f32`: FMax, FMin.
const FABS: i64 = 6;
const SQRT: i64 = 24;
const FMAX: i64 = 35;
const FMIN: i64 = 36;

impl Module {
    /// Makes the short reciprocals of square roots and of widened halves
    /// plain divisions again (the module notes).
    pub(crate) fn settle_reciprocals(&mut self) {
        let estimate = |m: &Self, v: V| match v {
            V::Inst(r) => match m.insts[r as usize].op {
                Op::Bin(Bin::DivEstimate, one, x) => Some((one, x)),
                _ => None,
            },
            _ => None,
        };
        // The select between the estimate and its next step is the result.
        let short: Vec<(usize, V, V)> = self
            .insts
            .iter()
            .enumerate()
            .filter_map(|(i, inst)| match inst.op {
                Op::Select(_, _, r) => estimate(self, r).map(|(one, x)| (i, one, x)),
                _ => None,
            })
            .collect();
        if short.is_empty() {
            return;
        }
        let (roots, halves) = (self.square_roots(), self.halves());
        let is = |of: &[bool], x: V| matches!(x, V::Inst(i) if of[i as usize]);
        for (i, one, x) in short {
            if is(&roots, x) || is(&halves, x) {
                self.insts[i].op = Op::Bin(Bin::SDiv, one, x);
            }
        }
    }

    /// The number of the `dx.op` operation `op` calls, if its function's
    /// name starts with `name`, and its operands.
    fn dx_op<'a>(&self, op: &'a Op, name: &str) -> Option<(i64, &'a [V])> {
        let Op::Call(f, args) = op else { return None };
        if !self.funcs[*f as usize].name.starts_with(name) {
            return None;
        }
        Some((self.int_value(args[0])?, &args[1..]))
    }

    /// Per instruction: whether it may be a square root, or one with another
    /// sign, once the host's compiler has cleaned up.
    fn square_roots(&self) -> Vec<bool> {
        let float = |v: V| match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Some(bits),
                _ => None,
            },
            _ => None,
        };
        let one = Some(1.0f32.to_bits());
        let minus_zero = Some(0x8000_0000);
        let mut root = vec![false; self.insts.len()];
        loop {
            let mut changed = false;
            for (i, inst) in self.insts.iter().enumerate() {
                if root[i] {
                    continue;
                }
                let is = |v: V| matches!(v, V::Inst(j) if root[j as usize]);
                root[i] = match &inst.op {
                    Op::Select(_, t, f) => is(*t) || is(*f),
                    Op::Phi(incoming) => incoming.iter().any(|x| is(x.0)),
                    Op::Cast(Cast::Bitcast, x) => is(*x),
                    // -x, x + -0.0 and x * 1.0.
                    Op::Bin(Bin::Sub | Bin::Add, a, b) => {
                        float(*a) == minus_zero && is(*b) || float(*b) == minus_zero && is(*a)
                    }
                    Op::Bin(Bin::Mul, a, b) => float(*a) == one && is(*b) || float(*b) == one && is(*a),
                    op => match self.dx_op(op, "dx.op.unary.f32") {
                        Some((SQRT, _)) => true,
                        Some((FABS, args)) => is(args[0]),
                        _ => false,
                    },
                };
                changed |= root[i];
            }
            if !changed {
                return root;
            }
        }
    }

    /// Per instruction: whether it is a half widened to a float, or a choice
    /// among such halves and constants alone. (Not one with its sign
    /// changed: the compiler makes a full division of that.)
    fn halves(&self) -> Vec<bool> {
        let mut half = vec![true; self.insts.len()];
        loop {
            let mut changed = false;
            for (i, inst) in self.insts.iter().enumerate() {
                if !half[i] {
                    continue;
                }
                let is = |v: V| match v {
                    V::Inst(j) => half[j as usize],
                    V::Const(_) => true,
                    _ => false,
                };
                half[i] = match &inst.op {
                    Op::Select(_, t, f) => is(*t) && is(*f),
                    Op::Phi(incoming) => incoming.iter().all(|x| is(x.0)),
                    Op::Cast(Cast::Bitcast, x) => is(*x),
                    op if self.dx_op(op, "dx.op.legacyF16ToF32").is_some() => true,
                    op => match (self.dx_op(op, "dx.op.unary.f32"), self.dx_op(op, "dx.op.binary.f32")) {
                        (Some((FABS, args)), _) | (_, Some((FMAX | FMIN, args))) => args.iter().all(|&v| is(v)),
                        _ => false,
                    },
                };
                changed |= !half[i];
            }
            if !changed {
                return half;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Term, pred};
    use super::*;

    /// A module with an input, and the short reciprocal of what `operand`
    /// makes of it, stored: whether it stays short.
    fn stays_short(operand: impl Fn(&mut Kit, V) -> V) -> bool {
        let mut m = Module::default();
        let (i32t, f32t, void) = (m.int(32), m.float(), m.void());
        let mut function = |name: &str, ret, params: Vec<_>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, attr, name == "main")
        };
        let pure = Some(Attr::ReadNone);
        let input = function("dx.op.loadInput.f32", f32t, vec![i32t], pure);
        let half = function("dx.op.legacyF16ToF32", f32t, vec![i32t, i32t], pure);
        let unary = function("dx.op.unary.f32", f32t, vec![i32t, f32t], pure);
        let binary = function("dx.op.binary.f32", f32t, vec![i32t, f32t, f32t], pure);
        let store = function("dx.op.bufferStore.f32", void, vec![i32t, f32t], Some(Attr::NoUnwind));
        function("main", void, vec![], None);
        let b = m.new_block();
        let zero = m.i32(0);
        let x = m.call(b, input, vec![zero]);
        let mut kit = Kit { m, b, half, unary, binary };
        let x = operand(&mut kit, x);
        let Kit { mut m, b, .. } = kit;
        let one = m.f32(1.0f32.to_bits());
        let r = m.bin(b, Bin::DivEstimate, one, x);
        let e = m.bin(b, Bin::Mul, x, r);
        let small = m.cmp(b, pred::OLT, e, one);
        let r = m.select(b, small, e, r);
        m.call(b, store, vec![zero, r]);
        m.terminate(b, Term::Ret);
        m.settle_reciprocals();
        m.write();
        let V::Inst(r) = r else { unreachable!() };
        match m.insts[r as usize].op {
            Op::Select(..) => true,
            Op::Bin(Bin::SDiv, a, b) if (a, b) == (one, x) => false,
            ref op => panic!("{op:?}"),
        }
    }

    struct Kit {
        m: Module,
        b: usize,
        half: V,
        unary: V,
        binary: V,
    }

    impl Kit {
        fn op(&mut self, f: V, op: i64, args: &[V]) -> V {
            let op = self.m.i32(op as u32);
            self.m.call(self.b, f, [&[op], args].concat())
        }
        fn sqrt(&mut self, x: V) -> V {
            self.op(self.unary, SQRT, &[x])
        }
        fn half(&mut self, bits: u32) -> V {
            let bits = self.m.i32(bits);
            self.op(self.half, 131, &[bits])
        }
        fn guard(&mut self, x: V) -> V {
            let zero = self.m.f32(0);
            self.m.cmp(self.b, pred::OGT, x, zero)
        }
    }

    #[test]
    fn reciprocals_of_square_roots_and_halves_are_divisions() {
        assert!(stays_short(|_, x| x));
        assert!(!stays_short(|k, x| k.sqrt(x)));
        // Behind a guard, a sign, a cast, a multiply by one and a join.
        assert!(!stays_short(|k, x| {
            let (r, c) = (k.sqrt(x), k.guard(x));
            let r = k.m.select(k.b, c, r, x);
            let minus_zero = k.m.f32(0x8000_0000);
            let r = k.m.bin(k.b, Bin::Sub, minus_zero, r);
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let r = k.m.cast(k.b, Cast::Bitcast, r, i32t);
            let r = k.m.cast(k.b, Cast::Bitcast, r, f32t);
            let one = k.m.f32(1.0f32.to_bits());
            let r = k.m.bin(k.b, Bin::Mul, one, r);
            let next = k.m.new_block();
            k.m.terminate(k.b, Term::Br(next));
            let join = k.m.phi(next, f32t);
            k.m.set_phi(join, vec![(r, k.b)]);
            k.b = next;
            join
        }));
        // What the compiler makes no estimate of a root for.
        assert!(stays_short(|k, x| {
            let r = k.sqrt(x);
            k.m.bin(k.b, Bin::Mul, r, x)
        }));
        assert!(!stays_short(|k, _| k.half(7)));
        assert!(!stays_short(|k, x| {
            let (a, b, c) = (k.half(7), k.half(8), k.guard(x));
            let a = k.op(k.binary, FMAX, &[a, b]);
            k.m.select(k.b, c, a, b)
        }));
        // One that may be any float, and a half with its sign changed.
        assert!(stays_short(|k, x| {
            let (a, c) = (k.half(7), k.guard(x));
            k.m.select(k.b, c, a, x)
        }));
        assert!(stays_short(|k, _| {
            let (a, minus_zero) = (k.half(7), k.m.f32(0x8000_0000));
            k.m.bin(k.b, Bin::Sub, minus_zero, a)
        }));
    }
}
