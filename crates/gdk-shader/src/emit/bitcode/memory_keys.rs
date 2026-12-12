//! Mac: what the title-memory lookup cache (`lower::mem_cache`,
//! `emit::Options::no_mem_cache`) proves about addresses from the module
//! alone, and the check that what it reused is defined where it is read.
//!
//! - [`Module::known_low_zeros`]: low bits of a value that are 0 in every
//!   lane, from the instructions that make it (shifts, masks, products,
//!   sums of such values; constants).
//! - [`Module::memory_page_key`]: a key two title addresses share only if
//!   they lie in the same 64 KiB page (the same page-table entry): bits
//!   16-31 of the low dword and the high dword the lookup reads.
//! - [`Module::undominated`]: a reused value read where its definition does
//!   not dominate the read (the lowering then translates without reuse).
//!
//! The proofs are exact for every lane's value whatever the inputs: each
//! step holds for any operand values. Values another lane gives (a lane
//! read at a computed index, a quad read) are not followed: that lane need
//! not be running, and its value is then undefined. Joins are not
//! followed either: their incoming values may still change.
//!
//! macOS port, after srt54558's fork (d2d0cc5, 02d44e8).

use super::{Bin, Cast, Module, Op, TypeDef, V, pred, successors};

/// The 64 KiB title-memory page of an address `(hi:lo)`, as SSA values
/// ([`Module::memory_page_key`]): equal keys, equal pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PageKey {
    /// `lo` (with bits below 16 that cannot carry peeled off) and `hi`; the
    /// flag: `hi` was cut to 16 bits (`& 0xFFFF`), as each access's own
    /// mask makes it.
    Direct(V, V, bool),
    /// `lo = x + y` and `hi = base_hi + carry(x + y)` (a 64-bit add of
    /// `x` to `(base_hi:y)` or the other way round; `x <= y` as values).
    Add64(V, V, V, bool),
    /// `lo = base + k` with no carry into `hi`, where `base` has known low
    /// zeros: `k` with the bits below that alignment cleared (they cannot
    /// carry past bit 15).
    AddNoCarry(V, u32, V, bool),
}

/// How deep [`Module::known_low_zeros`] follows operands.
const DEPTH: u32 = 8;
/// How deep a constant expression is evaluated.
const CONST_DEPTH: u32 = 4;

impl Module {
    /// The bit width of an integer value; `None` for other types.
    fn value_bits(&self, v: V) -> Option<u32> {
        match self.types[self.type_of(v).0 as usize] {
            TypeDef::Int(b) => Some(b.min(64)),
            _ => None,
        }
    }

    /// The value of an integer expression of constants only (`zext(and(6,
    /// 63))`, as a shift amount is made), masked to its width.
    pub(crate) fn eval_const_u64(&self, v: V, depth: u32) -> Option<u64> {
        let bits = self.value_bits(v)?;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        if let Some(x) = self.int_value(v) {
            return Some(x as u64 & mask);
        }
        let V::Inst(i) = v else { return None };
        if depth == 0 {
            return None;
        }
        let r = match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let x = self.eval_const_u64(a, depth - 1)?;
                let y = self.eval_const_u64(b, depth - 1)?;
                match op {
                    Bin::Add => x.wrapping_add(y),
                    Bin::Sub => x.wrapping_sub(y),
                    Bin::Mul => x.wrapping_mul(y),
                    Bin::And => x & y,
                    Bin::Or => x | y,
                    Bin::Xor => x ^ y,
                    Bin::Shl if y < u64::from(bits) => x << y,
                    Bin::LShr if y < u64::from(bits) => x >> y,
                    _ => return None,
                }
            }
            Op::Cast(Cast::ZExt | Cast::Trunc, a) => self.eval_const_u64(a, depth - 1)?,
            _ => return None,
        };
        Some(r & mask)
    }

    /// How many low bits of integer value `v` are 0 in every lane, at
    /// least (0 when nothing is known; the width for 0).
    pub(crate) fn known_low_zeros(&self, v: V) -> u32 {
        self.low_zeros(v, DEPTH)
    }

    fn low_zeros(&self, v: V, depth: u32) -> u32 {
        let Some(bits) = self.value_bits(v) else {
            return 0;
        };
        if let Some(x) = self.eval_const_u64(v, CONST_DEPTH) {
            return if x == 0 {
                bits
            } else {
                x.trailing_zeros().min(bits)
            };
        }
        let V::Inst(i) = v else { return 0 };
        if depth == 0 {
            return 0;
        }
        let z = |x: V| self.low_zeros(x, depth - 1);
        let shift = |s: V| {
            self.eval_const_u64(s, CONST_DEPTH)
                .and_then(|s| u32::try_from(s).ok())
                .filter(|&s| s < bits)
        };
        match &self.insts[i as usize].op {
            // A bit is 0 where either operand's is.
            &Op::Bin(Bin::And, a, b) => z(a).max(z(b)),
            // A sum or difference carries nothing into bits both have 0.
            &Op::Bin(Bin::Or | Bin::Xor | Bin::Add | Bin::Sub, a, b) => z(a).min(z(b)),
            &Op::Bin(Bin::Mul, a, b) => z(a).saturating_add(z(b)).min(bits),
            &Op::Bin(Bin::Shl, a, s) => shift(s).map_or(0, |s| z(a).saturating_add(s).min(bits)),
            &Op::Bin(Bin::LShr | Bin::AShr, a, s) => shift(s).map_or(0, |s| z(a).saturating_sub(s)),
            &Op::Cast(Cast::Trunc, a) => z(a).min(bits),
            &Op::Cast(Cast::ZExt | Cast::SExt, a) => z(a),
            // An integer made a float and back, bit for bit.
            &Op::Cast(Cast::Bitcast, V::Inst(j)) => match self.insts[j as usize].op {
                Op::Cast(Cast::Bitcast, src) => z(src).min(bits),
                _ => 0,
            },
            &Op::Select(_, t, f) => z(t).min(z(f)),
            // The first running lane's value: its operand's alignment
            // holds in every lane that runs (operand 0 is the opcode).
            Op::Call(f, args)
                if args.len() == 2
                    && self.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32" =>
            {
                z(args[1]).min(bits)
            }
            _ => 0,
        }
    }

    /// The page key of title address `(hi:lo)` (`lo` 32-bit): two
    /// addresses with equal keys read the same page-table entry, whatever
    /// the values. Different keys say nothing.
    pub(crate) fn memory_page_key(&self, mut lo: V, mut hi: V) -> PageKey {
        // Peel what only changes bits 0-15 of `lo` and cannot carry.
        for _ in 0..8 {
            let V::Inst(i) = lo else { break };
            if self.value_bits(lo) != Some(32) {
                break;
            }
            let constant = |a: V, b: V| {
                self.int_value(b)
                    .map(|k| (a, k as u32))
                    .or_else(|| self.int_value(a).map(|k| (b, k as u32)))
            };
            let next = match self.insts[i as usize].op {
                // `x | k`, `k` below 2^16.
                Op::Bin(Bin::Or, a, b) => constant(a, b).filter(|&(_, k)| k < 0x1_0000),
                // `x & m`, `m` keeping bits 16-31.
                Op::Bin(Bin::And, a, b) => {
                    constant(a, b).filter(|&(_, m)| m & 0xFFFF_0000 == 0xFFFF_0000)
                }
                // `x + k` where `k` fits in `x`'s known low zeros (below
                // bit 16): an `or`.
                Op::Bin(Bin::Add, a, b) => constant(a, b).filter(|&(x, k)| {
                    let tz = self.known_low_zeros(x).min(16);
                    k < 1 << tz
                }),
                _ => None,
            };
            match next {
                Some((x, _)) => lo = x,
                None => break,
            }
        }
        // `hi & 0xFFFF`, as every access's address makes it.
        let strip = |v: V| -> Option<V> {
            let V::Inst(i) = v else { return None };
            match self.insts[i as usize].op {
                Op::Bin(Bin::And, a, b) if self.int_value(b) == Some(0xFFFF) => Some(a),
                Op::Bin(Bin::And, a, b) if self.int_value(a) == Some(0xFFFF) => Some(b),
                _ => None,
            }
        };
        let mut masked = false;
        while let Some(inner) = strip(hi) {
            hi = inner;
            masked = true;
        }
        // A 64-bit add whose high dword takes the low dword's carry.
        if let V::Inst(li) = lo
            && let Op::Bin(Bin::Add, la, lb) = self.insts[li as usize].op
            && let V::Inst(hi_i) = hi
            && let Op::Bin(Bin::Add, ha, hb) = self.insts[hi_i as usize].op
        {
            let carry = |v: V| -> bool {
                let V::Inst(z) = v else { return false };
                let Op::Cast(Cast::ZExt, c) = self.insts[z as usize].op else {
                    return false;
                };
                let V::Inst(c) = c else { return false };
                matches!(
                    self.insts[c as usize].op,
                    Op::Cmp(pred::IULT, x, y) if x == lo && (y == la || y == lb)
                )
            };
            let base = if carry(hb) {
                Some(ha)
            } else if carry(ha) {
                Some(hb)
            } else {
                None
            };
            if let Some(mut base) = base {
                // Cut to 16 bits after the add, a mask before it changes
                // nothing.
                if masked {
                    while let Some(inner) = strip(base) {
                        base = inner;
                    }
                }
                let (x, y) = if la <= lb { (la, lb) } else { (lb, la) };
                return PageKey::Add64(x, y, base, masked);
            }
        }
        // `base + k` with no carry into `hi`: bits of `k` below `base`'s
        // alignment (at most 16) do not reach bit 16.
        if let V::Inst(li) = lo
            && let Op::Bin(Bin::Add, la, lb) = self.insts[li as usize].op
        {
            let pair = self
                .int_value(lb)
                .map(|k| (la, k as u32))
                .or_else(|| self.int_value(la).map(|k| (lb, k as u32)));
            if let Some((base, k)) = pair {
                let tz = self.known_low_zeros(base).min(16);
                if tz > 0 {
                    return PageKey::AddNoCarry(base, k & !((1u32 << tz) - 1), hi, masked);
                }
            }
        }
        PageKey::Direct(lo, hi, masked)
    }

    /// Whether an access of `bytes` bytes at low address dword `lo` may
    /// reach the next 64 KiB page: false only where `lo`'s alignment keeps
    /// all its bytes in one aligned block of at most 64 KiB.
    pub(crate) fn can_cross_64k_page(&self, lo: V, bytes: u32) -> bool {
        if bytes <= 1 {
            return false;
        }
        let tz = self.known_low_zeros(lo).min(16);
        if bytes <= 1 << tz {
            return false;
        }
        let V::Inst(i) = lo else { return true };
        if self.value_bits(lo) != Some(32) {
            return true;
        }
        let Op::Bin(op @ (Bin::Or | Bin::Add), a, b) = self.insts[i as usize].op else {
            return true;
        };
        let pair = self
            .int_value(b)
            .map(|k| (a, k as u32))
            .or_else(|| self.int_value(a).map(|k| (b, k as u32)));
        let Some((base, k)) = pair else { return true };
        let align = 1u32 << self.known_low_zeros(base).min(16);
        let rest = k & (align - 1);
        // `base | k` with `k` inside the alignment is `base + k`; either
        // way the access starts `rest` bytes into an aligned block.
        let inside = op == Bin::Add || k == rest;
        !(inside && rest.saturating_add(bytes) <= align)
    }

    /// The first of `uses` (a value, and the block that reads it) whose
    /// value is an instruction defined where it does not dominate the
    /// reading block, among the blocks reached from `entry`; `None` if
    /// each is. A reading block nothing reaches is not checked.
    pub(crate) fn undominated(&self, entry: usize, uses: &[(V, usize)]) -> Option<(V, usize)> {
        if uses.is_empty() {
            return None;
        }
        let n = self.blocks.len();
        // Reverse postorder from `entry`.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(entry, 0usize)];
        seen[entry] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(self.blocks[b].term).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy).
        let mut idom = vec![usize::MAX; n];
        idom[entry] = entry;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in preds[b].iter().filter(|&&p| idom[p] != usize::MAX) {
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == entry || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        let mut def = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                def[i as usize] = b;
            }
        }
        uses.iter().copied().find(|&(v, at)| {
            let V::Inst(i) = v else { return false };
            if at >= n || !seen[at] {
                return false;
            }
            let d = def[i as usize];
            d == usize::MAX || !seen[d] || !dominates(d, at)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Term};

    /// A module with one block and the given number of i32 inputs (calls
    /// the analyses cannot see through).
    fn inputs(n: usize) -> (Module, usize, Vec<V>) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t]);
        let f = m.function("dx.op.input", fty, Some(Attr::ReadNone), false);
        let b = m.new_block();
        let xs = (0..n)
            .map(|k| {
                let k = m.i32(k as u32);
                m.call(b, f, vec![k])
            })
            .collect();
        (m, b, xs)
    }

    /// The value of `v` with the inputs `xs` given `vals`, by the module's
    /// own arithmetic (the subset the analyses read).
    fn eval(m: &Module, v: V, xs: &[V], vals: &[u64]) -> u64 {
        if let Some(k) = xs.iter().position(|&x| x == v) {
            return vals[k] & 0xFFFF_FFFF;
        }
        let bits = m.value_bits(v).expect("an integer");
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1 << bits) - 1
        };
        if let Some(x) = m.int_value(v) {
            return x as u64 & mask;
        }
        let V::Inst(i) = v else { panic!("{v:?}") };
        let e = |x| eval(m, x, xs, vals);
        let r = match m.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let (x, y) = (e(a), e(b));
                match op {
                    Bin::Add => x.wrapping_add(y),
                    Bin::Sub => x.wrapping_sub(y),
                    Bin::Mul => x.wrapping_mul(y),
                    Bin::And => x & y,
                    Bin::Or => x | y,
                    Bin::Xor => x ^ y,
                    Bin::Shl => x << (y % u64::from(bits)),
                    Bin::LShr => x >> (y % u64::from(bits)),
                    _ => panic!("{op:?}"),
                }
            }
            Op::Cast(Cast::ZExt | Cast::Trunc, a) => e(a),
            Op::Cmp(pred::IULT, a, b) => u64::from(e(a) < e(b)),
            Op::Select(c, t, f) => {
                if e(c) != 0 {
                    e(t)
                } else {
                    e(f)
                }
            }
            ref op => panic!("{op:?}"),
        };
        r & mask
    }

    /// `(hi:lo) + k` as `Lower::add64` makes it (`hi` and the carry).
    fn add64(m: &mut Module, b: usize, lo: V, hi: V, k: V) -> (V, V) {
        let sum = m.bin(b, Bin::Add, lo, k);
        let carry = m.cmp(b, pred::IULT, sum, lo);
        let i32t = m.int(32);
        let carry = m.cast(b, Cast::ZExt, carry, i32t);
        (sum, m.bin(b, Bin::Add, hi, carry))
    }

    /// A small generator for the property checks (xorshift).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Values near page and dword ends, where proofs go wrong.
        fn value(&mut self) -> u64 {
            let x = self.next();
            match x % 4 {
                0 => x >> 32,
                1 => (x >> 32) | 0xFFC0,
                2 => (x >> 32) & !0xFFFF | 0xFFFF,
                _ => (x >> 32) & !0x3F,
            }
        }
    }

    #[test]
    fn low_zeros_follow_shifts_masks_and_sums() {
        let (mut m, b, xs) = inputs(2);
        let i32t = m.int(32);
        let (k6, k4, km) = (m.i32(6), m.i32(4), m.i32(!63));
        let shl = m.bin(b, Bin::Shl, xs[0], k6);
        assert_eq!(m.known_low_zeros(shl), 6);
        let and = m.bin(b, Bin::And, xs[1], km);
        assert_eq!(m.known_low_zeros(and), 6);
        let k16 = m.i32(16);
        let or = m.bin(b, Bin::Or, and, k16);
        assert_eq!(m.known_low_zeros(or), 4);
        let sum = m.bin(b, Bin::Add, shl, and);
        assert_eq!(m.known_low_zeros(sum), 6);
        let down = m.bin(b, Bin::LShr, shl, k4);
        assert_eq!(m.known_low_zeros(down), 2);
        // A shift by a constant expression (`zext(and(6, 63))`).
        let k63 = m.i32(63);
        let amount = m.bin(b, Bin::And, k6, k63);
        let shl2 = m.bin(b, Bin::Shl, xs[0], amount);
        assert_eq!(m.known_low_zeros(shl2), 6);
        // A shift by an unknown amount, an input, a sum with an input.
        let unknown = m.bin(b, Bin::Shl, xs[0], xs[1]);
        assert_eq!(m.known_low_zeros(unknown), 0);
        assert_eq!(m.known_low_zeros(xs[0]), 0);
        let mixed = m.bin(b, Bin::Add, shl, xs[1]);
        assert_eq!(m.known_low_zeros(mixed), 0);
        // Another lane's value at a computed index is not followed.
        let fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let at = m.function("dx.op.waveReadLaneAt.i32", fty, Some(Attr::NoUnwind), false);
        let op = m.i32(117);
        let read = m.call(b, at, vec![op, shl, xs[1]]);
        assert_eq!(m.known_low_zeros(read), 0);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let first = m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let op = m.i32(118);
        let read = m.call(b, first, vec![op, shl]);
        assert_eq!(m.known_low_zeros(read), 6);
    }

    /// Every key the analyses give two addresses names one page for random
    /// inputs, wherever the keys are equal.
    #[test]
    fn equal_page_keys_are_one_page_for_any_input() {
        let (mut m, b, xs) = inputs(3);
        let (k6, km, kf) = (m.i32(6), m.i32(!63), m.i32(0xFFFF));
        let (base, hi0) = (xs[0], xs[1]);
        let shl = m.bin(b, Bin::Shl, base, k6);
        let aligned = m.bin(b, Bin::And, xs[2], km);
        // Addresses as the lowering makes them: aligned bases plus offsets
        // (`or` inside the alignment, aligned adds, 64-bit adds), the high
        // dword cut to 16 bits.
        let mut addrs: Vec<(V, V)> = Vec::new();
        for lo in [shl, aligned, base] {
            for k in [0u32, 4, 16, 48, 60, 64, 0x40, 0x7C, 0xFFC0, 0x1_0000] {
                let kv = m.i32(k);
                if k < 64 {
                    let or = m.bin(b, Bin::Or, lo, kv);
                    addrs.push((or, hi0));
                }
                let add = m.bin(b, Bin::Add, lo, kv);
                addrs.push((add, hi0));
                let (l, h) = add64(&mut m, b, lo, hi0, kv);
                let h = m.bin(b, Bin::And, h, kf);
                addrs.push((l, h));
                // As `add64` splits a constant at the base's alignment.
                let tz = m.known_low_zeros(lo).min(16);
                let (k_hi, k_lo) = (k & !((1 << tz) - 1), k & ((1 << tz) - 1));
                let kh = m.i32(k_hi);
                let (l, h) = add64(&mut m, b, lo, hi0, kh);
                let kl = m.i32(k_lo);
                let l = m.bin(b, Bin::Or, l, kl);
                let h = m.bin(b, Bin::And, h, kf);
                addrs.push((l, h));
            }
            addrs.push((lo, hi0));
            let h = m.bin(b, Bin::And, hi0, kf);
            addrs.push((lo, h));
        }
        let keys: Vec<PageKey> = addrs
            .iter()
            .map(|&(l, h)| m.memory_page_key(l, h))
            .collect();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut shared, mut kept) = (0, 0);
        for _ in 0..400 {
            let vals = [rng.value(), rng.value(), rng.value()];
            let page = |&(l, h): &(V, V)| (eval(&m, l, &xs, &vals) >> 16, eval(&m, h, &xs, &vals));
            for (a, ka) in addrs.iter().zip(&keys) {
                for (c, kc) in addrs.iter().zip(&keys) {
                    if ka == kc && a != c {
                        shared += 1;
                        assert_eq!(page(a), page(c), "{ka:?}: {a:?} and {c:?} at {vals:x?}");
                    }
                }
                // An access said not to cross keeps its last byte on the page.
                for bytes in [2, 4, 8, 16, 64] {
                    if !m.can_cross_64k_page(a.0, bytes) {
                        kept += 1;
                        let lo = eval(&m, a.0, &xs, &vals);
                        let last = (lo & 0xFFFF_FFFF) + u64::from(bytes) - 1;
                        assert_eq!(lo >> 16, last >> 16, "{a:?} of {bytes} at {vals:x?}");
                    }
                }
            }
        }
        assert!(shared > 0, "no two addresses shared a key");
        assert!(kept > 0, "no access was kept on its page");
    }

    /// Keys of addresses that may lie on different pages differ.
    #[test]
    fn page_keys_tell_apart_what_may_differ() {
        let (mut m, b, xs) = inputs(2);
        let (k6, k4, k64, kf) = (m.i32(6), m.i32(4), m.i32(64), m.i32(0xFFFF));
        let shl = m.bin(b, Bin::Shl, xs[0], k6);
        let key = |m: &Module, l, h| m.memory_page_key(l, h);
        // An unaligned base plus different offsets.
        let (a, ha) = add64(&mut m, b, xs[0], xs[1], k4);
        let (c, hc) = add64(&mut m, b, xs[0], xs[1], k64);
        assert_ne!(key(&m, a, ha), key(&m, c, hc));
        // An aligned base plus its alignment: the next block.
        let (a, ha) = add64(&mut m, b, shl, xs[1], k64);
        assert_ne!(key(&m, a, ha), key(&m, shl, xs[1]));
        // The high dword cut and not.
        let cut = m.bin(b, Bin::And, xs[1], kf);
        assert_ne!(key(&m, shl, cut), key(&m, shl, xs[1]));
        // Inside the alignment: one key.
        let or = m.bin(b, Bin::Or, shl, k4);
        assert_eq!(key(&m, or, xs[1]), key(&m, shl, xs[1]));
    }

    #[test]
    fn a_read_where_its_definition_does_not_dominate_is_found() {
        let (mut m, entry, xs) = inputs(1);
        let (t, f, j) = (m.new_block(), m.new_block(), m.new_block());
        let c = m.cmp(entry, pred::EQ, xs[0], xs[0]);
        m.terminate(entry, Term::CondBr(c, t, f));
        let one = m.i32(1);
        let in_t = m.bin(t, Bin::Add, xs[0], one);
        m.terminate(t, Term::Br(j));
        m.terminate(f, Term::Br(j));
        m.terminate(j, Term::Ret);
        assert_eq!(m.undominated(entry, &[(xs[0], j), (in_t, t)]), None);
        assert_eq!(m.undominated(entry, &[(in_t, j)]), Some((in_t, j)));
        assert_eq!(m.undominated(entry, &[(in_t, f)]), Some((in_t, f)));
    }
}
