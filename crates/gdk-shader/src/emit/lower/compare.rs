//! Vector compares (VOPC) and the lane bits they write.

use super::*;

/// The numbers whose `v_cmp_class_f32` class is in `mask`, where they are
/// one run: (whether of the number without its sign, its first, its length).
/// A run of the number itself may go past the last one back to 0. `None` for
/// more than one run, for no class and for every class.
pub(crate) fn class_run(mask: u32) -> Option<(bool, u32, u32)> {
    // From zero up: zeros, denormals, normals, infinity, signalling NaNs,
    // quiet NaNs; where each starts, and its bit with and without the sign.
    const STARTS: [u32; 7] =
        [0, 1, 0x0080_0000, 0x7F80_0000, 0x7F80_0001, 0x7FC0_0000, 0x8000_0000];
    const CLASSES: [[u32; 6]; 2] = [[6, 7, 8, 9, 0, 1], [5, 4, 3, 2, 0, 1]];
    let has = |i: usize| mask >> CLASSES[i / 6][i % 6] & 1 != 0;
    let start = |i: usize| (i as u32 / 6) << 31 | STARTS[i % 6];
    let one = |mut at: Vec<(usize, usize)>| at.pop().filter(|_| at.is_empty());
    // The run of parts `i..i + n` of a ring of twelve.
    let ring = (0..12).filter(|&i| has(i) && !has((i + 11) % 12));
    let ring = ring.map(|i| (i, (1..12).find(|n| !has((i + n) % 12)).unwrap_or(12)));
    if let Some((i, n)) = one(ring.collect()) {
        return Some((false, start(i), start((i + n) % 12).wrapping_sub(start(i))));
    }
    if (0..6).any(|i| has(i) != has(i + 6)) {
        return None;
    }
    let line = (0..6).filter(|&i| has(i) && (i == 0 || !has(i - 1)));
    let line = line.map(|i| (i, (i..6).find(|&e| !has(e)).unwrap_or(6)));
    let (i, e) = one(line.collect())?;
    (e - i < 6).then(|| (true, STARTS[i], STARTS[e] - STARTS[i]))
}

impl<'a> Lower<'a> {
    pub(super) fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), Why> {
        let (op, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let c = self.cur;
        let r = match ty {
            "f32" | "f16" if op == "class" => {
                // Bit k of src1 tests class k: signalling NaN, quiet NaN,
                // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                // The modifiers move the sign bit (a host float abs or
                // negate may flush a denormal or quiet a signalling NaN).
                let f16 = ty == "f16";
                let Fields::Valu(v) = &inst.fields else {
                    unreachable!()
                };
                let (abs, neg) = (v.abs & 1 != 0, v.neg & 1 != 0);
                let x = if f16 {
                    let h = self.half_src(inst, 0)?;
                    self.sign_mods(h, abs, neg, 15)
                } else {
                    let x = self.src_bits(inst, 0)?;
                    self.sign_mods(x, abs, neg, 31)
                };
                let mask = self.src(inst, 1)?;
                if !f16
                    && let Some(r) = self.class_of_known(x, mask)
                {
                    self.lane_bits_for(inst, r);
                    return Ok(());
                }
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                    (10, 15, 0x1F, 0x03FF, 0x0200)
                } else {
                    (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
                };
                let (k_exp, k_sign, k_emax, mant, quiet) = (
                    k(self, exp_sh),
                    k(self, sign_sh),
                    k(self, exp_mask),
                    k(self, mant_mask),
                    k(self, quiet_bit),
                );
                let e = self.s.m.bin(c, Bin::LShr, x, k_exp);
                let e = self.s.m.bin(c, Bin::And, e, k_emax);
                let m = self.s.m.bin(c, Bin::And, x, mant);
                let neg = self.s.m.bin(c, Bin::LShr, x, k_sign);
                let zero = k(self, 0);
                let (e0, emax) = (
                    self.s.m.cmp(c, pred::EQ, e, zero),
                    self.s.m.cmp(c, pred::EQ, e, k_emax),
                );
                let m0 = self.s.m.cmp(c, pred::EQ, m, zero);
                let q = self.s.m.bin(c, Bin::And, x, quiet);
                let q = self.s.m.cmp(c, pred::NE, q, zero);
                // Positive classes 6-9; negative ones are 11 minus those.
                let (normal, inf, zero_c, denorm) =
                    (k(self, 8), k(self, 9), k(self, 6), k(self, 7));
                let t = self.s.m.select(c, m0, zero_c, denorm);
                let t = self.s.m.select(c, e0, t, normal);
                let t = self.s.m.select(c, emax, inf, t);
                let eleven = k(self, 11);
                let mirrored = self.s.m.bin(c, Bin::Sub, eleven, t);
                let is_neg = self.s.m.cmp(c, pred::NE, neg, zero);
                let t = self.s.m.select(c, is_neg, mirrored, t);
                let (one, snan) = (k(self, 1), k(self, 0));
                let nan_class = self.s.m.select(c, q, one, snan);
                let yes = self.s.m.bool(true);
                let nan = self.s.m.bin(c, Bin::Xor, m0, yes);
                let nan = self.s.m.bin(c, Bin::And, nan, emax);
                let t = self.s.m.select(c, nan, nan_class, t);
                let bit = self.s.m.bin(c, Bin::LShr, mask, t);
                let bit = self.s.m.bin(c, Bin::And, bit, one);
                self.s.m.cmp(c, pred::NE, bit, zero)
            }
            "f32" | "f16" => {
                let (a, b) = if ty == "f16" {
                    (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
                } else {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                };
                if op == "lg" {
                    // Ordered and not equal, false for a NaN, as `olt | ogt`.
                    // `fcmp one` means the same, but the AMD D3D12 driver
                    // runs it as unordered (true for a NaN) where NVIDIA
                    // and WARP do not; olt and ogt agree on all three.
                    let lt = self.s.m.cmp(c, pred::OLT, a, b);
                    let gt = self.s.m.cmp(c, pred::OGT, a, b);
                    self.s.m.bin(c, Bin::Or, lt, gt)
                } else if op == "f" || op == "tru" {
                    self.s.m.bool(op == "tru")
                } else {
                    let p = match op {
                        "f" => pred::FALSE,
                        "lt" => pred::OLT,
                        "eq" => pred::OEQ,
                        "le" => pred::OLE,
                        "gt" => pred::OGT,
                        "ge" => pred::OGE,
                        "o" => pred::ORD,
                        "u" => pred::UNO,
                        "nge" => pred::ULT,
                        "nlg" => pred::UEQ,
                        "ngt" => pred::ULE,
                        "nle" => pred::UGT,
                        "neq" => pred::UNE,
                        "nlt" => pred::UGE,
                        "tru" => pred::TRUE,
                        _ => return Err(inst.name()),
                    };
                    self.s.m.cmp(c, p, a, b)
                }
            }
            "u64" | "i64" => {
                // On the two dwords, not as i64: AMD's D3D12 shader compiler
                // orders 64-bit integers as if their dwords were swapped
                // (RX 9070 and gfx1036 alike; equality is unaffected), where
                // WARP compares them right. The high dwords decide, signed
                // for i64; equal ones leave it to the low dwords, unsigned.
                let (alo, ahi) = self.src64_dwords(inst, 0)?;
                let (blo, bhi) = self.src64_dwords(inst, 1)?;
                let signed = ty == "i64";
                let cmp = |l: &mut Self, p, x, y| l.s.m.cmp(c, p, x, y);
                match op {
                    "eq" | "ne" | "lg" => {
                        let lo = cmp(self, pred::EQ, alo, blo);
                        let hi = cmp(self, pred::EQ, ahi, bhi);
                        let eq = self.s.m.bin(c, Bin::And, lo, hi);
                        if op == "eq" {
                            eq
                        } else {
                            let yes = self.s.m.bool(true);
                            self.s.m.bin(c, Bin::Xor, eq, yes)
                        }
                    }
                    "lt" | "le" | "gt" | "ge" => {
                        let (hi_p, lo_p) = match (op, signed) {
                            ("lt", true) => (pred::SLT, pred::IULT),
                            ("le", true) => (pred::SLT, pred::IULE),
                            ("gt", true) => (pred::SGT, pred::IUGT),
                            ("ge", true) => (pred::SGT, pred::IUGE),
                            ("lt", false) => (pred::IULT, pred::IULT),
                            ("le", false) => (pred::IULT, pred::IULE),
                            ("gt", false) => (pred::IUGT, pred::IUGT),
                            _ => (pred::IUGT, pred::IUGE),
                        };
                        let hi = cmp(self, hi_p, ahi, bhi);
                        let hi_eq = cmp(self, pred::EQ, ahi, bhi);
                        let lo = cmp(self, lo_p, alo, blo);
                        let lo = self.s.m.bin(c, Bin::And, hi_eq, lo);
                        self.s.m.bin(c, Bin::Or, hi, lo)
                    }
                    _ => return Err("a 64-bit compare"),
                }
            }
            "u32" | "i32" | "u16" | "i16" => {
                let (a, b) = if ty.ends_with("16") {
                    let (mut a, mut b) = (self.half_int_src(inst, 0)?, self.half_int_src(inst, 1)?);
                    if ty == "i16" {
                        let k16 = self.s.m.i32(16);
                        for x in [&mut a, &mut b] {
                            let t = self.s.m.bin(c, Bin::Shl, *x, k16);
                            *x = self.s.m.bin(c, Bin::AShr, t, k16);
                        }
                    }
                    (a, b)
                } else {
                    (self.src(inst, 0)?, self.src(inst, 1)?)
                };
                let signed = ty == "i32" || ty == "i16";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    "f" | "t" => {
                        self.lane(inst, Some(op == "t"));
                        return Ok(());
                    }
                    _ => return Err("an integer compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            _ => return Err(inst.name()),
        };
        self.lane_bits_for(inst, r);
        Ok(())
    }

    /// Whether the class of float bits `x` is in a constant `mask` whose
    /// classes are one run of numbers ([`class_run`]): an integer compare.
    fn class_of_known(&mut self, x: V, mask: V) -> Option<V> {
        if self.x.mac.no_class_runs {
            return None;
        }
        let (size, first, length) = class_run(self.s.m.int_value(mask)? as u32)?;
        let c = self.cur;
        let x = self.sign_mods(x, size, false, 31);
        let (lo, len) = (self.s.m.i32(first), self.s.m.i32(length));
        let end = if size { 1 << 31 } else { 0 };
        Some(if length == 1 {
            self.s.m.cmp(c, pred::EQ, x, lo)
        } else if first == 0 {
            self.s.m.cmp(c, pred::IULT, x, len)
        } else if first.wrapping_add(length) == end {
            self.s.m.cmp(c, pred::IUGE, x, lo)
        } else {
            let x = self.s.m.bin(c, Bin::Sub, x, lo);
            self.s.m.cmp(c, pred::IULT, x, len)
        })
    }

    pub(super) fn lane(&mut self, inst: &Inst, value: Option<bool>) {
        let b = self.s.m.bool(value == Some(true));
        self.lane_bits_for(inst, b);
    }

    fn lane_bits_for(&mut self, inst: &Inst, r: V) {
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.lane_bits.insert(lo, r);
        }
        for &(_, w) in &inst.writes {
            self.vals
                .entry(w)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
    }
}
