//! DXIL operation helpers: unary and binary float ops, conversions, 16-bit
//! rounding, bit-field extracts and the other arithmetic the ALU lowering shares.

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn unary(&mut self, op: u32, f: V) -> V {
        self.s.op(
            self.cur,
            "unary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[f],
        )
    }

    pub(super) fn binary(&mut self, op: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[a, b],
        )
    }

    /// `dx.op.atomicBinOp.i32` of the handle, operation, coordinates and
    /// value in `args`, in `block`.
    pub(super) fn atomic_bin_op(&mut self, block: usize, args: &[V]) -> V {
        self.s.op(
            block,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            78,
            args,
        )
    }

    /// The f32 of the f16 in the low bits of `h` (`dx.op.legacyF16ToF32`), in
    /// `block`.
    pub(super) fn f16_to_f32(&mut self, block: usize, h: V) -> V {
        self.s.op(
            block,
            "legacyF16ToF32",
            Attr::ReadNone,
            self.s.t.f32,
            131,
            &[h],
        )
    }

    /// The f16 of the f32 `f`, rounded to nearest even, in the low bits
    /// (`dx.op.legacyF32ToF16`), in `block`.
    pub(super) fn f32_to_f16(&mut self, block: usize, f: V) -> V {
        self.s.op(
            block,
            "legacyF32ToF16",
            Attr::ReadNone,
            self.s.t.i32,
            130,
            &[f],
        )
    }

    /// `dx.op.unaryBits.i32` of `a` as the DXIL opcode `op` says, in `block`.
    pub(super) fn unary_bits(&mut self, block: usize, op: u32, a: V) -> V {
        self.s.op(
            block,
            "unaryBits.i32",
            Attr::ReadNone,
            self.s.t.i32,
            op,
            &[a],
        )
    }

    /// A 32-bit denormal as the console's float mode reads it: a zero of its
    /// sign, decided on the bits (the host's own denormal mode varies), or
    /// by a compare with zero on a host that compares denormals as zeros
    /// ([`Self::daz`]).
    pub(super) fn ftz(&mut self, f: V) -> V {
        if let Some(r) = self.ftz_known(f) {
            return r;
        }
        if self.x.mac.no_fast_min_max {
            return self.ftz_bits(f);
        }
        let c = self.cur;
        let x = self.as_int(f);
        let tiny = if self.daz(&[f]) {
            let zero = self.s.m.f32(0);
            self.s.m.cmp(c, pred::OEQ, f, zero)
        } else {
            let (exp, zero) = (self.s.m.i32(0x7F80_0000), self.s.m.i32(0));
            let e = self.s.m.bin(c, Bin::And, x, exp);
            self.s.m.cmp(c, pred::EQ, e, zero)
        };
        let sign = self.s.m.i32(0x8000_0000);
        let s = self.s.m.bin(c, Bin::And, x, sign);
        let r = self.s.m.select(c, tiny, s, x);
        let r = self.as_float(r);
        self.note_flushed(r);
        r
    }

    /// [`Self::ftz`] as it was before [`Self::daz`] (with
    /// [`Mac::no_fast_min_max`]).
    fn ftz_bits(&mut self, f: V) -> V {
        let c = self.cur;
        let x = self.as_int(f);
        let (exp, sign, zero) = (
            self.s.m.i32(0x7F80_0000),
            self.s.m.i32(0x8000_0000),
            self.s.m.i32(0),
        );
        let e = self.s.m.bin(c, Bin::And, x, exp);
        let den = self.s.m.cmp(c, pred::EQ, e, zero);
        let s = self.s.m.bin(c, Bin::And, x, sign);
        let r = self.s.m.select(c, den, s, x);
        let r = self.as_float(r);
        self.note_flushed(r);
        r
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but of the operands with denormals read as zeros and with
    /// -0 ordered below +0 (RDNA2 ISA, `v_max_f32`), where the compare and
    /// select DXIL specifies gives either zero.
    pub(super) fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let short = !self.x.mac.no_fast_min_max;
        let flushed =
            |l: &Self, v: V| l.known.flushed.contains(&v) || l.known.from_int.contains(&v);
        let r = match self.max_min_known(max, a, b) {
            Some(r) => r,
            None if short && flushed(self, a) && flushed(self, b) => {
                self.max_min_flushed(max, a, b)
            }
            // Equal operands are the host's equal ones, denormals among them.
            None if self.daz(&[a, b]) => {
                let r = self.max_min_flushed(max, a, b);
                self.ftz(r)
            }
            None => {
                let (a, b) = (self.ftz(a), self.ftz(b));
                self.max_min_flushed(max, a, b)
            }
        };
        self.note_flushed(r);
        r
    }

    /// Whether the host compares and adds `operands` with denormals read as
    /// zeros where it may (Apple GPUs, [`Mac::fast_flush`]): none is a
    /// constant, which its compiler would fold as IEEE numbers. Never with
    /// [`Mac::no_fast_min_max`].
    pub(super) fn daz(&self, operands: &[V]) -> bool {
        self.x.mac.fast_flush
            && !self.x.mac.no_fast_min_max
            && !operands.iter().any(|&v| self.s.m.maybe_constant(v))
    }

    /// [`Self::max_min`] of operands without denormals: the host's, except
    /// that of equal operands (two zeros, the one place it may choose) it
    /// is +0 unless both are -0 (max), -0 unless neither (min). With
    /// [`Mac::no_fast_min_max`], as before: two zeros told by their bits.
    fn max_min_flushed(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        if self.x.mac.no_fast_min_max {
            let either = self.s.m.bin(c, Bin::Or, ia, ib);
            let magnitude = self.s.m.i32(0x7FFF_FFFF);
            let either = self.s.m.bin(c, Bin::And, either, magnitude);
            let zero = self.s.m.i32(0);
            let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
            // Of two zeros, +0 unless both are -0 (max), -0 unless neither (min).
            let op = if max { Bin::And } else { Bin::Or };
            let sign = self.s.m.bin(c, op, ia, ib);
            let signed = self.as_float(sign);
            return self.s.m.select(c, zeros, signed, r);
        }
        // Operands the host finds equal are two zeros (of either sign) or
        // one number twice, whose bits and-ed or or-ed are its own.
        let tie = self
            .s
            .m
            .bin(c, if max { Bin::And } else { Bin::Or }, ia, ib);
        let tie = self.as_float(tie);
        let equal = self.s.m.cmp(c, pred::OEQ, a, b);
        self.s.m.select(c, equal, tie, r)
    }

    /// `1 / x`, rounded to nearest. A plain division is that on an Apple GPU,
    /// whose compiler makes ten instructions of it. With [`Mac::short_rcp`],
    /// four that give the same bits there: the hardware's estimate `r` (one
    /// step off for a tenth of all operands), its error `e = 1 - x * r`, and
    /// `r + r * e` where `e` is below 1 in size. For a zero, an infinity or
    /// a NaN `e` is a NaN, and where the GPU flushes the reciprocal to zero
    /// it is 1: `r` is the result then.
    ///
    /// Both FMads must reach the hardware fused, since `e` is lost in a
    /// rounded product: they are not marked `dx.precise` (nothing here is),
    /// which makes the converter split them. No rule promises that, nor how
    /// good the estimate is. gdk-gpu's Metal test
    /// `the_short_reciprocal_is_the_division_for_every_float` compares all
    /// 2^32 operands, so a converter or a GPU that differs fails it.
    ///
    /// Of a square root the compiler makes its own, worse estimate, and of
    /// a half the division is one instruction: those go back to the
    /// division when the module is finished (`bitcode::reciprocals`).
    ///
    /// A constant keeps the division: the host's compiler works it out.
    /// `abs(e)` is for one it finds later: worked out with denormals kept,
    /// a denormal's reciprocal may be infinite and `e` minus infinity.
    pub(super) fn rcp(&mut self, x: V) -> V {
        let c = self.cur;
        let one = self.s.m.f32(1.0f32.to_bits());
        if !self.x.mac.short_rcp || matches!(x, V::Const(_)) || self.known.consts.contains_key(&x) {
            return self.s.m.bin(c, Bin::SDiv, one, x);
        }
        let r = self.s.m.bin(c, Bin::DivEstimate, one, x);
        let minus_zero = self.s.m.f32(0x8000_0000);
        let minus_x = self.s.m.bin(c, Bin::Sub, minus_zero, x);
        let e = self.fmad(minus_x, r, one);
        let nearer = self.fmad(r, e, r);
        let size = self.unary(6, e);
        let small = self.s.m.cmp(c, pred::OLT, size, one);
        self.s.m.select(c, small, nearer, r)
    }

    pub(super) fn fmad(&mut self, a: V, b: V, c: V) -> V {
        self.s.op(
            self.cur,
            "tertiary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            46,
            &[a, b, c],
        )
    }

    /// `f` as an f16 in the low bits, rounded as the program's MODE says at
    /// this point: toward zero where it set that for 16-bit results (the
    /// title does around its 16-bit interpolation), else to nearest even;
    /// f32 denormals read as zero; on the bits, where the host's own
    /// conversion rounds as it likes (toward zero on the RX 6700 XT and WARP).
    // shortcut: rounding toward +-infinity, or a mode not known at this
    // point (paths that set it differently join), rounds to nearest even.
    pub(super) fn narrow16(&mut self, f: V) -> V {
        if self.f16_host() {
            return self.narrow16_host(f);
        }
        let rtz = self.mode16 == Some(3);
        let c = self.cur;
        let x = self.as_int(f);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k13, k16, k31) = (k(self, 13), k(self, 16), k(self, 31));
        let t = self.s.m.bin(c, Bin::LShr, x, k16);
        let m = k(self, 0x8000);
        let sign = self.s.m.bin(c, Bin::And, t, m);
        let m = k(self, 0x7FFF_FFFF);
        let a = self.s.m.bin(c, Bin::And, x, m);
        // Normal halves: the exponent rebased, the mantissa rounded.
        let bias = k(self, 0x3800_0000);
        let rebased = self.s.m.bin(c, Bin::Sub, a, bias);
        let normal = if rtz {
            self.s.m.bin(c, Bin::LShr, rebased, k13)
        } else {
            let one = k(self, 1);
            let lsb = self.s.m.bin(c, Bin::LShr, rebased, k13);
            let lsb = self.s.m.bin(c, Bin::And, lsb, one);
            let half = k(self, 0xFFF);
            let up = self.s.m.bin(c, Bin::Add, rebased, half);
            let up = self.s.m.bin(c, Bin::Add, up, lsb);
            self.s.m.bin(c, Bin::LShr, up, k13)
        };
        let (inf, big) = (k(self, 0x7C00), k(self, if rtz { 0x7BFF } else { 0x7C00 }));
        let over = self.s.m.cmp(c, pred::IUGE, normal, inf);
        let normal = self.s.m.select(c, over, big, normal);
        let infinity = k(self, 0x7F80_0000);
        let is_inf = self.s.m.cmp(c, pred::EQ, a, infinity);
        let normal = self.s.m.select(c, is_inf, inf, normal);
        // Denormal halves: the mantissa shifted into units of 2^-24.
        let k23 = k(self, 23);
        let e = self.s.m.bin(c, Bin::LShr, a, k23);
        let k126 = k(self, 126);
        let s = self.s.m.bin(c, Bin::Sub, k126, e);
        let far = self.s.m.cmp(c, pred::IUGT, s, k31);
        let s = self.s.m.select(c, far, k31, s);
        let (frac, hidden, zero) = (k(self, 0x7F_FFFF), k(self, 0x80_0000), k(self, 0));
        let mant = self.s.m.bin(c, Bin::And, a, frac);
        let mant = self.s.m.bin(c, Bin::Or, mant, hidden);
        let f32_denormal = self.s.m.cmp(c, pred::EQ, e, zero);
        let mant = self.s.m.select(c, f32_denormal, zero, mant);
        let q = self.s.m.bin(c, Bin::LShr, mant, s);
        let den = if rtz {
            q
        } else {
            let one = k(self, 1);
            let s1 = self.s.m.bin(c, Bin::Sub, s, one);
            let half = self.s.m.bin(c, Bin::LShr, mant, s1);
            let half = self.s.m.bin(c, Bin::And, half, one);
            let below = self.s.m.bin(c, Bin::Shl, one, s1);
            let below = self.s.m.bin(c, Bin::Sub, below, one);
            let rest = self.s.m.bin(c, Bin::And, mant, below);
            let rest = self.s.m.cmp(c, pred::NE, rest, zero);
            let rest = self.s.m.cast(c, Cast::ZExt, rest, self.s.t.i32);
            let lsb = self.s.m.bin(c, Bin::And, q, one);
            let tie = self.s.m.bin(c, Bin::Or, rest, lsb);
            let up = self.s.m.bin(c, Bin::And, half, tie);
            self.s.m.bin(c, Bin::Add, q, up)
        };
        let min_normal = k(self, 0x3880_0000);
        let small = self.s.m.cmp(c, pred::IULT, a, min_normal);
        let r = self.s.m.select(c, small, den, normal);
        let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
        // A NaN keeps the top of its payload, quieted (as the RX 6700 XT,
        // RDNA2 like the console, converts).
        let payload = self.s.m.bin(c, Bin::LShr, a, k13);
        let (low10, quiet) = (k(self, 0x3FF), k(self, 0x7E00));
        let payload = self.s.m.bin(c, Bin::And, payload, low10);
        let nan = self.s.m.bin(c, Bin::Or, payload, quiet);
        let r = self.s.m.select(c, is_nan, nan, r);
        self.s.m.bin(c, Bin::Or, r, sign)
    }

    /// Fused f16 multiply-add with one nearest-even rounding. The product
    /// of two finite f16s is exact in f32. TwoSum recovers the error of the
    /// f32 addition so a rounded sum at an f16 midpoint can be resolved.
    pub(super) fn fma_f16(&mut self, a: V, b: V, addend: V, clamp: bool) -> V {
        let c = self.cur;
        let m = &mut self.s.m;
        let product = m.bin(c, Bin::Mul, a, b);
        let sum = m.bin(c, Bin::Add, product, addend);
        let addend_hi = m.bin(c, Bin::Sub, sum, product);
        let product_hi = m.bin(c, Bin::Sub, sum, addend_hi);
        let product_lo = m.bin(c, Bin::Sub, product, product_hi);
        let addend_lo = m.bin(c, Bin::Sub, addend, addend_hi);
        let error = m.bin(c, Bin::Add, product_lo, addend_lo);
        // Saturation only changes the sum to an endpoint, neither a midpoint.
        let sum = if clamp { self.unary(7, sum) } else { sum };
        let bits = self.as_int(sum);
        let error_bits = self.as_int(error);
        let m = &mut self.s.m;
        let sign_mask = m.i32(0x8000_0000);
        let sign = m.bin(c, Bin::And, bits, sign_mask);
        let magnitude = m.bin(c, Bin::Xor, bits, sign);
        let error_bits = m.bin(c, Bin::Xor, error_bits, sign);
        let error = self.as_float(error_bits);

        // Pack the f16 ourselves: the legacy conversion may round toward zero.
        let m = &mut self.s.m;
        let one = m.i32(1);
        let zero = m.i32(0);
        let k23 = m.i32(23);
        let exponent = m.bin(c, Bin::LShr, magnitude, k23);
        let min_normal = m.i32(113);
        let normal = m.cmp(c, pred::IUGE, exponent, min_normal);
        let min_midpoint = m.i32(102); // f32 exponent for 2^-25
        let tiny = m.cmp(c, pred::IULT, exponent, min_midpoint);
        let bounded = m.select(c, tiny, min_midpoint, exponent);
        let subnormal_base = m.i32(126);
        let subnormal_shift = m.bin(c, Bin::Sub, subnormal_base, bounded);
        let k13 = m.i32(13);
        let shift = m.select(c, normal, k13, subnormal_shift);
        let bias = m.i32(112 << 23);
        let normal_bits = m.bin(c, Bin::Sub, magnitude, bias);
        let fraction_mask = m.i32(0x007F_FFFF);
        let fraction = m.bin(c, Bin::And, magnitude, fraction_mask);
        let hidden_bit = m.i32(0x0080_0000);
        let subnormal_bits = m.bin(c, Bin::Or, fraction, hidden_bit);
        let significand = m.select(c, normal, normal_bits, subnormal_bits);
        let lower = m.bin(c, Bin::LShr, significand, shift);
        let unit = m.bin(c, Bin::Shl, one, shift);
        let mask = m.bin(c, Bin::Sub, unit, one);
        let remainder = m.bin(c, Bin::And, significand, mask);
        let midpoint = m.bin(c, Bin::LShr, unit, one);
        let above = m.cmp(c, pred::IUGT, remainder, midpoint);
        let at_midpoint = m.cmp(c, pred::EQ, remainder, midpoint);
        let odd = m.bin(c, Bin::And, lower, one);
        let odd = m.cmp(c, pred::NE, odd, zero);
        let fzero = m.f32(0);
        let away = m.cmp(c, pred::OGT, error, fzero);
        let exact = m.cmp(c, pred::OEQ, error, fzero);
        let even_tie = m.bin(c, Bin::And, exact, odd);
        let round_up = m.bin(c, Bin::Or, away, even_tie);
        let round_up = m.bin(c, Bin::And, at_midpoint, round_up);
        let round_up = m.bin(c, Bin::Or, above, round_up);
        let round_up = m.cast(c, Cast::ZExt, round_up, self.s.t.i32);
        let rounded = m.bin(c, Bin::Add, lower, round_up);
        let rounded = m.select(c, tiny, zero, rounded);

        let limit = m.i32(0x4780_0000); // 65536; smaller overflows round up above
        let overflow = m.cmp(c, pred::IUGE, magnitude, limit);
        let infinity = m.i32(0x7C00);
        let rounded = m.select(c, overflow, infinity, rounded);
        let k16 = m.i32(16);
        let sign = m.bin(c, Bin::LShr, sign, k16);
        let rounded = m.bin(c, Bin::Or, sign, rounded);
        let f32_infinity = m.i32(0x7F80_0000);
        let nan = m.cmp(c, pred::IUGT, magnitude, f32_infinity);
        let fallback = self.narrow16(sum);
        self.s.m.select(c, nan, fallback, rounded)
    }

    /// `a * b + addend` of f16 operands (widened) in f32 rounded to odd: the
    /// f32 sum, its last bit set toward the exact value where the sum is
    /// not exact. Narrowed to f16 to nearest even or toward zero
    /// ([`Lower::narrow16`]), that is the exact value rounded once, as the
    /// console's fused `v_fma_f16`, `v_fmac_f16` and `v_pk_fma_f16` are:
    /// rounding to odd at 24 bits keeps the exact value's side of every
    /// boundary of a format of 13 bits or fewer. The product of two f16s is
    /// exact in f32 (22 significant bits, never an f32 denormal), so the
    /// sum is the only rounding, and TwoSum gives its error exactly; that
    /// error is a whole number of 2^-48, never an f32 denormal either. An
    /// infinite or NaN sum makes the error NaN, and the ordered compare
    /// keeps the sum. About 14 operations, against [`Lower::fma_f16`]'s 55;
    /// the narrowing (clamp, round mode, NaN) is the caller's. Mac
    /// (`Mac::no_f16_fused_odd` turns it off); after larp 11f4b76bf.
    pub(super) fn fused_half_sum(&mut self, a: V, b: V, addend: V) -> V {
        let c = self.cur;
        let m = &mut self.s.m;
        let product = m.bin(c, Bin::Mul, a, b);
        let sum = m.bin(c, Bin::Add, product, addend);
        let addend_hi = m.bin(c, Bin::Sub, sum, product);
        let product_hi = m.bin(c, Bin::Sub, sum, addend_hi);
        let product_lo = m.bin(c, Bin::Sub, product, product_hi);
        let addend_lo = m.bin(c, Bin::Sub, addend, addend_hi);
        let error = m.bin(c, Bin::Add, product_lo, addend_lo);
        // Where the exact value is nearer zero than the sum (signs differ),
        // one step down first; then the low bit set. An odd sum stays.
        let bits = self.as_int(sum);
        let error_bits = self.as_int(error);
        let m = &mut self.s.m;
        let signs = m.bin(c, Bin::Xor, bits, error_bits);
        let k31 = m.i32(31);
        let down = m.bin(c, Bin::AShr, signs, k31);
        let toward = m.bin(c, Bin::Add, bits, down);
        let one = m.i32(1);
        let odd = m.bin(c, Bin::Or, toward, one);
        let magnitude = self.unary(6, error);
        let zero = self.s.m.f32(0);
        let inexact = self.s.m.cmp(c, pred::OGT, magnitude, zero);
        let r = self.s.m.select(c, inexact, odd, bits);
        self.as_float(r)
    }

    /// `f` as an f16 in the low bits, rounded toward zero: the nearest-even
    /// conversion, one step back toward zero where it rounded away (which
    /// also turns an overflow to infinity into the largest finite half).
    pub(super) fn f16_toward_zero(&mut self, f: V) -> V {
        let c = self.cur;
        let h = self.f32_to_f16(c, f);
        let back = self.f16_to_f32(c, h);
        let (fa, ba) = (self.unary(6, f), self.unary(6, back));
        // Ordered: never for NaN.
        let away = self.s.m.cmp(c, pred::OGT, ba, fa);
        let one = self.s.m.i32(1);
        let stepped = self.s.m.bin(c, Bin::Sub, h, one);
        self.s.m.select(c, away, stepped, h)
    }

    /// `(a >> off[4:0]) & ((1 << width) - 1)`, sign-extended from the field's
    /// top bit when `signed`; widths from 32 on take every bit. A signed
    /// field that runs past bit 31 extends from bit 31, as the hardware
    /// does: the shift is arithmetic then.
    pub(super) fn bfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let c = self.cur;
        let (k31, k32, zero, one, ones) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(u32::MAX),
        );
        let off = self.s.m.bin(c, Bin::And, off, k31);
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let shifted = self.s.m.bin(c, shift, a, off);
        let full = self.s.m.cmp(c, pred::IUGE, width, k32);
        let w = self.s.m.bin(c, Bin::And, width, k31);
        let mask = self.s.m.bin(c, Bin::Shl, one, w);
        let mask = self.s.m.bin(c, Bin::Sub, mask, one);
        let mask = self.s.m.select(c, full, ones, mask);
        let r = self.s.m.bin(c, Bin::And, shifted, mask);
        if !signed {
            return r;
        }
        // Sign-extend a field narrower than 32 bits (none for width 0).
        let left = self.s.m.bin(c, Bin::Sub, k32, w);
        let left = self.s.m.bin(c, Bin::And, left, k31);
        let t = self.s.m.bin(c, Bin::Shl, r, left);
        let t = self.s.m.bin(c, Bin::AShr, t, left);
        let is0 = self.s.m.cmp(c, pred::EQ, w, zero);
        let keep = self.s.m.bin(c, Bin::Or, full, is0);
        self.s.m.select(c, keep, r, t)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them).
    pub(super) fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        let (a, b, third) = (self.ftz(a), self.ftz(b), self.ftz(third));
        let lo = self.max_min_flushed(false, a, b);
        let hi = self.max_min_flushed(true, a, b);
        let t = self.max_min_flushed(false, hi, third);
        let median = self.max_min_flushed(true, lo, t);
        let least = self.max_min_flushed(false, lo, third);
        let ab = self.s.m.cmp(c, pred::UNO, a, b);
        let nan3 = self.s.m.cmp(c, pred::UNO, third, third);
        let nan = self.s.m.bin(c, Bin::Or, ab, nan3);
        let r = self.s.m.select(c, nan, least, median);
        self.note_flushed(r);
        r
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where it
    /// would round to it (a tiny negative `a`), the result is `below_one`,
    /// the largest value under 1.0 in the operation's width. Hosts differ
    /// here (some give 1.0). Comparing against a `threshold` distinct from
    /// `below_one` prevents drivers (observed on NVIDIA) from folding
    /// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
    pub(super) fn fract(&mut self, a: V, threshold: f32, below_one: f32) -> V {
        let c = self.cur;
        let r = self.unary(22, a);
        let limit = self.s.m.f32(threshold.to_bits());
        let k = self.s.m.f32(below_one.to_bits());
        let over = self.s.m.cmp(c, pred::OGE, r, limit);
        self.s.m.select(c, over, k, r)
    }

    /// `x * 2^n` for a signed integer `n`, on the bits (DXIL has no such
    /// operation, and `2^n` alone can overflow where the product does not).
    /// `n` is added to the exponent field, which is exact. Past its top the
    /// result is an infinity; at 0 or below, a zero of `x`'s sign: the
    /// console's float mode flushes denormal results, and reads a denormal
    /// `x` as a zero. Zeros, infinities and NaNs stay themselves.
    /// shortcut: a program that turns denormals on (`s_denorm_mode`) gets
    /// zeros too, as from any other float operation here.
    pub(super) fn ldexp(&mut self, x: V, n: V) -> V {
        let c = self.cur;
        let bits = self.as_int(x);
        let m = &mut self.s.m;
        let (sign_mask, inf, zero) = (m.i32(0x8000_0000), m.i32(0x7F80_0000), m.i32(0));
        let (k23, k255) = (m.i32(23), m.i32(255));
        let sign = m.bin(c, Bin::And, bits, sign_mask);
        let exp = m.bin(c, Bin::And, bits, inf);
        let e = m.bin(c, Bin::LShr, exp, k23);
        // `e + n` is compared without being added, which could wrap.
        let top = m.bin(c, Bin::Sub, k255, e);
        let over = m.cmp(c, pred::SGE, n, top);
        let bottom = m.bin(c, Bin::Sub, zero, e);
        let under = m.cmp(c, pred::SLE, n, bottom);
        let tiny = m.cmp(c, pred::EQ, exp, zero);
        let under = m.bin(c, Bin::Or, under, tiny);
        let special = m.cmp(c, pred::EQ, exp, inf);
        let step = m.bin(c, Bin::Shl, n, k23);
        let moved = m.bin(c, Bin::Add, bits, step);
        let infinity = m.bin(c, Bin::Or, sign, inf);
        let r = m.select(c, over, infinity, moved);
        let r = m.select(c, under, sign, r);
        let r = m.select(c, special, bits, r);
        let r = self.as_float(r);
        self.note_flushed(r);
        r
    }

    /// Sine, or cosine, of an angle in turns, as the hardware takes it. The
    /// whole turns are taken off first (`x - round_even(x)`, exact, within
    /// half a turn), so a large angle keeps its fraction; scaling to radians
    /// first rounds it away. A zero passes unreduced (the sine of -0 is -0).
    /// The sine of a half turn and the cosine of a quarter turn are exactly
    /// +0 on the hardware, where the host's function of the rounded angle
    /// gives about 1e-7. Infinities and NaN give NaN.
    /// shortcut: below 2^-12 turns the hardware scales by a slightly
    /// different constant than 2π (a last-place difference).
    pub(super) fn trig_turns(&mut self, x: V, cosine: bool) -> V {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let whole = self.unary(26, x);
        let part = self.s.m.bin(c, Bin::Sub, x, whole);
        let is_zero = self.s.m.cmp(c, pred::OEQ, x, zero);
        let part = self.s.m.select(c, is_zero, x, part);
        let k = self.s.m.f32(TWO_PI.to_bits());
        let angle = self.s.m.bin(c, Bin::Mul, part, k);
        let r = self.unary(if cosine { 12 } else { 13 }, angle);
        let at = if cosine { 0.25f32 } else { 0.5 };
        let at = self.s.m.f32(at.to_bits());
        let size = self.unary(6, part);
        let exact = self.s.m.cmp(c, pred::OEQ, size, at);
        let r = self.s.m.select(c, exact, zero, r);
        // The hardware returns NaN for NaN and for infinity, whose reduced
        // part is NaN. Metal's sin and cos give 0 there, so that NaN is
        // passed through here instead of relying on the host.
        let nan = self.s.m.cmp(c, pred::UNO, part, part);
        let r = self.s.m.select(c, nan, part, r);
        if cosine {
            return r;
        }
        // sin(±0) is ±0. Some Metal GPUs (M2) drop the sign through the
        // host's sin or a float select, so a zero input is passed through
        // as integer bits (from nickorlabs's).
        let bits = self.as_int(x);
        let mask = self.s.m.i32(0x7fff_ffff);
        let magnitude = self.s.m.bin(c, Bin::And, bits, mask);
        let zero = self.s.m.i32(0);
        let is_zero = self.s.m.cmp(c, pred::EQ, magnitude, zero);
        let result = self.as_int(r);
        let result = self.s.m.select(c, is_zero, bits, result);
        self.as_float(result)
    }

    /// The high dword of a 32 × 32-bit product.
    pub(super) fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let ext = if signed { Cast::SExt } else { Cast::ZExt };
        let a = self.s.m.cast(c, ext, a, i64t);
        let b = self.s.m.cast(c, ext, b, i64t);
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(c, Bin::LShr, m, k32);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32)
    }

    /// `0 × anything = 0`, as in D3D9. As on RDNA2, a denormal operand counts
    /// as zero, so the test is on the exponent bits rather than a float
    /// compare (whose result would depend on the host's denormal mode), but
    /// where that is known ([`Self::either_zero`]).
    pub(super) fn legacy_mul(&mut self, a: V, b: V) -> V {
        if let Some(r) = self.legacy_mul_known(a, b) {
            return r;
        }
        let c = self.cur;
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let z = if let Some(z) = self.either_zero(a, b) {
            z
        } else {
            let exp = self.s.m.i32(0x7F80_0000);
            let izero = self.s.m.i32(0);
            let is_zero = |l: &mut Self, v: V| {
                let bits = l.as_int(v);
                let e = l.s.m.bin(c, Bin::And, bits, exp);
                l.s.m.cmp(c, pred::EQ, e, izero)
            };
            let az = is_zero(self, a);
            let bz = is_zero(self, b);
            self.s.m.bin(c, Bin::Or, az, bz)
        };
        let zero = self.s.m.f32(0);
        self.s.m.select(c, z, zero, m)
    }

    /// Whether `a` or `b` is a zero or a denormal, on a host that compares
    /// both as zeros ([`Self::daz`]; elsewhere `None`), with
    /// [`Mac::short_zero_mul`]: the smaller of the two in size is zero. Of a
    /// NaN and another value the minimum is the other, as wanted; of two
    /// NaNs a NaN, which equals nothing.
    fn either_zero(&mut self, a: V, b: V) -> Option<V> {
        if !self.x.mac.short_zero_mul {
            return None;
        }
        let c = self.cur;
        // A constant that is neither leaves the other one to look at.
        let never = |l: &Self, v: V| l.known.consts.get(&v).is_some_and(|k| k & 0x7F80_0000 != 0);
        let smaller = if never(self, a) && self.daz(&[b]) {
            b
        } else if never(self, b) && self.daz(&[a]) {
            a
        } else if self.daz(&[a, b]) {
            let (a, b) = (self.unary(6, a), self.unary(6, b));
            self.binary(36, a, b)
        } else {
            return None;
        };
        let zero = self.s.m.f32(0);
        Some(self.s.m.cmp(c, pred::OEQ, smaller, zero))
    }
}
