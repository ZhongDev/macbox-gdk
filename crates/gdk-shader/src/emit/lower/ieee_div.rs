//! The steps of the IEEE f32 division sequence (`Mac::no_ieee_div`,
//! `emit::Options::no_ieee_div`, `MACBOX_IEEE_DIV=0` refuses them as
//! before). A compiler that must divide to the correctly rounded quotient
//! emits
//!
//! ```text
//! v_div_scale_f32 d', _, d, d, n      ; the denominator, scaled
//! v_div_scale_f32 n', vcc, n, d, n    ; the numerator, scaled (VCC)
//! v_rcp_f32 r, d'                     ; then Newton-Raphson steps on
//! v_fma_f32 ... / v_fmac_f32 ...      ; d', n' and r, each an FMA
//! v_div_fmas_f32 q, e, r, q'          ; the last step, rescaled by VCC
//! v_div_fixup_f32 q, q, d, n          ; zeros, infinities and NaNs
//! ```
//!
//! (either `v_div_scale` may write VCC: the flag depends on `d` and `n`
//! only, so both write the same one). The f64 forms stay refused (no
//! doubles on the host), and so does `v_div_fixup_f16`.
//!
//! [`Lower::div_scale`] follows the RDNA2 ISA's description, in its order:
//! a zero `d` or `n` gives NaN; `exponent(n) - exponent(d) >= 96` (a
//! quotient near the largest float) sets VCC and scales the denominator up
//! by 2^64; a denormal `d` scales both up; a `d` whose reciprocal is a
//! denormal (`|d| > 2^126`) scales both down by 2^64, or, where the
//! quotient is a denormal too, sets VCC and scales only the denominator
//! down (the guide's text says up there, which would overflow `d`); a
//! quotient that is a denormal sets VCC and scales the numerator up; a
//! tiny numerator scales both up. The ISA's tiny numerator has an
//! exponent field of 23 or less; here 55 or less (below 2^-71), so that
//! the residuals of the FMA steps (about 2^-48 of the numerator) stay
//! normal floats on a host that flushes denormal results (Apple GPUs; at
//! 23, some quotients of numerators from 2^-103 up were a step off
//! there), while a denominator scaled with such a numerator stays below
//! 2^119, its reciprocal normal (at 63 it did not). Both operands are
//! scaled alike in that case, so the quotient is the same; only each
//! scale's own result differs from the console's for such numerators.
//! "The
//! quotient is a denormal" is decided exactly on the operands' bits, so it
//! needs no division. Every scale keeps the operands, the reciprocal and
//! the FMA residuals normal floats, and with VCC the scaled quotient is at
//! least 2 (scaled down) or below 2^-61 (scaled up), so
//! [`Lower::div_fmas`] undoes the scale by the magnitude of its third
//! operand (the quotient so far): by 2^64 from 2 up, else by 2^-64.
//!
//! [`Lower::div_fixup`] takes, in priority: `n` NaN (quieted), `d` NaN,
//! 0/0 and inf/inf (`0xFFC00000`), `d` zero or `n` infinite (signed
//! infinity), `d` infinite or `n` zero (signed zero), an exponent gap below
//! -150 (signed zero, the rounded quotient), a NaN quotient (an overflow
//! inside the steps: signed infinity), else the quotient's magnitude with
//! the sign of `n / d` (the corrected order of the siblings' fixup; after
//! larp d8d21dec0, victory-xmem 2773fdfa and minixs 7ee9045d).
//!
//! The host's denormal rules apply (`s_denorm_mode` is not followed):
//! Apple GPUs flush denormal results, so a quotient below 2^-126 comes out
//! zero there where the console, which turns denormals on around the
//! sequence, gives the denormal. A denormal operand is scaled in integers
//! ([`Lower::up64`]), so it divides as the console does.

use super::*;

/// The largest exponent field of a numerator scaled up with its
/// denominator (the module notes; the ISA's is 23).
const TINY_NUMERATOR: u32 = 55;

/// 2^-64, and 2^64.
const DOWN: u32 = 0x1F80_0000;
const UP: u32 = 0x5F80_0000;

impl Lower<'_> {
    /// `v_div_scale_f32`, `v_div_fmas_f32` and `v_div_fixup_f32`, unless
    /// [`super::Mac::no_ieee_div`] (then `None`, and they are refused as
    /// before); `None` for other operations.
    pub(super) fn ieee_div(
        &mut self,
        inst: &Inst,
        name: &str,
        guard: Option<V>,
    ) -> Option<Result<(), Why>> {
        if self.x.mac.no_ieee_div {
            return None;
        }
        Some(match name {
            "v_div_scale_f32" => self.div_scale(inst, guard),
            "v_div_fmas_f32" => self.div_fmas(inst, guard),
            "v_div_fixup_f32" => self.div_fixup(inst, guard),
            _ => return None,
        })
    }

    /// `x * 2^64`, a denormal `x` too: its fraction converted (exact) times
    /// 2^-85, where a host that reads denormals as zeros would give zero.
    fn up64(&mut self, x: V) -> V {
        let c = self.cur;
        let bits = self.as_int(x);
        let m = &mut self.s.m;
        let (sign_mask, exp_mask, frac_mask, zero) = (
            m.i32(0x8000_0000),
            m.i32(0x7F80_0000),
            m.i32(0x007F_FFFF),
            m.i32(0),
        );
        let exp = m.bin(c, Bin::And, bits, exp_mask);
        let small = m.cmp(c, pred::EQ, exp, zero);
        let frac = m.bin(c, Bin::And, bits, frac_mask);
        let sign = m.bin(c, Bin::And, bits, sign_mask);
        let f32t = self.s.t.f32;
        let whole = self.s.m.cast(c, Cast::UiToFp, frac, f32t);
        let k85 = self.s.m.f32(0x1500_0000); // 2^-85
        let scaled = self.s.m.bin(c, Bin::Mul, whole, k85);
        let scaled = self.as_int(scaled);
        let scaled = self.s.m.bin(c, Bin::Or, scaled, sign);
        let scaled = self.as_float(scaled);
        let up = self.s.m.f32(UP);
        let normal = self.s.m.bin(c, Bin::Mul, x, up);
        self.s.m.select(c, small, scaled, normal)
    }

    /// Whether `|n / d| < 2^-126`, exactly, for finite nonzero `n` and `d`
    /// (`n_abs`, `d_abs`: their bits without the sign; `en`, `ed`: their
    /// exponent fields). With `M` the significand as an integer (the hidden
    /// bit for a normal) and `E` the exponent field (1 for a denormal), the
    /// quotient is `M_n / M_d * 2^(E_n - E_d)`, below 2^-126 exactly where
    /// `M_n * 2^k < M_d`, `k = E_n - E_d + 126`: for `k > 0`, where
    /// `M_n <= (M_d - 1) >> k`; else where `M_n >> -k < M_d` (shifts held
    /// to 31, where both sides are settled).
    fn tiny_quotient(&mut self, n_abs: V, d_abs: V, en: V, ed: V) -> V {
        let c = self.cur;
        let m = &mut self.s.m;
        let (zero, one, k31, k126) = (m.i32(0), m.i32(1), m.i32(31), m.i32(126));
        let (frac_mask, hidden) = (m.i32(0x007F_FFFF), m.i32(0x0080_0000));
        let mut parts = |abs: V, e: V| {
            let frac = m.bin(c, Bin::And, abs, frac_mask);
            let with_hidden = m.bin(c, Bin::Or, frac, hidden);
            let denormal = m.cmp(c, pred::EQ, e, zero);
            let sig = m.select(c, denormal, frac, with_hidden);
            let field = m.select(c, denormal, one, e);
            (sig, field)
        };
        let (mn, fen) = parts(n_abs, en);
        let (md, fed) = parts(d_abs, ed);
        let k = m.bin(c, Bin::Sub, fen, fed);
        let k = m.bin(c, Bin::Add, k, k126);
        let up = m.cmp(c, pred::SGT, k, zero);
        let neg = m.bin(c, Bin::Sub, zero, k);
        let shift = m.select(c, up, k, neg);
        let far = m.cmp(c, pred::IUGT, shift, k31);
        let shift = m.select(c, far, k31, shift);
        let below = m.bin(c, Bin::Sub, md, one);
        let below = m.bin(c, Bin::LShr, below, shift);
        let fits = m.cmp(c, pred::IULE, mn, below);
        let down = m.bin(c, Bin::LShr, mn, shift);
        let under = m.cmp(c, pred::IULT, down, md);
        m.select(c, up, fits, under)
    }

    /// `v_div_scale_f32 D, sdst, S0, S1 (d), S2 (n)` (the module notes).
    fn div_scale(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let (s0, d, n) = (
            self.fsrc(inst, 0)?,
            self.fsrc(inst, 1)?,
            self.fsrc(inst, 2)?,
        );
        let (xi, di, ni) = (self.as_int(s0), self.as_int(d), self.as_int(n));
        let m = &mut self.s.m;
        let (abs_mask, zero, k23, k96) = (m.i32(0x7FFF_FFFF), m.i32(0), m.i32(23), m.i32(96));
        let (huge, inf) = (m.i32(0x7E80_0000), m.i32(0x7F80_0000));
        let k255 = m.i32(255);
        let d_abs = m.bin(c, Bin::And, di, abs_mask);
        let n_abs = m.bin(c, Bin::And, ni, abs_mask);
        let ed = m.bin(c, Bin::LShr, d_abs, k23);
        let en = m.bin(c, Bin::LShr, n_abs, k23);
        let d_zero = m.cmp(c, pred::EQ, d_abs, zero);
        let n_zero = m.cmp(c, pred::EQ, n_abs, zero);
        let any_zero = m.bin(c, Bin::Or, d_zero, n_zero);
        let gap = m.bin(c, Bin::Sub, en, ed);
        let gap = m.cmp(c, pred::SGE, gap, k96);
        let d_denormal = m.cmp(c, pred::EQ, ed, zero);
        let over = m.cmp(c, pred::IUGT, d_abs, huge);
        let finite = m.cmp(c, pred::IULT, d_abs, inf);
        let d_huge = m.bin(c, Bin::And, over, finite);
        let k_tiny = m.i32(TINY_NUMERATOR);
        let n_small = m.cmp(c, pred::IULE, en, k_tiny);
        let is_d = m.cmp(c, pred::EQ, xi, di);
        let is_n = m.cmp(c, pred::EQ, xi, ni);
        let n_finite = m.cmp(c, pred::IULT, en, k255);
        let d_finite = m.cmp(c, pred::IULT, ed, k255);
        let both_finite = m.bin(c, Bin::And, n_finite, d_finite);
        let tiny = self.tiny_quotient(n_abs, d_abs, en, ed);
        let m = &mut self.s.m;
        let tiny = m.bin(c, Bin::And, tiny, both_finite);
        let (t, f) = (m.bool(true), m.bool(false));
        // Lowest priority first, each case over the ones below it.
        let up = n_small;
        let down = f;
        let vcc = f;
        let up = m.select(c, tiny, is_n, up);
        let vcc = m.select(c, tiny, t, vcc);
        let small_d = m.select(c, tiny, is_d, t);
        let up = m.select(c, d_huge, f, up);
        let down = m.select(c, d_huge, small_d, down);
        let vcc = m.select(c, d_huge, tiny, vcc);
        let up = m.select(c, d_denormal, t, up);
        let down = m.select(c, d_denormal, f, down);
        let vcc = m.select(c, d_denormal, f, vcc);
        let up = m.select(c, gap, is_d, up);
        let down = m.select(c, gap, f, down);
        let vcc = m.select(c, gap, t, vcc);
        let vcc = m.select(c, any_zero, f, vcc);
        let raised = self.up64(s0);
        let k_down = self.s.m.f32(DOWN);
        let lowered = self.s.m.bin(c, Bin::Mul, s0, k_down);
        let r = self.s.m.select(c, down, lowered, s0);
        let r = self.s.m.select(c, up, raised, r);
        let nan = self.s.m.f32(0x7FC0_0000);
        let r = self.s.m.select(c, any_zero, nan, r);
        self.write_f(inst, r, guard)?;
        if let Some(Operand::Scalar { code, .. }) = v.carry
            && let Some(w) = inst.write(Reg::S(code))
        {
            self.lane_bits.insert(w, vcc);
        }
        for &(_, w) in &inst.writes {
            self.vals
                .entry(w)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
        Ok(())
    }

    /// `v_div_fmas_f32 D, S0, S1, S2`: `S0 * S1 + S2`, and where VCC is
    /// set, times 2^64 if `|S2| >= 2` (a quotient scaled down), else times
    /// 2^-64 (the module notes).
    fn div_fmas(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let c = self.cur;
        let (a, b, acc) = (
            self.fsrc(inst, 0)?,
            self.fsrc(inst, 1)?,
            self.fsrc(inst, 2)?,
        );
        let low = inst.read(Reg::S(crate::ir::VCC));
        let high = if self.x.native.wave64 {
            inst.read(Reg::S(crate::ir::VCC + 1))
        } else {
            None
        };
        let st = self.x.st;
        let mask = low
            .and_then(|lo| {
                st.mask_bits(lo, high)
                    .or_else(|| st.other.get(&lo).copied())
            })
            .ok_or("v_div_fmas_f32 on an untracked VCC")?;
        let vcc = self.boolean(mask, c)?;
        let r = self.fmad(a, b, acc);
        let bits = self.as_int(acc);
        let m = &mut self.s.m;
        let (abs_mask, two) = (m.i32(0x7FFF_FFFF), m.i32(0x4000_0000));
        let magnitude = m.bin(c, Bin::And, bits, abs_mask);
        let big = m.cmp(c, pred::IUGE, magnitude, two);
        let (up, down) = (m.f32(UP), m.f32(DOWN));
        let scale = m.select(c, big, up, down);
        let scaled = m.bin(c, Bin::Mul, r, scale);
        let r = m.select(c, vcc, scaled, r);
        self.write_f(inst, r, guard)
    }

    /// `v_div_fixup_f32 D, S0 (q), S1 (d), S2 (n)` (the module notes).
    fn div_fixup(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let c = self.cur;
        let (q, d, n) = (
            self.fsrc(inst, 0)?,
            self.fsrc(inst, 1)?,
            self.fsrc(inst, 2)?,
        );
        let (qi, di, ni) = (self.as_int(q), self.as_int(d), self.as_int(n));
        let m = &mut self.s.m;
        let (sign_mask, abs_mask, inf) =
            (m.i32(0x8000_0000), m.i32(0x7FFF_FFFF), m.i32(0x7F80_0000));
        let (quiet, invalid, zero) = (m.i32(0x0040_0000), m.i32(0xFFC0_0000), m.i32(0));
        let (k23, k150) = (m.i32(23), m.i32(-150i32 as u32));
        let sign = m.bin(c, Bin::Xor, ni, di);
        let sign = m.bin(c, Bin::And, sign, sign_mask);
        let q_abs = m.bin(c, Bin::And, qi, abs_mask);
        let d_abs = m.bin(c, Bin::And, di, abs_mask);
        let n_abs = m.bin(c, Bin::And, ni, abs_mask);
        let q_nan = m.cmp(c, pred::IUGT, q_abs, inf);
        let d_nan = m.cmp(c, pred::IUGT, d_abs, inf);
        let n_nan = m.cmp(c, pred::IUGT, n_abs, inf);
        let d_inf = m.cmp(c, pred::EQ, d_abs, inf);
        let n_inf = m.cmp(c, pred::EQ, n_abs, inf);
        let d_zero = m.cmp(c, pred::EQ, d_abs, zero);
        let n_zero = m.cmp(c, pred::EQ, n_abs, zero);
        let zeros = m.bin(c, Bin::And, n_zero, d_zero);
        let infs = m.bin(c, Bin::And, n_inf, d_inf);
        let neither = m.bin(c, Bin::Or, zeros, infs);
        let to_inf = m.bin(c, Bin::Or, d_zero, n_inf);
        let to_zero = m.bin(c, Bin::Or, d_inf, n_zero);
        let en = m.bin(c, Bin::LShr, n_abs, k23);
        let ed = m.bin(c, Bin::LShr, d_abs, k23);
        let gap = m.bin(c, Bin::Sub, en, ed);
        let under = m.cmp(c, pred::SLT, gap, k150);
        let signed_q = m.bin(c, Bin::Or, sign, q_abs);
        let signed_inf = m.bin(c, Bin::Or, sign, inf);
        let n_quiet = m.bin(c, Bin::Or, ni, quiet);
        let d_quiet = m.bin(c, Bin::Or, di, quiet);
        let r = m.select(c, q_nan, signed_inf, signed_q);
        let r = m.select(c, under, sign, r);
        let r = m.select(c, to_zero, sign, r);
        let r = m.select(c, to_inf, signed_inf, r);
        let r = m.select(c, neither, invalid, r);
        let r = m.select(c, d_nan, d_quiet, r);
        let r = m.select(c, n_nan, n_quiet, r);
        let r = self.as_float(r);
        self.write_f(inst, r, guard)
    }
}
