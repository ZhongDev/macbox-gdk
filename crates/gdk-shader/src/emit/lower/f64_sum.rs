//! Whole-wave sums of 64-bit floats ([`Shape::ActiveF64`], the model taken
//! from upstream) without DXIL doubles: the Mac line's host,
//! D3DMetal, has none, so the fork's own lowering (`makeDouble`,
//! `waveActiveOp.f64`, `splitDouble`) cannot be used here.
//!
//! Only the sum the title has is lowered: of the constant 1.0 in the lanes
//! of a mask and 0.0 in the others, which is how the console compiler
//! counts lanes as a double (the water transmission passes divide a wave
//! sum by it). That sum is the number of lanes in the mask, exactly: every
//! partial sum is a whole number of at most 64, so no addition rounds and
//! their order does not matter. The count is taken as the 32-bit sums of
//! [`Lower::shape`] are: `waveActiveOp.i32` over the host's active lanes,
//! and in halves the two halves' counts added as theirs are
//! ([`Lower::reduction_mode`]: by the exchange or the hand-over across the
//! halves, else refused, or with half-local reads the host wave's own
//! half). So a count and a 32-bit sum in one block are taken alike, and a
//! wave sum is never divided by one half's count. The count is then
//! written as a 64-bit float with integer operations ([`count_f64_high`]).
//! The summand's move may run in the mask's lanes only ([`Lower::moved_in`]).
//! Any other summand is refused: adding doubles in general needs the
//! arithmetic the host lacks.
//!
//! No setting turns this off: without it the programs are refused, and
//! with it the sum is exact wherever a 32-bit wave sum is.
//!
//! [`Shape::ActiveF64`]: super::super::wave::Shape::ActiveF64

use super::*;

/// The high dword of the 64-bit float 1.0; its low dword is 0.
const ONE_HIGH: u32 = 0x3FF0_0000;

/// What the bits of a 32-bit float's exponent and the top of its fraction,
/// moved down 3 places into a 64-bit float's high dword, lack of that
/// float's: the difference of the two exponent biases (1023 - 127), at the
/// 64-bit exponent's place.
const BIAS_STEP: u32 = 896 << 20;

/// The high dword of `n` as a 64-bit float, for `n` below 2^21 (its low
/// dword is then 0): `n` goes to a 32-bit float (exact below 2^24), whose
/// exponent and 20 highest fraction bits are the high dword's but for the
/// bias; the 3 fraction bits that would be the low dword's top are 0 for
/// such `n`. Zero has no exponent to move and stays 0.
pub(crate) fn count_f64_high(m: &mut Module, c: usize, n: V) -> V {
    let f32t = m.float();
    let i32t = m.int(32);
    let f = m.cast(c, Cast::UiToFp, n, f32t);
    let bits = m.cast(c, Cast::Bitcast, f, i32t);
    let (k3, step, zero) = (m.i32(3), m.i32(BIAS_STEP), m.i32(0));
    let high = m.bin(c, Bin::LShr, bits, k3);
    let high = m.bin(c, Bin::Add, high, step);
    let none = m.cmp(c, pred::EQ, n, zero);
    m.select(c, none, zero, high)
}

impl Lower<'_> {
    /// The lanes of `mask`, where the 64-bit float (`lo`, `hi`) is 1.0 in
    /// each of them: the sum over them is then their count.
    pub(super) fn counted_lanes(&mut self, lo: Value, hi: Value, mask: Value) -> Result<Bool, Why> {
        let (x, y) = (self.i32_of(lo)?, self.i32_of(hi)?);
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let is = |v: Value, x: V, k: u32| self.s.m.int_value(x) == Some(k.into()) || self.moved_in(v, k, m);
        if !is(lo, x, 0) || !is(hi, y, ONE_HIGH) {
            return Err("a whole-wave sum of 64-bit floats other than of the constant 1.0");
        }
        Ok(m)
    }

    /// Whether `v` is a move of the constant `k` that every lane of `mask`
    /// runs. The other lanes keep an old value, so `v` is no constant.
    fn moved_in(&self, v: Value, k: u32, mask: Bool) -> bool {
        let st = self.x.st;
        self.x.p.blocks.iter().enumerate().any(|(b, block)| {
            block.insts.iter().enumerate().any(|(i, inst)| {
                let Fields::Valu(f) = &inst.fields else {
                    return false;
                };
                let plain = f.neg == 0 && f.abs == 0 && f.omod == 0 && !f.clamp && f.sdwa.is_none() && f.dpp.is_none();
                inst.name() == "v_mov_b32"
                    && inst.writes.iter().any(|w| w.1 == v)
                    && plain
                    && match f.src[..] {
                        [Operand::Const(c)] => crate::resource::inline(c) == Some(k),
                        [Operand::Literal(x)] => x == k,
                        _ => false,
                    }
                    && st.guards[b][i].is_none_or(|g| !st.bools.meet(&[(mask, true), (g, false)]))
            })
        })
    }

    /// The low or `high` dword of the sum over the wave of the 64-bit float
    /// (`lo`, `hi`) in the lanes of `mask` and 0.0 in the others (the
    /// module notes).
    pub(super) fn active_f64_sum(
        &mut self,
        lo: Value,
        hi: Value,
        mask: Value,
        high: bool,
    ) -> Result<V, Why> {
        // As [`Lower::shape`] has them for a 32-bit sum.
        if self.mask_data == MaskData::None {
            return Err("a wave reduction in a mesh shader");
        }
        let m = self.counted_lanes(lo, hi, mask)?;
        let c = self.cur;
        if !high {
            // A count of at most 64 has no bit in the low dword.
            return Ok(self.s.m.i32(0));
        }
        let mode = self.reduction_mode()?;
        let on = self.boolean(m, c)?;
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let x = self.s.m.select(c, on, one, zero);
        self.s.flags |= flags::WAVE_OPS;
        let (sum, unsigned) = (self.s.m.i8(0), self.s.m.i8(1));
        let i32t = self.s.t.i32;
        let n = self.s.op(
            c,
            "waveActiveOp.i32",
            Attr::NoUnwind,
            i32t,
            119,
            &[x, sum, unsigned],
        );
        // The halves' counts added before either is made a float.
        use super::super::wave::Op;
        let n = match mode {
            halves::Reduction::Host => n,
            halves::Reduction::Exchange => self
                .exchanged_reduction(Op::AddU, n, None, 0)
                .ok_or("a wave reduction's operation")?,
            halves::Reduction::Across => self.reduce_across(Op::AddU, n, n, false, 0)?,
        };
        Ok(count_f64_high(&mut self.s.m, c, n))
    }
}
