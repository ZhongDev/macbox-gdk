//! `ds_max_f32` and `ds_min_f32` (and their `_rtn` forms): float minimum
//! and maximum on an LDS dword, as a compare-exchange loop.
//!
//! DXIL has no float atomics on group-shared memory; a 32-bit
//! compare-exchange on it converts (`ds_cmpst_b32` uses one). Each round a
//! lane loads the dword (its last exchange's answer after the first),
//! works out what the instruction writes over it ([`Lower::lds_float_pick`])
//! and exchanges that for what it loaded; a lane whose exchange found
//! another value in place goes round again with it. Every round some
//! contending lane's exchange succeeds, so the loop ends with no limit,
//! whatever the host's SIMD groups do. The value the successful exchange
//! replaced is the instruction's old value.
//!
//! The pick compares integer keys of the bits, so the host's float compare
//! and its denormal mode play no part. The rules are RDNA2's as a sibling
//! measured them on gfx1036 (f32 denormals kept): a signalling NaN, the
//! data's first, then memory's, is written quieted; otherwise a NaN loses
//! to a number, and of two quiet NaNs the data is written; numbers compare
//! as floats with -0 below +0.
//!
//! Hand port of the VIctory-xmem / larp / victory-bogdy lowering (the same
//! code in each).

use super::*;

impl Lower<'_> {
    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with the
    /// float bits `data`, in the block being lowered; the old bits return.
    // shortcut: denormals compare as kept; with the console's MODE flushing
    // them they would order as zeros of their sign (MODE is not modelled).
    pub(super) fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = self.lds_float_pick(old, data, max);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        // The exchange is strong (as DXC's for HLSL): it failed only where
        // the dword held another value, which the next round starts from.
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; the rules in the module notes).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let signalling = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, signalling)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // a negative float's magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // A NaN in memory: the data (a number, or the second quiet NaN).
        let r = self.s.m.select(c, mn, data, r);
        // A NaN in the data only: memory's number.
        let only_data = {
            let t = self.s.m.bool(true);
            let number = self.s.m.bin(c, Bin::Xor, mn, t);
            self.s.m.bin(c, Bin::And, dn, number)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }
}
