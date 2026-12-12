//! `v_readfirstlane_b32` where lanes outside EXEC run it too: the lowest
//! lane of the console's EXEC, from EXEC as data.
//!
//! The console reads the lowest lane whose EXEC bit is set. Without console
//! lanes the read is the host wave's first active lane, which is that lane
//! wherever only lanes in EXEC reach the read (no guard). Lanes outside
//! EXEC reach it under a straight-line `v_cmpx`, past a branch every lane
//! takes with the wave (`structure::Lanes::alike_branch`), or where an EXEC
//! narrowed without an execz skip: there the host's first lane can be one
//! outside EXEC, whose register the narrowed code never wrote, and the
//! scalar it gives every lane is wrong (a loop bound, a load address).
//!
//! Here, under a guard, EXEC at the read is a ballot taken in the block
//! that writes it ([`Lower::exec_ballot`]; in halves, the host wave's own
//! lanes, [`Lower::exec_half_ballot`]), not a ballot of the guard inside
//! the branch, which D3DMetal does not keep exact. Its lowest set bit is
//! the lane read. A host wave with no lane in EXEC reads its first lane as
//! before, as does any read whose EXEC has no such ballot.

use super::*;

impl Lower<'_> {
    /// The console's first lane of `x` at `inst` (of the block being
    /// lowered), where its guard says lanes outside EXEC reach it; `None`
    /// where none do, with [`crate::ir::Program::per_lane_branches`], or
    /// where EXEC there has no ballot.
    pub(super) fn exec_first_lane(&mut self, inst: &Inst, x: V) -> Option<V> {
        if self.x.p.per_lane_branches {
            return None;
        }
        let b = self.cur_ir;
        let i = self.x.p.blocks[b]
            .insts
            .iter()
            .position(|y| std::ptr::eq(y, inst))?;
        self.x.st.guards[b][i]?;
        let (lo, hi) = if self.halves {
            self.exec_half_ballot(inst)?
        } else {
            self.exec_ballot(inst)?
        };
        let c = self.cur;
        let (zero, k32) = (self.s.m.i32(0), self.s.m.i32(32));
        let flo = self.unary_bits(c, 32, lo);
        let fhi = self.unary_bits(c, 32, hi);
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        let some_lo = self.s.m.cmp(c, pred::NE, lo, zero);
        let lane = self.s.m.select(c, some_lo, flo, fhi);
        let both = self.s.m.bin(c, Bin::Or, lo, hi);
        let some = self.s.m.cmp(c, pred::NE, both, zero);
        // No lane in EXEC: a lane the host runs, as before.
        let lane = self.s.m.select(c, some, lane, zero);
        let read = self.read_lane(x, lane);
        self.s.flags |= flags::WAVE_OPS;
        let first = self.s.op(
            c,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            118,
            &[x],
        );
        Some(self.s.m.select(c, some, read, first))
    }
}
