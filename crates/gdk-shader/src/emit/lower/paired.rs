//! Paired wave64 (`Options::paired_waves`, `emit::lockstep::paired_exact`):
//! a console wave of 64 lanes in one 32-lane host wave, each host thread
//! running two console lanes, `n` (the lower) and `n + 32` (the upper).
//!
//! The host group is half the console's (rounded up to whole console
//! waves), and host wave `w` holds console wave `w` whole. So:
//!
//! * a ballot of a lane mask is two host ballots, the lower lanes' and the
//!   upper lanes' (the mask's two dwords);
//! * `v_readlane_b32` and `v_readfirstlane_b32` read the lower or the upper
//!   value of the host lane `lane & 31`;
//! * a wave reduction or prefix sum is the host's over each lane, combined;
//! * LDS shared by lanes of one console wave is shared by one host wave,
//!   whose accesses a group-shared memory fence orders (`dx.op.barrier`
//!   mode 8, no thread-group sync), where the halves needed group barriers;
//! * every branch on lane data is decided for the console wave by ballots
//!   of both lanes (`Lower::paired_lockstep_stay`), so the console waves of
//!   a group go their own ways, as on the console, with no group barrier.
//!
//! Each instruction is lowered once per lane, with the per-lane state
//! ([`Twin`]: registers' values, lane booleans, phis) swapped between them;
//! scalar instructions whose operands are the same in both lanes are lowered
//! once and their results copied ([`Lower::mirror`]), as are unguarded
//! vector arithmetic and loads whose operands are the same values.
//!
//! What it costs: each host thread holds two lanes' VGPRs and runs each
//! vector instruction twice; a group has half the threads. Off by default.
//!
//! macOS port, after srt54558's fork (5bc9f7e, 976a74e, f4f1de4, 5cdc696,
//! a651e22), without its 64-bit float sum narrowed to 32 bits
//! ([`f64_sum`](super::f64_sum)'s rule holds here too) and without its
//! title-memory lookup changes (`mem_cache` is off in paired programs).

use super::*;

/// The per-lane state of the console lane not being lowered.
#[derive(Clone, Default)]
pub(super) struct Twin {
    lane_fail: Map<Value, Why>,
    vals: Map<Value, Val>,
    floats: Map<Value, V>,
    low16: Map<Value, V>,
    bools: Map<(usize, Bool), V>,
    lane_bits: Map<Value, V>,
    mask_phis: Map<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    handles: Map<HandleKey, V>,
    half_ballots: Map<Value, V>,
    relabelled: Option<V>,
}

/// A data-share instruction that reads or writes LDS memory (not a lane
/// permutation through the data-share unit).
fn lds_memory(inst: &Inst) -> bool {
    let name = inst.name();
    matches!(inst.fields, Fields::Ds { .. })
        && !name.starts_with("ds_swizzle")
        && !name.contains("permute")
}

impl Lower<'_> {
    /// Swaps the lane being lowered (`n` and `n + 32`) with [`Lower::twin`].
    pub(super) fn swap_lanes(&mut self) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        std::mem::swap(&mut self.lane_fail, &mut t.lane_fail);
        std::mem::swap(&mut self.vals, &mut t.vals);
        std::mem::swap(&mut self.floats, &mut t.floats);
        std::mem::swap(&mut self.low16, &mut t.low16);
        std::mem::swap(&mut self.bools, &mut t.bools);
        std::mem::swap(&mut self.lane_bits, &mut t.lane_bits);
        std::mem::swap(&mut self.mask_phis, &mut t.mask_phis);
        std::mem::swap(&mut self.pending_masks, &mut t.pending_masks);
        std::mem::swap(&mut self.data_phis, &mut t.data_phis);
        std::mem::swap(&mut self.handles, &mut t.handles);
        std::mem::swap(&mut self.half_ballots, &mut t.half_ballots);
        std::mem::swap(&mut self.relabelled, &mut t.relabelled);
        self.upper = !self.upper;
    }

    /// `f` for the lower lane, then the upper lane; the lane being lowered
    /// stays the one it was.
    pub(super) fn both<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T, Why>,
    ) -> Result<[T; 2], Why> {
        let was_upper = self.upper;
        if was_upper {
            self.swap_lanes();
        }
        let lo = f(self);
        self.swap_lanes();
        let hi = f(self);
        if !was_upper {
            self.swap_lanes();
        }
        Ok([lo?, hi?])
    }

    /// `f` for the lane being lowered, then (paired) for the other one.
    pub(super) fn each_lane(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<(), Stop>,
    ) -> Result<(), Stop> {
        f(self)?;
        if self.paired {
            self.swap_lanes();
            let r = f(self);
            self.swap_lanes();
            r?;
        }
        Ok(())
    }

    /// The console's thread group size, where paired lowering declares the
    /// host's (half of it).
    pub(super) fn console_threads(&self) -> Option<[u32; 3]> {
        match self.x.native.io {
            StageIo::Cs(cs) if self.paired => Some(cs.threads),
            _ => self.s.threads,
        }
    }

    /// The console's flat thread id of this lane: host wave `w` holds the
    /// console's `64 w + n` (lower lane) and `64 w + n + 32` (upper lane).
    /// Made once, in the entry block, for both lanes.
    pub(super) fn paired_console_flat(&mut self) -> V {
        if let Some(f) = self.relabelled {
            return f;
        }
        let e = self.s.entry;
        let i32t = self.s.t.i32;
        let flat = self
            .s
            .op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let first = self
            .s
            .op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[flat]);
        let (not31, one, k32) = (self.s.m.i32(!31), self.s.m.i32(1), self.s.m.i32(32));
        let base = self.s.m.bin(e, Bin::And, first, not31);
        let base = self.s.m.bin(e, Bin::Shl, base, one);
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let lower = self.s.m.bin(e, Bin::Add, base, lane);
        let upper = self.s.m.bin(e, Bin::Add, lower, k32);
        self.s.flags |= flags::WAVE_OPS;
        let (mine, other) = if self.upper {
            (upper, lower)
        } else {
            (lower, upper)
        };
        self.relabelled = Some(mine);
        if let Some(t) = self.twin.as_deref_mut() {
            t.relabelled = Some(other);
        }
        mine
    }

    /// This lane's index in its console wave: the host lane, plus 32 in the
    /// upper lane.
    pub(super) fn paired_console_lane(&mut self) -> V {
        let e = self.s.entry;
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[]);
        self.s.flags |= flags::WAVE_OPS;
        if self.upper {
            let k32 = self.s.m.i32(32);
            self.s.m.bin(e, Bin::Add, lane, k32)
        } else {
            lane
        }
    }

    /// The host wave's ballot of `bit` (its one dword), in block `at`.
    fn paired_host_ballot(&mut self, at: usize, bit: V) -> V {
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self
            .s
            .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        self.s.m.extract(at, r, 0)
    }

    /// The console wave's ballot of `bit` (made for each lane) in block
    /// `at`: the lower lanes' host ballot is its low dword, the upper
    /// lanes' its high dword.
    pub(super) fn paired_ballot(
        &mut self,
        at: usize,
        mut bit: impl FnMut(&mut Self) -> Result<V, Why>,
    ) -> Result<(V, V), Why> {
        let [lo, hi] = self.both(|l| bit(l))?;
        let x = self.paired_host_ballot(at, lo);
        let y = self.paired_host_ballot(at, hi);
        Ok((x, y))
    }

    /// Copies what `inst`, lowered once for both lanes, wrote to the other
    /// lane's state.
    fn mirror(&mut self, inst: &Inst) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        for &(_, w) in &inst.writes {
            if let Some(&v) = self.vals.get(&w) {
                t.vals.insert(w, v);
            }
            if let Some(&v) = self.floats.get(&w) {
                t.floats.insert(w, v);
            }
            if let Some(&v) = self.low16.get(&w) {
                t.low16.insert(w, v);
            }
            if let Some(&why) = self.lane_fail.get(&w) {
                t.lane_fail.insert(w, why);
            }
        }
    }

    /// A group-shared memory fence without a thread-group sync
    /// (`dx.op.barrier` mode 8): orders the LDS accesses of the lanes of
    /// one host wave, which may sit in code only some host waves run.
    pub(super) fn lds_fence(&mut self) {
        self.barrier_with(self.cur, 8);
    }

    /// Whether `inst`'s operands are the same values in both lanes, where it
    /// runs in every lane that reaches it (no guard): it then gives the same
    /// result in both, and is lowered once.
    fn same_in_both(&self, b: usize, i: usize, inst: &Inst) -> bool {
        let st = self.x.st;
        st.guards[b][i].is_none()
            && !inst.writes.is_empty()
            && inst.writes.iter().all(|&(r, _)| matches!(r, Reg::V(_)))
            && self.twin.as_deref().is_some_and(|t| {
                inst.reads.iter().all(|&(r, v)| {
                    !matches!(r, Reg::S(EXEC) | Reg::S(VCC))
                        && !st.masks.contains_key(&v)
                        && !st.highs.contains_key(&v)
                        && !st.other.contains_key(&v)
                        && self.vals.get(&v) == t.vals.get(&v)
                        && self.floats.get(&v) == t.floats.get(&v)
                        && self.low16.get(&v) == t.low16.get(&v)
                })
            })
    }

    /// Instruction `i` of IR block `b`, paired.
    pub(super) fn paired_inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let name = inst.name();
        if matches!(inst.fields, Fields::Sopp { .. }) {
            self.inst(b, i)?;
            self.mirror(inst);
            if name == "s_barrier" {
                self.lds_last = None;
            }
            return Ok(());
        }
        if matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. }) {
            let same = !self.waterfall_loads.contains(&(b, i))
                && self.twin.as_deref().is_some_and(|t| {
                    inst.reads
                        .iter()
                        .all(|&(_, r)| self.vals.get(&r) == t.vals.get(&r))
                });
            if !same {
                self.inst(b, i)?;
                self.swap_lanes();
                let r = self.inst(b, i);
                self.swap_lanes();
                return r;
            }
            self.inst(b, i)?;
            // The SCC of a mask operation ("some lane is set") is the
            // console wave's, both lanes' ballots: exact here, so it is
            // data as well (a select or phi reads it).
            if let Some(scc) = inst.write(Reg::Scc)
                && matches!(self.vals.get(&scc), Some(Val::Missing(_)) | None)
                && let Some(&(_, mask)) = inst
                    .writes
                    .iter()
                    .find(|&&(r, w)| matches!(r, Reg::S(_)) && self.x.st.masks.contains_key(&w))
                && let Some(&m) = self.x.st.masks.get(&mask)
            {
                let c = self.cur;
                if let Ok((lo, hi)) = self.paired_ballot(c, |l| l.boolean(m, c)) {
                    let any = self.s.m.bin(c, Bin::Or, lo, hi);
                    let zero = self.s.m.i32(0);
                    let some = self.s.m.cmp(c, pred::NE, any, zero);
                    self.vals.insert(scc, Val::Bit(some));
                }
            }
            self.mirror(inst);
            return Ok(());
        }
        let waterfall = inst
            .writes
            .first()
            .is_some_and(|w| self.waterfall_reads.contains(&w.1));
        if name == "v_readlane_b32" || name == "v_readfirstlane_b32" && !waterfall {
            self.paired_cross(b, i, inst)
                .map_err(|w| unsupported(offset, w))?;
            self.mirror(inst);
            return Ok(());
        }
        // Unguarded arithmetic and loads of the same values in both lanes.
        let same = !waterfall && self.same_in_both(b, i, inst);
        let arithmetic = same
            && matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_none() && v.carry.is_none())
            && !matches!(name, "v_cndmask_b32" | "v_writelane_b32")
            && !name.starts_with("v_mbcnt")
            && !name.starts_with("v_interp_")
            && !name.contains("lane")
            && !name.contains("swizzle");
        let load = same
            && !self.waterfall_loads.contains(&(b, i))
            && (matches!(inst.fields, Fields::Buffer { .. } | Fields::Flat { .. })
                && (name.starts_with("buffer_load_") || name.starts_with("global_load_"))
                || matches!(inst.fields, Fields::Image { .. })
                    && (name.starts_with("image_load")
                        || name.starts_with("image_sample")
                        || name.starts_with("image_gather")));
        if arithmetic || load {
            self.inst(b, i)?;
            self.mirror(inst);
            return Ok(());
        }
        // LDS: a fence before a write that follows a read or anything else,
        // and before a read or atomic that follows a write; a run of plain
        // writes shares one, and an atomic (a read and a write) is fenced
        // after it too. Also at the end of the block ([`Lower::blocks`]).
        let lds = lds_memory(inst);
        let write = lds && !name.starts_with("ds_read");
        let plain_write = lds && name.starts_with("ds_write");
        if lds {
            if write && self.lds_last != Some(true) || !plain_write && self.lds_last == Some(true) {
                self.lds_fence();
            }
            self.lds_last = Some(plain_write);
        }
        self.inst(b, i)?;
        self.swap_lanes();
        let r = self.inst(b, i);
        self.swap_lanes();
        r?;
        if write && !plain_write {
            self.lds_fence();
            self.lds_last = Some(false);
        }
        Ok(())
    }

    /// The console wave's first lane in EXEC at instruction `i` of IR block
    /// `b` (0 to 63; 0 where no lane is).
    fn paired_first_lane(&mut self, b: usize, i: usize) -> Result<V, Why> {
        let c = self.cur;
        let on = self.s.m.bool(true);
        let (lo, hi) = self.paired_ballot(c, |l| Ok(l.guard(b, i)?.unwrap_or(on)))?;
        let (zero, k32) = (self.s.m.i32(0), self.s.m.i32(32));
        let some_lo = self.s.m.cmp(c, pred::NE, lo, zero);
        let some_hi = self.s.m.cmp(c, pred::NE, hi, zero);
        let first_lo = self.unary_bits(c, 32, lo);
        let first_hi = self.unary_bits(c, 32, hi);
        let first_hi = self.s.m.bin(c, Bin::Add, first_hi, k32);
        let upper = self.s.m.select(c, some_hi, first_hi, zero);
        Ok(self.s.m.select(c, some_lo, first_lo, upper))
    }

    /// `v_readlane_b32` and `v_readfirstlane_b32`, paired: console lane `k`
    /// is host lane `k & 31`'s lower value below 32, its upper value from 32.
    fn paired_cross(&mut self, b: usize, i: usize, inst: &Inst) -> Result<(), Why> {
        self.mask_ok = self.mask_data == MaskData::Console;
        let Fields::Valu(v) = &inst.fields else {
            return Err("a lane read that is no vector instruction");
        };
        let lane = if inst.name() == "v_readlane_b32" {
            self.operand(inst, v.src.get(1).ok_or("a lane operand")?)?
        } else {
            self.paired_first_lane(b, i)?
        };
        let src = v.src.first().ok_or("a source operand")?;
        let [lo, hi] = self.both(|l| l.operand(inst, src))?;
        let c = self.cur;
        let (k31, k32, k63) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(63));
        let lane = self.s.m.bin(c, Bin::And, lane, k63);
        let at = self.s.m.bin(c, Bin::And, lane, k31);
        let (x, y) = (self.read_lane(lo, at), self.read_lane(hi, at));
        let below = self.s.m.cmp(c, pred::IULT, lane, k32);
        let r = self.s.m.select(c, below, x, y);
        self.s.flags |= flags::WAVE_OPS;
        self.write_i(inst, r, None)
    }

    /// A group-lockstep branch decided for the console wave, paired: host
    /// ballots of both lanes, nothing shared with the other host waves.
    pub(super) fn paired_lockstep_stay(
        &mut self,
        gb: super::super::lockstep::GroupBranch,
    ) -> Result<V, Why> {
        use super::super::lockstep::GroupCond;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let ones = self.s.m.i32(u32::MAX);
        let any = |l: &mut Self, (lo, hi): (V, V)| {
            let either = l.s.m.bin(c, Bin::Or, lo, hi);
            l.s.m.cmp(c, pred::NE, either, zero)
        };
        Ok(match gb.cond {
            GroupCond::Const(v) => self.s.m.bool(v),
            GroupCond::LaneZero(bit) => {
                let [b, _] = self.both(|l| l.boolean(bit, c))?;
                let x = self.s.m.cast(c, Cast::ZExt, b, self.s.t.i32);
                let first = self.read_lane(x, zero);
                self.s.flags |= flags::WAVE_OPS;
                self.s.m.cmp(c, pred::NE, first, zero)
            }
            GroupCond::AnyTrueUnmasked(bit) => {
                let xy = self.paired_ballot(c, |l| l.boolean(bit, c))?;
                any(self, xy)
            }
            GroupCond::NoneTrue(bit) => {
                let xy = self.paired_ballot(c, |l| l.boolean(bit, c))?;
                let some = any(self, xy);
                let t = self.s.m.bool(true);
                self.s.m.bin(c, Bin::Xor, some, t)
            }
            GroupCond::AllTrue(bit) => {
                let (lo, hi) = self.paired_ballot(c, |l| l.boolean(bit, c))?;
                let both = self.s.m.bin(c, Bin::And, lo, hi);
                self.s.m.cmp(c, pred::EQ, both, ones)
            }
            GroupCond::AnyTrue(bit) => {
                let xy = self.paired_ballot(c, |l| {
                    let (e, b) = (l.boolean(gb.exec, c)?, l.boolean(bit, c)?);
                    Ok(l.s.m.bin(c, Bin::And, e, b))
                })?;
                any(self, xy)
            }
            GroupCond::ActiveAndNoneTrue(bit) => {
                let active = self.paired_ballot(c, |l| l.boolean(gb.exec, c))?;
                let set = self.paired_ballot(c, |l| {
                    let (e, b) = (l.boolean(gb.exec, c)?, l.boolean(bit, c)?);
                    Ok(l.s.m.bin(c, Bin::And, e, b))
                })?;
                let active = any(self, active);
                let some = any(self, set);
                let t = self.s.m.bool(true);
                let none = self.s.m.bin(c, Bin::Xor, some, t);
                self.s.m.bin(c, Bin::And, active, none)
            }
            GroupCond::ScalarStay { when, invert } => {
                let xy = self.paired_ballot(c, |l| {
                    let (e, w) = (l.boolean(gb.exec, c)?, l.boolean(when, c)?);
                    let w = if invert {
                        let t = l.s.m.bool(true);
                        l.s.m.bin(c, Bin::Xor, w, t)
                    } else {
                        w
                    };
                    Ok(l.s.m.bin(c, Bin::And, e, w))
                })?;
                any(self, xy)
            }
        })
    }

    /// A value a whole-wave section leaves ([`Lower::shape`]), paired: the
    /// host's wave operation over each lane, the two combined.
    pub(super) fn paired_shape(&mut self, shape: super::super::wave::Shape) -> Result<V, Why> {
        use super::super::wave::{Op, Shape};
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let mask_of = |l: &Self, mask: Value| {
            l.x.st
                .masks
                .get(&mask)
                .copied()
                .ok_or("a wave reduction's untracked mask")
        };
        // Each lane's `mask ? src : ident`.
        let masked = |l: &mut Self, m: Bool, src: Value, ident: u32| -> Result<V, Why> {
            let on = l.boolean(m, c)?;
            let x = l.i32_of(src)?;
            let id = l.s.m.i32(ident);
            Ok(l.s.m.select(c, on, x, id))
        };
        self.s.flags |= flags::WAVE_OPS;
        match shape {
            Shape::K(k) => Ok(self.s.m.i32(k)),
            Shape::Value(v) => self.i32_of(v),
            Shape::Masked(src, mask, ident) => {
                let m = mask_of(self, mask)?;
                masked(self, m, src, ident)
            }
            // As `f64_sum` has it: a count of the mask's lanes, nothing else.
            Shape::ActiveF64(lo, hi, mask, high) => {
                let (lo, hi) = (self.i32_of(lo)?, self.i32_of(hi)?);
                if self.s.m.int_value(lo) != Some(0) || self.s.m.int_value(hi) != Some(0x3FF0_0000) {
                    return Err("a whole-wave sum of 64-bit floats other than of the constant 1.0");
                }
                if !high {
                    return Ok(self.s.m.i32(0));
                }
                let m = mask_of(self, mask)?;
                let (x, y) = self.paired_ballot(c, |l| l.boolean(m, c))?;
                let nx = self.unary_bits(c, 31, x);
                let ny = self.unary_bits(c, 31, y);
                let n = self.s.m.bin(c, Bin::Add, nx, ny);
                Ok(f64_sum::count_f64_high(&mut self.s.m, c, n))
            }
            Shape::Half(_, src, mask, ident, hi_lane) => {
                // shortcut: as `Lower::shape`, the f16 sum taken in f32 and
                // rounded once.
                let m = mask_of(self, mask)?;
                let low = self.s.m.i32(0xFFFF);
                let (sum, signed) = (self.s.m.i8(0), self.s.m.i8(0));
                let [x_lo, x_hi] = self.both(|l| masked(l, m, src, ident))?;
                let mut total = None;
                for x in [x_lo, x_hi] {
                    let h = self.s.m.bin(c, Bin::And, x, low);
                    let f = self.f16_to_f32(c, h);
                    let r = self
                        .s
                        .op(c, "waveActiveOp.f32", Attr::NoUnwind, f32t, 119, &[f, sum, signed]);
                    total = Some(match total {
                        None => r,
                        Some(t) => self.s.m.bin(c, Bin::Add, t, r),
                    });
                }
                let total = total.expect("two lanes");
                let r = self.f32_to_f16(c, total);
                let r = self.s.m.bin(c, Bin::And, r, low);
                // The high half is console lane `hi_lane`'s (the identity
                // where that lane is outside the mask).
                let at = self.s.m.i32(hi_lane & 31);
                let x = if hi_lane < 32 { x_lo } else { x_hi };
                let top = self.read_lane(x, at);
                let high = self.s.m.i32(0xFFFF_0000);
                let top = self.s.m.bin(c, Bin::And, top, high);
                Ok(self.s.m.bin(c, Bin::Or, top, r))
            }
            Shape::Active(op, src, mask, ident) => {
                let m = mask_of(self, mask)?;
                let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
                let (ty, sfx) = if float { (f32t, "f32") } else { (i32t, "i32") };
                let [x_lo, x_hi] = self.both(|l| masked(l, m, src, ident))?;
                let mut halves = [x_lo; 2];
                for (n, x) in [x_lo, x_hi].into_iter().enumerate() {
                    let arg = if float { self.as_float(x) } else { x };
                    halves[n] = match op {
                        Op::Or | Op::And | Op::Xor => {
                            let k = self.s.m.i8(match op {
                                Op::And => 0,
                                Op::Or => 1,
                                _ => 2,
                            });
                            self.s
                                .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
                        }
                        Op::AddH => return Err("a 16-bit wave reduction, paired"),
                        _ => {
                            let (code, unsigned) = match op {
                                Op::AddU => (0, 1),
                                Op::AddF => (0, 0),
                                Op::MinU => (2, 1),
                                Op::MaxU => (3, 1),
                                Op::MinI | Op::MinF => (2, 0),
                                _ => (3, 0),
                            };
                            let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                            self.s.op(
                                c,
                                &format!("waveActiveOp.{sfx}"),
                                Attr::NoUnwind,
                                ty,
                                119,
                                &[arg, k, u],
                            )
                        }
                    };
                }
                let [lo, hi] = halves;
                let pick = |l: &mut Self, p: u8| {
                    let less = l.s.m.cmp(c, p, lo, hi);
                    l.s.m.select(c, less, lo, hi)
                };
                let r = match op {
                    Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
                    Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
                    Op::And => self.s.m.bin(c, Bin::And, lo, hi),
                    Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
                    Op::MinU => pick(self, pred::IULT),
                    Op::MaxU => pick(self, pred::IUGT),
                    Op::MinI => pick(self, pred::SLT),
                    Op::MaxI => pick(self, pred::SGT),
                    // FMin, FMax: as the host's own wave minimum and maximum.
                    Op::MinF => self.binary(36, lo, hi),
                    Op::MaxF => self.binary(35, lo, hi),
                    Op::AddH => unreachable!("refused above"),
                };
                Ok(if float { self.as_int(r) } else { r })
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                if !matches!(op, Op::AddU | Op::AddF) {
                    return Err("a wave prefix of an operation other than a sum");
                }
                let m = mask_of(self, mask)?;
                let float = op == Op::AddF;
                let (ty, sfx) = if float { (f32t, "f32") } else { (i32t, "i32") };
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let x = masked(self, m, src, ident)?;
                let arg = if float { self.as_float(x) } else { x };
                let mut r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    r = self.s.m.bin(c, Bin::Add, r, arg);
                }
                if self.upper {
                    // The upper lanes come after every lower lane: the
                    // lower lanes' total is added.
                    let [x_lo, _] = self.both(|l| masked(l, m, src, ident))?;
                    let arg = if float { self.as_float(x_lo) } else { x_lo };
                    let u = self.s.m.i8(u8::from(!float));
                    let total = self.s.op(
                        c,
                        &format!("waveActiveOp.{sfx}"),
                        Attr::NoUnwind,
                        ty,
                        119,
                        &[arg, k0, u],
                    );
                    r = self.s.m.bin(c, Bin::Add, r, total);
                }
                Ok(if float { self.as_int(r) } else { r })
            }
        }
    }
}
