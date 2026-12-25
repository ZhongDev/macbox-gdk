//! Lane booleans from structurisation, guards, and cross-lane reads (thread ids,
//! quad and lane picks, ballots).

use super::*;

impl<'a> Lower<'a> {
    // ---- lane booleans ----

    pub(super) fn boolean(&mut self, b: Bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, b)) {
            return Ok(v);
        }
        let (atom, lo, hi) = self.x.st.bools.node(b).expect("not a constant");
        let a = self.atom(atom, at)?;
        let m = &mut self.s.m;
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => {
                let t = m.bool(true);
                m.bin(at, Bin::Xor, a, t)
            }
            (Bool::FALSE, h) => {
                let h = self.boolean(h, at)?;
                self.s.m.bin(at, Bin::And, a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.boolean(l, at)?;
                self.s.m.bin(at, Bin::Or, a, l)
            }
            (l, h) => {
                let l = self.boolean(l, at)?;
                let h = self.boolean(h, at)?;
                self.s.m.select(at, a, h, l)
            }
        };
        self.bools.insert((at, b), v);
        Ok(v)
    }

    pub(super) fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit.
            Atom::Opaque(v) if self.console_lanes => {
                let hi = match self.pair_high(v) {
                    Some(h) => Some(self.get(h)?),
                    // Lanes 32 to 63, if the group has any, would test the low
                    // dword.
                    None if self.x.native.wave64 && !self.one_host_wave() => return Err("an opaque lane mask"),
                    None => None,
                };
                let lo = self.get(v)?;
                let word = |w: Val| match w {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(lo)?;
                let hi = hi.map(word).transpose()?;
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                Ok(self.lane_bit(at, lo, Some(hi)))
            }
            Atom::Opaque(_) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
        }
    }

    /// The bit of lane `lane` in the mask `lo`, `hi`.
    pub(super) fn lane_bit_of(&mut self, at: usize, lane: V, lo: V, hi: V) -> V {
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let low = self.s.m.cmp(at, pred::IULT, lane, k32);
        let word = self.s.m.select(at, low, lo, hi);
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// The bit position of byte LDS address `a` + `offset` in its dword.
    pub(super) fn lds_shift(&mut self, a: V, offset: u32) -> V {
        let c = self.cur;
        let (o, three) = (self.s.m.i32(offset), self.s.m.i32(3));
        let at = self.s.m.bin(c, Bin::Add, a, o);
        let byte = self.s.m.bin(c, Bin::And, at, three);
        self.s.m.bin(c, Bin::Shl, byte, three)
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64), by its console lane.
    pub(super) fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let lane = if self.halves || self.paired {
            self.console_lane()
        } else {
            self.s.op(
                at,
                "waveGetLaneIndex",
                Attr::ReadOnly,
                self.s.t.i32,
                111,
                &[],
            )
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// The value of the high dword of the wave64 register pair whose low
    /// dword holds `lo` (none in wave32, or where two uses pair it with
    /// different ones).
    fn pair_high(&self, lo: Value) -> Option<Value> {
        if !self.x.native.wave64 {
            return None;
        }
        // The pair as its uses read it: another instruction may have
        // written the high dword since.
        if self.x.st.other.contains_key(&lo) {
            return self.x.st.other_highs.get(&lo).copied();
        }
        let p = self.x.p;
        let pick = |reg: Reg| match reg {
            Reg::S(c) => Some(Reg::S(c + 1)),
            _ => None,
        };
        if let Some(&(reg, _)) = p.inputs.iter().find(|i| i.1 == lo) {
            let h = pick(reg)?;
            return p.inputs.iter().find(|i| i.0 == h).map(|i| i.1);
        }
        if let Some(&(b, i)) = self.phi_at.get(&lo) {
            let h = pick(p.blocks[b].phis[i].reg)?;
            return p.blocks[b]
                .phis
                .iter()
                .find(|q| q.reg == h)
                .map(|q| q.value);
        }
        let b = *self.def_block.get(&lo)?;
        let inst = p.blocks[b]
            .insts
            .iter()
            .find(|i| i.writes.iter().any(|w| w.1 == lo))?;
        let &(reg, _) = inst.writes.iter().find(|w| w.1 == lo)?;
        inst.write(pick(reg)?)
    }

    pub(super) fn guard(&mut self, b: usize, i: usize) -> Result<Option<V>, Why> {
        match self.x.st.guards[b][i] {
            None => Ok(None),
            Some(g) => Ok(Some(self.boolean(g, self.cur)?)),
        }
    }

    /// Whether every lane outside the guard of the export at (b, i) runs
    /// the `done` export later in block b without its own guard holding,
    /// i.e. is discarded there.
    pub(super) fn discarded_at_done(&self, b: usize, i: usize) -> bool {
        let guards = &self.x.st.guards[b];
        let g = guards[i].unwrap_or(Bool::TRUE);
        self.exports.iter().any(|(&(eb, ei), e)| {
            e.done && eb == b && ei > i && {
                let done = guards[ei].unwrap_or(Bool::TRUE);
                !self.x.st.bools.meet(&[(done, true), (g, false)])
            }
        })
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    pub(super) fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        if self.s.mesh.is_some() {
            // shortcut: no wave size for mesh shaders in SM 6.6, so host
            // lanes cannot follow the console's; emulate through group-shared
            // memory if mesh programs turn out to need these.
            return Err("a cross-lane operation in a mesh shader");
        }
        if self.s.threads.is_none() && !(quad && self.s.pixel) {
            return Err("a cross-lane operation outside compute");
        }
        debug_assert!(self.s.threads.is_none() || self.console_lanes);
        self.s.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// Component `c` of the thread id in the group. With console lanes, the
    /// thread is relabelled so that its host lane is its console lane: the
    /// flat id is the wave's first lane's, rounded down to the wave size,
    /// plus the lane index. (A bijection while each host wave holds a
    /// wave-aligned run of flat ids, as the console's waves do.) In
    /// [`Lower::halves`] the runs are 32 long: two host waves per console
    /// wave, in order.
    pub(super) fn thread_id(&mut self, c: u8) -> Val {
        if !self.console_lanes {
            return self.compute_id("threadIdInGroup.i32", 95, c);
        }
        let [x, y, _] = self.console_threads().expect("compute");
        let e = self.s.entry;
        let f = self.relabelled_flat();
        let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
        Val::I32(match c {
            0 => self.s.m.bin(e, Bin::URem, f, xk),
            1 => {
                let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                self.s.m.bin(e, Bin::URem, t, yk)
            }
            _ => self.s.m.bin(e, Bin::UDiv, f, xy),
        })
    }

    /// The console wave size.
    pub(super) fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    pub(super) fn lane_index(&mut self) -> V {
        if self.s.mesh.is_some() {
            // The console's lane: mesh code reads no other lanes, so host
            // waves need not match the console's.
            let f = self.mesh_thread();
            let m = self.s.m.i32(self.wave() - 1);
            return self.s.m.bin(self.s.entry, Bin::And, f, m);
        }
        self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        )
    }

    /// `x` of lane `src` (in this lane's quad) through quad reads, whose
    /// lane must be a constant; `pattern`, where the permutation is a
    /// constant one, for its quad form (`quad_swap`).
    pub(super) fn quad_pick(&mut self, x: V, src: V, pattern: Option<u8>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        if let Some(r) = self.quad_swap_pick(x, pattern) {
            return r;
        }
        let c = self.cur;
        let three = self.s.m.i32(3);
        let q = self.s.m.bin(c, Bin::And, src, three);
        let mut r = x;
        for n in 0..4 {
            let kn = self.s.m.i32(n);
            let read = self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[x, kn],
            );
            let is = self.s.m.cmp(c, pred::EQ, q, kn);
            r = self.s.m.select(c, is, read, r);
        }
        r
    }

    /// Whether a quad-local read must reach helper lanes: in a pixel program
    /// every quad a triangle edge crosses has some (the console's whole-quad
    /// mode runs them; discarded pixels stay helpers too), and only quad
    /// reads see them on the host (wave reads give 0 from them on AMD: wrong
    /// derivatives of computed values along every triangle edge).
    pub(super) fn helpers_read(&self, quad: bool) -> bool {
        quad && self.s.pixel
    }

    /// `v_readfirstlane_b32`'s result `first` of `own` in a pixel shader:
    /// a helper lane takes its own value instead.
    ///
    /// On the console, whole-quad mode puts helper lanes in EXEC, so a
    /// waterfall loop (read the first lane's value, run the lanes with that
    /// value, take them out of EXEC) serves helper lanes too. On the host,
    /// wave operations leave helper lanes out (DXIL before
    /// `WaveOpsIncludeHelperLanes`): once only helper lanes are left in such
    /// a loop, `WaveReadLaneFirst` reads no lane, no lane matches, and the
    /// loop runs to [`LOOP_LIMIT`] in every such lane: draws of 0.3 to 1.3 s
    /// each, then DEVICE_HUNG. With its own value a helper lane matches in
    /// the first pass and leaves; what a helper lane computes only feeds
    /// derivatives, and its stores are dropped.
    pub(super) fn helper_reads_own(&mut self, own: V, first: V) -> V {
        if !self.s.pixel {
            return first;
        }
        let c = self.cur;
        let helper = self
            .s
            .op(c, "isHelperLane.i1", Attr::ReadOnly, self.s.t.i1, 221, &[]);
        self.s.m.select(c, helper, own, first)
    }

    /// Whether [`Self::helper_takes_own`] is asked for: in a pixel program,
    /// but with `Mac::no_helper_waves`.
    pub(super) fn helpers_take_own(&self) -> bool {
        self.s.pixel && !self.x.mac.no_helper_waves
    }

    /// What a lane has of a lane read (`v_readlane_b32`) or of a wave
    /// reduction that the same value twice does not change (a minimum, a
    /// maximum, `and`, `or`), over the lanes in `on` (all that are here
    /// without it), in a pixel program: a helper lane takes its `own` value
    /// (what it adds to the reduction: the identity outside `on`) once no
    /// covered lane is left in `on`, else the host's answer `wave`.
    ///
    /// The loops that serve one distinct value a round are built on these
    /// too, and once only helper lanes are left the host reads no lane for
    /// them (seen on Apple's GPUs, in every quad an edge crosses): with its
    /// own value such a lane leaves in its next round. Before that it must
    /// not have a value of its own, nor its own added to the wave's: on the
    /// console the result is one scalar, and a helper lane that has another
    /// one than its covered neighbours takes other branches and other rounds
    /// than they do, whose derivatives then lack its half.
    ///
    /// Whether one is left is a reduction, not a ballot: inside a branch
    /// those are not exact everywhere ([`Self::exec_ballot`]).
    /// Not for a sum or count: a lane's own term is no answer to those.
    /// Only with [`Self::helpers_take_own`].
    pub(super) fn helper_takes_own(&mut self, own: V, wave: V, on: Option<V>) -> V {
        let (c, i32t) = (self.cur, self.s.t.i32);
        let helper = self
            .s
            .op(c, "isHelperLane.i1", Attr::ReadOnly, self.s.t.i1, 221, &[]);
        let (yes, zero, one) = (self.s.m.bool(true), self.s.m.i32(0), self.s.m.i32(1));
        let mut covered = self.s.m.bin(c, Bin::Xor, helper, yes);
        if let Some(on) = on {
            covered = self.s.m.bin(c, Bin::And, covered, on);
        }
        let covered = self.s.m.select(c, covered, one, zero);
        let or = self.s.m.i8(1);
        self.s.flags |= flags::WAVE_OPS;
        let left = self
            .s
            .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[covered, or]);
        let none = self.s.m.cmp(c, pred::EQ, left, zero);
        let alone = self.s.m.bin(c, Bin::And, helper, none);
        self.s.m.select(c, alone, own, wave)
    }

    pub(super) fn read_lane(&mut self, x: V, lane: V) -> V {
        self.s.op(
            self.cur,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x, lane],
        )
    }

    /// `inst`'s `EXEC` as both dwords of a ballot taken in the block that
    /// writes it (see [`MaskData`]), where every lane of the wave still runs.
    /// A ballot inside a structurised branch is not exact under D3DMetal: it
    /// counts lanes that never entered the branch, even of a condition that
    /// only they fail (the compiler folds the branch condition to `true`
    /// inside it).
    pub(super) fn exec_ballot(&mut self, inst: &Inst) -> Option<(V, V)> {
        let lo = self.mask_dword(inst.read(Reg::S(EXEC))?).ok()?;
        let hi = match inst.read(Reg::S(EXEC + 1)) {
            Some(h) => self.mask_dword(h).ok()?,
            None => self.s.m.i32(0),
        };
        Some((lo, hi))
    }

    /// `inst`'s `EXEC` as the current 32-lane host wave's ballot taken in the
    /// block that writes it (for `self.halves`, where `dpp`, `ds_swizzle_b32`,
    /// `ds_bpermute_b32`, `v_permlane16_b32` and `v_permlanex16_b32` only
    /// ever index host lanes `0..31` within the same half and need no
    /// cross-half exchange). Avoids
    /// Apple Metal IR conversion folding in-branch `waveActiveBallot` to `true`
    /// on wave64 compute shaders split into 32-lane halves.
    pub(super) fn exec_half_ballot(&mut self, inst: &Inst) -> Option<(V, V)> {
        let lo = inst.read(Reg::S(EXEC))?;
        if let Some(&word) = self.half_ballots.get(&lo) {
            return Some((word, self.s.m.i32(0)));
        }
        let &m = self.x.st.masks.get(&lo)?;
        let word = if !self.x.st.active.contains(&lo) {
            let (x, y) = self.mask_number(lo).ok()?;
            let lane = self.console_lane();
            let half = self.s.m.i32(32);
            let upper = self.s.m.cmp(self.cur, pred::IUGE, lane, half);
            self.s.m.select(self.cur, upper, y, x)
        } else {
            let def = self.def_block.get(&lo).copied();
            let at = match def {
                None => self.s.entry,
                Some(b) if b == self.cur_ir => self.cur,
                Some(b) => self.tail[b]?,
            };
            if !self.balloting.insert(lo) {
                return None;
            }
            let bit = self.boolean(m, at);
            self.balloting.remove(&lo);
            let bit = bit.ok()?;
            let i32t = self.s.t.i32;
            let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let r = self
                .s
                .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
            self.s.flags |= flags::WAVE_OPS;
            let word = self.s.m.extract(at, r, 0);
            self.half_ballots.insert(lo, word);
            word
        };
        Some((word, self.s.m.i32(0)))
    }

    /// Whether `src` is active under `inst`'s `EXEC` mask: the bit of the
    /// mask's ballot where it is written, else (`guard` for straight-line
    /// narrowing, plus the host wave's live lanes for branch-structurised
    /// control flow) a ballot here. Returns `None` for unguarded pixel quad
    /// ops so WQM helper lanes remain active (`waveActiveBallot` excludes
    /// helper lanes in DXIL).
    pub(super) fn src_lane_active(
        &mut self,
        inst: &Inst,
        src: V,
        guard: Option<V>,
        mesh_quad: bool,
        pattern: Option<u8>,
    ) -> Option<V> {
        let c = self.cur;
        if self.s.pixel {
            let g = guard?;
            let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
            let active_i32 = self.s.m.select(c, g, one, zero);
            let picked = self.quad_pick(active_i32, src, pattern);
            return Some(self.s.m.cmp(c, pred::NE, picked, zero));
        }
        if !mesh_quad && self.console_lanes {
            // Paired: the source lane is a host lane of the same lane.
            let exec = if self.halves || self.paired {
                self.exec_half_ballot(inst)
            } else {
                self.exec_ballot(inst)
            };
            if let Some((lo, hi)) = exec {
                return Some(self.lane_bit_of(c, src, lo, hi));
            }
        }
        let bit = guard.unwrap_or_else(|| self.s.m.bool(true));
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self
            .s
            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        let (lo, hi) = (
            self.s.m.extract(c, ballot, 0),
            self.s.m.extract(c, ballot, 1),
        );
        let ballot_lane = if mesh_quad {
            let host_lane = self
                .s
                .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let base = self.s.m.bin(c, Bin::And, host_lane, not3);
            let q = self.s.m.bin(c, Bin::And, src, three);
            self.s.m.bin(c, Bin::Or, base, q)
        } else {
            src
        };
        Some(self.lane_bit_of(c, ballot_lane, lo, hi))
    }
}
