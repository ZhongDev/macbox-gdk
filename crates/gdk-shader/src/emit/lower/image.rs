//! Image instructions (MIMG): samples, gathers, loads, stores and atomics.

use super::*;

impl<'a> Lower<'a> {
    /// The umax reduction ([`Parts::atomic_umax`]): each texel's lanes of
    /// the wave collapse to one representative carrying their maximum
    /// key, in registers, before any of them locks. One pass a group: the
    /// lowest lane remaining leads, the lanes on its texel contribute to
    /// two wave maxima — the group's high dword, then the low dwords of
    /// its best — and the lead takes the result while they leave. The
    /// loop is wave-uniform: `remaining` is the ballot the caller took
    /// where its guard was live, and every other edge carries another
    /// ballot, so every lane runs it alike and the wave operations inside
    /// see the participating set. A wave wider than 32 lanes has bits the
    /// ballot's first dword does not hold: the caller enables this only
    /// under the rounds, which the host that needs the locks runs in 32
    /// lane waves. Returns the lead's value and whether the lane
    /// represents none.
    fn reduce_umax(&mut self, present: V, cs: &[V], coords: usize, me: V, vlo: V, vhi: V) -> (V, V) {
        let (i32t, i64t, i1) = (self.s.t.i32, self.s.m.int(64), self.s.t.i1);
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (zero, one) = (k(self, 0), k(self, 1));
        let (yes, no) = (self.s.m.bool(true), self.s.m.bool(false));
        let mut blocks = [0; 3];
        for b in &mut blocks {
            *b = self.s.m.new_block();
        }
        let [head, body, done] = blocks;
        self.s.m.terminate(c, Term::Br(head));
        let remaining = self.s.m.phi(head, i32t);
        let rep = self.s.m.phi(head, i1);
        let glo = self.s.m.phi(head, i32t);
        let ghi = self.s.m.phi(head, i32t);
        let more = self.s.m.cmp(head, pred::NE, remaining, zero);
        self.s.m.terminate(head, Term::CondBr(more, body, done));
        // The lead: the lowest lane remaining, by halving.
        let mut x = remaining;
        let mut lead = zero;
        for b in [16u32, 8, 4, 2, 1] {
            let (mask, step) = (k(self, (1 << b) - 1), k(self, b));
            let low = self.s.m.bin(body, Bin::And, x, mask);
            let has = self.s.m.cmp(body, pred::NE, low, zero);
            let up = self.s.m.bin(body, Bin::Add, lead, step);
            lead = self.s.m.select(body, has, lead, up);
            let high = self.s.m.bin(body, Bin::LShr, x, step);
            x = self.s.m.select(body, has, low, high);
        }
        // The group: the lanes remaining on the lead's texel.
        let mut same = yes;
        for &ck in cs.iter().take(coords) {
            let lead_ck = self
                .s
                .op(body, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, 117, &[ck, lead]);
            let eq = self.s.m.cmp(body, pred::EQ, ck, lead_ck);
            same = self.s.m.select(body, eq, same, no);
        }
        let mine = self.s.m.bin(body, Bin::LShr, remaining, me);
        let mine = self.s.m.bin(body, Bin::And, mine, one);
        let mine = self.s.m.cmp(body, pred::NE, mine, zero);
        let same = self.s.m.select(body, mine, same, no);
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let group = self.s.op(body, "waveActiveBallot", Attr::NoUnwind, four, 116, &[same]);
        let group = self.s.m.extract(body, group, 0);
        // The group's maximum key, in two maxima.
        let (kind, unsigned) = (self.s.m.i8(3), self.s.m.i8(1));
        let offer_hi = self.s.m.select(body, same, ghi, zero);
        let g_hi = self.s.op(
            body,
            "waveActiveOp.i32",
            Attr::NoUnwind,
            i32t,
            119,
            &[offer_hi, kind, unsigned],
        );
        let best = self.s.m.cmp(body, pred::EQ, ghi, g_hi);
        let same_lo = self.s.m.select(body, same, glo, zero);
        let offer_lo = self.s.m.select(body, best, same_lo, zero);
        let g_lo = self.s.op(
            body,
            "waveActiveOp.i32",
            Attr::NoUnwind,
            i32t,
            119,
            &[offer_lo, kind, unsigned],
        );
        // The lead takes the group's key; the group leaves.
        let am = self.s.m.cmp(body, pred::EQ, me, lead);
        let nlo = self.s.m.select(body, am, g_lo, glo);
        let nhi = self.s.m.select(body, am, g_hi, ghi);
        let nrep = self.s.m.bin(body, Bin::Or, rep, am);
        let not_group = k(self, u32::MAX);
        let flip = self.s.m.bin(body, Bin::Xor, group, not_group);
        let left = self.s.m.bin(body, Bin::And, remaining, flip);
        self.s.m.terminate(body, Term::Br(head));
        self.s.m.set_phi(remaining, vec![(present, c), (left, body)]);
        self.s.m.set_phi(rep, vec![(no, c), (nrep, body)]);
        self.s.m.set_phi(glo, vec![(vlo, c), (nlo, body)]);
        self.s.m.set_phi(ghi, vec![(vhi, c), (nhi, body)]);
        self.cur = done;
        let lo = self.s.m.cast(done, Cast::ZExt, glo, i64t);
        let hi = self.s.m.cast(done, Cast::ZExt, ghi, i64t);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(done, Bin::Shl, hi, k32);
        let value = self.s.m.bin(done, Bin::Or, lo, hi);
        let not_rep = self.s.m.bin(done, Bin::Xor, rep, yes);
        (value, not_rep)
    }

    /// VOP3 f16 output modifiers: omod, then clamp, applied in f32 so the
    /// half conversion rounds once (the order `write_f` uses).
    pub(super) fn half_modifiers(&mut self, inst: &Inst, h: V) -> V {
        let Fields::Valu(v) = &inst.fields else {
            return h;
        };
        if v.omod == 0 && !v.clamp {
            return h;
        }
        let c = self.cur;
        let mut f = self.f16_to_f32(c, h);
        if v.omod != 0 {
            let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
            let k = self.s.m.f32(factor.to_bits());
            f = self.s.m.bin(c, Bin::Mul, f, k);
        }
        if v.clamp {
            f = self.unary(7, f);
        }
        self.f32_to_f16(c, f)
    }

    /// An image instruction, its reads of texture views marked (module
    /// notes, "Read marks") after it.
    pub(super) fn image(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        self.s.texture_reads.clear();
        let lowered = self.image_op(inst, b, i);
        for index in std::mem::take(&mut self.s.texture_reads) {
            if lowered.is_ok() {
                self.mark_view_read(index);
            }
        }
        lowered
    }

    /// Sets the read mark of resource-heap index `index` (module notes,
    /// "Read marks") where it is still clear. Nothing without
    /// [`Parts::view_marks`].
    fn mark_view_read(&mut self, index: V) {
        if !self.read_marks() {
            return;
        }
        #[cfg(test)]
        {
            let made = self.s.m.made_of(index, self.user_data) as usize;
            if made == 3 && MARK_SHOWN.get() < 3 && std::env::var_os("MARKS_CENSUS_SHOW").is_some() {
                MARK_SHOWN.set(MARK_SHOWN.get() + 1);
                eprintln!("marks census: other index {}", self.s.m.describe(index, std::env::var("MARKS_CENSUS_SHOW").ok().and_then(|d| d.parse().ok()).unwrap_or(7)));
            }
        }
        // Mac (prep115): an index made of user data, constants and title
        // memory the draw names (root constant buffers, heap buffer views)
        // is left to the host (`HostShader::host_reads`), which works it out
        // for each draw from the user data it binds and that memory at the
        // submission; with verify the shader also marks it, in the bits the
        // host checks them against.
        let mut first = super::super::VIEW_READS;
        if self.x.mac.host_read_marks
            && let Some(programs) = self.s.m.slot_programs(index, self.user_data, &self.s.root_cbvs)
        {
            #[cfg(test)]
            {
                if MARK_SHOWN.get() < 3 && std::env::var_os("MARKS_CENSUS_SHOW").is_some() {
                    MARK_SHOWN.set(MARK_SHOWN.get() + 1);
                    eprintln!("marks census: host programs {programs:?} for {}", self.s.m.describe(index, 14));
                }
            }
            for p in programs {
                if !self.s.host_reads.contains(&p) {
                    self.s.host_reads.push(p);
                }
            }
            if !self.x.mac.read_marks_verify {
                return;
            }
            first = super::super::VIEW_READS_VERIFY;
        } else {
            #[cfg(test)]
            if self.x.mac.host_read_marks && std::env::var_os("MARKS_CENSUS_SHOW_MISSED").is_some() {
                eprintln!("marks census: not the host's: {}", self.s.m.describe(index, 16));
            }
        }
        // Mac (prep115, with host read marks): a mark of the index this
        // block already set, with no branch since, is set again by the same
        // threads, so none is written (its bit is set by then).
        let once = self.x.mac.host_read_marks;
        if once && self.read_marked.iter().any(|&(v, b)| v == index && b == self.cur) {
            return;
        }
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let bitmap = self.s.view_writes_handle();
        let c = self.cur;
        let (base, k5, k2, k31, one, zero) =
            (k(self, first), k(self, 5), k(self, 2), k(self, 31), k(self, 1), k(self, 0));
        let n = self.s.m.bin(c, Bin::Add, index, base);
        let word = self.s.m.bin(c, Bin::LShr, n, k5);
        let word = self.s.m.bin(c, Bin::Shl, word, k2);
        let bit = self.s.m.bin(c, Bin::And, n, k31);
        let bit = self.s.m.bin(c, Bin::Shl, one, bit);
        // Most reads find their slot marked: a load, not an atomic.
        let old = self.raw_dword(bitmap, word);
        let set = self.s.m.bin(c, Bin::And, old, bit);
        let clear = self.s.m.cmp(c, pred::EQ, set, zero);
        let at = self.begin_guarded(Some(clear));
        let iu = self.s.m.undef(self.s.t.i32);
        // Operation 2 is OR.
        self.atomic_bin_op(self.cur, &[bitmap, k2, word, iu, iu, bit]);
        self.end_guarded(at, &[]);
        if once {
            let cur = self.cur;
            self.read_marked.retain(|&(_, b)| b == cur);
            self.read_marked.push((index, cur));
        }
    }

    fn image_op(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *tfe || *lwe {
            return Err("an image access with tfe or lwe");
        }
        let name = inst.name();
        if name.starts_with("image_bvh") {
            return self.bvh(inst, b, i);
        }
        // `_g16`: the gradients are 16-bit; otherwise the operation is the
        // one without the suffix. Refused with `Mac::no_g16`, as before.
        let full_name = name;
        let g16_name = name.ends_with("_g16");
        if g16_name && self.x.mac.no_g16 {
            return Err(full_name);
        }
        let name = name.strip_suffix("_g16").unwrap_or(name);
        // A load or sample with no channel enabled returns the first.
        let dmask = if *dmask == 0 { &1 } else { dmask };
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let (kind, coords) = match dim {
            0 => (1, 1),
            1 => (2, 2),
            2 => (4, 3),
            // Sampled (face coordinates and face, see `cube_direction`),
            // sized, or a pixel program's level of detail: a cube array,
            // whose face operand holds 8 × the slice (a cube is a view of
            // one), or with `Mac::no_cube_arrays` a cube.
            3 if name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_resinfo"
                || name == "image_get_lod" =>
            {
                (if self.x.mac.no_cube_arrays { 5 } else { 9 }, 3)
            }
            4 => (6, 2),
            5 => (7, 3),
            _ => return Err("an image dimension (cube loads or MSAA)"),
        };
        let cube = matches!(kind, 5 | 9);
        // Coordinates the size divides (not the array slice).
        let spatial = coords - usize::from(kind == 6 || kind == 7);
        // Explicit gradients, x then y, each the spatial coordinates' (a
        // cube's two, on the face), come before the coordinates.
        let per_direction = match name.strip_prefix("image_sample") {
            Some(rest) if rest.split('_').any(|t| matches!(t, "d" | "cd")) => {
                if cube {
                    2
                } else {
                    spatial
                }
            }
            _ => 0,
        };
        let grads = 2 * per_direction;
        // As on GFX10.3, `_g16` packs each direction's gradients two to a
        // VGPR (from a VGPR of its own) and a16 the rest; with
        // `Mac::no_g16`, a16 packs the gradients too, as before.
        let g16 = g16_name || *a16 && self.x.mac.no_g16;
        let grad_regs = if g16 {
            per_direction.div_ceil(2)
        } else {
            per_direction
        };
        // Address VGPRs in order.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        // With a16, two 16-bit components per VGPR, low half first, after
        // the offset, bias and compare value, which keep a VGPR each (an f16
        // bias in its low half), and the gradients (`g16`).
        let extra = name
            .strip_prefix("image_sample")
            .or_else(|| name.strip_prefix("image_gather4"))
            .map_or(0, |rest| {
                rest.split('_')
                    .filter(|t| matches!(*t, "o" | "b" | "c"))
                    .count()
            });
        // The VGPR of address component `k`, and its half if 16-bit.
        let slot = |k: usize| -> (usize, Option<u32>) {
            if k < extra {
                return (k, None);
            }
            let j = k - extra;
            if j < grads {
                let (direction, c) = (j / per_direction, j % per_direction);
                let at = extra + direction * grad_regs;
                return if g16 {
                    (at + c / 2, Some(c as u32 % 2))
                } else {
                    (at + c, None)
                };
            }
            let (at, j) = (extra + 2 * grad_regs, j - grads);
            if *a16 {
                (at + j / 2, Some(j as u32 % 2))
            } else {
                (at + j, None)
            }
        };
        let addr_val = |l: &mut Self, k: usize| -> Result<V, Why> {
            let (r, half) = slot(k);
            let r = *regs.get(r).ok_or("an image address")?;
            let v = inst.read(Reg::V(r)).ok_or("an image address")?;
            let x = l.i32_of(v)?;
            let Some(half) = half else {
                return Ok(x);
            };
            let c = l.cur;
            let (sh, mask) = (l.s.m.i32(16 * half), l.s.m.i32(0xFFFF));
            let x = l.s.m.bin(c, Bin::LShr, x, sh);
            Ok(l.s.m.bin(c, Bin::And, x, mask))
        };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked image")?;
        let store = name.starts_with("image_store");
        let uav = store
            || self
                .used_kind(src)
                .is_some_and(|u| u.kind == ResourceType::Uav);
        let props = (kind | if uav { 0x1000 } else { 0 }, 0x409);
        if let Some(op) = name.strip_prefix("image_atomic_") {
            // DXIL's atomic operations on a 32-bit integer texture UAV; the
            // old value returns with glc. Sub is the add of the negation.
            let code = match op {
                "add" | "sub" => 0,
                "and" => 1,
                "or" => 2,
                "xor" => 3,
                "smin" => 4,
                "smax" => 5,
                "umin" => 6,
                "umax" => 7,
                "swap" => 8,
                "cmpswap" => u32::MAX,
                _ => return Err(name),
            };
            let Fields::Image { cache, .. } = &inst.fields else {
                unreachable!()
            };
            // 16-bit coordinates (a16) are read as `addr_val` reads them.
            if *d16 {
                return Err("a 16-bit image atomic");
            }
            // dmask: the data dwords (cmpswap: twice the value's); two per
            // value is a 64-bit atomic (an R32G32_UINT view, low dword in R).
            let values = if code == u32::MAX { 2 } else { 1 };
            let wide = match dmask.count_ones() / values {
                1 => false,
                2 => true,
                _ => return Err("an image atomic of more than two dwords"),
            };
            let n = if wide { 2 } else { 1 };
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image atomic data");
            };
            let vals = self.vgprs(inst, data, values as u8 * n)?;
            let i64t = self.s.m.int(64);
            // Value k of the data: one dword, or two as an i64.
            let value_at = |l: &mut Self, k: usize| -> V {
                if !wide {
                    return vals[k];
                }
                let lo = l.s.m.cast(c, Cast::ZExt, vals[2 * k], i64t);
                let hi = l.s.m.cast(c, Cast::ZExt, vals[2 * k + 1], i64t);
                let k32 = l.s.m.int_const(i64t, 32);
                let hi = l.s.m.bin(c, Bin::Shl, hi, k32);
                l.s.m.bin(c, Bin::Or, lo, hi)
            };
            let mut value = value_at(self, 0);
            if op == "sub" {
                let z = if wide {
                    self.s.m.int_const(i64t, 0)
                } else {
                    self.s.m.i32(0)
                };
                value = self.s.m.bin(c, Bin::Sub, z, value);
            }
            let mut old = Vec::new();
            for k in 0..n {
                old.push(match inst.read(Reg::V(reg + k)) {
                    Some(v) if cache.glc => self.i32_of(v)?,
                    _ => self.s.m.i32(0),
                });
            }
            if wide && self.x.atomic_locks && !self.native_minmax {
                let compare = (code == u32::MAX).then(|| value_at(self, 1));
                let h = self.handle(site, src, false, (kind | 0x1000 | 0x4000, 0x205))?;
                // The umax reduction , before anything locks and
                // before the guarded region: the ballot of the guard is
                // taken where the guard is live — inside, a ballot of the
                // branch's own condition is not exact under D3DMetal. A
                // glc-set umax reads its old value, so it cannot reduce.
                let (value, not_rep) = if self.x.atomic_umax
                    && self.x.atomic_lock_rounds
                    && op == "umax"
                    && !cache.glc
                {
                    let bit = guard.unwrap_or_else(|| self.s.m.bool(true));
                    let four = self.s.m.named_struct("dx.types.fouri32", vec![self.s.t.i32; 4]);
                    let present = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
                    let present = self.s.m.extract(c, present, 0);
                    let me = self.s.op(c, "waveGetLaneIndex", Attr::ReadNone, self.s.t.i32, 111, &[]);
                    self.reduce_umax(present, &cs, coords, me, vals[0], vals[1])
                } else {
                    (value, self.s.m.bool(false))
                };
                let at = self.begin_guarded(guard);
                let (lo, hi) = self
                    .atomic64_of_writers(h, &cs, coords, op, value, compare, cache.glc, not_rep);
                let r = self.end_guarded(at, &[(lo, old[0]), (hi, old[1])]);
                if cache.glc {
                    for (k, x) in (0..).zip(r) {
                        self.write(inst, Reg::V(reg + k), x, None);
                    }
                }
                return Ok(());
            }
            if wide {
                // SM 6.6's 64-bit atomics on typed resources in the heap: the
                // host device must support both (D3D12 options 9 and 11).
                self.s.flags |= flags::INT64 | flags::ATOMIC64_TYPED | flags::ATOMIC64_HEAP;
            }
            // The coordinates go as they are: what is outside the view, or
            // meets an empty descriptor, the host drops (D3D12 says so; on
            // Metal gdk-gpu's `metal::tests::wide_atomics` found it so).
            let h = self.handle(site, src, false, (kind | 0x1000, 0x105))?;
            let at = self.begin_guarded(guard);
            let fences =
                wide && self.native_minmax && self.reaches_images_without_atomics();
            if fences {
                self.uav_fence(self.cur);
            }
            let (ty, suffix) = if wide {
                (i64t, "i64")
            } else {
                (self.s.t.i32, "i32")
            };
            let mut args = vec![h];
            let r = if code == u32::MAX {
                // cmpswap: data is (new, compare).
                args.extend(cs);
                let (new, compare) = (value, value_at(self, 1));
                args.extend([compare, new]);
                self.s.op(
                    self.cur,
                    &format!("atomicCompareExchange.{suffix}"),
                    Attr::NoUnwind,
                    ty,
                    79,
                    &args,
                )
            } else {
                args.push(self.s.m.i32(code));
                args.extend(cs);
                args.push(value);
                self.s.op(
                    self.cur,
                    &format!("atomicBinOp.{suffix}"),
                    Attr::NoUnwind,
                    ty,
                    78,
                    &args,
                )
            };
            if fences {
                self.uav_fence(self.cur);
            }
            let r = if wide {
                let (lo, hi) = self.split64(r);
                vec![lo, hi]
            } else {
                vec![r]
            };
            let inside: Vec<_> = r.into_iter().zip(old).collect();
            let r = self.end_guarded(at, &inside);
            if cache.glc {
                for (k, x) in (0..).zip(r) {
                    self.write(inst, Reg::V(reg + k), x, None);
                }
            }
            return Ok(());
        }
        if store {
            if name == "image_store_mip" {
                // The level (the address after the coordinates) counts from
                // the descriptor's base level. shortcut: a host UAV views a
                // single level, taken to be that base level (the one the
                // title made the view for). Level 0 is the view's own;
                // another would need a view per level, which the title's
                // heap does not hold, so it stops the program, as does a
                // level known only when the program runs.
                let r = *regs
                    .get(if *a16 { coords / 2 } else { coords })
                    .ok_or("an image address")?;
                let v = inst.read(Reg::V(r)).ok_or("an image address")?;
                let x = self.i32_of(v)?;
                let level = self.s.m.int_value(x).map(|w| {
                    let w = w as u32;
                    if *a16 {
                        w >> (16 * (coords as u32 % 2)) & 0xFFFF
                    } else {
                        w
                    }
                });
                if level != Some(0) {
                    return Err("an image store to a mip level other than 0 or unknown");
                }
            } else if name != "image_store" {
                return Err(name);
            }
            // shortcut: stores are taken to be to a float format (the
            // console converts by the view's format).
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image store data");
            };
            // The data VGPRs hold the enabled channels only, in channel
            // order. The console writes the others as 0 (the ISA guides'
            // DMASK: "missing components get 0"; LLVM trims zero channels
            // from image stores on the same grounds), so the host's store
            // writes all four: DXIL's validator wants typed UAV stores to
            // write every channel (with a 0xF mask) anyway.
            let zero = self.s.m.f32(0);
            let mut vals = vec![zero; 4];
            for (k, ch) in (0..4u8).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let k = k as u8;
                // d16: two f16 channels per VGPR, low half first.
                let r = if *d16 { k / 2 } else { k };
                let v = inst.read(Reg::V(reg + r)).ok_or("image store data")?;
                vals[usize::from(ch)] = if *d16 {
                    let mut x = self.i32_of(v)?;
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(self.cur, Bin::LShr, x, k16);
                    }
                    self.f16_to_f32(self.cur, x)
                } else {
                    self.float_of(v)?
                };
            }
            let h = self.handle(site, src, false, props)?;
            let at = self.begin_guarded(guard);
            let mut args = vec![h];
            args.extend(cs);
            args.extend(vals);
            args.push(self.s.m.i8(0xF));
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                "textureStore.f32",
                Attr::NoUnwind,
                void,
                67,
                &args,
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        // `_cl`: a least level of detail; `_o`: texel offsets (from
        // victory-bogdy c61413f and larp main: `_cl`, `_b_cl`, `_c_cl` and
        // `_lz_o`; also `_l_o`).
        let (op, sample) = match name {
            "image_sample" | "image_sample_o" | "image_sample_cl" => (60, true),
            "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" | "image_sample_l_o" => {
                (62, true)
            }
            "image_sample_b" | "image_sample_b_cl" => (61, true),
            "image_sample_c_lz" => (65, true),
            "image_sample_d" | "image_sample_d_cl" => (63, true),
            "image_get_lod" if self.s.pixel => (81, true),
            // Implicit derivatives: pixel shaders only.
            "image_sample_c" | "image_sample_c_cl" if self.s.pixel => (64, true),
            "image_gather4" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l"
            | "image_gather4_l_o" => (73, true),
            "image_load" | "image_load_mip" => (66, false),
            "image_get_resinfo" => (72, false),
            _ => return Err(full_name),
        };
        if op == 72 {
            // Width, height, depth or layers, levels (per dmask) of the level
            // in the first address. Non-cube views return zero for unused
            // extents. A UAV still reports one level.
            let h = self.handle(site, src, false, props)?;
            if uav {
                mac::note_uav_size_query(true);
            }
            let mip = if uav && self.x.mac.uav_level0 {
                self.s.m.i32(0)
            } else if uav {
                self.s.m.undef(self.s.t.i32)
            } else {
                addr_val(self, 0)?
            };
            let i32t = self.s.t.i32;
            let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let d = self
                .s
                .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
            let one = self.s.m.i32(1);
            // A cube's depth is its layers, 6 × the cubes (what the
            // console's code divides by 6); with `Mac::no_cube_arrays`, 1.
            let missing_extent = self.s.m.i32(u32::from(kind == 5));
            let present = match kind {
                1 => [true, false, false, true],
                2 | 5 | 6 => [true, true, false, true],
                _ => [true, true, true, true],
            };
            let Operand::Vector { reg, .. } = *data else {
                return Err("an image result");
            };
            for (k, ch) in (0..4u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let x = if ch == 3 && uav {
                    one
                } else if !present[ch as usize] {
                    missing_extent
                } else if ch == 2 && kind == 9 {
                    let cubes = self.s.m.extract(c, d, ch);
                    let six = self.s.m.i32(6);
                    self.s.m.bin(c, Bin::Mul, cubes, six)
                } else {
                    self.s.m.extract(c, d, ch)
                };
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        if uav && op != 66 {
            return Err("sampling a UAV");
        }
        let h = self.handle(site, src, false, props)?;
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        let r = if sample {
            let ss = self
                .descriptors
                .get(&(site, true))
                .copied()
                .ok_or("an untracked sampler")?;
            if matches!(name, "image_gather4_l" | "image_gather4_l_o") {
                if *a16 || *d16 || *unorm || kind != 2 {
                    return Err(
                        "a gather at a level of 16-bit values, texel coordinates or not 2D",
                    );
                }
                let n = 3 + usize::from(name.ends_with("_o"));
                let a = (0..n)
                    .map(|k| addr_val(self, k))
                    .collect::<Result<Vec<_>, _>>()?;
                let lod = inst.read(Reg::V(regs[n - 1])).ok_or("an image address")?;
                return self.gather_at_level(inst, h, ss, &a, lod, guard);
            }
            // Comparison: the reference value is the first address after
            // the bias, and the sampler is a comparison sampler.
            let cmp = matches!(op, 64 | 65);
            if cmp && (*a16 || dmask.count_ones() != 1) {
                return Err("a comparison sample of 16-bit coordinates or several channels");
            }
            let sh = self.handle(site, ss, true, (14 | if cmp { 0x8000 } else { 0 }, 0))?;
            // Texel offsets (`_o`) come first: x in bits 0-5, y in 8-13,
            // signed (programmable offsets: gathers only), then the bias.
            let offset_word = name.ends_with("_o");
            let first = usize::from(offset_word)
                + usize::from(name.starts_with("image_sample_b"))
                + usize::from(cmp);
            let mut cs = vec![fu; 4];
            // With a16, sampling coordinates and LOD are f16; with g16,
            // gradients.
            let to_float = |l: &mut Self, x: V| {
                if *a16 {
                    l.f16_to_f32(l.cur, x)
                } else {
                    l.as_float(x)
                }
            };
            let grad_float = |l: &mut Self, x: V| {
                if g16 {
                    l.f16_to_f32(l.cur, x)
                } else {
                    l.as_float(x)
                }
            };
            // A level query takes no array slice (the code may pass anything
            // there, e.g. an unwritten register).
            let read = if op == 81 { spatial } else { coords };
            for (k, slot) in cs.iter_mut().enumerate().take(read) {
                let x = addr_val(self, first + grads + k)?;
                *slot = to_float(self, x);
            }
            if cube {
                if *unorm || (op == 81 && kind == 5) {
                    return Err("a cube sample with texel coordinates or a level query");
                }
                let (dir, slice) = self.cube_direction(cs[0], cs[1], cs[2], kind == 9);
                cs[..3].copy_from_slice(&dir);
                if kind == 9 && op != 81 {
                    // The slice, clamped to the view's last cube as the
                    // console and D3D12 clamp an array index (Metal does
                    // not promise to).
                    let i32t = self.s.t.i32;
                    let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = self.s.m.i32(0);
                    let d = self
                        .s
                        .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    let cubes = self.s.m.extract(c, d, 2);
                    let one = self.s.m.i32(1);
                    let last = self.s.m.bin(c, Bin::Sub, cubes, one);
                    let past = self.s.m.cmp(c, pred::IUGT, slice, last);
                    let slice = self.s.m.select(c, past, last, slice);
                    cs[3] = self.s.m.cast(c, Cast::UiToFp, slice, self.s.t.f32);
                }
            }
            if *unorm {
                // Texel coordinates: divided by the size of level 0.
                let i32t = self.s.t.i32;
                let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                let z = self.s.m.i32(0);
                let d = self
                    .s
                    .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                for (k, slot) in cs.iter_mut().enumerate().take(spatial) {
                    let n = self.s.m.extract(c, d, k as u32);
                    let n = self.s.m.cast(c, Cast::UiToFp, n, self.s.t.f32);
                    *slot = self.s.m.bin(c, Bin::SDiv, *slot, n);
                }
            }
            if op == 81 {
                // The clamped then the unclamped level of detail.
                let Operand::Vector { reg, .. } = *data else {
                    return Err("an image result");
                };
                let f32t = self.s.t.f32;
                for (k, ch) in (0..2u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                    let clamped = self.s.m.bool(ch == 0);
                    let lod = self.s.op(
                        c,
                        "calculateLOD.f32",
                        Attr::ReadOnly,
                        f32t,
                        81,
                        &[h, sh, cs[0], cs[1], cs[2], clamped],
                    );
                    let x = self.as_int(lod);
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
                return Ok(());
            }
            let offsets = if cube {
                0
            } else {
                (coords - usize::from(kind == 6 || kind == 7)).min(3)
            };
            let zero = self.s.m.i32(0);
            let mut os = vec![iu; 3];
            for o in os.iter_mut().take(offsets) {
                *o = zero;
            }
            if offset_word && op != 73 {
                // DXIL's samples take immediate offsets in -8..=7; the
                // console's are 6-bit and may be computed.
                let w = addr_val(self, 0)?;
                let w = self
                    .s
                    .m
                    .int_value(w)
                    .ok_or("a sample offset that is not constant")? as u32;
                for (k, o) in os.iter_mut().enumerate().take(offsets) {
                    let x = (w >> (8 * k) & 0x3F) as i32;
                    let x = if x >= 32 { x - 64 } else { x };
                    if !(-8..=7).contains(&x) {
                        return Err("a sample offset past -8..7");
                    }
                    *o = self.s.m.i32(x as u32);
                }
            }
            // `_cl`: the least level of detail, after the coordinates.
            let clamp = if name.ends_with("_cl") {
                let x = addr_val(self, first + grads + coords)?;
                to_float(self, x)
            } else {
                fu
            };
            let mut args = vec![h, sh];
            args.extend(&cs);
            match op {
                60 => {
                    args.extend(&os);
                    args.push(clamp);
                    self.s
                        .op(c, "sample.f32", Attr::ReadOnly, self.s.t.res_ret, 60, &args)
                }
                61 => {
                    let bias = addr_val(self, usize::from(offset_word))?;
                    let bias = to_float(self, bias);
                    if self.x.bias_as_gradients && self.x.native.stage == HwStage::Cs {
                        // D3DMetal ignores SampleBias in compute shaders
                        // (found by nickorlabs). Scale explicit quad
                        // gradients by 2^bias instead:
                        // log2(rho * 2^bias) = log2(rho) + bias.
                        let scale = self.unary(21, bias);
                        let mut gradients = vec![fu; 6];
                        for k in 0..spatial {
                            let dx = self.unary(83, cs[k]);
                            let dy = self.unary(84, cs[k]);
                            gradients[k] = self.s.m.bin(c, Bin::Mul, dx, scale);
                            gradients[3 + k] = self.s.m.bin(c, Bin::Mul, dy, scale);
                        }
                        args.extend(&os);
                        args.extend(gradients);
                        args.push(clamp);
                        self.s.op(c, "sampleGrad.f32", Attr::ReadOnly, self.s.t.res_ret, 63, &args)
                    } else {
                        args.extend(&os);
                        args.extend([bias, clamp]);
                        self.s.op(c, "sampleBias.f32", Attr::ReadOnly, self.s.t.res_ret, 61, &args)
                    }
                }
                63 if cube => {
                    // A cube's gradients are the face's: ds, dt per step in x,
                    // then in y, in face coordinates (a face spans 1). The level
                    // the hardware picks from them, isotropically: log2 of the
                    // longer gradient in texels of a face, then the clamp.
                    // shortcut: sampled at that level, so a sampler's
                    // anisotropy is lost and its LOD bias comes after the
                    // clamp (the console adds it before); D3D12 cube sampling
                    // takes 3D gradients only. Upgrade if cube lookups blur or
                    // a biased sampler meets a binding clamp.
                    let mut g = [fu; 4];
                    for (k, x) in g.iter_mut().enumerate() {
                        let v = addr_val(self, first + k)?;
                        *x = grad_float(self, v);
                    }
                    let i32t = self.s.t.i32;
                    let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = self.s.m.i32(0);
                    let d = self
                        .s
                        .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    let w = self.s.m.extract(c, d, 0);
                    let w = self.s.m.cast(c, Cast::UiToFp, w, self.s.t.f32);
                    let mut len2 = [fu; 2];
                    for (k, l) in len2.iter_mut().enumerate() {
                        let a = self.s.m.bin(c, Bin::Mul, g[2 * k], g[2 * k]);
                        let b = self.s.m.bin(c, Bin::Mul, g[2 * k + 1], g[2 * k + 1]);
                        *l = self.s.m.bin(c, Bin::Add, a, b);
                    }
                    // FMax, Log (base 2): 0.5 log2(max(|dx|², |dy|²) w²).
                    let m = self.binary(35, len2[0], len2[1]);
                    let w2 = self.s.m.bin(c, Bin::Mul, w, w);
                    let m = self.s.m.bin(c, Bin::Mul, m, w2);
                    let half = self.s.m.f32(0.5f32.to_bits());
                    let l = self.unary(23, m);
                    let mut lod = self.s.m.bin(c, Bin::Mul, l, half);
                    if name.ends_with("_cl") {
                        lod = self.binary(35, lod, clamp);
                    }
                    args.extend(&os);
                    args.push(lod);
                    self.s.op(
                        c,
                        "sampleLevel.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        62,
                        &args,
                    )
                }
                63 => {
                    // As before with `Mac::no_g16`: a16 packed the gradients
                    // and coordinates in one run.
                    if self.x.mac.no_g16 && *a16 && spatial % 2 == 1 {
                        return Err("16-bit gradients of a 1D or 3D image");
                    }
                    let mut g = vec![fu; 6];
                    for k in 0..spatial {
                        let x = addr_val(self, first + k)?;
                        g[k] = grad_float(self, x);
                        let y = addr_val(self, first + spatial + k)?;
                        g[3 + k] = grad_float(self, y);
                    }
                    args.extend(&os);
                    args.extend(g);
                    args.push(clamp);
                    self.s.op(
                        c,
                        "sampleGrad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        63,
                        &args,
                    )
                }
                64 | 65 => {
                    let reference = addr_val(self, first - 1)?;
                    let reference = self.as_float(reference);
                    args.extend(&os);
                    args.push(reference);
                    let name = if op == 64 {
                        args.push(clamp);
                        "sampleCmp.f32"
                    } else {
                        "sampleCmpLevelZero.f32"
                    };
                    self.s
                        .op(c, name, Attr::ReadOnly, self.s.t.res_ret, op, &args)
                }
                62 => {
                    let lod = if name.starts_with("image_sample_l_") || name == "image_sample_l" {
                        let x = addr_val(self, first + coords)?;
                        to_float(self, x)
                    } else {
                        self.s.m.f32(0)
                    };
                    args.extend(&os);
                    args.push(lod);
                    self.s.op(
                        c,
                        "sampleLevel.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        62,
                        &args,
                    )
                }
                _ => {
                    if name == "image_gather4" {
                        return Err("a gather with implicit level");
                    }
                    if dmask.count_ones() != 1 {
                        return Err("a gather of several channels");
                    }
                    if offset_word {
                        let w = addr_val(self, 0)?;
                        for (k, at) in [(0, 26), (1, 18)] {
                            // Bits at..at+5 sign-extended: shift up, then down.
                            let left = self.s.m.i32(at);
                            let t = self.s.m.bin(c, Bin::Shl, w, left);
                            let k26 = self.s.m.i32(26);
                            os[k] = self.s.m.bin(c, Bin::AShr, t, k26);
                        }
                    }
                    args.extend(&os[..2]);
                    args.push(self.s.m.i32(dmask.trailing_zeros()));
                    self.s.op(
                        c,
                        "textureGather.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        73,
                        &args,
                    )
                }
            }
        } else {
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let mip = if name == "image_load_mip" {
                addr_val(self, coords)?
            } else if uav {
                // Our declarations have four channels.
                self.s.flags |= flags::TYPED_UAV_LOADS;
                iu
            } else {
                self.s.m.i32(0)
            };
            let mut args = vec![h, mip];
            args.extend(&cs);
            args.extend([iu, iu, iu]);
            self.s.op(
                c,
                "textureLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                66,
                &args,
            )
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        let channels: Vec<u32> = if op == 73 {
            vec![0, 1, 2, 3]
        } else {
            (0..4).filter(|ch| dmask >> ch & 1 != 0).collect()
        };
        let mut xs = Vec::new();
        for ch in channels {
            let x = self.s.m.extract(c, r, ch);
            xs.push(if *d16 {
                // shortcut: d16 results are taken as floats (rounded to
                // nearest even); integer formats would keep 16 bits.
                self.f32_to_f16(c, x)
            } else {
                self.as_int(x)
            });
        }
        if *d16 {
            // Two channels per VGPR, low half first (an odd last high half 0).
            let k16 = self.s.m.i32(16);
            xs = xs
                .chunks(2)
                .map(|p| match *p {
                    [lo, hi] => {
                        let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                        self.s.m.bin(c, Bin::Or, lo, hi)
                    }
                    _ => p[0],
                })
                .collect();
        }
        for (k, x) in xs.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// The direction a cube sample's face coordinates stand for, and the
    /// slice of a cube array: the console takes s and t in [1, 2]
    /// (`v_cubesc`/`v_cubetc` over `|v_cubema|`, plus 1.5) and the face
    /// operand 8 × the slice plus the face id (`v_cubeid`), which the
    /// host's cube-array sampling turns back into the same texel. The
    /// operand is taken at 0 or more (NaN 0) before it is made an integer.
    /// Not an `array` (`Mac::no_cube_arrays`): the whole operand is the
    /// face, as before, and the slice is 0.
    fn cube_direction(&mut self, s: V, t: V, face: V, array: bool) -> ([V; 3], V) {
        let c = self.cur;
        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
        let (two, three) = (k(self, 2.0), k(self, 3.0));
        let u = self.s.m.bin(c, Bin::Mul, s, two);
        let u = self.s.m.bin(c, Bin::Sub, u, three);
        let v = self.s.m.bin(c, Bin::Mul, t, two);
        let v = self.s.m.bin(c, Bin::Sub, v, three);
        let z = self.s.m.f32(0x8000_0000);
        let (nu, nv) = (
            self.s.m.bin(c, Bin::Sub, z, u),
            self.s.m.bin(c, Bin::Sub, z, v),
        );
        let (one, mone) = (k(self, 1.0), k(self, -1.0));
        let (f, slice) = if array {
            // FMax: NaN takes the other operand.
            let zero = self.s.m.f32(0);
            let face = self.binary(35, face, zero);
            let f = self.s.m.cast(c, Cast::FpToUi, face, self.s.t.i32);
            let (seven, three) = (self.s.m.i32(7), self.s.m.i32(3));
            let slice = self.s.m.bin(c, Bin::LShr, f, three);
            (self.s.m.bin(c, Bin::And, f, seven), slice)
        } else {
            let f = self.s.m.cast(c, Cast::FpToUi, face, self.s.t.i32);
            (f, self.s.m.i32(0))
        };
        // Per face +x, -x, +y, -y, +z, -z.
        let table = [
            [one, mone, u, u, u, nu],
            [nv, nv, one, mone, nv, nv],
            [nu, u, v, nv, one, mone],
        ];
        let dir = table.map(|row| {
            let mut r = row[0];
            for (n, &x) in row.iter().enumerate().skip(1) {
                let kn = self.s.m.i32(n as u32);
                let is = self.s.m.cmp(c, pred::EQ, f, kn);
                r = self.s.m.select(c, is, x, r);
            }
            r
        });
        (dir, slice)
    }

    /// `image_gather4_l(_o)`: DXIL gathers only from a view's first level,
    /// so the four texels are loaded from the level. Only what the title's
    /// culling shaders use: an immediate sampler without bias whose border
    /// is transparent black (a texel outside reads 0: it is not loaded, as
    /// Metal leaves a load outside undefined and the bridge's default drops
    /// the converter's bounds checks), and a level of detail proven whole (which level a fraction picks is
    /// not known; a whole one is that level, clamped to the sampler's and
    /// the view's).
    fn gather_at_level(
        &mut self,
        inst: &Inst,
        h: V,
        sampler: &Source,
        a: &[V],
        lod: Value,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let Fields::Image { data, dmask, .. } = &inst.fields else {
            unreachable!()
        };
        let Source::Constant(w) = sampler else {
            return Err("a gather at a level through a sampler from memory");
        };
        let &[w0, w1, w2, w3, ..] = &w[..] else {
            return Err("a sampler constant");
        };
        let bits = |word: u32, at: u32, n: u32| word >> at & ((1 << n) - 1);
        // Clamp to a border (x, y) of transparent black; no anisotropy,
        // unnormalized or truncated coordinates, reduction or bias; whole
        // level limits.
        if w0 & 0x3F != 0x36
            || w0 & (7 << 9 | 1 << 15 | 1 << 19 | 1 << 27 | 3 << 29) != 0
            || bits(w3, 30, 2) != 0
            || bits(w2, 0, 20) != 0
            || w1 & 0x0F_F0FF != 0
        {
            return Err("a gather at a level through a sampler other than a black border's");
        }
        // No channel enabled: the first.
        let dmask = if *dmask == 0 { 1 } else { *dmask };
        if dmask.count_ones() != 1 {
            return Err("a gather of several channels");
        }
        let mip_filter = bits(w2, 26, 2) != 0;
        if mip_filter && self.whole(lod, &mut HashSet::new()) != Some(true) {
            return Err("a gather at a level that may not be whole");
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let dims_t = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let zero = self.s.m.i32(0);
        let level = if mip_filter {
            // The sampler's limits, then the view's last level.
            let f = self.as_float(a[a.len() - 1]);
            let lo = self.s.m.f32((bits(w1, 0, 12) as f32 / 256.0).to_bits());
            let hi = self.s.m.f32((bits(w1, 12, 12) as f32 / 256.0).to_bits());
            let f = self.binary(35, f, lo);
            let f = self.binary(36, f, hi);
            let l = self.s.m.cast(c, Cast::FpToSi, f, i32t);
            let d = self
                .s
                .op(c, "getDimensions", Attr::ReadOnly, dims_t, 72, &[h, zero]);
            let levels = self.s.m.extract(c, d, 3);
            let one = self.s.m.i32(1);
            let last = self.s.m.bin(c, Bin::Sub, levels, one);
            let past = self.s.m.cmp(c, pred::SGT, l, last);
            self.s.m.select(c, past, last, l)
        } else {
            zero
        };
        let d = self
            .s
            .op(c, "getDimensions", Attr::ReadOnly, dims_t, 72, &[h, level]);
        let offset = (a.len() == 4).then(|| a[0]);
        let mut first = [zero; 2];
        for (k, at) in [(0, 26), (1, 18)] {
            let size = self.s.m.extract(c, d, k as u32);
            first[k] = self.gather_first(a[a.len() - 3 + k], size);
            if let Some(o) = offset {
                // Bits at..at+5 of the offset word sign-extended.
                let left = self.s.m.i32(at);
                let t = self.s.m.bin(c, Bin::Shl, o, left);
                let k26 = self.s.m.i32(26);
                let o = self.s.m.bin(c, Bin::AShr, t, k26);
                first[k] = self.s.m.bin(c, Bin::Add, first[k], o);
            }
        }
        // Texels (x, y + 1), (x + 1, y + 1), (x + 1, y), (x, y).
        let one = self.s.m.i32(1);
        let next = first.map(|f| self.s.m.bin(c, Bin::Add, f, one));
        let iu = self.s.m.undef(i32t);
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        let size = [self.s.m.extract(c, d, 0), self.s.m.extract(c, d, 1)];
        for (k, (x, y)) in [
            (first[0], next[1]),
            (next[0], next[1]),
            (next[0], first[1]),
            (first[0], first[1]),
        ]
        .into_iter()
        .enumerate()
        {
            // Inside the level (unsigned: negative is outside), or texel
            // (0, 0) loaded and 0 taken.
            let in_x = self.s.m.cmp(c, pred::IULT, x, size[0]);
            let in_y = self.s.m.cmp(c, pred::IULT, y, size[1]);
            let inside = self.s.m.bin(c, Bin::And, in_x, in_y);
            let x = self.s.m.select(c, inside, x, zero);
            let y = self.s.m.select(c, inside, y, zero);
            let args = [h, level, x, y, iu, iu, iu, iu];
            let r = self.s.op(
                c,
                "textureLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                66,
                &args,
            );
            let v = self.s.m.extract(c, r, dmask.trailing_zeros());
            let v = self.as_int(v);
            let v = self.s.m.select(c, inside, v, zero);
            self.write(inst, Reg::V(reg + k as u8), v, guard);
        }
        Ok(())
    }

    /// The first texel of a gather's footprint along an axis of `size`
    /// texels at coordinate `u` (bits of a float): floor(u × size − 0.5)
    /// with the product exact and rounded to 1/256 of a texel, half up, as
    /// the hardware does (`gather_level_tests`), i.e.
    /// (floor(u × size × 512) − 255) >> 9, in 64-bit integers. NaN is 0;
    /// beyond ±2 every texel of the footprint is outside, as at ±2.
    fn gather_first(&mut self, u: V, size: V) -> V {
        let c = self.cur;
        let f = self.as_float(u);
        let num = self.s.m.cmp(c, pred::OEQ, f, f);
        let fz = self.s.m.f32(0);
        let f = self.s.m.select(c, num, f, fz);
        let (lo, hi) = (
            self.s.m.f32((-2.0f32).to_bits()),
            self.s.m.f32(2.0f32.to_bits()),
        );
        let f = self.binary(35, f, lo);
        let f = self.binary(36, f, hi);
        let x = self.as_int(f);
        // u = m × 2^(e − 150), e at least 1 (denormals).
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k23, kff) = (k(self, 23), k(self, 0xFF));
        let e = self.s.m.bin(c, Bin::LShr, x, k23);
        let e = self.s.m.bin(c, Bin::And, e, kff);
        let (kmant, zero, one) = (k(self, 0x7F_FFFF), k(self, 0), k(self, 1));
        let m = self.s.m.bin(c, Bin::And, x, kmant);
        let normal = self.s.m.cmp(c, pred::NE, e, zero);
        let implicit = k(self, 0x80_0000);
        let bit = self.s.m.select(c, normal, implicit, zero);
        let m = self.s.m.bin(c, Bin::Or, m, bit);
        let e = self.s.m.select(c, normal, e, one);
        // u × size × 512 = m × size × 2^(e − 141); |u| ≤ 2 keeps e ≤ 128.
        let k141 = k(self, 141);
        let shift = self.s.m.bin(c, Bin::Sub, k141, e);
        let k63 = k(self, 63);
        let far = self.s.m.cmp(c, pred::SGT, shift, k63);
        let shift = self.s.m.select(c, far, k63, shift);
        let i64t = self.s.m.int(64);
        self.s.flags |= flags::INT64;
        let m = self.s.m.cast(c, Cast::ZExt, m, i64t);
        let n = self.s.m.cast(c, Cast::ZExt, size, i64t);
        let p = self.s.m.bin(c, Bin::Mul, m, n);
        let z64 = self.s.m.int_const(i64t, 0);
        let neg = self.s.m.bin(c, Bin::Sub, z64, p);
        let negative = self.s.m.cmp(c, pred::SLT, x, zero);
        let p = self.s.m.select(c, negative, neg, p);
        let shift = self.s.m.cast(c, Cast::ZExt, shift, i64t);
        let g = self.s.m.bin(c, Bin::AShr, p, shift);
        let k255 = self.s.m.int_const(i64t, 255);
        let g = self.s.m.bin(c, Bin::Sub, g, k255);
        let k9 = self.s.m.int_const(i64t, 9);
        let g = self.s.m.bin(c, Bin::AShr, g, k9);
        self.s.m.cast(c, Cast::Trunc, g, self.s.t.i32)
    }

    /// Whether `v` holds, as a float, a whole number or an infinity in
    /// every lane: `Some(true)` and never NaN, `Some(false)` or NaN, `None`
    /// perhaps a fraction. Follows moves, selects, minimum and maximum,
    /// sums with constants, rounding and conversions from integers (a level
    /// of detail made with `ceil`), through phis and guarded writes' kept
    /// values.
    fn whole(&self, v: Value, seen: &mut HashSet<Value>) -> Option<bool> {
        if !seen.insert(v) {
            // Around a loop: what enters it decides.
            return Some(true);
        }
        let p = self.x.p;
        if let Some(&(b, i)) = self.phi_at.get(&v) {
            let mut never_nan = true;
            for &arg in &p.blocks[b].phis[i].args {
                never_nan &= self.whole(arg, seen)?;
            }
            return Some(never_nan);
        }
        let Some(&b) = self.def_block.get(&v) else {
            // A VGPR no one set reads zero.
            let vgpr = p
                .inputs
                .iter()
                .any(|&(r, x)| x == v && matches!(r, Reg::V(_)));
            let io = self.x.io.inputs.iter().any(|i| i.0 == v);
            return (vgpr && !io).then_some(true);
        };
        let (i, inst) = p.blocks[b]
            .insts
            .iter()
            .enumerate()
            .find(|(_, i)| i.writes.iter().any(|w| w.1 == v))?;
        let Fields::Valu(f) = &inst.fields else {
            return None;
        };
        if f.omod != 0 || f.sdwa.is_some() || f.dpp.is_some() {
            return None;
        }
        let mut never_nan = true;
        if self.x.st.guards[b][i].is_some() {
            let Some(Operand::Vector { reg, .. }) = f.dst else {
                return None;
            };
            never_nan = self.whole(inst.read(Reg::V(reg))?, seen)?;
        }
        // Per source: (never NaN, a finite constant).
        let mut src = |k: usize| -> Option<(bool, bool)> {
            let x = match *f.src.get(k)? {
                Operand::Vector { reg, .. } => {
                    return Some((self.whole(inst.read(Reg::V(reg))?, seen)?, false));
                }
                Operand::Const(c) => crate::resource::inline(c)?,
                Operand::Literal(x) => x,
                _ => return None,
            };
            let x = f32::from_bits(x);
            (x.is_infinite() || x.fract() == 0.0).then_some((true, x.is_finite()))
        };
        let r = match inst.name() {
            "v_cvt_f32_i32" | "v_cvt_f32_u32" => true,
            "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32" => false,
            "v_mov_b32" => src(0)?.0,
            "v_cndmask_b32" => src(0)?.0 & src(1)?.0,
            "v_max_f32" | "v_min_f32" => src(0)?.0 | src(1)?.0,
            "v_max3_f32" | "v_min3_f32" => src(0)?.0 | src(1)?.0 | src(2)?.0,
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" => {
                // Infinities of both signs make NaN.
                let (x, y) = (src(0)?, src(1)?);
                x.0 && y.0 && (x.1 || y.1)
            }
            _ => return None,
        };
        Some(r && never_nan)
    }
}
