//! Vector ALU instructions (VOP1, VOP2, VOP3), DPP and 64-bit sources.

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn valu(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if self.waterfall_compares.contains(&(b, i)) {
            // The first lane's dwords of a waterfall loop are each lane's
            // own (see `resource::Waterfall`).
            self.lane(inst, Some(true));
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
            let r = if v.dpp.is_some() {
                Err("a compare with DPP")
            } else {
                self.compare(inst, rest)
            };
            if let Err(why) = r {
                for &(_, w) in &inst.writes {
                    self.lane_fail.insert(w, why);
                }
            }
            return r;
        }
        // A scalar result (`v_readlane`, `v_readfirstlane`) is written
        // whatever EXEC holds.
        let mut guard = match v.dst {
            Some(Operand::Scalar { .. }) => None,
            _ if inst.name() == "v_writelane_b32" => None,
            _ => self.guard(b, i)?,
        };
        if let Some(d) = v.dpp {
            let (x, enable) = self.dpp(inst, d, guard)?;
            guard = match (guard, enable) {
                (Some(g), Some(e)) => Some(self.s.m.bin(self.cur, Bin::And, g, e)),
                (g, e) => g.or(e),
            };
            self.src0 = Some(x);
        }
        let r = self.valu_op(inst, guard);
        self.src0 = None;
        r
    }

    /// DPP: src0 as read from another lane, and which lanes write their
    /// result (none: all).
    fn dpp(&mut self, inst: &Inst, dpp: Dpp, guard: Option<V>) -> Result<(V, Option<V>), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return Err("a DPP operand");
        };
        let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("a DPP operand")?)?;
        // Quad permutations and DPP8 stay in groups the pixel layout shares.
        let quad = matches!(dpp, Dpp::Row { ctrl: 0..=0xFF, .. });
        let mesh_quad = self.s.mesh.is_some() && quad;
        if !mesh_quad {
            self.cross_lane(quad)?;
        }
        let use_quad = mesh_quad || self.helpers_read(quad);
        let c = self.cur;
        let lane = self.lane_index();
        let k = |l: &mut Self, n: u32| l.s.m.i32(n);
        let (sixteen_mask, low) = (k(self, !15), k(self, 15));
        let row = self.s.m.bin(c, Bin::And, lane, sixteen_mask);
        let pos = self.s.m.bin(c, Bin::And, lane, low);
        // Source lane, whether it lies in the row, destination masks, whether
        // invalid sources yield 0 (vs disabling the write), and fetch-inactive.
        let (src, inside, masks, zero, fi) = match dpp {
            Dpp::Lanes { sel, fi } => {
                let (seven, not7, three) = (k(self, 7), k(self, !7), k(self, 3));
                let p = self.s.m.bin(c, Bin::And, lane, seven);
                let sh = self.s.m.bin(c, Bin::Mul, p, three);
                let sel = k(self, sel);
                let pick = self.s.m.bin(c, Bin::LShr, sel, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, seven);
                let base = self.s.m.bin(c, Bin::And, lane, not7);
                (self.s.m.bin(c, Bin::Or, base, pick), None, None, true, fi)
            }
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            } => {
                let n = u32::from(ctrl & 15);
                let (src, inside) = match ctrl {
                    0..=0xFF => {
                        let (three, one, not3) = (k(self, 3), k(self, 1), k(self, !3));
                        let p = self.s.m.bin(c, Bin::And, lane, three);
                        let sh = self.s.m.bin(c, Bin::Shl, p, one);
                        let perm = k(self, u32::from(ctrl));
                        let pick = self.s.m.bin(c, Bin::LShr, perm, sh);
                        let pick = self.s.m.bin(c, Bin::And, pick, three);
                        let base = self.s.m.bin(c, Bin::And, lane, not3);
                        (self.s.m.bin(c, Bin::Or, base, pick), None)
                    }
                    0x101..=0x10F | 0x111..=0x11F => {
                        let nn = k(self, n);
                        let left = ctrl < 0x110;
                        let (op, p) = if left {
                            (Bin::Add, pred::IULT)
                        } else {
                            (Bin::Sub, pred::IUGE)
                        };
                        let s = self.s.m.bin(c, op, lane, nn);
                        // Left: pos + n < 16; right: pos >= n.
                        let bound = if left { k(self, 16 - n) } else { nn };
                        (s, Some(self.s.m.cmp(c, p, pos, bound)))
                    }
                    0x121..=0x12F => {
                        let nn = k(self, n);
                        let t = self.s.m.bin(c, Bin::Sub, pos, nn);
                        let t = self.s.m.bin(c, Bin::And, t, low);
                        (self.s.m.bin(c, Bin::Or, row, t), None)
                    }
                    0x140 | 0x141 => {
                        let m = k(self, if ctrl == 0x140 { 15 } else { 7 });
                        let t = self.s.m.bin(c, Bin::Xor, lane, m);
                        (t, None)
                    }
                    0x150..=0x15F => {
                        let nn = k(self, n);
                        (self.s.m.bin(c, Bin::Or, row, nn), None)
                    }
                    0x160..=0x16F => {
                        let nn = k(self, n);
                        (self.s.m.bin(c, Bin::Xor, lane, nn), None)
                    }
                    _ => return Err("a DPP lane pattern"),
                };
                let masks = (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
                (src, inside, masks, bound_ctrl, fi)
            }
        };
        let pattern = match dpp {
            Dpp::Row {
                ctrl: ctrl @ 0..=0xFF,
                ..
            } => Some(ctrl as u8),
            _ => None,
        };
        let src_active = if fi {
            None
        } else {
            self.src_lane_active(inst, src, guard, mesh_quad, pattern)
        };
        let valid = match (inside, src_active) {
            (Some(in_b), Some(act)) => Some(self.s.m.bin(c, Bin::And, in_b, act)),
            (a, b) => a.or(b),
        };
        let mut r = if use_quad {
            self.quad_pick(x, src, pattern)
        } else {
            let safe_src = match valid {
                Some(ok) => self.s.m.select(c, ok, src, lane),
                None => src,
            };
            self.read_lane(x, safe_src)
        };
        let mut enable = None;
        if let Some(ok) = valid {
            if zero {
                let z = k(self, 0);
                r = self.s.m.select(c, ok, r, z);
            } else {
                enable = Some(ok);
            }
        }
        if let Some((rows, banks)) = masks {
            // Row (16 lanes) and bank (4 lanes of a row) write masks. Rows are
            // the console wave's: in halves the upper half holds rows 2 and 3.
            let (four, two, three) = (k(self, 4), k(self, 2), k(self, 3));
            let row_lane = if self.halves || self.paired {
                self.console_lane()
            } else {
                lane
            };
            let ri = self.s.m.bin(c, Bin::LShr, row_lane, four);
            let ri = self.s.m.bin(c, Bin::And, ri, three);
            let bi = self.s.m.bin(c, Bin::LShr, lane, two);
            let bi = self.s.m.bin(c, Bin::And, bi, three);
            let (rm, bm) = (k(self, u32::from(rows)), k(self, u32::from(banks)));
            let rb = self.s.m.bin(c, Bin::LShr, rm, ri);
            let bb = self.s.m.bin(c, Bin::LShr, bm, bi);
            let both = self.s.m.bin(c, Bin::And, rb, bb);
            let (one, z) = (k(self, 1), k(self, 0));
            let both = self.s.m.bin(c, Bin::And, both, one);
            let on = self.s.m.cmp(c, pred::NE, both, z);
            enable = Some(match enable {
                Some(e) => self.s.m.bin(c, Bin::And, e, on),
                None => on,
            });
        }
        Ok((r, enable))
    }

    fn valu_op(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let c = self.cur;
        let f = |l: &mut Self, k| l.fsrc(inst, k);
        let s = |l: &mut Self, k| l.src(inst, k);
        let float = |l: &mut Self, r: V| l.write_f(inst, r, guard);
        let int = |l: &mut Self, r: V| l.write_i(inst, r, guard);
        if let Some(r) = self.valu16(inst, name, guard) {
            return r;
        }
        if let Some(op) = name.strip_prefix("v_pk_") {
            return self.packed16(inst, op, guard);
        }
        if let Some(r) = self.ieee_div(inst, name, guard) {
            return r;
        }
        match name {
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let n = s(self, 0)?;
                let x = self.src64(inst, 1)?;
                let i64t = self.s.m.int(64);
                let k63 = self.s.m.i32(63);
                let n = self.s.m.bin(c, Bin::And, n, k63);
                let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                let op = match name {
                    "v_lshlrev_b64" => Bin::Shl,
                    "v_lshrrev_b64" => Bin::LShr,
                    _ => Bin::AShr,
                };
                let r = self.s.m.bin(c, op, x, n);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                Ok(())
            }
            "v_mad_u64_u32" | "v_mad_i64_i32" => {
                // 32 × 32 → 64-bit product plus a 64-bit addend (address
                // arithmetic); the carry out is a lane mask.
                let signed = name == "v_mad_i64_i32";
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let addend = self.src64(inst, 2)?;
                let i64t = self.s.m.int(64);
                let ext = if signed { Cast::SExt } else { Cast::ZExt };
                let a = self.s.m.cast(c, ext, a, i64t);
                let bb = self.s.m.cast(c, ext, bb, i64t);
                let p = self.s.m.bin(c, Bin::Mul, a, bb);
                let r = self.s.m.bin(c, Bin::Add, p, addend);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                if !signed
                    && let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    let carry = self.s.m.cmp(c, pred::IULT, r, addend);
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                // Cube-map face coordinates (AMD's ISA): the major axis is z
                // when |z| >= |x| and |z| >= |y|, else y when |y| >= |x|,
                // else x. Denormal coordinates read as zeros of their sign,
                // as the console's float mode reads them: picked and negated
                // as they are, they would come out as the host's.
                let (x, y, z) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (x, y, z) = (self.ftz(x), self.ftz(y), self.ftz(z));
                let (ax, ay, az) = (self.unary(6, x), self.unary(6, y), self.unary(6, z));
                let zx = self.s.m.cmp(c, pred::OGE, az, ax);
                let zy = self.s.m.cmp(c, pred::OGE, az, ay);
                let zmaj = self.s.m.bin(c, Bin::And, zx, zy);
                let ymaj = self.s.m.cmp(c, pred::OGE, ay, ax);
                let zero = self.s.m.f32(0);
                let neg = |l: &mut Self, v: V| l.s.m.cmp(c, pred::OLT, v, zero);
                let minus = |l: &mut Self, v: V| {
                    let z = l.s.m.f32(0x8000_0000);
                    l.s.m.bin(c, Bin::Sub, z, v)
                };
                let pick = |l: &mut Self, zv: V, yv: V, xv: V| {
                    let t = l.s.m.select(c, ymaj, yv, xv);
                    l.s.m.select(c, zmaj, zv, t)
                };
                let r = match name {
                    "v_cubeid_f32" => {
                        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
                        let (nz, ny, nx) = (neg(self, z), neg(self, y), neg(self, x));
                        let (f5, f4, f3, f2, f1, f0) = (
                            k(self, 5.0),
                            k(self, 4.0),
                            k(self, 3.0),
                            k(self, 2.0),
                            k(self, 1.0),
                            k(self, 0.0),
                        );
                        let zf = self.s.m.select(c, nz, f5, f4);
                        let yf = self.s.m.select(c, ny, f3, f2);
                        let xf = self.s.m.select(c, nx, f1, f0);
                        pick(self, zf, yf, xf)
                    }
                    "v_cubesc_f32" => {
                        let (nz, nx) = (neg(self, z), neg(self, x));
                        let (mx, mz) = (minus(self, x), minus(self, z));
                        let zf = self.s.m.select(c, nz, mx, x);
                        let xf = self.s.m.select(c, nx, z, mz);
                        pick(self, zf, x, xf)
                    }
                    "v_cubetc_f32" => {
                        let ny = neg(self, y);
                        let (my, mz) = (minus(self, y), minus(self, z));
                        let yf = self.s.m.select(c, ny, mz, z);
                        pick(self, my, yf, my)
                    }
                    _ => {
                        let t = pick(self, z, y, x);
                        let two = self.s.m.f32(2.0f32.to_bits());
                        self.s.m.bin(c, Bin::Mul, t, two)
                    }
                };
                float(self, r)
            }
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" => {
                // M0 indexes the source (movrels), the destination (movreld)
                // or both, from the encoded register up to the program's
                // VGPR count (the registers the instruction reads or writes).
                let m0 = self.i32_of(inst.read(Reg::S(crate::ir::M0)).ok_or("M0")?)?;
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("an M0-relative move");
                };
                let indexed_src = name != "v_movreld_b32";
                let value = if indexed_src {
                    let mut r = self.s.m.i32(0);
                    for k in 0..=255u8.saturating_sub(sreg) {
                        let Some(x) = inst.read(Reg::V(sreg + k)) else {
                            break;
                        };
                        let x = self.i32_of(x)?;
                        let kk = self.s.m.i32(u32::from(k));
                        let is = self.s.m.cmp(c, pred::EQ, m0, kk);
                        r = self.s.m.select(c, is, x, r);
                    }
                    r
                } else {
                    s(self, 0)?
                };
                if name == "v_movrels_b32" {
                    return int(self, value);
                }
                for k in 0..=255u8.saturating_sub(dreg) {
                    let Some(_) = inst.write(Reg::V(dreg + k)) else {
                        break;
                    };
                    let old = match inst.read(Reg::V(dreg + k)) {
                        Some(o) => self.i32_of(o)?,
                        None => self.s.m.i32(0),
                    };
                    let kk = self.s.m.i32(u32::from(k));
                    let is = self.s.m.cmp(c, pred::EQ, m0, kk);
                    let x = self.s.m.select(c, is, value, old);
                    self.write_placed(inst, Reg::V(dreg + k), x, guard);
                }
                Ok(())
            }
            "v_swap_b32" => {
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("v_swap_b32");
                };
                let a = self.i32_of(inst.read(Reg::V(dreg)).ok_or("v_swap_b32")?)?;
                let b = self.i32_of(inst.read(Reg::V(sreg)).ok_or("v_swap_b32")?)?;
                self.write_placed(inst, Reg::V(dreg), b, guard);
                if dreg != sreg {
                    self.write_placed(inst, Reg::V(sreg), a, guard);
                }
                Ok(())
            }
            "v_ffbh_u32" | "v_ffbh_i32" => {
                // Counted from the top bit, -1 when none (DXIL's too).
                let a = s(self, 0)?;
                let op = if name == "v_ffbh_u32" { 33 } else { 34 };
                let r = self.unary_bits(c, op, a);
                int(self, r)
            }
            "v_dot2_f32_f16" | "v_dot2c_f32_f16" => {
                let r = self.dot2_f16(inst)?;
                float(self, r)
            }
            "v_dot4c_i32_i8" => {
                // D += the dot product of four signed bytes, wrapping: DXIL's
                // Dot4AddI8Packed.
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let acc = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                let i32_ty = self.s.t.i32;
                let r = self.s.op(
                    c,
                    "dot4AddPacked.i32",
                    Attr::ReadNone,
                    i32_ty,
                    163,
                    &[acc, a, bb],
                );
                int(self, r)
            }
            "v_dot4_i32_i8" => {
                // VOP3P: op_sel picks the half each multiplicand's low half
                // reads, op_sel_hi its high half's; the accumulator is read
                // whole (as AMD's compilers fold constants into it).
                if v.clamp || v.neg_hi != 0 {
                    return Err("a saturating or negated dot product");
                }
                let mut xs = Vec::new();
                for k in 0..2 {
                    let x = s(self, k)?;
                    let (lo, hi) = (v.opsel >> k & 1 != 0, v.opsel_hi >> k & 1 != 0);
                    if (lo, hi) == (false, true) {
                        xs.push(x);
                        continue;
                    }
                    let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
                    let top = self.s.m.bin(c, Bin::LShr, x, k16);
                    let bottom = self.s.m.bin(c, Bin::And, x, low);
                    let hi = self
                        .s
                        .m
                        .bin(c, Bin::Shl, if hi { top } else { bottom }, k16);
                    xs.push(self.s.m.bin(c, Bin::Or, if lo { top } else { bottom }, hi));
                }
                let acc = s(self, 2)?;
                let i32_ty = self.s.t.i32;
                let r = self.s.op(
                    c,
                    "dot4AddPacked.i32",
                    Attr::ReadNone,
                    i32_ty,
                    163,
                    &[acc, xs[0], xs[1]],
                );
                int(self, r)
            }
            "v_mov_b32" => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    let a = f(self, 0)?;
                    return float(self, a);
                }
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
            | "v_max_f32" | "v_min_f32" => {
                let a = f(self, 0)?;
                // Mac (`fast_math`): one operand twice is one value.
                let bb = if self.same_sources(inst) { a } else { f(self, 1)? };
                let r = match name {
                    "v_add_f32" => self.s.m.bin(c, Bin::Add, a, bb),
                    "v_sub_f32" => self.s.m.bin(c, Bin::Sub, a, bb),
                    "v_subrev_f32" => self.s.m.bin(c, Bin::Sub, bb, a),
                    "v_mul_f32" => self.s.m.bin(c, Bin::Mul, a, bb),
                    "v_mul_legacy_f32" => self.legacy_mul(a, bb),
                    "v_max_f32" => self.max_min(true, a, bb),
                    _ => self.max_min(false, a, bb),
                };
                float(self, r)
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                // shortcut: DXIL has no fused f32 multiply-add; FMad lets the driver fuse.
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = self.fmad(a, bb, cc);
                float(self, r)
            }
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                let a = f(self, 0)?;
                let bb = if self.same_sources(inst) { a } else { f(self, 1)? };
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let acc = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
                let acc = match self.floats.get(&acc) {
                    Some(&x) if (v.abs | v.neg) >> 2 == 0 => x,
                    _ => {
                        // VOP3 abs[2]/neg[2] apply to the accumulator, as
                        // sign-bit moves on its bits.
                        let x = self.i32_of(acc)?;
                        let x = self.sign_mods(x, v.abs >> 2 & 1 != 0, v.neg >> 2 & 1 != 0, 31);
                        self.as_float(x)
                    }
                };
                let r = match name {
                    "v_fmac_f32" => self.fmad(a, bb, acc),
                    "v_mac_f32" => {
                        let m = self.s.m.bin(c, Bin::Mul, a, bb);
                        self.s.m.bin(c, Bin::Add, m, acc)
                    }
                    _ => {
                        let m = self.legacy_mul(a, bb);
                        self.s.m.bin(c, Bin::Add, m, acc)
                    }
                };
                float(self, r)
            }
            "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" => {
                let a = f(self, 0)?;
                let bb = if self.same_sources(inst) { a } else { f(self, 1)? };
                let cc = f(self, 2)?;
                let m = if name == "v_mad_legacy_f32" {
                    self.legacy_mul(a, bb)
                } else {
                    self.s.m.bin(c, Bin::Mul, a, bb)
                };
                let r = self.s.m.bin(c, Bin::Add, m, cc);
                float(self, r)
            }
            "v_max3_f32" | "v_min3_f32" | "v_med3_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = match name {
                    "v_max3_f32" => {
                        let t = self.max_min(true, a, bb);
                        self.max_min(true, t, cc)
                    }
                    "v_min3_f32" => {
                        let t = self.max_min(false, a, bb);
                        self.max_min(false, t, cc)
                    }
                    _ => match self.med3_unit([a, bb, cc]) {
                        Some(r) => r,
                        None => self.med3(a, bb, cc),
                    },
                };
                float(self, r)
            }
            "v_ldexp_f32" => {
                let (a, n) = (f(self, 0)?, s(self, 1)?);
                let r = self.ldexp(a, n);
                float(self, r)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                // shortcut: the hardware reciprocal is approximate (1 ULP); this
                // is the rounded quotient. On Apple GPUs both forms of it are
                // correctly rounded (gdk-gpu's metal::tests::float_exact pins
                // them), so a rounding of `w * rcp(w / 2)` gives 2.
                let a = f(self, 0)?;
                let r = self.rcp(a);
                float(self, r)
            }
            "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32" | "v_fract_f32"
            | "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_sin_f32"
            | "v_cos_f32" => {
                let a = f(self, 0)?;
                let op = match name {
                    "v_rsq_f32" => 25,
                    "v_sqrt_f32" => 24,
                    "v_log_f32" => 23,
                    "v_exp_f32" => 21,
                    "v_fract_f32" => 22,
                    "v_trunc_f32" => 29,
                    "v_floor_f32" => 27,
                    "v_ceil_f32" => 28,
                    "v_rndne_f32" => 26,
                    "v_sin_f32" => 13,
                    _ => 12,
                };
                let r = match op {
                    12 | 13 => self.trig_turns(a, op == 12),
                    22 => self.fract(a, 1.0, f32::from_bits(0x3F7F_FFFF)),
                    _ => self.unary(op, a),
                };
                float(self, r)
            }
            "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let mut a = f(self, 0)?;
                let floor = name != "v_cvt_i32_f32" && name != "v_cvt_u32_f32";
                let x = a;
                if floor {
                    // floor(x), or floor(x + 0.5) with the half added exactly
                    // (x - floor(x) is exact in f32), of x with denormals read
                    // as zeros (measured on RDNA2 by the RDNA2 project).
                    let flushed = self.ftz(a);
                    let fl = self.unary(27, flushed);
                    a = fl;
                    if name == "v_cvt_rpi_i32_f32" {
                        let frac = self.s.m.bin(c, Bin::Sub, flushed, fl);
                        let h = self.s.m.f32(0.5f32.to_bits());
                        let up = self.s.m.cmp(c, pred::OGE, frac, h);
                        let one = self.s.m.f32(1.0f32.to_bits());
                        let next = self.s.m.bin(c, Bin::Add, fl, one);
                        a = self.s.m.select(c, up, next, fl);
                    }
                }
                // D3D's conversions saturate and give 0 for NaN, as the
                // hardware does (checked on the RX 6700 XT and WARP).
                let op = if name == "v_cvt_u32_f32" {
                    Cast::FpToUi
                } else {
                    Cast::FpToSi
                };
                let mut r = self.s.m.cast(c, op, a, self.s.t.i32);
                if floor {
                    // These saturate a NaN by its sign (measured on RDNA2).
                    let xi = self.as_int(x);
                    let zero = self.s.m.i32(0);
                    let neg = self.s.m.cmp(c, pred::SLT, xi, zero);
                    let (lo, hi) = (self.s.m.i32(0x8000_0000), self.s.m.i32(0x7FFF_FFFF));
                    let sat = self.s.m.select(c, neg, lo, hi);
                    let nan = self.s.m.cmp(c, pred::UNO, x, x);
                    r = self.s.m.select(c, nan, sat, r);
                }
                int(self, r)
            }
            "v_cvt_f32_u32" => {
                // WARP can misround a full-width uitofp. Each 16-bit
                // half and the scaled high half are exact in f32, so the
                // sum rounds just once, whether the host fuses FMad or not.
                let a = s(self, 0)?;
                let (shift, mask) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
                let hi = self.s.m.bin(c, Bin::LShr, a, shift);
                let lo = self.s.m.bin(c, Bin::And, a, mask);
                let hi = self.s.m.cast(c, Cast::SiToFp, hi, self.s.t.f32);
                let lo = self.s.m.cast(c, Cast::SiToFp, lo, self.s.t.f32);
                let scale = self.s.m.f32(65_536.0f32.to_bits());
                let r = self.fmad(hi, scale, lo);
                self.note_from_int(r);
                float(self, r)
            }
            "v_cvt_f32_i32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3" => {
                let mut a = s(self, 0)?;
                if let Some(n) = name.strip_prefix("v_cvt_f32_ubyte") {
                    let sh = self.s.m.i32(8 * u32::from(n.as_bytes()[0] - b'0'));
                    let ff = self.s.m.i32(0xff);
                    a = self.s.m.bin(c, Bin::LShr, a, sh);
                    a = self.s.m.bin(c, Bin::And, a, ff);
                }
                let op = if name == "v_cvt_f32_i32" {
                    Cast::SiToFp
                } else {
                    Cast::UiToFp
                };
                let r = self.s.m.cast(c, op, a, self.s.t.f32);
                self.note_from_int(r);
                float(self, r)
            }
            "v_cvt_off_f32_i4" => {
                // The low nibble as a signed 4-bit integer, over 16.
                let a = s(self, 0)?;
                let k28 = self.s.m.i32(28);
                let a = self.s.m.bin(c, Bin::Shl, a, k28);
                let a = self.s.m.bin(c, Bin::AShr, a, k28);
                let f = self.s.m.cast(c, Cast::SiToFp, a, self.s.t.f32);
                let k = self.s.m.f32(0.0625f32.to_bits());
                let r = self.s.m.bin(c, Bin::Mul, f, k);
                float(self, r)
            }
            "v_cvt_f32_f64" => {
                let (lo, hi) = self.f64_pair(inst, 0)?;
                let bits = self.f64_to_f32_bits(lo, hi);
                let r = self.as_float(bits);
                float(self, r)
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                // Each source is f32, or with op_sel_hi the low (op_sel: high)
                // f16 half; neg_hi is the absolute value here.
                let mut xs = Vec::new();
                for i in 0..3 {
                    let op = v.src.get(i).ok_or("a missing operand")?;
                    let low = v.opsel_hi >> i & 1 != 0 && v.opsel >> i & 1 == 0;
                    let x = match self.low16_src(inst, i).filter(|_| low) {
                        Some(x) => x,
                        None => self.operand(inst, op)?,
                    };
                    let mut x = if v.opsel_hi >> i & 1 != 0 {
                        let h = if v.opsel >> i & 1 != 0 {
                            let k16 = self.s.m.i32(16);
                            self.s.m.bin(c, Bin::LShr, x, k16)
                        } else {
                            x
                        };
                        self.f16_to_f32(c, h)
                    } else {
                        self.as_float(x)
                    };
                    if v.neg_hi >> i & 1 != 0 {
                        x = self.unary(6, x);
                    }
                    if v.neg >> i & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        x = self.s.m.bin(c, Bin::Sub, z, x);
                    }
                    xs.push(x);
                }
                let mut r = self.fmad(xs[0], xs[1], xs[2]);
                if name == "v_fma_mix_f32" {
                    return float(self, r);
                }
                if v.clamp {
                    r = self.unary(7, r);
                }
                // The f16 result goes to one half; the other half stays.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a mixed-precision result");
                };
                // A high half kept from a value with no DXIL form (a first
                // interpolation half) stays unknown: only the low half is.
                let mut unknown = None;
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => match self.i32_of(o) {
                        Ok(x) => x,
                        Err(w) if name == "v_fma_mixlo_f16" && guard.is_none() => {
                            unknown = Some(w);
                            self.s.m.i32(0)
                        }
                        Err(w) => return Err(w),
                    },
                    None => self.s.m.i32(0),
                };
                let h = self.narrow16(r);
                let (keep, h) = if name == "v_fma_mixhi_f16" {
                    let k16 = self.s.m.i32(16);
                    (0xFFFF, self.s.m.bin(c, Bin::Shl, h, k16))
                } else {
                    (0xFFFF_0000, h)
                };
                let keep = self.s.m.i32(keep);
                let old = self.s.m.bin(c, Bin::And, old, keep);
                let x = self.s.m.bin(c, Bin::Or, old, h);
                self.write(inst, Reg::V(reg), x, guard);
                if let (Some(w), Some(new)) = (unknown, inst.write(Reg::V(reg))) {
                    self.vals.insert(new, Val::Missing(w));
                    self.low16.insert(new, x);
                }
                Ok(())
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let lo = self.f16_toward_zero(a);
                let hi = self.f16_toward_zero(bb);
                let sh = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, hi, sh);
                let r = self.s.m.bin(c, Bin::Or, lo, hi);
                int(self, r)
            }
            "v_pack_b32_f16" => {
                // Two f16 sources (op_sel: their high halves; abs and neg on
                // the sign bit; inline float constants f16 values) into the
                // low and high half.
                let mut halves = Vec::new();
                for k in 0..2 {
                    let op = v.src.get(k).ok_or("a missing operand")?;
                    let mut x = self.f16_operand(inst, op)?;
                    if v.opsel >> k & 1 != 0 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    let mask = if v.abs >> k & 1 != 0 { 0x7FFF } else { 0xFFFF };
                    let mask = self.s.m.i32(mask);
                    x = self.s.m.bin(c, Bin::And, x, mask);
                    if v.neg >> k & 1 != 0 {
                        let sign = self.s.m.i32(0x8000);
                        x = self.s.m.bin(c, Bin::Xor, x, sign);
                    }
                    halves.push(x);
                }
                let k16 = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
                let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
                int(self, r)
            }
            "v_cndmask_b32" => {
                let cond = match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => {
                        let m = inst
                            .read(Reg::S(code))
                            .and_then(|m| {
                                self.x
                                    .st
                                    .masks
                                    .get(&m)
                                    .or_else(|| self.x.st.other.get(&m))
                                    .copied()
                            })
                            .ok_or("a select on an untracked mask")?;
                        self.boolean(m, c)?
                    }
                    Some(&Operand::Const(k)) => {
                        // Only a wave64 mask is a 64-bit operand.
                        let (x, all) = if self.x.native.wave64 {
                            (crate::resource::inline64(k), u64::MAX)
                        } else {
                            (crate::resource::inline(k).map(u64::from), u64::from(u32::MAX))
                        };
                        let x = x.ok_or("a select on an untracked mask")?;
                        if x == 0 {
                            self.s.m.bool(false)
                        } else if x == all {
                            self.s.m.bool(true)
                        } else if self.console_lanes {
                            let lo = self.s.m.i32(x as u32);
                            let hi = self.s.m.i32((x >> 32) as u32);
                            self.lane_bit(c, lo, Some(hi))
                        } else {
                            return Err("a constant lane mask");
                        }
                    }
                    _ => return Err("a select on an untracked mask"),
                };
                if v.abs != 0 || v.neg != 0 {
                    // Sign-bit moves on the bits a select passes through
                    // (a host `fabs`/`fneg` may flush a denormal).
                    let mut xs = Vec::new();
                    for k in 0..2 {
                        let mut x = match self.src0 {
                            Some(x) if k == 0 => x,
                            _ => {
                                let op = *v.src.get(k).ok_or("a missing operand")?;
                                let x = self.operand(inst, &op)?;
                                match Self::sdwa_src(inst, k) {
                                    Some((sel, sext)) => self.select_bits(x, sel, sext),
                                    None => x,
                                }
                            }
                        };
                        if v.abs >> k & 1 != 0 {
                            let m = self.s.m.i32(0x7FFF_FFFF);
                            x = self.s.m.bin(c, Bin::And, x, m);
                        }
                        if v.neg >> k & 1 != 0 {
                            let m = self.s.m.i32(0x8000_0000);
                            x = self.s.m.bin(c, Bin::Xor, x, m);
                        }
                        xs.push(x);
                    }
                    let r = self.s.m.select(c, cond, xs[1], xs[0]);
                    return int(self, r);
                }
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let r = self.s.m.select(c, cond, bb, a);
                int(self, r)
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
            | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                // The carry (borrow) out is a lane mask: this lane's bit.
                let (mut a, mut bb) = (s(self, 0)?, s(self, 1)?);
                if name.contains("subrev") {
                    std::mem::swap(&mut a, &mut bb);
                }
                let cin = if name.ends_with("_ci_u32") {
                    let m = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                        _ => None,
                    };
                    let m = m
                        .and_then(|m| self.x.st.masks.get(&m).or_else(|| self.x.st.other.get(&m)).copied())
                        .ok_or("a carry-in from an untracked mask")?;
                    Some(self.boolean(m, c)?)
                } else {
                    None
                };
                let (r, carry) = self.add_sub_carry(c, name.starts_with("v_add"), a, bb, cin);
                int(self, r)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            // An SGPR spilled to a VGPR lane and read back is the SGPR, in
            // every stage (in compute the VGPR's other lanes may hold what has
            // no host value, a descriptor's address say).
            "v_readlane_b32"
                if inst
                    .writes
                    .first()
                    .is_some_and(|w| self.x.st.restored.contains_key(&w.1)) =>
            {
                let a = self.i32_of(self.x.st.restored[&inst.writes[0].1])?;
                int(self, a)
            }
            "v_writelane_b32"
                if !self.console_lanes
                    && v.src
                        .get(1)
                        .and_then(|&l| crate::resource::lane_of(l))
                        .is_some() =>
            {
                Err("a VGPR of spilled SGPRs read per lane")
            }
            "v_readlane_b32" => {
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                // A computed lane in a pixel or vertex program is a host lane
                // (from a mask or `v_mbcnt`); a constant one is the console's.
                if self.mask_data == MaskData::Host && !matches!(lane, V::Const(_)) {
                    self.s.flags |= flags::WAVE_OPS;
                } else {
                    self.cross_lane(false)?;
                    // Mac (`exchange`): the lane's value handed over.
                    if let Some(r) = self.exchanged_lane(a, lane) {
                        return int(self, r);
                    }
                    // A group of one host wave has no lane past 31. In a
                    // larger one the Mac port's hand-over (`halves`) where
                    // it comes first or nothing else answers
                    // ([`Lower::across_first`]); else refused, or with
                    // half-local reads that lane of the reader's own half.
                    if self.halves && !self.one_host_wave() {
                        if self.across_first() && self.across_here() {
                            let r = self.read_lane_across(a, lane)?;
                            return int(self, r);
                        }
                        self.same_half(
                            "a lane read that may cross 32-lane halves (wave64 on a 32-lane host)",
                        )?;
                    }
                }
                let lane = self.own_half_lane(lane);
                let r = self.read_lane(a, lane);
                let r = if self.helpers_take_own() {
                    let on = self.exec_here(inst);
                    // A lane outside EXEC has nothing of its own to say.
                    let own = on.map_or(a, |on| self.s.m.select(c, on, a, r));
                    self.helper_takes_own(own, r, on)
                } else {
                    r
                };
                int(self, r)
            }
            "v_writelane_b32" => {
                // The lane given takes the scalar; the others keep their value.
                // Hardware ignores EXEC for `v_writelane_b32` (used to spill
                // SGPRs under a narrowed EXEC).
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a lane write");
                };
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => self.i32_of(o)?,
                    None => self.s.m.i32(0),
                };
                self.cross_lane(false)?;
                let me = self.console_lane();
                let is = self.s.m.cmp(c, pred::EQ, me, lane);
                let r = self.s.m.select(c, is, a, old);
                self.write_i(inst, r, None)
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                self.cross_lane(false)?;
                let (value, low, high) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let lane = self.lane_index();
                let [two, seven, eight, fifteen, sixteen, row_mask] =
                    [2, 7, 8, 15, 16, !15].map(|n| self.s.m.i32(n));
                // The nibble for this lane comes from src1 at offsets 0..7
                // and src2 at offsets 8..15. It indexes the lane's own row of
                // 16 (v_permlane16) or the other row in the same 32-lane half
                // of the wave (v_permlanex16).
                let in_row = self.s.m.bin(c, Bin::And, lane, fifteen);
                let hi = self.s.m.cmp(c, pred::IUGE, in_row, eight);
                let selectors = self.s.m.select(c, hi, high, low);
                let nibble = self.s.m.bin(c, Bin::And, in_row, seven);
                let shift = self.s.m.bin(c, Bin::Shl, nibble, two);
                let pick = self.s.m.bin(c, Bin::LShr, selectors, shift);
                let pick = self.s.m.bin(c, Bin::And, pick, fifteen);
                let mut row = self.s.m.bin(c, Bin::And, lane, row_mask);
                if name == "v_permlanex16_b32" {
                    row = self.s.m.bin(c, Bin::Xor, row, sixteen);
                }
                let source = self.s.m.bin(c, Bin::Or, row, pick);

                // With FI clear, guest EXEC controls whether the source
                // contributes. BOUND_CTRL selects zero or keeps the old dst.
                let src_active = if v.opsel & 1 == 0 {
                    self.src_lane_active(inst, source, guard, false, None)
                } else {
                    None
                };
                let safe_source = match src_active {
                    Some(ok) => self.s.m.select(c, ok, source, lane),
                    None => source,
                };
                let value = self.read_lane(value, safe_source);
                if let Some(src_active) = src_active {
                    if v.opsel & 2 != 0 {
                        let zero = self.s.m.i32(0);
                        let value = self.s.m.select(c, src_active, value, zero);
                        return int(self, value);
                    }
                    let write = match guard {
                        Some(active) => self.s.m.bin(c, Bin::And, active, src_active),
                        None => src_active,
                    };
                    return self.write_i(inst, value, Some(write));
                }
                int(self, value)
            }
            "v_readfirstlane_b32"
                if inst
                    .writes
                    .first()
                    .is_some_and(|w| self.waterfall_reads.contains(&w.1)) =>
            {
                // A waterfall loop's read of a descriptor dword: the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_readfirstlane_b32" => {
                // In halves the host wave's first lane is the console's only
                // for a value the same in both halves, or where the group is
                // one host wave; else refused, or with half-local reads the
                // half's own first lane.
                if self.halves
                    && !self.one_host_wave()
                    && matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                        if !inst.read(Reg::V(reg)).is_some_and(|x| self.alike.contains(&x)))
                {
                    if self.lockstep.is_none() && self.first_alone(inst) {
                        let a = s(self, 0)?;
                        return int(self, a);
                    }
                    // Mac (`exchange`): lane 0's value handed over.
                    if self.exchange_first_at(inst) {
                        let (a, zero) = (s(self, 0)?, self.s.m.i32(0));
                        if let Some(r) = self.exchanged_lane(a, zero) {
                            return int(self, r);
                        }
                    }
                    // Mac (`whole_wave`): under a narrowed EXEC, the
                    // console's first lane and its value handed over.
                    if self.x.mac.whole_wave {
                        let a = s(self, 0)?;
                        if let Some(r) = self.exchanged_first(inst, a) {
                            return int(self, r);
                        }
                    }
                    // The Mac port's hand-over (`halves`), where it comes
                    // first or nothing else answers ([`Lower::across_first`]).
                    if self.across_first() && self.across_here() {
                        let a = s(self, 0)?;
                        let r = self.first_lane_across(a)?;
                        return int(self, r);
                    }
                    self.same_half(halves::FIRST_ACROSS)?;
                }
                let a = s(self, 0)?;
                // Lanes outside EXEC here: EXEC's lowest lane (`first_lane`).
                if let Some(r) = self.exec_first_lane(inst, a) {
                    let r = self.helper_reads_own(a, r);
                    return int(self, r);
                }
                // shortcut: without console lanes, the first lane of the host
                // wave (whose waves are the driver's choice): the console's
                // where the value is the same in every lane, what the compiler
                // reads first lanes for.
                self.s.flags |= flags::WAVE_OPS;
                let r = self.s.op(
                    c,
                    "waveReadLaneFirst.i32",
                    Attr::NoUnwind,
                    self.s.t.i32,
                    118,
                    &[a],
                );
                let r = self.helper_reads_own(a, r);
                int(self, r)
            }
            _ => {
                let r = self.integer(inst, name)?;
                int(self, r)
            }
        }
    }

    /// A 64-bit source (a register pair, or a constant).
    fn src64(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        self.s.flags |= flags::INT64;
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<V, Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            let lo = l.s.m.cast(c, Cast::ZExt, lo, i64t);
            let hi = l.s.m.cast(c, Cast::ZExt, hi, i64t);
            let k32 = l.s.m.int_const(i64t, 32);
            let hi = l.s.m.bin(c, Bin::Shl, hi, k32);
            Ok(l.s.m.bin(c, Bin::Or, lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ (128..=208 | 240..=248)) => {
                let x = crate::resource::inline64(k).ok_or("a special operand")?;
                Ok(self.s.m.int_const(i64t, x as i64))
            }
            // A signed 64-bit operand sign-extends its 32-bit literal, as
            // the hardware does (LLVM's AMDGPU operand rules).
            Operand::Literal(x) if inst.name().ends_with("_i64") => {
                Ok(self.s.m.int_const(i64t, i64::from(x as i32)))
            }
            _ => {
                // Literals (of unsigned and bit operands) and the null
                // register: zero-extended.
                let x = self.operand(inst, &op)?;
                Ok(self.s.m.cast(c, Cast::ZExt, x, i64t))
            }
        }
    }

    /// Operand `k` of a 64-bit instruction as its low and high dwords (i32),
    /// as [`Self::src64`] reads it: register pairs, inline constants as
    /// 64-bit operands have them, a signed instruction's literal
    /// sign-extended, other literals and the null register zero-extended.
    pub(super) fn src64_dwords(&mut self, inst: &Inst, k: usize) -> Result<(V, V), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<(V, V), Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok((lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ (128..=208 | 240..=248)) => {
                let x = crate::resource::inline64(k).ok_or("a special operand")?;
                Ok((self.s.m.i32(x as u32), self.s.m.i32((x >> 32) as u32)))
            }
            Operand::Literal(x) if inst.name().ends_with("_i64") => {
                let hi = if (x as i32) < 0 { u32::MAX } else { 0 };
                Ok((self.s.m.i32(x), self.s.m.i32(hi)))
            }
            _ => {
                let x = self.operand(inst, &op)?;
                Ok((x, self.s.m.i32(0)))
            }
        }
    }

    /// The low and high dwords of an i64.
    pub(super) fn split64(&mut self, x: V) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, x, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, x, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        (lo, hi)
    }
}
