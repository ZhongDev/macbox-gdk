//! Global memory instructions (`global_*`, of the flat encoding).

use super::*;

/// A 32-bit float minimum by integer atomics: the DXIL operations and the
/// value with which each changes nothing. The signed integer minimum serves
/// the lanes whose value is positive, the unsigned maximum those whose value
/// is negative (IEEE order of the bits); each is a no-op in the lanes the
/// other serves.
// shortcut: a NaN in memory is in that order too, past the infinity of its
// sign: a minimum's number replaces a positive one but never a negative one,
// and a maximum's the other way round.
pub(super) const FLOAT_MIN: [(u32, u32); 2] = [(4, i32::MAX as u32), (7, 0)];
/// As [`FLOAT_MIN`], the maximum: the signed maximum, then the unsigned
/// minimum.
pub(super) const FLOAT_MAX: [(u32, u32); 2] = [(5, i32::MIN as u32), (6, u32::MAX)];

impl<'a> Lower<'a> {
    /// Whether the float bits `x` are a NaN's. As the value of a float
    /// minimum or maximum it changes nothing, as in the LDS
    /// ([`super::lds_float`]): a number wins over it.
    pub(super) fn nan_bits(&mut self, x: V) -> V {
        let (abs, inf) = (self.s.m.i32(0x7FFF_FFFF), self.s.m.i32(0x7F80_0000));
        let size = self.s.m.bin(self.cur, Bin::And, x, abs);
        self.s.m.cmp(self.cur, pred::IUGT, size, inf)
    }

    /// A global memory access (`global_*`): loads from the program's
    /// constant table, from a root view at the address the title sets, or
    /// from title memory at an address the program computes; stores and
    /// atomics through a root view.
    pub(super) fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, cache, .. } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if !name.starts_with("global_load_") {
            return self.flat_write(inst, b, i);
        }
        let coherent = cache.glc || self.device_sync;
        let rest = &name["global_load_".len()..];
        let (n, sub) = match rest {
            "dword" => (1, None),
            "dwordx2" => (2, None),
            "dwordx3" => (3, None),
            "dwordx4" => (4, None),
            "ubyte" => (1, Some((8, false))),
            "sbyte" => (1, Some((8, true))),
            "ushort" => (1, Some((16, false))),
            "sshort" => (1, Some((16, true))),
            _ => return Err(name),
        };
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        let guard = self.guard(b, i)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let c = self.cur;
        let bytes = sub.map_or(4 * n, |(width, _)| width / 8);
        // Mac (`Mac::bvh_record_lookup`): a read of more than a dword may
        // take the last lookup of its page (`lower::record`); its dwords as
        // below, four a call or one.
        if a.param == MEMORY && sub.is_none() && n > 1 && self.x.mac.bvh_record_lookup {
            let (lo, hi) = self.global_address(inst)?;
            let (wide, memory) = (self.x.mac.wide_loads, !self.x.mac.no_wide_memory);
            let per_call = if wide && memory { 4 } else { 1 };
            let t = record::TitleRead {
                lo,
                hi,
                n,
                coherent,
                active: guard,
                per_call,
            };
            let (words, _) = self.title_read(t, |l, h, off| match (wide, memory) {
                (true, true) => l.wide_memory_dwords(h, off, n),
                (true, false) => l.wide_dwords(h, off, n),
                _ => (0..n)
                    .map(|k| {
                        let c = l.cur;
                        let four = l.s.m.i32(4 * k);
                        let at = l.s.m.bin(c, Bin::Add, off, four);
                        let (u, mask, al) = (l.s.m.undef(l.s.t.i32), l.s.m.i8(1), l.s.m.i32(4));
                        let r = l.raw_buffer_load(c, &[h, at, u, mask, al]);
                        let x = l.s.m.extract(c, r, 0);
                        l.as_int(x)
                    })
                    .collect(),
            });
            for (k, x) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let (h, off) = if a.param == MEMORY {
            let (lo, hi) = self.global_address(inst)?;
            let (h, off) = self.memory(lo, hi, bytes, false, coherent, guard);
            (Some(h), off)
        } else {
            let mut off = self.s.m.i32(a.offset);
            if let Some(d) = a.dynamic {
                let d = self.i32_of(d)?;
                off = self.s.m.bin(c, Bin::Add, off, d);
            }
            if a.param == CODE {
                (None, off)
            } else {
                let src = Source::Built {
                    address: a,
                    bits: 0,
                    words: [0, 0],
                };
                let props = if coherent {
                    (11 | 0x1000 | 0x4000, 0)
                } else {
                    (11, 0)
                };
                let (h, off) =
                    self.raw_view((b, i), &src, off, bytes, props, false, coherent, guard)?;
                (Some(h), off)
            }
        };
        let c = self.cur;
        let dword = |l: &mut Self, byte: V| -> Result<V, Why> {
            match h {
                None => l.code_dword(byte),
                Some(h) => {
                    let c = l.cur;
                    let (u, mask, al) = (l.s.m.undef(l.s.t.i32), l.s.m.i8(1), l.s.m.i32(4));
                    let r = l.raw_buffer_load(c, &[h, byte, u, mask, al]);
                    let x = l.s.m.extract(c, r, 0);
                    Ok(l.as_int(x))
                }
            }
        };
        // Mac (`Mac::wide_loads`): the dwords of the load four a call; of
        // title memory also at an offset computed at run time.
        if let (None, Some(h), true) = (sub, h, n > 1 && self.x.mac.wide_loads) {
            let words = if a.param == MEMORY && !self.x.mac.no_wide_memory {
                self.wide_memory_dwords(h, off, n)
            } else {
                self.wide_dwords(h, off, n)
            };
            for (k, x) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        for k in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * k);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    dword(self, at)?
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = dword(self, at)?;
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// The 64-bit address a `global_*` instruction accesses in each lane:
    /// its SGPR pair plus its VGPR offset, or its VGPR pair, plus its
    /// immediate; the high dword cut to address bits 32-47.
    fn global_address(&mut self, inst: &Inst) -> Result<(V, V), Why> {
        const WHY: Why = "a global address";
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = inst.fields
        else {
            return Err(WHY);
        };
        let read = |l: &mut Self, r: Reg| -> Result<V, Why> {
            let v = inst.read(r).ok_or(WHY)?;
            l.i32_of(v)
        };
        let (lo, hi) = match saddr {
            Some(Operand::Scalar { code, .. }) if code != NULL => {
                let (lo, hi) = (read(self, Reg::S(code))?, read(self, Reg::S(code + 1))?);
                let x = read(self, Reg::V(reg))?;
                self.add64(lo, hi, x, false)
            }
            _ => (read(self, Reg::V(reg))?, read(self, Reg::V(reg + 1))?),
        };
        let k = self.s.m.i32(offset as i32 as u32);
        let (lo, hi) = self.add64(lo, hi, k, offset < 0);
        let mask = self.s.m.i32(0xFFFF);
        Ok((lo, self.s.m.bin(self.cur, Bin::And, hi, mask)))
    }

    /// A global store or atomic (`global_store_*`, `global_atomic_*`)
    /// through a root view at the address the title sets, or into title
    /// memory at an address the program computes.
    fn flat_write(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat {
            dst, data, cache, ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        if a.param == CODE {
            return Err("a global store into the code");
        }
        let n = match name.strip_prefix("global_store_") {
            None => 1,
            Some("dword") => 1,
            Some("dwordx2") => 2,
            Some("dwordx3") => 3,
            Some("dwordx4") => 4,
            Some(_) => return Err(name),
        };
        // DXIL atomic operations: add, and, or, xor, signed and unsigned min
        // and max, exchange; subtraction adds the negation. A float minimum
        // or maximum is two ([`FLOAT_MIN`]).
        let ops: Option<&[(u32, u32)]> = match name.strip_prefix("global_atomic_") {
            None => None,
            Some("add" | "sub") => Some(&[(0, 0)]),
            Some("and") => Some(&[(1, 0)]),
            Some("or") => Some(&[(2, 0)]),
            Some("xor") => Some(&[(3, 0)]),
            Some("smin") => Some(&[(4, 0)]),
            Some("smax") => Some(&[(5, 0)]),
            Some("umin") => Some(&[(6, 0)]),
            Some("umax") => Some(&[(7, 0)]),
            Some("swap") => Some(&[(8, 0)]),
            Some("fmin") => Some(&FLOAT_MIN),
            Some("fmax") => Some(&FLOAT_MAX),
            Some(_) => return Err(name),
        };
        if ops.is_none() && !name.starts_with("global_store_") {
            return Err(name);
        }
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let d = data.as_ref().ok_or("global store data")?;
        let vals = self.vgprs(inst, d, n)?;
        let coherent = (ops.is_none() && cache.glc) || self.device_sync;
        let coh = if coherent { 0x4000 } else { 0 };
        let (memory, root) = if a.param == MEMORY {
            (Some(self.global_address(inst)?), None)
        } else {
            let mut off = self.s.m.i32(a.offset);
            if let Some(d) = a.dynamic {
                let d = self.i32_of(d)?;
                off = self.s.m.bin(c, Bin::Add, off, d);
            }
            let src = Source::Built {
                address: a,
                bits: 0,
                words: [0, 0],
            };
            match self.root_address(&src) {
                Some((lo, hi)) => {
                    // As `raw_view`, looked up inside the guard below.
                    let (lo, hi) = self.add64(lo, hi, off, false);
                    let mask = self.s.m.i32(0xFFFF);
                    (Some((lo, self.s.m.bin(self.cur, Bin::And, hi, mask))), None)
                }
                None => {
                    let h = self.handle((b, i), &src, false, (11 | 0x1000 | coh, 0))?;
                    let off = match self.root_view_offset(&src) {
                        Some(at) => self.s.m.bin(self.cur, Bin::Add, off, at),
                        None => off,
                    };
                    (None, Some((h, off)))
                }
            }
        };
        let iu = self.s.m.undef(self.s.t.i32);
        // Title memory is looked up (and its pages marked written) only in
        // the lanes that write.
        let at = self.begin_guarded(guard);
        let (h, off) = match (memory, root) {
            (Some((lo, hi)), _) => self.memory(lo, hi, 4 * u32::from(n), true, coherent, None),
            (_, Some(r)) => r,
            _ => unreachable!(),
        };
        if name.starts_with("global_store_") {
            let mut args = vec![h, off, iu];
            args.extend(&vals);
            args.resize(3 + 4, iu);
            args.push(self.s.m.i8((1u8 << n) - 1));
            args.push(self.s.m.i32(4));
            self.raw_buffer_store(&args);
            let bytes = self.s.m.i32(4 * u32::from(n));
            self.mark_view_write(h, off, bytes, None);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let ops = ops.expect("an atomic");
        let mut x = vals[0];
        let c = self.cur;
        if name == "global_atomic_sub" {
            let zero = self.s.m.i32(0);
            x = self.s.m.bin(c, Bin::Sub, zero, x);
        }
        let negative = {
            let zero = self.s.m.i32(0);
            self.s.m.cmp(c, pred::SLT, x, zero)
        };
        let returned = match *dst {
            Some(Operand::Vector { reg, .. }) if cache.glc => Some(reg),
            _ => None,
        };
        if self.device_sync && returned.is_some() {
            self.barrier_with(self.cur, 2);
        }
        // Without the old value a NaN is written as before.
        let nan = (ops.len() == 2 && cache.glc).then(|| self.nan_bits(x));
        let mut olds = Vec::new();
        for (k, &(op, neutral)) in ops.iter().enumerate() {
            let value = if ops.len() == 1 {
                x
            } else {
                let n = self.s.m.i32(neutral);
                // The first serves positive values, the second negative ones.
                let value = if k == 0 {
                    self.s.m.select(self.cur, negative, n, x)
                } else {
                    self.s.m.select(self.cur, negative, x, n)
                };
                match nan {
                    Some(nan) => self.s.m.select(self.cur, nan, n, value),
                    None => value,
                }
            };
            let op = self.s.m.i32(op);
            let r = self.atomic_bin_op(self.cur, &[h, op, off, iu, iu, value]);
            olds.push(r);
        }
        let old = match olds[..] {
            // The old value is what the atomic that serves the lane found:
            // other lanes may write between the two.
            [positive, other] if returned.is_some() => {
                self.s.m.select(self.cur, negative, other, positive)
            }
            _ => olds[0],
        };
        if self.device_sync && returned.is_some() {
            self.barrier_with(self.cur, 2);
        }
        let bytes = self.s.m.i32(4);
        self.mark_view_write(h, off, bytes, None);
        let zero = self.s.m.i32(0);
        let r = self.end_guarded(at, &[(old, zero)])[0];
        if let Some(reg) = returned {
            self.write(inst, Reg::V(reg), r, guard);
        }
        Ok(())
    }
}
