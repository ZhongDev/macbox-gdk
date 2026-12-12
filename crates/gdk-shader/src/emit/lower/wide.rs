//! Mac (`Mac::wide_loads`, `emit::Options::wide_loads`): the dwords of one
//! console load read four a `rawBufferLoad` call, after 64bitMango 759c4d6b
//! and upstream/upstream port c36971b2. In a file of its own so that
//! `lower.rs` stays under the asset policy's file size limit.

use super::Lower;
use crate::emit::bitcode::{Bin, Term, V, pred};

impl Lower<'_> {
    /// Mac (`Mac::wide_loads`, after 64bitMango 759c4d6b and
    /// upstream/upstream port c36971b2): `count` dwords from byte `addr` on
    /// of the raw view `h`, as integers, read in the current block by one
    /// call for every four of them. They are the dwords of ONE console
    /// load, which the console reads as one: the same bytes a call a dword
    /// reads. Loads of different console instructions are never joined:
    /// their offsets are computed in 32-bit registers, and `x - 4` and `x`
    /// at `x = 0` are one dword out of the view and its first one, where
    /// one call from `x - 4` on would read both out of it. The console
    /// answers each dword past the view's end with zero; so does the host
    /// for a call that reaches past it, dword by dword ([`Mac::wide_loads`]).
    ///
    /// A call a dword reads dword `k` at `addr + 4k`, wrapping at 32 bits;
    /// what one call for four does past 32 bits is up to the host. So each
    /// group of four is one call only where its offset, `addr + 4 * first`
    /// as the per-dword reads add it, is a constant whose bytes all lie
    /// below 2^32; anywhere else (an offset computed at run time, or one
    /// that wraps) its dwords are read a call each, as without the switch.
    pub(super) fn wide_dwords(&mut self, h: V, addr: V, count: u32) -> Vec<V> {
        let c = self.cur;
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let base = self.s.m.int_value(addr).map(|x| x as u32);
        let mut out = Vec::with_capacity(count as usize);
        let mut read = |l: &mut Self, a: V, n: u32| {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.raw_buffer_load(c, &[h, a, u, mask, al]);
            for k in 0..n {
                let x = l.s.m.extract(c, r, k);
                out.push(l.as_int(x));
            }
        };
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let start = base.map(|b| b.wrapping_add(4 * first));
            if start.is_some_and(|s| u64::from(s) + u64::from(4 * n) <= 1 << 32) {
                let a = match first {
                    0 => addr,
                    _ => {
                        let off = self.s.m.i32(4 * first);
                        self.s.m.bin(c, Bin::Add, addr, off)
                    }
                };
                read(self, a, n);
                continue;
            }
            for k in first..first + n {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                read(self, a, 1);
            }
        }
        out
    }

    /// Title memory ([`Lower::memory`]): `count` dwords of ONE console load
    /// (`global_load_dwordx2` to `x4`, `s_load_dwordx2` to `x16`) from byte
    /// `addr` of the host copy `h`, read four a call where `addr` is
    /// computed at run time too, as the BVH node fetch reads them
    /// (`bvh::raw_dwords`). The offset is the address less its copy's
    /// start, below 4 GiB for an access the copy holds, so the per-dword
    /// offsets never wrap and a call for four reads the bytes four calls
    /// read. Where they would wrap (an access that starts before its
    /// copy's start, on the page that copy took: `addr + 4 * count` past
    /// 2^32), the lanes read a dword a call as before, in a block of their
    /// own. Dwords on the next 64 KiB page still come through that page's
    /// copy ([`Lower::raw_buffer_load`], `lower::pages`): each call's offset
    /// is the access's plus a constant. Not with `Mac::no_wide_memory`.
    pub(super) fn wide_memory_dwords(&mut self, h: V, addr: V, count: u32) -> Vec<V> {
        let head = self.cur;
        let limit = self.s.m.i32(0u32.wrapping_sub(4 * count));
        let fits = self.s.m.cmp(head, pred::IULE, addr, limit);
        let (wide, narrow, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(head, Term::CondBr(fits, wide, narrow));
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut arms = Vec::new();
        for (block, per_call) in [(wide, 4), (narrow, 1)] {
            self.cur = block;
            let mut words = Vec::with_capacity(count as usize);
            for first in (0..count).step_by(per_call) {
                let n = (count - first).min(per_call as u32);
                let c = self.cur;
                // The first dword at the access's offset, as the split
                // takes it (`pages`); the others at it plus a constant.
                let a = if first == 0 && per_call == 4 {
                    addr
                } else {
                    let off = self.s.m.i32(4 * first);
                    self.s.m.bin(c, Bin::Add, addr, off)
                };
                let mask = self.s.m.i8((1u8 << n) - 1);
                let r = self.raw_buffer_load(c, &[h, a, u, mask, al]);
                for k in 0..n {
                    let x = self.s.m.extract(c, r, k);
                    words.push(self.as_int(x));
                }
            }
            self.s.m.terminate(self.cur, Term::Br(join));
            arms.push((self.cur, words));
        }
        self.cur = join;
        let i32t = self.s.t.i32;
        (0..count as usize)
            .map(|k| {
                let phi = self.s.m.phi(join, i32t);
                let args = arms.iter().map(|(b, w)| (w[k], *b)).collect();
                self.s.m.set_phi(phi, args);
                phi
            })
            .collect()
    }
}
