//! Mac: one page-table lookup shared by the reads of a record whose
//! addresses differ in ways the page keys cannot see (`Mac::bvh_record_lookup`,
//! `emit::Options::bvh_record_lookup`, on in the Mac
//! runtime unless `MACBOX_BVH_RECORD_LOOKUP=0`).
//!
//! Kept lookups (`lower::mem_cache`) serve a later read only where its
//! address has the same page key: the same base with an offset that keeps
//! its page, as the module can prove. Programs read a record's fields at
//! a base whose alignment the module does not know (an instance node's
//! fields at `+48`, `+64`, `+80`, `+96` of a pointer built from loaded
//! words, a ray's two halves at `+0` and `+16`): each such read walks the
//! page table again, though nearly always in the page just looked up.
//!
//! Here a read of more than a dword whose key no kept lookup has
//! ([`Lower::title_read`]: `global_load_dwordx2` to `x4`,
//! `s_load_dwordx2` to `x16`, a BVH node from title memory) takes the
//! first lookup made afresh for such a read in its IR block ([`Record`],
//! with the handle that read made: outside guarded code, or in the guarded
//! region it is in; lookups made later, in the fallback below, do not
//! replace it, so a block whose first such read is in another page than
//! the ones after it gains nothing), in the lanes where
//!
//! * its first byte lies in the same 64 KiB page: bits 16-31 of the low
//!   address dword the same (`(lo ^ lo0) < 2^16`) and the same high dword
//!   (`hi == hi0`, both cut to 16 bits as the lookup takes them), so the
//!   same level-1 index and page entry, the same view and the same copy
//!   start: the dwords' offset is `lo - start` in either;
//! * its last byte lies in that page too (`(lo & 0xFFFF) <= 2^16 - bytes`):
//!   no dword is the next page's (`lower::pages`), whose copy may differ;
//! * and its offset does not wrap past 2^32 (`lo - start <= 2^32 -
//!   bytes`): where it would, the dwords are read a call each
//!   (`wide_memory_dwords`), and reach other bytes.
//!
//! There it reads through the lookup's handle at that offset, the call or
//! calls the read makes through its own lookup: the same view, the same
//! offset, the same mask, so the same dwords, bounds-checked or not, a miss
//! (the null view) as well. The other lanes look up as before, in a branch
//! of their own, and the two lookups' values (view, copy start, entry,
//! block, level-1 index, miss) meet in phis: in every lane the lookup of
//! the read's own page, kept for its key (`mem_cache`), with no handle.
//! The record stays the lookup made afresh, whose handle later reads of
//! its page take as well (a record's fields at `+48` to `+96`: one lookup,
//! one handle). A miss's mark is unchanged: the other lanes mark as before, and
//! the record's lanes only where its own mark covered the read's lanes
//! (`mem_cache::covers`), or where reads mark nothing
//! (`Mac::drop_read_miss_marks`).
//!
//! The record is reset at each IR block, and a region's records are not
//! reused past it (`MemCache::push`, `pop`); every value it gives is checked
//! to dominate its reads, as kept lookups are. Not with `Mac::no_mem_cache`
//! (nor in paired translations, which keep no lookups).
//!
//! shortcut: as with kept lookups, an entry the host changes while the
//! program runs is seen as it was at the lookup reused.

use super::mem_cache::covers;
use super::*;

/// A title-memory read of `n` dwords (`n > 1`) at `(hi:lo)` (`coherent`, in
/// the lanes `active`; `None`: all), read `per_call` (4 or 1) dwords a
/// `rawBufferLoad` call, at its offset plus 16 (or 4) a call.
#[derive(Clone, Copy)]
pub(super) struct TitleRead {
    pub(super) lo: V,
    pub(super) hi: V,
    pub(super) n: u32,
    pub(super) coherent: bool,
    pub(super) active: Option<V>,
    pub(super) per_call: u32,
}

/// The lookup a read leaves ([`Lower::title_read`]).
pub(super) enum Served {
    /// One lookup read it in every lane: its handle and the read's offset.
    One(V, V),
    /// The record served some lanes: the view (the pair's first) and copy
    /// start of the read's page in every lane, no handle made.
    Merged(V, V),
}

impl Lower<'_> {
    /// A title-memory read `t` whose dwords `read` takes from the handle and
    /// offset [`Lower::memory`] gives: its dwords, and the lookup it leaves.
    pub(super) fn title_read(
        &mut self,
        t: TitleRead,
        read: impl FnOnce(&mut Self, V, V) -> Vec<V>,
    ) -> (Vec<V>, Served) {
        let TitleRead {
            lo,
            hi,
            n,
            coherent,
            active,
            per_call,
        } = t;
        let bytes = 4 * n;
        if !self.x.mac.bvh_record_lookup || !self.mem_cache.on || n < 2 {
            let (h, off) = self.memory(lo, hi, bytes, false, coherent, active);
            return (read(self, h, off), Served::One(h, off));
        }
        let key = self.s.m.memory_page_key(lo, hi);
        let kept = self.mem_cache.kept(key, self.cur_ir);
        let drop = self.mem_cache.drop_read_misses;
        let record = self.mem_cache.record.filter(|r| {
            !kept && r.coherent == coherent && (drop || covers(Some(r.active), active))
        });
        let Some(r) = record else {
            // A kept lookup (free), or none to try: as without the switch.
            let (h, off) = self.memory(lo, hi, bytes, false, coherent, active);
            if let Some(made) = self.mem_cache.made.take() {
                self.mem_cache.record = Some(made);
            }
            return (read(self, h, off), Served::One(h, off));
        };
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        // Its page and the record's (bits 16-31 and the high dword), its
        // last byte in that page, and its offset there not wrapping.
        let x = self.s.m.bin(c, Bin::Xor, lo, r.lo);
        let page = k(self, 0x1_0000);
        let same = self.s.m.cmp(c, pred::IULT, x, page);
        let high = self.s.m.cmp(c, pred::EQ, hi, r.hi);
        let (low, last) = (k(self, 0xFFFF), k(self, 0x1_0000 - bytes));
        let in_page = self.s.m.bin(c, Bin::And, lo, low);
        let inside = self.s.m.cmp(c, pred::IULE, in_page, last);
        let off = self.s.m.bin(c, Bin::Sub, lo, r.start);
        let limit = k(self, 0u32.wrapping_sub(bytes));
        let fits = self.s.m.cmp(c, pred::IULE, off, limit);
        let ok = self.s.m.bin(c, Bin::And, same, high);
        let ok = self.s.m.bin(c, Bin::And, ok, inside);
        let ok = self.s.m.bin(c, Bin::And, ok, fits);
        let h = r.handle;
        for v in [r.lo, r.hi, r.start, h] {
            self.mem_cache.used(v, c);
        }
        // The other lanes read the copy's first bytes, which it holds;
        // their words are not taken.
        let zero = k(self, 0);
        let at = self.s.m.select(c, ok, off, zero);
        let reused = self.record_dwords(h, at, n, per_call);
        let t = self.s.m.bool(true);
        let other = self.s.m.bin(c, Bin::Xor, ok, t);
        let region = self.begin_guarded(Some(other));
        let (own_h, own_off) = self.memory(lo, hi, bytes, false, coherent, active);
        let made = self
            .mem_cache
            .made
            .take()
            .expect("no kept lookup: one made afresh");
        let own = read(self, own_h, own_off);
        let mut pairs: Vec<(V, V)> = own.into_iter().zip(reused).collect();
        pairs.extend([
            (made.view, r.view),
            (made.start, r.start),
            (made.entry, r.entry),
            (made.block, r.block),
            (made.l1, r.l1),
            (made.miss, r.miss),
        ]);
        for v in [r.view, r.entry, r.block, r.l1, r.miss] {
            self.mem_cache.used(v, c);
        }
        let mut out = self.end_guarded(region, &pairs);
        let merged: [V; 6] = out
            .split_off(n as usize)
            .try_into()
            .expect("six lookup values");
        // This read's page in every lane: kept for its key (the record
        // stays the lookup made afresh, with its handle).
        self.mem_cache.keep(key, self.cur_ir, active, merged);
        let [view, start, ..] = merged;
        (out, Served::Merged(view, start))
    }

    /// `n` dwords from byte `at` of `h`, `per_call` a call at `at` plus 16
    /// (or 4) a call, as the read's own path reads them in lanes whose
    /// offset does not wrap; not through a page split's dwords
    /// (`lower::pages`: no such lane crosses).
    fn record_dwords(&mut self, h: V, at: V, n: u32, per_call: u32) -> Vec<V> {
        let c = self.cur;
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut words = Vec::with_capacity(n as usize);
        for first in (0..n).step_by(per_call as usize) {
            let m = (n - first).min(per_call);
            let a = if first == 0 {
                at
            } else {
                let o = self.s.m.i32(4 * first);
                self.s.m.bin(c, Bin::Add, at, o)
            };
            let mask = self.s.m.i8((1u8 << m) - 1);
            let r = self.raw_op(c, &[h, a, u, mask, al]);
            for j in 0..m {
                let x = self.s.m.extract(c, r, j);
                words.push(self.as_int(x));
            }
        }
        words
    }
}
