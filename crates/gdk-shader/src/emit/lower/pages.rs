//! Title-memory accesses that cross a 64 KiB page (`emit`, "Title memory").
//! A lookup in the page table finds the host copy that holds the page of an
//! access's first byte; the access's dwords are then read or written
//! through that copy's view at offsets from there. The page after it may be
//! another copy's (two host copies next to each other, or none there; on
//! Metal each wrap is a copy of its own, so a run of 64 KiB views mapped
//! apart is one per page): through the first copy's view those dwords are
//! past its end, where the console reaches the memory that is there. So an
//! access of more than a dword whose bytes reach the next page looks that
//! page up as well, only in the lanes where they do, and each of its dwords
//! that lies there goes through that page's copy ([`Lower::page_split`]).
//!
//! A dword lies on the next page where its first byte does: an access at an
//! address that is not a multiple of 4 is read and written in dwords from
//! there, as without the split, so only its whole dwords move. Where no
//! copy holds the next page but the first page's copy holds the access's
//! bytes (on Metal a wrap whose next page no title buffer covers), they
//! are reached through that copy, as without the split.
//!
//! What lanes that do not cross run: the lookup's page test and a branch
//! around the crossing lanes' code; for a load, a select per dword past the
//! first (and its phi); for a store, a branch to the one store it was.
//!
//! macOS port, after larp 9150c78a5 and MiniXS 4997a464 and 1b926481 (one
//! test for the whole access, a compact path for lanes that cross). On by
//! default; off with [`Mac::no_page_split`] (`MACBOX_PAGE_SPLIT=0`).

use super::*;

/// What this module keeps of a translation ([`Lower::pages`]).
#[derive(Clone, Default)]
pub(super) struct Pages {
    /// Reads of title memory that may cross onto the next page, by the
    /// handle [`Lower::memory`] gave for them.
    reads: Map<V, Read>,
    /// Writes of title memory that may cross, likewise.
    writes: Map<V, Crossing>,
    /// The read being looked up lies in one page, as its caller knows
    /// (a BVH node).
    pub(super) one_page: bool,
}

/// Where the dwords of an access that may cross lie.
#[derive(Clone, Copy)]
struct Split {
    /// The offset [`Lower::memory`] gave with the handle.
    given: V,
    /// The access crosses, in a lane that accesses.
    crosses: V,
    /// The access's first byte's offset in its 64 KiB page.
    in_page: V,
}

/// A read that may cross: each dword past its first as the lanes that
/// cross read it (a phi; undefined in the others).
#[derive(Clone)]
struct Read {
    split: Split,
    words: Vec<V>,
}

/// Where the dwords of an access that may cross go: the first page's view
/// and the next page's (its view and the access's offset in its copy; the
/// first page's where that copy is used instead, and for a write in lanes
/// that do not cross), and the properties of their handles.
#[derive(Clone, Copy)]
struct Crossing {
    split: Split,
    first: V,
    next: V,
    next_at: V,
    props: (u32, u32),
}

impl Lower<'_> {
    /// `dx.op.rawBufferLoad.f32` of the handle, index, offset, mask and
    /// alignment in `args`, in `block`. Through the handle of a read that
    /// may cross a page, each field of the result is the dword the lanes
    /// that cross read through its own page's copy ([`Module::tails`]),
    /// where the load is at a constant offset from the access's start.
    // shortcut: a load at an offset computed otherwise (a byte or half's
    // dword, which lies on the access's first page) reads as without the
    // split.
    pub(super) fn raw_buffer_load(&mut self, block: usize, args: &[V]) -> V {
        let r = self.raw_op(block, args);
        let Some(read) = self.pages.reads.get(&args[0]) else {
            return r;
        };
        let Some(first) = self.dword_from(read.split, args[1]) else {
            return r;
        };
        let fields = self.s.m.int_value(args[3]).map_or(0xF, |mask| mask as u8);
        let mut tails = [None; 4];
        for (j, field) in tails.iter_mut().enumerate() {
            let n = first + j;
            if fields >> j & 1 != 0 && n > 0 {
                *field = read.words.get(n - 1).map(|&w| (read.split.crosses, w));
            }
        }
        if tails.iter().any(Option::is_some) {
            self.s.m.tails.insert(r, tails);
        }
        r
    }

    /// What [`Lower::raw_buffer_load`] reads for dword `k` of the access
    /// through `h` whose offset [`Lower::memory`] gave as `at`, in place of
    /// the load's own dword: in the lanes that cross a page (the first
    /// value), that dword through its own page's copy (the second, f32).
    /// `None` where the load's own dword stands (dword 0, or no split).
    pub(super) fn crossing_tail(&self, h: V, at: V, k: usize) -> Option<(V, V)> {
        let read = self.pages.reads.get(&h)?;
        let first = self.dword_from(read.split, at)?;
        let n = first + k;
        if n == 0 {
            return None;
        }
        read.words.get(n - 1).map(|&w| (read.split.crosses, w))
    }

    /// `dx.op.rawBufferLoad.f32` of `args`, as [`Lower::raw_buffer_load`]
    /// without its page split: the dwords at the offset given, through
    /// the handle's own view.
    pub(super) fn raw_op(&mut self, block: usize, args: &[V]) -> V {
        self.s.op(
            block,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            args,
        )
    }

    /// `dx.op.rawBufferStore.i32` of `args` (handle, offset, index, four
    /// values, mask, alignment) in the current block. Through the handle of
    /// a write that may cross a page, the lanes that cross store each dword
    /// through its own page's copy instead. May end in a new block.
    pub(super) fn raw_buffer_store(&mut self, args: &[V]) {
        let void = self.s.t.void;
        let write = self.pages.writes.get(&args[0]).copied();
        let first = write.and_then(|w| self.dword_from(w.split, args[1]));
        let (Some(w), Some(first)) = (write, first) else {
            self.s.op(
                self.cur,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                args,
            );
            return;
        };
        let fields = self.s.m.int_value(args[7]).map_or(0xF, |mask| mask as u8);
        let (head, whole, split, join) = (
            self.cur,
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s
            .m
            .terminate(head, Term::CondBr(w.split.crosses, split, whole));
        self.s
            .op(whole, "rawBufferStore.i32", Attr::NoUnwind, void, 140, args);
        self.s.m.terminate(whole, Term::Br(join));
        self.cur = split;
        let (u, one) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(1));
        for j in (0..4).filter(|j| fields >> j & 1 != 0) {
            let (h, at) = self.crossing_dword(&w, args[0], first + j);
            let one_dword = [h, at, u, args[3 + j], u, u, u, one, args[8]];
            self.s.op(
                self.cur,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &one_dword,
            );
        }
        self.s.m.terminate(self.cur, Term::Br(join));
        self.cur = join;
    }

    /// Which dword of the access `at` is: 0 at the offset
    /// [`Lower::memory`] gave, `n` at that plus the constant `4n`.
    fn dword_from(&self, split: Split, at: V) -> Option<usize> {
        if at == split.given {
            return Some(0);
        }
        let x = self.s.m.added_constant(at, split.given)?;
        (x >= 0 && x % 4 == 0).then_some((x / 4) as usize)
    }

    /// After [`Lower::memory`]'s lookup `first` for an access of `bytes`
    /// bytes at `(hi:lo)` (in the `active` lanes): where its bytes reach
    /// the next page, that page's lookup, its mark (a write's page, or a
    /// read's that no copy holds and the first page's copy does not reach),
    /// and for a read every dword past the first through its own page's
    /// copy. Loads and stores through `first.handle` then take those
    /// ([`Lower::raw_buffer_load`], [`Lower::raw_buffer_store`]). May end
    /// in a new block.
    pub(super) fn page_split(
        &mut self,
        lo: V,
        hi: V,
        bytes: u32,
        write: bool,
        first: &MemoryEntry,
        active: Option<V>,
    ) {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (low, limit) = (k(self, 0xFFFF), k(self, 0x1_0000 - bytes));
        let in_page = self.s.m.bin(c, Bin::And, lo, low);
        // Its last byte lies on the next page.
        let mut crosses = self.s.m.cmp(c, pred::IUGT, in_page, limit);
        if let Some(active) = active {
            crosses = self.s.m.bin(c, Bin::And, crosses, active);
        }
        let split = Split {
            given: first.offset,
            crosses,
            in_page,
        };
        let guard = self.begin_guarded(Some(crosses));
        // That page's lookup: past 4 GiB or into another 256 MiB region too.
        let (last, mask) = (k(self, bytes - 1), k(self, 0xFFFF));
        let (end_lo, end_hi) = self.add64(lo, hi, last, false);
        let end_hi = self.s.m.bin(self.cur, Bin::And, end_hi, mask);
        let (entry, block, l1) = self.memory_page(end_lo, end_hi);
        let (view, start) = self.memory_pair(entry);
        let c = self.cur;
        let null = self.memory_null();
        let miss = self.s.m.cmp(c, pred::EQ, view, null);
        // A page no copy holds whose bytes the first page's copy holds as
        // well (named only where a title buffer covers it, on Metal: the
        // same wrap) is reached through that copy, as without the split.
        let dims = self
            .s
            .m
            .named_struct("dx.types.Dimensions", vec![self.s.t.i32; 4]);
        let u = self.s.m.undef(self.s.t.i32);
        let d = self.s.op(
            c,
            "getDimensions",
            Attr::ReadOnly,
            dims,
            72,
            &[first.handle, u],
        );
        let size = self.s.m.extract(c, d, 0);
        let end = k(self, bytes);
        let end = self.s.m.bin(c, Bin::Add, first.offset, end);
        let held = self.s.m.cmp(c, pred::IULE, end, size);
        let past = self.s.m.cmp(c, pred::IULE, first.offset, end);
        let held = self.s.m.bin(c, Bin::And, held, past);
        let keep = self.s.m.bin(c, Bin::And, miss, held);
        let marked = self.memory_mark_index(entry, block, l1);
        let bitmap = self.s.memory_dirty_handle();
        if write {
            // Written, or missed: the same bit.
            self.mark_memory_bit(bitmap, marked);
        } else if !self.mem_cache.drop_read_misses {
            let t = self.s.m.bool(true);
            let missed = self.s.m.bin(c, Bin::Xor, held, t);
            let missed = self.s.m.bin(c, Bin::And, miss, missed);
            let at = self.begin_guarded(Some(missed));
            self.mark_memory_bit(bitmap, marked);
            self.end_guarded(at, &[]);
        }
        let c = self.cur;
        // Through the same kind of view as the first page.
        let view = if first.props.0 & 0x1000 != 0 {
            let one = k(self, 1);
            self.s.m.bin(c, Bin::Add, view, one)
        } else {
            view
        };
        let next_at = self.s.m.bin(c, Bin::Sub, lo, start);
        let view = self.s.m.select(c, keep, first.view, view);
        let next_at = self.s.m.select(c, keep, first.offset, next_at);
        let mut w = Crossing {
            split,
            first: first.view,
            next: view,
            next_at,
            props: first.props,
        };
        if write {
            let pairs = [(view, first.view), (next_at, first.offset)];
            let [next, next_at] = self.end_guarded(guard, &pairs)[..] else {
                unreachable!("two values in, two out")
            };
            (w.next, w.next_at) = (next, next_at);
            self.pages.writes.insert(first.handle, w);
            return;
        }
        let (u, one, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(1), k(self, 4));
        let f = self.s.m.undef(self.s.t.f32);
        let mut words = Vec::new();
        for n in 1..bytes.div_ceil(4) as usize {
            let (h, at) = self.crossing_dword(&w, first.handle, n);
            let c = self.cur;
            let r = self.raw_op(c, &[h, at, u, one, al]);
            words.push((self.s.m.extract(c, r, 0), f));
        }
        let words = self.end_guarded(guard, &words);
        self.pages.reads.insert(first.handle, Read { split, words });
    }

    /// The handle and offset of dword `n` of an access that crosses (in a
    /// block only such lanes run): through the first page's copy (`handle`)
    /// where the dword's first byte lies on that page, else the next's.
    fn crossing_dword(&mut self, w: &Crossing, handle: V, n: usize) -> (V, V) {
        if n == 0 {
            return (handle, w.split.given);
        }
        let c = self.cur;
        let step = self.s.m.i32(4 * n as u32);
        let from = self.s.m.i32(0x1_0000 - 4 * n as u32);
        let next = self.s.m.cmp(c, pred::IUGE, w.split.in_page, from);
        let view = self.s.m.select(c, next, w.next, w.first);
        let base = self.s.m.select(c, next, w.next_at, w.split.given);
        let at = self.s.m.bin(c, Bin::Add, base, step);
        let h = self.s.heap_handle(c, view, false, true, w.props);
        self.s.view_index.remove(&h);
        (h, at)
    }
}
