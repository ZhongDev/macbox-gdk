//! Title memory reached through the page table, view write and read marks, and
//! raw view dwords (`emit`, "Title memory", "Write marks").

use super::*;

impl<'a> Lower<'a> {
    /// `(hi:lo) + x` with `x` zero-extended, or sign-extended when
    /// `negative` says its top bit means it.
    //
    // Mac (`mem_cache`): a constant `k` added to a `lo` with known low zeros
    // is added in two parts, the bits above that alignment with the carry,
    // then the bits below it by an `or` (they cannot carry), so offsets
    // within one aligned record share the add and so their page key; 0 is
    // no add.
    pub(super) fn add64(&mut self, lo: V, hi: V, x: V, negative: bool) -> (V, V) {
        if self.mem_cache.on
            && !negative
            && let Some(k) = self.s.m.int_value(x).map(|k| k as u32)
        {
            if k == 0 {
                return (lo, hi);
            }
            let tz = self.s.m.known_low_zeros(lo).min(16);
            let below = k & ((1u32 << tz) - 1);
            if below != 0 {
                let (lo, hi) = match k - below {
                    0 => (lo, hi),
                    above => {
                        let above = self.s.m.i32(above);
                        self.add64_with_carry(lo, hi, above, false)
                    }
                };
                let below = self.s.m.i32(below);
                return (self.s.m.bin(self.cur, Bin::Or, lo, below), hi);
            }
        }
        self.add64_with_carry(lo, hi, x, negative)
    }

    fn add64_with_carry(&mut self, lo: V, hi: V, x: V, negative: bool) -> (V, V) {
        let c = self.cur;
        let sum = self.s.m.bin(c, Bin::Add, lo, x);
        let carry = self.s.m.cmp(c, pred::IULT, sum, lo);
        let carry = self.s.m.cast(c, Cast::ZExt, carry, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::Add, hi, carry);
        let hi = if negative {
            let all = self.s.m.i32(u32::MAX);
            self.s.m.bin(c, Bin::Add, hi, all)
        } else {
            hi
        };
        (sum, hi)
    }

    /// The dword at byte `at` of raw buffer `h`.
    pub(super) fn raw_dword(&mut self, h: V, at: V) -> V {
        let c = self.cur;
        let (u, mask, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(1), self.s.m.i32(4));
        let r = self.raw_buffer_load(c, &[h, at, u, mask, al]);
        let x = self.s.m.extract(c, r, 0);
        self.as_int(x)
    }

    /// The dwords at byte `at` and `at + 4` of raw buffer `h`, in one load.
    fn raw_pair(&mut self, h: V, at: V) -> (V, V) {
        let c = self.cur;
        let u = self.s.m.undef(self.s.t.i32);
        let (mask, al) = (self.s.m.i8(3), self.s.m.i32(4));
        let r = self.raw_buffer_load(c, &[h, at, u, mask, al]);
        let (a, b) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        (self.as_int(a), self.as_int(b))
    }

    /// Whether stores and atomics through heap buffer views set write marks
    /// (module notes, "Write marks"): [`Parts::view_marks`] without
    /// [`Mac::no_write_marks`].
    pub(crate) fn write_marks(&self) -> bool {
        self.x.view_marks && !self.x.mac.no_write_marks
    }

    /// Whether image reads of texture views taken from the heap set read
    /// marks (module notes, "Read marks"): [`Parts::view_marks`] without
    /// [`Mac::no_read_marks`].
    pub(crate) fn read_marks(&self) -> bool {
        self.x.view_marks && !self.x.mac.no_read_marks
    }

    /// Marks the pages a write of `bytes` bytes at byte `x` of the unordered
    /// buffer view `h` touches, in the lanes `guard` lets through (module
    /// notes, "Write marks"): the bits of its first and last byte, set only
    /// where still clear (both read in one word when they share it, as they
    /// nearly always do). Nothing for handles that are no heap view, or
    /// without [`Parts::view_marks`].
    pub(super) fn mark_view_write(&mut self, h: V, x: V, bytes: V, guard: Option<V>) {
        if !self.write_marks() {
            return;
        }
        let Some(&index) = self.s.view_index.get(&h) else {
            return;
        };
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let table = self.s.view_marks_handle();
        let c = self.cur;
        let eight = k(self, 8);
        let at = self.s.m.bin(c, Bin::Mul, index, eight);
        let (base, phase) = self.raw_pair(table, at);
        let none = k(self, super::super::VIEW_MARK_NONE);
        let valid = self.s.m.cmp(c, pred::NE, base, none);
        let active = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let first = self.s.m.bin(c, Bin::Add, phase, x);
        let (zero, one) = (k(self, 0), k(self, 1));
        let nonempty = self.s.m.cmp(c, pred::NE, bytes, zero);
        let span = self.s.m.bin(c, Bin::Sub, bytes, one);
        let span = self.s.m.select(c, nonempty, span, zero);
        let last = self.s.m.bin(c, Bin::Add, first, span);
        let (k16, cap) = (k(self, 16), k(self, super::super::VIEW_WRITE_BITS - 1));
        let (k5, k2, k31) = (k(self, 5), k(self, 2), k(self, 31));
        // Each byte's page bit, and its bitmap dword's byte offset and mask.
        let mut bits = Vec::new();
        for byte in [first, last] {
            let page = self.s.m.bin(c, Bin::LShr, byte, k16);
            let n = self.s.m.bin(c, Bin::Add, base, page);
            let over = self.s.m.cmp(c, pred::IUGT, n, cap);
            let n = self.s.m.select(c, over, cap, n);
            let word = self.s.m.bin(c, Bin::LShr, n, k5);
            let word = self.s.m.bin(c, Bin::Shl, word, k2);
            let bit = self.s.m.bin(c, Bin::And, n, k31);
            bits.push((word, self.s.m.bin(c, Bin::Shl, one, bit)));
        }
        let [(word, first_bit), (last_word, last_bit)] = [bits[0], bits[1]];
        // In bounds for any lane (the bit is capped), so read before the
        // guard; most writes find their pages marked: a load, not an atomic.
        let bitmap = self.s.view_writes_handle();
        let old = self.raw_dword(bitmap, word);
        let together = self.s.m.cmp(c, pred::EQ, word, last_word);
        let also = self.s.m.select(c, together, last_bit, zero);
        let want = self.s.m.bin(c, Bin::Or, first_bit, also);
        let set = self.s.m.bin(c, Bin::And, old, want);
        let clear = self.s.m.cmp(c, pred::NE, set, want);
        let apart = self.s.m.cmp(c, pred::NE, word, last_word);
        let more = self.s.m.bin(c, Bin::Or, clear, apart);
        let go = self.s.m.bin(c, Bin::And, active, more);
        let outer = self.begin_guarded(Some(go));
        let iu = self.s.m.undef(self.s.t.i32);
        // Operation 2 is OR; setting a set bit again changes nothing.
        self.atomic_bin_op(self.cur, &[bitmap, k2, word, iu, iu, want]);
        // A write across two bitmap dwords: the last byte's is its own.
        let inner = self.begin_guarded(Some(apart));
        self.atomic_bin_op(self.cur, &[bitmap, k2, last_word, iu, iu, last_bit]);
        self.end_guarded(inner, &[]);
        self.end_guarded(outer, &[]);
    }

    /// The byte stride of the buffer view at heap index `index`, from the
    /// view-stride table (`t`[`VIEW_STRIDES`]).
    pub(super) fn stride_at(&mut self, index: V) -> V {
        let word = self.view_word(index);
        let bits = self.s.m.i32(VIEW_STRIDE_BITS);
        self.s.m.bin(self.cur, Bin::And, word, bits)
    }

    /// Dword `index` of the view-stride table: the stride and the format
    /// kind bits ([`VIEW_INTEGER`], [`VIEW_SIGNED`]).
    fn view_word(&mut self, index: V) -> V {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let at = self.s.m.bin(c, Bin::Mul, index, four);
        let table = self.s.root_srv_handle(VIEW_STRIDES);
        self.raw_dword(table, at)
    }

    /// Whether the typed buffer view a handle names has an integer format,
    /// and whether a signed one, from the view-stride table; `None` if the
    /// handle's heap index is not known.
    pub(super) fn integer_view(&mut self, h: V) -> Option<(V, V)> {
        let index = *self.s.view_index.get(&h)?;
        let word = self.view_word(index);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let [int, signed] = [VIEW_INTEGER, VIEW_SIGNED].map(|bit| {
            let bit = self.s.m.i32(bit);
            let x = self.s.m.bin(c, Bin::And, word, bit);
            self.s.m.cmp(c, pred::NE, x, zero)
        });
        Some((int, signed))
    }

    /// Title memory at a raw GPU address (: the unified-memory
    /// item). Every access to an address the program computes goes through
    /// here: scalar and global loads, stores and atomics, the BVH node
    /// fetch, and in a program that uses title memory its root SRVs and UAVs
    /// ([`Self::raw_view`]). `(hi:lo)` is the 64-bit address of the access's
    /// first byte (`hi` holds bits 32-47), `bytes` its size, `write` whether
    /// it stores or does atomics, `active` the lanes that access (`None`:
    /// all; the others look up but mark nothing). Returns a raw buffer handle
    /// (read-write with `write`) and the address's byte offset in it; the
    /// access's dwords follow at `+ 4k`. Memory no host copy holds is the
    /// null view: reads give 0, writes are dropped. Contract (`emit` "Title
    /// memory"): a page table in the root SRV `t0` of
    /// [`super::super::shader::MEMORY_SPACE`]; the root UAV `u0` there takes a bit
    /// per page written and per page or 256 MiB region missed. May end in a
    /// new block: callers take [`Lower::cur`] afresh.
    //
    // An access of more than a dword whose bytes reach the next 64 KiB page
    // looks that page up as well, in the lanes where they do, and its
    // dwords there go through that page's copy (`pages`): loads and stores
    // through the handle take them from there. Not with
    // `Mac::no_page_split`, nor for a BVH node (`Pages::one_page`): then
    // one lookup per access, so its bytes are taken to lie in one host copy.
    pub(crate) fn memory(
        &mut self,
        lo: V,
        hi: V,
        bytes: u32,
        write: bool,
        coherent: bool,
        active: Option<V>,
    ) -> (V, V) {
        // With lookups kept, an access whose address keeps it inside one
        // page needs no split and no second page's mark.
        let crosses = !self.mem_cache.on || self.s.m.can_cross_64k_page(lo, bytes);
        let split = bytes > 4 && !self.pages.one_page && !self.x.mac.no_page_split && crosses;
        let (e, marked) = if self.mem_cache.on {
            // An access split by handle (`pages`) takes a handle of its own.
            self.memory_lookup(lo, hi, write, coherent, active, split)
        } else {
            (self.memory_entry(lo, hi, write, coherent), false)
        };
        // Writes mark (written or missed pages), reads only misses; once a
        // kept lookup's lanes are marked, not again; reads not at all where
        // nothing reads their marks (`Mac::drop_read_miss_marks`).
        if !marked && (write || !self.mem_cache.drop_read_misses) {
            let c = self.cur;
            let marks = match (write, active) {
                (true, Some(a)) => Some(a),
                (true, None) => None,
                (false, Some(a)) => Some(self.s.m.bin(c, Bin::And, e.miss, a)),
                (false, None) => Some(e.miss),
            };
            // A miss marks its page's entry, or with no block its region's
            // level-1 index (bits 0-4095, block 0's entries, which no copy
            // has).
            let missed = self.memory_mark_index(e.entry, e.block, e.l1);
            let first = self.s.m.select(c, e.miss, missed, e.entry);
            let bitmap = self.s.memory_dirty_handle();
            if write {
                self.mark_memory_bit_if_clear(bitmap, first, marks);
            } else {
                let at = self.begin_guarded(marks);
                self.mark_memory_bit(bitmap, first);
                self.end_guarded(at, &[]);
            }
        }
        if write && bytes > 1 && !split && crosses {
            // A multi-byte write crossing a 64 KiB boundary can enter another
            // 256 MiB region or cross 4 GiB, so look up its last byte in the
            // page table rather than offsetting `e.entry`.
            let c = self.cur;
            let k = |l: &mut Self, x: u32| l.s.m.i32(x);
            let (last, k16, mask) = (k(self, bytes - 1), k(self, 16), k(self, 0xFFFF));
            let (end_lo, end_hi) = self.add64(lo, hi, last, false);
            let end_hi = self.s.m.bin(c, Bin::And, end_hi, mask);
            let a = self.s.m.bin(c, Bin::LShr, lo, k16);
            let b = self.s.m.bin(c, Bin::LShr, end_lo, k16);
            let crossed = self.s.m.cmp(c, pred::NE, a, b);
            let t = self.s.m.bool(true);
            let not_miss = self.s.m.bin(c, Bin::Xor, e.miss, t);
            let mut cross = self.s.m.bin(c, Bin::And, not_miss, crossed);
            if let Some(a) = active {
                cross = self.s.m.bin(c, Bin::And, cross, a);
            }
            let bitmap = self.s.memory_dirty_handle();
            let at = self.begin_guarded(Some(cross));
            let (entry2, block2, l1_2) = self.memory_page(end_lo, end_hi);
            let second = self.memory_mark_index(entry2, block2, l1_2);
            self.mark_memory_bit(bitmap, second);
            self.end_guarded(at, &[]);
        }
        if split {
            self.page_split(lo, hi, bytes, write, &e, active);
        }
        (e.handle, e.offset)
    }

    /// Bitmap bit for a page-table lookup: `l1` in block 0 when the 256 MiB
    /// region has no block, otherwise `entry`.
    pub(super) fn memory_mark_index(&mut self, entry: V, block: V, l1: V) -> V {
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let empty = self.s.m.cmp(c, pred::EQ, block, zero);
        self.s.m.select(c, empty, l1, entry)
    }

    /// Sets bit `n` in the title-memory dirty bitmap `bitmap`.
    pub(super) fn mark_memory_bit(&mut self, bitmap: V, n: V) {
        let c = self.cur;
        let k2 = self.s.m.i32(2);
        let iu = self.s.m.undef(self.s.t.i32);
        let (word, bit) = self.memory_bit(n);
        // Operation 2 is OR.
        self.atomic_bin_op(c, &[bitmap, k2, word, iu, iu, bit]);
    }

    /// Sets bit `n` in `bitmap` in the lanes `guard` lets through (`None`:
    /// all), with an atomic only where a load finds it clear: most stores
    /// find their page marked. A lane that reads a stale 0 only ORs again.
    fn mark_memory_bit_if_clear(&mut self, bitmap: V, n: V, guard: Option<V>) {
        let c = self.cur;
        let (k2, zero) = (self.s.m.i32(2), self.s.m.i32(0));
        let (word, bit) = self.memory_bit(n);
        // Read in every lane: out of the bitmap reads 0, an index the
        // atomic then drops.
        let old = self.raw_dword(bitmap, word);
        let set = self.s.m.bin(c, Bin::And, old, bit);
        let mut clear = self.s.m.cmp(c, pred::EQ, set, zero);
        if let Some(g) = guard {
            clear = self.s.m.bin(c, Bin::And, clear, g);
        }
        let at = self.begin_guarded(Some(clear));
        let iu = self.s.m.undef(self.s.t.i32);
        self.atomic_bin_op(self.cur, &[bitmap, k2, word, iu, iu, bit]);
        self.end_guarded(at, &[]);
    }

    /// The byte offset of the bitmap dword holding bit `n`, and the bit's
    /// mask in it.
    fn memory_bit(&mut self, n: V) -> (V, V) {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (k5, k31, k2, one) = (k(self, 5), k(self, 31), k(self, 2), k(self, 1));
        let word = self.s.m.bin(c, Bin::LShr, n, k5);
        let word = self.s.m.bin(c, Bin::Shl, word, k2);
        let bit = self.s.m.bin(c, Bin::And, n, k31);
        (word, self.s.m.bin(c, Bin::Shl, one, bit))
    }

    /// The level-2 page-table index, block, and level-1 index of title
    /// address `(hi:lo)` (`block == 0` when the 256 MiB region has no block).
    pub(super) fn memory_page(&mut self, lo: V, hi: V) -> (V, V, V) {
        let c = self.cur;
        let map = self.s.memory_handle();
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        // Level 1: (hi:lo) >> 28, 4096 entries for 40-bit addresses.
        let (k4, k28, k256) = (k(self, 4), k(self, 28), k(self, 256));
        let top = self.s.m.bin(c, Bin::Shl, hi, k4);
        let low = self.s.m.bin(c, Bin::LShr, lo, k28);
        let l1 = self.s.m.bin(c, Bin::Or, top, low);
        let inside = self.s.m.cmp(c, pred::IULT, hi, k256);
        let zero = k(self, 0);
        let l1 = self.s.m.select(c, inside, l1, zero);
        let two = k(self, 2);
        let at = self.s.m.bin(c, Bin::Shl, l1, two);
        let block = self.raw_dword(map, at);
        let block = self.s.m.select(c, inside, block, zero);
        // Level 2: block b holds 4096 entries of two dwords after level 1.
        let (k16, k12, mask) = (k(self, 16), k(self, 12), k(self, 0xFFF));
        let page = self.s.m.bin(c, Bin::LShr, lo, k16);
        let page = self.s.m.bin(c, Bin::And, page, mask);
        let entry = self.s.m.bin(c, Bin::Shl, block, k12);
        let entry = self.s.m.bin(c, Bin::Or, entry, page);
        (entry, block, l1)
    }

    /// [`Self::memory`]'s lookup in the page table.
    fn memory_entry(&mut self, lo: V, hi: V, write: bool, coherent: bool) -> MemoryEntry {
        self.memory_walk(lo, hi, write, coherent).0
    }

    /// [`Self::memory_entry`], with the pair's first view and the title
    /// address its copy starts at (what `mem_cache` keeps).
    pub(super) fn memory_walk(
        &mut self,
        lo: V,
        hi: V,
        write: bool,
        coherent: bool,
    ) -> (MemoryEntry, V, V) {
        let (entry, block, l1) = self.memory_page(lo, hi);
        let (pair, start) = self.memory_pair(entry);
        let c = self.cur;
        let null = self.memory_null();
        let miss = self.s.m.cmp(c, pred::EQ, pair, null);
        let (view, props) = self.memory_view(pair, write, coherent);
        let handle = self.s.heap_handle(c, view, false, true, props);
        // Pages written here are marked in the page table's bitmap.
        self.s.view_index.remove(&handle);
        let e = MemoryEntry {
            handle,
            offset: self.s.m.bin(c, Bin::Sub, lo, start),
            view,
            props,
            entry,
            block,
            l1,
            miss,
        };
        (e, pair, start)
    }

    /// The two dwords of page-table entry `entry`, in one load: the view of
    /// the copy holding the page, then the title address it starts at.
    pub(super) fn memory_pair(&mut self, entry: V) -> (V, V) {
        let c = self.cur;
        let map = self.s.memory_handle();
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (k3, first) = (k(self, 3), k(self, 4096 * 4));
        let at = self.s.m.bin(c, Bin::Shl, entry, k3);
        let at = self.s.m.bin(c, Bin::Add, at, first);
        let (u, mask, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(3), k(self, 4));
        let r = self.raw_buffer_load(c, &[map, at, u, mask, al]);
        let [view, start] = [0, 1].map(|j| {
            let x = self.s.m.extract(c, r, j);
            self.as_int(x)
        });
        (view, start)
    }

    /// The heap index and properties of the handle through which an access
    /// reaches the copy whose pair starts at `view`.
    pub(super) fn memory_view(&mut self, view: V, write: bool, coherent: bool) -> (V, (u32, u32)) {
        // Views come in pairs: the raw SRV, then the raw UAV of one copy.
        if write || coherent {
            let one = self.s.m.i32(1);
            (
                self.s.m.bin(self.cur, Bin::Add, view, one),
                memory_props(write, coherent),
            )
        } else {
            (view, memory_props(write, coherent))
        }
    }

    /// Block 0's first entry in the page table, the null pair's view: no
    /// copy holds a page whose entry names it. The same for every access,
    /// so read once, in the entry block.
    pub(super) fn memory_null(&mut self) -> V {
        if let Some(null) = self.memory_null {
            return null;
        }
        let map = self.s.memory_handle();
        let b = self.s.entry;
        let u = self.s.m.undef(self.s.t.i32);
        let (mask, al, first) = (self.s.m.i8(1), self.s.m.i32(4), self.s.m.i32(4096 * 4));
        let r = self.raw_buffer_load(b, &[map, first, u, mask, al]);
        let x = self.s.m.extract(b, r, 0);
        let null = self.s.m.cast(b, Cast::Bitcast, x, self.s.t.i32);
        self.memory_null = Some(null);
        null
    }
}

/// The properties of the handle through which a title-memory access
/// reaches its copy: the raw SRV, or for a write or a globally coherent
/// read the raw UAV, with `IsGloballyCoherent` (`0x4000`) for the latter so
/// it bypasses non-coherent per-core read caches.
pub(super) fn memory_props(write: bool, coherent: bool) -> (u32, u32) {
    match (write, coherent) {
        (_, true) => (11 | 0x1000 | 0x4000, 0),
        (true, false) => (11 | 0x1000, 0),
        (false, false) => (11, 0),
    }
}
