//! Mac: title-memory page-table lookups kept for reuse ([`Lower::memory`];
//! on by default, off with `Mac::no_mem_cache`, `MACBOX_MEM_CACHE=0`).
//!
//! Each access of title memory looks its address up in the page table: a
//! level-1 dword, then the page's two-dword entry (both loads depend on
//! the one before), a heap handle for its view, and for a read a branch
//! around the atomic that marks a page no copy holds. Programs read
//! neighbouring fields of one aligned record one after another (`base |
//! 48`, `base | 52`, or an aligned base plus `64`, `76`, ...), and each
//! read walked the table again. Here a lookup is kept by its page key
//! ([`PageKey`]: equal keys, equal pages, for every value the address can
//! take), and a later access with the same key takes its view, the title
//! address its copy starts at and its handle, and needs no mark where the
//! lookup marked a miss for the same lanes already.
//!
//! Where a lookup made outside guarded code (`begin_guarded`) is reused: in
//! its IR block after it and in the IR blocks that block dominates. Made
//! inside guarded code: only there, until the guard ends. Every value it
//! reuses is checked at the end to be defined in a block that dominates
//! the block that reads it ([`Module::undominated`]); where one is not
//! (control flow made some other way), the program is translated again
//! without reuse. Equal keys mean equal pages, and a definition that
//! dominates its read is the latest one each thread made, so each thread
//! reads the entry of its own page as it was looked up there.
//!
//! shortcut: an entry the host changes while the program runs (`gdk-gpu`'s
//! Metal page table names pages in place) is seen as it was at the access
//! that looked it up, not at each later access of the page.
//!
//! macOS port, after srt54558's fork (d2d0cc5, 02d44e8, 3bbaf35).

use super::title_memory::memory_props;
use super::*;
use crate::emit::bitcode::PageKey;

/// A page-table lookup kept for reuse.
#[derive(Clone, Copy)]
struct Cached {
    /// The IR block it was made in.
    ir: usize,
    /// The pair's first view (the SRV's heap index) and the title address
    /// its copy starts at.
    view: V,
    start: V,
    /// As [`MemoryEntry`].
    entry: V,
    block: V,
    l1: V,
    miss: V,
    /// Handles made from it: SRV, UAV, globally coherent UAV; each with
    /// the heap index it names and the IR block it was made in.
    handles: [Option<(V, V, usize)>; 3],
    /// The lanes whose miss was marked: none yet, all (`Some(None)`), or
    /// those of a lane condition.
    miss_marked: Option<Option<V>>,
    /// The same for a write's mark (the page's entry, or its miss), which
    /// covers a read's miss mark too.
    write_marked: Option<Option<V>>,
}

/// A lookup made afresh for a read, which reads of the same page under
/// other keys may take (`Mac::bvh_record_lookup`, `lower::record`): the
/// address it was made for, the kind of handle and the lanes whose miss it
/// marked, the values [`Cached`] keeps, and the handle it made.
#[derive(Clone, Copy)]
pub(super) struct Record {
    pub(super) lo: V,
    pub(super) hi: V,
    pub(super) coherent: bool,
    pub(super) active: Option<V>,
    pub(super) view: V,
    pub(super) start: V,
    pub(super) entry: V,
    pub(super) block: V,
    pub(super) l1: V,
    pub(super) miss: V,
    pub(super) handle: V,
}

/// Whether marks made in lanes `made` (as [`Cached::miss_marked`]) cover
/// an access in lanes `active`: all of them, or the same lane condition.
pub(super) fn covers(made: Option<Option<V>>, active: Option<V>) -> bool {
    match made {
        Some(None) => true,
        Some(Some(g)) => active == Some(g),
        None => false,
    }
}

/// What [`Lower`] keeps of the lookups ([`Lower::mem_cache`]).
#[derive(Clone, Default)]
pub(super) struct MemCache {
    /// Lookups are kept and reused.
    pub(super) on: bool,
    /// And a write to a page a kept lookup's write marked in the same
    /// lanes marks it no more (`Mac::no_write_mark_elision` off).
    write_marks: bool,
    /// And no read marks a page no copy holds (`Mac::drop_read_miss_marks`).
    pub(super) drop_read_misses: bool,
    /// Each reachable IR block's immediate dominator.
    idom: Vec<usize>,
    /// Lookups made outside guarded code, by page key.
    entries: Map<PageKey, Vec<Cached>>,
    /// Lookups made inside each guarded region open now, innermost last.
    frames: Vec<Vec<(PageKey, Cached)>>,
    /// Reused values and the DXIL blocks that read them.
    uses: Vec<(V, usize)>,
    /// Guarded regions did not nest within IR blocks.
    unbalanced: bool,
    /// Mac (`Mac::bvh_record_lookup`): the first read's lookup made afresh
    /// in this IR block (later ones do not replace it), outside guarded code or in the innermost region
    /// open (`lower::record`); and the one of each region's outside, as it
    /// was when the region began (what was made in it is not reused past
    /// it).
    pub(super) record: Option<Record>,
    records: Vec<Option<Record>>,
    /// The lookup [`Lower::memory_lookup`] made afresh last (`None`: it
    /// reused a kept one).
    pub(super) made: Option<Record>,
}

impl MemCache {
    /// Kept and reused with `on`; write marks elided with `write_marks`
    /// too, read misses left unmarked with `drop_read_misses`.
    pub(super) fn new(on: bool, write_marks: bool, drop_read_misses: bool) -> Self {
        MemCache {
            on,
            write_marks: on && write_marks,
            drop_read_misses: on && drop_read_misses,
            ..Default::default()
        }
    }

    /// Starts a translation of IR blocks `blocks` in reverse postorder
    /// `order` (`index`: each block's place in it).
    pub(super) fn start(&mut self, blocks: &[Block], order: &[usize], index: &[usize]) {
        if self.on {
            self.idom = crate::ir::idoms(blocks, order, index);
        }
    }

    /// Whether IR block `a` dominates `b`.
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            match self.idom.get(b) {
                Some(&d) if d != usize::MAX && d != b => b = d,
                _ => return false,
            }
        }
    }

    /// An IR block's code begins: no guarded region is open.
    pub(super) fn enter_block(&mut self) {
        if !self.frames.is_empty() {
            self.unbalanced = true;
            self.frames.clear();
        }
        self.record = None;
        self.records.clear();
    }

    /// A guarded region begins.
    pub(super) fn push(&mut self) {
        if self.on {
            self.frames.push(Vec::new());
            // Made outside, defined before the region: readable in it.
            self.records.push(self.record);
        }
    }

    /// A guarded region ends: what it looked up is not reused past it.
    pub(super) fn pop(&mut self) {
        if self.on && self.frames.pop().is_none() {
            self.unbalanced = true;
        }
        if self.on {
            self.record = self.records.pop().flatten();
        }
    }

    /// The kept lookup a read of key `key` in IR block `cur_ir` would
    /// take ([`Lower::memory_lookup`]): innermost guarded region first, then
    /// outward, then the lookups of the blocks that dominate this one
    /// (latest first); with its region (`None`: none) and place there.
    fn find(&self, key: PageKey, cur_ir: usize) -> Option<(Option<usize>, usize, Cached)> {
        let depth = self.frames.len();
        let in_frame = (0..depth).rev().find_map(|f| {
            let at = self.frames[f].iter().rposition(|(k, _)| *k == key)?;
            Some((f, at))
        });
        match in_frame {
            Some((f, at)) => Some((Some(f), at, self.frames[f][at].1)),
            None => self.entries.get(&key).and_then(|list| {
                let at = list.iter().rposition(|e| self.dominates(e.ir, cur_ir))?;
                Some((None, at, list[at]))
            }),
        }
    }

    /// Whether a read of key `key` in IR block `cur_ir` takes a kept lookup.
    pub(super) fn kept(&self, key: PageKey, cur_ir: usize) -> bool {
        self.on && self.find(key, cur_ir).is_some()
    }

    /// Keeps a lookup of key `key` (`lower::record`'s merged one: its view,
    /// copy start, entry, block, level-1 index and miss, defined here), its
    /// miss marked in `active`'s lanes, no handle made: as a lookup made
    /// afresh here is kept.
    pub(super) fn keep(&mut self, key: PageKey, cur_ir: usize, active: Option<V>, values: [V; 6]) {
        let [view, start, entry, block, l1, miss] = values;
        let kept = Cached {
            ir: cur_ir,
            view,
            start,
            entry,
            block,
            l1,
            miss,
            handles: [None; 3],
            miss_marked: Some(active),
            write_marked: None,
        };
        match self.frames.last_mut() {
            Some(f) => f.push((key, kept)),
            None => self.entries.entry(key).or_default().push(kept),
        }
    }

    /// Value `v`, reused, is read in DXIL block `block` (checked at the end,
    /// [`Lower::mem_cache_sound`]).
    pub(super) fn used(&mut self, v: V, block: usize) {
        self.uses.push((v, block));
    }
}

/// The handle kind an access takes: SRV, UAV, globally coherent UAV.
fn slot(write: bool, coherent: bool) -> usize {
    if coherent { 2 } else { usize::from(write) }
}

impl Lower<'_> {
    /// [`Lower::memory`]'s lookup of `(hi:lo)` through the kept lookups:
    /// the entry, and whether a kept one made this access's mark in the
    /// lanes `active` names already (a read's miss, or with
    /// `MemCache::write_marks` a write's). `fresh`: the access needs a handle of its
    /// own (its loads or stores are split by handle, `pages`).
    pub(super) fn memory_lookup(
        &mut self,
        lo: V,
        hi: V,
        write: bool,
        coherent: bool,
        active: Option<V>,
        fresh: bool,
    ) -> (MemoryEntry, bool) {
        let key = self.s.m.memory_page_key(lo, hi);
        let cur_ir = self.cur_ir;
        let found = self.mem_cache.find(key, cur_ir);
        let k = slot(write, coherent);
        self.mem_cache.made = None;
        let Some((frame, at, mut e)) = found else {
            let (me, view, start) = self.memory_walk(lo, hi, write, coherent);
            self.mem_cache.made = Some(Record {
                lo,
                hi,
                coherent,
                active,
                view,
                start,
                entry: me.entry,
                block: me.block,
                l1: me.l1,
                miss: me.miss,
                handle: me.handle,
            });
            let mut handles = [None; 3];
            if !fresh {
                handles[k] = Some((me.view, me.handle, cur_ir));
            }
            let kept = Cached {
                ir: cur_ir,
                view,
                start,
                entry: me.entry,
                block: me.block,
                l1: me.l1,
                miss: me.miss,
                handles,
                miss_marked: Some(active),
                write_marked: write.then_some(active),
            };
            match self.mem_cache.frames.last_mut() {
                Some(f) => f.push((key, kept)),
                None => self.mem_cache.entries.entry(key).or_default().push(kept),
            }
            return (me, false);
        };
        let c = self.cur;
        for v in [e.view, e.start, e.entry, e.block, e.l1, e.miss] {
            self.mem_cache.uses.push((v, c));
        }
        let marked = if write {
            self.mem_cache.write_marks && covers(e.write_marked, active)
        } else {
            covers(e.miss_marked, active) || covers(e.write_marked, active)
        };
        // Not marked: this access marks, in `active`'s lanes.
        let mut changed = false;
        if !marked && (e.miss_marked.is_none() || active.is_none()) {
            e.miss_marked = Some(active);
            changed = true;
        }
        if write && !marked && (e.write_marked.is_none() || active.is_none()) {
            e.write_marked = Some(active);
            changed = true;
        }
        // A handle made where it dominates this block, or a new one.
        let kept = e.handles[k]
            .filter(|&(_, _, ir)| frame.is_some() || self.mem_cache.dominates(ir, cur_ir));
        let (index, handle, props) = match kept {
            Some((index, h, _)) if !fresh => {
                self.mem_cache.uses.push((h, c));
                (index, h, memory_props(write, coherent))
            }
            _ => {
                let (index, props) = self.memory_view(e.view, write, coherent);
                let h = self.s.heap_handle(self.cur, index, false, true, props);
                self.s.view_index.remove(&h);
                if !fresh {
                    e.handles[k] = Some((index, h, cur_ir));
                    changed = true;
                }
                (index, h, props)
            }
        };
        if changed {
            // Kept where it was found only if made there; otherwise kept
            // anew where this access is, so no block it does not dominate
            // sees what was made here.
            match (frame, self.mem_cache.frames.len()) {
                (Some(f), n) if f + 1 == n => self.mem_cache.frames[f][at].1 = e,
                (Some(_), _) => self
                    .mem_cache
                    .frames
                    .last_mut()
                    .expect("a region")
                    .push((key, e)),
                (None, 0) if e.ir == cur_ir => {
                    self.mem_cache.entries.get_mut(&key).expect("kept")[at] = e
                }
                (None, 0) => {
                    e.ir = cur_ir;
                    self.mem_cache.entries.get_mut(&key).expect("kept").push(e);
                }
                (None, _) => self
                    .mem_cache
                    .frames
                    .last_mut()
                    .expect("a region")
                    .push((key, e)),
            }
        }
        let offset = self.s.m.bin(self.cur, Bin::Sub, lo, e.start);
        let me = MemoryEntry {
            handle,
            offset,
            view: index,
            props,
            entry: e.entry,
            block: e.block,
            l1: e.l1,
            miss: e.miss,
        };
        (me, marked)
    }

    /// Whether every value the kept lookups gave is read only where its
    /// definition dominates, and guarded regions nested; at the end of a
    /// translation. Tests: a panic where not.
    pub(super) fn mem_cache_sound(&self) -> bool {
        if !self.mem_cache.on {
            return true;
        }
        let bad = self.s.m.undominated(self.s.entry, &self.mem_cache.uses);
        #[cfg(test)]
        assert!(
            bad.is_none() && !self.mem_cache.unbalanced,
            "a reused title-memory lookup is read where it is not defined: {bad:?}, unbalanced {}",
            self.mem_cache.unbalanced
        );
        bad.is_none() && !self.mem_cache.unbalanced
    }
}
