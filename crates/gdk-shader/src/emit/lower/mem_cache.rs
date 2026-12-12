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

/// Whether marks made in lanes `made` (as [`Cached::miss_marked`]) cover
/// an access in lanes `active`: all of them, or the same lane condition.
fn covers(made: Option<Option<V>>, active: Option<V>) -> bool {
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
    }

    /// A guarded region begins.
    pub(super) fn push(&mut self) {
        if self.on {
            self.frames.push(Vec::new());
        }
    }

    /// A guarded region ends: what it looked up is not reused past it.
    pub(super) fn pop(&mut self) {
        if self.on && self.frames.pop().is_none() {
            self.unbalanced = true;
        }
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
        let depth = self.mem_cache.frames.len();
        let cur_ir = self.cur_ir;
        // Innermost guarded region first, then outward, then the lookups
        // of the blocks that dominate this one (latest first).
        let in_frame = (0..depth).rev().find_map(|f| {
            let at = self.mem_cache.frames[f]
                .iter()
                .rposition(|(k, _)| *k == key)?;
            Some((f, at))
        });
        let found = match in_frame {
            Some((f, at)) => Some((Some(f), at, self.mem_cache.frames[f][at].1)),
            None => self.mem_cache.entries.get(&key).and_then(|list| {
                let at = list
                    .iter()
                    .rposition(|e| self.mem_cache.dominates(e.ir, cur_ir))?;
                Some((None, at, list[at]))
            }),
        };
        let k = slot(write, coherent);
        let Some((frame, at, mut e)) = found else {
            let (me, view, start) = self.memory_walk(lo, hi, write, coherent);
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
