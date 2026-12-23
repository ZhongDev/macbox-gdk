//! mac: the title-memory page table on Metal (`MACBOX_GPU=metal`), to the
//! contract of `gdk_shader::emit` ("Title memory"): per 64 KiB page
//! below 2^40, the resource-heap index of a pair of raw views (SRV, then
//! UAV) of the memory holding the page, and the low dword of that memory's
//! title address; level 1 names a block of pages per 256 MiB region.
//!
//! On Metal the memory holding a page is title memory itself, through its
//! wrap (`super::memory`): the GPU reads and writes it with no copy, so
//! nothing is brought up to date before a submission or copied back after
//! one; the written-pages bitmap shaders mark ([`bitmap`], both pages of a
//! write that crosses one) only tells tracked textures and heaps over those
//! pages to refresh ([`drain_bitmap`]). Each wrap has an id; each view
//! heap's twin keeps a pair of entries per id after the title's slots
//! (`first + 2 id`, both the wrap's GPU address and length) and the null
//! pair after them, and has a table ([`Table`]) naming them. Which wrap
//! holds each page changes as wraps come and go ([`added`], [`unmap`],
//! under the wraps' lock), and every table is written in place then. GPU
//! work in flight can read an entry as it changes (a page named at its
//! first use, or passed to a wrap that holds more of it), so each is
//! written in one 8-byte store. A pair outlives its wrap until its id is
//! freed ([`free_ids`], once no work in flight may index it): work already
//! committed bakes pair indices into its root views, and keeps reading the
//! memory it was recorded against.
//!
//! A page is named only where a title buffer draws and dispatches use
//! covers it (one with a view in a heap, a root view, a root address read
//! as user data), or a window made for such an address outside buffers
//! ([`name_holding`]): the memory the D3D12 path makes copies of
//! (`crate::shadow`, on first use). A pointer walk reads this table, so a
//! page left unnamed reads as zero. The default window is 4 MiB;
//! `MACBOX_ROOT_VIEW_MB` above 16 names the same span a root view would
//! cover. Other memory reads 0 and takes no writes, as there. Naming whole
//! commits, then every buffer, would let shaders following stale or garbage
//! pointers overwrite the title's own data.
//!
//! shortcut: a page two wraps share is the one's that holds more of it, as
//! with the D3D12 path's copies; the other's part reads as missing.
//! shortcut: a named page is named whole and its view is its wrap's: a
//! buffer's 64 KiB pages are reachable, not just its bytes.
//! shortcut: at most [`IDS`] wraps and `CAPACITY` 256 MiB regions are
//! named; past that, memory reads as missing.

use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use gdk_formats::pagetable::{BLOCK, CAPACITY, LEVEL1};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::Handle;
use crate::descriptor::metal::Entry;

/// Wraps a table can name.
pub(crate) const IDS: u32 = 1 << 18;
/// Entries a view heap's twin keeps after the title's slots: a pair per
/// id, then the null pair.
pub(crate) const PAIR_ENTRIES: u32 = 2 * IDS + 2;
/// A table's dwords: level 1, then the null block and `CAPACITY` more, two
/// dwords an entry.
const TABLE_DWORDS: usize = LEVEL1 + (CAPACITY + 1) * BLOCK * 2;
/// The written-pages bitmap: a bit per entry of every block.
const BITMAP_BYTES: usize = ((CAPACITY + 1) * BLOCK / 8).next_multiple_of(1 << 16);
const PAGE_SHIFT: u32 = 16;
const TOP: u64 = 1 << 40;

/// Memory of ours the GPU reads: committed, zeroed, wrapped.
pub(crate) struct Ours {
    pub(crate) at: *mut u8,
    handle: Handle,
    pub(crate) gpu: u64,
}

// SAFETY: plain memory of ours and a retained Metal object.
unsafe impl Send for Ours {}
// SAFETY: as above.
unsafe impl Sync for Ours {}

impl Ours {
    /// The wrap's handle.
    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    pub(crate) fn new(bytes: usize) -> Option<Ours> {
        let m = super::metal()?;
        // SAFETY: a fresh, zeroed allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        match m.wrap(at, bytes) {
            Some(w) => Some(Ours { at, handle: w.handle, gpu: w.gpu }),
            None => {
                // SAFETY: ours, unused.
                unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
                None
            }
        }
    }
}

impl Drop for Ours {
    // The GPU may still read it: released and freed frames on.
    fn drop(&mut self) {
        super::memory::bury(self.handle);
        super::memory::bury_memory(self.at);
    }
}

/// A view heap twin's page table: its dwords, and where the twin's pairs
/// start among its entries.
pub(crate) struct Table {
    dwords: Ours,
    entries: *mut Entry,
    first: u32,
}

// SAFETY: plain memory, written only under [`OWNERS`]' lock; the entries
// outlive the table's registration ([`forget`]).
unsafe impl Send for Table {}
// SAFETY: as above.
unsafe impl Sync for Table {}

/// The heap index of wrap `id`'s pair (its raw SRV; the UAV is next) in a
/// view heap twin whose pairs start at `first`, else of its null pair.
pub(crate) fn pair_index_of(first: u32, id: Option<u32>) -> u32 {
    match id {
        Some(id) if id < IDS => first + 2 * id,
        _ => first + 2 * IDS,
    }
}

impl Table {
    /// Where this table's pairs start in its view heap twin.
    pub(crate) fn first(&self) -> u32 {
        self.first
    }

    /// The table's GPU address (the root SRV `t0` in the memory space).
    pub(crate) fn gpu(&self) -> u64 {
        self.dwords.gpu
    }

    /// The heap index of wrap `id`'s pair (its raw SRV; the UAV is next),
    /// or of the null pair, which reads 0 and takes no writes.
    pub(crate) fn pair_index(&self, id: Option<u32>) -> u32 {
        pair_index_of(self.first, id)
    }

    fn null(&self) -> u32 {
        self.first + 2 * IDS
    }

    fn set(&self, at: usize, value: u32) {
        debug_assert!(at < TABLE_DWORDS);
        // SAFETY: inside the table.
        unsafe { self.dwords.at.cast::<u32>().add(at).write_volatile(value) };
    }

    /// Entry `entry` (block × BLOCK + page) names wrap `id` at title
    /// address `va`, or nothing. One store: read half changed, the new
    /// wrap's view would be used with the old one's address.
    fn name(&self, entry: usize, owner: Option<(u32, u64)>) {
        let (index, low) = owner.map_or((self.null(), 0), |(id, va)| (self.first + 2 * id, va as u32));
        debug_assert!(LEVEL1 + 2 * entry + 1 < TABLE_DWORDS);
        const { assert!(LEVEL1.is_multiple_of(2)) };
        // SAFETY: inside the table, which starts on a 64 KiB boundary, so
        // with an even `LEVEL1` each entry is 8-byte aligned.
        let word = unsafe { &*self.dwords.at.cast::<AtomicU64>().add(LEVEL1 / 2 + entry) };
        word.store(u64::from(index) | u64::from(low) << 32, Ordering::Release);
    }

    /// Id `id`'s pair: `len` bytes at GPU address `gpu` (0: null).
    fn pair(&self, id: u32, gpu: u64, len: u64) {
        let view = crate::descriptor::metal::stand_in_default();
        let e = if gpu == 0 {
            Entry { gpu: 0, view, metadata: 0 }
        } else {
            Entry { gpu, view, metadata: len.min(u64::from(u32::MAX)) }
        };
        // SAFETY: the twin keeps PAIR_ENTRIES entries from `first`.
        unsafe {
            crate::descriptor::metal::write_entry(self.entries.add((self.first + 2 * id) as usize), e);
            crate::descriptor::metal::write_entry(self.entries.add((self.first + 2 * id + 1) as usize), e);
        }
    }
}

/// A wrap the tables name.
#[derive(Clone, Copy)]
struct Named {
    va: u64,
    gpu: u64,
    len: u64,
    /// True once at least one page owned by this wrap was exposed in a page table.
    exposed: bool,
}

/// One block's pages past the null block: who holds each, and how many
/// buffers and windows cover it.
struct Block {
    /// 0 none, else (wrap id + 1) | the bytes of the page it holds << 32.
    owner: Box<[u64]>,
    covered: Box<[u32]>,
}

/// Which wrap holds each page, the same for every table.
struct Owners {
    /// The block of each 256 MiB region (0: none).
    level1: Vec<u32>,
    blocks: Vec<Block>,
    /// Windows made for root addresses outside buffers, by start.
    windows: std::collections::BTreeSet<u64>,
    /// Title buffers named, by (start, length).
    named: std::collections::BTreeSet<(u64, u64)>,
    /// Wraps by id, and the ids free (FIFO so a freshly unmapped id is not
    /// reused immediately).
    ids: Vec<Option<Named>>,
    free: std::collections::VecDeque<u32>,
    tables: Vec<Weak<Table>>,
}

/// Lock-free reverse map from 1-based block index to 256 MiB region index,
/// so [`drain_bitmap`] can convert set bits to title addresses without locking
/// [`OWNERS`].
static BLOCK_REGION: [AtomicU16; CAPACITY + 1] = [const { AtomicU16::new(0) }; CAPACITY + 1];
static BLOCK_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Lock-free 2 MiB bitset of covered 64 KiB pages below `TOP` (`1 << 24` pages),
/// updated under [`OWNERS`] in `Owners::cover` so `name_holding` skips locking
/// `OWNERS` for already-covered pages (called on every mirrored buffer view).
const COVERED_WORDS: usize = (1 << 24) / 64;
static COVERED: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

fn covered_bits() -> &'static [AtomicU64] {
    COVERED.get_or_init(|| (0..COVERED_WORDS).map(|_| AtomicU64::new(0)).collect())
}

/// Whether the page of `address` is named wherever a wrap holds it.
#[inline]
pub(crate) fn is_page_covered(address: u64) -> bool {
    let page = (address >> PAGE_SHIFT) as usize;
    let Some(bits) = COVERED.get() else { return false };
    (bits[page >> 6].load(Ordering::Acquire) & (1u64 << (page & 63))) != 0
}

static OWNERS: Mutex<Owners> = Mutex::new(Owners {
    level1: Vec::new(),
    blocks: Vec::new(),
    windows: std::collections::BTreeSet::new(),
    named: std::collections::BTreeSet::new(),
    ids: Vec::new(),
    free: std::collections::VecDeque::new(),
    tables: Vec::new(),
});

/// The bytes of a window made for a root address outside buffers, as the
/// D3D12 path's (`crate::shadow`, loose windows).
const WINDOW: u64 = 4 << 20;

fn owners() -> std::sync::MutexGuard<'static, Owners> {
    let mut o = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
    if o.level1.is_empty() {
        o.level1 = vec![0; LEVEL1];
    }
    o
}

/// The pages `[va, va + len)` touches below 2^40, each with the bytes of it
/// the range holds.
fn pages(va: u64, len: u64) -> impl Iterator<Item = (u64, u32)> {
    let end = va.saturating_add(len).min(TOP);
    let (first, last) = (va >> PAGE_SHIFT, end.saturating_sub(1) >> PAGE_SHIFT);
    (first..=last).filter(move |_| va < end).map(move |page| {
        let (start, stop) = ((page << PAGE_SHIFT).max(va), ((page + 1) << PAGE_SHIFT).min(end));
        (page, (stop - start) as u32)
    })
}

impl Owners {
    fn live(&self) -> impl Iterator<Item = Arc<Table>> + '_ {
        self.tables.iter().filter_map(Weak::upgrade)
    }

    /// Page `page`'s entry (block × BLOCK + page in block), its block made
    /// if `make`.
    fn entry(&mut self, page: u64, make: bool) -> Option<usize> {
        let region = (page >> 12) as usize;
        let mut block = self.level1[region];
        if block == 0 {
            if !make {
                return None;
            }
            if self.blocks.len() >= CAPACITY {
                return None;
            }
            self.blocks.push(Block { owner: vec![0; BLOCK].into_boxed_slice(), covered: vec![0; BLOCK].into_boxed_slice() });
            block = self.blocks.len() as u32;
            BLOCK_REGION[block as usize].store(region as u16, Ordering::Release);
            BLOCK_COUNT.store(block as usize, Ordering::Release);
            self.level1[region] = block;
            for t in self.live() {
                t.set(region, block);
            }
        }
        Some(block as usize * BLOCK + (page as usize & (BLOCK - 1)))
    }

    fn owner(&self, entry: usize) -> u64 {
        self.blocks[entry / BLOCK - 1].owner[entry % BLOCK]
    }

    fn covered(&self, entry: usize) -> bool {
        self.blocks[entry / BLOCK - 1].covered[entry % BLOCK] != 0
    }

    /// Whether a buffer or window covers the page of `address`.
    #[cfg(test)]
    fn covered_at(&self, address: u64) -> bool {
        let page = address >> PAGE_SHIFT;
        let block = self.level1.get((page >> 12) as usize).copied().unwrap_or(0);
        block != 0 && self.covered(block as usize * BLOCK + (page as usize & (BLOCK - 1)))
    }

    /// What the tables name at `entry`: its owner, where the page is covered.
    fn named(&self, entry: usize) -> Option<(u32, u64)> {
        let word = self.owner(entry);
        if word == 0 || !self.covered(entry) {
            return None;
        }
        let id = (word & 0xffff_ffff) as u32 - 1;
        self.ids[id as usize].map(|n| (id, n.va))
    }

    fn own(&mut self, entry: usize, owner: Option<(u32, u32)>) {
        let word = owner.map_or(0, |(id, bytes)| u64::from(id + 1) | u64::from(bytes) << 32);
        self.blocks[entry / BLOCK - 1].owner[entry % BLOCK] = word;
        let named = self.named(entry);
        if let Some((id, _)) = named
            && let Some(Some(n)) = self.ids.get_mut(id as usize)
        {
            n.exposed = true;
        }
        for t in self.live() {
            t.name(entry, named);
        }
    }

    /// Adds `delta` to the cover of the pages `[start, start + len)` touches,
    /// naming or unnaming those it changes.
    fn cover(&mut self, start: u64, len: u64, delta: i32) {
        for (page, _) in pages(start, len) {
            let Some(entry) = self.entry(page, delta > 0) else { continue };
            let count = &mut self.blocks[entry / BLOCK - 1].covered[entry % BLOCK];
            let before = *count != 0;
            *count = count.saturating_add_signed(delta);
            let after = *count != 0;
            if before != after {
                let bits = covered_bits();
                let p = page as usize;
                let mask = 1u64 << (p & 63);
                if after {
                    bits[p >> 6].fetch_or(mask, Ordering::Release);
                } else {
                    bits[p >> 6].fetch_and(!mask, Ordering::Release);
                }
                let named = self.named(entry);
                if let Some((id, _)) = named
                    && let Some(Some(n)) = self.ids.get_mut(id as usize)
                {
                    n.exposed = true;
                }
                for t in self.live() {
                    t.name(entry, named);
                }
            }
        }
    }
}

/// A title buffer of `len` bytes at `start` is used: its pages are named
/// (once).
pub(crate) fn name_buffer(start: u64, len: u64) {
    let mut o = owners();
    if o.named.insert((start, len)) {
        o.cover(start, len, 1);
    }
}

/// A title buffer was released (`crate::shadow::unregister`): its pages,
/// if it was named, no longer.
pub(crate) fn buffer_released(start: u64, len: u64) {
    let mut o = owners();
    if o.named.remove(&(start, len)) {
        o.cover(start, len, -1);
    }
}

/// Names the memory draws use at `address` (`len` bytes), as the D3D12 path
/// copies it on first use: the title buffer holding it, else a window of
/// [`WINDOW`] bytes around it, kept for the run. With `MACBOX_ROOT_VIEW_MB`
/// above 16, also the wider span a root view would cover: a walk through
/// title memory reads these pages, and a page left unnamed reads as zero.
pub(crate) fn name_holding(address: u64, len: u64) {
    if address < 0x10000 || address >= TOP {
        return;
    }
    if let Some((start, window)) = crate::metal::memory::root_loose_window(address) {
        if is_page_covered(address) && wide_named(start) {
            return;
        }
        if !wide_named(start)
            && let Some((bstart, blen)) = crate::shadow::buffer_holding(address, len.max(1))
        {
            name_buffer(bstart, blen);
        }
        let mut o = owners();
        if o.windows.insert(start) {
            o.cover(start, window.min(TOP.saturating_sub(start)), 1);
        }
        wide_mark(start);
        return;
    }
    if is_page_covered(address) {
        return;
    }
    if let Some((start, len)) = crate::shadow::buffer_holding(address, len) {
        name_buffer(start, len);
        return;
    }
    let mut o = owners();
    let start = address & !(WINDOW - 1);
    if o.windows.insert(start) {
        o.cover(start, WINDOW, 1);
    }
}

/// Pages named for ray-tracing structures ([`name_tree`]), as [`COVERED`].
static TREES: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

/// A ray-tracing structure lies at `address`, of at most `len` bytes: each of
/// its pages is named, for the run. Walks follow its pointers, so
/// [`name_holding`] is not enough: that names the window or buffer of one
/// address, and a structure can begin near the end of either, or lie in a
/// buffer the title releases while the structure stands.
pub(crate) fn name_tree(address: u64, len: u64) {
    if address < 0x10000 || address >= TOP {
        return;
    }
    name_holding(address, 1);
    let bits = TREES.get_or_init(|| (0..COVERED_WORDS).map(|_| AtomicU64::new(0)).collect());
    let mut held = None;
    for (page, _) in pages(address, len.max(1)) {
        let (word, bit) = (&bits[page as usize >> 6], 1u64 << (page & 63));
        if word.load(Ordering::Acquire) & bit != 0 {
            continue;
        }
        let o = held.get_or_insert_with(owners);
        // Under the lock, and marked once it is so.
        if word.load(Ordering::Acquire) & bit == 0 {
            o.cover(page << PAGE_SHIFT, 1, 1);
            word.fetch_or(bit, Ordering::Release);
        }
    }
}

/// What the tables say of `address` now, for the log: whether its page is
/// named, whether a wrap holds it, and how far the nearest named pages are.
pub(crate) fn describe(address: u64) -> String {
    if address >= TOP {
        return "past any title memory".to_owned();
    }
    let page = address >> PAGE_SHIFT;
    let held = {
        let mut o = owners();
        let owner = o.entry(page, false).map_or(0, |entry| o.owner(entry));
        (owner != 0).then_some(owner >> 32)
    };
    let held = match held {
        None => "no Metal buffer holds it".to_owned(),
        Some(bytes) if bytes < 1 << PAGE_SHIFT => format!("a Metal buffer holds {bytes} bytes of its page"),
        Some(_) => "a Metal buffer holds it".to_owned(),
    };
    if is_page_covered(address) {
        return format!("its page is named, {held}");
    }
    const FAR: u64 = 4096;
    let near = |to: &dyn Fn(u64) -> Option<u64>| {
        let at = (1..=FAR).find(|&k| to(k).is_some_and(|p| is_page_covered(p << PAGE_SHIFT)));
        at.map_or("none near".to_owned(), |k| format!("{k} pages"))
    };
    let (below, above) = (near(&|k| page.checked_sub(k)), near(&|k| Some(page + k).filter(|p| *p < TOP >> PAGE_SHIFT)));
    format!("its page is not named, {held}; nearest named page below: {below}, above: {above}")
}

/// One bit per 1 MiB below 2^40: the wide loose window starting there is named.
const WIDE_BITS: usize = 1 << 20;
const WIDE_WORDS: usize = WIDE_BITS / 64;
static WIDE_NAMED: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

fn wide_bits() -> &'static [AtomicU64] {
    WIDE_NAMED.get_or_init(|| (0..WIDE_WORDS).map(|_| AtomicU64::new(0)).collect())
}

fn wide_index(start: u64) -> Option<(usize, u64)> {
    let i = (start >> 20) as usize;
    (i < WIDE_BITS).then_some((i >> 6, 1u64 << (i & 63)))
}

fn wide_named(start: u64) -> bool {
    let Some((word, mask)) = wide_index(start) else { return false };
    (wide_bits()[word].load(Ordering::Acquire) & mask) != 0
}

fn wide_mark(start: u64) {
    let Some((word, mask)) = wide_index(start) else { return };
    wide_bits()[word].fetch_or(mask, Ordering::Release);
}

/// A wrap of `len` bytes of title memory at `va`, GPU address `gpu`: its
/// id (none: past [`IDS`]); it takes the pages it holds more of than their
/// owners.
pub(crate) fn added(va: u64, len: u64, gpu: u64) -> Option<u32> {
    let mut o = owners();
    let id = match o.free.pop_front() {
        Some(id) => id,
        None if (o.ids.len() as u32) < IDS => {
            o.ids.push(None);
            o.ids.len() as u32 - 1
        }
        None => return None,
    };
    o.ids[id as usize] = Some(Named { va, gpu, len, exposed: false });
    for t in o.live() {
        t.pair(id, gpu, len);
    }
    for (page, bytes) in pages(va, len) {
        let Some(entry) = o.entry(page, true) else { continue };
        if o.owner(entry) >> 32 < u64::from(bytes) {
            o.own(entry, Some((id, bytes)));
        }
    }
    Some(id)
}

/// Wrap `id` (`len` bytes at `va`) is gone: the pages it held go to the
/// wrap `best` finds holding most of each (page start and end, from the
/// wraps left: its id and the bytes of the page it holds), else to none.
/// Its pair stays until [`free_ids`] clears it. Returns `(was_live,
/// was_exposed)`: `was_live` means the caller must return `id` via
/// [`free_ids`]; `was_exposed` means
/// at least one page of this wrap was named in a page table so in-flight
/// GPU shaders may have indexed it.
pub(crate) fn unmap(id: u32, va: u64, len: u64, best: impl Fn(u64, u64) -> Option<(u32, u32)>) -> (bool, bool) {
    let mut o = owners();
    let Some(was) = o.ids.get(id as usize).copied().flatten() else {
        return (false, false);
    };
    for (page, _) in pages(va, len) {
        let Some(entry) = o.entry(page, false) else { continue };
        if o.owner(entry) & 0xffff_ffff == u64::from(id + 1) {
            let start = page << PAGE_SHIFT;
            let next = best(start, start + (1 << PAGE_SHIFT)).filter(|(other, _)| o.ids.get(*other as usize).is_some_and(Option::is_some));
            o.own(entry, next);
        }
    }
    o.ids[id as usize] = None;
    (true, was.exposed)
}

/// Allocates a descriptor-heap pair slot (`len` bytes at GPU address `gpu`)
/// for a multi-wrap span backing a root SRV/UAV, without altering page-table
/// ownership of the constituent 64 KiB pages.
pub(crate) fn add_pair(gpu: u64, len: u64) -> Option<u32> {
    let mut o = owners();
    let id = match o.free.pop_front() {
        Some(id) => id,
        None if (o.ids.len() as u32) < IDS => {
            o.ids.push(None);
            o.ids.len() as u32 - 1
        }
        None => return None,
    };
    o.ids[id as usize] = Some(Named { va: 0, gpu, len, exposed: true });
    for t in o.live() {
        t.pair(id, gpu, len);
    }
    Some(id)
}

/// Retires a pair slot allocated by [`add_pair`] (its pair stays until
/// [`free_ids`] clears it); returns `true` when the caller must return `id`
/// via [`free_ids`] once in-flight GPU work finishes.
pub(crate) fn unmap_pair(id: u32) -> bool {
    let mut o = owners();
    if o.ids.get(id as usize).copied().flatten().is_none() {
        return false;
    }
    o.ids[id as usize] = None;
    true
}

/// Returns unmapped wrap ids to the free pool once no in-flight GPU work
/// may still index their pairs, clearing the pairs first: until now work
/// recorded against the wraps still read them (their memory stays until
/// then too).
pub(crate) fn free_ids(ids: &[u32]) {
    if ids.is_empty() {
        return;
    }
    let mut o = owners();
    for t in o.live() {
        for &id in ids {
            t.pair(id, 0, 0);
        }
    }
    o.free.extend(ids.iter().copied());
}

/// A page table for a view heap twin whose entries are at `entries`, with
/// [`PAIR_ENTRIES`] of them from `first` for the pairs: written with every
/// wrap named now, and kept up to date until [`forget`].
pub(crate) fn table(entries: *mut Entry, first: u32) -> Option<Arc<Table>> {
    let dwords = Ours::new((TABLE_DWORDS * 4).next_multiple_of(1 << 16))?;
    let t = Arc::new(Table { dwords, entries, first });
    let mut o = owners();
    for entry in 0..(CAPACITY + 1) * BLOCK {
        t.name(entry, None);
    }
    for (region, &block) in o.level1.iter().enumerate() {
        t.set(region, block);
    }
    for (id, named) in o.ids.iter().enumerate() {
        let n = named.unwrap_or(Named { va: 0, gpu: 0, len: 0, exposed: false });
        t.pair(id as u32, n.gpu, n.len);
    }
    for b in 0..o.blocks.len() {
        for page in 0..BLOCK {
            let entry = (b + 1) * BLOCK + page;
            if let Some(named) = o.named(entry) {
                if let Some(Some(n)) = o.ids.get_mut(named.0 as usize) {
                    n.exposed = true;
                }
                t.name(entry, Some(named));
            }
        }
    }
    o.tables.retain(|w| w.strong_count() > 0);
    o.tables.push(Arc::downgrade(&t));
    Some(t)
}

/// Stops writing `table` (before its twin's entries go).
pub(crate) fn forget(table: &Arc<Table>) {
    let mut o = owners();
    o.tables.retain(|w| w.strong_count() > 0 && !std::ptr::eq(w.as_ptr(), Arc::as_ptr(table)));
}

static BITMAP_BUF: OnceLock<Option<Ours>> = OnceLock::new();

/// The written-pages bitmap every shader marks (the root UAV `u0` in the
/// memory space): drained via [`drain_bitmap`] so tracked textures and heaps
/// over GPU-written title memory see the changes.
pub(crate) fn bitmap() -> Option<u64> {
    BITMAP_BUF.get_or_init(|| Ours::new(BITMAP_BYTES)).as_ref().map(|b| b.gpu)
}

/// Highest completed Metal submission serial already drained from [`BITMAP_BUF`].
static LAST_DRAINED_SERIAL: AtomicU64 = AtomicU64::new(0);

/// Drains every 64 KiB page marked in [`BITMAP_BUF`] by GPU shaders writing
/// through the title-memory page table and notifies `crate::watch` so tracked
/// textures and descriptor heaps over those pages refresh.
pub(crate) fn drain_bitmap() -> u64 {
    let Some(Some(b)) = BITMAP_BUF.get() else { return 0 };
    let done = super::metal().map_or(0, |m| m.completed());
    if done != 0 && done == LAST_DRAINED_SERIAL.load(Ordering::Acquire) {
        return 0;
    }
    let n_blocks = BLOCK_COUNT.load(Ordering::Acquire).min(CAPACITY);
    if n_blocks == 0 {
        return 0;
    }
    const WORDS_PER_BLOCK: usize = BLOCK / 64;
    let total_words = (n_blocks + 1) * WORDS_PER_BLOCK;
    // SAFETY: `b.at` holds `BITMAP_BYTES` bytes of shared memory (`>= (CAPACITY+1)*BLOCK/8`),
    // 64 KiB aligned; `AtomicU64` shares the layout of `u64`.
    let words = unsafe { std::slice::from_raw_parts(b.at.cast::<AtomicU64>(), total_words) };
    let mut marked = 0u64;
    for blk in 1..=n_blocks {
        let region = u64::from(BLOCK_REGION[blk].load(Ordering::Acquire)) << 28;
        let base_word = blk * WORDS_PER_BLOCK;
        let mut run: Option<(usize, usize)> = None;
        for w in 0..WORDS_PER_BLOCK {
            let slot = &words[base_word + w];
            if slot.load(Ordering::Relaxed) == 0 {
                if let Some((from, to)) = run.take() {
                    crate::watch::notify_written(from, to - from);
                }
                continue;
            }
            let mut bits = slot.swap(0, Ordering::AcqRel);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let page = w * 64 + bit;
                let from = (region | ((page as u64) << 16)) as usize;
                let to = from + (1 << 16);
                marked += 1;
                match run {
                    Some((r_from, r_to)) if r_to == from => run = Some((r_from, to)),
                    Some((r_from, r_to)) => {
                        crate::watch::notify_written(r_from, r_to - r_from);
                        run = Some((from, to));
                    }
                    None => run = Some((from, to)),
                }
            }
        }
        if let Some((from, to)) = run.take() {
            crate::watch::notify_written(from, to - from);
        }
    }
    if done != 0 {
        LAST_DRAINED_SERIAL.store(done, Ordering::Release);
    }
    marked
}

/// The view writes every shader with view marks takes (`gdk_shader::emit`,
/// "Write marks" and "Atomic locks"; the root UAV `VIEW_WRITES` in the
/// memory space), zeroed: its marks are scratch on Metal, where nothing is
/// copied back; its lock words are free again when each shader ends.
static VIEW_WRITES_BUF: OnceLock<Option<Ours>> = OnceLock::new();

pub(crate) fn view_writes() -> Option<u64> {
    let bytes = (gdk_shader::emit::VIEW_WRITES_BYTES as usize).next_multiple_of(1 << 16);
    VIEW_WRITES_BUF.get_or_init(|| Ours::new(bytes)).as_ref().map(|w| w.gpu)
}

/// Lanes that went on without the lock of their 64-bit image atomic since
/// the last call (`gdk_shader::emit::ATOMIC_LOCKS_GAVE_UP_AT`): each may
/// have lost its update.
pub(crate) fn take_locks_given_up() -> u32 {
    let Some(Some(b)) = VIEW_WRITES_BUF.get() else { return 0 };
    let at = gdk_shader::emit::ATOMIC_LOCKS_GAVE_UP_AT as usize / 4;
    // SAFETY: a dword of the buffer (`VIEW_WRITES_BYTES` covers it), which
    // the GPU adds to atomically.
    unsafe { &*b.at.cast::<AtomicU32>().add(at) }.swap(0, Ordering::Relaxed)
}

/// A zeroed buffer nothing writes: what a vertex buffer slot the title left
/// unbound reads (D3D12 reads zeros there).
pub(crate) fn zeros() -> Option<Handle> {
    static ZEROS: OnceLock<Option<Ours>> = OnceLock::new();
    ZEROS.get_or_init(|| Ours::new(1 << 16)).as_ref().map(|z| z.handle)
}

/// What a root view with no memory of the title's behind it is bound to:
/// 1 MiB of ours (as much as the root views' ranges take), zeros for
/// reads; a root UAV's writes there are lost, as D3D12 drops writes
/// through a null view. A root view is a raw GPU address the shader reads
/// with no bounds, so 0 there faults the GPU.
pub(crate) fn no_memory(unordered: bool) -> Option<u64> {
    static ZEROS: OnceLock<Option<Ours>> = OnceLock::new();
    static SCRATCH: OnceLock<Option<Ours>> = OnceLock::new();
    let at = if unordered { &SCRATCH } else { &ZEROS };
    at.get_or_init(|| Ours::new(1 << 20)).as_ref().map(|z| z.gpu)
}

/// What a recorded command naming title memory no longer mapped is given
/// at submission (`memory::resolve`): 1 MiB of ours, its handle and GPU
/// address; reads find what earlier such writes left.
pub(crate) fn scratch() -> Option<(Handle, u64)> {
    static SCRATCH: OnceLock<Option<Ours>> = OnceLock::new();
    SCRATCH.get_or_init(|| Ours::new(1 << 20)).as_ref().map(|s| (s.handle(), s.gpu))
}

/// A view heap twin's view marks (the root SRV `VIEW_MARKS`): two dwords
/// per heap index, title slots and pairs, every one "mark nothing".
pub(crate) fn unmarked(slots: usize) -> Option<Ours> {
    let marks = Ours::new((slots * 8).next_multiple_of(1 << 16))?;
    for i in 0..slots {
        // SAFETY: inside the marks, 8 bytes a slot.
        unsafe { marks.at.cast::<[u32; 2]>().add(i).write([gdk_shader::emit::VIEW_MARK_NONE, 0]) };
    }
    Some(marks)
}

/// Shared read-only `VIEW_MARKS` buffer reused across every Metal view heap
/// (avoids allocating a separate 8–16 MiB constant "mark nothing" buffer per heap).
pub(crate) fn shared_unmarked(slots: usize) -> Option<Arc<Ours>> {
    static SHARED: Mutex<Option<(usize, Arc<Ours>)>> = Mutex::new(None);
    let mut guard = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((cap, buf)) = guard.as_ref()
        && *cap >= slots
    {
        return Some(buf.clone());
    }
    let buf = Arc::new(unmarked(slots)?);
    *guard = Some((slots, buf.clone()));
    Some(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_touches_its_pages_with_the_bytes_it_holds() {
        let got: Vec<_> = pages(0x1_8000, 0x2_0000).collect();
        assert_eq!(got, [(1, 0x8000), (2, 0x1_0000), (3, 0x8000)]);
        assert_eq!(pages(0x3_0000, 0x1_0000).collect::<Vec<_>>(), [(3, 0x1_0000)]);
        assert_eq!(pages(TOP, 0x1_0000).count(), 0, "at or above 2^40: block 0");
        assert_eq!(pages(0x5_0000, 0).count(), 0);
    }

    #[test]
    fn a_root_address_outside_buffers_gets_a_window_and_buffers_name_their_pages() {
        // Addresses no other test uses: the page state is the process's.
        let at = 0x77_1234_5678u64;
        name_holding(at, 1);
        let named = |a: u64| owners().covered_at(a);
        assert!(named(at) && named(0x77_1200_0000) && named(0x77_123f_0000), "the 4 MiB window around it");
        assert!(!named(0x77_1240_0000), "not past the window");
        name_buffer(0x77_5000_8000, 0x1_0000);
        assert!(named(0x77_5000_0000) && named(0x77_5001_0000), "both pages the buffer touches");
        assert!(!named(0x77_5002_0000));
        buffer_released(0x77_5000_8000, 0x1_0000);
        assert!(!named(0x77_5000_0000) && !named(0x77_5001_0000), "unnamed once released");
    }

    /// Every page a structure lies over is named, not only the window or
    /// buffer it starts in, and stays so when a buffer over it goes.
    #[test]
    fn a_structure_has_all_its_pages_named() {
        // As above: addresses of this test alone.
        let at = 0x77_623f_ff00u64;
        let named = |a: u64| owners().covered_at(a);
        name_tree(at, 0);
        assert!(named(at) && !named(at + 0x100));
        name_tree(at, 0x40_0202);
        assert!((0x77_6240_0000..=0x77_6280_0000).step_by(1 << 16).all(named), "to the page of its last byte");
        assert!(!named(0x77_6281_0000), "and no further");
        // Two buffers over its ends, and nothing between them.
        let at = 0x77_7000_0000u64;
        name_buffer(at, 0x1_0000);
        name_buffer(at + 0x5_0000, 0x1_0000);
        name_tree(at, 0x6_0000);
        assert!((0..6).all(|k| named(at + (k << 16))));
        buffer_released(at, 0x1_0000);
        buffer_released(at + 0x5_0000, 0x1_0000);
        assert!((0..6).all(|k| named(at + (k << 16))), "the structure still stands there");
        assert!(!named(at + 0x6_0000));
        assert_eq!(
            describe(at + 0x7_0000),
            "its page is not named, no Metal buffer holds it; nearest named page below: 2 pages, above: none near"
        );
        assert_eq!(describe(at), "its page is named, no Metal buffer holds it");
        assert_eq!(describe(TOP), "past any title memory");
    }

    /// A page's entry passing between two wraps is seen as one or the other,
    /// never the one's pair with the other's address.
    #[test]
    fn a_changing_entry_is_never_read_half_written() {
        if super::super::metal().is_none() {
            println!("SKIPPED a_changing_entry_is_never_read_half_written: no Metal bridge");
            return;
        }
        let mut entries = vec![Entry::default(); PAIR_ENTRIES as usize];
        let t = table(entries.as_mut_ptr(), 0x100).expect("a table");
        let (a, b) = ((1u32, 0x7b_1111_0000u64), (2u32, 0x7b_2222_0000u64));
        let word = |(id, va): (u32, u64)| u64::from(t.pair_index(Some(id))) | (va & 0xffff_ffff) << 32;
        // SAFETY: entry 3 of the table, which is alive; 8-byte aligned.
        let entry = unsafe { &*t.dwords.at.cast::<AtomicU64>().add(LEVEL1 / 2 + 3) };
        t.name(3, Some(a));
        assert_eq!(entry.load(Ordering::Acquire), word(a), "the pair, then the address");
        let done = std::sync::atomic::AtomicBool::new(false);
        let mixed = std::thread::scope(|s| {
            s.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    t.name(3, Some(b));
                    t.name(3, Some(a));
                }
            });
            let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let (mut seen, mut mixed) = ([0u32; 2], None);
            while mixed.is_none() && seen.iter().any(|&n| n < 1_000_000) && std::time::Instant::now() < until {
                match entry.load(Ordering::Acquire) {
                    w if w == word(a) => seen[0] += 1,
                    w if w == word(b) => seen[1] += 1,
                    w => mixed = Some(w),
                }
            }
            done.store(true, Ordering::Relaxed);
            assert!(mixed.is_some() || seen.iter().all(|&n| n > 0), "both were seen: {seen:?}");
            mixed
        });
        assert_eq!(mixed, None, "half of each");
        forget(&t);
        drop(t);
    }

    /// A wrap's pair outlives the wrap until its id is freed: work committed
    /// before the unmap indexes the pair by number, and reads the memory it
    /// was recorded against until no such work is left ([`free_ids`]); only
    /// then is the pair null. The same for a span's pair ([`add_pair`]).
    #[test]
    fn a_pair_is_cleared_when_its_id_is_freed_not_when_it_is_unmapped() {
        if super::super::metal().is_none() {
            println!("SKIPPED a_pair_is_cleared_when_its_id_is_freed_not_when_it_is_unmapped: no Metal bridge");
            return;
        }
        let mut entries = vec![Entry::default(); PAIR_ENTRIES as usize];
        let base = entries.as_mut_ptr();
        let t = table(base, 0).expect("a table");
        // SAFETY: the table's entries, alive until after `forget`.
        let pair = |id: u32| unsafe {
            let e = base.add(2 * id as usize).read_volatile();
            (e.gpu, e.metadata)
        };
        // Title addresses no other test uses: the page state is the process's.
        let (va, len, gpu) = (0x7a_0000_0000u64, 0x2_0000u64, 0x1_2345_0000u64);
        let id = added(va, len, gpu).expect("an id");
        assert_eq!(pair(id), (gpu, len));
        assert!(unmap(id, va, len, |_, _| None).0);
        assert_eq!(pair(id), (gpu, len), "kept for work in flight");
        free_ids(&[id]);
        assert_eq!(pair(id), (0, 0), "null once freed");
        let span = add_pair(gpu + len, 4 * len).expect("a span's id");
        assert_eq!(pair(span), (gpu + len, 4 * len));
        assert!(unmap_pair(span));
        assert_eq!(pair(span), (gpu + len, 4 * len), "kept for work in flight");
        free_ids(&[span]);
        assert_eq!(pair(span), (0, 0), "null once freed");
        forget(&t);
        drop(t);
        drop(entries);
    }

    #[test]
    fn view_marks_mark_nothing_and_view_writes_start_zeroed() {
        let Some(marks) = unmarked(3) else {
            println!("SKIPPED view_marks_mark_nothing_and_view_writes_start_zeroed: no Metal bridge");
            return;
        };
        // SAFETY: the first three slots' 8 bytes each.
        let words = unsafe { std::slice::from_raw_parts(marks.at.cast::<u32>(), 6) };
        let none = gdk_shader::emit::VIEW_MARK_NONE;
        assert_eq!(words, [none, 0, none, 0, none, 0]);
        assert!(view_writes().is_some());
    }
}
