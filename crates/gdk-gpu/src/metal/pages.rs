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
/// updated under [`OWNERS`] in `Owners::cover`.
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

/// Named buffers released so far: what [`name_buffer_once`] remembers is of one count.
static UNNAMED: AtomicU64 = AtomicU64::new(0);

/// [`name_buffer`], without its lock for a buffer this thread named lately.
fn name_buffer_once(start: u64, len: u64) {
    const SLOTS: usize = 256;
    thread_local! {
        static LATELY: [std::cell::Cell<(u64, u64, u64)>; SLOTS] = const { [const { std::cell::Cell::new((0, 0, 0)) }; SLOTS] };
    }
    let now = (UNNAMED.load(Ordering::Acquire), start, len);
    LATELY.with(|lately| {
        let slot = &lately[(start >> PAGE_SHIFT) as usize % SLOTS];
        if slot.get() != now {
            name_buffer(start, len);
            slot.set(now);
        }
    });
}

/// A title buffer was released (`crate::shadow::unregister`): its pages,
/// if it was named, no longer.
pub(crate) fn buffer_released(start: u64, len: u64) {
    let mut o = owners();
    if o.named.remove(&(start, len)) {
        o.cover(start, len, -1);
        UNNAMED.fetch_add(1, Ordering::Release);
    }
}

/// Pages of which every part a use could name is named ([`settle`]), as
/// [`COVERED`]: [`name_holding`] runs for every buffer view a draw's tables
/// hold, and looks no further for these.
static SETTLED: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

fn is_settled(page: u64) -> bool {
    SETTLED.get().is_some_and(|bits| bits[page as usize >> 6].load(Ordering::Acquire) & (1u64 << (page & 63)) != 0)
}

/// Settles `page` if each title buffer over it is named or ends inside it,
/// and what no buffer holds of it is in a window. Tried once by each thread
/// until the title's buffers change.
fn settle(page: u64) {
    const SLOTS: usize = 256;
    thread_local! {
        static TRIED: [std::cell::Cell<(u64, u64)>; SLOTS] = const { [const { std::cell::Cell::new((0, 0)) }; SLOTS] };
    }
    let now = (crate::shadow::lookup_epoch(), page);
    if TRIED.with(|tried| tried[page as usize % SLOTS].replace(now) == now) {
        return;
    }
    let from = page << PAGE_SHIFT;
    let window = crate::metal::memory::root_loose_window(from).map_or(from & !(WINDOW - 1), |(start, _)| start);
    let named = |start, len| owners().named.contains(&(start, len));
    crate::shadow::if_all_named(from, from + (1 << PAGE_SHIFT), window_named(window), named, || {
        let bits = SETTLED.get_or_init(|| (0..COVERED_WORDS).map(|_| AtomicU64::new(0)).collect());
        bits[page as usize >> 6].fetch_or(1 << (page & 63), Ordering::Release);
    });
}

/// A title buffer `[start, start + len)` came or went (`crate::shadow`, under
/// its lock): its pages are looked at again when next used.
pub(crate) fn unsettle(start: u64, len: u64) {
    let Some(bits) = SETTLED.get() else { return };
    let (mut page, end) = (start >> PAGE_SHIFT, start.saturating_add(len).min(TOP).div_ceil(1 << PAGE_SHIFT));
    while page < end {
        let count = (64 - (page & 63)).min(end - page);
        bits[page as usize >> 6].fetch_and(!((u64::MAX >> (64 - count)) << (page & 63)), Ordering::Release);
        page += count;
    }
}

/// Names the memory draws use at `address` (`len` bytes), as the D3D12 path
/// copies it on first use: the title buffer holding it, else the windows of
/// [`WINDOW`] bytes it touches, kept for the run. With `MACBOX_ROOT_VIEW_MB`
/// above 16, also the wider span a root view would cover: a walk through
/// title memory reads these pages, and a page left unnamed reads as zero.
///
/// shortcut: of buffers that overlap only the innermost is named; a larger
/// one is once a use reaches past the smaller. All of them, if a title walks
/// one it only gives an address in the overlap of.
pub(crate) fn name_holding(address: u64, len: u64) {
    /// The most of a range outside buffers that is named (its length is the
    /// title's, and may be garbage), as of a root view.
    const MOST: u64 = 256 << 20;
    if !(0x10000..TOP).contains(&address) {
        return;
    }
    let page = address >> PAGE_SHIFT;
    let last = address.saturating_add(len.clamp(1, MOST) - 1).min(TOP - 1);
    let in_page = last >> PAGE_SHIFT == page;
    if in_page && is_settled(page) {
        return;
    }
    // Whether or not the page is named: a window or another buffer can cover
    // the page of `address` and not the rest of the buffer.
    let held = crate::shadow::buffer_holding(address, len);
    if let Some((start, len)) = held {
        name_buffer_once(start, len);
    }
    if let Some((start, len)) = crate::metal::memory::root_loose_window(address) {
        name_window(start, len.min(TOP.saturating_sub(start)));
    } else if held.is_none() {
        for start in (address & !(WINDOW - 1)..=last).step_by(WINDOW as usize) {
            name_window(start, WINDOW);
        }
    }
    if in_page {
        settle(page);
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
    if !(0x10000..TOP).contains(&address) {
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

/// One bit per 1 MiB below 2^40: the loose window starting there is named.
const WINDOW_BITS: usize = 1 << 20;
const WINDOW_WORDS: usize = WINDOW_BITS / 64;
static WINDOW_NAMED: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

fn window_bits() -> &'static [AtomicU64] {
    WINDOW_NAMED.get_or_init(|| (0..WINDOW_WORDS).map(|_| AtomicU64::new(0)).collect())
}

fn window_index(start: u64) -> Option<(usize, u64)> {
    let i = (start >> 20) as usize;
    (i < WINDOW_BITS).then_some((i >> 6, 1u64 << (i & 63)))
}

fn window_named(start: u64) -> bool {
    let Some((word, mask)) = window_index(start) else { return false };
    (window_bits()[word].load(Ordering::Acquire) & mask) != 0
}

/// Names the loose window of `len` bytes at `start`, once.
fn name_window(start: u64, len: u64) {
    if window_named(start) {
        return;
    }
    let mut o = owners();
    if o.windows.insert(start) {
        o.cover(start, len, 1);
    }
    if let Some((word, mask)) = window_index(start) {
        window_bits()[word].fetch_or(mask, Ordering::Release);
    }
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
    for (blk, region) in BLOCK_REGION.iter().enumerate().take(n_blocks + 1).skip(1) {
        let region = u64::from(region.load(Ordering::Acquire)) << 28;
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

    /// A buffer that starts in a window named for a loose root address, or
    /// over a smaller buffer named before it, has all its pages named once it
    /// is used: a page left unnamed reads as zero.
    fn a_used_buffer_names_all_its_pages(base: u64, first: impl FnOnce()) {
        const LEN: u64 = 20 << 20;
        let start = base + (2 << 20);
        first();
        crate::shadow::register(0x7201, start, LEN);
        // As a heap view of all of it does (`descriptor::metal`), and a root
        // address at its start.
        name_holding(start, LEN);
        name_holding(start, 1);
        let unnamed: Vec<u64> = (start..start + LEN).step_by(1 << 16).filter(|&a| !owners().covered_at(a)).collect();
        crate::shadow::unregister(0x7201, start);
        assert!(
            unnamed.is_empty(),
            "{} of {} pages unnamed, the first {:#x} into the buffer",
            unnamed.len(),
            LEN >> 16,
            unnamed[0] - start
        );
    }

    #[test]
    fn a_used_buffer_names_all_its_pages_alone() {
        a_used_buffer_names_all_its_pages(0x78_1000_0000, || {});
    }

    #[test]
    fn a_used_buffer_names_all_its_pages_after_a_window_over_its_start() {
        a_used_buffer_names_all_its_pages(0x78_3000_0000, || name_holding(0x78_3000_0010, 1));
    }

    #[test]
    fn a_used_buffer_names_all_its_pages_after_a_small_buffer_over_its_first_page() {
        let inner = 0x78_5000_0000 + (2 << 20) - 0x8000;
        a_used_buffer_names_all_its_pages(0x78_5000_0000, || {
            crate::shadow::register(0x7202, inner, 0x1_0000);
            name_holding(inner, 0x1_0000);
        });
        crate::shadow::unregister(0x7202, inner);
    }

    /// The pages of `[start, start + len)` that are not named, from its start.
    fn unnamed(start: u64, len: u64) -> Vec<u64> {
        (0..len >> PAGE_SHIFT).filter(|k| !is_page_covered(start + (k << PAGE_SHIFT))).collect()
    }

    /// A page is looked at no further once settled, and again when a buffer
    /// over it comes or goes: uses inside that one page name the buffer
    /// that holds them then.
    #[test]
    fn a_settled_page_is_looked_at_again_when_a_buffer_comes_or_goes() {
        const AT: u64 = 0x78_7000_0000;
        const LEN: u64 = 20 << 20;
        let register = crate::shadow::register;
        let page = AT >> PAGE_SHIFT;
        name_holding(AT + 16, 16);
        assert!(is_settled(page), "all of it is in a window");
        register(0x7203, AT, LEN);
        assert!(!is_settled(page) && !is_settled(page + 1), "a buffer came");
        // One inside the page's buffer, over the whole page.
        register(0x7204, AT, 1 << 16);
        name_holding(AT + 16, 16);
        assert!(is_settled(page), "the inner one holds every use inside the page");
        assert!(!unnamed(AT, LEN).is_empty(), "the outer one is not used");
        crate::shadow::unregister(0x7204, AT);
        name_holding(AT + 16, 16);
        assert_eq!(unnamed(AT, LEN), [], "the outer one is used");
        assert!(is_settled(page));
        // One that ends past the page, unused: the page is not settled.
        register(0x7205, AT + 0x8000, LEN);
        name_holding(AT + 16, 16);
        assert!(!is_settled(page));
        name_holding(AT + 0x8000, 16);
        assert_eq!(unnamed(AT, LEN + (1 << 16)), [], "the later one is used");
        crate::shadow::unregister(0x7205, AT + 0x8000);
        crate::shadow::unregister(0x7203, AT);
        assert!(!is_settled(page), "both went");
    }

    /// Memory outside buffers: a use right after a named buffer, in its last
    /// page, still gets its window, and a long range all of its windows.
    #[test]
    fn a_range_outside_buffers_gets_all_its_windows() {
        const AT: u64 = 0x78_9000_0000;
        crate::shadow::register(0x7206, AT, 0x8000);
        name_holding(AT, 0x8000);
        name_holding(AT + 0x9000, 1);
        assert_eq!(unnamed(AT, WINDOW), [], "the window after the buffer");
        crate::shadow::unregister(0x7206, AT);
        const LONG: u64 = 20 << 20;
        name_holding(AT + (6 << 20), LONG);
        assert_eq!(unnamed(AT + (6 << 20), LONG), []);
        assert!(!is_page_covered(AT + (28 << 20)), "no window past its end");
    }

    /// Two resources at one place, one released: the other is still named.
    #[test]
    fn a_buffer_stays_named_while_another_of_its_place_and_length_lives() {
        const AT: u64 = 0x78_b000_0000;
        const LEN: u64 = 1 << 20;
        crate::shadow::register(0x7207, AT, LEN);
        crate::shadow::register(0x7208, AT, LEN);
        name_holding(AT, LEN);
        crate::shadow::unregister(0x7207, AT);
        assert_eq!(unnamed(AT, LEN), [], "one is left");
        crate::shadow::unregister(0x7208, AT);
        assert_eq!(unnamed(AT, LEN).len(), 16, "none is left");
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
        let ends = [(0x7209, at), (0x720a, at + 0x5_0000)];
        for (resource, start) in ends {
            crate::shadow::register(resource, start, 0x1_0000);
            name_holding(start, 0x1_0000);
        }
        name_tree(at, 0x6_0000);
        assert!((0..6).all(|k| named(at + (k << 16))));
        for (resource, start) in ends {
            crate::shadow::unregister(resource, start);
        }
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
