//! mac (`MACBOX_HW_RAYS`): Metal acceleration structures built from the
//! console structures in title memory, and the ray data that translated
//! walks read ([`gdk_shader::rays`]).
//!
//! The title's own builder runs as before. After its dispatches a list
//! records here what they built ([`record`]), and kernels of ours
//! (`RAYS_SOURCE` in tools/macos/metal-bridge.sh) walk each new tree in title
//! memory, through a view heap twin's page table, a few levels at a time from
//! its root. Of a bottom level they write every triangle's corners and its leaf
//! word, of a top level Metal's instances and our rows; Metal's builder runs
//! on those, whole every time. (Node formats: `gdk_shader`'s `lower::bvh`; the
//! fields of instance nodes: WinMac, GPL-3.)
//!
//! What a structure is worth is decided on the GPU, in the order the work
//! runs there, which need not be the order lists were recorded in. The
//! [`Book`], shared memory kept for the run, has a record a bottom level's
//! address ([`Rec`]), written by its builds and read by top levels: a top
//! level that names a tree we do not know, or one whose root node is not what
//! it was when we built it, is not valid, and its walks read their nodes as
//! before. So is a standing one from when a tree it names is built again or
//! forgotten until it is built again itself: its boxes and the triangles it
//! hands out are of the nodes before. The CPU only hands out room: [`State`].
//!
//! Lifetimes. A recording keeps what it names in a [`Lease`]. A bottom-level
//! structure that was replaced or forgotten goes only when no recording holds
//! it and its record names another (the GPU got there), so that no new top
//! level can name it (its serial is struck from the book too), the work of
//! then is done and no standing one names it (each keeps a bit per
//! structure); then as every Metal object, some frames on
//! ([`super::memory::bury`]). Top-level objects are at most
//! [`RAY_STRUCTURES`], kept for the run, and given to another address once no
//! entry names them and no recording holds them.
//!
//! Trees read half old. A title's builder may write a tree through a second
//! buffer over its memory ([`super::memory::doubled_in`]), and the GPU shows
//! that at the addresses the kernels read only once its caches have been
//! pushed out: a large copy of ours does that before such a tree is read
//! ([`FLUSH`]). That goes by the size of the caches, so what was built is held
//! against the tree too: a triangle outside the root's box is left out, and a
//! tree with more than a few of those is not valid and is built again once the
//! work of then is done ([`State::looks`]). With `MACBOX_METAL_STATS=2` such
//! trees are also read before the caches are pushed out, after it, and when
//! the build's work is done, which tells in the log whether any was old
//! ([`Look`]).
//!
//! shortcut: an older tree is found under a new one's address only by the
//! nodes it was seen to have, and only the nearest one before it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use gdk_shader::rays::{
    AT_LIMIT, AT_MARK, AT_REST, AT_SCORES, AT_TOPS, LEAF_PAIR, LEAF_POINTER, MARK, MOST_INSTANCES, RAY_DATA_BYTES, RAY_FIRST, RAY_SLOTS, RAY_STRUCTURES, RAY_TOPS,
    ROOT_POINTER, ROW_BYTES, SCORES, TOP_BYTES,
};

use super::{Handle, Metal, SharedBuffer, Stream};
use crate::descriptor::metal::Entry;

// `RAYS_SOURCE` has these numbers written out.
const _: () = {
    assert!(AT_LIMIT == 0 && AT_TOPS == 64 && TOP_BYTES == 32 && ROW_BYTES == 32 && RAY_TOPS == 16);
    assert!(LEAF_POINTER == 0x1FFF_FFFF && LEAF_PAIR == 1 << 31 && ROOT_POINTER == 0x3FFF_FFFF);
    assert!(gdk_formats::pagetable::LEVEL1 == 4096 && gdk_formats::pagetable::BLOCK == 4096 && size_of::<Entry>() == 24);
    assert!(size_of::<Miss>() == 32 && MISSES == 16);
    assert!(size_of::<Args>() == 216 && size_of::<Job>() == 48 && size_of::<Rec>() == 48 && size_of::<Forget>() == 16 && size_of::<Look>() == 32);
    assert!(LOOKS == 4096 && Book::MISSES - Book::STATS == 512);
};

/// What the title's builder was asked for, once its dispatches are recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ask {
    /// A bottom level at `dest` of at most `triangles` triangles.
    Bottom { dest: u64, triangles: u32 },
    /// A top level at `dest` of at most `instances` instances.
    Top { dest: u64, instances: u32 },
    /// Whatever stood at `dest` is not known from here on.
    Forget { dest: u64 },
}

impl Ask {
    pub(crate) fn dest(self) -> u64 {
        match self {
            Ask::Bottom { dest, .. } | Ask::Top { dest, .. } | Ask::Forget { dest } => dest,
        }
    }

    /// The most bytes from its start that the kernels follow a tree of as
    /// many triangles or instances to: as many box nodes (128) as leaves (64
    /// for a triangle, 128 for an instance), with the room for more of each
    /// that a build has. The walks read all of it, so all of it is named: a
    /// tree of which a part is not costs every top level it is in.
    pub(crate) fn most_bytes(self) -> u64 {
        match self {
            Ask::Bottom { triangles, .. } => (u64::from(triangles.min(MOST_TRIANGLES)) + 128) * (128 + 64),
            Ask::Top { instances, .. } => u64::from(top_nodes(instances)) * (128 + 128),
            Ask::Forget { .. } => 0,
        }
    }
}

/// The most instance nodes, and box nodes, of a top level that are followed:
/// an instance may be split into several.
fn top_nodes(instances: u32) -> u32 {
    (4 * instances.min(MOST_INSTANCES) + 1024).min(4 * MOST_INSTANCES)
}

/// Why a structure is not valid, by bit of `why` in the kernels.
pub(crate) const WHY: [&str; 12] = [
    "unknown", "stale", "overflow", "levels", "unnamed page", "split mismatch", "matrix", "odd node", "evicted", "part of a tree",
    "outside its root box", "read half old",
];
const UNKNOWN: u32 = 1;
const EVICTED: u32 = 1 << 8;
/// The reasons of a tree that is built again by us.
const LOOK_AGAIN: u32 = 1 << 10 | 1 << 11;

/// Bytes copied to push the GPU's caches out: each is read and written, so
/// twice as much goes through them. On an M5 Max 8 MiB were enough, in a
/// command buffer that starts with the copy. In the one that wrote the tree,
/// beside another program's work on the GPU, about 1 tree in 20 had some old
/// nodes, with four times the copy too; and a new one without a copy had none
/// in one run and 2 in 5 in another. Measured, not promised by Metal.
const FLUSH: u64 = 32 << 20;
/// Frames in which a tree that the title builds where another had many
/// triangles outside its root box, and still had them when it was read once
/// more, is taken as it is: one that is built every frame would never be
/// valid. It may be another that was read half old, so it is built again by us
/// too, once in [`SEEK_AGAIN`] frames at most.
const STRAYED: u32 = 120;
/// Frames a title has to build a top level again before we do.
const TOP_AGAIN: u32 = 3;
/// Frames until trees to be built again are looked for once more, while there
/// are any.
const SEEK_AGAIN: u32 = 30;
/// Trees looked at whose build's work is not done, and the frames after which
/// one is given up: its list never ran.
const LOOKS: u32 = 4096;
const LOOK_FRAMES: u32 = 600;

/// Bottom levels with a record, and bottom-level structures at once.
const MOST_BOTTOMS: u32 = 65_536;
/// Entries of the book's hash table of records by address (a power of two).
const DIRECTORY: u32 = 131_072;
/// Entries of it looked at for one address.
const PROBES: u32 = 64;
const EMPTY: u32 = u32::MAX;
/// An entry that was given up: probing goes on past it.
const GONE: u32 = u32::MAX - 1;
/// Triangles of one bottom level; more are not taken.
const MOST_TRIANGLES: u32 = 4 << 20;
/// Triangles whose corners are written before Metal builds from them.
const BATCH: u32 = 1 << 20;
/// Passes over the box nodes left; each is at least three levels
/// (`rays_walk`).
const PASSES: usize = 11;
/// Frames between lines in the log.
const LOG_FRAMES: u32 = 600;

/// The most memory and time things are kept for.
#[derive(Clone, Copy, Debug)]
struct Limits {
    /// Bytes of ray data.
    data: u32,
    /// Bytes of bottom-level structures.
    budget: u64,
    /// Frames after which one no top level has named may go for the budget.
    cold: u32,
}

const LIMITS: Limits = Limits { data: RAY_DATA_BYTES, budget: 2 << 30, cold: 600 };

/// Every kernel's arguments (`Args` in `RAYS_SOURCE`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Args {
    table: u64,
    entries: u64,
    data: u64,
    dir: u64,
    recs: u64,
    live: u64,
    stamps: u64,
    names: u64,
    owners: u64,
    stats: u64,
    jobs: u64,
    groups: u64,
    tail: u64,
    counts: u64,
    queue: u64,
    corners: u64,
    leaves: u64,
    best: u64,
    desc: u64,
    made: u64,
    queue_most: u32,
    dir_mask: u32,
    frame: u32,
    kind: u32,
    k: u32,
    generation: u32,
    slot: u32,
    serial: u32,
    rows: u32,
    rows_most: u32,
    forgets: u32,
    pad: u32,
    looks: u64,
}

/// One tree to walk.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Job {
    va: u64,
    /// Of a look, its number.
    structure_id: u64,
    /// Its first slot among the batch's corners.
    slot0: u32,
    /// Room for leaves (triangles, or instance nodes).
    most: u32,
    nodes_most: u32,
    leaves: u32,
    rec: u32,
    structure: u32,
    serial: u32,
    flags: u32,
}

/// Of a [`Job`]'s flags: its memory has a second buffer; its corners are held
/// against the root box; it is taken whatever falls out; it is built again by
/// us; a look's tree is a top level.
const DOUBLED: u32 = 1;
const GUARD: u32 = 2;
const TAKE: u32 = 4;
const AGAIN: u32 = 8;
const TOP: u32 = 16;
/// Which look it is, from bit 8 of the flags.
const BEFORE: u32 = 0;
const AFTER: u32 = 1 << 8;
const LATER: u32 = 2 << 8;

/// What the GPU found of a tree it looked at, by number modulo [`LOOKS`].
#[repr(C)]
struct Look {
    number: u32,
    /// 1: looked at before the caches were pushed out; 2: after.
    state: u32,
    before: u32,
    after: u32,
    root: u32,
    pad: [u32; 3],
}

/// What is known of a bottom level, written by the GPU.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct Rec {
    structure_id: u64,
    base: u32,
    leaves: u32,
    structure: u32,
    serial: u32,
    root: u32,
    print: u32,
    count: u32,
    why: u32,
    /// The end of its last node seen, in units of 64 bytes from its start.
    reach: u32,
    /// Its triangles outside the root box; [`MANY`], [`CHECK`].
    outside: u32,
}

/// Of a [`Rec`]'s `outside`: more than a few; the tree was taken in spite of
/// it, and is to be built again to see whether those are its own.
const MANY: u32 = 1 << 31;
const CHECK: u32 = 1 << 30;

/// A place in title memory a kernel could not read, for the log.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Miss {
    /// Its number, from 1.
    number: u32,
    /// Index into [`READING`].
    reading: u32,
    /// Index into [`LACK`].
    lack: u32,
    /// The tree's address / 256.
    base: u32,
    /// The node's pointer in the tree, or all bits for its header.
    node: u32,
    low: u32,
    high: u32,
    /// The instance's node in the top level that names the tree, if that is
    /// what was read from.
    row: u32,
}

/// What a [`Miss`] was found reading.
const READING: [&str; 5] = [
    "a bottom level's header or root",
    "a node of a bottom level",
    "a top level's header or root",
    "a node of a top level",
    "the root of a bottom level that was read whole before, for a top level",
];
/// Why it could not be read, when it was.
const LACK: [&str; 5] = [
    "it can be read by now",
    "the address is past any title memory",
    "nothing in the 256 MiB around it is known",
    "its page was not named, or no Metal buffer held it",
    "the Metal buffer of its page does not reach it",
];
/// Misses kept between two frames, and told in a run.
const MISSES: u32 = 16;
const MOST_TOLD: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Forget {
    kind: u32,
    index: u32,
    generation: u32,
    why: u32,
}

/// Shared memory kept for the run besides the ray data: byte offsets.
struct Book;

impl Book {
    const DIR: usize = 0;
    const RECS: usize = Self::DIR + DIRECTORY as usize * 8;
    /// The serial of the structure of each index a top level may name; 0: none.
    const LIVE: usize = Self::RECS + MOST_BOTTOMS as usize * size_of::<Rec>();
    /// The frame a top level last named it in.
    const STAMPS: usize = Self::LIVE + MOST_BOTTOMS as usize * 4;
    /// A bit a structure for each entry of the ray data's top levels.
    const NAMES: usize = Self::STAMPS + MOST_BOTTOMS as usize * 4;
    const NAMES_EACH: usize = MOST_BOTTOMS as usize / 8;
    /// For each of those: which generation may write it, which did, its reach,
    /// why it was not valid.
    const OWNERS: usize = Self::NAMES + RAY_TOPS as usize * Self::NAMES_EACH;
    /// Counts: of bottom levels at 0 (valid, not, by reason), of top levels
    /// at 20, triangles at 40, inverted matrices at 41, top levels struck at
    /// 42, instances of trees not known at 43 and the last one's address /
    /// 256 at 44, instances of trees that are known and not valid at 45 and
    /// the reasons of the last one's at 46, places that could not be read at
    /// 48 and how many of those the CPU has seen at 49. Triangles outside the
    /// root box and trees that had them at 50, and at 52 of memory with a
    /// second buffer; box nodes for a root that no walk gets past at 54; the
    /// farthest coordinate outside (as bits), without and with a second
    /// buffer, at 55, and at 57 since the CPU last took them. Trees built
    /// again by us at 59, those then whole at 60. Bottom and top levels looked
    /// at before and after the caches were pushed out at 61, those that
    /// differed at 63; looked at later at 65, those that differed at 66, and
    /// those of which another tree was there by then at 67. Trees taken with
    /// many triangles outside ([`CHECK`]) at 68.
    const STATS: usize = Self::OWNERS + RAY_TOPS as usize * 16;
    /// The places that could not be read ([`Miss`]), in turn.
    const MISSES: usize = Self::STATS + 512;
    const LOOKS: usize = Self::MISSES + MISSES as usize * size_of::<Miss>();
    const BYTES: usize = Self::LOOKS + LOOKS as usize * size_of::<Look>();
}

const _: () = assert!(Book::NAMES_EACH == 2048 * 4);

/// The zeros every structure header names as its instances' contributions.
const ZEROS_AT: usize = 4096;
const HEADER_BYTES: usize = 64;

/// One dispatch of [`Stream::ray_kernels`]: `RAYS_SOURCE`'s kernels in the
/// order of the bridge.
#[derive(Clone, Copy)]
#[repr(u64)]
enum Kernel {
    Begin = 0,
    Seed = 1,
    Step = 2,
    Walk = 3,
    Rest = 4,
    Corners = 5,
    Finish = 6,
    Forget = 7,
    Open = 8,
    Clear = 9,
    Pick = 10,
    Place = 11,
    Crown = 12,
    Stand = 13,
    Look = 14,
    #[cfg(test)]
    Trace = 15,
    #[cfg(test)]
    Put = 16,
}

/// Beside the dispatch before.
fn beside(k: Kernel, threads: u32) -> [u64; 2] {
    [k as u64, u64::from(threads)]
}

/// After what the dispatches before wrote.
fn after(k: Kernel, threads: u32) -> [u64; 2] {
    [k as u64 | 1 << 8, u64::from(threads)]
}

/// As [`after`], for as many nodes as the level has.
fn level(k: Kernel) -> [u64; 2] {
    [k as u64 | 1 << 8 | 1 << 9, 0]
}

/// The steps that walk every tree on the queue.
fn levels(steps: &mut Vec<[u64; 2]>) {
    for _ in 0..PASSES {
        steps.push(after(Kernel::Step, 1));
        steps.push(level(Kernel::Walk));
    }
    steps.push(after(Kernel::Step, 1));
    steps.push(level(Kernel::Rest));
}

fn align(at: u64) -> u64 {
    at.next_multiple_of(256)
}

/// A buffer of ours that later work on the GPU may still use when nothing
/// here holds it any more.
struct Buffer(SharedBuffer);

impl Drop for Buffer {
    fn drop(&mut self) {
        super::memory::bury(self.0.handle);
    }
}

/// Memory recordings write their jobs in, given back when they go.
struct Pool {
    m: &'static Metal,
    free: Mutex<Vec<(usize, SharedBuffer)>>,
}

impl Pool {
    fn take(&self, bytes: usize) -> Option<(usize, SharedBuffer)> {
        let bytes = bytes.next_power_of_two().max(1 << 16);
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = free.iter().position(|(len, _)| *len == bytes) {
            return Some(free.swap_remove(i));
        }
        drop(free);
        self.m.new_buffer_unzeroed(bytes).map(|b| (bytes, b))
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for (_, b) in self.free.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
            super::memory::bury(b.handle);
        }
    }
}

/// Keeps what a recorded build names alive until the queue has run it.
pub(crate) struct Lease {
    memory: Option<(usize, SharedBuffer)>,
    pool: Arc<Pool>,
    /// Held, not read.
    _holds: Holds,
}

#[derive(Default)]
struct Holds {
    structures: Vec<Arc<Structure>>,
    objects: Vec<Arc<Object>>,
    buffers: Vec<Arc<Buffer>>,
    recs: Vec<Arc<()>>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        // The queue has run every execution of the recording: the memory can
        // be written again at once.
        if let Some(memory) = self.memory.take() {
            self.pool.free.lock().unwrap_or_else(|e| e.into_inner()).push(memory);
        }
    }
}

/// Free ranges of the ray data, by start.
struct Space(BTreeMap<u32, u32>);

impl Space {
    fn take(&mut self, bytes: u32) -> Option<u32> {
        let bytes = bytes.checked_next_multiple_of(256)?;
        let (&at, &len) = self.0.iter().find(|&(_, &len)| len >= bytes)?;
        self.0.remove(&at);
        if len > bytes {
            self.0.insert(at + bytes, len - bytes);
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, bytes: u32) {
        let mut len = bytes.next_multiple_of(256);
        if let Some((&before, &its)) = self.0.range(..at).next_back()
            && before + its == at
        {
            self.0.remove(&before);
            (at, len) = (before, its + len);
        }
        if let Some(its) = self.0.remove(&(at + len)) {
            len += its;
        }
        self.0.insert(at, len);
    }

    fn left(&self) -> u32 {
        self.0.values().sum()
    }
}

/// A bottom-level structure of Metal's with its leaf table.
struct Structure {
    index: u32,
    serial: u32,
    handle: Handle,
    id: u64,
    most: u32,
    bytes: u64,
    scratch: u64,
    leaves: u32,
}

/// A top-level structure of Metal's with its rows and view-heap slot.
struct Object {
    slot: u32,
    handle: Handle,
    most: u32,
    bytes: u64,
    scratch: u64,
    rows: u32,
}

/// Why an address is not known any more, for the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gone {
    /// What was built there is not known, or not of triangles.
    Asked,
    Unmapped,
    /// Another was built over it.
    Over,
    /// It was not taken ([`Counts`] say why), or another took its entry.
    NoRoom,
    Evicted,
    /// Work the GPU gave up on may have been its.
    Lost,
}

impl Gone {
    /// Its bit of [`WHY`].
    fn why(self) -> u32 {
        if self == Gone::Evicted { EVICTED } else { UNKNOWN }
    }

    fn text(self) -> &'static str {
        match self {
            Gone::Asked => "was built again unseen or not of triangles",
            Gone::Unmapped => "was unmapped",
            Gone::Over => "had another built over it",
            Gone::NoRoom => "was not taken",
            Gone::Evicted => "was evicted",
            Gone::Lost => "was lost to an error of the GPU's",
        }
    }
}

/// A bottom level's address: its record stays when it is forgotten.
struct Bottom {
    /// Why it has no structure, once it has none.
    gone: Option<Gone>,
    rec: u32,
    /// Held by recordings that write the record.
    hold: Arc<()>,
    triangles: u32,
    live: Option<Arc<Structure>>,
    /// The frame it was last seen to have triangles outside its root box in.
    strayed: Option<u32>,
}

/// A tree looked at whose build's work is not known to be done.
struct Looked {
    number: u32,
    dest: u64,
    structure: Arc<Structure>,
    rec: u32,
    hold: Arc<()>,
    frame: u32,
    /// The work that wrote it, once it was seen to have run.
    done: Option<u64>,
}

struct Top {
    k: u32,
    generation: u32,
    object: Arc<Object>,
    instances: u32,
    /// The frame it was last asked for.
    asked: u32,
}

/// A structure no ask will build in again.
struct Retired {
    structure: Arc<Structure>,
    rec: u32,
    /// The work that may still find it, once its serial is struck.
    struck: Option<u64>,
}

#[derive(Default)]
struct State {
    bottoms: BTreeMap<u64, Bottom>,
    /// Those of them with a structure ([`State::stand`], [`State::fall`]):
    /// where structures move each frame there are many more without.
    standing: BTreeSet<u64>,
    /// What those structures take.
    bytes: u64,
    tops: BTreeMap<u64, Top>,
    recs: Indices,
    structures: Indices,
    retired: Vec<Retired>,
    objects: Vec<Arc<Object>>,
    space: Option<Space>,
    work: Option<Arc<Buffer>>,
    scratch: Option<Arc<Buffer>>,
    work_len: u64,
    scratch_len: u64,
    /// Forgotten with no list at hand: the next one recorded says so.
    pending: BTreeMap<u64, Gone>,
    /// What a recording had no memory to say, for the next.
    owed: Vec<Forget>,
    serial: u32,
    frame: u32,
    /// An ask found no room since the last frame.
    starved: bool,
    /// Every record was looked at for one to give up, this frame.
    combed: bool,
    /// Command buffers that had ended in an error at the last frame.
    errors: u64,
    /// Misses there were at the last frame, and those told: tree and page.
    missed: u32,
    told: BTreeSet<(u32, u64)>,
    /// Trees that are to be built again, and the work that has to end first:
    /// what wrote them is then in memory.
    looks: Vec<(u64, u64)>,
    /// Those whose work is done, for the next recording.
    again: Vec<Ask>,
    /// Top levels that named one of them, and the frame it was built again in.
    tops_again: Vec<(u64, u32)>,
    /// Trees there were to build again at the last frame, and frames left in
    /// which their records are looked for.
    refused: u32,
    seek: u32,
    /// Trees that were taken with many triangles outside, by then.
    checks: u32,
    /// Some were found the last time: they are looked for again, as a
    /// recording that was to build one may never run.
    wanting: bool,
    /// With [`Rays::looks`]: the trees looked at, and those due once more.
    looked: Vec<Looked>,
    due: Vec<Looked>,
    look: u32,
    flusher: Option<Arc<Buffer>>,
    logged: Counts,
    windowed: (u32, Counts),
    counts: Counts,
}

impl State {
    /// `dest`'s structure is `made` from here on; the one before it.
    fn stand(&mut self, dest: u64, made: Arc<Structure>) -> Option<Arc<Structure>> {
        let b = self.bottoms.get_mut(&dest)?;
        self.bytes += made.bytes;
        self.standing.insert(dest);
        let old = b.live.replace(made)?;
        self.bytes -= old.bytes;
        Some(old)
    }

    /// `dest` has no structure from here on; its record, and the one it had.
    fn fall(&mut self, dest: u64) -> Option<(u32, Arc<Structure>)> {
        let b = self.bottoms.get_mut(&dest)?;
        let old = b.live.take()?;
        self.bytes -= old.bytes;
        self.standing.remove(&dest);
        Some((b.rec, old))
    }
}

/// Numbers handed out from 0, those given back first.
#[derive(Default)]
struct Indices {
    free: Vec<u32>,
    used: u32,
}

impl Indices {
    fn take(&mut self, most: u32) -> Option<u32> {
        self.free.pop().or_else(|| {
            let next = self.used;
            (next < most).then(|| self.used += 1).map(|()| next)
        })
    }
}

/// What happened since the start; `*_not` by reason ([`WHY`], one structure
/// can have several).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) bottoms: u32,
    pub(crate) bottoms_invalid: u32,
    pub(crate) bottoms_not: [u32; WHY.len()],
    pub(crate) tops: u32,
    pub(crate) tops_invalid: u32,
    pub(crate) tops_not: [u32; WHY.len()],
    pub(crate) triangles: u32,
    /// Matrices to the world made from the walk's, the node's own not
    /// undoing it.
    pub(crate) inverted: u32,
    /// Standing top levels a tree of which was built again or forgotten
    /// (most are built again right after).
    pub(crate) struck: u32,
    /// Asks not taken: more triangles or instances than there may be, an
    /// address no structure can have, no room left.
    pub(crate) too_many: u32,
    pub(crate) odd_asks: u32,
    pub(crate) no_room: u32,
    pub(crate) forgotten: u32,
    /// Instances of trees not known, and what became of the last one's.
    pub(crate) unknown: u32,
    pub(crate) unknown_last: &'static str,
    /// Instances of trees known not to be valid, each of which costs its top
    /// level for the tree's own reasons, and those of the last one's (bits
    /// of [`WHY`]).
    pub(crate) of_bad: u32,
    pub(crate) of_bad_last: u32,
    pub(crate) evicted: u32,
    pub(crate) old: Old,
    /// Now: structures standing, their bytes, the bytes of those waiting to
    /// go, and of ray data in use.
    pub(crate) standing: u32,
    pub(crate) standing_tops: u32,
    pub(crate) bytes: u64,
    pub(crate) retired_bytes: u64,
    pub(crate) data_bytes: u64,
}

/// Trees that may have been read half old, and what fell out of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Old {
    /// Trees read at memory with a second buffer, and how often the caches
    /// were pushed out for some.
    pub(crate) doubled: u32,
    pub(crate) flushes: u32,
    /// Triangles outside their tree's root box and trees that had them: of
    /// memory with one buffer, with a second.
    pub(crate) outside: [[u32; 2]; 2],
    /// The farthest coordinate of those, as bits.
    pub(crate) farthest: [u32; 2],
    /// Trees whose root has no box to go by.
    pub(crate) no_box: u32,
    /// Built again by us, and those that were whole then.
    pub(crate) again: [u32; 2],
    /// Bottom and top levels looked at, and those that were old before the
    /// caches were pushed out.
    pub(crate) looked: [u32; 2],
    pub(crate) before: [u32; 2],
    /// Bottom levels looked at when their work was done, those that had been
    /// read half old in spite of it, and those gone by then.
    pub(crate) later: [u32; 3],
}

impl Old {
    fn since(&self, was: &Old) -> Old {
        let two = |a: [u32; 2], b: [u32; 2]| [0, 1].map(|i| a[i].wrapping_sub(b[i]));
        Old {
            doubled: self.doubled.wrapping_sub(was.doubled),
            flushes: self.flushes.wrapping_sub(was.flushes),
            outside: [0, 1].map(|i| two(self.outside[i], was.outside[i])),
            farthest: self.farthest,
            no_box: self.no_box.wrapping_sub(was.no_box),
            again: two(self.again, was.again),
            looked: two(self.looked, was.looked),
            before: two(self.before, was.before),
            later: std::array::from_fn(|i| self.later[i].wrapping_sub(was.later[i])),
        }
    }

    pub(crate) fn line(&self) -> String {
        let [one, two] = self.outside;
        let far = |i: usize| f32::from_bits(self.farthest[i]);
        let looked = match (self.looked, self.later) {
            ([0, 0], [0, 0, 0]) => String::new(),
            ([bottoms, tops], [later, old, gone]) => format!(
                "; looked at {bottoms}+{tops} of them: old before that {}+{}, looked at {later} again when the work was done: \
                 still old after it {old}, another tree by then {gone}",
                self.before[0], self.before[1]
            ),
        };
        format!(
            "trees at memory with a second Metal buffer {}, GPU caches pushed out for them {} times{looked}; \
             triangles outside their tree's root box, left out: {} in {} trees with a second buffer (farthest coordinate {:.4e}), \
             {} in {} others ({:.4e}); trees whose root has no box to go by {}; built again for that {}, whole then {}",
            self.doubled, self.flushes, two[0], two[1], far(1), one[0], one[1], far(0), self.no_box, self.again[0], self.again[1],
        )
    }
}

impl Counts {
    /// The counts for a line about all of the switch (`crate::rays::line`).
    pub(crate) fn line(&self) -> String {
        let not = |n: u32, why: &[u32]| match crate::rays::by_reason(&WHY, why) {
            why if why.is_empty() => format!("{n} not"),
            why => format!("{n} not ({why})"),
        };
        let unknown = match self.unknown {
            0 => String::new(),
            n => format!("instances of trees not known {n}, the last of which {}; ", self.unknown_last),
        };
        let bad = match self.of_bad {
            0 => String::new(),
            n => {
                let why = std::array::from_fn::<_, { WHY.len() }, _>(|i| self.of_bad_last >> i & 1);
                format!("instances of trees not valid themselves {n}, the last of which: {}; ", crate::rays::by_reason(&WHY, &why))
            }
        };
        format!(
            "bottom levels valid {}, {}; top levels valid {}, {}, given up {} as a tree of theirs changed; {unknown}{bad}\
             not taken: too large {}, odd address {}, no room {}; forgotten {}, evicted {}; {}; standing {}+{}, {} MiB",
            self.bottoms,
            not(self.bottoms_invalid, &self.bottoms_not),
            self.tops,
            not(self.tops_invalid, &self.tops_not),
            self.struck,
            self.too_many,
            self.odd_asks,
            self.no_room,
            self.forgotten,
            self.evicted,
            self.old.line(),
            self.standing,
            self.standing_tops,
            (self.bytes + self.retired_bytes + self.data_bytes) >> 20,
        )
    }
}

pub(crate) struct Rays {
    m: &'static Metal,
    limits: Limits,
    data: SharedBuffer,
    headers: SharedBuffer,
    book: SharedBuffer,
    pool: Arc<Pool>,
    state: Mutex<State>,
    /// The caches are pushed out before trees with a second buffer are read
    /// (`MACBOX_HW_RAYS_FLUSH`).
    flush: bool,
    /// Corners are held against the root box (`MACBOX_HW_RAYS_ROOT_BOX`).
    root_box: bool,
    /// Such trees are looked at before, after and later
    /// (`MACBOX_METAL_STATS=2`).
    looks: bool,
}

static RAYS: OnceLock<Option<Rays>> = OnceLock::new();

#[cfg(test)]
static ON_FOR_TESTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
thread_local! {
    /// The test of the switch unset, beside others that turn it on.
    static NOT_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: [`ready`] without `MACBOX_HW_RAYS`, from here on.
#[cfg(test)]
pub(crate) fn turn_on_for_tests() -> bool {
    ON_FOR_TESTS.store(true, Ordering::Release);
    ready()
}

/// Tests: the switch is unset for this thread, whatever others turned on.
#[cfg(test)]
pub(crate) fn not_here() {
    NOT_HERE.set(true);
}

/// Whether `MACBOX_HW_RAYS` is set.
pub(crate) fn asked_for() -> bool {
    #[cfg(test)]
    if ON_FOR_TESTS.load(Ordering::Acquire) && !NOT_HERE.get() {
        return true;
    }
    crate::mac_switches::hw_rays() != gdk_shader::rays::HwRays::Off
}

fn rays() -> Option<&'static Rays> {
    if !asked_for() {
        return None;
    }
    RAYS.get_or_init(|| {
        let made = super::metal().ok_or_else(|| "no Metal backend".to_owned()).and_then(|m| Rays::new(m, LIMITS));
        match made {
            Ok(r) => {
                tracing::info!(
                    data_mib = r.limits.data >> 20,
                    budget_mib = r.limits.budget >> 20,
                    tops = RAY_TOPS,
                    objects = RAY_STRUCTURES,
                    "metal rays: ready to build ray-tracing structures from the title's"
                );
                Some(r)
            }
            Err(e) => {
                tracing::warn!("metal rays: off, walks read their nodes: {e}");
                None
            }
        }
    })
    .as_ref()
}

/// Whether the switch is on and the bridge made what the builds need.
pub(crate) fn ready() -> bool {
    rays().is_some()
}

/// The entries of `gdk_shader::rays::RAY_DATA` on, the same in every view
/// heap for the whole run.
pub(crate) fn heap_entries() -> Option<[Entry; RAY_SLOTS as usize]> {
    rays().map(Rays::heap_entries)
}

/// What stands at `dest`, as it was asked for (copies build it again).
pub(crate) fn known(dest: u64) -> Option<Ask> {
    rays()?.known(dest)
}

/// Records `asks` in order: the bottom levels as one batch, then each top
/// level; of several asks for one address, the last. The caller has ended
/// its pass and put a barrier before; this ends with one. `tables`: the GPU
/// addresses of a view heap twin's page table and of its entries.
pub(crate) fn record(stream: &mut Stream, keep: &mut Vec<Arc<Lease>>, tables: (u64, u64), asks: &[Ask]) {
    if let Some(r) = rays() {
        r.record(stream, keep, tables, asks);
    }
}

/// Whether something was forgotten that no recording has said yet: the next
/// one does, of whatever asks.
pub(crate) fn owes() -> bool {
    rays().is_some_and(|r| {
        let s = r.state();
        !s.pending.is_empty() || !s.owed.is_empty() || !s.again.is_empty() || !s.due.is_empty()
    })
}

/// Once a frame: what is no longer used goes, and the counts are logged.
pub(crate) fn frame() {
    if let Some(r) = rays() {
        r.frame();
    }
}

/// What happened so far.
pub(crate) fn counts() -> Counts {
    rays().map(Rays::counts).unwrap_or_default()
}

/// What became of trees that may have been read half old since the last call,
/// and the frames since then: for the summary of that time.
pub(crate) fn window() -> Option<(u32, Old)> {
    rays().map(Rays::window)
}

/// Programs by their score (`HwRays::Auto`): those that go on asking
/// queries, and those that mostly read their nodes. One that never came to a
/// top level it could ask has none.
pub(crate) fn scores() -> [usize; 2] {
    let Some(r) = rays() else { return [0; 2] };
    // SAFETY: inside the ray data, as in `Rays::word`.
    let score = |i: u32| unsafe { &*((r.data.cpu + (AT_SCORES + 4 * i) as usize) as *const AtomicU32) }.load(Ordering::Relaxed) as i32;
    [1, -1].map(|sign| (0..SCORES).filter(|&i| score(i).signum() == sign).count())
}

/// The dword of the ray data at `at`, one of the tables programs choose by
/// (`gdk_shader::rays::AT_SCORES` to `AT_REST`).
pub(crate) fn choice_word(at: u32) -> Option<&'static AtomicU32> {
    assert!((AT_SCORES..AT_REST).contains(&at) && at.is_multiple_of(4));
    // SAFETY: inside the ray data, as in `Rays::word`.
    rays().map(|r| unsafe { &*((r.data.cpu + at as usize) as *const AtomicU32) })
}

/// Whether a valid top level stands, as far as the GPU has come: a look at
/// shared memory, no wait.
pub(crate) fn any_top() -> bool {
    rays().is_some_and(Rays::any_top)
}

/// Tests: `n` rays at `of` (origin, farthest, direction, mask) through the
/// structure of the top level at `top` alone, no walk of a program's round
/// it: 4 dwords each at `out`, distance, leaf word, instance node and the
/// triangles met on the way (0 unless `all` of them are looked at in turn).
/// `memory`, 256 bytes, is the dispatch's own.
#[cfg(test)]
pub(crate) fn trace(stream: &mut Stream, memory: SharedBuffer, top: u64, [of, out]: [u64; 2], n: u32, all: bool) {
    let r = rays().expect("ready");
    let k = r.state().tops[&top].k;
    let two = |x: u64| [x as u32, (x >> 32) as u32];
    let args = [two(of), two(out), two(r.data.gpu), two(r.headers.gpu), [k, u32::from(all)], [RAY_FIRST, 0]].concat();
    // SAFETY: the caller's memory, which no work on the GPU uses yet.
    unsafe { std::ptr::copy_nonoverlapping(args.as_ptr(), memory.cpu as *mut u32, args.len()) };
    stream.ray_kernels((memory.handle, 0), (0, 0), &[beside(Kernel::Trace, n)]);
}

/// Title memory `[at, at + len)` is unmapped: structures over any of it are
/// forgotten by the next list recorded.
pub(crate) fn unmapped(at: u64, len: u64) {
    if let Some(Some(r)) = RAYS.get() {
        r.unmapped(at, len);
    }
}

impl Rays {
    fn new(m: &'static Metal, limits: Limits) -> Result<Rays, String> {
        m.rays_init(cfg!(test))?;
        let buffer = |bytes: usize| m.new_buffer(bytes).ok_or_else(|| format!("no buffer of {bytes} bytes"));
        let data = buffer(limits.data as usize)?;
        let headers = buffer((ZEROS_AT + MOST_INSTANCES as usize * 4).next_multiple_of(1 << 16))?;
        let book = buffer(Book::BYTES.next_multiple_of(1 << 16))?;
        let r = Rays {
            m,
            limits,
            data,
            headers,
            book,
            pool: Arc::new(Pool { m, free: Mutex::default() }),
            state: Mutex::new(State {
                space: Some(Space(BTreeMap::from([(AT_REST, limits.data - AT_REST)]))),
                ..Default::default()
            }),
            flush: crate::mac_switches::hw_rays_flush(),
            root_box: crate::mac_switches::hw_rays_root_box(),
            looks: crate::pipeline::profile_id::on(),
        };
        // SAFETY: inside the ray data, which nothing else has yet.
        unsafe { &*((r.data.cpu + AT_MARK as usize) as *const AtomicU32) }.store(MARK, Ordering::Relaxed);
        for i in 0..DIRECTORY as usize {
            r.pair(i).store(u64::from(EMPTY) << 32, Ordering::Relaxed);
        }
        for i in 0..RAY_STRUCTURES as usize {
            r.header(i)[1].store(headers.gpu + ZEROS_AT as u64, Ordering::Relaxed);
        }
        Ok(r)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A word of the book.
    fn word(&self, at: usize) -> &AtomicU32 {
        debug_assert!(at.is_multiple_of(4) && at < Book::BYTES);
        // SAFETY: inside the book, shared memory that lives as long as `self`
        // and that the CPU touches only as atomics.
        unsafe { &*((self.book.cpu + at) as *const AtomicU32) }
    }

    /// Entry `i` of the book's hash table: address / 256, record << 32.
    fn pair(&self, i: usize) -> &AtomicU64 {
        debug_assert!(i < DIRECTORY as usize);
        // SAFETY: as in `word`; the table is 8-byte aligned.
        unsafe { &*((self.book.cpu + Book::DIR + i * 8) as *const AtomicU64) }
    }

    /// The structure header of object `i`: its resource id, then the address
    /// of its instances' contributions.
    fn header(&self, i: usize) -> &[AtomicU64; 2] {
        debug_assert!(i < RAY_STRUCTURES as usize);
        // SAFETY: inside the headers' buffer, as in `word`.
        unsafe { &*((self.headers.cpu + i * HEADER_BYTES) as *const [AtomicU64; 2]) }
    }

    /// Word `at` of entry `k` of the ray data's top levels.
    fn top_word(&self, k: u32, at: u32) -> u32 {
        // SAFETY: inside the ray data, as in `word`.
        unsafe { &*((self.data.cpu + (AT_TOPS + k * TOP_BYTES + at) as usize) as *const AtomicU32) }.load(Ordering::Relaxed)
    }

    fn any_top(&self) -> bool {
        (0..RAY_TOPS).any(|k| self.top_word(k, 8) != 0)
    }

    fn rec_word(&self, rec: u32, at: usize) -> u32 {
        self.word(Book::RECS + rec as usize * size_of::<Rec>() + at).load(Ordering::Relaxed)
    }

    fn heap_entries(&self) -> [Entry; RAY_SLOTS as usize] {
        std::array::from_fn(|i| match i {
            0 => Entry { gpu: self.data.gpu, view: crate::descriptor::metal::stand_in_default(), metadata: u64::from(self.limits.data) },
            _ => Entry { gpu: self.headers.gpu + ((i - 1) * HEADER_BYTES) as u64, view: 0, metadata: 0 },
        })
    }

    fn known(&self, dest: u64) -> Option<Ask> {
        let s = self.state();
        if s.pending.contains_key(&dest) {
            return None;
        }
        if let Some(t) = s.tops.get(&dest) {
            return Some(Ask::Top { dest, instances: t.instances });
        }
        s.bottoms.get(&dest).filter(|b| b.live.is_some()).map(|b| Ask::Bottom { dest, triangles: b.triangles })
    }

    fn unmapped(&self, at: u64, len: u64) {
        let end = at.saturating_add(len);
        let mut s = self.state();
        let mut gone: Vec<u64> = s.standing.range(at..end).copied().collect();
        gone.extend(s.tops.range(at..end).map(|(&d, _)| d));
        gone.extend(self.over(&s, at));
        s.pending.extend(gone.into_iter().map(|d| (d, Gone::Unmapped)));
    }

    /// The structures that start before `at` and were seen to reach past it.
    fn over(&self, s: &State, at: u64) -> impl Iterator<Item = u64> + use<> {
        let past = |dest: u64, reach: u32| dest + u64::from(reach) * 64 > at;
        // Until the GPU has built it, a record or entry is of another.
        let bottom = s.standing.range(..at).next_back().and_then(|d| s.bottoms.get_key_value(d));
        let its = |d: u64, b: &Bottom| self.rec_word(b.rec, std::mem::offset_of!(Rec, base)) == (d >> 8) as u32;
        let bottom = bottom.filter(|&(&d, b)| its(d, b) && past(d, self.rec_word(b.rec, std::mem::offset_of!(Rec, reach)))).map(|(&d, _)| d);
        let owner = |t: &Top, at: usize| self.word(Book::OWNERS + t.k as usize * 16 + at).load(Ordering::Relaxed);
        let top = s.tops.range(..at).next_back();
        let top = top.filter(|&(&d, t)| owner(t, 4) == t.generation && past(d, owner(t, 8))).map(|(&d, _)| d);
        bottom.into_iter().chain(top)
    }

    /// Where `base`'s record stands in the hash table, or would.
    fn place(&self, base: u32) -> Option<(usize, bool)> {
        let first = base.wrapping_mul(2_654_435_761) >> 12;
        let mut free = None;
        for k in 0..PROBES {
            let i = (first.wrapping_add(k) & (DIRECTORY - 1)) as usize;
            let pair = self.pair(i).load(Ordering::Relaxed);
            match (pair >> 32) as u32 {
                EMPTY => return free.or(Some(i)).map(|i| (i, false)),
                GONE => free = free.or(Some(i)),
                _ if pair as u32 == base => return Some((i, true)),
                _ => {}
            }
        }
        free.map(|i| (i, false))
    }

    /// The record of address `dest`, a new one if it has none.
    fn bottom_at<'a>(&self, s: &'a mut State, dest: u64) -> Option<&'a mut Bottom> {
        if !s.bottoms.contains_key(&dest) {
            if s.recs.free.is_empty() && s.recs.used == MOST_BOTTOMS && !std::mem::replace(&mut s.combed, true) {
                self.give_up_records(s);
            }
            let base = (dest >> 8) as u32;
            let (at, _) = self.place(base)?;
            let rec = s.recs.take(MOST_BOTTOMS)?;
            self.pair(at).store(u64::from(base) | u64::from(rec) << 32, Ordering::Release);
            s.bottoms.insert(dest, Bottom { gone: None, rec, hold: Arc::default(), triangles: 0, live: None, strayed: None });
        }
        s.bottoms.get_mut(&dest)
    }

    /// Frees the records of forgotten addresses that nothing recorded writes
    /// and no structure on its way out is judged by.
    fn give_up_records(&self, s: &mut State) {
        let judged: std::collections::HashSet<u32> = s.retired.iter().map(|r| r.rec).collect();
        let (recs, pairs) = (&mut s.recs, |base| self.place(base));
        s.bottoms.retain(|&dest, b| {
            if b.live.is_some() || Arc::strong_count(&b.hold) > 1 || judged.contains(&b.rec) {
                return true;
            }
            if let Some((at, true)) = pairs((dest >> 8) as u32) {
                self.pair(at).store(u64::from(GONE) << 32, Ordering::Release);
            }
            recs.free.push(b.rec);
            false
        });
    }

    /// `dest` is not known from here on in the order of the GPU's work.
    fn forget(&self, s: &mut State, dest: u64, gone: Gone, out: &mut Vec<Forget>) {
        let why = gone.why();
        if let Some(t) = s.tops.remove(&dest) {
            out.push(Forget { kind: 1, index: t.k, generation: t.generation, why });
            s.counts.forgotten += 1;
        }
        if let Some((rec, structure)) = s.fall(dest) {
            out.push(Forget { kind: 0, index: rec, generation: 0, why });
            s.retired.push(Retired { structure, rec, struck: None });
            if gone == Gone::Evicted { s.counts.evicted += 1 } else { s.counts.forgotten += 1 }
            if let Some(b) = s.bottoms.get_mut(&dest) {
                b.gone = Some(gone);
            }
        }
    }

    /// The structure to build `dest`'s tree of at most `triangles` in: the
    /// one it has where that fits. `None`: there is no room, said in counts.
    /// `flags`: what is known of it ([`DOUBLED`], [`AGAIN`]).
    fn bottom(&self, s: &mut State, dest: u64, triangles: u32, mut flags: u32, holds: &mut Holds) -> Option<Job> {
        if triangles > MOST_TRIANGLES {
            s.counts.too_many += 1;
            return None;
        }
        let most = (triangles + 64).next_multiple_of(64);
        let frame = s.frame;
        let Some(b) = self.bottom_at(s, dest) else {
            (s.counts.no_room, s.starved) = (s.counts.no_room + 1, true);
            return None;
        };
        b.triangles = triangles;
        if self.root_box {
            flags |= GUARD;
        }
        let word = |at: usize| self.rec_word(b.rec, at);
        let whole = word(std::mem::offset_of!(Rec, why)) == 0 && word(std::mem::offset_of!(Rec, outside)) & MANY == 0;
        if flags & AGAIN != 0 || (!whole && b.strayed.is_some_and(|f| frame.wrapping_sub(f) < STRAYED)) {
            flags |= TAKE;
        }
        let (rec, hold) = (b.rec, b.hold.clone());
        let structure = match b.live.clone().filter(|l| l.most >= most && l.most / 4 <= most) {
            Some(fits) => fits,
            None => {
                let Some(made) = self.structure(s, most) else {
                    (s.counts.no_room, s.starved) = (s.counts.no_room + 1, true);
                    return None;
                };
                let old = s.stand(dest, made.clone());
                s.retired.extend(old.map(|structure| Retired { structure, rec, struck: None }));
                made
            }
        };
        let job = Job {
            va: dest,
            structure_id: structure.id,
            most: structure.most,
            nodes_most: structure.most,
            leaves: structure.leaves,
            rec,
            structure: structure.index,
            serial: structure.serial,
            flags,
            ..Default::default()
        };
        holds.structures.push(structure);
        holds.recs.push(hold);
        Some(job)
    }

    fn structure(&self, s: &mut State, most: u32) -> Option<Arc<Structure>> {
        let space = s.space.as_mut()?;
        let leaves = space.take(most * 4)?;
        let Some(index) = s.structures.take(MOST_BOTTOMS) else {
            space.give(leaves, most * 4);
            return None;
        };
        let Some(made) = self.m.ray_structure(false, most) else {
            space.give(leaves, most * 4);
            s.structures.free.push(index);
            return None;
        };
        s.serial = s.serial.wrapping_add(1).max(1);
        self.word(Book::STAMPS + index as usize * 4).store(s.frame, Ordering::Relaxed);
        self.word(Book::LIVE + index as usize * 4).store(s.serial, Ordering::Release);
        Some(Arc::new(Structure {
            index,
            serial: s.serial,
            handle: made.handle,
            id: made.resource_id,
            most,
            bytes: made.bytes,
            scratch: made.scratch,
            leaves,
        }))
    }

    /// The entry and object for the top level at `dest`; as [`Self::bottom`].
    fn top(&self, s: &mut State, dest: u64, instances: u32, forgets: &mut Vec<Forget>) -> Option<(u32, u32, Arc<Object>)> {
        if instances > MOST_INSTANCES {
            s.counts.too_many += 1;
            return None;
        }
        let frame = s.frame;
        // Nodes with a leaf for a root are not merged, so a little more.
        let need = (instances + 64).min(MOST_INSTANCES);
        if let Some(t) = s.tops.get_mut(&dest)
            && t.object.most >= need
        {
            (t.instances, t.asked) = (instances, frame);
            return Some((t.k, t.generation, t.object.clone()));
        }
        let Some(object) = self.object(s, need, s.tops.get(&dest).map_or(0, |t| t.object.most)) else {
            (s.counts.no_room, s.starved) = (s.counts.no_room + 1, true);
            return None;
        };
        if let Some(t) = s.tops.get_mut(&dest) {
            (t.object, t.instances, t.asked) = (object.clone(), instances, frame);
            return Some((t.k, t.generation, object));
        }
        if s.tops.len() == RAY_TOPS as usize
            && let Some((&oldest, _)) = s.tops.iter().min_by_key(|(_, t)| t.asked)
        {
            self.forget(s, oldest, Gone::NoRoom, forgets);
        }
        let k = (0..RAY_TOPS).find(|k| s.tops.values().all(|t| t.k != *k))?;
        s.serial = s.serial.wrapping_add(1).max(1);
        let generation = s.serial;
        self.word(Book::OWNERS + k as usize * 16).store(generation, Ordering::Release);
        s.tops.insert(dest, Top { k, generation, object: object.clone(), instances, asked: frame });
        Some((k, generation, object))
    }

    /// An object for `need` instances that no top level or recording has and
    /// no entry names, or a new one, twice as large as the last (`old`).
    fn object(&self, s: &mut State, need: u32, old: u32) -> Option<Arc<Object>> {
        let named = |slot: u32| (0..RAY_TOPS).any(|k| self.top_word(k, 8) != 0 && self.top_word(k, 20) == slot);
        let free = s.objects.iter().filter(|o| {
            o.most >= need && Arc::strong_count(o) == 1 && !named(o.slot)
        });
        if let Some(o) = free.min_by_key(|o| o.most) {
            return Some(o.clone());
        }
        let i = s.objects.len() as u32;
        if i >= RAY_STRUCTURES {
            return None;
        }
        // The last half can take any top level where there is room: the first,
        // all too small, could not leave one without an object for good.
        let own = (need + need / 4).max(2 * old).next_multiple_of(1024).min(MOST_INSTANCES);
        let sizes = [if i < RAY_STRUCTURES / 2 { own } else { MOST_INSTANCES }, own];
        let space = s.space.as_mut()?;
        let (most, rows) = sizes.into_iter().find_map(|most| space.take(most * ROW_BYTES).map(|rows| (most, rows)))?;
        let Some(made) = self.m.ray_structure(true, most) else {
            s.space.as_mut()?.give(rows, most * ROW_BYTES);
            return None;
        };
        self.header(i as usize)[0].store(made.resource_id, Ordering::Release);
        let o = Arc::new(Object { slot: RAY_FIRST + i, handle: made.handle, most, bytes: made.bytes, scratch: made.scratch, rows });
        s.objects.push(o.clone());
        Some(o)
    }

    /// Whether a standing top level names the structure of `index`.
    fn named(&self, index: u32) -> bool {
        let (word, bit) = (index as usize / 32 * 4, 1u32 << (index % 32));
        (0..RAY_TOPS as usize).any(|k| self.word(Book::NAMES + k * Book::NAMES_EACH + word).load(Ordering::Relaxed) & bit != 0)
    }

    /// The buffer kernels work in, or Metal's builds, with room for `bytes`;
    /// all work on the GPU takes turns in it.
    fn room(&self, at: &mut Option<Arc<Buffer>>, len: &mut u64, bytes: u64, holds: &mut Holds) -> Option<SharedBuffer> {
        if at.is_none() || *len < bytes {
            let want = (bytes + bytes / 4).next_multiple_of(1 << 20);
            let made = self.m.new_buffer_unzeroed(want as usize)?;
            (*at, *len) = (Some(Arc::new(Buffer(made))), want);
        }
        let b = at.as_ref()?;
        if !holds.buffers.iter().any(|h| Arc::ptr_eq(h, b)) {
            holds.buffers.push(b.clone());
        }
        Some(b.0)
    }

    /// Copies [`FLUSH`] bytes of our own in a command buffer that starts here:
    /// what the GPU wrote at any address before it is in memory then, and
    /// nothing older is left in its caches.
    fn push_out(&self, s: &mut State, stream: &mut Stream, holds: &mut Holds) {
        if s.flusher.is_none() {
            s.flusher = self.m.new_buffer_unzeroed(2 * FLUSH as usize).map(|b| Arc::new(Buffer(b)));
        }
        let Some(b) = &s.flusher else {
            tracing::warn!("metal rays: no memory to push the GPU's caches out with");
            return;
        };
        stream.commit();
        stream.copy((b.0.handle, 0), (b.0.handle, FLUSH), FLUSH);
        stream.barrier();
        holds.buffers.push(b.clone());
        s.counts.old.flushes += 1;
    }

    fn record(&self, stream: &mut Stream, keep: &mut Vec<Arc<Lease>>, tables: (u64, u64), asks: &[Ask]) {
        // Trees to build again come first: a title's ask for the same is the
        // later one. Without tables nothing can be read.
        let mut all = if tables.0 == 0 { Vec::new() } else { std::mem::take(&mut self.state().again) };
        let ours = all.len();
        all.extend(asks);
        let asks = &all[..];
        // Before our lock: the memory's own is held where memory is unmapped.
        let doubled: Vec<bool> = asks.iter().map(|a| super::memory::doubled_in(a.dest(), a.most_bytes())).collect();
        let mut state = self.state();
        let s = &mut *state;
        // Of ours none is built whose memory went since, or that another of
        // the title's now lies over: those are forgotten.
        let mut gone: BTreeSet<u64> = s.pending.keys().copied().collect();
        if ours != 0 {
            let theirs = asks[ours..].iter().filter(|a| !matches!(a, Ask::Forget { .. }));
            gone.extend(theirs.flat_map(|a| self.over(s, a.dest())));
        }
        let mut last = std::collections::HashMap::new();
        for (i, a) in asks.iter().enumerate() {
            if i >= ours || !gone.contains(&a.dest()) {
                last.insert(a.dest(), i);
            }
        }
        let (mut forgets, mut holds) = (std::mem::take(&mut s.owed), Holds::default());
        for (dest, gone) in std::mem::take(&mut s.pending) {
            if !last.contains_key(&dest) {
                self.forget(s, dest, gone, &mut forgets);
            }
        }
        let (mut bottoms, mut tops) = (Vec::new(), Vec::new());
        // Those at memory with a second buffer, to look at.
        let (mut old, mut looks) = (false, Vec::new());
        for (i, &ask) in asks.iter().enumerate() {
            let dest = ask.dest();
            if last.get(&dest) != Some(&i) {
                continue;
            }
            // It may have gone since, or have another over it.
            if i < ours && (!(s.standing.contains(&dest) || s.tops.contains_key(&dest)) || self.over(s, dest).next().is_some()) {
                continue;
            }
            let odd = !dest.is_multiple_of(256) || dest == 0 || dest >> 40 != 0;
            if odd {
                s.counts.odd_asks += 1;
                continue;
            }
            for under in self.over(s, dest) {
                // Built again by this recording, it may end sooner.
                if last.get(&under).is_some_and(|&j| !matches!(asks[j], Ask::Forget { .. })) {
                    continue;
                }
                self.forget(s, under, Gone::Over, &mut forgets);
            }
            let taken = match ask {
                Ask::Bottom { triangles, .. } => {
                    if s.tops.contains_key(&dest) {
                        self.forget(s, dest, Gone::Over, &mut forgets);
                    }
                    let flags = if doubled[i] { DOUBLED } else { 0 } | if i < ours { AGAIN } else { 0 };
                    self.bottom(s, dest, triangles, flags, &mut holds).map(|job| {
                        if i < ours {
                            self.tops_of(s, job.structure);
                        }
                        bottoms.push(job);
                    })
                }
                Ask::Top { instances, .. } => {
                    if s.standing.contains(&dest) {
                        self.forget(s, dest, Gone::Over, &mut forgets);
                    }
                    self.top(s, dest, instances, &mut forgets).map(|(k, generation, object)| {
                        s.serial = s.serial.wrapping_add(1).max(1);
                        tops.push((dest, k, generation, s.serial, top_nodes(instances), object));
                    })
                }
                Ask::Forget { .. } => None,
            };
            if taken.is_none() {
                let gone = if matches!(ask, Ask::Forget { .. }) { Gone::Asked } else { Gone::NoRoom };
                self.forget(s, dest, gone, &mut forgets);
            } else if doubled[i] {
                s.counts.old.doubled += 1;
                old = true;
                if self.looks && i >= ours {
                    looks.push(dest);
                }
            }
        }
        // A top level that made way for another of the same recording.
        tops.retain(|(dest, ..)| s.tops.contains_key(dest));
        let mut looks = if tables.0 == 0 {
            [Vec::new(), Vec::new()]
        } else {
            let tops: Vec<_> = tops.iter().map(|t| (t.0, t.4)).collect();
            self.look_jobs(s, &looks, &bottoms, &tops, &last, &mut holds)
        };
        if forgets.is_empty() && bottoms.is_empty() && tops.is_empty() && looks[1].is_empty() {
            return;
        }

        // The recording's own memory: an `Args` for each batch and top level
        // and one more for what is forgotten, the jobs, which job each 64
        // slots of corners are of.
        let mut batches = batches(&mut bottoms);
        let mut look_batches = looks.each_mut().map(|l| self::batches(l));
        // Room to work in for the largest of them, before anything says that
        // they are built.
        let (mut work_len, mut scratch_len) = (0, 0);
        for batch in &batches {
            let slots: u32 = bottoms[batch.clone()].iter().map(|j| j.most).sum();
            work_len = work_len.max(BatchRoom::of(batch.len() as u32, slots).bytes);
            scratch_len = scratch_len.max(holds.structures[batch.clone()].iter().map(|l| align(l.scratch)).sum());
        }
        for (jobs, batches) in looks.iter().zip(&look_batches) {
            for batch in batches {
                let slots = jobs[batch.clone()].iter().map(|j| j.most).sum();
                work_len = work_len.max(BatchRoom::of(batch.len() as u32, slots).corners);
            }
        }
        for (.., nodes, object) in &tops {
            work_len = work_len.max(TopRoom::of(*nodes, object.most).bytes);
            scratch_len = scratch_len.max(object.scratch);
        }
        let none = SharedBuffer { handle: 0, gpu: 0, cpu: 0 };
        let (mut work, mut scratch) = (none, none);
        if work_len != 0 {
            let rooms = self.room(&mut s.work, &mut s.work_len, work_len, &mut holds);
            match (rooms, self.room(&mut s.scratch, &mut s.scratch_len, scratch_len.max(1), &mut holds)) {
                (Some(w), Some(b)) => (work, scratch) = (w, b),
                _ => {
                    tracing::warn!(work_len, scratch_len, "metal rays: no memory to build structures in");
                    for dest in bottoms.drain(..).map(|j| j.va).chain(tops.drain(..).map(|t| t.0)) {
                        self.forget(s, dest, Gone::NoRoom, &mut forgets);
                    }
                    batches.clear();
                    look_batches = Default::default();
                }
            }
        }
        let args_each = align(size_of::<Args>() as u64) as usize;
        let jobs_at = args_each * (batches.len() + tops.len() + look_batches.iter().map(Vec::len).sum::<usize>() + 1);
        let forgets_at = jobs_at + (bottoms.len() + tops.len() + looks.iter().map(Vec::len).sum::<usize>()) * size_of::<Job>();
        let groups_at = forgets_at + forgets.len() * size_of::<Forget>();
        let groups: usize = bottoms.iter().map(|j| j.most as usize / 64).sum();
        let Some((len, memory)) = self.pool.take(groups_at + groups * 4) else {
            // Nothing is built: every address says so, once there is memory.
            tracing::warn!("metal rays: no memory for a recording's builds");
            for dest in bottoms.iter().map(|j| j.va).chain(tops.iter().map(|t| t.0)) {
                self.forget(s, dest, Gone::NoRoom, &mut forgets);
            }
            s.owed = forgets;
            return;
        };
        let write = |at: usize, bytes: &[u8]| {
            assert!(at + bytes.len() <= len);
            // SAFETY: inside the recording's memory, which nothing reads yet.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (memory.cpu + at) as *mut u8, bytes.len()) };
        };
        write(forgets_at, bytes_of(&forgets));
        let book = |at: usize| self.book.gpu + at as u64;
        let base = Args {
            table: tables.0,
            entries: tables.1,
            data: self.data.gpu,
            dir: book(Book::DIR),
            recs: book(Book::RECS),
            live: book(Book::LIVE),
            stamps: book(Book::STAMPS),
            names: book(Book::NAMES),
            owners: book(Book::OWNERS),
            stats: book(Book::STATS),
            looks: book(Book::LOOKS),
            dir_mask: DIRECTORY - 1,
            frame: s.frame,
            ..Default::default()
        };
        let mut args_used = 0;
        let mut place = |args: &Args| {
            let at = args_used * args_each;
            write(at, bytes_of(std::slice::from_ref(args)));
            args_used += 1;
            (memory.handle, at as u64)
        };
        if !forgets.is_empty() {
            let args = place(&Args { groups: memory.gpu + forgets_at as u64, ..base });
            stream.ray_kernels(args, (0, 0), &[beside(Kernel::Forget, forgets.len() as u32)]);
            stream.barrier();
        }
        let (mut job_at, mut group_at) = (jobs_at, groups_at);
        // Everything read from here on is read after the caches are pushed
        // out: the trees asked for, and the roots of those a top level names.
        for (turn, (jobs, batches)) in looks.iter().zip(look_batches).enumerate() {
            if turn == 1 && self.flush && (old || !jobs.is_empty()) {
                self.push_out(s, stream, &mut holds);
            }
            for batch in batches {
                let jobs = &jobs[batch];
                let n = jobs.len() as u32;
                let slots: u32 = jobs.iter().map(|j| j.most).sum();
                let BatchRoom { counts, queue, .. } = BatchRoom::of(n, slots);
                write(job_at, bytes_of(jobs));
                let args = place(&Args {
                    jobs: memory.gpu + job_at as u64,
                    tail: work.gpu,
                    counts: work.gpu + counts,
                    queue: work.gpu + queue,
                    queue_most: slots,
                    kind: 2,
                    ..base
                });
                job_at += size_of_val(jobs);
                let mut steps = vec![beside(Kernel::Begin, 1), after(Kernel::Seed, n)];
                levels(&mut steps);
                steps.push(after(Kernel::Look, n));
                stream.ray_kernels(args, (work.handle, LEVEL_GROUPS), &steps);
                stream.barrier();
            }
        }
        for batch in batches {
            // A job's structure is held at the same index.
            let first = batch.start;
            let jobs = &bottoms[batch];
            let n = jobs.len() as u32;
            let slots: u32 = jobs.iter().map(|j| j.most).sum();
            let BatchRoom { counts, queue, corners, .. } = BatchRoom::of(n, slots);
            let mut builds = Vec::with_capacity(jobs.len());
            let mut scratch_at = 0;
            for (j, its) in jobs.iter().zip(&holds.structures[first..]) {
                debug_assert_eq!(j.serial, its.serial);
                builds.push([its.handle, u64::from(j.most), corners + u64::from(j.slot0) * 36, scratch_at]);
                scratch_at += align(its.scratch);
            }
            write(job_at, bytes_of(jobs));
            let owners: Vec<u32> = jobs.iter().enumerate().flat_map(|(i, j)| std::iter::repeat_n(i as u32, j.most as usize / 64)).collect();
            write(group_at, bytes_of(&owners));
            let args = place(&Args {
                jobs: memory.gpu + job_at as u64,
                groups: memory.gpu + group_at as u64,
                tail: work.gpu,
                counts: work.gpu + counts,
                queue: work.gpu + queue,
                corners: work.gpu + corners,
                queue_most: slots,
                ..base
            });
            job_at += size_of_val(jobs);
            group_at += owners.len() * 4;
            let mut steps = vec![beside(Kernel::Begin, 1), after(Kernel::Seed, n)];
            levels(&mut steps);
            steps.push(after(Kernel::Corners, slots));
            stream.ray_kernels(args, (work.handle, LEVEL_GROUPS), &steps);
            stream.ray_bottoms(work.handle, scratch.handle, &builds);
            stream.ray_kernels(args, (0, 0), &[beside(Kernel::Finish, n)]);
            stream.barrier();
        }
        for (dest, k, generation, serial, nodes, object) in tops {
            let TopRoom { counts, made, best, queue, leaves, desc, .. } = TopRoom::of(nodes, object.most);
            write(job_at, bytes_of(&[Job { va: dest, most: nodes, nodes_most: nodes, ..Default::default() }]));
            let args = place(&Args {
                jobs: memory.gpu + job_at as u64,
                tail: work.gpu,
                counts: work.gpu + counts,
                queue: work.gpu + queue,
                leaves: work.gpu + leaves,
                best: work.gpu + best,
                desc: work.gpu + desc,
                made: work.gpu + made,
                queue_most: nodes,
                kind: 1,
                k,
                generation,
                slot: object.slot,
                serial,
                rows: object.rows,
                rows_most: object.most,
                ..base
            });
            job_at += size_of::<Job>();
            let mut steps = vec![beside(Kernel::Begin, 1), beside(Kernel::Open, 1), beside(Kernel::Clear, 2 * 65536 / 4), after(Kernel::Seed, 1)];
            levels(&mut steps);
            steps.extend([after(Kernel::Pick, nodes), after(Kernel::Place, nodes), after(Kernel::Crown, 1)]);
            stream.ray_kernels(args, (work.handle, LEVEL_GROUPS), &steps);
            stream.ray_top(object.handle, object.most, (work.handle, desc), (work.handle, made), (scratch.handle, 0));
            stream.ray_kernels(args, (0, 0), &[beside(Kernel::Stand, 1)]);
            stream.barrier();
            holds.objects.push(object);
        }
        keep.push(Arc::new(Lease { memory: Some((len, memory)), pool: self.pool.clone(), _holds: holds }));
    }

    /// Top levels that name the structure of `index`, or were refused for a
    /// tree that is built again now, are to be built again too.
    fn tops_of(&self, s: &mut State, index: u32) {
        let (word, bit) = (index as usize / 32 * 4, 1u32 << (index % 32));
        for (&dest, t) in &s.tops {
            let owner = |at: usize| self.word(Book::OWNERS + t.k as usize * 16 + at).load(Ordering::Relaxed);
            let names = self.word(Book::NAMES + t.k as usize * Book::NAMES_EACH + word).load(Ordering::Relaxed) & bit != 0;
            let its = names || (owner(4) == t.generation && owner(12) & LOOK_AGAIN != 0);
            if its && !s.tops_again.iter().any(|(d, _)| *d == dest) {
                s.tops_again.push((dest, s.frame));
            }
        }
    }

    /// The looks a recording takes: at the trees of `dests` before the caches
    /// are pushed out, and after it at them and at those looked at before whose
    /// work is done.
    fn look_jobs(
        &self,
        s: &mut State,
        dests: &[u64],
        bottoms: &[Job],
        tops: &[(u64, u32)],
        asked: &std::collections::HashMap<u64, usize>,
        holds: &mut Holds,
    ) -> [Vec<Job>; 2] {
        let (mut before, mut after) = (Vec::new(), Vec::new());
        for l in std::mem::take(&mut s.due) {
            // Another is there by now, or is built there by this recording.
            let same = s.bottoms.get(&l.dest).and_then(|b| b.live.as_ref()).is_some_and(|b| b.serial == l.structure.serial);
            if !same || asked.contains_key(&l.dest) {
                continue;
            }
            after.push(Job {
                va: l.dest,
                structure_id: l.number.into(),
                most: l.structure.most,
                nodes_most: l.structure.most,
                rec: l.rec,
                serial: l.structure.serial,
                flags: LATER,
                ..Default::default()
            });
            holds.structures.push(l.structure);
            holds.recs.push(l.hold);
        }
        for &dest in dests {
            if s.looked.len() >= LOOKS as usize / 2 {
                break;
            }
            s.look = s.look.wrapping_add(1).max(1);
            let number = s.look;
            let of = |most: u32, flags: u32| Job { va: dest, structure_id: number.into(), most, nodes_most: most, flags, ..Default::default() };
            let job = if let Some(j) = bottoms.iter().find(|j| j.va == dest) {
                if let Some(b) = s.bottoms.get(&dest)
                    && let Some(structure) = b.live.clone()
                {
                    s.looked.push(Looked { number, dest, structure, rec: b.rec, hold: b.hold.clone(), frame: s.frame, done: None });
                }
                of(j.most, 0)
            } else if let Some(t) = tops.iter().find(|t| t.0 == dest) {
                of(t.1, TOP)
            } else {
                continue;
            };
            before.push(Job { flags: job.flags | BEFORE, ..job });
            after.push(Job { flags: job.flags | AFTER, ..job });
        }
        [before, after]
    }

    /// Once a frame: which trees are to be built again, and which looked at
    /// once more.
    fn look_again(&self, s: &mut State) {
        let refused = self.stat(2 + 10).wrapping_add(self.stat(66));
        // A count may be seen before the record it is of.
        if std::mem::replace(&mut s.refused, refused) != refused {
            s.seek = 3;
        }
        let checks = self.stat(68);
        s.wanting |= std::mem::replace(&mut s.checks, checks) != checks;
        if s.wanting && s.frame.is_multiple_of(SEEK_AGAIN) {
            s.seek = s.seek.max(1);
        }
        if s.seek != 0 {
            s.seek -= 1;
            let rec = |b: &Bottom, at: usize| self.rec_word(b.rec, at);
            let bad = s.standing.iter().filter(|&&d| {
                s.bottoms.get(&d).is_some_and(|b| {
                    let why = rec(b, std::mem::offset_of!(Rec, why));
                    let check = why == 0 && rec(b, std::mem::offset_of!(Rec, outside)) & CHECK != 0;
                    rec(b, std::mem::offset_of!(Rec, base)) == (d >> 8) as u32 && (why & LOOK_AGAIN != 0 || check)
                })
            });
            let bad: Vec<u64> = bad.copied().collect();
            s.wanting = !bad.is_empty();
            // All that is on its way to the GPU now: what built it is of that.
            let token = super::queue::pending_token();
            let waits = |d: u64| s.looks.iter().any(|l| l.1 == d) || s.again.iter().any(|a| a.dest() == d);
            // One that was taken all the same waits until some frames after the
            // last time; one that is refused does not.
            let due = |d: u64| {
                let b = &s.bottoms[&d];
                rec(b, std::mem::offset_of!(Rec, why)) != 0 || b.strayed.is_none_or(|f| s.frame.wrapping_sub(f) >= SEEK_AGAIN)
            };
            let bad: Vec<_> = bad.into_iter().filter(|&d| !waits(d) && due(d)).map(|d| (token, d)).collect();
            for (_, d) in &bad {
                if let Some(b) = s.bottoms.get_mut(d) {
                    b.strayed = Some(s.frame);
                }
            }
            s.looks.extend(bad);
        }
        let (done, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut s.looks).into_iter().partition(|l| super::queue::token_finished(l.0));
        s.looks = rest;
        for (_, dest) in done {
            let known = s.bottoms.get(&dest).filter(|b| b.live.is_some());
            s.again.extend(known.map(|b| Ask::Bottom { dest, triangles: b.triangles }));
        }
        let frame = s.frame;
        let (tops, again) = (&s.tops, &mut s.again);
        s.tops_again.retain(|&(dest, since)| {
            let Some(t) = tops.get(&dest).filter(|t| t.asked.wrapping_sub(since) as i32 <= 0) else { return false };
            let wait = frame.wrapping_sub(since) < TOP_AGAIN;
            if !wait {
                again.push(Ask::Top { dest, instances: t.instances });
            }
            wait
        });
        for mut l in std::mem::take(&mut s.looked) {
            let at = |field: usize| {
                let at = Book::LOOKS + (l.number % LOOKS) as usize * size_of::<Look>() + field;
                self.word(at).load(Ordering::Acquire)
            };
            if l.done.is_none() && at(std::mem::offset_of!(Look, state)) == 2 && at(std::mem::offset_of!(Look, number)) == l.number {
                l.done = Some(super::queue::pending_token());
            }
            match l.done {
                Some(token) if super::queue::token_finished(token) => s.due.push(l),
                None if frame.wrapping_sub(l.frame) > LOOK_FRAMES => {}
                _ => s.looked.push(l),
            }
        }
    }

    fn frame(&self) {
        let mut state = self.state();
        let s = &mut *state;
        s.frame = s.frame.wrapping_add(1);
        s.combed = false;
        // What was to change a standing top level may never have run. Titles
        // build those again soon; a bottom level is known only once built.
        let errors = self.m.errors();
        if std::mem::replace(&mut s.errors, errors) != errors {
            tracing::warn!(errors, "hardware rays: the GPU gave up on some work; top levels are walked in software until built again");
            s.pending.extend(s.tops.keys().map(|&d| (d, Gone::Lost)));
        }
        self.look_again(s);
        self.let_go(s);
        for text in self.misses(s) {
            tracing::info!("metal rays: {text}");
        }
        let bytes = s.bytes;
        // An ask found no room: of whatever kind, some goes.
        let full = std::mem::take(&mut s.starved);
        if (bytes > self.limits.budget || full) && s.pending.is_empty() {
            let mut cold: Vec<(u32, u64, u64)> = s
                .standing
                .iter()
                .filter_map(|&d| {
                    let l = s.bottoms.get(&d)?.live.as_ref()?;
                    let age = s.frame.wrapping_sub(self.word(Book::STAMPS + l.index as usize * 4).load(Ordering::Relaxed));
                    // One that a standing top level names is in use, and
                    // would stay for it.
                    (age > self.limits.cold && age < u32::MAX / 2 && !self.named(l.index)).then_some((age, d, l.bytes))
                })
                .collect();
            cold.sort_unstable_by_key(|c| std::cmp::Reverse(c.0));
            let mut over = bytes.saturating_sub(self.limits.budget);
            let mut most = if full { MOST_BOTTOMS as usize / 16 } else { 0 };
            for (_, dest, its) in cold {
                if over == 0 && most == 0 {
                    break;
                }
                s.pending.insert(dest, Gone::Evicted);
                over = over.saturating_sub(its);
                most = most.saturating_sub(1);
            }
            // What top levels hold that are no longer built goes with them.
            if over != 0 || most != 0 {
                let oldest = s.tops.iter().min_by_key(|(_, t)| t.asked).filter(|(_, t)| s.frame.wrapping_sub(t.asked) > self.limits.cold);
                s.pending.extend(oldest.map(|(&d, _)| (d, Gone::Evicted)));
            }
        }
        if s.frame.is_multiple_of(LOG_FRAMES) {
            self.log(s);
        }
    }

    /// What the kernels could not read, as they said by the last frame (what
    /// they say now may be half written): each tree and page once a run.
    fn misses(&self, s: &mut State) -> Vec<String> {
        let stat = |i: usize| self.word(Book::STATS + i * 4);
        let (from, to) = (stat(49).load(Ordering::Relaxed), s.missed);
        s.missed = stat(48).load(Ordering::Relaxed);
        let mut out = Vec::new();
        if from == to {
            return out;
        }
        for n in (from..to).take(MISSES as usize) {
            let at = Book::MISSES + (n % MISSES) as usize * size_of::<Miss>();
            let [number, reading, lack, base, node, low, high, row] =
                std::array::from_fn(|i| self.word(at + 4 * i).load(Ordering::Relaxed));
            let m = Miss { number, reading, lack, base, node, low, high, row };
            // One of a later turn, which found its place taken.
            if m.number != n + 1 || s.told.len() >= MOST_TOLD {
                continue;
            }
            let address = u64::from(m.low) | u64::from(m.high) << 32;
            if s.told.insert((m.base, address >> 16)) {
                out.push(self.tell(s, m, address));
            }
        }
        stat(49).store(to, Ordering::Release);
        out
    }

    fn tell(&self, s: &State, m: Miss, address: u64) -> String {
        let tree = u64::from(m.base) << 8;
        let asked = match (s.bottoms.get(&tree), s.tops.get(&tree)) {
            (_, Some(t)) => Some(Ask::Top { dest: tree, instances: t.instances }),
            (Some(b), _) => Some(Ask::Bottom { dest: tree, triangles: b.triangles }),
            _ => None,
        };
        let size = match asked {
            Some(Ask::Top { instances, .. }) => format!("a top level of {instances} instances"),
            Some(Ask::Bottom { triangles, .. }) => format!("a bottom level of up to {triangles} triangles"),
            _ => "no tree known now".to_owned(),
        };
        let node = if m.node == u32::MAX { "its header".to_owned() } else { format!("node {:#x}, type {}", m.node, m.node & 7) };
        let row = if m.row == u32::MAX { String::new() } else { format!(", named by instance node {:#x} of a top level", m.row) };
        format!(
            "could not read {}: {node}{row}, at {address:#x}, {} bytes from the start of the tree at {tree:#x} ({size}, named for {} bytes): {}; now {}",
            READING.get(m.reading as usize).unwrap_or(&"?"),
            address.wrapping_sub(tree) as i64,
            asked.map_or(0, Ask::most_bytes),
            LACK.get(m.lack as usize).unwrap_or(&"?"),
            super::pages::describe(address),
        )
    }

    /// Frees retired structures nothing can name any more.
    fn let_go(&self, s: &mut State) {
        let mut retired = std::mem::take(&mut s.retired);
        retired.retain_mut(|r| {
            let l = &r.structure;
            // A recording may still build it, and its record name it then.
            if Arc::strong_count(l) > 1 {
                return true;
            }
            let Some(token) = r.struck else {
                // Until the GPU has come to the build or the forgetting that
                // retired it, top levels before that may still name it.
                let its = self.rec_word(r.rec, std::mem::offset_of!(Rec, serial)) == l.serial;
                if !its || self.rec_word(r.rec, std::mem::offset_of!(Rec, why)) != 0 {
                    self.word(Book::LIVE + l.index as usize * 4).store(0, Ordering::Release);
                    r.struck = Some(super::queue::pending_token());
                }
                return true;
            };
            if !super::queue::token_finished(token) || self.named(l.index) {
                return true;
            }
            super::memory::bury(l.handle);
            s.structures.free.push(l.index);
            if let Some(space) = &mut s.space {
                space.give(l.leaves, l.most * 4);
            }
            false
        });
        s.retired = retired;
    }

    /// Count `i` of the book.
    fn stat(&self, i: usize) -> u32 {
        self.word(Book::STATS + i * 4).load(Ordering::Relaxed)
    }

    fn window(&self) -> (u32, Old) {
        let mut state = self.state();
        let s = &mut *state;
        let (frame, was) = s.windowed;
        let now = self.count(s);
        s.windowed = (s.frame, now);
        // One set at this moment may be lost.
        let farthest = [57, 58].map(|i| self.word(Book::STATS + i * 4).swap(0, Ordering::Relaxed));
        (s.frame.wrapping_sub(frame), Old { farthest, ..now.old.since(&was.old) })
    }

    fn count(&self, s: &State) -> Counts {
        let stat = |i: usize| self.stat(i);
        let two = |i: usize| [stat(i), stat(i + 1)];
        Counts {
            bottoms: stat(0),
            bottoms_invalid: stat(1),
            bottoms_not: std::array::from_fn(|i| stat(2 + i)),
            tops: stat(20),
            tops_invalid: stat(21),
            tops_not: std::array::from_fn(|i| stat(22 + i)),
            triangles: stat(40),
            unknown: stat(43),
            unknown_last: match stat(44) {
                0 => "has no address",
                base => match s.bottoms.get(&(u64::from(base) << 8)) {
                    None => "was never seen built",
                    Some(b) if b.live.is_some() => "was built later",
                    Some(b) => b.gone.map_or("was never taken", Gone::text),
                },
            },
            of_bad: stat(45),
            of_bad_last: stat(46),
            inverted: stat(41),
            struck: stat(42),
            standing: s.standing.len() as u32,
            standing_tops: s.tops.len() as u32,
            bytes: s.bytes + s.objects.iter().map(|o| o.bytes).sum::<u64>(),
            retired_bytes: s.retired.iter().map(|r| r.structure.bytes).sum(),
            data_bytes: s.space.as_ref().map_or(0, |f| u64::from(self.limits.data - f.left())),
            old: Old {
                outside: [two(50), two(52)],
                no_box: stat(54),
                farthest: two(55),
                again: two(59),
                looked: two(61),
                before: two(63),
                later: [stat(65), stat(66), stat(67)],
                ..s.counts.old
            },
            ..s.counts
        }
    }

    fn counts(&self) -> Counts {
        self.count(&self.state())
    }

    fn log(&self, s: &mut State) {
        let (now, was) = (self.count(s), s.logged);
        let since = |now: u32, was: u32| now.wrapping_sub(was);
        let by_reason = |now: &[u32; WHY.len()], was: &[u32; WHY.len()]| {
            crate::rays::by_reason(&WHY, &std::array::from_fn::<_, { WHY.len() }, _>(|i| since(now[i], was[i])))
        };
        tracing::info!(
            bottoms = since(now.bottoms, was.bottoms),
            triangles = since(now.triangles, was.triangles),
            bottoms_invalid = format_args!("{} ({})", since(now.bottoms_invalid, was.bottoms_invalid), by_reason(&now.bottoms_not, &was.bottoms_not)),
            tops_valid = since(now.tops, was.tops),
            tops_struck = since(now.struck, was.struck),
            tops_invalid = format_args!("{} ({})", since(now.tops_invalid, was.tops_invalid), by_reason(&now.tops_not, &was.tops_not)),
            too_many = since(now.too_many, was.too_many),
            instances_of_bad_trees = since(now.of_bad, was.of_bad),
            no_room = since(now.no_room, was.no_room),
            odd_asks = since(now.odd_asks, was.odd_asks),
            forgotten = since(now.forgotten, was.forgotten),
            evicted = since(now.evicted, was.evicted),
            inverted_matrices = since(now.inverted, was.inverted),
            old = %now.old.since(&was.old).line(),
            standing = format_args!("{}+{}", now.standing, now.standing_tops),
            structures_mib = now.bytes >> 20,
            retired_mib = now.retired_bytes >> 20,
            data_mib = now.data_bytes >> 20,
            work_mib = (s.work_len + s.scratch_len) >> 20,
            "metal rays: the last {LOG_FRAMES} frames"
        );
        s.logged = now;
    }
}

impl Drop for Rays {
    fn drop(&mut self) {
        let s = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let live = s.bottoms.values().filter_map(|b| b.live.as_ref()).chain(s.retired.iter().map(|r| &r.structure));
        for handle in live.map(|l| l.handle).chain(s.objects.iter().map(|o| o.handle)) {
            super::memory::bury(handle);
        }
        for b in [&self.data, &self.headers, &self.book] {
            super::memory::bury(b.handle);
        }
    }
}

/// Where a batch of bottom levels has what in the work buffer.
struct BatchRoom {
    counts: u64,
    queue: u64,
    corners: u64,
    bytes: u64,
}

impl BatchRoom {
    fn of(jobs: u32, slots: u32) -> BatchRoom {
        let counts = 256;
        let queue = align(counts + u64::from(jobs) * 64);
        let corners = align(queue + u64::from(slots) * 8);
        BatchRoom { counts, queue, corners, bytes: corners + u64::from(slots) * 36 }
    }
}

/// The same of a top level.
struct TopRoom {
    counts: u64,
    made: u64,
    /// Two words for each index of an instance.
    best: u64,
    queue: u64,
    leaves: u64,
    desc: u64,
    bytes: u64,
}

impl TopRoom {
    fn of(nodes: u32, most: u32) -> TopRoom {
        let (counts, made, best) = (256, 512, 1024);
        let queue = best + 2 * 65536 * 4;
        let leaves = align(queue + u64::from(nodes) * 8);
        let desc = align(leaves + u64::from(nodes) * 4);
        TopRoom { counts, made, best, queue, leaves, desc, bytes: desc + u64::from(most) * 72 }
    }
}

/// Byte offset of a level's thread groups in the kernels' `Tail`.
const LEVEL_GROUPS: u64 = 16;

/// Runs of `jobs` of at most [`BATCH`] triangles, or one job, each job's
/// first slot among its run's written in.
fn batches(jobs: &mut [Job]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut slots = 0;
    for (i, j) in jobs.iter_mut().enumerate() {
        match out.last_mut() {
            Some(run) if slots + j.most <= BATCH => run.end = i + 1,
            _ => {
                out.push(i..i + 1);
                slots = 0;
            }
        }
        j.slot0 = slots;
        slots += j.most;
    }
    out
}

/// Plain structs as the bytes the GPU reads.
fn bytes_of<T: Copy>(of: &[T]) -> &[u8] {
    // SAFETY: `Args`, `Job`, `Forget` and `u32`s: no padding.
    unsafe { std::slice::from_raw_parts(of.as_ptr().cast(), size_of_val(of)) }
}

#[cfg(test)]
#[path = "rays_e2e.rs"]
mod e2e;
#[cfg(test)]
#[path = "rays_tests.rs"]
mod tests;
