//! mac: the title's enhanced barriers (`ID3D12GraphicsCommandList7::Barrier`,
//! list slot 146) on the Metal backend (`MACBOX_METAL_BARRIER_GROUPS`).
//!
//! By default each call is one barrier over everything, as
//! `ResourceBarrier` records for no barriers: every deferred clear flushed
//! into a pass of its own, the open render pass ended and a full
//! `K_BARRIER`, which stops the bridge's indirect-argument clamp batches.
//! The entries are read only for the depth textures' writable twins (last
//! point below). `global` leaves that out too.
//!
//! `parse` reads the call's `D3D12_BARRIER_GROUP`s ([`analyze`]) and records
//! what `ResourceBarrier` records for the same transitions, except buffer
//! entries: `ResourceBarrier` makes any buffer transition a full barrier,
//! `parse` only one that may order indirect arguments (below).
//! - Entries that order nothing emit nothing: read to read (COMMON access
//!   counts as a write; a texture's read needs a defined layout), the begin
//!   half of a split barrier (SyncAfter SPLIT; its end half emits) and an
//!   acquire (SyncBefore NONE with AccessBefore NO_ACCESS: no work before
//!   it to wait for). An entry from NO_ACCESS with another SyncBefore
//!   emits, since it waits for that work (placed resources sharing memory).
//! - A release (SyncAfter NONE or AccessAfter NO_ACCESS) always emits, a
//!   full barrier: what follows it is not known, and the acquire after it
//!   emits nothing. Barrier chains and memory handed from one placed
//!   resource to another keep their order this way.
//! - A buffer entry is a full barrier when it may order indirect arguments
//!   (SyncAfter ALL or EXECUTE_INDIRECT, AccessAfter COMMON or
//!   INDIRECT_ARGUMENT), else texture-only (`K_BARRIER_NO_IND`), which the
//!   clamp batches look past; a texture entry is texture-only, as
//!   `ResourceBarrier` makes texture transitions. Inside a render pass
//!   neither ends the pass; a full one makes the next graphics indirect
//!   draw end it (`Recording::prepare_render_indirect`). A texture entry
//!   ends the pass when the pass draws to that texture, and flushes only
//!   that texture's deferred clears.
//! - A depth texture moving into an UNORDERED_ACCESS layout (or access) from
//!   a defined layout, or out of one to a defined layout, syncs its
//!   writable twin as `ResourceBarrier` does on a UAV-bit change, with a
//!   barrier over everything. Only the move in may make a twin; the move
//!   out syncs one that exists, so depth-write and read-only transitions
//!   never make one. A move in from UNDEFINED copies nothing (the contents
//!   are undefined) but marks the twin as written, so what heap-indexed
//!   views write there, which the list does not see, reaches the depth
//!   texture at the move out. One that names only some subresources copies
//!   as from a defined layout: the others keep their contents.
//! - Global entries, entries naming no resource and calls that cannot be
//!   read (a null or misaligned pointer, more than [`MOST_GROUPS`] groups or
//!   [`MOST_RECORDS`] records in one, an unknown kind) are the default's
//!   barrier over everything.
//!
//! Every barrier keeps Metal's full scope (buffers and textures); only the
//! clamp batches, the open pass and the deferred clears see a difference.
//!
//! The frame summary's `barrier_groups` field counts what the calls cost on
//! the Metal stream ([`Counts`]): calls, entries by kind (`g/t/b`, not read
//! under `global`), entries that emitted nothing, full barriers (which
//! stop the clamp batches and, in compute, start a new encoder under
//! `MACBOX_METAL_DIRECT_INDIRECT_COMPUTE=2`), texture-only ones, calls that
//! emitted none, render passes the calls ended, deferred clears they
//! flushed, twin syncs and calls that could not be read. `full` and
//! `no_ind` count calls that asked for that barrier, including one the
//! stream folded into the barrier already at its end; `twin_syncs` counts
//! twins the calls synced, including ones where nothing was copied in the
//! list (on a twin's first use in a list the submission's prelude copies,
//! if anything).
//!
//! Plain std, so its tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// What is made of a call (`MACBOX_METAL_BARRIER_GROUPS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// One barrier over everything, and depth twins kept in step (default).
    Twins,
    /// `global`: one barrier over everything, nothing read.
    Global,
    /// `parse`: each entry recorded as `ResourceBarrier` records it.
    Parse,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = setting(std::env::var("MACBOX_METAL_BARRIER_GROUPS").ok().as_deref());
        match mode {
            Mode::Twins => {}
            Mode::Global => tracing::info!(
                "MACBOX_METAL_BARRIER_GROUPS=global: enhanced barriers are not read; depth textures that heap-indexed views write are not copied back at them"
            ),
            Mode::Parse => tracing::info!(
                "MACBOX_METAL_BARRIER_GROUPS=parse: enhanced barriers are read and recorded as ResourceBarrier records the same transitions (buffer entries full only where they may order indirect arguments)"
            ),
        }
        mode
    })
}

fn setting(value: Option<&str>) -> Mode {
    match value {
        Some("parse") => Mode::Parse,
        Some("global") => Mode::Global,
        _ => Mode::Twins,
    }
}

/// `D3D12_BARRIER_GROUP.Type`.
pub(crate) const GLOBAL: u32 = 0;
pub(crate) const TEXTURE: u32 = 1;
pub(crate) const BUFFER: u32 = 2;

/// More groups in one call, or records in one group, than are read: the
/// call is a barrier over everything.
pub(crate) const MOST_GROUPS: u32 = 256;
pub(crate) const MOST_RECORDS: u32 = 1024;

/// `D3D12_BARRIER_SYNC` bits read here.
pub(crate) mod sync {
    pub(crate) const NONE: u32 = 0;
    pub(crate) const ALL: u32 = 0x1;
    pub(crate) const EXECUTE_INDIRECT: u32 = 0x800;
    pub(crate) const SPLIT: u32 = 0x8000_0000;
}

/// `D3D12_BARRIER_ACCESS` bits read here.
pub(crate) mod access {
    pub(crate) const COMMON: u32 = 0;
    pub(crate) const UNORDERED_ACCESS: u32 = 0x10;
    pub(crate) const INDIRECT_ARGUMENT: u32 = 0x200;
    pub(crate) const NO_ACCESS: u32 = 0x8000_0000;
    /// Accesses that only read: vertex, constant and index buffers, depth
    /// read, shader resource, indirect argument, copy and resolve sources,
    /// acceleration structure reads and shading-rate sources.
    pub(crate) const READS: u32 = 0x1 | 0x2 | 0x4 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000 | 0x4000 | 0x1_0000;
}

/// `D3D12_BARRIER_LAYOUT` values read here.
pub(crate) mod layout {
    pub(crate) const UNDEFINED: u32 = u32::MAX;
    pub(crate) const UNORDERED_ACCESS: u32 = 3;
    pub(crate) const DIRECT_QUEUE_UNORDERED_ACCESS: u32 = 20;
    pub(crate) const COMPUTE_QUEUE_UNORDERED_ACCESS: u32 = 26;
}

/// `D3D12_BARRIER_GROUP`: the kind, the record count and the records.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Group {
    pub(crate) kind: u32,
    pub(crate) count: u32,
    pub(crate) records: *const u8,
}

/// `D3D12_GLOBAL_BARRIER`: sync and access, before and after.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GlobalRecord {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// `D3D12_BUFFER_BARRIER`: sync and access, the buffer, offset and size.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BufferRecord {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) resource: usize,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

/// `D3D12_TEXTURE_BARRIER`: sync, access and layout, the texture, its
/// subresource range (six words) and flags.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TextureRecord {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    pub(crate) resource: usize,
    pub(crate) subresources: [u32; 6],
    pub(crate) flags: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Group>() == 16);
    assert!(size_of::<GlobalRecord>() == 16);
    assert!(size_of::<BufferRecord>() == 40);
    assert!(size_of::<TextureRecord>() == 64);
};

/// What a call's entries ask for ([`analyze`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Plan<T> {
    /// Some entry needs a barrier.
    pub(crate) emit: bool,
    /// Over everything: every deferred clear flushed, the open pass ended.
    pub(crate) global: bool,
    /// A full barrier (it may order indirect arguments), else texture-only.
    pub(crate) indirect: bool,
    /// The resources named by the entries that emit.
    pub(crate) touched: Vec<usize>,
    /// The textures among them that move on from a write (for snapshots).
    pub(crate) written: Vec<usize>,
    /// Depth textures whose twin to sync, and whether towards the depth
    /// texture (out of UNORDERED_ACCESS) rather than the twin.
    pub(crate) syncs: Vec<(T, bool)>,
    /// Depth textures moving into unordered access from UNDEFINED: their
    /// twin is written next and becomes the newer side, with nothing
    /// copied into it (the contents are undefined).
    pub(crate) fresh: Vec<T>,
    /// Entries read: global, texture, buffer.
    pub(crate) entries: [u32; 3],
    /// Entries that emit nothing.
    pub(crate) elided: u32,
    /// The call could not be read: a barrier over everything.
    pub(crate) unread: bool,
}

impl<T> Default for Plan<T> {
    fn default() -> Self {
        Self {
            emit: false,
            global: false,
            indirect: false,
            touched: Vec::new(),
            written: Vec::new(),
            syncs: Vec::new(),
            fresh: Vec::new(),
            entries: [0; 3],
            elided: 0,
            unread: false,
        }
    }
}

impl<T> Plan<T> {
    pub(crate) fn everything(&mut self) {
        self.emit = true;
        self.global = true;
        self.indirect = true;
    }
}

/// What one entry asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Entry {
    /// It orders nothing.
    Nothing,
    /// A barrier. `release`: SyncAfter NONE or AccessAfter NO_ACCESS (what
    /// follows is not known). `arguments`: what follows may read indirect
    /// arguments.
    Barrier { release: bool, arguments: bool },
}

/// Whether `access` only reads (COMMON and NO_ACCESS do not).
pub(crate) fn reads(access: u32) -> bool {
    access != access::COMMON && access & !access::READS == 0
}

/// Whether a texture in `layout` with `access` is only read.
pub(crate) fn texture_reads(layout: u32, access: u32) -> bool {
    layout != layout::UNDEFINED && reads(access)
}

/// Whether a texture in `layout` with `access` may be written as an
/// unordered-access view (`D3D12_BARRIER_ACCESS_UNORDERED_ACCESS`).
fn unordered(layout: u32, access: u32) -> bool {
    matches!(
        layout,
        layout::UNORDERED_ACCESS | layout::DIRECT_QUEUE_UNORDERED_ACCESS | layout::COMPUTE_QUEUE_UNORDERED_ACCESS
    ) || (access & access::NO_ACCESS == 0 && access & access::UNORDERED_ACCESS != 0)
}

/// What an entry with `sync` and `access` (before, after) asks for;
/// `read`: whether each side only reads ([`reads`], [`texture_reads`]).
pub(crate) fn entry(sync: [u32; 2], access: [u32; 2], read: [bool; 2]) -> Entry {
    if sync[1] == sync::SPLIT || (sync[0] == sync::NONE && access[0] == access::NO_ACCESS) || (read[0] && read[1]) {
        return Entry::Nothing;
    }
    Entry::Barrier {
        release: sync[1] == sync::NONE || access[1] & access::NO_ACCESS != 0,
        arguments: sync[1] & (sync::ALL | sync::EXECUTE_INDIRECT) != 0
            || access[1] == access::COMMON
            || access[1] & access::INDIRECT_ARGUMENT != 0,
    }
}

/// The `count` records of `T` at `records`, if they can be read.
///
/// # Safety
/// A non-null, aligned `records` holds `count` `T`s.
unsafe fn records<'a, T>(records: *const u8, count: u32) -> Option<&'a [T]> {
    if records.is_null() || count > MOST_RECORDS || !(records as usize).is_multiple_of(align_of::<T>()) {
        return None;
    }
    // SAFETY: the caller's.
    Some(unsafe { std::slice::from_raw_parts(records.cast::<T>(), count as usize) })
}

/// What `count` `D3D12_BARRIER_GROUP`s at `groups` ask for. `into` looks up
/// a depth texture's twin as the texture moves into unordered access (and
/// may make it); `out_of` looks up one that exists, as it moves out.
pub(crate) fn analyze<T>(
    count: u32,
    groups: *const u8,
    mut into: impl FnMut(usize) -> Option<T>,
    mut out_of: impl FnMut(usize) -> Option<T>,
) -> Plan<T> {
    let mut plan = Plan::default();
    if count == 0 {
        return plan;
    }
    if count > MOST_GROUPS {
        plan.unread = true;
        plan.everything();
        return plan;
    }
    // SAFETY: the title passes `count` groups.
    let Some(groups) = (unsafe { records::<Group>(groups, count) }) else {
        plan.unread = true;
        plan.everything();
        return plan;
    };
    for g in groups {
        if g.count == 0 {
            continue;
        }
        match g.kind {
            GLOBAL => {
                // SAFETY: a global group holds `count` global barriers.
                let Some(list) = (unsafe { records::<GlobalRecord>(g.records, g.count) }) else {
                    plan.unread = true;
                    plan.everything();
                    continue;
                };
                for r in list {
                    plan.entries[0] += 1;
                    match entry(r.sync, r.access, r.access.map(reads)) {
                        Entry::Nothing => plan.elided += 1,
                        Entry::Barrier { .. } => plan.everything(),
                    }
                }
            }
            TEXTURE => {
                // SAFETY: a texture group holds `count` texture barriers.
                let Some(list) = (unsafe { records::<TextureRecord>(g.records, g.count) }) else {
                    plan.unread = true;
                    plan.everything();
                    continue;
                };
                for r in list {
                    plan.entries[1] += 1;
                    let [from, to] = r.layout;
                    if r.resource != 0 && r.sync[1] != sync::SPLIT {
                        let (was, will) = (unordered(from, r.access[0]), unordered(to, r.access[1]));
                        // IndexOrFirstMipLevel ~0 with NumMipLevels 0: all of them.
                        let whole = r.subresources[..2] == [u32::MAX, 0];
                        // shortcut: a twin is one unit, so unseen writes to one subresource are lost
                        // if another is drawn or cleared as depth before the first moves out;
                        // track sides per subresource when a title does this.
                        let twin = if !was && will && from == layout::UNDEFINED && whole {
                            // Nothing to bring over, but the twin is
                            // written next and must be marked newer.
                            if let Some(t) = into(r.resource) {
                                plan.fresh.push(t);
                            }
                            None
                        } else if !was && will {
                            into(r.resource).map(|t| (t, false))
                        } else if was && !will && to != layout::UNDEFINED {
                            out_of(r.resource).map(|t| (t, true))
                        } else {
                            None
                        };
                        if let Some(sync) = twin {
                            plan.syncs.push(sync);
                            plan.everything();
                        }
                    }
                    let read = [texture_reads(from, r.access[0]), texture_reads(to, r.access[1])];
                    match entry(r.sync, r.access, read) {
                        Entry::Nothing => plan.elided += 1,
                        Entry::Barrier { release, .. } => {
                            plan.emit = true;
                            plan.indirect |= release;
                            if r.resource == 0 {
                                plan.everything();
                            } else {
                                plan.touched.push(r.resource);
                                if !read[0] && from != layout::UNDEFINED {
                                    plan.written.push(r.resource);
                                }
                            }
                        }
                    }
                }
            }
            BUFFER => {
                // SAFETY: a buffer group holds `count` buffer barriers.
                let Some(list) = (unsafe { records::<BufferRecord>(g.records, g.count) }) else {
                    plan.unread = true;
                    plan.everything();
                    continue;
                };
                for r in list {
                    plan.entries[2] += 1;
                    match entry(r.sync, r.access, r.access.map(reads)) {
                        Entry::Nothing => plan.elided += 1,
                        Entry::Barrier { release, arguments } => {
                            plan.emit = true;
                            plan.indirect |= release || arguments;
                            if r.resource == 0 {
                                plan.everything();
                            } else {
                                plan.touched.push(r.resource);
                            }
                        }
                    }
                }
            }
            _ => {
                plan.unread = true;
                plan.everything();
            }
        }
    }
    plan
}

/// What one call did to the list's Metal stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Outcome {
    /// A full barrier asked for (may order indirect arguments); the stream
    /// may fold it into the barrier at its end.
    pub(crate) full: bool,
    /// A texture-only barrier asked for (`K_BARRIER_NO_IND`); likewise
    /// folded into one at the stream's end.
    pub(crate) no_indirect: bool,
    /// The call ended an open render pass.
    pub(crate) pass_ended: bool,
    /// Deferred clears the call flushed.
    pub(crate) clears: u32,
    /// Entries read (not under `global`): global, texture, buffer.
    pub(crate) entries: [u32; 3],
    /// Entries that emitted nothing.
    pub(crate) elided: u32,
    /// Depth twins synced: looked up on a move into or out of unordered
    /// access from or to a defined layout. The copy may be left to the
    /// submission's prelude, or not needed.
    pub(crate) twin_syncs: u32,
    /// The call could not be read.
    pub(crate) unread: bool,
}

/// Running totals of [`Outcome`]s, taken by the frame summary.
pub(crate) struct Counts {
    calls: AtomicU64,
    full: AtomicU64,
    no_indirect: AtomicU64,
    passes_ended: AtomicU64,
    clears: AtomicU64,
    entries: [AtomicU64; 3],
    elided: AtomicU64,
    twin_syncs: AtomicU64,
    unread: AtomicU64,
}

impl Counts {
    pub(crate) const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            full: AtomicU64::new(0),
            no_indirect: AtomicU64::new(0),
            passes_ended: AtomicU64::new(0),
            clears: AtomicU64::new(0),
            entries: [const { AtomicU64::new(0) }; 3],
            elided: AtomicU64::new(0),
            twin_syncs: AtomicU64::new(0),
            unread: AtomicU64::new(0),
        }
    }

    pub(crate) fn note(&self, o: &Outcome) {
        let add = |c: &AtomicU64, n: u64| {
            if n != 0 {
                c.fetch_add(n, Ordering::Relaxed);
            }
        };
        add(&self.calls, 1);
        add(&self.full, u64::from(o.full));
        add(&self.no_indirect, u64::from(o.no_indirect));
        add(&self.passes_ended, u64::from(o.pass_ended));
        add(&self.clears, u64::from(o.clears));
        for (c, &n) in self.entries.iter().zip(&o.entries) {
            add(c, u64::from(n));
        }
        add(&self.elided, u64::from(o.elided));
        add(&self.twin_syncs, u64::from(o.twin_syncs));
        add(&self.unread, u64::from(o.unread));
    }

    /// The totals since the last call, started again.
    pub(crate) fn take(&self) -> Taken {
        let t = |c: &AtomicU64| c.swap(0, Ordering::Relaxed);
        Taken {
            calls: t(&self.calls),
            full: t(&self.full),
            no_indirect: t(&self.no_indirect),
            passes_ended: t(&self.passes_ended),
            clears: t(&self.clears),
            entries: self.entries.each_ref().map(t),
            elided: t(&self.elided),
            twin_syncs: t(&self.twin_syncs),
            unread: t(&self.unread),
        }
    }
}

/// Totals [`Counts::take`] gives, written as the frame summary shows them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Taken {
    pub(crate) calls: u64,
    pub(crate) full: u64,
    pub(crate) no_indirect: u64,
    pub(crate) passes_ended: u64,
    pub(crate) clears: u64,
    pub(crate) entries: [u64; 3],
    pub(crate) elided: u64,
    pub(crate) twin_syncs: u64,
    pub(crate) unread: u64,
}

impl Taken {
    /// Calls that emitted no barrier.
    fn empty(&self) -> u64 {
        self.calls.saturating_sub(self.full + self.no_indirect)
    }
}

impl fmt::Display for Taken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [g, t, b] = self.entries;
        write!(
            f,
            "calls={} entries={g}/{t}/{b} elided={} full={} no_ind={} none={} passes_ended={} clears={} twin_syncs={} unread={}",
            self.calls,
            self.elided,
            self.full,
            self.no_indirect,
            self.empty(),
            self.passes_ended,
            self.clears,
            self.twin_syncs,
            self.unread
        )
    }
}

/// The Metal backend's totals.
pub(crate) static COUNTS: Counts = Counts::new();

/// [`COUNTS`] since the last call, for the frame summary.
pub(crate) fn take() -> Taken {
    COUNTS.take()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const UAV: u32 = access::UNORDERED_ACCESS;
    const SRV: u32 = 0x80;
    const RT: u32 = 0x8;
    const DS_WRITE: u32 = 0x20;
    const DS_READ: u32 = 0x40;
    const COPY_SOURCE: u32 = 0x800;
    const COMPUTE: u32 = 0x80;
    const PIXEL: u32 = 0x10;
    const L_RT: u32 = 2;
    const L_DS_WRITE: u32 = 4;
    const L_SRV: u32 = 6;
    const L_COMMON: u32 = 0;

    fn texture(sync: [u32; 2], access: [u32; 2], layout: [u32; 2], resource: usize) -> TextureRecord {
        TextureRecord { sync, access, layout, resource, subresources: [u32::MAX, 0, 0, 0, 0, 0], flags: 0 }
    }

    fn buffer(sync: [u32; 2], access: [u32; 2], resource: usize) -> BufferRecord {
        BufferRecord { sync, access, resource, offset: 0, size: u64::MAX }
    }

    fn group<T>(kind: u32, records: &[T]) -> Group {
        Group { kind, count: records.len() as u32, records: records.as_ptr().cast() }
    }

    /// The plan for `groups`, no twins anywhere.
    fn plan(groups: &[Group]) -> Plan<usize> {
        analyze(groups.len() as u32, groups.as_ptr().cast(), |_| None, |_| None)
    }

    #[test]
    fn the_switch_reads_its_two_words_and_nothing_else() {
        assert_eq!(setting(Some("parse")), Mode::Parse);
        assert_eq!(setting(Some("global")), Mode::Global);
        for v in [None, Some("1"), Some(""), Some("Parse")] {
            assert_eq!(setting(v), Mode::Twins, "{v:?}");
        }
    }

    #[test]
    fn entries_that_order_nothing_emit_nothing() {
        let tex = [
            // Read to read, layouts defined.
            texture([PIXEL, COMPUTE], [SRV, SRV | COPY_SOURCE], [L_SRV, 1], 0x100),
            texture([PIXEL, PIXEL], [DS_READ, SRV], [5, L_SRV], 0x100),
            // The begin half of a split barrier.
            texture([COMPUTE, sync::SPLIT], [UAV, SRV], [layout::UNORDERED_ACCESS, L_SRV], 0x100),
            // An acquire from UNDEFINED.
            texture([sync::NONE, COMPUTE], [access::NO_ACCESS, UAV], [layout::UNDEFINED, layout::UNORDERED_ACCESS], 0x100),
        ];
        let buf = [
            buffer([COMPUTE, PIXEL], [SRV, SRV | 0x2], 0x200),
            buffer([sync::NONE, sync::ALL], [access::NO_ACCESS, access::COMMON], 0x200),
        ];
        let glob = [GlobalRecord { sync: [COMPUTE, COMPUTE], access: [0x2 | SRV, COPY_SOURCE] }];
        let p = plan(&[group(TEXTURE, &tex), group(BUFFER, &buf), group(GLOBAL, &glob), Group { kind: TEXTURE, count: 0, records: std::ptr::null() }]);
        assert_eq!(p, Plan { entries: [1, 4, 2], elided: 7, ..Plan::default() });

        // Nothing at all: no groups, even with a null pointer.
        assert_eq!(analyze::<usize>(0, std::ptr::null(), |_| None, |_| None), Plan::default());
    }

    #[test]
    fn common_access_and_undefined_layouts_are_not_reads() {
        for (access, layout) in [([access::COMMON, SRV], [L_SRV, L_SRV]), ([SRV, access::COMMON], [L_SRV, L_SRV]), ([SRV, SRV], [layout::UNDEFINED, L_SRV])] {
            let tex = [texture([sync::ALL, sync::ALL], access, layout, 0x300)];
            let p = plan(&[group(TEXTURE, &tex)]);
            assert!(p.emit && !p.global && !p.indirect, "{access:?} {layout:?}");
            assert_eq!(p.touched, [0x300]);
        }
        let buf = [buffer([sync::ALL, PIXEL], [access::COMMON, SRV], 0x400)];
        assert!(plan(&[group(BUFFER, &buf)]).emit);
    }

    /// Release halves keep chains and memory handed between placed
    /// resources in order: they emit full barriers, writes and reads alike.
    #[test]
    fn releases_emit_full_barriers() {
        for (sync, access) in [
            ([PIXEL | 0x40, sync::NONE], [RT, access::NO_ACCESS]),
            ([COMPUTE, sync::NONE], [UAV, access::COMMON]),
            ([COMPUTE, COMPUTE], [UAV, access::NO_ACCESS]),
            // Read to NO_ACCESS: the next resource there must not be
            // written before these reads are done.
            ([PIXEL, sync::NONE], [SRV, access::NO_ACCESS]),
        ] {
            let tex = [texture(sync, access, [L_RT, L_RT], 0x500)];
            let p = plan(&[group(TEXTURE, &tex)]);
            assert!(p.emit && p.indirect && !p.global, "texture {sync:?} {access:?}");
            let buf = [buffer(sync, access, 0x600)];
            let p = plan(&[group(BUFFER, &buf)]);
            assert!(p.emit && p.indirect && !p.global, "buffer {sync:?} {access:?}");
            let glob = [GlobalRecord { sync, access }];
            let p = plan(&[group(GLOBAL, &glob)]);
            assert!(p.emit && p.indirect && p.global, "global {sync:?} {access:?}");
        }
        // From NO_ACCESS after real work: it waits for that work.
        let tex = [texture([COMPUTE, COMPUTE], [access::NO_ACCESS, UAV], [layout::UNDEFINED, layout::UNORDERED_ACCESS], 0x700)];
        assert!(plan(&[group(TEXTURE, &tex)]).emit);
        // The end half of a split barrier emits.
        let tex = [texture([sync::SPLIT, PIXEL], [UAV, SRV], [layout::UNORDERED_ACCESS, L_SRV], 0x700)];
        assert!(plan(&[group(TEXTURE, &tex)]).emit);
    }

    /// The aliasing pair: a release on one placed resource, an acquire on
    /// the next over its memory. The release is a full barrier; the
    /// acquire adds nothing.
    #[test]
    fn an_aliasing_pair_is_one_full_barrier() {
        let a = [buffer([COMPUTE, sync::NONE], [UAV, access::NO_ACCESS], 0xa00)];
        let b = [buffer([sync::NONE, COMPUTE], [access::NO_ACCESS, UAV], 0xb00)];
        let p = plan(&[group(BUFFER, &a), group(BUFFER, &b)]);
        assert_eq!(p, Plan { emit: true, indirect: true, touched: vec![0xa00], entries: [0, 0, 2], elided: 1, ..Plan::default() });
    }

    #[test]
    fn buffer_barriers_are_full_only_where_indirect_arguments_may_be_read() {
        let not = [
            buffer([COMPUTE, PIXEL], [UAV, SRV], 0x800),
            buffer([COMPUTE, COMPUTE], [UAV, UAV], 0x801),
            buffer([0x200, 0x8 | 0x2], [0x400, 0x1 | 0x2], 0x802),
        ];
        let p = plan(&[group(BUFFER, &not)]);
        assert_eq!(p, Plan { emit: true, touched: vec![0x800, 0x801, 0x802], entries: [0, 0, 3], ..Plan::default() });
        for (sync, access) in [
            ([COMPUTE, sync::EXECUTE_INDIRECT], [UAV, access::INDIRECT_ARGUMENT]),
            ([COMPUTE, sync::ALL], [UAV, SRV]),
            ([COMPUTE, PIXEL], [UAV, access::COMMON]),
            ([COMPUTE, COMPUTE], [UAV, SRV | access::INDIRECT_ARGUMENT]),
        ] {
            let buf = [buffer(sync, access, 0x900), not[0]];
            let p = plan(&[group(BUFFER, &buf)]);
            assert!(p.emit && p.indirect && !p.global, "{sync:?} {access:?}");
            assert_eq!(p.touched, [0x900, 0x800]);
        }
        // Texture transitions are texture-only, even with SyncAfter ALL.
        let tex = [texture([PIXEL | 0x40, sync::ALL], [RT, SRV], [L_RT, L_SRV], 0x901)];
        let p = plan(&[group(TEXTURE, &tex)]);
        assert!(p.emit && !p.indirect && !p.global);
    }

    #[test]
    fn global_entries_no_resource_and_unreadable_calls_are_over_everything() {
        let everything = |p: &Plan<usize>| p.emit && p.global && p.indirect;
        let glob = [GlobalRecord { sync: [COMPUTE, COMPUTE], access: [UAV, SRV] }];
        let p = plan(&[group(GLOBAL, &glob)]);
        assert!(everything(&p) && !p.unread);
        let tex = [texture([PIXEL, PIXEL], [RT, SRV], [L_RT, L_SRV], 0)];
        assert!(everything(&plan(&[group(TEXTURE, &tex)])));
        let buf = [buffer([COMPUTE, PIXEL], [UAV, SRV], 0)];
        assert!(everything(&plan(&[group(BUFFER, &buf)])));

        let unread = |p: Plan<usize>| everything(&p) && p.unread;
        assert!(unread(analyze(1, std::ptr::null(), |_| None, |_| None)));
        assert!(unread(analyze(MOST_GROUPS + 1, std::ptr::NonNull::<u8>::dangling().as_ptr(), |_| None, |_| None)));
        let words = [0u64; 4];
        assert!(unread(analyze(1, words.as_ptr().cast::<u8>().wrapping_add(4), |_| None, |_| None)));
        assert!(unread(plan(&[group(7, &buf)])));
        assert!(unread(plan(&[Group { kind: BUFFER, count: 1, records: std::ptr::null() }])));
        assert!(unread(plan(&[Group { kind: BUFFER, count: MOST_RECORDS + 1, records: buf.as_ptr().cast() }])));
    }

    /// Twins: the move into unordered access may make one (from UNDEFINED
    /// it is only marked written), the move out only syncs one that exists,
    /// and nothing else looks one up.
    #[test]
    fn depth_twins_sync_on_moves_into_and_out_of_unordered_access() {
        let depth = 0xd000usize;
        let calls = RefCell::new(Vec::new());
        let run = |records: &[TextureRecord]| {
            calls.borrow_mut().clear();
            let groups = [group(TEXTURE, records)];
            analyze(
                1,
                groups.as_ptr().cast(),
                |r| {
                    calls.borrow_mut().push(("into", r));
                    Some(r)
                },
                |r| {
                    calls.borrow_mut().push(("out_of", r));
                    Some(r)
                },
            )
        };
        let l_uav = layout::UNORDERED_ACCESS;

        let p = run(&[texture([PIXEL, COMPUTE], [SRV, UAV], [L_SRV, l_uav], depth)]);
        assert_eq!(p.syncs, [(depth, false)]);
        assert!(p.emit && p.global && p.indirect);
        assert_eq!(*calls.borrow(), [("into", depth)]);

        let p = run(&[texture([COMPUTE, PIXEL], [UAV, SRV], [l_uav, L_SRV], depth)]);
        assert_eq!(p.syncs, [(depth, true)]);
        assert!(p.emit && p.global && p.indirect);
        assert_eq!(*calls.borrow(), [("out_of", depth)]);

        // Unordered access in the common layout counts by its access bit;
        // a release out of it syncs too.
        let p = run(&[texture([COMPUTE, sync::NONE], [UAV, access::NO_ACCESS], [L_COMMON, L_SRV], depth)]);
        assert_eq!(p.syncs, [(depth, true)]);

        // The move in from UNDEFINED (the usual acquire): nothing to copy,
        // but the twin is marked written, so what heap-indexed views write
        // there reaches the depth texture at the move out. The acquire
        // itself emits nothing.
        let p = run(&[texture([sync::NONE, COMPUTE], [access::NO_ACCESS, UAV], [layout::UNDEFINED, l_uav], depth)]);
        assert_eq!(*calls.borrow(), [("into", depth)]);
        assert_eq!(p.fresh, [depth]);
        assert!(p.syncs.is_empty() && !p.emit && !p.global);
        assert_eq!(p.elided, 1);

        // One subresource of it: the others' contents are brought over.
        let mut one = texture([sync::NONE, COMPUTE], [access::NO_ACCESS, UAV], [layout::UNDEFINED, l_uav], depth);
        one.subresources = [0, 1, 2, 1, 0, 1];
        let p = run(&[one]);
        assert_eq!(p.syncs, [(depth, false)]);
        assert!(p.fresh.is_empty() && p.global);

        // No lookups: depth write to shader resource, read to read, to
        // UNDEFINED, staying in unordered access, a split's begin half.
        let p = run(&[
            texture([0x20, PIXEL], [DS_WRITE, SRV], [L_DS_WRITE, L_SRV], depth),
            texture([PIXEL, PIXEL], [DS_READ, SRV], [5, L_SRV], depth),
            texture([COMPUTE, sync::NONE], [UAV, access::NO_ACCESS], [l_uav, layout::UNDEFINED], depth),
            texture([COMPUTE, COMPUTE], [UAV, UAV], [l_uav, l_uav], depth),
            texture([COMPUTE, sync::SPLIT], [UAV, SRV], [l_uav, L_SRV], depth),
        ]);
        assert!(calls.borrow().is_empty(), "{:?}", calls.borrow());
        assert!(p.syncs.is_empty() && p.fresh.is_empty() && !p.global);
        // The depth write, the release and UAV to UAV still emit.
        assert_eq!((p.elided, p.touched.len()), (2, 3));
    }

    #[test]
    fn counts_add_up_and_start_again_when_taken() {
        let c = Counts::new();
        c.note(&Outcome { full: true, pass_ended: true, clears: 3, entries: [1, 2, 3], twin_syncs: 1, ..Default::default() });
        c.note(&Outcome { no_indirect: true, entries: [0, 1, 0], ..Default::default() });
        c.note(&Outcome { elided: 2, entries: [0, 2, 0], unread: true, ..Default::default() });
        let t = c.take();
        assert_eq!(
            t,
            Taken {
                calls: 3,
                full: 1,
                no_indirect: 1,
                passes_ended: 1,
                clears: 3,
                entries: [1, 5, 3],
                elided: 2,
                twin_syncs: 1,
                unread: 1
            }
        );
        assert_eq!(
            t.to_string(),
            "calls=3 entries=1/5/3 elided=2 full=1 no_ind=1 none=1 passes_ended=1 clears=3 twin_syncs=1 unread=1"
        );
        assert_eq!(c.take(), Taken::default());
    }
}
