//! mac: a shader-visible title heap's Metal twin (`MACBOX_GPU=metal`): an
//! array of Apple's shader-converter descriptor entries (24 bytes: GPU
//! address, texture view id, metadata) in the title's slot order, in memory
//! of ours wrapped for the GPU. Translated shaders index it at the title's
//! slot positions, as they index the D3D12 path's host heap.
//!
//! Entries come from the views the title's records name (`view_or_rest`): a
//! buffer or constant buffer is its range's GPU address (through the wraps
//! of title memory, `crate::metal::memory`) and size; a sampler, a Metal
//! sampler state (one per distinct description); a texture, its Metal
//! view's id.
//!
//! A view heap's twin also serves shaders that read title memory at
//! addresses they compute: after the title's slots, a pair of entries per
//! wrap and a page table naming them (`crate::metal::pages`), and the view
//! addresses (`gdk_shader::emit`, "View addresses"), four dwords per
//! slot as the D3D12 path's host heap keeps them. Draws and dispatches with
//! no view heap bound use a twin of our own with no title slots ([`own`]).
//!
//! As translated shaders expect of the host's heaps (`gdk_shader::emit`,
//! "Heap indices" and "Buffer views at computed heap indices"): a view
//! heap's twin has at least `HEAP_VIEWS` entries and a sampler heap's
//! `HEAP_SAMPLERS`, those past the title's slots and the pairs null (the
//! null raw views at `NULL_BUFFER_VIEW` and the index below among them), and
//! a view heap's twin keeps the view-stride table (root SRV `t255`), a dword
//! per index: the stride and integer kind of the buffer view there, 0 for
//! none. Without them shaders indexing the heap read past its end (wild
//! descriptors) and found no buffer view at computed indices.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
    VirtualAlloc, VirtualFree, VirtualQuery,
};

use super::{VIEW_TAG, View, view_or_rest};
use crate::metal::pages::{self, Ours, Table};
use crate::metal::{Handle, SamplerArgs};
use crate::object::This;

/// One entry, as the converter's runtime lays it out.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) gpu: u64,
    pub(crate) view: u64,
    pub(crate) metadata: u64,
}

/// Writes a 24-byte converter descriptor entry without exposing a torn
/// `(gpu, metadata)` pair to a concurrently executing GPU shader: zeroes
/// `metadata` first (bounds = 0), updates `view` and `gpu`, then publishes
/// the new `metadata`.
///
/// # Safety
/// `dst` must point to a valid, 8-byte-aligned `Entry` in writable memory.
pub(crate) unsafe fn write_entry(dst: *mut Entry, entry: Entry) {
    // SAFETY: `Entry` is `#[repr(C)]` of three `u64`s (8-byte aligned).
    let words = unsafe { &*(dst.cast::<[AtomicU64; 3]>()) };
    words[2].store(0, Ordering::Release);
    words[1].store(entry.view, Ordering::Relaxed);
    words[0].store(entry.gpu, Ordering::Relaxed);
    words[2].store(entry.metadata, Ordering::Release);
}

/// Sentinel stored in `MetalHeap::keys` by [`forget_uses`] so `mirror` still
/// re-syncs a forgotten slot if the title later writes or clears it, while
/// clean unwritten null slots (`0`) can be skipped without locking.
const FORGOTTEN_KEY: u64 = u64::MAX;

/// Stripes of per-slot locks on [`MetalHeap`]: concurrent `mirror` calls
/// cannot tear `entries[index]` against `keys[index]`.
const SLOT_LOCKS: usize = 256;
/// Precomputed immutable metadata for non-typed inline `View::Placed` buffer
/// shapes (`resource[0] == 1 && !typed`), cached per-thread by `shape_id` so
/// `sync_changed` mirrors placed buffer views without constructing `ViewPin`
/// or re-parsing `D3D12_*_DESC` fields.
#[derive(Clone, Copy)]
struct PlacedBufMeta {
    buf_offset: u64,
    buf_size: u64,
    stand_in: u64,
    has_host_range: bool,
    host_offset: u64,
    records_word: u32,
    stride_val: u32,
}

const PLACED_META_CACHE_LEN: usize = 256;
thread_local! {
    /// Direct-mapped cache from `shape_id` to `Option<PlacedBufMeta>` (`None`
    /// means texture or typed buffer shape: use full `write_view_in_stripe`).
    static PLACED_META_CACHE: std::cell::RefCell<Box<[Option<(u32, Option<PlacedBufMeta>)>; PLACED_META_CACHE_LEN]>> =
        std::cell::RefCell::new(Box::new([None; PLACED_META_CACHE_LEN]));
}

fn placed_buf_meta_from_shape(shape: super::inline::Shape) -> Option<PlacedBufMeta> {
    let (unordered, resource, rest) = shape;
    if resource[0] != 1 {
        return None;
    }
    let desc10: [u32; 10] = rest[..10].try_into().ok()?;
    let words_at = if unordered { 2 } else { 4 };
    let is_typed = desc10[1] == 1 && desc10[0] != 0 && (desc10[8] & 1) == 0 && desc10[words_at + 3] == 0;
    if is_typed {
        return None;
    }
    let len = placed_len(&resource, &desc10, unordered);
    let (buf_offset, buf_size) = buffer_range(&desc10, unordered, len);
    let mut desc16 = [0u32; 16];
    desc16[..10].copy_from_slice(&desc10);
    desc16[12..].copy_from_slice(&rest[10..]);
    let dummy = View::Placed(unordered, resource, desc16);
    let (has_host_range, host_offset) = match super::host::buffer_range(&dummy) {
        Some((off, _)) => (true, off),
        None => (false, 0),
    };
    let records_word = super::host::address_words(Some(&dummy), crate::shader_cache::descriptor_as_data())[2];
    let stride_val = super::host::view_stride(&dummy) | super::host::view_kind(&dummy);
    let stand = stand_in(desc10[0]).unwrap_or(0);
    Some(PlacedBufMeta {
        buf_offset,
        buf_size,
        stand_in: stand,
        has_host_range,
        host_offset,
        records_word,
        stride_val,
    })
}

#[inline]
fn placed_buf_meta(shape_id: u32) -> Option<PlacedBufMeta> {
    let slot = (shape_id as usize) & (PLACED_META_CACHE_LEN - 1);
    let hit = PLACED_META_CACHE.with(|c| match c.borrow()[slot] {
        Some((cid, meta)) if cid == shape_id => Some(meta),
        _ => None,
    });
    if let Some(meta) = hit {
        return meta;
    }
    let shape = super::inline::shape_by_id(shape_id)?;
    let meta = placed_buf_meta_from_shape(shape);
    PLACED_META_CACHE.with(|c| {
        c.borrow_mut()[slot] = Some((shape_id, meta));
    });
    meta
}

/// Chunk size (`1 << WRAP_CHUNK_SHIFT` = 1,024 slots) used by [`USES`] so
/// per-slot buffer rewrites stay lock-free once their wrap is registered in the
/// chunk, while `forget_uses` only scans chunks that touched the gone wrap.
const WRAP_CHUNK_SHIFT: usize = 10;

/// Metadata collected while building one Metal heap entry (avoids TLS traffic).
#[derive(Default)]
struct SlotMeta {
    wrap_id: u64,
    null_view: u64,
    missed_va: u64,
    texture: Option<Arc<crate::metal::texture::MetalTexture>>,
    depth: Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    texback: Option<crate::texback::SlotRef>,
    /// Underlying `MetalTexture` (including render targets) for `VIEW_CACHE`
    /// liveness/eviction validation when `wrap_id == 0 && missed_va == 0`.
    cache_owner: Option<Arc<crate::metal::texture::MetalTexture>>,
    cache_sampler: bool,
    /// The typed buffer view the entry names, which the slot then holds so
    /// [`evict_unused_typed`] leaves it alone.
    typed_view: Option<Arc<TypedView>>,
}

/// Direct-indexed sharded cache of resolved wrap-independent Metal descriptor
/// entries (texture SRVs/UAVs and samplers) keyed by `(view_index, generation)`.
/// Holds only `Weak<MetalTexture>` references checked via `!t.is_evicted()` so
/// texture eviction/re-creation never leaks VRAM or hands out stale handles, and
/// cleared by [`forget_cached_views`] whenever `descriptor::forget` retires an
/// index.
const VIEW_CACHE_SHARDS: usize = 64;

struct CachedMetalView {
    generation: u32,
    sampler: bool,
    entry: Entry,
    words: [u32; 4],
    stride_val: u32,
    null_view: u64,
    owner: Option<Weak<crate::metal::texture::MetalTexture>>,
    texture: Option<Weak<crate::metal::texture::MetalTexture>>,
    depth: Option<(Weak<crate::metal::texture::MetalTexture>, bool)>,
}

struct ResolvedCachedView {
    entry: Entry,
    words: [u32; 4],
    stride_val: u32,
    null_view: u64,
    texture: Option<Arc<crate::metal::texture::MetalTexture>>,
    depth: Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
}

static VIEW_CACHE: [RwLock<Vec<Option<CachedMetalView>>>; VIEW_CACHE_SHARDS] =
    [const { RwLock::new(Vec::new()) }; VIEW_CACHE_SHARDS];

/// Sharded cache of resolved inline `View::Placed` texture views keyed by full
/// 64-bit record `key = (generation << 32) | i` (`shape_id + address`).
/// Holds only `Weak<MetalTexture>` checked via `!t.is_evicted()` and prunes
/// dead entries when a shard grows past `PLACED_TEX_CACHE_CAP`.
const PLACED_TEX_CACHE_CAP: usize = 2048;
static PLACED_TEX_CACHE: [RwLock<Option<HashMap<u64, CachedMetalView>>>; VIEW_CACHE_SHARDS] =
    [const { RwLock::new(None) }; VIEW_CACHE_SHARDS];

#[inline]
fn placed_tex_shard(key: u64) -> usize {
    ((key ^ (key >> 16) ^ (key >> 33)) as usize) & (VIEW_CACHE_SHARDS - 1)
}

fn resolve_cached_entry(cached: &CachedMetalView, sampler: bool, frame: u64) -> Option<ResolvedCachedView> {
    if cached.sampler != sampler {
        return None;
    }
    if let Some(w) = &cached.owner {
        let t = w.upgrade()?;
        if t.is_evicted() {
            return None;
        }
        t.touch(frame);
    }
    let texture = match &cached.texture {
        Some(w) => {
            let t = w.upgrade()?;
            if t.is_evicted() {
                return None;
            }
            Some(t)
        }
        None => None,
    };
    let depth = match &cached.depth {
        Some((w, u)) => {
            let t = w.upgrade()?;
            if t.is_evicted() {
                return None;
            }
            Some((t, *u))
        }
        None => None,
    };
    Some(ResolvedCachedView {
        entry: cached.entry,
        words: cached.words,
        stride_val: cached.stride_val,
        null_view: cached.null_view,
        texture,
        depth,
    })
}

fn lookup_view_cache(i: u32, generation: u32, sampler: bool, frame: u64) -> Option<ResolvedCachedView> {
    let shard = &VIEW_CACHE[(i as usize) & (VIEW_CACHE_SHARDS - 1)];
    let vec = shard.read().unwrap_or_else(|e| e.into_inner());
    let cached = vec.get((i as usize) >> 6)?.as_ref()?;
    if cached.generation != generation {
        return None;
    }
    resolve_cached_entry(cached, sampler, frame)
}

fn lookup_placed_tex_cache(key: u64, sampler: bool, frame: u64) -> Option<ResolvedCachedView> {
    let shard = &PLACED_TEX_CACHE[placed_tex_shard(key)];
    let guard = shard.read().unwrap_or_else(|e| e.into_inner());
    let cached = guard.as_ref()?.get(&key)?;
    resolve_cached_entry(cached, sampler, frame)
}

fn insert_placed_tex_cache_batch(entries: &mut Vec<(u64, CachedMetalView)>) {
    if entries.is_empty() {
        return;
    }
    entries.sort_unstable_by_key(|(k, _)| placed_tex_shard(*k));
    let drained = std::mem::take(entries);
    let mut it = drained.into_iter().peekable();
    while let Some(&(first_k, _)) = it.peek() {
        let s = placed_tex_shard(first_k);
        let mut guard = PLACED_TEX_CACHE[s].write().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        while let Some(&(k, _)) = it.peek() {
            if placed_tex_shard(k) != s {
                break;
            }
            let (k, cached) = it.next().unwrap();
            map.insert(k, cached);
        }
        if map.len() > PLACED_TEX_CACHE_CAP {
            map.retain(|_, v| {
                v.owner
                    .as_ref()
                    .is_none_or(|w| w.upgrade().is_some_and(|t| !t.is_evicted()))
            });
            if map.len() > PLACED_TEX_CACHE_CAP * 2 {
                map.clear();
            }
        }
    }
}

fn insert_view_cache_batch(entries: &mut Vec<(u32, CachedMetalView)>, forgot_before: u64) {
    if entries.is_empty() || super::views_forgot() != forgot_before {
        entries.clear();
        return;
    }
    entries.sort_unstable_by_key(|(i, _)| (*i as usize) & (VIEW_CACHE_SHARDS - 1));
    let drained = std::mem::take(entries);
    let mut it = drained.into_iter().peekable();
    while let Some(&(first_i, _)) = it.peek() {
        let s = (first_i as usize) & (VIEW_CACHE_SHARDS - 1);
        let mut vec = VIEW_CACHE[s].write().unwrap_or_else(|e| e.into_inner());
        if super::views_forgot() != forgot_before {
            return;
        }
        while let Some(&(i, _)) = it.peek() {
            if ((i as usize) & (VIEW_CACHE_SHARDS - 1)) != s {
                break;
            }
            let (i, cached) = it.next().unwrap();
            let slot = (i as usize) >> 6;
            if vec.len() <= slot {
                vec.resize_with(slot + 1, || None);
            }
            vec[slot] = Some(cached);
        }
    }
}

/// The title made a placed texture view outside a shader-visible heap
/// (`super::mirror`): the upload of the Metal texture it views, if that is
/// made, is queued for before the next submission, as a heap slot's write
/// of the view queues it. The record is copied into a heap as bytes, where
/// the heap sync skips a slot whose record is unchanged, as that of a
/// texture placed again where one of the same shape was is
/// (`super::canonical_placed`).
pub(crate) fn queue_placed_upload(resource: &[u32; 14], desc: &[u32; 16]) {
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if resource[0] == 1 || address == 0 {
        return;
    }
    if let Some(t) = crate::resource::placed_existing(address, resource).and_then(crate::metal::texture::existing) {
        crate::metal::texture::queue_upload(&t);
    }
}

/// Clears cached Metal descriptor entries for view indices retired by `descriptor::forget`.
pub(crate) fn forget_cached_views(indices: &[u32]) {
    if indices.is_empty() {
        return;
    }
    if indices.len() == 1 {
        let i = indices[0] as usize;
        let mut vec = VIEW_CACHE[i & (VIEW_CACHE_SHARDS - 1)].write().unwrap_or_else(|e| e.into_inner());
        let slot = i >> 6;
        if let Some(entry) = vec.get_mut(slot) {
            *entry = None;
        }
        return;
    }
    let mut sorted: Vec<u32> = indices.to_vec();
    sorted.sort_unstable_by_key(|&i| (i as usize) & (VIEW_CACHE_SHARDS - 1));
    let mut pos = 0usize;
    while pos < sorted.len() {
        let s = (sorted[pos] as usize) & (VIEW_CACHE_SHARDS - 1);
        let mut end = pos + 1;
        while end < sorted.len() && ((sorted[end] as usize) & (VIEW_CACHE_SHARDS - 1)) == s {
            end += 1;
        }
        let mut vec = VIEW_CACHE[s].write().unwrap_or_else(|e| e.into_inner());
        for &i in &sorted[pos..end] {
            let slot = (i as usize) >> 6;
            if let Some(entry) = vec.get_mut(slot) {
                *entry = None;
            }
        }
        pos = end;
    }
}

/// The typed views a stripe of slots holds, by slot.
type TypedSlots = HashMap<u32, Arc<TypedView>>;

/// A title heap's Metal twin.
pub(crate) struct MetalHeap {
    sampler: bool,
    count: u32,
    entries: *mut Entry,
    bytes: usize,
    handle: Handle,
    /// The entries' GPU address.
    gpu: u64,
    /// The record key each slot was made from (generation << 32 | index;
    /// 0: null or never made).
    keys: Box<[AtomicU64]>,
    /// The wrap instance id currently referenced by each slot (0 if none),
    /// and the stand-in texture buffer id used if that wrap is forgotten.
    slot_wraps: Box<[AtomicU64]>,
    slot_nulls: Box<[AtomicU64]>,
    /// Per-chunk 8-entry lock-free cache of `wrap_id`s already registered in
    /// [`USES`] for `(self, chunk)` (`Release`-stored only after `USES` insert).
    chunk_seen: Box<[[AtomicU64; 8]]>,
    /// Per-slot stripe locks guarding `entries`/`addresses`/`strides`/`keys`
    /// and the currently-bound CPU-fed texture per slot (for `live_slots`).
    slot_locks: Box<[Mutex<HashMap<u32, Arc<crate::metal::texture::MetalTexture>>>]>,
    /// Lock-free bitset mirroring keys in `slot_locks` so non-texture slots skip HashMap lookup.
    tex_bits: Box<[AtomicU64]>,
    /// The frame of the last whole scan.
    scanned: AtomicU64,
    /// Slots made null by [`forget_uses`] waiting to be re-mirrored once new
    /// wraps arrive, and the wrap epoch when we last checked them.
    forgotten: Mutex<Vec<u32>>,
    forgotten_epoch: AtomicU64,
    /// A view heap's page table, view addresses and shared read-only view marks.
    memory: Option<(Arc<Table>, Ours, Arc<Ours>)>,
    /// A view heap's view-stride table.
    strides: Option<Ours>,
    /// Slots currently viewing a depth/stencil texture: `(texture, unordered)`.
    depth_slots: RwLock<HashMap<u32, (Arc<crate::metal::texture::MetalTexture>, bool)>>,
    /// Lock-free bitset mirroring keys in `depth_slots` so non-depth slots skip locking.
    depth_bits: Box<[AtomicU64]>,
    /// Slots holding an unordered view of a texture kind named by
    /// `crate::texback`: notes of the texture, which the slot does not
    /// hold alive ([`MetalHeap::texback_at`]).
    texback_slots: RwLock<HashMap<u32, crate::texback::SlotRef>>,
    /// Lock-free bitset mirroring keys in `texback_slots`.
    texback_bits: Box<[AtomicU64]>,
    /// Slots with entries the GPU has yet to write ([`MetalHeap::set`]).
    late_bits: Box<[AtomicU64]>,
    /// The typed buffer view each slot's entry names, in the slot's stripe
    /// (a lock taken under that stripe's `slot_locks` lock, or alone).
    typed_slots: Box<[Mutex<TypedSlots>]>,
    /// Lock-free bitset mirroring keys in `typed_slots` so other slots skip locking.
    typed_bits: Box<[AtomicU64]>,
}

// SAFETY: the entries are plain memory written slot by slot; the handle is a
// retained Metal object.
unsafe impl Send for MetalHeap {}
// SAFETY: as above.
unsafe impl Sync for MetalHeap {}

/// `n` zeros, asked for as zeroed memory: a page of it takes none until it is
/// touched. Written one by one, a heap of two million slots, most of them never
/// used, took 16 MiB for each table.
fn zeros(n: usize) -> Box<[AtomicU64]> {
    const { assert!(align_of::<AtomicU64>() == align_of::<u64>() && size_of::<AtomicU64>() == size_of::<u64>()) };
    let words: *mut [u64] = Box::into_raw(vec![0; n].into_boxed_slice());
    // SAFETY: just let go of, and an `AtomicU64` is laid out as a `u64`.
    unsafe { Box::from_raw(words as *mut [AtomicU64]) }
}

/// Tests: descriptors of a view heap whose pairs just reach the slot of the
/// ray data, which none is written to then (it is their null pair's), and
/// are all below the null views, so that every wrap can be found.
#[cfg(test)]
pub(crate) const TOO_LARGE_FOR_RAYS: u32 = gdk_shader::rays::RAY_DATA + 1 - pages::PAIR_ENTRIES;

impl MetalHeap {
    /// A twin of `count` slots, all null. Returned in `Arc` so its address is
    /// fixed in memory before any slot registers itself in [`USES`].
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Arc<MetalHeap>> {
        let m = crate::metal::metal()?;
        // A view heap's pairs after its slots (`crate::metal::pages`), below
        // the null views; at least as many entries as shaders may index.
        let (views, samplers) = (gdk_shader::emit::HEAP_VIEWS as usize, gdk_shader::emit::HEAP_SAMPLERS as usize);
        let entries_count = if sampler {
            (count as usize).max(samplers)
        } else {
            let pairs_end = count as usize + pages::PAIR_ENTRIES as usize;
            if pairs_end > gdk_shader::emit::NULL_BUFFER_VIEW as usize - 1 {
                tracing::warn!(count, "metal: a view heap too large for its pairs below the null views");
            }
            pairs_end.max(views)
        };
        let bytes = (entries_count * size_of::<Entry>()).next_multiple_of(1 << 16);
        // SAFETY: a fresh, zeroed allocation of ours.
        let entries = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<Entry>();
        if entries.is_null() {
            return None;
        }
        let Some(w) = m.wrap(entries.cast(), bytes) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(entries.cast(), 0, MEM_RELEASE) };
            return None;
        };
        let [keys, slot_wraps, slot_nulls] = [(); 3].map(|()| zeros(count as usize));
        let chunks = (count as usize).div_ceil(1 << WRAP_CHUNK_SHIFT);
        let chunk_seen = (0..chunks).map(|_| [const { AtomicU64::new(0) }; 8]).collect();
        // Every entry a null one to begin with: the title's unwritten slots
        // and indices past them read as the console reads zeroed
        // descriptors (nothing, of any type), where an entry of zeros names
        // texture or sampler id 0, which faults the GPU.
        let null = unwritten(sampler);
        for i in 0..entries_count {
            // SAFETY: inside the entries.
            unsafe { entries.add(i).write(null) };
        }
        let mut heap = MetalHeap {
            sampler,
            count,
            entries,
            bytes,
            handle: w.handle,
            gpu: w.gpu,
            keys,
            slot_wraps,
            slot_nulls,
            chunk_seen,
            slot_locks: (0..SLOT_LOCKS).map(|_| Mutex::new(HashMap::new())).collect(),
            tex_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            scanned: AtomicU64::new(u64::MAX),
            forgotten: Mutex::new(Vec::new()),
            forgotten_epoch: AtomicU64::new(0),
            memory: None,
            strides: None,
            depth_slots: RwLock::new(HashMap::new()),
            depth_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            texback_slots: RwLock::new(HashMap::new()),
            texback_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            late_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            typed_slots: (0..SLOT_LOCKS).map(|_| Mutex::new(HashMap::new())).collect(),
            typed_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        };
        if !sampler {
            // The null views shaders read where a slot holds no buffer view:
            // null raw views with a stand-in for typed accesses (a texture
            // buffer id 0 faults the GPU).
            let null = Entry { gpu: 0, view: stand_in(0).unwrap_or(0), metadata: 0 };
            for i in [gdk_shader::emit::NULL_BUFFER_VIEW - 1, gdk_shader::emit::NULL_BUFFER_VIEW] {
                if (i as usize) < entries_count {
                    // SAFETY: inside the entries.
                    unsafe { entries.add(i as usize).write(null) };
                }
            }
            // mac (`MACBOX_HW_RAYS`): the ray data and Metal's structures,
            // the same in every heap. Without them the slots read as
            // unwritten, and a walk that looks there reads its nodes.
            if let Some(rays) = crate::rays::heap_entries() {
                let first = gdk_shader::rays::RAY_DATA as usize;
                if count as usize + pages::PAIR_ENTRIES as usize > first {
                    tracing::warn!(count, "MACBOX_HW_RAYS: a view heap too large for the ray structures: its walks read their nodes");
                } else {
                    for (i, e) in rays.into_iter().enumerate() {
                        // SAFETY: inside the entries, which end past the null views.
                        unsafe { entries.add(first + i).write(e) };
                    }
                }
            }
            // Pairs are raw buffer views: stride 4.
            heap.strides = Ours::new((entries_count * 4).next_multiple_of(1 << 16));
            if let Some(strides) = &heap.strides {
                for i in count as usize..(count as usize + pages::PAIR_ENTRIES as usize).min(entries_count) {
                    // SAFETY: inside the table, a dword per entry.
                    unsafe { strides.at.cast::<u32>().add(i).write(4) };
                }
            }
            let addresses = Ours::new((entries_count * 16).next_multiple_of(1 << 16));
            let marks = pages::shared_unmarked(entries_count);
            heap.memory = pages::table(entries, count).zip(addresses).zip(marks).map(|((t, a), m)| (t, a, m));
            if heap.memory.is_none() {
                tracing::warn!(count, "metal: no page table for a view heap: its title memory reads read 0");
            }
        }
        let heap = Arc::new(heap);
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(Arc::as_ptr(&heap) as usize, Arc::downgrade(&heap));
        Some(heap)
    }

    /// A view heap's page table and view addresses (GPU addresses, the
    /// root SRVs `t0` and `t1` in the memory space).
    pub(crate) fn memory(&self) -> Option<(u64, u64)> {
        self.memory.as_ref().map(|(t, a, _)| (t.gpu(), a.gpu))
    }

    /// GPU addresses of a view heap's page table and of its entries, which
    /// the table's pairs are among: what a kernel of ours reads title memory
    /// through (`crate::metal::rays`).
    pub(crate) fn table_and_entries(&self) -> Option<(u64, u64)> {
        self.memory.as_ref().map(|(t, _, _)| (t.gpu(), self.gpu))
    }

    /// A view heap's view-stride table (GPU address, the root SRV `t255`).
    pub(crate) fn strides(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.gpu)
    }

    /// A view heap's view marks (GPU address, the root SRV `VIEW_MARKS` in
    /// the memory space): none marks anything on Metal.
    pub(crate) fn marks(&self) -> Option<u64> {
        self.memory.as_ref().map(|(_, _, m)| m.gpu)
    }

    /// A view heap's index of wrap `id`'s raw SRV (its UAV is next), else
    /// of the null pair (`crate::metal::pages`).
    pub(crate) fn pair_index(&self, id: Option<u32>) -> Option<u32> {
        self.memory.as_ref().map(|(t, _, _)| t.pair_index(id))
    }

    /// Where a view heap's pairs start among its entries.
    pub(crate) fn pair_first(&self) -> Option<u32> {
        self.memory.as_ref().map(|(t, _, _)| t.first())
    }

    /// The GPU address slot `index`'s entry names (0: none, or a texture's).
    pub(crate) fn entry_gpu(&self, index: u32) -> u64 {
        // SAFETY: inside our entries.
        if index < self.count { unsafe { (&raw const (*self.entries.add(index as usize)).gpu).read_volatile() } } else { 0 }
    }

    /// The GPU address and bytes of the buffer slot `index` views (address 0: none).
    pub(crate) fn entry_range(&self, index: u32) -> (u64, u64) {
        if index >= self.count {
            return (0, 0);
        }
        // SAFETY: inside our entries.
        let len = unsafe { (&raw const (*self.entries.add(index as usize)).metadata).read_volatile() };
        (self.entry_gpu(index), len & u64::from(u32::MAX))
    }

    /// The Metal buffer of its entries, to bind at buffer 0 or 1.
    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    /// If slot `index` views a depth/stencil texture, returns `(texture, unordered)`.
    pub(crate) fn depth_at(&self, index: u32) -> Option<(Arc<crate::metal::texture::MetalTexture>, bool)> {
        let idx = index as usize;
        if idx >= self.count as usize || (self.depth_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        self.depth_slots.read().unwrap_or_else(|e| e.into_inner()).get(&index).cloned()
    }

    /// If slot `index` holds an unordered view of a `crate::texback` texture
    /// the title has not released since, returns its title resource, held
    /// alive while the caller uses it. The slot itself takes no reference:
    /// a slot left naming a released texture is allowed while the GPU does
    /// not read it, and its texture's object is then gone.
    pub(crate) fn texback_at(&self, index: u32) -> Option<crate::resource::Held> {
        let idx = index as usize;
        if idx >= self.count as usize || (self.texback_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        let slot = *self.texback_slots.read().unwrap_or_else(|e| e.into_inner()).get(&index)?;
        crate::texback::slot_texture(slot)
    }

    /// Makes every slot's entry again where its record changed: slot `i`'s
    /// record at `start + i * step`.
    pub(crate) fn scan(&self, start: u64, step: u64) {
        // Check region readability with `source_region` (one `VirtualQuery` per
        // committed region instead of a `ReadProcessMemory` syscall per 64 KiB page).
        let mut reg_end = 0u64;
        let mut reg_ok = false;
        for i in 0..self.count {
            let at = start + u64::from(i) * step;
            if at >= reg_end {
                let (end, ok) = crate::host::source_region(at as usize);
                reg_end = end as u64;
                reg_ok = ok;
            }
            if reg_ok {
                self.mirror(i, at, false);
            }
        }
    }

    /// Re-mirrors any slots forgotten by [`forget_uses`] once new wraps have
    /// arrived since the last check.
    pub(crate) fn sync_forgotten(&self, start: u64, step: u64) {
        let epoch = crate::metal::memory::wrap_epoch();
        if self.forgotten_epoch.load(Ordering::Acquire) == epoch {
            return;
        }
        let mut slots = {
            let mut list = self.forgotten.lock().unwrap_or_else(|e| e.into_inner());
            if list.is_empty() {
                self.forgotten_epoch.store(epoch, Ordering::Release);
                return;
            }
            self.forgotten_epoch.store(epoch, Ordering::Release);
            std::mem::take(&mut *list)
        };
        slots.sort_unstable();
        slots.dedup();
        let mut reg_end = 0u64;
        let mut reg_ok = false;
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for i in slots {
            if i >= self.count {
                continue;
            }
            let at = start + u64::from(i) * step;
            if at >= reg_end {
                let (end, ok) = crate::host::source_region(at as usize);
                reg_end = end as u64;
                reg_ok = ok;
            }
            if reg_ok {
                match ranges.last_mut() {
                    Some((_, last)) if *last == i => *last = i + 1,
                    _ => ranges.push((i, i + 1)),
                }
            }
        }
        if !ranges.is_empty() {
            self.sync_ranges(&ranges, start, step);
        }
    }

    /// Whether frame `frame` has not had its whole scan yet (and takes it).
    pub(crate) fn scan_due(&self, frame: u64) -> bool {
        self.scanned.swap(frame, Ordering::Relaxed) != frame
    }

    /// Lock-free check whether slot `index` at `handle` differs from its mirrored key.
    #[inline]
    pub(crate) fn needs_mirror(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the caller passes a mapped descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let cur = self.keys[index as usize].load(Ordering::Acquire);
        !((tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0))
    }

    /// Mirrors a batch of changed `(index, handle)` slots, sorting by slot index
    /// so adjacent slots in the same stripe share one stripe lock, one `VIEWS`
    /// read lock, one `WrapCacheGuard`, and one sharded `USES` update.
    pub(crate) fn sync_indices(&self, slots: &mut [(u32, u64)]) {
        if slots.is_empty() {
            return;
        }
        if slots.len() > 1 {
            slots.sort_unstable_by_key(|&(idx, _)| idx);
            let mut w = 1usize;
            for r in 1..slots.len() {
                if slots[r].0 != slots[w - 1].0 {
                    slots[w] = slots[r];
                    w += 1;
                }
            }
            self.sync_changed(&slots[..w]);
            return;
        }
        self.sync_changed(slots);
    }

    fn scan_changed_ranges(&self, ranges: &[(u32, u32)], start: u64, step: u64) -> (Vec<(u32, u64)>, u64) {
        let mut changed = Vec::new();
        let mut scanned = 0u64;
        let step_u = step as usize;
        for &(first, last) in ranges {
            let end = last.min(self.count);
            if first >= end {
                continue;
            }
            let keys = &self.keys[first as usize..end as usize];
            scanned += keys.len() as u64;
            let mut ptr = (start + u64::from(first) * step) as *const u8;
            for (off, slot_key) in keys.iter().enumerate() {
                // SAFETY: caller verified the region containing `[first, end)` is mapped,
                // and every descriptor slot is at least 16 bytes (tag at +0, [i, gen] at +4..+12).
                let raw = unsafe { ptr.cast::<u128>().read_unaligned() };
                let expected = if (raw as u32) == VIEW_TAG { (raw >> 32) as u64 } else { 0 };
                if slot_key.load(Ordering::Relaxed) != expected {
                    changed.push((first + off as u32, ptr as u64));
                }
                // SAFETY: advancing across slots in `[first, end)`.
                ptr = unsafe { ptr.add(step_u) };
            }
        }
        (changed, scanned)
    }

    /// Mirrors changed slots across mapped slot ranges `ranges` (each `[first, last)`
    /// in ascending order), fast-skipping unchanged/clean-null slots inline and
    /// hoisting `BUILDING.read`, `WrapCacheGuard`, per-stripe locks, `VIEWS.read`,
    /// and sharded `USES` updates across all ranges.
    pub(crate) fn sync_ranges(&self, ranges: &[(u32, u32)], start: u64, step: u64) {
        let timed = crate::metal::queue::stats_timing_on();
        let (changed, scanned) = self.scan_changed_ranges(ranges, start, step);
        if changed.is_empty() {
            if timed {
                super::note_metal_sync_detail(scanned, 0, 0);
            }
            return;
        }
        let t0 = timed.then(std::time::Instant::now);
        self.sync_changed(&changed);
        if let Some(t0) = t0 {
            super::note_metal_sync_detail(scanned, changed.len() as u64, t0.elapsed().as_nanos() as u64);
        }
    }

    /// Scans `ranges` and balances the resulting changed slots across this
    /// thread and Rayon's workers along 256-slot stripe boundaries so dense
    /// dirty pages never stack onto a single worker while sibling workers scan
    /// clean pages.
    pub(crate) fn sync_ranges_parallel(&self, ranges: &[(u32, u32)], slots_n: u64, start: u64, step: u64) {
        if ranges.is_empty() {
            return;
        }
        let timed = crate::metal::queue::stats_timing_on();
        // One thread looks through 65,536 slots in half the time it takes with
        // the others, or, just woken, in a little more (`span_bench`).
        let alone = if crate::mac_switches::submitter_helps() { 65_536 } else { 32_767 };
        let (changed, scanned) = if slots_n > alone && ranges.len() >= 8 {
            let workers = rayon::current_num_threads().clamp(1, 6);
            let chunks: Vec<&[(u32, u32)]> = ranges.chunks(ranges.len().div_ceil(workers)).collect();
            let parts =
                crate::prep_cut::share(workers, chunks.len(), |i| self.scan_changed_ranges(chunks[i], start, step));
            let total_changed: usize = parts.iter().map(|(c, _)| c.len()).sum();
            let mut merged = Vec::with_capacity(total_changed);
            let mut total_scanned = 0u64;
            for (c, s) in parts {
                merged.extend(c);
                total_scanned += s;
            }
            (merged, total_scanned)
        } else {
            self.scan_changed_ranges(ranges, start, step)
        };
        if changed.is_empty() {
            if timed {
                super::note_metal_sync_detail(scanned, 0, 0);
            }
            return;
        }
        let t0 = timed.then(std::time::Instant::now);
        if changed.len() >= 256 {
            let workers = rayon::current_num_threads().clamp(1, 6);
            let target = changed.len().div_ceil(workers).max(64);
            let mut slices: Vec<&[(u32, u64)]> = Vec::with_capacity(workers);
            let mut pos = 0usize;
            while pos < changed.len() {
                let mut end = (pos + target).min(changed.len());
                // Align cut to a 256-slot stripe boundary so sibling workers do
                // not contend on the same `slot_locks` stripe.
                if end < changed.len() {
                    let stripe = changed[end - 1].0 >> 8;
                    while end < changed.len() && (changed[end].0 >> 8) == stripe {
                        end += 1;
                    }
                }
                slices.push(&changed[pos..end]);
                pos = end;
            }
            if slices.len() >= 2 {
                crate::prep_cut::share(workers, slices.len(), |i| self.sync_changed(slices[i]));
            } else {
                self.sync_changed(&changed);
            }
        } else {
            self.sync_changed(&changed);
        }
        if let Some(t0) = t0 {
            super::note_metal_sync_detail(scanned, changed.len() as u64, t0.elapsed().as_nanos() as u64);
        }
    }

    fn sync_changed(&self, changed: &[(u32, u64)]) {
        let timed = crate::metal::queue::stats_timing_on();
        let frame = crate::frame::current();
        let default_stand = stand_in(0).unwrap_or(0);
        let unwritten_entry = unwritten(self.sampler);
        if changed.len() == 1 {
            let (idx, handle) = changed[0];
            let mut drop_item = None;
            let mut rest = Vec::new();
            let mut cache_insert = Vec::new();
            let mut placed_insert = Vec::new();
            let mut forgot_before = 0u64;
            {
                let _building = crate::metal::memory::BUILDING.read();
                let _wrap_cache = crate::metal::memory::WrapCacheGuard::enter();
                let sid = (idx as usize >> 8) & (SLOT_LOCKS - 1);
                let mut stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: the caller verified the page containing `handle` is mapped.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = u64::from(generation) << 32 | u64::from(i);
                let cur = self.keys[idx as usize].load(Ordering::Acquire);
                let kind = super::inline::kind(generation);
                let noted = if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                    None
                } else if tag != VIEW_TAG || key == 0 {
                    if timed {
                        super::note_metal_sync_kinds(1, 0, 0, 0, 0, 0);
                    }
                    drop_item = self.clear_in_stripe(&mut stripe, idx, unwritten_entry);
                    None
                } else if kind == 0
                    && let Some(hit) = lookup_view_cache(i, generation, self.sampler, frame)
                {
                    if timed {
                        super::note_metal_sync_kinds(0, 0, 0, 1, 0, 0);
                    }
                    drop_item = self.write_cached_in_stripe(&mut stripe, idx, key, hit);
                    None
                } else if kind == super::inline::PLACED
                    && !self.sampler
                    && let Some(hit) = lookup_placed_tex_cache(key, self.sampler, frame)
                {
                    if timed {
                        super::note_metal_sync_kinds(0, 0, 0, 0, 1, 0);
                    }
                    drop_item = self.write_cached_in_stripe(&mut stripe, idx, key, hit);
                    None
                } else {
                    if timed {
                        super::note_metal_sync_kinds(0, 0, 0, 0, 0, 1);
                    }
                    forgot_before = super::views_forgot();
                    let view = view_or_rest(i, generation, &mut rest);
                    let epoch_before = crate::metal::memory::wrap_epoch();
                    let (d, n, cached) = self.write_view_in_stripe(&mut stripe, idx, key, generation, view, epoch_before);
                    drop_item = d;
                    if let Some(c) = cached {
                        if kind == 0 {
                            cache_insert.push((i, c));
                        } else if kind == super::inline::PLACED {
                            placed_insert.push((key, c));
                        }
                    }
                    n
                };
                drop(stripe);
                if !cache_insert.is_empty() {
                    insert_view_cache_batch(&mut cache_insert, forgot_before);
                }
                if !placed_insert.is_empty() {
                    insert_placed_tex_cache_batch(&mut placed_insert);
                }
                if let Some((wrap_id, chunk)) = noted {
                    self.note_use_chunk(wrap_id, chunk);
                }
            }
            drop((drop_item, rest));
            return;
        }
        let mut drops = Vec::new();
        let mut rest = Vec::new();
        let (mut k_clr, mut k_cbv, mut k_plc, mut k_vhit, mut k_phit, mut k_miss) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        {
            let _building = crate::metal::memory::BUILDING.read();
            let _wrap_cache = crate::metal::memory::WrapCacheGuard::enter();
            let mut noted: Vec<(u64, u32)> = Vec::new();
            let mut stripe_live: Vec<(u32, u64, u32, u32)> = Vec::new();
            let mut batch_keys: Vec<(u32, u32)> = Vec::new();
            let mut cache_inserts: Vec<(u32, CachedMetalView)> = Vec::new();
            let mut placed_inserts: Vec<(u64, CachedMetalView)> = Vec::new();
            let epoch_before = crate::metal::memory::wrap_epoch();
            let mut last_chunk_wrap: (u32, u64) = (u32::MAX, 0);
            let mut pos = 0usize;
            while pos < changed.len() {
                let sid = (changed[pos].0 as usize >> 8) & (SLOT_LOCKS - 1);
                let mut end_pos = pos + 1;
                while end_pos < changed.len() && ((changed[end_pos].0 as usize >> 8) & (SLOT_LOCKS - 1)) == sid {
                    end_pos += 1;
                }
                let mut stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
                stripe_live.clear();
                batch_keys.clear();
                for &(idx, handle) in &changed[pos..end_pos] {
                    // Re-read under the stripe lock so a slower thread cannot overwrite a newer record.
                    // SAFETY: the caller verified the page containing `handle` is mapped.
                    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    let key = u64::from(generation) << 32 | u64::from(i);
                    let cur = self.keys[idx as usize].load(Ordering::Acquire);
                    if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                        continue;
                    }
                    let kind = super::inline::kind(generation);
                    if tag != VIEW_TAG || key == 0 {
                        k_clr += 1;
                        if let Some(d) = self.clear_in_stripe(&mut stripe, idx, unwritten_entry) {
                            drops.push(d);
                        }
                    } else if !self.sampler && let Some((addr, size)) = super::inline::constant_parts(i, generation) {
                        k_cbv += 1;
                        let (d, n) = self.write_inline_buffer_in_stripe(
                            &mut stripe,
                            idx,
                            key,
                            addr,
                            u64::from(size),
                            default_stand,
                            false,
                            [0; 4],
                            4,
                            epoch_before,
                            &mut last_chunk_wrap,
                        );
                        if let Some(d) = d {
                            drops.push(d);
                        }
                        if let Some(n) = n {
                            noted.push(n);
                        }
                    } else if !self.sampler
                        && let Some((shape_id, addr)) = super::inline::placed_parts(i, generation)
                        && let Some(pm) = placed_buf_meta(shape_id)
                    {
                        k_plc += 1;
                        let va = addr.wrapping_add(pm.buf_offset);
                        let words = if pm.has_host_range {
                            let ha = addr.wrapping_add(pm.host_offset);
                            [ha as u32, (ha >> 32) as u32 & 0xFFFF, pm.records_word, 0]
                        } else {
                            [0, 0, pm.records_word, 0]
                        };
                        let (d, n) = self.write_inline_buffer_in_stripe(
                            &mut stripe,
                            idx,
                            key,
                            va,
                            pm.buf_size,
                            pm.stand_in,
                            true,
                            words,
                            pm.stride_val,
                            epoch_before,
                            &mut last_chunk_wrap,
                        );
                        if let Some(d) = d {
                            drops.push(d);
                        }
                        if let Some(n) = n {
                            noted.push(n);
                        }
                    } else if kind == 0
                        && let Some(hit) = lookup_view_cache(i, generation, self.sampler, frame)
                    {
                        k_vhit += 1;
                        if let Some(d) = self.write_cached_in_stripe(&mut stripe, idx, key, hit) {
                            drops.push(d);
                        }
                    } else if kind == super::inline::PLACED
                        && !self.sampler
                        && let Some(hit) = lookup_placed_tex_cache(key, self.sampler, frame)
                    {
                        k_phit += 1;
                        if let Some(d) = self.write_cached_in_stripe(&mut stripe, idx, key, hit) {
                            drops.push(d);
                        }
                    } else {
                        k_miss += 1;
                        stripe_live.push((idx, key, i, generation));
                        batch_keys.push((i, generation));
                    }
                }
                if !batch_keys.is_empty() {
                    let forgot_before = super::views_forgot();
                    let pins = super::views_at_batch(&batch_keys, &mut rest);
                    for ((idx, key, i, generation), pin) in stripe_live.iter().copied().zip(pins) {
                        let (drop_item, use_item, cached) =
                            self.write_view_in_stripe(&mut stripe, idx, key, generation, pin, epoch_before);
                        if let Some(d) = drop_item {
                            drops.push(d);
                        }
                        if let Some(u) = use_item {
                            noted.push(u);
                        }
                        if let Some(c) = cached {
                            let k = super::inline::kind(generation);
                            if k == 0 {
                                cache_inserts.push((i, c));
                            } else if k == super::inline::PLACED {
                                placed_inserts.push((key, c));
                            }
                        }
                    }
                    drop(stripe);
                    if !cache_inserts.is_empty() {
                        insert_view_cache_batch(&mut cache_inserts, forgot_before);
                    }
                    if !placed_inserts.is_empty() {
                        insert_placed_tex_cache_batch(&mut placed_inserts);
                    }
                }
                pos = end_pos;
            }
            if !noted.is_empty() {
                self.note_uses_batch(&mut noted);
            }
        }
        if timed {
            super::note_metal_sync_kinds(k_clr, k_cbv, k_plc, k_vhit, k_phit, k_miss);
        }
        drop((drops, rest));
    }

    #[inline]
    fn chunk_has_wrap(&self, chunk: u32, wrap_id: u64) -> bool {
        for s in &self.chunk_seen[chunk as usize] {
            if s.load(Ordering::Acquire) == wrap_id {
                return true;
            }
        }
        false
    }

    #[inline]
    fn chunk_mark_wrap(&self, chunk: u32, wrap_id: u64) {
        let row = &self.chunk_seen[chunk as usize];
        for s in row {
            let cur = s.load(Ordering::Relaxed);
            if cur == wrap_id {
                return;
            }
            if cur == 0 && s.compare_exchange(0, wrap_id, Ordering::Release, Ordering::Relaxed).is_ok() {
                return;
            }
        }
        let slot = ((wrap_id ^ (wrap_id >> 17)) as usize) & 7;
        row[slot].store(wrap_id, Ordering::Release);
    }

    /// Makes slot `index` hold typed view `view` (the one its next entry
    /// names, if any) before that entry is written; the one it held.
    fn set_typed(&self, index: u32, view: Option<Arc<TypedView>>) -> Option<Arc<TypedView>> {
        let i = index as usize;
        let bit = 1u64 << (i & 63);
        let held = self.typed_bits[i >> 6].load(Ordering::Acquire) & bit != 0;
        if view.is_none() && !held {
            return None;
        }
        let mut stripe = self.typed_slots[(i >> 8) & (SLOT_LOCKS - 1)].lock().unwrap_or_else(|e| e.into_inner());
        match view {
            Some(v) => {
                self.typed_bits[i >> 6].fetch_or(bit, Ordering::Release);
                stripe.insert(index, v)
            }
            None => {
                self.typed_bits[i >> 6].fetch_and(!bit, Ordering::Release);
                stripe.remove(&index)
            }
        }
    }

    /// Clears slot `index` to unwritten while holding `BUILDING.read` and its stripe lock.
    #[allow(clippy::type_complexity)]
    fn clear_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
        unwritten_entry: Entry,
    ) -> Option<(
        Option<super::ViewPin>,
        Option<Arc<crate::metal::texture::MetalTexture>>,
        Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    )> {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let mut old_tex = None;
        let mut old_depth = None;
        if (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
            old_tex = stripe.remove(&index);
            if let Some(old) = &old_tex {
                crate::metal::texture::remove_slot(old);
            }
        }
        if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        let old_typed = self.set_typed(index, None);
        self.slot_wraps[idx_u].store(0, Ordering::Relaxed);
        self.slot_nulls[idx_u].store(0, Ordering::Relaxed);
        self.set(index, unwritten_entry, false, old_tex.as_ref());
        drop(old_typed);
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write([0; 4]) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(0) };
        }
        self.keys[idx_u].store(0, Ordering::Release);
        (old_tex.is_some() || old_depth.is_some()).then_some((None, old_tex, old_depth))
    }

    /// Zero-allocation fast path for inline `View::Constant` and non-typed
    /// `View::Placed` buffer views while holding `BUILDING.read` and the stripe lock.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn write_inline_buffer_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
        key: u64,
        va: u64,
        size: u64,
        stand: u64,
        null_view_always_stand: bool,
        words: [u32; 4],
        stride_val: u32,
        epoch_before: u64,
        last_chunk_wrap: &mut (u32, u64),
    ) -> (
        Option<(
            Option<super::ViewPin>,
            Option<Arc<crate::metal::texture::MetalTexture>>,
            Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
        )>,
        Option<(u64, u32)>,
    ) {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        pages::name_holding(va, size);
        let (entry, wrap_id, null_view, missed_va) = match place_of(va, size) {
            Some(p) => {
                // Cut short: re-mirror this slot when the rest arrives, as typed views do.
                let wait = if (p.left as u64) < size { cut_waits_on(va, size) } else { 0 };
                (
                    Entry { gpu: p.gpu, view: stand, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) },
                    p.wrap_id,
                    stand,
                    wait,
                )
            }
            None => (
                Entry { gpu: 0, view: stand, metadata: 0 },
                0u64,
                if null_view_always_stand { stand } else { 0 },
                va,
            ),
        };
        let mut old_tex = None;
        let mut old_depth = None;
        if (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
            old_tex = stripe.remove(&index);
            if let Some(old) = &old_tex {
                crate::metal::texture::remove_slot(old);
            }
        }
        if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        let old_typed = self.set_typed(index, None);
        self.slot_nulls[idx_u].store(null_view, Ordering::Relaxed);
        self.slot_wraps[idx_u].store(wrap_id, Ordering::Relaxed);
        let chunk = index >> WRAP_CHUNK_SHIFT;
        let wrap_noted = if wrap_id == 0 || *last_chunk_wrap == (chunk, wrap_id) {
            None
        } else if self.chunk_has_wrap(chunk, wrap_id) {
            *last_chunk_wrap = (chunk, wrap_id);
            None
        } else {
            Some((wrap_id, chunk))
        };
        self.set(index, entry, false, old_tex.as_ref());
        drop(old_typed);
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(stride_val) };
        }
        self.store_key(index, key, missed_va, epoch_before);
        let drop_item = (old_tex.is_some() || old_depth.is_some()).then_some((None, old_tex, old_depth));
        (drop_item, wrap_noted)
    }

    /// Fast path for wrap-independent texture/sampler views served from
    /// [`VIEW_CACHE`], bypassing `VIEWS.read()`, COM refcount churn,
    /// `texture_of`, `t.view`, and `SAMPLERS`.
    #[allow(clippy::type_complexity)]
    fn write_cached_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
        key: u64,
        hit: ResolvedCachedView,
    ) -> Option<(
        Option<super::ViewPin>,
        Option<Arc<crate::metal::texture::MetalTexture>>,
        Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    )> {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let had_tex = (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0;
        let mut old_tex = None;
        let mut old_depth = None;
        self.slot_nulls[idx_u].store(hit.null_view, Ordering::Relaxed);
        self.slot_wraps[idx_u].store(0, Ordering::Relaxed);
        let mut late = false;
        if hit.texture.is_some() || had_tex {
            let same_tex = match (if had_tex { stripe.get(&index) } else { None }, hit.texture.as_ref()) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if !same_tex {
                old_tex = match hit.texture {
                    Some(t) => {
                        late = crate::metal::texture::add_slot(&t);
                        self.tex_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
                        stripe.insert(index, t)
                    }
                    None => {
                        self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
                        stripe.remove(&index)
                    }
                };
                if let Some(old) = &old_tex {
                    crate::metal::texture::remove_slot(old);
                }
            } else if let Some(t) = &hit.texture {
                late = crate::metal::texture::queue_upload(t);
            }
        }
        if let Some(dt) = hit.depth {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, dt);
            self.depth_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        let old_typed = self.set_typed(index, None);
        self.set(index, hit.entry, late, old_tex.as_ref());
        drop(old_typed);
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(hit.words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(hit.stride_val) };
        }
        self.keys[idx_u].store(key, Ordering::Release);
        (old_tex.is_some() || old_depth.is_some()).then_some((None, old_tex, old_depth))
    }

    /// Writes resolved `view` for `key` into slot `index` while holding
    /// `BUILDING.read` and its stripe lock.
    #[allow(clippy::type_complexity)]
    fn write_view_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
        key: u64,
        generation: u32,
        view: Option<super::ViewPin>,
        epoch_before: u64,
    ) -> (
        Option<(
            Option<super::ViewPin>,
            Option<Arc<crate::metal::texture::MetalTexture>>,
            Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
        )>,
        Option<(u64, u32)>,
        Option<CachedMetalView>,
    ) {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let had_tex = (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0;
        let mut old_tex = None;
        let mut old_depth = None;
        let mut meta = SlotMeta::default();
        let entry = match view.as_deref() {
            Some(v) => entry(v, self.sampler, &mut meta),
            None => unwritten(self.sampler),
        };
        let new_tex = meta.texture;
        let new_depth = meta.depth;
        let new_texback = meta.texback;
        let wrap_id = meta.wrap_id;
        let null_view = meta.null_view;
        let words = if self.memory.is_some() {
            super::host::address_words(view.as_deref(), crate::shader_cache::descriptor_as_data())
        } else {
            [0; 4]
        };
        let stride_val = if self.strides.is_some() {
            view.as_deref().map_or(0, |v| super::host::view_stride(v) | super::host::view_kind(v))
        } else {
            0
        };
        let has_view = view.is_some();
        let kind = super::inline::kind(generation);
        let cached = if has_view
            && (kind == 0 || (kind == super::inline::PLACED && !self.sampler))
            && wrap_id == 0
            && meta.missed_va == 0
            && new_texback.is_none()
            && (meta.cache_owner.is_some() || meta.cache_sampler)
        {
            Some(CachedMetalView {
                generation,
                sampler: self.sampler,
                entry,
                words,
                stride_val,
                null_view,
                owner: meta.cache_owner.as_ref().map(Arc::downgrade),
                texture: new_tex.as_ref().map(Arc::downgrade),
                depth: new_depth.as_ref().map(|(t, u)| (Arc::downgrade(t), *u)),
            })
        } else {
            None
        };
        let defer_view = view.as_ref().is_some_and(|v| v.has_held());
        self.slot_nulls[idx_u].store(null_view, Ordering::Relaxed);
        self.slot_wraps[idx_u].store(wrap_id, Ordering::Relaxed);
        let chunk = index >> WRAP_CHUNK_SHIFT;
        let wrap_noted = (wrap_id != 0 && !self.chunk_has_wrap(chunk, wrap_id)).then_some((wrap_id, chunk));
        let mut late = false;
        if new_tex.is_some() || had_tex {
            let same_tex = match (if had_tex { stripe.get(&index) } else { None }, new_tex.as_ref()) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if !same_tex {
                old_tex = match new_tex {
                    Some(t) => {
                        late = crate::metal::texture::add_slot(&t);
                        self.tex_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
                        stripe.insert(index, t)
                    }
                    None => {
                        self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
                        stripe.remove(&index)
                    }
                };
                if let Some(old) = &old_tex {
                    crate::metal::texture::remove_slot(old);
                }
            } else if let Some(t) = &new_tex {
                late = crate::metal::texture::queue_upload(t);
            }
        }
        if let Some(dt) = new_depth {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, dt);
            self.depth_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if let Some(tb) = new_texback {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, tb);
            self.texback_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        let old_typed = self.set_typed(index, meta.typed_view.take());
        self.set(index, entry, late, old_tex.as_ref());
        drop(old_typed);
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(stride_val) };
        }
        self.store_key(index, if has_view { key } else { 0 }, meta.missed_va, epoch_before);
        let drop_item = (defer_view || old_tex.is_some() || old_depth.is_some()).then_some((
            if defer_view { view } else { None },
            old_tex,
            old_depth,
        ));
        (drop_item, wrap_noted, cached)
    }

    /// Stores the key slot `index` was made from, last of its writes. With
    /// `missed_va` (not 0) its view lacks that address: the slot waits for a
    /// wrap there ([`wraps_arrived`]), or is made again at once where one
    /// came since `epoch_before`. The key goes in before the slot joins the
    /// wait list: a wrap that arrives from then on marks the slot forgotten
    /// without its stripe's lock, and a key stored after would undo that.
    fn store_key(&self, index: u32, key: u64, missed_va: u64, epoch_before: u64) {
        self.keys[index as usize].store(key, Ordering::Release);
        if missed_va == 0 {
            return;
        }
        note_missed_slot(missed_va >> 16, self as *const MetalHeap as usize, index);
        let arrived = crate::metal::memory::wrap_epoch() != epoch_before
            && crate::metal::memory::translate(missed_va, 1).is_some();
        #[cfg(test)]
        if let Some(then) = tests::AFTER_WAIT.take() {
            then();
        }
        if arrived {
            self.keys[index as usize].store(FORGOTTEN_KEY, Ordering::Release);
            self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).push(index);
            self.forgotten_epoch.store(u64::MAX, Ordering::Release);
        }
    }

    /// Writes slot `index`'s entry, or has the GPU write it after what was
    /// submitted before ([`take_late`]) when it views a copy waiting for an
    /// upload (`late`) or the slot has such an entry still to write: work
    /// already submitted keeps reading the old one, and `old`, the texture
    /// it views, until then.
    fn set(&self, index: u32, entry: Entry, late: bool, old: Option<&Arc<crate::metal::texture::MetalTexture>>) {
        let i = index as usize;
        let bit = 1u64 << (i & 63);
        if !late && self.late_bits[i >> 6].load(Ordering::Acquire) & bit == 0 {
            // SAFETY: inside our entries.
            unsafe { write_entry(self.entries.add(i), entry) };
            return;
        }
        let me = self as *const MetalHeap as usize;
        let mut slots = LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        *slots.get_or_insert_with(HashMap::new).entry((me, index)).or_default() += 1;
        self.late_bits[i >> 6].fetch_or(bit, Ordering::Release);
        LATE.lock().unwrap_or_else(|e| e.into_inner()).push((me, index, entry, old.cloned()));
        LATE_WRITES.fetch_add(1, Ordering::Relaxed);
    }

    /// Makes slot `index`'s entry from the title's record at `handle`. With
    /// `remake` (the title's create of a placed view,
    /// `super::record_placed`) also when the slot was made from that record:
    /// the view is resolved again, past the cached entries, as when each
    /// create's padding made its record new (a texture placed again where
    /// one of the same shape was has that one's record).
    pub(crate) fn mirror(&self, index: u32, handle: u64, remake: bool) {
        if index >= self.count {
            return;
        }
        // SAFETY: the caller passes a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let slot = &self.keys[index as usize];
        let cur = slot.load(Ordering::Acquire);
        if !remake && ((tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0)) {
            return;
        }
        let frame = crate::frame::current();
        let mut rest = Vec::new();
        let drop_item = {
            let _building = crate::metal::memory::BUILDING.read();
            let mut stripe = self.slot_locks[(index as usize >> 8) & (SLOT_LOCKS - 1)].lock().unwrap_or_else(|e| e.into_inner());
            // Re-read under the stripe lock so a slower thread cannot overwrite a newer record.
            // SAFETY: the caller passes a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            let cur = slot.load(Ordering::Acquire);
            let mut cache_insert = Vec::new();
            let mut placed_insert = Vec::new();
            let mut forgot_before = 0u64;
            let kind = super::inline::kind(generation);
            let (drop_item, noted) = if !remake
                && ((tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0))
            {
                (None, None)
            } else if tag != VIEW_TAG || key == 0 {
                (self.clear_in_stripe(&mut stripe, index, unwritten(self.sampler)), None)
            } else if kind == 0
                && !remake
                && let Some(hit) = lookup_view_cache(i, generation, self.sampler, frame)
            {
                (self.write_cached_in_stripe(&mut stripe, index, key, hit), None)
            } else if kind == super::inline::PLACED
                && !remake
                && !self.sampler
                && let Some(hit) = lookup_placed_tex_cache(key, self.sampler, frame)
            {
                (self.write_cached_in_stripe(&mut stripe, index, key, hit), None)
            } else {
                forgot_before = super::views_forgot();
                let view = view_or_rest(i, generation, &mut rest);
                let epoch_before = crate::metal::memory::wrap_epoch();
                let (d, n, cached) = self.write_view_in_stripe(&mut stripe, index, key, generation, view, epoch_before);
                if let Some(c) = cached {
                    if kind == 0 {
                        cache_insert.push((i, c));
                    } else if kind == super::inline::PLACED {
                        placed_insert.push((key, c));
                    }
                }
                (d, n)
            };
            drop(stripe);
            if !cache_insert.is_empty() {
                insert_view_cache_batch(&mut cache_insert, forgot_before);
            }
            if !placed_insert.is_empty() {
                insert_placed_tex_cache_batch(&mut placed_insert);
            }
            if let Some((wrap, chunk)) = noted {
                self.note_use_chunk(wrap, chunk);
            }
            drop_item
        };
        drop((drop_item, rest));
    }

    /// Records that chunk `chunk` of this heap references wrap `wrap_id`, then
    /// publishes `wrap_id` in `chunk_seen[chunk]` so subsequent slots in this
    /// chunk referencing the same wrap skip `USES` completely.
    fn note_use_chunk(&self, wrap_id: u64, chunk: u32) {
        let me = self as *const MetalHeap as usize;
        {
            let mut uses = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
            uses.get_or_insert_with(HashMap::new).entry(wrap_id).or_default().insert((me, chunk));
        }
        self.chunk_mark_wrap(chunk, wrap_id);
    }

    /// Records a batch of `(wrap_id, chunk)` uses grouped by shard so each
    /// shard lock is acquired at most once per batch.
    fn note_uses_batch(&self, items: &mut [(u64, u32)]) {
        let me = self as *const MetalHeap as usize;
        if items.len() == 1 {
            let (wrap_id, chunk) = items[0];
            self.note_use_chunk(wrap_id, chunk);
            return;
        }
        items.sort_unstable_by_key(|&(wrap_id, chunk)| ((wrap_id as usize) & (USE_SHARDS - 1), wrap_id, chunk));
        let mut i = 0;
        while i < items.len() {
            let shard = (items[i].0 as usize) & (USE_SHARDS - 1);
            let mut j = i + 1;
            while j < items.len() && ((items[j].0 as usize) & (USE_SHARDS - 1)) == shard {
                j += 1;
            }
            {
                let mut uses = USES[shard].lock().unwrap_or_else(|e| e.into_inner());
                let map = uses.get_or_insert_with(HashMap::new);
                let mut prev = (0u64, u32::MAX);
                for &(wrap_id, chunk) in &items[i..j] {
                    if (wrap_id, chunk) == prev {
                        continue;
                    }
                    prev = (wrap_id, chunk);
                    map.entry(wrap_id).or_default().insert((me, chunk));
                }
            }
            let mut prev = (0u64, u32::MAX);
            for &(wrap_id, chunk) in &items[i..j] {
                if (wrap_id, chunk) == prev {
                    continue;
                }
                prev = (wrap_id, chunk);
                self.chunk_mark_wrap(chunk, wrap_id);
            }
            i = j;
        }
    }
}

/// A view heap twin of our own with no title slots, for draws and
/// dispatches that bind none (title memory through its page table only).
pub(crate) fn own() -> Option<&'static MetalHeap> {
    static OWN: std::sync::OnceLock<Option<Arc<MetalHeap>>> = std::sync::OnceLock::new();
    OWN.get_or_init(|| MetalHeap::new(false, 0)).as_deref()
}

/// Live heap twins by pinned `Arc::as_ptr` address (`Weak` so upgrading is
/// memory-safe and a moved stack value can never be registered).
static LIVE: Mutex<Option<HashMap<usize, Weak<MetalHeap>>>> = Mutex::new(None);
/// Sharded by wrap instance id: the `(twin, chunk)` 1,024-slot chunks that
/// contain slots made from that wrap (`forget_uses` scans each chunk's
/// `slot_wraps` under `BUILDING.write`).
const USE_SHARDS: usize = 64;
type UseMap = HashMap<u64, std::collections::HashSet<(usize, u32)>>;
static USES: [Mutex<Option<UseMap>>; USE_SHARDS] = [const { Mutex::new(None) }; USE_SHARDS];

#[inline]
fn use_shard(wrap_id: u64) -> &'static Mutex<Option<UseMap>> {
    &USES[(wrap_id as usize) & (USE_SHARDS - 1)]
}

/// Slots forgotten because the wrap they named went.
static FORGOTTEN: AtomicU64 = AtomicU64::new(0);

/// Of those, the ones cleared at once while the GPU still had work, which
/// may find them null: since the last [`take_forgotten_in_flight`].
static FORGOTTEN_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_forgotten_in_flight() -> u64 {
    FORGOTTEN_IN_FLIGHT.swap(0, Ordering::Relaxed)
}

/// Slots made null because their wrap went, so far.
#[cfg(test)]
pub(crate) fn forgotten() -> u64 {
    FORGOTTEN.load(Ordering::Relaxed)
}

/// Returns true if any live descriptor-heap slot currently references `wrap_id`.
/// A snapshot: callers that need it to hold (an eviction) take
/// `crate::metal::memory::BUILDING.write()` so no concurrent `sync_ranges` /
/// `mirror` installs a new reference meanwhile; the span eviction pass also
/// asks under `SPANS.read` alone, to choose what to try.
///
/// Reads only: only [`forget_uses`] removes a wrap's entry from [`USES`]. A
/// chunk's `chunk_seen` row is never cleared, so had asking dropped the
/// entry while no slot named the wrap, the next slot made from it in a
/// chunk that had seen it would not be noted again (`chunk_has_wrap`), and
/// when the wrap went [`forget_uses`] would miss it: the slot would keep the
/// dead wrap's GPU address.
pub(crate) fn has_live_uses(wrap_id: u64) -> bool {
    let chunks: Vec<(usize, u32)> = {
        let guard = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
        let Some(list) = guard.as_ref().and_then(|u| u.get(&wrap_id)) else {
            return false;
        };
        list.iter().copied().collect()
    };
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    for (heap, chunk) in chunks {
        let Some(h) = heaps.get(&heap) else {
            continue;
        };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.count as usize);
        for slot in first..last {
            if h.slot_wraps[slot].load(Ordering::Relaxed) == wrap_id {
                return true;
            }
        }
    }
    false
}

/// Wrap instance `wrap_id` is gone: every slot still made from it is null
/// until made again (a typed view's texture buffer and the wrap's GPU
/// addresses are gone). The typed views those slots held, for the caller
/// to drop once its locks are released.
fn forget_uses(wrap_id: u64) -> Vec<Arc<TypedView>> {
    let mut held = Vec::new();
    let Some(list) = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|u| u.remove(&wrap_id)) else {
        return held;
    };
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let default_stand = stand_in(0).unwrap_or(0);
    for (heap, chunk) in list {
        let Some(h) = heaps.get(&heap) else {
            continue;
        };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.count as usize);
        let mut added = Vec::new();
        for slot in first..last {
            if h.slot_wraps[slot].load(Ordering::Relaxed) == wrap_id {
                h.slot_wraps[slot].store(0, Ordering::Relaxed);
                h.keys[slot].store(FORGOTTEN_KEY, Ordering::Release);
                let null_view = h.slot_nulls[slot].load(Ordering::Relaxed);
                let view = if null_view != 0 { null_view } else { default_stand };
                h.set(slot as u32, Entry { view, ..Entry::default() }, false, None);
                held.extend(h.set_typed(slot as u32, None));
                added.push(slot as u32);
            }
        }
        if !added.is_empty() {
            FORGOTTEN.fetch_add(added.len() as u64, Ordering::Relaxed);
            use crate::metal::queue::{pending_token, token_finished};
            if !token_finished(pending_token()) {
                FORGOTTEN_IN_FLIGHT.fetch_add(added.len() as u64, Ordering::Relaxed);
            }
            h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&added);
            h.forgotten_epoch.store(u64::MAX, Ordering::Release);
        }
    }
    held
}

type LateEntry = (usize, u32, Entry, Option<Arc<crate::metal::texture::MetalTexture>>);

/// Entries for the GPU to write ([`MetalHeap::set`]): heap, slot, entry,
/// and the texture the slot viewed.
static LATE: Mutex<Vec<LateEntry>> = Mutex::new(Vec::new());
/// Per (heap, slot): entries the GPU has yet to write.
static LATE_SLOTS: Mutex<Option<HashMap<(usize, u32), u32>>> = Mutex::new(None);
/// Entries made late, since the last [`take_late_writes`].
static LATE_WRITES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_late_writes() -> u64 {
    LATE_WRITES.swap(0, Ordering::Relaxed)
}

/// Whether entries wait to be recorded for the GPU ([`take_late`]).
pub(crate) fn has_late() -> bool {
    !LATE.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// Entries a submission writes: their slots take entries at once again
/// when it is dropped, once the GPU ran it.
pub(crate) struct Published(Vec<(Arc<MetalHeap>, u32, Option<Arc<crate::metal::texture::MetalTexture>>)>);

impl Drop for Published {
    fn drop(&mut self) {
        let mut slots = LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        for (h, index, _) in &self.0 {
            written(&mut slots, Arc::as_ptr(h) as usize, *index, Some(h));
        }
    }
}

/// One of slot `index`'s late entries was written (or its heap `h` went).
fn written(slots: &mut Option<HashMap<(usize, u32), u32>>, heap: usize, index: u32, h: Option<&MetalHeap>) {
    let Some(map) = slots.as_mut() else { return };
    let Some(n) = map.get_mut(&(heap, index)) else { return };
    *n -= 1;
    if *n == 0 {
        map.remove(&(heap, index));
        if let Some(h) = h {
            let i = index as usize;
            h.late_bits[i >> 6].fetch_and(!(1u64 << (i & 63)), Ordering::Release);
        }
    }
}

/// Heap `heap` went: its entries are not written, nor into a heap made at
/// its address.
fn forget_late(heap: usize) {
    let mut slots = LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<LateEntry> = LATE.lock().unwrap_or_else(|e| e.into_inner()).extract_if(.., |e| e.0 == heap).collect();
    for &(h, index, ..) in &gone {
        written(&mut slots, h, index, None);
    }
}

/// Late entries taken for a submission ([`take_late`]), with their heaps,
/// which stay alive until the entries are written.
pub(crate) struct Late {
    entries: Vec<LateEntry>,
    heaps: HashMap<usize, Arc<MetalHeap>>,
}

/// The late entries made so far, to be written with [`write_late`]. A slot's
/// texture is queued for its upload before its entry is made late, so taken
/// before the queued uploads are, each entry's upload is among those.
pub(crate) fn take_late() -> Late {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let entries = std::mem::take(&mut *LATE.lock().unwrap_or_else(|e| e.into_inner()));
    let heaps = entries.iter().filter_map(|&(h, ..)| Some((h, live.as_ref()?.get(&h)?.upgrade()?))).collect();
    Late { entries, heaps }
}

/// Records into `stream`, after the uploads it holds, the GPU's writes of
/// the entries `late` holds: each slot's last. The staging memory to keep
/// until the GPU ran it.
pub(crate) fn write_late(
    Late { entries: late, heaps }: Late,
    stream: &mut crate::metal::Stream,
) -> Option<crate::metal::texture::Staging> {
    if late.is_empty() {
        return None;
    }
    let mut last = std::collections::BTreeMap::new();
    let mut kept = Vec::with_capacity(late.len());
    {
        let mut slots = LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        for (heap, index, entry, old) in late {
            match heaps.get(&heap) {
                Some(h) => {
                    last.insert((heap, index), entry);
                    kept.push((h.clone(), index, old));
                }
                None => written(&mut slots, heap, index, None),
            }
        }
    }
    let published = Published(kept);
    if last.is_empty() {
        return None;
    }
    let size = size_of::<Entry>();
    let Some((buffer, at, mut staging)) = crate::metal::texture::stage(last.len() * size) else {
        for (&(heap, index), &entry) in &last {
            // SAFETY: inside a live heap's entries.
            unsafe { write_entry(heaps[&heap].entries.add(index as usize), entry) };
        }
        return None;
    };
    let mut runs: Vec<(usize, u32, usize, u32)> = Vec::new();
    for (k, (&(heap, index), &entry)) in last.iter().enumerate() {
        // SAFETY: inside the staging memory, page-aligned.
        unsafe { at.cast::<Entry>().add(k).write(entry) };
        match runs.last_mut() {
            Some((h, first, _, n)) if *h == heap && *first + *n == index => *n += 1,
            _ => runs.push((heap, index, k, 1)),
        }
    }
    for (heap, first, k, n) in runs {
        let to = u64::from(first) * size as u64;
        stream.copy((buffer, (k * size) as u64), (heaps[&heap].handle, to), u64::from(n) * size as u64);
    }
    staging.keep(published);
    Some(staging)
}

/// Slots whose buffer lookup missed a wrap, keyed by 64 KiB page (`va >> 16`),
/// so only newly arriving wraps covering that exact page re-queue those slots.
static MISSED_WAITS: Mutex<Option<HashMap<u64, Vec<(usize, u32)>>>> = Mutex::new(None);
static MISSED_WAITS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_missed_slot(page: u64, heap: usize, slot: u32) {
    let mut map = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let list = map.get_or_insert_with(HashMap::new).entry(page).or_default();
    if !list.contains(&(heap, slot)) {
        list.push((heap, slot));
        MISSED_WAITS_COUNT.fetch_add(1, Ordering::Release);
    }
}

/// Wakes any descriptor slots waiting on pages inside `[at .. at + len)`.
pub(crate) fn wraps_arrived(at: u64, len: u64) {
    if len == 0 || MISSED_WAITS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let first_page = at >> 16;
    let last_page = at.saturating_add(len - 1) >> 16;
    let woken: Vec<(usize, u32)> = {
        let mut guard = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_mut() else { return };
        let pages: Vec<u64> = if (last_page - first_page) < map.len() as u64 {
            (first_page..=last_page).filter(|p| map.contains_key(p)).collect()
        } else {
            map.keys().copied().filter(|&p| p >= first_page && p <= last_page).collect()
        };
        if pages.is_empty() {
            return;
        }
        let mut out = Vec::new();
        for p in pages {
            if let Some(list) = map.remove(&p) {
                MISSED_WAITS_COUNT.fetch_sub(list.len(), Ordering::Release);
                out.extend(list);
            }
        }
        out
    };
    if woken.is_empty() {
        return;
    }
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let mut by_heap: HashMap<usize, Vec<u32>> = HashMap::new();
    for (heap, slot) in woken {
        by_heap.entry(heap).or_default().push(slot);
    }
    for (heap, slots) in by_heap {
        let Some(h) = heaps.get(&heap) else { continue };
        for &slot in &slots {
            if (slot as usize) < h.keys.len() {
                h.keys[slot as usize].store(FORGOTTEN_KEY, Ordering::Release);
            }
        }
        h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&slots);
        h.forgotten_epoch.store(u64::MAX, Ordering::Release);
    }
}

fn forget_missed_heap(heap: usize) {
    if MISSED_WAITS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else { return };
    let mut removed = 0usize;
    map.retain(|_, list| {
        let before = list.len();
        list.retain(|&(h, _)| h != heap);
        removed += before - list.len();
        !list.is_empty()
    });
    if removed > 0 {
        MISSED_WAITS_COUNT.fetch_sub(removed, Ordering::Release);
    }
}

impl Drop for MetalHeap {
    fn drop(&mut self) {
        let self_addr = self as *const MetalHeap as usize;
        forget_missed_heap(self_addr);
        forget_late(self_addr);
        for stripe in self.slot_locks.iter() {
            let textures = std::mem::take(&mut *stripe.lock().unwrap_or_else(|e| e.into_inner()));
            for (_, t) in textures {
                crate::metal::texture::remove_slot(&t);
            }
        }
        if let Some(live) = LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            live.remove(&self_addr);
        }
        // The page table writes pairs into the entries: no longer.
        if let Some((table, _, _)) = &self.memory {
            pages::forget(table);
        }
        // Lists recorded or running may still read it: released and freed
        // frames on (`metal::memory::bury`).
        crate::metal::memory::bury(self.handle);
        crate::metal::memory::bury_memory(self.entries.cast());
        let _ = self.bytes;
    }
}

/// A buffer view's range from its description words: (offset, size) in
/// bytes, given the buffer's size. SRV and UAV descriptions differ in where
/// the buffer fields are.
pub(crate) fn buffer_range(desc: &[u32; 10], unordered: bool, len: u64) -> (u64, u64) {
    let Some((offset, size)) = view_bytes(desc, unordered) else {
        return (0, len);
    };
    let offset = offset.min(len);
    (offset, size.min(len - offset))
}

/// A buffer view's own range from its description words, unclamped
/// (saturating): (offset, size) in bytes; `None` if it is no buffer view.
fn view_bytes(desc: &[u32; 10], unordered: bool) -> Option<(u64, u64)> {
    let (format, dimension) = (desc[0], desc[1]);
    const BUFFER: u32 = 1;
    const RAW: u32 = 1;
    if dimension != BUFFER {
        return None;
    }
    // SRV: union at word 4; UAV: at word 2 (no component mapping).
    let at = if unordered { 2 } else { 4 };
    let first = u64::from(desc[at]) | u64::from(desc[at + 1]) << 32;
    let (elements, stride) = (u64::from(desc[at + 2]), u64::from(desc[at + 3]));
    // The flags are word 8 in both.
    let flags = desc[8];
    let size = if flags & RAW != 0 {
        4
    } else if stride != 0 {
        stride
    } else {
        crate::resource::element(format).map_or(4, |(bytes, _)| bytes)
    };
    Some((first.saturating_mul(size), elements.saturating_mul(size)))
}

/// The bytes a placed buffer view's ranges are clamped to: its resource
/// description's Width (resource words 4 and 5) or, when the title leaves
/// that 0, the end of the view's own range. The console makes a buffer
/// descriptor from the view's address, first element and element count
/// and never needs the width, so a title may leave it 0; clamped to 0 such
/// a view was empty on Metal (raw and structured views of no length, typed
/// ones the shared stand-in, clears dropped) where the console's reads and
/// writes reach the view's range. `MACBOX_PLACED_BY_VIEW=0`: the width as
/// given, as before (`crate::mac_switches::placed_by_view`).
pub(crate) fn placed_len(resource: &[u32; 14], desc: &[u32; 10], unordered: bool) -> u64 {
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    if width != 0 {
        return width;
    }
    let len = view_bytes(desc, unordered).map_or(0, |(offset, size)| offset.saturating_add(size));
    note_zero_width(unordered, desc, len);
    if crate::mac_switches::placed_by_view() { len } else { 0 }
}

/// Placed buffer views seen with a zero width: with no elements, with some.
static ZERO_WIDTH: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Counts a zero-width placed buffer view ([`placed_len`]), logged at
/// powers of two.
fn note_zero_width(unordered: bool, desc: &[u32; 10], len: u64) {
    let seen = ZERO_WIDTH[usize::from(len != 0)].fetch_add(1, Ordering::Relaxed) + 1;
    if seen.is_power_of_two() {
        let words = if unordered { 2 } else { 4 };
        let typed = desc[0] != 0 && desc[8] & 1 == 0 && desc[words + 3] == 0;
        tracing::info!(
            unordered,
            typed,
            len,
            without_elements = ZERO_WIDTH[0].load(Ordering::Relaxed),
            with_elements = ZERO_WIDTH[1].load(Ordering::Relaxed),
            by_view = crate::mac_switches::placed_by_view(),
            "metal: placed buffer views whose resource has width 0 take their range from the view (MACBOX_PLACED_BY_VIEW)"
        );
    }
}

fn entry(view: &View, sampler: bool, meta: &mut SlotMeta) -> Entry {
    match view {
        View::Constant(address, size) => {
            pages::name_holding(*address, u64::from(*size));
            buffer(*address, u64::from(*size), meta)
        }
        View::Shader(resource, desc) | View::Unordered(resource, _, desc) => {
            let unordered = matches!(view, View::Unordered(..));
            // A ray-tracing structure's view (made with no resource): shaders
            // walk it by address, so name its memory before the null view
            // below. The address itself reaches them through `address_words`.
            if let Some(location) = super::host::structure_location(view) {
                pages::name_holding(location, 1);
            }
            if *resource == 0 {
                meta.cache_sampler = true;
                return null_view(desc.as_ref(), unordered);
            }
            match crate::resource::buffer_bytes(*resource as This) {
                Some((at, len)) => buffer_view(at as u64, len, desc.as_ref(), unordered, meta),
                None => match texture_entry(*resource as This, desc.as_ref(), unordered, meta) {
                    Some(e) => e,
                    None => {
                        meta.depth = None;
                        meta.texback = None;
                        meta.cache_owner = None;
                        null_view(desc.as_ref(), unordered)
                    }
                },
            }
        }
        // Views of memory the title placed itself, as the D3D12 path makes
        // them: a texture's as a view of the title texture made at that
        // memory, a buffer's as a view of the memory's range.
        View::Placed(unordered, resource, desc) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if resource[0] == 1 {
                let words: Option<[u32; 10]> = desc[..10].try_into().ok();
                let len = words.as_ref().map_or(0, |d| placed_len(resource, d, *unordered));
                buffer_view(address, len, words.as_ref(), *unordered, meta)
            } else if address == 0 {
                meta.cache_sampler = true;
                null_view(desc[..10].try_into().ok(), *unordered)
            } else {
                match super::host::placed_texture(view) {
                    Some(v) => entry(&v, sampler, meta),
                    None => {
                        note_placed_miss(resource, desc);
                        null_view(desc[..10].try_into().ok(), *unordered)
                    }
                }
            }
        }
        View::Sampler(words) if sampler => {
            meta.cache_sampler = true;
            sampler_entry(*words)
        }
        View::ConsoleSampler(words) if sampler => {
            meta.cache_sampler = true;
            sampler_entry(console_sampler_words(words))
        }
        _ => unwritten(sampler),
    }
}

/// The entry of a slot the title has not written (or holds no view of
/// ours): for views, a 2D null texture over zeros (its type unknown; a
/// mismatch reads nothing, id 0 faults); for samplers, a linear, clamped
/// sampler.
fn unwritten(sampler: bool) -> Entry {
    static ENTRIES: std::sync::OnceLock<[Entry; 2]> = std::sync::OnceLock::new();
    let e = ENTRIES.get_or_init(|| {
        let view = Entry { gpu: 0, view: null_texture(2, 0, false).unwrap_or(0), metadata: 0 };
        // D3D12_SAMPLER_DESC: linear, clamp, no bias, anisotropy 1, never,
        // border 0, LOD 0 to max.
        let sampler = sampler_entry([0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, f32::MAX.to_bits()]);
        [view, sampler]
    });
    e[usize::from(sampler)]
}

/// The entry of a view Metal has nothing for (D3D12's null views, made
/// with no resource, and views of textures not made): reads give 0 and
/// writes are dropped, as through D3D12's null view of that dimension, the
/// D3D12 path's `null_like`. A typed access must still find a texture of
/// the view's type and kind: through id 0 it faults or hangs the GPU.
fn null_view(desc: Option<&[u32; 10]>, unordered: bool) -> Entry {
    let (dxgi, dimension) = desc.map_or((0, 4), |d| (d[0], d[1]));
    // A buffer: no range, and a texture buffer for typed accesses.
    if dimension == 1 {
        return Entry { view: stand_in(dxgi).unwrap_or(0), ..Entry::default() };
    }
    // Metal texture types by D3D12 view dimension, as `texture_entry`, but
    // 1D as 2D: the title fills empty slots with null 1D views its shaders
    // read as 2D textures; D3D12's null views (and the console's) have no
    // type, Metal's textures do (shader validation: "Invalid texture type
    // MTLTextureType1D bound to shader, expected MTLTextureType2D").
    let kind = match dimension {
        2 => 2,
        3 => 3,
        5 => 3,
        6 => 4,
        7 => 8,
        8 => 7,
        9 => cube_kind(),
        10 => 6,
        _ => 2,
    };
    Entry { view: null_texture(kind, dxgi, unordered).unwrap_or(0), ..Entry::default() }
}

/// The Metal texture type of a cube view: a cube array of one cube, which
/// is what shaders declare for cube image operations (`gdk_shader`'s
/// `Options::no_cube_arrays`), or a cube with `MACBOX_CUBE_ARRAYS=0`.
fn cube_kind() -> u64 {
    if crate::mac_switches::no_cube_arrays() { 5 } else { 6 }
}

/// A 1×1 texture of Metal type `kind` over zeros of ours, of DXGI format
/// `dxgi`'s kind (float, unsigned or signed): what null views of that type
/// name. Made once per type and kind; shaders may write the ones not
/// multisampled.
fn null_texture(kind: u64, dxgi: u32, _unordered: bool) -> Option<u64> {
    use crate::metal::format::mtl;
    static FAST_NULLS: [[AtomicU64; 3]; 9] = [const { [const { AtomicU64::new(0) }; 3] }; 9];
    static MADE_NULLS: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);
    let (fk, format) = match super::host::integer_format(crate::resource::pc_format(dxgi)) {
        Some(false) => (1usize, mtl::RGBA32_UINT),
        Some(true) => (2usize, mtl::RGBA32_SINT),
        None => (0usize, mtl::RGBA32_FLOAT),
    };
    if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
        let id = cell.load(Ordering::Acquire);
        if id != 0 {
            return Some(id);
        }
    }
    let mut made = MADE_NULLS.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if let Some(&id) = made.get(&(kind, format)) {
        if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
            cell.store(id, Ordering::Release);
        }
        return Some(id);
    }
    let multisampled = kind == 4 || kind == 8;
    let t = crate::metal::metal()?.texture(crate::metal::TextureArgs {
        kind,
        format,
        width: 1,
        height: 1,
        depth: 1,
        layers: 1,
        levels: 1,
        samples: if multisampled { 4 } else { 1 },
        // Shader read and write (not multisampled), pixel-format views.
        usage: 1 | 0x10 | if multisampled { 0 } else { 2 },
        // Shared: fresh pages of zeros.
        storage: 0,
        ..Default::default()
    })?;
    made.insert((kind, format), t.resource_id);
    if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
        cell.store(t.resource_id, Ordering::Release);
    }
    Some(t.resource_id)
}

/// Views of memory the title placed itself with no title texture there
/// (`host::placed_texture`): counted, the first few logged.
static PLACED_MISSES: AtomicU64 = AtomicU64::new(0);

fn note_placed_miss(resource: &[u32; 14], desc: &[u32; 16]) {
    if PLACED_MISSES.fetch_add(1, Ordering::Relaxed) < 6 {
        tracing::warn!(?resource, ?desc, "metal: a placed texture view with no title texture at its memory");
    }
}

/// Whether DXGI format `dxgi`, read in Metal format `format`, has no alpha
/// though its texels have a byte there: the B8G8R8X8 formats (88, 92 and 93),
/// kept as Metal's BGRA8. D3D12 reads their alpha as 1.
fn no_alpha(dxgi: u32, format: u64) -> bool {
    use crate::metal::format::mtl;
    matches!(crate::resource::pc_format(dxgi), 88 | 92 | 93) && matches!(format, mtl::BGRA8_UNORM | mtl::BGRA8_UNORM_SRGB)
}

/// D3D12 `Shader4ComponentMapping` plus format channel-order differences as
/// Metal's packed `ViewArgs.swizzle` (0 for identity; bit 32 marks a non-identity
/// swizzle so an all-zero channel map is not mistaken for identity). With
/// `opaque` ([`no_alpha`]) the format's alpha is 1 wherever it is mapped.
fn srv_swizzle(format: u64, mapping: u32, opaque: bool) -> u64 {
    use crate::metal::format::mtl;
    // MTLTextureSwizzle: Zero=0, One=1, Red=2, Green=3, Blue=4, Alpha=5.
    let mut base: [u8; 4] = match format {
        // D3D12 X32_TYPELESS_G8X24_UINT / X24_TYPELESS_G8_UINT places stencil in G;
        // Metal X32_Stencil8 places stencil in R.
        mtl::X32_STENCIL8 => [0, 2, 0, 1],
        // D3D12 B4G4R4A4_UNORM [B,G,R,A] vs Metal ABGR4Unorm [A,B,G,R].
        mtl::ABGR4_UNORM => [3, 4, 5, 2],
        _ => [2, 3, 4, 5],
    };
    if opaque {
        base[3] = 1;
    }
    let m = if mapping == 0 { 0x1688 } else { mapping };
    let mut ch = [0u8; 4];
    for (c, out) in ch.iter_mut().enumerate() {
        *out = match (m >> (3 * c)) & 7 {
            s @ 0..=3 => base[s as usize],
            4 => 0,
            5 => 1,
            _ => base[c],
        };
    }
    if ch == [2, 3, 4, 5] {
        0
    } else {
        u64::from(ch[0])
            | (u64::from(ch[1]) << 8)
            | (u64::from(ch[2]) << 16)
            | (u64::from(ch[3]) << 24)
            | (1u64 << 32)
    }
}

/// A texture entry for a shader-resource (or unordered-access) view of title
/// texture `resource` with D3D12 view description `desc` (none: all of it
/// in its own format): its Metal view's id. The texture is listed for the
/// uploads before submissions (`crate::metal::texture::refresh_viewed`).
fn texture_entry(resource: This, desc: Option<&[u32; 10]>, unordered: bool, meta: &mut SlotMeta) -> Option<Entry> {
    use crate::metal::format;
    // In the view's format where Metal views the texture's so, else the
    // memory's texture in that format.
    let t = match desc.map(|d| d[0]) {
        Some(dxgi) if dxgi != 0 => crate::metal::texture::texture_as(resource, dxgi)?,
        _ => crate::metal::texture::texture(resource)?,
    };
    meta.cache_owner = Some(t.clone());
    if !t.target {
        meta.texture = Some(t.clone());
    }
    if format::has_depth(t.format) || format::has_stencil(t.format) {
        meta.depth = Some((t.clone(), unordered));
    }
    let all = |n: u32, of: u32| if n == u32::MAX || n == 0 { of } else { n };
    if unordered {
        crate::metal::texture::note_unordered(&t);
        // In mapped mode every 2D texture of one sample: the title may map
        // it to read after this slot is made (`crate::texback::slot_watched`).
        if crate::texback::slot_watched(resource) {
            meta.texback = Some(crate::texback::watch_slot(resource as usize));
        }
        // Depth/stencil textures written via compute UAV route to their writable
        // colour twin (matching `crate::twin` on D3D12, e.g. 16-bit material depth
        // and shadow-map copies).
        if format::has_depth(t.format) || format::has_stencil(t.format) {
            let twin = t.depth_twin()?;
            let (dxgi, dimension, level, slice, slices, plane) = match desc {
                Some(d) => {
                    let w = &d[2..];
                    let plane = match d[1] {
                        4 => w[1] as usize,
                        5 => w[3] as usize,
                        _ => 0,
                    };
                    let (lvl, sl, sls) = match d[1] {
                        3 | 5 => (w[0], w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
                        _ => (w[0], 0, 1),
                    };
                    (d[0], d[1], lvl, sl, sls, plane)
                }
                None => (0, 4, 0, 0, 1, 0),
            };
            let pt = twin.planes.get(plane)?;
            let kind = match dimension {
                2 => 2,
                3 => 3,
                4 => 2,
                5 => 3,
                _ => pt.kind,
            };
            let level = level.min(pt.mips.saturating_sub(1));
            let max_slices = pt.depth_or_layers.max(1);
            let slice = slice.min(max_slices.saturating_sub(1));
            let slices = if matches!(kind, 0 | 2) { 1 } else { slices.min(max_slices.saturating_sub(slice)).max(1) };
            let pc = if dxgi == 0 { 0 } else { crate::resource::pc_format(dxgi) };
            let is_int = super::host::integer_format(pc).is_some() || matches!(pc, 22 | 47);
            let view_format = if plane == 1 {
                format::mtl::R8_UINT
            } else if twin.is_u16 {
                if pc == 0 || is_int { format::mtl::R16_UINT } else { format::mtl::R16_UNORM }
            } else if pc == 0 || is_int {
                format::mtl::R32_UINT
            } else {
                format::mtl::R32_FLOAT
            };
            let view = pt.view((view_format, kind, level, 1, slice, slices, 0))?;
            return Some(Entry { gpu: 0, view: view.resource_id, metadata: 0 });
        }
    }
    // Single-sample RGB9E5_FLOAT textures are backed by R32_UINT so aliased
    // UAVs can write them without remaking; default/format-0 SRVs view as RGB9E5.
    let rgb9e5_default = |res: This| -> bool {
        !unordered
            && t.format == format::mtl::R32_UINT
            && crate::resource::texture_memory(res).is_some_and(|(_, rd)| crate::resource::pc_format(rd.format) == 67)
    };
    // The format a view without one of its own reads: the resource's, not
    // that of the resource at this memory that made the Metal texture first.
    let own_format = || crate::resource::texture_memory(resource).map_or(0, |(_, rd)| rd.format);
    let Some(d) = desc else {
        crate::metal::texture::note_viewed_mip(&t, 0);
        let format = if rgb9e5_default(resource) { format::mtl::RGB9E5_FLOAT } else { t.format };
        let swizzle = if unordered { 0 } else { srv_swizzle(format, 0x1688, no_alpha(own_format(), format)) };
        if format != t.format || swizzle != 0 {
            let slices = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
            let view = t.view((format, t.kind, 0, t.mips, 0, slices, swizzle))?;
            return Some(Entry { gpu: 0, view: view.resource_id, metadata: 0 });
        }
        return Some(Entry { gpu: 0, view: t.resource_id, metadata: 0 });
    };
    let (dxgi, dimension) = (d[0], d[1]);
    // Metal texture types by D3D12 view dimension (SRV and UAV numbering
    // agree for these): 1D/1D array are backed by 2D/2D array of height 1
    // because Apple's Metal Shader Converter lowers DXIL Texture1D/1DArray
    // accesses to texture2d / texture2d_array; 2D, 2D array, 2D MS, 2D MS
    // array, 3D, cube (a one-cube array, `cube_kind`), cube array.
    let raw_kind = match dimension {
        2 => 2,
        3 => 3,
        4 => 2,
        5 => 3,
        6 => 4,
        7 => 8,
        8 => 7,
        9 => cube_kind(),
        10 => 6,
        _ => t.kind,
    };
    let kind = if t.kind == 7 { 7 } else { raw_kind };
    // The view's mips and slices: SRVs (most detailed mip, mip count, then
    // first slice and count for arrays) from word 4; UAVs (one mip, then
    // first slice and count) from word 2.
    let (level, levels, slice, slices) = if unordered {
        let w = &d[2..];
        match dimension {
            3 | 5 => (w[0], 1, w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
            _ => (w[0], 1, 0, 1),
        }
    } else {
        let w = &d[4..];
        let levels = |first: u32, n: u32| all(n, t.mips.saturating_sub(first)).min(t.mips.saturating_sub(first)).max(1);
        match dimension {
            3 | 5 => (w[0], levels(w[0], w[1]), w[2], all(w[3], t.depth_or_layers.saturating_sub(w[2]))),
            7 => (0, 1, w[0], all(w[1], t.depth_or_layers.saturating_sub(w[0]))),
            6 => (0, 1, 0, 1),
            10 => (w[0], levels(w[0], w[1]), w[2], all(w[3].saturating_mul(6), t.depth_or_layers.saturating_sub(w[2]))),
            9 => (w[0], levels(w[0], w[1]), 0, 6.min(t.depth_or_layers)),
            _ => (w[0], levels(w[0], w[1]), 0, 1),
        }
    };
    // Clamp level/levels and slice/slices to the texture's actual extents:
    // console/D3D12 descriptors frequently pass 15 / 4095 for "all remaining".
    let level = level.min(t.mips.saturating_sub(1));
    let levels = levels.min(t.mips.saturating_sub(level)).max(1);
    crate::metal::texture::note_viewed_mip(&t, level);
    let max_slices = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
    let slice = if t.kind == 7 { 0 } else { slice.min(max_slices.saturating_sub(1)) };
    let avail = max_slices.saturating_sub(slice).max(1);
    let mut slices = if t.kind == 7 || matches!(kind, 0 | 2 | 4) { 1 } else { slices.min(avail).max(1) };
    if kind == 5 {
        if avail < 6 {
            return None;
        }
        slices = 6;
    } else if kind == 6 {
        if avail < 6 {
            return None;
        }
        slices = (slices / 6).max(1) * 6;
    }
    let requested = if dxgi == 0 { format::mtl::INVALID } else { format::pixel(crate::resource::pc_format(dxgi)) };
    let srv_plane = if unordered {
        0
    } else {
        let w = &d[4..];
        match dimension {
            4 => w[2],
            5 => w[4],
            _ => 0,
        }
    };
    let format = if t.format == format::mtl::DEPTH32_FLOAT_STENCIL8
        && (requested == format::mtl::X32_STENCIL8 || (dxgi == 0 && srv_plane == 1))
    {
        format::mtl::X32_STENCIL8
    } else if dxgi == 0 {
        if rgb9e5_default(resource) { format::mtl::RGB9E5_FLOAT } else { t.format }
    } else if format::has_depth(t.format) || format::has_stencil(t.format) || requested == format::mtl::INVALID {
        t.format
    } else {
        format::view_of(t.format, requested)
    };
    let read_as = if dxgi == 0 { own_format() } else { dxgi };
    let swizzle = if unordered { 0 } else { srv_swizzle(format, d[2], no_alpha(read_as, format)) };
    let Some(view) = t.view((format, kind, level, levels, slice, slices, swizzle)) else {
        static VIEW_FAILS: AtomicU64 = AtomicU64::new(0);
        if VIEW_FAILS.fetch_add(1, Ordering::Relaxed) < 12 {
            tracing::warn!(
                t_fmt = t.format, t_kind = t.kind, t_mips = t.mips, t_layers = t.depth_or_layers,
                format, kind, level, levels, slice, slices, swizzle = format_args!("{swizzle:#x}"),
                unordered, ?d, "metal: texture_entry view failed"
            );
        }
        return None;
    };
    if unordered {
        crate::metal::texture::note_atomic_view(&t, format);
    }
    let min_lod_bits = if unordered {
        0u32
    } else {
        let w = &d[4..];
        let raw = match dimension {
            2 | 8 | 9 => w[2],
            4 => w[3],
            3 | 10 => w[4],
            5 => w[5],
            _ => 0,
        };
        let clamp = f32::from_bits(raw);
        if clamp.is_finite() && clamp > 0.0 {
            (clamp - level as f32).max(0.0).to_bits()
        } else {
            0
        }
    };
    Some(Entry { gpu: 0, view: view.resource_id, metadata: u64::from(min_lod_bits) })
}

/// A buffer view's entry: `len` bytes of title memory at `at`, as view
/// description `desc` (none: all of it) of a shader-resource or unordered
/// view says. Typed views are counted: made as raw ones for now.
fn buffer_view(at: u64, len: u64, desc: Option<&[u32; 10]>, unordered: bool, meta: &mut SlotMeta) -> Entry {
    let (offset, size) = desc.map_or((0, len), |d| buffer_range(d, unordered, len));
    // Shaders may reach it at computed addresses too (`crate::metal::pages`).
    pages::name_holding(at + offset, size);
    // A typed view (a format, neither raw nor structured): a texture buffer
    // in its format, starting where the view does.
    let typed = desc.filter(|d| {
        let words = if unordered { 2 } else { 4 };
        d[1] == 1 && d[0] != 0 && d[8] & 1 == 0 && d[words + 3] == 0
    });
    let place = place_of(at + offset, size);
    let entry = match place {
        Some(p) => {
            meta.wrap_id = p.wrap_id;
            if typed.is_none() && (p.left as u64) < size {
                // Cut short: re-mirror this slot when the rest arrives.
                meta.missed_va = cut_waits_on(at + offset, size);
            }
            Entry { gpu: p.gpu, view: 0, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) }
        }
        None => {
            if at + offset != 0 {
                meta.missed_va = at + offset;
            }
            Entry::default()
        }
    };
    // What the slot takes when its wrap goes: a stand-in, typed or not.
    let stand = stand_in(desc.map_or(0, |d| d[0])).unwrap_or(0);
    meta.null_view = stand;
    if let Some(d) = typed {
        match typed_view(place, at + offset, size, d[0], unordered, meta) {
            Ok(id) => return Entry { view: id, ..entry },
            // A typed access must find a texture buffer: id 0 faults the GPU
            // where D3D12's null view takes it. A stand-in of the format's
            // kind reads 0 and takes the writes.
            // (Where memory is missing, the address it waits on is noted:
            // the start above, the rest in `typed_view`.)
            Err(why) => {
                note_refused(why, at + offset, size, d[0], unordered);
                return Entry { view: stand, ..entry };
            }
        }
    }
    // A raw or structured view: the console keeps a format in every buffer
    // descriptor, and shaders may issue typed accesses through views described
    // as raw or structured. A stand-in texture buffer prevents a GPU fault.
    Entry { view: stand, ..entry }
}

/// The default float stand-in texture buffer resource id (0 if unavailable).
pub(crate) fn stand_in_default() -> u64 {
    stand_in(0).unwrap_or(0)
}

/// A texture buffer typed accesses may go through where a view has none of
/// its own, for DXGI format `dxgi`'s kind (float, unsigned or signed
/// integer): 64K texels of four 32-bit channels over zeros of ours, made
/// once per kind.
fn stand_in(dxgi: u32) -> Option<u64> {
    use crate::metal::format::mtl;
    static STAND_INS: [std::sync::OnceLock<Option<(crate::metal::pages::Ours, u64)>>; 3] =
        [const { std::sync::OnceLock::new() }; 3];
    let (kind, format) = match super::host::integer_format(crate::resource::pc_format(dxgi)) {
        Some(false) => (1, mtl::RGBA32_UINT),
        Some(true) => (2, mtl::RGBA32_SINT),
        None => (0, mtl::RGBA32_FLOAT),
    };
    STAND_INS[kind]
        .get_or_init(|| {
            const TEXELS: u64 = 1 << 16;
            let zeros = crate::metal::pages::Ours::new((TEXELS * 16) as usize)?;
            let v = crate::metal::metal()?.buffer_view(zeros.handle(), 0, TEXELS, format, 16)?;
            Some((zeros, v.resource_id))
        })
        .as_ref()
        .map(|(_, id)| *id)
}

/// A typed buffer view: a texture buffer over a wrap, or over a shadow
/// buffer of ours (`buf_handle`). Held by [`TYPED`] or [`SHADOW_TYPED`] and
/// by every heap slot whose entry names it ([`MetalHeap::set_typed`]), so
/// [`evict_unused_typed`] only takes views no slot holds; dropping the last
/// `Arc` buries its objects (`crate::metal::memory::GRAVE`), which work
/// already submitted may still read.
pub(crate) struct TypedView {
    view_handle: Handle,
    buf_handle: Handle,
    resource_id: u64,
    /// The frame it was last looked up in.
    last_used: AtomicU64,
    /// What a shadow copies; none for a view over a wrap.
    source: Option<ShadowSource>,
}

/// The title memory a shadow is a copy of, and where the copy is.
#[derive(Clone, Copy)]
struct ShadowSource {
    address: u64,
    bytes: usize,
    /// The shared Metal buffer's memory.
    cpu: usize,
    /// The fourth component of a widened RGB32 element.
    widen_w: Option<u32>,
}

impl Drop for TypedView {
    fn drop(&mut self) {
        if self.view_handle != 0 {
            crate::metal::memory::bury_view(self.view_handle);
        }
        if self.buf_handle != 0 {
            crate::metal::memory::bury(self.buf_handle);
        }
    }
}

/// Sharded by wrap instance id: typed buffer views keyed by `wrap_id` ->
/// `(buffer handle, offset in it, texels, Metal format)`.
/// Keying by `wrap_id` makes [`wrap_gone`] O(1) instead of scanning the shard.
const TYPED_SHARDS: usize = 16;
type TypedKey = (Handle, u64, u64, u64);
type TypedMap = HashMap<u64, HashMap<TypedKey, Arc<TypedView>>>;
static TYPED: [RwLock<Option<TypedMap>>; TYPED_SHARDS] = [const { RwLock::new(None) }; TYPED_SHARDS];
static TYPED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Typed views [`evict_unused_typed`] took.
static TYPED_EVICTED: AtomicU64 = AtomicU64::new(0);

/// Why [`typed_view`] gave a slot no view: it reads a stand-in's zeros and
/// drops its writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    /// The view holds no element: nothing to read or write, as on D3D12.
    Empty,
    /// No Metal texture buffer has its format; for reads the three-channel
    /// ones have a copy instead.
    Format,
    /// A writable view whose start is not on 16 bytes.
    Unaligned,
    /// Its memory is not wrapped yet: the slot waits for it.
    Unmapped,
    /// Metal made no buffer or view.
    Failed,
    /// Only a copy could stand in, and it would be over 16 MiB.
    TooLarge,
}

/// Views refused for good ([`note_refused`]) by address, size, format and
/// whether writable, and why: a title that writes the same descriptor again
/// every frame counts once. Each cause keeps its own, no more than
/// [`REFUSED_CAP`], so that one a title meets at ever new addresses hides no
/// other.
static REFUSED: [RwLock<BTreeMap<RefusedKey, Refused>>; 5] = [const { RwLock::new(BTreeMap::new()) }; 5];
type RefusedKey = (u64, u64, u32, bool);
const REFUSED_CAP: usize = 4096;

/// Counts a typed view refused for `why`, and says the first few. Views that
/// hold nothing and those waiting for their memory are none of these.
fn note_refused(why: Refused, address: u64, size: u64, dxgi: u32, unordered: bool) {
    let kept = match why {
        Refused::Empty | Refused::Unmapped => return,
        Refused::Failed => &REFUSED[0],
        Refused::Unaligned => &REFUSED[1],
        Refused::Format if unordered => &REFUSED[2],
        Refused::Format => &REFUSED[3],
        Refused::TooLarge => &REFUSED[4],
    };
    let key = (address, size, dxgi, unordered);
    {
        let seen = kept.read().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= REFUSED_CAP || seen.contains_key(&key) {
            return;
        }
    }
    let mut seen = kept.write().unwrap_or_else(|e| e.into_inner());
    if seen.insert(key, why).is_none() && seen.len() <= 4 {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            size,
            dxgi,
            unordered,
            ?why,
            "metal: no typed buffer view; its slot reads zeros and drops its writes"
        );
    }
}

/// Every view [`note_refused`] keeps.
fn refused() -> BTreeMap<RefusedKey, Refused> {
    let mut all = BTreeMap::new();
    for kept in &REFUSED {
        all.extend(kept.read().unwrap_or_else(|e| e.into_inner()).iter().map(|(k, why)| (*k, *why)));
    }
    all
}

/// `seen` in numbers, for [`typed_stats`]; at [`REFUSED_CAP`] a cause has
/// stopped counting.
fn refused_stats(seen: &BTreeMap<RefusedKey, Refused>) -> String {
    let count = |of: Refused, writable: bool| seen.iter().filter(|&(k, &why)| why == of && k.3 == writable).count();
    let [unaligned, no_format] = [Refused::Unaligned, Refused::Format].map(|why| count(why, true));
    let [too_large, unread] = [Refused::TooLarge, Refused::Format].map(|why| count(why, false));
    format!(
        "typed_failed={} typed_writes_lost={} (unaligned={unaligned} format={no_format}) typed_reads_lost={} (too_large={too_large} format={unread})",
        count(Refused::Failed, false) + count(Refused::Failed, true),
        unaligned + no_format,
        too_large + unread
    )
}

/// More cached typed views than these (over wraps, shadows) and
/// [`evict_unused_typed`] takes those no slot holds that went
/// [`TYPED_MIN_AGE`] frames without a lookup.
const TYPED_CAP: usize = 2048;
const SHADOW_CAP: usize = 256;
const TYPED_MIN_AGE: u64 = 60;

#[inline]
fn typed_shard(wrap_id: u64) -> &'static RwLock<Option<TypedMap>> {
    &TYPED[(wrap_id as usize) & (TYPED_SHARDS - 1)]
}

/// Shadow typed SRV buffers for formats Metal lacks natively (`RGB32` `dxgi=6/7/8`,
/// widened 12->16 B/element to `RGBA32`) and for unaligned (`offset % 16 != 0`)
/// typed SRVs. Keyed by `wrap_id` so [`wrap_gone`] releases them in O(1).
type ShadowKey = (u64, u64, u32);
type ShadowMap = HashMap<u64, HashMap<ShadowKey, Arc<TypedView>>>;
static SHADOW_TYPED: RwLock<Option<ShadowMap>> = RwLock::new(None);
static SHADOW_TYPED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Copies `src`, title memory's bytes, into shared Metal buffer memory
/// `dst_cpu` (widened from 12 to 16 bytes an element when `widen_w` is
/// `Some`). Writes only what differs; whether anything did.
fn write_shadow(src: &[u8], dst_cpu: usize, widen_w: Option<u32>) -> bool {
    let Some(w) = widen_w else {
        // SAFETY: `dst_cpu` is a live Metal shared buffer of at least `src.len()` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut u8, src.len()) };
        let changed = dst != src;
        if changed {
            dst.copy_from_slice(src);
        }
        return changed;
    };
    let count = src.len() / 12;
    // SAFETY: `dst_cpu` is a live Metal shared buffer of at least `count * 16` bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut [u32; 4], count) };
    let mut changed = false;
    for (texel, b) in dst.iter_mut().zip(src.as_chunks::<12>().0) {
        let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        let now = [word(0), word(4), word(8), w];
        if *texel != now {
            *texel = now;
            changed = true;
        }
    }
    changed
}

/// Fills a new shadow's copy from title memory; left as it is (zeros) where
/// that cannot be read.
fn fill_shadow(source: ShadowSource) {
    let mut bytes = vec![0; source.bytes];
    if crate::host::read_into(source.address as *const u8, &mut bytes) {
        write_shadow(&bytes, source.cpu, source.widen_w);
    }
}

/// Whether shadows heap slots hold are brought up to date with title memory
/// before each submission. `MACBOX_METAL_SHADOW_REFRESH=0`: a shadow keeps
/// the bytes it was made with until its wrap goes or it is evicted.
fn shadow_refresh_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_METAL_SHADOW_REFRESH").map_or(true, |v| v != "0");
        if !on {
            tracing::info!("MACBOX_METAL_SHADOW_REFRESH=0: copies of title memory behind typed buffer views keep the bytes they were made with");
        }
        on
    })
}

/// Since the last [`take_shadow_stats`]: refreshes, copies looked at, copies
/// whose memory had changed, reads of title memory, bytes read, copies that
/// could not be read, and time (ns).
static SHADOW_REFRESH: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Title memory further apart than this is read apart, and no joined read is
/// longer than the second.
const SHADOW_GAP: u64 = 4 << 10;
const SHADOW_READ: u64 = 1 << 20;

/// Joins `ranges` (address, length; sorted by address) that are near each
/// other into reads: each read's address, length and the ranges it covers.
fn shadow_reads(ranges: &[(u64, u64)]) -> Vec<(u64, u64, std::ops::Range<usize>)> {
    let mut reads: Vec<(u64, u64, std::ops::Range<usize>)> = Vec::new();
    for (i, &(at, len)) in ranges.iter().enumerate() {
        let end = at.saturating_add(len);
        if let Some((start, read, covers)) = reads.last_mut() {
            let joined = end.max(*start + *read) - *start;
            if at <= start.saturating_add(*read).saturating_add(SHADOW_GAP) && joined <= SHADOW_READ {
                *read = joined;
                covers.end = i + 1;
                continue;
            }
        }
        reads.push((at, len, i..i + 1));
    }
    reads
}

/// Brings the shadows heap slots hold up to date with title memory, if
/// [`shadow_refresh_on`]. Called as work goes to the submit worker, after the
/// heaps are synced, with the queues' lock held: it takes no lock that waits
/// for that one. A shadow stands for one address, so work still running that reads
/// it sees the rewrite exactly as it would reading title memory itself. What
/// the GPU writes to the memory in this submission is not seen.
pub(crate) fn refresh_shadows() {
    if shadow_refresh_on() && SHADOW_TYPED_COUNT.load(Ordering::Relaxed) != 0 {
        refresh_held_shadows();
    }
}

fn refresh_held_shadows() {
    /// One refresh at a time, so that bytes read earlier never replace later ones.
    static ONE: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
    let mut bytes = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let t0 = std::time::Instant::now();
    // Held: by the map and by a slot (or a lookup under way, which costs one
    // read). Taken out of the lock first, as reading takes a while.
    let mut held: Vec<(ShadowSource, Arc<TypedView>)> = Vec::new();
    if let Some(map) = SHADOW_TYPED.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        for tv in map.values().flat_map(|by_key| by_key.values()) {
            if let Some(source) = tv.source.filter(|_| Arc::strong_count(tv) > 1) {
                held.push((source, tv.clone()));
            }
        }
    }
    held.sort_unstable_by_key(|(s, _)| s.address);
    let ranges: Vec<(u64, u64)> = held.iter().map(|(s, _)| (s.address, s.bytes as u64)).collect();
    let (mut changed, mut reads, mut read_bytes, mut failed) = (0, 0, 0, 0);
    for (at, len, covers) in shadow_reads(&ranges) {
        let len = len as usize;
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        (reads, read_bytes) = (reads + 1, read_bytes + len as u64);
        let whole = crate::host::read_into(at as *const u8, &mut bytes[..len]);
        for (source, _) in &held[covers.clone()] {
            let from = if whole { (source.address - at) as usize } else { 0 };
            if !whole {
                // A page between them, or of one of them, cannot be read.
                (reads, read_bytes) = (reads + 1, read_bytes + source.bytes as u64);
                if !crate::host::read_into(source.address as *const u8, &mut bytes[..source.bytes]) {
                    failed += 1;
                    continue;
                }
            }
            changed += u64::from(write_shadow(&bytes[from..from + source.bytes], source.cpu, source.widen_w));
        }
    }
    let now = [1, held.len() as u64, changed, reads, read_bytes, failed, t0.elapsed().as_nanos() as u64];
    for (total, n) in SHADOW_REFRESH.iter().zip(now) {
        total.fetch_add(n, Ordering::Relaxed);
    }
}

/// What [`refresh_shadows`] did since the last call, a frame over `frames`
/// frames (`MACBOX_METAL_STATS`).
pub(crate) fn take_shadow_stats(frames: f64) -> String {
    let f = frames.max(1.0);
    let [runs, held, changed, reads, bytes, failed, ns] = std::array::from_fn(|i| SHADOW_REFRESH[i].swap(0, Ordering::Relaxed) as f64 / f);
    format!(
        "shadow_refresh=runs={runs:.1} held={held:.1} changed={changed:.1} reads={reads:.1} kib={:.1} failed={failed:.1} ms={:.3}",
        bytes / 1024.0,
        ns / 1e6
    )
}

#[allow(clippy::too_many_arguments)]
fn shadow_typed_view(
    wrap_id: u64,
    address: u64,
    src_bytes: u64,
    dxgi: u32,
    mtl_format: u64,
    texels: u64,
    dst_elem_bytes: u64,
    widen_w: Option<u32>,
    meta: &mut SlotMeta,
) -> Result<u64, Refused> {
    const MAX_SHADOW_BYTES: u64 = 16 << 20;
    let dst_bytes = texels.checked_mul(dst_elem_bytes).ok_or(Refused::TooLarge)?;
    if src_bytes == 0 || dst_bytes == 0 {
        return Err(Refused::Empty);
    }
    if dst_bytes > MAX_SHADOW_BYTES {
        return Err(Refused::TooLarge);
    }
    let key = (address, src_bytes, dxgi);
    let frame = crate::frame::current();
    if let Some(tv) = SHADOW_TYPED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&wrap_id))
        .and_then(|w| w.get(&key))
        .cloned()
    {
        return Ok(hold_typed(tv, frame, meta));
    }
    let m = crate::metal::metal().ok_or(Refused::Failed)?;
    // 64 KiB multiple so `make_buffer` suballocates from `buf_heaps` with no residency churn.
    let alloc_len = (dst_bytes as usize).next_multiple_of(65536);
    let buf = m.new_buffer(alloc_len).ok_or(Refused::Failed)?;
    let source = ShadowSource { address, bytes: src_bytes as usize, cpu: buf.cpu, widen_w };
    fill_shadow(source);
    let Some(v) = m.buffer_view(buf.handle, 0, texels, mtl_format, dst_elem_bytes) else {
        crate::metal::memory::bury(buf.handle);
        return Err(Refused::Failed);
    };
    let made = Arc::new(TypedView {
        view_handle: v.handle,
        buf_handle: buf.handle,
        resource_id: v.resource_id,
        last_used: AtomicU64::new(frame),
        source: Some(source),
    });
    let tv = {
        let mut guard = SHADOW_TYPED.write().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get_or_insert_with(HashMap::new).entry(wrap_id).or_default();
        match entry.get(&key) {
            Some(existing) => existing.clone(),
            None => {
                entry.insert(key, made.clone());
                SHADOW_TYPED_COUNT.fetch_add(1, Ordering::Relaxed);
                made
            }
        }
    };
    // Made twice at once: the loser's `made` is buried here.
    Ok(hold_typed(tv, frame, meta))
}

/// Hands typed view `tv`, looked up in `frame`, to the slot `meta` is made
/// for: its resource id.
fn hold_typed(tv: Arc<TypedView>, frame: u64, meta: &mut SlotMeta) -> u64 {
    if tv.last_used.load(Ordering::Relaxed) != frame {
        tv.last_used.store(frame, Ordering::Relaxed);
    }
    let id = tv.resource_id;
    meta.typed_view = Some(tv);
    id
}

/// Queries the Windows VM state and protection at `address` for rare
/// refusal diagnostics (never called on the hot path). Direct-mapped Metal
/// physical reservations are backed by committed placeholder memory in Wine,
/// so an unwrapped address inside one is reported as `unmapped_phys_res`
/// rather than `commit`.
fn vm_state_at(address: u64) -> (&'static str, u32) {
    if crate::watch::metal_physical_reservation_end(address as usize).is_some() {
        return ("unmapped_phys_res", 0);
    }
    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: `VirtualQuery` queries the OS virtual-memory table without reading `address`.
    let ok = unsafe {
        VirtualQuery(
            address as *const std::ffi::c_void,
            &mut mbi,
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if ok == 0 {
        return ("query_failed", 0);
    }
    let state = match mbi.State {
        MEM_COMMIT => "commit",
        MEM_RESERVE => "reserve",
        MEM_FREE => "free",
        _ => "other",
    };
    (state, mbi.Protect)
}

/// A texture buffer for a typed view of `size` bytes of title memory at
/// `address` in DXGI format `dxgi`: its resource id. Widens `RGB32` SRVs
/// (`dxgi=6/7/8`) to `RGBA32`, clamps to the available contiguous wrap prefix,
/// and shadows unaligned (`offset % 16 != 0`) typed SRVs so shaders read real
/// data instead of zeros.
fn typed_view(
    place: Option<crate::metal::memory::Place>,
    address: u64,
    size: u64,
    dxgi: u32,
    unordered: bool,
    meta: &mut SlotMeta,
) -> Result<u64, Refused> {
    use crate::metal::format;
    let pc = crate::resource::pc_format(dxgi);
    let (bytes, block) = crate::resource::element(dxgi).ok_or(Refused::Format)?;
    if bytes == 0 || size < bytes {
        return Err(Refused::Empty);
    }
    if block != 1 {
        return Err(Refused::Format);
    }
    let Some(place) = place else {
        if address >= 0x10000 && crate::unwrapped_views::note() {
            let (below, above) = crate::metal::memory::wrap_neighbours(address as usize);
            let (vm_state, vm_protect) = vm_state_at(address);
            let fmt = |n: Option<crate::metal::memory::Neighbour>| {
                n.map_or_else(|| "none".to_owned(), |n| format!("base={:#x} size={:#x} distance={:#x}", n.base, n.len, n.distance))
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                size,
                dxgi,
                vm_state,
                vm_protect = format_args!("{vm_protect:#x}"),
                wrap_below = %fmt(below),
                wrap_above = %fmt(above),
                "metal: a typed view outside any wrap"
            );
        }
        return Err(Refused::Unmapped);
    };
    let avail = place.left as u64;
    if avail < size {
        // Re-mirror this slot if tail pages arrive later, while reading the valid prefix now.
        if address != 0 {
            // Other wraps may hold what follows: it waits on the first page
            // none does (the next one where that came meanwhile, for the
            // writer's look at it).
            let tail = address.saturating_add(avail);
            meta.missed_va = crate::metal::memory::first_gap(tail, size - avail).unwrap_or(tail);
        }
        if avail < bytes {
            return Err(Refused::Unmapped);
        }
    }
    let effective = size.min(avail);
    // 3-channel 32-bit typed SRVs (`R32G32B32_FLOAT/UINT/SINT`, dxgi=6/7/8):
    // Metal has no 96-bit texture buffer format, so widen to RGBA32 (matching D3D12).
    if matches!(pc, 6..=8) {
        if unordered {
            return Err(Refused::Format);
        }
        let (mtl_fmt, w) = match pc {
            6 => (format::mtl::RGBA32_FLOAT, 1.0f32.to_bits()),
            7 => (format::mtl::RGBA32_UINT, 1u32),
            _ => (format::mtl::RGBA32_SINT, 1u32),
        };
        let texels = effective / 12;
        return shadow_typed_view(place.wrap_id, address, texels * 12, dxgi, mtl_fmt, texels, 16, Some(w), meta);
    }
    let format = format::pixel(pc);
    if format == format::mtl::INVALID {
        return Err(Refused::Format);
    }
    let width = effective / bytes;
    if place.offset % 16 != 0 {
        if unordered {
            return Err(Refused::Unaligned);
        }
        return shadow_typed_view(place.wrap_id, address, width * bytes, dxgi, format, width, bytes, None, meta);
    }
    let key = (place.handle, place.offset, width, format);
    let shard = typed_shard(place.wrap_id);
    let frame = crate::frame::current();
    if let Some(tv) = shard
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&place.wrap_id))
        .and_then(|w| w.get(&key))
        .cloned()
    {
        return Ok(hold_typed(tv, frame, meta));
    }
    let mut typed = shard.write().unwrap_or_else(|e| e.into_inner());
    let by_wrap = typed.get_or_insert_with(HashMap::new).entry(place.wrap_id).or_default();
    if let Some(tv) = by_wrap.get(&key) {
        return Ok(hold_typed(tv.clone(), frame, meta));
    }
    let v = crate::metal::metal().and_then(|m| m.buffer_view(place.handle, place.offset, width, format, bytes)).ok_or(Refused::Failed)?;
    let tv = Arc::new(TypedView { view_handle: v.handle, buf_handle: 0, resource_id: v.resource_id, last_used: AtomicU64::new(frame), source: None });
    by_wrap.insert(key, tv.clone());
    TYPED_COUNT.fetch_add(1, Ordering::Relaxed);
    drop(typed);
    Ok(hold_typed(tv, frame, meta))
}

/// Wrap instance `wrap_id` is released (`crate::metal::memory`): the slots
/// made from it are made null, and its typed views are removed in O(1) and
/// returned for the caller to drop once its locks are released (each is
/// buried once in-flight GPU work finishes).
pub(crate) fn wrap_gone(wrap_id: u64) -> Vec<Arc<TypedView>> {
    let mut views = forget_uses(wrap_id);
    if let Some(removed) = typed_shard(wrap_id)
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|m| m.remove(&wrap_id))
    {
        TYPED_COUNT.fetch_sub(removed.len(), Ordering::Relaxed);
        views.extend(removed.into_values());
    }
    if SHADOW_TYPED_COUNT.load(Ordering::Relaxed) != 0
        && let Some(removed) = SHADOW_TYPED
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.remove(&wrap_id))
    {
        SHADOW_TYPED_COUNT.fetch_sub(removed.len(), Ordering::Relaxed);
        views.extend(removed.into_values());
    }
    views
}

/// Takes typed views out of [`TYPED`] (while more than [`TYPED_CAP`] are
/// cached) and [`SHADOW_TYPED`] (more than [`SHADOW_CAP`]) that no heap slot
/// holds and that went [`TYPED_MIN_AGE`] frames or more without a lookup:
/// each is otherwise kept until its wrap goes, and long-lived wraps gather
/// one per offset, width and format a title ever viewed. A view looked up
/// again is made again (a shadow copied again from title memory).
pub(crate) fn evict_unused_typed(frame: u64) {
    evict_typed(frame, TYPED_CAP, SHADOW_CAP, &|_| true);
}

/// [`evict_unused_typed`] with caps of its own, over the wraps `wraps` names.
fn evict_typed(frame: u64, typed_cap: usize, shadow_cap: usize, wraps: &dyn Fn(u64) -> bool) {
    fn take_idle<K: Copy + Eq + std::hash::Hash>(
        map: &mut HashMap<u64, HashMap<K, Arc<TypedView>>>,
        frame: u64,
        wraps: &dyn Fn(u64) -> bool,
        out: &mut Vec<Arc<TypedView>>,
    ) -> usize {
        let before = out.len();
        map.retain(|&wrap_id, by_key| {
            if wraps(wrap_id) {
                let idle: Vec<K> = by_key
                    .iter()
                    .filter(|(_, tv)| {
                        Arc::strong_count(tv) == 1 && frame.saturating_sub(tv.last_used.load(Ordering::Relaxed)) >= TYPED_MIN_AGE
                    })
                    .map(|(&k, _)| k)
                    .collect();
                out.extend(idle.iter().filter_map(|k| by_key.remove(k)));
            }
            !by_key.is_empty()
        });
        out.len() - before
    }
    let mut taken: Vec<Arc<TypedView>> = Vec::new();
    if TYPED_COUNT.load(Ordering::Relaxed) > typed_cap {
        for shard in &TYPED {
            // The shard's write lock keeps lookups from handing out a view
            // between its count check and its removal.
            let mut guard = shard.write().unwrap_or_else(|e| e.into_inner());
            if let Some(map) = guard.as_mut() {
                let n = take_idle(map, frame, wraps, &mut taken);
                TYPED_COUNT.fetch_sub(n, Ordering::Relaxed);
            }
        }
    }
    if SHADOW_TYPED_COUNT.load(Ordering::Relaxed) > shadow_cap {
        let mut guard = SHADOW_TYPED.write().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_mut() {
            let n = take_idle(map, frame, wraps, &mut taken);
            SHADOW_TYPED_COUNT.fetch_sub(n, Ordering::Relaxed);
        }
    }
    TYPED_EVICTED.fetch_add(taken.len() as u64, Ordering::Relaxed);
    drop(taken);
}

/// Typed views cached over wraps and shadows, those evicted, and those that
/// could not be made (`MACBOX_METAL_STATS`).
pub(crate) fn typed_stats() -> String {
    format!(
        "typed={} shadow_typed={} typed_evicted={} {}",
        TYPED_COUNT.load(Ordering::Relaxed),
        SHADOW_TYPED_COUNT.load(Ordering::Relaxed),
        TYPED_EVICTED.load(Ordering::Relaxed),
        refused_stats(&refused())
    )
}

/// Where `len` bytes at `va` sit in a wrap. A miss on readable committed
/// memory wraps that commit first: the GPU would otherwise read a zero
/// stand-in for bytes the CPU already has.
fn place_of(va: u64, len: u64) -> Option<crate::metal::memory::Place> {
    let found = crate::metal::memory::translate(va, len);
    if found.is_some() || va < 0x10000 {
        return found;
    }
    if crate::metal::memory::cover_committed(va, len) {
        crate::metal::memory::translate(va, len)
    } else {
        None
    }
}

/// The address a slot waits on for a view of `size` bytes at `address` that
/// was cut short: the first address of the range no wrap holds (a wrap
/// arriving there wakes the slot). 0 where wraps hold all of it.
fn cut_waits_on(address: u64, size: u64) -> u64 {
    if address == 0 {
        return 0;
    }
    crate::metal::memory::first_gap(address, size).unwrap_or(0)
}

/// A buffer entry for `size` bytes of title memory at `address`: its GPU
/// address and size, or null where no wrap holds it.
fn buffer(address: u64, size: u64, meta: &mut SlotMeta) -> Entry {
    let view = stand_in(0).unwrap_or(0);
    match place_of(address, size) {
        Some(p) => {
            meta.wrap_id = p.wrap_id;
            meta.null_view = view;
            if (p.left as u64) < size {
                // Cut short: re-mirror this slot when the rest arrives.
                meta.missed_va = cut_waits_on(address, size);
            }
            Entry { gpu: p.gpu, view, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) }
        }
        None => {
            if address != 0 {
                meta.missed_va = address;
            }
            Entry { gpu: 0, view, metadata: 0 }
        }
    }
}

/// A console sampler description (`CreateSamplerX`) as the D3D12
/// description's 13 words [`sampler_entry`] takes.
fn console_sampler_words(words: &[u32; 27]) -> [u32; 13] {
    let d = crate::sampler::console(words, true);
    let b = d.BorderColor;
    [
        d.Filter.0 as u32,
        d.AddressU.0 as u32,
        d.AddressV.0 as u32,
        d.AddressW.0 as u32,
        d.MipLODBias.to_bits(),
        d.MaxAnisotropy,
        d.ComparisonFunc.0 as u32,
        b[0].to_bits(),
        b[1].to_bits(),
        b[2].to_bits(),
        b[3].to_bits(),
        d.MinLOD.to_bits(),
        d.MaxLOD.to_bits(),
    ]
}

/// A LOD bias (float bits) in the steps Metal keeps, signed 4.6 fixed point,
/// so that biases it takes as one share a sampler. Not a number: 0.
fn native_bias(bits: u32) -> u32 {
    let bias = f32::from_bits(bits);
    let steps = if bias.is_nan() { 0.0 } else { (bias * 64.0).round().clamp(-1024.0, 1023.0) };
    // No negative zero: it would be a sampler of its own.
    if steps == 0.0 { 0 } else { (steps / 64.0).to_bits() }
}

/// Metal sampler states by D3D12 description, made once each.
static SAMPLERS: RwLock<Option<HashMap<[u32; 13], (Handle, u64)>>> = RwLock::new(None);

/// A sampler entry for a D3D12 sampler description (as 13 words: filter,
/// address U V W, LOD bias, anisotropy, compare, border RGBA, LOD min and
/// max): the Metal sampler's id, and its LOD bias in the metadata, which
/// shaders converted with the LOD bias flag read. Where they are not
/// (`Metal::native_lod_bias`) the Metal sampler has the bias and the metadata
/// none, so that it counts once.
fn sampler_entry(mut words: [u32; 13]) -> Entry {
    let native = crate::metal::metal().is_some_and(|m| m.native_lod_bias());
    let metadata = if native {
        words[4] = native_bias(words[4]);
        0
    } else {
        u64::from(words[4])
    };
    if let Some(&(_, id)) = SAMPLERS.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&words)) {
        return Entry { gpu: id, view: 0, metadata };
    }
    let mut map = SAMPLERS.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let id = match map.get(&words) {
        Some(&(_, id)) => id,
        None => {
            let Some(m) = crate::metal::metal() else { return Entry::default() };
            let lod_bias = if native { u64::from(words[4]) } else { 0 };
            let args = SamplerArgs { lod_bias, ..sampler_args(&words) };
            let Some(s) = m.sampler(args) else { return Entry::default() };
            map.insert(words, (s.handle, s.resource_id));
            s.resource_id
        }
    };
    Entry { gpu: id, view: 0, metadata }
}

/// The table Apple's converter adds after a root signature's parameters
/// when it has static samplers (its reflection: a `Table` of slot and space
/// −1 at the end of the top-level argument buffer): a sampler entry per
/// static sampler, in the root signature's order, as heap entries are. The
/// shaders read it for the samplers they do not make constant; without it
/// they read a pointer from past the arguments (shader validation: a load
/// at offset 32 of a 32-byte argument buffer). Tables are shared by every
/// pipeline with the same samplers; their GPU address.
pub(crate) fn static_sampler_table(samplers: &[gdk_shader::emit::root::RootSampler]) -> Option<u64> {
    if samplers.is_empty() {
        return None;
    }
    // D3D12_SAMPLER_DESC words: the filter the host takes, address modes,
    // LOD bias, anisotropy, comparison, border colour, LOD range.
    let words: Vec<[u32; 13]> = samplers
        .iter()
        .map(|r| {
            let s = &r.sampler;
            // D3D12_STATIC_BORDER_COLOR: transparent black, opaque black,
            // opaque white (and their integer forms).
            let border = match s.border {
                1 | 3 => [0.0, 0.0, 0.0, 1.0],
                2 | 4 => [1.0, 1.0, 1.0, 1.0],
                _ => [0.0f32; 4],
            };
            [
                r.filter,
                s.address[0],
                s.address[1],
                s.address[2],
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison,
                border[0].to_bits(),
                border[1].to_bits(),
                border[2].to_bits(),
                border[3].to_bits(),
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
            ]
        })
        .collect();
    struct Tables {
        made: HashMap<Vec<[u32; 13]>, u64>,
        blocks: Vec<pages::Ours>,
        used: usize,
    }
    static TABLES: Mutex<Option<Tables>> = Mutex::new(None);
    const BLOCK: usize = 1 << 20;
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let t = tables.get_or_insert_with(|| Tables { made: HashMap::new(), blocks: Vec::new(), used: BLOCK });
    if let Some(&gpu) = t.made.get(&words) {
        return Some(gpu);
    }
    let bytes = words.len() * size_of::<Entry>();
    if bytes > BLOCK {
        return None;
    }
    if t.used + bytes > BLOCK {
        t.blocks.push(pages::Ours::new(BLOCK)?);
        t.used = 0;
    }
    let block = t.blocks.last()?;
    for (i, w) in words.iter().enumerate() {
        let e = sampler_entry(*w);
        // SAFETY: inside the block: `used + bytes` fits.
        unsafe { block.at.add(t.used).cast::<Entry>().add(i).write(e) };
    }
    let gpu = block.gpu + t.used as u64;
    t.used += bytes;
    t.made.insert(words, gpu);
    Some(gpu)
}

/// Whether D3D12's min/max sampler reductions reach Metal
/// (`MACBOX_SAMPLER_REDUCTION=0`: such samplers average, as before).
fn reduction_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_SAMPLER_REDUCTION").is_none_or(|v| v != "0"))
}

/// D3D12's filter reduction (bits 7-8: minimum 2, maximum 3) as Metal's
/// `MTLSamplerReductionMode` (weighted average 0, minimum 1, maximum 2).
/// Apple documents it as applied only when the min, mag and mip filters
/// are all linear (`all_linear`, from the sampler's other arguments); the
/// Metal suite prints what this GPU does otherwise. The first such
/// samplers, then one at each power of two, are logged with their filter
/// and whether they are all linear.
fn sampler_reduction(filter: u32, all_linear: bool) -> u64 {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let mode = match filter >> 7 & 3 {
        2 => 1,
        3 => 2,
        _ => return 0,
    };
    let on = reduction_on();
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 3 || n.is_power_of_two() {
        tracing::info!(n, filter = format_args!("{filter:#x}"), all_linear, on, "metal: min/max reduction sampler");
    }
    if on { mode } else { 0 }
}

/// A D3D12 sampler description as Metal's.
fn sampler_args(w: &[u32; 13]) -> SamplerArgs {
    let filter = w[0];
    let linear = |bit: u32| u64::from(filter >> bit & 1);
    let anisotropic = filter & 0x40 != 0;
    let comparison = filter & 0x180 == 0x80;
    // D3D12 address modes (wrap 1, mirror 2, clamp 3, border 4, mirror
    // once 5) as Metal's.
    let address = |m: u32| match m {
        1 => 2,
        2 => 3,
        4 => 5,
        5 => 1,
        _ => 0,
    };
    // Metal's border colours: transparent black 0, opaque black 1, opaque
    // white 2. Depth/shadow samplers often specify (1, 0, 0, 0) for far-plane
    // white in R; map both (1, 1, 1, 1) and (1, 0, 0, 0) to opaque white.
    let (r, g, b, a) = (f32::from_bits(w[7]), f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10]));
    let border = if r >= 0.5 && (a >= 0.5 || (g < 0.5 && b < 0.5)) {
        2
    } else if a >= 0.5 {
        1
    } else {
        0
    };
    let lod_min_f = f32::from_bits(w[11]);
    let lod_min = if lod_min_f.is_finite() { lod_min_f.max(0.0) } else { 0.0 };
    let lod_max_f = f32::from_bits(w[12]);
    let lod_max = if lod_max_f.is_finite() { lod_max_f.max(lod_min) } else { f32::MAX };
    let (min, mag) = if anisotropic { (1, 1) } else { (linear(4), linear(2)) };
    // Metal: not mipmapped 0, nearest 1, linear 2.
    let mip = 1 + linear(0);
    SamplerArgs {
        min,
        mag,
        mip,
        u: address(w[1]),
        v: address(w[2]),
        w: address(w[3]),
        compare: if comparison { crate::pipeline::metal::compare(windows::Win32::Graphics::Direct3D12::D3D12_COMPARISON_FUNC(w[6] as i32)) } else { 0 },
        anisotropy: if anisotropic { u64::from(w[5].clamp(1, 16)) } else { 1 },
        lod_min: u64::from(lod_min.to_bits()),
        lod_max: u64::from(lod_max.to_bits()),
        border,
        normalized: 1,
        // Min/max samplers (depth pyramids: the nearest or farthest depth
        // of a texel's footprint) averaged give depths between the two, so
        // tests against the pyramid depend on which side of an edge a
        // texel falls.
        reduction: sampler_reduction(filter, min == 1 && mag == 1 && mip == 2),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A heap's table of slots takes memory where something was written.
    #[test]
    fn an_unused_slot_table_takes_no_memory() {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // What the whole process has is asked, so in one of its own: other
        // tests take and free as much meanwhile. (Wine on macOS answers the
        // question for single pages, `QueryWorkingSetEx`, with none.)
        const CHILD: &str = "MACBOX_TEST_SLOT_TABLE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "descriptor::metal::tests::an_unused_slot_table_takes_no_memory";
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("run the test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "the child, {}: {stdout}{}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        let resident = || {
            let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
            // SAFETY: a counter struct of its size, for this process.
            assert_ne!(unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) }, 0);
            c.WorkingSetSize
        };
        let n = 32 << 20;
        let before = resident();
        let table = zeros(n);
        let took = resident().saturating_sub(before);
        assert!(took < n, "{took} bytes for {} never touched", 8 * n);
        assert_eq!((table.len(), table[n - 1].load(Ordering::Relaxed)), (n, 0));
        table[n / 2].store(7, Ordering::Relaxed);
        assert_eq!([n / 2 - 1, n / 2, n / 2 + 1].map(|i| table[i].load(Ordering::Relaxed)), [0, 7, 0]);
        // A quarter of it touched shows.
        (0..n / 4).step_by(512).for_each(|i| table[i].store(1, Ordering::Relaxed));
        let took = resident().saturating_sub(before);
        assert!(took >= 2 * n, "{took} bytes with {} written", 2 * n);
        assert!(zeros(0).is_empty());
    }

    #[cfg(macbox_dxc_metal)]
    const TYPED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-typed.dxil"));

    /// Typed buffer views as texture buffers (`typed_view`): typed-test.hlsl
    /// reads 16 RGBA8 unorm texels through a typed SRV made from a view
    /// description and writes 3i + 1 through an R32 uint typed UAV, every
    /// value checked.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn typed_buffer_views_read_and_write_in_their_format() {
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_buffer_views_read_and_write_in_their_format";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(TYPED, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, uav, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [data, uav, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            // Title buffers, so naming them leaves no window over memory
            // other tests take after (`pages::name_holding`).
            pages::name_buffer(at, 1 << 16);
        }
        // Texel k (from element 4, so 16 bytes in): bytes (k, 2k, 3k, 255).
        for k in 0..64u64 {
            // SAFETY: inside `data`.
            unsafe { ((data + (4 + k) * 4) as *mut [u8; 4]).write([k as u8, 2 * k as u8, 3 * k as u8, 255]) };
        }
        // An RGBA8_UNORM SRV of 64 elements from element 4; an R32_UINT UAV of 64.
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[4], srv[6]) = (28, 1, 4, 64);
        let mut uav_desc = [0u32; 10];
        (uav_desc[0], uav_desc[1], uav_desc[4]) = (42, 1, 64);
        let entries = [
            Entry::default(),
            buffer_view(data, 1 << 16, Some(&srv), false, &mut SlotMeta::default()),
            buffer_view(uav, 1 << 16, Some(&uav_desc), true, &mut SlotMeta::default()),
            buffer(out, 1 << 16, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "texture buffers made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        // SAFETY: the outputs' first words; the GPU is done.
        let (floats, words) = unsafe { (std::slice::from_raw_parts(out as *const f32, 64), std::slice::from_raw_parts(uav as *const u32, 16)) };
        for k in 0..16 {
            let want = [k as f32 / 255.0, 2.0 * k as f32 / 255.0, 3.0 * k as f32 / 255.0, 1.0];
            for (j, w) in want.iter().enumerate() {
                assert!((floats[k * 4 + j] - w).abs() < 1e-3, "texel {k} channel {j}: {} for {w}", floats[k * 4 + j]);
            }
            assert_eq!(words[k], 3 * k as u32 + 1, "element {k} written in its format");
        }
        for at in [data, uav, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, uav, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_placed_buffer_view_is_the_range_of_its_memory() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED a_placed_buffer_view_is_the_range_of_its_memory: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        // A buffer of 64 KiB; a raw SRV of 0x20 elements from element 0x10.
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 1 << 16;
        let mut desc = [0u32; 16];
        desc[0] = 39;
        desc[1] = 1;
        desc[4] = 0x10;
        desc[6] = 0x20;
        desc[8] = 1;
        desc[10] = at as u32;
        desc[11] = (at >> 32) as u32;
        let e = entry(&View::Placed(false, resource, desc), false, &mut SlotMeta::default());
        let base = crate::metal::memory::translate(at, 1).expect("wrapped").gpu;
        assert_eq!((e.gpu, e.metadata), (base + 0x40, 0x80));
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A placed buffer whose description leaves Width 0 (`placed_len`):
    /// its views take their range from the view, raw and typed alike, where
    /// they were empty (a raw view of no length, a typed one the shared
    /// stand-in).
    /// mac: `MACBOX_VIEW_SHAPE_PADDING`: every reader of a placed view's
    /// words finds in its canonical form (`super::canonical_placed`) what
    /// it found in the title's words, for every dimension: the Metal range
    /// and length of a buffer view, and the view addresses, strides and
    /// kinds shaders read (texture views: their size and levels).
    #[test]
    fn readers_find_the_same_in_a_placed_views_canonical_form() {
        let mut noise = 0x6a09_e667_f3bc_c909u64;
        for &(unordered, dimension, used) in super::super::tests::PLACED_USED {
            for buffer in [false, true] {
                if buffer != (dimension == 1) {
                    continue;
                }
                let (mut resource, mut desc) = super::super::tests::placed_with_noise(unordered, dimension, used, &mut noise);
                resource[0] = if buffer { 1 } else { 3 };
                (resource[4], resource[5], resource[6], resource[7]) = (256, 0, 128, 1 | 8 << 16);
                if buffer {
                    // A small first element and count; raw, structured or
                    // typed (flags, stride and format).
                    let at = if unordered { 2 } else { 4 };
                    desc[at..at + 3].copy_from_slice(&[3, 0, 20]);
                    desc[8] = (noise as u32) & 1;
                    desc[if unordered { 5 } else { 7 }] = [0, 48][(noise >> 8) as usize & 1];
                    desc[0] = [2, 28, 39][(noise >> 16) as usize % 3];
                } else {
                    // Small levels and slices, so the readers' numbers mean something.
                    for w in &mut desc[2..used] {
                        *w &= 3;
                    }
                }
                let (mut r, mut d) = (resource, desc);
                super::super::canonical_placed(unordered, &mut r, &mut d);
                let (raw, canonical) = (View::Placed(unordered, resource, desc), View::Placed(unordered, r, d));
                let d10 = |d: &[u32; 16]| -> [u32; 10] { d[..10].try_into().unwrap() };
                let at = format!("uav {unordered}, dimension {dimension}");
                assert_eq!(buffer_range(&d10(&desc), unordered, 4096), buffer_range(&d10(&d), unordered, 4096), "{at}");
                assert_eq!(placed_len(&resource, &d10(&desc), unordered), placed_len(&r, &d10(&d), unordered), "{at}");
                assert_eq!(super::super::host::buffer_range(&raw), super::super::host::buffer_range(&canonical), "{at}");
                assert_eq!(super::super::host::view_stride(&raw), super::super::host::view_stride(&canonical), "{at}");
                assert_eq!(super::super::host::view_kind(&raw), super::super::host::view_kind(&canonical), "{at}");
                for records in [false, true] {
                    assert_eq!(
                        super::super::host::address_words(Some(&raw), records),
                        super::super::host::address_words(Some(&canonical), records),
                        "{at}"
                    );
                }
            }
        }
    }

    /// mac: `MACBOX_TEXTURE_BACK` `mapped`: a heap slot made for
    /// unordered access to a texture before the title maps it to read is
    /// found as one that may be copied back (`texback_at`), so a draw or
    /// dispatch through it copies the texture back once the title has
    /// mapped it to read (`crate::texback::wanted` at use), though the
    /// slot is not made again. With mapped mode off such a slot is a plain
    /// one.
    #[test]
    fn a_slot_made_before_its_texture_is_mapped_to_read_is_copied_back() {
        let name = "a_slot_made_before_its_texture_is_mapped_to_read_is_copied_back";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let mapped = crate::texback::ForcedMapped::new(true);
        const RGBA8_UNORM: u32 = 28;
        const UNORDERED: u32 = 4;
        let texture =
            || crate::resource::test_texture_flagged(32, 32, RGBA8_UNORM, 1, 1, 1, UNORDERED);
        let (image, plain) = (texture(), texture());
        let slots = [[0u64; 4]; 2];
        for (i, r) in [image, plain].into_iter().enumerate() {
            if i == 1 {
                mapped.set(false);
            }
            let handle = slots[i].as_ptr() as u64;
            super::super::create_uav(
                std::ptr::null(),
                r,
                std::ptr::null(),
                std::ptr::null(),
                handle,
            );
            h.mirror(3 + i as u32, handle, false);
        }
        mapped.set(true);
        assert_eq!(
            h.texback_at(3).map(|r| r.get()),
            Some(image),
            "a slot that may be copied back"
        );
        assert!(
            !crate::texback::wanted(image),
            "not mapped yet: its use copies nothing"
        );
        crate::resource::test_map(image, None);
        assert!(
            h.texback_at(3).is_some_and(|r| crate::texback::wanted(r.get())),
            "mapped to read: its next use copies it back"
        );
        assert!(h.texback_at(4).is_none(), "made with mapped mode off");
        drop((mapped, h));
        for r in [image, plain] {
            assert_eq!(crate::object::release_ref(r), 0);
        }
    }

    /// mac: `MACBOX_TEXTURE_BACK` `mapped`: a heap slot that may be copied
    /// back takes no reference to its texture, and D3D12 lets a slot name
    /// a released texture while the GPU does not read it. Once the title
    /// releases the texture the slot no longer finds it (`texback_at`), so
    /// a draw or dispatch through the stale slot never reads the freed
    /// object, not even when another texture is made at its address.
    #[test]
    fn a_slot_whose_texture_was_released_finds_none() {
        let name = "a_slot_whose_texture_was_released_finds_none";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let _mapped = crate::texback::ForcedMapped::new(true);
        const RGBA8_UNORM: u32 = 28;
        const UNORDERED: u32 = 4;
        let texture =
            || crate::resource::test_texture_flagged(32, 32, RGBA8_UNORM, 1, 1, 1, UNORDERED);
        let gone = texture();
        let slot = [0u64; 4];
        let handle = slot.as_ptr() as u64;
        super::super::create_uav(std::ptr::null(), gone, std::ptr::null(), std::ptr::null(), handle);
        h.mirror(3, handle, false);
        assert_eq!(h.texback_at(3).map(|r| r.get()), Some(gone), "a slot that may be copied back");
        assert_eq!(crate::object::release_ref(gone), 0);
        assert!(h.texback_at(3).is_none(), "its texture released");
        // The allocator may put the next texture where the released one
        // was: the stale slot does not find it either.
        let next = texture();
        assert!(h.texback_at(3).is_none(), "another texture made since (same address: {})", next == gone);
        drop(h);
        assert_eq!(crate::object::release_ref(next), 0);
    }

    /// mac: the title's create of a placed view makes its heap slot again
    /// even from the record the slot was made from
    /// (`super::record_placed`): with canonical records a view placed again
    /// where one of the same shape was has that one's record, and the
    /// slot's write is what queues its texture's upload. A heap sync of an
    /// unchanged record still leaves the slot as it is.
    #[test]
    fn a_placed_views_create_makes_its_slot_again() {
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED a_placed_views_create_makes_its_slot_again: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let base = crate::metal::memory::translate(at, 1).expect("wrapped").gpu;
        // A raw SRV of 0x20 elements from element 0x10 of a 64 KiB buffer.
        let mut resource = [0u32; 14];
        (resource[0], resource[4]) = (1, 1 << 16);
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[4], desc[6], desc[8]) = (39, 1, 0x10, 0x20, 1);
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let slot = [0u64; 4];
        let handle = slot.as_ptr() as u64;
        super::super::record_made(handle, View::Placed(false, resource, desc), crate::mac_switches::ViewInline::All, false);
        let entry = || {
            // SAFETY: inside the entries.
            let e = unsafe { h.entries.add(3).read() };
            (e.gpu, e.metadata)
        };
        h.mirror(3, handle, false);
        assert_eq!(entry(), (base + 0x40, 0x80));
        // The slot's entry is lost (as a stale one would be); the record is not.
        // SAFETY: inside the entries.
        unsafe { h.entries.add(3).write(Entry::default()) };
        h.mirror(3, handle, false);
        assert_eq!(entry(), (0, 0), "a heap sync of the same record leaves the slot");
        h.mirror(3, handle, true);
        assert_eq!(entry(), (base + 0x40, 0x80), "the title's create makes it again");
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A title writes views of a heap on other threads while the first list
    /// that binds it makes its Metal twin: each is in the twin after, whether
    /// it was found there already, waited for the twin or came to one made.
    #[test]
    fn views_written_while_the_twin_is_made_are_in_it() {
        use super::super::{heap, record};
        const EACH: u32 = 2000;
        const THREADS: u32 = 4;
        if !crate::metal::on() || crate::metal::metal().is_none() {
            println!("SKIPPED views_written_while_the_twin_is_made_are_in_it: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let base = crate::metal::memory::translate(at, 1).expect("wrapped").gpu;
        for _ in 0..4 {
            let (h, start, _) = crate::list_bench::heap(0, EACH * THREADS, true);
            let (title, written) = (heap(h), std::sync::atomic::AtomicU32::new(0));
            std::thread::scope(|s| {
                for t in 0..THREADS {
                    let written = &written;
                    s.spawn(move || {
                        for i in (0..EACH).map(|i| i * THREADS + t) {
                            let to = View::Constant(at + u64::from(i % 256) * 256, 256);
                            record(start + u64::from(i) * 32, to);
                            written.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
                while written.load(Ordering::Relaxed) < EACH {
                    std::hint::spin_loop();
                }
                title.metal().expect("the twin");
            });
            let twin = title.metal_made().expect("the twin");
            for i in 0..EACH * THREADS {
                // SAFETY: inside the entries.
                let gpu = unsafe { twin.entries.add(i as usize).read() }.gpu;
                assert_eq!(gpu, base + u64::from(i % 256) * 256, "slot {i}");
            }
            crate::object::release(h);
        }
        // One that comes while it is made, and whose slot was read before:
        // it waits, and then finds the twin.
        let (h, start, _) = crate::list_bench::heap(0, 8, true);
        let title = heap(h);
        std::thread::scope(|s| {
            let making = title.pending.lock().unwrap();
            let writer = s.spawn(|| record(start + 5 * 32, View::Constant(at + 0x300, 256)));
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(!writer.is_finished(), "it waits for the twin");
            assert!(title.metal.set(MetalHeap::new(false, 8)).is_ok());
            drop(making);
        });
        // SAFETY: inside the entries.
        let gpu = unsafe { title.metal_made().expect("the twin").entries.add(5).read() }.gpu;
        assert_eq!(gpu, base + 0x300);
        crate::object::release(h);
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_placed_buffer_view_of_no_width_is_the_range_of_the_view() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED a_placed_buffer_view_of_no_width_is_the_range_of_the_view: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let base = crate::metal::memory::translate(at, 1).expect("wrapped").gpu;
        let mut resource = [0u32; 14];
        resource[0] = 1;
        // A raw SRV of 0x20 elements from element 0x10.
        let mut raw = [0u32; 16];
        (raw[0], raw[1], raw[4], raw[6], raw[8]) = (39, 1, 0x10, 0x20, 1);
        (raw[10], raw[11]) = (at as u32, (at >> 32) as u32);
        let e = entry(&View::Placed(false, resource, raw), false, &mut SlotMeta::default());
        assert_eq!((e.gpu, e.metadata), (base + 0x40, 0x80));
        // A typed UAV of RGBA32_UINT (16 bytes an element): 100 elements
        // from element 4.
        const RGBA32_UINT: u32 = 2;
        let mut typed = [0u32; 16];
        (typed[0], typed[1], typed[2], typed[4]) = (RGBA32_UINT, 1, 4, 100);
        (typed[10], typed[11]) = (at as u32, (at >> 32) as u32);
        let e = entry(&View::Placed(true, resource, typed), false, &mut SlotMeta::default());
        assert_eq!((e.gpu, e.metadata), (base + 64, 1600));
        assert_ne!(e.view, 0, "a texture buffer");
        assert_ne!(Some(e.view), stand_in(RGBA32_UINT), "the view's own texture buffer, not the stand-in");
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[cfg(macbox_dxc_metal)]
    const BOUNDS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-bounds.dxil"));

    /// bounds-test.hlsl's compute pipeline, with or without the converter's
    /// bounds checks kept (`MACBOX_METAL_BOUNDS_SHADERS`); `None` if the
    /// converter is missing.
    #[cfg(macbox_dxc_metal)]
    fn bounds_pipeline(m: &crate::metal::Metal, name: &str, bounds: bool) -> Option<crate::metal::ComputePipeline> {
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(BOUNDS, &layout.serialize()).expect("container");
        match m.compute_pipeline(&container, bounds) {
            Ok(p) => Some(p),
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                None
            }
            Err(e) => panic!("pipeline: {e}"),
        }
    }

    /// Runs bounds-test.hlsl through `pipeline` on 256-byte views of 64 KiB
    /// wrapped buffers, accessing `past` bytes past their start: the data
    /// buffer holds 0x12345678 throughout, the output buffer `SENTINEL`.
    /// Returns the GPU's error count and the output buffer's first 128 words
    /// (32 inside its view, read back; words 64-79 the stores past its end).
    #[cfg(macbox_dxc_metal)]
    fn run_bounds(m: &crate::metal::Metal, pipeline: &crate::metal::ComputePipeline, past: u32) -> (u64, Vec<u32>) {
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, out, heap) = (alloc(), alloc(), alloc());
        for at in [data, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            // As title buffers (see the typed test).
            pages::name_buffer(at, 1 << 16);
        }
        // SAFETY: inside `data` and `out`.
        unsafe { std::slice::from_raw_parts_mut(data as *mut u32, 1 << 14) }.fill(0x1234_5678);
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(out as *mut u32, 1 << 14) }.fill(SENTINEL);
        // An R32_UINT typed SRV of 64 elements.
        let mut typed = [0u32; 10];
        (typed[0], typed[1], typed[6]) = (42, 1, 64);
        let entries = [
            Entry::default(),
            buffer(data, 256, &mut SlotMeta::default()),
            buffer_view(data, 256, Some(&typed), false, &mut SlotMeta::default()),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[2].view != 0, "a texture buffer: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, past].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        let errors = m.errors();
        // SAFETY: the output's first words; the GPU is done.
        let got = unsafe { std::slice::from_raw_parts(out as *const u32, 128) }.to_vec();
        for at in [data, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        for at in [data, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        (errors, got)
    }

    /// What [`run_bounds`] fills the output buffer with.
    #[cfg(macbox_dxc_metal)]
    const SENTINEL: u32 = 0xa5a5_a5a5;

    /// D3D12 reads 0 past a view's end and drops writes there, and titles
    /// count on it; through Metal, where the entry's length is all that
    /// bounds a raw view, such accesses must not fault the GPU either:
    /// bounds-test.hlsl, reading and writing 16 MiB past 256-byte views.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn accesses_past_a_views_end_read_zero_and_do_not_fault() {
        let name = "accesses_past_a_views_end_read_zero_and_do_not_fault";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let Some(pipeline) = bounds_pipeline(m, name, false) else { return };
        let (errors, got) = run_bounds(m, &pipeline, 16 << 20);
        m.release(pipeline.handle);
        assert_eq!(errors, 0, "an access past a view's end faulted the GPU");
        assert!(got[..32].iter().all(|&w| w == 0), "reads past the end give 0: {got:x?}");
    }

    /// Accesses just past a raw view's end, still inside the memory the
    /// view is in: with the converter's bounds checks (kept for listed
    /// shaders by `MACBOX_METAL_BOUNDS_SHADERS`) they read 0 and write
    /// nothing, as on D3D12. Without them, as at `MACBOX_METAL_FAST_IR=1`,
    /// they read and overwrite the memory after the view; that half runs
    /// only when this process's flag mask drops the checks.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn bounds_checked_compute_keeps_accesses_inside_a_raw_view() {
        let name = "bounds_checked_compute_keeps_accesses_inside_a_raw_view";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let Some(checked) = bounds_pipeline(m, name, true) else { return };
        let (errors, got) = run_bounds(m, &checked, 256);
        m.release(checked.handle);
        assert_eq!(errors, 0, "a checked access faulted the GPU");
        assert!(got[..32].iter().all(|&w| w == 0), "checked reads past the end give 0: {got:x?}");
        assert!(got[64..80].iter().all(|&w| w == SENTINEL), "checked writes past the end are dropped: {got:x?}");
        if m.ir_flags(0, 0, None).live & 1 != 0 {
            println!("{name}: this process's flags keep bounds checks everywhere; the unchecked half is moot");
            return;
        }
        // The same program without the checks: a pipeline (and cache entry) of its own.
        let Some(unchecked) = bounds_pipeline(m, name, false) else { return };
        let (errors, got) = run_bounds(m, &unchecked, 256);
        m.release(unchecked.handle);
        assert_eq!(errors, 0, "an unchecked access faulted the GPU");
        assert!(got[..32].chunks(2).all(|p| p[0] == 0x1234_5678), "unchecked raw reads reach past the view: {got:x?}");
        assert!(got[64..80].iter().all(|&w| w == 0xdead_beef), "unchecked writes land past the view: {got:x?}");
    }

    #[test]
    fn null_views_name_a_texture_of_their_type_and_kind() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED null_views_name_a_texture_of_their_type_and_kind: no Metal bridge");
            return;
        }
        // A null 2D R32_UINT SRV, a 3D RGBA16F one, a cube, a 2D array UAV.
        let srv = |dxgi: u32, dimension: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1]) = (dxgi, dimension);
            d
        };
        let views = [srv(42, 4), srv(10, 8), srv(28, 9), srv(28, 5)];
        assert_eq!(null_view(Some(&srv(42, 2)), false).view, null_view(Some(&srv(42, 4)), false).view, "a null 1D view is a 2D one");
        let ids: Vec<u64> = views.iter().map(|d| null_view(Some(d), false).view).collect();
        assert!(ids.iter().all(|&id| id != 0), "every null view names a texture: {ids:x?}");
        let mut distinct = ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), ids.len(), "one per type and kind");
        assert_eq!(null_view(Some(&srv(42, 4)), true).view, ids[0], "made once");
        // A cube is a one-cube array, the type shaders declare for cubes.
        if !crate::mac_switches::no_cube_arrays() {
            assert_eq!(null_view(Some(&srv(28, 10)), false).view, ids[2], "a null cube is a null cube array");
        }
        // A null typed buffer view: no range, a texture buffer.
        let b = null_view(Some(&srv(42, 1)), false);
        assert_eq!((b.gpu, b.metadata), (0, 0));
        assert_ne!(b.view, 0);
    }

    /// A title's cube view (D3D12 dimension 9) of a 2D array texture is a
    /// Metal cube array of one cube (type 6, 6 slices from the first), the
    /// type shaders declare for cube image operations; a cube array view
    /// (dimension 10) of two cubes from slice 6 has 12 slices.
    #[test]
    fn cube_views_are_cube_arrays() {
        let name = "cube_views_are_cube_arrays";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        if crate::mac_switches::no_cube_arrays() {
            println!("{name}: MACBOX_CUBE_ARRAYS=0, cube views stay cubes; not checked");
            return;
        }
        const RGBA8_UNORM: u32 = 28;
        let resource = crate::resource::test_texture_layers(4, 4, RGBA8_UNORM, 1, 18);
        let t = crate::metal::texture::texture(resource).expect("a Metal texture");
        assert_eq!((t.kind, t.depth_or_layers), (3, 18), "a 2D array");
        // Format from the texture, default mapping, mip 0 of 1; a cube's
        // minimum LOD in word 6, an array's first face and cubes in 6 and 7.
        let cube = [0, 9, 0x1688, 0, 0, 1, 0, 0, 0, 0];
        let array = [0, 10, 0x1688, 0, 0, 1, 6, 2, 0, 0];
        let swizzle = srv_swizzle(t.format, 0x1688, false);
        for (desc, slice, slices) in [(cube, 0, 6), (array, 6, 12)] {
            let e = texture_entry(resource, Some(&desc), false, &mut SlotMeta::default()).expect("a view");
            let want = t.view((t.format, 6, 0, 1, slice, slices, swizzle)).expect("a cube array view");
            assert_eq!(e.view, want.resource_id, "dimension {}: a cube array of {slices} slices from {slice}", desc[1]);
        }
    }

    #[cfg(macbox_dxc_metal)]
    const OOB_WRITE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-oob-write.dxil"));

    /// D3D12 drops writes past a view's end; through Metal they must not
    /// fault or hang the GPU either: oob-write-test.hlsl stores 64K
    /// elements past a typed buffer view of 64 and a null 3D texture.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn writes_past_a_views_end_do_not_fault() {
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "writes_past_a_views_end_do_not_fault";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(OOB_WRITE, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, out, heap) = (alloc(), alloc(), alloc());
        for at in [data, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        // An R32_UINT typed UAV of 64 elements; a null 3D UAV.
        let mut typed = [0u32; 10];
        (typed[0], typed[1], typed[4]) = (42, 1, 64);
        let mut volume = [0u32; 10];
        (volume[0], volume[1]) = (2, 8);
        let entries = [
            Entry::default(),
            buffer_view(data, 256, Some(&typed), true, &mut SlotMeta::default()),
            null_view(Some(&volume), true),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "views made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 1 << 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let done = unsafe { std::slice::from_raw_parts(out as *const u32, 16) }.to_vec();
        for at in [data, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "writes past a view's end faulted the GPU");
        assert!(done.iter().all(|&w| w == 1), "the shader ran to its end: {done:?}");
    }

    #[cfg(macbox_dxc_metal)]
    const KIND: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-kind.dxil"));

    /// The title's shaders read integer-format typed views as floats (a
    /// typed multiply over R16G16B16A16_UINT views hung the GPU in the
    /// world): kind-test.hlsl must run to its end through Metal.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn typed_views_read_in_another_kind_do_not_hang() {
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_views_read_in_another_kind_do_not_hang";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(KIND, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (a, b, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [a, b, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        // R16G16B16A16_UINT UAVs of 64 elements.
        let mut d = [0u32; 10];
        (d[0], d[1], d[4]) = (12, 1, 64);
        let entries = [
            Entry::default(),
            buffer_view(a, 512, Some(&d), true, &mut SlotMeta::default()),
            buffer_view(b, 512, Some(&d), true, &mut SlotMeta::default()),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "views made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let done = unsafe { std::slice::from_raw_parts(out as *const u32, 16) }.to_vec();
        for at in [a, b, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [a, b, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "a typed view read in another kind faulted the GPU");
        assert!(done.iter().all(|&w| w == 1), "the shader ran to its end: {done:?}");
    }

    #[test]
    fn slots_made_from_a_wrap_are_null_once_it_goes() {
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED slots_made_from_a_wrap_are_null_once_it_goes: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut meta = SlotMeta::default();
        let e = buffer(at + 256, 4096, &mut meta);
        assert_ne!(e.gpu, 0, "a buffer entry");
        assert_ne!(meta.wrap_id, 0, "the wrap it came from");
        // SAFETY: inside the entries.
        unsafe { h.entries.add(3).write(e) };
        h.keys[3].store(77, Ordering::Release);
        h.slot_nulls[3].store(5, Ordering::Relaxed);
        h.slot_wraps[3].store(meta.wrap_id, Ordering::Relaxed);
        h.note_use_chunk(meta.wrap_id, 3 >> WRAP_CHUNK_SHIFT);
        let before = forgotten();
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: inside the entries.
        let after = unsafe { h.entries.add(3).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 5, 0), "the slot is null, with its stand-in");
        assert_eq!(h.keys[3].load(Ordering::Acquire), FORGOTTEN_KEY, "marked forgotten and made again when next named");
        assert!(forgotten() > before);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Slots cleared as their wrap goes are counted for the frame summary
    /// while the last submission is not finished, and not once it is.
    #[test]
    fn slots_cleared_while_the_gpu_has_work_are_counted() {
        use crate::metal::queue;
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED slots_cleared_while_the_gpu_has_work_are_counted: no Metal bridge");
            return;
        };
        // A wrap no other test has.
        let wrap_id = u64::MAX - 7;
        let clear_two = || {
            h.slot_wraps[2].store(wrap_id, Ordering::Relaxed);
            h.slot_wraps[3].store(wrap_id, Ordering::Relaxed);
            h.note_use_chunk(wrap_id, 0);
            take_forgotten_in_flight();
            drop(forget_uses(wrap_id));
            take_forgotten_in_flight()
        };
        crate::metal::memory::wait_for_serial(queue::pending_token());
        assert_eq!(clear_two(), 0, "the GPU is idle");
        // Work queued that the submit worker is kept from.
        let (go, may_go) = std::sync::mpsc::channel::<()>();
        *queue::BEFORE_EMPTY.lock().unwrap() = Some(Box::new(move || _ = may_go.recv_timeout(std::time::Duration::from_secs(3))));
        queue::hold(Arc::as_ptr(&h) as usize, Arc::default());
        assert_eq!(clear_two(), 2, "work is under way");
        let _ = go.send(());
        crate::metal::memory::wait_for_serial(queue::pending_token());
        assert_eq!(clear_two(), 0, "it is done");
    }

    /// The thread that syncs a heap looks for changed slots and makes some of
    /// them itself, instead of sleeping until rayon's workers did, and the
    /// entries are those one thread alone makes.
    #[test]
    fn a_heap_synced_by_several_threads_is_the_one_a_single_thread_makes() {
        const SLOTS: u32 = 40_960;
        let name = "a_heap_synced_by_several_threads_is_the_one_a_single_thread_makes";
        let (Some(shared), Some(alone)) = (MetalHeap::new(false, SLOTS), MetalHeap::new(false, SLOTS)) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let fresh = |bytes: usize| {
            // SAFETY: a fresh allocation of ours.
            let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            at as u64
        };
        let (at, slots) = (fresh(1 << 20), fresh(SLOTS as usize * 32));
        crate::metal::memory::wrap(at as usize, 1 << 20);
        let ranges: Vec<(u32, u32)> = (0..SLOTS / 512).map(|r| (r * 512, (r + 1) * 512)).collect();
        let own = || crate::prep_cut::OWN_PIECES.get();
        let mut made = [0; 2];
        for round in 0..20u32 {
            // Two of three slots change, some of them to no view.
            for i in (0..SLOTS).filter(|i| (i + round) % 3 != 0) {
                let view = super::super::View::Constant(at + u64::from((i * 7 + round) % 4000) * 256, 256);
                let [index, generation] = super::super::inline::words(&view, false).expect("a view its record holds");
                let tag = if (i + round) % 11 == 0 { 0 } else { VIEW_TAG };
                // SAFETY: inside the slots.
                unsafe { ((slots + u64::from(i) * 32) as *mut [u32; 3]).write([tag, index, generation]) };
            }
            // Too few slots to look for the changed ones on several threads.
            let before = own();
            shared.sync_ranges_parallel(&ranges, u64::from(SLOTS), slots, 32);
            made[0] += own() - before;
            alone.sync_ranges(&ranges, slots, 32);
            for i in 0..SLOTS as usize {
                // SAFETY: inside the entries.
                let [a, b] = [&shared, &alone].map(|h| unsafe { h.entries.add(i).read() });
                assert_eq!((a.gpu, a.metadata), (b.gpu, b.metadata), "slot {i}, round {round}");
            }
            // Nothing left to make: only the looking.
            let before = own();
            shared.sync_ranges_parallel(&ranges, u64::from(SLOTS), slots, 32);
            assert_eq!(own(), before, "{SLOTS} slots are looked through by one thread");
            shared.sync_ranges_parallel(&ranges, u64::MAX, slots, 32);
            made[1] += own() - before;
        }
        crate::metal::memory::unwrap(at as usize, 0);
        drop((shared, alone));
        for at in [at, slots] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(made[0] > 0, "the syncing thread made no slots");
        assert!(made[1] > 0, "the syncing thread looked for no changed slots");
    }

    /// A slot made from a wrap, cleared, asked about (`has_live_uses`, as
    /// the span eviction pass does while no slot names the wrap) and made
    /// again from the same wrap in the same chunk is still null once the
    /// wrap goes. The chunk has seen the wrap, so the second making notes
    /// nothing: asking must not have dropped the note.
    #[test]
    fn a_slot_made_again_after_asking_for_live_uses_is_null_once_its_wrap_goes() {
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED a_slot_made_again_after_asking_for_live_uses_is_null_once_its_wrap_goes: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut meta = SlotMeta::default();
        let e = buffer(at + 256, 4096, &mut meta);
        assert_ne!(e.gpu, 0, "a buffer entry");
        let (wrap_id, chunk) = (meta.wrap_id, 3 >> WRAP_CHUNK_SHIFT);
        assert_ne!(wrap_id, 0, "the wrap it came from");
        // Made once, as `sync_ranges` does: the first slot of the wrap in its chunk is noted.
        h.slot_wraps[3].store(wrap_id, Ordering::Relaxed);
        assert!(!h.chunk_has_wrap(chunk, wrap_id));
        h.note_use_chunk(wrap_id, chunk);
        assert!(has_live_uses(wrap_id));
        // The title overwrites the slot with something else; meanwhile the wrap is asked about.
        h.slot_wraps[3].store(0, Ordering::Relaxed);
        assert!(!has_live_uses(wrap_id));
        // Made again from the same wrap: its chunk has seen the wrap, so nothing is noted.
        // SAFETY: inside the entries.
        unsafe { h.entries.add(3).write(e) };
        h.keys[3].store(77, Ordering::Release);
        h.slot_nulls[3].store(5, Ordering::Relaxed);
        h.slot_wraps[3].store(wrap_id, Ordering::Relaxed);
        assert!(h.chunk_has_wrap(chunk, wrap_id), "the path that skips the note");
        let before = forgotten();
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: inside the entries.
        let after = unsafe { h.entries.add(3).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 5, 0), "the slot is null, not the dead wrap's address");
        assert_eq!(h.keys[3].load(Ordering::Acquire), FORGOTTEN_KEY);
        assert!(forgotten() > before);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn slots_noted_before_moving_a_twin_are_still_forgotten_when_its_wrap_goes() {
        // Simulates `Heap::metal` calling `scan` on a freshly created twin
        // before moving it into a `OnceLock`.
        if crate::metal::metal().is_none() {
            println!("SKIPPED slots_noted_before_moving_a_twin_are_still_forgotten_when_its_wrap_goes: no Metal bridge");
            return;
        }
        let cell: std::sync::OnceLock<Arc<MetalHeap>> = std::sync::OnceLock::new();
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let placed = cell.get_or_init(|| {
            let Some(h) = MetalHeap::new(false, 8) else {
                panic!("Metal bridge required");
            };
            let mut meta = SlotMeta::default();
            let e = buffer(at + 128, 1024, &mut meta);
            assert_ne!(e.gpu, 0);
            assert_ne!(meta.wrap_id, 0);
            // SAFETY: inside the entries.
            unsafe { h.entries.add(2).write(e) };
            h.keys[2].store(99, Ordering::Release);
            h.slot_nulls[2].store(7, Ordering::Relaxed);
            h.slot_wraps[2].store(meta.wrap_id, Ordering::Relaxed);
            h.note_use_chunk(meta.wrap_id, 2 >> WRAP_CHUNK_SHIFT);
            h
        });
        // SAFETY: inside the entries.
        let before = unsafe { placed.entries.add(2).read() };
        assert_ne!(before.gpu, 0, "live entry found before unwrap");
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: inside the entries.
        let after = unsafe { placed.entries.add(2).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 7, 0), "slot forgotten after moving twin");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn unwritten_slots_name_a_null_texture_or_sampler_not_id_0() {
        let Some(views) = MetalHeap::new(false, 16) else {
            println!("SKIPPED unwritten_slots_name_a_null_texture_or_sampler_not_id_0: no Metal bridge");
            return;
        };
        let samplers = MetalHeap::new(true, 16).expect("a sampler heap twin");
        // A title slot never written, and an index past the title's slots.
        for i in [3usize, 100_000] {
            // SAFETY: inside the entries.
            let (v, s) = unsafe { (views.entries.add(i).read(), samplers.entries.add(i.min(1000)).read()) };
            assert_ne!(v.view, 0, "view slot {i}: a null texture");
            assert_ne!(s.gpu, 0, "sampler slot {i}: a sampler");
        }
    }

    #[test]
    fn a_view_heap_twin_covers_every_index_shaders_may_take() {
        use gdk_shader::emit::{HEAP_SAMPLERS, HEAP_VIEWS, NULL_BUFFER_VIEW};
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED a_view_heap_twin_covers_every_index_shaders_may_take: no Metal bridge");
            return;
        };
        assert!(h.bytes >= HEAP_VIEWS as usize * size_of::<Entry>(), "{} bytes", h.bytes);
        let strides = h.strides.as_ref().expect("the view-stride table");
        // SAFETY: inside the table, a dword per entry.
        let stride = |i: usize| unsafe { strides.at.cast::<u32>().add(i).read() };
        assert_eq!(stride(0), 0, "an empty title slot");
        assert_eq!(stride(8), 4, "the first pair: a raw view");
        assert_eq!(stride(NULL_BUFFER_VIEW as usize), 0);
        for i in [NULL_BUFFER_VIEW - 1, NULL_BUFFER_VIEW] {
            // SAFETY: inside the entries.
            let e = unsafe { h.entries.add(i as usize).read() };
            assert_eq!((e.gpu, e.metadata), (0, 0), "the null raw views");
            assert_ne!(e.view, 0, "a stand-in texture buffer for typed accesses");
        }
        let samplers = MetalHeap::new(true, 4).expect("a sampler heap twin");
        assert!(samplers.bytes >= HEAP_SAMPLERS as usize * size_of::<Entry>());
    }

    /// `MACBOX_HW_RAYS`: the entries of the ray data and structures go to
    /// their slots in every view heap, as they are, and to nothing else. A
    /// heap whose pairs reach there keeps null entries, and so does every
    /// heap when there are none to write.
    #[test]
    fn view_heaps_hold_the_ray_entries_in_their_slots() {
        use crate::rays::seam::{Put, Seam};
        use gdk_shader::emit::NULL_BUFFER_VIEW;
        use gdk_shader::rays::{RAY_DATA, RAY_SLOTS};
        let make = |sampler, count| MetalHeap::new(sampler, count);
        let Some(plain) = make(false, 8) else {
            println!("SKIPPED view_heaps_hold_the_ray_entries_in_their_slots: no Metal bridge");
            return;
        };
        let at = |h: &MetalHeap, i: u32| {
            // SAFETY: inside the entries (at least HEAP_VIEWS of them).
            let e = unsafe { h.entries.add(i as usize).read() };
            (e.gpu, e.view, e.metadata)
        };
        let of = |e: Entry| (e.gpu, e.view, e.metadata);
        let slots = || RAY_DATA..RAY_DATA + RAY_SLOTS;
        if crate::rays::heap_entries().is_none() {
            assert!(slots().all(|i| at(&plain, i) == of(unwritten(false))), "none to write: as before");
        }
        let (table, entries) = plain.table_and_entries().expect("a view heap's page table");
        assert_eq!(Some(table), plain.memory().map(|m| m.0));
        assert!(entries != 0 && entries != table);

        let rays: [Entry; RAY_SLOTS as usize] = std::array::from_fn(|i| Entry { gpu: 0x1000 + i as u64, view: 7, metadata: i as u64 });
        let _seam = Put::new(Seam { entries: Some(rays), ..Seam::default() });
        // The largest heap whose pairs end where the ray slots begin.
        let most = RAY_DATA - pages::PAIR_ENTRIES;
        for count in [0, 8, most] {
            let h = make(false, count).expect("a view heap twin");
            for (i, e) in slots().zip(rays) {
                assert_eq!(at(&h, i), of(e), "slot {i} of a heap of {count}");
            }
            for i in [NULL_BUFFER_VIEW - 1, NULL_BUFFER_VIEW] {
                assert_eq!(at(&h, i), at(&plain, i), "the null views");
            }
            assert_eq!(at(&h, RAY_DATA - 1).0, 0, "the slot before them");
        }
        let h = make(false, most + 1).expect("a view heap twin");
        assert!(slots().all(|i| at(&h, i).0 == 0), "a heap too large: null entries");
        let samplers = make(true, 8).expect("a sampler heap twin");
        assert!(samplers.table_and_entries().is_none());
    }

    #[test]
    fn buffer_views_take_their_ranges_from_their_descriptions() {
        // A raw SRV: R32_TYPELESS, buffer, mapping, pad, first 16, 64 elements, stride 0, flags RAW.
        let raw = [39, 1, 0x1688, 0, 16, 0, 64, 0, 1, 0];
        assert_eq!(buffer_range(&raw, false, 4096), (64, 256));
        // A structured UAV: unknown format, buffer, first 2, 10 elements of 48 bytes.
        let structured = [0, 1, 2, 0, 10, 48, 0, 0, 0, 0];
        assert_eq!(buffer_range(&structured, true, 4096), (96, 480));
        // A typed SRV of RGBA32F: 16 bytes an element; clipped to the buffer.
        let typed = [2, 1, 0x1688, 0, 4, 0, 1000, 0, 0, 0];
        assert_eq!(buffer_range(&typed, false, 1024), (64, 960));
        // A garbage first element saturates instead of overflowing.
        let far = [0, 1, u32::MAX, u32::MAX, 10, 48, 0, 0, 0, 0];
        assert_eq!(buffer_range(&far, true, 4096), (4096, 0));
    }

    /// A placed buffer's views are clamped to its Width, or, when the
    /// title leaves the Width 0, to the end of the view's own range.
    #[test]
    fn placed_buffers_of_no_width_take_their_length_from_the_view() {
        let mut resource = [0u32; 14];
        resource[0] = 1;
        // A typed UAV of RGBA32_UINT (16 bytes an element): 100 elements
        // from element 4 end at byte 64 + 1600.
        let typed = [2, 1, 4, 0, 100, 0, 0, 0, 0, 0];
        assert_eq!(placed_len(&resource, &typed, true), 1664);
        // A raw SRV: 64 elements of 4 bytes from element 16.
        let raw = [39, 1, 0x1688, 0, 16, 0, 64, 0, 1, 0];
        assert_eq!(placed_len(&resource, &raw, false), 320);
        // A structured UAV: 10 elements of 48 bytes from element 2.
        let structured = [0, 1, 2, 0, 10, 48, 0, 0, 0, 0];
        assert_eq!(placed_len(&resource, &structured, true), 576);
        // A garbage first element saturates instead of overflowing.
        let far = [0, 1, u32::MAX, u32::MAX, 10, 48, 0, 0, 0, 0];
        assert_eq!(placed_len(&resource, &far, true), u64::MAX);
        // A Width is taken as given.
        resource[4] = 1024;
        assert_eq!(placed_len(&resource, &typed, true), 1024);
        resource[5] = 1;
        assert_eq!(placed_len(&resource, &typed, true), 1024 | 1 << 32);
    }

    #[test]
    fn d3d12_samplers_become_metal_samplers() {
        // Linear everything, wrap, LOD 0..13.
        let s = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 13.0f32.to_bits()]);
        assert_eq!((s.min, s.mag, s.mip, s.u), (1, 1, 2, 2));
        // Point, clamp; comparison less-equal; opaque white border.
        let c = sampler_args(&[0x80, 3, 4, 3, 0, 1, 4, 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0]);
        assert_eq!((c.min, c.mag, c.mip, c.u, c.v, c.compare, c.border), (0, 0, 1, 0, 5, 3, 2));
        // Anisotropic.
        let a = sampler_args(&[0x55, 1, 1, 1, 0, 8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!((a.min, a.mag, a.anisotropy), (1, 1, 8));
        // Negative MinLOD and inverted MaxLOD clamp to Metal's valid range.
        let clamped = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, (-10.0f32).to_bits(), (-5.0f32).to_bits()]);
        assert_eq!(f32::from_bits(clamped.lod_min as u32), 0.0);
        assert_eq!(f32::from_bits(clamped.lod_max as u32), 0.0);
        let inverted = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 4.0f32.to_bits(), 2.0f32.to_bits()]);
        assert_eq!(f32::from_bits(inverted.lod_min as u32), 4.0);
        assert_eq!(f32::from_bits(inverted.lod_max as u32), 4.0);
        // Reductions (filter bits 7-8): average and comparison 0, minimum
        // 1, maximum 2; a comparison sampler compares and does not reduce.
        let reduction = |filter: u32| sampler_args(&[filter, 1, 1, 1, 0, 1, 4, 0, 0, 0, 0, 0, 0]);
        assert_eq!(reduction(0x15).reduction, 0);
        assert_eq!(reduction(0x115).reduction, 1);
        assert_eq!(reduction(0x195).reduction, 2);
        assert_eq!(reduction(0x114).reduction, 1, "point mips: Metal averages, but the reduction is passed on");
        let compare = reduction(0x95);
        assert_eq!((compare.compare, compare.reduction), (3, 0));
        // A console sampler without a mip filter and a minimum LOD of 2
        // reads the base level: LOD 0 to 0, nearest mips.
        let base = sampler_args(&console_sampler_words(&console_sampler(0, 2.0)));
        assert_eq!((f32::from_bits(base.lod_min as u32), f32::from_bits(base.lod_max as u32), base.mip), (0.0, 0.0, 1));
        let point = sampler_args(&console_sampler_words(&console_sampler(1, 2.0)));
        assert_eq!((f32::from_bits(point.lod_min as u32), f32::from_bits(point.lod_max as u32), point.mip), (2.0, 8.0, 1));
    }

    /// A console sampler description: point filters, clamped addresses,
    /// mip filter `mip` (none 0, point 1, linear 2), LOD `min_lod` to 8.
    fn console_sampler(mip: u32, min_lod: f32) -> [u32; 27] {
        let mut w = [0u32; 27];
        w[3] = mip;
        w[6..9].copy_from_slice(&[3, 3, 3]);
        (w[9], w[10]) = (min_lod.to_bits(), 8.0f32.to_bits());
        w
    }

    #[cfg(macbox_dxc_metal)]
    const SAMPLER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-sampler.dxil"));

    /// [`sample_view`] of an R32 float texture `size` texels square whose
    /// level n holds `levels[n]`.
    #[cfg(macbox_dxc_metal)]
    fn sample_through_heap(name: &str, size: u32, levels: &[&[f32]], samplers: &[[u32; 13]], lods: [f32; 4]) -> Option<Vec<[f32; 4]>> {
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return None;
        };
        let texture = m
            .texture(crate::metal::TextureArgs {
                kind: 2,
                format: crate::metal::format::mtl::R32_FLOAT,
                width: u64::from(size),
                height: u64::from(size),
                levels: levels.len() as u64,
                usage: 1,
                storage: 0,
                ..Default::default()
            })
            .expect("texture");
        for (level, texels) in levels.iter().enumerate() {
            let side = (size >> level).max(1);
            assert_eq!(texels.len(), (side * side) as usize, "level {level}");
            let mut texels = texels.to_vec();
            m.texture_level_region(texture.handle, level as u32, true, (side, side), texels.as_mut_ptr().cast(), side as usize * 4);
        }
        let values = sample_view(name, Entry { gpu: 0, view: texture.resource_id, metadata: 0 }, samplers, lods);
        m.release(texture.handle);
        values
    }

    /// Runs sampler-test.hlsl: the red channel of texture view `view`
    /// sampled at its centre through heap samplers made from each D3D12
    /// description (as the title's are, `sampler_entry`) at each of `lods`.
    /// Value `[s][l]` is sampler `s` at `lods[l]`; `None` without the bridge.
    #[cfg(macbox_dxc_metal)]
    fn sample_view(name: &str, view: Entry, samplers: &[[u32; 13]], lods: [f32; 4]) -> Option<Vec<[f32; 4]>> {
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        assert!(samplers.len() <= 4);
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return None;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 8 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(SAMPLER, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return None;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (out, views, samplers_heap) = (alloc(), alloc(), alloc());
        crate::metal::memory::wrap(out as usize, 1 << 16);
        pages::name_buffer(out, 1 << 16);
        let entries = [view, buffer(out, 64, &mut SlotMeta::default())];
        let sampler_entries: Vec<Entry> = samplers.iter().map(|w| sampler_entry(*w)).collect();
        assert!(sampler_entries.iter().all(|e| e.gpu != 0), "samplers made");
        // SAFETY: the heaps' first entries.
        unsafe {
            std::ptr::copy_nonoverlapping(entries.as_ptr(), views as *mut Entry, entries.len());
            std::ptr::copy_nonoverlapping(sampler_entries.as_ptr(), samplers_heap as *mut Entry, sampler_entries.len());
        }
        let (view_wrap, sampler_wrap) = (
            m.wrap(views as *const u8, 1 << 16).expect("wrap the view heap"),
            m.wrap(samplers_heap as *const u8, 1 << 16).expect("wrap the sampler heap"),
        );
        let words = [0u32, 0, 1, 0, lods[0].to_bits(), lods[1].to_bits(), lods[2].to_bits(), lods[3].to_bits()];
        let arguments: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (view_wrap.handle, sampler_wrap.handle), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let values = unsafe { std::slice::from_raw_parts(out as *const f32, 16) }.to_vec();
        pages::buffer_released(out, 1 << 16);
        crate::metal::memory::unwrap(out as usize, 0);
        for h in [view_wrap.handle, sampler_wrap.handle, pipeline.handle] {
            m.release(h);
        }
        for at in [out, views, samplers_heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "a command buffer ended in an error");
        Some(values.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).take(samplers.len()).collect())
    }

    /// A D3D12 sampler description with filter `filter`, clamped
    /// addresses, LOD range 0 to max.
    #[cfg(macbox_dxc_metal)]
    fn d3d12_sampler(filter: u32) -> [u32; 13] {
        [filter, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0, f32::MAX.to_bits()]
    }

    /// B8G8R8X8 textures have no alpha: 1 in the channel map wherever the
    /// title maps it, the typeless and sRGB forms too. B8G8R8A8 ones keep
    /// theirs, also read through the same Metal format.
    #[test]
    fn formats_without_alpha_read_it_as_one() {
        use crate::metal::format::{mtl, pixel};
        const ONE: u64 = 1;
        // Alpha in every channel, and D3D12's default mapping.
        const ALPHA: u32 = 0x1000 | 3 | 3 << 3 | 3 << 6 | 3 << 9;
        let map = |dxgi: u32, mapping: u32| srv_swizzle(pixel(dxgi), mapping, no_alpha(dxgi, pixel(dxgi)));
        for dxgi in [88, 92, 93] {
            assert_eq!(map(dxgi, 0x1688), 2 | 3 << 8 | 4 << 16 | ONE << 24 | 1 << 32, "DXGI {dxgi}");
            assert_eq!(map(dxgi, ALPHA), ONE | ONE << 8 | ONE << 16 | ONE << 24 | 1 << 32, "DXGI {dxgi}");
        }
        for dxgi in [87, 90, 91, 28] {
            assert_eq!(map(dxgi, 0x1688), 0, "DXGI {dxgi}");
            assert_eq!(map(dxgi, ALPHA), 5 | 5 << 8 | 5 << 16 | 5 << 24 | 1 << 32, "DXGI {dxgi}");
        }
        assert!(!no_alpha(88, mtl::R32_UINT), "read as other texels");
    }

    /// The same on the GPU: texels of a B8G8R8X8 texture whose fourth byte
    /// is 0, their alpha sampled through a view that maps it to red. A
    /// B8G8R8A8 texture placed at the same memory shares the Metal texture
    /// and reads the byte, by its own format where the view names none.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn textures_without_alpha_sample_it_as_one() {
        let name = "textures_without_alpha_sample_it_as_one";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        const BGRA: u32 = 87;
        const BGRX: u32 = 88;
        let opaque = crate::resource::test_texture(4, 4, BGRX, 1);
        let (memory, mut d) = crate::resource::texture_memory(opaque).expect("title memory");
        // SAFETY: the texture's four linear rows, 256 bytes apart.
        for texel in unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 3 * 256 + 4 * 4) }.chunks_exact_mut(4) {
            texel.copy_from_slice(&[0x40, 0x80, 0xc0, 0]);
        }
        let t = crate::metal::texture::texture(opaque).expect("a Metal texture");
        d.format = BGRA;
        let mut words = [0u32; 14];
        // SAFETY: 56 bytes in the description's layout.
        unsafe { words.as_mut_ptr().cast::<crate::resource::ResourceDesc>().write_unaligned(d) };
        let alpha = crate::resource::texture_at(memory as u64, &words).expect("a placed texture");
        assert!(Arc::ptr_eq(&t, &crate::metal::texture::texture(alpha).expect("a Metal texture")), "one Metal texture");
        let mut s = crate::metal::Stream::default();
        let staging = t.refresh_now(crate::frame::current(), &mut s);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert!(staging.is_some(), "uploaded");
        // Alpha, then D3D12's default mapping's red, in the view's red.
        let view = |resource, dxgi, mapping| {
            let desc = [dxgi, 4, mapping, 0, 0, 1, 0, 0, 0, 0];
            let e = texture_entry(resource, Some(&desc), false, &mut SlotMeta::default()).expect("a view");
            sample_view(name, e, &[d3d12_sampler(0)], [0.0; 4]).map(|v| v[0][0])
        };
        const ALPHA_TO_RED: u32 = 0x1688 | 3;
        let Some(read) = view(opaque, BGRX, ALPHA_TO_RED) else { return };
        assert_eq!(read, 1.0, "the view's format has no alpha");
        assert_eq!(view(opaque, 0, ALPHA_TO_RED), Some(1.0), "nor has the resource's");
        assert_eq!(view(opaque, 0, 0x1688), Some(f32::from(0xc0u8) / 255.0), "red is red");
        assert_eq!(view(alpha, 0, ALPHA_TO_RED), Some(0.0), "the resource at the same memory that has alpha");
        assert_eq!(view(opaque, BGRA, ALPHA_TO_RED), Some(0.0), "a view that has alpha");
        // No description: the texture itself only where its alpha is read.
        let whole = |resource| texture_entry(resource, None, false, &mut SlotMeta::default()).expect("a view").view;
        assert_ne!(whole(opaque), t.resource_id);
        assert_eq!(whole(alpha), t.resource_id);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    }

    /// Minimum and maximum samplers reduce a texel's footprint on Metal: a
    /// 2x2 texture of 1, 2, 4 and 8 sampled at its centre gives their
    /// average through a plain trilinear sampler, and 1 and 8 through
    /// minimum and maximum ones. Printed, not checked, as Apple documents
    /// them as unsupported: a minimum sampler with point mips there, and
    /// with linear and point mips over a second level, below every level-0
    /// texel, that has weight 0.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn min_max_samplers_reduce_on_metal() {
        let name = "min_max_samplers_reduce_on_metal";
        let level0: &[f32] = &[1.0, 2.0, 4.0, 8.0];
        let samplers = [d3d12_sampler(0x15), d3d12_sampler(0x115), d3d12_sampler(0x195), d3d12_sampler(0x114)];
        let Some(v) = sample_through_heap(name, 2, &[level0], &samplers, [0.0; 4]) else { return };
        assert_eq!([v[0][0], v[1][0], v[2][0]], [3.75, 1.0, 8.0], "average, minimum, maximum");
        let reduced = |v: f32| if v == 1.0 { "the minimum" } else { "not the minimum" };
        println!("{name}: minimum with point mips, one level: {} ({})", reduced(v[3][0]), v[3][0]);
        let Some(v) = sample_through_heap(name, 2, &[level0, &[0.5]], &samplers[1..], [0.0; 4]) else { return };
        println!("{name}: minimum, two levels: linear mips {} ({}), point mips {} ({})", reduced(v[0][0]), v[0][0], reduced(v[2][0]), v[2][0]);
    }

    /// Console samplers without a mip filter read the view's base level
    /// whatever their minimum LOD: over an 8x8 texture whose level n holds
    /// n, one with a minimum LOD of 2 gives 0 at LOD 0 and at LOD 3, where
    /// one with point mips and the same range gives 2 and 3.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn samplers_without_a_mip_filter_read_the_base_level() {
        let name = "samplers_without_a_mip_filter_read_the_base_level";
        let levels: Vec<Vec<f32>> = (0..4u32).map(|n| vec![n as f32; (64 >> (2 * n)) as usize]).collect();
        let levels: Vec<&[f32]> = levels.iter().map(Vec::as_slice).collect();
        let samplers = [console_sampler_words(&console_sampler(0, 2.0)), console_sampler_words(&console_sampler(1, 2.0))];
        let Some(v) = sample_through_heap(name, 8, &levels, &samplers, [0.0, 3.0, 0.0, 0.0]) else { return };
        assert_eq!([v[0][0], v[0][1]], [0.0, 0.0], "no mip filter, at LOD 0 and 3");
        assert_eq!([v[1][0], v[1][1]], [2.0, 3.0], "point mips, at LOD 0 and 3");
    }

    /// Metal keeps a LOD bias in steps of 1/64 from -16 to just under 16:
    /// biases it takes as one become one, and what is not a number is 0.
    #[test]
    fn native_lod_biases_are_in_metals_steps() {
        let native = |bias: f32| f32::from_bits(super::native_bias(bias.to_bits()));
        for (bias, kept) in [
            (1.5, 1.5),
            (-1.585, -101.0 / 64.0),
            (-1.58, -101.0 / 64.0),
            (-16.0, -16.0),
            (-20.0, -16.0),
            (15.99, 1023.0 / 64.0),
            (f32::INFINITY, 1023.0 / 64.0),
            (f32::NEG_INFINITY, -16.0),
        ] {
            assert_eq!(native(bias), kept, "{bias}");
        }
        for none in [0.0, -0.0, 0.004, -0.004, f32::NAN] {
            assert_eq!(super::native_bias(none.to_bits()), 0, "{none}: one sampler without a bias");
        }
    }

    /// Draws lod-bias-test.hlsl's reads of a 64x64 texture whose level n
    /// holds n: LOD 2 by the pixels' derivatives, that with 1 added, LOD 2
    /// by gradients, and level 2 given. For each D3D12 sampler description
    /// (with a transparent border), the levels read through it in the
    /// sampler heap, then as a static sampler. `None` without the bridge.
    #[cfg(macbox_dxc_metal)]
    fn biased_reads(name: &str, samplers: &[[u32; 13]]) -> Option<Vec<[[f32; 4]; 2]>> {
        use crate::metal::{Program, RenderTargets, Stream, TextureArgs, blend_word, format, stream};
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, RootSampler, Visibility, with_root_signature};
        const VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-vs.dxil"));
        const HEAP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-lod-bias-heap.dxil"));
        const STATIC: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-lod-bias-static.dxil"));
        const RGBA32_FLOAT: u64 = 125;
        const SIZE: u32 = 64;
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return None;
        };
        let texture = m
            .texture(TextureArgs { kind: 2, format: format::mtl::R32_FLOAT, width: 64, height: 64, levels: 7, usage: 1, ..Default::default() })
            .expect("texture");
        for level in 0..7 {
            let side = SIZE >> level;
            let mut texels = vec![level as f32; (side * side) as usize];
            m.texture_level_region(texture.handle, level, true, (side, side), texels.as_mut_ptr().cast(), side as usize * 4);
        }
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 64, height: 64, usage: 1 | 4, ..Default::default() })
            .expect("target");
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (views, sampler_heap) = (alloc(), alloc());
        // SAFETY: the heaps' first entries.
        unsafe {
            (views as *mut Entry).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 });
            for (i, words) in samplers.iter().enumerate() {
                (sampler_heap as *mut Entry).add(i).write(sampler_entry(*words));
            }
        }
        let (view_wrap, sampler_wrap) = (
            m.wrap(views as *const u8, 1 << 16).expect("wrap the view heap"),
            m.wrap(sampler_heap as *const u8, 1 << 16).expect("wrap the sampler heap"),
        );
        let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
        targets.colors[0] = RGBA32_FLOAT;
        targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
        let read = |slot: usize, fixed: Option<RootSampler>| {
            let layout = RootLayout {
                params: vec![Param { kind: ParamKind::Constants { dwords: 8 }, register: 0, space: 0, visibility: Visibility::Pixel }],
                samplers: fixed.into_iter().collect(),
                flags: RootLayout::flags_for(true),
            };
            let program = if layout.samplers.is_empty() { HEAP } else { STATIC };
            let container = |dxil, stage| with_root_signature(dxil, &layout.for_stage(stage).serialize()).expect("container");
            let (vertex, pixel) = (container(VS, Visibility::Vertex), container(program, Visibility::Pixel));
            let pipeline = match m.render_pipeline(Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
                Ok(p) => p,
                Err(e) if e.contains("MACBOX_MSC_LIB") => {
                    println!("SKIPPED {name}: {e}");
                    return None;
                }
                Err(e) => panic!("pipeline: {e}"),
            };
            // Four texels a pixel.
            let step = 4.0 / SIZE as f32;
            let mut words = vec![0, slot as u32, 0, 0, step.to_bits(), 1.0f32.to_bits(), step.to_bits(), 2.0f32.to_bits()];
            if let Some(table) = static_sampler_table(&layout.samplers) {
                words.extend([table as u32, (table >> 32) as u32]);
            }
            let arguments: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut s = Stream::default();
            let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
            s.pass(&[(attachment, [0.0; 4])], None, None, (SIZE, SIZE), 1, 1);
            s.render_pipeline(pipeline.handle, 0);
            s.raster(0, 0, 0, [0.0; 3], 0);
            s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
            s.scissors(&[[0, 0, 64, 64]]);
            s.args(stream::RenderStage::Fragment, (view_wrap.handle, sampler_wrap.handle), &arguments);
            s.draw(3, 0, 3, 1, 0);
            s.end_pass();
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(10)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0, "a command buffer ended in an error");
            let mut pixels = vec![[0.0f32; 4]; 64 * 64];
            m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr().cast(), 1024);
            assert!(pixels.iter().all(|p| *p == pixels[0]), "every pixel reads the same levels");
            m.release(pipeline.handle);
            Some(pixels[0])
        };
        let out = samplers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let sampler = gdk_shader::emit::StaticSampler {
                    filter: w[0],
                    address: [w[1], w[2], w[3]],
                    mip_lod_bias: f32::from_bits(w[4]),
                    max_anisotropy: w[5],
                    comparison: w[6],
                    border: 0,
                    min_lod: f32::from_bits(w[11]),
                    max_lod: f32::from_bits(w[12]),
                };
                let fixed = RootSampler { sampler, filter: w[0], register: 0, space: 0, visibility: Visibility::Pixel };
                Some([read(i, None)?, read(i, Some(fixed))?])
            })
            .collect();
        for h in [view_wrap.handle, sampler_wrap.handle, texture.handle, target.handle] {
            m.release(h);
        }
        for at in [views, sampler_heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        out
    }

    /// A sampler's LOD bias moves the level read once, whoever adds it: the
    /// Metal sampler from Apple 10 on, shaders converted with the LOD bias
    /// flag before that or where `MACBOX_METAL_IR_FLAGS` sets it, and nobody
    /// with `MACBOX_METAL_LOD_BIAS=0` on Apple 10 (run it with each). It is
    /// added before the sampler's LOD range clamps. The converter's shaders
    /// leave it out of reads with gradients, which is printed, not checked.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn a_sampler_lod_bias_moves_the_level_read_once() {
        let name = "a_sampler_lod_bias_moves_the_level_read_once";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let flags = m.ir_flags(0, 0, None);
        let converted = flags.live & 8 != 0;
        let native = m.native_lod_bias();
        assert_eq!(native, flags.device_family >= 1010 && !converted && crate::mac_switches::metal_lod_bias(), "flags {:#x}", flags.live);
        let sampler = |filter: u32, address: u32, bias: f32, lods: [f32; 2]| {
            let mut w = d3d12_sampler(filter);
            w[1..4].fill(address);
            (w[4], w[5]) = (bias.to_bits(), if filter & 0x40 != 0 { 8 } else { 1 });
            (w[11], w[12]) = (lods[0].to_bits(), lods[1].to_bits());
            w
        };
        const ALL: [f32; 2] = [0.0, f32::MAX];
        // The console's two biases, -0.25 and -1, linear mips.
        let mut console = console_sampler(2, 0.0);
        console[11..13].copy_from_slice(&[(-0.25f32).to_bits(), (-1.0f32).to_bits()]);
        let samplers = [
            sampler(0x15, 1, 0.0, ALL),
            sampler(0x15, 1, 1.5, ALL),
            sampler(0x15, 3, -1.5, ALL),
            sampler(0x15, 1, -1.5, [1.0, 3.0]),
            sampler(0x15, 1, 1.5, [1.0, 3.0]),
            sampler(0x55, 1, -1.5, ALL),
            sampler(0x14, 1, 0.75, ALL),
            console_sampler_words(&console),
        ];
        let Some(read) = biased_reads(name, &samplers) else { return };
        for (w, levels) in samplers.iter().zip(read) {
            let bias = f32::from_bits(w[4]);
            let level = |lod: f32, biased: bool| {
                let lod = if biased { lod + bias } else { lod };
                let lod = lod.clamp(f32::from_bits(w[11]), f32::from_bits(w[12]));
                if w[0] & 1 == 0 { lod.round() } else { lod }
            };
            let used = native || converted;
            for (kind, [implicit, biased, gradients, given]) in ["heap", "static"].into_iter().zip(levels) {
                let what = format!("{kind} sampler, filter {:#x}, bias {bias}", w[0]);
                assert_eq!([implicit, biased, given], [level(2.0, used), level(3.0, used), level(2.0, used)], "{what}");
                if converted {
                    println!("{name}: {what}: gradients of LOD 2 read level {gradients}");
                } else {
                    assert_eq!(gradients, level(2.0, used), "{what}, by gradients");
                }
            }
        }
        // Where the Metal sampler has the bias, the table entry has none;
        // biases Metal takes as one share a sampler.
        let [a, b] = [1.5f32, 1.501].map(|bias| sampler_entry(sampler(0x15, 1, bias, ALL)));
        if native {
            assert_eq!((a.metadata, b.metadata), (0, 0));
            assert_eq!(a.gpu, b.gpu, "one Metal sampler");
        } else {
            assert_eq!((a.metadata, b.metadata), (u64::from(1.5f32.to_bits()), u64::from(1.501f32.to_bits())));
        }
        // A compute program's reads at a level.
        let levels: Vec<Vec<f32>> = (0..4u32).map(|n| vec![n as f32; (64 >> (2 * n)) as usize]).collect();
        let levels: Vec<&[f32]> = levels.iter().map(Vec::as_slice).collect();
        let Some(v) = sample_through_heap(name, 8, &levels, &samplers[..3], [0.0, 1.0, 2.0, 3.0]) else { return };
        let moved = if native || converted { [[0.0, 1.0, 2.0, 3.0], [1.5, 2.5, 3.0, 3.0], [0.0, 0.0, 0.5, 1.5]] } else { [[0.0, 1.0, 2.0, 3.0]; 3] };
        assert_eq!(v, moved, "by a compute program");
    }

    #[test]
    fn placed_buf_meta_matches_full_view_resolution() {
        // Test raw SRV, structured SRV, and structured UAV placed buffer shapes,
        // and confirm typed buffers return `None` (falling back to full path).
        let mut resource = [0u32; 14];
        resource[0] = 1; // BUFFER
        resource[4] = 65536; // width lo
        let cases: &[(bool, [u32; 10], bool)] = &[
            (false, [39, 1, 0x1688, 0, 16, 0, 64, 0, 1, 0], true), // raw SRV
            (false, [0, 1, 0x1688, 0, 4, 0, 32, 48, 0, 0], true),  // structured SRV
            (true, [0, 1, 2, 0, 10, 48, 0, 0, 0, 0], true),        // structured UAV
            (false, [2, 1, 0x1688, 0, 4, 0, 100, 0, 0, 0], false), // typed SRV -> fallback
        ];
        let addr = 0x1_2345_0000u64;
        for &(unordered, desc10, expect_fast) in cases {
            let mut rest = [0u32; 14];
            rest[..10].copy_from_slice(&desc10);
            let meta = placed_buf_meta_from_shape((unordered, resource, rest));
            assert_eq!(meta.is_some(), expect_fast);
            if let Some(pm) = meta {
                let mut desc16 = [0u32; 16];
                desc16[..10].copy_from_slice(&desc10);
                (desc16[10], desc16[11]) = (addr as u32, (addr >> 32) as u32);
                let full_view = View::Placed(unordered, resource, desc16);
                let expected_words = super::super::host::address_words(
                    Some(&full_view),
                    crate::shader_cache::descriptor_as_data(),
                );
                let actual_words = if pm.has_host_range {
                    let ha = addr.wrapping_add(pm.host_offset);
                    [ha as u32, (ha >> 32) as u32 & 0xFFFF, pm.records_word, 0]
                } else {
                    [0, 0, pm.records_word, 0]
                };
                assert_eq!(actual_words, expected_words);
                let expected_stride =
                    super::super::host::view_stride(&full_view) | super::super::host::view_kind(&full_view);
                assert_eq!(pm.stride_val, expected_stride);
                assert_eq!((pm.buf_offset, pm.buf_size), buffer_range(&desc10, unordered, 65536));
            }
            // With the Width left 0 (`placed_len`) the view's own range.
            let mut no_width = resource;
            no_width[4] = 0;
            if let Some(pm) = placed_buf_meta_from_shape((unordered, no_width, rest)) {
                let (offset, size) = view_bytes(&desc10, unordered).unwrap();
                assert_eq!((pm.buf_offset, pm.buf_size), (offset, size));
                assert_ne!(size, 0);
            }
        }
    }

    /// Typed views no texture buffer stands for are counted by why, each
    /// address, size and format once however often its slot is written:
    /// writable ones that start off 16 bytes or hold three channels, and
    /// readable ones whose copy would be over 16 MiB. A view of no element,
    /// one of memory not wrapped and one read through a copy are not.
    #[test]
    fn typed_views_replaced_by_a_stand_in_are_counted_once() {
        let name = "typed_views_replaced_by_a_stand_in_are_counted_once";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        const LEN: usize = 32 << 20;
        const R32_UINT: u32 = 42;
        const RGB32_UINT: u32 = 7;
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, LEN);
        pages::name_buffer(at, LEN as u64);
        let view = |dxgi: u32, first: u32, elements: u32, unordered: bool| {
            let mut d = [0u32; 10];
            (d[0], d[1]) = (dxgi, 1);
            let words = if unordered { 2 } else { 4 };
            (d[words], d[words + 2]) = (first, elements);
            let e = buffer_view(at, LEN as u64, Some(&d), unordered, &mut SlotMeta::default());
            e.view == stand_in(dxgi).expect("a stand-in")
        };
        let (elements, large) = (64, (17 << 20) / 4);
        for _ in 0..3 {
            assert!(view(R32_UINT, 1, elements, true), "a writable view 4 bytes in");
            assert!(view(R32_UINT, 2, elements, true), "another, 8 bytes in");
            assert!(view(RGB32_UINT, 0, elements, true), "a writable view of three channels");
            assert!(view(R32_UINT, 1, large, false), "a copy of 17 MiB");
            assert!(view(R32_UINT, 0, 0, true), "no element");
            assert!(!view(R32_UINT, 4, elements, true), "16 bytes in: a view");
            assert!(!view(R32_UINT, 1, elements, false), "a copy");
        }
        // Other tests' views are at other addresses.
        let ours: BTreeMap<_, _> = refused().into_iter().filter(|(k, _)| (at..at + LEN as u64).contains(&k.0)).collect();
        let want = [
            ((at, 64 * 12, RGB32_UINT, true), Refused::Format),
            ((at + 4, 64 * 4, R32_UINT, true), Refused::Unaligned),
            ((at + 4, 17 << 20, R32_UINT, false), Refused::TooLarge),
            ((at + 8, 64 * 4, R32_UINT, true), Refused::Unaligned),
        ];
        assert_eq!(ours, BTreeMap::from(want));
        assert_eq!(
            refused_stats(&ours),
            "typed_failed=0 typed_writes_lost=3 (unaligned=2 format=1) typed_reads_lost=1 (too_large=1 format=0)"
        );
        // One cause at ever new addresses stops at its cap and leaves the
        // others theirs. These addresses hold no title memory.
        let nowhere = 1u64 << 60;
        for i in 0..REFUSED_CAP as u64 + 8 {
            note_refused(Refused::Unaligned, nowhere + i * 4, 16, R32_UINT, true);
        }
        note_refused(Refused::TooLarge, nowhere, 17 << 20, R32_UINT, false);
        assert_eq!(REFUSED[1].read().unwrap().len(), REFUSED_CAP);
        assert!(refused().contains_key(&(nowhere, 17 << 20, R32_UINT, false)), "another cause still counts");
        for kept in &REFUSED {
            kept.write().unwrap().retain(|k, _| k.0 < nowhere && !ours.contains_key(k));
        }
        pages::buffer_released(at, LEN as u64);
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn read_only_typed_buffer_views_succeed_on_metal() {
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED read_only_typed_buffer_views_succeed_on_metal: no Metal bridge");
            return;
        };
        let b = m.new_buffer(65536).expect("shared buffer");
        for (fmt, bpp) in [(crate::metal::format::mtl::RGBA8_UNORM_SRGB, 4u64), (crate::metal::format::mtl::RGB9E5_FLOAT, 4u64)] {
            let v = m.buffer_view(b.handle, 0, 16, fmt, bpp).expect("read-only typed buffer view");
            assert_ne!(v.resource_id, 0);
            m.release(v.handle);
        }
        m.release(b.handle);
    }

    #[test]
    fn vm_state_at_reports_commit_reserve_and_free() {
        // SAFETY: reserves a 64 KiB page range owned by this test, commits it, then releases it.
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_READWRITE);
            assert!(!p.is_null());
            assert_eq!(vm_state_at(p as u64).0, "reserve");
            let c = VirtualAlloc(p, 1 << 16, MEM_COMMIT, PAGE_READWRITE);
            assert_eq!(c, p);
            assert_eq!(vm_state_at(p as u64), ("commit", PAGE_READWRITE));
            crate::watch::metal_physical_reserved(p as usize, 1 << 16);
            assert_eq!(vm_state_at(p as u64), ("unmapped_phys_res", 0));
            crate::watch::metal_physical_released(p as usize);
            assert_ne!(VirtualFree(p, 0, MEM_RELEASE), 0);
            assert_eq!(vm_state_at(p as u64).0, "free");
        }
    }

    /// A slot whose view missed every wrap waits on that 64 KiB page, and the
    /// wrap that covers the page wakes it to be made again. The memory is
    /// only reserved when the view is made: committed memory is wrapped at
    /// once (`place_of`), so only uncommitted memory still misses.
    #[test]
    fn a_slot_that_missed_its_page_is_woken_when_a_wrap_covers_it() {
        let name = "a_slot_that_missed_its_page_is_woken_when_a_wrap_covers_it";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh reservation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 << 16, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(at, 0);
        let mut meta = SlotMeta::default();
        let e = buffer(at, 4096, &mut meta);
        assert_eq!(e.gpu, 0, "no wrap holds the page yet");
        assert_eq!(meta.missed_va, at, "the slot names the page it waits on");
        note_missed_slot(meta.missed_va >> 16, Arc::as_ptr(&h) as usize, 3);
        h.keys[3].store(77, Ordering::Release);
        // SAFETY: commits the first page of our reservation.
        assert_eq!(unsafe { VirtualAlloc(at as *const _, 1 << 16, MEM_COMMIT, PAGE_READWRITE) } as u64, at);
        crate::metal::memory::wrap(at as usize, 1 << 16);
        assert_eq!(h.keys[3].load(Ordering::Acquire), FORGOTTEN_KEY, "woken, to be made again");
        assert!(h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).contains(&3));
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A typed view over a range that only its first page is wrapped for
    /// reads that page now and waits on the rest (`typed_view`).
    #[test]
    fn a_typed_view_that_is_only_partly_wrapped_waits_for_the_rest() {
        let name = "a_typed_view_that_is_only_partly_wrapped_waits_for_the_rest";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        // A typed SRV of RGBA32F: 8192 elements of 16 bytes, the two pages.
        let typed = [2, 1, 0x1688, 0, 0, 0, 8192, 0, 0, 0];
        let mut meta = SlotMeta::default();
        let e = buffer_view(at, 2 << 16, Some(&typed), false, &mut meta);
        assert_ne!(e.gpu, 0, "the wrapped page is read now");
        assert_eq!(e.metadata, 1 << 16, "up to the end of the wrapped page");
        assert_eq!(meta.missed_va, at + (1 << 16), "and the slot waits on the page that is missing");
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A typed view cut short waits on the page that is missing, not on one
    /// it has: where its first texel lies across the end of what is wrapped
    /// (no texel can be read yet), and where the pages before the missing one
    /// are separate wraps. Made again once the page is there, it is whole.
    #[test]
    fn a_typed_view_cut_short_waits_on_the_page_that_is_missing() {
        let name = "a_typed_view_cut_short_waits_on_the_page_that_is_missing";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // RGB32F, one element, its first 4 bytes the last of page 0; RGBA32F
        // over three pages.
        for (what, wrapped, format, first, count, bytes) in
            [("a texel across two pages", 1usize, 6u32, 5461u32, 1u32, 12u64), ("a third page", 2, 2, 0, 12288, 3 << 16)]
        {
            let pages = wrapped + 1;
            let len = (pages as u64) << 16;
            // SAFETY: a fresh allocation of ours.
            let at = unsafe { VirtualAlloc(std::ptr::null(), pages << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
            for k in 0..wrapped {
                crate::metal::memory::wrap(at as usize + (k << 16), 1 << 16);
            }
            let desc = [format, 1, 0x1688, 0, first, 0, count, 0, 0, 0];
            let mut meta = SlotMeta::default();
            let _ = buffer_view(at, len, Some(&desc), false, &mut meta);
            assert_eq!(meta.missed_va >> 16, (at >> 16) + wrapped as u64, "{what}: waits on the missing page");
            crate::metal::memory::wrap(at as usize + (wrapped << 16), 1 << 16);
            let mut meta = SlotMeta::default();
            let e = buffer_view(at, len, Some(&desc), false, &mut meta);
            assert_eq!((meta.missed_va, e.metadata), (0, bytes), "{what}: whole");
            assert!(meta.typed_view.is_some(), "{what}: not a stand-in");
            drop(meta);
            for k in (0..pages).rev() {
                crate::metal::memory::unwrap(at as usize + (k << 16), 0);
            }
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// The same for a raw or structured view: it is cut at the end of what is
    /// wrapped, and should wait on the rest as the typed one does, else it
    /// stays cut when the rest arrives.
    fn partly_wrapped_view_waits(name: &str, make: fn(u64, &mut SlotMeta) -> Entry) {
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut meta = SlotMeta::default();
        let e = make(at, &mut meta);
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        assert_ne!(e.gpu, 0, "the wrapped page is read now");
        assert_eq!(e.metadata, 1 << 16, "cut at the end of the wrapped page");
        assert_eq!(meta.missed_va, at + (1 << 16), "the slot waits on the page that is missing");
    }

    #[test]
    fn a_buffer_that_is_only_partly_wrapped_waits_for_the_rest() {
        partly_wrapped_view_waits("a_buffer_that_is_only_partly_wrapped_waits_for_the_rest", |at, meta| {
            buffer(at, 2 << 16, meta)
        });
    }

    #[test]
    fn a_raw_buffer_view_that_is_only_partly_wrapped_waits_for_the_rest() {
        partly_wrapped_view_waits("a_raw_buffer_view_that_is_only_partly_wrapped_waits_for_the_rest", |at, meta| {
            buffer_view(at, 2 << 16, None, false, meta)
        });
    }

    /// A view over three pages with the first two wrapped (as two wraps) is cut
    /// by the third: its slot waits on that page, not on the second, which it
    /// has, and which no wrap will arrive on again.
    #[test]
    fn a_view_cut_by_a_gap_further_on_waits_on_the_gap() {
        let name = "a_view_cut_by_a_gap_further_on_waits_on_the_gap";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        crate::metal::memory::wrap(at as usize + (1 << 16), 1 << 16);
        assert_eq!(crate::metal::memory::first_gap(at, 3 << 16), Some(at + (2 << 16)));
        assert_eq!(crate::metal::memory::first_gap(at, 2 << 16), None, "two pages are all wrapped");
        let mut meta = SlotMeta::default();
        let e = buffer(at, 3 << 16, &mut meta);
        assert_ne!(e.gpu, 0, "the wrapped pages are read now");
        assert_eq!(meta.missed_va, at + (2 << 16), "the slot waits on the page no wrap holds");
        note_missed_slot(meta.missed_va >> 16, Arc::as_ptr(&h) as usize, 2);
        h.keys[2].store(9, Ordering::Release);
        crate::metal::memory::wrap(at as usize + (2 << 16), 1 << 16);
        assert_eq!(h.keys[2].load(Ordering::Acquire), FORGOTTEN_KEY, "the gap was wrapped: the slot is made again");
        for page in [2, 1, 0] {
            crate::metal::memory::unwrap(at as usize + (page << 16), 0);
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The inline path (`MACBOX_VIEW_INLINE`, the default) cut at the end of
    /// what is wrapped: its slot waits on the page that is missing, and is
    /// made again when a wrap covers it.
    #[test]
    fn an_inline_view_that_is_only_partly_wrapped_waits_for_the_rest() {
        let name = "an_inline_view_that_is_only_partly_wrapped_waits_for_the_rest";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut stripe = HashMap::new();
        let mut last_chunk_wrap = (0u32, 0u64);
        let epoch = crate::metal::memory::wrap_epoch();
        let _ = h.write_inline_buffer_in_stripe(&mut stripe, 5, 41, at, 2 << 16, 0, false, [0; 4], 0, epoch, &mut last_chunk_wrap);
        assert_eq!(h.keys[5].load(Ordering::Acquire), 41, "cut short: the slot keeps its key and waits");
        crate::metal::memory::wrap(at as usize + (1 << 16), 1 << 16);
        assert_eq!(h.keys[5].load(Ordering::Acquire), FORGOTTEN_KEY, "the rest arrived: the slot is made again");
        assert!(h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).contains(&5));
        crate::metal::memory::unwrap(at as usize + (1 << 16), 0);
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    thread_local! {
        /// Run once by this thread's next [`MetalHeap::store_key`] that
        /// waits, after it looked whether the page came.
        pub(super) static AFTER_WAIT: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
    }

    /// The missing page's wrap arrives on another thread while the slot is
    /// being written, just after the writer looked for it: the slot is still
    /// made again, not left with the view that lacks the page.
    #[test]
    fn a_page_that_arrives_while_its_view_is_written_wakes_the_slot() {
        let name = "a_page_that_arrives_while_its_view_is_written_wakes_the_slot";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let page = move |k: usize| at as usize + (k << 16);
        crate::metal::memory::wrap(page(0), 1 << 16);
        let write = || {
            let epoch = crate::metal::memory::wrap_epoch();
            let (mut stripe, mut last) = (HashMap::new(), (0u32, 0u64));
            let _ = h.write_inline_buffer_in_stripe(&mut stripe, 5, 41, at, 3 << 16, 0, false, [0; 4], 0, epoch, &mut last);
            h.keys[5].load(Ordering::Acquire)
        };
        AFTER_WAIT.set(Some(Box::new(move || {
            std::thread::spawn(move || crate::metal::memory::wrap(page(1), 1 << 16)).join().expect("wrapped");
        })));
        assert_eq!(write(), FORGOTTEN_KEY, "the page came during the write: the slot is made again");
        assert!(h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).contains(&5));
        assert_eq!(write(), 41, "made again, it waits on the third page");
        crate::metal::memory::wrap(page(2), 1 << 16);
        assert_eq!(h.keys[5].load(Ordering::Acquire), FORGOTTEN_KEY, "and is woken by it");
        for k in [2, 1, 0] {
            crate::metal::memory::unwrap(page(k), 0);
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn late_entries_are_written_by_the_gpu_and_hold_later_ones_back() {
        let name = "late_entries_are_written_by_the_gpu_and_hold_later_ones_back";
        let (Some(m), Some(h)) = (crate::metal::metal(), MetalHeap::new(false, 8)) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let entry = |v: u64| Entry { gpu: v, view: v + 1, metadata: v + 2 };
        // SAFETY: inside the entries.
        let read = |i: usize| unsafe { h.entries.add(i).read() };
        let late = || h.late_bits[0].load(Ordering::Acquire) & (1 << 5) != 0;
        h.set(5, entry(10), false, None);
        assert_eq!(read(5), entry(10), "written at once");
        h.set(5, entry(20), true, None);
        assert_eq!(read(5), entry(10), "work submitted before reads the old entry");
        h.set(5, entry(30), false, None);
        assert_eq!(read(5), entry(10), "a later entry waits behind the late one");
        h.set(6, entry(40), false, None);
        assert_eq!(read(6), entry(40), "other slots are written at once");
        let _only = crate::metal::queue::UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut stream = crate::metal::Stream::default();
        if let Some(staging) = write_late(take_late(), &mut stream) {
            let serial = m.submit(&mut stream).expect("submitted");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            drop(staging);
        }
        // Another test's submission may have taken them: it writes them too.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while (read(5) != entry(30) || late()) && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(read(5), entry(30), "the GPU wrote the slot's last entry");
        assert!(!late(), "and the slot takes entries at once again");
        h.set(5, entry(50), false, None);
        assert_eq!(read(5), entry(50));
    }

    /// An entry made late while a submission's uploads are being taken (its
    /// own texture's may have been queued after those were) is not written
    /// by that submission but by the next, which has its upload.
    #[test]
    fn an_entry_made_late_while_the_uploads_are_taken_waits_for_the_next() {
        use crate::metal::queue::{AFTER_UPLOADS, UPLOAD_LOCK, take_uploads};
        let name = "an_entry_made_late_while_the_uploads_are_taken_waits_for_the_next";
        let (Some(m), Some(h)) = (crate::metal::metal(), MetalHeap::new(false, 8)) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let _only = UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let entry = |v: u64| Entry { gpu: v, view: v + 1, metadata: v + 2 };
        // SAFETY: inside the entries, which the GPU is done with.
        let read = |i: usize| unsafe { h.entries.add(i).read_volatile() };
        let submit = || {
            let (mut stream, staging) = take_uploads(crate::frame::current(), false);
            if !stream.is_empty() {
                let serial = m.submit(&mut stream).expect("submitted");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            }
            drop(staging);
        };
        let unwritten = read(5);
        h.set(4, entry(10), true, None);
        let meanwhile = h.clone();
        AFTER_UPLOADS.set(Some(Box::new(move || meanwhile.set(5, entry(20), true, None))));
        submit();
        assert_eq!(read(4), entry(10), "made before: written");
        assert_eq!(read(5), unwritten, "made meanwhile: not ahead of its upload");
        assert!(has_late(), "it waits");
        submit();
        assert_eq!(read(5), entry(20), "the next submission writes it");
    }

    #[test]
    fn a_heap_that_goes_drops_its_late_entries() {
        let name = "a_heap_that_goes_drops_its_late_entries";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let at = Arc::as_ptr(&h) as usize;
        h.set(2, Entry::default(), true, None);
        drop(h);
        let late = LATE.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!late.iter().any(|e| e.0 == at), "no entry is left for a heap made at its address");
    }

    /// Slots hold the typed views their entries name: one is evicted only
    /// once no slot holds it and it went `TYPED_MIN_AGE` frames without a
    /// lookup, and a wrap that goes hands back the views its slots held.
    #[test]
    fn typed_views_are_held_by_their_slots_and_evicted_once_idle() {
        let name = "typed_views_are_held_by_their_slots_and_evicted_once_idle";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        pages::name_buffer(at, 1 << 16);
        // RGBA8_UNORM SRVs of 64 elements, from element 4 and from element 8.
        let srv = |first: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[4], d[6]) = (28, 1, first, 64);
            d
        };
        let view = |first: u32| {
            let mut meta = SlotMeta::default();
            let e = buffer_view(at, 1 << 16, Some(&srv(first)), false, &mut meta);
            let tv = meta.typed_view.take().expect("a typed view");
            assert_eq!(e.view, tv.resource_id);
            (tv, meta.wrap_id)
        };
        let (a, wrap_id) = view(4);
        let (again, _) = view(4);
        assert!(Arc::ptr_eq(&a, &again), "one view per key");
        assert!(h.set_typed(1, Some(a.clone())).is_none());
        assert!(h.set_typed(2, Some(again)).is_none());
        let a_weak = Arc::downgrade(&a);
        drop(a);
        assert_eq!(a_weak.strong_count(), 3, "the cache and two slots");
        let (b, _) = view(8);
        let b_weak = Arc::downgrade(&b);
        assert!(h.set_typed(3, Some(b)).is_none());

        let only_ours = move |w: u64| w == wrap_id;
        let used = a_weak.upgrade().unwrap().last_used.load(Ordering::Relaxed);
        evict_typed(used + 1_000_000, 0, 0, &only_ours);
        assert_eq!(a_weak.strong_count(), 3, "held by slots: kept at any age");
        // Cleared, and written with a raw view.
        let mut stripe = HashMap::new();
        drop(h.clear_in_stripe(&mut stripe, 1, unwritten(false)));
        let (mut last_chunk_wrap, epoch) = ((0u32, 0u64), crate::metal::memory::wrap_epoch());
        let _ = h.write_inline_buffer_in_stripe(&mut stripe, 2, 41, at, 256, 0, false, [0; 4], 0, epoch, &mut last_chunk_wrap);
        assert_eq!(a_weak.strong_count(), 1, "only the cache holds it");
        evict_typed(used + TYPED_MIN_AGE - 1, 0, 0, &only_ours);
        assert_eq!(a_weak.strong_count(), 1, "kept until it went TYPED_MIN_AGE frames unused");
        let evicted = TYPED_EVICTED.load(Ordering::Relaxed);
        evict_typed(used + TYPED_MIN_AGE, 0, 0, &only_ours);
        assert_eq!(a_weak.strong_count(), 0, "evicted and buried");
        assert!(TYPED_EVICTED.load(Ordering::Relaxed) > evicted);
        assert_eq!(b_weak.strong_count(), 2, "the view a slot holds stays");

        // The wrap goes: the slot that held the other view hands it back.
        h.slot_wraps[3].store(wrap_id, Ordering::Relaxed);
        h.note_use_chunk(wrap_id, 0);
        let held = forget_uses(wrap_id);
        assert!(held.len() == 1 && Weak::ptr_eq(&Arc::downgrade(&held[0]), &b_weak), "the slot's view");
        assert_eq!(h.typed_bits[0].load(Ordering::Relaxed) & (1 << 3), 0);
        drop(held);
        pages::buffer_released(at, 1 << 16);
        crate::metal::memory::unwrap(at as usize, 0);
        assert_eq!(b_weak.strong_count(), 0, "gone with its wrap");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn near_shadows_are_read_together() {
        let got = shadow_reads(&[(0x1000, 0x100), (0x1100, 0x80), (0x2180, 0x10), (0x4000, 0x10), (0x4004, 4)]);
        assert_eq!(got, [(0x1000, 0x1190, 0..3), (0x4000, 0x10, 3..5)], "gaps of 4 KiB joined, one inside another");
        let apart = [(0, SHADOW_READ), (SHADOW_READ, 16)];
        assert_eq!(shadow_reads(&apart), [(0, SHADOW_READ, 0..1), (SHADOW_READ, 16, 1..2)], "no joined read over the limit");
        assert_eq!(shadow_reads(&[(64, 2 * SHADOW_READ)]), [(64, 2 * SHADOW_READ, 0..1)], "a long one is read whole");
        assert!(shadow_reads(&[]).is_empty());
    }

    /// Shadows a slot holds take on what the title writes after they were
    /// made, widened or not; one no slot holds is left alone, and so is one
    /// whose memory cannot be read, without keeping its neighbour back.
    #[test]
    fn held_shadows_follow_title_memory() {
        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};
        let name = "held_shadows_follow_title_memory";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        pages::name_buffer(at, 1 << 16);
        let put = |offset: u64, words: [f32; 3]| {
            // SAFETY: inside the allocation.
            unsafe { ((at + offset) as *mut [f32; 3]).write_unaligned(words) }
        };
        // `n` elements of 4 bytes from element `first`, in DXGI format `dxgi`.
        let make = |dxgi: u32, first: u32, n: u32| {
            let mut srv = [0u32; 10];
            (srv[0], srv[1], srv[4], srv[6]) = (dxgi, 1, first, n);
            let mut meta = SlotMeta::default();
            let e = buffer_view(at, 1 << 16, Some(&srv), false, &mut meta);
            assert!(e.view != 0, "made");
            let tv = meta.typed_view.take().expect("held");
            assert!(tv.source.is_some(), "a shadow");
            tv
        };
        let read = |tv: &TypedView| {
            // SAFETY: the shadow's first 16 bytes.
            unsafe { *(tv.source.unwrap().cpu as *const [f32; 4]) }
        };
        // RGB32 from element 1 (byte 12), R32 from byte 260, RGB32 from byte
        // 516 (idle) and R32 from byte 8196, on a page of its own.
        for offset in [12, 260, 516, 8196] {
            put(offset, [1.0, 2.0, 3.0]);
        }
        let (rgb, plain, idle, far) = (make(6, 1, 4), make(41, 65, 3), make(6, 43, 4), make(41, 2049, 3));
        let idle_at = idle.source.unwrap().cpu;
        drop(idle);
        assert_eq!(read(&rgb), [1.0, 2.0, 3.0, 1.0]);
        assert_eq!(read(&plain)[..3], [1.0, 2.0, 3.0]);
        for offset in [12, 260, 516, 8196] {
            put(offset, [4.0, 5.0, 6.0]);
        }
        assert_eq!(read(&rgb), [1.0, 2.0, 3.0, 1.0], "a copy until refreshed");
        let mut was = 0;
        // SAFETY: the far shadow's page, ours.
        unsafe { VirtualProtect((at + 8192) as *const _, 4096, PAGE_NOACCESS, &mut was) };
        refresh_held_shadows();
        assert_eq!(read(&rgb), [4.0, 5.0, 6.0, 1.0], "the widened copy, its fourth component kept");
        assert_eq!(read(&plain)[..3], [4.0, 5.0, 6.0], "the unaligned copy");
        // SAFETY: the map still holds the idle shadow, below its cap.
        assert_eq!(unsafe { *(idle_at as *const [f32; 4]) }, [1.0, 2.0, 3.0, 1.0], "no slot holds it");
        assert_eq!(read(&far)[..3], [1.0, 2.0, 3.0], "cannot be read: as it was");
        // SAFETY: as above.
        unsafe { VirtualProtect((at + 8192) as *const _, 4096, PAGE_READWRITE, &mut was) };
        refresh_held_shadows();
        assert_eq!(read(&far)[..3], [4.0, 5.0, 6.0], "read again once it can be");
        drop((rgb, plain, far));
        pages::buffer_released(at, 1 << 16);
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Typed views evicted while idle are made again when slots name them
    /// again: the GPU reads and writes through them in their formats, and a
    /// shadow made again (an RGB32 SRV, widened) holds title memory as it is
    /// now.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn typed_views_made_again_after_eviction_read_and_write_in_their_format() {
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_views_made_again_after_eviction_read_and_write_in_their_format";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(TYPED, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, uav, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [data, uav, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        // An RGBA8_UNORM SRV of 64 elements from element 4, an R32_UINT UAV
        // of 64, and an R32G32B32_FLOAT SRV of 64 from byte 1024 (a shadow).
        let mut rgba8 = [0u32; 10];
        (rgba8[0], rgba8[1], rgba8[4], rgba8[6]) = (28, 1, 4, 64);
        let mut rgb32 = [0u32; 10];
        (rgb32[0], rgb32[1], rgb32[4], rgb32[6]) = (6, 1, 1024 / 12 + 1, 64);
        let rgb32_at = data + u64::from(rgb32[4]) * 12;
        let mut uav_desc = [0u32; 10];
        (uav_desc[0], uav_desc[1], uav_desc[4]) = (42, 1, 64);
        // Runs the shader over SRV `srv`; the floats it read, and checks the UAV.
        let run = |srv: &[u32; 10]| -> (Vec<f32>, Vec<(Weak<TypedView>, u64)>) {
            // SAFETY: inside the outputs.
            unsafe {
                std::ptr::write_bytes(out as *mut u8, 0, 1 << 16);
                std::ptr::write_bytes(uav as *mut u8, 0, 1 << 16);
            }
            // As heap slots: the views live while the work runs.
            let mut metas = [SlotMeta::default(), SlotMeta::default(), SlotMeta::default()];
            let entries = [
                Entry::default(),
                buffer_view(data, 1 << 16, Some(srv), false, &mut metas[0]),
                buffer_view(uav, 1 << 16, Some(&uav_desc), true, &mut metas[1]),
                buffer(out, 1 << 16, &mut metas[2]),
            ];
            assert!(entries[1].view != 0 && entries[2].view != 0, "texture buffers made: {entries:?}");
            // SAFETY: the heap's first four entries.
            unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
            let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut s = crate::metal::Stream::default();
            s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0);
            // SAFETY: the outputs' first words; the GPU is done.
            let (floats, words) = unsafe { (std::slice::from_raw_parts(out as *const f32, 64), std::slice::from_raw_parts(uav as *const u32, 16)) };
            for (k, w) in words.iter().enumerate() {
                assert_eq!(*w, 3 * k as u32 + 1, "element {k} written in its format");
            }
            let held = metas.iter().filter_map(|meta| Some((Arc::downgrade(meta.typed_view.as_ref()?), meta.wrap_id))).collect();
            (floats.to_vec(), held)
        };
        // Only these views' wraps, so other tests' views stay.
        let evict = |held: &[(Weak<TypedView>, u64)]| {
            assert_eq!(held.len(), 2, "the SRV and UAV slots held their views");
            let latest = held.iter().map(|(w, _)| w.upgrade().unwrap().last_used.load(Ordering::Relaxed)).max().unwrap();
            evict_typed(latest + TYPED_MIN_AGE, 0, 0, &|wrap_id| held.iter().any(|&(_, w)| w == wrap_id));
            assert!(held.iter().all(|(w, _)| w.strong_count() == 0), "idle views evicted");
        };
        for round in 0..2u64 {
            // Texel k: bytes (k + r, 2k, 3k, 255); RGB32 element k: (k + r, -k, 0.5k).
            for k in 0..64u64 {
                // SAFETY: inside `data`; the two ranges do not overlap.
                unsafe {
                    ((data + (4 + k) * 4) as *mut [u8; 4]).write([(k + round) as u8, 2 * k as u8, 3 * k as u8, 255]);
                    ((rgb32_at + k * 12) as *mut [f32; 3]).write([(k + round) as f32, -(k as f32), 0.5 * k as f32]);
                }
            }
            let (floats, held) = run(&rgba8);
            for k in 0..16 {
                let want = [(k as u64 + round) as f32 / 255.0, 2.0 * k as f32 / 255.0, 3.0 * k as f32 / 255.0, 1.0];
                for (j, w) in want.iter().enumerate() {
                    assert!((floats[k * 4 + j] - w).abs() < 1e-3, "round {round} texel {k} channel {j}: {} for {w}", floats[k * 4 + j]);
                }
            }
            evict(&held);
            let (floats, held) = run(&rgb32);
            for k in 0..16 {
                let want = [(k as u64 + round) as f32, -(k as f32), 0.5 * k as f32, 1.0];
                assert_eq!(floats[k * 4..k * 4 + 4], want, "round {round} element {k} of the shadow");
            }
            evict(&held);
        }
        for at in [data, uav, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, uav, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
    }
}
