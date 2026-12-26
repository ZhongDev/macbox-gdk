//! mac: title textures as Metal textures (`MACBOX_GPU=metal`).
//!
//! One Metal texture per texture memory (`crate::resource::memory_key`), as
//! the D3D12 path has one host texture per memory: title textures at the
//! same memory with the same shape share it, each viewing it in its own
//! format. Render targets, depth targets and textures shaders write live
//! on the GPU only. What the title writes into a texture's memory itself
//! (streamed pages, glyph atlases) is detiled from its console layout into
//! staging memory of ours, wrapped for the GPU, and copied in by a blit:
//! at first use, and again when the memory changed ([`MetalTexture::refresh`],
//! looked at once a frame): as the write watch says (`crate::watch`, as the
//! D3D12 path's staging asks it), which costs nothing while nobody writes,
//! else, for memory it does not track, as a sampled checksum says.
//!
//! shortcut: textures are kept for the run; a change the sampled checksum
//! misses (untracked memory) is not uploaded.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::gpu_gaps::Stage;
use crate::object::This;
use crate::resource::{MemoryKey, ResourceDesc};

/// `D3D12_RESOURCE_FLAGS` the texture's uses come from.
const RENDER_TARGET: u32 = 1;
const DEPTH_FLAG: u32 = 2;
const UNORDERED: u32 = 4;

/// D3D12 resource dimensions.
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// `MTLTextureType` values.
#[allow(dead_code)]
pub(crate) mod kind {
    pub(crate) const ONE: u64 = 0;
    pub(crate) const ONE_ARRAY: u64 = 1;
    pub(crate) const TWO: u64 = 2;
    pub(crate) const TWO_ARRAY: u64 = 3;
    pub(crate) const TWO_MULTISAMPLE: u64 = 4;
    pub(crate) const CUBE: u64 = 5;
    pub(crate) const CUBE_ARRAY: u64 = 6;
    pub(crate) const THREE: u64 = 7;
    pub(crate) const TWO_MULTISAMPLE_ARRAY: u64 = 8;
}

/// A view's place in its texture: format, `MTLTextureType`, first level,
/// levels, first slice, slices, and packed `ViewArgs.swizzle` (0: identity).
pub(crate) type ViewKey = (u64, u64, u32, u32, u32, u32, u64);

/// Which side of a depth/stencil texture and its compute twin is newer.
pub(crate) const BOTH: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const TWIN: u8 = 2;

/// Compute-writable colour planes for a depth/stencil texture that shaders
/// write via UAV (matching `crate::twin` on D3D12): plane 0 holds 16-bit or
/// 32-bit raw depth bits (`R16_UINT` / `R32_UINT`), and plane 1 (when stencil
/// is present) holds 8-bit stencil (`R8_UINT`).
pub(crate) struct DepthTwin {
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    pub(crate) is_u16: bool,
    pub(crate) newer: AtomicU8,
}

/// A title texture memory on Metal.
pub(crate) struct MetalTexture {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
    pub(crate) format: u64,
    pub(crate) console_format: u32,
    pub(crate) kind: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else array slices.
    pub(crate) depth_or_layers: u32,
    pub(crate) mips: u32,
    pub(crate) samples: u32,
    /// The GPU writes it (render target, depth, unordered access): never
    /// uploaded from title memory.
    pub(crate) target: bool,
    /// Set if an aliased resource later uses this texture as a GPU target/UAV.
    gpu_written: AtomicBool,
    /// Subresources a GPU copy wrote (bit `slice * mips + mip`, a 3D
    /// texture's at slice 0, as `spans`), while not every one is: those are
    /// never uploaded from title memory again, the rest still are
    /// ([`MetalTexture::gpu_wrote_sub`]). Empty for textures without a
    /// layout.
    copied: Box<[AtomicU64]>,
    /// Its `MTLTextureUsage`: render targets and shader writes need theirs.
    pub(crate) usage: u64,
    pub(crate) memory: usize,
    layout: Option<gdk_formats::texture::Layout>,
    /// Per-subresource byte spans `(start, end)` in tiled memory (`slice * mips + mip`).
    spans: Vec<(usize, usize)>,
    /// Per-subresource content hash last uploaded (0: never, 1: all zeros, 2:
    /// in part, [`STALE_LEVEL`]) and 64 KiB page numbers known unmapped from
    /// `take_split`.
    state: Mutex<RefreshState>,
    /// Frame of the last change check, and the checksum of the memory last
    /// uploaded (0: not yet).
    checked: AtomicU64,
    sum: AtomicU64,
    uploading: AtomicBool,
    /// In [`VIEWED`], and how many live descriptor-heap slots currently name it.
    listed: AtomicBool,
    live_slots: AtomicUsize,
    /// Last frame this texture was looked up or bound (`evict_unused` LRU).
    last_used: AtomicU64,
    /// Estimated GPU memory footprint in bytes (for cache budgeting).
    est_bytes: u64,
    /// The write watch on its memory, attached lazily while viewed (detached
    /// when `live_slots == 0` or `gpu_written` so dead textures leave `GUARDS`).
    tracked: Mutex<Option<crate::watch::Tracked>>,
    /// `0` = unattached, `1` = attached to write watch, `2` = untracked memory.
    tracked_state: AtomicU8,
    /// Dense dirty bit in `crate::watch` (`u32::MAX` if none).
    tracked_bit: AtomicU32,
    /// An upload was tried (made, or failed: not tried again until the
    /// memory changes).
    tried: AtomicBool,
    /// Lowest mip level viewed by any SRV (or 0 once copied/default-viewed;
    /// `u8::MAX` before any view). Mips finer than this are skipped until viewed.
    min_viewed_mip: AtomicU8,
    /// Set when a new SRV lowers `min_viewed_mip` after initial upload so the
    /// newly exposed finer mips upload without waiting for a memory write, and
    /// when an upload found no staging memory.
    needs_mip_upload: AtomicBool,
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
    /// Set once removed from `TEXTURES` (evicted, forgotten, or replaced by a
    /// remade texture) so cached descriptor entries never hand out stale handles.
    evicted: AtomicBool,
}

/// Page hash of a page unmapped since its texels were uploaded: they stay
/// (`MACBOX_KEEP_UNMAPPED_TEXELS`). No hash of mapped bytes, zeros' included
/// ([`hash_bytes`]), so the page is uploaded once it is mapped again: the
/// runtime marks what it maps or commits changed (`crate::watch`).
const UNMAPPED_PAGE: u64 = 2;
/// Subresource hash of a level finer than any viewed whose memory was written
/// since it was uploaded: uploaded whole once viewed. Also of one whose upload
/// found no staging memory.
const STALE_LEVEL: u64 = 3;

#[derive(Default)]
struct RefreshState {
    hashes: Vec<u64>,
    /// Per-64 KiB page content hash within `[memory, memory + len)` (0: unknown,
    /// 1: all zeros / never mapped, [`UNMAPPED_PAGE`], >= 4: non-zero
    /// `hash_bytes`).
    page_hashes: Vec<u64>,
    unmapped: BTreeSet<usize>,
}

// SAFETY: the texture's memory address is only read; the handles are
// retained Metal objects.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl Drop for MetalTexture {
    fn drop(&mut self) {
        if let Ok(mut views) = self.views.write() {
            for (_, v) in views.drain() {
                if v.handle != 0 {
                    super::memory::bury(v.handle);
                }
            }
        }
        if self.handle != 0 {
            super::memory::bury(self.handle);
        }
    }
}

/// Textures by memory key and, for compressed ones, the format class: the
/// title reads one memory in block formats Metal makes no views between.
/// Sharded by 64 KiB base address so parallel heap-sync workers avoid
/// bouncing a single `RwLock` cache line.
const TEXTURE_SHARDS: usize = 64;
type TextureShardMap = HashMap<(MemoryKey, u64), Arc<MetalTexture>>;
static TEXTURES: [RwLock<Option<TextureShardMap>>; TEXTURE_SHARDS] = [const { RwLock::new(None) }; TEXTURE_SHARDS];
/// Secondary index from base memory address to `TEXTURES` keys for O(1) eviction.
static BY_MEMORY: Mutex<Option<HashMap<usize, Vec<(MemoryKey, u64)>>>> = Mutex::new(None);

#[inline]
fn texture_shard(memory: usize) -> &'static RwLock<Option<TextureShardMap>> {
    &TEXTURES[(memory >> 16) & (TEXTURE_SHARDS - 1)]
}

/// Evicts non-target `MetalTexture`s at `memory` from `TEXTURES` when no live
/// title `Resource` or placed texture remains at that address. Any live
/// descriptor heap slot or in-flight command buffer keeps its `Arc<MetalTexture>`
/// alive until overwritten or finished, and `Drop` defers Metal handle release
/// via `memory::bury`.
pub(crate) fn forget_at(memory: u64) {
    if EVICTED_WRITTEN_LEN.load(Ordering::Relaxed) > 0 {
        let mut ew = EVICTED_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(gone) = ew.as_mut().and_then(|m| m.remove(&(memory as usize))) {
            EVICTED_WRITTEN_LEN.fetch_sub(gone.len(), Ordering::Relaxed);
        }
    }
    let keys = {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.as_mut().and_then(|m| m.remove(&(memory as usize)))
    };
    let Some(keys) = keys else {
        return;
    };
    let mut kept = Vec::new();
    let mut evicted = Vec::new();
    {
        let mut map = texture_shard(memory as usize).write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            for k in keys {
                if m.get(&k).is_some_and(|t| t.target) {
                    kept.push(k);
                } else if let Some(t) = m.remove(&k) {
                    t.evicted.store(true, Ordering::Release);
                    evicted.push(t);
                }
            }
        }
    }
    if !kept.is_empty() {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory as usize).or_default().extend(kept);
    }
    drop(evicted);
}

/// Frames a GPU-written non-target texture must have gone unused before
/// [`evict_unused`] may evict it, and then only while the cache is over its
/// hard budget: what a copy, resolve or shader wrote exists only in the
/// Metal texture, and one made again is uploaded from title memory the GPU
/// never wrote.
const GPU_WRITTEN_AGE: u64 = 600;

/// `TEXTURES` keys by base memory address.
type KeysAt = HashMap<usize, Vec<(MemoryKey, u64)>>;

/// Most GPU-written texture keys remembered after eviction, to count those
/// made again (`debug_stats`).
const EVICTED_WRITTEN_MAX: usize = 4096;

/// GPU-written textures [`evict_unused`] evicted, and how many of their keys
/// were made again before their memory went.
static WRITTEN_EVICTED: AtomicU64 = AtomicU64::new(0);
static WRITTEN_REMADE: AtomicU64 = AtomicU64::new(0);
/// Keys of GPU-written textures [`evict_unused`] evicted, by base memory
/// address (forgotten in [`forget_at`]), and how many there are.
static EVICTED_WRITTEN: Mutex<Option<KeysAt>> = Mutex::new(None);
static EVICTED_WRITTEN_LEN: AtomicUsize = AtomicUsize::new(0);

/// `MACBOX_METAL_EVICT_GPU_WRITTEN=1`: evict GPU-written non-target textures
/// at the plain age, as before they were kept (for A/B runs).
fn evict_written_as_plain() -> bool {
    #[cfg(test)]
    if let Some(scope) = TEST_EVICT.with(|s| s.get()) {
        return scope.written_as_plain;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_METAL_EVICT_GPU_WRITTEN").ok().as_deref() == Some("1"))
}

/// A device test's [`evict_unused`] pass: its budgets, the memory it looks
/// at (other tests' textures are left alone), and whether GPU-written
/// textures go at the plain age.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct TestEvict {
    pub(crate) budget: Budget,
    pub(crate) memory: (usize, usize),
    pub(crate) written_as_plain: bool,
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_EVICT: std::cell::Cell<Option<TestEvict>> = const { std::cell::Cell::new(None) };
}

/// Texture-cache budgets of [`evict_unused`], in bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    pub(crate) unused_high: u64,
    pub(crate) unused_low: u64,
    pub(crate) total_high: u64,
    pub(crate) hard_high: u64,
}

impl Budget {
    /// Sized from both the emulated console's memory footprint and the host
    /// GPU's recommended working set: large enough to keep initial-load and
    /// active-area textures warm (0 load-time evictions), yet bounded so long
    /// movement sessions never push wired Metal residency into kernel memory
    /// pressure on top of wrapped title memory buffers.
    fn now() -> Budget {
        #[cfg(test)]
        if let Some(scope) = TEST_EVICT.with(|s| s.get()) {
            return scope.budget;
        }
        let ws = super::working_set();
        let console_ram: u64 = match crate::console::current() {
            crate::console::Console::SeriesX => 14 << 30,
            crate::console::Console::SeriesS => 8 << 30,
        };
        if ws > 0 {
            let uh = (console_ram / 4).min(ws / 8).clamp(1 << 30, 3 << 30);
            let th = (console_ram * 3 / 4).min(ws / 4).clamp(4 << 30, 10 << 30);
            let hh = th.saturating_add(2 << 30).min(ws * 3 / 8).max(th);
            Budget { unused_high: uh, unused_low: uh / 2, total_high: th, hard_high: hh }
        } else {
            let uh = (console_ram / 4).clamp(1 << 30, 3 << 30);
            let th = (console_ram * 3 / 4).clamp(4 << 30, 10 << 30);
            Budget { unused_high: uh, unused_low: uh / 2, total_high: th, hard_high: th.saturating_add(2 << 30) }
        }
    }
}

/// Non-target texture bytes in the cache: viewed by a live heap slot;
/// unused and plain (uploaded from title memory, so one made again holds
/// what it held); unused and GPU-written.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tally {
    pub(crate) live: u64,
    pub(crate) plain: u64,
    pub(crate) written: u64,
}

/// How an [`evict_unused`] pass evicts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pass {
    /// Frames a plain texture must have gone unused.
    pub(crate) min_age: u64,
    /// Plain unused bytes kept whatever the budget says.
    floor: u64,
    max_evict: usize,
}

impl Budget {
    fn plain_done(&self, live: u64, plain: u64, floor: u64) -> bool {
        plain <= floor || (plain <= self.unused_low && live + plain <= self.total_high)
    }

    /// Whether the cache needs a pass, and how it evicts. Plain textures are
    /// trimmed on plain bytes alone: GPU-written ones counted as kept would
    /// send plain ones (and their uploads) sooner. All count toward the hard
    /// budget, above which plain ones go first, all of them if need be, then
    /// GPU-written ones [`GPU_WRITTEN_AGE`] frames unused.
    pub(crate) fn pass(&self, t: &Tally) -> Option<Pass> {
        let over_hard = t.live + t.plain + t.written > self.hard_high;
        let floor = if t.live + t.plain > self.hard_high { 0 } else { (self.unused_low / 2).min(256 << 20) };
        let trim = !(t.plain <= floor || (t.plain <= self.unused_high && t.live + t.plain <= self.total_high));
        if !trim && !over_hard {
            return None;
        }
        let min_age = if over_hard || t.live + t.plain > self.total_high { 60 } else { 300 };
        // Spread normal LRU trimming across calls so releasing thousands of
        // cold Metal textures never stalls a gameplay frame; allow full drain
        // above hard_high.
        let max_evict = if over_hard { usize::MAX } else { 256 };
        Some(Pass { min_age, floor, max_evict })
    }

    /// The candidates `(last used, bytes, GPU-written)` a pass evicts, in
    /// order: plain ones unused `min_age` frames or more, least recently used
    /// first, while the plain unused bytes are over budget or the cache is
    /// over its hard budget; then, only while still over the hard budget,
    /// GPU-written ones unused [`GPU_WRITTEN_AGE`] frames or more.
    pub(crate) fn pick<K: Copy>(&self, frame: u64, t: &Tally, pass: &Pass, cands: &[(u64, u64, bool, K)]) -> Vec<K> {
        let mut plain: Vec<_> = cands.iter().filter(|c| !c.2 && frame.saturating_sub(c.0) >= pass.min_age).collect();
        let mut written: Vec<_> = cands.iter().filter(|c| c.2 && frame.saturating_sub(c.0) >= GPU_WRITTEN_AGE).collect();
        plain.sort_unstable_by_key(|c| c.0);
        written.sort_unstable_by_key(|c| c.0);
        let (mut rem_plain, mut rem_written) = (t.plain, t.written);
        let mut out = Vec::new();
        for c in plain {
            if out.len() >= pass.max_evict
                || (self.plain_done(t.live, rem_plain, pass.floor) && t.live + rem_plain + rem_written <= self.hard_high)
            {
                break;
            }
            rem_plain = rem_plain.saturating_sub(c.1);
            out.push(c.3);
        }
        for c in written {
            if out.len() >= pass.max_evict || t.live + rem_plain + rem_written <= self.hard_high {
                break;
            }
            rem_written = rem_written.saturating_sub(c.1);
            out.push(c.3);
        }
        out
    }
}

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, releasing their backing slots in `tex_heaps` back to Metal.
/// GPU-written ones stay until the cache is over its hard budget
/// ([`Budget::pick`]), unless another texture at their memory was used since
/// (the title placed something else there).
pub(crate) fn evict_unused(frame: u64) {
    let budget = Budget::now();
    #[cfg(test)]
    let scope = TEST_EVICT.with(|s| s.get()).map_or((0, usize::MAX), |s| s.memory);
    #[cfg(test)]
    let looked_at = |t: &MetalTexture| t.memory >= scope.0 && t.memory < scope.1;
    #[cfg(not(test))]
    let looked_at = |_: &MetalTexture| true;
    let as_plain = evict_written_as_plain();
    let kept_written = |t: &MetalTexture| !as_plain && (t.gpu_written.load(Ordering::Relaxed) || t.any_copied());
    // Unused GPU-written textures: key, memory, last used, bytes, and whether
    // another texture at their memory was used since.
    type IdleWritten = ((MemoryKey, u64), usize, u64, u64, bool);
    let mut idle_written: Vec<IdleWritten> = Vec::new();
    let mut tally = Tally::default();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        for (&k, t) in m {
            if t.target || !looked_at(t) {
                continue;
            }
            if t.live_slots.load(Ordering::Acquire) > 0 {
                tally.live += t.est_bytes;
            } else if kept_written(t) {
                idle_written.push((k, t.memory, t.last_used.load(Ordering::Relaxed), t.est_bytes, false));
            } else {
                tally.plain += t.est_bytes;
            }
        }
    }
    if !idle_written.is_empty() {
        // Newest use of each other key at those memories (targets included).
        let mems: std::collections::HashSet<usize> = idle_written.iter().map(|w| w.1).collect();
        let shards: BTreeSet<usize> = mems.iter().map(|&mem| (mem >> 16) & (TEXTURE_SHARDS - 1)).collect();
        type Used = ((MemoryKey, u64), u64);
        let mut at: HashMap<usize, Vec<Used>> = HashMap::new();
        for s in shards {
            let map = TEXTURES[s].read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            for (&k, t) in m {
                if mems.contains(&t.memory) {
                    at.entry(t.memory).or_default().push((k, t.last_used.load(Ordering::Relaxed)));
                }
            }
        }
        for w in &mut idle_written {
            w.4 = at.get(&w.1).is_some_and(|v| v.iter().any(|&(k, lu)| k != w.0 && lu > w.2));
            if w.4 {
                tally.plain += w.3;
            } else {
                tally.written += w.3;
            }
        }
    }
    let Some(pass) = budget.pass(&tally) else {
        return;
    };
    // Candidates: last used, bytes, kept as GPU-written, and (shard, key,
    // memory, whether a dead alias).
    type Cand = (u64, u64, bool, (usize, (MemoryKey, u64), usize, bool));
    let mut cands: Vec<Cand> = Vec::new();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        for (&k, t) in m {
            if t.target || kept_written(t) || !looked_at(t) || t.live_slots.load(Ordering::Acquire) > 0 {
                continue;
            }
            let lu = t.last_used.load(Ordering::Relaxed);
            if frame.saturating_sub(lu) >= pass.min_age {
                cands.push((lu, t.est_bytes, false, ((t.memory >> 16) & (TEXTURE_SHARDS - 1), k, t.memory, false)));
            }
        }
    }
    for &(k, mem, lu, bytes, dead) in &idle_written {
        cands.push((lu, bytes, !dead, ((mem >> 16) & (TEXTURE_SHARDS - 1), k, mem, dead)));
    }
    let mut to_evict = budget.pick(frame, &tally, &pass, &cands);
    if to_evict.is_empty() {
        return;
    }
    drop(cands);
    to_evict.sort_unstable_by_key(|&(s, _, _, _)| s);
    let mut evicted = Vec::new();
    let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
    let mut written_keys: Vec<(usize, (MemoryKey, u64))> = Vec::new();
    let mut i = 0;
    while i < to_evict.len() {
        let s = to_evict[i].0;
        let mut j = i + 1;
        while j < to_evict.len() && to_evict[j].0 == s {
            j += 1;
        }
        let mut map = TEXTURES[s].write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            for &(_, k, mem, dead) in &to_evict[i..j] {
                // Again under the lock: a texture bound or GPU-written since
                // it was picked is kept as such.
                let ok = m.get(&k).is_some_and(|t| {
                    let age = if kept_written(t) && !dead { GPU_WRITTEN_AGE } else { pass.min_age };
                    !t.target
                        && t.live_slots.load(Ordering::Acquire) == 0
                        && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= age
                });
                if ok && let Some(t) = m.remove(&k) {
                    t.evicted.store(true, Ordering::Release);
                    if t.gpu_written.load(Ordering::Relaxed) || t.any_copied() {
                        written_keys.push((mem, k));
                    }
                    by_remove.push((mem, k));
                    evicted.push(t);
                }
            }
        }
        i = j;
    }
    if !by_remove.is_empty() {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bm) = by.as_mut() {
            for (mem, k) in by_remove {
                if let Some(v) = bm.get_mut(&mem) {
                    v.retain(|x| *x != k);
                    if v.is_empty() {
                        bm.remove(&mem);
                    }
                }
            }
        }
    }
    if !written_keys.is_empty() {
        WRITTEN_EVICTED.fetch_add(written_keys.len() as u64, Ordering::Relaxed);
        let mut ew = EVICTED_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        let ew = ew.get_or_insert_with(HashMap::new);
        for (mem, k) in written_keys {
            if EVICTED_WRITTEN_LEN.load(Ordering::Relaxed) >= EVICTED_WRITTEN_MAX {
                break;
            }
            ew.entry(mem).or_default().push(k);
            EVICTED_WRITTEN_LEN.fetch_add(1, Ordering::Relaxed);
        }
    }
    drop(evicted);
}

/// Counts a texture made at `key` again after [`evict_unused`] evicted it
/// while GPU-written: what the GPU wrote into it is gone, and it is uploaded
/// from title memory instead.
fn note_made(memory: usize, key: &(MemoryKey, u64)) {
    if EVICTED_WRITTEN_LEN.load(Ordering::Relaxed) == 0 {
        return;
    }
    let found = {
        let mut ew = EVICTED_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = ew.as_mut() else { return };
        let Some(v) = m.get_mut(&memory) else { return };
        let Some(i) = v.iter().position(|x| x == key) else { return };
        v.swap_remove(i);
        if v.is_empty() {
            m.remove(&memory);
        }
        EVICTED_WRITTEN_LEN.fetch_sub(1, Ordering::Relaxed);
        true
    };
    if found {
        let n = WRITTEN_REMADE.fetch_add(1, Ordering::Relaxed);
        if n < 5 || n.is_power_of_two() {
            tracing::warn!(
                memory = format_args!("{memory:#x}"),
                remade = n + 1,
                "metal: a texture evicted while GPU-written was made again from title memory"
            );
        }
    }
}

/// Diagnostic breakdown of `TEXTURES` (called only when `MACBOX_METAL_STATS` is set).
pub(crate) fn debug_stats() -> String {
    let (mut t_cnt, mut t_b) = (0u64, 0u64);
    let (mut l_cnt, mut l_b) = (0u64, 0u64);
    let (mut u_cnt, mut u_b) = (0u64, 0u64);
    let (mut uw_cnt, mut uw_b) = (0u64, 0u64);
    // Textures a GPU copy wrote some subresources of, not all.
    let mut part_copied = 0u64;
    let (mut z_cnt, mut z_b) = (0u64, 0u64);
    let (mut mm_cnt, mut mm_full, mut mm_need) = (0u64, 0u64, 0u64);
    let (mut un_cnt, mut un_b) = (0u64, 0u64);
    let (mut uploaded_b, mut h0_b, mut unmap_b, mut zero_sub_b, mut unwrapped_z_b, mut trim_save_b) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut live_ranges: Vec<(usize, usize)> = Vec::new();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        for t in m.values() {
            if t.target {
                t_cnt += 1;
                t_b += t.est_bytes;
                continue;
            }
            part_copied += u64::from(t.any_copied() && !t.gpu_written.load(Ordering::Relaxed));
            let is_live = t.live_slots.load(Ordering::Relaxed) > 0;
            if is_live {
                l_cnt += 1;
                l_b += t.est_bytes;
                live_ranges.push((t.memory, t.memory.saturating_add(t.est_bytes as usize)));
            } else {
                u_cnt += 1;
                u_b += t.est_bytes;
                if t.gpu_written.load(Ordering::Relaxed) {
                    uw_cnt += 1;
                    uw_b += t.est_bytes;
                }
            }
            let tried = t.tried.load(Ordering::Relaxed);
            if !tried {
                un_cnt += 1;
                un_b += t.est_bytes;
            } else if let Ok(st) = t.state.try_lock() {
                if st.hashes.iter().all(|&h| h <= 1) {
                    z_cnt += 1;
                    z_b += t.est_bytes;
                }
                if is_live {
                    let mut first_active = u32::MAX;
                    let mips = t.mips.max(1);
                    for (sub, &(a, b)) in t.spans.iter().enumerate() {
                        let sz = b.saturating_sub(a) as u64;
                        let h = st.hashes.get(sub).copied().unwrap_or(0);
                        if h > 1 {
                            uploaded_b += sz;
                            first_active = first_active.min(sub as u32 % mips);
                        } else if h == 0 {
                            h0_b += sz;
                        } else if all_pages_unmapped(&st.unmapped, t.memory + a, t.memory + b) {
                            unmap_b += sz;
                        } else {
                            zero_sub_b += sz;
                            if super::memory::range_unwrapped(t.memory + a, t.memory + b) {
                                unwrapped_z_b += sz;
                            }
                        }
                    }
                    if first_active > 0 && first_active < mips {
                        let shift = (first_active * 2).min(30);
                        let need = (t.est_bytes >> shift).max(4096);
                        trim_save_b += t.est_bytes.saturating_sub(need);
                    }
                }
            }
            let mv = t.min_viewed_mip.load(Ordering::Relaxed);
            if mv > 0 && mv < u8::MAX && u32::from(mv) < t.mips {
                mm_cnt += 1;
                mm_full += t.est_bytes;
                let shift = (u32::from(mv) * 2).min(30);
                mm_need += (t.est_bytes >> shift).max(4096);
            }
        }
    }
    live_ranges.sort_unstable_by_key(|&(s, _)| s);
    let (mut uniq_b, mut cur_s, mut cur_e) = (0u64, 0usize, 0usize);
    for (s, e) in live_ranges {
        if s > cur_e {
            uniq_b += (cur_e - cur_s) as u64;
            cur_s = s;
            cur_e = e;
        } else {
            cur_e = cur_e.max(e);
        }
    }
    uniq_b += (cur_e - cur_s) as u64;
    let remade = REMADE.lock().unwrap_or_else(|e| e.into_inner()).len();
    format!(
        "tex_target={t_cnt}({}M) tex_live={l_cnt}({}M uniq={}M up={}M h0={}M unmap={}M zsub={}M(unwrapped={}M) trim_save={}M) tex_unused={u_cnt}({}M gpu_written={uw_cnt}({}M) evicted={} remade={}) tex_untried={un_cnt}({}M) tex_zero={z_cnt}({}M) tex_minmip={mm_cnt}({}M->{}M) remade={remade} copied_levels={part_copied}(uploads={}) unmapped_pages_kept={}",
        t_b >> 20, l_b >> 20, uniq_b >> 20, uploaded_b >> 20, h0_b >> 20, unmap_b >> 20, zero_sub_b >> 20, unwrapped_z_b >> 20, trim_save_b >> 20, u_b >> 20, uw_b >> 20, WRITTEN_EVICTED.load(Ordering::Relaxed), WRITTEN_REMADE.load(Ordering::Relaxed), un_b >> 20, z_b >> 20, mm_full >> 20, mm_need >> 20,
        COPIED_LEVEL_UPLOADS.load(Ordering::Relaxed), UNMAPPED_PAGES_KEPT.load(Ordering::Relaxed)
    )
}
/// Compact entry in [`VIEWED`] carrying a cached copy of `tracked_bit` so
/// `refresh_viewed` checks `crate::watch::clean_bit` on clean textures without
/// chasing 30,000+ heap `Arc<MetalTexture>` pointers every frame.
struct ViewedEntry {
    tex: Arc<MetalTexture>,
    bit: AtomicU32,
}

/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<ViewedEntry>> = RwLock::new(Vec::new());
/// Newly bound CPU-fed textures that have not been uploaded yet, so a mid-frame
/// `sync_heaps` uploads them before the submission that first references them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Uploads from title memory into textures a GPU copy wrote other
/// subresources of ([`MetalTexture::gpu_wrote_sub`]): levels the
/// whole-texture rule (`MACBOX_COPIED_LEVELS=0`) leaves as they were.
static COPIED_LEVEL_UPLOADS: AtomicU64 = AtomicU64::new(0);

/// Pages found unmapped whose uploaded texels were kept ([`UNMAPPED_PAGE`]).
static UNMAPPED_PAGES_KEPT: AtomicU64 = AtomicU64::new(0);

/// Whether newly bound CPU-fed textures are waiting for their first upload.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

/// Records that an SRV (or copy/default view, `level = 0`) views mip `level`
/// and coarser on `t`. If a texture viewed before gains a finer viewed mip,
/// queues it for immediate upload before the next submission, also one not
/// uploaded yet: its first upload may be running and have passed this mip over.
pub(crate) fn note_viewed_mip(t: &Arc<MetalTexture>, level: u32) {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let lvl = level.min(255) as u8;
    if t.min_viewed_mip.load(Ordering::Relaxed) <= lvl {
        return;
    }
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if prev != u8::MAX && lvl < prev {
        t.needs_mip_upload.store(true, Ordering::Release);
        t.checked.store(u64::MAX, Ordering::Relaxed);
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed). A copy never uploaded, or whose memory
/// was written or went unwatched since its upload (while no slot viewed it,
/// the frame's first pass passed it over), is uploaded before the next
/// submission. Whether the slot waits for an upload ([`queue_upload`]).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) -> bool {
    if t.target {
        return false;
    }
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    t.live_slots.fetch_add(1, Ordering::Relaxed);
    if !t.listed.load(Ordering::Relaxed) && !t.listed.swap(true, Ordering::Relaxed) {
        VIEWED
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(ViewedEntry { tex: t.clone(), bit: AtomicU32::new(u32::MAX) });
    }
    queue_upload(t)
}

/// Queues the upload of a CPU-fed copy never uploaded, or whose memory was
/// written or went unwatched since, for before the next submission. Whether
/// a slot viewing it now waits for an upload: that one, or that of mips a
/// view newly takes ([`note_viewed_mip`]).
pub(crate) fn queue_upload(t: &Arc<MetalTexture>) -> bool {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return false;
    }
    let tried = t.tried.load(Ordering::Relaxed);
    let stale = tried
        && match t.tracked_state.load(Ordering::Acquire) {
            0 => true,
            1 => {
                let bit = t.tracked_bit.load(Ordering::Relaxed);
                bit == u32::MAX || !crate::watch::clean_bit(Some(bit))
            }
            _ => false,
        };
    if stale {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    if stale || !tried {
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
    stale || !tried || t.needs_mip_upload.load(Ordering::Acquire)
}

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    if !t.target {
        let f = crate::frame::current();
        if t.last_used.load(Ordering::Relaxed) != f {
            t.last_used.store(f, Ordering::Relaxed);
        }
        t.live_slots.fetch_sub(1, Ordering::Relaxed);
    }
}

struct UploadCmd {
    buf: Handle,
    offset: u64,
    row: u64,
    image: u64,
    tex: Handle,
    mip: u32,
    slice: u32,
    origin: [u32; 3],
    size: [u32; 3],
}

/// Dirty pages/checksum taken for one texture in Phase 1 before parallel detiling.
struct DirtyWork {
    tex: Arc<MetalTexture>,
    tracked: bool,
    tried: bool,
    copy: Vec<(usize, usize)>,
    zero: Vec<(usize, usize)>,
    sum: u64,
}

/// Viewed textures of untracked memory whose checksum is taken in one
/// frame, in turn.
const CHECKS_PER_FRAME: usize = 64;
static NEXT_CHECK: AtomicU64 = AtomicU64::new(0);

static UP_SCAN_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETACH_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETACH_N: AtomicU64 = AtomicU64::new(0);
static UP_TRACK_NS: AtomicU64 = AtomicU64::new(0);
static UP_TRACK_N: AtomicU64 = AtomicU64::new(0);
static UP_TAKE_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETILE_NS: AtomicU64 = AtomicU64::new(0);
static UP_WORK_N: AtomicU64 = AtomicU64::new(0);
static UP_FALSE_DIRTY_N: AtomicU64 = AtomicU64::new(0);
static UP_UNTRACKED_N: AtomicU64 = AtomicU64::new(0);
static UP_CMDS_N: AtomicU64 = AtomicU64::new(0);
static UP_BYTES_N: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_upload_stats(frames: f64) -> String {
    let f = frames.max(1.0);
    let scan = UP_SCAN_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detach = UP_DETACH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detach_n = UP_DETACH_N.swap(0, Ordering::Relaxed) as f64 / f;
    let track = UP_TRACK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let track_n = UP_TRACK_N.swap(0, Ordering::Relaxed) as f64 / f;
    let take = UP_TAKE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detile = UP_DETILE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let work_n = UP_WORK_N.swap(0, Ordering::Relaxed) as f64 / f;
    let false_n = UP_FALSE_DIRTY_N.swap(0, Ordering::Relaxed) as f64 / f;
    let untrk_n = UP_UNTRACKED_N.swap(0, Ordering::Relaxed) as f64 / f;
    let cmds = UP_CMDS_N.swap(0, Ordering::Relaxed) as f64 / f;
    let kib = UP_BYTES_N.swap(0, Ordering::Relaxed) as f64 / 1024.0 / f;
    format!(
        "scan={scan:.2}ms detach={detach:.2}ms({detach_n:.1}) track={track:.2}ms({track_n:.1}) take={take:.2}ms detile={detile:.2}ms work={work_n:.1}(false={false_n:.1} untrk={untrk_n:.1}) cmds={cmds:.1}({kib:.0}KiB)"
    )
}

/// Records into `stream` the uploads viewed textures need in frame `frame`:
/// every currently-bound texture never tried, every one the write watch saw
/// written, and of the rest (untracked memory) the next [`CHECKS_PER_FRAME`]
/// in turn whose checksum changed; the staging memory to keep until the GPU
/// has run it.
/// Phase 1 (single-threaded): attach trackers and take dirty pages in one
/// batched `Tracked::take_many` hold so hundreds of dirty
/// textures sharing pages do not contend on `GUARDS` one by one.
fn take_dirty_batch(frame: u64, todo: Vec<Arc<MetalTexture>>, timed: bool, record_stats: bool) -> Vec<DirtyWork> {
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    if todo.len() >= 2 {
        struct PendingTracked {
            tex: Arc<MetalTexture>,
            memory: usize,
            len: usize,
            tried: bool,
            mip_needed: bool,
        }
        let mut pending: Vec<PendingTracked> = Vec::with_capacity(todo.len());
        let t_trk = (timed && record_stats).then(std::time::Instant::now);
        // Filter eligible textures and batch-attach write-watch trackers for all
        // newly-seen ones (`tracked_state == 0`) in one `GUARDS.write()` hold.
        let mut eligible: Vec<(Arc<MetalTexture>, usize, usize, bool, bool)> = Vec::with_capacity(todo.len());
        let mut need_track_idx: Vec<usize> = Vec::new();
        for t in todo {
            if t.target || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let prev_frame = t.checked.swap(frame, Ordering::Relaxed);
            if prev_frame == frame {
                continue;
            }
            let Some(layout) = t.layout.as_ref() else { continue };
            let (memory, len) = (t.memory, layout.size as usize);
            if len == 0 {
                continue;
            }
            let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { t.depth_or_layers };
            let mips = t.mips.min(layout.mips.len() as u32);
            if slices.saturating_mul(mips) == 0 {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed);
            let mip_needed = t.needs_mip_upload.swap(false, Ordering::AcqRel);
            if t.tracked_state.load(Ordering::Acquire) == 0 {
                need_track_idx.push(eligible.len());
            }
            eligible.push((t, memory, len, tried, mip_needed));
        }
        if need_track_idx.len() >= 2 {
            let reqs: Vec<(usize, usize, bool)> = need_track_idx
                .iter()
                .map(|&idx| (eligible[idx].1, eligible[idx].2, true))
                .collect();
            let made_list = crate::watch::track_many(&reqs);
            let mut surplus: Vec<crate::watch::Tracked> = Vec::new();
            let mut attached = 0u64;
            for (idx, made) in need_track_idx.into_iter().zip(made_list) {
                let (ref t, memory, len, _, _) = eligible[idx];
                let end = memory + len;
                let made = match made {
                    Some(tr) if tr.untracked(memory, end).is_empty() => Some(tr),
                    Some(tr) => {
                        surplus.push(tr);
                        None
                    }
                    None => None,
                };
                let mut g = t.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if t.tracked_state.load(Ordering::Relaxed) != 0 {
                    drop(g);
                    if let Some(tr) = made {
                        surplus.push(tr);
                    }
                    continue;
                }
                match made {
                    Some(tr) => {
                        t.tracked_bit.store(tr.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                        *g = Some(tr);
                        t.tracked_state.store(1, Ordering::Release);
                        attached += 1;
                    }
                    None => {
                        t.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                        t.tracked_state.store(2, Ordering::Release);
                    }
                }
            }
            if !surplus.is_empty() {
                crate::watch::Tracked::drop_many(surplus);
            }
            if timed && record_stats && attached > 0 {
                UP_TRACK_N.fetch_add(attached, Ordering::Relaxed);
            }
        }
        for (t, memory, len, tried, mip_needed) in eligible {
            let was_unattached = t.tracked_state.load(Ordering::Relaxed) == 0;
            if t.ensure_tracked() {
                if timed && record_stats && was_unattached {
                    UP_TRACK_N.fetch_add(1, Ordering::Relaxed);
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                pending.push(PendingTracked { tex: t, memory, len, tried, mip_needed });
            } else {
                let sum = sampled_sum(memory, len);
                if tried && t.holds(sum, mip_needed) {
                    continue;
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                work.push(DirtyWork { tex: t, tracked: false, tried, copy: Vec::new(), zero: Vec::new(), sum });
            }
        }
        if let Some(t0) = t_trk {
            UP_TRACK_NS.fetch_add(crate::gpu_gaps::note(Stage::Take, t0), Ordering::Relaxed);
        }
        let t_take = (timed && record_stats).then(std::time::Instant::now);
        if !pending.is_empty() {
            let mut active: Vec<(usize, std::sync::MutexGuard<'_, Option<crate::watch::Tracked>>)> =
                Vec::with_capacity(pending.len());
            for (idx, item) in pending.iter().enumerate() {
                let g = item.tex.tracked.lock().unwrap_or_else(|e| e.into_inner());
                let keep = match g.as_ref() {
                    Some(tr) => !(item.tried && !item.mip_needed && tr.clean()),
                    None => false,
                };
                if keep {
                    active.push((idx, g));
                } else {
                    drop(g);
                    item.tex.uploading.store(false, Ordering::Release);
                }
            }
            let taken = if !active.is_empty() {
                let reqs: Vec<(&crate::watch::Tracked, usize, usize)> = active
                    .iter()
                    .map(|(idx, g)| {
                        let item = &pending[*idx];
                        (g.as_ref().unwrap(), item.memory, item.memory + item.len)
                    })
                    .collect();
                crate::watch::Tracked::take_many(&reqs)
            } else {
                Vec::new()
            };
            let active_indices: Vec<usize> = active.into_iter().map(|(idx, _)| idx).collect();
            let mut slots: Vec<Option<PendingTracked>> = pending.into_iter().map(Some).collect();
            for (idx, (copy, zero)) in active_indices.into_iter().zip(taken) {
                let item = slots[idx].take().unwrap();
                if item.tried && !item.mip_needed && copy.is_empty() && zero.is_empty() {
                    item.tex.uploading.store(false, Ordering::Release);
                    continue;
                }
                work.push(DirtyWork { tex: item.tex, tracked: true, tried: item.tried, copy, zero, sum: 0 });
            }
        }
        if let Some(t0) = t_take {
            UP_TAKE_NS.fetch_add(crate::gpu_gaps::note(Stage::Take, t0), Ordering::Relaxed);
        }
    } else {
        let t_take = (timed && record_stats).then(std::time::Instant::now);
        for t in todo {
            if let Some(dw) = t.take_dirty(frame) {
                work.push(dw);
            }
        }
        if let Some(t0) = t_take {
            UP_TAKE_NS.fetch_add(crate::gpu_gaps::note(Stage::Take, t0), Ordering::Relaxed);
        }
    }
    work
}

/// Copies bound again mid-frame while their memory may have changed since
/// their upload, since the last [`take_stale_binds`].
static STALE_BINDS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_stale_binds() -> u64 {
    STALE_BINDS.swap(0, Ordering::Relaxed)
}

/// Uploads what changed of the CPU-fed textures mid-frame `sync_heaps` bound
/// and queued ([`add_slot`]).
pub(crate) fn refresh_untried(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    if !HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        return Vec::new();
    }
    let todo: Vec<Arc<MetalTexture>> = {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    let filtered: Vec<Arc<MetalTexture>> = todo.into_iter().filter(|t| !t.gpu_written.load(Ordering::Relaxed)).collect();
    let stale = filtered
        .iter()
        .filter(|t| t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire))
        .count();
    STALE_BINDS.fetch_add(stale as u64, Ordering::Relaxed);
    if filtered.is_empty() {
        return Vec::new();
    }
    let work = take_dirty_batch(frame, filtered, false, false);
    if work.is_empty() {
        return Vec::new();
    }
    let seeds = seeds(&work, frame);
    let mut stagings = if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, dw) in work.iter().enumerate() {
            buckets[i % workers].push(dw);
        }
        let results = crate::prep_cut::share(workers, workers, |i| {
            let mut cmds = Vec::new();
            let mut batch = StagingBatch::default();
            crate::watch::with_metal_physical_guard(|phys_map| {
                for dw in &buckets[i] {
                    dw.tex.detile_dirty_with_map(dw, &mut cmds, &mut batch, Some(phys_map));
                }
            });
            (cmds, batch.finish())
        });
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        for dw in &work {
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    };
    start_from_twins(seeds, stream, &mut stagings);
    stagings
}

pub(crate) fn refresh_viewed(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    let timed = super::queue::stats_timing_on();
    // Drain newly-bound / mip-upgraded textures directly into `out` so fast
    // read-only `VIEWED` scans never miss an `UNTRIED` / `needs_mip_upload` update.
    let mut initial_untried: Vec<Arc<MetalTexture>> = if HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    } else {
        Vec::new()
    };
    let t_scan = timed.then(std::time::Instant::now);
    let sweep_dead = frame.is_multiple_of(8);
    let (todo, to_detach): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = if sweep_dead {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && initial_untried.is_empty() {
            return Vec::new();
        }
        let mut out = std::mem::take(&mut initial_untried);
        let mut detach = Vec::new();
        let mut untracked_indices = Vec::new();
        // Keep trackers attached briefly after `live_slots` hits 0 so textures
        // cycling in and out of the descriptor heap across adjacent frames do
        // not thrash `VirtualProtect` syscalls and `VIEWED.write` locks.
        const DETACH_AGE: u64 = 30;
        let mut i = 0usize;
        while i < viewed.len() {
            let gpu_w = viewed[i].tex.gpu_written.load(Ordering::Relaxed);
            let live = viewed[i].tex.live_slots.load(Ordering::Relaxed);
            let dead = gpu_w
                || (live == 0 && frame.saturating_sub(viewed[i].tex.last_used.load(Ordering::Relaxed)) >= DETACH_AGE);
            if dead {
                let entry = viewed.swap_remove(i);
                let t = entry.tex;
                t.listed.store(false, Ordering::Release);
                // Re-check in case `add_slot` raced before `listed` cleared.
                if t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    if !t.listed.swap(true, Ordering::AcqRel) {
                        viewed.push(ViewedEntry { tex: t, bit: AtomicU32::new(u32::MAX) });
                    }
                } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                    detach.push(t);
                }
                continue;
            }
            if live == 0 {
                i += 1;
                continue;
            }
            let e = &viewed[i];
            let t = &e.tex;
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != u32::MAX && e.bit.load(Ordering::Relaxed) != bit {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
            i += 1;
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            let n = CHECKS_PER_FRAME.min(untracked_indices.len());
            if timed {
                UP_UNTRACKED_N.fetch_add(n as u64, Ordering::Relaxed);
            }
            for k in 0..n {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, detach)
    } else {
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && initial_untried.is_empty() {
            return Vec::new();
        }
        let mut out = std::mem::take(&mut initial_untried);
        let mut untracked_indices = Vec::new();
        for (i, e) in viewed.iter().enumerate() {
            let b = e.bit.load(Ordering::Relaxed);
            if b != u32::MAX {
                if crate::watch::clean_bit(Some(b)) {
                    continue;
                }
                let t = &e.tex;
                if t.live_slots.load(Ordering::Relaxed) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    out.push(t.clone());
                }
                continue;
            }
            let t = &e.tex;
            if t.live_slots.load(Ordering::Relaxed) == 0 || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != u32::MAX {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            let n = CHECKS_PER_FRAME.min(untracked_indices.len());
            if timed {
                UP_UNTRACKED_N.fetch_add(n as u64, Ordering::Relaxed);
            }
            for k in 0..n {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, Vec::new())
    };
    if let Some(t0) = t_scan {
        UP_SCAN_NS.fetch_add(crate::gpu_gaps::note(Stage::Take, t0), Ordering::Relaxed);
    }
    // Drop write-watch trackers for textures no longer viewed or now GPU-written
    // in one batched `GUARDS` hold outside all descriptor/VIEWED locks.
    if !to_detach.is_empty() {
        if timed {
            UP_DETACH_N.fetch_add(to_detach.len() as u64, Ordering::Relaxed);
        }
        let t_det = timed.then(std::time::Instant::now);
        let trackers: Vec<crate::watch::Tracked> = to_detach.iter().filter_map(|t| t.take_tracked()).collect();
        crate::watch::Tracked::drop_many(trackers);
        if let Some(t0) = t_det {
            UP_DETACH_NS.fetch_add(crate::gpu_gaps::note(Stage::Take, t0), Ordering::Relaxed);
        }
    }
    for t in &todo {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    let work = take_dirty_batch(frame, todo, timed, true);
    if timed && !work.is_empty() {
        UP_WORK_N.fetch_add(work.len() as u64, Ordering::Relaxed);
    }
    // Phase 2 (parallel): read memory, hash/detile dirty subresources/rows with
    // zero `watch` locks held.
    let t_detile = timed.then(std::time::Instant::now);
    let seeds = seeds(&work, frame);
    let mut out = if work.is_empty() {
        Vec::new()
    } else if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        // LPT greedy bin-packing by estimated dirty bytes so large new streams
        // and multi-page updates balance evenly across workers (instead of
        // letting large false-dirty textures skew bucket loads).
        let mut order: Vec<(usize, u64)> = work
            .iter()
            .enumerate()
            .map(|(i, dw)| {
                let w = if dw.tried && dw.tracked {
                    dw.copy
                        .iter()
                        .map(|&(a, b)| b.saturating_sub(a) as u64)
                        .sum::<u64>()
                        .max(4096)
                } else {
                    dw.tex.est_bytes.max(4096)
                };
                (i, w)
            })
            .collect();
        order.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        let mut loads = vec![0u64; workers];
        for (idx, weight) in order {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &l)| l)
                .map_or(0, |(b, _)| b);
            buckets[best].push(&work[idx]);
            loads[best] = loads[best].saturating_add(weight);
        }
        let results = crate::prep_cut::share(workers, workers, |i| {
            let mut cmds = Vec::new();
            let mut batch = StagingBatch::default();
            let mut false_dirty = 0u64;
            crate::watch::with_metal_physical_guard(|phys_map| {
                for dw in &buckets[i] {
                    let before = cmds.len();
                    dw.tex.detile_dirty_with_map(dw, &mut cmds, &mut batch, Some(phys_map));
                    if cmds.len() == before {
                        false_dirty += 1;
                    }
                }
            });
            (cmds, batch.finish(), false_dirty)
        });
        let mut stagings = Vec::new();
        for (cmds, staging, false_dirty) in results {
            if timed {
                UP_FALSE_DIRTY_N.fetch_add(false_dirty, Ordering::Relaxed);
                UP_CMDS_N.fetch_add(cmds.len() as u64, Ordering::Relaxed);
                let b: u64 = cmds.iter().map(|c| c.image * u64::from(c.size[2].max(1))).sum();
                UP_BYTES_N.fetch_add(b, Ordering::Relaxed);
            }
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        let mut false_dirty = 0u64;
        for dw in &work {
            let before = cmds.len();
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
            if cmds.len() == before {
                false_dirty += 1;
            }
        }
        if timed {
            UP_FALSE_DIRTY_N.fetch_add(false_dirty, Ordering::Relaxed);
            UP_CMDS_N.fetch_add(cmds.len() as u64, Ordering::Relaxed);
            let b: u64 = cmds.iter().map(|c| c.image * u64::from(c.size[2].max(1))).sum();
            UP_BYTES_N.fetch_add(b, Ordering::Relaxed);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    };
    if let Some(t0) = t_detile {
        UP_DETILE_NS.fetch_add(crate::gpu_gaps::note(Stage::Detile, t0), Ordering::Relaxed);
    }
    start_from_twins(seeds, stream, &mut out);
    out
}

#[cfg(test)]
static TEST_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_DETILE_FAILS: AtomicU64 = AtomicU64::new(0);

/// The Metal pixel format a texture of `desc` is made in: its host format's,
/// with a depth target's typeless family as Metal's depth format.
fn pixel(desc: &ResourceDesc) -> u64 {
    let host = crate::resource::pc_format(desc.format);
    if desc.flags & DEPTH_FLAG != 0 {
        return match host {
            39..=41 => mtl::DEPTH32_FLOAT,
            53 | 55 | 56 => mtl::DEPTH16_UNORM,
            19..=22 | 44..=47 => mtl::DEPTH32_FLOAT_STENCIL8,
            f => format::pixel(f),
        };
    }
    // B5G5R5A1 and B4G4R4A4 cannot be render targets or shader writes here.
    // A target of either is RGBA8, the same stand-in `target_format` gives
    // the pipeline, so a compute store into it is not dropped.
    if desc.flags & (RENDER_TARGET | UNORDERED) != 0 {
        let stood = crate::resource::target_format(host);
        if stood != host {
            return format::pixel(stood);
        }
    }
    format::pixel(host)
}

/// The Metal texture for title texture `resource`, made on first use.
pub(crate) fn texture(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc)
}

/// The Metal texture for title texture `resource` if it is made, without
/// making it or marking it used.
pub(crate) fn existing(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let memory = memory as usize;
    let class = match pixel(&desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, &desc)?, class);
    let map = texture_shard(memory).read().unwrap_or_else(|e| e.into_inner());
    map.as_ref().and_then(|m| m.get(&key)).cloned()
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let own = texture_of(memory as usize, &desc)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi == 0 || wanted == mtl::INVALID || format::view_compatible(own.format, wanted) {
        return Some(own);
    }
    desc.format = dxgi;
    texture_of(memory as usize, &desc)
}

fn texture_of(memory: usize, desc: &ResourceDesc) -> Option<Arc<MetalTexture>> {
    let class = match pixel(desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, desc)?, class);
    let needed = usage_for(desc);
    let shard = texture_shard(memory);
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.as_ref().and_then(|m| m.get(&key))
            && needed & !t.usage == 0
        {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let mut more = 0;
    if let Some(t) = map.get(&key) {
        // Resources at the same memory share its texture, but Metal fixes
        // a texture's usage when it is made: a resource rendering into it
        // or writing it in shaders where an earlier one did not needs one
        // made with that usage too (rendering into one without faulted the
        // GPU). Its contents are the title's to set first, as for any
        // resource placed over others' memory.
        if needed & !t.usage == 0 {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
        more = t.usage;
    }
    let t = Arc::new(make(memory, desc, more)?);
    let inserted_new = map.insert(key, t.clone());
    if let Some(old) = inserted_new {
        old.evicted.store(true, Ordering::Release);
        static LOG_REMAKE: AtomicU64 = AtomicU64::new(0);
        if LOG_REMAKE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(
                memory = format_args!("{memory:#x}"),
                old_format = old.format,
                new_format = t.format,
                w = t.width,
                h = t.height,
                d = t.depth_or_layers,
                old_samples = old.samples,
                new_samples = t.samples,
                old_usage = old.usage,
                new_usage = t.usage,
                flags = desc.flags,
                "metal: texture remade"
            );
        }
        // Target heap slots do not hold `Arc<MetalTexture>`, so keep remade
        // targets alive; non-target textures are already pinned per slot in
        // `MetalHeap::slot_locks` and can be dropped safely.
        if old.target {
            REMADE.lock().unwrap_or_else(|e| e.into_inner()).push(old);
        }
    } else if !t.target {
        note_made(memory, &key);
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory).or_default().push(key);
    }
    Some(t)
}

/// Textures replaced by one with more usage (heap slots may still name them).
static REMADE: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// `MTLTextureUsage` for a resource: shader read and pixel-format views,
/// render target for render targets and depth, shader write for unordered
/// access.
fn usage_for(desc: &ResourceDesc) -> u64 {
    let raw = pixel(desc);
    let writable = format::shader_writable(raw) || (raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1);
    1 | 0x10
        | if desc.flags & (RENDER_TARGET | DEPTH_FLAG) != 0 { 4 } else { 0 }
        | if desc.flags & UNORDERED != 0 && writable { 2 } else { 0 }
}

/// A texture for `desc` at `memory`, with `more` usage than it needs.
fn make(memory: usize, desc: &ResourceDesc, more: u64) -> Option<MetalTexture> {
    let m = super::metal()?;
    let raw_format = pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    // Apple GPUs do not allow `MTLTextureUsageShaderWrite` on RGB9E5Float,
    // so titles alias RGB9E5 textures as R32_UINT UAVs. Allocate single-sample
    // RGB9E5 textures as R32_UINT upfront so UAVs work without remaking the
    // backing texture; SRVs view them as RGB9E5Float.
    let format = if raw_format == mtl::RGB9E5_FLOAT && samples == 1 { mtl::R32_UINT } else { raw_format };
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    // Apple's Metal Shader Converter lowers DXIL Texture1D / Texture1DArray to
    // texture2d / texture2d_array (matching D3DMetal), and Apple GPUs silently
    // return zeros when reading MTLTextureType1D / 1DArray through a 2D view.
    // Back 1D textures with 2D / 2DArray of height 1 (which also supports mips
    // > 1 and shader writes).
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if samples > 1 && layers > 1 => kind::TWO_MULTISAMPLE_ARRAY,
        TEXTURE_2D if samples > 1 => kind::TWO_MULTISAMPLE,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    // Shader read, pixel-format views; render target; shader write.
    // Give single-sample render/UAV/RGB9E5 textures `MTLTextureUsageShaderWrite`
    // upfront so aliased UAVs never force a remake, while leaving depth/stencil
    // and read-only sampled textures without ShaderWrite so Apple Silicon keeps
    // lossless compression (and never requests invalid depth ShaderWrite).
    // With `MACBOX_METAL_RT_COMPRESS=1`, omit speculative ShaderWrite on pure
    // render targets (keeping it for UNORDERED and RGB9E5) so Apple7-9 GPUs
    // retain lossless TBDR render-target compression.
    let rt_compress = {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("MACBOX_METAL_RT_COMPRESS").ok().as_deref() == Some("1"))
    };
    let target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 || more & 4 != 0;
    let upfront_write = if samples == 1
        && ((!rt_compress && target) || desc.flags & UNORDERED != 0 || raw_format == mtl::RGB9E5_FLOAT)
        && format::shader_writable(format)
    {
        2
    } else {
        0
    };
    // The atomic usage of a texture this one replaces (`more`) is decided
    // again: another format may not take it.
    let mut usage = usage_for(desc) | (more & !SHADER_ATOMIC) | upfront_write;
    if !format::shader_writable(format) {
        usage &= !2;
    }
    // Never in `usage_for`: `texture_of` would remake an aliased texture
    // over it, losing what the GPU wrote.
    let atomics = [atomic_usage_on(), crate::mac_switches::native_image_minmax()];
    usage |= atomic_usage(atomics, format, raw_format, samples, usage);
    let layout = if target { None } else { crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone()) };
    let mips = crate::resource::mip_count(desc);
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { layers };
    let spans = layout.as_ref().map(|l| subresource_spans(l, slices, mips)).unwrap_or_default();
    let est_bytes = spans
        .iter()
        .map(|&(_, e)| e as u64)
        .max()
        .unwrap_or_else(|| {
            desc.width
                .saturating_mul(u64::from(desc.height.max(1)))
                .saturating_mul(u64::from(depth))
                .saturating_mul(u64::from(layers))
                .saturating_mul(u64::from(samples))
                .saturating_mul(4)
        })
        .max(4096);
    let made = m.texture(TextureArgs {
        kind,
        format,
        width: desc.width,
        height: u64::from(desc.height.max(1)),
        depth: u64::from(depth),
        layers: u64::from(layers),
        levels: u64::from(mips),
        samples: u64::from(samples),
        usage,
        // Private: the GPU's memory only; uploads come by blit.
        storage: 2,
        ..Default::default()
    })?;
    let copied = layout.as_ref().map_or(0, |l| {
        let slices = if l.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { layers.max(1) };
        (slices as usize).saturating_mul(mips.min(l.mips.len() as u32) as usize)
    });
    let copied = (0..copied.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width: desc.width as u32,
        height: desc.height.max(1),
        depth_or_layers: if desc.dimension == TEXTURE_3D { depth } else { layers },
        mips,
        samples,
        target,
        gpu_written: AtomicBool::new(target),
        copied,
        usage,
        memory,
        layout,
        spans,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        needs_mip_upload: AtomicBool::new(false),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        uploading: AtomicBool::new(false),
        listed: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        est_bytes,
        views: RwLock::new(HashMap::new()),
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        evicted: AtomicBool::new(false),
    })
}

impl MetalTexture {
    #[inline]
    pub(crate) fn is_evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn touch(&self, frame: u64) {
        if self.last_used.load(Ordering::Relaxed) != frame {
            self.last_used.store(frame, Ordering::Relaxed);
        }
    }
}

/// Marks `t` as GPU-written when an unordered-access view is created for it.
pub(crate) fn note_unordered(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
}

/// Says (a few times) that `t`, viewed for shader writes in `format`, may
/// take Metal's own 64-bit atomics though it was made as another 64-bit
/// format, or before the title used that one here, so without the usage
/// Metal asks for ([`atomic_usage`]). They are exact there too on the one
/// GPU tested (`metal::tests::wide_atomics`, an M5 Max).
pub(crate) fn note_atomic_view(t: &MetalTexture, format: u64) {
    if format != mtl::RG32_UINT || t.usage & SHADER_ATOMIC != 0 || !crate::mac_switches::native_image_minmax() {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::info!(made_as = t.format, console = t.console_format, w = t.width, h = t.height, samples = t.samples,
            "metal: an R32G32_UINT unordered view of a texture without the atomic usage");
    }
}

/// Marks `t` as GPU-written when a render pass targets it.
pub(crate) fn note_target(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
}

impl MetalTexture {
    /// The GPU wrote it (a target, a copy's destination, a shader's writes):
    /// never uploaded from title memory again.
    pub(crate) fn is_gpu_written(&self) -> bool {
        self.gpu_written.load(Ordering::Relaxed)
    }

    /// An upload from title memory was tried, or the GPU wrote it.
    pub(crate) fn was_tried(&self) -> bool {
        self.tried.load(Ordering::Relaxed)
    }
}

/// Levels copied into twins ([`twins`]) by copies, levels a twin made later
/// was started from, and copies between block formats Metal views apart.
static TWIN_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Counts `n` for [`TWIN_COUNTS`] entry `which`.
pub(crate) fn count_twin(which: usize, n: u64) {
    TWIN_COUNTS[which].fetch_add(n, Ordering::Relaxed);
}

/// [`TWIN_COUNTS`] since the last call (for the frame summary).
pub(crate) fn take_twin_counts() -> [u64; 3] {
    TWIN_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// The other textures at `t`'s memory that hold some of its levels at the
/// same console bytes (`crate::copy_twins`), with those levels: another
/// block format Metal makes no view of `t` in, or another level count.
/// Not evicted, not targets (their contents are the GPU's), of the same
/// kind, size, slices and samples. None while `MACBOX_METAL_COPY_TWINS=0`.
pub(crate) fn twins(t: &MetalTexture) -> Vec<(Arc<MetalTexture>, Vec<u32>)> {
    let Some(layout) = t.layout.as_ref().filter(|_| !t.target && crate::copy_twins::on()) else {
        return Vec::new();
    };
    let keys = {
        let by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        match by.as_ref().and_then(|m| m.get(&t.memory)) {
            Some(keys) if keys.len() >= 2 => keys.clone(),
            _ => return Vec::new(),
        }
    };
    let map = texture_shard(t.memory).read().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_ref() else {
        return Vec::new();
    };
    keys.iter()
        .filter_map(|k| map.get(k))
        .filter(|o| {
            !std::ptr::eq(o.as_ref(), t)
                && !o.is_evicted()
                && !o.target
                && (o.kind, o.width, o.height, o.depth_or_layers, o.samples)
                    == (t.kind, t.width, t.height, t.depth_or_layers, t.samples)
        })
        .filter_map(|o| {
            let levels: Vec<u32> = crate::copy_twins::shared_levels(layout, o.layout.as_ref()?)
                .into_iter()
                .filter(|&l| l < t.mips.min(o.mips))
                .collect();
            (!levels.is_empty()).then(|| (o.clone(), levels))
        })
        .collect()
}

/// Records into `stream` a copy of `size` texels from `from` (level, slice,
/// origin) into `to` (level, slice, origin), textures whose texels are the
/// same size: directly, through a view of `from` in `to`'s format, or, for
/// block formats Metal views apart, through a buffer `buffer` gives (at
/// least the bytes asked for). False if it could not be.
#[allow(clippy::type_complexity)]
pub(crate) fn copy_between(
    stream: &mut Stream,
    from: (&MetalTexture, u32, u32, [u32; 3]),
    to: (&MetalTexture, u32, u32, [u32; 3]),
    size: [u32; 3],
    buffer: &mut dyn FnMut(usize) -> Option<Handle>,
) -> bool {
    let (f, level, slice, origin) = from;
    let (t, to_level, to_slice, at) = to;
    if f.format == t.format {
        stream.copy_texture((f.handle, level, slice), origin, size, (t.handle, to_level, to_slice), at);
        return true;
    }
    if format::view_compatible(f.format, t.format) {
        let slices = if f.kind == kind::THREE { 1 } else { f.depth_or_layers };
        if let Some(v) = f.view((t.format, f.kind, 0, f.mips, 0, slices, 0)) {
            stream.copy_texture((v.handle, level, slice), origin, size, (t.handle, to_level, to_slice), at);
            return true;
        }
    }
    // A packed 16-bit target is kept as RGBA8: no raw copy turns its texels
    // into another format's, and the rows below are laid out in the title's
    // smaller ones.
    if !format::same_texel_size(f.format, t.format) {
        return false;
    }
    let Some((element, block)) = crate::resource::element(f.console_format) else {
        return false;
    };
    if crate::resource::element(t.console_format) != Some((element, block)) {
        return false;
    }
    let row = u64::from(size[0]).div_ceil(block) * element;
    let image = row * u64::from(size[1]).div_ceil(block);
    let Some(buf) = buffer((image * u64::from(size[2])) as usize) else {
        return false;
    };
    stream.download(f.handle, level, slice, origin, size, buf, 0, row, image);
    stream.barrier();
    stream.upload(buf, 0, row, image, t.handle, to_level, to_slice, at, size);
    true
}

/// A texture uploaded for the first time, the twin it starts from
/// ([`seeds`]), the levels and slices to copy from that twin, and whether
/// the twin was wholly the GPU's (then so is the texture).
struct Seed {
    to: Arc<MetalTexture>,
    from: Arc<MetalTexture>,
    subs: Vec<(u32, u32)>,
    whole: bool,
}

/// Of textures `work` uploads for the first time, those with a twin the GPU
/// wrote before frame `frame` ([`twins`]): the twin to start them from, a
/// wholly GPU-written one first (all the levels they share), else one a
/// copy wrote some subresources of (`MetalTexture::gpu_wrote_sub`: those
/// of them they share, which title memory never held), each the one last
/// written. A copy recorded in this frame may not have run before this
/// frame's uploads, so it waits for the next.
fn seeds(work: &[DirtyWork], frame: u64) -> Vec<Seed> {
    work.iter()
        .filter(|dw| !dw.tried && !dw.tex.target)
        .filter_map(|dw| {
            let t = &dw.tex;
            let slices = if t.kind == kind::THREE { 1 } else { t.depth_or_layers.max(1) };
            twins(t)
                .into_iter()
                .filter_map(|(from, levels)| {
                    let written = from.written.load(Ordering::Relaxed);
                    if written == u64::MAX || written >= frame {
                        return None;
                    }
                    let whole = from.is_gpu_written();
                    if !whole && !from.any_copied() {
                        return None;
                    }
                    let subs: Vec<(u32, u32)> = levels
                        .iter()
                        .flat_map(|&level| (0..slices).map(move |slice| (level, slice)))
                        .filter(|&(level, slice)| whole || from.sub_copied(level, slice))
                        .collect();
                    (!subs.is_empty()).then_some((whole, written, Seed { to: t.clone(), from, subs, whole }))
                })
                .max_by_key(|&(whole, written, _)| (whole, written))
                .map(|(_, _, seed)| seed)
        })
        .collect()
}

/// Records into `stream`, after the uploads it holds, the copy of each
/// seed's levels and slices from its twin ([`seeds`]): from a wholly
/// GPU-written twin the texture then counts as GPU-written too, else only
/// the subresources copied do, and its others are still uploaded from
/// title memory. Buffers for copies between block formats Metal views
/// apart go into `staging`.
fn start_from_twins(seeds: Vec<Seed>, stream: &mut Stream, staging: &mut Vec<Staging>) {
    if seeds.is_empty() {
        return;
    }
    stream.barrier();
    let mut buffer = |bytes: usize| {
        let (handle, _, kept) = stage(bytes)?;
        staging.push(kept);
        Some(handle)
    };
    for Seed { to: t, from, subs, whole } in seeds {
        let mut copied = Vec::new();
        for &(level, slice) in &subs {
            let depth = if t.kind == kind::THREE { (t.depth_or_layers >> level).max(1) } else { 1 };
            let size = [(t.width >> level).max(1), (t.height >> level).max(1), depth];
            if copy_between(stream, (&from, level, slice, [0; 3]), (&t, level, slice, [0; 3]), size, &mut buffer) {
                copied.push((level, slice));
            }
        }
        if copied.is_empty() {
            continue;
        }
        if whole {
            t.gpu_wrote();
        } else {
            for &(level, slice) in &copied {
                t.gpu_wrote_sub(level, slice);
            }
        }
        let mut levels: Vec<u32> = copied.iter().map(|&(level, _)| level).collect();
        levels.dedup();
        count_twin(1, levels.len() as u64);
    }
    stream.barrier();
}

/// Standard pooled staging chunk size (8 MiB) and maximum chunks retained
/// in the free pool (128 MiB across parallel detile workers). Chunks are
/// suballocated from Metal's shared `buf_heaps` (`make_buffer`), avoiding
/// per-upload `VirtualAlloc` / `newBufferWithBytesNoCopy` / residency-set churn.
const CHUNK_BYTES: usize = 8 << 20;
const MAX_POOLED_CHUNKS: usize = 32;
/// [`stage`]'s chunks: late entries take a few KiB a submission, and an
/// 8 MiB chunk each emptied the pool into new shared heaps.
const SMALL_CHUNK_BYTES: usize = 64 << 10;
const MAX_POOLED_SMALL: usize = 256;

struct RawChunk {
    at: *mut u8,
    len: usize,
    handle: Handle,
    /// True if `at` came from `VirtualAlloc` (must be freed on drop); false
    /// when backed by `m.make_buffer` (owned by the Metal buffer).
    virtual_alloc: bool,
}

// SAFETY: plain memory of ours and a retained Metal buffer.
unsafe impl Send for RawChunk {}
// SAFETY: as above.
unsafe impl Sync for RawChunk {}

static FREE_CHUNKS: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());
static FREE_SMALL: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());

/// The free pool chunks of `len` bytes return to, and its size limit.
fn pool(len: usize) -> Option<(&'static Mutex<Vec<RawChunk>>, usize)> {
    match len {
        CHUNK_BYTES => Some((&FREE_CHUNKS, MAX_POOLED_CHUNKS)),
        SMALL_CHUNK_BYTES => Some((&FREE_SMALL, MAX_POOLED_SMALL)),
        _ => None,
    }
}

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize) -> Option<Self> {
        Self::sized(if min_bytes <= CHUNK_BYTES { CHUNK_BYTES } else { min_bytes.next_multiple_of(1 << 16) })
    }

    fn sized(size: usize) -> Option<Self> {
        if let Some((free, _)) = pool(size)
            && let Some(raw) = free.lock().unwrap_or_else(|e| e.into_inner()).pop()
        {
            return Some(Self { raw: Some(raw) });
        }
        let m = super::metal()?;
        if let Some(b) = m.new_buffer_unzeroed(size) {
            return Some(Self {
                raw: Some(RawChunk { at: b.cpu as *mut u8, len: size, handle: b.handle, virtual_alloc: false }),
            });
        }
        // SAFETY: fallback allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        let Some(w) = m.wrap(at, size) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return None;
        };
        Some(Self { raw: Some(RawChunk { at, len: size, handle: w.handle, virtual_alloc: true }) })
    }

    fn raw(&self) -> &RawChunk {
        self.raw.as_ref().expect("live staging chunk")
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        if let Some((free, max)) = pool(raw.len) {
            let mut pool = free.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < max {
                pool.push(raw);
                return;
            }
        }
        if let Some(m) = super::metal() {
            m.release(raw.handle);
        }
        if raw.virtual_alloc {
            // SAFETY: ours, no longer read by the GPU.
            unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
        }
    }
}

#[cfg(test)]
thread_local! {
    /// This thread's next [`StagingBatch::alloc`] finds no memory.
    static TEST_NO_STAGING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Run once by this thread's next upload, after it looked up which levels
    /// are viewed.
    static TEST_AFTER_MIN_MIP: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
}

#[derive(Default)]
struct StagingBatch {
    done: Vec<StagingChunk>,
    current: Option<(StagingChunk, usize)>,
}

impl StagingBatch {
    fn alloc(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8, usize)> {
        #[cfg(test)]
        if TEST_NO_STAGING.replace(false) {
            return None;
        }
        let aligned = bytes.next_multiple_of(256).max(256);
        let need_new = match &self.current {
            Some((chunk, used)) => used.checked_add(aligned).is_none_or(|end| end > chunk.raw().len),
            None => true,
        };
        if need_new {
            if let Some((old, _)) = self.current.take() {
                self.done.push(old);
            }
            let chunk = StagingChunk::acquire(aligned)?;
            self.current = Some((chunk, 0));
        }
        let (chunk, used) = self.current.as_mut()?;
        let offset = *used;
        *used += aligned;
        let raw = chunk.raw();
        // SAFETY: `offset + bytes <= offset + aligned <= raw.len`.
        let ptr = unsafe { raw.at.add(offset) };
        Some((raw.handle, offset as u64, ptr, offset))
    }

    fn rewind(&mut self, prev_used: usize) {
        if let Some((_, used)) = self.current.as_mut() {
            *used = prev_used;
        }
    }

    fn finish(mut self) -> Option<Staging> {
        if let Some((chunk, used)) = self.current.take()
            && used > 0
        {
            self.done.push(chunk);
        }
        (!self.done.is_empty()).then_some(Staging { _chunks: self.done, _late: None })
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
    _late: Option<crate::descriptor::metal::Published>,
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// `bytes` of staging memory for the GPU to read from.
pub(crate) fn stage(bytes: usize) -> Option<(Handle, *mut u8, Staging)> {
    let chunk = StagingChunk::sized(bytes.max(1).next_multiple_of(SMALL_CHUNK_BYTES))?;
    let raw = chunk.raw();
    Some((raw.handle, raw.at, Staging { _chunks: vec![chunk], _late: None }))
}

impl Staging {
    /// Keeps `late` until the GPU ran what reads this memory.
    pub(crate) fn keep(&mut self, late: crate::descriptor::metal::Published) {
        self._late = Some(late);
    }
}

thread_local! {
    /// Reusable tiled-read scratch buffer to avoid allocating/zeroing per texture.
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// L1-hot single-page scratch for re-upload dirty page hashing so false-dirty
    /// textures never allocate or grow `TILED`.
    static PAGE_SCRATCH: RefCell<Vec<u8>> = RefCell::new(vec![0u8; crate::watch::PAGE]);
}

/// Per subresource of `layout` (`mips` per array slice; 3D textures have 1
/// slice), the byte span `[from, to)` in tiled memory rounded out to tile
/// alignment.
fn subresource_spans(layout: &gdk_formats::texture::Layout, slices: u32, mips: u32) -> Vec<(usize, usize)> {
    use gdk_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    let count = slices.saturating_mul(mips);
    (0..count)
        .map(|i| {
            let (slice, mip) = (i / mips, i % mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d { (0, m.depth.max(1) - 1) } else { (slice, slice) };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout.offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1).ok()? + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// `MTLTextureUsageShaderAtomic`.
pub(crate) const SHADER_ATOMIC: u64 = 0x20;

/// The atomic usage a texture of Metal format `format` (made for
/// `raw_format`), `samples` samples and usage `usage` takes:
/// `MTLTextureUsageShaderAtomic` for single-sample shader-writable
/// textures, of R32Uint and R32Sint with `on[0]`
/// (`MACBOX_METAL_ATOMIC_USAGE=1`), the formats Metal takes texture atomics
/// on in every GPU family, and of RG32Uint with `on[1]`
/// (`crate::mac_switches::native_image_minmax`), which takes 64-bit ones
/// from family 9. Creating a texture of another format with it fails an
/// always-on assertion (R32Float, RG32Float, RG32Sint), so R32_TYPELESS,
/// R32_FLOAT and the other 64-bit resources go without. RGB9E5 textures kept
/// as R32Uint are left out.
fn atomic_usage(on: [bool; 2], format: u64, raw_format: u64, samples: u32, usage: u64) -> u64 {
    let takes = match format {
        mtl::R32_UINT | mtl::R32_SINT => on[0] && raw_format != mtl::RGB9E5_FLOAT,
        mtl::RG32_UINT => on[1],
        _ => false,
    };
    if takes && samples == 1 && usage & 2 != 0 { SHADER_ATOMIC } else { 0 }
}

#[cfg(test)]
thread_local! {
    /// Tests: [`atomic_usage_on`] for textures made on this thread.
    pub(crate) static TEST_ATOMIC_USAGE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `MACBOX_METAL_ATOMIC_USAGE=1`: integer textures shaders write are made
/// with `MTLTextureUsageShaderAtomic` ([`atomic_usage`]). Off by default:
/// Metal asks for it on textures accessed atomically, but texture atomics
/// gave exact results without it on the GPUs tested
/// (`metal::tests::image_atomics`), and it may change how the textures are
/// laid out.
fn atomic_usage_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ATOMIC_USAGE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_METAL_ATOMIC_USAGE").ok().as_deref() == Some("1");
        if on {
            tracing::info!("MACBOX_METAL_ATOMIC_USAGE=1: R32Uint and R32Sint textures shaders write take MTLTextureUsageShaderAtomic");
        }
        on
    })
}

/// The bit of level `level` of slice `slice` in a texture's `copied` set
/// for `(slices, mips)` subresources (`slice * mips + mip`; a 3D
/// texture's slices are one); `None` past them.
fn copied_bit(three_d: bool, (slices, mips): (u32, u32), level: u32, slice: u32) -> Option<usize> {
    let slice = if three_d { 0 } else { slice };
    (level < mips && slice < slices).then(|| (slice * mips + level) as usize)
}

/// Sets `bit` of `words`; whether every one of the first `count` bits is
/// now set.
fn set_copied(words: &[AtomicU64], count: usize, bit: usize) -> bool {
    if let Some(w) = words.get(bit / 64) {
        w.fetch_or(1 << (bit % 64), Ordering::Relaxed);
    }
    words.iter().enumerate().all(|(i, w)| {
        let bits = count.saturating_sub(i * 64).min(64);
        let want = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        w.load(Ordering::Relaxed) & want == want
    })
}

/// Fast content hash of a subresource's tiled bytes: `1` if every byte is 0,
/// else `hash | 4` (never 0 to 3, which mark other states).
///
/// Eight words at a time, each into a lane of its own: a lane's multiply
/// waits for the one before it, so more lanes keep the multiplier busy.
fn hash_bytes(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let step = |h: u64, w: u64| (h ^ w).wrapping_mul(PRIME);
    // Any odd-looking starts do, as long as the lanes' differ.
    let mut lanes: [u64; 8] = std::array::from_fn(|i| 0xcbf2_9ce4_8422_2325u64.rotate_left(i as u32 * 11));
    let mut any = 0u64;
    let (blocks, rest) = bytes.as_chunks::<64>();
    for block in blocks {
        for (lane, word) in lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            let word = u64::from_le_bytes(*word);
            any |= word;
            *lane = step(*lane, word);
        }
    }
    let mut h = lanes.iter().fold(0, |h: u64, &lane| step(h.rotate_left(23), lane));
    let (words, tail) = rest.as_chunks::<8>();
    for word in words.iter().map(|w| u64::from_le_bytes(*w)).chain(tail.iter().map(|&b| u64::from(b))) {
        any |= word;
        h = step(h, word);
    }
    if any == 0 { 1 } else { h | 4 }
}

fn all_pages_unmapped(unmapped: &BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

/// Copies `len` bytes from title memory `src` into `dst`. When `direct_res` is
/// true, the caller holds `watch::with_metal_physical_read` confirming
/// `[src, src + len)` lies wholly inside a live committed Metal physical
/// reservation (readable without `ReadProcessMemory` syscalls).
#[inline]
fn copy_title_bytes(dst: *mut u8, src: *const u8, len: usize, direct_res: bool) {
    if len == 0 {
        return;
    }
    if direct_res {
        // SAFETY: caller holds `METAL_PHYSICAL_RESERVATIONS.read()` over a
        // committed direct-mapped Metal physical reservation covering `[src, src + len)`.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    } else {
        crate::host::copy_mapped(dst, src, len, false);
    }
}

fn read_span(dst: &mut [u8], start: usize, a: usize, b: usize, unmapped: &BTreeSet<usize>, direct_res: bool) {
    if a >= b {
        return;
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        copy_title_bytes(dst[a..b].as_mut_ptr(), a0 as *const u8, b - a, direct_res);
        return;
    }
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            dst[cursor - start..end - start].fill(0);
            cursor = end;
        } else {
            let mut end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = ((end / page) + 1).saturating_mul(page).min(b0);
            }
            copy_title_bytes(dst[cursor - start..end - start].as_mut_ptr(), cursor as *const u8, end - cursor, direct_res);
            cursor = end;
        }
    }
}

/// A checksum of `len` bytes at `at`: a word every 256 bytes of a kernel
/// copy of them (the title may unmap the memory meanwhile; the copy fails
/// instead of faulting; reading word by word through the kernel cost tens
/// of ms per texture). Odd, but even while some of its pages cannot be read:
/// then of those that can, and of which cannot, so that it changes as they
/// arrive. 1 if none can. Only for memory the write watch does not track.
fn sampled_sum(at: usize, len: usize) -> u64 {
    TILED.with(|buf| {
        let mut bytes = buf.borrow_mut();
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        let slice = &mut bytes[..len];
        const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
        let mix = |sum: u64, word: u64| (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        let sample = |sum: u64, bytes: &[u8]| {
            (0..bytes.len().saturating_sub(8))
                .step_by(256)
                .fold(sum, |sum, at| mix(sum, u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())))
        };
        if crate::host::read_into(at as *const u8, slice) {
            return sample(SEED, slice) | 1;
        }
        // By region: a failed read of each missing page costs 25 us and more.
        let (mut sum, mut some, mut from) = (SEED, false, at);
        while from < at + len {
            let (end, readable) = crate::host::source_region(from);
            let end = end.min(at + len);
            let piece = &mut slice[..end - from];
            if readable && crate::host::read_into(from as *const u8, piece) {
                sum = sample(sum, piece);
                some = true;
            } else {
                sum = mix(mix(sum, from as u64), end as u64);
            }
            from = end;
        }
        if some { sum & !1 } else { 1 }
    })
}

impl MetalTexture {
    /// A view of it in `format` (a Metal pixel format) as `kind`, over
    /// levels `[level, level + levels)` and slices `[slice, slice + slices)`,
    /// with optional channel `swizzle` (0: identity); the texture itself when
    /// that is all of it in its own format with identity swizzle.
    pub(crate) fn view(&self, key: ViewKey) -> Option<Object> {
        let (format, kind, level, levels, slice, slices, swizzle) = key;
        // Metal stops the process on a view it does not make, and makes none
        // between texels of two sizes (a packed 16-bit target kept as RGBA8
        // read as another 16-bit format).
        if !format::view_compatible(self.format, format) || !format::same_texel_size(self.format, format) {
            return None;
        }
        let full_slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
        if format == self.format
            && kind == self.kind
            && level == 0
            && levels == self.mips
            && slice == 0
            && slices == full_slices
            && swizzle == 0
        {
            return Some(Object { handle: self.handle, resource_id: self.resource_id });
        }
        if let Some(v) = self.views.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Some(*v);
        }
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = views.get(&key) {
            return Some(*v);
        }
        let v = super::metal()?.texture_view(ViewArgs {
            texture: self.handle,
            format,
            kind,
            level: u64::from(level),
            levels: u64::from(levels),
            slice: u64::from(slice),
            slices: u64::from(slices),
            swizzle,
            ..Default::default()
        })?;
        views.insert(key, v);
        Some(v)
    }

    /// Lazily creates a compute-writable twin (colour textures for the depth
    /// and optional stencil planes) so compute UAV writes of 16-bit/32-bit
    /// depth and 8-bit stencil can be converted cleanly into this depth texture.
    pub(crate) fn depth_twin(&self) -> Option<&DepthTwin> {
        self.twin
            .get_or_init(|| {
                if self.samples != 1 || !format::has_depth(self.format) || self.kind == kind::THREE {
                    return None;
                }
                let (formats, is_u16): (&[u64], bool) = match self.console_format {
                    53 | 55 => (&[mtl::R16_UINT], true),
                    39..=41 => (&[mtl::R32_UINT], false),
                    118..=120 => (&[mtl::R16_UINT, mtl::R8_UINT], true),
                    19..=22 | 44..=47 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ if self.format == mtl::DEPTH16_UNORM => (&[mtl::R16_UINT], true),
                    _ if self.format == mtl::DEPTH32_FLOAT => (&[mtl::R32_UINT], false),
                    _ if self.format == mtl::DEPTH32_FLOAT_STENCIL8 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ => return None,
                };
                let m = super::metal()?;
                let mut planes = Vec::with_capacity(formats.len());
                for &fmt in formats {
                    let made = m.texture(TextureArgs {
                        kind: self.kind,
                        format: fmt,
                        width: u64::from(self.width),
                        height: u64::from(self.height),
                        depth: 1,
                        layers: u64::from(self.depth_or_layers.max(1)),
                        levels: u64::from(self.mips.max(1)),
                        samples: 1,
                        usage: 1 | 2 | 0x10,
                        storage: 2,
                        ..Default::default()
                    })?;
                    planes.push(Arc::new(MetalTexture {
                        handle: made.handle,
                        resource_id: made.resource_id,
                        format: fmt,
                        console_format: 0,
                        kind: self.kind,
                        width: self.width,
                        height: self.height,
                        depth_or_layers: self.depth_or_layers,
                        mips: self.mips,
                        samples: 1,
                        target: true,
                        gpu_written: AtomicBool::new(true),
                        copied: Box::new([]),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        needs_mip_upload: AtomicBool::new(false),
                        checked: AtomicU64::new(u64::MAX),
                        sum: AtomicU64::new(0),
                        uploading: AtomicBool::new(false),
                        listed: AtomicBool::new(false),
                        live_slots: AtomicUsize::new(0),
                        last_used: AtomicU64::new(0),
                        est_bytes: 0,
                        views: RwLock::new(HashMap::new()),
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
                        evicted: AtomicBool::new(false),
                    }));
                }
                tracing::info!(
                    console = self.console_format,
                    format = self.format,
                    w = self.width,
                    h = self.height,
                    layers = self.depth_or_layers,
                    mips = self.mips,
                    is_u16,
                    planes = planes.len(),
                    "metal: created writable depth twin"
                );
                Some(DepthTwin { planes, is_u16, newer: AtomicU8::new(DEPTH) })
            })
            .as_ref()
    }

    pub(crate) fn twin_newer(&self) -> Option<&AtomicU8> {
        self.twin.get().and_then(Option::as_ref).map(|t| &t.newer)
    }

    /// Records compute conversions between this depth/stencil texture and its
    /// writable twin (`to_depth`: twin -> depth/stencil, else depth/stencil -> twin).
    pub(crate) fn record_twin_sync(&self, to_depth: bool, stream: &mut Stream) -> bool {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return false;
        };
        let layers = self.depth_or_layers.max(1);
        let mips = self.mips.max(1);
        let depth_mode = match (twin.is_u16, to_depth) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let twin_fmt = if twin.is_u16 { mtl::R16_UINT } else { mtl::R32_UINT };
        let mut any = false;
        for slice in 0..layers {
            for level in 0..mips {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                if let (Some(tv), Some(dv)) = (
                    twin.planes[0].view((twin_fmt, kind::TWO, level, 1, slice, 1, 0)),
                    self.view((self.format, kind::TWO, level, 1, slice, 1, 0)),
                ) {
                    let (src, dst) = if to_depth { (tv.handle, dv.handle) } else { (dv.handle, tv.handle) };
                    stream.sync_depth(depth_mode, src, dst, w, h);
                    any = true;
                }
                if let Some(st_plane) = twin.planes.get(1)
                    && format::has_stencil(self.format)
                    && let (Some(tv), Some(sv)) = (
                        st_plane.view((mtl::R8_UINT, kind::TWO, level, 1, slice, 1, 0)),
                        self.view((mtl::X32_STENCIL8, kind::TWO, level, 1, slice, 1, 0)),
                    )
                {
                    let (src, dst) = if to_depth { (tv.handle, sv.handle) } else { (sv.handle, tv.handle) };
                    stream.sync_depth(if to_depth { 4 } else { 5 }, src, dst, w, h);
                    any = true;
                }
            }
        }
        any
    }

    /// Attaches a write-watch tracker for this texture if eligible (`tracked_state == 0`).
    fn ensure_tracked(&self) -> bool {
        match self.tracked_state.load(Ordering::Acquire) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let Some(layout) = self.layout.as_ref() else {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        };
        let end = self.memory + layout.size as usize;
        let made = crate::watch::track(self.memory, layout.size as usize, true)
            .filter(|t| t.untracked(self.memory, end).is_empty());
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if self.tracked_state.load(Ordering::Relaxed) != 0 {
            let st = self.tracked_state.load(Ordering::Relaxed);
            drop(g);
            drop(made);
            return st == 1;
        }
        match made {
            Some(t) => {
                self.tracked_bit.store(t.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                *g = Some(t);
                self.tracked_state.store(1, Ordering::Release);
                true
            }
            None => {
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(2, Ordering::Release);
                false
            }
        }
    }

    /// Detaches and returns this texture's write-watch tracker (called outside
    /// `VIEWED` / descriptor locks so callers can batch drops via `Tracked::drop_many`).
    fn take_tracked(&self) -> Option<crate::watch::Tracked> {
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
        if self.tracked_state.load(Ordering::Relaxed) == 1 {
            self.tracked_state.store(0, Ordering::Release);
        }
        g.take()
    }

    /// The GPU wrote the texture (a copy into it): mark it GPU-written so
    /// stale CPU memory is never uploaded over it (matching D3D12's `host_written`).
    pub(crate) fn gpu_wrote(&self) {
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        self.gpu_written.store(true, Ordering::Relaxed);
        self.tried.store(true, Ordering::Relaxed);
    }

    /// A GPU copy wrote level `level` of slice `slice` (a 3D texture's
    /// slices are one): that subresource is never uploaded from title
    /// memory again, which never held the copy, while the others still
    /// are (a texture whose small levels a title copies and whose large
    /// ones it reads into memory). Once every subresource is copied, or
    /// with `MACBOX_COPIED_LEVELS=0`, the whole texture is GPU-written
    /// ([`Self::gpu_wrote`]), as any copy made it before.
    pub(crate) fn gpu_wrote_sub(&self, level: u32, slice: u32) {
        self.gpu_wrote_sub_with(level, slice, crate::mac_switches::copied_levels());
    }

    fn gpu_wrote_sub_with(&self, level: u32, slice: u32, per_level: bool) {
        let Some(shape) = self.sub_shape().filter(|_| per_level && !self.copied.is_empty()) else {
            return self.gpu_wrote();
        };
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        // Past what title memory holds: never uploaded anyway.
        let Some(bit) = copied_bit(self.kind == kind::THREE, shape, level, slice) else {
            return;
        };
        if set_copied(&self.copied, (shape.0 * shape.1) as usize, bit) {
            self.gpu_wrote();
        }
    }

    /// Slices and levels of its subresources in title memory (as
    /// `detile_dirty_inner` counts them), if it has a layout.
    fn sub_shape(&self) -> Option<(u32, u32)> {
        let layout = self.layout.as_ref()?;
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers.max(1) };
        Some((slices, self.mips.min(layout.mips.len() as u32)))
    }

    /// Whether a GPU copy wrote subresource `sub` (`slice * mips + mip`).
    fn copied(&self, sub: usize) -> bool {
        self.copied.get(sub / 64).is_some_and(|w| w.load(Ordering::Relaxed) >> (sub % 64) & 1 != 0)
    }

    /// Whether a GPU copy wrote level `level` of slice `slice` while not
    /// every subresource is copied ([`Self::gpu_wrote_sub`]).
    pub(crate) fn sub_copied(&self, level: u32, slice: u32) -> bool {
        self.sub_shape()
            .and_then(|shape| copied_bit(self.kind == kind::THREE, shape, level, slice))
            .is_some_and(|bit| self.copied(bit))
    }

    /// Whether a GPU copy wrote any of its subresources (or all of them).
    pub(crate) fn any_copied(&self) -> bool {
        self.copied.iter().any(|w| w.load(Ordering::Relaxed) != 0)
    }

    /// Records into `stream` the upload of what the title wrote into the
    /// memory, if it was never uploaded or changed since (looked at once in
    /// frame `frame`); the staging memory to keep until the GPU has run the
    /// stream.
    #[cfg(test)]
    pub(crate) fn refresh(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, None);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// Like [`refresh`], without the once-per-frame `checked` short-circuit,
    /// for copy sources (`CopyTextureRegion`) whose memory may have been
    /// written again later in the same frame.
    pub(crate) fn refresh_now(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let prev = self.min_viewed_mip.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, true)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, None);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// Whether nothing is to be uploaded for checksum `sum` of its untracked
    /// memory: it is the last upload's, and no level is asked for, or that
    /// upload was of all its pages and some are gone since, whose texels stay.
    fn holds(&self, sum: u64, mip_needed: bool) -> bool {
        let whole = |sum: u64| sum & 1 == 1 && sum != 1;
        let last = self.sum.load(Ordering::Relaxed);
        if whole(last) && !whole(sum) {
            // Asked for still: the pages may come back as they were.
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
            }
            return true;
        }
        last == sum && !mip_needed
    }

    fn take_dirty(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        Some(DirtyWork { tex: self.clone(), tracked, tried, copy, zero, sum })
    }

    fn take_dirty_inner(&self, frame: u64, force_check: bool) -> Option<(bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64)> {
        if self.target || self.gpu_written.load(Ordering::Relaxed) {
            return None;
        }
        let prev_frame = self.checked.swap(frame, Ordering::Relaxed);
        if !force_check && prev_frame == frame {
            return None;
        }
        let layout = self.layout.as_ref()?;
        let (memory, len) = (self.memory, layout.size as usize);
        if len == 0 {
            return None;
        }
        let tried = self.tried.load(Ordering::Relaxed);
        let mip_needed = self.needs_mip_upload.swap(false, Ordering::AcqRel);
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            return None;
        }
        let is_tracked = self.ensure_tracked();
        let (copy, zero, sum) = if is_tracked {
            let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let t = g.as_ref()?;
            if tried && !mip_needed && t.clean() {
                return None;
            }
            let (copy, zero) = t.take_split(memory, memory + len);
            if tried && !mip_needed && copy.is_empty() && zero.is_empty() {
                return None;
            }
            (copy, zero, 0)
        } else {
            let sum = sampled_sum(memory, len);
            if tried && self.holds(sum, mip_needed) {
                return None;
            }
            (Vec::new(), Vec::new(), sum)
        };
        if self.uploading.swap(true, Ordering::Acquire) {
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
            }
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    t.retry(&copy);
                    t.retry(&zero);
                }
            }
            return None;
        }
        Some((is_tracked, tried, copy, zero, sum))
    }

    fn detile_dirty(&self, dw: &DirtyWork, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, None);
    }

    fn detile_dirty_with_map(
        &self,
        dw: &DirtyWork,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        phys_map: Option<&std::collections::BTreeMap<usize, usize>>,
    ) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, phys_map);
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_dirty_inner(
        &self,
        is_tracked: bool,
        tried: bool,
        copy: &[(usize, usize)],
        zero: &[(usize, usize)],
        sum: u64,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        phys_map: Option<&std::collections::BTreeMap<usize, usize>>,
    ) {
        let Some(layout) = self.layout.as_ref() else {
            self.uploading.store(false, Ordering::Release);
            return;
        };
        let (memory, len) = (self.memory, layout.size as usize);
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        let sub_count = slices.saturating_mul(mips) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.hashes.len() != sub_count {
            st.hashes.resize(sub_count, 0);
        }
        let span = |sub: usize| self.spans.get(sub).copied().unwrap_or((0, len));
        let page = crate::watch::PAGE;
        let first_page = memory / page;
        let num_pages = (memory + len).div_ceil(page).saturating_sub(first_page);
        if is_tracked && st.page_hashes.len() != num_pages {
            st.page_hashes.resize(num_pages, 0);
        }
        let page_range = |pi: usize| -> (usize, usize) {
            let p = first_page + pi;
            ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory)
        };
        let min_mip = {
            let v = self.min_viewed_mip.load(Ordering::Acquire);
            if v == u8::MAX || u32::from(v) >= mips { 0 } else { u32::from(v) }
        };
        #[cfg(test)]
        if let Some(then) = TEST_AFTER_MIN_MIP.take() {
            then();
        }
        let keep_unmapped = crate::mac_switches::keep_unmapped_texels();
        let note_unmapped = |hash: &mut u64| {
            if *hash > UNMAPPED_PAGE {
                *hash = UNMAPPED_PAGE;
                if keep_unmapped {
                    UNMAPPED_PAGES_KEPT.fetch_add(1, Ordering::Relaxed);
                }
            }
        };
        let mut pre_dirty_pis: Vec<usize> = Vec::new();
        if is_tracked {
            for &(f, e) in copy {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.remove(&p);
                }
            }
            for &(f, e) in zero {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.insert(p);
                    // Here too for pages of levels no view has shown, which
                    // are not looked at below.
                    if let Some(hash) = p.checked_sub(first_page).and_then(|pi| st.page_hashes.get_mut(pi)) {
                        note_unmapped(hash);
                    }
                }
            }
            if tried {
                // The writes taken here to levels finer than any viewed are not
                // seen again: one uploaded before (the whole texture is while
                // nothing views it) is uploaded anew once viewed. One never
                // uploaded (0) is then anyway.
                for sub in (0..sub_count).filter(|&sub| (sub as u32 % mips) < min_mip && !self.copied(sub)) {
                    if st.hashes[sub] == 0 {
                        continue;
                    }
                    let (a, b) = span(sub);
                    if copy.iter().any(|&(f, e)| f < memory + b && memory + a < e) {
                        st.hashes[sub] = STALE_LEVEL;
                    }
                }
                // Clamp dirty-page hashing to the byte range of viewed mips (`min_mip..mips`)
                // before acquiring `with_metal_physical_read` / `WRAPS.read()` so writes
                // touching only unviewed fine mips return immediately with zero locks.
                let (mut viewed_lo, mut viewed_hi) = (usize::MAX, 0usize);
                let mut need_unhashed = false;
                for sub in 0..sub_count {
                    // A copied subresource is the GPU's: never hashed, never uploaded.
                    if (sub as u32 % mips) >= min_mip && !self.copied(sub) {
                        if matches!(st.hashes[sub], 0 | STALE_LEVEL) {
                            need_unhashed = true;
                        }
                        let (a, b) = span(sub);
                        if a < b {
                            viewed_lo = viewed_lo.min(a);
                            viewed_hi = viewed_hi.max(b);
                        }
                    }
                }
                if viewed_lo < viewed_hi {
                    let clamp_lo = memory + viewed_lo;
                    let clamp_hi = memory + viewed_hi;
                    for &(f, e) in copy.iter().chain(zero) {
                        let a = f.max(clamp_lo);
                        let b = e.min(clamp_hi);
                        if a >= b {
                            continue;
                        }
                        let lo = a / page;
                        let hi = b.div_ceil(page);
                        for p in lo..hi {
                            if p >= first_page && p - first_page < num_pages {
                                pre_dirty_pis.push(p - first_page);
                            }
                        }
                    }
                    pre_dirty_pis.sort_unstable();
                    pre_dirty_pis.dedup();
                }
                if pre_dirty_pis.is_empty() && !need_unhashed {
                    self.uploading.store(false, Ordering::Release);
                    return;
                }
            }
        }
        let mut tiled_vec = TILED.with(|buf| buf.take());
        let ensure_tiled = |v: &mut Vec<u8>| {
            if v.len() < len {
                v.resize(len, 0);
            }
        };
        let mut run_with_phys = |in_direct_res: bool| {
        // Snapshot live wrapped spans under one `WRAPS.read()` hold instead of
        // taking `WRAPS.read()` per dirty page and per subresource.
        let wrapped_spans: Vec<(usize, usize)> = if in_direct_res {
            super::memory::wrapped_spans_in(memory, memory + len)
        } else {
            Vec::new()
        };
        let span_unwrapped = |lo: usize, hi: usize| -> bool {
            if !in_direct_res || lo >= hi {
                return false;
            }
            let idx = wrapped_spans.partition_point(|&(_, end)| end <= lo);
            !wrapped_spans.get(idx).is_some_and(|&(s, _)| s < hi)
        };
        type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
        let mut changed_pages: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut plan: Vec<(usize, Band)> = Vec::new();
        let mut first_upload_subs: Vec<usize> = Vec::new();
        // Nothing is uploaded for a page found unmapped: the zeros it reads as
        // left black bands over good texels. Texels that are zeros already (1)
        // or were never uploaded (0) stay so marked.
        // shortcut: bands are whole rows, so a change of another page in the
        // same rows still uploads zeros over the unmapped one's texels, until
        // that is mapped again.
        if is_tracked {
            // On re-uploads, hash each touched 64 KiB page slice directly (for
            // direct reservations) or via L1-hot `PAGE_SCRATCH` first so
            // false-dirty and unchanged re-faults skip `TILED`, detiling and blits.
            let real_changed: Vec<(usize, usize)> = if tried && !pre_dirty_pis.is_empty() {
                if in_direct_res {
                    for &pi in &pre_dirty_pis {
                        let p = first_page + pi;
                        let (off_lo, off_hi) = page_range(pi);
                        if off_lo >= off_hi {
                            continue;
                        }
                        let mut unmapped = st.unmapped.contains(&p);
                        let new_hash = if unmapped {
                            1
                        } else {
                            // SAFETY: `with_metal_physical_read` holds a shared lock over
                            // a live committed direct Metal physical reservation.
                            let slice = unsafe {
                                std::slice::from_raw_parts((memory + off_lo) as *const u8, off_hi - off_lo)
                            };
                            hash_bytes(slice)
                        };
                        // Unmapped pages read as zeros here. A page with bytes
                        // is mapped, its wrap only being made again (a part of
                        // its view was unmapped); one of zeros is marked changed
                        // once it is (`crate::watch::retake_textures`).
                        unmapped |= new_hash == 1 && span_unwrapped(memory + off_lo, memory + off_hi);
                        if unmapped && keep_unmapped {
                            note_unmapped(&mut st.page_hashes[pi]);
                            continue;
                        }
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
                    }
                } else {
                    PAGE_SCRATCH.with(|pbuf| {
                        let mut scratch = pbuf.borrow_mut();
                        if scratch.len() < page {
                            scratch.resize(page, 0);
                        }
                        for &pi in &pre_dirty_pis {
                            let p = first_page + pi;
                            let (off_lo, off_hi) = page_range(pi);
                            if off_lo >= off_hi {
                                continue;
                            }
                            let unmapped = st.unmapped.contains(&p);
                            if unmapped && keep_unmapped {
                                note_unmapped(&mut st.page_hashes[pi]);
                                continue;
                            }
                            let new_hash = if unmapped {
                                1
                            } else {
                                let n = off_hi - off_lo;
                                copy_title_bytes(
                                    scratch.as_mut_ptr(),
                                    (memory + off_lo) as *const u8,
                                    n,
                                    false,
                                );
                                hash_bytes(&scratch[..n])
                            };
                            if st.page_hashes[pi] == new_hash {
                                continue;
                            }
                            changed_pages.push((pi, off_lo, off_hi, new_hash));
                        }
                    });
                }
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(changed_pages.len());
                for &(_, a, b, _) in &changed_pages {
                    match merged.last_mut() {
                        Some((_, end)) if *end >= a => *end = (*end).max(b),
                        _ => merged.push((a, b)),
                    }
                }
                merged
            } else {
                Vec::new()
            };
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f < b && a < e)
            };
            for sub in 0..sub_count {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                if mip < min_mip || self.copied(sub) {
                    continue;
                }
                let (a, b) = span(sub);
                // A page found with bytes above is mapped, wrapped or not.
                let unmapped_all = all_pages_unmapped(&st.unmapped, memory + a, memory + b)
                    || span_unwrapped(memory + a, memory + b)
                        && !changed_pages.iter().any(|&(_, lo, hi, h)| h != 1 && lo < b && a < hi);
                if !tried || matches!(st.hashes[sub], 0 | STALE_LEVEL) {
                    // A level never uploaded holds zeros already. A stale one
                    // keeps its last upload, and stays stale until some of it
                    // is mapped.
                    let stale = st.hashes[sub] == STALE_LEVEL;
                    if unmapped_all && stale && keep_unmapped {
                        continue;
                    }
                    if unmapped_all && !stale {
                        st.hashes[sub] = 1;
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                let (olo, ohi) = page_range(p - first_page);
                                // Unknown where another level shares the page:
                                // its hash is of what that one uploaded.
                                st.page_hashes[p - first_page] = u64::from(olo >= a && ohi <= b);
                            }
                        }
                        continue;
                    }
                    first_upload_subs.push(sub);
                    plan.push((sub, None));
                    continue;
                }
                if real_changed.is_empty() || !overlaps(&real_changed, a, b) {
                    continue;
                }
                if st.hashes[sub] == 1 && unmapped_all {
                    continue;
                }
                let depth = layout.subresource_depth(mip);
                let info = &layout.mips[mip as usize];
                if depth == 1
                    && let Some(bands) = layout.touched_row_bands(mip, slice, &real_changed, 16)
                {
                    if bands.is_empty() {
                        continue;
                    }
                    let band_rows_total: usize = bands.iter().map(|(r, _)| r.len()).sum();
                    if band_rows_total < info.height as usize {
                        for (rows, tiled_range) in bands {
                            plan.push((sub, Some((rows, tiled_range))));
                        }
                        continue;
                    }
                }
                plan.push((sub, None));
            }
        } else {
            if sum == 1 && !crate::texture::committed(memory as *const u8, len) {
                self.sum.store(1, Ordering::Relaxed);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                return;
            }
            for sub in (0..sub_count).filter(|&sub| !self.copied(sub)) {
                plan.push((sub, None));
            }
        }
        if plan.is_empty() {
            if is_tracked && tried {
                for &(pi, _, _, h) in &changed_pages {
                    st.page_hashes[pi] = h;
                }
            }
            self.tried.store(true, Ordering::Relaxed);
            self.sum.store(sum, Ordering::Relaxed);
            self.uploading.store(false, Ordering::Release);
            return;
        }
        // Coalesce needed tiled spans; when inside a direct Metal physical
        // reservation with no unmapped pages in those spans, read/detile
        // directly from title memory with zero `TILED` scratch copy.
        let mut raw_spans: Vec<(usize, usize)> = Vec::with_capacity(plan.len());
        for &(sub, ref band) in &plan {
            let (a, b) = match band {
                Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                None => span(sub),
            };
            if a < b {
                raw_spans.push((a, b));
            }
        }
        raw_spans.sort_unstable();
        let mut merged_spans: Vec<(usize, usize)> = Vec::with_capacity(raw_spans.len());
        for (a, b) in raw_spans {
            match merged_spans.last_mut() {
                Some((_, end)) if a <= *end => *end = (*end).max(b),
                _ => merged_spans.push((a, b)),
            }
        }
        let use_direct = in_direct_res
            && (st.unmapped.is_empty()
                || merged_spans.iter().all(|&(a, b)| {
                    st.unmapped
                        .range((memory + a) / page..(memory + b).div_ceil(page))
                        .next()
                        .is_none()
                }));
        let tiled: &[u8] = if use_direct {
            // SAFETY: `with_metal_physical_read` holds a shared lock over a live
            // committed direct-mapped Metal physical reservation covering `[memory, memory + len)`.
            unsafe { std::slice::from_raw_parts(memory as *const u8, len) }
        } else {
            ensure_tiled(&mut tiled_vec);
            let dst = &mut tiled_vec[..len];
            for (a, b) in merged_spans {
                read_span(dst, memory, a, b, &st.unmapped, in_direct_res);
            }
            &tiled_vec[..len]
        };
        {
            let element = layout.desc.element_bytes;
            let block_h = if format::compressed(self.format) { 4u32 } else { 1u32 };
            let level = |n: u32, mip: u32| (n >> mip).max(1);
            let mut uploaded_any = false;
            let mut failed_subs: Vec<usize> = Vec::new();
            // Those of them that found no staging memory.
            let mut unstaged: Vec<usize> = Vec::new();
            for (sub, band) in plan {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let info = &layout.mips[mip as usize];
                let row = u64::from(info.width) * u64::from(element);
                let rows_total = u64::from(info.height);
                let depth = layout.subresource_depth(mip);
                let image = row * rows_total;
                let sub_bytes = (image * u64::from(depth)) as usize;
                let mip_w = level(self.width, mip);
                let mip_h = level(self.height, mip);
                if let Some((rows, _)) = band {
                    let y_px = rows.start.saturating_mul(block_h);
                    let h_px = rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
                    let band_rows = rows.len();
                    let band_bytes = band_rows * row as usize;
                    if h_px > 0 && band_bytes > 0 {
                        let Some((handle, offset, ptr, saved)) = batch.alloc(band_bytes) else {
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            unstaged.push(sub);
                            continue;
                        };
                        // SAFETY: `batch.alloc(band_bytes)` returned a unique slice of at least `band_bytes`.
                        let band_lin = unsafe { std::slice::from_raw_parts_mut(ptr, band_bytes) };
                        if let Err(e) = layout.detile_rows_band(tiled, mip, slice, band_lin, row as usize, rows.clone()) {
                            batch.rewind(saved);
                            tracing::debug!(?e, mip, slice, "metal: texture rows not detiled");
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        }
                        cmds.push(UploadCmd {
                            buf: handle,
                            offset,
                            row,
                            image: band_bytes as u64,
                            tex: self.handle,
                            mip,
                            slice,
                            origin: [0, y_px, 0],
                            size: [mip_w, h_px, 1],
                        });
                        // Sentinel 2: uploaded via partial rows, so `st.hashes[sub] == 0`
                        // ("never uploaded") does not re-upload clean subresources, while
                        // a later full-subresource touch still re-uploads rather than hash-skipping.
                        st.hashes[sub] = 2;
                        uploaded_any = true;
                        if self.any_copied() {
                            COPIED_LEVEL_UPLOADS.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                }
                let (a, b) = span(sub);
                // When page hashing already confirmed a wholly-contained page inside
                // `[a, b)` changed on a tracked re-upload, skip re-hashing the whole subresource.
                let confirmed_by_page = tried
                    && is_tracked
                    && st.hashes[sub] != 0
                    && changed_pages.iter().any(|&(_, olo, ohi, _)| olo >= a && ohi <= b);
                let hash = if confirmed_by_page {
                    2
                } else {
                    let h = hash_bytes(&tiled[a..b]);
                    if tried && st.hashes[sub] != 2 && st.hashes[sub] == h {
                        continue;
                    }
                    if !tried && h == 1 {
                        // Fresh Metal private textures already contain zeros.
                        st.hashes[sub] = 1;
                        continue;
                    }
                    h
                };
                let Some((handle, offset, ptr, saved)) = batch.alloc(sub_bytes) else {
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    unstaged.push(sub);
                    continue;
                };
                // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                let linear = unsafe { std::slice::from_raw_parts_mut(ptr, sub_bytes) };
                let detile_res = if depth == 1 && sub_bytes >= (512 << 10) && info.height >= 128 && row > 0 {
                    // Align parallel bands to 16 rows so every band hits microtile detiling.
                    let band_rows = (info.height.div_ceil(4) + 15) & !15;
                    let chunk_bytes = band_rows as usize * row as usize;
                    let bands: Vec<Mutex<&mut [u8]>> = linear.chunks_mut(chunk_bytes).map(Mutex::new).collect();
                    crate::prep_cut::share(bands.len(), bands.len(), |bi| {
                        let r0 = bi as u32 * band_rows;
                        let r1 = (r0 + band_rows).min(info.height);
                        let mut dst = bands[bi].lock().unwrap_or_else(|e| e.into_inner());
                        layout.detile_rows_band(tiled, mip, slice, &mut dst, row as usize, r0..r1)
                    })
                    .into_iter()
                    .collect()
                } else {
                    layout.detile(tiled, mip, slice, linear, row as usize, image as usize)
                };
                if let Err(e) = detile_res {
                    batch.rewind(saved);
                    tracing::debug!(?e, mip, slice, "metal: texture not detiled");
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    continue;
                }
                cmds.push(UploadCmd {
                    buf: handle,
                    offset,
                    row,
                    image,
                    tex: self.handle,
                    mip,
                    slice,
                    origin: [0; 3],
                    size: [mip_w, mip_h, depth],
                });
                st.hashes[sub] = hash;
                uploaded_any = true;
                if self.any_copied() {
                    COPIED_LEVEL_UPLOADS.fetch_add(1, Ordering::Relaxed);
                }
            }
            if !unstaged.is_empty() {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(levels = unstaged.len(), "metal: no staging memory for a texture's upload, tried again later (logged once)")
                });
                // Their writes were taken and are not seen again: uploaded
                // whole by a later pass (`refresh_viewed`).
                for &sub in &unstaged {
                    st.hashes[sub] = STALE_LEVEL;
                }
                self.needs_mip_upload.store(true, Ordering::Release);
                failed_subs.append(&mut unstaged);
            }
            if is_tracked {
                // Record page hashes for newly uploaded full subresources (only pages
                // wholly contained inside that subresource's span).
                for sub in first_upload_subs {
                    if failed_subs.contains(&sub) {
                        continue;
                    }
                    let (a, b) = span(sub);
                    let p0 = (memory + a) / page;
                    let p1 = (memory + b).div_ceil(page);
                    for p in p0..p1 {
                        if p >= first_page && p - first_page < num_pages {
                            let pi = p - first_page;
                            let (olo, ohi) = page_range(pi);
                            if olo >= a && ohi <= b {
                                st.page_hashes[pi] = if st.unmapped.contains(&p) {
                                    1
                                } else {
                                    hash_bytes(&tiled[olo..ohi])
                                };
                            }
                        }
                    }
                }
                // Commit changed page hashes unless an overlapping subresource failed.
                for &(pi, olo, ohi, h) in &changed_pages {
                    let failed = failed_subs.iter().any(|&sub| {
                        let (a, b) = span(sub);
                        olo < b && a < ohi
                    });
                    st.page_hashes[pi] = if failed { 0 } else { h };
                }
            }
            #[cfg(test)]
            if uploaded_any {
                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            let _ = uploaded_any;
        }
        self.tried.store(true, Ordering::Relaxed);
        self.sum.store(sum, Ordering::Relaxed);
        self.uploading.store(false, Ordering::Release);
        };
        if let Some(map) = phys_map {
            run_with_phys(crate::watch::in_metal_physical_map(map, memory, len));
        } else {
            crate::watch::with_metal_physical_read(memory, len, run_with_phys);
        }
        TILED.with(|buf| {
            let mut slot = buf.borrow_mut();
            if tiled_vec.capacity() > slot.capacity() {
                *slot = tiled_vec;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the length, zeros hash to their marker and anything else to
    /// none of the markers, and one byte changed anywhere (in a lane, in the
    /// words after the last whole block, in the bytes after those) or two
    /// words changing places changes the hash.
    #[test]
    fn the_page_hash_sees_every_byte_and_keeps_its_markers_free() {
        for len in [1, 7, 8, 9, 63, 64, 65, 120, 127, 128, 200, 4096, crate::watch::PAGE - 1, crate::watch::PAGE] {
            let mut bytes = vec![0u8; len];
            assert_eq!(hash_bytes(&bytes), 1, "{len} zeros");
            let step = (len / 200).max(1) | 1;
            for at in (0..len).step_by(step).chain([len - 1]) {
                bytes[at] = 0x80;
                assert!(hash_bytes(&bytes) > 3, "byte {at} of {len} alone");
                bytes[at] = 0;
            }
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = (i * 7 % 251) as u8;
            }
            bytes[len - 1] |= 1;
            let whole = hash_bytes(&bytes);
            assert!(whole & 4 != 0);
            for at in (0..len).step_by(step).chain([len - 1]) {
                bytes[at] ^= 0x10;
                assert_ne!(hash_bytes(&bytes), whole, "byte {at} of {len}");
                bytes[at] ^= 0x10;
            }
            assert_eq!(hash_bytes(&bytes), whole, "the same bytes, the same hash");
            if len >= 16 {
                let (first, second) = bytes.split_at_mut(8);
                first.swap_with_slice(&mut second[..8]);
                assert_ne!(hash_bytes(&bytes), whole, "two words of {len} changed places");
            }
        }
    }

    /// Each level and slice a copy writes is one bit (`slice * mips +
    /// mip`, a 3D texture's at slice 0), and only the last of them makes
    /// the whole texture the GPU's, past 64 subresources too.
    #[test]
    fn copied_subresources_are_one_bit_each_and_promote_only_when_all_are_set() {
        assert_eq!(copied_bit(false, (6, 12), 3, 2), Some(27));
        assert_eq!(copied_bit(true, (1, 5), 2, 9), Some(2), "a 3D texture's slices are one");
        assert_eq!(copied_bit(false, (6, 12), 12, 0), None, "a level past the layout");
        assert_eq!(copied_bit(false, (6, 12), 0, 6), None);
        // A 6-face, 12-level cube: 72 subresources over two words.
        let words: Vec<AtomicU64> = (0..2).map(|_| AtomicU64::new(0)).collect();
        let mut seen = std::collections::HashSet::new();
        let mut order: Vec<(u32, u32)> = (0..6).flat_map(|s| (0..12).map(move |l| (l, s))).collect();
        order.reverse();
        for (n, &(level, slice)) in order.iter().enumerate() {
            let bit = copied_bit(false, (6, 12), level, slice).unwrap();
            assert!(seen.insert(bit), "bit {bit} twice");
            let full = set_copied(&words, 72, bit);
            assert_eq!(full, n == 71, "full after {} of 72", n + 1);
            let set: u32 = words.iter().map(|w| w.load(Ordering::Relaxed).count_ones()).sum();
            assert_eq!(set as usize, n + 1, "one bit per copy");
        }
        // Copying a level twice sets nothing new.
        let one = [AtomicU64::new(0)];
        assert!(!set_copied(&one, 2, 1));
        assert!(!set_copied(&one, 2, 1));
        assert!(set_copied(&one, 2, 0));
    }

    #[test]
    fn the_atomic_usage_goes_to_writable_single_sample_integer_textures_only() {
        use mtl::*;
        let written = 1 | 2 | 0x10;
        let (r32, rg32) = ([true, false], [false, true]);
        assert_eq!(atomic_usage(r32, R32_UINT, R32_UINT, 1, written), SHADER_ATOMIC);
        assert_eq!(atomic_usage(r32, R32_SINT, R32_SINT, 1, written), SHADER_ATOMIC);
        assert_eq!(atomic_usage([false, true], R32_UINT, R32_UINT, 1, written), 0, "MACBOX_METAL_ATOMIC_USAGE off");
        assert_eq!(atomic_usage(r32, R32_UINT, R32_UINT, 4, written), 0, "multisampled");
        assert_eq!(atomic_usage(r32, R32_UINT, R32_UINT, 1, 1 | 0x10), 0, "not written by shaders");
        assert_eq!(atomic_usage(r32, R32_FLOAT, R32_FLOAT, 1, written), 0, "Metal asserts on R32Float");
        assert_eq!(atomic_usage(r32, R32_UINT, RGB9E5_FLOAT, 1, written), 0, "RGB9E5 kept as R32Uint");
        assert_eq!(atomic_usage(rg32, RG32_UINT, RG32_UINT, 1, written), SHADER_ATOMIC);
        assert_eq!(atomic_usage(r32, RG32_UINT, RG32_UINT, 1, written), 0, "64-bit atomics under locks (`mac_switches::native_image_minmax`)");
        assert_eq!(atomic_usage(rg32, RG32_UINT, RG32_UINT, 4, written), 0, "multisampled");
        assert_eq!(atomic_usage(rg32, RG32_UINT, RG32_UINT, 1, 1 | 0x10), 0, "not written by shaders");
        for format in [RG32_SINT, RG32_FLOAT, RGBA16_UINT] {
            assert_eq!(atomic_usage(rg32, format, format, 1, written), 0, "Metal asserts on format {format}");
        }
    }

    /// With the atomic usage on, an R32_UINT texture with unordered access
    /// takes it while no resource asks for it (`usage_for`), so an
    /// R32_FLOAT alias over the same memory finds the same texture rather
    /// than remaking it; a texture of another format made to replace it
    /// with its usage does not take it (Metal would stop the process).
    #[test]
    fn the_atomic_usage_makes_no_remake_and_is_not_carried_to_another_format() {
        let name = "the_atomic_usage_makes_no_remake_and_is_not_carried_to_another_format";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        TEST_ATOMIC_USAGE.with(|on| on.set(Some(true)));
        // DXGI R32_UINT with unordered access, then R32_FLOAT.
        let resource = crate::resource::test_texture_flagged(16, 16, 42, 1, 1, 1, UNORDERED);
        let (memory, desc) = crate::resource::texture_memory(resource).expect("title memory");
        let t = texture_of(memory as usize, &desc).expect("texture");
        assert_eq!(t.usage & SHADER_ATOMIC, SHADER_ATOMIC);
        assert_eq!(usage_for(&desc) & SHADER_ATOMIC, 0, "never asked for");
        let mut alias = desc;
        alias.format = 41;
        let same = texture_of(memory as usize, &alias).expect("alias");
        assert!(Arc::ptr_eq(&t, &same), "the alias remade the texture");
        let float = make(memory as usize, &alias, t.usage).expect("an R32Float texture");
        assert_eq!((float.format, float.usage & SHADER_ATOMIC), (mtl::R32_FLOAT, 0));
        TEST_ATOMIC_USAGE.with(|on| on.set(None));
    }

    #[test]
    fn the_sampled_checksum_sees_a_changed_sample_and_is_never_zero() {
        let mut bytes = vec![0u8; 8192];
        let a = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        bytes[256] = 1;
        let b = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    #[test]
    fn bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails() {
        let name = "bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        // BC7_UNORM (98), BC1_UNORM (71), BC3_UNORM (77) including non-power-of-two and 1x1/2x2 mips.
        for &(dxgi, width, height, mips) in &[(98u32, 32u64, 32u32, 6u16), (71, 20, 12, 5), (77, 16, 16, 5)] {
            let res = crate::resource::test_texture(width, height, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = mips;
            let layout = crate::resource::texture_layout(&desc).expect("BC layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // Fill with non-zero pattern so every mip uploads.
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let tex = make(mem as usize, &desc, 0).expect("Metal BC texture");
            let mut stream = Stream::default();
            let before_fail = TEST_DETILE_FAILS.load(Ordering::Relaxed);
            let before_ok = TEST_UPLOADS.load(Ordering::Relaxed);
            let staging = tex.refresh(1, &mut stream);
            assert!(staging.is_some(), "dxgi={dxgi} {width}x{height} mips={mips} should produce staging");
            assert_eq!(TEST_DETILE_FAILS.load(Ordering::Relaxed), before_fail, "dxgi={dxgi} had detile failures");
            assert!(TEST_UPLOADS.load(Ordering::Relaxed) > before_ok, "dxgi={dxgi} should record upload");
            let errors_before = m.errors();
            let serial = m.submit(&mut stream).expect("submit BC upload");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "BC upload timed out");
            assert_eq!(m.errors(), errors_before, "Metal rejected BC upload for dxgi={dxgi}");
            drop(staging);
            drop(tex);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_copy_bound_again_after_its_memory_changed_is_uploaded_before_the_next_submission() {
        let name = "a_copy_bound_again_after_its_memory_changed_is_uploaded_before_the_next_submission";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const RGBA8_UNORM: u32 = 28;
        const LEN: usize = 64 * 64 * 4;
        let (_, desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, RGBA8_UNORM, 1)).expect("desc");
        // SAFETY: a fresh write-watched allocation of ours, as the runtime's pools are.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }
            .cast::<u8>();
        assert!(!mem.is_null());
        // SAFETY: inside `mem`; written below only while nothing guards it.
        let texels = unsafe { std::slice::from_raw_parts_mut(mem, LEN) };
        texels.fill(0x11);
        let tex = Arc::new(make(mem as usize, &desc, 0).expect("Metal texture"));
        assert!(add_slot(&tex), "a slot viewing a copy never uploaded waits for its upload");
        let read_back = |stream: &mut Stream| -> Vec<u8> {
            // SAFETY: a fresh allocation of ours.
            let out = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!out.is_null());
            let w = m.wrap(out, 1 << 16).expect("wrap");
            stream.download(tex.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
            let serial = m.submit(stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            // SAFETY: the GPU is done with it.
            let bytes = unsafe { std::slice::from_raw_parts(out, LEN) }.to_vec();
            m.release(w.handle);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE) };
            bytes
        };
        let frame = 1 << 40;
        let mut stream = Stream::default();
        let staging = refresh_viewed(frame, &mut stream);
        assert_eq!(read_back(&mut stream), vec![0x11; LEN], "the frame's first pass uploads");
        drop(staging);
        assert_eq!(tex.tracked_state.load(Ordering::Relaxed), 1, "write-watched memory is tracked");
        remove_slot(&tex);
        assert!(!add_slot(&tex), "nor one viewing an unchanged copy");
        for (value, unwatched) in [(0x22, false), (0x33, true)] {
            remove_slot(&tex);
            if unwatched {
                drop(tex.take_tracked());
            }
            {
                let _writing = crate::watch::writing(mem as usize, LEN);
                texels.fill(value);
            }
            assert!(add_slot(&tex), "one viewing a copy whose memory changed does (unwatched: {unwatched})");
            let mut stream = Stream::default();
            let staging = refresh_untried(frame, &mut stream);
            assert_eq!(read_back(&mut stream), vec![value; LEN], "bound again in the same frame (unwatched: {unwatched})");
            drop(staging);
        }
        assert_eq!(m.errors(), 0);
        remove_slot(&tex);
        VIEWED.write().unwrap_or_else(|e| e.into_inner()).retain(|e| !Arc::ptr_eq(&e.tex, &tex));
        drop(tex.take_tracked());
        drop(tex);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    /// The thread that uploads detiles some of the textures itself, and some
    /// bands of a large one, instead of sleeping until rayon's workers did;
    /// each texture gets its own texels, whoever detiled them.
    #[test]
    fn the_uploading_thread_detiles_beside_the_workers() {
        let name = "the_uploading_thread_detiles_beside_the_workers";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const RGBA8_UNORM: u32 = 28;
        // Too small to be split, six at a time; and one that is (1 MiB).
        const SMALL: (u32, usize) = (256, 6);
        for (what, (side, count), untried) in
            [("the frame's pass", SMALL, false), ("the later passes", SMALL, true), ("a large texture", (512, 1), false)]
        {
            let (_, desc) = crate::resource::texture_memory(crate::resource::test_texture(u64::from(side), side, RGBA8_UNORM, 1)).expect("desc");
            let bytes = (side * side * 4) as usize;
            // SAFETY: a fresh allocation of ours, half for the textures and half to read them back.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), 2 * count * bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // SAFETY: all of it; the GPU is done with it whenever it is read.
            let (texels, out) = unsafe { std::slice::from_raw_parts_mut(mem, 2 * count * bytes) }.split_at_mut(count * bytes);
            let w = m.wrap(out.as_mut_ptr(), count * bytes).expect("wrap");
            let mut own = 0;
            for round in 0..10u64 {
                for (i, word) in texels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *word = (i as u32 * 10 + round as u32 + 1).to_le_bytes();
                }
                let textures: Vec<_> =
                    (0..count).map(|i| Arc::new(make(mem as usize + i * bytes, &desc, 0).expect("Metal texture"))).collect();
                for t in &textures {
                    add_slot(t);
                }
                let mut stream = Stream::default();
                let before = crate::prep_cut::OWN_PIECES.get();
                let staging = if untried { refresh_untried(1 << 40, &mut stream) } else { refresh_viewed((1 << 40) + round, &mut stream) };
                own += crate::prep_cut::OWN_PIECES.get() - before;
                for (i, t) in textures.iter().enumerate() {
                    stream.download(t.handle, 0, 0, [0; 3], [side, side, 1], w.handle, (i * bytes) as u64, u64::from(side * 4), bytes as u64);
                }
                let serial = m.submit(&mut stream).expect("submit");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
                assert!(*texels == *out, "{what}: other texels in round {round}");
                drop(staging);
                for t in &textures {
                    remove_slot(t);
                }
                VIEWED.write().unwrap_or_else(|e| e.into_inner()).retain(|e| !textures.iter().any(|t| Arc::ptr_eq(&e.tex, t)));
            }
            m.release(w.handle);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
            assert!(own > 0, "{what}: the uploading thread detiled nothing");
        }
        assert_eq!(m.errors(), 0);
    }

    /// Upload passes over several textures, some of them split between
    /// workers, finish; with `reserving`, while the title makes and releases
    /// reservations of physical pages. All workers but four are kept from the
    /// passes, so that one that waits for part of a texture finds others left
    /// to do also where nothing is optimized (built with
    /// `CARGO_PROFILE_TEST_OPT_LEVEL=2` it does without that, once in some
    /// ten passes). Every other pass sleeps while the workers do it all: with
    /// the uploading thread's help hardly one in 1,000 finds others left.
    fn upload_passes_finish(name: &'static str, reserving: bool) {
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        const RGBA8_UNORM: u32 = 28;
        const PASSES: u64 = 1000;
        const RESERVED: usize = 0x74_0000_0000;
        static PASS: AtomicU64 = AtomicU64::new(0);
        PASS.store(0, Ordering::Relaxed);
        let nested = || crate::watch::NESTED_GUARDS.load(Ordering::Relaxed);
        let before = nested();
        for _ in 4..rayon::current_num_threads() {
            rayon::spawn(|| {
                while PASS.load(Ordering::Relaxed) < PASSES {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            });
        }
        std::thread::spawn(|| {
            // 1 MiB each, which a pass splits, and 16 KiB each.
            let kinds = [(512u32, 12usize), (64, 24)].map(|(side, count)| {
                let (_, desc) =
                    crate::resource::texture_memory(crate::resource::test_texture(u64::from(side), side, RGBA8_UNORM, 1)).expect("desc");
                let bytes = (side * side * 4) as usize;
                // SAFETY: a fresh allocation of ours.
                let mem = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
                assert!(!mem.is_null());
                // SAFETY: all of it.
                unsafe { mem.write_bytes(0x5a, bytes) };
                (mem as usize, desc, count)
            });
            for pass in 1..=PASSES {
                let mut textures = Vec::new();
                for (mem, desc, count) in &kinds {
                    textures.extend((0..*count).map(|_| Arc::new(make(*mem, desc, 0).expect("Metal texture"))));
                }
                for t in &textures {
                    add_slot(t);
                }
                let mut stream = Stream::default();
                crate::mac_switches::SUBMITTER_SLEEPS.store(pass % 2 == 1, Ordering::Relaxed);
                let staging = refresh_viewed((1 << 40) + pass, &mut stream);
                assert!(!staging.is_empty(), "the pass uploads");
                drop(staging);
                for t in &textures {
                    remove_slot(t);
                }
                VIEWED.write().unwrap_or_else(|e| e.into_inner()).retain(|e| !textures.iter().any(|t| Arc::ptr_eq(&e.tex, t)));
                PASS.store(pass, Ordering::Relaxed);
            }
        });
        let (mut seen, mut since) = (0, std::time::Instant::now());
        let mut changes = 0u64;
        let (changed, count) = std::sync::mpsc::channel();
        if reserving {
            std::thread::spawn(move || {
                while PASS.load(Ordering::Relaxed) < PASSES {
                    crate::watch::metal_physical_reserved(RESERVED, 1 << 16);
                    crate::watch::metal_physical_released(RESERVED);
                    let _ = changed.send(());
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            });
        }
        while seen < PASSES {
            std::thread::sleep(std::time::Duration::from_millis(20));
            changes += count.try_iter().count() as u64;
            let now = PASS.load(Ordering::Relaxed);
            if now != seen {
                (seen, since) = (now, std::time::Instant::now());
            }
            assert!(
                since.elapsed() < std::time::Duration::from_secs(10),
                "{name}: no upload pass finished for 10 s after {seen} passes, {changes} reservations made and released and {} guards taken inside another", nested() - before
            );
        }
        println!("{name}: {seen} passes, {changes} reservations made and released, {} guards taken inside another", nested() - before);
        assert!(nested() > before, "{name}: no worker took a guard inside another, which is what could hang");
    }

    #[test]
    fn upload_passes_finish_alone() {
        upload_passes_finish("upload_passes_finish_alone", false);
    }

    #[test]
    fn upload_passes_finish_while_the_title_reserves() {
        upload_passes_finish("upload_passes_finish_while_the_title_reserves", true);
    }

    const BUDGET: Budget = Budget { unused_high: 100, unused_low: 50, total_high: 400, hard_high: 600 };

    /// Candidates `(last used, bytes, GPU-written, name)` and their tally.
    fn tally(live: u64, cands: &[(u64, u64, bool, &str)]) -> Tally {
        let mut t = Tally { live, ..Tally::default() };
        for c in cands {
            if c.2 {
                t.written += c.1;
            } else {
                t.plain += c.1;
            }
        }
        t
    }

    fn picked(frame: u64, live: u64, cands: &[(u64, u64, bool, &'static str)]) -> Vec<&'static str> {
        let t = tally(live, cands);
        BUDGET.pass(&t).map_or_else(Vec::new, |p| BUDGET.pick(frame, &t, &p, cands))
    }

    #[test]
    fn an_idle_gpu_written_texture_is_kept_below_the_hard_budget() {
        let frame = 100_000;
        // Within every budget: no pass.
        assert_eq!(picked(frame, 300, &[(0, 200, true, "written")]), Vec::<&str>::new());
        // Plain bytes over budget: only plain ones go, however old the GPU-written one is.
        let cands = [(0, 200, true, "written"), (10, 80, false, "a"), (20, 80, false, "b")];
        assert_eq!(picked(frame, 200, &cands), ["a", "b"]);
    }

    #[test]
    fn above_the_hard_budget_gpu_written_textures_go_after_plain_ones_and_only_when_old() {
        let frame = 100_000;
        let cands = [
            (5, 100, true, "written old"),
            (frame - 100, 100, true, "written young"),
            (10, 60, false, "plain"),
            (1, 100, true, "written oldest"),
        ];
        // 500 live + 60 plain + 300 written is over 600: the plain one goes
        // first, then GPU-written ones least recently used first until the
        // cache is within it, never one unused fewer than 600 frames.
        assert_eq!(picked(frame, 500, &cands), ["plain", "written oldest", "written old"]);
        assert_eq!(picked(frame, 400, &cands), ["plain", "written oldest"]);
        let young = [(frame - 599, 400, true, "written young")];
        assert_eq!(picked(frame, 500, &young), Vec::<&str>::new());
        assert_eq!(picked(frame + 1, 500, &young), ["written young"]);
    }

    #[test]
    fn plain_trimming_stops_on_plain_bytes_alone() {
        let frame = 100_000;
        let mut cands = vec![(0, 300, true, "written")];
        cands.extend([(10, 50, false, "a"), (20, 50, false, "b"), (30, 50, false, "c")]);
        let t = tally(100, &cands);
        let pass = BUDGET.pass(&t).expect("150 plain bytes are over 100");
        // Counted with the GPU-written bytes, 550 would be over the total
        // budget (400): plain ones would wait 60 frames, not 300, and all
        // would go.
        assert_eq!(pass.min_age, 300);
        assert_eq!(BUDGET.pick(frame, &t, &pass, &cands), ["a", "b"], "down to unused_low (50)");
        assert_eq!(BUDGET.pick(25, &t, &pass, &cands), Vec::<&str>::new(), "none unused 300 frames");
    }

    #[test]
    fn a_gpu_written_texture_keeps_its_contents_through_eviction_unless_its_memory_was_reused() {
        let name = "a_gpu_written_texture_keeps_its_contents_through_eviction_unless_its_memory_was_reused";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const RGBA8_UNORM: u32 = 28;
        const LEN: usize = 64 * 64 * 4;
        let (_, desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, RGBA8_UNORM, 1)).expect("desc");
        let (_, small) = crate::resource::texture_memory(crate::resource::test_texture(32, 32, RGBA8_UNORM, 1)).expect("desc");
        // SAFETY: a fresh allocation of ours: a GPU-written texture's memory,
        // a plain texture's, and staging.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!mem.is_null());
        let (written_at, plain_at, staging_at) = (mem as usize, mem as usize + (1 << 16), mem as usize + (2 << 16));
        // SAFETY: inside `mem`.
        unsafe {
            std::slice::from_raw_parts_mut(written_at as *mut u8, LEN).fill(0x11);
            std::slice::from_raw_parts_mut(plain_at as *mut u8, LEN).fill(0x22);
            std::slice::from_raw_parts_mut(staging_at as *mut u8, LEN).fill(0x77);
        }
        let staging = m.wrap(staging_at as *mut u8, 1 << 16).expect("wrap");
        let read_back = |t: &MetalTexture| -> Vec<u8> {
            // SAFETY: a fresh allocation of ours.
            let out = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!out.is_null());
            let w = m.wrap(out, 1 << 16).expect("wrap");
            let mut stream = Stream::default();
            let uploads = refresh_untried(crate::frame::current(), &mut stream);
            stream.download(t.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
            let serial = m.submit(&mut stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            drop(uploads);
            // SAFETY: the GPU is done with it.
            let bytes = unsafe { std::slice::from_raw_parts(out, LEN) }.to_vec();
            m.release(w.handle);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE) };
            bytes
        };
        // As a CopyTextureRegion from a buffer: the GPU writes the texture,
        // never its title memory.
        let gpu_write = |t: &MetalTexture| {
            let mut stream = Stream::default();
            stream.upload(staging.handle, 0, 256, 256 * 64, t.handle, 0, 0, [0; 3], [64, 64, 1]);
            let serial = m.submit(&mut stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            t.gpu_wrote();
        };
        let bind = |t: &Arc<MetalTexture>| {
            add_slot(t);
            remove_slot(t);
        };
        let evict = |frame: u64, budget: Budget, written_as_plain: bool| {
            let scope = TestEvict { budget, memory: (written_at, staging_at), written_as_plain };
            TEST_EVICT.with(|s| s.set(Some(scope)));
            evict_unused(frame);
            TEST_EVICT.with(|s| s.set(None));
        };
        // Trims every plain unused byte, never over the hard budget.
        let trim = Budget { unused_high: 0, unused_low: 0, total_high: 0, hard_high: u64::MAX };
        let frame = crate::frame::current() + 100_000;

        let written = texture_of(written_at, &desc).expect("Metal texture");
        let plain = texture_of(plain_at, &desc).expect("Metal texture");
        gpu_write(&written);
        bind(&written);
        bind(&plain);
        evict(frame, trim, false);
        assert!(plain.evicted.load(Ordering::Acquire), "an idle plain texture goes");
        assert!(!written.evicted.load(Ordering::Acquire), "an idle GPU-written one stays");
        let again = texture_of(written_at, &desc).expect("Metal texture");
        assert!(Arc::ptr_eq(&again, &written));
        bind(&again);
        assert_eq!(read_back(&again), vec![0x77; LEN], "it still holds what the GPU wrote");

        // As before: evicted at the plain age, made again from title memory.
        let remade_before = WRITTEN_REMADE.load(Ordering::Relaxed);
        evict(frame, trim, true);
        assert!(written.evicted.load(Ordering::Acquire));
        let remade = texture_of(written_at, &desc).expect("Metal texture");
        assert!(!Arc::ptr_eq(&remade, &written));
        assert_eq!(WRITTEN_REMADE.load(Ordering::Relaxed), remade_before + 1, "the remake is counted");
        bind(&remade);
        assert_eq!(read_back(&remade), vec![0x11; LEN], "the old rule loses what the GPU wrote");

        // Another texture at its memory used since: the title reused it, and
        // the GPU-written one goes at the plain age.
        gpu_write(&remade);
        let reused = texture_of(written_at, &small).expect("Metal texture");
        reused.last_used.store(frame - 1, Ordering::Relaxed);
        evict(frame, trim, false);
        assert!(remade.evicted.load(Ordering::Acquire), "a dead alias goes");

        assert_eq!(m.errors(), 0);
        m.release(staging.handle);
        VIEWED
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|e| ![&written, &plain, &remade].iter().any(|t| Arc::ptr_eq(&e.tex, t)));
        for t in [&written, &plain, &remade] {
            drop(t.take_tracked());
        }
        forget_at(written_at as u64);
        forget_at(plain_at as u64);
        drop((written, plain, again, remade, reused));
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    const PAGE: usize = crate::watch::PAGE;

    /// A 256x256 RGBA8 texture of two levels over write-watched memory of
    /// five pages: level 1 is page 0, level 0 pages 1 to 4, its quarters.
    /// With `direct`, the memory is as a direct Metal reservation, where an
    /// unmapped page is zeros no Metal wrap covers.
    struct Paged {
        m: &'static super::super::Metal,
        mem: usize,
        tex: Arc<MetalTexture>,
        frame: std::cell::Cell<u64>,
        direct: bool,
    }

    impl Paged {
        const LEN: usize = 5 * PAGE;

        /// `mapped`: page `i` holds `0x10 + i`; else no page is mapped.
        fn new(m: &'static super::super::Metal, mapped: bool, direct: bool) -> Self {
            const MEM_WRITE_WATCH: u32 = 0x20_0000;
            const SW_64KB_S: u32 = 0x109;
            let (_, desc) =
                crate::resource::texture_memory(crate::resource::test_texture_mips(256, 256, 28, SW_64KB_S, 2)).expect("desc");
            // SAFETY: a fresh write-watched reservation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), Self::LEN, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
            assert_ne!(mem, 0);
            if direct {
                // SAFETY: inside it.
                assert!(!unsafe { VirtualAlloc(mem as *const _, Self::LEN, MEM_COMMIT, PAGE_READWRITE) }.is_null());
                crate::watch::metal_physical_reserved(mem, Self::LEN);
            }
            let tex = Arc::new(make(mem, &desc, 0).expect("Metal texture"));
            assert_eq!(tex.spans, [(PAGE, 5 * PAGE), (0, PAGE)]);
            let p = Self { m, mem, tex, frame: std::cell::Cell::new(1), direct };
            if mapped {
                (0..5).for_each(|i| p.map(i, 0x10 + i as u8));
            }
            p
        }

        fn write(&self, page: usize, value: u8) {
            let at = self.mem + page * PAGE;
            let _writing = crate::watch::writing(at, PAGE);
            // SAFETY: a committed page of ours, unguarded while `_writing` lives.
            unsafe { std::slice::from_raw_parts_mut(at as *mut u8, PAGE) }.fill(value);
        }

        /// The title's own write, through a guard if there is one.
        fn store(&self, page: usize, value: u8) {
            let at = (self.mem + page * PAGE) as *mut u64;
            // SAFETY: a committed page of ours; the handler opens a guard.
            (0..PAGE / 8).for_each(|i| unsafe { at.add(i).write_volatile(u64::from_ne_bytes([value; 8])) });
        }

        /// Maps zeros and reports them as the runtime does: a commit, or a
        /// physical page wrapped and then said to be remapped.
        fn commit(&self, page: usize) {
            let at = self.mem + page * PAGE;
            if self.direct {
                super::super::memory::wrap(at, PAGE);
                crate::watch::title_memory_remapped(at, PAGE);
            } else {
                // SAFETY: inside the reservation.
                assert!(!unsafe { VirtualAlloc(at as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
                crate::title_memory_committed(at, PAGE);
            }
        }

        fn map(&self, page: usize, value: u8) {
            self.commit(page);
            self.write(page, value);
        }

        /// As the runtime does: the title's decommit, or a physical page gone.
        fn unmap(&self, page: usize) {
            let at = self.mem + page * PAGE;
            if self.direct {
                super::super::memory::unwrap(at, PAGE);
                self.write(page, 0);
            } else {
                assert_eq!(crate::title_memory_freed(at, PAGE), Some((at, PAGE)));
                // SAFETY: ours; nothing reads it unguarded.
                assert_ne!(unsafe { VirtualFree(at as *mut _, PAGE, windows_sys::Win32::System::Memory::MEM_DECOMMIT) }, 0);
            }
            crate::watch::title_memory_remapped(at, PAGE);
        }

        /// A view of level `level` and the smaller ones appears.
        fn view(&self, level: u32) {
            note_viewed_mip(&self.tex, level);
            self.unqueue();
        }

        fn unqueue(&self) {
            UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).retain(|t| !Arc::ptr_eq(t, &self.tex));
        }

        /// The next frame's check of the texture: whether it uploads.
        fn refresh(&self) -> bool {
            let uploads = self.check();
            assert_eq!(self.tex.tracked_state.load(Ordering::Relaxed), 1, "write-watched memory is tracked");
            uploads
        }

        /// [`Self::refresh`], whether or not the memory is tracked.
        fn check(&self) -> bool {
            let mut stream = Stream::default();
            self.frame.set(self.frame.get() + 1);
            let staging = self.tex.refresh(self.frame.get(), &mut stream);
            if staging.is_some() {
                let serial = self.m.submit(&mut stream).expect("submit");
                assert!(self.m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            }
            staging.is_some()
        }

        /// The texels of `level`, by quarter (each of one value).
        fn texels(&self, level: u32) -> [u8; 4] {
            let side = 256usize >> level;
            let len = (side * side * 4).next_multiple_of(PAGE);
            // SAFETY: a fresh allocation of ours.
            let out = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!out.is_null());
            let w = self.m.wrap(out, len).expect("wrap");
            let mut stream = Stream::default();
            let row = side as u64 * 4;
            stream.download(self.tex.handle, level, 0, [0; 3], [side as u32, side as u32, 1], w.handle, 0, row, row * side as u64);
            let serial = self.m.submit(&mut stream).expect("submit");
            assert!(self.m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            // SAFETY: the GPU is done with it.
            let bytes = unsafe { std::slice::from_raw_parts(out, side * side * 4) }.to_vec();
            self.m.release(w.handle);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE) };
            let quarter = |i: usize| (i / (side * 4) / (side / 2)) * 2 + i % (side * 4) / (side * 2);
            let mut found = [None; 4];
            for (i, &b) in bytes.iter().enumerate() {
                assert_eq!(*found[quarter(i)].get_or_insert(b), b, "level {level}, byte {i}");
            }
            found.map(Option::unwrap)
        }
    }

    impl Drop for Paged {
        fn drop(&mut self) {
            self.unqueue();
            drop(self.tex.take_tracked());
            super::super::memory::unwrap(self.mem, Self::LEN);
            if self.direct {
                crate::watch::metal_physical_released(self.mem);
            }
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(self.mem as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// A page the title unmaps after its upload leaves the texels as they
    /// were, and whatever is mapped there next is uploaded: zeros, the same
    /// bytes or others.
    #[test]
    fn a_page_unmapped_after_its_upload_keeps_its_texels_until_it_is_mapped_again() {
        let name = "a_page_unmapped_after_its_upload_keeps_its_texels_until_it_is_mapped_again";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        if !crate::mac_switches::keep_unmapped_texels() {
            println!("SKIPPED {name}: MACBOX_KEEP_UNMAPPED_TEXELS=0");
            return;
        }
        for direct in [false, true] {
            let p = Paged::new(m, true, direct);
            p.view(0);
            assert!(p.refresh());
            assert_eq!((p.texels(0), p.texels(1)), ([0x11, 0x12, 0x13, 0x14], [0x10; 4]));

            p.unmap(1);
            assert!(!p.refresh(), "an unmapped page uploads nothing (direct: {direct})");
            assert_eq!(p.texels(0), [0x11, 0x12, 0x13, 0x14], "direct: {direct}");
            p.unmap(0);
            assert!(!p.refresh(), "nor does a whole unmapped level (direct: {direct})");
            assert_eq!(p.texels(1), [0x10; 4], "direct: {direct}");

            p.map(0, 0);
            p.map(1, 0);
            assert!(p.refresh());
            assert_eq!((p.texels(0), p.texels(1)), ([0, 0x12, 0x13, 0x14], [0; 4]), "zeros mapped there show (direct: {direct})");
            p.unmap(1);
            assert!(!p.refresh());
            p.map(1, 0);
            assert!(!p.refresh(), "the texels are zeros already (direct: {direct})");

            p.write(1, 0x21);
            assert!(p.refresh());
            p.unmap(1);
            assert!(!p.refresh());
            p.map(1, 0x21);
            p.refresh();
            assert_eq!(p.texels(0), [0x21, 0x12, 0x13, 0x14], "the same bytes mapped again (direct: {direct})");

            // Between two checks, never seen unmapped.
            p.unmap(1);
            p.map(1, 0x31);
            assert!(p.refresh());
            assert_eq!(p.texels(0), [0x31, 0x12, 0x13, 0x14], "direct: {direct}");

            // A change beside an unmapped page uploads whole rows, zeros over
            // its texels: the bytes it had, mapped again, must show.
            p.unmap(1);
            p.write(2, 0x32);
            assert!(p.refresh());
            assert_eq!(p.texels(0)[1..], [0x32, 0x13, 0x14], "direct: {direct}");
            p.map(1, 0x31);
            assert!(p.refresh());
            assert_eq!(p.texels(0), [0x31, 0x32, 0x13, 0x14], "direct: {direct}");

            if direct {
                // A wrap away for a moment (a neighbour in its view was
                // unmapped) hides no write.
                crate::metal::memory::unwrap(p.mem + PAGE, PAGE);
                p.write(1, 0x41);
                assert!(p.refresh());
                assert_eq!(p.texels(0), [0x41, 0x32, 0x13, 0x14]);
            }
        }
        assert_eq!(m.errors(), 0);
    }

    /// Without fault tracking (below macOS 27, or memory the watch refuses),
    /// a texture shows the pages it has while others are missing, and each
    /// other one once it arrives. Once it was whole, a page that goes away
    /// leaves its texels.
    #[test]
    fn an_untracked_texture_shows_the_pages_that_are_mapped() {
        let name = "an_untracked_texture_shows_the_pages_that_are_mapped";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let p = Paged::new(m, false, false);
        // As `ensure_tracked` leaves it where nothing is tracked.
        p.tex.tracked_state.store(2, Ordering::Relaxed);
        p.view(0);
        assert!(!p.check(), "no page is mapped");
        p.map(1, 0x11);
        p.map(2, 0x12);
        assert!(p.check(), "half of the level is there");
        assert_eq!(p.texels(0), [0x11, 0x12, 0, 0]);
        assert!(!p.check(), "nothing changed");
        p.map(3, 0x13);
        assert!(p.check());
        assert_eq!(p.texels(0), [0x11, 0x12, 0x13, 0]);
        p.map(4, 0x14);
        p.map(0, 0x10);
        assert!(p.check());
        assert_eq!((p.texels(0), p.texels(1)), ([0x11, 0x12, 0x13, 0x14], [0x10; 4]));

        p.unmap(2);
        assert!(!p.check(), "a page gone from a whole texture uploads nothing");
        p.map(2, 0x22);
        assert!(p.check());
        assert_eq!(p.texels(0), [0x11, 0x22, 0x13, 0x14]);

        // All of them gone, and back one by one.
        (0..5).for_each(|i| p.unmap(i));
        assert!(!p.check(), "no page is left");
        (0..4).for_each(|i| p.map(i, 0x30 + i as u8));
        assert!(!p.check(), "one is missing still");
        assert_eq!(p.texels(0), [0x11, 0x22, 0x13, 0x14]);
        p.map(4, 0x34);
        assert!(p.check());
        assert_eq!((p.texels(0), p.texels(1)), ([0x31, 0x32, 0x33, 0x34], [0x30; 4]));

        // Level 0 found no staging memory, and a page is gone when it is
        // tried again: it is uploaded once that is back, though unchanged.
        (0..5).for_each(|i| p.write(i, 0x40 + i as u8));
        TEST_NO_STAGING.set(true);
        assert!(p.check(), "level 1 is uploaded");
        p.unmap(2);
        assert!(!p.check());
        p.map(2, 0x42);
        assert!(p.check(), "level 0 is tried again");
        assert_eq!((p.texels(0), p.texels(1)), ([0x41, 0x42, 0x43, 0x44], [0x40; 4]));
        assert_eq!(m.errors(), 0);
    }

    /// Memory decommitted and committed again at the same address shows what
    /// it then holds, be it the commit's zeros that nothing writes, and
    /// whether or not a check found the page unmapped in between.
    #[test]
    fn memory_committed_again_shows_what_it_holds() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED memory_committed_again_shows_what_it_holds: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        for seen in [true, false] {
            for value in [None, Some(0), Some(0x55)] {
                let p = Paged::new(m, true, false);
                p.view(0);
                assert!(p.refresh());
                p.unmap(1);
                if seen {
                    p.refresh();
                }
                p.commit(1);
                // The title's own stores, which nothing reports but a guard.
                let store = |value: u8| {
                    let at = (p.mem + PAGE) as *mut u64;
                    // SAFETY: a committed page of ours; the handler opens a guard.
                    (0..PAGE / 8).for_each(|i| unsafe { at.add(i).write_volatile(u64::from_ne_bytes([value; 8])) });
                };
                value.into_iter().for_each(store);
                p.refresh();
                assert_eq!(p.texels(0), [value.unwrap_or(0), 0x12, 0x13, 0x14], "seen: {seen}");
                store(0x66);
                assert!(p.refresh(), "the page is guarded again");
                assert_eq!(p.texels(0), [0x66, 0x12, 0x13, 0x14], "seen: {seen}, {value:?}");
            }
        }
        assert_eq!(m.errors(), 0);
    }

    /// A commit over memory already committed makes guarded pages writable
    /// without a fault: writes after it are still seen.
    #[test]
    fn writes_after_a_commit_over_committed_memory_are_uploaded() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED writes_after_a_commit_over_committed_memory_are_uploaded: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let p = Paged::new(m, true, false);
        p.view(0);
        assert!(p.refresh());
        p.commit(1);
        assert!(!p.refresh(), "the same bytes");
        p.store(1, 0x66);
        assert!(p.refresh());
        assert_eq!(p.texels(0), [0x66, 0x12, 0x13, 0x14]);
    }

    /// A page of a level no view has shown is unmapped, zeros go over its
    /// texels with a later change in the same rows, and the same bytes are
    /// mapped there again: they are uploaded.
    #[test]
    fn a_page_unmapped_while_its_level_is_not_viewed_is_uploaded_once_mapped_again() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED a_page_unmapped_while_its_level_is_not_viewed_is_uploaded_once_mapped_again: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        for direct in [false, true] {
            let p = Paged::new(m, true, direct);
            assert!(p.refresh());
            p.view(1);
            p.unmap(1);
            assert!(!p.refresh(), "direct: {direct}");
            p.view(0);
            p.refresh();
            p.write(2, 0x32);
            assert!(p.refresh(), "direct: {direct}");
            p.map(1, 0x11);
            p.refresh();
            assert_eq!(p.texels(0), [0x11, 0x32, 0x13, 0x14], "direct: {direct}");
        }
    }

    /// What is left of a direct Metal view has no wrap for a moment when a
    /// part of the view is unmapped. A texture checked just then uploads what
    /// was written there at its next check: zeros, which such a page was
    /// taken for unmapped with, and a level viewed just then.
    #[test]
    fn a_wrap_away_for_a_moment_loses_no_write() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED a_wrap_away_for_a_moment_loses_no_write: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        for value in [0, 0x41] {
            for viewed in [true, false] {
                let p = Paged::new(m, true, true);
                if viewed {
                    p.view(0);
                }
                assert!(p.refresh());
                if !viewed {
                    p.view(1);
                }
                let w = m.wrap(p.mem as *const u8, Paged::LEN).expect("wrap");
                (1..5).for_each(|i| p.write(i, value));
                if !viewed {
                    assert!(!p.refresh(), "level 0 is not viewed");
                }
                super::super::memory::unwrap(p.mem + PAGE, 4 * PAGE);
                p.view(0);
                p.refresh();
                // As `xmem` does for what is left of the view.
                crate::physical_remnant_metal(p.mem + PAGE, 4 * PAGE, w.handle, PAGE, w.gpu + PAGE as u64, 0, 1);
                p.refresh();
                assert_eq!((p.texels(0), p.texels(1)), ([value; 4], [0x10; 4]), "viewed: {viewed}");
                drop(p);
                m.release(w.handle);
            }
        }
        // The only mapped page of a level, zeros so far.
        let p = Paged::new(m, false, true);
        p.view(0);
        p.map(1, 0);
        assert!(!p.refresh(), "zeros");
        let w = m.wrap(p.mem as *const u8, Paged::LEN).expect("wrap");
        super::super::memory::unwrap(p.mem + PAGE, PAGE);
        p.write(1, 0x22);
        p.refresh();
        crate::physical_remnant_metal(p.mem + PAGE, PAGE, w.handle, PAGE, w.gpu + PAGE as u64, 0, 1);
        p.refresh();
        assert_eq!(p.texels(0), [0x22, 0, 0, 0]);
        drop(p);
        m.release(w.handle);
        assert_eq!(m.errors(), 0);
    }

    /// Writes to a level finer than any viewed are uploaded once a view
    /// shows it: after a first check that found nothing mapped, and after an
    /// upload of the whole texture while nothing viewed it.
    #[test]
    fn a_level_written_before_it_is_viewed_is_uploaded_when_it_is() {
        let name = "a_level_written_before_it_is_viewed_is_uploaded_when_it_is";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let p = Paged::new(m, false, false);
        p.view(1);
        assert!(!p.refresh(), "nothing is mapped");
        (0..5).for_each(|i| p.map(i, 0x10 + i as u8));
        assert!(p.refresh());
        assert_eq!(p.texels(1), [0x10; 4]);
        p.view(0);
        assert!(p.refresh(), "level 0 is viewed");
        assert_eq!(p.texels(0), [0x11, 0x12, 0x13, 0x14]);
        drop(p);

        let p = Paged::new(m, true, false);
        assert!(p.refresh(), "not viewed yet: all of it");
        p.view(1);
        p.write(2, 0x22);
        assert!(!p.refresh(), "level 0 is not viewed");
        p.view(0);
        assert!(p.refresh(), "level 0 is viewed");
        assert_eq!((p.texels(0), p.texels(1)), ([0x11, 0x22, 0x13, 0x14], [0x10; 4]));
        drop(p);

        // Written, then all unmapped, before the view: zeros mapped there
        // afterwards replace the first upload's texels.
        let p = Paged::new(m, true, false);
        assert!(p.refresh());
        p.view(1);
        p.write(2, 0x22);
        assert!(!p.refresh());
        (1..5).for_each(|i| p.unmap(i));
        p.view(0);
        let keep = crate::mac_switches::keep_unmapped_texels();
        assert_eq!(p.refresh(), !keep, "nothing of level 0 is mapped");
        (1..5).for_each(|i| p.map(i, 0));
        assert_eq!(p.refresh(), keep);
        assert_eq!(p.texels(0), [0; 4]);
        assert_eq!(m.errors(), 0);
    }

    /// One allocation of staging memory fails for the first of two changed
    /// levels, or for some rows of one: the other is uploaded all the same,
    /// and a later pass uploads what failed, though nothing is written again.
    #[test]
    fn a_level_without_staging_memory_is_uploaded_by_a_later_pass() {
        let name = "a_level_without_staging_memory_is_uploaded_by_a_later_pass";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let p = Paged::new(m, true, false);
        TEST_NO_STAGING.set(true);
        assert!(p.refresh(), "level 1 is uploaded");
        // Level 0 holds whatever its memory held.
        assert_eq!(p.texels(1), [0x10; 4]);
        assert!(p.refresh(), "level 0 is tried again");
        assert_eq!(p.texels(0), [0x11, 0x12, 0x13, 0x14]);
        assert!(!p.refresh(), "nothing is left to upload");

        (0..5).for_each(|i| p.write(i, 0x20 + i as u8));
        TEST_NO_STAGING.set(true);
        assert!(p.refresh());
        assert_eq!((p.texels(0), p.texels(1)), ([0x11, 0x12, 0x13, 0x14], [0x20; 4]));
        assert!(p.refresh());
        assert_eq!(p.texels(0), [0x21, 0x22, 0x23, 0x24]);

        p.write(1, 0x31);
        TEST_NO_STAGING.set(true);
        assert!(!p.refresh(), "its rows are all there is to upload");
        assert!(p.refresh());
        assert_eq!((p.texels(0), p.texels(1)), ([0x31, 0x22, 0x23, 0x24], [0x20; 4]));
        assert!(!p.refresh());
        assert_eq!(m.errors(), 0);
    }

    /// A finer level first viewed while the first upload runs, which passes
    /// it over, is uploaded before the next submission.
    #[test]
    fn a_level_first_viewed_during_the_first_upload_is_uploaded() {
        let name = "a_level_first_viewed_during_the_first_upload_is_uploaded";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let p = Paged::new(m, true, false);
        p.view(1);
        let tex = p.tex.clone();
        TEST_AFTER_MIN_MIP.set(Some(Box::new(move || note_viewed_mip(&tex, 0))));
        assert!(p.refresh());
        // Level 0 holds whatever its memory held.
        assert_eq!(p.texels(1), [0x10; 4]);
        let queued = UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|t| Arc::ptr_eq(t, &p.tex));
        p.unqueue();
        assert!(queued, "for the next submission");
        assert!(p.refresh());
        assert_eq!(p.texels(0), [0x11, 0x12, 0x13, 0x14]);
        assert!(!p.refresh(), "nothing is left to upload");
        assert_eq!(m.errors(), 0);
    }
}
