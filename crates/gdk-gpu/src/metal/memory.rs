//! mac: title memory as Metal buffers, with no copy (`MACBOX_GPU=metal`).
//!
//! Each committed range of GPU-visible title memory is wrapped once as a
//! shared, untracked Metal buffer over the same pages
//! (`newBufferWithBytesNoCopy`), and stays resident. Metal refuses a wrap
//! over pages that are not committed (Wine maps them with no access), so a
//! wrap covers one commit: the title's `XMemVirtualAlloc` commits, our own
//! allocations the GPU reads, and mapped physical-page views. A wrap goes
//! before its memory is released or unmapped.
//!
//! The GPU address of title address `va` is its wrap's GPU address plus its
//! offset there ([`translate`]); a range that runs past its wrap's end has
//! no single GPU address, and is counted ([`crossings`]). Shaders that read
//! memory at addresses they compute find its wrap through the page table
//! (`super::pages`), which wraps enter as they come and go.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Duration;

use super::Handle;
use crate::parts::{self, Apart, PartLock, ShortHash};

/// One wrapped range.
#[derive(Debug)]
pub(crate) struct Wrap {
    pub(crate) len: usize,
    pub(crate) handle: Handle,
    /// Byte offset of this wrap's start within `handle` (0 for standalone
    /// wraps, non-zero for mapped views backed by a physical-section buffer).
    pub(crate) base_offset: usize,
    pub(crate) gpu: u64,
    /// Its id in the page tables (none: they had no room).
    pub(crate) id: Option<u32>,
    /// Unique wrap instance id (used by `descriptor::metal::USES` and `TYPED`
    /// so unmapping one mapped view of a shared section invalidates only that
    /// view's heap slots and typed views).
    pub(crate) wrap_id: u64,
    /// True if this wrap owns `handle` and must bury it on unwrap; false for
    /// views/virtual spans sharing a `PhysicalHeap` backing buffer.
    pub(crate) owned: bool,
    /// Made by [`cover_committed`] around a view, not for the memory's owner:
    /// it may cover part of an allocation, or several.
    pub(crate) on_demand: bool,
    /// True once `translate` or `span` handed out this wrap to GPU work.
    pub(crate) touched: AtomicBool,
    /// Frame when this wrap or span was last returned to GPU work (for cold span eviction).
    pub(crate) last_used: AtomicU64,
}

/// Monotonic unique id for every wrap and span instance.
static NEXT_WRAP_ID: AtomicU64 = AtomicU64::new(1);

fn next_wrap_id() -> u64 {
    NEXT_WRAP_ID.fetch_add(1, Ordering::Relaxed)
}

/// Wraps by their start.
static WRAPS: PartLock<BTreeMap<usize, Wrap>> = PartLock::new(BTreeMap::new());
/// Ranges asked for that ran past their wrap, and lookups that found none.
static CROSSINGS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Bytes wrapped now, wraps Metal refused, and wrap-addition epoch (for
/// descriptor heaps to retry forgotten slots only after new memory arrives).
static WRAPPED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WRAP_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Incremented whenever any touched wrap or span is removed/replaced; paired
/// with [`REMOVED_RING`] so `queue::pump` skips `stream.resolved` unless one
/// of the segment's own `wrap_id`s was removed.
static UNMAP_EPOCH: AtomicU64 = AtomicU64::new(1);
/// Incremented whenever a new wrap lands immediately adjacent to a touched wrap
/// (only segments with a clipped root view or miss care).
static GROW_EPOCH: AtomicU64 = AtomicU64::new(1);

const REMOVED_RING_LEN: usize = 8192;

struct RemovedRing {
    epoch: u64,
    entries: [(u64, u64); REMOVED_RING_LEN],
}

static REMOVED_RING: RwLock<RemovedRing> = RwLock::new(RemovedRing {
    epoch: 1,
    entries: [(0, 0); REMOVED_RING_LEN],
});

struct GrowRing {
    epoch: u64,
    entries: [(u64, usize); REMOVED_RING_LEN],
}

static GROW_RING: RwLock<GrowRing> = RwLock::new(GrowRing {
    epoch: 1,
    entries: [(0, 0); REMOVED_RING_LEN],
});

fn note_grown_wrap(at: usize) {
    let mut ring = GROW_RING.write().unwrap_or_else(|e| e.into_inner());
    ring.epoch = ring.epoch.wrapping_add(1);
    let slot = (ring.epoch as usize) & (REMOVED_RING_LEN - 1);
    ring.entries[slot] = (ring.epoch, at);
    GROW_EPOCH.store(ring.epoch, Ordering::Release);
}

fn note_removed_wraps(wrap_ids: &[u64]) {
    if wrap_ids.is_empty() {
        return;
    }
    let mut ring = REMOVED_RING.write().unwrap_or_else(|e| e.into_inner());
    for &wid in wrap_ids {
        ring.epoch = ring.epoch.wrapping_add(1);
        let slot = (ring.epoch as usize) & (REMOVED_RING_LEN - 1);
        ring.entries[slot] = (ring.epoch, wid);
    }
    UNMAP_EPOCH.store(ring.epoch, Ordering::Release);
}

/// Incremented each time a new wrap is added.
pub(crate) fn wrap_epoch() -> u64 {
    WRAP_EPOCH.load(Ordering::Acquire)
}

/// Current `(unmap_epoch, grow_epoch)` snapshot for segment validation and
/// recording caches.
pub(crate) fn epochs() -> (u64, u64) {
    (UNMAP_EPOCH.load(Ordering::Acquire), GROW_EPOCH.load(Ordering::Acquire))
}

/// Returns `true` if every wrap/span recorded in `pins` at `(unmap_epoch,
/// grow_epoch)` is still valid and unchanged so `queue::pump` can skip
/// re-resolving the segment's stream.
pub(crate) fn segment_valid(pins: &Pins, unmap_epoch: u64, grow_epoch: u64) -> bool {
    if unmap_epoch == 0 || pins.had_miss {
        return false;
    }
    if !pins.short_root_ends.is_empty() {
        let cur_grow = GROW_EPOCH.load(Ordering::Acquire);
        if cur_grow != grow_epoch {
            if cur_grow.saturating_sub(grow_epoch) > REMOVED_RING_LEN as u64 {
                return false;
            }
            let ring = GROW_RING.read().unwrap_or_else(|e| e.into_inner());
            if ring.epoch.saturating_sub(grow_epoch) > REMOVED_RING_LEN as u64 {
                return false;
            }
            for e in (grow_epoch + 1)..=ring.epoch {
                let (ep, at) = ring.entries[(e as usize) & (REMOVED_RING_LEN - 1)];
                if ep != e || pins.short_root_ends.contains(&at) {
                    return false;
                }
            }
        }
    }
    let cur = UNMAP_EPOCH.load(Ordering::Acquire);
    if cur == unmap_epoch {
        return true;
    }
    if cur.saturating_sub(unmap_epoch) > REMOVED_RING_LEN as u64 {
        return false;
    }
    let ring = REMOVED_RING.read().unwrap_or_else(|e| e.into_inner());
    if ring.epoch.saturating_sub(unmap_epoch) > REMOVED_RING_LEN as u64 {
        return false;
    }
    for e in (unmap_epoch + 1)..=ring.epoch {
        let (ep, wid) = ring.entries[(e as usize) & (REMOVED_RING_LEN - 1)];
        if ep != e || pins.wrap_ids.contains(&wid) {
            return false;
        }
    }
    true
}

/// Where `va` is: its wrap's handle, its offset in that buffer (`offset`), its
/// offset from the wrap's start (`wrap_offset`, matching `pages::Table` pairs),
/// its GPU address, and the bytes left in the wrap from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) handle: Handle,
    pub(crate) offset: u64,
    pub(crate) wrap_offset: u64,
    pub(crate) gpu: u64,
    pub(crate) left: usize,
    /// The wrap's page-table id (`super::pages`).
    pub(crate) id: Option<u32>,
    /// Unique instance id of the wrap or span that produced this place.
    pub(crate) wrap_id: u64,
}

#[inline]
fn touch_used(w: &Wrap) {
    let f = crate::frame::current();
    if w.last_used.load(Ordering::Relaxed) != f {
        w.last_used.store(f, Ordering::Relaxed);
    }
}

fn place_in(start: usize, w: &Wrap, va: usize) -> Place {
    let offset = va - start;
    if !w.touched.load(Ordering::Relaxed) {
        w.touched.store(true, Ordering::Release);
    }
    touch_used(w);
    Place {
        handle: w.handle,
        offset: (w.base_offset + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w.gpu + offset as u64,
        left: w.len - offset,
        id: w.id,
        wrap_id: w.wrap_id,
    }
}

fn find(map: &BTreeMap<usize, Wrap>, va: usize) -> Option<Place> {
    let (&start, w) = map.range(..=va).next_back()?;
    (va - start < w.len).then(|| place_in(start, w, va))
}

/// Returns the exclusive end address of the live wrap containing `at`, if any.
/// Used by descriptor-heap sync to avoid per-page `VirtualQuery` syscalls when
/// write-watch page protections split an `XMemVirtualAlloc` region into 64 KiB
/// fragments.
pub(crate) fn wrapped_run_end(at: usize) -> Option<usize> {
    let map = WRAPS.read();
    let (&start, w) = map.range(..=at).next_back()?;
    let end = start.saturating_add(w.len);
    (at < end).then_some(end)
}

/// The first address in `[va, va + len)` no wrap holds, found by walking from
/// the wrap holding `va` to the wrap that starts where it ends, and so on;
/// `None` where wraps hold all of it. Where a view of the range is cut short,
/// this is the page a wrap must arrive on for the view to be made whole.
pub(crate) fn first_gap(va: u64, len: u64) -> Option<u64> {
    let map = WRAPS.read();
    let end = va.saturating_add(len);
    let mut at = va;
    while at < end {
        match map.range(..=at as usize).next_back() {
            Some((&start, w)) if (at as usize) - start < w.len => at = (start + w.len) as u64,
            _ => return Some(at),
        }
    }
    None
}

/// A live wrap near an address no wrap holds: its start, its length, and the
/// gap in bytes between it and that address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Neighbour {
    pub(crate) base: usize,
    pub(crate) len: usize,
    pub(crate) distance: usize,
}

/// The nearest live wraps wholly below and wholly above `va` (diagnostics for
/// views refused outside any wrap).
pub(crate) fn wrap_neighbours(va: usize) -> (Option<Neighbour>, Option<Neighbour>) {
    neighbours_in(&WRAPS.read(), va)
}

fn neighbours_in(map: &BTreeMap<usize, Wrap>, va: usize) -> (Option<Neighbour>, Option<Neighbour>) {
    let below = map.range(..=va).next_back().map(|(&base, w)| Neighbour {
        base,
        len: w.len,
        distance: va.saturating_sub(base.saturating_add(w.len)),
    });
    let above = va
        .checked_add(1)
        .and_then(|next| map.range(next..).next())
        .map(|(&base, w)| Neighbour { base, len: w.len, distance: base - va });
    (below, above)
}

/// Where title address `va` (`len` bytes from it) is now, for a recorded
/// command submitted again (`stream::Stream::resolved`): its buffer, the
/// offset in it, the GPU address, and its page-table id; memory no wrap
/// holds, our scratch. Pins the wrap if called inside [`collecting`].
pub(crate) fn resolve(va: u64, len: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate(va, len) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Resolves a root SRV/UAV read through a heap pair slot (`ROOT_SRV_VIEW` /
/// `ROOT_UAV_VIEW` / `ROOT_VIEW_OFFSET`), spanning contiguous mapped wraps so
/// shaders reading past a single 64 KiB physical-page view stay in bounds.
pub(crate) fn resolve_root_view(va: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate_root_view(va) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Bytes in one root-view chunk. A shader that follows pointers through a
/// root SRV/UAV only sees `2 *` this many bytes of a larger buffer. The
/// default is 16 MiB (a 32 MiB window). `MACBOX_ROOT_VIEW_MB`, a power of
/// two, widens it: indirect light that walks a large structure then finds
/// the nodes, and that walk is what the frame time pays for.
fn root_view_chunk() -> u64 {
    static CHUNK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        let mb = match std::env::var("MACBOX_ROOT_VIEW_MB") {
            Ok(v) => match v.trim().parse::<u64>().ok().filter(|m| *m >= 1 && m.is_power_of_two()) {
                Some(mb) => mb,
                None => {
                    tracing::warn!(value = v, "MACBOX_ROOT_VIEW_MB is not a power of two; root views stay at 16 MiB");
                    16
                }
            },
            Err(_) => 16,
        };
        if mb != 16 {
            tracing::info!(
                mb,
                "MACBOX_ROOT_VIEW_MB: root views and title-memory walks cover this many MiB, and twice that in all"
            );
        }
        mb << 20
    })
}

/// Inclusive-exclusive byte range a root view at `va` may span. `buf` is the
/// title buffer holding `va`, when one is known. A buffer of at most two
/// chunks is covered whole; a larger one, or an address in no buffer, is
/// the aligned chunk around `va` plus the next chunk.
fn root_view_limits(va: u64, buf: Option<(u64, u64)>, chunk: u64) -> (usize, usize) {
    let max_buf = chunk.saturating_mul(2);
    match buf {
        Some((start, len)) if len <= max_buf => (start as usize, start.saturating_add(len) as usize),
        Some((start, len)) => {
            let end = start.saturating_add(len);
            let lo = (va & !(chunk - 1)).max(start);
            let hi = lo.saturating_add(max_buf).min(end);
            (lo as usize, hi as usize)
        }
        None => {
            let lo = va & !(chunk - 1);
            (lo as usize, lo.saturating_add(max_buf) as usize)
        }
    }
}

/// Pages a pointer walk from `va` should be given when [`root_view_chunk`] is
/// wider than the default. None at 16 MiB: those walks keep the 4 MiB loose
/// window. The span matches a root view of an address in no known buffer.
/// A walk through title memory reads the page table, not the root view's
/// buffer, so naming only the view leaves every page past that window as a miss.
pub(crate) fn root_loose_window(va: u64) -> Option<(u64, u64)> {
    loose_window_for(va, root_view_chunk())
}

fn loose_window_for(va: u64, chunk: u64) -> Option<(u64, u64)> {
    if chunk <= 16 << 20 {
        return None;
    }
    let (lo, hi) = root_view_limits(va, None, chunk);
    let start = lo as u64;
    let len = (hi as u64).saturating_sub(start);
    (len > 0).then_some((start, len))
}

/// Translates `va` for a root SRV/UAV bound through a descriptor-heap pair:
/// if adjacent mapped wraps continue past `va`'s wrap (e.g. 64 KiB XMem
/// physical-page views of a larger vertex/compute buffer), spans the
/// contiguous mapped run (up to the enclosing title buffer or the window
/// from [`root_view_limits`], stopping at any unmapped gap) and ensures the
/// span has a heap pair slot (`Place::id`).
pub(crate) fn translate_root_view(va: u64) -> Option<Place> {
    let chunk = root_view_chunk();
    let buf = crate::shadow::buffer_holding(va, 1);
    let (lo_limit, hi_limit) = root_view_limits(va, buf, chunk);
    let va_u = va as usize;
    let map = WRAPS.read();
    let (&first, w) = match map.range(..=va_u).next_back() {
        Some((s, w)) if va_u - *s < w.len => (s, w),
        _ => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            return None;
        }
    };
    let first_end = first + w.len;
    // Fast path: this single wrap already reaches `hi_limit`, or no adjacent
    // wrap follows it. Use its existing wrap + page-table pair directly.
    let (found, short_root_end) = if first_end >= hi_limit || !map.contains_key(&first_end) {
        (Some(place_in(first, w, va_u)), (first_end < hi_limit).then_some(first_end))
    } else {
        // Fast path for multi-wrap root views: if an existing span with a pair
        // id already covers `va` and reaches `hi_limit` (or ends at a gap),
        // use it directly without walking hundreds of 64 KiB wraps.
        let fast_span = {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
            let lowest = va_u.saturating_sub(max_len);
            spans
                .range((lowest, 0)..=(va_u, usize::MAX))
                .rev()
                .find(|&(&(s, l), w)| {
                    s + l > va_u && w.id.is_some() && (s + l >= hi_limit || !map.contains_key(&(s + l)))
                })
                .map(|(&(s, l), w)| {
                    touch_used(w);
                    let offset = va_u - s;
                    (
                        Place {
                            handle: w.handle,
                            offset: (w.base_offset + offset) as u64,
                            wrap_offset: offset as u64,
                            gpu: w.gpu + offset as u64,
                            left: w.len - offset,
                            id: w.id,
                            wrap_id: w.wrap_id,
                        },
                        (s + l < hi_limit).then_some(s + l),
                    )
                })
        };
        if let Some((p, short_end)) = fast_span {
            (Some(p), short_end)
        } else {
            // Walk forward over contiguous mapped wraps up to `hi_limit`, stopping
            // cleanly at the first unmapped gap rather than failing.
            let mut run_end = first_end;
            while run_end < hi_limit {
                let Some(next) = map.get(&run_end) else { break };
                run_end += next.len;
            }
            let short_end = (run_end < hi_limit).then_some(run_end);
            (span_for_root_view(&map, va_u, first, run_end, lo_limit).or_else(|| Some(place_in(first, w, va_u))), short_end)
        }
    };
    if let Some(end) = short_root_end {
        note_short_root(end);
    }
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
    }
    found
}

/// Finds or builds a span covering `[va, run_end)` with an allocated heap pair
/// id, extending backward to contiguous wraps down to `lo_limit` so all root
/// views in the same chunk share one span. When the required run crosses
/// physical-heap sections (`!same_section` on `!owned` slices), coalesces
/// across an aligned 8 MiB chunk so adjacent buffers share one `MTLBuffer`.
/// Under `WRAPS`' read lock (`map`).
fn span_for_root_view(map: &BTreeMap<usize, Wrap>, va: usize, first: usize, run_end: usize, lo_limit: usize) -> Option<Place> {
    const ROOT_COALESCE: usize = 8 << 20;
    let place_of = |start: usize, w: &Wrap| {
        touch_used(w);
        let offset = va - start;
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    };
    let find_key = |spans: &BTreeMap<(usize, usize), Wrap>, end: usize| -> Option<(usize, usize)> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if end.saturating_sub(va) > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end).map(|(&k, _)| k)
    };
    // Read fast path: existing span already covers `[va, run_end)`.
    let need_pair_upgrade = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = &spans[&key];
            if w.id.is_some() {
                return Some(place_of(key.0, w));
            }
            true
        } else {
            false
        }
    };
    if need_pair_upgrade {
        let mut spans = spans_changing();
        if let Some(key) = find_key(&spans, run_end) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            return Some(place_of(key.0, w));
        }
    }
    // Extend backward to contiguous wraps down to `lo_limit` so nearby meshes
    // share one span.
    let mut run_start = first;
    while run_start > lo_limit {
        let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
        if prev_start + prev.len != run_start || prev_start < lo_limit {
            break;
        }
        run_start = prev_start;
    }
    let first_wrap = map.get(&run_start)?;
    if !first_wrap.touched.load(Ordering::Relaxed) {
        first_wrap.touched.store(true, Ordering::Release);
    }
    let (first_handle, first_base, first_gpu) = (first_wrap.handle, first_wrap.base_offset, first_wrap.gpu);
    let mut same_section = true;
    let mut all_slices = !first_wrap.owned;
    let mut next_base = first_base + first_wrap.len;
    let mut cur = run_start + first_wrap.len;
    while cur < run_end {
        let Some(next) = map.get(&cur) else { break };
        if !next.touched.load(Ordering::Relaxed) {
            next.touched.store(true, Ordering::Release);
        }
        if next.owned {
            all_slices = false;
        }
        if next.handle != first_handle || next.base_offset != next_base {
            same_section = false;
        }
        next_base = next.base_offset + next.len;
        cur += next.len;
    }
    let orig_start = run_start;
    let orig_end = cur;
    // If we already must make an owned `MTLBuffer` wrap across physical-page
    // slices, coalesce across the aligned 8 MiB chunk (stopping at gaps or
    // non-slice wraps) so adjacent buffers share one residency allocation.
    if !same_section && all_slices && cur.saturating_sub(run_start) < ROOT_COALESCE {
        let chunk_lo = run_start & !(ROOT_COALESCE - 1);
        let chunk_hi = chunk_lo.saturating_add(ROOT_COALESCE).max(cur);
        while run_start > chunk_lo {
            let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
            if prev.owned || prev_start + prev.len != run_start || prev_start < chunk_lo {
                break;
            }
            if !prev.touched.load(Ordering::Relaxed) {
                prev.touched.store(true, Ordering::Release);
            }
            run_start = prev_start;
        }
        while cur < chunk_hi {
            let Some(next) = map.get(&cur) else { break };
            if next.owned || cur.saturating_add(next.len) > chunk_hi {
                break;
            }
            if !next.touched.load(Ordering::Relaxed) {
                next.touched.store(true, Ordering::Release);
            }
            cur += next.len;
        }
    }
    let mut run_len = cur - run_start;
    if cur <= va {
        return None;
    }
    let now = crate::frame::current();
    let (mut wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                on_demand: false,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        let made = match wrap_writable(m, run_start, run_len) {
            Some(made) => made,
            None if (run_start, cur) != (orig_start, orig_end) => {
                // Coalescing crossed an incompatible VM region boundary; fall
                // back to the exact un-extended range `[orig_start, orig_end)`.
                run_start = orig_start;
                cur = orig_end;
                run_len = cur - run_start;
                wrap_writable(m, run_start, run_len)?
            }
            None => return None,
        };
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                on_demand: false,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            Some((m, made.handle)),
        )
    };
    let existing = {
        let mut spans = spans_changing();
        if let Some(key) = find_key(&spans, cur) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(key.0, w))
        } else if let Some(w) = spans.get_mut(&(run_start, run_len)) {
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(run_start, w))
        } else {
            wrap.id = super::pages::add_pair(wrap.gpu, run_len as u64);
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            let p = place_of(run_start, &wrap);
            spans.insert((run_start, run_len), wrap);
            return Some(p);
        }
    };
    if let Some((m, handle)) = new_handle {
        m.release(handle);
    }
    existing
}

/// Selects spans eligible for background eviction:
/// 1. Any span strictly contained inside another span in `entries` once unused
///    for at least 4 frames (owned) or 30 frames (virtual).
/// 2. Cold owned spans unused for at least `min_age` frames when total
///    remaining owned spans exceed `owned_bytes_limit` or `owned_count_limit`.
///
/// `is_pinned` names spans a live descriptor still uses. They are never
/// picked, so they cannot spend `max_evict` on calls that cannot evict them.
/// They still count as live owned bytes and entries.
fn select_evictable_spans(
    entries: &[(usize, usize, bool, u64)],
    frame: u64,
    min_age: u64,
    owned_bytes_limit: u64,
    owned_count_limit: usize,
    max_evict: usize,
    is_pinned: &mut dyn FnMut(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    if entries.is_empty() || max_evict == 0 {
        return Vec::new();
    }
    let mut sorted: Vec<(usize, usize, bool, u64)> = entries.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut live_owned: Vec<(u64, usize, usize)> = Vec::new();
    let mut owned_bytes = 0u64;
    let mut max_end = 0usize;
    for &(s, l, owned, last_used) in &sorted {
        let end = s.saturating_add(l);
        let age = frame.saturating_sub(last_used);
        if end <= max_end && age >= if owned { 4 } else { 30 } && out.len() < max_evict && !is_pinned(s, l) {
            out.push((s, l));
            continue;
        }
        if end > max_end {
            max_end = end;
        }
        if owned {
            owned_bytes = owned_bytes.saturating_add(l as u64);
            live_owned.push((last_used, s, l));
        }
    }
    if out.len() < max_evict && (owned_bytes > owned_bytes_limit || live_owned.len() > owned_count_limit) {
        live_owned.sort_unstable_by_key(|&(lu, _, _)| lu);
        let mut rem_count = live_owned.len();
        for (lu, s, l) in live_owned {
            if out.len() >= max_evict || (owned_bytes <= owned_bytes_limit && rem_count <= owned_count_limit) {
                break;
            }
            if frame.saturating_sub(lu) >= min_age && !is_pinned(s, l) {
                out.push((s, l));
                owned_bytes = owned_bytes.saturating_sub(l as u64);
                rem_count -= 1;
            }
        }
    }
    out
}

/// Evicts subsumed and cold owned spans that have no live descriptor-heap uses,
/// keeping `MTLResidencySet` bounded during long streaming / driving sessions
/// without ever invalidating active descriptor slots. Takes `slice` of them
/// at a time, so a submission or a heap sync waiting for [`BUILDING`] gets in
/// between.
fn evict_cold_spans(frame: u64, slice: usize) {
    const OWNED_BYTES_LIMIT: u64 = 64 << 20;
    const OWNED_COUNT_LIMIT: usize = 32;
    const MAX_EVICT: usize = 256;
    let candidates = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if spans.is_empty() {
            return;
        }
        let snap: Vec<(usize, usize, bool, u64)> = spans
            .iter()
            .map(|(&(s, l), w)| (s, l, w.owned, w.last_used.load(Ordering::Relaxed)))
            .collect();
        let owned_cnt = snap.iter().filter(|x| x.2).count();
        let min_age = if owned_cnt > 256 { 90 } else { 180 };
        // Same lock order as the removal pass below: SPANS before
        // descriptor::metal. A snapshot: the removal pass asks again under
        // BUILDING.write, and asking changes nothing (`has_live_uses`).
        let mut is_pinned = |s: usize, l: usize| spans.get(&(s, l)).is_some_and(|w| crate::descriptor::metal::has_live_uses(w.wrap_id));
        select_evictable_spans(&snap, frame, min_age, OWNED_BYTES_LIMIT, OWNED_COUNT_LIMIT, MAX_EVICT, &mut is_pinned)
    };
    for (i, keys) in candidates.chunks(slice.max(1)).enumerate() {
        if i > 0 {
            std::thread::yield_now();
        }
        remove_cold_spans(frame, keys);
    }
}

/// Removes the spans `keys` of [`evict_cold_spans`] that are still cold.
fn remove_cold_spans(frame: u64, keys: &[(usize, usize)]) {
    let mut retired: Vec<Wrap> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut views: Vec<std::sync::Arc<crate::descriptor::metal::TypedView>> = Vec::new();
    let mut removed_wrap_ids: Vec<u64> = Vec::new();
    {
        // Lock order: `BUILDING.write` -> `SPANS.write` -> `descriptor::metal`.
        let _building = BUILDING.write();
        let mut spans = spans_changing();
        for key in keys {
            let Some(w) = spans.get(key) else { continue };
            let min_age = if w.owned { 4 } else { 30 };
            if frame.saturating_sub(w.last_used.load(Ordering::Relaxed)) < min_age {
                continue;
            }
            if crate::descriptor::metal::has_live_uses(w.wrap_id) {
                continue;
            }
            if let Some(w) = spans.remove(key) {
                views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if let Some(id) = w.id {
                    ids.push(id);
                }
                removed_wrap_ids.push(w.wrap_id);
                if w.owned {
                    retired.push(w);
                }
            }
        }
        if !retired.is_empty() || !ids.is_empty() {
            let new_max = spans.keys().map(|&(_, l)| l as u64).max().unwrap_or(0);
            SPAN_MAX.store(new_max, Ordering::Relaxed);
        }
        // Under BUILDING.write, as the unwrap paths do: a pump holding
        // BUILDING.read across segment_valid and its enqueue cannot reuse a
        // segment that pinned a span removed here before the epoch moves.
        note_removed_wraps(&removed_wrap_ids);
    }
    drop(views);
    for w in &retired {
        bury_wrap(w);
    }
    if !ids.is_empty() {
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            let live: Vec<u32> = ids.into_iter().filter(|&id| super::pages::unmap_pair(id)).collect();
            super::pages::free_ids(&live);
        } else {
            DEFERRED_UNMAP_PAIRS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, ids));
        }
    }
}

/// Spans: one wrap over a run of adjacent wraps, made for ranges that cross
/// wraps (the title's GPU heaps are physical pages the runtime maps one
/// 64 KiB view at a time, each its own wrap, so a buffer there spans many;
/// Metal takes one wrap over adjacent mapped views). Keyed by `(start, len)`
/// so a longer span from the same start never orphans a shorter one;
/// released with the first of their wraps that goes. Changed under `WRAPS`'
/// lock.
static SPANS: RwLock<BTreeMap<(usize, usize), Wrap>> = RwLock::new(BTreeMap::new());
/// Raised under [`SPANS`]' lock whenever they may change ([`OwnSpans`]).
static SPANS_TURN: AtomicU64 = AtomicU64::new(1);

fn spans_changing() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(usize, usize), Wrap>> {
    let spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
    SPANS_TURN.fetch_add(1, Ordering::Release);
    spans
}
/// The longest span made: one starting further below an address cannot hold it.
static SPAN_MAX: AtomicU64 = AtomicU64::new(0);

const WRAP_CACHE_SETS: usize = 32;

#[derive(Clone, Copy, Default)]
struct CachedWrap {
    stamp: u64,
    start: u64,
    end: u64,
    base_offset: u64,
    base_gpu: u64,
    handle: Handle,
    id: Option<u32>,
    wrap_id: u64,
    is_single: bool,
}

impl CachedWrap {
    const EMPTY: Self = Self {
        stamp: 0,
        start: 0,
        end: 0,
        base_offset: 0,
        base_gpu: 0,
        handle: 0,
        id: None,
        wrap_id: 0,
        is_single: false,
    };

    #[inline]
    fn lookup(&self, stamp: u64, va: u64, end_need: u64) -> Option<(Place, bool)> {
        if self.stamp == stamp && va >= self.start && end_need <= self.end {
            let d = va - self.start;
            Some((
                Place {
                    handle: self.handle,
                    offset: self.base_offset + d,
                    wrap_offset: d,
                    gpu: self.base_gpu + d,
                    left: (self.end - va) as usize,
                    id: self.id,
                    wrap_id: self.wrap_id,
                },
                self.is_single,
            ))
        } else {
            None
        }
    }
}

struct WrapCache {
    active: u32,
    stamp: u64,
    mru: CachedWrap,
    sets: [[CachedWrap; 2]; WRAP_CACHE_SETS],
}

impl WrapCache {
    const fn new() -> Self {
        Self {
            active: 0,
            stamp: 0,
            mru: CachedWrap::EMPTY,
            sets: [[CachedWrap::EMPTY; 2]; WRAP_CACHE_SETS],
        }
    }
}

thread_local! {
    static WRAP_CACHE: std::cell::RefCell<WrapCache> = const { std::cell::RefCell::new(WrapCache::new()) };
}

/// `MACBOX_OWN_SPAN_CACHE=1` for all threads, the benchmark's
/// (`descriptor::span_bench`).
#[cfg(test)]
pub(crate) static KEEP_OWN_SPANS: AtomicBool = AtomicBool::new(false);

/// Scoped guard activating the thread-local wrap translation cache (1-entry MRU
/// + 64-entry 2-way set-associative, generation-stamped). It keeps wraps and
/// spans that are slices of one buffer, whose addresses are the wraps' own. A
/// span that is a buffer of its own is left out: it would answer for every
/// range inside it, also one that a single wrap holds, at its own address and
/// not the wrap's (see [`doubled_in`]), as with `MACBOX_OWN_SPAN_CACHE=1`.
/// Caller MUST hold `BUILDING.read` for the entire lifetime of this guard
/// (drop this guard before dropping `BUILDING.read`).
pub(crate) struct WrapCacheGuard;

impl WrapCacheGuard {
    pub(crate) fn enter() -> Self {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.active == 0 {
                c.stamp = c.stamp.wrapping_add(1);
                if c.stamp == 0 {
                    c.stamp = 1;
                    c.mru.stamp = 0;
                    for set in &mut c.sets {
                        set[0].stamp = 0;
                        set[1].stamp = 0;
                    }
                }
            }
            c.active += 1;
        });
        Self
    }
}

impl Drop for WrapCacheGuard {
    fn drop(&mut self) {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            c.active = c.active.saturating_sub(1);
        });
    }
}

/// The place of `va`, if it is in a wrap; `len` bytes from it lie in one
/// wrap, or in a span made over the run of adjacent wraps holding them
/// (else counted in [`crossings`], and the place in the first wrap given).
/// When called inside [`collecting`], pins the returned wrap while holding
/// `WRAPS`' read lock so a concurrent `unwrap` cannot bury it first.
pub(crate) fn translate(va: u64, len: u64) -> Option<Place> {
    translate_checked(va, len).map(|(p, _)| p)
}

/// Whether a span that is a buffer of its own covers any of the `len` bytes
/// at `va`. ([`translate`] gives one for a range over several wraps.) Over
/// wraps that are buffers of their own it is one more buffer over their
/// memory, at other GPU addresses, and what the GPU writes at one address of
/// memory is not seen at another by work of the same time, whatever barriers
/// and fences stand between: shaders that find memory through the page table
/// read it at the wraps' addresses.
///
/// shortcut: a span that has gone since something was written through it is
/// not seen (one goes with the first of its wraps, or unused for long).
pub(crate) fn doubled_in(va: u64, len: u64) -> bool {
    let _map = WRAPS.read();
    let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
    let (va, end) = (va as usize, va.saturating_add(len) as usize);
    let lowest = va.saturating_sub(SPAN_MAX.load(Ordering::Relaxed) as usize);
    spans.range((lowest, 0)..(end, 0)).any(|(&(start, len), w)| w.owned && start + len > va)
}

/// A span that is a buffer of its own ([`doubled_in`]).
pub(crate) struct OwnSpan {
    pub(crate) gpu: u64,
    pub(crate) len: u64,
    pub(crate) va: u64,
    pub(crate) handle: Handle,
}

/// A copy of all of them.
#[derive(Default)]
pub(crate) struct OwnSpans {
    turn: u64,
    /// By GPU address.
    pub(crate) spans: Vec<OwnSpan>,
    pub(crate) handles: HashSet<Handle, ShortHash>,
}

impl OwnSpans {
    /// Copies them again if they may have changed.
    pub(crate) fn refresh(&mut self) {
        if self.turn == SPANS_TURN.load(Ordering::Acquire) {
            return;
        }
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        self.turn = SPANS_TURN.load(Ordering::Acquire);
        self.spans.clear();
        let own = spans.iter().filter(|(_, w)| w.owned);
        self.spans.extend(own.map(|(&(va, len), w)| OwnSpan { gpu: w.gpu, len: len as u64, va: va as u64, handle: w.handle }));
        self.spans.sort_unstable_by_key(|s| s.gpu);
        self.handles.clear();
        self.handles.extend(self.spans.iter().map(|s| s.handle));
    }
}

/// The GPU addresses and lengths of the pieces of the `len` bytes at `va` in
/// each wrap they lie in.
pub(crate) fn wrap_pieces(va: u64, len: u64) -> Vec<(u64, u64)> {
    let map = WRAPS.read();
    let end = va.saturating_add(len);
    let first = map.range(..=va as usize).next_back().map_or(va as usize, |(&at, _)| at);
    let piece = |(&at, w): (&usize, &Wrap)| {
        let (from, to) = (va.max(at as u64), end.min((at + w.len) as u64));
        (from < to).then(|| (w.gpu + (from - at as u64), to - from))
    };
    map.range(first..(end as usize).max(first)).filter_map(piece).collect()
}

/// Like [`translate`], also reporting whether the returned `Place` is a single
/// contiguous wrap (safe to range-cache for smaller sub-ranges while
/// `unmap_epoch` is unchanged) rather than a multi-wrap span.
pub(crate) fn translate_checked(va: u64, len: u64) -> Option<(Place, bool)> {
    if va == 0 {
        MISSES.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if let Some((hit, is_single)) = WRAP_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.active == 0 {
            return None;
        }
        let end_need = va.checked_add(len.max(1))?;
        let stamp = c.stamp;
        if let Some(p) = c.mru.lookup(stamp, va, end_need) {
            return Some(p);
        }
        let set_idx = ((va >> 16) as usize) & (WRAP_CACHE_SETS - 1);
        if let Some(p) = c.sets[set_idx][0].lookup(stamp, va, end_need) {
            c.mru = c.sets[set_idx][0];
            return Some(p);
        }
        if let Some(p) = c.sets[set_idx][1].lookup(stamp, va, end_need) {
            let e = c.sets[set_idx][1];
            c.sets[set_idx][1] = c.sets[set_idx][0];
            c.sets[set_idx][0] = e;
            c.mru = e;
            return Some(p);
        }
        None
    }) {
        collect(hit.handle, hit.wrap_id);
        return Some((hit, is_single));
    }
    let map = WRAPS.read();
    let place = find(&map, va as usize);
    let mut is_single = true;
    let mut own_buffer = false;
    let found = match place {
        Some(p) if (p.left as u64) < len => match span(&map, va as usize, len as usize) {
            Some((span, owned)) => {
                is_single = false;
                own_buffer = owned;
                Some(span)
            }
            None => {
                CROSSINGS.fetch_add(1, Ordering::Relaxed);
                note_miss();
                place
            }
        },
        None => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            None
        }
        other => other,
    };
    let own_buffer = own_buffer && !crate::mac_switches::own_span_cache();
    #[cfg(test)]
    let own_buffer = own_buffer && !KEEP_OWN_SPANS.load(Ordering::Relaxed);
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
        if !own_buffer && (p.left as u64) >= len && p.wrap_offset <= va && p.wrap_offset <= p.offset && p.wrap_offset <= p.gpu {
            WRAP_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active > 0 {
                    let start = va - p.wrap_offset;
                    let end = va.saturating_add(p.left as u64);
                    let entry = CachedWrap {
                        stamp: c.stamp,
                        start,
                        end,
                        base_offset: p.offset - p.wrap_offset,
                        base_gpu: p.gpu - p.wrap_offset,
                        handle: p.handle,
                        id: p.id,
                        wrap_id: p.wrap_id,
                        is_single,
                    };
                    let set_idx = ((va >> 16) as usize) & (WRAP_CACHE_SETS - 1);
                    if c.sets[set_idx][0].stamp == c.stamp && c.sets[set_idx][0].start == start {
                        c.sets[set_idx][0] = entry;
                    } else {
                        c.sets[set_idx][1] = c.sets[set_idx][0];
                        c.sets[set_idx][0] = entry;
                    }
                    c.mru = entry;
                }
            });
        }
    }
    found.map(|p| (p, is_single))
}

/// A span holding `[va, va + len)`: one made already, else one made now
/// over the run of adjacent wraps from the one holding `va` (`None` where a
/// gap breaks the run, or Metal refuses it), and whether it is a buffer of
/// its own. Under `WRAPS`' lock (`map`).
fn span(map: &BTreeMap<usize, Wrap>, va: usize, len: usize) -> Option<(Place, bool)> {
    let end = va.checked_add(len)?;
    let find_span = |spans: &BTreeMap<(usize, usize), Wrap>| -> Option<(Place, bool)> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if len > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        let (&(start, _), w) = spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end)?;
        touch_used(w);
        let offset = va - start;
        let place = Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        };
        Some((place, w.owned))
    };
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            return Some(p);
        }
    }
    // The run: wraps each starting where the last ended, up to `end`.
    let (&first, w) = map.range(..=va).next_back()?;
    if !w.touched.load(Ordering::Relaxed) {
        w.touched.store(true, Ordering::Release);
    }
    let first_handle = w.handle;
    let first_base = w.base_offset;
    let first_gpu = w.gpu;
    let mut same_section = true;
    let mut all_slices = !w.owned;
    let mut next_base = w.base_offset + w.len;
    let mut run_end = first + w.len;
    while run_end < end {
        match map.get(&run_end) {
            Some(next) => {
                if !next.touched.load(Ordering::Relaxed) {
                    next.touched.store(true, Ordering::Release);
                }
                if next.owned {
                    all_slices = false;
                }
                if next.handle != first_handle || next.base_offset != next_base {
                    same_section = false;
                }
                next_base = next.base_offset + next.len;
                run_end += next.len;
            }
            None => return None,
        }
    }
    let mut run_start = first;
    let orig_start = first;
    let orig_end = run_end;
    // When a range crosses physical-page sections (`!same_section` on `!owned`
    // slices), coalesce across an aligned 4 MiB chunk so adjacent buffers in
    // the same streaming heap share one `MTLBuffer` instead of creating one
    // residency allocation per small buffer.
    const BUF_COALESCE: usize = 4 << 20;
    if !same_section && all_slices && run_end.saturating_sub(run_start) < BUF_COALESCE {
        let chunk_lo = run_start & !(BUF_COALESCE - 1);
        let chunk_hi = chunk_lo.saturating_add(BUF_COALESCE).max(run_end);
        while run_start > chunk_lo {
            let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
            if prev.owned || prev_start + prev.len != run_start || prev_start < chunk_lo {
                break;
            }
            if !prev.touched.load(Ordering::Relaxed) {
                prev.touched.store(true, Ordering::Release);
            }
            run_start = prev_start;
        }
        while run_end < chunk_hi {
            let Some(next) = map.get(&run_end) else { break };
            if next.owned || run_end.saturating_add(next.len) > chunk_hi {
                break;
            }
            if !next.touched.load(Ordering::Relaxed) {
                next.touched.store(true, Ordering::Release);
            }
            run_end += next.len;
        }
    }
    let mut run_len = run_end - run_start;
    let now = crate::frame::current();
    // Fast path: all views in the run are consecutive slices of the same
    // physical-section MTLBuffer. Record a virtual span (zero Metal wrap, zero
    // residency churn) so unmapping any constituent view still invalidates
    // slots/typed views made from it.
    let (wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                on_demand: false,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        let made = match wrap_writable(m, run_start, run_len) {
            Some(made) => made,
            None if (run_start, run_end) != (orig_start, orig_end) => {
                // Coalescing crossed an incompatible VM region boundary; fall
                // back to the exact un-extended range `[orig_start, orig_end)`.
                run_start = orig_start;
                run_end = orig_end;
                run_len = run_end - run_start;
                wrap_writable(m, run_start, run_len)?
            }
            None => return None,
        };
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                on_demand: false,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            Some((m, made.handle)),
        )
    };
    let (w_handle, w_base, w_gpu, w_len, w_wrap_id) = (wrap.handle, wrap.base_offset, wrap.gpu, wrap.len, wrap.wrap_id);
    let owned = wrap.owned;
    let existing = {
        let mut spans = spans_changing();
        if let Some(p) = find_span(&spans) {
            Some(p)
        } else if let Some(w) = spans.get(&(run_start, run_len)) {
            touch_used(w);
            let offset = va - run_start;
            let place = Place {
                handle: w.handle,
                offset: (w.base_offset + offset) as u64,
                wrap_offset: offset as u64,
                gpu: w.gpu + offset as u64,
                left: w.len - offset,
                id: None,
                wrap_id: w.wrap_id,
            };
            Some((place, w.owned))
        } else {
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            spans.insert((run_start, run_len), wrap);
            None
        }
    };
    if let Some(p) = existing {
        // Another thread raced and inserted a covering span first; nobody
        // has seen `made.handle` yet, so release it immediately.
        if let Some((m, handle)) = new_handle {
            m.release(handle);
        }
        return Some(p);
    }
    let offset = va - run_start;
    let place = Place {
        handle: w_handle,
        offset: (w_base + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w_gpu + offset as u64,
        left: w_len - offset,
        id: None,
        wrap_id: w_wrap_id,
    };
    Some((place, owned))
}

/// Returns true if any existing wrap in `map` overlaps `[at, at + len)`.
/// Wraps in `map` are disjoint, so only the last wrap starting before `at + len`
/// can overlap `[at, at + len)`.
fn has_overlap(map: &BTreeMap<usize, Wrap>, at: usize, len: usize) -> bool {
    let end = at.saturating_add(len);
    map.range(..end).next_back().is_some_and(|(&start, w)| start.saturating_add(w.len) > at)
}

/// Registers a mapped physical-page view `[at, at + len)` backed by slice
/// `base_offset..base_offset + len` of an already-resident shared Metal buffer
/// `handle` (`gpu` is the slice's GPU address). No `newBufferWithBytesNoCopy`
/// call and no residency-set mutation occur.
pub(crate) fn wrap_slice(at: usize, len: usize, handle: Handle, base_offset: usize, gpu: u64) {
    if super::metal().is_none() || len == 0 || handle == 0 {
        return;
    }
    // Fast path: pure non-overlapping insert does not release or modify any
    // existing wrap, so it never needs `BUILDING.write()` (avoiding stalling
    // descriptor-heap sync and `queue::pump` during streaming bursts).
    {
        let mut map = WRAPS.write();
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        if !has_overlap(&map, at, len) {
            let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
                || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
            let id = super::pages::added(at as u64, len as u64, gpu);
            map.insert(
                at,
                Wrap {
                    len,
                    handle,
                    base_offset,
                    gpu,
                    id,
                    wrap_id: next_wrap_id(),
                    owned: false,
                    on_demand: false,
                    touched: AtomicBool::new(false),
                    last_used: AtomicU64::new(crate::frame::current()),
                },
            );
            WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
            WRAP_EPOCH.fetch_add(1, Ordering::Release);
            if adj_touched {
                note_grown_wrap(at);
            }
            drop(map);
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
            return;
        }
    }
    loop {
        let _building = BUILDING.write();
        let mut map = WRAPS.write();
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
            || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
        let id = super::pages::added(at as u64, len as u64, gpu);
        map.insert(
            at,
            Wrap {
                len,
                handle,
                base_offset,
                gpu,
                id,
                wrap_id: next_wrap_id(),
                owned: false,
                on_demand: false,
                touched: AtomicBool::new(false),
                last_used: AtomicU64::new(crate::frame::current()),
            },
        );
        WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
        WRAP_EPOCH.fetch_add(1, Ordering::Release);
        if adj_touched {
            note_grown_wrap(at);
        }
        drop(map);
        drop(_building);
        crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        return;
    }
}

/// 64 KiB, the alignment Metal wraps share with title commits.
const COVER_ALIGN: usize = 64 << 10;
/// One on-demand wrap stays within this. A larger commit is covered a
/// window at a time, around the view that asked.
const COVER_MAX: usize = 64 << 20;

/// Bytes of `protect` the GPU may read. Guard and no-access pages are not
/// committed data, even when `VirtualQuery` reports them committed.
fn cover_readable(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
        PAGE_READWRITE, PAGE_WRITECOPY,
    };
    if protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
        return false;
    }
    matches!(
        protect & 0xff,
        PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}

/// Page-aligned committed bytes holding `[va, va + len)`, clamped so the
/// range does not overlap a wrap already live. `None` when the address is
/// not readable committed memory, or the clamp would leave `va` outside.
fn committed_range(va: u64, len: u64) -> Option<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if va < 0x10000 || crate::watch::metal_physical_reservation_end(va as usize).is_some() {
        return None;
    }
    let va_usz = va as usize;
    let need_end = va_usz.saturating_add((len.max(1)) as usize);
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space; it does not read `va`.
    if unsafe { VirtualQuery(va_usz as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return None;
    }
    if info.State != MEM_COMMIT || !cover_readable(info.Protect) {
        return None;
    }
    let base = info.BaseAddress as usize;
    let region_end = base.saturating_add(info.RegionSize);
    if va_usz < base || va_usz >= region_end {
        return None;
    }
    let (mut at, mut end) = if info.RegionSize <= COVER_MAX
        && base.is_multiple_of(COVER_ALIGN)
        && info.RegionSize.is_multiple_of(COVER_ALIGN)
    {
        (base, region_end)
    } else {
        let at = va_usz & !(COVER_ALIGN - 1);
        if at < base {
            return None;
        }
        let mut end = need_end.saturating_add(COVER_ALIGN - 1) & !(COVER_ALIGN - 1);
        end = end.min(at.saturating_add(COVER_MAX));
        if end > region_end {
            end = region_end & !(COVER_ALIGN - 1);
        }
        (at, end)
    };
    let (below, above) = wrap_neighbours(va_usz);
    if let Some(below) = below {
        let below_end = below.base.saturating_add(below.len);
        if at < below_end {
            at = below_end;
        }
    }
    if let Some(above) = above && end > above.base {
        end = above.base;
    }
    if at > va_usz || end <= va_usz || !at.is_multiple_of(COVER_ALIGN) || !end.is_multiple_of(COVER_ALIGN) || end <= at {
        return None;
    }
    Some((at, end - at))
}

/// Inserts a wrap of `[at, at + len)` only when it overlaps nothing already
/// wrapped. Never takes [`BUILDING`]'s write lock: descriptor mirroring holds
/// the read lock while it asks, and replacing a wrap from there would wait
/// on itself.
fn wrap_fresh(at: usize, len: usize) -> bool {
    if super::metal().is_none() || len == 0 || at == 0 {
        return false;
    }
    let mut map = WRAPS.write();
    if map.get(&at).is_some_and(|w| w.len == len) {
        return true;
    }
    if has_overlap(&map, at, len) || insert_fresh(&mut map, at, len, true).is_none() {
        return false;
    }
    drop(map);
    crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
    true
}

/// Wraps `[at, at + len)`, which no wrap overlaps; the new wrap's id. The
/// caller tells `wraps_arrived` once it let go of `map`.
fn insert_fresh(map: &mut BTreeMap<usize, Wrap>, at: usize, len: usize, on_demand: bool) -> Option<u64> {
    let m = super::metal()?;
    let Some(w) = wrap_writable(m, at, len) else {
        if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
        }
        return None;
    };
    let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
        || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
    let id = super::pages::added(at as u64, len as u64, w.gpu);
    let wrap_id = next_wrap_id();
    map.insert(
        at,
        Wrap {
            len,
            handle: w.handle,
            base_offset: 0,
            gpu: w.gpu,
            id,
            wrap_id,
            owned: true,
            on_demand,
            touched: AtomicBool::new(false),
            last_used: AtomicU64::new(crate::frame::current()),
        },
    );
    WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
    WRAP_EPOCH.fetch_add(1, Ordering::Release);
    if adj_touched {
        note_grown_wrap(at);
    }
    Some(wrap_id)
}

/// Readable committed bytes from `at` on, whole [`COVER_ALIGN`] units, `most`
/// at most.
fn committed_len(at: usize, most: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query of our own address space; it does not read `at`.
    if unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0
        || info.State != MEM_COMMIT
        || !cover_readable(info.Protect)
    {
        return 0;
    }
    (info.BaseAddress as usize + info.RegionSize - at).min(most) & !(COVER_ALIGN - 1)
}

/// Wraps a resource's or heap's memory `[at, at + len)`, whole 64 KiB units,
/// as one, for [`unwrap_own`] to take away; the wrap's id. None if the title
/// had it wrapped, whose wrap then stays. `ours`: from our own allocator, so
/// a wrap there is of memory freed before.
///
/// A window made on demand for a view ([`cover_committed`]) does not count: it
/// may hold only part of the memory, or old pages of it. It goes, and what it
/// covered on either side is wrapped again at once.
pub(crate) fn wrap_own(at: usize, len: usize, ours: bool) -> Option<u64> {
    super::metal()?;
    // The title's own mapping wraps physical pages, and wraps them again when
    // it unmaps a part.
    if !ours && crate::watch::metal_physical_reservation_end(at).is_some() {
        return None;
    }
    let end = at.checked_add(len).filter(|&end| end > at)?;
    let arrived = |at: usize, len: usize| crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
    {
        // Without an overlap nothing goes, so [`BUILDING`] is not needed.
        let mut map = WRAPS.write();
        if !has_overlap(&map, at, len) {
            let id = insert_fresh(&mut map, at, len, false);
            drop(map);
            arrived(at, len);
            return id;
        }
    }
    let building = BUILDING.write();
    let mut map = WRAPS.write();
    let over = || map.range(..end).rev().take_while(|&(&start, w)| start + w.len > at);
    if !ours && over().any(|(_, w)| !w.on_demand) {
        return None;
    }
    let sides: Vec<(usize, usize)> = over()
        .filter(|(_, w)| w.on_demand)
        .flat_map(|(&start, w)| [(start, at), (end, start + w.len)])
        .filter(|(from, to)| from < to)
        .collect();
    let removed = remove_in(&mut map, at, len);
    let id = insert_fresh(&mut map, at, len, false);
    let mut made = vec![(at, len)];
    for (from, to) in sides {
        let len = committed_len(from, to - from);
        if len != 0 && insert_fresh(&mut map, from, len, true).is_some() {
            made.push((from, len));
        }
    }
    drop(map);
    drop(building);
    finish_deferred_removed(removed);
    made.into_iter().for_each(|(at, len)| arrived(at, len));
    id
}

/// Takes away the wrap `id` that [`wrap_own`] made at `at`, unless another has
/// its place. Waits for no work of the GPU's.
pub(crate) fn unwrap_own(at: usize, id: u64) {
    let removed = {
        let _building = BUILDING.write();
        let mut map = WRAPS.write();
        let Some(len) = map.get(&at).filter(|w| w.wrap_id == id).map(|w| w.len) else { return };
        super::rays::unmapped(at as u64, len as u64);
        remove_in(&mut map, at, len)
    };
    finish_deferred_removed(removed);
}

/// A buffer view of title memory no wrap holds. XMem commits are wrapped
/// when they happen; a view can also name memory committed another way.
/// When that memory is readable and committed, wrap it (without replacing a
/// wrap already live) so the view reads the bytes instead of a zero stand-in.
pub(crate) fn cover_committed(va: u64, len: u64) -> bool {
    let Some((at, bytes)) = committed_range(va, len) else { return false };
    if !wrap_fresh(at, bytes) {
        return translate(va, len.max(1)).is_some();
    }
    static COVERED: AtomicU64 = AtomicU64::new(0);
    if COVERED.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::info!(
            at = format_args!("{at:#x}"),
            bytes,
            va = format_args!("{va:#x}"),
            len,
            "metal: wrapped committed title memory a buffer view reads"
        );
    }
    translate(va, len.max(1)).is_some()
}

/// Wraps `len` bytes of committed memory at `at` (page-aligned), unless a
/// wrap already starts there with that length. Ranges overlapping older
/// wraps replace them (the memory was released and committed again).
pub(crate) fn wrap(at: usize, len: usize) {
    let Some(m) = super::metal() else { return };
    if len == 0 {
        return;
    }
    // Fast path: non-overlapping commit never invalidates existing wraps, so
    // skip `BUILDING.write()`.
    {
        let mut map = WRAPS.write();
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        if !has_overlap(&map, at, len) {
            let wrapped = match wrap_writable(m, at, len) {
                Some(w) => {
                    let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                        || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                    let id = super::pages::added(at as u64, len as u64, w.gpu);
                    map.insert(
                        at,
                        Wrap {
                            len,
                            handle: w.handle,
                            base_offset: 0,
                            gpu: w.gpu,
                            id,
                            wrap_id: next_wrap_id(),
                            owned: true,
                            on_demand: false,
                            touched: AtomicBool::new(false),
                            last_used: AtomicU64::new(crate::frame::current()),
                        },
                    );
                    WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                    WRAP_EPOCH.fetch_add(1, Ordering::Release);
                    if adj_touched {
                        note_grown_wrap(at);
                    }
                    true
                }
                None => {
                    if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                        tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                    }
                    false
                }
            };
            drop(map);
            if wrapped {
                crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
            }
            return;
        }
    }
    loop {
        let _building = BUILDING.write();
        let mut map = WRAPS.write();
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        // Remove any overlapping wraps before waiting for the GPU so no new
        // submission or heap mirror can pick them up while we drain.
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let wrapped = match wrap_writable(m, at, len) {
            Some(w) => {
                let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                    || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                let id = super::pages::added(at as u64, len as u64, w.gpu);
                map.insert(
                    at,
                    Wrap {
                        len,
                        handle: w.handle,
                        base_offset: 0,
                        gpu: w.gpu,
                        id,
                        wrap_id: next_wrap_id(),
                        owned: true,
                        on_demand: false,
                        touched: AtomicBool::new(false),
                        last_used: AtomicU64::new(crate::frame::current()),
                    },
                );
                WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                WRAP_EPOCH.fetch_add(1, Ordering::Release);
                if adj_touched {
                    note_grown_wrap(at);
                }
                true
            }
            None => {
                if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                }
                false
            }
        };
        drop(map);
        drop(_building);
        if wrapped {
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        }
        return;
    }
}

/// Releases every wrap that overlaps `[at, at + len)` (`len` 0: the wrap
/// starting at `at`). Before the memory is released or unmapped.
///
/// The GPU runs behind the title: work submitted before the title unmaps
/// memory may not have run yet, and it reaches the memory's physical pages
/// through the wrap, which the title may map elsewhere next for its own
/// data. So everything submitted runs first. On the D3D12 path such writes
/// land in copies of title memory instead.
/// Wraps `[at, at + len)` of title memory for the GPU with every page
/// temporarily writable so Metal maps the pages read-write in the GPU MMU
/// even when the write watch currently guards them read-only.
///
/// Called under [`WRAPS`] and at times [`BUILDING`], with no watch lock held:
/// the watch's locks are taken after those two, never before them.
fn wrap_writable(m: &super::Metal, at: usize, len: usize) -> Option<super::Wrapped> {
    crate::watch::writable_while(at, len, || m.wrap(at as *const u8, len))
}

/// Taken shared while a heap slot is built from title memory (the wrap
/// found, its texture buffer made or reused, the slot noted as made from
/// it: `descriptor::metal`), and exclusively before wraps are released, so
/// that a release cannot fall between those steps. One did: it left a slot
/// with a texture buffer whose buffer had left the residency set, and the
/// GPU faulted on it (deterministic per run, never alone in a test).
/// A submission keeps it shared from finding its addresses until it has its
/// place in the queue, so that a release after it takes a later token.
pub(crate) static BUILDING: PartLock<()> = PartLock::new(());

/// Metal objects over title memory that went (wraps, spans, their texture
/// buffers), with the frame they went in: lists the title recorded before
/// and submits after may still name them (copies, root views, vertex and
/// index buffers, indirect arguments take their GPU addresses when
/// recorded), so they are released only a few frames on, once the GPU has
/// run everything submitted by then.
static GRAVE: Mutex<VecDeque<(u64, Gone)>> = Mutex::new(VecDeque::new());

/// What [`GRAVE`] keeps: a Metal object, or memory of ours to free.
enum Gone {
    Object(super::Handle),
    Memory(usize),
}

/// Frames a gone object waits before its release.
const GRAVE_FRAMES: u64 = 4;

/// Releases `handle` once no list may still name it ([`GRAVE`]).
pub(crate) fn bury(handle: super::Handle) {
    // Named by a recorded segment or in-flight submission: released once none does.
    if PINNED.bury(handle) {
        return;
    }
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Object(handle)));
}

/// Releases a texture buffer view over title memory once no list may still name it.
pub(crate) fn bury_view(handle: super::Handle) {
    bury(handle);
}

/// Releases a wrap or span once no list may still name it.
fn bury_wrap(w: &Wrap) {
    bury(w.handle);
}

/// Frees memory of ours at `at` (a `VirtualAlloc`) once no list may still
/// read it, as [`bury`] releases objects.
pub(crate) fn bury_memory(at: *mut u8) {
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Memory(at as usize)));
}

/// Objects lists or in-flight submissions still name, and those of them that
/// are to be released once none does. One lock over both for a handle, so
/// that `bury`, `Pins::drop` and `release` cannot race between its count and
/// whether it is buried; in parts by handle, because threads that record at
/// once pin a wrap for every buffer a list names. Nobody holds two parts.
struct Pinned([Apart<Mutex<PinState>>; 64]);

struct PinState {
    counts: HashMap<super::Handle, u32, ShortHash>,
    buried: HashSet<super::Handle, ShortHash>,
}

static PINNED: Pinned = Pinned::new();

impl Pinned {
    const fn new() -> Self {
        Self(
            [const {
                Apart(Mutex::new(PinState {
                    counts: HashMap::with_hasher(ShortHash::new()),
                    buried: HashSet::with_hasher(ShortHash::new()),
                }))
            }; 64],
        )
    }

    fn part(&self, handle: super::Handle) -> std::sync::MutexGuard<'_, PinState> {
        self.0[parts::of_key(handle, self.0.len())].0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pin(&self, handle: super::Handle) {
        *self.part(handle).counts.entry(handle).or_default() += 1;
    }

    /// Lets one pin go; true if `handle` was buried and this was its last.
    fn unpin(&self, handle: super::Handle) -> bool {
        let mut state = self.part(handle);
        let Some(n) = state.counts.get_mut(&handle) else { return false };
        *n -= 1;
        if *n > 0 {
            return false;
        }
        state.counts.remove(&handle);
        state.buried.remove(&handle)
    }

    /// True if `handle` is pinned: [`Pinned::unpin`] then says when its last
    /// pin goes. Else it is the caller's to release.
    fn bury(&self, handle: super::Handle) -> bool {
        let mut state = self.part(handle);
        let pinned = state.counts.contains_key(&handle);
        if pinned {
            state.buried.insert(handle);
        }
        pinned
    }
}

/// The objects one recorded segment or in-flight submission names (wraps
/// and spans), each pinned once until dropped.
#[derive(Default)]
pub(crate) struct Pins {
    handles: HashSet<super::Handle, ShortHash>,
    /// Unique `wrap_id`s of every wrap/span translated into this segment,
    /// checked against [`REMOVED_RING`] in [`segment_valid`].
    wrap_ids: HashSet<u64, ShortHash>,
    /// True if any `translate` / `translate_root_view` missed or crossed a gap
    /// during this `collecting` scope.
    pub(crate) had_miss: bool,
    /// End addresses where a `translate_root_view` stopped early at an unmapped
    /// gap before its upper limit (so only a new wrap starting at one of these
    /// exact addresses can extend a root view in this segment).
    pub(crate) short_root_ends: std::collections::HashSet<usize>,
}

impl Pins {
    /// Merges pins already acquired in `other` into `self`, releasing
    /// duplicate pin counts.
    pub(crate) fn extend_from(&mut self, mut other: Pins) {
        self.had_miss |= other.had_miss;
        self.short_root_ends.extend(other.short_root_ends.drain());
        self.wrap_ids.extend(other.wrap_ids.drain());
        if other.handles.is_empty() {
            return;
        }
        let mut duplicates = Vec::new();
        for h in other.handles.drain() {
            if !self.handles.insert(h) {
                duplicates.push(h);
            }
        }
        if !duplicates.is_empty() {
            unpin_handles(duplicates);
        }
    }
}

fn unpin_handles(handles: impl IntoIterator<Item = super::Handle>) {
    let to_grave: Vec<_> = handles.into_iter().filter(|&h| PINNED.unpin(h)).collect();
    if to_grave.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
    for h in to_grave {
        grave.push_back((frame, Gone::Object(h)));
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }
}

thread_local! {
    /// Wraps `translate` pinned while a list records or resolves (`collecting`).
    static SINK: std::cell::RefCell<Option<Pins>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, returning with its result the wraps and spans `translate`
/// found and pinned meanwhile on this thread.
pub(crate) fn collecting<R>(f: impl FnOnce() -> R) -> (R, Pins) {
    let mut pins = Pins::default();
    let r = collecting_into(&mut pins, f);
    (r, pins)
}

/// Runs `f`, pinning wraps and spans `translate` finds directly into `pins`
/// so handles already pinned by the current segment skip [`PINNED`] entirely.
pub(crate) fn collecting_into<R>(pins: &mut Pins, f: impl FnOnce() -> R) -> R {
    struct Guard<'a> {
        dst: &'a mut Pins,
        outer: Option<Pins>,
    }
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if let Some(p) = SINK.with(|s| std::mem::replace(&mut *s.borrow_mut(), self.outer.take())) {
                *self.dst = p;
            }
        }
    }
    let taken = std::mem::take(pins);
    let outer = SINK.with(|s| s.borrow_mut().replace(taken));
    let _guard = Guard { dst: pins, outer };
    f()
}

fn note_miss() {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.had_miss = true;
        }
    });
}

fn note_short_root(end: usize) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.short_root_ends.insert(end);
        }
    });
}

fn collect(handle: super::Handle, wrap_id: u64) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            if wrap_id != 0 {
                pins.wrap_ids.insert(wrap_id);
            }
            if pins.handles.insert(handle) {
                PINNED.pin(handle);
            }
        }
    });
}

/// Each present's frame and the serial submitted by then, oldest first,
/// until the GPU has run that serial ([`keep_house`]).
static PRESENTS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

/// Page-table ids removed from unmapped wraps whose GPU work has not yet
/// completed: freed (their pairs cleared, `super::pages::free_ids`) once their
/// submission token has finished on the GPU, so no in-flight shader reads a
/// cleared or reused pair slot.
static DEFERRED_IDS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

/// Page-table pair ids from subsumed spans whose GPU work has not yet finished:
/// kept live in the GPU page table until their token completes, then unmapped
/// and freed together so in-flight draws never read a zeroed pair slot.
static DEFERRED_UNMAP_PAIRS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

fn drain_deferred_ids() {
    super::queue::advance_finished_tokens();
    let mut ready = Vec::new();
    {
        let mut q = DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                ready.extend(ids);
            }
        }
    }
    let mut unmap_ready = Vec::new();
    {
        let mut q = DEFERRED_UNMAP_PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                unmap_ready.extend(ids);
            }
        }
    }
    for id in unmap_ready {
        if super::pages::unmap_pair(id) {
            ready.push(id);
        }
    }
    if !ready.is_empty() {
        super::pages::free_ids(&ready);
    }
}

/// How [`keep_house`] goes about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pace {
    /// Time for releases at one call; what is left waits for the next one
    /// ([`keep_house`] says if any may be).
    /// None: all at once.
    release: Option<Duration>,
    /// Spans removed under one hold of [`BUILDING`].
    spans: usize,
}

impl Pace {
    /// On the thread that presents (`MACBOX_METAL_REAP_THREAD=0`), as before.
    pub(crate) const AT_ONCE: Pace = Pace { release: None, spans: usize::MAX };
    /// On a thread of its own. Nobody waits for it, but releases take locks
    /// in Metal that the threads making and encoding work also take.
    pub(crate) const IN_SLICES: Pace = Pace { release: Some(Duration::from_millis(2)), spans: 32 };
}

/// Objects released before the clock and the pins are looked at again.
const RELEASE_SLICE: usize = 32;
/// More than this many waiting in [`GRAVE`]: releases go on past their time,
/// so that the grave cannot grow without end.
const MOST_WAITING: usize = 8192;

/// The newest present whose work the GPU has all run, +1 (0: none yet).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// At presents (`presents`: each one's frame and the serial submitted by
/// then, oldest first): evicts what the caches no longer need, every 30
/// frames, and releases what went [`GRAVE_FRAMES`] frames or more before a
/// frame whose submitted work the GPU has run (it runs frames behind: waiting
/// for all of it to be done, the grave never emptied). True if releases
/// stopped at their time: call again, with no presents if there are none.
pub(crate) fn keep_house(presents: &[(u64, u64)], pace: Pace) -> bool {
    let due = |at: u64| presents.iter().rev().map(|p| p.0).find(|&f| f > 0 && f % 30 == at);
    if let Some(frame) = due(0) {
        super::texture::evict_unused(frame);
        evict_cold_spans(frame, pace.spans);
    }
    if let Some(frame) = due(20) {
        crate::descriptor::metal::evict_unused_typed(frame);
    }
    let Some(m) = super::metal() else { return false };
    let done = m.completed();
    drain_deferred_ids();
    {
        let mut waiting = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        waiting.extend(presents);
        while waiting.front().is_some_and(|&(_, serial)| serial <= done) {
            if let Some((frame, _)) = waiting.pop_front() {
                FINISHED.store(frame + 1, Ordering::Relaxed);
            }
        }
    }
    let Some(finished) = FINISHED.load(Ordering::Relaxed).checked_sub(1) else { return false };
    let started = std::time::Instant::now();
    in_slices(
        pace.release,
        || take_finished(&mut GRAVE.lock().unwrap_or_else(|e| e.into_inner()), finished, RELEASE_SLICE),
        |gone| release(m, gone),
        || started.elapsed(),
    )
}

/// What [`GRAVE`] holds now.
pub(crate) fn graves() -> usize {
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The oldest `most` of `grave` that went [`GRAVE_FRAMES`] frames or more
/// before frame `finished`, and how many it still holds.
fn take_finished(grave: &mut VecDeque<(u64, Gone)>, finished: u64, most: usize) -> (Vec<Gone>, usize) {
    let mut out = Vec::new();
    while out.len() < most && grave.front().is_some_and(|&(at, _)| at + GRAVE_FRAMES <= finished) {
        out.extend(grave.pop_front().map(|(_, gone)| gone));
    }
    (out, grave.len())
}

/// Hands what `take` gives to `release` until it gives nothing, `limit` has
/// passed (none: no limit) and no more than [`MOST_WAITING`] are left. True
/// if it stopped for `limit`.
fn in_slices<T>(
    limit: Option<Duration>,
    mut take: impl FnMut() -> (Vec<T>, usize),
    mut release: impl FnMut(Vec<T>),
    elapsed: impl Fn() -> Duration,
) -> bool {
    loop {
        let (some, left) = take();
        if some.is_empty() {
            return false;
        }
        release(some);
        if left <= MOST_WAITING && limit.is_some_and(|limit| elapsed() >= limit) {
            return true;
        }
    }
}

/// Releases what no list may name any more.
fn release(m: &super::Metal, gone: Vec<Gone>) {
    let mut objects = Vec::new();
    let mut memories = Vec::new();
    for item in gone {
        match item {
            Gone::Object(h) => objects.push(h),
            Gone::Memory(at) => memories.push(at),
        }
    }
    // Never release a handle that is still pinned; move it to `buried` so
    // it returns to the grave once its last pin drops.
    objects.retain(|&h| !PINNED.bury(h));
    for handle in objects {
        m.release(handle);
    }
    for at in memories {
        // SAFETY: memory of ours, no longer read.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(at as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }
}

/// Waits for the GPU to finish the work submitted so far: the title reuses
/// unmapped pages for its own data, so work still to run there would write
/// over it. Gives up only when the GPU has failed a command buffer and then
/// finished nothing for [`NO_PROGRESS`] ([`wait_for_serial`]).
fn wait_for_gpu() {
    wait_for_serial(super::queue::pending_token());
}

/// How long a wait goes on, once the GPU has failed a command buffer, while
/// the completion word does not move.
const NO_PROGRESS: Duration = Duration::from_secs(3);

/// How [`drain`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drained {
    /// The serial finished.
    Reached,
    /// The GPU has failed a command buffer and finished nothing for
    /// [`NO_PROGRESS`].
    NoProgress,
}

/// What a wait for `serial` sees: the completion word (`completed`, which
/// every command buffer's completion handler raises, failed and ignored
/// ones too), the error count, the shared event (`wait`, which returns
/// once it reaches the serial or the slice passed; Metal may not signal it
/// for failed or ignored command buffers, so their completion handler
/// raises it) and the clock. The event only
/// wakes the wait; the serial is reached when either says so. A new error
/// shortens the slice and never ends the wait: only a GPU in an error state
/// that finishes nothing for [`NO_PROGRESS`] does (`stuck_at`: a completion
/// word a wait already gave up at, which ends this one at once while the
/// word stays there).
fn drain(
    serial: u64,
    stuck_at: Option<u64>,
    completed: impl Fn() -> u64,
    errors: impl Fn() -> u64,
    wait: impl Fn(u64, Duration) -> u64,
    now: impl Fn() -> Duration,
) -> Drained {
    let mut last = completed();
    if last >= serial {
        return Drained::Reached;
    }
    if errors() > 0 && stuck_at == Some(last) {
        return Drained::NoProgress;
    }
    let mut progressed = now();
    loop {
        let slice = if errors() > 0 { Duration::from_millis(1) } else { Duration::from_millis(100) };
        if wait(serial, slice) >= serial {
            return Drained::Reached;
        }
        let done = completed();
        if done >= serial {
            return Drained::Reached;
        }
        if done > last {
            (last, progressed) = (done, now());
        } else if errors() > 0 && now().saturating_sub(progressed) > NO_PROGRESS {
            return Drained::NoProgress;
        }
    }
}

/// The completion word a wait last gave up at (+1; 0: none).
static GAVE_UP_AT: AtomicU64 = AtomicU64::new(0);
/// Since the last frame summary: waits that gave up, and waits after a GPU
/// error that ran past 200 ms (which the wait before this one cut short).
static GAVE_UP: AtomicU64 = AtomicU64::new(0);
static LONG_AFTER_ERROR: AtomicU64 = AtomicU64::new(0);

/// `(waits given up, long waits after a GPU error)` since the last call
/// (the frame summary).
pub(crate) fn take_drain_counts() -> (u64, u64) {
    (GAVE_UP.swap(0, Ordering::Relaxed), LONG_AFTER_ERROR.swap(0, Ordering::Relaxed))
}

/// Waits until the GPU has finished submission token `token`, however long
/// it takes, unless the GPU has failed a command buffer and then finished
/// nothing for [`NO_PROGRESS`] ([`drain`]).
pub(crate) fn wait_for_serial(token: u64) {
    let Some(serial) = super::queue::serial_for_token(token) else { return };
    let Some(m) = super::metal() else { return };
    if m.completed() >= serial {
        super::queue::advance_finished_tokens();
        return;
    }
    let started = std::time::Instant::now();
    let stuck_at = GAVE_UP_AT.load(Ordering::Relaxed).checked_sub(1);
    let said = std::cell::Cell::new(4u64);
    let ended = drain(
        serial,
        stuck_at,
        || m.completed(),
        || m.errors(),
        |serial, slice| {
            let waited = started.elapsed().as_secs();
            if waited >= said.get() {
                // 4, 8, 16 s ...: a wait this long is worth seeing.
                said.set(said.get() * 2);
                tracing::warn!(
                    serial,
                    completed = m.completed(),
                    errors = m.errors(),
                    seconds = waited,
                    "metal: an unmapping is still waiting for the GPU"
                );
            }
            m.wait(serial, slice)
        },
        || started.elapsed(),
    );
    super::queue::advance_finished_tokens();
    let waited = started.elapsed();
    if m.errors() > 0 && waited > Duration::from_millis(200) {
        LONG_AFTER_ERROR.fetch_add(1, Ordering::Relaxed);
    }
    if waited > Duration::from_secs(2) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 10 {
            tracing::warn!(ms = waited.as_secs_f64() * 1e3, "metal: an unmapping waited over 2 s for the GPU");
        }
    }
    match ended {
        Drained::Reached => GAVE_UP_AT.store(0, Ordering::Relaxed),
        Drained::NoProgress => {
            let at = m.completed();
            gdk_core::memory_trace::record(
                gdk_core::memory_trace::Kind::GpuWaitGaveUp,
                0,
                0,
                [token, serial, at],
            );
            GAVE_UP_AT.store(at + 1, Ordering::Relaxed);
            GAVE_UP.fetch_add(1, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 10 {
                tracing::error!(
                    serial,
                    completed = at,
                    errors = m.errors(),
                    ms = waited.as_secs_f64() * 1e3,
                    "metal: the GPU failed work and has finished nothing since; an unmapping stopped waiting"
                );
            }
        }
    }
}

#[derive(Default)]
struct Removed {
    any_unmapped: bool,
    /// True if any removed wrap or span was ever handed out via `translate`
    /// or exposed in a page table, so in-flight GPU work may still access its
    /// physical pages or page-table id.
    needs_wait: bool,
    wraps: Vec<Wrap>,
    ids: Vec<u32>,
    /// Typed views of removed wraps, dropped (buried) once the locks are released.
    views: Vec<std::sync::Arc<crate::descriptor::metal::TypedView>>,
}

impl Removed {
    fn is_empty(&self) -> bool {
        !self.any_unmapped && self.wraps.is_empty() && self.ids.is_empty() && self.views.is_empty()
    }
}

fn finish_removed(removed: Removed) {
    // Wait for every command buffer submitted before removal only when a
    // removed wrap/span was ever exposed to GPU work (`translate` or page table).
    // Wraps that were never referenced by the GPU (e.g. CPU-detiled textures
    // and unused streaming pages) cannot be touched by in-flight commands.
    if removed.needs_wait {
        wait_for_gpu();
    }
    super::pages::free_ids(&removed.ids);
    drop(removed.views);
    for w in &removed.wraps {
        bury_wrap(w);
    }
}

pub(crate) fn unwrap(at: usize, len: usize) {
    if super::metal().is_none() {
        return;
    }
    let removed = {
        let _building = BUILDING.write();
        let mut map = WRAPS.write();
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        super::rays::unmapped(at as u64, len as u64);
        remove_in(&mut map, at, len)
    };
    if !removed.is_empty() {
        // The title gives the pages to other data once its unmapping returns:
        // remove first so no newly submitted work can resolve them, then drain
        // everything already submitted before returning.
        finish_removed(removed);
    }
}

/// Wraps a title free removed besides the one at the address it freed
/// (pieces committed apart, windows `cover_committed` placed inside), and
/// stale wraps found under a fresh reservation, since the last frame
/// summary. Each used to outlive its memory: Wine gives freed addresses
/// fresh pages, while a wrap keeps the old ones for the GPU.
static FREED_INNER: AtomicU64 = AtomicU64::new(0);
static STALE_UNDER_RESERVE: AtomicU64 = AtomicU64::new(0);

/// `(inner wraps a title free removed, stale wraps under fresh
/// reservations)` since the last call (the frame summary).
pub(crate) fn take_freed_counts() -> (u64, u64) {
    (FREED_INNER.swap(0, Ordering::Relaxed), STALE_UNDER_RESERVE.swap(0, Ordering::Relaxed))
}

/// The title frees or decommits `[at, at + len)`, the whole allocation or
/// part of one: every wrap and span over any of it goes, not only the one
/// starting at `at`, and the GPU work that may still use them is waited
/// for, as [`unwrap`] does.
pub(crate) fn unwrap_freed(at: usize, len: usize) {
    if super::metal().is_none() || len == 0 {
        return;
    }
    let (removed, inner) = {
        let _building = BUILDING.write();
        let mut map = WRAPS.write();
        let inner = map.range(at.saturating_add(1)..at.saturating_add(len)).count() as u64;
        super::rays::unmapped(at as u64, len as u64);
        (remove_in(&mut map, at, len), inner)
    };
    if inner != 0 {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                at = format_args!("{at:#x}"),
                len,
                inner,
                "metal: a title free unwrapped wraps inside its allocation"
            );
        }
        FREED_INNER.fetch_add(inner, Ordering::Relaxed);
    }
    if !removed.is_empty() {
        finish_removed(removed);
    }
}

/// The title was given a fresh reservation `[at, at + len)`: a wrap still
/// over any of it holds memory freed without our seeing (the address was
/// free), so it goes before a commit there could reuse it.
pub(crate) fn unwrap_stale(at: usize, len: usize) {
    if super::metal().is_none() || len == 0 {
        return;
    }
    if range_unwrapped(at, at.saturating_add(len)) {
        return;
    }
    let removed = {
        let _building = BUILDING.write();
        let mut map = WRAPS.write();
        let stale = map
            .range(..at.saturating_add(len))
            .rev()
            .take_while(|&(&start, w)| start + w.len > at)
            .count() as u64;
        if stale != 0 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    at = format_args!("{at:#x}"),
                    len,
                    stale,
                    "metal: a fresh reservation found wraps of freed memory"
                );
            }
            STALE_UNDER_RESERVE.fetch_add(stale, Ordering::Relaxed);
        }
        super::rays::unmapped(at as u64, len as u64);
        remove_in(&mut map, at, len)
    };
    if !removed.is_empty() {
        finish_removed(removed);
    }
}

/// Sorts and coalesces overlapping or adjacent `(start, len)` ranges into
/// minimal disjoint `[start, end)` intervals.
fn coalesce_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut intervals: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|&(at, len)| {
            let end = at.saturating_add(len.max(1));
            (end > at).then_some((at, end))
        })
        .collect();
    if intervals.len() <= 1 {
        return intervals;
    }
    intervals.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        match merged.last_mut() {
            Some((_, last_e)) if s <= *last_e => *last_e = (*last_e).max(e),
            _ => merged.push((s, e)),
        }
    }
    merged
}

fn finish_deferred_removed(removed: Removed) -> Option<u64> {
    if removed.is_empty() {
        return None;
    }
    let wait_token = if removed.needs_wait {
        // Lock-free FIFO token: never stalls the streaming thread on `flush_submits`.
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            super::pages::free_ids(&removed.ids);
            None
        } else {
            if !removed.ids.is_empty() {
                DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, removed.ids));
            }
            Some(token)
        }
    } else {
        super::pages::free_ids(&removed.ids);
        None
    };
    drop(removed.views);
    for w in &removed.wraps {
        bury_wrap(w);
    }
    wait_token
}

/// Unmaps a physical-section-backed view without draining the GPU pipeline:
/// its backing `MetalPhysicalHeap` buffer stays live and resident until freed,
/// page-table ids are deferred until in-flight work finishes, and the caller
/// records the returned serial so any later reuse of the same physical page
/// waits only if that serial is still running.
pub(crate) fn unwrap_deferred(at: usize, len: usize) -> Option<u64> {
    super::metal()?;
    let removed = {
        let _building = BUILDING.write();
        let mut map = WRAPS.write();
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        super::rays::unmapped(at as u64, len as u64);
        remove_in(&mut map, at, len)
    };
    finish_deferred_removed(removed)
}

/// Batched version of [`unwrap_deferred`] for an `XMemUnmap` spanning many
/// physical-page views: acquires `BUILDING.write`, `WRAPS.write`, and
/// `SPANS.write` once across all coalesced intervals instead of once per page.
pub(crate) fn unwrap_deferred_batch(ranges: &[(usize, usize)]) -> Option<u64> {
    if ranges.is_empty() {
        return None;
    }
    if ranges.len() == 1 {
        let (at, len) = ranges[0];
        return unwrap_deferred(at, len);
    }
    super::metal()?;
    let intervals = coalesce_ranges(ranges);
    if intervals.is_empty() {
        return None;
    }
    let removed = {
        let _building = BUILDING.write();
        let mut map = WRAPS.write();
        for &(at, end) in &intervals {
            super::rays::unmapped(at as u64, (end - at) as u64);
        }
        remove_intervals_in(&mut map, &intervals)
    };
    finish_deferred_removed(removed)
}

fn remove_in(map: &mut BTreeMap<usize, Wrap>, at: usize, len: usize) -> Removed {
    let end = at.saturating_add(len.max(1));
    remove_intervals_in(map, &[(at, end)])
}

fn remove_intervals_in(map: &mut BTreeMap<usize, Wrap>, intervals: &[(usize, usize)]) -> Removed {
    let mut removed = Removed::default();
    let mut removed_wrap_ids: Vec<u64> = Vec::new();
    // Spans over any of the intervals go first (with their typed views).
    {
        let mut spans = spans_changing();
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        let mut gone: Vec<(usize, usize)> = Vec::new();
        for &(at, end) in intervals {
            let lo = at.saturating_sub(max_len);
            gone.extend(spans.range((lo, 0)..(end, 0)).filter(|&(&(s, l), _)| s + l > at).map(|(&k, _)| k));
        }
        gone.sort_unstable();
        gone.dedup();
        for key in gone {
            if let Some(w) = spans.remove(&key) {
                removed.any_unmapped = true;
                removed.needs_wait = true;
                removed_wrap_ids.push(w.wrap_id);
                if let Some(id) = w.id
                    && super::pages::unmap_pair(id)
                {
                    removed.ids.push(id);
                }
                removed.views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if w.owned {
                    removed.wraps.push(w);
                }
            }
        }
    }
    // Wraps never overlap: collect all wraps overlapping any interval.
    let mut overlapping: Vec<usize> = Vec::new();
    for &(at, end) in intervals {
        overlapping.extend(
            map.range(..end)
                .rev()
                .take_while(|&(&start, w)| start + w.len > at)
                .map(|(&start, _)| start),
        );
    }
    overlapping.sort_unstable();
    overlapping.dedup();
    for start in overlapping {
        if let Some(w) = map.remove(&start) {
            removed.any_unmapped = true;
            let mut exposed = false;
            if let Some(id) = w.id {
                let left = &*map;
                let (live, was_exposed) =
                    super::pages::unmap(id, start as u64, w.len as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
                if live {
                    removed.ids.push(id);
                }
                exposed = was_exposed;
            }
            let views = crate::descriptor::metal::wrap_gone(w.wrap_id);
            let touched = w.touched.load(Ordering::Acquire);
            if touched || exposed || !views.is_empty() {
                removed.needs_wait = true;
                removed_wrap_ids.push(w.wrap_id);
            }
            removed.views.extend(views);
            let w_len = w.len;
            if w.owned {
                removed.wraps.push(w);
            }
            WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
        }
    }
    note_removed_wraps(&removed_wrap_ids);
    removed
}

/// The wrap holding most of `[lo, hi)`: its page-table id and the bytes it
/// holds there.
fn most_of(map: &BTreeMap<usize, Wrap>, lo: usize, hi: usize) -> Option<(u32, u32)> {
    map.range(..hi)
        .rev()
        .take_while(|&(&start, w)| start + w.len > lo)
        .filter_map(|(&start, w)| Some((w.id?, ((start + w.len).min(hi) - start.max(lo)) as u32)))
        .max_by_key(|&(_, bytes)| bytes)
}

/// (bytes wrapped now, wraps, wraps refused, ranges past their wrap,
/// lookups outside every wrap) so far.
pub(crate) fn counts() -> (u64, usize, u64, u64, u64) {
    let wraps = WRAPS.read().len();
    (
        WRAPPED.load(Ordering::Relaxed),
        wraps,
        REFUSED.load(Ordering::Relaxed),
        CROSSINGS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
    )
}

/// Returns true if no wrap in `WRAPS` overlaps `[lo, hi)`.
pub(crate) fn range_unwrapped(lo: usize, hi: usize) -> bool {
    if lo >= hi {
        return true;
    }
    let map = WRAPS.read();
    !has_overlap(&map, lo, hi - lo)
}

/// Returns merged, sorted `[start, end)` intervals of live wraps overlapping
/// `[lo, hi)` under a single `WRAPS.read()` hold so texture refresh can test
/// many pages and subresources without repeated lock acquisitions.
pub(crate) fn wrapped_spans_in(lo: usize, hi: usize) -> Vec<(usize, usize)> {
    if lo >= hi {
        return Vec::new();
    }
    let map = WRAPS.read();
    let mut out: Vec<(usize, usize)> = Vec::new();
    let start_key = map
        .range(..=lo)
        .next_back()
        .filter(|&(s, w)| s.saturating_add(w.len) > lo)
        .map_or(lo, |(&s, _)| s);
    for (&s, w) in map.range(start_key..hi) {
        let a = s.max(lo);
        let b = s.saturating_add(w.len).min(hi);
        if a >= b {
            continue;
        }
        match out.last_mut() {
            Some((_, end)) if a <= *end => *end = (*end).max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Diagnostic breakdown of `WRAPS` and `SPANS` (called only when `MACBOX_METAL_STATS` is set).
pub(crate) fn debug_stats() -> String {
    let (mut wo_c, mut wo_b, mut ws_c, mut ws_b) = (0u64, 0u64, 0u64, 0u64);
    {
        let map = WRAPS.read();
        for w in map.values() {
            if w.owned {
                wo_c += 1;
                wo_b += w.len as u64;
            } else {
                ws_c += 1;
                ws_b += w.len as u64;
            }
        }
    }
    let (mut sr_c, mut sr_b, mut sr_hot, mut sb_c, mut sb_b, mut sv_c) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let now = crate::frame::current();
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        for w in spans.values() {
            if !w.owned {
                sv_c += 1;
            } else if w.id.is_some() {
                sr_c += 1;
                sr_b += w.len as u64;
                if now.saturating_sub(w.last_used.load(Ordering::Relaxed)) <= 10 {
                    sr_hot += 1;
                }
            } else {
                sb_c += 1;
                sb_b += w.len as u64;
            }
        }
    }
    format!(
        "wraps_own={wo_c}({}M) wraps_slice={ws_c}({}M) spans_root={sr_c}({}M hot10={sr_hot}) spans_buf={sb_c}({}M) spans_virt={sv_c} {}",
        wo_b >> 20, ws_b >> 20, sr_b >> 20, sb_b >> 20, crate::descriptor::metal::typed_stats()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grave_gives_up_only_what_is_old_enough_oldest_first() {
        let mut grave: VecDeque<_> = [1, 1, 2, 3, 9].into_iter().zip(0..).map(|(f, h)| (f, Gone::Object(h))).collect();
        let handles = |gone: Vec<Gone>| -> Vec<u64> {
            gone.into_iter().map(|g| if let Gone::Object(h) = g { h } else { unreachable!() }).collect()
        };
        let (out, left) = take_finished(&mut grave, GRAVE_FRAMES, 8);
        assert_eq!((handles(out), left), (vec![], 5));
        let (out, left) = take_finished(&mut grave, 2 + GRAVE_FRAMES, 2);
        assert_eq!((handles(out), left), (vec![0, 1], 3));
        let (out, left) = take_finished(&mut grave, 2 + GRAVE_FRAMES, 2);
        assert_eq!((handles(out), left), (vec![2], 2));
        let (out, left) = take_finished(&mut grave, 100, 8);
        assert_eq!((handles(out), left), (vec![3, 4], 0));
    }

    /// Eight threads pin and let go of the same few handles while one buries
    /// them: each is given back once, by whoever let its last pin go or by
    /// who buried it with none left, and never while it is pinned.
    #[test]
    fn a_pinned_handle_is_given_back_once_after_its_last_pin() {
        use std::sync::atomic::AtomicU32;
        const HANDLES: usize = 32;
        for round in 0..50u64 {
            let pinned = Pinned::new();
            let handle = |k: usize| 0x6000_0000_0000 + round * 0x10_0000 + k as u64 * 0x140;
            let held: Vec<AtomicU32> = (0..HANDLES).map(|_| AtomicU32::new(0)).collect();
            let back: Vec<AtomicU32> = (0..HANDLES).map(|_| AtomicU32::new(0)).collect();
            let give = |k: usize| {
                assert_eq!(held[k].load(Ordering::SeqCst), 0, "given back while pinned");
                back[k].fetch_add(1, Ordering::SeqCst);
            };
            // A list's own pin keeps each from going before all have started.
            (0..HANDLES).for_each(|k| pinned.pin(handle(k)));
            let start = std::sync::Barrier::new(9);
            std::thread::scope(|s| {
                for t in 0..8 {
                    let (pinned, held, start, give) = (&pinned, &held, &start, &give);
                    s.spawn(move || {
                        (0..HANDLES).for_each(|k| pinned.pin(handle(k)));
                        (0..HANDLES).for_each(|k| _ = held[k].fetch_add(1, Ordering::SeqCst));
                        start.wait();
                        for n in 0..HANDLES * 8 {
                            // One more pin and its end, of what this thread has pinned.
                            let k = (n * 7 + t) % HANDLES;
                            pinned.pin(handle(k));
                            assert!(!pinned.unpin(handle(k)), "not the last pin");
                        }
                        for k in 0..HANDLES {
                            held[k].fetch_sub(1, Ordering::SeqCst);
                            if pinned.unpin(handle(k)) {
                                give(k);
                            }
                        }
                    });
                }
                start.wait();
                for k in 0..HANDLES {
                    if pinned.unpin(handle(k)) || !pinned.bury(handle(k)) {
                        give(k);
                    }
                }
            });
            assert!(back.iter().all(|b| b.load(Ordering::SeqCst) == 1), "round {round}: {back:?}");
            let left = |p: &PinState| p.counts.len() + p.buried.len();
            assert_eq!(pinned.0.iter().map(|p| left(&p.0.lock().unwrap())).sum::<usize>(), 0);
        }
    }

    /// `waiting` things released in slices of 32, a millisecond each: how
    /// many went, and whether the time stopped it.
    fn released(waiting: usize, limit: Option<Duration>) -> (usize, bool) {
        let (left, gone) = (std::cell::Cell::new(waiting), std::cell::Cell::new(0));
        let stopped = in_slices(
            limit,
            || {
                let n = left.get().min(RELEASE_SLICE);
                left.set(left.get() - n);
                (vec![(); n], left.get())
            },
            |some| gone.set(gone.get() + some.len()),
            || Duration::from_millis((gone.get() / RELEASE_SLICE) as u64),
        );
        (gone.get(), stopped)
    }

    #[test]
    fn releases_stop_at_their_time_unless_too_many_wait() {
        let limit = Pace::IN_SLICES.release;
        assert_eq!(limit, Some(Duration::from_millis(2)));
        assert_eq!(released(0, limit), (0, false));
        assert_eq!(released(20, limit), (20, false));
        assert_eq!(released(1000, limit), (2 * RELEASE_SLICE, true));
        assert_eq!(released(1000, Pace::AT_ONCE.release), (1000, false));
        // Past the most that may wait, until that many are left.
        assert_eq!(released(MOST_WAITING + 1000, limit), (1000_usize.next_multiple_of(RELEASE_SLICE), true));
    }

    #[test]
    fn neighbours_of_an_unwrapped_address_are_the_closest_wraps_either_side() {
        let m = map(&[(0x1000, 0x1000, 0), (0x8000, 0x2000, 0), (0x20000, 0x1000, 0)]);
        let (below, above) = neighbours_in(&m, 0xc000);
        assert_eq!(below, Some(Neighbour { base: 0x8000, len: 0x2000, distance: 0x2000 }));
        assert_eq!(above, Some(Neighbour { base: 0x20000, len: 0x1000, distance: 0x14000 }));
        // Right past a wrap's end: distance 0 below.
        assert_eq!(neighbours_in(&m, 0x2000).0, Some(Neighbour { base: 0x1000, len: 0x1000, distance: 0 }));
        // Before every wrap and after every wrap.
        assert_eq!(neighbours_in(&m, 0x10), (None, Some(Neighbour { base: 0x1000, len: 0x1000, distance: 0xff0 })));
        assert_eq!(neighbours_in(&m, 0x30000), (Some(Neighbour { base: 0x20000, len: 0x1000, distance: 0xf000 }), None));
        assert_eq!(neighbours_in(&BTreeMap::new(), 0x1000), (None, None));
    }

    fn map(wraps: &[(usize, usize, u64)]) -> BTreeMap<usize, Wrap> {
        wraps
            .iter()
            .map(|&(at, len, gpu)| {
                (
                    at,
                    Wrap {
                        len,
                        handle: at as u64,
                        base_offset: 0,
                        gpu,
                        id: Some(at as u32 >> 16),
                        wrap_id: at as u64,
                        owned: true,
                        on_demand: false,
                        touched: AtomicBool::new(false),
                        last_used: AtomicU64::new(0),
                    },
                )
            })
            .collect()
    }

    #[test]
    fn an_address_finds_its_wrap_its_offset_and_what_is_left() {
        let m = map(&[(0x1_0000, 0x2_0000, 0x9000_0000), (0x5_0000, 0x1_0000, 0x7000_0000)]);
        assert_eq!(
            find(&m, 0x1_8000),
            Some(Place {
                handle: 0x1_0000,
                offset: 0x8000,
                wrap_offset: 0x8000,
                gpu: 0x9000_8000,
                left: 0x1_8000,
                id: Some(1),
                wrap_id: 0x1_0000,
            })
        );
        assert_eq!(find(&m, 0x5_0000).map(|p| p.gpu), Some(0x7000_0000));
        assert_eq!(find(&m, 0x3_0000), None, "past the first wrap's end");
        assert_eq!(find(&m, 0x8000), None, "before every wrap");
    }

    #[test]
    fn a_page_goes_to_the_wrap_holding_most_of_it() {
        let m = map(&[(0x1_0000, 0x1_8000, 0), (0x2_c000, 0x4000, 0), (0x3_0000, 0x1_0000, 0)]);
        assert_eq!(most_of(&m, 0x2_0000, 0x3_0000), Some((0x1, 0x8000)), "32 KiB of the page beats 16 KiB");
        assert_eq!(most_of(&m, 0x3_0000, 0x4_0000), Some((0x3, 0x1_0000)));
        assert_eq!(most_of(&m, 0x5_0000, 0x6_0000), None);
    }

    #[test]
    fn a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one() {
        let name = "a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: three contiguous 64 KiB pages we wrap separately.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for k in 0..3 {
            wrap(base + (k << 16), 1 << 16);
        }
        let short = translate(base as u64, 2 << 16).expect("2-page span");
        let long = translate(base as u64, 3 << 16).expect("3-page span");
        assert_ne!(short.handle, long.handle, "longer range made a second span");
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(spans.contains_key(&(base, 2 << 16)), "shorter span stays tracked");
            assert!(spans.contains_key(&(base, 3 << 16)), "longer span is tracked");
        }
        unwrap(base, 3 << 16);
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(!spans.contains_key(&(base, 2 << 16)), "shorter span removed on unwrap");
            assert!(!spans.contains_key(&(base, 3 << 16)), "longer span removed on unwrap");
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps() {
        let name = "metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        if !crate::watch::rosetta() {
            println!("SKIPPED {name}: requires Rosetta mach_vm_remap");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let heap = crate::alias::MetalPhysicalHeap::new(4 * PAGE).expect("MetalPhysicalHeap");
        // SAFETY: fresh 4-page VA range to remap onto `heap`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: fresh output buffer to receive GPU blit.
        let dst = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(dst, 0);
        wrap(dst, 4 * PAGE);

        for k in 0..4 {
            // SAFETY: `base + k * PAGE` is our committed view, `heap` outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(k * PAGE);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
            // Write distinct sentinel into each page through title VA.
            // SAFETY: inside `base`.
            unsafe { ((base + k * PAGE) as *mut u32).write_volatile(0xa500_0000 | k as u32) };
        }

        // Translating across all 4 contiguous slices of one section must coalesce
        // into a virtual span without creating a new Metal buffer wrap.
        let whole = translate(base as u64, (4 * PAGE) as u64).expect("coalesced virtual span");
        assert!(
            SPANS.read().unwrap().get(&(base, 4 * PAGE)).is_some_and(|w| !w.owned),
            "virtual span must not create an owned Metal span"
        );
        let (sec_handle, _, sec_gpu) = heap.slice(0);
        assert_eq!(whole.handle, sec_handle);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.gpu, sec_gpu);
        assert_eq!(whole.left, 4 * PAGE);

        // GPU blit from the coalesced virtual span must see CPU writes across all 4 pages.
        let dst_place = translate(dst as u64, (4 * PAGE) as u64).expect("dst wrap");
        let mut s = super::super::Stream::default();
        s.copy((whole.handle, whole.offset), (dst_place.handle, dst_place.offset), (4 * PAGE) as u64);
        let serial = m.submit(&mut s).expect("submit blit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for k in 0..4 {
            // SAFETY: inside `dst`, GPU finished.
            let got = unsafe { ((dst + k * PAGE) as *const u32).read_volatile() };
            assert_eq!(got, 0xa500_0000 | k as u32, "page {k} GPU readback mismatch");
        }

        // Unmapping page 0 must remove page 0 and the virtual span, while leaving
        // page 1..3 intact and still readable on the GPU.
        let p1_before = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 before");
        unwrap(base, PAGE);
        assert!(translate(base as u64, PAGE as u64).is_none(), "page 0 unmapped");
        let p1_after = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 stays mapped");
        assert_eq!(p1_after.wrap_id, p1_before.wrap_id, "page 1 wrap_id preserved");
        assert_eq!(p1_after.offset, PAGE as u64);
        assert_eq!(p1_after.wrap_offset, 0, "slice wrap_offset is relative to slice start, not section");

        // Detaching page 0 via `metal_detach_view` replaces it with zeroed private
        // pages without disturbing the backing Metal heap or sibling page 1.
        // SAFETY: `base..base + PAGE` is inside our committed allocation.
        assert!(unsafe { crate::alias::metal_detach_view(base, PAGE) }, "metal_detach_view");
        // SAFETY: `base`, `base + PAGE`, and `heap.cpu_address` are live readable memory.
        unsafe {
            assert_eq!((base as *const u32).read_volatile(), 0, "detached page is zeroed");
            (base as *mut u32).write_volatile(0xdead_beef);
            assert_eq!((heap.cpu_address() as *const u32).read_volatile(), 0xa500_0000, "heap isolated after detach");
            assert_eq!(((base + PAGE) as *const u32).read_volatile(), 0xa500_0001, "sibling page still aliased");
        }

        unwrap(base + PAGE, 3 * PAGE);
        unwrap(dst, 4 * PAGE);
        drop(heap);
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(dst as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn wrap_cache_guard_tracks_2way_sets_and_resets_stamp() {
        let g1 = WrapCacheGuard::enter();
        let stamp1 = WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            let s = c.stamp;
            // Two distinct wraps hashing to the same 64 KiB set (2 MiB apart).
            let a = CachedWrap { stamp: s, start: 0x1000_0000, end: 0x1001_0000, base_offset: 0, base_gpu: 0x1000, handle: 1, id: Some(1), wrap_id: 1, is_single: true };
            let b = CachedWrap { stamp: s, start: 0x1020_0000, end: 0x1021_0000, base_offset: 0, base_gpu: 0x2000, handle: 2, id: Some(2), wrap_id: 2, is_single: false };
            let set_idx = ((a.start >> 16) as usize) & (WRAP_CACHE_SETS - 1);
            assert_eq!(set_idx, ((b.start >> 16) as usize) & (WRAP_CACHE_SETS - 1));
            c.sets[set_idx][0] = a;
            c.sets[set_idx][1] = b;
            assert_eq!(c.sets[set_idx][0].lookup(s, 0x1000_0400, 0x1000_0500).map(|(p, single)| (p.gpu, single)), Some((0x1400, true)));
            assert_eq!(c.sets[set_idx][1].lookup(s, 0x1020_0800, 0x1020_0900).map(|(p, single)| (p.gpu, single)), Some((0x2800, false)));
            s
        });
        drop(g1);
        let g2 = WrapCacheGuard::enter();
        WRAP_CACHE.with(|c| {
            let c = c.borrow();
            assert_ne!(c.stamp, stamp1, "re-entering guard bumps generation stamp");
            let set_idx = ((0x1000_0000u64 >> 16) as usize) & (WRAP_CACHE_SETS - 1);
            assert!(c.sets[set_idx][0].lookup(c.stamp, 0x1000_0400, 0x1000_0500).is_none());
            assert!(c.sets[set_idx][1].lookup(c.stamp, 0x1020_0800, 0x1020_0900).is_none());
        });
        drop(g2);
    }

    /// While the guard is up, a range over two wraps used to leave its span in
    /// the cache, and every range inside one of the wraps then got the span's
    /// GPU address, or the wrap's, by which was asked for first. With
    /// `MACBOX_OWN_SPAN_CACHE=1` they still do.
    #[test]
    fn a_range_in_one_wrap_keeps_its_address_after_one_over_two() {
        let name = "a_range_in_one_wrap_keeps_its_address_after_one_over_two";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        // SAFETY: two contiguous 64 KiB pages we wrap separately.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        wrap(base, PAGE);
        wrap(base + PAGE, PAGE);
        let alone = [0, PAGE].map(|at| translate((base + at + 0x100) as u64, 64).expect("a wrap"));
        assert_ne!(alone[0].handle, alone[1].handle, "two buffers");
        {
            let _building = BUILDING.read();
            let _cache = WrapCacheGuard::enter();
            // Once made, once found.
            for _ in 0..2 {
                let over = translate((base + PAGE - 0x100) as u64, 0x200).expect("a span");
                assert!(alone.iter().all(|p| p.handle != over.handle), "the span is a buffer of its own");
                for (at, alone) in [0, PAGE].into_iter().zip(alone) {
                    let now = translate((base + at + 0x100) as u64, 64).expect("a wrap");
                    assert_eq!((now.handle, now.gpu, now.wrap_id), (alone.handle, alone.gpu, alone.wrap_id), "at {at:#x}");
                }
            }
        }
        {
            let _building = BUILDING.read();
            let _cache = WrapCacheGuard::enter();
            crate::mac_switches::OWN_SPAN_CACHE_HERE.set(true);
            let over = translate((base + PAGE - 0x100) as u64, 0x200).expect("a span");
            for at in [0, PAGE] {
                let now = translate((base + at + 0x100) as u64, 64).expect("an address");
                assert_eq!((now.handle, now.gpu), (over.handle, over.gpu + at as u64 + 0x200 - PAGE as u64), "as before, at {at:#x}");
            }
            crate::mac_switches::OWN_SPAN_CACHE_HERE.set(false);
        }
        unwrap(base, 2 * PAGE);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// Slices of one section stay cached: their span has the same addresses.
    #[test]
    fn a_span_of_one_section_is_answered_from_the_cache() {
        let name = "a_span_of_one_section_is_answered_from_the_cache";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let section = m.new_buffer(2 * PAGE).expect("a section");
        // SAFETY: a reservation only names the addresses; nothing reads them.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        for at in [0, PAGE] {
            wrap_slice(base + at, PAGE, section.handle, at, section.gpu + at as u64);
        }
        {
            let _building = BUILDING.read();
            let _cache = WrapCacheGuard::enter();
            let over = translate((base + PAGE - 0x100) as u64, 0x200).expect("a span");
            assert_eq!((over.handle, over.gpu), (section.handle, section.gpu + PAGE as u64 - 0x100));
            let kept = WRAP_CACHE.with(|c| {
                let c = c.borrow();
                c.mru.lookup(c.stamp, (base + 0x100) as u64, (base + 2 * PAGE) as u64)
            });
            assert_eq!(kept.map(|(p, single)| (p.gpu, single)), Some((section.gpu + 0x100, false)));
        }
        unwrap(base, 2 * PAGE);
        m.release(section.handle);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn new_buffer_zeroed_and_unzeroed_work_on_metal_heap() {
        let name = "new_buffer_zeroed_and_unzeroed_work_on_metal_heap";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        const LEN: usize = 64 << 10;
        let dirty = m.new_buffer_unzeroed(LEN).expect("unzeroed buffer");
        // SAFETY: `dirty.cpu` points to `LEN` writable bytes owned until release.
        unsafe {
            std::ptr::write_bytes(dirty.cpu as *mut u8, 0x5a, LEN);
            assert_eq!((dirty.cpu as *const u8).read_volatile(), 0x5a);
        }
        m.release(dirty.handle);

        let zeroed = m.new_buffer(LEN).expect("zeroed buffer");
        // SAFETY: `zeroed.cpu` points to `LEN` readable bytes owned until release.
        let slice = unsafe { std::slice::from_raw_parts(zeroed.cpu as *const u8, LEN) };
        assert!(slice.iter().all(|&b| b == 0), "new_buffer must still zero reused heap buffers");
        m.release(zeroed.handle);
    }

    #[test]
    fn has_overlap_detects_partial_and_exact_overlaps_but_not_adjacent() {
        let m = map(&[(0x2_0000, 0x2_0000, 0), (0x6_0000, 0x1_0000, 0)]);
        assert!(!has_overlap(&m, 0x1_0000, 0x1_0000), "adjacent before");
        assert!(!has_overlap(&m, 0x4_0000, 0x2_0000), "exact gap between wraps");
        assert!(!has_overlap(&m, 0x7_0000, 0x1_0000), "adjacent after");
        assert!(has_overlap(&m, 0x1_0000, 0x2_0000), "overlaps start");
        assert!(has_overlap(&m, 0x3_0000, 0x2_0000), "overlaps end");
        assert!(has_overlap(&m, 0x2_0000, 0x1_0000), "inside wrap");
        assert!(has_overlap(&m, 0x1_0000, 0x8_0000), "covers all wraps");
    }

    #[test]
    fn a_root_view_of_a_large_buffer_covers_two_chunks() {
        let chunk = 16u64 << 20;
        let start = 0x1_0000_0000u64;
        let len = 512u64 << 20;
        let va = start + (100 << 20);
        let (lo, hi) = root_view_limits(va, Some((start, len)), chunk);
        assert_eq!(hi - lo, 32 << 20, "the default window");
        assert!(lo <= va as usize && (va as usize) < hi);
        assert_eq!(lo % (chunk as usize), 0);
        let (lo, hi) = root_view_limits(start + 100, Some((start, 1 << 20)), chunk);
        assert_eq!((lo as u64, hi as u64), (start, start + (1 << 20)), "a buffer of at most two chunks is whole");
        let wide = 64u64 << 20;
        let (lo, hi) = root_view_limits(va, Some((start, len)), wide);
        assert_eq!(hi - lo, 128 << 20, "a 64 MiB chunk covers 128 MiB");
        let (lo, hi) = root_view_limits(va, None, chunk);
        assert_eq!(hi - lo, 32 << 20, "an address in no known buffer uses the same window");
        let (lo, hi) = root_view_limits(start, Some((start, len)), chunk);
        assert_eq!((lo as u64, hi as u64), (start, start + (32 << 20)), "the window does not start before the buffer");
        assert_eq!(loose_window_for(va, chunk), None, "the default page window stays 4 MiB");
        let (start, n) = loose_window_for(va, 256 << 20).expect("a wide setting names pages");
        assert_eq!(n, 512 << 20, "256 MiB each way is 512 MiB of pages");
        assert_eq!(start, va & !((256 << 20) - 1));
    }

    #[test]
    fn a_reserved_address_is_not_a_committed_range() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        // SAFETY: a reservation we release before returning.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        assert_eq!(committed_range(base as u64, 64), None, "reserved, not committed");
        // SAFETY: ours.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_committed_view_names_its_region_until_a_live_wrap() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: six reserved pages; the middle four are committed, so the
        // committed region cannot coalesce with another allocation.
        let reserve = unsafe { VirtualAlloc(std::ptr::null(), 6 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(reserve, 0);
        let base = reserve + (1 << 16);
        assert_eq!(
            unsafe { VirtualAlloc(base as *const _, 4 << 16, MEM_COMMIT, PAGE_READWRITE) } as usize,
            base
        );
        let (at, len) = committed_range(base as u64 + 8, 2048).expect("the commit");
        assert_eq!((at, len), (base, 4 << 16));
        if super::super::metal().is_some() {
            wrap(base + (2 << 16), 2 << 16);
            assert_eq!(committed_range(base as u64, 144), Some((base, 2 << 16)), "stops at the wrap already live");
            assert!(cover_committed(base as u64 + 6, 2048));
            let place = translate(base as u64 + 6, 2048).expect("the view is wrapped");
            assert!(place.left >= 2048);
            let tail = translate((base + (2 << 16)) as u64, 16).expect("the earlier wrap");
            assert_ne!(tail.wrap_id, place.wrap_id);
            unwrap(base, 4 << 16);
            assert!(translate(base as u64, 16).is_none());
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(reserve as *mut _, 0, MEM_RELEASE) };
    }

    /// A wait ends when the serial is reached, by the event or the
    /// completion word, however long the GPU takes; after a GPU error it
    /// keeps waiting while the completion word moves (a new error does not
    /// end it), and gives up only once nothing finishes for `NO_PROGRESS`.
    #[test]
    fn a_wait_ends_on_completion_not_on_a_timer_after_an_error() {
        use std::cell::Cell;
        let ms = Duration::from_millis;
        // A fake GPU: the clock moves by each slice waited; `done(t)` is the
        // completion word at `t`, `event(t)` the event, `errors(t)` the count.
        let run = |serial: u64,
                   stuck_at: Option<u64>,
                   done: &dyn Fn(Duration) -> u64,
                   event: &dyn Fn(Duration) -> u64,
                   errors: &dyn Fn(Duration) -> u64| {
            let t = Cell::new(Duration::ZERO);
            let ended = drain(
                serial,
                stuck_at,
                || done(t.get()),
                || errors(t.get()),
                |_, slice| {
                    t.set(t.get() + slice);
                    event(t.get())
                },
                || t.get(),
            );
            (ended, t.get())
        };
        let never = |_: Duration| 0;
        // (a) errors on entry, completion at 500 ms with no event: reached
        // then (the old wait returned at 200 ms).
        let (ended, at) = run(5, None, &|t| if t >= ms(500) { 5 } else { 4 }, &never, &|_| 1);
        assert_eq!((ended, at), (Drained::Reached, ms(500)));
        // (b) a new error mid-wait does not end it.
        let (ended, at) = run(5, None, &|t| if t >= ms(1500) { 5 } else { 4 }, &never, &|t| 1 + (t >= ms(10)) as u64);
        assert_eq!((ended, at), (Drained::Reached, ms(1500)));
        // (c) the completion word frozen after an error: gives up past the
        // no-progress window, and progress restarts the window.
        let (ended, at) = run(5, None, &|_| 4, &never, &|_| 1);
        assert_eq!(ended, Drained::NoProgress);
        assert!(at > NO_PROGRESS && at < NO_PROGRESS + ms(10), "{at:?}");
        let (ended, at) = run(9, None, &|t| if t >= ms(2500) { 6 } else { 4 }, &never, &|_| 1);
        assert_eq!(ended, Drained::NoProgress);
        assert!(at > ms(2500) + NO_PROGRESS, "{at:?}");
        // ... and a later wait while the word still stands there ends at once.
        let (ended, at) = run(5, Some(4), &|_| 4, &never, &|_| 1);
        assert_eq!((ended, at), (Drained::NoProgress, Duration::ZERO));
        let (ended, _) = run(5, Some(3), &|t| if t >= ms(20) { 5 } else { 4 }, &never, &|_| 1);
        assert_eq!(ended, Drained::Reached, "the word moved since");
        // (d) the event never fires (an ignored buffer) but the completion
        // word passes the serial: reached within one slice.
        let (ended, at) = run(5, None, &|_| 5 + 1, &never, &|_| 0);
        assert_eq!((ended, at), (Drained::Reached, Duration::ZERO));
        let (ended, at) = run(5, None, &|t| if t >= ms(30) { 5 } else { 4 }, &never, &|_| 0);
        assert_eq!((ended, at), (Drained::Reached, ms(100)));
        // (e) no errors: the event ends the wait, and with no progress the
        // wait goes on (here until the event comes at 10 s).
        let (ended, at) = run(5, None, &|_| 4, &|t| if t >= Duration::from_secs(10) { 5 } else { 4 }, &|_| 0);
        assert_eq!((ended, at), (Drained::Reached, Duration::from_secs(10)));
        // A stuck word given up at before counts for nothing while healthy.
        let (ended, _) = run(5, Some(4), &|_| 4, &|t| if t >= ms(300) { 5 } else { 4 }, &|_| 0);
        assert_eq!(ended, Drained::Reached);
    }

    #[test]
    fn coalesce_ranges_merges_adjacent_and_overlapping_views() {
        let out = coalesce_ranges(&[
            (0x3_0000, 0x1_0000),
            (0x1_0000, 0x1_0000),
            (0x2_0000, 0x1_0000),
            (0x8_0000, 0x2_0000),
            (0x9_0000, 0x2_0000),
        ]);
        assert_eq!(out, vec![(0x1_0000, 0x4_0000), (0x8_0000, 0xb_0000)]);
    }

    #[test]
    fn select_evictable_spans_picks_subsumed_and_oldest_cold_owned_spans() {
        let entries = [
            // Subsumed owned span (covered by 0x1000..+0x4000), age 10 >= 4 -> evict.
            (0x1000, 0x2000, true, 190),
            // Enclosing owned span (fresh), age 1 -> keep.
            (0x1000, 0x4000, true, 199),
            // Subsumed virtual span, age 10 < 30 -> keep; age 40 >= 30 -> evict.
            (0x2000, 0x1000, false, 190),
            (0x3000, 0x1000, false, 160),
            // Cold standalone owned spans exceeding byte limit (0x1000 each, limit 0x5000).
            (0x10_0000, 0x2000, true, 10),
            (0x20_0000, 0x2000, true, 15),
            (0x30_0000, 0x2000, true, 195), // fresh (< min_age 180) -> keep
        ];
        let picked = select_evictable_spans(&entries, 200, 180, 0x5000, 10, 64, &mut |_, _| false);
        assert_eq!(picked, vec![(0x1000, 0x2000), (0x3000, 0x1000), (0x10_0000, 0x2000), (0x20_0000, 0x2000)]);
    }

    #[test]
    fn select_evictable_spans_pinned_spans_do_not_use_the_eviction_quota() {
        // Enclosing fresh owned span, so the 300 spans below are subsumed by it.
        let mut entries = vec![(0x1000, 0x100_0000, true, 199)];
        // 300 old subsumed owned spans, all named by a live descriptor.
        let pinned_range = 0x1100..=0x1000 + 300 * 0x100;
        for i in 1..=300 {
            entries.push((0x1000 + i * 0x100, 0x100, true, 10));
        }
        // One old standalone owned span; owned bytes exceed the limit only because of it.
        entries.push((0x2000_0000, 0x2000, true, 10));
        // Quota 64: the 300 pinned spans used to fill it, and the cold span was never picked.
        let picked = select_evictable_spans(&entries, 200, 180, 0x1000, 0, 64, &mut |s, _| pinned_range.contains(&s));
        assert_eq!(picked, vec![(0x2000_0000, 0x2000)]);
    }

    #[test]
    fn segment_valid_skips_unrelated_unmaps_and_detects_pinned_unmap_or_short_root_grow() {
        let (u0, g0) = epochs();
        let mut pins = Pins::default();
        pins.wrap_ids.insert(101);
        pins.wrap_ids.insert(202);
        assert!(segment_valid(&pins, u0, g0), "fresh segment valid");

        // Unrelated wrap removal must NOT invalidate this segment.
        note_removed_wraps(&[999_001, 999_002]);
        assert!(segment_valid(&pins, u0, g0), "unrelated unmap keeps segment valid");

        // Adjacent wrap growth at an unrelated address must NOT invalidate this
        // segment, even when it has short roots.
        pins.short_root_ends.insert(0x4000_0000);
        note_grown_wrap(0x8000_0000);
        assert!(segment_valid(&pins, u0, g0), "unrelated grow keeps short-root segment valid");

        // Adjacent wrap growth starting right at a recorded short-root end DOES invalidate.
        note_grown_wrap(0x4000_0000);
        assert!(!segment_valid(&pins, u0, g0), "matching short-root grow invalidates segment");
        pins.short_root_ends.clear();

        // Removing one of this segment's own wraps MUST invalidate it.
        let (u1, g1) = epochs();
        assert!(segment_valid(&pins, u1, g1));
        note_removed_wraps(&[202]);
        assert!(!segment_valid(&pins, u1, g1), "removing a pinned wrap invalidates segment");
    }
}
