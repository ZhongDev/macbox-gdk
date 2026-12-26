//! mac: the title's command lists recorded for Metal (`MACBOX_GPU=metal`).
//!
//! A list gets its own method table here ([`table`]): the same slots as
//! [`super::list_table`], the commands recorded into plain command streams
//! (`crate::metal::Stream`) instead of a host D3D12 list. A list is cut
//! into segments where it waits for a memory value after commands, as on
//! the D3D12 path; the queues run segments in order once their waits hold
//! (`crate::queue`, `crate::hold`).
//!
//! What each draw or dispatch binds is worked out when it is recorded, from
//! the pipeline's layout (`crate::pipeline::layout`): each stage's root
//! arguments (user data by the D3D12 path's rules, root views as GPU
//! addresses of title memory) and the view and sampler heaps' Metal twins
//! (`crate::descriptor::metal`), whose view heap twin holds the page table
//! and view addresses of shaders reading title memory at addresses they
//! compute (`crate::metal::pages`). Render passes follow the render targets.
//!
//! Not recorded yet, and counted ([`dropped`]): indirect calls of other
//! signatures, texture copies of depth, resolves, unordered-access clears,
//! draws in topologies Metal has not, and what needs a page table where a
//! view heap's twin has none (root views read through the heap, title
//! memory).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use super::{List, list_table};
use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use crate::hold::ValueWait;
use crate::metal::rays::Ask;
use crate::metal::stream::{Attachment, RectClear, RenderStage};
use crate::metal::texture::{self, MetalTexture};
use crate::metal::{Handle, Stream, format};
use crate::object::This;
use crate::pipeline::metal::Atomics64;
use crate::queue::Written;
use crate::rays::{Did, note};
use gdk_shader::emit::root::{ParamKind, Visibility};
use gdk_shader::native::RootType;

/// Expanded vertex buffer for a rectangle-list draw with an input layout:
/// filled at submission time via `crate::primitive::expand_rects` so updates
/// written by the title between recording and submission are seen.
pub(crate) struct RectExpand {
    src_va: u64,
    src_size: usize,
    dst_ptr: *mut u8,
    rects: usize,
    stride: usize,
    elements: Vec<(u32, u32)>,
    /// Optional `(index_va, wide_32bit, base_vertex)` for indexed rectangle draws.
    indexed: Option<(u64, bool, i32)>,
    handle: Handle,
}

// SAFETY: `dst_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for RectExpand {}
// SAFETY: only `Segment::expand_rects` writes through it, and the queue runs
// that under `two_addresses::ORDER`.
unsafe impl Sync for RectExpand {}

impl Drop for RectExpand {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// A temporary Metal buffer kept alive until its owning segment finishes on the GPU.
struct TempBuffer(Handle);

impl Drop for TempBuffer {
    fn drop(&mut self) {
        if self.0 != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.0);
        }
    }
}

/// CPU-to-GPU staging copy for a `CopyTextureRegion` whose source title buffer
/// lives outside wrapped memory: filled from title memory at submission time.
pub(crate) struct BufferUpload {
    src_va: u64,
    dst_ptr: *mut u8,
    len: usize,
    handle: Handle,
}

// SAFETY: `dst_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for BufferUpload {}
// SAFETY: only `Segment::expand_rects` writes through it, and the queue runs
// that under `two_addresses::ORDER`.
unsafe impl Sync for BufferUpload {}

impl Drop for BufferUpload {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// GPU-to-CPU staging copy for a `CopyTextureRegion` whose destination title
/// buffer lives outside wrapped memory: copied into title memory on completion.
pub(crate) struct BufferDownload {
    dst_va: u64,
    src_ptr: *const u8,
    len: usize,
    handle: Handle,
}

// SAFETY: `src_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for BufferDownload {}
// SAFETY: `src_ptr` is only read.
unsafe impl Sync for BufferDownload {}

impl Drop for BufferDownload {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// A depth texture's use in a segment: which side its first use needs,
/// an optional second side needed before any write in the segment, and
/// which side the segment left newer (`None`: unchanged).
pub(crate) struct TwinUse {
    pub(crate) depth: Arc<MetalTexture>,
    pub(crate) first: u8,
    pub(crate) late: Option<u8>,
    pub(crate) last: Option<u8>,
}

/// Submission-order depth-twin transition (matches `crate::twin::submitted`):
/// returns `(Some(to_depth), after_newer)` when a prelude sync is needed.
pub(crate) fn twin_submitted(first: u8, late: Option<u8>, last: Option<u8>, newer: u8) -> (Option<bool>, u8) {
    use crate::metal::texture::{BOTH, DEPTH, TWIN};
    let copy = if newer == DEPTH && (first == TWIN || late == Some(TWIN)) {
        Some(false)
    } else if newer == TWIN && (first == DEPTH || late == Some(DEPTH)) {
        Some(true)
    } else {
        None
    };
    let start = if copy.is_some() { BOTH } else { newer };
    (copy, last.unwrap_or(start))
}

/// What a list has recorded and keeps until the queue has run it.
#[derive(Default)]
pub(crate) struct Segment {
    pub(crate) stream: Stream,
    /// The waits at its start.
    pub(crate) waits: Vec<ValueWait>,
    /// Bottom-of-pipe writes and query values, stored once the GPU has run it.
    pub(crate) after: Vec<(u64, Written, usize)>,
    /// Depth/stencil textures used in this segment, synced at submission in order.
    pub(crate) twin_uses: Vec<TwinUse>,
    /// What its commands name, kept alive until then.
    keep: Vec<Arc<MetalTexture>>,
    /// Staging memory of the uploads it records (copy sources brought up
    /// to date), kept until then.
    staging: Vec<crate::metal::texture::Staging>,
    /// Rectangle-list vertex expansions to run before submission.
    rect_expands: Vec<RectExpand>,
    /// Unwrapped buffer-to-texture staging uploads populated before submission.
    buffer_uploads: Vec<BufferUpload>,
    /// Unwrapped texture-to-buffer staging downloads copied back on completion.
    buffer_downloads: Vec<BufferDownload>,
    /// `MACBOX_TEXTURE_BACK` GPU->CPU texture copy-backs tiled into title memory on completion.
    pub(crate) texbacks: Vec<Arc<crate::texback::MetalBack>>,
    /// Title memory ranges written directly on the GPU (`copy_memory`, `t2b`),
    /// notified to `crate::watch` once the segment finishes.
    gpu_writes: Vec<(usize, usize)>,
    /// Temporary GPU buffers (e.g. uncompressed <-> BC texture copies).
    temp_buffers: Vec<TempBuffer>,
    /// List upload allocations (0x4a0) kept alive until this segment finishes on the GPU.
    uploads: Vec<Arc<super::Upload>>,
    /// `MACBOX_SNAP_DIR` pass dumps it records: their readback buffers
    /// live as long as it does, so running it again writes into them.
    snaps: Vec<Arc<crate::metal::snap::PassDump>>,
    /// The wraps and spans its commands name, kept alive while it lives.
    pub(crate) pins: crate::metal::memory::Pins,
    /// `MACBOX_HW_RAYS`: what its structure builds name.
    rays: Vec<Arc<crate::metal::rays::Lease>>,
    /// `memory::epochs()` captured before the first command in this segment
    /// was recorded (`unmap_epoch == 0`: no commands yet). Checked via
    /// `memory::segment_valid` at submission so unrelated streaming maps/unmaps
    /// do not force re-resolution.
    pub(crate) unmap_epoch: u64,
    pub(crate) grow_epoch: u64,
    /// `MACBOX_METAL_STATS=2`: the memory its programs name, and where.
    pub(crate) addresses: crate::metal::two_addresses::Log,
}

impl Segment {
    /// Expands any recorded rectangle-list input-layout vertex buffers and fills
    /// any unwrapped buffer-to-texture staging uploads from live title memory
    /// before submission.
    pub(crate) fn expand_rects(&self) {
        for r in &self.rect_expands {
            let in_bytes = r.rects.saturating_mul(3).saturating_mul(r.stride);
            let out_bytes = r.rects.saturating_mul(6).saturating_mul(r.stride);
            if in_bytes == 0 || out_bytes == 0 {
                continue;
            }
            let mut src = vec![0u8; in_bytes];
            let ok = if let Some((idx_va, wide, base)) = r.indexed {
                let count = r.rects.saturating_mul(3);
                let idx_stride = if wide { 4 } else { 2 };
                let mut raw_idx = vec![0u8; count.saturating_mul(idx_stride)];
                if crate::host::read_into(idx_va as *const u8, &mut raw_idx) {
                    let max_vtx = r.src_size.checked_div(r.stride).unwrap_or(0);
                    for i in 0..count {
                        let raw = if wide {
                            u32::from_le_bytes(raw_idx[i * 4..i * 4 + 4].try_into().unwrap()) as i64
                        } else {
                            u16::from_le_bytes(raw_idx[i * 2..i * 2 + 2].try_into().unwrap()) as i64
                        };
                        let vtx = raw + i64::from(base);
                        if vtx >= 0 && (max_vtx == 0 || (vtx as usize) < max_vtx) {
                            let va = r.src_va.wrapping_add((vtx as u64).wrapping_mul(r.stride as u64));
                            let dst_slice = &mut src[i * r.stride..(i + 1) * r.stride];
                            let _ = crate::host::read_into(va as *const u8, dst_slice);
                        }
                    }
                    true
                } else {
                    false
                }
            } else {
                crate::host::read_into(r.src_va as *const u8, &mut src)
            };
            // SAFETY: `dst_ptr` points to a shared Metal buffer of at least `out_bytes`.
            let dst = unsafe { std::slice::from_raw_parts_mut(r.dst_ptr, out_bytes) };
            if ok {
                crate::primitive::expand_rects(&src, dst, r.stride, &r.elements);
            } else {
                dst.fill(0);
            }
        }
        for u in &self.buffer_uploads {
            if u.len == 0 {
                continue;
            }
            // SAFETY: `dst_ptr` points to a shared Metal buffer of at least `u.len` bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(u.dst_ptr, u.len) };
            if !crate::host::read_into(u.src_va as *const u8, dst) {
                dst.fill(0);
            }
        }
    }

    /// Copies any unwrapped texture-to-buffer staging downloads back into title
    /// memory once the GPU has finished running this segment, and notifies
    /// `crate::watch` of any GPU writes into title memory.
    pub(crate) fn finish_downloads(&self) {
        use gdk_core::memory_trace::{Kind, record};
        for d in &self.buffer_downloads {
            if d.len > 0 {
                record(Kind::GpuDownload, d.dst_va as usize, d.len, [0; 3]);
                let _writing = crate::watch::writing(d.dst_va as usize, d.len);
                crate::host::copy_mapped(d.dst_va as *mut u8, d.src_ptr, d.len, true);
            }
        }
        for &(at, len) in &self.gpu_writes {
            record(Kind::GpuWrote, at, len, [0; 3]);
            crate::watch::notify_written(at, len);
        }
    }
}

/// Root views a stage's argument bytes hold ([`Recording::arguments`]):
/// resolved again at submission (`metal::stream::Stream::fix_bytes`).
type ArgFixes = Vec<crate::metal::stream::ArgFix>;

// SAFETY: the stream's words and bytes are plain memory; textures are shared.
unsafe impl Send for Segment {}
// SAFETY: as above.
unsafe impl Sync for Segment {}

/// A root argument the title set.
#[derive(Clone, Debug, Default)]
enum Root {
    #[default]
    None,
    Table(u64),
    Constants(Vec<u32>),
    View(u64),
}

/// The open render pass: its colour and depth records, and size for targetless passes.
#[derive(Clone, Copy, PartialEq)]
struct PassKey {
    colors: [Option<(usize, [u32; 7])>; 8],
    depth: Option<(usize, [u32; 7])>,
    no_target_size: (u32, u32),
}

/// A full-target `ClearRenderTargetView` / `ClearDepthStencilView` deferred so
/// the next `pass` targeting the same subresource can merge it into
/// `MTLLoadActionClear` instead of opening an empty store+reload render pass.
struct PendingClear {
    resource: This,
    a: Attachment,
    tex: Arc<MetalTexture>,
    size: (u32, u32),
    slice_count: u32,
    view_format: u64,
    depth: bool,
    flags: u32,
    color: [f32; 4],
    dval: f32,
    sval: u8,
}

// SAFETY: `resource` is only used for pointer identity comparison, never dereferenced.
unsafe impl Send for PendingClear {}

/// One list's recording.
#[derive(Default)]
pub(crate) struct Recording {
    /// Segments closed before the current one (cut at waits), in order.
    done: Vec<Arc<Segment>>,
    current: Segment,
    /// `MACBOX_METAL_STATS=2`: what `current`'s programs named so far.
    notes: Option<Box<crate::metal::two_addresses::Notes>>,
    /// The root views the last [`Recording::arguments`] put in its bytes.
    arg_fixes: ArgFixes,
    pipeline: usize,
    /// Graphics (0) and compute (1) root arguments.
    roots: [Vec<Root>; 2],
    /// The view and sampler heaps.
    heaps: [usize; 2],
    /// Cached `(start, end, step, twin)` for bound `[view, sampler]` heaps.
    heap_spans: [Option<(u64, u64, u64, &'static crate::descriptor::metal::MetalHeap)>; 2],
    /// Reusable scratch buffers for `arguments_into` (avoiding per-draw/dispatch Vec allocs).
    arg_buf: Vec<u8>,
    stage_args: Vec<(RenderStage, Vec<u8>, ArgFixes)>,
    colors: Vec<Option<RtvRecord>>,
    depth: Option<RtvRecord>,
    viewports: Vec<[f32; 6]>,
    scissors: Vec<[u32; 4]>,
    topology: u32,
    blend: [f32; 4],
    stencil: u32,
    index: Option<(u64, u32, u32)>,
    pass: Option<PassKey>,
    /// The bound depth target the open pass was opened without
    /// ([`pass_samples`]).
    pass_left_out: Option<(usize, [u32; 7])>,
    /// Thread counts of the dispatch being bound (`DispatchX` counted in threads).
    thread_counts: [u32; 3],
    /// The title's vertex buffers by slot (pipelines with input layouts).
    vertex: [Option<VertexView>; 16],
    /// Depth/stencil textures used in the current segment (keyed by `Arc::as_ptr`).
    twin_uses: std::collections::HashMap<usize, TwinUse>,
    /// Depth/stencil table descriptors discovered in `arguments` for the current call.
    pending_twin_uses: Vec<(Arc<MetalTexture>, bool)>,
    /// `MACBOX_TEXTURE_BACK` textures written in the current segment, downloaded on segment close.
    texback_targets: Vec<crate::texback::MetalTarget>,
    /// Deferred full-target RTV/DSV clears merged into the next matching render pass.
    pending_clears: Vec<PendingClear>,
    /// Render state already emitted in the open pass (reset when a pass opens/ends).
    pass_rpipe: Option<(Handle, Handle)>,
    pass_raster: Option<(u64, u64, u64, [u32; 3], u64)>,
    pass_vp_dirty: bool,
    pass_sc_dirty: bool,
    pass_blend_dirty: bool,
    pass_sref_dirty: bool,
    /// Bitmask of vertex buffer slots already emitted in the open render pass.
    pass_vb_valid: u32,
    /// A barrier that may order indirect arguments (one without
    /// `K_BARRIER_NO_IND`) was recorded inside the open render pass.
    pass_saw_ind_barrier: bool,
    /// How the last pipeline with 64-bit image atomics makes them
    /// ([`Recording::order_atomics64`]).
    atomics64: Option<Atomics64>,
    /// Epoch-validated per-segment wrap & root-view translation caches (cleared
    /// on segment close or `unmap_epoch` change so every hit is already pinned
    /// in `self.current.pins`; `grow_epoch` clears only `root_entries`).
    cache_unmap_epoch: u64,
    cache_grow_epoch: u64,
    caches: Option<Box<RecordingCaches>>,
    /// mac (`crate::quad_mask`): the per-quad sample mask (list method
    /// 0x470) the next draws are under, if one leaves samples out.
    quad_mask: Option<u64>,
    /// The pixels of a quad the draw being bound keeps (user data
    /// `USER_QUAD_MASK`; all four without a mask).
    quad_bits: u32,
    /// mac (`crate::rays`): what the title's structure builder was asked
    /// for since [`Recording::flush_asks`]; empty without `MACBOX_HW_RAYS`.
    asks: Vec<Ask>,
}

/// The asks a recording keeps before it records them.
const MOST_WAITING_ASKS: usize = 256;

const REC_WRAP_SETS: usize = 32;
const REC_ROOT_SLOTS: usize = 64;

#[derive(Clone, Copy)]
struct RecWrapEntry {
    stamp: u64,
    start: u64,
    end: u64,
    base: crate::metal::memory::Place,
}

impl RecWrapEntry {
    const EMPTY: Self = Self {
        stamp: 0,
        start: 0,
        end: 0,
        base: crate::metal::memory::Place {
            handle: 0,
            offset: 0,
            wrap_offset: 0,
            gpu: 0,
            left: 0,
            id: None,
            wrap_id: 0,
        },
    };

    #[inline]
    fn lookup(&self, stamp: u64, va: u64, end_need: u64) -> Option<crate::metal::memory::Place> {
        if self.stamp == stamp && va >= self.start && end_need <= self.end {
            let d = va - self.start;
            Some(crate::metal::memory::Place {
                handle: self.base.handle,
                offset: self.base.offset + d,
                wrap_offset: d,
                gpu: self.base.gpu + d,
                left: (self.end - va) as usize,
                id: self.base.id,
                wrap_id: self.base.wrap_id,
            })
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct RecRootEntry {
    stamp: u64,
    va: u64,
    place: crate::metal::memory::Place,
}

impl RecRootEntry {
    const EMPTY: Self = Self {
        stamp: 0,
        va: 0,
        place: RecWrapEntry::EMPTY.base,
    };
}

struct RecordingCaches {
    stamp: u64,
    wrap_mru: RecWrapEntry,
    wrap_sets: [[RecWrapEntry; 2]; REC_WRAP_SETS],
    root_entries: [RecRootEntry; REC_ROOT_SLOTS],
}

impl RecordingCaches {
    fn new() -> Box<Self> {
        Box::new(Self {
            stamp: 1,
            wrap_mru: RecWrapEntry::EMPTY,
            wrap_sets: [[RecWrapEntry::EMPTY; 2]; REC_WRAP_SETS],
            root_entries: [RecRootEntry::EMPTY; REC_ROOT_SLOTS],
        })
    }

    fn clear_roots(&mut self) {
        for entry in &mut self.root_entries {
            entry.stamp = 0;
        }
    }

    fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.stamp = 1;
            self.wrap_mru.stamp = 0;
            for set in &mut self.wrap_sets {
                set[0].stamp = 0;
                set[1].stamp = 0;
            }
            for entry in &mut self.root_entries {
                entry.stamp = 0;
            }
        }
    }
}

/// Root views by what went wrong (no wrap holds the address, its wrap ends
/// before the view's range does, a null view), and the shaders of the
/// first few: what the GPU would fault on (a root view has no bounds).
static ROOT_VIEW_MISSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn root_view_note(hash: &str, why: usize, address: u64, len: u64, left: u64) {
    if ROOT_VIEW_MISSES[why].fetch_add(1, Ordering::Relaxed) < 8 {
        let what = ["no wrap holds it", "its wrap ends first", "null"][why];
        tracing::warn!(hash, address = format_args!("{address:#x}"), len, left, "metal: a root view {what}");
    }
}

fn new_recording() -> Recording {
    Recording {
        blend: [1.0; 4],
        caches: Some(RecordingCaches::new()),
        ..Default::default()
    }
}

/// A new list's recording, with the pipeline `CreateCommandList` set (as
/// `Reset` sets its own): D3D12 makes it current from the start.
pub(super) fn recording_with_pipeline(pipeline: This) -> Recording {
    Recording { pipeline: pipeline as usize, ..new_recording() }
}

/// Runs `f` with list `this`'s recording for state-only methods (never calls
/// `memory::translate`, so skips `collecting_into` and timing overhead).
#[inline]
fn with_state(this: This, f: impl FnOnce(&mut Recording)) {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    let mut r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    let r = r.get_or_insert_with(new_recording);
    f(&mut *r);
}

/// Runs `f` with list `this`'s recording for command methods that may resolve
/// title memory, pinning wraps directly into the current segment's `Pins`.
fn with(this: This, f: impl FnOnce(&mut Recording)) {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    let mut r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    let r = r.get_or_insert_with(new_recording);
    let (unmap_epoch, grow_epoch) = crate::metal::memory::epochs();
    if r.current.unmap_epoch == 0 {
        r.current.unmap_epoch = unmap_epoch;
        r.current.grow_epoch = grow_epoch;
        r.cache_unmap_epoch = unmap_epoch;
        r.cache_grow_epoch = grow_epoch;
    } else if r.cache_unmap_epoch != unmap_epoch {
        if let Some(c) = r.caches.as_mut() {
            c.clear();
        }
        r.cache_unmap_epoch = unmap_epoch;
        r.cache_grow_epoch = grow_epoch;
    } else if r.cache_grow_epoch != grow_epoch {
        if let Some(c) = r.caches.as_mut() {
            c.clear_roots();
        }
        r.cache_grow_epoch = grow_epoch;
    }
    // Pin directly into `r.current.pins` so wraps already pinned by this
    // segment never touch `PINNED` again.
    let mut pins = std::mem::take(&mut r.current.pins);
    crate::metal::memory::collecting_into(&mut pins, || f(&mut *r));
    r.current.pins = pins;
}

/// [`with`] for a draw or dispatch (`call`): while a frame snapshot is
/// armed (`crate::metal::snap`), one that recorded something is then
/// dumped if its pipeline is named. Otherwise one atomic load.
fn with_snap(this: This, call: &'static str, f: impl FnOnce(&mut Recording)) {
    with(this, |r| {
        let mark = crate::metal::snap::armed().then(|| r.current.stream.words().len());
        f(r);
        if let Some(mark) = mark
            && r.current.stream.words().len() != mark
        {
            r.snap_after_call(call);
        }
    });
}

/// The list's segments to submit: those it closed, in order.
pub(crate) fn segments(this: This) -> Vec<Arc<Segment>> {
    // SAFETY: the queue passes lists the title submits.
    let list = unsafe { &*this.cast::<List>() };
    let r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    r.as_ref().map(|r| r.done.clone()).unwrap_or_default()
}

/// Whether `list` is a list of ours that records for Metal (its method
/// table is [`table`]'s). For pointers that may be anything.
pub(crate) fn is_list(list: This) -> bool {
    let mut table = [0u8; 8];
    !list.is_null()
        && crate::host::read_into(list.cast(), &mut table)
        && [&super::METAL_LIST_FUNCTIONS, &super::METAL_NEWER_LIST_FUNCTIONS]
            .iter()
            .any(|t| t.0.as_ptr() as usize == usize::from_ne_bytes(table))
}

/// mac (`crate::rays`): `list` ([`is_list`]) has recorded the dispatches
/// that build what `asks` name. They wait for the ones after them; `now`:
/// they are recorded here, with those that waited, because what follows may
/// walk them.
pub(crate) fn take_asks(list: This, asks: Vec<Ask>, now: bool) {
    with(list, |r| {
        r.asks.extend(asks);
        if now || r.asks.len() >= MOST_WAITING_ASKS {
            r.flush_asks();
        }
    });
}

/// The last ask for `dest` that waits in `list`, if that is one of ours.
pub(crate) fn waiting_ask(list: This, dest: u64) -> Option<Ask> {
    if !is_list(list) {
        return None;
    }
    let mut ask = None;
    with_state(list, |r| ask = r.asks.iter().rev().find(|a| a.dest() == dest).copied());
    ask
}

impl Recording {
    /// Records the structure builds that wait (`crate::rays`), those left
    /// without a list first: after everything recorded so far, so after the
    /// title's builder wrote what they read. Records nothing if none wait.
    fn flush_asks(&mut self) {
        let mut asks = crate::rays::take_homeless();
        asks.append(&mut self.asks);
        if !asks.is_empty() {
            self.record_asks(asks);
        }
    }

    /// Before a dispatch of `p`: if its program asks Metal's structures, the
    /// builds that wait are recorded first, and what was forgotten since
    /// (memory unmapped) is said. A bottom level built again after the top
    /// level it is in then takes that one's entry away before the walk, which
    /// reads the nodes, as it would without the structures. A walk in a list
    /// of its own needs nothing here: a list records what waits when it is
    /// closed, so before any list the title runs after it.
    fn before_walk(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        if !p.ray_query {
            return;
        }
        self.flush_asks();
        if crate::rays::owes() {
            self.record_asks(Vec::new());
        }
        crate::rays::note_walk();
    }

    fn record_asks(&mut self, mut asks: Vec<Ask>) {
        self.barrier_all();
        for ask in &asks {
            if !matches!(ask, Ask::Forget { .. }) {
                crate::metal::pages::name_tree(ask.dest(), ask.most_bytes());
                crate::rays::note_place(ask.dest(), ask.most_bytes());
            }
        }
        // The bound view heap's page table, else that of ours that never goes.
        let tables = self
            .view_twin()
            .and_then(|t| t.table_and_entries())
            .or_else(|| crate::descriptor::metal::own()?.table_and_entries());
        if tables.is_none() {
            crate::rays::forget_all(&mut asks);
        }
        crate::rays::record(&mut self.current.stream, &mut self.current.rays, tables.unwrap_or_default(), &asks);
    }

    fn reset_pass_state(&mut self) {
        self.pass_rpipe = None;
        self.pass_raster = None;
        self.pass_vp_dirty = true;
        self.pass_sc_dirty = true;
        self.pass_blend_dirty = true;
        self.pass_sref_dirty = true;
        self.pass_vb_valid = 0;
        self.pass_saw_ind_barrier = false;
    }

    /// Records a barrier that may order indirect arguments, noting whether
    /// it sits inside the open render pass.
    fn emit_indirect_barrier(&mut self) {
        self.pass_saw_ind_barrier = self.pass.is_some();
        self.current.stream.barrier();
    }

    /// Ends the open render pass before a graphics indirect draw when a
    /// barrier that may order indirect arguments was recorded inside it.
    /// The bridge clamps a pass's indirect records when the pass opens, and
    /// its scan stops at such a barrier, so a draw after it in the same pass
    /// would have no clamped records and would not run. The draw reopens the
    /// pass after the barrier, and that pass clamps its records.
    fn prepare_render_indirect(&mut self) {
        if self.pass_saw_ind_barrier && self.pass.is_some() {
            INDIRECT_PASS_BREAKS.fetch_add(1, Ordering::Relaxed);
            self.end_pass();
        }
    }

    /// Before a draw or a dispatch (`compute`) of a pipeline that makes
    /// 64-bit image atomics as `kind` says: keeps Metal's own and those
    /// under lock words apart. A lock's holder loads the texel and stores it
    /// back, so an atomic of Metal's own on that texel in between is lost,
    /// and the title may well have no barrier there, since it needs none
    /// between atomics. Where the kind changes, everything before is waited
    /// for: with a barrier between dispatches, with a new pass between
    /// draws, because nothing in a pass waits for its earlier fragments. A
    /// list's first such dispatch may follow another list's in one encoder,
    /// so it takes the barrier too; a pass's fragments always wait for what
    /// was recorded before it.
    ///
    /// Without `both` ([`crate::mac_switches::native_image_minmax`]) every
    /// program is of one kind, and nothing is recorded.
    ///
    /// Not kept apart: two stages of one pipeline that differ in kind, and
    /// work on two queues with no fence between.
    fn order_atomics64(&mut self, kind: Option<Atomics64>, compute: bool, both: bool) {
        let Some(kind) = kind.filter(|_| both) else { return };
        let last = self.atomics64.replace(kind);
        if last == Some(kind) || last.is_none() && !compute {
            return;
        }
        if last.is_some() {
            ATOMICS64_TURNS.fetch_add(1, Ordering::Relaxed);
        }
        self.end_pass();
        self.current.stream.barrier();
    }

    fn translate_cached(&mut self, va: u64, len: u64) -> Option<crate::metal::memory::Place> {
        let caches = self.caches.get_or_insert_with(RecordingCaches::new);
        let stamp = caches.stamp;
        let set_idx = ((va >> 16) as usize) & (REC_WRAP_SETS - 1);
        if va != 0
            && let Some(end_need) = va.checked_add(len.max(1))
        {
            if let Some(p) = caches.wrap_mru.lookup(stamp, va, end_need) {
                return Some(p);
            }
            if let Some(p) = caches.wrap_sets[set_idx][0].lookup(stamp, va, end_need) {
                caches.wrap_mru = caches.wrap_sets[set_idx][0];
                return Some(p);
            }
            if let Some(p) = caches.wrap_sets[set_idx][1].lookup(stamp, va, end_need) {
                let e = caches.wrap_sets[set_idx][1];
                caches.wrap_sets[set_idx].swap(0, 1);
                caches.wrap_mru = e;
                return Some(p);
            }
        }
        let (p, is_single) = crate::metal::memory::translate_checked(va, len)?;
        if is_single && va != 0 && (p.left as u64) >= len && p.offset >= p.wrap_offset && p.gpu >= p.wrap_offset {
            let start = va - p.wrap_offset;
            let end = va + p.left as u64;
            let entry = RecWrapEntry {
                stamp,
                start,
                end,
                base: crate::metal::memory::Place {
                    handle: p.handle,
                    offset: p.offset - p.wrap_offset,
                    wrap_offset: 0,
                    gpu: p.gpu - p.wrap_offset,
                    left: (end - start) as usize,
                    id: p.id,
                    wrap_id: p.wrap_id,
                },
            };
            if caches.wrap_sets[set_idx][0].stamp == stamp && caches.wrap_sets[set_idx][0].start == start {
                caches.wrap_sets[set_idx][0] = entry;
            } else {
                caches.wrap_sets[set_idx][1] = caches.wrap_sets[set_idx][0];
                caches.wrap_sets[set_idx][0] = entry;
            }
            caches.wrap_mru = entry;
        }
        Some(p)
    }

    fn translate_root_view_cached(&mut self, va: u64) -> Option<crate::metal::memory::Place> {
        if va == 0 {
            return None;
        }
        let caches = self.caches.get_or_insert_with(RecordingCaches::new);
        let stamp = caches.stamp;
        let slot = ((va >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize;
        let entry = caches.root_entries[slot];
        if entry.stamp == stamp && entry.va == va {
            return Some(entry.place);
        }
        let p = crate::metal::memory::translate_root_view(va)?;
        caches.root_entries[slot] = RecRootEntry { stamp, va, place: p };
        Some(p)
    }

    /// A barrier over everything, as [`barrier`] records for no barriers:
    /// every deferred clear flushed, the open pass ended, a full barrier.
    fn barrier_all(&mut self) -> crate::barrier_groups::Outcome {
        let pass_ended = self.pass.is_some();
        let clears = self.pending_clears.len() as u32;
        self.flush_pending_clears();
        self.end_pass();
        self.emit_indirect_barrier();
        crate::barrier_groups::Outcome { full: true, pass_ended, clears, ..Default::default() }
    }

    /// Whether the open pass draws to one of `resources` (the resource
    /// itself, or its Metal texture, bound as a colour or depth target).
    fn pass_draws_to_any(&self, resources: &[This]) -> bool {
        self.pass.is_some()
            && resources.iter().any(|&res| {
                let direct = self.colors.iter().flatten().any(|c| c.resource == res)
                    || self.depth.is_some_and(|d| d.resource == res);
                if direct {
                    return true;
                }
                let Some(th) = crate::metal::texture::texture(res).map(|t| t.handle) else {
                    return false;
                };
                self.colors
                    .iter()
                    .flatten()
                    .any(|c| crate::metal::texture::texture(c.resource).is_some_and(|t| t.handle == th))
                    || self.depth.is_some_and(|d| {
                        crate::metal::texture::texture(d.resource).is_some_and(|t| t.handle == th)
                    })
            })
    }

    /// `MACBOX_METAL_BARRIER_GROUPS=parse`: what `count` barrier groups at
    /// `groups` ask for (`crate::barrier_groups::analyze`), recorded as
    /// [`barrier`] records the same transitions, except buffer entries:
    /// texture-only (`K_BARRIER_NO_IND`) unless they may order indirect
    /// arguments, where [`barrier`] makes any buffer transition full.
    /// Without `parse`: a barrier over everything, plus what the groups ask
    /// of depth twins.
    fn barrier_groups(&mut self, count: u32, groups: *const u8, parse: bool) -> crate::barrier_groups::Outcome {
        let mut plan = crate::barrier_groups::analyze(
            count,
            groups,
            // Into UNORDERED_ACCESS: the twin the title's UAV writes reach.
            |res| {
                let t = crate::metal::texture::texture(res as This)?;
                (format::has_depth(t.format) && t.depth_twin().is_some()).then_some(t)
            },
            // Out of it: only a twin that exists (never made here).
            |res| {
                let t = crate::metal::texture::existing(res as This)?;
                (format::has_depth(t.format) && t.twin_newer().is_some()).then_some(t)
            },
        );
        if !parse {
            plan.everything();
        }
        let mut o = crate::barrier_groups::Outcome {
            entries: plan.entries,
            elided: plan.elided,
            unread: plan.unread,
            twin_syncs: plan.syncs.len() as u32,
            ..Default::default()
        };
        // Before the early return: an acquire from UNDEFINED emits nothing.
        for t in &plan.fresh {
            self.discard_into_twin(t);
        }
        if !plan.emit {
            return o;
        }
        let had_pass = self.pass.is_some();
        let clears = self.pending_clears.len();
        if plan.global {
            self.flush_pending_clears();
            self.end_pass();
        } else {
            let touched: Vec<This> = plan.touched.iter().map(|&r| r as This).collect();
            let hits_target = self.pass_draws_to_any(&touched);
            for &res in &touched {
                self.flush_clears_for(res);
            }
            if hits_target {
                self.end_pass();
            }
        }
        if plan.global || plan.indirect {
            self.emit_indirect_barrier();
            o.full = true;
        } else {
            self.current.stream.barrier_no_indirect();
            o.no_indirect = true;
        }
        self.move_twins(&plan.syncs);
        if crate::metal::snap::armed() {
            self.snap_written(&plan.written);
        }
        o.pass_ended = had_pass && self.pass.is_none();
        o.clears = clears.saturating_sub(self.pending_clears.len()) as u32;
        o
    }

    fn end_pass(&mut self) {
        if self.pass.take().is_some() {
            self.current.stream.end_pass();
            self.reset_pass_state();
        }
    }

    /// Closes the current segment (its pass ended, its stream sealed) into
    /// `done`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn close(&mut self) {
        self.close_with(Vec::new());
    }

    fn note_texback(&mut self, resource: This) {
        if !crate::texback::wanted(resource)
            || self.texback_targets.iter().any(|t| t.owner() == resource as usize && t.valid())
        {
            return;
        }
        if let Some(target) = crate::texback::MetalTarget::new(resource) {
            self.texback_targets.push(target);
        }
    }

    fn emit_clear(&mut self, c: PendingClear) {
        let mut a = c.a;
        let first = a.slice;
        let layered = c.slice_count > 1 && c.tex.kind != crate::metal::texture::kind::THREE;
        if c.depth {
            let has_stencil = format::has_stencil(c.tex.format);
            let emit = |stream: &mut crate::metal::Stream, base: Attachment, layers: u32| {
                let d = Attachment { load: if c.flags & 1 != 0 { 1 } else { 0 }, ..base };
                let s = Attachment { load: if c.flags & 2 != 0 { 1 } else { 0 }, ..base };
                stream.pass(&[], Some((d, c.dval)), has_stencil.then_some((s, c.sval)), c.size, c.tex.samples, layers);
                stream.end_pass();
            };
            if layered && first == 0 {
                emit(&mut self.current.stream, a, c.slice_count);
            } else if layered
                && let Some(v) = c.tex.view((c.view_format, c.tex.kind, 0, c.tex.mips, u32::from(first), c.slice_count, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
                emit(&mut self.current.stream, a, c.slice_count);
            } else {
                for s in 0..c.slice_count {
                    a.slice = first + s as u16;
                    emit(&mut self.current.stream, a, 1);
                }
            }
        } else {
            a.load = 1;
            if layered && first == 0 {
                self.current.stream.pass(&[(a, c.color)], None, None, c.size, c.tex.samples, c.slice_count);
                self.current.stream.end_pass();
            } else if layered
                && let Some(v) = c.tex.view((c.view_format, c.tex.kind, 0, c.tex.mips, u32::from(first), c.slice_count, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
                self.current.stream.pass(&[(a, c.color)], None, None, c.size, c.tex.samples, c.slice_count);
                self.current.stream.end_pass();
            } else {
                for s in 0..c.slice_count {
                    a.slice = first + s as u16;
                    self.current.stream.pass(&[(a, c.color)], None, None, c.size, c.tex.samples, 1);
                    self.current.stream.end_pass();
                }
            }
        }
        self.current.keep.push(c.tex);
    }

    /// Emits deferred clears in order, consecutive ones that can share a
    /// render pass in one (`crate::clear_merge`), the rest as [`Self::emit_clear`].
    fn emit_clears(&mut self, pending: Vec<PendingClear>) {
        if pending.len() < 2 || !crate::clear_merge::on() {
            for c in pending {
                self.emit_clear(c);
            }
            return;
        }
        let shapes: Vec<crate::clear_merge::Shape> = pending
            .iter()
            .map(|c| crate::clear_merge::Shape {
                mergeable: c.slice_count == 1 && c.tex.kind != crate::metal::texture::kind::THREE && c.tex.samples <= 1,
                size: c.size,
                texture: c.tex.handle,
                depth: c.depth,
                bytes: if c.depth { 0 } else { crate::clear_merge::color_bytes(c.tex.format) },
            })
            .collect();
        let mut pending = pending.into_iter();
        for len in crate::clear_merge::runs(&shapes) {
            if len == 1 {
                if let Some(c) = pending.next() {
                    self.emit_clear(c);
                }
                continue;
            }
            let mut colors: Vec<(Attachment, [f32; 4])> = Vec::with_capacity(len);
            let mut depth = None;
            let mut stencil = None;
            let mut size = (0, 0);
            for c in pending.by_ref().take(len) {
                size = c.size;
                if c.depth {
                    depth = Some((Attachment { load: if c.flags & 1 != 0 { 1 } else { 0 }, ..c.a }, c.dval));
                    if format::has_stencil(c.tex.format) {
                        stencil = Some((Attachment { load: if c.flags & 2 != 0 { 1 } else { 0 }, ..c.a }, c.sval));
                    }
                } else {
                    colors.push((Attachment { load: 1, ..c.a }, c.color));
                }
                self.current.keep.push(c.tex);
            }
            self.current.stream.pass(&colors, depth, stencil, size, 1, 1);
            self.current.stream.end_pass();
            crate::clear_merge::note_merged(len);
        }
    }

    fn flush_pending_clears(&mut self) {
        if self.pending_clears.is_empty() {
            return;
        }
        self.end_pass();
        let pending = std::mem::take(&mut self.pending_clears);
        self.emit_clears(pending);
    }

    fn flush_clears_for(&mut self, resource: This) {
        if self.pending_clears.is_empty() {
            return;
        }
        let handle = crate::metal::texture::texture(resource).map(|t| t.handle);
        let matches = |c: &PendingClear| c.resource == resource || handle.is_some_and(|h| c.tex.handle == h);
        if !self.pending_clears.iter().any(&matches) {
            return;
        }
        self.end_pass();
        let mut keep = Vec::new();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            if matches(&c) {
                self.emit_clear(c);
            } else {
                keep.push(c);
            }
        }
        self.pending_clears = keep;
    }

    fn flush_clears_for_handle(&mut self, handle: Handle) {
        if self.pending_clears.is_empty() {
            return;
        }
        if !self.pending_clears.iter().any(|c| c.tex.handle == handle) {
            return;
        }
        self.end_pass();
        let mut keep = Vec::new();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            if c.tex.handle == handle {
                self.emit_clear(c);
            } else {
                keep.push(c);
            }
        }
        self.pending_clears = keep;
    }

    /// Clears `rects` of `slices` slices of `t` from `at.slice` on, keeping
    /// the rest: after the clears of `t` still pending, in passes of its own
    /// (one a slice for all the rectangles), so an open pass ends.
    fn clear_rects(&mut self, t: Arc<MetalTexture>, at: Attachment, slices: u32, what: RectClear, rects: &[[u32; 4]]) {
        self.end_pass();
        self.flush_clears_for_handle(t.handle);
        self.current.stream.clear_rects(at, slices, what, rects);
        self.current.keep.push(t);
        RECT_CLEARS.fetch_add(1, Ordering::Relaxed);
    }

    fn open_pass_uses_handle(&self, handle: Handle) -> bool {
        self.pass.is_some()
            && (self
                .colors
                .iter()
                .flatten()
                .any(|c| crate::metal::texture::texture(c.resource).is_some_and(|t| t.handle == handle))
                || self
                    .depth
                    .is_some_and(|d| crate::metal::texture::texture(d.resource).is_some_and(|t| t.handle == handle)))
    }

    fn close_with(&mut self, uploads: Vec<Arc<super::Upload>>) {
        self.flush_asks();
        self.flush_pending_clears();
        self.end_pass();
        if !self.texback_targets.is_empty() {
            self.current.stream.barrier();
            for target in self.texback_targets.drain(..) {
                if let Some((back, tex)) = crate::texback::record_metal(&mut self.current.stream, target) {
                    self.current.texbacks.push(back);
                    self.current.keep.push(tex);
                }
            }
            self.current.stream.barrier();
        }
        if let Some(c) = self.caches.as_mut() {
            c.clear();
        }
        self.cache_unmap_epoch = 0;
        self.cache_grow_epoch = 0;
        let mut segment = std::mem::take(&mut self.current);
        segment.twin_uses = self.twin_uses.drain().map(|(_, u)| u).collect();
        segment.uploads = uploads;
        segment.stream.finish();
        if let Some(notes) = self.notes.as_mut() {
            segment.addresses = notes.take();
        }
        segment.stream.sealed();
        self.done.push(Arc::new(segment));
    }

    /// Tracks a use of depth/stencil texture `t` on `side` (`DEPTH` or `TWIN`),
    /// recording an intra-segment sync when an earlier write in this segment
    /// left the other side newer.
    fn use_depth_twin(&mut self, t: &Arc<MetalTexture>, side: u8, writes: bool) {
        use crate::metal::texture::{BOTH, DEPTH};
        if !format::has_depth(t.format) {
            return;
        }
        let key = Arc::as_ptr(t) as usize;
        let copy = match self.twin_uses.entry(key) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(TwinUse { depth: t.clone(), first: side, late: None, last: writes.then_some(side) });
                None
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let u = e.get_mut();
                let current = match u.last {
                    None => u.first == side,
                    Some(newer) => newer == BOTH || newer == side,
                };
                let mut copy = (!current).then_some(side == DEPTH);
                if copy.is_some() && u.last.is_none() {
                    u.late = u.late.or(Some(side));
                    copy = None;
                }
                if copy.is_some() {
                    u.last = Some(BOTH);
                }
                if writes {
                    u.last = Some(side);
                }
                copy
            }
        };
        if let Some(to_depth) = copy {
            self.end_pass();
            if t.record_twin_sync(to_depth, &mut self.current.stream) {
                self.current.keep.push(t.clone());
            }
        }
    }

    /// Depth/stencil texture `t` enters unordered access with undefined
    /// contents: its twin is written next and becomes the newer side, with
    /// nothing copied into it. Heap-indexed views write the twin without
    /// the list seeing it, so the move out of unordered access needs this
    /// to copy the twin back.
    fn discard_into_twin(&mut self, t: &Arc<MetalTexture>) {
        use crate::metal::texture::{BOTH, TWIN};
        if !format::has_depth(t.format) {
            return;
        }
        self.twin_uses
            .entry(Arc::as_ptr(t) as usize)
            .and_modify(|u| u.last = Some(TWIN))
            // First side BOTH: the prelude copies nothing into either side.
            .or_insert_with(|| TwinUse { depth: t.clone(), first: BOTH, late: None, last: Some(TWIN) });
    }

    /// Depth/stencil textures a barrier moves into unordered access or
    /// (true) out of it. Heap-indexed views may have written the twin in
    /// this list with the move in recorded in another, so a move out counts
    /// as a write first: the copy lands here, not before the list.
    fn move_twins(&mut self, moves: &[(Arc<MetalTexture>, bool)]) {
        use crate::metal::texture::{DEPTH, TWIN};
        for (i, (t, out)) in moves.iter().enumerate() {
            // One copy takes every subresource a call moves out.
            if *out && moves[..i].iter().any(|(u, o)| *o && Arc::ptr_eq(u, t)) {
                continue;
            }
            self.use_depth_twin(t, TWIN, true);
            if *out {
                self.use_depth_twin(t, DEPTH, false);
            }
        }
    }

    /// Applies depth/stencil descriptor uses collected by `arguments`.
    fn apply_pending_twin_uses(&mut self) {
        use crate::metal::texture::{DEPTH, TWIN};
        let pending = std::mem::take(&mut self.pending_twin_uses);
        for (t, uav) in pending {
            let side = if uav { TWIN } else { DEPTH };
            self.use_depth_twin(&t, side, uav);
        }
    }

    /// The view and sampler heaps' Metal twins; with no view heap bound,
    /// ours (for title memory).
    #[inline]
    fn heap_handles(&self) -> (Handle, Handle) {
        let views = self.view_twin().map_or(0, |t| t.handle());
        let samplers = self.heap_spans[1]
            .map(|(_, _, _, t)| t.handle())
            .or_else(|| (self.heaps[1] != 0).then(|| crate::descriptor::heap(self.heaps[1] as This).metal().map(|t| t.handle())).flatten())
            .unwrap_or(0);
        (views, samplers)
    }

    /// The bound view heap's Metal twin, else ours.
    #[inline]
    fn view_twin(&self) -> Option<&'static crate::descriptor::metal::MetalHeap> {
        if let Some((_, _, _, t)) = self.heap_spans[0] {
            return Some(t);
        }
        match self.heaps[0] {
            0 => crate::descriptor::metal::own(),
            h => crate::descriptor::heap(h as This).metal(),
        }
    }

    /// The bound heap holding `handle`: its start, and which.
    fn heap_of(&self, handle: u64) -> Option<(u64, usize)> {
        for (i, span) in self.heap_spans.iter().enumerate() {
            if let Some((start, end, _, _)) = *span
                && handle >= start
                && handle < end
            {
                return Some((start, i));
            }
        }
        self.heaps.iter().enumerate().filter(|(_, h)| **h != 0).find_map(|(i, &h)| {
            let heap = crate::descriptor::heap(h as This);
            heap.index(handle).map(|_| (heap.start, i))
        })
    }

    /// Stage `stage`'s root arguments into `out` and `arg_fixes` (cleared and
    /// reused by the caller to avoid per-draw/dispatch heap allocations).
    fn arguments_into(
        &mut self,
        p: &'static crate::pipeline::metal::MetalPipeline,
        stage: usize,
        compute: bool,
        out: &mut Vec<u8>,
        arg_fixes: &mut ArgFixes,
    ) -> bool {
        use crate::metal::stream::ArgFix;
        #[cfg(test)]
        let _timed = crate::record_bench::Arguments::start();
        out.clear();
        arg_fixes.clear();
        let (shader, visibility) = &p.stages[stage];
        let Some(translated) = shader.translated() else { return false };
        let t = &translated.host;
        let binding = &p.layout.stages[stage];
        let roots_i = usize::from(compute);
        if out.capacity() < 192 {
            out.reserve(192 - out.len());
        }
        let seen = |v: Visibility| v == *visibility || v == Visibility::All;
        for (index, param) in p.layout.root.params.iter().enumerate() {
            // Each stage's container carries `layout.root.for_stage(*visibility)`,
            // so its top-level argument buffer holds only parameters visible to
            // this stage (or all stages), in order from offset 0.
            if !seen(param.visibility) {
                continue;
            }
            let index = index as u32;
            match param.kind {
                ParamKind::Constants { dwords } => {
                    let base = out.len();
                    let n = dwords as usize;
                    let mut values_stack = [0u32; 64];
                    let mut values_heap = Vec::new();
                    let values: &mut [u32] = if n <= values_stack.len() {
                        &mut values_stack[..n]
                    } else {
                        values_heap.resize(n, 0);
                        &mut values_heap
                    };
                    if binding.user_data.is_some_and(|(at, _)| at == index) {
                        let mut rp_stack = [(0u64, None); 16];
                        let mut rp_len = 0usize;
                        let mut rp_heap: Vec<(u64, Option<crate::metal::memory::Place>)> = Vec::new();
                        for u in &t.user_data {
                            let root_addr = if u.root == RootType::Descriptor
                                && matches!(
                                    u.dword,
                                    gdk_shader::emit::ROOT_SRV_VIEW
                                        | gdk_shader::emit::ROOT_UAV_VIEW
                                        | gdk_shader::emit::ROOT_VIEW_OFFSET
                                )
                                && let Some(Root::View(address)) = self.roots[roots_i].get(usize::from(u.slot))
                                && *address != 0
                            {
                                Some(*address)
                            } else {
                                None
                            };
                            let cached_place = if let Some(address) = root_addr {
                                if let Some(&(_, p)) = rp_stack[..rp_len]
                                    .iter()
                                    .chain(rp_heap.iter())
                                    .find(|&&(a, _)| a == address)
                                {
                                    Some(p)
                                } else {
                                    crate::metal::pages::name_holding(address, 1);
                                    let p = self.translate_root_view_cached(address);
                                    if rp_len < rp_stack.len() {
                                        rp_stack[rp_len] = (address, p);
                                        rp_len += 1;
                                    } else {
                                        rp_heap.push((address, p));
                                    }
                                    Some(p)
                                }
                            } else {
                                None
                            };
                            let value = match cached_place {
                                Some(place) => self.root_view_value(u.dword, place),
                                None => self.user_value(compute, u.slot, u.root, u.dword),
                            };
                            if let Some(v) = values.get_mut(u.index as usize) {
                                let Some(val) = value else { return false };
                                *v = val;
                                if let Some(address) = root_addr {
                                    let byte = base + u.index as usize * 4;
                                    if u.dword == gdk_shader::emit::ROOT_VIEW_OFFSET {
                                        arg_fixes.push(ArgFix::WrapOffset { byte, va: address });
                                    } else if (u.dword == gdk_shader::emit::ROOT_SRV_VIEW
                                        || u.dword == gdk_shader::emit::ROOT_UAV_VIEW)
                                        && let Some(first) = self.view_twin().and_then(|tw| tw.pair_first())
                                    {
                                        arg_fixes.push(ArgFix::PairIndex {
                                            byte,
                                            va: address,
                                            first,
                                            uav: u.dword == gdk_shader::emit::ROOT_UAV_VIEW,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    // SAFETY: `values` is a contiguous slice of `u32` on little-endian x86_64.
                    let raw = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) };
                    out.extend_from_slice(raw);
                }
                _ => {
                    let title_slot = binding
                        .root_cbvs
                        .iter()
                        .chain(&binding.root_srvs)
                        .chain(&binding.root_uavs)
                        .find(|(_, at)| *at == index)
                        .map(|(slot, _)| *slot);
                    // The view-stride table (root SRV t255): the view heap
                    // twin's, as the D3D12 path binds its host heap's.
                    let strides = matches!(param.kind, ParamKind::Srv) && title_slot == Some(gdk_shader::emit::VIEW_STRIDES);
                    let mut fix = None;
                    let slot_addr = title_slot.map(|s| match self.roots[roots_i].get(usize::from(s)) {
                        Some(Root::View(a)) => Some(*a),
                        _ => None,
                    });
                    let gpu = match slot_addr {
                        _ if strides => self.view_twin().and_then(|t| t.strides()).unwrap_or(0),
                        Some(Some(address)) if address != 0 => {
                            let fallback: u64 = if matches!(param.kind, ParamKind::Cbv) { 1 << 16 } else { 1 << 20 };
                            let cap: u64 = if matches!(param.kind, ParamKind::Cbv) { 1 << 16 } else { 256 << 20 };
                            let len = crate::shadow::buffer_holding(address, 1)
                                .map_or(fallback, |(start, len)| (start + len - address).clamp(4, cap));
                            crate::metal::pages::name_holding(address, len);
                            // Resolved again at submission (below, `fix`).
                            fix = Some((address, len));
                            match self.translate_cached(address, len) {
                                Some(p) => {
                                    if (p.left as u64) < len {
                                        root_view_note(&shader.hash, 1, address, len, p.left as u64);
                                    }
                                    p.gpu
                                }
                                None => {
                                    root_view_note(&shader.hash, 0, address, len, 0);
                                    crate::metal::pages::no_memory(matches!(param.kind, ParamKind::Uav)).unwrap_or(0)
                                }
                            }
                        }
                        // A null root view (address 0, or never set): ours,
                        // as above, rather than GPU address 0.
                        Some(_) => {
                            root_view_note(&shader.hash, 2, 0, 0, 0);
                            crate::metal::pages::no_memory(matches!(param.kind, ParamKind::Uav)).unwrap_or(0)
                        }
                        // Title memory: the page table, the written-pages
                        // bitmap and the view addresses (`crate::metal::pages`).
                        None => {
                            let memory = self.view_twin().and_then(|t| t.memory());
                            let ours = if binding.memory == Some(index) {
                                memory.map(|(table, _)| table)
                            } else if binding.memory_dirty == Some(index) {
                                crate::metal::pages::bitmap()
                            } else if binding.view_addresses == Some(index) {
                                memory.map(|(_, addresses)| addresses)
                            } else if p.layout.marks.is_some_and(|(marks, _)| marks == index) {
                                self.view_twin().and_then(|t| t.marks())
                            } else if p.layout.marks.is_some_and(|(_, writes)| writes == index) {
                                crate::metal::pages::view_writes()
                            } else {
                                None
                            };
                            ours.unwrap_or(0)
                        }
                    };
                    // 8-byte entries at 8-byte offsets, as the converter
                    // lays them out after an odd count of constants.
                    out.resize(out.len().next_multiple_of(8), 0);
                    if let Some((va, len)) = fix {
                        arg_fixes.push(ArgFix::Gpu { byte: out.len(), va, len });
                    }
                    out.extend(gpu.to_le_bytes());
                }
            }
        }
        // The stage's static samplers' table, after its parameters
        // (`descriptor::metal::static_sampler_table`).
        if p.layout.root.samplers.iter().any(|s| seen(s.visibility)) {
            out.resize(out.len().next_multiple_of(8), 0);
            out.extend(p.static_samplers.get(stage).copied().unwrap_or(0).to_le_bytes());
        }
        // Each table the stage reads: batch-mirror any newly written slots
        // (sharing one `BUILDING` read lock, `WrapCacheGuard`, stripe lock,
        // `VIEWS` read lock, and `USES` update) and record depth-twin uses.
        let mut last_slot: Option<(u8, u64, u64, u64, u64, &'static crate::descriptor::metal::MetalHeap)> = None;
        let mut dirty_twin: Option<&'static crate::descriptor::metal::MetalHeap> = None;
        let mut dirty_stack = [(0u32, 0u64); 32];
        let mut dirty_len = 0usize;
        let mut dirty_heap: Vec<(u32, u64)> = Vec::new();
        for u in translated.used.iter().filter(|u| u.root == RootType::Table) {
            let resolved = match last_slot {
                Some((s, handle, start, end, step, twin)) if s == u.slot => Some((handle, start, end, step, twin)),
                _ => {
                    let found = self.roots[roots_i].get(usize::from(u.slot)).and_then(|r| {
                        let Root::Table(handle) = *r else { return None };
                        for span in self.heap_spans.into_iter().flatten() {
                            if handle >= span.0 && handle < span.1 {
                                return Some((handle, span.0, span.1, span.2, span.3));
                            }
                        }
                        None
                    });
                    if let Some((h, st, en, sp, tw)) = found {
                        last_slot = Some((u.slot, h, st, en, sp, tw));
                    }
                    found
                }
            };
            if let Some((handle, start, end, step, twin)) = resolved {
                let at = handle + u64::from(u.table_offset_dwords) * 4;
                if at >= start && at < end {
                    let delta = at - start;
                    let index = if step.is_power_of_two() {
                        (delta >> step.trailing_zeros()) as u32
                    } else {
                        (delta / step) as u32
                    };
                    if twin.needs_mirror(index, at) {
                        if dirty_twin.is_some_and(|dt| !std::ptr::eq(dt, twin)) {
                            let prev = dirty_twin.unwrap();
                            if !dirty_heap.is_empty() {
                                prev.sync_indices(&mut dirty_heap);
                                for &(idx, _) in &dirty_heap {
                                    if let Some(dt) = prev.depth_at(idx) {
                                        self.pending_twin_uses.push(dt);
                                    }
                                    if let Some(res) = prev.texback_at(idx) {
                                        self.note_texback(res.get());
                                    }
                                }
                                dirty_heap.clear();
                            } else {
                                prev.sync_indices(&mut dirty_stack[..dirty_len]);
                                for &(idx, _) in &dirty_stack[..dirty_len] {
                                    if let Some(dt) = prev.depth_at(idx) {
                                        self.pending_twin_uses.push(dt);
                                    }
                                    if let Some(res) = prev.texback_at(idx) {
                                        self.note_texback(res.get());
                                    }
                                }
                            }
                            dirty_len = 0;
                        }
                        dirty_twin = Some(twin);
                        if !dirty_heap.is_empty() {
                            dirty_heap.push((index, at));
                        } else if dirty_len < dirty_stack.len() {
                            dirty_stack[dirty_len] = (index, at);
                            dirty_len += 1;
                        } else {
                            dirty_heap.extend_from_slice(&dirty_stack);
                            dirty_heap.push((index, at));
                        }
                    } else {
                        if let Some(dt) = twin.depth_at(index) {
                            self.pending_twin_uses.push(dt);
                        }
                        if let Some(res) = twin.texback_at(index) {
                            self.note_texback(res.get());
                        }
                    }
                }
            }
        }
        if let Some(twin) = dirty_twin {
            if !dirty_heap.is_empty() {
                twin.sync_indices(&mut dirty_heap);
                for &(idx, _) in &dirty_heap {
                    if let Some(dt) = twin.depth_at(idx) {
                        self.pending_twin_uses.push(dt);
                    }
                    if let Some(res) = twin.texback_at(idx) {
                        self.note_texback(res.get());
                    }
                }
            } else if dirty_len > 0 {
                twin.sync_indices(&mut dirty_stack[..dirty_len]);
                for &(idx, _) in &dirty_stack[..dirty_len] {
                    if let Some(dt) = twin.depth_at(idx) {
                        self.pending_twin_uses.push(dt);
                    }
                    if let Some(res) = twin.texback_at(idx) {
                        self.note_texback(res.get());
                    }
                }
            }
        }
        if crate::mac_switches::order_arguments() {
            self.note_written(p, stage, compute);
        }
        if crate::metal::two_addresses::looking() {
            self.note_addresses(p, stage, compute, out, arg_fixes);
        }
        true
    }

    /// Notes the buffers a stage of `p` may write through its tables
    /// (`crate::metal::two_addresses::Order`).
    fn note_written(&mut self, p: &crate::pipeline::metal::MetalPipeline, stage: usize, compute: bool) {
        use gdk_shader::native::ResourceType;
        let (Some(translated), Some((start, end, step, twin))) = (p.stages[stage].0.translated(), self.heap_spans[0]) else { return };
        for u in translated.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
            let Some(&Root::Table(table)) = self.roots[usize::from(compute)].get(usize::from(u.slot)) else { continue };
            let slot = table + u64::from(u.table_offset_dwords) * 4;
            if slot < start || slot >= end {
                continue;
            }
            let (gpu, len) = twin.entry_range(((slot - start) / step) as u32);
            if gpu != 0 {
                let stream = &mut self.current.stream;
                stream.written.push(crate::metal::two_addresses::Written { gpu, len, step: stream.barriers });
            }
        }
    }

    /// Notes the title memory a stage of `p` names, whose root arguments are
    /// `arguments` with the addresses `fixes` lists: root views, and the
    /// buffers its tables view (`crate::metal::two_addresses`).
    fn note_addresses(&mut self, p: &crate::pipeline::metal::MetalPipeline, stage: usize, compute: bool, arguments: &[u8], fixes: &ArgFixes) {
        use crate::descriptor::View;
        use crate::metal::stream::ArgFix;
        use crate::metal::two_addresses::{By, Name, unseen_write};
        use gdk_shader::native::ResourceType;
        let shader = &p.stages[stage].0;
        let Some(translated) = shader.translated() else { return };
        let (host, program) = (&translated.host, Name::of(&shader.hash));
        let mut notes = self.notes.take().unwrap_or_default();
        notes.at(self.current.stream.barriers);
        let roots_i = usize::from(compute);
        // A root view's end is not known: its buffer's.
        let rest = |va: u64| crate::shadow::buffer_holding(va, 1).map_or(1 << 20, |(start, len)| start + len - va);
        for fix in fixes {
            let (va, len, gpu, writes) = match *fix {
                ArgFix::Gpu { byte, va, len } => {
                    let gpu = arguments.get(byte..byte + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()));
                    let here = |slot: usize| matches!(self.roots[roots_i].get(slot), Some(&Root::View(address)) if address == va);
                    let writes = p.layout.stages[stage].root_uavs.iter().any(|&(slot, _)| here(usize::from(slot)));
                    (va, len, gpu, writes)
                }
                ArgFix::PairIndex { va, uav, .. } => {
                    let Some(place) = self.translate_root_view_cached(va) else { continue };
                    (va, rest(va).min(place.left as u64), place.gpu, uav)
                }
                ArgFix::WrapOffset { .. } => continue,
            };
            if writes || notes.new_read(va) {
                notes.touch(By::Root, (va, len, gpu), writes, false, program);
            }
        }
        for u in translated.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let Some(&Root::Table(table)) = self.roots[roots_i].get(usize::from(u.slot)) else { continue };
            let slot = table + u64::from(u.table_offset_dwords) * 4;
            let Some((start, _, step, twin)) = self.heap_spans[0].filter(|&(start, end, ..)| slot >= start && slot < end) else { continue };
            let writes = u.kind == ResourceType::Uav;
            if !writes && !notes.new_read(slot) {
                continue;
            }
            let Some(view) = crate::descriptor::view(slot) else { continue };
            let range = match *view {
                View::Constant(va, size) => Some((va, u64::from(size))),
                _ => crate::descriptor::host::buffer_range(&view),
            };
            if let Some((va, len)) = range {
                notes.touch(By::View, (va, len, twin.entry_gpu(((slot - start) / step) as u32)), writes, true, program);
            }
        }
        for (by, reads, writes) in [(By::Table, host.memory, host.memory_writes), (By::Heap, host.heap, host.heap_writes)] {
            if reads && notes.new_read(program.key() ^ by as u64) {
                notes.unseen(by, program);
            }
            if writes {
                unseen_write(by);
            }
        }
        self.notes = Some(notes);
    }

    /// Notes that an indirect call of the pipeline reads the `len` bytes at
    /// `va`, at `gpu`.
    fn note_indirect(&mut self, va: u64, len: u64, gpu: u64) {
        let program = crate::pipeline::metal_pipeline(self.pipeline as This).and_then(|p| p.stages.first()).map_or("", |(s, _)| s.hash.as_str());
        let program = crate::metal::two_addresses::Name::of(program);
        let notes = self.notes.get_or_insert_default();
        notes.at(self.current.stream.barriers);
        notes.touch(crate::metal::two_addresses::By::Indirect, (va, len, gpu), false, true, program);
    }

    fn root_view_value(&self, dword: u32, place: Option<crate::metal::memory::Place>) -> Option<u32> {
        if dword == gdk_shader::emit::ROOT_VIEW_OFFSET {
            return Some(place.map_or(0, |p| p.wrap_offset as u32));
        }
        let uav = u32::from(dword == gdk_shader::emit::ROOT_UAV_VIEW);
        Some(self.view_twin().and_then(|t| t.pair_index(place.and_then(|p| p.id))).map_or(0, |index| index + uav))
    }

    /// A user-data dword as the D3D12 path computes it (`draw::State::user_value`).
    fn user_value(&mut self, compute: bool, slot: u8, root: RootType, dword: u32) -> Option<u32> {
        let roots_i = usize::from(compute);
        Some(match (self.roots[roots_i].get(usize::from(slot)), root) {
            (_, RootType::Other(gdk_shader::emit::USER_DISPATCH_THREADS)) => {
                self.thread_counts.get(dword as usize).copied().unwrap_or(0)
            }
            (_, RootType::Other(gdk_shader::emit::USER_QUAD_MASK)) => self.quad_bits,
            // A root view the shader reads through the heap
            // (`gdk_shader::emit`, "Root SRVs and root UAVs"): the raw
            // view of the wrap (or contiguous multi-wrap span) holding the
            // root address, which the view heap's twin keeps in its pairs,
            // and the address's offset in it. No wrap holds it: the null pair,
            // which reads 0.
            (Some(Root::View(address)), RootType::Descriptor)
                if dword == gdk_shader::emit::ROOT_SRV_VIEW
                    || dword == gdk_shader::emit::ROOT_UAV_VIEW
                    || dword == gdk_shader::emit::ROOT_VIEW_OFFSET =>
            {
                let address = *address;
                if address != 0 {
                    crate::metal::pages::name_holding(address, 1);
                }
                let place = (address != 0).then(|| self.translate_root_view_cached(address)).flatten();
                return self.root_view_value(dword, place);
            }
            (Some(Root::View(address)), RootType::Descriptor) if dword < 2 => {
                // The shader reads title memory there through the page table:
                // named, as the D3D12 path makes sure a copy holds it.
                if dword == 0 && *address != 0 {
                    crate::metal::pages::name_holding(*address, 1);
                }
                (address >> (32 * dword)) as u32
            }
            (Some(Root::Table(handle)), RootType::Table) => {
                self.heap_of(*handle).map_or(0, |(start, _)| (handle - start) as u32)
            }
            (Some(Root::Constants(c)), RootType::Constants) => c.get(dword as usize).copied().unwrap_or(0),
            _ => 0,
        })
    }

    /// mac (`crate::quad_mask`): the pipeline a draw with `p` (the title
    /// pipeline's) runs under the list's quad mask, and the mask's pixels
    /// in [`Recording::quad_bits`]: `p` itself without a mask, with one that
    /// keeps every sample, or while the form that discards is not made yet
    /// (drawn whole, as before). `None`: the draw writes nothing and is
    /// skipped (its render pass still opens, as the draw's would).
    fn quad_form(
        &mut self,
        p: &'static crate::pipeline::metal::MetalPipeline,
    ) -> Option<&'static crate::pipeline::metal::MetalPipeline> {
        use crate::quad_mask::Class;
        self.quad_bits = 0xf;
        let Some(mask) = self.quad_mask else { return Some(p) };
        let bits = match crate::quad_mask::class(mask, p.samples, p.sample_mask) {
            Class::Whole => return Some(p),
            Class::Skip if !stores(p) => {
                QUAD_DRAWS[2].fetch_add(1, Ordering::Relaxed);
                self.pass();
                return None;
            }
            // Its stores still run, in no pixel.
            Class::Skip => 0,
            Class::Pixels(bits) => bits,
        };
        match crate::pipeline::metal_quad_pipeline(self.pipeline as This) {
            Some(quad) => {
                QUAD_DRAWS[0].fetch_add(1, Ordering::Relaxed);
                self.quad_bits = u32::from(bits);
                Some(quad)
            }
            None => {
                QUAD_DRAWS[1].fetch_add(1, Ordering::Relaxed);
                Some(p)
            }
        }
    }

    /// Opens the render pass the targets need, unless it is open.
    fn pass(&mut self) -> bool {
        self.pass_for(|r| crate::pipeline::metal_pipeline(r.pipeline as This).is_none_or(|p| p.depth_target))
    }

    /// [`Self::pass`] for a pipeline that was made with a depth target or
    /// not, asked only where that matters.
    fn pass_for(&mut self, uses_depth: impl Fn(&Self) -> bool) -> bool {
        let mut no_target_size = (0, 0);
        if self.colors.iter().all(|c| c.is_none()) && self.depth.is_none() {
            no_target_size = self
                .viewports
                .first()
                .map(|v| ((v[0] + v[2]).ceil().clamp(0.0, 16384.0) as u32, (v[1] + v[3]).ceil().clamp(0.0, 16384.0) as u32))
                .filter(|&(w, h)| w > 0 && h > 0)
                .or_else(|| {
                    self.scissors
                        .first()
                        .map(|s| ((s[0] + s[2]).min(16384), (s[1] + s[3]).min(16384)))
                        .filter(|&(w, h)| w > 0 && h > 0)
                })
                .unwrap_or((0, 0));
        }
        let mut key = PassKey {
            colors: std::array::from_fn(|i| self.colors.get(i).copied().flatten().map(|r| r.key())),
            depth: self.depth.map(|r| r.key()),
            no_target_size,
        };
        // A target cleared while it was not bound, back in the pass still open
        // from before: a new pass, which starts with the clear.
        let cleared = self.pending_clears.iter().any(|c| self.open_pass_uses_handle(c.tex.handle));
        if !cleared && self.pass == Some(key) {
            return true;
        }
        // Opened without this depth target, and still not used.
        if !cleared && key.depth.is_some() && self.pass_left_out == key.depth && self.pass == Some(PassKey { depth: None, ..key }) && !uses_depth(self) {
            return true;
        }
        self.end_pass();
        let mut color_meta: Vec<Option<(Attachment, Arc<MetalTexture>, u32, u64)>> = Vec::with_capacity(self.colors.len());
        let mut size = (0, 0);
        let mut layers = u32::MAX;
        let mut back_colors = Vec::new();
        for record in &self.colors {
            match record.and_then(|r| attachment(&r, false).map(|x| (r.resource, x))) {
                Some((res, (a, t, dims, slice_count, view_format))) => {
                    // What every target holds, as D3D12 renders only
                    // there (a store past a smaller target faults).
                    size = smallest(size, dims);
                    let eff_layers = if t.kind == crate::metal::texture::kind::THREE && a.slice > 0 { 1 } else { slice_count };
                    layers = layers.min(eff_layers);
                    t.written.store(crate::frame::current(), Ordering::Relaxed);
                    crate::metal::texture::note_target(&t);
                    if crate::texback::wanted(res) {
                        back_colors.push(res);
                    }
                    color_meta.push(Some((a, t, slice_count, view_format)));
                }
                None => color_meta.push(None),
            }
        }
        for res in back_colors {
            self.note_texback(res);
        }
        let mut depth = self.depth.and_then(|r| {
            let (_, words) = r.key();
            let (a, t, dims, slice_count, view_format) = attachment(&r, true)?;
            let has_stencil = format::has_stencil(t.format);
            let read_only = words[0] != 0 && (words[3] & 1 != 0) && (!has_stencil || (words[3] & 2 != 0));
            Some((a, t, dims, slice_count, view_format, has_stencil, !read_only))
        });
        // Before any pending clear is taken: they stay for a pass that can run.
        let counts: Vec<u32> = color_meta.iter().flatten().map(|(_, t, ..)| t.samples).collect();
        let samples = pass_samples(&counts, depth.as_ref().map(|(_, t, ..)| t.samples), || uses_depth(self));
        let Some((samples, with_depth)) = samples else {
            if MIXED_SAMPLES.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!("metal: a draw to targets of different sample counts dropped");
            }
            return false;
        };
        let mut left_out = None;
        if !with_depth {
            // The pass is that of no depth target: a draw that uses it opens
            // its own.
            depth = None;
            left_out = key.depth.take();
        }
        if let Some((_, ref t, _, _, _, _, writes)) = depth {
            self.use_depth_twin(t, crate::metal::texture::DEPTH, writes);
        }
        let mut depth = depth.map(|(a, t, dims, slice_count, view_format, stencil, _)| {
            size = smallest(size, dims);
            let eff_layers = if t.kind == crate::metal::texture::kind::THREE && a.slice > 0 { 1 } else { slice_count };
            layers = layers.min(eff_layers);
            (a, t, view_format, stencil)
        });
        if layers == u32::MAX || layers == 0 {
            layers = 1;
        }
        // Pre-validate layered slice-offset views so `layers` is finalized
        // before any attachment consumes a pending clear or creates a layered view.
        if layers > 1 {
            let color_ok = color_meta.iter().flatten().all(|(a, t, _, vf)| {
                a.slice == 0 || t.view((*vf, t.kind, 0, t.mips, u32::from(a.slice), layers, 0)).is_some()
            });
            let depth_ok = depth.as_ref().is_none_or(|(a, t, vf, _)| {
                a.slice == 0 || t.view((*vf, t.kind, 0, t.mips, u32::from(a.slice), layers, 0)).is_some()
            });
            if !color_ok || !depth_ok {
                layers = 1;
            }
        }
        // A pass's load action clears only the area the pass covers, the
        // smallest target's: a clear of a larger one keeps a pass of its
        // own, below.
        let any_size = crate::mac_switches::clear_fold_any_size();
        let mut colors = Vec::with_capacity(color_meta.len());
        for entry in color_meta {
            let (a, clear_color) = match entry {
                Some((mut a, t, slice_count, view_format)) => {
                    let orig_tex = a.texture;
                    let orig_slice = a.slice;
                    let mut cval = [0.0; 4];
                    if let Some(pos) = self.pending_clears.iter().position(|c| {
                        !c.depth
                            && c.a.texture == orig_tex
                            && c.a.level == a.level
                            && c.a.slice == orig_slice
                            && c.slice_count == slice_count
                            && slice_count == layers
                            && (c.size == size || any_size)
                    }) {
                        let c = self.pending_clears.remove(pos);
                        a.load = 1;
                        cval = c.color;
                    }
                    if layers > 1 && a.slice > 0
                        && let Some(v) = t.view((view_format, t.kind, 0, t.mips, u32::from(a.slice), layers, 0))
                    {
                        a.texture = v.handle;
                        a.slice = 0;
                    }
                    self.current.keep.push(t);
                    (a, cval)
                }
                None => (Attachment::default(), [0.0; 4]),
            };
            colors.push((a, clear_color));
        }
        let depth = depth.take().map(|(mut a, t, view_format, stencil)| {
            let orig_tex = a.texture;
            let orig_slice = a.slice;
            let mut d_load = 0u8;
            let mut s_load = 0u8;
            let mut dval = 1.0f32;
            let mut sval = 0u8;
            if let Some(pos) = self.pending_clears.iter().position(|c| {
                c.depth
                    && c.a.texture == orig_tex
                    && c.a.level == a.level
                    && c.a.slice == orig_slice
                    && c.slice_count == layers
                    && (c.size == size || any_size)
            }) {
                let c = self.pending_clears.remove(pos);
                if c.flags & 1 != 0 {
                    d_load = 1;
                    dval = c.dval;
                }
                if c.flags & 2 != 0 {
                    s_load = 1;
                    sval = c.sval;
                }
            }
            if layers > 1 && a.slice > 0
                && let Some(v) = t.view((view_format, t.kind, 0, t.mips, u32::from(a.slice), layers, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
            }
            self.current.keep.push(t);
            let d = Attachment { load: d_load, ..a };
            let s = Attachment { load: s_load, ..a };
            (d, dval, stencil.then_some((s, sval)))
        });
        // Flush any remaining unmatched pending clears before starting this pass.
        if !self.pending_clears.is_empty() {
            let rest = std::mem::take(&mut self.pending_clears);
            self.emit_clears(rest);
        }
        if colors.iter().all(|(a, _)| a.texture == 0) && depth.is_none() {
            if no_target_size == (0, 0) {
                return false;
            }
            size = no_target_size;
            colors.clear();
            layers = 1;
        }
        self.current.stream.pass(
            &colors,
            depth.as_ref().map(|&(d, dval, _)| (d, dval)),
            depth.as_ref().and_then(|&(_, _, s)| s),
            size,
            samples,
            layers,
        );
        self.pass = Some(key);
        self.pass_left_out = left_out;
        self.reset_pass_state();
        true
    }

    /// Records the draw's state and arguments; false if it cannot draw.
    fn bind_draw(&mut self) -> Option<&'static crate::pipeline::metal::MetalPipeline> {
        self.bind_draw_rects(None)
    }

    /// Records the draw's state and arguments; when `expand` is `Some((rects, first, indexed))`,
    /// expands per-vertex input-layout rectangle buffers (`p.rect_inputs`) into shared
    /// Metal staging buffers for a triangle-list draw of `rects * 6` vertices from 0.
    fn bind_draw_rects(
        &mut self,
        expand: Option<(u32, u32, Option<(u64, bool, i32)>)>,
    ) -> Option<&'static crate::pipeline::metal::MetalPipeline> {
        let Some(p) = crate::pipeline::metal_pipeline(self.pipeline as This).filter(|p| !p.compute) else {
            crate::pipeline::note_refused(self.pipeline as This, false);
            return None;
        };
        let p = self.quad_form(p)?;
        self.order_atomics64(p.atomics64, false, crate::mac_switches::native_image_minmax());
        self.pending_twin_uses.clear();
        let heaps = self.heap_handles();
        let n_stages = p.stages.len();
        let mut stages = std::mem::take(&mut self.stage_args);
        if stages.len() < n_stages {
            stages.resize_with(n_stages, || (RenderStage::Vertex, Vec::new(), Vec::new()));
        }
        let stand_in = self.stand_in(p);
        if p.conservative {
            CONSERVATIVE_DRAWS[usize::from(stand_in.is_none())].fetch_add(1, Ordering::Relaxed);
        }
        let mut ok_stages = true;
        for (i, entry) in stages.iter_mut().enumerate().take(n_stages) {
            let stage = match p.stages[i].1 {
                Visibility::Pixel => RenderStage::Fragment,
                Visibility::Mesh => RenderStage::Mesh,
                // The converter's geometry emulation runs the vertex
                // program as an object program.
                _ if p.geometry.is_some() || stand_in.is_some() => RenderStage::Object,
                _ => RenderStage::Vertex,
            };
            entry.0 = stage;
            if !self.arguments_into(p, i, false, &mut entry.1, &mut entry.2) {
                ok_stages = false;
                break;
            }
        }
        if !ok_stages {
            self.stage_args = stages;
            return None;
        }
        self.apply_pending_twin_uses();
        if !self.pass() {
            self.stage_args = stages;
            return None;
        }
        // Prepare any expanded rectangle vertex buffers before writing into stream.
        let mut expanded_slots: Vec<(u32, Handle, u32)> = Vec::new();
        if let Some((rects, first, indexed)) = expand {
            let Some(m) = crate::metal::metal() else {
                self.stage_args = stages;
                return None;
            };
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let elems: Vec<(u32, u32)> = p
                    .rect_inputs
                    .iter()
                    .filter(|&&(s, _, _)| s == slot)
                    .map(|&(_, off, fmt)| (off, fmt))
                    .collect();
                if elems.is_empty() {
                    continue;
                }
                let Some(v) = self.vertex[slot as usize].filter(|v| v.address != 0 && v.stride > 0) else {
                    continue;
                };
                let stride = v.stride as usize;
                let out_bytes = (rects as usize).saturating_mul(6).saturating_mul(stride);
                if out_bytes == 0 {
                    continue;
                }
                let Some(buf) = m.new_buffer_unzeroed(out_bytes.next_multiple_of(65536)) else {
                    self.stage_args = stages;
                    return None;
                };
                let src_va = if indexed.is_some() {
                    v.address
                } else {
                    v.address + u64::from(first) * u64::from(v.stride)
                };
                self.current.rect_expands.push(RectExpand {
                    src_va,
                    src_size: v.size as usize,
                    dst_ptr: buf.cpu as *mut u8,
                    rects: rects as usize,
                    stride,
                    elements: elems,
                    indexed,
                    handle: buf.handle,
                });
                expanded_slots.push((slot, buf.handle, v.stride));
            }
        }
        let s = &mut self.current.stream;
        let handle = stand_in.map_or(p.handle, |p| p.handle);
        if self.pass_rpipe != Some((handle, p.depth)) {
            s.render_pipeline(handle, p.depth);
            self.pass_rpipe = Some((handle, p.depth));
        }
        let mut r = p.raster;
        if stand_in.is_some() {
            r.cull = 0;
        }
        let rkey = (r.cull, r.winding, r.fill, r.bias.map(f32::to_bits), r.clip);
        if self.pass_raster != Some(rkey) {
            s.raster(r.cull, r.winding, r.fill, r.bias, r.clip);
            self.pass_raster = Some(rkey);
        }
        if self.pass_vp_dirty && !self.viewports.is_empty() {
            s.viewports(&self.viewports);
            self.pass_vp_dirty = false;
        }
        if self.pass_sc_dirty && !self.scissors.is_empty() {
            s.scissors(&self.scissors);
            self.pass_sc_dirty = false;
        }
        if self.pass_blend_dirty {
            s.blend_color(self.blend);
            self.pass_blend_dirty = false;
        }
        if self.pass_sref_dirty {
            s.stencil_ref(self.stencil, self.stencil);
            self.pass_sref_dirty = false;
        }
        // An input layout's slots: the title's buffers in title memory; a
        // slot left unbound reads zeros, as on D3D12. Skip re-emitting when
        // all needed slots were already emitted in this open pass and did not change.
        let need_vb = p.vertex_slots != 0
            && (expand.is_some() || (self.pass_vb_valid & p.vertex_slots) != p.vertex_slots);
        if need_vb {
            let zeros = crate::metal::pages::zeros().unwrap_or(0);
            let mut fixes = [(0usize, 0u64, 0u64); 16];
            let mut n_fixes = 0usize;
            let mut buffers = [(0u32, 0 as Handle, 0u64, 0u32); 16];
            let mut n_bufs = 0usize;
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let k = n_bufs;
                buffers[n_bufs] = if let Some(&(_, handle, stride)) = expanded_slots.iter().find(|&&(es, _, _)| es == slot) {
                    (slot, handle, 0, stride)
                } else {
                    let v = self.vertex[slot as usize].filter(|v| v.address != 0);
                    let place = v
                        .inspect(|v| crate::metal::pages::name_holding(v.address, u64::from(v.size)))
                        .and_then(|v| Some((self.translate_cached(v.address, u64::from(v.size))?, v.stride)));
                    match (place, v) {
                        (Some((p, stride)), Some(v)) => {
                            fixes[n_fixes] = (k, v.address, u64::from(v.size));
                            n_fixes += 1;
                            (slot, p.handle, p.offset, stride)
                        }
                        _ => (slot, zeros, 0, 0),
                    }
                };
                n_bufs += 1;
            }
            let s = &mut self.current.stream;
            s.vertex_buffers(&buffers[..n_bufs]);
            // Per buffer k: its handle and offset, operands 2 + 4k and 3 + 4k.
            for &(k, va, len) in &fixes[..n_fixes] {
                s.fix_place(2 + 4 * k, 3 + 4 * k, va, len);
            }
            if expand.is_some() {
                self.pass_vb_valid &= !p.vertex_slots;
            } else {
                self.pass_vb_valid |= p.vertex_slots;
            }
        }
        let s = &mut self.current.stream;
        for (stage, args, fixes) in &stages[..n_stages] {
            s.args(*stage, heaps, args);
            s.fix_bytes(fixes);
        }
        if stand_in.is_some() {
            let [width, height] = self.viewports.first().map_or([1.0; 2], |v| [v[2], v[3]]);
            let pixel = gdk_shader::emit::conservative_constants(width, height).map(u32::to_le_bytes);
            s.args(RenderStage::Mesh, (0, 0), pixel.as_flattened());
        }
        self.stage_args = stages;
        Some(p)
    }
}

/// mac (`crate::quad_mask`): draws under a quad mask that ran its form that
/// discards, that ran whole because that form is not made (or cannot be),
/// and that were skipped (all-zero masks, nothing stored).
static QUAD_DRAWS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`QUAD_DRAWS`] since the last call.
pub(crate) fn take_quad_draws() -> [u64; 3] {
    QUAD_DRAWS.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// mac: draws of pipelines that ask for conservative rasterization, through
/// what stands in for it and plainly.
static CONSERVATIVE_DRAWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`CONSERVATIVE_DRAWS`] since the last call.
pub(crate) fn take_conservative_draws() -> [u64; 2] {
    CONSERVATIVE_DRAWS.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// Whether a stage of `p` stores to memory, a view or a root view.
fn stores(p: &crate::pipeline::metal::MetalPipeline) -> bool {
    p.stages.iter().any(|(s, _)| {
        s.translated().is_none_or(|t| t.host.memory_writes || t.host.heap_writes || !t.host.root_uavs.is_empty())
    })
}

/// A render-target or depth record's attachment: its texture (or a view in
/// the record's format), level and slice, with the texture and its level's size.
/// The level, first slice (or 3D depth plane) and slice count a render target
/// view (`depth` false) or depth view description names: `words` as
/// [`RtvRecord::key`] gives them (described flag, then the view).
fn view_subresources(words: &[u32; 7], depth: bool, total_slices: u32) -> (u32, u32, u32) {
    let total = total_slices.max(1);
    if words[0] == 0 {
        return (0, 0, total);
    }
    let count = |raw: u32, first: u32| {
        let avail = total.saturating_sub(first).max(1);
        if raw == 0 || raw == u32::MAX { avail } else { raw.min(avail) }
    };
    if depth {
        // D3D12_DEPTH_STENCIL_VIEW_DESC: format, dimension, flags, then
        // 1D and 2D (mip), 1D and 2D arrays (mip, first slice, slices),
        // 2D multisample (nothing), its array (first slice, slices).
        return match words[2] {
            2 | 4 => (words[4], words[5], count(words[6], words[5])),
            5 => (0, 0, 1),
            6 => (0, words[4], count(words[5], words[4])),
            _ => (words[4], 0, 1),
        };
    }
    // D3D12_RENDER_TARGET_VIEW_DESC: format, dimension, then 1D (mip),
    // 2D (mip, plane), 1D and 2D arrays and 3D (mip, first slice or depth
    // plane, slices), 2D multisample (nothing), its array (first slice, slices).
    match words[2] {
        3 | 5 | 8 => (words[3], words[4], count(words[5], words[4])),
        6 => (0, 0, 1),
        7 => (0, words[3], count(words[4], words[3])),
        _ => (words[3], 0, 1),
    }
}

#[cfg(test)]
fn view_level_and_slice(words: &[u32; 7], depth: bool) -> (u32, u32) {
    let (level, slice, _) = view_subresources(words, depth, 1);
    (level, slice)
}

/// Render target and depth views refused for naming a level or slice their
/// texture has not (a pass with one faults the GPU).
static OUT_OF_RANGE_VIEWS: AtomicU64 = AtomicU64::new(0);

fn attachment(r: &RtvRecord, depth: bool) -> Option<(Attachment, Arc<MetalTexture>, (u32, u32), u32, u64)> {
    let t = crate::metal::texture::texture(r.resource)?;
    let (_, words) = r.key();
    let (described, format) = (words[0] != 0, words[1]);
    // Probe level first so 3D depth-plane count uses that mip's depth.
    let (level_probe, _, _) = view_subresources(&words, depth, 1);
    let slices = if t.kind == crate::metal::texture::kind::THREE {
        (t.depth_or_layers >> level_probe).max(1)
    } else {
        t.depth_or_layers.max(1)
    };
    let (level, slice, slice_count) = view_subresources(&words, depth, slices);
    // Metal renders only into textures made to be rendered into.
    if t.usage & 4 == 0 {
        if OUT_OF_RANGE_VIEWS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(depth, ?words, usage = t.usage, "metal: a target view of a texture not made for rendering");
        }
        return None;
    }
    if level >= t.mips.max(1) || slice >= slices {
        if OUT_OF_RANGE_VIEWS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(depth, ?words, mips = t.mips, slices, "metal: a target view past its texture");
        }
        return None;
    }
    let view_format = if described && format != 0 && !format::has_depth(t.format) {
        format::view_of(t.format, format::pixel(crate::resource::pc_format(format)))
    } else {
        t.format
    };
    let texture = if view_format == t.format {
        t.handle
    } else {
        let view_slices = if t.kind == crate::metal::texture::kind::THREE { 1 } else { t.depth_or_layers.max(1) };
        t.view((view_format, t.kind, 0, t.mips, 0, view_slices, 0))?.handle
    };
    let size = ((t.width >> level).max(1), (t.height >> level).max(1));
    Some((Attachment { texture, level: level as u16, slice: slice as u16, load: 0, store: 0 }, t, size, slice_count, view_format))
}

/// Draws dropped because their targets' sample counts differ.
static MIXED_SAMPLES: AtomicU64 = AtomicU64::new(0);

/// The sample count a pass on targets of `counts` samples has: theirs, 1
/// with no target, `None` if they differ. It must be the targets' own: a pass
/// given 1 with a 4x target made the GPU fail the command buffer.
fn common_samples(mut counts: impl Iterator<Item = u32>) -> Option<u32> {
    let first = counts.next().map_or(1, |n| n.max(1));
    counts.all(|n| n.max(1) == first).then_some(first)
}

/// [`common_samples`] of a pass's colour targets and its depth target, and
/// whether the pass takes the depth target. One of another count than the
/// colour targets, left bound after a resolve say, is left out for a pipeline
/// made without depth, which draws the same without it; `uses_depth` is asked
/// only then.
fn pass_samples(colors: &[u32], depth: Option<u32>, uses_depth: impl FnOnce() -> bool) -> Option<(u32, bool)> {
    if let Some(all) = common_samples(colors.iter().copied().chain(depth)) {
        return Some((all, true));
    }
    let colors = common_samples(colors.iter().copied())?;
    (!uses_depth()).then_some((colors, false))
}

/// The smaller of two sizes in each dimension, (0, 0) taken as none yet.
fn smallest(a: (u32, u32), b: (u32, u32)) -> (u32, u32) {
    if a == (0, 0) { b } else { (a.0.min(b.0), a.1.min(b.1)) }
}

/// The console's rectangle lists: three corners each, the fourth added by
/// the pipeline's geometry program.
const RECTANGLE_LIST: u32 = 17;
/// `D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST`.
const TRIANGLE_LIST: u32 = 4;

/// `D3D_PRIMITIVE_TOPOLOGY` as `MTLPrimitiveType`. The console's triangle
/// fans, line loops, quads and quad strips are drawn as triangle lists, as
/// the D3D12 path draws them; rectangle lists only through a pipeline with a
/// geometry program ([`Recording::geometry_draw`]).
fn primitive(topology: u32) -> Option<u64> {
    match topology {
        1 => Some(0),
        2 => Some(1),
        3 => Some(2),
        4 | 6 | 18 | 19 | 20 => Some(3),
        5 => Some(4),
        _ => None,
    }
}

fn list_uploads(this: This) -> Vec<Arc<super::Upload>> {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

extern "system" fn close(this: This) -> crate::object::HRESULT {
    super::add_counts(this);
    let uploads = list_uploads(this);
    with_state(this, |r| r.close_with(uploads));
    crate::object::S_OK
}

extern "system" fn reset(this: This, _allocator: This, pipeline: This) -> crate::object::HRESULT {
    super::add_counts(this);
    // Drop the list's upload references; any segments already submitted retain
    // their own `Arc<Upload>` clones until the GPU finishes running them.
    // SAFETY: called from the list's own methods.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    let old = std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()));
    // mac: `MACBOX_MASK_COUNT=1` (`crate::mask_count`).
    if crate::mask_count::on() {
        crate::mask_count::reset(this, pipeline);
    }
    with_state(this, |r| {
        let arg_buf = std::mem::take(&mut r.arg_buf);
        let stage_args = std::mem::take(&mut r.stage_args);
        *r = Recording {
            pipeline: pipeline as usize,
            arg_buf,
            stage_args,
            blend: [1.0; 4],
            ..Default::default()
        };
    });
    drop(old);
    crate::object::S_OK
}

extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> crate::object::HRESULT {
    reset(this, allocator, pipeline)
}

extern "system" fn set_pipeline(this: This, pipeline: This) {
    // mac: `MACBOX_MASK_COUNT=1` (`crate::mask_count`).
    if crate::mask_count::on() {
        crate::mask_count::pipeline(this, pipeline);
    }
    // mac: the quad mask lasts until a pipeline is set (`crate::quad_mask`).
    let clear = crate::quad_mask::mode() == crate::quad_mask::Mode::Pipeline;
    with_state(this, |r| {
        r.pipeline = pipeline as usize;
        if clear {
            r.quad_mask = None;
        }
    });
}

/// `OMSetSampleMaskX(mask)`, newer lists' 0x470: logged and counted as on
/// the D3D12 path (`super::sample_mask_x`), and, unless
/// `MACBOX_QUAD_MASK=0`, the draws after it are under it
/// (`crate::quad_mask`).
extern "system" fn sample_mask_x(this: This, mask: u64) {
    super::sample_mask_x(this, mask);
    if crate::quad_mask::on() {
        with_state(this, |r| r.quad_mask = (mask != u64::MAX).then_some(mask));
    }
}

extern "system" fn topology(this: This, topology: u32) {
    with_state(this, |r| r.topology = topology);
}

extern "system" fn viewports(this: This, count: u32, viewports: *const D3D12_VIEWPORT) {
    if viewports.is_null() {
        return;
    }
    // SAFETY: the title passes `count` viewports.
    let v = unsafe { std::slice::from_raw_parts(viewports, count.min(16) as usize) };
    with_state(this, |r| {
        r.viewports.clear();
        r.viewports.extend(v.iter().map(|v| [v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth]));
        r.pass_vp_dirty = true;
    });
}

extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
    if rects.is_null() {
        return;
    }
    // SAFETY: the title passes `count` rectangles.
    let v = unsafe { std::slice::from_raw_parts(rects, count.min(16) as usize) };
    with_state(this, |r| {
        r.scissors.clear();
        r.scissors.extend(v.iter().map(|s| {
            let (left, top) = (s.left.max(0) as u32, s.top.max(0) as u32);
            [left, top, (s.right.max(0) as u32).saturating_sub(left), (s.bottom.max(0) as u32).saturating_sub(top)]
        }));
        r.pass_sc_dirty = true;
    });
}

extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    // SAFETY: four floats, or null for ones.
    let f = if factor.is_null() { [1.0; 4] } else { unsafe { *factor } };
    with_state(this, |r| {
        r.blend = f;
        r.pass_blend_dirty = true;
    });
}

extern "system" fn stencil_ref(this: This, reference: u32) {
    with_state(this, |r| {
        r.stencil = reference;
        r.pass_sref_dirty = true;
    });
}

extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
    if heaps.is_null() {
        return;
    }
    // SAFETY: the title passes `count` heaps.
    let hs = unsafe { std::slice::from_raw_parts(heaps, count.min(2) as usize) };
    with_state(this, |r| {
        r.heaps = [0; 2];
        r.heap_spans = [None; 2];
        for &h in hs {
            if h.is_null() {
                continue;
            }
            let heap = crate::descriptor::heap(h);
            let i = usize::from(heap.samplers());
            r.heaps[i] = h as usize;
            r.heap_spans[i] = heap.metal_span();
        }
    });
}

fn set_root(this: This, compute: bool, slot: u32, root: Root) {
    with_state(this, |r| {
        let roots = &mut r.roots[usize::from(compute)];
        if roots.len() <= slot as usize {
            roots.resize(slot as usize + 1, Root::None);
        }
        roots[slot as usize] = root;
    });
}

extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    set_root(this, true, slot, Root::Table(handle));
}

extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    set_root(this, false, slot, Root::Table(handle));
}

fn constants(this: This, compute: bool, slot: u32, values: &[u32], offset: u32) {
    with_state(this, |r| {
        let roots = &mut r.roots[usize::from(compute)];
        if roots.len() <= slot as usize {
            roots.resize(slot as usize + 1, Root::None);
        }
        let mut c = match std::mem::take(&mut roots[slot as usize]) {
            Root::Constants(c) => c,
            _ => Vec::new(),
        };
        let end = offset as usize + values.len();
        if c.len() < end {
            c.resize(end, 0);
        }
        c[offset as usize..end].copy_from_slice(values);
        roots[slot as usize] = Root::Constants(c);
    });
}

extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    constants(this, true, slot, &[value], offset);
}

extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    constants(this, false, slot, &[value], offset);
}

extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    if !values.is_null() {
        // SAFETY: the title passes `count` values.
        constants(this, true, slot, unsafe { std::slice::from_raw_parts(values, count as usize) }, offset);
    }
}

extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    if !values.is_null() {
        // SAFETY: the title passes `count` values.
        constants(this, false, slot, unsafe { std::slice::from_raw_parts(values, count as usize) }, offset);
    }
}

extern "system" fn compute_view(this: This, slot: u32, address: u64) {
    set_root(this, true, slot, Root::View(address));
}

extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
    set_root(this, false, slot, Root::View(address));
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: an index view or null.
    let v = (!view.is_null()).then(|| unsafe { view.read_unaligned() });
    with_state(this, |r| r.index = v.map(|v| (v.address, v.size, v.format)));
}

extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    // Translated vertex programs fetch from memory themselves; pipelines
    // with input layouts read these.
    with_state(this, |r| {
        for i in 0..count {
            let slot = (start + i) as usize;
            if slot < r.vertex.len() {
                // SAFETY: the title passes `count` views, or null to unbind.
                let next = (!views.is_null()).then(|| unsafe { views.add(i as usize).read_unaligned() });
                r.vertex[slot] = next;
                r.pass_vb_valid &= !(1u32 << slot);
            }
        }
    });
}

extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let mut colors = Vec::with_capacity(count.min(8) as usize);
    for i in 0..count.min(8) as usize {
        let handle = if handles.is_null() {
            0
        } else if one_range != 0 {
            // SAFETY: the first handle; the others follow at the RTV step.
            unsafe { *handles + i as u64 * 128 }
        } else {
            // SAFETY: the title passes `count` handles.
            unsafe { *handles.add(i) }
        };
        colors.push(crate::descriptor::rtv_record(handle));
    }
    // SAFETY: a depth handle or null.
    let depth = (!depth.is_null()).then(|| crate::descriptor::dsv_record(unsafe { *depth })).flatten();
    with_state(this, |r| {
        r.colors = colors;
        r.depth = depth;
    });
}

impl Recording {
    /// Whether the draw goes through the pipeline's geometry program (its
    /// sizes), the input being triangles: a rectangle list, or a triangle
    /// list for a pipeline that has one. `None` for other draws; a
    /// rectangle list without a geometry program is dropped (counted: a
    /// direct draw by [`Recording::drop_rect_list`], an indirect one as
    /// indirect).
    fn geometry_draw(&self) -> Result<Option<crate::metal::stream::GeometrySizes>, ()> {
        match crate::pipeline::metal_pipeline(self.pipeline as This).and_then(|p| self.geometry_sizes(p)) {
            None if self.topology == RECTANGLE_LIST => Err(()),
            sizes => Ok(sizes),
        }
    }

    /// The draw sizes of `p`'s geometry program, for a draw that goes
    /// through one.
    fn geometry_sizes(&self, p: &crate::pipeline::metal::MetalPipeline) -> Option<crate::metal::stream::GeometrySizes> {
        match self.stand_in(p) {
            Some(s) => Some(s.threads),
            None => p.geometry.filter(|_| self.topology == RECTANGLE_LIST || primitive(self.topology) == Some(3)),
        }
    }

    /// What draws in `p`'s place, as its state asks for conservative
    /// rasterization: for triangle lists only. The others are drawn plainly.
    fn stand_in(&self, p: &crate::pipeline::metal::MetalPipeline) -> Option<crate::metal::RenderPipeline> {
        p.stand_in.filter(|_| self.topology == TRIANGLE_LIST)
    }

    /// A direct draw of a rectangle list whose pipeline has neither a
    /// geometry program nor rectangle inputs: dropped, counted in
    /// [`DROPPED`]'s fourth slot and logged once.
    fn drop_rect_list(&self) {
        DROPPED[3].fetch_add(1, Ordering::Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let p = crate::pipeline::metal_pipeline(self.pipeline as This);
            tracing::warn!(
                input_layout = p.is_some_and(|p| p.vertex_slots != 0),
                mesh = p.is_some_and(|p| p.mesh),
                "metal: a rectangle list drawn with a pipeline that cannot take one, dropped (dropped[3])"
            );
        });
    }
}

extern "system" fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    super::count_draw(this);
    super::count_masked(this);
    with_snap(this, "draw", |r| {
        if r.topology == RECTANGLE_LIST
            && crate::pipeline::metal_pipeline(r.pipeline as This).is_some_and(|p| !p.rect_inputs.is_empty())
        {
            let rects = vertices / 3;
            if rects > 0 && instances > 0 && r.bind_draw_rects(Some((rects, first, None))).is_some() {
                r.current.stream.draw(3, 0, rects * 6, instances, first_instance);
            }
            return;
        }
        let Ok(geometry) = r.geometry_draw() else {
            r.drop_rect_list();
            return;
        };
        let Some(kind) = primitive(r.topology).or(geometry.map(|_| 3)) else {
            return;
        };
        if let Some(p) = r.bind_draw() {
            match r.geometry_sizes(p) {
                Some(sizes) => r.current.stream.draw_geometry(sizes, None, vertices, instances, first, 0, first_instance),
                None => r.current.stream.draw(kind, first, vertices, instances, first_instance),
            }
        }
    });
}

extern "system" fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    super::count_draw(this);
    super::count_masked(this);
    with_snap(this, "draw_indexed", |r| {
        if r.topology == RECTANGLE_LIST
            && crate::pipeline::metal_pipeline(r.pipeline as This).is_some_and(|p| !p.rect_inputs.is_empty())
        {
            let rects = indices / 3;
            if let Some((idx_addr, idx_size, idx_fmt)) = r.index
                && rects > 0
                && instances > 0
            {
                let wide = idx_fmt == 42;
                let skip = u64::from(first) * if wide { 4 } else { 2 };
                if skip < u64::from(idx_size)
                    && r.bind_draw_rects(Some((rects, 0, Some((idx_addr + skip, wide, base))))).is_some()
                {
                    r.current.stream.draw(3, 0, rects * 6, instances, first_instance);
                }
            }
            return;
        }
        let Ok(geometry) = r.geometry_draw() else {
            r.drop_rect_list();
            return;
        };
        let Some(kind) = primitive(r.topology).or(geometry.map(|_| 3)) else {
            return;
        };
        let Some((address, size, format)) = r.index else { return };
        crate::metal::pages::name_holding(address, u64::from(size));
        // R16_UINT (57) or R32_UINT (42).
        let wide = format == 42;
        let Some(place) = r.translate_cached(address, u64::from(size)) else { return };
        if let Some(p) = r.bind_draw() {
            match r.geometry_sizes(p) {
                // The converter's emulation reads the indices from their
                // start, at the first index.
                Some(sizes) => {
                    let indices_at = crate::metal::stream::GeometryIndices { wide, address: place.gpu };
                    r.current.stream.draw_geometry(sizes, Some(indices_at), indices, instances, first, base, first_instance);
                    r.current.stream.fix_gpu(1, address, u64::from(size));
                }
                None => {
                    let skip = u64::from(first) * if wide { 4 } else { 2 };
                    let offset = place.offset + skip;
                    r.current.stream.draw_indexed(kind, indices, wide, (place.handle, offset), instances, base, first_instance);
                    r.current.stream.fix_place(3, 4, address + skip, u64::from(size).saturating_sub(skip).max(1));
                }
            }
        }
    });
}

/// `DispatchMesh(x, y, z)`: the console's mesh dispatches are
/// one-dimensional and the title's mesh programs take `x` groups only, so
/// it runs (x, 1, 1), as the D3D12 path does (`list::dispatch_mesh`).
extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    super::count_draw(this);
    super::count_masked(this);
    if y.wrapping_mul(z) != 1 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
    }
    with_snap(this, "mesh", |r| {
        if let Some(p) = r.bind_draw().filter(|p| p.mesh) {
            r.current.stream.draw_mesh([x, 1, 1], p.threads);
        }
    });
}

extern "system" fn dispatch_mesh_x(this: This, x: u32, _flags: u64, _indirect: u64, _payload: u64) {
    dispatch_mesh(this, x, 1, 1);
}

/// Whether a dispatch with title pipeline `pipeline` is held back, as the
/// D3D12 path holds it (`State::execute_indirect`, `State::dispatch`): the
/// acceleration-structure builder's in a frame it does not run whole
/// (`crate::pipeline::held_back`; partial runs leave garbage bounds in title
/// memory).
fn held_back(pipeline: This) -> bool {
    crate::pipeline::held_back(pipeline)
}

pub(crate) fn spatial_upscale(list: This, src: This, dst: This, input: [u32; 2], output: [u32; 2]) -> bool {
    if list.is_null() || !crate::resource::is_resource(src) || !crate::resource::is_resource(dst) {
        return false;
    }
    let (Some(source), Some(target)) = (texture::texture(src), texture::texture(dst)) else { return false };
    if source.handle == target.handle || input.contains(&0) || output.contains(&0)
        || input[0] > source.width || input[1] > source.height
        || output[0] > target.width || output[1] > target.height
        || source.kind != texture::kind::TWO || target.kind != texture::kind::TWO || target.usage & 2 == 0
    {
        return false;
    }
    with(list, |r| {
        r.flush_clears_for(src);
        r.flush_clears_for(dst);
        r.end_pass();
        r.fresh(&source);
        r.current.stream.barrier();
        r.current.stream.spatial_upscale(source.handle, target.handle, input, output);
        r.current.stream.barrier();
        target.gpu_wrote();
        r.current.keep.extend([source, target]);
        r.note_texback(dst);
    });
    true
}

pub(crate) fn temporal_upscale(list: This, desc: &crate::external::TemporalUpscale) -> bool {
    if list.is_null() || !crate::resource::is_resource(desc.color) || !crate::resource::is_resource(desc.output) {
        return false;
    }
    let (Some(color), Some(target)) = (texture::texture(desc.color), texture::texture(desc.output)) else { return false };
    if color.handle == target.handle
        || desc.input_size.contains(&0)
        || desc.output_size.contains(&0)
        || desc.input_size[0] > color.width
        || desc.input_size[1] > color.height
        || desc.output_size[0] > target.width
        || desc.output_size[1] > target.height
        || color.kind != texture::kind::TWO
        || target.kind != texture::kind::TWO
        || target.usage & 2 == 0
    {
        return false;
    }
    let opt_tex = |p: This| (!p.is_null() && crate::resource::is_resource(p)).then(|| texture::texture(p)).flatten();
    let depth = opt_tex(desc.depth);
    let motion = opt_tex(desc.motion);
    let exposure = opt_tex(desc.exposure);
    let reactive = opt_tex(desc.reactive);
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            input = ?desc.input_size,
            output = ?desc.output_size,
            max_render = ?desc.max_render,
            color_fmt = color.format,
            dst_fmt = target.format,
            depth_fmt = depth.as_ref().map(|t| t.format),
            motion_fmt = motion.as_ref().map(|t| t.format),
            exposure_fmt = exposure.as_ref().map(|t| t.format),
            reactive_fmt = reactive.as_ref().map(|t| t.format),
            mv_scale = ?desc.mv_scale,
            pre_exposure = desc.pre_exposure,
            sharpness = desc.sharpness,
            flags = format_args!("{:#x}", desc.flags),
            "MetalFX upscaling first dispatch"
        );
    });
    with(list, |r| {
        r.flush_clears_for(desc.color);
        if depth.is_some() { r.flush_clears_for(desc.depth); }
        if motion.is_some() { r.flush_clears_for(desc.motion); }
        if exposure.is_some() { r.flush_clears_for(desc.exposure); }
        if reactive.is_some() { r.flush_clears_for(desc.reactive); }
        r.flush_clears_for(desc.output);
        r.end_pass();
        r.fresh(&color);
        if let Some(ref d) = depth {
            r.fresh(d);
            r.use_depth_twin(d, crate::metal::texture::DEPTH, false);
        }
        if let Some(ref m) = motion { r.fresh(m); }
        if let Some(ref e) = exposure { r.fresh(e); }
        if let Some(ref rx) = reactive { r.fresh(rx); }
        r.current.stream.barrier();
        r.current.stream.temporal_upscale(
            color.handle,
            depth.as_ref().map_or(0, |t| t.handle),
            motion.as_ref().map_or(0, |t| t.handle),
            exposure.as_ref().map_or(0, |t| t.handle),
            reactive.as_ref().map_or(0, |t| t.handle),
            target.handle,
            desc.input_size,
            desc.output_size,
            desc.max_render,
            desc.jitter,
            desc.mv_scale,
            desc.pre_exposure,
            desc.sharpness,
            desc.flags,
        );
        r.current.stream.barrier();
        target.gpu_wrote();
        r.current.keep.push(color);
        if let Some(d) = depth { r.current.keep.push(d); }
        if let Some(m) = motion { r.current.keep.push(m); }
        if let Some(e) = exposure { r.current.keep.push(e); }
        if let Some(rx) = reactive { r.current.keep.push(rx); }
        r.current.keep.push(target);
        r.note_texback(desc.output);
    });
    true
}

/// Dispatches of no groups, and those of them that would have ended (or did,
/// `MACBOX_EMPTY_DISPATCHES=1`) a render pass or run the clears that waited,
/// since the last frame summary.
static EMPTY_DISPATCHES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`EMPTY_DISPATCHES`] since the last call.
pub(crate) fn take_empty_dispatches() -> [u64; 2] {
    EMPTY_DISPATCHES.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

fn dispatch_with(this: This, asked: [u32; 3], flags: u32) {
    with_snap(this, "dispatch", |r| {
        if held_back(r.pipeline as This) {
            note(Did::Held, r.pipeline as This);
            return;
        }
        let (mut form, mut groups, mut threads) = (None, asked, [0; 3]);
        // Flag 0x20: counted in threads, not groups (as `draw::State::dispatch_x`).
        if flags & 0x20 != 0 {
            let Some((p, group)) = crate::pipeline::metal_counted(r.pipeline as This) else {
                crate::pipeline::note_refused(r.pipeline as This, true);
                note(Did::Dropped, r.pipeline as This);
                return;
            };
            form = Some(p);
            threads = asked;
            groups = std::array::from_fn(|i| asked[i].div_ceil(group[i]));
        }
        let Some(p) = crate::metal::metal()
            .and(form.or_else(|| crate::pipeline::metal_pipeline(r.pipeline as This)))
            .filter(|p| p.compute)
        else {
            crate::pipeline::note_refused(r.pipeline as This, false);
            note(Did::Dropped, r.pipeline as This);
            return;
        };
        // No groups: nothing runs, so the pass stays open and no barrier comes
        // (unless `MACBOX_EMPTY_DISPATCHES=1`).
        if groups.contains(&0) {
            EMPTY_DISPATCHES[0].fetch_add(1, Ordering::Relaxed);
            if r.pass.is_some() || !r.pending_clears.is_empty() {
                EMPTY_DISPATCHES[1].fetch_add(1, Ordering::Relaxed);
            }
            if !crate::mac_switches::empty_dispatches() {
                note(Did::Ran, r.pipeline as This);
                return;
            }
        }
        r.before_walk(p);
        r.flush_pending_clears();
        r.end_pass();
        r.order_atomics64(p.atomics64, true, crate::mac_switches::native_image_minmax());
        r.thread_counts = threads;
        r.pending_twin_uses.clear();
        let heaps = r.heap_handles();
        let mut args = std::mem::take(&mut r.arg_buf);
        let mut arg_fixes = std::mem::take(&mut r.arg_fixes);
        let ok = r.arguments_into(p, 0, true, &mut args, &mut arg_fixes);
        r.thread_counts = [0; 3];
        if !ok {
            r.arg_buf = args;
            r.arg_fixes = arg_fixes;
            note(Did::Dropped, r.pipeline as This);
            return;
        }
        r.apply_pending_twin_uses();
        r.current.stream.dispatch(p.handle, p.threads, heaps, &args, groups);
        if let Some(number) = p.ray_time {
            r.current.stream.time_last(number);
        }
        r.current.stream.fix_bytes(&arg_fixes);
        note(Did::Ran, r.pipeline as This);
        r.arg_buf = args;
        r.arg_fixes = arg_fixes;
    });
}

extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    super::count_dispatch(this);
    dispatch_with(this, [x, y, z], 0);
}

extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    crate::sync_census::note(crate::sync_census::Site::DispatchX, flags, 0, 0, 0);
    super::count_dispatch(this);
    dispatch_with(this, [x, y, z], flags);
}

extern "system" fn barrier(this: This, count: u32, barriers: *const super::Barrier) -> u32 {
    let mut syncs: Vec<(Arc<MetalTexture>, bool)> = Vec::new();
    let mut touched: Vec<This> = Vec::new();
    let mut global_barrier = count == 0 || barriers.is_null();
    let mut need_barrier = global_barrier;
    let mut all_textures = !global_barrier;
    if count > 0 && !barriers.is_null() {
        const BEGIN_ONLY: u32 = 1;
        const UAV: u32 = 0x8;
        // Pure read-only resource states (excluding COMMON=0, write states
        // RENDER_TARGET=0x4, UAV=0x8, DEPTH_WRITE=0x10, STREAM_OUT=0x100,
        // COPY_DEST=0x400, RESOLVE_DEST=0x1000, and raytracing AS).
        const READ_ONLY: u32 = 0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000;
        let pure_read = |s: u32| s != 0 && (s & !READ_ONLY) == 0;
        // SAFETY: the title passes `count` barriers.
        let list = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in list {
            if b.flags & BEGIN_ONLY != 0 {
                continue;
            }
            if b.kind != 0 {
                // Aliasing (1) or UAV (2) barrier.
                need_barrier = true;
                if b.kind == 1 || b.first.is_null() {
                    global_barrier = true;
                    all_textures = false;
                } else {
                    touched.push(b.first);
                    if all_textures
                        && (crate::metal::texture::texture(b.first).is_none()
                            || crate::resource::buffer_bytes(b.first).is_some())
                    {
                        all_textures = false;
                    }
                }
                continue;
            }
            let before = ((b.second >> 32) as u32) & 0x01ff_ffff;
            let after = (b.last as u32) & 0x01ff_ffff;
            if pure_read(before) && pure_read(after) {
                continue;
            }
            need_barrier = true;
            if b.first.is_null() {
                global_barrier = true;
                all_textures = false;
                continue;
            }
            touched.push(b.first);
            let tex = crate::metal::texture::texture(b.first);
            if all_textures && (tex.is_none() || crate::resource::buffer_bytes(b.first).is_some()) {
                all_textures = false;
            }
            let before_uav = before & UAV != 0;
            let after_uav = after & UAV != 0;
            if before_uav != after_uav
                && let Some(t) = tex
                && format::has_depth(t.format)
                && t.depth_twin().is_some()
            {
                let to_depth = before_uav && !after_uav;
                static LOG_TWIN: AtomicU64 = AtomicU64::new(0);
                if LOG_TWIN.fetch_add(1, Ordering::Relaxed) < 12 {
                    tracing::warn!(
                        to_depth,
                        before = format_args!("{before:#x}"),
                        after = format_args!("{after:#x}"),
                        console = t.console_format,
                        fmt = t.format,
                        w = t.width,
                        h = t.height,
                        "metal: depth twin sync"
                    );
                }
                syncs.push((t, to_depth));
                global_barrier = true;
                all_textures = false;
            }
        }
    }
    if !need_barrier && syncs.is_empty() {
        return 0;
    }
    with_state(this, |r| {
        if global_barrier {
            r.flush_pending_clears();
            r.end_pass();
        } else {
            let hits_target = r.pass_draws_to_any(&touched);
            for &res in &touched {
                r.flush_clears_for(res);
            }
            if hits_target {
                r.end_pass();
            }
        }
        if need_barrier {
            if !global_barrier && all_textures {
                r.current.stream.barrier_no_indirect();
            } else {
                r.emit_indirect_barrier();
            }
        }
        r.move_twins(&syncs);
    });
    0
}

/// `ID3D12GraphicsCommandList7::Barrier`: by default a full barrier, as
/// [`barrier`] makes for no barriers (every deferred clear flushed, the
/// pass ended) that also keeps depth twins in step
/// ([`Recording::barrier_groups`], [`crate::barrier_groups::Mode`]).
/// Counted in the frame summary (`crate::barrier_groups`).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    use crate::barrier_groups::{Mode, mode};
    let mut outcome = crate::barrier_groups::Outcome::default();
    with_state(this, |r| {
        outcome = match mode() {
            Mode::Global => r.barrier_all(),
            m => r.barrier_groups(count, groups, m == Mode::Parse),
        }
    });
    crate::barrier_groups::COUNTS.note(&outcome);
}

/// The width of each channel of an integer view format, for its clear
/// values; 32 for formats that aren't 8-, 16- or 10:10:10:2-bit integers.
fn integer_channel_bits(view_format: u64) -> [u32; 4] {
    match view_format {
        format::mtl::R8_UINT | format::mtl::RG8_UINT | format::mtl::RGBA8_UINT | format::mtl::R8_SINT
        | format::mtl::RG8_SINT | format::mtl::RGBA8_SINT => [8; 4],
        format::mtl::R16_UINT | format::mtl::RG16_UINT | format::mtl::RGBA16_UINT | format::mtl::R16_SINT
        | format::mtl::RG16_SINT | format::mtl::RGBA16_SINT => [16; 4],
        format::mtl::RGB10A2_UINT => [10, 10, 10, 2],
        _ => [32; 4],
    }
}

/// The words a partial clear writes for `colour` in a view of `view_format`:
/// the float's bits for float and normalized formats (`type_off` 0), and for
/// unsigned (1) and signed (2) integers the closest value in each channel's
/// range (D3D11.3 5.2.3.1, [`crate::int_clear`]).
fn clear_words(view_format: u64, type_off: u64, colour: [f32; 4]) -> [u32; 4] {
    let bits = integer_channel_bits(view_format);
    match type_off {
        1 => std::array::from_fn(|i| crate::int_clear::unsigned(colour[i], bits[i])),
        2 => std::array::from_fn(|i| crate::int_clear::signed(colour[i], bits[i]) as u32),
        _ => colour.map(f32::to_bits),
    }
}

/// The floats a `ClearUnorderedAccessViewUint` of a view of non-integer
/// `view_format` writes for `values`. D3D12 copies the low bits of each
/// value into its channel, with no conversion: a normalized channel of n
/// bits holds the value's low n bits (sign-extended for SNORM) as a
/// normalized number, and a 32-bit float channel holds the value's bits.
/// Other float formats take the value as a number.
fn uint_clear_floats(view_format: u64, values: [u32; 4]) -> [u32; 4] {
    use format::mtl;
    let (bits, signed) = match view_format {
        mtl::R8_UNORM | mtl::RG8_UNORM | mtl::RGBA8_UNORM | mtl::RGBA8_UNORM_SRGB | mtl::BGRA8_UNORM | mtl::BGRA8_UNORM_SRGB => {
            ([8; 4], false)
        }
        mtl::R16_UNORM | mtl::RG16_UNORM | mtl::RGBA16_UNORM => ([16; 4], false),
        mtl::RGB10A2_UNORM => ([10, 10, 10, 2], false),
        mtl::R8_SNORM | mtl::RG8_SNORM | mtl::RGBA8_SNORM => ([8; 4], true),
        mtl::R16_SNORM | mtl::RG16_SNORM | mtl::RGBA16_SNORM => ([16; 4], true),
        mtl::R32_FLOAT | mtl::RG32_FLOAT | mtl::RGBA32_FLOAT => return values,
        _ => return values.map(|u| (u as f32).to_bits()),
    };
    std::array::from_fn(|i| {
        let (n, v) = (bits[i], values[i]);
        let low = v & ((1u32 << n) - 1);
        let f = if signed {
            // Sign-extend the low n bits; both -2^(n-1) and -(2^(n-1) - 1) are -1.0.
            let s = ((low << (32 - n)) as i32) >> (32 - n);
            (s as f32 / ((1u32 << (n - 1)) - 1) as f32).max(-1.0)
        } else {
            low as f32 / ((1u32 << n) - 1) as f32
        };
        f.to_bits()
    })
}

/// How the channels of `view_format` hold numbers: 0 as floats, 1 as
/// unsigned and 2 as signed integers.
fn channel_kind(view_format: u64) -> u64 {
    match view_format {
        format::mtl::R8_UINT | format::mtl::R16_UINT | format::mtl::R32_UINT | format::mtl::RG8_UINT
        | format::mtl::RG16_UINT | format::mtl::RG32_UINT | format::mtl::RGBA8_UINT
        | format::mtl::RGBA16_UINT | format::mtl::RGBA32_UINT | format::mtl::RGB10A2_UINT => 1,
        format::mtl::R8_SINT | format::mtl::R16_SINT | format::mtl::R32_SINT | format::mtl::RG8_SINT
        | format::mtl::RG16_SINT | format::mtl::RG32_SINT | format::mtl::RGBA8_SINT
        | format::mtl::RGBA16_SINT | format::mtl::RGBA32_SINT => 2,
        _ => 0,
    }
}

/// What a clear's rectangles cover of a level of `size`: `None` is all of
/// it (no rectangles, or one around everything), else each as x, y, width
/// and height inside the level, empty ones left out.
fn partial_rects(rects: &[super::Rect], size: (u32, u32)) -> Option<Vec<[u32; 4]>> {
    let inside = |v: i32, most: u32| (v.max(0) as u32).min(most);
    let boxes = || rects.iter().map(|r| [inside(r.left, size.0), inside(r.top, size.1), inside(r.right, size.0), inside(r.bottom, size.1)]);
    if rects.is_empty() || boxes().any(|b| b == [0, 0, size.0, size.1]) {
        return None;
    }
    Some(boxes().filter(|b| b[2] > b[0] && b[3] > b[1]).map(|b| [b[0], b[1], b[2] - b[0], b[3] - b[1]]).collect())
}

/// Clears of rectangles drawn ([`Recording::clear_rects`]), since the last
/// frame summary.
static RECT_CLEARS: AtomicU64 = AtomicU64::new(0);

/// The clears of rectangles drawn since the last call.
pub(crate) fn take_rect_clears() -> u64 {
    RECT_CLEARS.swap(0, Ordering::Relaxed)
}

extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const super::Rect) {
    let Some(record) = crate::descriptor::rtv_record(handle) else { return };
    // SAFETY: four floats.
    let colour = if color.is_null() { [0.0; 4] } else { unsafe { *color } };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    with_state(this, |r| {
        if let Some((a, t, size, slice_count, view_format)) = attachment(&record, false) {
            let parts = partial_rects(rects, size);
            if parts.as_ref().is_some_and(Vec::is_empty) && crate::mac_switches::rect_clears() {
                return;
            }
            t.written.store(crate::frame::current(), Ordering::Relaxed);
            crate::metal::texture::note_target(&t);
            r.note_texback(record.resource);
            let first = a.slice;
            if let Some(parts) = &parts
                && format::shader_writable(view_format)
                && t.usage & 2 != 0
            {
                r.end_pass();
                r.flush_clears_for_handle(t.handle);
                let kind = if slice_count > 1 && t.kind != crate::metal::texture::kind::THREE {
                    crate::metal::texture::kind::TWO_ARRAY
                } else if t.kind == crate::metal::texture::kind::THREE {
                    crate::metal::texture::kind::THREE
                } else {
                    crate::metal::texture::kind::TWO
                };
                let (v_slice, v_slices) = if kind == crate::metal::texture::kind::THREE { (0, 1) } else { (u32::from(first), slice_count) };
                if let Some(v) = t.view((view_format, kind, u32::from(a.level), 1, v_slice, v_slices, 0)) {
                    let base = match kind {
                        crate::metal::texture::kind::TWO_ARRAY => 4,
                        crate::metal::texture::kind::THREE => 7,
                        _ => 1,
                    };
                    let type_off = channel_kind(view_format);
                    let vals = clear_words(view_format, type_off, colour);
                    let z_param = if kind == crate::metal::texture::kind::THREE {
                        u64::from(slice_count) | (u64::from(first) << 32)
                    } else {
                        u64::from(slice_count)
                    };
                    for &[x, y, w, h] in parts {
                        r.current.stream.clear_uav(
                            base + type_off,
                            v.handle,
                            u64::from(x) | (u64::from(y) << 32),
                            u64::from(w) | (u64::from(h) << 32),
                            z_param,
                            vals,
                        );
                    }
                    r.current.keep.push(t);
                    return;
                }
            }
            // sRGB views, several samples, targets without shader write: drawn.
            if let Some(parts) = &parts
                && crate::mac_switches::rect_clears()
            {
                let kind = channel_kind(view_format);
                let words = clear_words(view_format, kind, colour);
                r.clear_rects(t, a, slice_count, RectClear::Color { kind, words }, parts);
                return;
            }
            if r.open_pass_uses_handle(t.handle) {
                r.end_pass();
            }
            // Drop identical superseded clears; flush any different overlapping clears
            // on the same texture handle so newer slice clears cannot be inverted.
            let exact = |c: &PendingClear| {
                !c.depth
                    && c.a.texture == a.texture
                    && c.a.level == a.level
                    && c.a.slice == a.slice
                    && c.slice_count == slice_count
            };
            r.pending_clears.retain(|c| !exact(c));
            if r.pending_clears.iter().any(|c| c.tex.handle == t.handle) {
                r.flush_clears_for_handle(t.handle);
            }
            // Defer full-target clear so the next render pass can merge it into MTLLoadActionClear.
            r.pending_clears.push(PendingClear {
                resource: record.resource,
                a,
                tex: t,
                size,
                slice_count,
                view_format,
                depth: false,
                flags: 0,
                color: colour,
                dval: 1.0,
                sval: 0,
            });
        }
    });
}

extern "system" fn clear_dsv(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, count: u32, rects: *const super::Rect) {
    let Some(record) = crate::descriptor::dsv_record(handle) else { return };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    with_state(this, |r| {
        if let Some((a, t, size, slice_count, view_format)) = attachment(&record, true) {
            let parts = partial_rects(rects, size);
            let stencil_flag = if format::has_stencil(t.format) { 2 } else { 0 };
            let nothing = parts.as_ref().is_some_and(|p| p.is_empty() || flags & (1 | stencil_flag) == 0);
            if nothing && crate::mac_switches::rect_clears() {
                return;
            }
            t.written.store(crate::frame::current(), Ordering::Relaxed);
            crate::metal::texture::note_target(&t);
            r.note_texback(record.resource);
            if let Some(parts) = &parts {
                if crate::mac_switches::rect_clears() {
                    r.end_pass();
                    r.use_depth_twin(&t, crate::metal::texture::DEPTH, true);
                    let what = RectClear::Depth {
                        depth: (flags & 1 != 0).then_some(depth),
                        stencil: (flags & stencil_flag != 0).then_some(stencil),
                    };
                    r.clear_rects(t, a, slice_count, what, parts);
                    return;
                }
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(count = rects.len(), ?size, "metal: partial-rect clear_dsv cleared whole target"));
            }
            if r.open_pass_uses_handle(t.handle) {
                r.end_pass();
            }
            r.use_depth_twin(&t, crate::metal::texture::DEPTH, true);
            // Merge with an existing pending clear on the exact same DSV subresource
            // (e.g. separate depth clear followed by stencil clear).
            if let Some(prev) = r.pending_clears.iter_mut().find(|c| {
                c.depth && c.a.texture == a.texture && c.a.level == a.level && c.a.slice == a.slice && c.slice_count == slice_count
            }) {
                prev.flags |= flags;
                if flags & 1 != 0 {
                    prev.dval = depth;
                }
                if flags & 2 != 0 {
                    prev.sval = stencil;
                }
            } else {
                if r.pending_clears.iter().any(|c| c.tex.handle == t.handle) {
                    r.flush_clears_for_handle(t.handle);
                }
                r.pending_clears.push(PendingClear {
                    resource: record.resource,
                    a,
                    tex: t,
                    size,
                    slice_count,
                    view_format,
                    depth: true,
                    flags,
                    color: [0.0; 4],
                    dval: depth,
                    sval: stencil,
                });
            }
        }
    });
}

extern "system" fn copy_buffer_region(this: This, dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64) {
    let (Some((to, _)), Some((from, _))) = (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) else {
        note(Did::Dropped, std::ptr::null());
        return;
    };
    copy_memory(this, to as u64 + dst_offset, from as u64 + src_offset, len, 0);
}

extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    if len == 0 {
        return;
    }
    with(this, |r| {
        let (to, from) = (crate::metal::memory::translate(dst, len), crate::metal::memory::translate(src, len));
        let (Some(to), Some(from)) = (to, from) else {
            note(Did::Dropped, std::ptr::null());
            return;
        };
        let bytes = len.min(to.left as u64).min(from.left as u64);
        note(if bytes == len { Did::Copied } else { Did::Dropped }, std::ptr::null());
        if bytes == 0 {
            return;
        }
        r.end_pass();
        // Metal blit encoders execute copies strictly in order and automatically
        // synchronize via the bridge fence when switching to/from compute or render
        // encoders, so consecutive buffer copies coalesce into one blit encoder.
        r.current.stream.copy((from.handle, from.offset), (to.handle, to.offset), bytes);
        r.current.stream.fix_place(0, 1, src, bytes);
        r.current.stream.fix_place(2, 3, dst, bytes);
        r.current.gpu_writes.push((dst as usize, bytes as usize));
    });
}

impl Recording {
    /// `ExecuteIndirect` of a signature of one argument (a draw, an indexed
    /// draw, a dispatch or a mesh dispatch, as the D3D12 path runs them),
    /// its records in title memory, clamped on the GPU before they run
    /// (`metal-bridge.sh`, as `crate::indirect` clamps them). False if it
    /// cannot run (counted as an indirect call dropped): other signatures,
    /// records or a count outside the wraps, geometry pipelines.
    fn indirect(&mut self, signature: This, max: u32, records: This, offset: u64, count: This, count_offset: u64) -> bool {
        use crate::metal::stream::Indirect;
        let topo = self.topology;
        let why = |reason: IndirectDrop| -> bool {
            if INDIRECT_DROPS[reason as usize].fetch_add(1, Ordering::Relaxed) < 3 {
                tracing::warn!(?reason, max, offset, count_null = count.is_null(), topology = topo, "metal: indirect dropped");
            }
            note(Did::Dropped, std::ptr::null());
            false
        };
        let Some((stride, [[kind, ..]])) = crate::signature::layout(signature) else {
            return why(IndirectDrop::Signature);
        };
        // D3D12's kinds: draw 0, indexed 1, dispatch 2 (105, the console's
        // single dispatch), mesh 10.
        let kind = match *kind {
            0 => 0,
            1 => 1,
            2 | 105 => 2,
            10 => 3,
            _ => return why(IndirectDrop::Kind),
        };
        if max == 0 {
            return true;
        }
        let len = u64::from(stride) * u64::from(max - 1) + [16, 20, 12, 12][kind];
        let address = |resource: This, offset: u64| crate::resource::buffer_bytes(resource).map(|(base, _)| base as u64 + offset);
        let records_va = address(records, offset).unwrap_or(0);
        let Some(at) = (records_va != 0)
            .then(|| self.translate_cached(records_va, len).filter(|p| p.left as u64 >= len).map(|p| (p.handle, p.offset)))
            .flatten()
        else {
            return why(IndirectDrop::Records);
        };
        let count_va = (!count.is_null()).then(|| address(count, count_offset)).flatten();
        let counted = match count.is_null() {
            true => None,
            false => match count_va
                .and_then(|va| self.translate_cached(va, 4).filter(|p| p.left >= 4).map(|p| (p.handle, p.offset)))
            {
                Some(c) => Some(c),
                None => return why(IndirectDrop::Count),
            },
        };
        if crate::metal::two_addresses::looking() {
            for (va, len) in std::iter::once((records_va, len)).chain(count_va.map(|va| (va, 4))) {
                if let Some(p) = self.translate_cached(va, len) {
                    self.note_indirect(va, len, p.gpu);
                }
            }
        }
        // Resolved again at submission: the records (operands 1 and 2) and
        // the count (5 and 6).
        let fix_indirect = |s: &mut crate::metal::Stream| {
            s.fix_place(1, 2, records_va, len);
            if let Some(va) = count_va {
                s.fix_place(5, 6, va, 4);
            }
            if crate::mac_switches::order_arguments() {
                s.reads_arguments(1, records_va, len);
                if let Some(va) = count_va {
                    s.reads_arguments(5, va, 4);
                }
            }
        };
        let widest = crate::indirect::widest();
        if kind == 2 && held_back(self.pipeline as This) {
            note(Did::Held, self.pipeline as This);
            return true;
        }
        if kind == 2 {
            let Some(p) = crate::pipeline::metal_pipeline(self.pipeline as This).filter(|p| p.compute) else {
                crate::pipeline::note_refused(self.pipeline as This, false);
                note(Did::Dropped, self.pipeline as This);
                return true;
            };
            self.before_walk(p);
            self.flush_pending_clears();
            self.end_pass();
            self.order_atomics64(p.atomics64, true, crate::mac_switches::native_image_minmax());
            // Group counts come from the records: user data reads 0, every lane.
            self.thread_counts = [0; 3];
            self.pending_twin_uses.clear();
            let heaps = self.heap_handles();
            let mut arguments = std::mem::take(&mut self.arg_buf);
            let mut arg_fixes = std::mem::take(&mut self.arg_fixes);
            if !self.arguments_into(p, 0, true, &mut arguments, &mut arg_fixes) {
                self.arg_buf = arguments;
                self.arg_fixes = arg_fixes;
                note(Did::Dropped, self.pipeline as This);
                return true;
            }
            self.apply_pending_twin_uses();
            let what = Indirect::Dispatch { pipeline: p.handle, threads: p.threads, heaps, arguments: &arguments };
            self.current.stream.indirect(what, at, stride, max, counted, widest);
            if let Some(number) = p.ray_time {
                self.current.stream.time_last(number);
            }
            fix_indirect(&mut self.current.stream);
            self.current.stream.fix_bytes(&arg_fixes);
            self.arg_buf = arguments;
            self.arg_fixes = arg_fixes;
            note(Did::Ran, self.pipeline as This);
            return true;
        }
        self.prepare_render_indirect();
        // Indirect RECTANGLE_LIST draws (indexed or non-indexed) with a vertex input layout:
        // expand 3-corner rects into 6-vertex triangles on the GPU before the pass.
        if (kind == 0 || kind == 1)
            && (max == 1 || crate::mac_switches::rect_indirect_records())
            && self.topology == RECTANGLE_LIST
            && crate::pipeline::metal_pipeline(self.pipeline as This)
                .is_some_and(|p| !p.compute && p.geometry.is_none() && !p.rect_inputs.is_empty())
        {
            let rect_index = if kind == 1 {
                let Some((address, size, format)) = self.index else {
                    return why(IndirectDrop::NoIndexBuffer);
                };
                let Some(place) = self.translate_cached(address, u64::from(size)) else {
                    return why(IndirectDrop::Indices);
                };
                let wide = format == 42;
                let avail = u64::from(size).min(place.left as u64);
                let idx_rects = ((avail / if wide { 4 } else { 2 }) / 3).min(u64::from(u32::MAX)) as u32;
                if idx_rects == 0 {
                    return true;
                }
                Some((place.handle, place.offset, wide, idx_rects, address, u64::from(size)))
            } else {
                None
            };
            let Some(p) = self.bind_draw() else { return true };
            let mut expands = Vec::new();
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let elems: Vec<u64> = p
                    .rect_inputs
                    .iter()
                    .filter(|&&(s, _, _)| s == slot)
                    .filter_map(|&(_, off, fmt)| {
                        let (n, code) = crate::primitive::rect_element_spec(fmt)?;
                        Some(u64::from(off) | (u64::from(code) << 32) | (u64::from(n) << 40))
                    })
                    .collect();
                if elems.is_empty() {
                    continue;
                }
                let Some(v) = self.vertex[slot as usize].filter(|v| v.address != 0 && v.stride > 0) else {
                    continue;
                };
                let Some(place) = self.translate_cached(v.address, u64::from(v.size)) else {
                    return why(IndirectDrop::RectVertices);
                };
                let avail = u64::from(v.size).min(place.left as u64);
                let src_verts = (avail / u64::from(v.stride)).min(u64::from(u32::MAX)) as u32;
                let max_rects = match rect_index {
                    Some((_, _, _, idx_rects, _, _)) => idx_rects,
                    None => src_verts / 3,
                };
                if src_verts == 0 || max_rects == 0 {
                    continue;
                }
                expands.push((slot, place.handle, place.offset, v.stride, src_verts, max_rects, v.address, u64::from(v.size), elems));
            }
            if !expands.is_empty() {
                if max > 1 {
                    let slots = expands.iter().map(|e| (e.3, e.5));
                    let Some(each) = rects_a_record(slots, max) else {
                        return why(IndirectDrop::RectRecords);
                    };
                    expands.iter_mut().for_each(|e| e.5 = each);
                }
                for (slot, handle, offset, stride_v, src_verts, max_rects, va, vsize, elems) in expands {
                    self.current.stream.expand_rects_indirect(
                        slot,
                        handle,
                        offset,
                        stride_v,
                        src_verts,
                        (max_rects, max),
                        rect_index.map(|(h, o, w, ..)| (h, o, w)),
                        &elems,
                    );
                    self.current.stream.fix_place(1, 2, va, vsize);
                    if let Some((_, _, _, _, idx_va, idx_len)) = rect_index {
                        self.current.stream.fix_place(6, 7, idx_va, idx_len);
                    }
                    // The pass replaces vertex buffer `slot` with `rect_scratch`,
                    // so subsequent draws in this pass must rebind their real VB.
                    self.pass_vb_valid &= !(1 << slot);
                }
                let what = match rect_index {
                    Some((ih, io, wide, ..)) => Indirect::Indexed { primitive: 3, wide, index: (ih, io) },
                    None => Indirect::Draw { primitive: 3 },
                };
                self.current.stream.indirect(what, at, stride, max, counted, widest);
                fix_indirect(&mut self.current.stream);
                if let Some((_, _, _, _, idx_va, idx_len)) = rect_index {
                    self.current.stream.fix_place(10, 11, idx_va, idx_len);
                }
                return true;
            }
        }
        let geometry = match kind {
            3 => None,
            _ => match self.geometry_draw() {
                Ok(g) => g,
                Err(()) => return why(IndirectDrop::Geometry),
            },
        };
        let primitive = primitive(self.topology);
        let index = match kind {
            1 => match self.index {
                // R32_UINT (42), else R16_UINT.
                Some((address, size, format)) => match self.translate_cached(address, u64::from(size)) {
                    Some(p) => Some((p.handle, p.offset, p.gpu, format == 42, address, u64::from(size))),
                    None => return why(IndirectDrop::Indices),
                },
                None => return why(IndirectDrop::NoIndexBuffer),
            },
            _ => None,
        };
        let Some(p) = self.bind_draw() else { return true };
        let geometry = geometry.and_then(|_| self.geometry_sizes(p));
        let what = match (kind, geometry, primitive, index) {
            (0, Some(sizes), _, _) => Indirect::Geometry { sizes, indices: None },
            (1, Some(sizes), _, Some((_, _, gpu, wide, _, _))) => {
                Indirect::Geometry { sizes, indices: Some(crate::metal::stream::GeometryIndices { wide, address: gpu }) }
            }
            (0, None, Some(primitive), _) => Indirect::Draw { primitive },
            (1, None, Some(primitive), Some((handle, offset, _, wide, _, _))) => {
                Indirect::Indexed { primitive, wide, index: (handle, offset) }
            }
            (3, _, _, _) if p.mesh => Indirect::Mesh { threads: p.threads },
            _ => return why(IndirectDrop::Topology),
        };
        self.current.stream.indirect(what, at, stride, max, counted, widest);
        fix_indirect(&mut self.current.stream);
        // An indexed one's index buffer: operands 10 and 11 (plain) or operand 12 (geometry GPU address).
        if let Some((_, _, _, _, va, len)) = index {
            if geometry.is_some() {
                self.current.stream.fix_gpu(12, va, len);
            } else {
                self.current.stream.fix_place(10, 11, va, len);
            }
        }
        true
    }
}

impl Recording {
    /// `MACBOX_SNAP_DIR` pass dumps (`crate::metal::snap`): after draw or
    /// dispatch `call` of a pipeline the armed snapshot names, ends the
    /// render pass and records, held by the segment, copies of render
    /// target 0, the depth target and the unordered-access views its shaders declare
    /// (through tables, the first view of each range, and root views).
    fn snap_after_call(&mut self, call: &'static str) {
        use crate::metal::snap::{self, Source};
        let Some(m) = crate::metal::metal() else { return };
        let Some(p) = crate::pipeline::metal_pipeline(self.pipeline as This) else { return };
        let hashes: Vec<&str> = p.stages.iter().map(|(s, _)| s.hash.as_str()).collect();
        let Some((seq, label)) = snap::claim(call, &hashes) else { return };
        let mut parts = Vec::new();
        let mut notes = Vec::new();
        if !p.compute
            && let Some(r) = self.colors.first().copied().flatten()
            && let Some((a, t, _, slices, _)) = attachment(&r, false)
        {
            let (level, first) = (u32::from(a.level), u32::from(a.slice));
            parts.push(("rt0".to_owned(), Source::Texture { decode: snap::decode_format(&t), level, first, count: slices, texture: t.clone() }));
            self.current.keep.push(t);
        }
        if !p.compute
            && let Some(r) = self.depth
            && let Some((a, t, _, slices, _)) = attachment(&r, true)
        {
            let (level, first) = (u32::from(a.level), u32::from(a.slice));
            let (texture, decode) = snap::depth_source(&t, self.depth_newer(&t));
            parts.push(("depth".to_owned(), Source::Texture { decode, level, first, count: slices, texture }));
            self.current.keep.push(t);
        }
        let roots = usize::from(p.compute);
        for (stage, (shader, _)) in p.stages.iter().enumerate() {
            let Some(translated) = shader.translated() else { continue };
            let prefix = if p.compute { String::new() } else { format!("{}-", shader.stage) };
            for u in translated.used.iter().filter(|u| u.kind == gdk_shader::native::ResourceType::Uav) {
                let name = format!("{prefix}u{}", u.lower_bound);
                if u.root != RootType::Table {
                    continue;
                }
                let Some(&Root::Table(table)) = self.roots[roots].get(usize::from(u.slot)) else {
                    notes.push(format!("{name}: no table set"));
                    continue;
                };
                match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                    Some(view) => self.snap_view(&view, name, &mut parts, &mut notes),
                    None => notes.push(format!("{name}: no view in its slot")),
                }
            }
            for &(slot, _) in &p.layout.stages[stage].root_uavs {
                let name = format!("{prefix}root{slot}");
                let Some(&Root::View(address)) = self.roots[roots].get(usize::from(slot)).filter(|r| !matches!(r, Root::View(0))) else {
                    notes.push(format!("{name}: no root view set"));
                    continue;
                };
                let len = crate::shadow::buffer_holding(address, 1).map_or(1 << 20, |(start, len)| start + len - address);
                self.snap_buffer(name, address, len, &mut parts, &mut notes);
            }
        }
        self.end_pass();
        if let Some(dump) = snap::record(m, &mut self.current.stream, seq, label, parts, notes) {
            self.current.snaps.push(dump);
        }
    }

    /// `MACBOX_SNAP_DIR` dumps by size (`size:<W>x<H>`, `volumes`):
    /// copies of those of the resources a barrier call moves on from a write
    /// that are textures of a size named, or 3D, labelled with the pipeline bound last.
    fn snap_written(&mut self, written: &[usize]) {
        use crate::metal::snap;
        let Some(m) = crate::metal::metal() else { return };
        let (mut parts, mut notes) = (Vec::new(), Vec::new());
        for (i, &res) in written.iter().enumerate() {
            if !written[..i].contains(&res)
                && let Some(t) = crate::metal::texture::existing(res as This)
                && snap::wants_texture(&t)
            {
                self.snap_view(&crate::descriptor::View::Unordered(res, 0, None), format!("t{:x}", t.handle), &mut parts, &mut notes);
            }
        }
        if parts.is_empty() {
            return;
        }
        let Some(seq) = snap::claim_written() else { return };
        let last = crate::pipeline::metal_pipeline(self.pipeline as This)
            .map(|p| p.stages.iter().map(|(s, _)| s.hash.as_str()).collect::<Vec<_>>().join("+"))
            .unwrap_or_default();
        self.end_pass();
        if let Some(dump) = snap::record(m, &mut self.current.stream, seq, format!("barrier after {last}"), parts, notes) {
            self.current.snaps.push(dump);
        }
    }

    /// An unordered-access view's texture or buffer range as a dump part.
    fn snap_view(
        &mut self,
        view: &crate::descriptor::View,
        name: String,
        parts: &mut Vec<(String, crate::metal::snap::Source)>,
        notes: &mut Vec<String>,
    ) {
        use crate::descriptor::View;
        use crate::metal::snap::{self, Source};
        let placed = crate::descriptor::host::placed_texture(view);
        let view = placed.as_ref().unwrap_or(view);
        if let View::Unordered(resource, _, desc) = *view
            && crate::resource::buffer_bytes(resource as This).is_none()
        {
            let Some(t) = crate::metal::texture::existing(resource as This) else {
                notes.push(format!("{name}: its texture is not made"));
                return;
            };
            // The view's level and slices (D3D12 UAV descriptions:
            // 1D array, 2D array and 3D name a first slice and a count).
            let (level, first, count) = match desc {
                Some(d) if matches!(d[1], 3 | 5 | 8) => (d[2], d[3], d[4]),
                Some(d) => (d[2], 0, 1),
                None => (0, 0, u32::MAX),
            };
            // A depth texture written through unordered views: its twin,
            // unless the depth side is newer.
            let (texture, decode) = if format::has_depth(t.format) {
                snap::depth_source(&t, self.depth_newer(&t))
            } else {
                (t.clone(), snap::decode_format(&t))
            };
            parts.push((name, Source::Texture { decode, level, first, count, texture }));
            self.current.keep.push(t);
            return;
        }
        match crate::descriptor::host::buffer_range(view) {
            Some((va, len)) => self.snap_buffer(name, va, len, parts, notes),
            None => notes.push(format!("{name}: neither a texture nor a buffer range")),
        }
    }

    /// Which side of depth/stencil texture `t` holds its latest depth where
    /// the segment is now: what the segment left newer; if it used `t`
    /// without writing it, the side its first use needs (the submission
    /// brings that side up to date, `twin_submitted`); else what the
    /// submitted work did (`MetalTexture::twin_newer`).
    fn depth_newer(&self, t: &Arc<MetalTexture>) -> u8 {
        use crate::metal::texture::DEPTH;
        match self.twin_uses.get(&(Arc::as_ptr(t) as usize)) {
            Some(u) => u.last.unwrap_or(u.first),
            None => t.twin_newer().map_or(DEPTH, |n| n.load(Ordering::Acquire)),
        }
    }

    /// `len` bytes of title memory at `va` as a dump part, copied on the GPU
    /// (at most `snap::BUFFER_BYTES`, so a long view makes no span the
    /// title did not need).
    fn snap_buffer(&mut self, name: String, va: u64, len: u64, parts: &mut Vec<(String, crate::metal::snap::Source)>, notes: &mut Vec<String>) {
        use crate::metal::snap::BUFFER_BYTES;
        if len > BUFFER_BYTES {
            notes.push(format!("{name}: {len} bytes, the first {BUFFER_BYTES} dumped"));
        }
        let len = len.min(BUFFER_BYTES);
        match crate::metal::memory::translate(va, len.max(1)) {
            Some(place) => {
                let len = len.min(place.left as u64);
                parts.push((name, crate::metal::snap::Source::Buffer { handle: place.handle, offset: place.offset, va, len }));
            }
            None => notes.push(format!("{name}: {va:#x} not in a wrap")),
        }
    }
}

extern "system" fn execute_indirect(this: This, signature: This, max: u32, records: This, offset: u64, count: This, count_offset: u64) {
    super::count_draw(this);
    // A draw or mesh signature is one draw under the mask, as on the D3D12
    // path (`list::run_indirect`); dispatches (2, the console's 105) are none.
    if let Some((_, [[kind, ..]])) = crate::signature::layout(signature)
        && !matches!(kind, 2 | 105)
    {
        super::count_masked(this);
    }
    with_snap(this, "indirect", |r| {
        if !r.indirect(signature, max, records, offset, count, count_offset) {
            DROPPED[0].fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// Whether `a` and `b` are `Depth32Float` and `Depth32Float_Stencil8`, in
/// either order: their depth planes hold the same 32-bit floats.
fn depth32_pair(a: u64, b: u64) -> bool {
    use crate::metal::format::mtl::{DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8};
    matches!((a, b), (DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8) | (DEPTH32_FLOAT_STENCIL8, DEPTH32_FLOAT))
}

/// Commands dropped on the Metal backend: `[indirect, resolve, other,
/// rectangle list]`, the last a direct draw of a rectangle list whose
/// pipeline has neither a geometry program nor rectangle inputs.
static DROPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The most vertex memory the rectangles of one indirect draw of several
/// records are expanded into.
const RECT_RECORD_BYTES: u64 = 64 << 20;

/// How many rectangles each of `records` records of an indirect rectangle
/// list may have: the fewest any vertex buffer holds (`slots`: stride, the
/// rectangles its size has room for), less where that many for every record
/// would take more than [`RECT_RECORD_BYTES`]. A record says how many it
/// has only on the GPU, so room is kept for the most. `None` with no room
/// for one each.
fn rects_a_record(slots: impl Iterator<Item = (u32, u32)>, records: u32) -> Option<u32> {
    let (bytes, fewest) = slots.fold((0u64, u32::MAX), |(b, n), (stride, rects)| (b + u64::from(stride) * 6, n.min(rects)));
    let room = RECT_RECORD_BYTES / (bytes.max(1) * u64::from(records.max(1)));
    let each = u64::from(fewest).min(room) as u32;
    (each > 0).then_some(each)
}

/// Why an indirect call was dropped, the first slot of [`DROPPED`] by reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndirectDrop {
    /// No signature, or one of several arguments.
    Signature,
    /// An argument that is no draw or dispatch.
    Kind,
    /// Records outside the memory the GPU has.
    Records,
    /// The count outside it.
    Count,
    /// A rectangle list's vertices outside it.
    RectVertices,
    /// A rectangle list of more records than have room to be expanded.
    RectRecords,
    /// The geometry program's draw could not be made.
    Geometry,
    /// Indices outside the memory the GPU has.
    Indices,
    NoIndexBuffer,
    /// A topology Metal has not, such as a rectangle list whose pipeline
    /// cannot expand it, or a mesh call without a mesh pipeline.
    Topology,
}

impl IndirectDrop {
    const ALL: [IndirectDrop; 10] = {
        use IndirectDrop::*;
        [Signature, Kind, Records, Count, RectVertices, RectRecords, Geometry, Indices, NoIndexBuffer, Topology]
    };
}

static INDIRECT_DROPS: [AtomicU64; IndirectDrop::ALL.len()] = [const { AtomicU64::new(0) }; IndirectDrop::ALL.len()];

/// The indirect calls dropped so far by reason, those with any, as
/// `Records=3 Topology=1`.
pub(crate) fn dropped_indirect() -> String {
    let counts = IndirectDrop::ALL.map(|r| (r, INDIRECT_DROPS[r as usize].load(Ordering::Relaxed)));
    let some: Vec<String> = counts.iter().filter(|(_, n)| *n > 0).map(|(r, n)| format!("{r:?}={n}")).collect();
    some.join(" ")
}

/// `(indirect, resolve, other, rectangle list)` commands dropped so far.
pub(crate) fn dropped() -> [u64; 4] {
    DROPPED.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// Render passes ended before a graphics indirect draw because a barrier
/// that may order indirect arguments was recorded inside them.
static INDIRECT_PASS_BREAKS: AtomicU64 = AtomicU64::new(0);

/// Render passes ended before graphics indirect draws since the last call.
pub(crate) fn take_indirect_pass_breaks() -> u64 {
    INDIRECT_PASS_BREAKS.swap(0, Ordering::Relaxed)
}

/// Times a list changed between Metal's own 64-bit image atomics and those
/// under locks ([`Recording::order_atomics64`]).
static ATOMICS64_TURNS: AtomicU64 = AtomicU64::new(0);

/// [`ATOMICS64_TURNS`] since the last call.
pub(crate) fn take_atomics64_turns() -> u64 {
    ATOMICS64_TURNS.swap(0, Ordering::Relaxed)
}

/// A copy location's Metal texture, with the level and slice of
/// subresource `index` and the title's format; none for a stencil plane.
fn texture_at(resource: This, index: u32) -> Option<(Arc<MetalTexture>, u32, u32, u32)> {
    let (t, level, slice, format, plane) = texture_plane_at(resource, index)?;
    if plane != 0 {
        refuse_plane(&t, plane);
        return None;
    }
    Some((t, level, slice, format))
}

/// Says (a few times) that a copy of a texture's plane was not made.
fn refuse_plane(t: &MetalTexture, plane: u32) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 5 {
        tracing::warn!(plane, format = t.console_format, width = t.width, height = t.height, "metal: a copy of a texture plane was dropped");
    }
}

/// Whether a copy between plane `plane` of `t` and a buffer footprint of
/// `footprint_format` is one of the stencil plane, a byte a texel, as
/// `GetCopyableFootprints` lays it out
/// (`MACBOX_METAL_STENCIL_COPY=0`: never, as before).
fn stencil_footprint(t: &MetalTexture, plane: u32, footprint_format: u32) -> bool {
    plane == 1
        && format::has_depth(t.format)
        && format::has_stencil(t.format)
        && crate::resource::element(footprint_format) == Some((1, 1))
        && crate::mac_switches::stencil_copy()
}

/// [`texture_at`] with the plane, 1 for a stencil plane.
fn texture_plane_at(resource: This, index: u32) -> Option<(Arc<MetalTexture>, u32, u32, u32, u32)> {
    let (_, desc) = crate::resource::texture_memory(resource)?;
    let t = crate::metal::texture::texture(resource)?;
    let (mips, layers) = (t.mips.max(1), if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) });
    let (level, slice, plane) = (index % mips, index / mips % layers, index / mips / layers);
    Some((t, level, slice, desc.format, plane))
}

/// A level's size in texels (and depth, for a 3D texture).
fn level_size(t: &MetalTexture, level: u32) -> [u32; 3] {
    let depth = if t.kind == 7 { (t.depth_or_layers >> level).max(1) } else { 1 };
    [(t.width >> level).max(1), (t.height >> level).max(1), depth]
}

/// A copy's region: the box's origin and size, else `whole` from 0; cut to
/// what `source` and the destination's `room` from `at` hold.
fn region(source_box: Option<[u32; 6]>, whole: [u32; 3], source: [u32; 3], at: [u32; 3], room: [u32; 3]) -> ([u32; 3], [u32; 3]) {
    let (origin, size) = match source_box {
        Some(b) => ([b[0], b[1], b[2]], [b[3].saturating_sub(b[0]), b[4].saturating_sub(b[1]), b[5].saturating_sub(b[2])]),
        None => ([0; 3], whole),
    };
    let size = std::array::from_fn(|k| size[k].min(source[k].saturating_sub(origin[k])).min(room[k].saturating_sub(at[k])));
    (origin, size)
}

/// Where a footprint's texel `at` is in its buffer, and the bytes a `size`
/// texel region from it spans: (byte offset, bytes, row pitch, image pitch).
fn footprint_span(f: &crate::resource::PlacedFootprint, at: [u32; 3], size: [u32; 3]) -> Option<(u64, u64, u64, u64)> {
    let (element, block) = crate::resource::element(f.format)?;
    let blocks = |t: u32| u64::from(t).div_ceil(block);
    let pitch = u64::from(f.row_pitch);
    let image = pitch * blocks(f.height);
    let offset = f.offset + u64::from(at[2]) * image + u64::from(at[1]) / block * pitch + u64::from(at[0]) / block * element;
    let bytes = u64::from(size[2]).saturating_sub(1) * image + blocks(size[1]).saturating_sub(1) * pitch + blocks(size[0]) * element;
    Some((offset, bytes, pitch, image))
}

/// Whether the texels a blit moves between `t` and a buffer, `size` of them
/// at the footprint's pitches, stay in the `bytes` [`footprint_span`] gave.
/// Those are counted in the title's texels: a packed 16-bit target is kept
/// as RGBA8 (`crate::metal::texture`), whose rows would run into each other
/// and the last one past the range, into whatever the title keeps there.
/// Such a copy is refused, and said a few times.
fn footprint_holds(t: &MetalTexture, size: [u32; 3], pitch: u64, image: u64, bytes: u64) -> bool {
    // Depth and stencil planes are copied on their own terms.
    let Some(texel) = format::texel_bytes(t.format) else { return true };
    let block = if format::compressed(t.format) { 4 } else { 1 };
    let blocks = |texels: u32| u64::from(texels).div_ceil(block);
    let moved = u64::from(size[2]).saturating_sub(1) * image + blocks(size[1]).saturating_sub(1) * pitch + blocks(size[0]) * texel;
    if moved <= bytes {
        return true;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 5 {
        tracing::warn!(
            format = t.console_format,
            metal_format = t.format,
            width = t.width,
            height = t.height,
            "metal: a copy between a texture and a buffer was dropped: its Metal texels are larger than the footprint's"
        );
    }
    false
}

impl Recording {
    /// Brings copy source `t` up to date with what the title wrote into its
    /// memory, as before a draw reads it (bypassing the once-per-frame check
    /// so reused staging textures updated mid-frame are never copied stale).
    fn fresh(&mut self, t: &MetalTexture) {
        if let Some(staging) = t.refresh_now(crate::frame::current(), &mut self.current.stream) {
            self.current.staging.push(staging);
        }
    }

    /// The twins of copy destination `to` (`texture::twins`), before the
    /// copy: `to` is first brought up to date from its memory if it never
    /// was, so the levels the copy leaves alone hold the title's bytes, not
    /// undefined ones, when they are copied into a twin.
    fn twins_before_copy(&mut self, to: &MetalTexture) -> Vec<(Arc<MetalTexture>, Vec<u32>)> {
        let twins = crate::metal::texture::twins(to);
        if !twins.is_empty() && !to.was_tried() {
            self.fresh(to);
        }
        twins
    }

    /// After a copy wrote `size` texels of `to`'s level and slice at `at`,
    /// the same into each of `twins` that holds that level: Metal keeps them
    /// apart (another block format, another level count), so the copy does
    /// not reach them by itself. A twin the GPU never wrote gets every level
    /// it shares, which also brings in what copies wrote before it was made;
    /// from then on it counts as GPU-written too. While `to` is copied into
    /// only in part (`MetalTexture::gpu_wrote_sub`), such a twin gets only
    /// the subresources copied into `to`, and only those are kept from its
    /// uploads, as they are from `to`'s.
    fn copy_into_twins(
        &mut self,
        twins: Vec<(Arc<MetalTexture>, Vec<u32>)>,
        to: &MetalTexture,
        (level, slice): (u32, u32),
        at: [u32; 3],
        size: [u32; 3],
    ) {
        if twins.iter().all(|(_, levels)| !levels.contains(&level)) {
            return;
        }
        let mut buffers = Vec::new();
        let mut buffer = |bytes: usize| {
            let b = crate::metal::metal()?.new_buffer_unzeroed(bytes.next_multiple_of(1 << 16))?;
            buffers.push(TempBuffer(b.handle));
            Some(b.handle)
        };
        let s = &mut self.current.stream;
        s.barrier();
        let mut copied = 0;
        for (twin, levels) in &twins {
            if !levels.contains(&level) {
                continue;
            }
            let before = copied;
            // Neither is wholly the GPU's: only `to`'s copied subresources.
            let partial = !twin.is_gpu_written() && !to.is_gpu_written();
            if twin.is_gpu_written() {
                copied += u64::from(texture::copy_between(s, (to, level, slice, at), (twin, level, slice, at), size, &mut buffer));
            } else {
                let slices = if to.kind == 7 { 1 } else { to.depth_or_layers.max(1) };
                for &l in levels {
                    for sl in (0..slices).filter(|&sl| !partial || to.sub_copied(l, sl)) {
                        let whole = level_size(to, l);
                        if texture::copy_between(s, (to, l, sl, [0; 3]), (twin, l, sl, [0; 3]), whole, &mut buffer) {
                            copied += 1;
                            if partial {
                                twin.gpu_wrote_sub(l, sl);
                            }
                        }
                    }
                }
            }
            if copied > before && !partial {
                twin.gpu_wrote();
            }
        }
        s.barrier();
        texture::count_twin(0, copied);
        self.current.temp_buffers.extend(buffers);
        self.current.keep.extend(twins.into_iter().map(|(t, _)| t));
    }

    /// `CopyTextureRegion` on the GPU: texture to texture, buffer rows to a
    /// texture (title memory, read as the GPU runs the copy) and a texture
    /// to buffer rows (written into title memory, which the title reads
    /// after its fence). False if it cannot be (counted): depth and stencil
    /// textures, formats of different texel sizes, regions past a wrap.
    fn copy_region(&mut self, dst: &super::CopyLocation, at: [u32; 3], src: &super::CopyLocation, source_box: Option<[u32; 6]>) -> bool {
        self.copy_region_inner(dst, at, src, source_box, true)
    }

    fn copy_region_inner(
        &mut self,
        dst: &super::CopyLocation,
        at: [u32; 3],
        src: &super::CopyLocation,
        source_box: Option<[u32; 6]>,
        bracket: bool,
    ) -> bool {
        self.flush_clears_for(src.resource);
        self.flush_clears_for(dst.resource);
        const FOOTPRINT: u32 = 1;
        let plain = |t: &MetalTexture| !format::has_depth(t.format) && !format::has_stencil(t.format);
        match (src.kind == FOOTPRINT, dst.kind == FOOTPRINT) {
            (false, false) => {
                let (Some((from, level, slice, from_format)), Some((to, to_level, to_slice, to_format))) =
                    (texture_at(src.resource, src.footprint.offset as u32), texture_at(dst.resource, dst.footprint.offset as u32))
                else {
                    return false;
                };
                let from_elem = crate::resource::element(from_format);
                let to_elem = crate::resource::element(to_format);
                // Block-size-matched uncompressed <-> BC copy (e.g. RGBA32_UINT -> BC3):
                // Metal forbids direct texture-to-texture copy between uncompressed and
                // block-compressed formats, so bounce through a pooled GPU buffer.
                if let (Some((fe, fb)), Some((te, tb))) = (from_elem, to_elem)
                    && fe == te
                    && ((fb == 1 && tb == 4) || (fb == 4 && tb == 1))
                    && plain(&from)
                    && plain(&to)
                {
                    let whole = level_size(&from, level);
                    let to_lvl = level_size(&to, to_level);
                    let (origin, src_size, dst_size, bw, bh) = if fb == 1 && tb == 4 {
                        let to_blocks = [
                            to_lvl[0].saturating_sub(at[0]).div_ceil(4),
                            to_lvl[1].saturating_sub(at[1]).div_ceil(4),
                            to_lvl[2].saturating_sub(at[2]),
                        ];
                        let (orig, sz) = region(source_box, whole, whole, [0; 3], to_blocks);
                        let dsz = [
                            (sz[0].saturating_mul(4)).min(to_lvl[0].saturating_sub(at[0])),
                            (sz[1].saturating_mul(4)).min(to_lvl[1].saturating_sub(at[1])),
                            sz[2],
                        ];
                        (orig, sz, dsz, sz[0], sz[1])
                    } else {
                        let room_texels = [
                            to_lvl[0].saturating_sub(at[0]).saturating_mul(4),
                            to_lvl[1].saturating_sub(at[1]).saturating_mul(4),
                            to_lvl[2].saturating_sub(at[2]),
                        ];
                        let (orig, sz) = region(source_box, whole, whole, [0; 3], room_texels);
                        let (bw, bh) = (sz[0].div_ceil(4), sz[1].div_ceil(4));
                        let dsz = [
                            bw.min(to_lvl[0].saturating_sub(at[0])),
                            bh.min(to_lvl[1].saturating_sub(at[1])),
                            sz[2],
                        ];
                        (orig, sz, dsz, bw, bh)
                    };
                    if src_size.contains(&0) || dst_size.contains(&0) {
                        return true;
                    }
                    let row = u64::from(bw) * fe;
                    let image = row * u64::from(bh);
                    let bytes = (image * u64::from(src_size[2])) as usize;
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer_unzeroed(bytes.next_multiple_of(1 << 16))) else {
                        return false;
                    };
                    self.end_pass();
                    self.fresh(&from);
                    let twins = self.twins_before_copy(&to);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, src_size, buf.handle, 0, row, image);
                    s.barrier();
                    s.upload(buf.handle, 0, row, image, to.handle, to_level, to_slice, at, dst_size);
                    s.barrier();
                    to.gpu_wrote_sub(to_level, to_slice);
                    self.copy_into_twins(twins, &to, (to_level, to_slice), at, dst_size);
                    self.current.keep.extend([from, to]);
                    self.current.temp_buffers.push(TempBuffer(buf.handle));
                    return true;
                }
                // The depth plane between a depth-stencil texture and a depth
                // texture of the same depth format (D32_FLOAT_S8X24 and
                // D32_FLOAT): Metal copies no texels between two formats, but
                // its blits move a depth-stencil texture's depth plane to and
                // from a buffer, so bounce it through one.
                if from.format != to.format && depth32_pair(from.format, to.format) {
                    let whole = level_size(&from, level);
                    let (origin, size) = region(source_box, whole, whole, at, level_size(&to, to_level));
                    if size.contains(&0) {
                        return true;
                    }
                    let row = u64::from(size[0]) * 4;
                    let image = row * u64::from(size[1]);
                    let bytes = (image * u64::from(size[2])) as usize;
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer_unzeroed(bytes.next_multiple_of(1 << 16))) else {
                        return false;
                    };
                    self.end_pass();
                    self.fresh(&from);
                    self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
                    self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, size, buf.handle, 0, row, image);
                    s.barrier();
                    s.upload(buf.handle, 0, row, image, to.handle, to_level, to_slice, at, size);
                    s.barrier();
                    to.gpu_wrote_sub(to_level, to_slice);
                    self.current.keep.extend([from, to]);
                    self.current.temp_buffers.push(TempBuffer(buf.handle));
                    self.note_texback(dst.resource);
                    return true;
                }
                let whole = level_size(&from, level);
                let (origin, size) = region(source_box, whole, whole, at, level_size(&to, to_level));
                if size.contains(&0) {
                    return true;
                }
                // Formats that differ but hold texels of one size: through a
                // view of the source in the destination's format.
                let source = if from.format == to.format {
                    Some(from.handle)
                } else {
                    let same = from_elem.is_some() && from_elem == to_elem;
                    let slices = if from.kind == 7 { 1 } else { from.depth_or_layers };
                    if !plain(&from) || !plain(&to) {
                        return false;
                    }
                    match same.then(|| from.view((to.format, from.kind, 0, from.mips, 0, slices, 0))).flatten() {
                        Some(v) => Some(v.handle),
                        // Block formats Metal makes no views between, of one
                        // block size (BC3 and BC7): through a buffer
                        // (`MACBOX_METAL_COPY_TWINS`). Not a packed 16-bit
                        // target kept as RGBA8: its texels are not the
                        // title's.
                        None if same && format::same_texel_size(from.format, to.format) && crate::copy_twins::on() => None,
                        None => {
                            static LOG_C1: AtomicU64 = AtomicU64::new(0);
                            if LOG_C1.fetch_add(1, Ordering::Relaxed) < 5 {
                                tracing::warn!(from_format, to_format, from_mtl = from.format, to_mtl = to.format, from_w = from.width, from_h = from.height, to_w = to.width, to_h = to.height, same, "metal: copy refused (formats)");
                            }
                            return false;
                        }
                    }
                };
                self.end_pass();
                self.fresh(&from);
                let twins = self.twins_before_copy(&to);
                self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
                self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
                let mut buffers = Vec::new();
                let s = &mut self.current.stream;
                if bracket {
                    s.barrier();
                }
                match source {
                    Some(source) => s.copy_texture((source, level, slice), origin, size, (to.handle, to_level, to_slice), at),
                    None => {
                        let mut buffer = |bytes: usize| {
                            let b = crate::metal::metal()?.new_buffer_unzeroed(bytes.next_multiple_of(1 << 16))?;
                            buffers.push(TempBuffer(b.handle));
                            Some(b.handle)
                        };
                        if !texture::copy_between(s, (&from, level, slice, origin), (&to, to_level, to_slice, at), size, &mut buffer) {
                            return false;
                        }
                        texture::count_twin(2, 1);
                    }
                }
                if bracket {
                    s.barrier();
                }
                self.current.temp_buffers.extend(buffers);
                to.gpu_wrote_sub(to_level, to_slice);
                self.copy_into_twins(twins, &to, (to_level, to_slice), at, size);
                self.current.keep.extend([from, to]);
                self.note_texback(dst.resource);
                true
            }
            (true, false) => {
                let Some((to, level, slice, _, plane)) = texture_plane_at(dst.resource, dst.footprint.offset as u32) else { return false };
                let f = &src.footprint;
                let stencil = stencil_footprint(&to, plane, f.format);
                if plane != 0 && !stencil {
                    refuse_plane(&to, plane);
                    return false;
                }
                let Some((base, _)) = crate::resource::buffer_bytes(src.resource) else { return false };
                let extent = [f.width, f.height, f.depth];
                let (origin, size) = region(source_box, extent, extent, at, level_size(&to, level));
                if size.contains(&0) {
                    return true;
                }
                let Some((offset, bytes, pitch, image)) = footprint_span(f, origin, size) else { return false };
                if !plain(&to) && !stencil || !footprint_holds(&to, size, pitch, image, bytes) {
                    return false;
                }
                let place = crate::metal::memory::translate(base as u64 + offset, bytes);
                self.end_pass();
                let twins = if stencil { Vec::new() } else { self.twins_before_copy(&to) };
                if stencil {
                    self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
                }
                if let Some(place) = place.filter(|p| p.left as u64 >= bytes) {
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.upload(place.handle, place.offset, pitch, image, to.handle, level, slice, at, size);
                    if stencil {
                        s.stencil_plane();
                    }
                    s.fix_place(0, 1, base as u64 + offset, bytes);
                    s.barrier();
                } else {
                    let alloc = (bytes as usize).next_multiple_of(65536);
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer_unzeroed(alloc)) else {
                        return false;
                    };
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.upload(buf.handle, 0, pitch, image, to.handle, level, slice, at, size);
                    if stencil {
                        s.stencil_plane();
                    }
                    s.barrier();
                    self.current.buffer_uploads.push(BufferUpload {
                        src_va: base as u64 + offset,
                        dst_ptr: buf.cpu as *mut u8,
                        len: bytes as usize,
                        handle: buf.handle,
                    });
                }
                to.gpu_wrote_sub(level, slice);
                self.copy_into_twins(twins, &to, (level, slice), at, size);
                self.current.keep.push(to);
                true
            }
            (false, true) => {
                let Some((from, level, slice, _, plane)) = texture_plane_at(src.resource, src.footprint.offset as u32) else { return false };
                let f = &dst.footprint;
                let stencil = stencil_footprint(&from, plane, f.format);
                if plane != 0 && !stencil {
                    refuse_plane(&from, plane);
                    return false;
                }
                let Some((base, _)) = crate::resource::buffer_bytes(dst.resource) else { return false };
                let whole = level_size(&from, level);
                let (origin, size) = region(source_box, whole, whole, at, [f.width, f.height, f.depth]);
                if size.contains(&0) {
                    return true;
                }
                let Some((offset, bytes, pitch, image)) = footprint_span(f, at, size) else { return false };
                if !plain(&from) && !stencil || !footprint_holds(&from, size, pitch, image, bytes) {
                    return false;
                }
                if stencil {
                    self.end_pass();
                    self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
                }
                let place = crate::metal::memory::translate(base as u64 + offset, bytes);
                if let Some(place) = place.filter(|p| p.left as u64 >= bytes) {
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, size, place.handle, place.offset, pitch, image);
                    if stencil {
                        s.stencil_plane();
                    }
                    s.fix_place(9, 10, base as u64 + offset, bytes);
                    self.current.gpu_writes.push(((base as u64 + offset) as usize, bytes as usize));
                    s.barrier();
                } else {
                    let alloc = (bytes as usize).next_multiple_of(65536);
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer_unzeroed(alloc)) else {
                        return false;
                    };
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, size, buf.handle, 0, pitch, image);
                    if stencil {
                        s.stencil_plane();
                    }
                    s.barrier();
                    self.current.buffer_downloads.push(BufferDownload {
                        dst_va: base as u64 + offset,
                        src_ptr: buf.cpu as *const u8,
                        len: bytes as usize,
                        handle: buf.handle,
                    });
                }
                self.current.keep.push(from);
                true
            }
            (true, true) => false,
        }
    }

    /// `CopyResource` of two textures: every level and slice the two share.
    fn copy_whole(&mut self, dst: This, src: This) -> bool {
        let (Some(from), Some(to)) = (crate::metal::texture::texture(src), crate::metal::texture::texture(dst)) else {
            return false;
        };
        let (mips, layers) = (from.mips.min(to.mips), if from.kind == 7 { 1 } else { from.depth_or_layers.min(to.depth_or_layers) });
        let location = |resource, index| super::CopyLocation {
            resource,
            kind: 0,
            // A subresource index shares the footprint's first dword.
            footprint: crate::resource::PlacedFootprint { offset: u64::from(index), format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 },
        };
        self.flush_clears_for(src);
        self.flush_clears_for(dst);
        self.end_pass();
        self.current.stream.barrier();
        let mut all = true;
        for slice in 0..layers {
            for level in 0..mips {
                let (s, d) = (slice * from.mips + level, slice * to.mips + level);
                all &= self.copy_region_inner(&location(dst, d), [0; 3], &location(src, s), None, false);
            }
        }
        self.current.stream.barrier();
        all
    }

    /// `ResolveSubresource`: resolves multisampled `src` (`src_sub`) into
    /// single-sampled `dst` (`dst_sub`) with optional DXGI `format`.
    fn resolve_subresource(&mut self, dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32) -> bool {
        let (Some((from, src_level, src_slice, _)), Some((to, dst_level, dst_slice, _))) =
            (texture_at(src, src_sub), texture_at(dst, dst_sub))
        else {
            return false;
        };
        let mtl_fmt = if format != 0 {
            let pc = crate::resource::pc_format(format);
            let f = crate::metal::format::view_of(to.format, crate::metal::format::pixel(pc));
            if f == crate::metal::format::mtl::INVALID { 0 } else { f }
        } else {
            0
        };
        let is_depth = crate::metal::format::has_depth(from.format);
        if mtl_fmt != 0 && crate::metal::format::has_depth(mtl_fmt) != is_depth {
            return false;
        }
        // The bridge would view one in the other's format (a packed 16-bit
        // target kept as RGBA8 and a texture only sampled).
        if !crate::metal::format::same_texel_size(from.format, to.format) {
            return false;
        }
        self.flush_clears_for(src);
        self.flush_clears_for(dst);
        self.end_pass();
        self.fresh(&from);
        if is_depth {
            // The resolve reads the source's depth and writes the destination's.
            self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
            self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
        }
        to.gpu_wrote_sub(dst_level, dst_slice);
        self.note_texback(dst);
        let s = &mut self.current.stream;
        s.barrier();
        s.resolve(from.handle, src_level, src_slice, to.handle, dst_level, dst_slice, mtl_fmt, is_depth);
        s.barrier();
        self.current.keep.push(from);
        self.current.keep.push(to);
        true
    }
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const super::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const super::CopyLocation,
    source_box: *const [u32; 6],
) {
    // SAFETY: the title passes both locations (null tolerated) and a box or null.
    let (Some(dst), Some(src), b) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }, unsafe { source_box.as_ref() }.copied())
    else {
        return;
    };
    with(this, |r| {
        if !r.copy_region(dst, [x, y, z], src, b) {
            DROPPED[2].fetch_add(1, Ordering::Relaxed);
        }
    });
}

extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const super::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const super::CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    match (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) {
        (Some((_, a)), Some((_, b))) => copy_buffer_region(this, dst, 0, src, 0, a.min(b)),
        _ => with(this, |r| {
            if !r.copy_whole(dst, src) {
                DROPPED[2].fetch_add(1, Ordering::Relaxed);
            }
        }),
    }
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

extern "system" fn resolve(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32) {
    with(this, |r| {
        if !r.resolve_subresource(dst, dst_sub, src, src_sub, format) {
            DROPPED[1].fetch_add(1, Ordering::Relaxed);
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(dst_sub, src_sub, format, "metal: ResolveSubresource dropped");
            }
        }
    });
}

extern "system" fn clear_unordered_uint(
    this: This,
    _gpu: u64,
    cpu: u64,
    _resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const RECT,
) {
    clear_unordered(this, cpu, values, false, count, rects);
}

extern "system" fn clear_unordered_float(
    this: This,
    _gpu: u64,
    cpu: u64,
    _resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const RECT,
) {
    clear_unordered(this, cpu, values.cast(), true, count, rects);
}

fn clear_unordered(this: This, cpu: u64, values: *const [u32; 4], float: bool, count: u32, rects: *const RECT) {
    // SAFETY: four 32-bit values (null tolerated).
    let Some(&vals) = (unsafe { values.as_ref() }) else { return };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    let Some(view) = crate::descriptor::view(cpu) else { return };
    let (buf_target, tex_target) = match &*view {
        crate::descriptor::View::Unordered(res, _, desc) => match crate::resource::buffer_bytes(*res as This) {
            Some((at, len)) => (Some((at as u64, len, *desc)), None),
            None => (None, Some((*res as This, *desc))),
        },
        crate::descriptor::View::Placed(_, res, desc) if res[0] == 1 => {
            let at = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            let words: Option<[u32; 10]> = desc[..10].try_into().ok();
            let len = words.as_ref().map_or(0, |d| crate::descriptor::metal::placed_len(res, d, true));
            (Some((at, len, words)), None)
        }
        crate::descriptor::View::Placed(..) => match crate::descriptor::host::placed_texture(&view) {
            Some(crate::descriptor::View::Unordered(res, _, desc)) => (None, Some((res as This, desc))),
            _ => (None, None),
        },
        _ => (None, None),
    };
    with(this, |r| {
        if let Some((at, len, desc)) = buf_target {
            let (offset, size) = desc.as_ref().map_or((0, len), |d| crate::descriptor::metal::buffer_range(d, true, len));
            if size == 0 {
                return;
            }
            let va = at.saturating_add(offset);
            let Some(place) = r.translate_cached(va, size) else { return };
            let avail = size.min(place.left as u64);
            if avail == 0 {
                return;
            }
            r.end_pass();
            let channels: u32 = desc.as_ref().map_or(1, |d| {
                if d[1] != 1 || d[8] & 1 != 0 || d[5] != 0 || d[0] == 0 {
                    1
                } else {
                    match crate::resource::element(d[0]).map(|(b, _)| b) {
                        Some(16) => 4,
                        Some(8) => 2,
                        _ => 1,
                    }
                }
            });
            let v0 = vals[0];
            let byte = (v0 & 0xff) as u8;
            let uniform_byte = v0 == u32::from_ne_bytes([byte; 4]);
            if vals == [0; 4] || (channels == 1 && uniform_byte) {
                r.current.stream.fill(place.handle, place.offset, avail, byte);
                r.current.stream.fix_place(0, 1, va, avail);
            } else {
                let dwords = (avail / 4) as u32;
                if dwords > 0 {
                    r.current.stream.clear_uav(
                        0,
                        place.handle,
                        place.offset,
                        u64::from(dwords) | (u64::from(channels) << 32),
                        0,
                        vals,
                    );
                    r.current.stream.fix_place(1, 2, va, avail);
                }
            }
            r.current.gpu_writes.push((va as usize, avail as usize));
            return;
        }
        let Some((resource, desc)) = tex_target else { return };
        let t = match desc.map(|d| d[0]) {
            Some(dxgi) if dxgi != 0 => crate::metal::texture::texture_as(resource, dxgi),
            _ => crate::metal::texture::texture(resource),
        };
        let Some(t) = t else { return };
        r.flush_clears_for(resource);
        r.end_pass();
        crate::metal::texture::note_unordered(&t);
        r.note_texback(resource);
        let all = |n: u32, of: u32| if n == u32::MAX || n == 0 { of } else { n };
        let (dxgi, dim, level, first_slice, slice_count, plane) = match desc {
            Some(d) => {
                let w = &d[2..];
                let pl = match d[1] {
                    4 => w[1] as usize,
                    5 => w[3] as usize,
                    _ => 0,
                };
                let (lvl, sl, sls) = match d[1] {
                    3 | 5 | 8 => (w[0], w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
                    _ => (w[0], 0, 1),
                };
                (d[0], d[1], lvl, sl, sls, pl)
            }
            // Every slice (or depth plane) of the first level.
            None => (0, 4, 0, 0, t.depth_or_layers.max(1), 0),
        };
        let pc = if dxgi == 0 { 0 } else { crate::resource::pc_format(dxgi) };
        let (dst_tex, view_format, int_kind) = if format::has_depth(t.format) || format::has_stencil(t.format) {
            let Some(twin) = t.depth_twin() else { return };
            let Some(pt) = twin.planes.get(plane) else { return };
            r.use_depth_twin(&t, crate::metal::texture::TWIN, true);
            let vf = if plane == 1 {
                format::mtl::R8_UINT
            } else if twin.is_u16 {
                format::mtl::R16_UINT
            } else {
                format::mtl::R32_UINT
            };
            (pt.clone(), vf, Some(false))
        } else {
            if !format::shader_writable(t.format) {
                return;
            }
            let req = if pc == 0 { format::mtl::INVALID } else { format::pixel(pc) };
            let vf = if req != format::mtl::INVALID && format::shader_writable(req) { req } else { t.format };
            let ik = if pc != 0 {
                crate::descriptor::host::integer_format(pc)
            } else {
                match vf {
                    format::mtl::R8_UINT | format::mtl::R16_UINT | format::mtl::R32_UINT | format::mtl::RG8_UINT
                    | format::mtl::RG16_UINT | format::mtl::RG32_UINT | format::mtl::RGBA8_UINT
                    | format::mtl::RGBA16_UINT | format::mtl::RGBA32_UINT | format::mtl::RGB10A2_UINT => Some(false),
                    format::mtl::R8_SINT | format::mtl::R16_SINT | format::mtl::R32_SINT | format::mtl::RG8_SINT
                    | format::mtl::RG16_SINT | format::mtl::RG32_SINT | format::mtl::RGBA8_SINT
                    | format::mtl::RGBA16_SINT | format::mtl::RGBA32_SINT => Some(true),
                    _ => None,
                }
            };
            (t.clone(), vf, ik)
        };
        let level = level.min(dst_tex.mips.saturating_sub(1));
        let is_3d = dst_tex.kind == crate::metal::texture::kind::THREE;
        let max_slices = if is_3d { (dst_tex.depth_or_layers >> level).max(1) } else { dst_tex.depth_or_layers.max(1) };
        let first_slice = first_slice.min(max_slices.saturating_sub(1));
        let avail_slices = max_slices.saturating_sub(first_slice).max(1);
        let view_kind = if is_3d {
            crate::metal::texture::kind::THREE
        } else if matches!(dim, 3 | 5) || slice_count > 1 {
            crate::metal::texture::kind::TWO_ARRAY
        } else {
            crate::metal::texture::kind::TWO
        };
        let view_slices = if view_kind == crate::metal::texture::kind::TWO { 1 } else { slice_count.min(avail_slices).max(1) };
        let (v_sl, v_cnt) = if is_3d { (0, 1) } else { (first_slice, view_slices) };
        let Some(v) = dst_tex.view((view_format, view_kind, level, 1, v_sl, v_cnt, 0)) else { return };
        let mip_w = (dst_tex.width >> level).max(1);
        let mip_h = (dst_tex.height >> level).max(1);
        let base = match view_kind {
            crate::metal::texture::kind::TWO_ARRAY => 4,
            crate::metal::texture::kind::THREE => 7,
            _ => 1,
        };
        let type_off = match int_kind {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        let clear_vals = if !float && int_kind.is_none() {
            uint_clear_floats(view_format, vals)
        } else {
            vals
        };
        let z_param = if is_3d {
            u64::from(view_slices) | (u64::from(first_slice) << 32)
        } else {
            u64::from(view_slices)
        };
        if rects.is_empty() {
            r.current.stream.clear_uav(
                base + type_off,
                v.handle,
                0,
                u64::from(mip_w) | (u64::from(mip_h) << 32),
                z_param,
                clear_vals,
            );
        } else {
            for rc in rects {
                let x0 = rc.left.max(0) as u32;
                let y0 = rc.top.max(0) as u32;
                let x1 = (rc.right.max(0) as u32).min(mip_w);
                let y1 = (rc.bottom.max(0) as u32).min(mip_h);
                if x1 > x0 && y1 > y0 {
                    r.current.stream.clear_uav(
                        base + type_off,
                        v.handle,
                        u64::from(x0) | (u64::from(y0) << 32),
                        u64::from(x1 - x0) | (u64::from(y1 - y0) << 32),
                        z_param,
                        clear_vals,
                    );
                }
            }
        }
        r.current.keep.push(dst_tex);
        if !Arc::ptr_eq(&t, r.current.keep.last().unwrap()) {
            r.current.keep.push(t);
        }
    });
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    with_state(this, |r| r.current.after.push((address, what, bytes)));
}

extern "system" fn write32(this: This, address: u64, value: u32, flush: u32, flags: u32) {
    crate::sync_census::note(crate::sync_census::Site::Write32, flush, flags, 0, 0);
    defer_write(this, address, Written::Value(u64::from(value)), 4);
}

extern "system" fn write64(this: This, address: u64, value: u64, flush: u32, flags: u32) {
    crate::sync_census::note(crate::sync_census::Site::Write64, flush, flags, 0, 0);
    let what = super::written_kind(value, flags);
    defer_write(this, address, what, 8);
}

fn wait(this: This, wait: ValueWait) {
    let uploads = list_uploads(this);
    with_state(this, |r| {
        // A clear recorded before the wait runs before it: one still
        // pending would otherwise be flushed into the segment the wait holds.
        if !r.current.stream.is_empty() || !r.current.after.is_empty() || !r.pending_clears.is_empty() {
            r.close_with(uploads);
        }
        r.current.waits.push(wait);
    });
}

extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    crate::sync_census::note(crate::sync_census::Site::SyncBottom, flags, control, address, size);
    static SYNCS: AtomicU64 = AtomicU64::new(0);
    let n = SYNCS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n == 100 || n == 10_000 {
        tracing::info!(n, "metal: console pipeline sync recorded");
    }
    with_state(this, |r| {
        r.flush_pending_clears();
        r.end_pass();
        r.current.stream.barrier();
    });
}

extern "system" fn wait32(this: This, address: u64, comparison: u32, reference: u32, mask: u32, _flags: u32) {
    wait(this, ValueWait { address, bytes: 4, comparison, reference: u64::from(reference), mask: u64::from(mask) });
}

extern "system" fn wait64(this: This, address: u64, comparison: u32, reference: u64, _flags: u32) {
    wait(this, ValueWait { address, bytes: 8, comparison, reference, mask: u64::MAX });
}

extern "system" fn resolve_queries(this: This, _heap: This, kind: u32, _first: u32, count: u32, buffer: This, offset: u64) {
    let Some((at, len)) = crate::resource::buffer_bytes(buffer) else { return };
    // As the D3D12 path: occlusion counts pass (1 << 20), binary ones 1,
    // timestamps the clock, statistics zero.
    let (what, bytes) = super::query_value(kind);
    // A sum past 64 bits would come out below the buffer.
    let first = (at as u64).checked_add(offset);
    let Some(first) = first.filter(|f| f.checked_add(u64::from(count) * bytes).is_some()) else { return };
    for i in 0..u64::from(count) {
        let address = first + i * bytes;
        // Written 8 bytes at a time, as the D3D12 path does.
        for piece in 0..bytes / 8 {
            if address + (piece + 1) * 8 <= at as u64 + len {
                defer_write(this, address + piece * 8, if piece == 0 { what } else { Written::Value(0) }, 8);
            }
        }
    }
}

/// The Metal method table: [`super::list_table`]'s, with these in their slots.
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    const METHODS: [(usize, *const ()); 44] = [
        (9, close as *const ()),
        (10, reset as *const ()),
        (12, draw as *const ()),
        (13, draw_indexed as *const ()),
        (14, dispatch as *const ()),
        (15, copy_buffer_region as *const ()),
        (16, copy_texture_region as *const ()),
        (17, copy_resource as *const ()),
        (19, resolve as *const ()),
        (20, topology as *const ()),
        (21, viewports as *const ()),
        (22, scissors as *const ()),
        (23, blend_factor as *const ()),
        (24, stencil_ref as *const ()),
        (25, set_pipeline as *const ()),
        (26, barrier as *const ()),
        (30, resolve_queries as *const ()),
        (32, heaps as *const ()),
        (35, compute_table as *const ()),
        (36, graphics_table as *const ()),
        (37, compute_constant as *const ()),
        (38, graphics_constant as *const ()),
        (39, compute_constants as *const ()),
        (40, graphics_constants as *const ()),
        (41, compute_view as *const ()),
        (42, graphics_view as *const ()),
        (43, compute_view as *const ()),
        (44, graphics_view as *const ()),
        (45, compute_view as *const ()),
        (46, graphics_view as *const ()),
        (47, index_buffer as *const ()),
        (48, vertex_buffers as *const ()),
        (50, targets as *const ()),
        (51, clear_dsv as *const ()),
        (52, clear_rtv as *const ()),
        (53, clear_unordered_uint as *const ()),
        (54, clear_unordered_float as *const ()),
        (59, execute_indirect as *const ()),
        (60, copy_memory as *const ()),
        (69, write32 as *const ()),
        (70, write64 as *const ()),
        (71, wait32 as *const ()),
        (72, wait64 as *const ()),
        (78, dispatch_x as *const ()),
    ];
    const MORE: [(usize, *const ()); 9] = [
        (83, copy_texture_region_x as *const ()),
        (84, copy_resource_x as *const ()),
        (98, dispatch_mesh_x as *const ()),
        (127, dispatch_mesh as *const ()),
        (129, sync as *const ()),
        (130, sync as *const ()),
        (137, reset_x as *const ()),
        (142, sample_mask_x as *const ()),
        (146, barrier_groups as *const ()),
    ];
    let mut f = list_table(newer);
    let mut i = 0;
    while i < METHODS.len() + MORE.len() {
        let (slot, method) = if i < METHODS.len() { METHODS[i] } else { MORE[i - METHODS.len()] };
        // 142 (the quad sample mask) and 146 (enhanced barriers) are a
        // newer list's own slots; the rest move as `newer_slot` says.
        let own = slot == 142 || slot == 146;
        let at = if own || !newer { slot } else { super::newer_slot(slot) };
        if !own || newer {
            f[at] = method;
        }
        i += 1;
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::CopyLocation;
    use crate::resource::{PlacedFootprint, buffer_bytes, test_buffer, test_texture, texture_memory};

    #[test]
    fn partial_clears_of_integer_views_take_the_closest_value_in_each_channel() {
        use crate::metal::format::mtl;
        assert_eq!(clear_words(mtl::RGBA8_UINT, 1, [300.0, 1.5, -1.0, f32::INFINITY]), [255, 2, 0, 255]);
        assert_eq!(clear_words(mtl::RGBA8_SINT, 2, [-1.0, 200.0, -200.0, 1.5]), [-1i32 as u32, 127, -128i32 as u32, 2]);
        assert_eq!(clear_words(mtl::RGB10A2_UINT, 1, [2000.0, 0.5, 2.5, 7.0]), [1023, 0, 2, 3]);
        assert_eq!(clear_words(mtl::RG16_SINT, 2, [-40000.0, 40000.0, -1.5, 0.0]), [-32768i32 as u32, 32767, -2i32 as u32, 0]);
        assert_eq!(clear_words(mtl::R32_UINT, 1, [f32::INFINITY, f32::NAN, 2.5, 0.0]), [u32::MAX, 0, 2, 0]);
        assert_eq!(
            clear_words(mtl::RGBA32_SINT, 2, [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -2.5]),
            [0, i32::MIN as u32, i32::MAX as u32, -2i32 as u32]
        );
        // Float formats keep the float's bits.
        assert_eq!(clear_words(mtl::RGBA16_FLOAT, 0, [1.0, -0.5, 2.5, 0.0]), [1.0f32, -0.5, 2.5, 0.0].map(f32::to_bits));
        // Every integer view format's channel widths.
        let eight = [mtl::R8_UINT, mtl::RG8_UINT, mtl::RGBA8_UINT, mtl::R8_SINT, mtl::RG8_SINT, mtl::RGBA8_SINT];
        let sixteen = [mtl::R16_UINT, mtl::RG16_UINT, mtl::RGBA16_UINT, mtl::R16_SINT, mtl::RG16_SINT, mtl::RGBA16_SINT];
        let thirty_two = [mtl::R32_UINT, mtl::RG32_UINT, mtl::RGBA32_UINT, mtl::R32_SINT, mtl::RG32_SINT, mtl::RGBA32_SINT];
        for (formats, bits) in [(&eight, 8), (&sixteen, 16), (&thirty_two, 32)] {
            for &f in formats {
                assert_eq!(integer_channel_bits(f), [bits; 4], "format {f}");
            }
        }
        assert_eq!(integer_channel_bits(mtl::RGB10A2_UINT), [10, 10, 10, 2]);
    }

    /// A barrier that may order indirect arguments, recorded inside an open
    /// render pass, makes the next graphics indirect draw end that pass (one
    /// `K_END_PASS`, then the pass reopens); a texture-only barrier does not.
    #[test]
    fn an_indirect_barrier_in_a_pass_ends_it_before_an_indirect_draw() {
        let key = PassKey { colors: [None; 8], depth: None, no_target_size: (64, 64) };
        let mut r = Recording { pass: Some(key), ..Default::default() };
        r.current.stream.barrier_no_indirect();
        assert!(!r.pass_saw_ind_barrier);
        r.prepare_render_indirect();
        assert!(r.pass.is_some(), "a texture-only barrier keeps the pass");

        r.emit_indirect_barrier();
        assert!(r.pass_saw_ind_barrier);
        let before = r.current.stream.words().len();
        r.prepare_render_indirect();
        assert!(r.pass.is_none(), "the pass ends before the indirect draw");
        assert!(!r.pass_saw_ind_barrier);
        assert_eq!(r.current.stream.words()[before..], [crate::metal::stream::Kind::EndPass as u64 | 1 << 16]);

        // Outside a pass, a barrier leaves nothing to end.
        r.emit_indirect_barrier();
        assert!(!r.pass_saw_ind_barrier);
    }

    /// Between pipelines with Metal's own 64-bit image atomics and ones with
    /// locks there is a barrier, and the open pass ends; between two of one
    /// kind, and for pipelines without any, nothing.
    #[test]
    fn native_and_locked_atomics_are_kept_apart() {
        use Atomics64::{Locked, Native};
        const END: u64 = crate::metal::stream::Kind::EndPass as u64 | 1 << 16;
        const BARRIER: u64 = Stream::BARRIER_WORD;
        let recorded_with = |both: bool, calls: &[(Option<Atomics64>, bool)]| {
            let mut r = Recording::default();
            for &(kind, compute) in calls {
                if compute {
                    r.end_pass();
                } else {
                    r.pass = Some(PassKey { colors: [None; 8], depth: None, no_target_size: (64, 64) });
                }
                r.order_atomics64(kind, compute, both);
                // The draw or the dispatch itself.
                r.current.stream.blend_color([0.0; 4]);
            }
            let words = r.current.stream.words();
            words.iter().filter(|&&w| w == END || w == BARRIER).copied().collect::<Vec<_>>()
        };
        let recorded = |calls: &[_]| recorded_with(true, calls);
        take_atomics64_turns();
        // Draws, in one pass while the kind stays.
        assert_eq!(recorded(&[(Some(Native), false), (None, false), (Some(Native), false)]), []);
        assert_eq!(recorded(&[(Some(Native), false), (Some(Locked), false), (Some(Locked), false)]), [END, BARRIER]);
        assert_eq!(recorded(&[(Some(Locked), false), (None, false), (Some(Native), false)]), [END, BARRIER]);
        assert_eq!(take_atomics64_turns(), 2);
        // Dispatches: the list's first too, which is no change of kind.
        assert_eq!(recorded(&[(None, true), (Some(Native), true), (Some(Native), true)]), [BARRIER]);
        assert_eq!(take_atomics64_turns(), 0);
        assert_eq!(recorded(&[(Some(Locked), true), (Some(Native), true), (Some(Locked), false)]), [BARRIER, BARRIER, END, BARRIER]);
        assert_eq!(take_atomics64_turns(), 2);
        // With only locks there are no two kinds, so a list's first dispatch
        // waits for nothing either (`MACBOX_NATIVE_IMAGE_MINMAX=0`).
        assert_eq!(recorded_with(false, &[(Some(Locked), true), (Some(Locked), true), (Some(Locked), false)]), []);
    }

    /// Enhanced barriers record what `ResourceBarrier` with no barriers
    /// does: the open pass ended, then one full barrier (a second right
    /// after it adds no word), and say so for the frame summary.
    #[test]
    fn enhanced_barriers_end_the_pass_and_record_a_full_barrier() {
        use crate::barrier_groups::Outcome;
        use crate::metal::stream::Kind;
        let key = PassKey { colors: [None; 8], depth: None, no_target_size: (64, 64) };
        let mut r = Recording { pass: Some(key), ..Default::default() };
        assert_eq!(r.barrier_all(), Outcome { full: true, pass_ended: true, ..Default::default() });
        assert!(r.pass.is_none());
        assert!(!r.pass_saw_ind_barrier);
        assert_eq!(r.current.stream.words(), [Kind::EndPass as u64 | 1 << 16, Stream::BARRIER_WORD]);
        assert_eq!(r.barrier_all(), Outcome { full: true, ..Default::default() });
        assert_eq!(r.current.stream.words().len(), 2);
    }

    /// `MACBOX_METAL_BARRIER_GROUPS=parse` through a list, with a pass open
    /// and another texture's clear deferred: a buffer's UAV -> SRV barrier
    /// is texture-only and keeps both, and an indirect draw after it keeps
    /// the pass; read-to-read entries add nothing; UAV -> INDIRECT_ARGUMENT
    /// is a full barrier that keeps the pass until the next indirect draw
    /// ends it; a transition of the cleared texture flushes its clear; a
    /// release and an acquire over shared memory are one full barrier; a
    /// global barrier ends the pass and flushes every clear.
    #[test]
    fn parsed_enhanced_barriers_keep_passes_and_clears_they_do_not_order() {
        use crate::barrier_groups::{self as bg, BufferRecord, Group, Outcome, TextureRecord, access, layout, sync};
        use crate::metal::stream::Kind;
        let name = "parsed_enhanced_barriers_keep_passes_and_clears_they_do_not_order";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(super::super::create_allocator(null, 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), crate::object::S_OK);
        let mut list = null;
        assert_eq!(super::super::create_list(null, 0, 0, allocator, null, &super::super::LIST_IIDS[1], &mut list), crate::object::S_OK);
        let records = test_buffer(1 << 16);
        let (memory, len) = buffer_bytes(records).expect("buffer memory");
        crate::metal::memory::wrap(memory as usize, len as usize);
        let cleared = crate::resource::test_target(8, 8, 28, 1);
        let tex = crate::metal::texture::texture(cleared).expect("colour target");
        let signature = crate::signature::test_signature(16, 0);
        let words = |list: This| {
            // SAFETY: the list made above.
            let l = unsafe { &*list.cast::<List>() };
            let r = l.metal.lock().unwrap();
            r.as_ref().map(|r| r.current.stream.words().to_vec()).unwrap_or_default()
        };
        let open_pass = |list: This| {
            with_state(list, |r| r.pass = Some(PassKey { colors: [None; 8], depth: None, no_target_size: (64, 64) }));
        };
        let pass_open = |list: This| {
            // SAFETY: the list made above.
            let l = unsafe { &*list.cast::<List>() };
            l.metal.lock().unwrap().as_ref().is_some_and(|r| r.pass.is_some())
        };
        let defer_clear = |list: This| {
            let a = Attachment { texture: tex.handle, ..Default::default() };
            with_state(list, |r| {
                r.pending_clears.push(PendingClear {
                    resource: cleared,
                    a,
                    tex: tex.clone(),
                    size: (8, 8),
                    slice_count: 1,
                    view_format: tex.format,
                    depth: false,
                    flags: 0,
                    color: [0.0; 4],
                    dval: 1.0,
                    sval: 0,
                });
            });
        };
        let pending = |list: This| {
            let mut n = 0;
            with_state(list, |r| n = r.pending_clears.len());
            n
        };
        let call = |list: This, groups: &[Group]| {
            let mut o = Outcome::default();
            with_state(list, |r| o = r.barrier_groups(groups.len() as u32, groups.as_ptr().cast(), true));
            o
        };
        let buffers = |b: &[BufferRecord]| Group { kind: bg::BUFFER, count: b.len() as u32, records: b.as_ptr().cast() };
        let textures = |t: &[TextureRecord]| Group { kind: bg::TEXTURE, count: t.len() as u32, records: t.as_ptr().cast() };
        let buffer = |sync: [u32; 2], access: [u32; 2]| BufferRecord { sync, access, resource: records as usize, offset: 0, size: u64::MAX };
        let texture = |sync: [u32; 2], access: [u32; 2], layout: [u32; 2]| TextureRecord {
            sync,
            access,
            layout,
            resource: cleared as usize,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        };
        let draw = |list: This| with(list, |r| assert!(r.indirect(signature, 1, records, 0, null, 0)));
        const END_PASS: u64 = Kind::EndPass as u64 | 1 << 16;
        const BARRIER: u64 = Stream::BARRIER_WORD;
        const NO_IND: u64 = Stream::BARRIER_NO_INDIRECT_WORD;
        const UAV: u32 = access::UNORDERED_ACCESS;
        const SRV: u32 = 0x80;
        const RT: u32 = 0x8;
        const COMPUTE: u32 = 0x80;
        const PIXEL: u32 = 0x10;
        const L_RT: u32 = 2;
        const L_SRV: u32 = 6;

        // UAV -> SRV on a buffer, inside the pass.
        open_pass(list);
        defer_clear(list);
        let b = [buffer([COMPUTE, PIXEL], [UAV, SRV])];
        assert_eq!(call(list, &[buffers(&b)]), Outcome { no_indirect: true, entries: [0, 0, 1], ..Default::default() });
        assert!(pass_open(list), "a texture-only barrier keeps the pass");
        assert_eq!(pending(list), 1, "and the other texture's clear");
        assert_eq!(words(list).last(), Some(&NO_IND));
        let at = words(list).len();
        // Read to read adds nothing.
        let t = [texture([PIXEL, COMPUTE], [SRV, SRV], [L_SRV, L_SRV])];
        let b = [buffer([PIXEL, COMPUTE], [SRV, SRV | 0x2])];
        assert_eq!(call(list, &[textures(&t), buffers(&b)]), Outcome { entries: [0, 1, 1], elided: 2, ..Default::default() });
        assert_eq!(words(list).len(), at);
        draw(list);
        assert!(pass_open(list), "an indirect draw after a texture-only barrier keeps the pass");
        assert!(!words(list)[at..].contains(&END_PASS));

        // UAV -> INDIRECT_ARGUMENT on the records' buffer.
        let b = [buffer([COMPUTE, sync::EXECUTE_INDIRECT], [UAV, access::INDIRECT_ARGUMENT])];
        assert_eq!(call(list, &[buffers(&b)]), Outcome { full: true, entries: [0, 0, 1], ..Default::default() });
        assert!(pass_open(list), "the barrier alone keeps the pass");
        assert_eq!(pending(list), 1);
        assert_eq!(words(list).last(), Some(&BARRIER));
        let at = words(list).len();
        draw(list);
        assert!(!pass_open(list), "the indirect draw ends the pass");
        assert_eq!(words(list)[at - 1..at + 1], [BARRIER, END_PASS]);

        // RENDER_TARGET -> SHADER_RESOURCE on the cleared texture: its clear
        // runs (ending the pass first), and the barrier is texture-only.
        open_pass(list);
        let t = [texture([0x40, PIXEL], [RT, SRV], [L_RT, L_SRV])];
        assert_eq!(
            call(list, &[textures(&t)]),
            Outcome { no_indirect: true, pass_ended: true, clears: 1, entries: [0, 1, 0], ..Default::default() }
        );
        assert_eq!(pending(list), 0);
        assert_eq!(words(list).last(), Some(&NO_IND));

        // A release on the buffer and an acquire on the texture over the
        // same memory: one full barrier, the acquire adds nothing.
        let at = words(list).len();
        let b = [buffer([COMPUTE, sync::NONE], [UAV, access::NO_ACCESS])];
        let t = [texture([sync::NONE, COMPUTE], [access::NO_ACCESS, UAV], [layout::UNDEFINED, layout::UNORDERED_ACCESS])];
        assert_eq!(call(list, &[buffers(&b), textures(&t)]), Outcome { full: true, entries: [0, 1, 1], elided: 1, ..Default::default() });
        assert_eq!(words(list).len(), at, "the texture-only barrier before it becomes full");
        assert_eq!(words(list).last(), Some(&BARRIER));

        // A global barrier: the pass ends, every clear runs.
        open_pass(list);
        defer_clear(list);
        let g = [bg::GlobalRecord { sync: [COMPUTE, COMPUTE], access: [UAV, SRV] }];
        let globals = Group { kind: bg::GLOBAL, count: 1, records: g.as_ptr().cast() };
        assert_eq!(
            call(list, &[globals]),
            Outcome { full: true, pass_ended: true, clears: 1, entries: [1, 0, 0], ..Default::default() }
        );
        assert!(!pass_open(list));
        assert_eq!(pending(list), 0);

        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        release(list);
        release(allocator);
        crate::metal::memory::unwrap(memory as usize, 0);
    }

    /// Enhanced barriers, parsed or over everything, keep a depth texture and
    /// its writable twin in step: SHADER_RESOURCE -> UNORDERED_ACCESS makes the
    /// twin, and what is written to it (a UAV clear standing in for a
    /// shader) reaches the depth texture at UNORDERED_ACCESS ->
    /// SHADER_RESOURCE, read back on the GPU; the same after a move in
    /// from UNDEFINED, which copies nothing. A depth-write ->
    /// shader-resource barrier, and a move out of unordered access on a
    /// texture without a twin, make none.
    #[test]
    fn enhanced_barriers_keep_depth_twins_in_step() {
        for parse in [false, true] {
            enhanced_barriers_and_depth_twins(parse);
        }
    }

    fn enhanced_barriers_and_depth_twins(parse: bool) {
        use crate::barrier_groups::{self as bg, Group, Outcome, TextureRecord};
        let name = "enhanced_barriers_keep_depth_twins_in_step";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let call = |r: &mut Recording, access: [u32; 2], layout: [u32; 2], resource: This| {
            let t = [TextureRecord {
                sync: [0x80 | 0x10, 0x80 | 0x10],
                access,
                layout,
                resource: resource as usize,
                subresources: [u32::MAX, 0, 0, 0, 0, 0],
                flags: 0,
            }];
            let g = [Group { kind: bg::TEXTURE, count: 1, records: t.as_ptr().cast() }];
            r.barrier_groups(1, g.as_ptr().cast(), parse)
        };
        const UAV: u32 = 0x10;
        const SRV: u32 = 0x80;
        const DS_WRITE: u32 = 0x20;
        const L_UAV: u32 = 3;
        const L_DS_WRITE: u32 = 4;
        const L_SRV: u32 = 6;
        let synced = Outcome { full: true, entries: [0, 1, 0], twin_syncs: 1, ..Default::default() };

        // DXGI D16_UNORM.
        let res = test_texture(16, 16, 55, 1);
        let mt = crate::metal::texture::texture(res).expect("depth texture");
        assert!(mt.twin_newer().is_none());
        let mut r = Recording::default();
        assert_eq!(call(&mut r, [SRV, UAV], [L_SRV, L_UAV], res), synced);
        assert!(mt.twin_newer().is_some(), "the move in makes the twin");
        let twin = mt.depth_twin().expect("depth twin");
        let p0 = &twin.planes[0];
        let v0 = p0.view((p0.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("twin view");
        r.current.stream.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [0x7fff, 0, 0, 0]);
        assert_eq!(call(&mut r, [UAV, SRV], [L_UAV, L_SRV], res), synced);
        run(m, r);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");

        // The depth texture, read back through the twin: zero the twin,
        // copy depth -> twin, download it.
        let out = m.new_buffer(65536).expect("readback");
        let depth_rows = || {
            let mut s = Stream::default();
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            s.barrier();
            assert!(mt.record_twin_sync(false, &mut s));
            s.barrier();
            s.download(p0.handle, 0, 0, [0, 0, 0], [16, 16, 1], out.handle, 0, 256, 256 * 16);
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0);
            // SAFETY: the GPU is done; 16 rows of 256 bytes.
            let bytes = unsafe { std::slice::from_raw_parts(out.cpu as *const u8, 256 * 16) };
            [0usize, 15].map(|row| u16::from_le_bytes([bytes[row * 256], bytes[row * 256 + 1]]))
        };
        assert_eq!(depth_rows(), [0x7fff; 2], "depth");

        // The usual acquire, UNDEFINED -> UNORDERED_ACCESS with SyncBefore
        // NONE from NO_ACCESS, emits nothing and copies nothing, but a write
        // to the twin the list does not see (a heap-indexed view's; the
        // clear stands in) still reaches the depth texture at the move out.
        let mut r = Recording::default();
        let acquire = [TextureRecord {
            sync: [0, 0x80 | 0x10],
            access: [0x8000_0000, UAV],
            layout: [u32::MAX, L_UAV],
            resource: res as usize,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        }];
        let g = [Group { kind: bg::TEXTURE, count: 1, records: acquire.as_ptr().cast() }];
        assert_eq!(
            r.barrier_groups(1, g.as_ptr().cast(), parse),
            Outcome { full: !parse, entries: [0, 1, 0], elided: 1, ..Default::default() }
        );
        assert_eq!(r.current.stream.is_empty(), parse, "parsed, the acquire records nothing");
        r.current.stream.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [0x1234, 0, 0, 0]);
        assert_eq!(call(&mut r, [UAV, SRV], [L_UAV, L_SRV], res), synced);
        run(m, r);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        assert_eq!(depth_rows(), [0x1234; 2], "depth after a move in from UNDEFINED");

        // The move in recorded in one list, the unseen write and the move
        // out in the next: the copy comes after the write.
        let mut r = Recording::default();
        call(&mut r, [SRV, UAV], [L_SRV, L_UAV], res);
        run(m, r);
        let mut r = Recording::default();
        r.current.stream.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [0x5678, 0, 0, 0]);
        assert_eq!(call(&mut r, [UAV, SRV], [L_UAV, L_SRV], res), synced);
        run(m, r);
        assert_eq!(depth_rows(), [0x5678; 2], "depth written and moved out in another list");
        m.release(out.handle);

        // One layer of two moves in from UNDEFINED and out: the other keeps
        // the depth only the depth texture holds (the twin's is older).
        let res = crate::resource::test_texture_layers(16, 16, 55, 1, 2);
        let mt = crate::metal::texture::texture(res).expect("depth array");
        let p0 = &mt.depth_twin().expect("depth twin").planes[0];
        let views = [0, 1].map(|slice| p0.view((p0.format, crate::metal::texture::kind::TWO, 0, 1, slice, 1, 0)).expect("twin view"));
        let fill = |s: &mut Stream, slice: usize, bits: u32| s.clear_uav(2, views[slice].handle, 0, 16 | (16 << 32), 1, [bits, 0, 0, 0]);
        let mut s = Stream::default();
        fill(&mut s, 1, 0x4321);
        s.barrier();
        assert!(mt.record_twin_sync(true, &mut s));
        s.barrier();
        fill(&mut s, 1, 0x1111);
        s.barrier();
        m.submit(&mut s).expect("submit");
        let layer0 = |r: &mut Recording, access, layout| {
            let t = [TextureRecord {
                sync: [0x80 | 0x10; 2],
                access,
                layout,
                resource: res as usize,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: 0,
            }];
            let g = [Group { kind: bg::TEXTURE, count: 1, records: t.as_ptr().cast() }];
            r.barrier_groups(1, g.as_ptr().cast(), parse)
        };
        let mut r = Recording::default();
        // Drawn to in this list, so the copy is recorded here, not left to the submission.
        r.use_depth_twin(&mt, crate::metal::texture::DEPTH, true);
        assert_eq!(layer0(&mut r, [SRV, UAV], [u32::MAX, L_UAV]).twin_syncs, 1);
        fill(&mut r.current.stream, 0, 0x2222);
        assert_eq!(layer0(&mut r, [UAV, SRV], [L_UAV, L_SRV]).twin_syncs, 1);
        run(m, r);
        let out = m.new_buffer(65536).expect("readback");
        let mut s = Stream::default();
        fill(&mut s, 0, 0);
        fill(&mut s, 1, 0);
        s.barrier();
        assert!(mt.record_twin_sync(false, &mut s));
        s.barrier();
        for slice in 0..2u32 {
            s.download(p0.handle, 0, slice, [0, 0, 0], [16, 16, 1], out.handle, u64::from(slice) * 4096, 256, 4096);
        }
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        // SAFETY: the GPU is done; two layers of 16 rows of 256 bytes.
        let bytes = unsafe { std::slice::from_raw_parts(out.cpu as *const u8, 8192) };
        assert_eq!([0usize, 4096].map(|at| u16::from_le_bytes([bytes[at], bytes[at + 1]])), [0x2222, 0x4321]);
        m.release(out.handle);

        // No twin from a depth-write barrier or a move out without one.
        let res = test_texture(16, 16, 55, 1);
        let mut r = Recording::default();
        assert_eq!(call(&mut r, [DS_WRITE, SRV], [L_DS_WRITE, L_SRV], res), Outcome { full: !parse, no_indirect: parse, entries: [0, 1, 0], ..Default::default() });
        assert_eq!(call(&mut r, [UAV, SRV], [L_UAV, L_SRV], res).twin_syncs, 0);
        let mt = crate::metal::texture::texture(res).expect("depth texture");
        assert!(mt.twin_newer().is_none(), "no twin made");
    }

    /// The same through the list's `ResourceBarrier` and `ExecuteIndirect`
    /// paths: with a pass open, a texture's transition keeps the pass for an
    /// indirect draw, and a buffer's UAV -> INDIRECT_ARGUMENT transition
    /// makes the draw end it right after the barrier.
    #[test]
    fn a_buffer_transition_in_a_pass_ends_it_before_an_indirect_draw() {
        use crate::metal::stream::Kind;
        let name = "a_buffer_transition_in_a_pass_ends_it_before_an_indirect_draw";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(super::super::create_allocator(null, 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), crate::object::S_OK);
        let mut list = null;
        assert_eq!(super::super::create_list(null, 0, 0, allocator, null, &super::super::LIST_IIDS[1], &mut list), crate::object::S_OK);
        let records = test_buffer(1 << 16);
        let (memory, len) = buffer_bytes(records).expect("buffer memory");
        crate::metal::memory::wrap(memory as usize, len as usize);
        let texture = test_texture(16, 16, 28, 1);
        let signature = crate::signature::test_signature(16, 0);
        let transition = |resource: This, before: u32, after: u32| super::super::Barrier {
            kind: 0,
            flags: 0,
            first: resource,
            second: u64::from(before) << 32,
            last: u64::from(after),
        };
        let words = |list: This| {
            // SAFETY: the list made above.
            let l = unsafe { &*list.cast::<List>() };
            let r = l.metal.lock().unwrap();
            r.as_ref().map(|r| r.current.stream.words().to_vec()).unwrap_or_default()
        };
        let open_pass = |list: This| {
            with_state(list, |r| r.pass = Some(PassKey { colors: [None; 8], depth: None, no_target_size: (64, 64) }));
        };
        let draw = |list: This| with(list, |r| assert!(r.indirect(signature, 1, records, 0, null, 0)));
        let pass_open = |list: This| {
            // SAFETY: the list made above.
            let l = unsafe { &*list.cast::<List>() };
            l.metal.lock().unwrap().as_ref().is_some_and(|r| r.pass.is_some())
        };
        const END_PASS: u64 = Kind::EndPass as u64 | 1 << 16;
        const BARRIER: u64 = Stream::BARRIER_WORD;

        // RENDER_TARGET -> PIXEL_SHADER_RESOURCE on a texture the pass does not draw to.
        open_pass(list);
        let b = transition(texture, 0x4, 0x80);
        barrier(list, 1, &b);
        assert!(pass_open(list));
        let before = words(list).len();
        draw(list);
        assert!(pass_open(list), "a texture-only barrier keeps the pass");
        assert!(!words(list)[before..].contains(&END_PASS));
        assert_eq!(words(list).last(), Some(&Stream::BARRIER_NO_INDIRECT_WORD));

        // UNORDERED_ACCESS -> INDIRECT_ARGUMENT on the records' buffer.
        let b = transition(records, 0x8, 0x200);
        barrier(list, 1, &b);
        assert!(pass_open(list), "the barrier alone keeps the pass");
        assert_eq!(words(list).last(), Some(&BARRIER));
        let at = words(list).len();
        draw(list);
        assert!(!pass_open(list), "the indirect draw ends the pass");
        assert_eq!(words(list)[at - 1..at + 1], [BARRIER, END_PASS]);
        assert!(take_indirect_pass_breaks() >= 1);

        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        release(list);
        release(allocator);
        crate::metal::memory::unwrap(memory as usize, 0);
    }

    #[test]
    fn uint_clears_of_normalized_views_take_the_low_bits_of_each_value() {
        use crate::metal::format::mtl;
        let f = |format: u64, values: [u32; 4]| uint_clear_floats(format, values).map(f32::from_bits);
        assert_eq!(f(mtl::RGB10A2_UNORM, [1023, 0, 512, 3]), [1.0, 0.0, 512.0 / 1023.0, 1.0]);
        assert_eq!(f(mtl::RGB10A2_UNORM, [0x400, 0x401, 0, 1]), [0.0, 1.0 / 1023.0, 0.0, 1.0 / 3.0]);
        assert_eq!(f(mtl::RGBA8_UNORM, [0x1ff, 0x80, 0x100, 0x37]), [1.0, 128.0 / 255.0, 0.0, 55.0 / 255.0]);
        assert_eq!(f(mtl::R16_UNORM, [0x1_ffff, 0, 0, 0])[0], 1.0);
        // SNORM: the low bits are a two's complement number; -128 is -1.0 too.
        assert_eq!(f(mtl::RGBA8_SNORM, [0xff, 0x7f, 0x80, 0x105]), [-1.0 / 127.0, 1.0, -1.0, 5.0 / 127.0]);
        assert_eq!(f(mtl::RG16_SNORM, [0x8001, 0x1_0001, 0, 0])[..2], [-1.0, 1.0 / 32767.0]);
        // 32-bit float channels keep the bits; other float formats the number.
        assert_eq!(uint_clear_floats(mtl::R32_FLOAT, [0x3f80_0000, 7, 0, u32::MAX]), [0x3f80_0000, 7, 0, u32::MAX]);
        assert_eq!(f(mtl::RGBA16_FLOAT, [2, 0, 0, 0])[0], 2.0);
    }

    /// The floats `uint_clear_floats` gives, written by `K_CLEAR_UAV` into
    /// normalized textures on the GPU: each texel holds each value's low bits.
    #[test]
    fn uint_clears_of_normalized_views_store_the_low_bits_on_the_gpu() {
        use crate::metal::format::mtl;
        let name = "uint_clears_of_normalized_views_store_the_low_bits_on_the_gpu";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let cases: [(u64, [u32; 4], [u8; 4]); 3] = [
            (mtl::RGB10A2_UNORM, [1023, 0x400 | 5, 512, 7], (1023u32 | 5 << 10 | 512 << 20 | 3 << 30).to_le_bytes()),
            (mtl::RGBA8_UNORM, [0x1ff, 0x80, 0x100, 0x37], [0xff, 0x80, 0, 0x37]),
            (mtl::RGBA8_SNORM, [0xff, 0x7f, 0x81, 0x105], [0xff, 0x7f, 0x81, 0x05]),
        ];
        for (format, values, want) in cases {
            let args = crate::metal::TextureArgs { kind: 2, format, width: 4, height: 4, usage: 1 | 2, ..Default::default() };
            let texture = m.texture(args).expect("texture");
            let mut s = Stream::default();
            // Mode 1: a 2D view written as floats.
            s.clear_uav(1, texture.handle, 0, 4 | (4 << 32), 1, uint_clear_floats(format, values));
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0, "a command buffer ended in an error");
            let mut texels = [0u8; 64];
            m.texture_region(texture.handle, false, (4, 4), texels.as_mut_ptr(), 16);
            for (i, t) in texels.chunks(4).enumerate() {
                assert_eq!(t, want, "format {format}, texel {i}");
            }
            m.release(texture.handle);
        }
    }

    /// Deferred clears flushed together share one render pass
    /// (`crate::clear_merge`): three colour targets in other formats and a
    /// depth-stencil target cleared depth-only make one pass, not four. On
    /// the GPU (under Wine with the bridge; else SKIPPED) each colour target
    /// holds its own clear value (the integer one the closest value to an
    /// out-of-range float), the depth its value, and the stencil what it
    /// held before. With `MACBOX_METAL_MERGE_CLEARS=0`, four passes.
    #[test]
    fn deferred_clears_of_one_size_share_one_render_pass() {
        use crate::metal::stream::Kind;
        use crate::resource::test_target;
        let name = "deferred_clears_of_one_size_share_one_render_pass";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        // DXGI R8G8B8A8_UNORM, R16G16B16A16_FLOAT, R8G8B8A8_UINT.
        let colours: [(u32, [f32; 4]); 3] = [
            (28, [0.0, 1.0, 51.0 / 255.0, 153.0 / 255.0]),
            (10, [1.5, -2.0, 0.5, 0.0]),
            (30, [300.0, 1.5, 0.5, 254.5]),
        ];
        let mut r = Recording::default();
        let mut targets = Vec::new();
        for (dxgi, color) in colours {
            let res = test_target(8, 8, dxgi, 1);
            let tex = crate::metal::texture::texture(res).expect("colour target");
            assert_ne!(tex.usage & 4, 0, "made to be rendered into");
            let a = Attachment { texture: tex.handle, ..Default::default() };
            r.pending_clears.push(PendingClear {
                resource: res,
                a,
                tex: tex.clone(),
                size: (8, 8),
                slice_count: 1,
                view_format: tex.format,
                depth: false,
                flags: 0,
                color,
                dval: 1.0,
                sval: 0,
            });
            targets.push(tex);
        }
        // DXGI D32_FLOAT_S8X24_UINT: depth 0.25 and stencil 0x5a first,
        // through its twin.
        let ds = test_target(8, 8, 20, 2);
        let dt = crate::metal::texture::texture(ds).expect("depth target");
        let twin = dt.depth_twin().expect("depth twin");
        let plane_view = |i: usize| {
            let p = &twin.planes[i];
            p.view((p.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("plane view").handle
        };
        let mut s = Stream::default();
        s.clear_uav(2, plane_view(0), 0, 8 | (8 << 32), 1, [0.25f32.to_bits(), 0, 0, 0]);
        s.clear_uav(2, plane_view(1), 0, 8 | (8 << 32), 1, [0x5a, 0, 0, 0]);
        s.barrier();
        assert!(dt.record_twin_sync(true, &mut s));
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        let a = Attachment { texture: dt.handle, ..Default::default() };
        r.pending_clears.push(PendingClear {
            resource: ds,
            a,
            tex: dt.clone(),
            size: (8, 8),
            slice_count: 1,
            view_format: dt.format,
            depth: true,
            flags: 1,
            color: [0.0; 4],
            dval: 0.75,
            sval: 0,
        });

        r.flush_pending_clears();
        let words = r.current.stream.words();
        let (mut passes, mut i) = (0, 0);
        while i < words.len() {
            passes += usize::from(words[i] & 0xffff == Kind::Pass as u64);
            i += (words[i] >> 16).max(1) as usize;
        }
        assert_eq!(passes, if crate::clear_merge::on() { 1 } else { 4 }, "render passes for four clears");
        run(m, r);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");

        assert_eq!(read_level(m, &targets[0], 0)[..4], [0, 255, 51, 153]);
        let half: Vec<u16> = read_level(m, &targets[1], 0)[..8].chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(half, [0x3e00, 0xc000, 0x3800, 0]);
        assert_eq!(read_level(m, &targets[2], 0)[..4], [255, 2, 0, 254]);

        let (depth_out, stencil_out) = (m.new_buffer(65536).expect("depth"), m.new_buffer(65536).expect("stencil"));
        let mut s = Stream::default();
        assert!(dt.record_twin_sync(false, &mut s));
        s.barrier();
        s.download(twin.planes[0].handle, 0, 0, [0; 3], [8, 8, 1], depth_out.handle, 0, 256, 256 * 8);
        s.download(twin.planes[1].handle, 0, 0, [0; 3], [8, 8, 1], stencil_out.handle, 0, 256, 256 * 8);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        // SAFETY: the GPU is done; each buffer holds 8 rows of 256 bytes.
        let (depth, stencil) = unsafe {
            (
                std::slice::from_raw_parts(depth_out.cpu as *const u8, 256 * 8).to_vec(),
                std::slice::from_raw_parts(stencil_out.cpu as *const u8, 256 * 8).to_vec(),
            )
        };
        for row in [0usize, 7] {
            let d = f32::from_le_bytes(depth[row * 256..row * 256 + 4].try_into().unwrap());
            assert_eq!(d, 0.75, "depth, row {row}");
            assert_eq!(stencil[row * 256], 0x5a, "stencil kept, row {row}");
        }
        m.release(depth_out.handle);
        m.release(stencil_out.handle);
    }

    /// A depth-stencil texture's stencil plane is copied from a buffer and
    /// back, a byte a texel, with the texture's depth and the bytes between
    /// rows left alone; and what a shader wrote into the stencil through an
    /// unordered view (kept in a twin) is what a copy then reads. Copies of
    /// the plane with other footprints are refused.
    #[test]
    fn the_stencil_plane_copies_to_and_from_a_footprint() {
        use crate::resource::{PlacedFootprint, test_buffer, test_target};
        let name = "the_stencil_plane_copies_to_and_from_a_footprint";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const PITCH: usize = 256;
        // DXGI D32_FLOAT_S8X24_UINT.
        let ds = test_target(64, 64, 20, 2);
        let tex = crate::metal::texture::texture(ds).expect("depth target");
        let [from, to] = [0, 1].map(|_| test_buffer(1 << 16));
        // SAFETY: each buffer's whole memory, touched with the GPU idle.
        let bytes = |b: This| unsafe { std::slice::from_raw_parts_mut(buffer_bytes(b).expect("memory").0, PITCH * 64) };
        let pattern = |x: usize, y: usize| (x * 7 + y * 13) as u8;
        for (i, b) in bytes(from).iter_mut().enumerate() {
            let (x, y) = (i % PITCH, i / PITCH);
            *b = if x < 64 { pattern(x, y) } else { 0xee };
        }
        let buffer = |resource, format| super::super::CopyLocation {
            resource,
            kind: 1,
            footprint: PlacedFootprint { offset: 0, format, width: 64, height: 64, depth: 1, row_pitch: PITCH as u32 },
        };
        // Subresource 1 of one level and slice: the stencil plane.
        let plane = || super::super::CopyLocation {
            resource: ds,
            kind: 0,
            footprint: PlacedFootprint { offset: 1, format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 },
        };
        // DXGI R8_UINT.
        const BYTE: u32 = 62;
        let errors = m.errors();
        // As `run`, with the copies through the CPU a submission makes for
        // memory the GPU has not.
        let submit = |mut r: Recording| {
            r.close();
            for segment in &r.done {
                segment.expand_rects();
                let serial = m.submit_words(segment.stream.words()).expect("the stream decodes");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
                segment.finish_downloads();
            }
        };
        for wrapped in [false, true] {
            for at in [from, to].map(|b| bytes(b).as_ptr() as usize) {
                if wrapped {
                    crate::metal::memory::wrap(at, 1 << 16);
                } else {
                    crate::metal::memory::unwrap(at, 1 << 16);
                }
            }
            bytes(to).fill(0x55);
            let mut r = Recording::default();
            assert!(!r.copy_region(&plane(), [0; 3], &buffer(from, 28), None), "4 bytes a texel");
            assert!(!r.copy_region(&buffer(to, 28), [0; 3], &plane(), None), "4 bytes a texel");
            // Depth 0.75 and stencil 0x11 first.
            let a = Attachment { texture: tex.handle, load: 1, ..Default::default() };
            r.use_depth_twin(&tex, crate::metal::texture::DEPTH, true);
            r.current.stream.pass(&[], Some((a, 0.75)), Some((a, 0x11)), (64, 64), 1, 1);
            r.current.stream.end_pass();
            assert!(r.copy_region(&plane(), [0; 3], &buffer(from, BYTE), None), "an upload");
            assert!(r.copy_region(&buffer(to, BYTE), [0; 3], &plane(), None), "a download");
            assert_eq!((r.current.buffer_uploads.len(), r.current.buffer_downloads.len()), if wrapped { (0, 0) } else { (1, 1) });
            submit(r);
            let wrong = |want: &dyn Fn(usize, usize) -> u8| {
                let got = bytes(to);
                // The CPU's copy writes what lies between the rows too, as
                // for every texture.
                let columns = if wrapped { PITCH } else { 64 };
                (0..columns * 64)
                    .map(|i| (i % columns, i / columns))
                    .find(|&(x, y)| got[y * PITCH + x] != if x < 64 { want(x, y) } else { 0x55 })
            };
            assert_eq!(wrong(&pattern), None, "the first wrong byte after a copy in and out");
            assert!(read_slice(m, &tex, 0).iter().all(|&d| d == 0.75f32.to_bits()), "the depth plane");

            // Through the twin: a shader's write, then the copy; and back.
            let twin = tex.depth_twin().expect("depth twin");
            let p = &twin.planes[1];
            let view = p.view((p.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("plane view").handle;
            let mut r = Recording::default();
            r.use_depth_twin(&tex, crate::metal::texture::TWIN, true);
            r.current.stream.clear_uav(2, view, 0, 64 | (64 << 32), 1, [0x5a, 0, 0, 0]);
            assert!(r.copy_region(&buffer(to, BYTE), [0; 3], &plane(), None), "a download after the twin");
            submit(r);
            assert_eq!(wrong(&|_, _| 0x5a), None, "the first wrong byte after a write to the twin");
            let mut r = Recording::default();
            assert!(r.copy_region(&plane(), [0; 3], &buffer(from, BYTE), None), "an upload before the twin");
            r.use_depth_twin(&tex, crate::metal::texture::TWIN, false);
            let out = m.new_buffer(PITCH * 64).expect("buffer");
            r.current.stream.barrier();
            r.current.stream.download(p.handle, 0, 0, [0; 3], [64, 64, 1], out.handle, 0, PITCH as u64, (PITCH * 64) as u64);
            submit(r);
            // SAFETY: the GPU is done with the buffer.
            let twin_bytes = unsafe { std::slice::from_raw_parts(out.cpu as *const u8, PITCH * 64) };
            let bad = (0..64 * 64).map(|i| (i % 64, i / 64)).find(|&(x, y)| twin_bytes[y * PITCH + x] != pattern(x, y));
            assert_eq!(bad, None, "the twin's first wrong byte after an upload");
            m.release(out.handle);
            assert_eq!(m.errors(), errors, "a command buffer ended in an error");
        }
        [from, to].into_iter().for_each(|b| crate::metal::memory::unwrap(bytes(b).as_ptr() as usize, 0));
    }

    /// Room for the rectangles of every record of an indirect list.
    #[test]
    fn each_record_of_an_indirect_rectangle_list_has_room_for_the_smallest_buffer() {
        assert_eq!(rects_a_record([(8, 4), (16, 3)].into_iter(), 2), Some(3));
        // 64 MiB / (6 vertices * 32 bytes * 64 records).
        assert_eq!(rects_a_record([(32, 100_000)].into_iter(), 64), Some(5461));
        assert_eq!(rects_a_record([(8, 0)].into_iter(), 2), None);
        assert_eq!(rects_a_record([(2048, 9)].into_iter(), 1 << 20), None);
    }

    /// Each reason has a counter of its own, shown once it counts.
    #[test]
    fn indirect_drops_are_counted_by_reason() {
        for (i, r) in IndirectDrop::ALL.into_iter().enumerate() {
            assert_eq!(r as usize, i, "{r:?}");
        }
        let name = "indirect_drops_are_counted_by_reason";
        let Some((_, list)) = TestList::new(name) else { return };
        let count = || INDIRECT_DROPS[IndirectDrop::Signature as usize].load(Ordering::Relaxed);
        let (before, dropped_before) = (count(), dropped()[0]);
        let null = std::ptr::null();
        execute_indirect(list.list, null, 1, null, 0, null, 0);
        assert!(count() > before && dropped()[0] > dropped_before);
        assert!(dropped_indirect().starts_with("Signature="), "{}", dropped_indirect());
    }

    /// A list and its allocator for a test, let go with it; `None` where
    /// lists do not record for Metal.
    struct TestList {
        list: This,
        allocator: This,
    }

    impl TestList {
        fn new(test: &str) -> Option<(&'static crate::metal::Metal, TestList)> {
            let m = crate::metal::metal().filter(|_| super::super::metal_lists());
            let Some(m) = m else {
                println!("SKIPPED {test}: lists do not record for Metal (MACBOX_GPU=metal)");
                return None;
            };
            let null = std::ptr::null();
            let (mut allocator, mut list) = (null, null);
            assert_eq!(super::super::create_allocator(null, 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), crate::object::S_OK);
            assert_eq!(super::super::create_list(null, 0, 0, allocator, null, &super::super::LIST_IIDS[1], &mut list), crate::object::S_OK);
            Some((m, TestList { list, allocator }))
        }

        /// Runs what the list recorded so far and waits for it.
        fn run(&self, m: &crate::metal::Metal) {
            let errors = m.errors();
            // SAFETY: the list made above.
            let recorded = unsafe { &*self.list.cast::<List>() }.metal.lock().unwrap().take();
            run(m, recorded.expect("something recorded"));
            assert_eq!(m.errors(), errors, "a command buffer ended in an error");
        }
    }

    impl Drop for TestList {
        fn drop(&mut self) {
            for o in [self.list, self.allocator] {
                crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
            }
        }
    }

    /// Every kind of draw and dispatch counts in its list, and the list's
    /// close and reset add them up.
    #[test]
    fn draws_count_in_their_list_until_it_closes() {
        let Some((_, list)) = TestList::new("draws_count_in_their_list_until_it_closes") else { return };
        let (list, null) = (list.list, std::ptr::null());
        let own = || {
            let c = super::super::counts(list);
            (c.draws.load(Ordering::Relaxed), c.dispatches.load(Ordering::Relaxed))
        };
        let record = || {
            draw(list, 3, 1, 0, 0);
            draw_indexed(list, 3, 1, 0, 0, 0);
            dispatch_mesh(list, 1, 1, 1);
            execute_indirect(list, null, 1, null, 0, null, 0);
            dispatch(list, 1, 1, 1);
            dispatch_x(list, 1, 1, 1, 0);
            assert_eq!(own(), (4, 2));
        };
        record();
        close(list);
        assert_eq!(own(), (0, 0));
        record();
        reset(list, null, null);
        assert_eq!(own(), (0, 0));
    }

    /// The 4-byte texels of one slice of `tex`'s level 0.
    fn read_slice(m: &crate::metal::Metal, tex: &MetalTexture, slice: u32) -> Vec<u32> {
        let (w, h) = (tex.width, tex.height);
        let (row, image) = (u64::from(w) * 4, u64::from(w * h) * 4);
        let out = m.new_buffer(1 << 16).expect("buffer");
        let mut s = Stream::default();
        s.download(tex.handle, 0, slice, [0; 3], [w, h, 1], out.handle, 0, row, image);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        // SAFETY: the GPU is done; the buffer holds the slice.
        let texels = unsafe { std::slice::from_raw_parts(out.cpu as *const u32, (w * h) as usize) }.to_vec();
        m.release(out.handle);
        texels
    }

    /// An unordered view with no description is of every slice of the
    /// texture's first level, so clearing it clears them all.
    #[test]
    fn a_clear_of_a_view_without_a_description_clears_every_slice() {
        let name = "a_clear_of_a_view_without_a_description_clears_every_slice";
        let Some((m, list)) = TestList::new(name) else { return };
        // DXGI R32_UINT, four slices, unordered access.
        let res = crate::resource::test_texture_flagged(8, 8, 42, 1, 4, 1, 4);
        let tex = crate::metal::texture::texture(res).expect("texture");
        let null = std::ptr::null();
        let slot = [0u64; 16];
        let at = slot.as_ptr() as u64;
        crate::descriptor::create_uav(null, res, null, null.cast(), at);
        let clear = |value: u32| clear_unordered_uint(list.list, 0, at, res, &[value, 0, 0, 0], 0, null.cast());
        clear(7);
        list.run(m);
        for slice in 0..4 {
            assert_eq!(read_slice(m, &tex, slice), [7; 64], "slice {slice}");
        }
        // A described view still clears only the slices it names: level 0,
        // slices 1 and 2.
        let mut desc = [0u32; 10];
        (desc[0], desc[1], desc[3], desc[4]) = (42, 5, 1, 2);
        crate::descriptor::create_uav(null, res, null, &desc, at);
        clear(9);
        list.run(m);
        for (slice, want) in [(0, 7), (1, 9), (2, 9), (3, 7)] {
            assert_eq!(read_slice(m, &tex, slice), [want; 64], "slice {slice}");
        }
    }

    /// A clear of a whole target reaches all of it also when the next pass
    /// is smaller, its other target being smaller: such a pass clears only
    /// what it covers, so the clear gets a pass of its own.
    #[test]
    fn a_clear_before_a_pass_smaller_than_its_target_clears_all_of_it() {
        let name = "a_clear_before_a_pass_smaller_than_its_target_clears_all_of_it";
        let Some((m, list)) = TestList::new(name) else { return };
        let null = std::ptr::null();
        for (colour_side, depth_side) in [(64u32, 32u32), (32, 64), (64, 64)] {
            // DXGI R8G8B8A8_UNORM and D32_FLOAT_S8X24_UINT.
            let colour = crate::resource::test_target(u64::from(colour_side), colour_side, 28, 1);
            let depth = crate::resource::test_target(u64::from(depth_side), depth_side, 20, 2);
            let slots = [[0u64; 16]; 2];
            let [rtv, dsv] = [0, 1].map(|i| slots[i].as_ptr() as u64);
            crate::descriptor::create_rtv(null, colour, null.cast(), rtv);
            crate::descriptor::create_dsv(null, depth, null.cast(), dsv);
            clear_rtv(list.list, rtv, &[1.0, 0.0, 0.0, 1.0], 0, null.cast());
            clear_dsv(list.list, dsv, 3, 0.75, 0x5a, 0, null.cast());
            with_state(list.list, |r| {
                r.colors = vec![crate::descriptor::rtv_record(rtv)];
                r.depth = crate::descriptor::dsv_record(dsv);
                assert!(r.pass(), "a pass on both targets");
                r.end_pass();
                assert!(r.pending_clears.is_empty());
            });
            list.run(m);
            for (res, side, want, what) in [(colour, colour_side, 0xff00_00ff, "colour"), (depth, depth_side, 0.75f32.to_bits(), "depth")] {
                let tex = crate::metal::texture::texture(res).expect("target");
                let texels = read_slice(m, &tex, 0);
                let wrong = texels.iter().position(|&t| t != want).map(|i| (i as u32 % side, i as u32 / side));
                assert_eq!(wrong, None, "{what} of {side} beside {colour_side} and {depth_side}: the first texel not cleared");
            }
        }
    }

    /// Queries resolved at an offset near `u64::MAX` write nothing (the sum
    /// came out just below the buffer); those that fit are written.
    #[test]
    fn queries_resolved_past_64_bits_write_nothing() {
        let name = "queries_resolved_past_64_bits_write_nothing";
        let Some((_, list)) = TestList::new(name) else { return };
        let null = std::ptr::null();
        let buffer = test_buffer(64);
        let (at, _) = buffer_bytes(buffer).expect("its memory");
        // Three occlusion results each: the first sums pass 2^64 at once, the second at the last result.
        for offset in [u64::MAX - 8, u64::MAX - at as u64 - 20, 48] {
            resolve_queries(list.list, null, 0, 0, 3, buffer, offset);
        }
        with_state(list.list, |r| {
            let written: Vec<u64> = r.current.after.iter().map(|w| w.0).collect();
            assert_eq!(written, [48, 56].map(|o| at as u64 + o), "only the two that fit");
        });
    }

    /// `MACBOX_TEXTURE_BACK` `linear`: a clear of a linear target is in its
    /// title memory once the list has run; without the word it stays out.
    #[test]
    fn a_linear_target_lands_in_title_memory_in_linear_mode() {
        let name = "a_linear_target_lands_in_title_memory_in_linear_mode";
        let Some((m, list)) = TestList::new(name) else { return };
        let null = std::ptr::null();
        let forced = crate::texback::ForcedMapped::new(false);
        for linear in [false, true] {
            forced.set_linear(linear);
            let target = crate::resource::test_target(64, 64, 28, 1);
            let (_, at, size) = crate::resource::title_texture(target).expect("its memory");
            // SAFETY: the target's title memory.
            unsafe { std::ptr::write_bytes(at as *mut u8, 0xcd, size) };
            let slot = [0u64; 16];
            crate::descriptor::create_rtv(null, target, null.cast(), slot.as_ptr() as u64);
            clear_rtv(list.list, slot.as_ptr() as u64, &[1.0, 0.0, 0.0, 1.0], 0, null.cast());
            // SAFETY: the list made above.
            let recorded = unsafe { &*list.list.cast::<List>() }.metal.lock().unwrap().take();
            let mut r = recorded.expect("something recorded");
            r.close();
            for segment in &r.done {
                let serial = m.submit_words(segment.stream.words()).expect("the stream decodes");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
                crate::texback::land_all_metal(&segment.texbacks);
            }
            // SAFETY: as above; its rows of 64 texels follow each other.
            let texels = unsafe { std::slice::from_raw_parts(at as *const u32, 64 * 64) };
            let want = if linear { 0xff00_00ff } else { 0xcdcd_cdcd };
            assert_eq!(texels.iter().position(|&t| t != want), None, "linear: {linear}");
        }
        assert_eq!(m.errors(), 0);
    }

    /// A pass has its targets' sample count, or none if they differ.
    #[test]
    fn a_pass_takes_the_sample_count_its_targets_share() {
        let common = |counts: &[u32]| common_samples(counts.iter().copied());
        assert_eq!(common(&[]), Some(1), "no target");
        assert_eq!(common(&[0, 1]), Some(1), "0 is 1");
        assert_eq!(common(&[4, 4, 4]), Some(4));
        assert_eq!(common(&[4, 1]), None);
        assert_eq!(common(&[1, 4]), None);
        let pass = |colors: &[u32], depth, uses_depth| pass_samples(colors, depth, || uses_depth);
        assert_eq!(pass(&[4], Some(4), true), Some((4, true)));
        assert_eq!(pass(&[], Some(4), true), Some((4, true)), "depth alone");
        assert_eq!(pass(&[1], Some(4), false), Some((1, false)), "a depth target the pipeline does not use");
        assert_eq!(pass(&[4], Some(1), false), Some((4, false)));
        assert_eq!(pass(&[1], Some(4), true), None);
        assert_eq!(pass(&[4, 1], Some(4), false), None, "colour targets that differ");
    }

    /// Multisampled targets cleared and drawn to through a list: the clear
    /// pass and the draw pass carry 4 samples, the GPU runs them without an
    /// error (given 1 it failed the command buffer), and the resolve holds
    /// the clear's colour. A pass on a 4x colour and a 1x depth target is
    /// refused and leaves both their clears pending.
    #[test]
    fn multisampled_targets_clear_and_resolve_with_their_own_sample_count() {
        use crate::metal::stream::Kind;
        let name = "multisampled_targets_clear_and_resolve_with_their_own_sample_count";
        let Some((m, list)) = TestList::new(name) else { return };
        let null = std::ptr::null();
        // DXGI R8G8B8A8_UNORM, D32_FLOAT_S8X24_UINT.
        let colour = crate::resource::test_texture_sampled(32, 32, 28, 1, 1, 1, 1, 4);
        let depth = crate::resource::test_texture_sampled(32, 32, 20, 1, 1, 1, 2, 4);
        let single = crate::resource::test_target(32, 32, 20, 2);
        let resolved = crate::resource::test_target(32, 32, 28, 1);
        let slots = [[0u64; 16]; 3];
        let [rtv, dsv, single_dsv] = [0, 1, 2].map(|i| slots[i].as_ptr() as u64);
        crate::descriptor::create_rtv(null, colour, null.cast(), rtv);
        crate::descriptor::create_dsv(null, depth, null.cast(), dsv);
        crate::descriptor::create_dsv(null, single, null.cast(), single_dsv);
        // The sample counts of the passes recorded, in order.
        let samples = |r: &Recording| {
            let words = r.current.stream.words();
            let (mut out, mut i) = (Vec::new(), 0);
            while i < words.len() {
                if words[i] & 0xffff == Kind::Pass as u64 {
                    out.push(words[i + 51]);
                }
                i += (words[i] >> 16).max(1) as usize;
            }
            out
        };
        for joined in [false, true] {
            clear_rtv(list.list, rtv, &[0.0, 1.0, 51.0 / 255.0, 1.0], 0, null.cast());
            clear_dsv(list.list, dsv, 3, 0.75, 0x5a, 0, null.cast());
            with_state(list.list, |r| {
                if !joined {
                    r.flush_pending_clears();
                    assert_eq!(samples(r), [4, 4], "each clear's own pass");
                }
                r.colors = vec![crate::descriptor::rtv_record(rtv)];
                r.depth = crate::descriptor::dsv_record(dsv);
                assert!(r.pass(), "a pass on both targets");
                r.end_pass();
                assert_eq!(samples(r).last(), Some(&4), "the draw pass");
                assert!(r.resolve_subresource(resolved, 0, colour, 0, 28));
            });
            list.run(m);
            let tex = crate::metal::texture::texture(resolved).expect("resolve target");
            assert_eq!(read_slice(m, &tex, 0), [0xff33_ff00; 32 * 32], "joined {joined}");
        }
        clear_rtv(list.list, rtv, &[1.0; 4], 0, null.cast());
        clear_dsv(list.list, single_dsv, 3, 0.5, 0, 0, null.cast());
        with_state(list.list, |r| {
            r.colors = vec![crate::descriptor::rtv_record(rtv)];
            r.depth = crate::descriptor::dsv_record(single_dsv);
            assert!(!r.pass(), "4 samples beside 1");
            assert!(r.pass.is_none());
            assert_eq!(r.pending_clears.len(), 2, "the clears wait for a pass that can run");
            // A pipeline made without depth draws without that target, all
            // its draws in one pass.
            let before = samples(r).len();
            for _ in 0..3 {
                assert!(r.pass_for(|_| false), "a pass without the depth target");
            }
            let passes = samples(r);
            assert_eq!(passes.len() - before, 2, "the depth clear's and the draws'");
            assert_eq!(passes.last(), Some(&4));
            assert!(!r.pass_for(|_| true), "a draw that uses it does not take that pass");
            assert!(r.pass.is_none());
        });
        list.run(m);
        let tex = crate::metal::texture::texture(colour).expect("colour target");
        assert_eq!(tex.samples, 4);
    }

    /// The rectangles a clear covers: cut to the level, empty ones left
    /// out, and all of it for none or one around everything.
    #[test]
    fn the_rectangles_of_a_clear_are_cut_to_the_level() {
        let rects = |r: &[[i32; 4]]| {
            let r: Vec<_> = r.iter().map(|&[left, top, right, bottom]| super::super::Rect { left, top, right, bottom }).collect();
            partial_rects(&r, (64, 32))
        };
        assert_eq!(rects(&[]), None);
        assert_eq!(rects(&[[0, 0, 64, 32]]), None);
        assert_eq!(rects(&[[1, 1, 2, 2], [-5, -5, 99, 99]]), None);
        assert_eq!(rects(&[[3, 4, 10, 9], [-8, 30, 2, 40]]), Some(vec![[3, 4, 7, 5], [0, 30, 2, 2]]));
        // Empty, inverted and outside on each side: nothing.
        let nothing = [[5, 5, 5, 9], [9, 9, 3, 12], [64, 0, 70, 9], [0, 32, 9, 40], [-9, 0, 0, 9], [0, i32::MIN, 9, 0]];
        assert_eq!(rects(&nothing), Some(vec![]));
        assert_eq!(rects(&[nothing[0], [0, 0, 1, 1]]), Some(vec![[0, 0, 1, 1]]));
    }

    /// Several rectangles for the clears below, two of them past the edges
    /// of a 48x32 target and three that hold no texel of it.
    const PARTS: [[i32; 4]; 7] =
        [[2, 3, 10, 9], [20, 1, 31, 30], [40, 20, 100, 200], [-5, -5, 1, 1], [5, 5, 5, 9], [30, 9, 3, 12], [48, 0, 60, 9]];

    fn in_parts(rects: &[[i32; 4]], x: usize, y: usize) -> bool {
        let (x, y) = (x as i32, y as i32);
        rects.iter().any(|r| (r[0]..r[2]).contains(&x) && (r[1]..r[3]).contains(&y))
    }

    fn clear_parts(list: This, rtv: u64, color: [f32; 4], rects: &[[i32; 4]]) {
        clear_rtv(list, rtv, &color, rects.len() as u32, rects.as_ptr().cast());
    }

    fn clear_depth_parts(list: This, dsv: u64, flags: u32, depth: f32, stencil: u8, rects: &[[i32; 4]]) {
        clear_dsv(list, dsv, flags, depth, stencil, rects.len() as u32, rects.as_ptr().cast());
    }

    /// The first texel of `tex`'s level and slice that is not what `want`
    /// gives for its place, as (x, y, texel). The stencil plane with `stencil`.
    fn first_wrong<const N: usize>(
        m: &crate::metal::Metal,
        tex: &MetalTexture,
        (level, slice, stencil): (u32, u32, bool),
        want: impl Fn(usize, usize) -> [u8; N],
    ) -> Option<(usize, usize, [u8; N])> {
        const ROW: usize = 512;
        let [w, h] = [tex.width, tex.height].map(|side| (side >> level).max(1));
        let out = m.new_buffer(1 << 16).expect("buffer");
        let mut s = Stream::default();
        s.download(tex.handle, level, slice, [0; 3], [w, h, 1], out.handle, 0, ROW as u64, (ROW * h as usize) as u64);
        if stencil {
            s.stencil_plane();
        }
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        // SAFETY: the GPU is done; the buffer holds the rows.
        let bytes = unsafe { std::slice::from_raw_parts(out.cpu as *const u8, ROW * h as usize) }.to_vec();
        m.release(out.handle);
        (0..(w * h) as usize).map(|i| (i % w as usize, i / w as usize)).find_map(|(x, y)| {
            let got: [u8; N] = bytes[y * ROW + x * N..][..N].try_into().unwrap();
            (got != want(x, y)).then_some((x, y, got))
        })
    }

    /// The commands a list recorded so far, by kind.
    fn kinds(r: &Recording) -> Vec<u64> {
        let words = r.current.stream.words();
        let (mut out, mut i) = (Vec::new(), 0);
        while i < words.len() {
            out.push(words[i] & 0xffff);
            i += (words[i] >> 16 & 0xffff).max(1) as usize;
        }
        out
    }

    /// A clear of rectangles clears only them also in targets no compute
    /// clear can write, which it cleared whole: an sRGB one, a 16-bit one,
    /// one of 4 samples (every sample: read through a resolve); and the
    /// same draw in integer targets. All the rectangles are one command.
    #[test]
    fn clears_of_rectangles_keep_the_rest_of_targets_shaders_cannot_write() {
        use crate::metal::stream::Kind;
        let name = "clears_of_rectangles_keep_the_rest_of_targets_shaders_cannot_write";
        let Some((m, list)) = TestList::new(name) else { return };
        let null = std::ptr::null();
        let slot = [0u64; 16];
        let rtv = slot.as_ptr() as u64;
        let target = |format, samples| {
            let res = crate::resource::test_texture_sampled(48, 32, format, 1, 1, 1, 1, samples);
            crate::descriptor::create_rtv(null, res, null.cast(), rtv);
            (res, crate::metal::texture::texture(res).expect("target"))
        };
        let recorded = |m, want: &[Kind]| {
            with_state(list.list, |r| {
                r.flush_pending_clears();
                assert_eq!(kinds(r), want.iter().map(|&k| k as u64).collect::<Vec<_>>());
            });
            list.run(m);
        };
        let whole_then_parts = [Kind::Pass, Kind::EndPass, Kind::ClearRect];

        // DXGI R8G8B8A8_UNORM_SRGB: 0.2158605 is stored as 128.
        let (_, tex) = target(29, 1);
        clear_rtv(list.list, rtv, &[0.0, 0.0, 1.0, 1.0], 0, null.cast());
        clear_parts(list.list, rtv, [1.0, 0.215_860_5, 0.0, 0.2], &PARTS);
        recorded(m, &whole_then_parts);
        let want = |x, y| if in_parts(&PARTS, x, y) { [255, 128, 0, 51] } else { [0, 0, 255, 255] };
        assert_eq!(first_wrong(m, &tex, (0, 0, false), want), None, "sRGB");

        // DXGI B5G6R5_UNORM.
        let (_, tex) = target(85, 1);
        clear_rtv(list.list, rtv, &[0.0, 0.0, 1.0, 1.0], 0, null.cast());
        clear_parts(list.list, rtv, [1.0, 0.0, 0.0, 1.0], &PARTS);
        recorded(m, &whole_then_parts);
        let want = |x, y| if in_parts(&PARTS, x, y) { 0xf800u16 } else { 0x001f }.to_le_bytes();
        assert_eq!(first_wrong(m, &tex, (0, 0, false), want), None, "B5G6R5");

        // 4 samples, R8G8B8A8_UNORM.
        let (res, _) = target(28, 4);
        clear_rtv(list.list, rtv, &[0.0, 0.0, 1.0, 1.0], 0, null.cast());
        clear_parts(list.list, rtv, [1.0, 0.0, 0.0, 0.2], &PARTS);
        recorded(m, &whole_then_parts);
        let resolved = crate::resource::test_target(48, 32, 28, 1);
        with_state(list.list, |r| assert!(r.resolve_subresource(resolved, 0, res, 0, 28)));
        list.run(m);
        let tex = crate::metal::texture::texture(resolved).expect("resolve target");
        let want = |x, y| if in_parts(&PARTS, x, y) { [255, 0, 0, 51] } else { [0, 0, 255, 255] };
        assert_eq!(first_wrong(m, &tex, (0, 0, false), want), None, "4 samples");

        // Integers of 4 samples go the same way (Metal resolves none to
        // read them back): the command runs without an error.
        target(30, 4);
        clear_parts(list.list, rtv, [300.0, 1.5, -1.0, 7.0], &PARTS);
        with_state(list.list, |r| {
            let words = r.current.stream.words();
            assert_eq!((words[0] & 0xffff, words[1]), (Kind::ClearRect as u64, 1), "as unsigned integers");
            assert_eq!(words[5..7], [255 | 2 << 32, 7 << 32], "the closest value in each channel");
        });
        list.run(m);

        // DXGI R8G8B8A8_UINT, R16G16_SINT, R32_UINT and R10G10B10A2_UINT,
        // drawn although a compute clear could write them.
        let cases: [(u32, [f32; 4], [u8; 4]); 4] = [
            (30, [300.0, 1.5, -1.0, 7.0], [255, 2, 0, 7]),
            (38, [-2.0, 40000.0, 0.0, 0.0], [0xfe, 0xff, 0xff, 0x7f]),
            (42, [f32::INFINITY, 0.0, 0.0, 0.0], [0xff; 4]),
            (25, [2000.0, 5.0, 0.0, 2.0], (1023u32 | 5 << 10 | 2 << 30).to_le_bytes()),
        ];
        for (format, color, texel) in cases {
            let (_, tex) = target(format, 1);
            clear_rtv(list.list, rtv, &[0.0; 4], 0, null.cast());
            with_state(list.list, |r| {
                let kind = channel_kind(tex.format);
                assert_ne!(kind, 0);
                let a = Attachment { texture: tex.handle, ..Default::default() };
                let what = RectClear::Color { kind, words: clear_words(tex.format, kind, color) };
                r.clear_rects(tex.clone(), a, 1, what, &[[2, 3, 8, 6], [40, 20, 8, 12]]);
            });
            list.run(m);
            let parts = [[2, 3, 10, 9], [40, 20, 48, 32]];
            let want = |x, y| if in_parts(&parts, x, y) { texel } else { [0; 4] };
            assert_eq!(first_wrong(m, &tex, (0, 0, false), want), None, "DXGI format {format}");
        }
    }

    /// A clear of rectangles through a view of one level and some slices
    /// leaves the other levels and slices alone, for colour and depth.
    #[test]
    fn clears_of_rectangles_reach_only_the_levels_and_slices_of_their_view() {
        let name = "clears_of_rectangles_reach_only_the_levels_and_slices_of_their_view";
        let Some((m, list)) = TestList::new(name) else { return };
        let null = std::ptr::null();
        let slot = [0u64; 16];
        let view = slot.as_ptr() as u64;
        // DXGI R8G8B8A8_UNORM_SRGB and D32_FLOAT_S8X24_UINT, three slices
        // and levels.
        for (format, depth) in [(29u32, false), (20, true)] {
            let res = crate::resource::test_texture_flagged(64, 64, format, 1, 3, 3, if depth { 2 } else { 1 });
            let tex = crate::metal::texture::texture(res).expect("target");
            // A view of a 2D array's level, first slice and slices.
            let look_at = |level: u32, first: u32, count: u32| {
                if depth {
                    crate::descriptor::create_dsv(null, res, &[format, 4, 0, level, first, count], view);
                } else {
                    crate::descriptor::create_rtv(null, res, &[format, 5, level, first, count, 0], view);
                }
            };
            for level in 0..3 {
                look_at(level, 0, 3);
                if depth {
                    clear_dsv(list.list, view, 3, 0.25, 1, 0, null.cast());
                } else {
                    clear_rtv(list.list, view, &[0.0, 0.0, 0.0, 1.0], 0, null.cast());
                }
            }
            let parts = [[4, 5, 9, 11], [10, 0, 200, 3]];
            for (level, first, count) in [(1, 1, 1), (0, 1, 2)] {
                look_at(level, first, count);
                if depth {
                    clear_depth_parts(list.list, view, 3, 0.75, 2, &parts);
                } else {
                    clear_parts(list.list, view, [1.0, 0.0, 0.0, 1.0], &parts);
                }
            }
            list.run(m);
            let (old, new) = if depth {
                (0.25f32.to_le_bytes(), 0.75f32.to_le_bytes())
            } else {
                ([0, 0, 0, 255], [255, 0, 0, 255])
            };
            for (level, slice) in (0..3).flat_map(|l| (0..3).map(move |s| (l, s))) {
                let touched = [(1, 1), (0, 1), (0, 2)].contains(&(level, slice));
                let cleared = |x, y| touched && in_parts(&parts, x, y);
                let want = |x, y| if cleared(x, y) { new } else { old };
                assert_eq!(first_wrong(m, &tex, (level, slice, false), want), None, "depth {depth}, level {level}, slice {slice}");
                if depth {
                    let want = |x, y| [if cleared(x, y) { 2 } else { 1 }];
                    assert_eq!(first_wrong(m, &tex, (level, slice, true), want), None, "stencil, level {level}, slice {slice}");
                }
            }
        }
    }

    /// A tile of a depth target (a shadow atlas's) is cleared alone: its
    /// depth with the stencil kept, its stencil with the depth kept, or
    /// both; also after a shader wrote the twin, whose values the rest then
    /// keeps, and back into the twin.
    #[test]
    fn clears_of_depth_tiles_keep_the_rest_and_the_other_plane() {
        use crate::metal::stream::Kind;
        use crate::metal::texture::TWIN;
        let name = "clears_of_depth_tiles_keep_the_rest_and_the_other_plane";
        let Some((m, list)) = TestList::new(name) else { return };
        let null = std::ptr::null();
        let slot = [0u64; 16];
        let dsv = slot.as_ptr() as u64;
        let (tile, other, both) = ([[0, 0, 16, 16], [16, 16, 24, 32]], [[32, 0, 48, 16]], [[8, 24, 12, 99]]);

        // DXGI D32_FLOAT_S8X24_UINT.
        let res = crate::resource::test_target(48, 32, 20, 2);
        let tex = crate::metal::texture::texture(res).expect("depth target");
        crate::descriptor::create_dsv(null, res, null.cast(), dsv);
        clear_dsv(list.list, dsv, 3, 0.25, 0x11, 0, null.cast());
        clear_depth_parts(list.list, dsv, 1, 0.1, 0x99, &tile);
        clear_depth_parts(list.list, dsv, 2, 0.9, 0x5a, &other);
        clear_depth_parts(list.list, dsv, 3, 1.0, 0xff, &both);
        with_state(list.list, |r| {
            let want = [Kind::Pass, Kind::EndPass, Kind::ClearRect, Kind::ClearRect, Kind::ClearRect];
            assert_eq!(kinds(r), want.map(|k| k as u64), "one command a clear");
        });
        list.run(m);
        let depth = |x, y| match (in_parts(&tile, x, y), in_parts(&both, x, y)) {
            (true, _) => 0.1f32,
            (_, true) => 1.0,
            _ => 0.25,
        };
        let stencil = |x, y| match (in_parts(&other, x, y), in_parts(&both, x, y)) {
            (true, _) => 0x5a,
            (_, true) => 0xff,
            _ => 0x11,
        };
        assert_eq!(first_wrong(m, &tex, (0, 0, false), |x, y| depth(x, y).to_le_bytes()), None, "the depth");
        assert_eq!(first_wrong(m, &tex, (0, 0, true), |x, y| [stencil(x, y)]), None, "the stencil");

        // Through the twin and back.
        let twin = tex.depth_twin().expect("depth twin");
        let plane = &twin.planes[0];
        let written = plane.view((plane.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("plane view").handle;
        with_state(list.list, |r| {
            r.use_depth_twin(&tex, TWIN, true);
            r.current.stream.clear_uav(2, written, 0, 48 | (32 << 32), 1, [0.5f32.to_bits(), 0, 0, 0]);
        });
        clear_depth_parts(list.list, dsv, 1, 0.75, 0, &tile);
        with_state(list.list, |r| r.use_depth_twin(&tex, TWIN, false));
        list.run(m);
        let want = |x, y| if in_parts(&tile, x, y) { 0.75f32 } else { 0.5 }.to_le_bytes();
        assert_eq!(first_wrong(m, &tex, (0, 0, false), want), None, "the depth after the twin's write");
        assert_eq!(first_wrong(m, plane, (0, 0, false), want), None, "the twin after the clear");

        // DXGI D16_UNORM and D32_FLOAT: no stencil, so asking for a clear of
        // it alone does nothing.
        for format in [55, 40] {
            let res = crate::resource::test_target(48, 32, format, 2);
            let tex = crate::metal::texture::texture(res).expect("depth target");
            crate::descriptor::create_dsv(null, res, null.cast(), dsv);
            clear_dsv(list.list, dsv, 1, 1.0, 0, 0, null.cast());
            clear_depth_parts(list.list, dsv, 3, 0.0, 7, &tile);
            clear_depth_parts(list.list, dsv, 2, 0.5, 7, &other);
            list.run(m);
            let value = |x, y| if in_parts(&tile, x, y) { 0.0f32 } else { 1.0 };
            let wrong = if tex.format == format::mtl::DEPTH16_UNORM {
                first_wrong(m, &tex, (0, 0, false), |x, y| ((value(x, y) * 65535.0) as u16).to_le_bytes()).map(|w| (w.0, w.1))
            } else {
                first_wrong(m, &tex, (0, 0, false), |x, y| value(x, y).to_le_bytes()).map(|w| (w.0, w.1))
            };
            assert_eq!(wrong, None, "DXGI format {format}");
        }
    }

    /// Clears of rectangles keep their place among other work: after a
    /// whole clear still pending and before one that follows, ending an open
    /// pass, which then opens again with what they left; and one with no
    /// rectangle inside the target records nothing and keeps the pass.
    #[test]
    fn clears_of_rectangles_keep_their_order_with_whole_clears_and_passes() {
        use crate::metal::stream::Kind;
        let name = "clears_of_rectangles_keep_their_order_with_whole_clears_and_passes";
        let Some((m, list)) = TestList::new(name) else { return };
        let null = std::ptr::null();
        let slots = [[0u64; 16]; 2];
        let [rtv, dsv] = [0, 1].map(|i| slots[i].as_ptr() as u64);
        let colour = crate::resource::test_target(48, 32, 29, 1);
        let depth = crate::resource::test_target(48, 32, 20, 2);
        crate::descriptor::create_rtv(null, colour, null.cast(), rtv);
        crate::descriptor::create_dsv(null, depth, null.cast(), dsv);
        let [ct, dt] = [colour, depth].map(|r| crate::metal::texture::texture(r).expect("target"));
        let (red, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
        let parts = [[0, 0, 16, 16]];
        let nothing = [[5, 5, 5, 9], [48, 0, 60, 9], [-9, -9, 0, 0]];

        // The whole clears pending, then nothing, then a part.
        clear_rtv(list.list, rtv, &red, 0, null.cast());
        clear_dsv(list.list, dsv, 3, 0.25, 1, 0, null.cast());
        clear_parts(list.list, rtv, blue, &nothing);
        clear_depth_parts(list.list, dsv, 3, 0.75, 2, &nothing);
        with_state(list.list, |r| {
            assert_eq!(r.pending_clears.len(), 2, "both whole clears wait");
            assert!(r.current.stream.is_empty(), "no rectangle, no work");
        });
        clear_parts(list.list, rtv, blue, &parts);
        clear_depth_parts(list.list, dsv, 3, 0.75, 2, &parts);
        with_state(list.list, |r| {
            assert!(r.pending_clears.is_empty());
            r.colors = vec![crate::descriptor::rtv_record(rtv)];
            r.depth = crate::descriptor::dsv_record(dsv);
            assert!(r.pass(), "a pass that loads what the clears left");
        });
        clear_parts(list.list, rtv, red, &nothing);
        clear_depth_parts(list.list, dsv, 3, 0.0, 0, &nothing);
        let part = [[40, 20, 48, 32]];
        with_state(list.list, |r| assert!(r.pass.is_some(), "clears of nothing keep the pass"));
        clear_parts(list.list, rtv, blue, &part);
        with_state(list.list, |r| {
            assert!(r.pass.is_none(), "a clear ends the pass");
            assert!(r.pass(), "and it opens again");
            let whole = [Kind::Pass, Kind::EndPass, Kind::ClearRect];
            let want: Vec<u64> = [&whole[..], &whole, &whole, &whole[..1]].concat().into_iter().map(|k| k as u64).collect();
            assert_eq!(kinds(r), want);
        });
        list.run(m);
        let want = |x, y| if in_parts(&[parts[0], part[0]], x, y) { [0, 0, 255, 255] } else { [255, 0, 0, 255] };
        assert_eq!(first_wrong(m, &ct, (0, 0, false), want), None, "colour");
        let want = |x, y| if in_parts(&parts, x, y) { 0.75f32 } else { 0.25 }.to_le_bytes();
        assert_eq!(first_wrong(m, &dt, (0, 0, false), want), None, "depth");
        let want = |x, y| [if in_parts(&parts, x, y) { 2 } else { 1 }];
        assert_eq!(first_wrong(m, &dt, (0, 0, true), want), None, "stencil");

        // A whole clear after a part covers it.
        clear_parts(list.list, rtv, blue, &part);
        clear_rtv(list.list, rtv, &red, 0, null.cast());
        clear_depth_parts(list.list, dsv, 3, 0.75, 2, &part);
        clear_dsv(list.list, dsv, 3, 0.5, 9, 0, null.cast());
        list.run(m);
        assert_eq!(first_wrong(m, &ct, (0, 0, false), |_, _| [255, 0, 0, 255]), None, "colour cleared whole");
        assert_eq!(first_wrong(m, &dt, (0, 0, false), |_, _| 0.5f32.to_le_bytes()), None, "depth cleared whole");
        assert_eq!(first_wrong(m, &dt, (0, 0, true), |_, _| [9]), None, "stencil cleared whole");
    }

    /// A target drawn to, unbound (with `unbind`), cleared, bound again and
    /// drawn to holds the clear and then the second draw: a full clear runs
    /// between the draws around it.
    #[cfg(macbox_dxc_metal)]
    fn a_clear_between_two_draws(name: &str, unbind: bool) {
        use crate::metal::RenderTargets;
        use crate::metal::stream::RenderStage;
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        const DRAW_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-vs.dxil"));
        const DRAW_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ps.dxil"));
        let Some((m, list)) = TestList::new(name) else { return };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(false),
        };
        let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
        let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
        let mut formats = RenderTargets { samples: 1, topology: 3, ..Default::default() };
        formats.colors[0] = format::mtl::RGBA8_UNORM;
        formats.blend[0] = crate::metal::blend_word(false, [1, 0, 0], [1, 0, 0], 15);
        let pipeline = m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &formats, &[]).expect("pipeline");

        let colour = crate::resource::test_target(64, 64, 28, 1);
        let slot = [0u64; 16];
        let rtv = slot.as_ptr() as u64;
        crate::descriptor::create_rtv(std::ptr::null(), colour, std::ptr::null(), rtv);
        // What a draw records once its state is bound: the pass its targets
        // need, then the draw, here in columns `x..x + w`.
        let draw = |colour: [f32; 4], x: u32, w: u32| {
            let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
            with_state(list.list, |r| {
                assert!(r.pass(), "a pass on the target");
                let s = &mut r.current.stream;
                s.render_pipeline(pipeline.handle, 0);
                s.raster(0, 0, 0, [0.0; 3], 0);
                s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
                s.scissors(&[[x, 0, w, 64]]);
                s.args(RenderStage::Fragment, (0, 0), &arguments);
                s.draw(3, 0, 3, 1, 0);
            });
        };
        targets(list.list, 1, &rtv, 0, std::ptr::null());
        draw([0.0, 1.0, 0.0, 1.0], 0, 64);
        if unbind {
            targets(list.list, 0, std::ptr::null(), 0, std::ptr::null());
        }
        clear_rtv(list.list, rtv, &[0.0, 0.0, 1.0, 1.0], 0, std::ptr::null());
        targets(list.list, 1, &rtv, 0, std::ptr::null());
        draw([1.0, 0.0, 0.0, 1.0], 0, 32);
        assert_eq!(close(list.list), crate::object::S_OK);
        list.run(m);
        let tex = crate::metal::texture::texture(colour).expect("target");
        let texels = read_slice(m, &tex, 0);
        m.release(pipeline.handle);
        let (red, blue) = (0xff00_00ffu32, 0xffff_0000u32);
        let at = |x: usize| texels[32 * 64 + x];
        assert_eq!(
            [at(8), at(56)].map(|t| format!("{t:#010x}")),
            [red, blue].map(|t| format!("{t:#010x}")),
            "the second draw's half (red), then the cleared half (blue)"
        );
    }

    #[cfg(macbox_dxc_metal)]
    #[test]
    fn a_clear_between_two_draws_of_a_bound_target_runs_between_them() {
        a_clear_between_two_draws("a_clear_between_two_draws_of_a_bound_target_runs_between_them", false);
    }

    #[cfg(macbox_dxc_metal)]
    #[test]
    fn a_clear_between_two_draws_of_an_unbound_target_runs_between_them() {
        a_clear_between_two_draws("a_clear_between_two_draws_of_an_unbound_target_runs_between_them", true);
    }

    /// What the CPU writes to a buffer placed in an upload heap a buffer copy
    /// takes to one placed in another heap; with `wrapped`, the heaps' memory
    /// wrapped for the GPU by hand first.
    fn a_copy_between_placed_buffers(name: &str, wrapped: bool) {
        use crate::resource::{test_heap, test_placed_buffer};
        let Some((m, list)) = TestList::new(name) else { return };
        const SIZE: usize = 1 << 20;
        let [(from, src), (to, dst)] = [2, 1].map(|kind| test_placed_buffer(test_heap(SIZE as u64, kind), 1 << 16, 1 << 16));
        if wrapped {
            for at in [src, dst] {
                crate::metal::memory::wrap(at as usize - (1 << 16), SIZE);
            }
        }
        // SAFETY: each buffer's 64 KiB, touched while the GPU is idle.
        let [src, dst] = [src, dst].map(|at| unsafe { std::slice::from_raw_parts_mut(at, 1 << 16) });
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i * 7 + 1) as u8;
        }
        copy_buffer_region(list.list, to, 0, from, 0, 1 << 16);
        let mut recorded = Vec::new();
        with_state(list.list, |r| recorded = kinds(r));
        list.run(m);
        let wrong = src.iter().zip(dst.iter()).filter(|(a, b)| a != b).count();
        assert_eq!((recorded, wrong), (vec![crate::metal::stream::Kind::Copy as u64], 0), "commands recorded, bytes not copied");
    }

    #[test]
    fn a_copy_between_placed_buffers_runs_in_memory_wrapped_by_hand() {
        a_copy_between_placed_buffers("a_copy_between_placed_buffers_runs_in_memory_wrapped_by_hand", true);
    }

    #[test]
    fn a_copy_between_placed_buffers_runs() {
        a_copy_between_placed_buffers("a_copy_between_placed_buffers_runs", false);
    }

    /// A heap's memory is wrapped until the last of the heap and what is
    /// placed in it goes, which waits for no work of the GPU's.
    #[test]
    fn a_heaps_memory_is_wrapped_until_it_is_freed() {
        use crate::metal::{memory, queue};
        use crate::resource::{test_heap, test_placed_buffer};
        let name = "a_heaps_memory_is_wrapped_until_it_is_freed";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        // Not a whole number of pages.
        const SIZE: u64 = (1 << 20) + 5;
        let heap = test_heap(SIZE, 2);
        let (buffer, at) = test_placed_buffer(heap, 1 << 16, 1 << 16);
        let base = at as usize - (1 << 16);
        assert!(memory::translate(base as u64, SIZE).is_some(), "used by the GPU");
        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        release(heap);
        assert!(!memory::range_unwrapped(at as usize, at as usize + (1 << 16)), "the buffer keeps the heap");
        // Work queued that the worker is kept from.
        let (go, may_go) = std::sync::mpsc::channel::<()>();
        *queue::BEFORE_EMPTY.lock().unwrap() = Some(Box::new(move || _ = may_go.recv_timeout(std::time::Duration::from_secs(3))));
        queue::hold(base, Arc::new(Segment::default()));
        let since = std::time::Instant::now();
        release(buffer);
        assert!(since.elapsed() < std::time::Duration::from_secs(1), "the release waited {:?}", since.elapsed());
        let _ = go.send(());
        assert!(memory::range_unwrapped(base, base + SIZE as usize), "unwrapped once freed");
    }

    /// D3D12 makes the pipeline `CreateCommandList` names current, as
    /// `Reset` does: a list made with one records with it before any
    /// `SetPipelineState`.
    #[test]
    fn lists_made_with_a_pipeline_record_with_it() {
        use crate::pipeline::{ComputeHead, create_compute};
        let name = "lists_made_with_a_pipeline_record_with_it";
        if !super::super::metal_lists() {
            println!("SKIPPED {name}: lists do not record for Metal (MACBOX_GPU=metal)");
            return;
        }
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }
        let null = std::ptr::null();
        let bytes = [0xa5u8, 0xb6, 0xc7];
        let desc = ComputeDesc { root: null, code: bytes.as_ptr(), size: bytes.len() };
        let mut pipeline = null;
        let made = create_compute(null, std::ptr::from_ref(&desc).cast::<ComputeHead>(), &crate::resource::PAGEABLE_IIDS[0], &mut pipeline);
        assert_eq!(made, crate::object::S_OK);
        let mut allocator = null;
        assert_eq!(super::super::create_allocator(null, 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), crate::object::S_OK);
        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for (initial, want) in [(pipeline, pipeline as usize), (null, 0)] {
            let mut list = null;
            assert_eq!(super::super::create_list(null, 0, 0, allocator, initial, &super::super::LIST_IIDS[1], &mut list), crate::object::S_OK);
            // SAFETY: the list made above.
            let l = unsafe { &*list.cast::<List>() };
            let recorded = l.metal.lock().unwrap().as_ref().map_or(0, |r| r.pipeline);
            assert_eq!(recorded, want, "initial pipeline {initial:?}");
            release(list);
        }
        release(allocator);
        release(pipeline);
    }

    /// A dispatch of no groups, counted in groups or in threads, records
    /// nothing: the pass it comes in stays open. With
    /// `MACBOX_EMPTY_DISPATCHES=1` it is recorded and ends the pass, as one
    /// of a group does.
    #[test]
    fn a_dispatch_of_no_groups_leaves_the_pass_open() {
        use crate::pipeline::{ComputeHead, create_compute};
        let name = "a_dispatch_of_no_groups_leaves_the_pass_open";
        let Some((_, on)) = TestList::new(name) else { return };
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }
        let null = std::ptr::null();
        let code = crate::pipeline::texel_per_thread_container();
        let desc = ComputeDesc { root: null, code: code.as_ptr(), size: code.len() };
        let mut p = null;
        let made = create_compute(null, std::ptr::from_ref(&desc).cast::<ComputeHead>(), &crate::resource::PAGEABLE_IIDS[0], &mut p);
        assert_eq!(made, crate::object::S_OK);
        let ready = (0..1000).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(10));
            crate::pipeline::metal_pipeline(p).is_some() && crate::pipeline::metal_counted(p).is_some()
        });
        assert!(ready, "the pipeline in both its forms");
        set_pipeline(on.list, p);
        let key = PassKey { colors: [None; 8], depth: None, no_target_size: (64, 64) };
        let look = |then: &dyn Fn(&mut Recording)| {
            let mut found = (false, 0);
            with_state(on.list, |r| {
                found = (r.pass.is_some(), r.current.stream.words().len());
                then(r);
            });
            found
        };
        look(&|r| r.pass = Some(key));
        for empty in [[0, 1, 1], [4, 0, 1], [4, 4, 0]] {
            for flags in [0, 0x20] {
                let before = EMPTY_DISPATCHES.each_ref().map(|c| c.load(Ordering::Relaxed));
                dispatch_x(on.list, empty[0], empty[1], empty[2], flags);
                assert_eq!(look(&|_| ()), (true, 0), "{empty:?}, flags {flags:#x}: the pass open and nothing recorded");
                let after = EMPTY_DISPATCHES.each_ref().map(|c| c.load(Ordering::Relaxed));
                assert!(after[0] > before[0] && after[1] > before[1], "{empty:?}, flags {flags:#x}: counted");
            }
        }
        for (groups, old) in [([1, 1, 1], false), ([4, 0, 1], true), ([0, 0, 0], true)] {
            for flags in [0, 0x20] {
                look(&|r| r.pass = Some(key));
                let words = look(&|_| ()).1;
                crate::mac_switches::EMPTY_DISPATCHES_HERE.set(old);
                dispatch_x(on.list, groups[0], groups[1], groups[2], flags);
                crate::mac_switches::EMPTY_DISPATCHES_HERE.set(false);
                let (open, now) = look(&|_| ());
                assert!(!open && now > words, "{groups:?}, flags {flags:#x}: it ends the pass and is recorded");
            }
        }
        crate::object::slot::<extern "system" fn(This) -> u32>(p, 0x10)(p);
    }

    /// Structure builds that wait are recorded outside any pass, after the
    /// clears that waited and a barrier, once; those left without a list
    /// come first. With none waiting nothing is recorded.
    #[test]
    fn waiting_structure_builds_follow_everything_recorded() {
        use crate::metal::stream::Kind;
        use crate::rays::seam::{self, Put, Seam};
        let _seam = Put::new(Seam::default());
        let key = PassKey { colors: [None; 8], depth: None, no_target_size: (64, 64) };
        let mut r = Recording { pass: Some(key), ..Default::default() };
        r.flush_asks();
        assert!(r.pass.is_some() && r.current.stream.is_empty() && seam::recorded().is_empty(), "none wait");

        r.asks = vec![Ask::Bottom { dest: 0x100, triangles: 1 }, Ask::Top { dest: 0x200, instances: 1 }];
        r.flush_asks();
        assert_eq!(r.current.stream.words(), [Kind::EndPass as u64 | 1 << 16, Stream::BARRIER_WORD]);
        let recorded = seam::recorded();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].0, 2, "after the barrier");
        assert_eq!(recorded[0].2.iter().map(|a| a.dest()).collect::<Vec<_>>(), [0x100, 0x200]);
        r.flush_asks();
        assert!(r.asks.is_empty() && seam::recorded().is_empty(), "once");

        // Closing the segment records what waits into it, after what a call
        // without a list of ours left.
        let homeless = seam::builder(|_| {
            note(Did::Ran, std::ptr::null());
            0
        });
        (homeless.copy)(1, 0, 0x400, 0x500, 0);
        r.asks = vec![Ask::Forget { dest: 0x300 }];
        r.close();
        assert_eq!(seam::recorded()[0].2, [0x400, 0x300].map(|dest| Ask::Forget { dest }));
        assert_eq!(r.done.len(), 1);
        // One of those alone is enough to record.
        (homeless.copy)(1, 0, 0x600, 0x500, 0);
        r.close();
        assert_eq!(seam::recorded()[0].2, [Ask::Forget { dest: 0x600 }]);
    }

    /// Every way to dispatch with a compute pipeline that is refused counts
    /// for the frame summary, and one that is made does not.
    #[test]
    fn dispatches_of_a_refused_pipeline_are_counted() {
        use crate::pipeline::{ComputeHead, create_compute};
        let Some((_, on)) = TestList::new("dispatches_of_a_refused_pipeline_are_counted") else { return };
        // The builder's tests drop dispatches too.
        let _alone = (crate::pipeline::builder_test_lock(), crate::pipeline::refused_uses_alone());
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }
        let null = std::ptr::null();
        let compute = |code: &[u8]| {
            let desc = ComputeDesc { root: null, code: code.as_ptr(), size: code.len() };
            let mut p = null;
            let made = create_compute(null, std::ptr::from_ref(&desc).cast::<ComputeHead>(), &crate::resource::PAGEABLE_IIDS[0], &mut p);
            assert_eq!(made, crate::object::S_OK);
            p
        };
        let (runs, refused) = (compute(&crate::pipeline::texel_per_thread_container()), compute(&[0xC7u8; 64]));
        let made = (0..1000).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(10));
            crate::pipeline::metal_pipeline(runs).is_some()
        });
        assert!(made && crate::pipeline::metal_pipeline(refused).is_none());
        let records = test_buffer(1 << 16);
        let (memory, len) = buffer_bytes(records).expect("buffer memory");
        crate::metal::memory::wrap(memory as usize, len as usize);
        let signature = crate::signature::test_signature(12, 2);
        for (pipeline, want) in [(runs, [0, 0]), (refused, [0, 2])] {
            crate::pipeline::take_refused_uses();
            set_pipeline(on.list, pipeline);
            dispatch(on.list, 1, 1, 1);
            execute_indirect(on.list, signature, 1, records, 0, null, 0);
            assert_eq!(crate::pipeline::take_refused_uses(), want);
        }
    }

    /// The title's builder through its tapped exports, on a list: each call's
    /// structures are recorded after its dispatches, a bottom level's no
    /// later than the next top level's or the end of its segment, and before
    /// the dispatch after a top level's; what a call asks for is what its
    /// dispatches did.
    #[test]
    fn builder_calls_are_recorded_after_their_dispatches() {
        use crate::metal::stream::Kind;
        use crate::pipeline::{ComputeHead, create_compute};
        use crate::rays::seam::{self, Builder, Put, Seam, builder, entry, geometry};
        let name = "builder_calls_are_recorded_after_their_dispatches";
        let Some((_, on)) = TestList::new(name) else { return };
        let _one = crate::pipeline::builder_test_lock();
        let _seam = Put::new(Seam { known: vec![Ask::Top { dest: 0x9_0000, instances: 9 }], ..Seam::default() });

        // Three pipelines: one that runs, the builder's that never is made
        // (held back), and one of nobody's that never is (dropped).
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }
        let null = std::ptr::null();
        let compute = |code: &[u8]| {
            let desc = ComputeDesc { root: null, code: code.as_ptr(), size: code.len() };
            let mut p = null;
            let made = create_compute(null, std::ptr::from_ref(&desc).cast::<ComputeHead>(), &crate::resource::PAGEABLE_IIDS[0], &mut p);
            assert_eq!(made, crate::object::S_OK);
            p
        };
        let (runs, held, dropped) = (crate::pipeline::texel_per_thread_container(), [0xB1u8; 64], [0xC1u8; 64]);
        crate::pipeline::note_title_dll("XboxBvhBuilder.dll", held.as_ptr() as usize, held.len());
        let held = compute(&held);
        crate::pipeline::note_title_dll("XboxBvhBuilder.dll", 0, 0);
        let (runs, dropped) = (compute(&runs), compute(&dropped));
        let made = (0..1000).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(10));
            crate::pipeline::metal_pipeline(runs).is_some()
        });
        assert!(made && held_back(held) && !held_back(dropped));
        assert!(crate::pipeline::metal_pipeline(dropped).is_none());

        // The builder: records what `script` says into its list.
        #[derive(Clone, Copy, Debug)]
        enum Step {
            Direct(This),
            Threads(This),
            Indirect(This),
            Move(u64),
            MoveBuffer(This),
        }
        use Step::{Direct, Indirect, Move, MoveBuffer, Threads};
        let records = test_buffer(1 << 16);
        let (memory, len) = buffer_bytes(records).expect("buffer memory");
        crate::metal::memory::wrap(memory as usize, len as usize);
        let signature = crate::signature::test_signature(12, 2);
        let script = std::rc::Rc::new(std::cell::RefCell::new(Vec::<Step>::new()));
        let result = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let Builder { build, rehydrate, copy } = builder({
            let (script, result) = (script.clone(), result.clone());
            move |a| {
                let list = a[1] as usize as This;
                for &step in script.borrow().iter() {
                    match step {
                        Direct(p) => {
                            set_pipeline(list, p);
                            dispatch(list, 1, 1, 1);
                        }
                        // Counted in threads, not groups.
                        Threads(p) => {
                            set_pipeline(list, p);
                            dispatch_x(list, 1, 1, 1, 0x20);
                        }
                        Indirect(p) => {
                            set_pipeline(list, p);
                            execute_indirect(list, signature, 1, records, 0, null, 0);
                        }
                        Move(from) => copy_memory(list, memory as u64, from, 64, 0),
                        MoveBuffer(from) => copy_buffer_region(list, records, 0, from, 0, 64),
                    }
                }
                result.get()
            }
        });
        let list = on.list;
        assert!(is_list(list) && !is_list(null) && !is_list(on.allocator) && !is_list(0x10 as This));
        let at = list as usize;
        let one = geometry(0, 0, 30, 0);
        let bottom = |dest| entry(80, dest, 1, 1, 0, one.as_ptr() as u64);
        let top = |dest| entry(80, dest, 0, 4, 0, 0);
        let call = |steps: &[Step], descs: &[Vec<u8>]| {
            *script.borrow_mut() = steps.to_vec();
            let all = descs.concat();
            build(1, at, descs.len() as u32, all.as_ptr() as usize);
        };
        let state = || {
            // SAFETY: the list made above.
            let l = unsafe { &*list.cast::<List>() }.metal.lock().unwrap();
            let r = l.as_ref().unwrap();
            (kinds(r), r.current.stream.words().len(), r.asks.len(), r.done.len())
        };
        let (d, b) = (Kind::Dispatch as u64, Kind::Barrier as u64);
        let tables = crate::descriptor::metal::own().unwrap().table_and_entries().unwrap();

        // A bottom level waits, past the title's own barrier, for the top
        // level's call, and is recorded with it.
        let far = 0x61_2345_0000; // in no buffer and near nothing else named
        call(&[Direct(runs)], &[bottom(far)]);
        assert!(seam::recorded().is_empty());
        assert!(!crate::metal::pages::is_page_covered(far));
        barrier(list, 0, null.cast());
        call(&[Direct(runs), Indirect(runs)], &[bottom(0x2_0000), top(0x3_0000)]);
        let (words, len, waiting, _) = state();
        assert_eq!((words, waiting), (vec![d, b, d, Kind::Indirect as u64, b], 0));
        let want = vec![
            Ask::Bottom { dest: far, triangles: 10 },
            Ask::Bottom { dest: 0x2_0000, triangles: 10 },
            Ask::Top { dest: 0x3_0000, instances: 4 },
        ];
        assert_eq!(seam::recorded(), [(len, tables, want)]);
        assert!(crate::metal::pages::is_page_covered(far), "the page table names it, so the kernels can read it");

        // With a view heap bound its table is read, which its views and ours
        // are all in; without, ours again.
        let desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0]; // four views, shader visible
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        let mut views = null;
        assert_eq!(crate::descriptor::create_heap(null, desc.as_ptr().cast(), &iid, &mut views), crate::object::S_OK);
        let bound = crate::descriptor::heap(views).metal().unwrap().table_and_entries().unwrap();
        assert!(bound.0 != tables.0 && bound.1 != tables.1);
        for (count, want) in [(1, bound), (0, tables)] {
            heaps(list, count, &views);
            call(&[Direct(runs)], &[top(0x3_0000)]);
            assert_eq!(seam::recorded()[0].1, want);
        }

        // A wait ends the segment: what waited is recorded into it.
        call(&[Direct(runs)], &[bottom(0x4_0000)]);
        wait32(list, 0x5000, 3, 0, u32::MAX, 0);
        let recorded = seam::recorded();
        assert_eq!(recorded.iter().map(|r| r.2.clone()).collect::<Vec<_>>(), [[Ask::Bottom { dest: 0x4_0000, triangles: 10 }]]);
        assert_eq!(state().3, 1, "one segment closed");

        // Held back: nothing changed. In part, dropped or never seen: unknown,
        // at once.
        call(&[Direct(held), Threads(held), Indirect(held)], &[bottom(0x5_0000), top(0x6_0000)]);
        assert!(seam::recorded().is_empty());
        assert_eq!(state().2, 0);
        for steps in [
            &[Direct(runs), Direct(held)][..],
            &[Indirect(held), Indirect(runs)],
            &[Direct(dropped)],
            &[Direct(runs), Direct(dropped)],
            &[Direct(runs), Threads(dropped)],
            &[Direct(runs), Indirect(dropped)],
            &[Direct(runs), Move(0x10)],
            &[Direct(runs), MoveBuffer(null)],
            &[],
        ] {
            call(steps, &[bottom(0x5_0000)]);
            let recorded = seam::recorded();
            assert_eq!(recorded.iter().map(|r| r.2.clone()).collect::<Vec<_>>(), [[Ask::Forget { dest: 0x5_0000 }]], "{steps:?}");
        }

        // The builder's dispatches are counted inside its exports and out of
        // them, those of others outside not.
        let was = crate::rays::dispatches();
        call(&[Direct(held), Indirect(held)], &[bottom(0x5_0000)]);
        set_pipeline(list, held);
        for step in 0..3 {
            match step {
                0 => dispatch(list, 1, 1, 1),
                1 => execute_indirect(list, signature, 1, records, 0, null, 0),
                _ => dispatch_x(list, 1, 1, 1, 0x20),
            }
        }
        set_pipeline(list, runs);
        dispatch(list, 1, 1, 1);
        let now = crate::rays::dispatches();
        // Others of this file may record beside this one, not the builder's.
        assert!(now[0] - was[0] >= 2 && now[1] - was[1] == 3, "{was:?} {now:?}");
        seam::recorded();

        // A rehydrate's entries are 48 bytes; those of a call
        // that fails are not known.
        *script.borrow_mut() = vec![Direct(runs)];
        let entries = [entry(48, 0x7_0000, 1, 1, 0, one.as_ptr() as u64), entry(48, 0x8_0000, 0, 2, 0, 0)].concat();
        rehydrate(1, at, 2, entries.as_ptr() as usize, 0);
        result.set(0x8000_4005);
        rehydrate(1, at, 2, entries.as_ptr() as usize, 0);
        result.set(0);
        let want = vec![Ask::Bottom { dest: 0x7_0000, triangles: 10 }, Ask::Top { dest: 0x8_0000, instances: 2 }];
        let forgotten = vec![Ask::Forget { dest: 0x7_0000 }, Ask::Forget { dest: 0x8_0000 }];
        assert_eq!(seam::recorded().into_iter().map(|r| r.2).collect::<Vec<_>>(), [want, forgotten]);

        // Copies (by a buffer copy, or a dispatch): of what is known, of neither
        // and into another format.
        for (dest, source, mode, want) in [
            (0xA_0000, 0x9_0000, 1, Ask::Top { dest: 0xA_0000, instances: 9 }),
            (0xB_0000, 0x7_7000, 0, Ask::Forget { dest: 0xB_0000 }),
            (0xC_0000, 0x9_0000, 3, Ask::Forget { dest: 0xC_0000 }),
        ] {
            *script.borrow_mut() = vec![Move(memory as u64 + 0x100)];
            copy(1, at, dest, source, mode);
            assert_eq!(seam::recorded().pop().unwrap().2, [want]);
        }
        // Of one that waits in the list: as it was last asked for.
        let other = geometry(0, 0, 60, 0);
        call(&[Direct(runs)], &[entry(80, 0xD_0000, 1, 1, 0, other.as_ptr() as u64)]);
        call(&[Direct(runs)], &[bottom(0xD_0000)]);
        copy(1, at, 0xE_0000, 0xD_0000, 1);
        assert_eq!(state().2, 3, "all wait");
        assert_eq!(close(list), crate::object::S_OK);
        let want = [Ask::Bottom { dest: 0xD_0000, triangles: 20 }, Ask::Bottom { dest: 0xD_0000, triangles: 10 }, Ask::Bottom { dest: 0xE_0000, triangles: 10 }];
        assert_eq!(seam::recorded().pop().unwrap().2, want);

        // Many bottom levels are not kept for long, and a reset drops them.
        assert_eq!(reset(list, on.allocator, null), crate::object::S_OK);
        let many: Vec<_> = (1..MOST_WAITING_ASKS as u64).map(|i| bottom(i << 16)).collect();
        call(&[Direct(runs)], &many);
        assert_eq!((state().2, seam::recorded().len()), (MOST_WAITING_ASKS - 1, 0));
        call(&[Direct(runs)], &[bottom(0x1000_0000)]);
        assert_eq!((state().2, seam::recorded()[0].2.len()), (0, MOST_WAITING_ASKS));
        call(&[Direct(runs)], &[bottom(0x1_0000)]);
        reset(list, on.allocator, null);
        assert_eq!(close(list), crate::object::S_OK);
        assert!(seam::recorded().is_empty());
        for p in [runs, held, dropped, views] {
            crate::object::slot::<extern "system" fn(This) -> u32>(p, 0x10)(p);
        }
        crate::metal::memory::unwrap(memory as usize, 0);
    }

    /// Before a dispatch whose program makes a ray query, direct or indirect,
    /// what waits is recorded: the walk may come to a tree built again after
    /// the top level it is in. Other dispatches do not hurry it, and a walk
    /// with nothing waiting records nothing more than itself. What was
    /// forgotten with no list at hand is said before a walk too.
    #[test]
    fn structure_builds_that_wait_are_recorded_before_a_walk() {
        use crate::metal::stream::Kind;
        use crate::rays::seam::{self, Put, Seam, builder, entry, geometry};
        use gdk_shader::rays::{HwRays, walk};
        let name = "structure_builds_that_wait_are_recorded_before_a_walk";
        let Some((_, on)) = TestList::new(name) else { return };
        let _one = crate::pipeline::builder_test_lock();
        let _seam = Put::new(Seam::default());
        let code = gdk_shader::native::compute_container(&walk::walk(1, false));
        let of = |hw_rays| {
            let options = gdk_shader::emit::Options { hw_rays, hw_rays_mask: false, ..crate::runtime_options() };
            let p = crate::pipeline::compute_with(&code, options);
            let made = (0..3000).find_map(|_| {
                std::thread::sleep(std::time::Duration::from_millis(10));
                crate::pipeline::metal_pipeline(p)
            });
            (p, made.expect("a pipeline").ray_query)
        };
        let [(plain, no), (walks, yes)] = [HwRays::Off, HwRays::First].map(of);
        assert!(!no && yes, "which one asks");

        let null = std::ptr::null();
        let records = test_buffer(1 << 16);
        let (memory, len) = buffer_bytes(records).expect("buffer memory");
        crate::metal::memory::wrap(memory as usize, len as usize);
        let signature = crate::signature::test_signature(12, 2);
        let list = on.list;
        let go = move |p: This, indirect: bool| {
            set_pipeline(list, p);
            constants(list, true, 0, &[0, 0], 0);
            if indirect { execute_indirect(list, signature, 1, records, 0, null, 0) } else { dispatch(list, 1, 1, 1) }
        };
        let b = builder(move |_| {
            go(plain, false);
            0
        });
        let one = geometry(0, 0, 30, 0);
        let bottom = |dest| {
            let e = entry(80, dest, 1, 1, 0, one.as_ptr() as u64);
            (b.build)(1, list as usize, 1, e.as_ptr() as usize);
        };
        let state = || {
            // SAFETY: the list made above.
            let l = unsafe { &*list.cast::<List>() }.metal.lock().unwrap();
            let r = l.as_ref().unwrap();
            (kinds(r), r.current.stream.words().len(), r.asks.len())
        };
        let mut dest = 0;
        for (indirect, kind) in [(false, Kind::Dispatch as u64), (true, Kind::Indirect as u64)] {
            dest += 0x1_0000;
            bottom(dest);
            go(plain, indirect);
            let (_, before, waiting) = state();
            assert!(waiting == 1 && seam::recorded().is_empty(), "a program without a query");
            go(walks, indirect);
            let (words, _, waiting) = state();
            let recorded = seam::recorded();
            let want = vec![Ask::Bottom { dest, triangles: 10 }];
            assert_eq!((waiting, recorded.len(), recorded[0].2.clone()), (0, 1, want), "indirect: {indirect}");
            assert_eq!(recorded[0].0, before + 1, "after a barrier, before the walk");
            assert_eq!(words[words.len() - 2..], [Kind::Barrier as u64, kind]);
            go(walks, indirect);
            assert_eq!(state().0[words.len()..], [kind], "none waits: nothing but itself");
            assert!(seam::recorded().is_empty());
            seam::with(|s| s.owes = true);
            for (p, times) in [(plain, 0), (walks, 1), (walks, 0)] {
                go(p, indirect);
                assert_eq!(seam::recorded().iter().map(|r| r.2.len()).collect::<Vec<_>>(), vec![0; times], "what was forgotten");
            }
        }
        assert!(crate::rays::dispatches()[2] >= 8, "each walk is counted");
        for p in [plain, walks] {
            crate::object::slot::<extern "system" fn(This) -> u32>(p, 0x10)(p);
        }
        crate::metal::memory::unwrap(memory as usize, 0);
    }

    /// Newer lists' 0x470 is the quad mask on Metal; a mask that leaves
    /// samples out lasts until a pipeline set or the list's reset
    /// (`crate::quad_mask`, by default), and a full one is no mask.
    #[test]
    fn the_quad_mask_lasts_until_a_pipeline_set_or_a_reset() {
        assert_eq!(table(true)[142], sample_mask_x as *const ());
        assert_ne!(table(false)[142], sample_mask_x as *const (), "older lists have no 0x470");
        let name = "the_quad_mask_lasts_until_a_pipeline_set_or_a_reset";
        if !super::super::metal_lists() || crate::quad_mask::mode() != crate::quad_mask::Mode::Pipeline {
            println!("SKIPPED {name}: lists do not record for Metal (MACBOX_GPU=metal), or MACBOX_QUAD_MASK is set");
            return;
        }
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(super::super::create_allocator(null, 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), crate::object::S_OK);
        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let mut list = null;
        assert_eq!(super::super::create_list(null, 0, 0, allocator, null, &super::super::LIST_IIDS[1], &mut list), crate::object::S_OK);
        // SAFETY: the list made above.
        let l = unsafe { &*list.cast::<List>() };
        let mask = || l.metal.lock().unwrap().as_ref().and_then(|r| r.quad_mask);
        const HALF: u64 = 0x0000_ffff_ffff_0000;
        sample_mask_x(list, HALF);
        assert_eq!(mask(), Some(HALF));
        sample_mask_x(list, u64::MAX);
        assert_eq!(mask(), None, "a full mask is none");
        sample_mask_x(list, HALF);
        set_pipeline(list, null);
        assert_eq!(mask(), None, "a pipeline set ends it");
        sample_mask_x(list, 0);
        assert_eq!(mask(), Some(0));
        assert_eq!(reset(list, allocator, null), crate::object::S_OK);
        assert_eq!(mask(), None, "a reset ends it");
        release(list);
        release(allocator);
    }

    /// A direct rectangle-list draw whose pipeline can take none (here no
    /// pipeline: neither a geometry program nor rectangle inputs) is
    /// dropped and counted in `dropped()[3]`, indexed or not; it was
    /// dropped uncounted.
    #[test]
    fn a_rectangle_list_no_pipeline_can_draw_is_counted_as_dropped() {
        let name = "a_rectangle_list_no_pipeline_can_draw_is_counted_as_dropped";
        if !super::super::metal_lists() {
            println!("SKIPPED {name}: lists do not record for Metal (MACBOX_GPU=metal)");
            return;
        }
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(super::super::create_allocator(null, 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), crate::object::S_OK);
        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let mut list = null;
        assert_eq!(super::super::create_list(null, 0, 0, allocator, null, &super::super::LIST_IIDS[1], &mut list), crate::object::S_OK);
        topology(list, RECTANGLE_LIST);
        // Other tests may drop rectangle lists too: at least ours count.
        let before = dropped()[3];
        draw(list, 6, 1, 0, 0);
        draw_indexed(list, 6, 1, 0, 0, 0);
        assert!(dropped()[3] >= before + 2, "two rectangle-list draws dropped and counted");
        release(list);
        release(allocator);
    }

    /// A render target clear recorded before a wait for a value runs before
    /// the wait: it closes the segment, so the clear is not held behind it.
    #[test]
    fn a_clear_recorded_before_a_wait_runs_before_it() {
        use crate::metal::stream::Kind;
        let name = "a_clear_recorded_before_a_wait_runs_before_it";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(super::super::create_allocator(null, 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), crate::object::S_OK);
        let mut list = null;
        assert_eq!(super::super::create_list(null, 0, 0, allocator, null, &super::super::LIST_IIDS[1], &mut list), crate::object::S_OK);
        let target = test_texture(16, 16, 28, 1);
        let tex = crate::metal::texture::texture(target).expect("texture");
        let a = Attachment { texture: tex.handle, ..Default::default() };
        with_state(list, |r| {
            r.pending_clears.push(PendingClear {
                resource: target,
                a,
                tex,
                size: (16, 16),
                slice_count: 1,
                view_format: crate::metal::format::mtl::RGBA8_UNORM,
                depth: false,
                flags: 0,
                color: [1.0; 4],
                dval: 1.0,
                sval: 0,
            });
        });
        let flag = 0u32;
        wait32(list, std::ptr::from_ref(&flag) as u64, 0, 1, u32::MAX, 0);
        with_state(list, |r| r.close());
        // SAFETY: the list made above.
        let l = unsafe { &*list.cast::<List>() };
        {
            let r = l.metal.lock().unwrap();
            let r = r.as_ref().expect("recording");
            let has_pass = |seg: &Segment| seg.stream.words().iter().any(|&w| w & 0xffff == Kind::Pass as u64);
            assert_eq!(r.done.len(), 2, "the wait starts a segment of its own");
            assert!(r.done[0].waits.is_empty() && has_pass(&r.done[0]), "the clear runs first, waiting for nothing");
            assert_eq!(r.done[1].waits.len(), 1);
            assert!(!has_pass(&r.done[1]), "nothing is cleared after the wait");
        }
        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        release(list);
        release(allocator);
    }

    /// A list's large upload block whose last reference the submit worker
    /// drops (the list ends in a wait and was reset since) is freed without
    /// waiting for the work queued behind it, which only that worker submits.
    #[test]
    fn the_submit_worker_frees_a_large_upload_with_work_queued_behind_it() {
        use crate::metal::{memory, queue};
        use std::sync::atomic::AtomicU32;
        let name = "the_submit_worker_frees_a_large_upload_with_work_queued_behind_it";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        // Static: a worker that is stuck may still write them after a failure.
        static DONE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(super::super::create_allocator(null, 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), crate::object::S_OK);
        let lists = [0, 1].map(|_| {
            let mut list = null;
            assert_eq!(super::super::create_list(null, 0, 0, allocator, null, &super::super::LIST_IIDS[1], &mut list), crate::object::S_OK);
            list
        });
        const LEN: usize = 5 << 20;
        let at = super::super::allocate_upload(lists[0], LEN as u32, 16) as u64;
        assert!(memory::translate(at, 16).is_some(), "the GPU may use the block");
        // Greater or equal to 0: met at once.
        wait32(lists[0], DONE[0].as_ptr() as u64, 7, 0, u32::MAX, 0);
        for (list, done) in lists.iter().zip(&DONE) {
            write32(*list, done.as_ptr() as u64, 1, 0, 0);
            close(*list);
        }
        // With the GPU idle, the worker pays a batch without commands itself.
        memory::wait_for_serial(queue::pending_token());
        let (paused, is_paused) = std::sync::mpsc::channel();
        let (go, may_go) = std::sync::mpsc::channel::<()>();
        *queue::BEFORE_EMPTY.lock().unwrap() = Some(Box::new(move || {
            let _ = paused.send(());
            let _ = may_go.recv();
        }));
        let on = DONE.as_ptr() as This;
        queue::execute(on, &lists[..1]);
        is_paused.recv_timeout(std::time::Duration::from_secs(5)).expect("the worker has the first list");
        reset(lists[0], allocator, null);
        queue::execute(on, &lists[1..]);
        go.send(()).unwrap();
        let since = std::time::Instant::now();
        while DONE.iter().any(|d| d.load(Ordering::Acquire) == 0) || !memory::range_unwrapped(at as usize, at as usize + LEN) {
            assert!(since.elapsed() < std::time::Duration::from_secs(10), "{name}: not done after 10 s, writes {DONE:?}");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [lists[0], lists[1], allocator] {
            release(object);
        }
    }

    /// A view left in a heap can wrap an upload block again until its memory
    /// is freed: a new block at the same address does not take that wrap,
    /// which keeps the old pages.
    #[test]
    fn a_new_upload_does_not_take_a_wrap_of_freed_memory() {
        use crate::metal::memory;
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        let name = "a_new_upload_does_not_take_a_wrap_of_freed_memory";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        const LEN: usize = 5 << 20;
        let block = super::super::Upload::new(LEN).expect("a block");
        let at = block.start() as u64;
        let old = memory::translate(at, 16).expect("wrapped");
        // Freed with its wrap left, as when a view made it anew.
        std::mem::forget(block);
        crate::shadow::unregister(at as usize, at);
        // SAFETY: the block's memory, no longer used.
        assert_ne!(unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) }, 0);
        // Those that do not get the address are kept, so that one does.
        let mut blocks = Vec::new();
        while blocks.last().is_none_or(|b: &super::super::Upload| b.start() as u64 != at) {
            assert!(blocks.len() < 32, "no block came back to {at:#x}");
            blocks.push(super::super::Upload::new(LEN).expect("a block"));
        }
        let new = memory::translate(at, 16).expect("wrapped");
        assert_ne!(new.handle, old.handle, "the wrap of the freed memory");
    }

    /// A depth resolve reads the source's depth and writes the
    /// destination's: a twin written before it is synced to the depth
    /// first, and a twin read after it is synced from the resolved depth.
    #[test]
    fn a_depth_resolve_keeps_the_depth_twins_in_step() {
        use crate::metal::stream::Kind;
        use crate::metal::texture::{DEPTH, TWIN};
        let name = "a_depth_resolve_keeps_the_depth_twins_in_step";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        // DXGI_FORMAT_D16_UNORM.
        let [src, dst] = [(); 2].map(|_| test_texture(16, 16, 55, 1));
        let to = crate::metal::texture::texture(dst).expect("destination");
        assert!(to.depth_twin().is_some(), "a depth twin");
        let syncs = |words: &[u64]| words.iter().filter(|&&w| w & 0xffff == Kind::SyncDepth as u64).count();
        let mut r = Recording::default();
        r.use_depth_twin(&to, TWIN, true);
        assert!(r.resolve_subresource(dst, 0, src, 0, 0));
        let words = r.current.stream.words();
        let resolve = words.iter().position(|&w| w & 0xffff == Kind::Resolve as u64).expect("a resolve");
        assert_eq!(syncs(&words[..resolve]), 1, "the written twin is synced to the depth before the resolve");
        assert_eq!(r.twin_uses[&(Arc::as_ptr(&to) as usize)].last, Some(DEPTH));
        let from = crate::metal::texture::texture(src).expect("source");
        assert_eq!(r.twin_uses[&(Arc::as_ptr(&from) as usize)].first, DEPTH);
        let before = r.current.stream.words().len();
        r.use_depth_twin(&to, TWIN, false);
        assert_eq!(syncs(&r.current.stream.words()[before..]), 1, "the twin is synced from the resolved depth");
    }

    /// Texture copies as the recorder records them, run on the GPU (under
    /// Wine with the bridge; else SKIPPED): a box of title texture A into B
    /// at an offset (A brought up to date from its memory first), all of B
    /// into title buffer rows, a box of those rows into texture C at an
    /// offset, and all of C into another buffer; every texel checked.
    #[test]
    fn depth_views_name_their_level_and_slice_after_their_flags() {
        // A read-only (flags 1) 2D depth view of mip 0: level 0, not 1.
        assert_eq!(view_level_and_slice(&[1, 40, 3, 1, 0, 0, 0], true), (0, 0));
        // A 2D array depth view: flags 2, mip 1, first slice 3.
        assert_eq!(view_level_and_slice(&[1, 40, 4, 2, 1, 3, 1], true), (1, 3));
        // Its multisample array: first slice 2.
        assert_eq!(view_level_and_slice(&[1, 40, 6, 0, 2, 1, 0], true), (0, 2));
        // Render target views keep theirs: a 2D array (mip 2, slice 5), 3D (mip 0, plane 7).
        assert_eq!(view_level_and_slice(&[1, 28, 5, 2, 5, 1, 0], false), (2, 5));
        assert_eq!(view_level_and_slice(&[1, 28, 8, 0, 7, 1, 0], false), (0, 7));
        assert_eq!(view_level_and_slice(&[0, 0, 0, 3, 3, 3, 3], true), (0, 0), "no description: the whole");
        assert_eq!(smallest((0, 0), (64, 32)), (64, 32));
        assert_eq!(smallest((1280, 720), (640, 1080)), (640, 720));
    }

    #[test]
    fn texture_copies_run_on_the_gpu_between_textures_and_title_memory() {
        let name = "texture_copies_run_on_the_gpu_between_textures_and_title_memory";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const RGBA8_UNORM: u32 = 28;
        let [a, b, c] = [(); 3].map(|_| test_texture(64, 64, RGBA8_UNORM, 1));
        let (memory, _) = texture_memory(a).expect("title memory");
        // SAFETY: A's 64 x 64 x 4 bytes, linear.
        let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
        for (i, t) in texels.iter_mut().enumerate() {
            *t = (i * 7 % 251) as u8 | 1;
        }
        let rows = [(); 2].map(|_| test_buffer(1 << 16));
        for &buffer in &rows {
            let (at, len) = buffer_bytes(buffer).expect("buffer memory");
            assert_eq!(at as usize % (1 << 16), 0, "64 KiB aligned, as the wrap needs");
            crate::metal::memory::wrap(at as usize, len as usize);
        }
        let footprint = PlacedFootprint { offset: 0, format: RGBA8_UNORM, width: 64, height: 64, depth: 1, row_pitch: 256 };
        let mut r = Recording::default();
        assert!(r.copy_region(&CopyLocation::whole(b), [16, 0, 0], &CopyLocation::whole(a), Some([8, 8, 0, 40, 40, 1])));
        assert!(r.copy_region(&CopyLocation::placed(rows[0], footprint), [0; 3], &CopyLocation::whole(b), None));
        assert!(r.copy_region(&CopyLocation::whole(c), [32, 32, 0], &CopyLocation::placed(rows[0], footprint), Some([0, 0, 0, 32, 32, 1])));
        assert!(r.copy_region(&CopyLocation::placed(rows[1], footprint), [0; 3], &CopyLocation::whole(c), None));
        r.close();
        for segment in &r.done {
            let serial = m.submit_words(segment.stream.words()).expect("the stream decodes");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        }
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let a_at = |x: usize, y: usize| -> [u8; 4] { texels[(y * 64 + x) * 4..][..4].try_into().unwrap() };
        let b_at = |x: usize, y: usize| if (16..48).contains(&x) && y < 32 { a_at(x - 16 + 8, y + 8) } else { [0; 4] };
        let c_at = |x: usize, y: usize| if x >= 32 && y >= 32 { b_at(x - 32, y - 32) } else { [0; 4] };
        for (buffer, want, what) in [(rows[0], &b_at as &dyn Fn(usize, usize) -> [u8; 4], "B"), (rows[1], &c_at, "C")] {
            let (at, _) = buffer_bytes(buffer).unwrap();
            // SAFETY: the buffer's first 64 rows of 256 bytes; the GPU is done.
            let got = unsafe { std::slice::from_raw_parts(at.cast_const(), 64 * 256) };
            let wrong: Vec<(usize, usize)> =
                (0..64 * 64).map(|i| (i % 64, i / 64)).filter(|&(x, y)| got[y * 256 + x * 4..][..4] != want(x, y)).collect();
            assert!(wrong.is_empty(), "{what}: {} texels wrong, the first at {:?}", wrong.len(), wrong.first());
        }
        for &buffer in &rows {
            crate::metal::memory::unwrap(buffer_bytes(buffer).unwrap().0 as usize, 0);
        }
    }

    /// Targets of the packed 16-bit formats are kept as RGBA8, twice the
    /// title's texel. A copy of one to or from a buffer is refused, and
    /// nothing is written past the range the title's footprint names (or in
    /// it); so are copies to and from a texture of the same title format
    /// that is only sampled, a view of other 16-bit texels, a resolve, and
    /// the copy back to title memory. Between two such targets copies run.
    #[test]
    fn copies_of_packed_16_bit_targets_write_nothing_past_their_footprint() {
        use crate::metal::format::mtl;
        let name = "copies_of_packed_16_bit_targets_write_nothing_past_their_footprint";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const PITCH: u32 = 256;
        // The bytes 64 rows of 64 two-byte texels take at that pitch.
        const SPAN: usize = 63 * PITCH as usize + 64 * 2;
        for format in [86, 115] {
            let [target, other] = [(); 2].map(|_| crate::resource::test_target(64, 64, format, 1));
            let sampled = test_texture(64, 64, format, 1);
            let [a, b, s] = [target, other, sampled].map(|t| crate::metal::texture::texture(t).expect("texture"));
            assert_eq!((a.format, s.format), (mtl::RGBA8_UNORM, format::pixel(format)));
            let footprint = PlacedFootprint { offset: 0, format, width: 64, height: 64, depth: 1, row_pitch: PITCH };
            // A wrapped buffer, and one only a buffer of ours stands in for.
            for wrapped in [true, false] {
                let rows = test_buffer(1 << 16);
                let (at, len) = buffer_bytes(rows).expect("buffer memory");
                // SAFETY: the buffer's bytes.
                unsafe { std::slice::from_raw_parts_mut(at, len as usize) }.fill(0x5a);
                if wrapped {
                    crate::metal::memory::wrap(at as usize, len as usize);
                }
                let mut r = Recording::default();
                let down = r.copy_region(&CopyLocation::placed(rows, footprint), [0; 3], &CopyLocation::whole(target), None);
                let up = r.copy_region(&CopyLocation::whole(target), [0; 3], &CopyLocation::placed(rows, footprint), None);
                assert!(r.current.buffer_downloads.is_empty(), "nothing to land later");
                run(m, r);
                // SAFETY: as above; the GPU is done.
                let got = unsafe { std::slice::from_raw_parts(at.cast_const(), len as usize) };
                let past = got[SPAN..].iter().filter(|&&b| b != 0x5a).count();
                assert_eq!(past, 0, "DXGI {format}, wrapped {wrapped}: bytes written past the footprint");
                assert!(got[..SPAN].iter().all(|&b| b == 0x5a), "DXGI {format}: bytes in it");
                assert!(!down && !up, "DXGI {format}: refused, so counted");
                if wrapped {
                    crate::metal::memory::unwrap(at as usize, 0);
                }
            }
            let mut r = Recording::default();
            assert!(!r.copy_region(&CopyLocation::whole(sampled), [0; 3], &CopyLocation::whole(target), None));
            assert!(!r.copy_region(&CopyLocation::whole(target), [0; 3], &CopyLocation::whole(sampled), None));
            assert!(!r.resolve_subresource(sampled, 0, target, 0, format));
            assert!(r.copy_region(&CopyLocation::whole(other), [0; 3], &CopyLocation::whole(target), None));
            let mut asked = 0;
            let mut buffer = |bytes: usize| {
                asked += bytes;
                None
            };
            let stream = &mut r.current.stream;
            let (whole, at) = ([64, 64, 1], [0; 3]);
            assert!(!texture::copy_between(stream, (&a, 0, 0, at), (&s, 0, 0, at), whole, &mut buffer));
            assert!(!texture::copy_between(stream, (&s, 0, 0, at), (&a, 0, 0, at), whole, &mut buffer));
            assert!(texture::copy_between(stream, (&a, 0, 0, at), (&b, 0, 0, at), whole, &mut buffer));
            assert_eq!(asked, 0, "no buffer of the title's texels");
            run(m, r);
            assert!(a.view((mtl::R16_UINT, a.kind, 0, 1, 0, 1, 0)).is_none(), "16-bit texels of an RGBA8 texture");
            assert!(a.view((mtl::R32_UINT, a.kind, 0, 1, 0, 1, 0)).is_some());
            assert!(crate::texback::MetalTarget::new(target).is_none(), "not copied back");
        }
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    }

    /// A copy into one level of a texture keeps that level from uploads of
    /// title memory, which never held the copy, and leaves the others
    /// uploaded (`MetalTexture::gpu_wrote_sub`); any copy kept all of them
    /// before (`MACBOX_COPIED_LEVELS=0`). A two-level RGBA8 texture
    /// uploaded from 0x11, then 0xaa copied from a buffer into level 1,
    /// then the title's 0x22 into level 0 and 0x33 into level 1: level 0
    /// holds 0x22, level 1 0xaa; the same from a texture never uploaded.
    /// Copies into both levels make the whole texture the GPU's: nothing
    /// more is uploaded.
    #[test]
    fn a_copy_into_one_level_leaves_the_others_uploaded_from_title_memory() {
        use crate::resource::test_texture_mips;
        let name = "a_copy_into_one_level_leaves_the_others_uploaded_from_title_memory";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const RGBA8_UNORM: u32 = 28;
        let level_one = |resource| CopyLocation {
            resource,
            kind: 0,
            footprint: PlacedFootprint { offset: 1, format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 },
        };
        let rows = test_buffer(1 << 16);
        let (rows_at, rows_len) = buffer_bytes(rows).expect("buffer memory");
        crate::metal::memory::wrap(rows_at as usize, rows_len as usize);
        // SAFETY: the buffer's bytes.
        unsafe { std::slice::from_raw_parts_mut(rows_at, 1 << 16) }.fill(0xaa);
        let footprint = |side| PlacedFootprint { offset: 0, format: RGBA8_UNORM, width: side, height: side, depth: 1, row_pitch: 256 };
        let submit = |r: Recording| run(m, r);
        let upload = |tex: &MetalTexture| {
            let mut s = crate::metal::Stream::default();
            let staging = tex.refresh_now(crate::frame::current(), &mut s);
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            staging.is_some()
        };

        let t = test_texture_mips(64, 64, RGBA8_UNORM, 1, 2);
        let tex = crate::metal::texture::texture(t).expect("texture");
        let (memory, desc) = texture_memory(t).expect("title memory");
        let layout = crate::resource::texture_layout(&desc).expect("a layout").planes[0].layout.clone();
        // Every texel of a level, where the layout puts it.
        let fill = |level: u32, byte: u8| {
            let side = 64 >> level;
            for (x, y) in (0..side).flat_map(|y| (0..side).map(move |x| (x, y))) {
                let at = layout.offset(level, x, y, 0).expect("a texel") as usize;
                // SAFETY: inside the texture's title memory.
                unsafe { std::slice::from_raw_parts_mut((memory as usize + at) as *mut u8, 4) }.fill(byte);
            }
        };
        let (level0, level1) = (0, 1);
        fill(level0, 0x11);
        fill(level1, 0x11);
        assert!(upload(&tex), "the first upload");
        assert_eq!(read_level(m, &tex, 1), vec![0x11; 32 * 32 * 4]);
        let mut r = Recording::default();
        assert!(r.copy_region(&level_one(t), [0; 3], &CopyLocation::placed(rows, footprint(32)), None));
        submit(r);
        assert!(!tex.is_gpu_written(), "one level of two copied");
        fill(level0, 0x22);
        fill(level1, 0x33);
        assert!(upload(&tex), "level 0 uploaded again");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let wrong = |tex: &MetalTexture, level, byte: u8| read_level(m, tex, level).iter().filter(|&&b| b != byte).count();
        assert_eq!(wrong(&tex, level0, 0x22), 0, "level 0: the title's");
        assert_eq!(wrong(&tex, level1, 0xaa), 0, "level 1: the copy's");

        // The same copy into a texture never uploaded: its first upload
        // brings level 0 only.
        let t = test_texture_mips(64, 64, RGBA8_UNORM, 1, 2);
        let tex = crate::metal::texture::texture(t).expect("texture");
        let (memory, _) = texture_memory(t).expect("title memory");
        // SAFETY: the texture's title memory, both levels.
        unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), layout.size as usize) }.fill(0x44);
        let mut r = Recording::default();
        assert!(r.copy_region(&level_one(t), [0; 3], &CopyLocation::placed(rows, footprint(32)), None));
        submit(r);
        assert!(!tex.was_tried(), "a copy into one level is no upload of the others");
        assert!(upload(&tex), "the first upload");
        assert_eq!(wrong(&tex, level0, 0x44), 0, "level 0: the title's");
        assert_eq!(wrong(&tex, level1, 0xaa), 0, "level 1: the copy's");

        // Copies into both levels: the whole texture is the GPU's.
        let t = test_texture_mips(64, 64, RGBA8_UNORM, 1, 2);
        let tex = crate::metal::texture::texture(t).expect("texture");
        let mut r = Recording::default();
        assert!(r.copy_region(&CopyLocation::whole(t), [0; 3], &CopyLocation::placed(rows, footprint(64)), None));
        assert!(r.copy_region(&level_one(t), [0; 3], &CopyLocation::placed(rows, footprint(32)), None));
        submit(r);
        assert!(tex.is_gpu_written() && tex.was_tried(), "every level copied");
        assert!(!upload(&tex), "nothing uploaded");
        assert_eq!(wrong(&tex, level0, 0xaa), 0);
        crate::metal::memory::unwrap(rows_at as usize, 0);
    }

    /// Level `level` of `tex` as the GPU holds it: its blocks (or texels),
    /// row after row.
    fn read_level(m: &crate::metal::Metal, tex: &MetalTexture, level: u32) -> Vec<u8> {
        let (element, block) = crate::resource::element(tex.console_format).expect("an element");
        let [w, h] = [tex.width, tex.height].map(|side| (side >> level).max(1));
        let (row, rows) = (u64::from(w).div_ceil(block) * element, u64::from(h).div_ceil(block));
        let out = test_buffer(1 << 16);
        let (at, len) = buffer_bytes(out).expect("buffer memory");
        let wrapped = m.wrap(at.cast_const(), len as usize).expect("wrap");
        let mut stream = crate::metal::Stream::default();
        stream.download(tex.handle, level, 0, [0; 3], [w, h, 1], wrapped.handle, 0, row, row * rows);
        let serial = m.submit(&mut stream).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        m.release(wrapped.handle);
        // SAFETY: the rows the GPU wrote; it is done.
        unsafe { std::slice::from_raw_parts(at.cast_const(), (row * rows) as usize) }.to_vec()
    }

    /// A segment holding a pass dump (`MACBOX_SNAP_DIR`) keeps its readback
    /// buffer after the snapshot let the dump go: the title may run the
    /// list again, and its copies then land in that live buffer. Released
    /// with the segment.
    #[test]
    fn a_segment_run_again_after_its_snapshot_copies_into_a_live_dump() {
        use crate::metal::snap::{self, Source};
        let name = "a_segment_run_again_after_its_snapshot_copies_into_a_live_dump";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let errors = m.errors();
        let t = crate::metal::texture::texture(test_texture(16, 16, 28, 1)).expect("texture");
        let _guard = snap::test_guard();
        // A filter no test shader matches: the dump is recorded here, and
        // other tests' draws are not claimed while it is armed.
        snap::arm(crate::snap_image::Filter::parse("name:no-shader-carries-this").expect("a filter"));
        let mut r = new_recording();
        let rt0 = Source::Texture { decode: t.format, level: 0, first: 0, count: 1, texture: t.clone() };
        let dump = snap::record(m, &mut r.current.stream, 0, "draw".into(), vec![("rt0".into(), rt0)], Vec::new()).expect("a dump");
        r.current.snaps.push(dump.clone());
        r.current.keep.push(t);
        let weak = Arc::downgrade(&dump);
        drop(dump);
        r.close();
        let submit = |r: &Recording| {
            let serial = m.submit_words(r.done[0].stream.words()).expect("the stream decodes");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        };
        submit(&r);
        assert!(weak.upgrade().expect("held").ran());
        // The snapshot is written and lets its dumps go.
        let taken = snap::disarm();
        assert_eq!(taken.len(), 1, "the armed snapshot had it");
        drop(taken);
        let held = weak.upgrade().expect("the segment holds it");
        held.not_run();
        drop(held);
        submit(&r);
        assert_eq!(m.errors(), errors, "a command buffer ended in an error");
        assert!(weak.upgrade().expect("still held").ran(), "copied again into the live buffer");
        drop(r);
        assert!(weak.upgrade().is_none(), "released with its segment");
    }

    /// A pass dump of a depth texture its segment used without writing
    /// (a read-only depth attachment) takes the side that use needs, which
    /// the submission brings up to date, even though the twin was newer
    /// when it was recorded; unused in the segment, the side the submitted
    /// work left newer; written, the side written.
    #[test]
    fn a_depth_dump_after_a_read_only_use_takes_the_side_it_used() {
        use crate::metal::texture::{BOTH, DEPTH, TWIN};
        let name = "a_depth_dump_after_a_read_only_use_takes_the_side_it_used";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        // DXGI_FORMAT_D16_UNORM, a depth target.
        let t = crate::metal::texture::texture(crate::resource::test_target(16, 16, 55, 2)).expect("depth texture");
        assert!(t.depth_twin().is_some(), "a depth twin");
        let newer = t.twin_newer().expect("a twin");
        newer.store(TWIN, Ordering::Release);
        let mut r = Recording::default();
        assert_eq!(r.depth_newer(&t), TWIN, "unused in the segment");
        r.use_depth_twin(&t, DEPTH, false);
        assert_eq!(r.depth_newer(&t), DEPTH, "read as depth");
        let u = &r.twin_uses[&(Arc::as_ptr(&t) as usize)];
        assert_eq!(twin_submitted(u.first, u.late, u.last, TWIN), (Some(true), BOTH), "synced to the depth at submission");
        r.use_depth_twin(&t, TWIN, true);
        assert_eq!(r.depth_newer(&t), TWIN, "written through the twin");
        newer.store(DEPTH, Ordering::Release);
    }

    /// What a pass dump finds of a pass's unordered-access views: a
    /// structured buffer view's range of title memory, copied on the GPU
    /// (elements 4 to 11 of 4 bytes); the one slice a 2D array view names
    /// (slice 1 of 2, filled with 77 by `K_CLEAR_UAV`); and a note for a
    /// texture not made on Metal.
    #[test]
    fn a_pass_dump_takes_the_range_or_slice_each_unordered_view_names() {
        use crate::descriptor::View;
        use crate::metal::snap;
        let name = "a_pass_dump_takes_the_range_or_slice_each_unordered_view_names";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let _guard = snap::test_guard();
        let buffer = test_buffer(1 << 16);
        let (at, len) = buffer_bytes(buffer).expect("buffer memory");
        crate::metal::memory::wrap(at as usize, len as usize);
        // SAFETY: the buffer's first 64 dwords, ours.
        let words = unsafe { std::slice::from_raw_parts_mut(at.cast::<u32>(), 64) };
        for (i, w) in words.iter_mut().enumerate() {
            *w = 3 * i as u32 + 1;
        }
        const R32_UINT: u32 = 42;
        let array = crate::resource::test_texture_flagged(8, 8, R32_UINT, 1, 2, 1, 4);
        let t = crate::metal::texture::texture(array).expect("array texture");
        let unmade = test_texture(8, 8, R32_UINT, 1);
        let mut r = new_recording();
        let v = t.view((t.format, crate::metal::texture::kind::TWO_ARRAY, 0, 1, 1, 1, 0)).expect("slice view");
        r.current.stream.clear_uav(5, v.handle, 0, 8 | (8 << 32), 1, [77, 0, 0, 0]);
        let (mut parts, mut notes) = (Vec::new(), Vec::new());
        // Buffer: first element 4, 8 elements of 4 bytes.
        let mut structured = [0u32; 10];
        (structured[1], structured[2], structured[4], structured[5]) = (1, 4, 8, 4);
        r.snap_view(&View::Unordered(buffer as usize, 0, Some(structured)), "u0".into(), &mut parts, &mut notes);
        // 2D array: mip 0, first slice 1, one slice.
        let mut slice = [0u32; 10];
        (slice[0], slice[1], slice[3], slice[4]) = (R32_UINT, 5, 1, 1);
        r.snap_view(&View::Unordered(array as usize, 0, Some(slice)), "u1".into(), &mut parts, &mut notes);
        r.snap_view(&View::Unordered(unmade as usize, 0, None), "u2".into(), &mut parts, &mut notes);
        assert_eq!(notes, ["u2: its texture is not made"]);
        let dump = snap::record(m, &mut r.current.stream, 0, "dispatch".into(), parts, notes).expect("a dump");
        r.current.snaps.push(dump.clone());
        run(m, r);
        assert_eq!(m.errors(), 0);
        assert!(dump.ran());
        let want: Vec<u8> = words[4..12].iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(dump.item(0), want, "the view's range of title memory");
        assert!(dump.item(1).chunks(256).all(|row| row[..32].chunks(4).all(|t| t == 77u32.to_le_bytes())), "slice 1");
        crate::metal::memory::unwrap(at as usize, 0);
    }

    /// `size:` snapshots: a texture of that size written through a view the
    /// list does not see is dumped, with what was written, at the barrier
    /// that moves it on; one of another size, or not written before it, is not.
    #[test]
    fn a_barrier_dumps_the_written_textures_of_the_size_named() {
        use crate::barrier_groups::{self as bg, Group, TextureRecord};
        use crate::metal::snap;
        let name = "a_barrier_dumps_the_written_textures_of_the_size_named";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let _guard = snap::test_guard();
        snap::arm(crate::snap_image::Filter::parse("size:24x12").expect("a filter"));
        const R32_UINT: u32 = 42;
        let made = |w, h| {
            let res = crate::resource::test_texture_flagged(w, h, R32_UINT, 1, 1, 1, 4);
            (res, crate::metal::texture::texture(res).expect("texture"))
        };
        let ((sized, t), (other, _)) = (made(24, 12), made(16, 12));
        let v = t.view((t.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("view");
        let mut r = new_recording();
        r.current.stream.clear_uav(2, v.handle, 0, 24 | (12 << 32), 1, [77, 0, 0, 0]);
        let mut call = |access: [u32; 2], layout: [u32; 2]| {
            let t = [other, sized].map(|res| TextureRecord {
                sync: [0x80, 0x80],
                access,
                layout,
                resource: res as usize,
                subresources: [u32::MAX, 0, 0, 0, 0, 0],
                flags: 0,
            });
            let g = [Group { kind: bg::TEXTURE, count: 2, records: t.as_ptr().cast() }];
            r.barrier_groups(1, g.as_ptr().cast(), false);
        };
        call([0x10, 0x80], [3, 6]); // UNORDERED_ACCESS to SHADER_RESOURCE
        call([0x80, 0x80], [6, 6]); // read to read
        call([0x80, 0x10], [6, 3]); // read to write
        call([0x10, 0x10], [u32::MAX, 3]); // from UNDEFINED
        run(m, r);
        assert_eq!(m.errors(), 0);
        let dumps = snap::disarm();
        assert_eq!(dumps.len(), 1, "one texture, at one barrier");
        assert!(dumps[0].ran());
        assert!(dumps[0].item(0).chunks(256).all(|row| row[..96].chunks(4).all(|t| t == 77u32.to_le_bytes())));
    }

    /// `volumes` snapshots: a 3D texture of any size is dumped whole, layer
    /// after layer, at the barrier that moves it on from a write; a 2D one
    /// is not.
    #[test]
    fn a_barrier_dumps_written_volumes_whole() {
        use crate::barrier_groups::{self as bg, Group, TextureRecord};
        use crate::metal::snap;
        let name = "a_barrier_dumps_written_volumes_whole";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let _guard = snap::test_guard();
        snap::arm(crate::snap_image::Filter::parse("volumes").expect("a filter"));
        const R32_UINT: u32 = 42;
        const DEPTH: u32 = 20; // more layers than a view's dump takes
        let volume = crate::resource::test_volume(8, 4, DEPTH as u16, R32_UINT, 4);
        let flat = crate::resource::test_texture_flagged(8, 4, R32_UINT, 1, 1, 1, 4);
        let t = crate::metal::texture::texture(volume).expect("volume");
        crate::metal::texture::texture(flat).expect("texture");
        let texels: Vec<u32> = (0..DEPTH).flat_map(|z| [100 + z; 32]).collect();
        let source = m.new_buffer(texels.len() * 4).expect("buffer");
        // SAFETY: a shared buffer of that many bytes, not in use yet.
        unsafe { std::ptr::copy_nonoverlapping(texels.as_ptr(), source.cpu as *mut u32, texels.len()) };
        let mut r = new_recording();
        r.current.stream.upload(source.handle, 0, 32, 128, t.handle, 0, 0, [0; 3], [8, 4, DEPTH]);
        let records = [flat, volume].map(|res| TextureRecord {
            sync: [0x80, 0x80],
            access: [0x10, 0x80], // UNORDERED_ACCESS to SHADER_RESOURCE
            layout: [3, 6],
            resource: res as usize,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        });
        let g = [Group { kind: bg::TEXTURE, count: 2, records: records.as_ptr().cast() }];
        r.barrier_groups(1, g.as_ptr().cast(), false);
        run(m, r);
        assert_eq!(m.errors(), 0);
        let dumps = snap::disarm();
        assert_eq!(dumps.len(), 1);
        assert!(dumps[0].ran());
        let bytes = dumps[0].item(0);
        assert_eq!(bytes.len(), 256 * 4 * DEPTH as usize, "every layer, nothing else");
        for (z, layer) in bytes.chunks(256 * 4).enumerate() {
            let want = (100 + z as u32).to_le_bytes();
            assert!(layer.chunks(256).all(|row| row[..32].chunks(4).all(|t| t == want)), "layer {z}");
        }
        m.release(source.handle);
    }

    /// Runs a list's segments on the GPU.
    fn run(m: &crate::metal::Metal, mut r: Recording) {
        r.close();
        for segment in &r.done {
            let serial = m.submit_words(segment.stream.words()).expect("the stream decodes");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        }
    }

    /// Two textures over one memory that Metal keeps apart (BC3 with three
    /// levels, a BC7 view of two placed at its address), both uploaded
    /// from title memory (blocks A): a copy of blocks B into the BC3
    /// texture's level 0 reaches the BC7 one's level 0, which a later
    /// refresh does not upload over, and leaves its level 1 alone. A BC7
    /// texture of three levels placed there after the copy starts from it.
    /// As the BC3 texture's, only the BC7 one's level 0 is the GPU's
    /// (`MACBOX_COPIED_LEVELS`): new blocks C in level 1's memory are
    /// uploaded into its level 1, while its level 0 keeps blocks B.
    /// With `MACBOX_METAL_COPY_TWINS=0` the BC7 texture keeps blocks A.
    /// A title copy from a BC3 texture into a BC7 one runs (through a
    /// buffer) rather than being dropped, unless the switch is 0.
    #[test]
    fn copies_reach_textures_over_the_same_memory_in_another_block_format_or_level_count() {
        use crate::resource::{ResourceDesc, test_texture_mips};
        let name = "copies_reach_textures_over_the_same_memory_in_another_block_format_or_level_count";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const BC3: u32 = 77;
        const BC7: u32 = 98;
        const SIZE: u32 = 256;
        // SW_64KB_S: the 3- and 2-level layouts put levels 0 and 1 at the same bytes.
        const MODE: u32 = 0x100 | 9;
        let errors = m.errors();
        let rows = test_buffer(1 << 16);
        let (rows_at, rows_len) = buffer_bytes(rows).expect("buffer memory");
        crate::metal::memory::wrap(rows_at as usize, rows_len as usize);
        // SAFETY: the buffer's 64 KiB, level 0's 64 x 64 blocks of 16 bytes.
        let b = unsafe { std::slice::from_raw_parts_mut(rows_at, 1 << 16) };
        for (i, x) in b.iter_mut().enumerate() {
            *x = (i * 13 % 251) as u8 ^ 0xa5;
        }
        let b = b.to_vec();
        let footprint = PlacedFootprint { offset: 0, format: BC3, width: SIZE, height: SIZE, depth: 1, row_pitch: SIZE / 4 * 16 };
        let finish = |stream: &mut crate::metal::Stream| {
            let serial = m.submit(stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        };
        // A BC3 texture of three levels holding blocks A, a view of it at
        // its address in `format` with `mips` levels, and both uploaded.
        let placed = |bc3: This, format: u32, mips: u16| -> Arc<MetalTexture> {
            let (memory, desc) = texture_memory(bc3).expect("title memory");
            let mut d = desc;
            (d.format, d.mip_levels) = (format, mips);
            let mut words = [0u32; 14];
            // SAFETY: 56 bytes in the description's layout.
            unsafe { words.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(d) };
            let view = crate::resource::texture_at(memory as u64, &words).expect("a placed view");
            texture::texture(view).expect("its Metal texture")
        };
        let twins = |on: bool| {
            crate::copy_twins::TEST_ON.set(Some(on));
            let bc3 = test_texture_mips(u64::from(SIZE), SIZE, BC3, MODE, 3);
            let (memory, desc) = texture_memory(bc3).expect("title memory");
            let size = crate::resource::texture_layout(&desc).expect("a layout").size as usize;
            // SAFETY: the texture's memory.
            let a = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), size) };
            for (i, x) in a.iter_mut().enumerate() {
                *x = (i * 7 % 251) as u8 | 1;
            }
            let to = texture::texture(bc3).expect("the BC3 texture");
            let other = placed(bc3, BC7, 2);
            assert!(!Arc::ptr_eq(&to, &other), "two Metal textures");
            let mut stream = crate::metal::Stream::default();
            let staging = [to.refresh(1, &mut stream), other.refresh(1, &mut stream)];
            let serial = m.submit(&mut stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            drop(staging);
            let a0 = read_level(m, &other, 0);
            assert!(a0 != b, "blocks A, not B");
            let a1 = read_level(m, &to, 1);
            assert!(read_level(m, &other, 1) == a1, "level 1 at the same bytes, both uploaded");
            let mut r = Recording::default();
            assert!(r.copy_region(&CopyLocation::whole(bc3), [0; 3], &CopyLocation::placed(rows, footprint), None));
            run(m, r);
            assert!(read_level(m, &to, 0) == b, "the copy's own destination (on: {on})");
            (bc3, to, other, a0, a1)
        };

        let (bc3, to, other, _, a1) = twins(true);
        assert!(read_level(m, &other, 0) == b, "the copy reached the BC7 texture");
        assert!(read_level(m, &other, 1) == a1, "the level it did not write is left alone");
        let per_level = crate::mac_switches::copied_levels();
        assert!(other.is_gpu_written() != per_level, "wholly the GPU's only with MACBOX_COPIED_LEVELS=0");
        let mut stream = crate::metal::Stream::default();
        let staging = other.refresh(2, &mut stream);
        finish(&mut stream);
        drop(staging);
        assert!(read_level(m, &other, 0) == b, "not uploaded over");
        // Placed after the copy: started from it at its first upload.
        let later = placed(bc3, BC7, 3);
        assert!(!Arc::ptr_eq(&later, &other) && !Arc::ptr_eq(&later, &to));
        texture::add_slot(&later);
        let mut stream = crate::metal::Stream::default();
        let staging = texture::refresh_untried(1 << 40, &mut stream);
        let serial = m.submit(&mut stream).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        drop(staging);
        texture::remove_slot(&later);
        assert!(read_level(m, &later, 0) == b, "a twin made after the copy starts from it");
        assert!(read_level(m, &later, 1) == a1);
        if per_level {
            // Blocks C into level 1's 32 x 32 blocks of 16 bytes, where
            // the BC3 layout (the same bytes in both) puts them.
            let (memory, desc) = texture_memory(bc3).expect("title memory");
            let layout = crate::resource::texture_layout(&desc).expect("a layout").planes[0].layout.clone();
            for (x, y) in (0..32).flat_map(|y| (0..32).map(move |x| (x, y))) {
                let at = layout.offset(1, x, y, 0).expect("a block") as usize;
                // SAFETY: inside the texture's title memory.
                let block = unsafe { std::slice::from_raw_parts_mut((memory as usize + at) as *mut u8, 16) };
                for (i, v) in block.iter_mut().enumerate() {
                    *v = ((x * 16 + y * 512) as usize + i) as u8 ^ 0x5a;
                }
            }
            let mut stream = crate::metal::Stream::default();
            let staging = other.refresh_now(3, &mut stream);
            assert!(staging.is_some(), "the twin's level 1 uploaded again");
            finish(&mut stream);
            drop(staging);
            assert!(read_level(m, &other, 1) != a1, "level 1: blocks C");
            assert!(read_level(m, &other, 0) == b, "level 0 still the copy's");
        }
        crate::copy_twins::TEST_ON.set(Some(true));

        // Off: as before, the twin keeps what title memory held.
        let (_, _, other, a0, _) = twins(false);
        assert!(read_level(m, &other, 0) == a0, "MACBOX_METAL_COPY_TWINS=0");

        // A title copy between the two block formats.
        for on in [true, false] {
            crate::copy_twins::TEST_ON.set(Some(on));
            let (src, dst) = (test_texture(64, 64, BC3, MODE), test_texture(64, 64, BC7, MODE));
            let (memory, desc) = texture_memory(src).expect("title memory");
            let size = crate::resource::texture_layout(&desc).expect("a layout").size as usize;
            // SAFETY: the texture's memory.
            for (i, x) in unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), size) }.iter_mut().enumerate() {
                *x = (i * 5 % 241) as u8 | 2;
            }
            let mut r = Recording::default();
            let copied = r.copy_region(&CopyLocation::whole(dst), [0; 3], &CopyLocation::whole(src), None);
            assert!(copied == on, "a BC3 to BC7 copy runs only with the switch on");
            run(m, r);
            if on {
                let (from, to) = (texture::texture(src).unwrap(), texture::texture(dst).unwrap());
                assert!(read_level(m, &to, 0) == read_level(m, &from, 0), "BC3 blocks in the BC7 texture");
            }
        }
        crate::copy_twins::TEST_ON.set(None);
        assert_eq!(m.errors(), errors, "a command buffer ended in an error");
        crate::metal::memory::unwrap(rows_at as usize, 0);
    }

    /// A twin made after a copy into one level of a texture that no twin
    /// shared then (`MetalTexture::gpu_wrote_sub`): the copy left that
    /// texture partly the GPU's, and the twin starts from its copied level
    /// at its first upload, title memory's bytes for the rest. A BC3
    /// texture of three levels uploaded from blocks A, blocks B copied into
    /// its level 0, then a BC7 view of three levels placed at its address:
    /// level 0 holds B (title memory's A without the seed), level 1 A. The
    /// twin's level 0 is kept from uploads, its level 1 is not: after C is
    /// written into level 1's memory, level 0 still holds B, level 1 C.
    #[test]
    fn a_twin_made_after_a_copy_into_one_level_starts_from_that_level() {
        use crate::resource::{ResourceDesc, test_texture_mips};
        let name = "a_twin_made_after_a_copy_into_one_level_starts_from_that_level";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        if !crate::mac_switches::copied_levels() {
            println!("SKIPPED {name}: MACBOX_COPIED_LEVELS=0");
            return;
        }
        const BC3: u32 = 77;
        const BC7: u32 = 98;
        const SIZE: u32 = 256;
        // SW_64KB_S: both three-level layouts put every level at the same bytes.
        const MODE: u32 = 0x100 | 9;
        let errors = m.errors();
        crate::copy_twins::TEST_ON.set(Some(true));
        let rows = test_buffer(1 << 16);
        let (rows_at, rows_len) = buffer_bytes(rows).expect("buffer memory");
        crate::metal::memory::wrap(rows_at as usize, rows_len as usize);
        // SAFETY: the buffer's 64 KiB, level 0's 64 x 64 blocks of 16 bytes.
        let b = unsafe { std::slice::from_raw_parts_mut(rows_at, 1 << 16) };
        for (i, x) in b.iter_mut().enumerate() {
            *x = (i * 13 % 251) as u8 ^ 0xa5;
        }
        let b = b.to_vec();
        let footprint = PlacedFootprint { offset: 0, format: BC3, width: SIZE, height: SIZE, depth: 1, row_pitch: SIZE / 4 * 16 };
        let finish = |stream: &mut crate::metal::Stream| {
            let serial = m.submit(stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        };

        let bc3 = test_texture_mips(u64::from(SIZE), SIZE, BC3, MODE, 3);
        let (memory, desc) = texture_memory(bc3).expect("title memory");
        let layout = crate::resource::texture_layout(&desc).expect("a layout").planes[0].layout.clone();
        // SAFETY: the texture's memory.
        let a = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), layout.size as usize) };
        for (i, x) in a.iter_mut().enumerate() {
            *x = (i * 7 % 251) as u8 | 1;
        }
        let to = texture::texture(bc3).expect("the BC3 texture");
        let mut stream = crate::metal::Stream::default();
        let staging = to.refresh(1, &mut stream);
        finish(&mut stream);
        drop(staging);
        let (a0, a1) = (read_level(m, &to, 0), read_level(m, &to, 1));
        assert!(a0 != b, "blocks A, not B");
        let mut r = Recording::default();
        assert!(r.copy_region(&CopyLocation::whole(bc3), [0; 3], &CopyLocation::placed(rows, footprint), None));
        run(m, r);
        assert!(read_level(m, &to, 0) == b, "the copy's own destination");
        assert!(!to.is_gpu_written() && to.any_copied(), "one level of three copied");

        // Placed after the copy, which no twin shared.
        let mut d = desc;
        d.format = BC7;
        let mut words = [0u32; 14];
        // SAFETY: 56 bytes in the description's layout.
        unsafe { words.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(d) };
        let view = crate::resource::texture_at(memory as u64, &words).expect("a placed view");
        let later = texture::texture(view).expect("its Metal texture");
        assert!(!Arc::ptr_eq(&later, &to), "two Metal textures");
        texture::add_slot(&later);
        let mut stream = crate::metal::Stream::default();
        let staging = texture::refresh_untried(1 << 40, &mut stream);
        finish(&mut stream);
        drop(staging);
        texture::remove_slot(&later);
        assert!(read_level(m, &later, 0) == b, "level 0: the copy's, not title memory's");
        assert!(read_level(m, &later, 1) == a1, "level 1: title memory's");
        assert!(!later.is_gpu_written(), "only the copied level is the GPU's");

        // New blocks C in level 1's memory: uploaded into the twin's level
        // 1, while its level 0 keeps the copy.
        // Level 1's 32 x 32 blocks of 16 bytes, where the layout puts them.
        for (x, y) in (0..32).flat_map(|y| (0..32).map(move |x| (x, y))) {
            let at = layout.offset(1, x, y, 0).expect("a block") as usize;
            // SAFETY: inside the texture's title memory.
            let block = unsafe { std::slice::from_raw_parts_mut((memory as usize + at) as *mut u8, 16) };
            for (i, v) in block.iter_mut().enumerate() {
                *v = ((x * 16 + y * 512) as usize + i) as u8 ^ 0x5a;
            }
        }
        let mut stream = crate::metal::Stream::default();
        let staging = later.refresh_now(2, &mut stream);
        assert!(staging.is_some(), "level 1 uploaded again");
        finish(&mut stream);
        drop(staging);
        let c1 = read_level(m, &later, 1);
        assert!(c1 != a1, "level 1: the title's new blocks");
        assert!(read_level(m, &later, 0) == b, "level 0 not uploaded over");
        crate::copy_twins::TEST_ON.set(None);
        assert_eq!(m.errors(), errors, "a command buffer ended in an error");
        crate::metal::memory::unwrap(rows_at as usize, 0);
    }

    #[cfg(macbox_dxc_metal)]
    const ROOT_VIEW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-root-view.dxil"));

    /// Root views a shader reads through the heap: the user data the
    /// recorder works out for a root SRV and a root UAV (heap indices of
    /// their wraps' raw views in the view heap twin, and the addresses'
    /// offsets there), given to root-view-test.hlsl, which reads 64 dwords
    /// through one and writes them plus one through the other. A root
    /// address no wrap holds reads 0.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn root_views_read_through_the_heap_find_their_wraps() {
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, with_root_signature};
        use gdk_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET};
        let name = "root_views_read_through_the_heap_find_their_wraps";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(ROOT_VIEW, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        let [from, to] = [(); 2].map(|_| test_buffer(1 << 16));
        let at = |b: This| buffer_bytes(b).expect("buffer memory");
        for b in [from, to] {
            crate::metal::memory::wrap(at(b).0 as usize, at(b).1 as usize);
        }
        // SAFETY: the source's 64 KiB.
        let source = unsafe { std::slice::from_raw_parts_mut(at(from).0.cast::<u32>(), 1 << 14) };
        for (k, w) in source.iter_mut().enumerate() {
            *w = 5000 + k as u32;
        }
        let run = |read: u64, write: u64| {
            let mut r = Recording::default();
            r.roots[1] = vec![Root::View(read), Root::View(write)];
            let values = [(0, ROOT_SRV_VIEW), (0, ROOT_VIEW_OFFSET), (1, ROOT_UAV_VIEW), (1, ROOT_VIEW_OFFSET)]
                .map(|(slot, dword)| r.user_value(true, slot, RootType::Descriptor, dword).expect("a value"));
            let arguments: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let heaps = r.heap_handles();
            assert_ne!(heaps.0, 0, "our view heap twin");
            let mut s = Stream::default();
            s.dispatch(pipeline.handle, pipeline.threads, heaps, &arguments, [1, 1, 1]);
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        };
        let (read, write) = (at(from).0 as u64 + 0x1234 * 4, at(to).0 as u64 + 0x100);
        run(read, write);
        // SAFETY: the target's first 64 KiB; the GPU is done.
        let out = unsafe { std::slice::from_raw_parts(at(to).0.cast::<u32>(), 1 << 14) };
        for i in 0..64 {
            assert_eq!(out[0x40 + i], 5000 + 0x1234 + i as u32 + 1, "dword {i} through the root views");
        }
        // A root address in no wrap reads 0 (through the null pair).
        run(0x10, write + 0x400);
        // SAFETY: as above.
        let out = unsafe { std::slice::from_raw_parts(at(to).0.cast::<u32>(), 1 << 14) };
        assert!(out[0x140..0x180].iter().all(|&w| w == 1), "{:?}", &out[0x140..0x148]);
        for b in [from, to] {
            crate::metal::memory::unwrap(at(b).0 as usize, 0);
        }
        m.release(pipeline.handle);
    }

    /// Verifies blit-based depth-twin sync (twin -> depth/stencil -> twin) for
    /// both `Depth16Unorm` and `Depth32Float_Stencil8`, plus `K_CLEAR_UAV` for
    /// buffers and partial-rect 2D textures on real Apple Silicon Metal hardware.
    #[test]
    fn depth_twin_sync_and_clear_uav_work_on_metal() {
        let name = "depth_twin_sync_and_clear_uav_work_on_metal";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let test_depth = |dxgi: u32, check_stencil: bool| {
            let res = test_texture(16, 16, dxgi, 1);
            let mt = crate::metal::texture::texture(res).expect("depth metal texture");
            assert_eq!(mt.usage & 2, 0, "depth textures must not request ShaderWrite");
            let twin = mt.depth_twin().expect("depth twin");
            let p0 = &twin.planes[0];
            let (bpp, pattern_u32): (u64, u32) = if twin.is_u16 { (2, 0x7fff) } else { (4, 0.25f32.to_bits()) };
            let bpr = (16 * bpp).next_multiple_of(256);
            let out_d = m.new_buffer((bpr * 16).next_multiple_of(65536) as usize).expect("readback d");
            let out_s = m.new_buffer(65536).expect("readback s");
            let mut s = Stream::default();
            // Fill twin plane 0 (and stencil plane 1) via K_CLEAR_UAV, sync -> depth,
            // zero twin, sync depth -> twin, and download to verify exact round-trip.
            let v0 = p0.view((p0.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v0");
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [pattern_u32, 0, 0, 0]);
            if check_stencil {
                let p1 = &twin.planes[1];
                let v1 = p1.view((p1.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v1");
                s.clear_uav(2, v1.handle, 0, 16 | (16 << 32), 1, [0x5a, 0, 0, 0]);
            }
            s.barrier();
            assert!(mt.record_twin_sync(true, &mut s));
            s.barrier();
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            if check_stencil {
                let p1 = &twin.planes[1];
                let v1 = p1.view((p1.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v1");
                s.clear_uav(2, v1.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            }
            s.barrier();
            assert!(mt.record_twin_sync(false, &mut s));
            s.barrier();
            s.download(p0.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_d.handle, 0, bpr, bpr * 16);
            if check_stencil {
                let p1 = &twin.planes[1];
                s.download(p1.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_s.handle, 0, 256, 256 * 16);
            }
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            assert_eq!(m.errors(), 0, "depth twin sync GPU error for dxgi={dxgi}");
            // SAFETY: GPU finished; read first texel of row 0 and row 15.
            unsafe {
                for row in [0usize, 15] {
                    let row_ptr = (out_d.cpu + row * bpr as usize) as *const u8;
                    if twin.is_u16 {
                        let got = u16::from_le_bytes([*row_ptr, *row_ptr.add(1)]);
                        assert_eq!(got, pattern_u32 as u16, "dxgi={dxgi} row {row}");
                    } else {
                        let got = u32::from_le_bytes([*row_ptr, *row_ptr.add(1), *row_ptr.add(2), *row_ptr.add(3)]);
                        assert_eq!(got, pattern_u32, "dxgi={dxgi} row {row}");
                    }
                    if check_stencil {
                        let sp = (out_s.cpu + row * 256) as *const u8;
                        assert_eq!(*sp, 0x5a, "stencil dxgi={dxgi} row {row}");
                    }
                }
            }
            m.release(out_d.handle);
            m.release(out_s.handle);
        };
        test_depth(55, false); // DXGI_FORMAT_D16_UNORM -> Depth16Unorm
        test_depth(20, true);  // DXGI_FORMAT_D32_FLOAT_S8X24_UINT -> Depth32Float_Stencil8

        // Buffer pattern clear via K_CLEAR_UAV (mode 0, 2-channel pattern).
        let buf = m.new_buffer(65536).expect("clear buf");
        let mut s = Stream::default();
        s.clear_uav(0, buf.handle, 0, 16 | (2 << 32), 0, [0x11223344, 0x55667788, 0, 0]);
        let serial = m.submit(&mut s).expect("submit buf clear");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0);
        // SAFETY: GPU finished; 16 dwords written.
        let words = unsafe { std::slice::from_raw_parts(buf.cpu as *const u32, 16) };
        for (i, &word) in words.iter().enumerate() {
            assert_eq!(word, if i % 2 == 0 { 0x11223344 } else { 0x55667788 }, "word {i}");
        }
        m.release(buf.handle);
    }

    /// A pipeline of `crate::conservative_bench`'s vertex program and `pixel`,
    /// whose tables are said to hold `used`.
    #[cfg(macbox_dxc_metal)]
    fn grid_pipeline(pixel: &[u8], conservative: i32, used: Vec<gdk_shader::UsedResource>) -> (This, &'static crate::pipeline::metal::MetalPipeline) {
        use crate::pipeline::{Shader, Translated, host::GraphicsState, object_for_test};
        use gdk_shader::emit::{HostShader, UserData};
        use windows::Win32::Graphics::Direct3D12::*;
        let shader = |stage, hw, dxil: &[u8], used| {
            let constant = |index| UserData { index, slot: 0, root: RootType::Constants, dword: index };
            let host = HostShader {
                stage: hw,
                dxil: dxil.to_vec(),
                user_data: (0..4).map(constant).collect(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: vec![1],
                root_uavs: vec![2],
                root_srv_bytes: Vec::new(),
                memory: false,
                memory_writes: false,
                view_addresses: false,
                heap: false,
                heap_writes: false,
                view_marks: false,
                host_reads: Default::default(),
            };
            Shader::for_test(stage, Translated { host, used })
        };
        let mut g = GraphicsState::default();
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.samples.Count = 1;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.DepthClipEnable = true.into();
        g.rasterizer.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE(conservative);
        let vertex = shader("vertex", gdk_shader::HwStage::Vs, crate::conservative_bench::VS, Vec::new());
        let p = object_for_test(vec![vertex, shader("pixel", gdk_shader::HwStage::Ps, pixel, used)], g);
        let made = (0..1000).find_map(|_| {
            std::thread::sleep(std::time::Duration::from_millis(10));
            crate::pipeline::metal_pipeline(p)
        });
        (p, made.expect("the pipeline"))
    }

    /// A pipeline that asks for conservative rasterization, drawn through a
    /// list: triangle lists, plain, indexed and indirect, get every cell of a
    /// grid their triangles touch and no other; a triangle strip is drawn
    /// plainly, as is everything by pipelines whose pixel program is not the
    /// same all over a triangle or that do not ask. Each draw is counted.
    /// Without `MACBOX_CONSERVATIVE_GRID=1`, which is what a player has, one
    /// that asks is drawn plainly too, and counted as such.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn triangle_lists_drawn_conservatively_get_every_cell_they_touch() {
        use crate::conservative_bench::{GRIDS, PS, Triangle, scenes, tally, words};
        use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;
        const PS_DEPTH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-conservative-depth.dxil"));
        let name = "triangle_lists_drawn_conservatively_get_every_cell_they_touch";
        let Some((m, list)) = TestList::new(name) else { return };
        let list_at = list.list;
        let (unheard, made) = grid_pipeline(PS, 1, Vec::new());
        assert!(made.conservative && made.stand_in.is_none(), "without the switch");
        crate::mac_switches::CONSERVATIVE_GRID.store(true, Ordering::Relaxed);
        let (asks, made) = grid_pipeline(PS, 1, Vec::new());
        assert!(made.conservative && made.stand_in.is_some());
        let (depth, made) = grid_pipeline(PS_DEPTH, 1, Vec::new());
        assert!(made.conservative && made.stand_in.is_none(), "a pixel program that reads its depth");
        crate::mac_switches::CONSERVATIVE_GRID.store(false, Ordering::Relaxed);
        let (plain, made) = grid_pipeline(PS, 0, Vec::new());
        assert!(!made.conservative && made.stand_in.is_none());

        // Corners at 0, then as they are and in a second buffer the other way
        // round, with indices that undo it; the cells' marks; a draw's
        // record and an indexed one's.
        let grid = GRIDS[0];
        let scene: Vec<Triangle> = scenes(96).into_iter().next().expect("small boxes").1;
        let count = scene.len() as u32 * 3;
        let corners: Vec<[f32; 4]> = scene.concat();
        let turned: Vec<[f32; 4]> = corners.iter().rev().copied().collect();
        let buffers = [(); 4].map(|_| {
            let b = test_buffer(1 << 16);
            let (at, len) = buffer_bytes(b).expect("buffer memory");
            crate::metal::memory::wrap(at as usize, len as usize);
            (b, at)
        });
        let [(_, forth), (_, back), (_, marks), (other, others)] = buffers;
        // SAFETY: our own buffers, large enough, written while nothing runs.
        unsafe {
            std::ptr::copy_nonoverlapping(corners.as_ptr(), forth.cast(), corners.len());
            std::ptr::copy_nonoverlapping(turned.as_ptr(), back.cast(), turned.len());
            for i in 0..count {
                others.cast::<u32>().add(1024 + i as usize).write(count - 1 - i);
            }
            others.cast::<[u32; 4]>().write([count, 1, 0, 0]);
            others.add(64).cast::<[u32; 5]>().write([count, 1, 0, 0, 0]);
            others.add(128).cast::<[u32; 4]>().write([count / 2, 2, 0, 3]);
            others.add(192).cast::<[u32; 5]>().write([count / 2, 2, count / 2, 0, 3]);
        }
        // Triangles in an instance.
        let shapes = std::cell::Cell::new(0);
        let marks_len = scene.len() * words(grid);
        let run = |p: This, topology_kind: u32, corners: *mut u8, draw_it: &dyn Fn()| -> (Vec<Vec<u32>>, [u64; 2]) {
            // SAFETY: as above.
            unsafe { std::ptr::write_bytes(marks, 0, marks_len * 4) };
            take_conservative_draws();
            with_state(list_at, |r| *r = Recording::default());
            set_pipeline(list_at, p);
            topology(list_at, topology_kind);
            let v = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: grid.0 as f32, Height: grid.1 as f32, MinDepth: 0.0, MaxDepth: 1.0 };
            viewports(list_at, 1, &v);
            scissors(list_at, 1, &RECT { left: 0, top: 0, right: grid.0 as i32, bottom: grid.1 as i32 });
            graphics_constants(list_at, 0, 4, [grid.0, words(grid) as u32, shapes.get(), 0].as_ptr(), 0);
            graphics_view(list_at, 1, corners as u64);
            graphics_view(list_at, 2, marks as u64);
            draw_it();
            list.run(m);
            // SAFETY: as above; the GPU is done.
            let cells = unsafe { std::slice::from_raw_parts(marks.cast::<u32>(), marks_len) };
            let mut cells: Vec<_> = cells.chunks(words(grid)).map(<[u32]>::to_vec).collect();
            // A triangle is numbered by its corners' indices.
            if corners == back {
                cells.reverse();
            }
            (cells, take_conservative_draws())
        };
        let index = IndexView { address: others as u64 + 4096, size: count * 4, format: 42 };
        let null = std::ptr::null();
        let direct = || draw(list_at, count, 1, 0, 0);
        let indexed = || {
            index_buffer(list_at, &index);
            draw_indexed(list_at, count, 1, 0, 0, 0);
        };
        let indirect = || execute_indirect(list_at, crate::signature::test_signature(16, 0), 1, other, 0, null, 0);
        let indirect_indexed = || {
            index_buffer(list_at, &index);
            execute_indirect(list_at, crate::signature::test_signature(20, 1), 1, other, 64, null, 0);
        };
        let whole = tally(&scene, &run(asks, TRIANGLE_LIST, forth, &direct).0, grid, true);
        assert!(whole.touched > 0);
        let ways: [(&str, *mut u8, &dyn Fn()); 4] =
            [("direct", forth, &direct), ("indexed", back, &indexed), ("indirect", forth, &indirect), ("indexed indirect", back, &indirect_indexed)];
        for (way, corners, draw_it) in ways {
            let (cells, draws) = run(asks, TRIANGLE_LIST, corners, draw_it);
            let got = tally(&scene, &cells, grid, true);
            assert_eq!((got.missed, got.extra, draws), (0, 0, [1, 0]), "{way}: {got:?}");
            let (cells, draws) = run(plain, TRIANGLE_LIST, corners, draw_it);
            let got = tally(&scene, &cells, grid, true);
            assert!(got.missed > 0 && got.extra == 0, "{way}, plainly: {got:?}");
            assert_eq!(draws, [0, 0], "{way}: it does not ask");
            let (same, draws) = run(unheard, TRIANGLE_LIST, corners, draw_it);
            assert!(same == cells, "{way}: without the switch it is drawn plainly");
            assert_eq!(draws, [0, 1], "{way}: and counted");
        }
        // The scene in two instances, the first of them not 0, and its second
        // half's indices: shapes are numbered by the instance's own number.
        shapes.set(count / 6);
        let direct = || draw(list_at, count / 2, 2, 0, 3);
        let indexed = || {
            index_buffer(list_at, &index);
            draw_indexed(list_at, count / 2, 2, count / 2, 0, 3);
        };
        let indirect = || execute_indirect(list_at, crate::signature::test_signature(16, 0), 1, other, 128, null, 0);
        let indirect_indexed = || {
            index_buffer(list_at, &index);
            execute_indirect(list_at, crate::signature::test_signature(20, 1), 1, other, 192, null, 0);
        };
        let ways: [(&str, *mut u8, &dyn Fn()); 4] =
            [("direct", forth, &direct), ("indexed", back, &indexed), ("indirect", forth, &indirect), ("indexed indirect", back, &indirect_indexed)];
        for (way, corners, draw_it) in ways {
            let got = tally(&scene, &run(plain, TRIANGLE_LIST, corners, draw_it).0, grid, true);
            assert!(got.missed > 0 && got.extra == 0, "{way}, instanced, plainly: {got:?}");
            let got = tally(&scene, &run(asks, TRIANGLE_LIST, corners, draw_it).0, grid, true);
            assert_eq!((got.missed, got.extra), (0, 0), "{way}, instanced: {got:?}");
        }
        // A base vertex counts the same in both.
        let based = || {
            index_buffer(list_at, &index);
            draw_indexed(list_at, count / 2, 1, count / 2, 3, 0);
        };
        let [some, all] = [plain, asks].map(|p| run(p, TRIANGLE_LIST, back, &based).0.concat());
        assert!(some.iter().any(|&w| w != 0) && some.iter().zip(&all).all(|(s, a)| s & !a == 0), "a base vertex");
        shapes.set(0);
        let direct = || draw(list_at, count, 1, 0, 0);
        let strip = |p| run(p, 5, forth, &direct);
        let ((asked, draws), (not, _)) = (strip(asks), strip(plain));
        assert_eq!(draws, [0, 1], "a strip is drawn plainly");
        assert!(asked == not, "a strip is drawn as without");
        assert_eq!(run(depth, TRIANGLE_LIST, forth, &direct).1, [0, 1]);
        for p in [unheard, asks, depth, plain] {
            crate::object::slot::<extern "system" fn(This) -> u32>(p, 0x10)(p);
        }
    }

    /// `MACBOX_METAL_STATS=2` counts what programs read at another GPU
    /// address than one before may have written: through a view, a root view
    /// and as indirect arguments, whether the writer's range is known or not,
    /// and nothing where all of it has one address.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn reads_at_another_address_than_the_write_are_counted() {
        use crate::conservative_bench::PS;
        use crate::metal::two_addresses::{FORCED, take_line, tests::counted};
        use gdk_shader::native::{ResourceType, UsedResource};
        let Some((m, list)) = TestList::new("reads_at_another_address_than_the_write_are_counted") else { return };
        let list = list.list;
        let table = |kind, at: u32| {
            vec![UsedResource { kind, root: RootType::Table, table_offset_dwords: at * 8, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 3 }]
        };
        let (writer, reader) = (grid_pipeline(PS, 0, table(ResourceType::Uav, 0)).0, grid_pipeline(PS, 0, table(ResourceType::Srv, 1)).0);

        // Memory in two wraps, and other memory in one.
        const HALF: usize = 1 << 16;
        let (doubled, other) = (test_buffer(2 * HALF as u64), test_buffer(HALF as u64));
        let [at, single] = [doubled, other].map(|b| buffer_bytes(b).expect("buffer memory").0 as u64);
        crate::metal::memory::wrap(at as usize, HALF);
        crate::metal::memory::wrap(at as usize + HALF, HALF);
        crate::metal::memory::wrap(single as usize, HALF);
        let upper = at + HALF as u64;
        assert_eq!(crate::metal::memory::translate(upper - 256, 512).map(|p| p.left >= 512), Some(true), "a span over both");
        assert!(crate::metal::memory::doubled_in(upper, 16), "it is a buffer of its own");

        let null = std::ptr::null();
        let desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0]; // four views, shader visible
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        let mut views = null;
        assert_eq!(crate::descriptor::create_heap(null, desc.as_ptr().cast(), &iid, &mut views), crate::object::S_OK);
        let slots = crate::descriptor::heap(views).metal_span().expect("its slots").0;
        // Structured views of words, `first` on.
        let view_of = |unordered: bool, resource: This, first: u32, words: u32| {
            if unordered {
                crate::descriptor::create_uav(null, resource, null, &[0, 1, first, 0, words, 4, 0, 0, 0, 0], slots);
            } else {
                crate::descriptor::create_srv(null, resource, &[0, 1, 0x1688, 0, first, 0, words, 4, 0, 0], slots + 32);
            }
        };
        let quarter = HALF as u32 / 4;

        FORCED.set(true);
        // A draw that writes, a barrier (or none), and one that reads.
        let record = |write: (This, u64), read: u64, records: Option<(This, u64)>, ordered: bool| {
            with_state(list, |r| *r = Recording::default());
            heaps(list, 1, &views);
            topology(list, TRIANGLE_LIST);
            let v = windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() };
            viewports(list, 1, &v);
            scissors(list, 1, &RECT { left: 0, top: 0, right: 1, bottom: 1 });
            graphics_constants(list, 0, 4, [1, 1, 0, 0].as_ptr(), 0);
            graphics_table(list, 3, slots);
            for (p, uav, srv) in [(write.0, write.1, single), (reader, single, read)] {
                set_pipeline(list, p);
                graphics_view(list, 1, srv);
                graphics_view(list, 2, uav);
                match records.filter(|_| p == reader) {
                    Some((resource, offset)) => execute_indirect(list, crate::signature::test_signature(16, 0), 1, resource, offset, null, 0),
                    None => draw(list, 3, 1, 0, 0),
                }
                if ordered {
                    with(list, |r| {
                        r.barrier_all();
                    });
                }
            }
            assert_eq!(close(list), crate::object::S_OK);
            let segments = segments(list);
            counted(&segments.iter().map(|s| &s.addresses).collect::<Vec<_>>())
        };
        let none = [[0; 2]; 3];

        // A view over both wraps is written, one in the upper wrap read.
        view_of(true, doubled, quarter - 64, 128);
        view_of(false, doubled, quarter, 64);
        let (met, writes, unseen) = record((writer, single), single, None, true);
        assert_eq!((met, writes, unseen), ([[0, 0], [1, 0], [0, 0]], 1, [0, 0]), "by a view");
        assert_eq!(record((writer, single), single, None, false).0, none, "without a barrier");
        // As it is submitted: the same.
        let queue = 0x5000 as This;
        take_line();
        record((writer, single), single, None, true);
        crate::metal::queue::execute(queue, &[list]);
        let line = take_line();
        assert!(line.contains("looked_at=1 writes=1.0 read_elsewhere(sure+maybe)[root=0.0+0.0 view=1.0+0.0 indirect=0.0+0.0]"), "{line}");
        crate::metal::queue::flush_submits();
        let token = crate::metal::queue::pending_token();
        assert!((0..1000).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(5));
            crate::metal::queue::token_finished(token)
        }));

        // Its records, and a root view.
        view_of(false, other, 0, 64);
        assert_eq!(record((writer, single), single, Some((doubled, HALF as u64 + 128)), true).0, [[0, 0], [0, 0], [1, 0]], "as indirect arguments");
        // Those are waited for, before the pass that reads them, and once.
        let waits = || {
            let mut order = crate::metal::two_addresses::Order::default();
            order.begin(|_| false);
            let of = |s: &Arc<Segment>| {
                let words = s.stream.words();
                order.waits(&s.stream, words).iter().map(|&at| words[at] & 0xffff).collect::<Vec<_>>()
            };
            segments(list).iter().flat_map(of).collect::<Vec<_>>()
        };
        assert_eq!(waits(), [crate::metal::stream::Kind::Pass as u64], "a wait before the pass");
        record((writer, single), single, Some((doubled, HALF as u64 + 128)), false);
        assert_eq!(waits(), [], "without a barrier");
        record((writer, single), single, Some((other, 128)), true);
        assert_eq!(waits(), [], "arguments elsewhere");
        assert_eq!(record((writer, single), upper, None, true).0, [[0, 1], [0, 0], [0, 0]], "by a root view, whose end is a guess");
        // Written by a root view.
        assert_eq!(record((reader, at), single, Some((doubled, HALF as u64 + 128)), true).0, [[0, 0], [0, 0], [0, 1]], "after a root view");
        // Clean: read where it was written, and beside it.
        view_of(false, doubled, quarter - 64, 128);
        assert_eq!(record((writer, single), single, None, true).0, none, "at the same address");
        view_of(false, doubled, quarter + 64, 64);
        assert_eq!(record((writer, single), single, None, true).0, none, "beside it");
        // Written in memory with one address: not even a write.
        view_of(true, other, 0, 64);
        view_of(false, other, 0, 64);
        assert_eq!(record((writer, single), single, None, true), (none, 0, [0, 0]), "one address");
        FORCED.set(false);

        crate::metal::memory::unwrap(at as usize, 0);
        assert_eq!(m.errors(), 0);
        for p in [writer, reader] {
            crate::object::slot::<extern "system" fn(This) -> u32>(p, 0x10)(p);
        }
    }

    /// A rectangle list drawn with a triangle-type pipeline that has an
    /// input layout (`IASetPrimitiveTopology` sets the list's topology apart
    /// from the pipeline on console): the pipeline takes rectangle inputs
    /// (`MACBOX_METAL_RECT_ANY_PSO`; without them the draw is dropped), and
    /// its rectangles, expanded as a segment expands them at submission,
    /// draw whole through Metal's vertex fetch. Four rectangles of three
    /// corners (float2 positions, the right angle at each corner in turn)
    /// in the cells of a 64x64 target, drawn plainly, then the last two
    /// picked by 16-bit indices with a base vertex; every pixel checked.
    /// Then by indirect draws expanded on the GPU, of one and several
    /// records, plain and indexed, with and without a count.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn a_triangle_type_pipeline_with_an_input_layout_draws_rectangle_lists() {
        use crate::metal::stream::{Attachment, RenderStage};
        use crate::metal::{TextureArgs, format::mtl};
        use crate::pipeline::{Shader, Translated, host::GraphicsState, metal::MetalPipeline};
        use gdk_shader::emit::{HostShader, UserData};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        const DRAW_INPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-input.dxil"));
        const DRAW_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ps.dxil"));
        let name = "a_triangle_type_pipeline_with_an_input_layout_draws_rectangle_lists";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let host = |stage, dxil: &[u8], user_data| HostShader {
            stage,
            dxil: dxil.to_vec(),
            user_data,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_srv_bytes: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap: false,
            heap_writes: false,
            view_marks: false,
            host_reads: Default::default(),
        };
        // The pixel program's colour: four dwords of user data at b0.
        let colour_data = vec![UserData { index: 0, slot: 0, root: gdk_shader::native::RootType::Constants, dword: 0 }];
        let vs = Shader::for_test("vertex", Translated { host: host(gdk_shader::HwStage::Vs, DRAW_INPUT, Vec::new()), used: Vec::new() });
        let ps = Shader::for_test("pixel", Translated { host: host(gdk_shader::HwStage::Ps, DRAW_PS, colour_data), used: Vec::new() });
        let mut g = GraphicsState::default();
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT(28);
        g.samples.Count = 1;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.inputs = vec![D3D12_INPUT_ELEMENT_DESC {
            SemanticName: windows::core::PCSTR(c"POSITION".as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT(16),
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        let Some(p) = MetalPipeline::new(&[vs, ps], Some(&g)) else {
            if std::env::var_os("MACBOX_MSC_LIB").is_none() {
                println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
                return;
            }
            panic!("the pipeline was refused");
        };
        assert!(p.geometry.is_none(), "a plain vertex pipeline");
        assert_eq!(p.rect_inputs, [(0, 0, 16)], "a triangle-type pipeline with an input layout takes rectangle lists");
        // Rectangle r in cell (r % 2, r / 2), the 16x16 pixels at its
        // centre; its corners with the right angle at corner r % 3.
        let mut vertices = Vec::new();
        for r in 0..4u32 {
            let (x0, y0) = ((r % 2) as f32 * 32.0 + 8.0, (r / 2) as f32 * 32.0 + 8.0);
            let corners = [[x0, y0], [x0 + 16.0, y0], [x0, y0 + 16.0]];
            for k in 0..3 {
                let [x, y] = corners[(k + 3 - r as usize % 3) % 3];
                // Row 0 is clip space's top (y = 1).
                vertices.extend([x / 32.0 - 1.0, 1.0 - y / 32.0]);
            }
        }
        let bytes: Vec<u8> = vertices.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Rectangles 2 and 3 by index, the indices counted from vertex 3.
        let indices: Vec<u8> = (3..9u16).flat_map(u16::to_le_bytes).collect();
        let colour: Vec<u8> = [0.25f32, 0.5, 0.75, 1.0].iter().flat_map(|c| c.to_le_bytes()).collect();
        for indexed in [false, true] {
            let rects = if indexed { 2 } else { 4 };
            let out = m.new_buffer_unzeroed(65536).expect("expanded vertices");
            let mut segment = Segment::default();
            segment.rect_expands.push(RectExpand {
                src_va: bytes.as_ptr() as u64,
                src_size: bytes.len(),
                dst_ptr: out.cpu as *mut u8,
                rects,
                stride: 8,
                elements: p.rect_inputs.iter().map(|&(_, offset, format)| (offset, format)).collect(),
                indexed: indexed.then(|| (indices.as_ptr() as u64, false, 3)),
                handle: out.handle,
            });
            segment.expand_rects();
            let target = m
                .texture(TextureArgs { kind: 2, format: mtl::RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
                .expect("target");
            let mut s = Stream::default();
            let attachment = Attachment { texture: target.handle, load: 1, ..Default::default() };
            s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
            s.render_pipeline(p.handle, p.depth);
            let r = p.raster;
            s.raster(r.cull, r.winding, r.fill, r.bias, r.clip);
            s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
            s.scissors(&[[0, 0, 64, 64]]);
            s.args(RenderStage::Fragment, (0, 0), &colour);
            s.vertex_buffers(&[(0, out.handle, 0, 8)]);
            s.draw(3, 0, rects as u32 * 6, 1, 0);
            s.end_pass();
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0, "a command buffer ended in an error");
            let mut pixels = vec![0u8; 64 * 64 * 4];
            m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
            let first = if indexed { 2 } else { 0 };
            let mut wrong = Vec::new();
            for (i, px) in pixels.chunks(4).enumerate() {
                let (x, y) = (i % 64, i / 64);
                let r = y / 32 * 2 + x / 32;
                let inside = r >= first && (8..24).contains(&(x % 32)) && (8..24).contains(&(y % 32));
                let want = if inside { [64u8, 128, 191, 255] } else { [0; 4] };
                if px.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1) {
                    wrong.push((x, y));
                }
            }
            assert!(wrong.is_empty(), "indexed {indexed}: {} pixels wrong, the first at {:?}", wrong.len(), wrong.first());
            // The segment's expansion buffer goes with it.
            m.release(target.handle);
        }
        // Vertices at 0, 16-bit indices (twice 0, 1, 2) at 0x400, 32-bit
        // ones at 0x500, a count at 0x600, the records at 0x800.
        let data = m.new_buffer(65536).expect("records");
        // SAFETY: each write is within the buffer, which the GPU reads
        // only between a submit and its wait.
        let put = |at: usize, bytes: &[u8]| unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (data.cpu as *mut u8).add(at), bytes.len()) };
        let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        put(0, &bytes);
        put(0x400, &[0u16, 1, 2, 0, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>());
        put(0x500, &words(&[0, 1, 2, 0, 1, 2]));
        let elems: Vec<u64> = p
            .rect_inputs
            .iter()
            .map(|&(_, offset, format)| {
                let (n, code) = crate::primitive::rect_element_spec(format).expect("an element");
                u64::from(offset) | u64::from(code) << 32 | u64::from(n) << 40
            })
            .collect();
        // Records (a plain draw's four words, an indexed one's five), the
        // count if any, and which rectangles show.
        type Case<'a> = (&'a [&'a [u32]], Option<u32>, [bool; 4]);
        let cases: [Case; 8] = [
            (&[&[12, 1, 0, 0]], None, [true; 4]),
            (&[&[6, 1, 6, 0]], None, [false, false, true, true]),
            (&[&[3, 1, 0, 0], &[6, 1, 6, 0]], None, [true, false, true, true]),
            (&[&[3, 1, 3, 0], &[0, 1, 0, 0], &[3, 1, 9, 0]], None, [false, true, false, true]),
            (&[&[3, 1, 0, 0], &[6, 1, 6, 0]], Some(1), [true, false, false, false]),
            (&[&[3, 1, 0, 6, 0]], None, [false, false, true, false]),
            (&[&[3, 1, 0, 3, 0], &[3, 1, 3, 9, 0]], None, [false, true, false, true]),
            (&[&[3, 1, 0, 3, 0], &[3, 1, 3, 9, 0]], Some(1), [false, true, false, false]),
        ];
        for (records, count, shown) in cases {
            let indexed = records[0].len() == 5;
            for wide in [false, true] {
                if wide && !indexed {
                    continue;
                }
                let stride = records[0].len() * 4;
                put(0x800, &vec![0; 256]);
                records.iter().enumerate().for_each(|(i, r)| put(0x800 + i * stride, &words(r)));
                put(0x600, &words(&[count.unwrap_or(0)]));
                let target = m
                    .texture(TextureArgs { kind: 2, format: mtl::RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
                    .expect("target");
                let mut s = Stream::default();
                let attachment = Attachment { texture: target.handle, load: 1, ..Default::default() };
                s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
                s.render_pipeline(p.handle, p.depth);
                let r = p.raster;
                s.raster(r.cull, r.winding, r.fill, r.bias, r.clip);
                s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
                s.scissors(&[[0, 0, 64, 64]]);
                s.args(RenderStage::Fragment, (0, 0), &colour);
                let index = (data.handle, if wide { 0x500 } else { 0x400 });
                let max = records.len() as u32;
                let bound = if indexed { 2 } else { 4 };
                s.expand_rects_indirect(0, data.handle, 0, 8, 12, (bound, max), indexed.then_some((index.0, index.1, wide)), &elems);
                let what = if indexed {
                    crate::metal::stream::Indirect::Indexed { primitive: 3, wide, index }
                } else {
                    crate::metal::stream::Indirect::Draw { primitive: 3 }
                };
                s.indirect(what, (data.handle, 0x800), stride as u32, max, count.map(|_| (data.handle, 0x600)), 1 << 20);
                s.end_pass();
                let serial = m.submit(&mut s).expect("submit");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
                assert_eq!(m.errors(), 0, "a command buffer ended in an error");
                let mut pixels = vec![0u8; 64 * 64 * 4];
                m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
                let lit = |x: usize, y: usize| pixels[(y * 64 + x) * 4..][..4] != [0; 4];
                // Every pixel: the shown cells' centres and nothing else.
                let wrong = (0..4096).map(|i| (i % 64, i / 64)).find(|&(x, y)| {
                    let inside = (8..24).contains(&(x % 32)) && (8..24).contains(&(y % 32));
                    lit(x, y) != (inside && shown[y / 32 * 2 + x / 32])
                });
                assert_eq!(wrong, None, "records {records:?}, count {count:?}, wide {wide}: the first wrong pixel");
                m.release(target.handle);
            }
        }
        m.release(data.handle);
    }
}
