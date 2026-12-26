//! mac: the native Metal backend, `MACBOX_GPU=metal`.
//!
//! MacBox calls Metal directly through a Wine unix library ([`bridge`]),
//! bypassing D3D12/D3DMetal (`crate::host::host` is `None`). Translated
//! DXIL shaders carry serialized RTS0 root signatures converted by Apple's
//! Metal shader converter (`libmetalirconverter`), title memory is wrapped
//! zero-copy via `MTLResidencySet` / shared `MTLHeap`s, and command lists
//! stream directly into Metal command buffers and `CAMetalLayer`.

mod bridge;
pub(crate) mod format;
pub(crate) mod memory;
pub(crate) mod pages;
pub(crate) mod queue;
pub(crate) mod rays;
pub(crate) mod rays_guard;
// mac: frame snapshots on demand (`MACBOX_SNAP_DIR`).
pub(crate) mod snap;
pub(crate) mod stream;
pub(crate) mod texture;
// mac: reads at another GPU address than the write (`MACBOX_METAL_STATS=2`).
pub(crate) mod two_addresses;
#[cfg(test)]
pub(crate) mod tests;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use bridge::ArchiveStatsArgs;
#[cfg(test)]
use bridge::RegionArgs;
use bridge::{
    ActivityArgs, Bridge, Call, DisplayArgs, GapsArgs, InitArgs, LayerArgs, NewBufferArgs, PipelineArgs, PresentArgs, ReleaseArgs,
    SubmitArgs, ThreadArgs, WaitArgs, WrapArgs,
};
pub(crate) use bridge::{DepthArgs, SamplerArgs, TextureArgs, VertexInput, ViewArgs, blend_word};
pub(crate) use stream::{Handle, Stream};

/// At the end of a run: writes the pipelines made since the archive's last
/// save, else compiled again in the next run. For two seconds at most; what
/// is not written by then is lost, as it was before.
pub(crate) fn save_archive() {
    // A kind has 256 files at most, and a run may end often: a few pipelines
    // are not worth one.
    const LEAST: u64 = 8;
    let Some(m) = made() else { return };
    let (done, wait) = std::sync::mpsc::channel();
    let started = Instant::now();
    let saver = std::thread::Builder::new().spawn(move || done.send(m.archive_flush(LEAST).shards_written));
    match saver.map(|_| wait.recv_timeout(Duration::from_secs(2))) {
        Ok(Ok(shards_this_run)) => tracing::info!(shards_this_run, ms = started.elapsed().as_millis() as u64, "metal: pipeline archive saved"),
        _ => tracing::warn!("metal: the newest pipelines are not in the archive: no time to save them"),
    }
}

/// Whether `MACBOX_GPU=metal` asks for this backend (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("metal"));
        if on {
            tracing::info!("MACBOX_GPU=metal: native Metal backend enabled (D3D12 host disabled)");
        }
        on
    })
}

/// The present's plane flags (`crate::hdr`): whether the shown plane and
/// the overlay are PQ over BT.2020, and how an sRGB overlay is mixed.
pub(crate) fn plane_flags(base_pq: bool, overlay_pq: bool) -> u64 {
    (if base_pq { bridge::PLANE_BASE_PQ } else { 0 })
        | (if overlay_pq { bridge::PLANE_OVERLAY_PQ } else { 0 })
        | (if crate::hdr::linear_blend() { bridge::PLANE_LINEAR_BLEND } else { 0 })
}

/// The Metal device behind the bridge.
pub(crate) struct Metal {
    bridge: Bridge,
    presenting: Mutex<Presenting>,
    native_lod_bias: bool,
}

static METAL: OnceLock<Option<Metal>> = OnceLock::new();

/// The Metal backend if it has been made already.
pub(crate) fn made() -> Option<&'static Metal> {
    METAL.get()?.as_ref()
}

/// The Metal backend, made on first use; `None` when the bridge or the
/// device is missing (said once, with why).
pub(crate) fn metal() -> Option<&'static Metal> {
    METAL
        .get_or_init(|| match make() {
            Ok(metal) => Some(metal),
            Err(e) => {
                tracing::error!("MACBOX_GPU=metal: no Metal backend: {e}");
                None
            }
        })
        .as_ref()
}

/// Words the library writes: the last serial the GPU finished, and how many
/// command buffers ended in an error.
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
/// The GPU's time running command buffers, summed (ns; the library adds).
static GPU_NS: AtomicU64 = AtomicU64::new(0);

/// The GPU time of the command buffers done since the last call, in
/// nanoseconds (`crate::bvh_bench`).
#[cfg(test)]
pub(crate) fn take_gpu_ns() -> u64 {
    GPU_NS.swap(0, Ordering::Relaxed)
}
/// `MTLDevice.recommendedMaxWorkingSetSize` reported at init (bytes, 0 if unknown).
static WORKING_SET: AtomicU64 = AtomicU64::new(0);

pub(crate) fn working_set() -> u64 {
    WORKING_SET.load(Ordering::Relaxed)
}

fn make() -> Result<Metal, String> {
    let bridge = Bridge::load()?;
    // The pipeline cache folder, from this process's environment (Wine's
    // unix side does not see variables a parent set for a child process).
    let mut cache = [0u8; 1024];
    let folder = if std::env::var_os("MACBOX_METAL_NO_CACHE").is_some() {
        None
    } else {
        ["MACBOX_METAL_CACHE", "MACBOX_CACHE_DIR"].iter().find_map(|v| std::env::var(v).ok().filter(|p| !p.is_empty()))
    };
    if let Some(folder) = folder.filter(|f| f.len() < cache.len()) {
        cache[..folder.len()].copy_from_slice(folder.as_bytes());
    }
    let mut init = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: COMPLETED.as_ptr() as u64,
        errors: ERRORS.as_ptr() as u64,
        gpu_ns: GPU_NS.as_ptr() as u64,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        native_lod_bias: 0,
        cache,
        name: [0; 64],
        err: [0; 128],
    };
    // SAFETY: the entry's struct.
    unsafe { bridge.call(Call::Init, &mut init) };
    if init.ok == 0 {
        return Err(bridge::text(&init.err));
    }
    WORKING_SET.store(init.working_set, Ordering::Relaxed);
    let native_lod_bias = init.native_lod_bias != 0 && crate::mac_switches::metal_lod_bias();
    crate::nmt_tex::init();
    // The cost of one call into the library, for the rule of one call per
    // submission, present or batch and never one per draw.
    let calls = 10_000u32;
    let start = Instant::now();
    for _ in 0..calls {
        bridge.nop();
    }
    let call_ns = start.elapsed().as_nanos() as u64 / u64::from(calls);
    tracing::info!(
        device = bridge::text(&init.name),
        max_buffer_gib = init.max_buffer as f64 / f64::from(1u32 << 30),
        working_set_gib = init.working_set as f64 / f64::from(1u32 << 30),
        unified = init.unified != 0,
        argument_buffer_samplers = init.max_samplers,
        native_lod_bias,
        call_ns,
        "Metal device ready through the bridge"
    );
    crate::pipeline::note_skips();
    crate::pipeline::no_depth_write::note();
    crate::texback::announce();
    Ok(Metal { bridge, presenting: Mutex::new(Presenting::default()), native_lod_bias })
}

/// A compute pipeline: its handle and thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComputePipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// A render pipeline: its handle and, for a mesh pipeline, its programs'
/// thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderPipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// The programs before a render pipeline's fragment program.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Program<'a> {
    Vertex(&'a [u8]),
    Mesh(&'a [u8]),
    /// A vertex program feeding a geometry program (triangles in), through
    /// the shader converter's emulation; the pipeline's `threads` are its
    /// [`stream::GeometrySizes`].
    Geometry { vertex: &'a [u8], geometry: &'a [u8] },
}

/// What a render pipeline is made of besides its programs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RenderTargets {
    /// `MTLPixelFormat` per target (0: none), depth and stencil formats.
    pub(crate) colors: [u64; 8],
    pub(crate) depth: u64,
    pub(crate) stencil: u64,
    pub(crate) samples: u64,
    pub(crate) alpha_to_coverage: bool,
    /// [`blend_word`] per target.
    pub(crate) blend: [u64; 8],
    /// A vertex pipeline's `MTLPrimitiveTopologyClass`.
    pub(crate) topology: u64,
}

/// Memory wrapped as a Metal buffer: its handle and GPU address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wrapped {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
}

/// A shared, untracked Metal buffer allocated for backing physical pages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedBuffer {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    pub(crate) cpu: usize,
}

/// A texture or sampler: its handle and the resource id heap entries hold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Object {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
}

impl Metal {
    /// Wraps `len` bytes of our memory at `va` (both page-aligned) as a Metal
    /// buffer, with no copy; resident until released.
    pub(crate) fn wrap(&self, va: *const u8, len: usize) -> Option<Wrapped> {
        let mut a = WrapArgs { va: va as u64, len: len as u64, ..Default::default() };
        // SAFETY: the entry's struct; the memory is the caller's to share.
        unsafe { self.bridge.call(Call::Wrap, &mut a) };
        (a.ok != 0).then_some(Wrapped { handle: a.handle, gpu: a.gpu })
    }

    /// Allocates a shared, untracked Metal buffer of `len` zeroed bytes,
    /// resident until released (directly or via its owning heap).
    pub(crate) fn new_buffer(&self, len: usize) -> Option<SharedBuffer> {
        self.new_buffer_with_flags(len, 0)
    }

    /// Allocates a shared, untracked Metal buffer of `len` bytes without
    /// zero-filling reused heap memory (for callers that overwrite all bytes).
    pub(crate) fn new_buffer_unzeroed(&self, len: usize) -> Option<SharedBuffer> {
        self.new_buffer_with_flags(len, 1)
    }

    fn new_buffer_with_flags(&self, len: usize, flags: u64) -> Option<SharedBuffer> {
        let mut a = NewBufferArgs { len: len as u64, flags, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::NewBuffer, &mut a) };
        (a.ok != 0 && a.cpu != 0).then_some(SharedBuffer {
            handle: a.handle,
            gpu: a.gpu,
            cpu: a.cpu as usize,
        })
    }

    /// Releases a handle the library handed out.
    pub(crate) fn release(&self, handle: Handle) {
        let mut a = ReleaseArgs { handle };
        // SAFETY: the entry's struct; the handle is no longer used.
        unsafe { self.bridge.call(Call::Release, &mut a) };
    }

    /// A compute pipeline from a DXIL container that carries its root
    /// signature; with `bounds`, the converter keeps its bounds checks in it
    /// whatever the flag mask drops (`MACBOX_METAL_BOUNDS_SHADERS`).
    pub(crate) fn compute_pipeline(&self, dxil: &[u8], bounds: bool) -> Result<ComputePipeline, String> {
        let mut a = PipelineArgs {
            kind: u64::from(bounds) << 32,
            dxil: dxil.as_ptr() as u64,
            len: dxil.len() as u64,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; `dxil` outlives the call.
        unsafe { self.bridge.call(Call::Pipeline, &mut a) };
        if a.ok == 0 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, "metal: compute pipeline");
        Ok(ComputePipeline { handle: a.handle, threads: a.threads })
    }

    /// A render pipeline from a vertex (or, with `mesh`, a mesh) program and
    /// an optional fragment program, each a DXIL container that carries its
    /// own root signature.
    pub(crate) fn render_pipeline(
        &self,
        first: Program<'_>,
        fragment: Option<&[u8]>,
        targets: &RenderTargets,
        inputs: &[VertexInput],
    ) -> Result<RenderPipeline, String> {
        let mut input = [VertexInput::default(); 16];
        for (to, from) in input.iter_mut().zip(inputs) {
            *to = *from;
        }
        let (kind, first, geometry) = match first {
            Program::Vertex(v) => (1, v, None),
            Program::Mesh(m) => (2, m, None),
            Program::Geometry { vertex, geometry } => (3, vertex, Some(geometry)),
        };
        let mesh = kind == 2;
        let mut a = bridge::GraphicsArgs {
            kind,
            first: first.as_ptr() as u64,
            first_len: first.len() as u64,
            geometry: geometry.map_or(0, |g| g.as_ptr() as u64),
            geometry_len: geometry.map_or(0, |g| g.len() as u64),
            fragment: fragment.map_or(0, |f| f.as_ptr() as u64),
            fragment_len: fragment.map_or(0, |f| f.len() as u64),
            colors: targets.colors,
            depth: targets.depth,
            stencil: targets.stencil,
            samples: targets.samples,
            alpha_to_coverage: u64::from(targets.alpha_to_coverage),
            topology: targets.topology,
            blend: targets.blend,
            inputs: inputs.len().min(16) as u64,
            input,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; the containers outlive the call.
        unsafe { self.bridge.call(Call::Graphics, &mut a) };
        if a.ok == 0 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, mesh, "metal: render pipeline");
        Ok(RenderPipeline { handle: a.handle, threads: a.threads })
    }

    /// A depth-stencil state.
    pub(crate) fn depth_state(&self, mut desc: DepthArgs) -> Option<Handle> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Depth, &mut desc) };
        (desc.ok != 0).then_some(desc.handle)
    }

    /// Encodes `stream` into one command buffer and commits it; the serial
    /// [`Metal::completed`] reaches when the GPU has finished it, or the
    /// word where decoding stopped.
    pub(crate) fn submit(&self, stream: &mut Stream) -> Result<u64, u64> {
        let words = stream.sealed();
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the stream and its argument bytes
        // outlive the call (the library copies arguments as it encodes).
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// [`Metal::submit`] of a stream sealed already ([`Stream::sealed`]),
    /// which nothing recorded into since.
    pub(crate) fn submit_words(&self, words: &[u64]) -> Result<u64, u64> {
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the words and the argument bytes they
        // point at outlive the call.
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// The last serial the GPU finished (one atomic load).
    pub(crate) fn completed(&self) -> u64 {
        COMPLETED.load(Ordering::Acquire)
    }

    /// Command buffers that ended in an error so far.
    pub(crate) fn errors(&self) -> u64 {
        ERRORS.load(Ordering::Relaxed)
    }

    /// Waits until the GPU has finished `serial` and [`Metal::completed`]
    /// says so, or `timeout` passed; the last serial the GPU finished, which
    /// may be ahead of `completed` when the time ran out between the two.
    pub(crate) fn wait(&self, serial: u64, timeout: Duration) -> u64 {
        let mut a = WaitArgs { serial, timeout_ms: timeout.as_millis() as u64, done: 0 };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Wait, &mut a) };
        a.done
    }

    /// A texture, resident until released.
    pub(crate) fn texture(&self, mut desc: TextureArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Texture, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// [`Metal::texture`] and the bytes Metal gave it.
    #[cfg(all(test, macbox_dxc_metal))]
    pub(crate) fn texture_and_bytes(&self, mut desc: TextureArgs) -> Option<(Object, u64)> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Texture, &mut desc) };
        (desc.ok != 0).then_some((Object { handle: desc.handle, resource_id: desc.resource_id }, desc.bytes))
    }

    /// A view of a texture (another format, type, levels, slices or
    /// channel order).
    /// A typed buffer view: `width` texels of Metal pixel format `format`
    /// (`bytes` each) over buffer `buffer` from byte `offset` (16-byte
    /// aligned).
    pub(crate) fn buffer_view(&self, buffer: Handle, offset: u64, width: u64, format: u64, bytes: u64) -> Option<Object> {
        let mut a = bridge::BufferViewArgs { buffer, offset, width, format, bytes_per_texel: bytes, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::BufferView, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    pub(crate) fn texture_view(&self, mut desc: ViewArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::View, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// Whether a sampler's LOD bias goes into the Metal sampler; else into
    /// its table entry, which converted shaders read below Apple 10.
    pub(crate) fn native_lod_bias(&self) -> bool {
        self.native_lod_bias
    }

    /// A sampler that heaps can hold.
    pub(crate) fn sampler(&self, mut desc: SamplerArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Sampler, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// Makes the kernels of [`rays`], once; with `trace`, the tests' too.
    pub(crate) fn rays_init(&self, trace: bool) -> Result<(), String> {
        let mut a = bridge::RaysInitArgs { trace: u64::from(trace), times: rays_guard::times(), ok: 0, err: [0; 256] };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::RaysInit, &mut a) };
        if a.ok == 0 { Err(bridge::text(&a.err)) } else { Ok(()) }
    }

    /// An acceleration structure for `most` instances (`top`) or triangles,
    /// with nothing built in it, resident until released.
    pub(crate) fn ray_structure(&self, top: bool, most: u32) -> Option<bridge::RayStructureArgs> {
        let mut a = bridge::RayStructureArgs { kind: u64::from(top), most: u64::from(most), ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::RayStructure, &mut a) };
        (a.ok != 0).then_some(a)
    }

    /// The pipeline archive's counters; with `flush`, after queued
    /// registrations are written as new shards, which it waits for.
    pub(crate) fn archive_stats(&self, flush: bool) -> ArchiveStatsArgs {
        self.archive_flush(u64::from(flush))
    }

    /// [`Self::archive_stats`], after the kinds with at least `least`
    /// registrations waiting (0: none) are written.
    fn archive_flush(&self, least: u64) -> ArchiveStatsArgs {
        let mut a = ArchiveStatsArgs { flush: least, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::ArchiveStats, &mut a) };
        a
    }

    /// The device's Apple GPU family (1010 is family 10), the last one the
    /// bridge knows for any later GPU ([`Self::later_family`]).
    pub(crate) fn gpu_family(&self) -> u64 {
        self.ir_flags(0, 0, None).device_family
    }

    /// Whether the device is of a later family than [`Self::gpu_family`]
    /// can say: for what holds only on the families it was tried on.
    pub(crate) fn later_family(&self) -> bool {
        self.ir_flags(0, 0, None).later != 0
    }

    /// The shader converter's flags for GPU `family` (1007 is Apple 7) at
    /// `MACBOX_METAL_FAST_IR` level `fast` with `MACBOX_METAL_IR_FLAGS` set
    /// to `whole`; and the device's family, the flags this process converts
    /// with and whether the family is a later one.
    pub(crate) fn ir_flags(&self, family: u32, fast: i32, whole: Option<&str>) -> bridge::IrFlagsArgs {
        let text = whole.map(|w| std::ffi::CString::new(w).expect("no NUL"));
        let mut a = bridge::IrFlagsArgs {
            family: u64::from(family),
            fast: i64::from(fast) as u64,
            whole: text.as_ref().map_or(0, |t| t.as_ptr() as u64),
            ..Default::default()
        };
        // SAFETY: the entry's struct; `text` outlives the call.
        unsafe { self.bridge.call(Call::IrFlags, &mut a) };
        a
    }

    /// Settles failed submits `first` and then `second` on an event and a
    /// count of their own, as a submit's completion handler does.
    #[cfg(test)]
    pub(crate) fn fail_serials(&self, first: u64, second: u64) -> bridge::FailSerialsArgs {
        let mut a = bridge::FailSerialsArgs { first, second, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::FailSerials, &mut a) };
        a
    }

    /// Sets the `MACBOX_METAL_ERROR_INFO` level for command buffers made
    /// from now on (`None` keeps it); the level before, and the last GPU
    /// error report the bridge printed since the last call; with `made_up`,
    /// one it prints first for a failed command buffer of made-up encoders.
    #[cfg(test)]
    pub(crate) fn error_info(&self, level: Option<u64>, made_up: bool) -> (u64, String) {
        let mut a = bridge::ErrorInfoArgs {
            level: level.unwrap_or(u64::MAX),
            previous: 0,
            made_up: u64::from(made_up),
            len: 0,
            report: [0; 2048],
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::ErrorInfo, &mut a) };
        let len = (a.len as usize).min(a.report.len());
        let report = String::from_utf8_lossy(&a.report[..len]).into_owned();
        (a.previous, report)
    }

    /// Copies a 2D region of level 0, slice 0 of a shared texture from
    /// (`upload`) or into `memory`, rows `row_bytes` apart, on the CPU.
    #[cfg(test)]
    pub(crate) fn texture_region(&self, texture: Handle, upload: bool, size: (u32, u32), memory: *mut u8, row_bytes: usize) {
        self.texture_level_region(texture, 0, upload, size, memory, row_bytes);
    }

    /// Tests: the present pass drawn into texture `target` (`Call::PresentInto`)
    /// with plane flags `flags`, as with HDR output on at `paper_white` nits
    /// (`Some`) or off; whether it was drawn.
    #[cfg(test)]
    pub(crate) fn present_into(
        &self,
        target: Handle,
        texture: Handle,
        overlay: Handle,
        flags: u64,
        paper_white: Option<f64>,
    ) -> bool {
        let mut a = bridge::PresentIntoArgs {
            target,
            texture,
            overlay,
            flags,
            hdr: u64::from(paper_white.is_some()),
            paper_white: paper_white.unwrap_or(0.0).to_bits(),
            ok: 0,
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::PresentInto, &mut a) };
        a.ok != 0
    }

    /// As [`Self::texture_region`], for level `level`.
    #[cfg(test)]
    pub(crate) fn texture_level_region(&self, texture: Handle, level: u32, upload: bool, size: (u32, u32), memory: *mut u8, row_bytes: usize) {
        let mut a = RegionArgs {
            texture,
            level: u64::from(level),
            write: u64::from(upload),
            width: u64::from(size.0),
            height: u64::from(size.1),
            depth: 1,
            memory: memory as u64,
            row_bytes: row_bytes as u64,
            image_bytes: (row_bytes * size.1 as usize) as u64,
            ..Default::default()
        };
        // SAFETY: the entry's struct; `memory` holds the region's rows.
        unsafe { self.bridge.call(Call::Region, &mut a) };
    }
}

/// The window's layer and what presenting cost.
#[derive(Default)]
struct Presenting {
    /// The window, once it has a layer.
    window: Option<usize>,
    /// When the next try for a layer may come, after a failed one.
    retry: Option<Instant>,
    failures: u32,
    /// Since the last report: frames, CPU in our call, and the first frame's time.
    frames: u64,
    cpu_ns: u64,
    since: Option<Instant>,
    /// Each frame's time since the previous present, for the frame line.
    times: crate::frame_times::FrameTimes,
    size: (u64, u64),
    /// The last present, the counters then, and the time the report after
    /// it took, for the long-frame line.
    last: Option<Instant>,
    sums: [u64; 9],
    report_ns: u64,
}

/// A frame longer than this is written on its own line (`MACBOX_METAL_STATS`).
const LONG_FRAME: Duration = Duration::from_millis(100);

fn frame_sums() -> [u64; 9] {
    let [a, b, c, d, e, f] = queue::phase_sums();
    let [g, h, i] = crate::watch::sums();
    [a, b, c, d, e, f, g, h, i]
}

/// How often the frame line is written.
const REPORT: Duration = Duration::from_secs(5);
/// Frames between checks that the drawable still has the window's size.
pub(crate) const REFIT: u64 = 30;
/// Tries for a layer before presenting stops for the run.
const TRIES: u32 = 20;

/// Every title frame's time (present to present), for the frame line.
static FRAME_NS: AtomicU64 = AtomicU64::new(0);
static HAS_LAYER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAYER_HWND: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LAST_WINDOW_RECT: Mutex<Option<[i32; 4]>> = Mutex::new(None);

impl Metal {
    /// Whether the window's Metal layer has already been attached.
    pub(crate) fn has_layer(&self) -> bool {
        HAS_LAYER.load(Ordering::Acquire)
    }

    /// True when the attached window moved or resized since the last refit
    /// (cheap Win32 query; avoids periodic synchronous AppKit `on_main_thread`
    /// stalls every `REFIT` frames when the window is stationary).
    pub(crate) fn window_changed(&self) -> bool {
        let hwnd = LAYER_HWND.load(Ordering::Acquire);
        if hwnd == 0 {
            return true;
        }
        let mut rect = windows::Win32::Foundation::RECT::default();
        // SAFETY: `hwnd` is the live window handle recorded in `find_layer`.
        let ok = unsafe {
            windows::Win32::UI::WindowsAndMessaging::GetWindowRect(
                windows::Win32::Foundation::HWND(hwnd as *mut std::ffi::c_void),
                &mut rect,
            )
        }
        .is_ok();
        if !ok {
            return false;
        }
        let cur = [rect.left, rect.top, rect.right, rect.bottom];
        let mut last = LAST_WINDOW_RECT.lock().unwrap_or_else(|e| e.into_inner());
        if *last == Some(cur) {
            false
        } else {
            *last = Some(cur);
            true
        }
    }

    /// Shows title frame `frame`, whose shown plane is `size` (width,
    /// height) when known, in MacBox's window.
    /// `flags`: `bridge::PLANE_*` (`crate::hdr`).
    pub(crate) fn present(
        &self,
        frame: u64,
        size: Option<(u32, u32)>,
        texture: Handle,
        overlay: Handle,
        flags: u64,
        refit: bool,
    ) {
        let mut p = self.presenting.lock().unwrap_or_else(|e| e.into_inner());
        if p.window.is_none() && !self.find_layer(&mut p, size) {
            return;
        }
        HAS_LAYER.store(true, Ordering::Release);
        let mut args = PresentArgs { frame, refit: u64::from(refit), texture, overlay, flags, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Present, &mut args) };
        let now = Instant::now();
        let sums = frame_sums();
        if let Some(last) = p.last.replace(now)
            && now - last > LONG_FRAME
            && queue::stats_timing_on()
        {
            let d = |i: usize| sums[i].saturating_sub(p.sums[i]) as f64;
            tracing::info!(
                frame,
                frame_ms = format_args!("{:.0}", (now - last).as_secs_f64() * 1e3),
                present_ms = format_args!("{:.1}", args.cpu_ns as f64 / 1e6),
                report_ms = format_args!("{:.1}", p.report_ns as f64 / 1e6),
                submit_idle_ms = format_args!("{:.1}", d(0) / 1e6),
                upload_ms = format_args!("{:.1}", d(1) / 1e6),
                sync_ms = format_args!("{:.1}", d(2) / 1e6),
                reap_ms = format_args!("{:.1}", d(3) / 1e6),
                resolve_ms = format_args!("{:.1}", d(4) / 1e6),
                complete_ms = format_args!("{:.1}", d(5) / 1e6),
                guard_waits_ms = format_args!("{:.1}", d(6) / 1e3),
                protection_ms = format_args!("{:.1}", d(7) / 1e3),
                exceptions = d(8),
                "metal long frame"
            );
        }
        if queue::stats_timing_on() {
            self.note_gaps();
        }
        (p.sums, p.report_ns) = (sums, 0);
        let since = *p.since.get_or_insert(now);
        p.frames += 1;
        p.times.present(now);
        p.cpu_ns += args.cpu_ns;
        if args.ok != 0 {
            p.size = (args.width, args.height);
        }
        let elapsed = now - since;
        if elapsed >= REPORT {
            let frames = p.frames.max(1) as f64;
            let seconds = elapsed.as_secs_f64();
            FRAME_NS.store((seconds * 1e9 / frames) as u64, Ordering::Relaxed);
            let gpu_ms = GPU_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            let upload_ms = queue::take_upload_ns() as f64 / 1e6 / frames;
            let times = p.times.summary();
            let (bytes, wraps, ..) = memory::counts();
            let (freed_inner, stale_wraps) = memory::take_freed_counts();
            let (drains_given_up, long_drains_after_error) = memory::take_drain_counts();
            crate::descriptor::fill_line();
            crate::texback::log(frames);
            crate::nmt_pages::log(frames);
            crate::hot_pages::log(frames);
            let archive = self.archive_stats(false);
            let stats = std::env::var_os("MACBOX_METAL_STATS").is_some_and(|v| v != "0");
            // Before the summary of the same frames, not after it.
            if stats {
                for line in [crate::rays::line().map(|l| format!("hardware rays since the start: {l}")), crate::rays::window()].into_iter().flatten() {
                    tracing::info!(frame, "{line}");
                }
                for line in rays_guard::lines() {
                    tracing::info!(frame, "hardware rays, {line}");
                }
            }
            tracing::info!(
                frame,
                fps = format_args!("{:.2}", frames / seconds),
                frame_ms = format_args!("{:.1}", seconds * 1e3 / frames),
                p50_ms = format_args!("{:.1}", times.p50_ms),
                p95_ms = format_args!("{:.1}", times.p95_ms),
                p99_ms = format_args!("{:.1}", times.p99_ms),
                max_ms = format_args!("{:.1}", times.max_ms),
                over_100ms = times.stalls,
                gpu_ms = format_args!("{gpu_ms:.1}"),
                upload_ms = format_args!("{upload_ms:.1}"),
                present_ms = format_args!("{:.2}", p.cpu_ns as f64 / 1e6 / frames),
                drawable = format_args!("{}x{}", p.size.0, p.size.1),
                wrapped_mib = bytes >> 20,
                wraps,
                freed_inner,
                stale_wraps,
                stale_binds = texture::take_stale_binds(),
                copy_twins = ?texture::take_twin_counts(),
                late_entries = crate::descriptor::metal::take_late_writes(),
                // Slots whose memory was unmapped, cleared while the GPU had work.
                forgotten_in_flight = crate::descriptor::metal::take_forgotten_in_flight(),
                outside_wraps = crate::unwrapped_views::take(),
                pipelines = ?crate::pipeline::metal::made(),
                refused = ?crate::pipeline::metal::refused(),
                archive_hits = archive.hits,
                archive_misses = archive.misses,
                archive_shards = format_args!("{}+{}", archive.shards_loaded, archive.shards_written),
                dropped = ?crate::list::metal::dropped(),
                dropped_indirect = %crate::list::metal::dropped_indirect(),
                indirect_pass_breaks = crate::list::metal::take_indirect_pass_breaks(),
                barrier_groups = %crate::barrier_groups::take(),
                // mac (`crate::quad_mask`): masked draws with the form that
                // discards, drawn whole while it is not made, skipped.
                quad_draws = ?crate::list::metal::take_quad_draws(),
                // Draws that ask for conservative rasterization: through what
                // stands in for it, and plainly.
                conservative_draws = ?crate::list::metal::take_conservative_draws(),
                clear_passes_saved = crate::clear_merge::take_saved(),
                rect_clears = crate::list::metal::take_rect_clears(),
                empty_dispatches = ?crate::list::metal::take_empty_dispatches(),
                skipped = crate::pipeline::take_pending_skips(),
                skipped_compute = crate::pipeline::take_compute_skips(),
                // Draws and dispatches of pipelines that were refused.
                refused_uses = ?crate::pipeline::take_refused_uses(),
                // 64-bit image atomics: changes between Metal's own and those
                // under locks, and lanes that gave up waiting for a lock.
                atomics64_turns = crate::list::metal::take_atomics64_turns(),
                locks_given_up = pages::take_locks_given_up(),
                lasting_waits = ?crate::pipeline::take_lasting_waits(),
                prewarm = ?crate::pipeline::take_prewarms(),
                gpu_errors = self.errors(),
                refused_streams = queue::refused_streams(),
                drains_given_up,
                long_drains_after_error,
                fences_outlived = crate::fence::take_outlived(),
                completed = self.completed(),
                "metal frame summary"
            );
            if stats {
                tracing::info!(
                    frame,
                    cpu = %queue::take_phase_stats(frames),
                    tex = %texture::debug_stats(),
                    mem = %memory::debug_stats(),
                    shadows = %crate::descriptor::metal::take_shadow_stats(frames),
                    "metal memory breakdown"
                );
                tracing::info!(
                    frame,
                    sync = %crate::descriptor::take_metal_sync_stats(frames),
                    up = %texture::take_upload_stats(frames),
                    watch = %crate::watch::frame_line(frames),
                    "metal cpu breakdown"
                );
                if two_addresses::on() {
                    tracing::info!(frame, "{}", two_addresses::take_line());
                }
                tracing::info!(frame, "{}", p.times.line());
                for line in crate::gpu_gaps::take_lines(frames, crate::pipeline::profile_id::on()) {
                    tracing::info!(frame, "metal: {line}");
                }
            }
            (p.frames, p.cpu_ns, p.since) = (0, 0, Some(now));
            p.times.clear();
            (p.sums, p.report_ns) = (frame_sums(), now.elapsed().as_nanos() as u64);
        }
    }

    /// The largest potential EDR headroom of the displays (`crate::hdr`);
    /// `None` when AppKit could not be asked.
    pub(crate) fn display_headroom(&self) -> Option<f64> {
        use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CMONITORS};
        // Wine's display driver (winemac, which the bridge asks AppKit
        // through) is loaded at the first question about the displays.
        // SAFETY: no preconditions.
        let monitors = unsafe { GetSystemMetrics(SM_CMONITORS) };
        let mut args = DisplayArgs::default();
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Display, &mut args) };
        if args.ok == 0 {
            tracing::warn!("metal: the displays' range could not be asked (winemac is not loaded)");
            return None;
        }
        let (first, max) = (f64::from_bits(args.first_headroom), f64::from_bits(args.max_headroom));
        tracing::info!(monitors, screens = args.screens, first, max, "metal: the displays' potential EDR headroom");
        Some(max)
    }

    /// Names the calling thread in the thread times of `MACBOX_METAL_STATS`:
    /// it does `job` (1: submits, 2: presents) for the title.
    pub(crate) fn note_thread(&self, job: u64) -> bool {
        let mut args = ThreadArgs { job, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Thread, &mut args) };
        args.ok != 0
    }

    /// The CPU time this thread has had (ns).
    pub(crate) fn thread_cpu_ns(&self) -> u64 {
        let mut args = ThreadArgs::default();
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Thread, &mut args) };
        args.cpu_ns
    }

    /// Hands the GPU's gaps since the last call to `crate::gpu_gaps`.
    pub(crate) fn note_gaps(&self) {
        // More than a frame has; the rest comes with the next call.
        let mut gaps = [crate::gpu_gaps::Gap::default(); 64];
        let mut args = GapsArgs { out: gaps.as_mut_ptr() as u64, room: gaps.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct, and room for so many gaps.
        unsafe { self.bridge.call(Call::Gaps, &mut args) };
        crate::gpu_gaps::frame(&gaps[..args.n as usize], args.now, Instant::now());
    }

    /// Tells macOS that the player just did something (`crate::user_activity`).
    pub(crate) fn user_activity(&self) -> bool {
        let mut args = ActivityArgs::default();
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::UserActivity, &mut args) };
        if args.ok == 0 {
            tracing::debug!(code = format_args!("{:#x}", args.code), "metal: macOS did not take the user activity");
        }
        args.ok != 0
    }

    /// Puts a Metal layer on the title's window, or on a window of ours
    /// (the plane's size, else 1280x720). False while there is none yet.
    fn find_layer(&self, p: &mut Presenting, size: Option<(u32, u32)>) -> bool {
        let now = Instant::now();
        if p.failures >= TRIES || p.retry.is_some_and(|at| now < at) {
            return false;
        }
        let (width, height) = size.unwrap_or((1280, 720));
        let hwnd = match crate::host::title_window() {
            Some(hwnd) => hwnd,
            None => match crate::host::window(width, height) {
                Ok(hwnd) => hwnd,
                Err(e) => {
                    p.failures = TRIES;
                    tracing::error!(error = %e, "metal: no window to present to");
                    return false;
                }
            },
        };
        let hdr = crate::hdr::active();
        let [min_nits, max_nits, _] = crate::hdr::nits();
        let mut args = LayerArgs {
            hwnd: hwnd.0 as usize as u64,
            ok: 0,
            width: 0,
            height: 0,
            hdr: u64::from(hdr),
            min_nits: f64::from(min_nits).to_bits(),
            max_nits: f64::from(max_nits).to_bits(),
            paper_white: f64::from(crate::hdr::paper_white()).to_bits(),
            hdr_shown: 0,
            headroom: 0,
            err: [0; 128],
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Layer, &mut args) };
        if args.ok == 0 {
            p.failures += 1;
            p.retry = Some(now + Duration::from_millis(250));
            tracing::warn!(tries = p.failures, "metal: no layer on the window yet: {}", bridge::text(&args.err));
            return false;
        }
        tracing::info!(width = args.width, height = args.height, "metal: presenting through the window's Metal layer");
        if hdr {
            let headroom = f64::from_bits(args.headroom);
            if args.hdr_shown != 0 {
                tracing::info!(headroom, "metal: the layer presents HDR10 (PQ, BT.2020, HDR10 metadata)");
            } else {
                tracing::warn!(
                    headroom,
                    "metal: the window's display shows no extended range: PQ planes are tone-mapped to SDR"
                );
            }
        }
        p.window = Some(hwnd.0 as usize);
        LAYER_HWND.store(hwnd.0 as usize, Ordering::Release);
        let mut rect = windows::Win32::Foundation::RECT::default();
        // SAFETY: `hwnd` is the window we just attached to.
        if unsafe { windows::Win32::UI::WindowsAndMessaging::GetWindowRect(hwnd, &mut rect) }.is_ok() {
            *LAST_WINDOW_RECT.lock().unwrap_or_else(|e| e.into_inner()) =
                Some([rect.left, rect.top, rect.right, rect.bottom]);
        }
        true
    }
}
