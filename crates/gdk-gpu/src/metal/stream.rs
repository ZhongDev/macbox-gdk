//! mac: the plain command stream the Metal library encodes
//! (tools/macos/metal-bridge.sh, `submit`): 64-bit words, each command a
//! header word (kind in bits 0-15, its length in words, header included, in
//! bits 16-31) and its operands. One stream becomes one Metal command
//! buffer, with one bridge call.
//!
//! A dispatch's root arguments (the converter's top-level argument buffer)
//! are copied into the stream's own byte area as it is recorded; their
//! addresses are written into the commands when the stream is sealed, so
//! the area may grow while recording.

use std::sync::Mutex;

/// Command kinds; tools/macos/metal-bridge.sh has the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum Kind {
    /// pipeline, resource heap, sampler heap, arguments address, argument
    /// bytes, groups x y z, threads x y z.
    Dispatch = 1,
    /// Earlier writes are visible to later commands.
    Barrier = 2,
    /// source buffer, source offset, destination buffer, destination offset, bytes.
    Copy = 3,
    /// buffer, offset, bytes, byte value.
    Fill = 4,
    /// A render pass ([`Stream::pass`]).
    Pass = 5,
    EndPass = 6,
    /// pipeline, depth-stencil state (0: none).
    RenderPipeline = 7,
    /// cull, winding, fill, depth bias, slope, clamp (float bits), depth clip.
    Raster = 8,
    Viewports = 9,
    Scissors = 10,
    BlendColor = 11,
    StencilRef = 12,
    /// stage (0 vertex, 1 fragment, 2 mesh, 3 object), arguments
    /// address, bytes, resource heap, sampler heap.
    Args = 13,
    /// primitive, vertex start, vertex count, instances, base instance.
    Draw = 14,
    /// primitive, index count, index type (0 16-bit, 1 32-bit), index
    /// buffer, index offset, instances, base vertex, base instance.
    DrawIndexed = 15,
    /// groups x y z, threads per mesh group x y z.
    DrawMesh = 16,
    /// A buffer's rows into a texture region ([`Stream::upload`]).
    Upload = 17,
    /// A texture region into a buffer's rows ([`Stream::download`]).
    Download = 18,
    /// A draw through a geometry pipeline ([`Stream::draw_geometry`]).
    DrawGeometry = 19,
    /// A texture region into another texture ([`Stream::copy_texture`]).
    CopyTexture = 20,
    /// ExecuteIndirect of one argument ([`Stream::indirect`]).
    Indirect = 21,
    /// The title's vertex buffers ([`Stream::vertex_buffers`]).
    VertexBuffers = 22,
    /// Depth-twin sync between a depth/stencil texture and its compute UAV twin.
    SyncDepth = 23,
    /// Clear a UAV buffer (u32 pattern) or writable texture (2D/2DArray/3D float/uint/sint).
    ClearUav = 25,
    /// GPU-side rectangle-list vertex expansion for an indirect non-indexed draw.
    ExpandRectsIndirect = 26,
    /// Source, destination, active input size and output size.
    SpatialUpscale = 27,
    /// MetalFX temporal (or spatial) upscaling with depth, motion vectors,
    /// exposure, reactive mask, jitter, motion scale, and sharpening.
    TemporalUpscale = 28,
    /// Hardware MSAA ResolveSubresource (color or depth, with non-RT fallback).
    Resolve = 29,
    /// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+):
    /// generates an intermediate frame from `prev_color` and `color` using
    /// depth, motion vectors, and an optional crisp UI overlay.
    #[cfg(test)]
    MetalfxInterpolate = 31,
    /// Rectangles of a render target or depth-stencil texture, by a draw
    /// ([`Stream::clear_rects`]).
    ClearRect = 32,
    /// Compute kernels of `metal::rays` ([`Stream::ray_kernels`]).
    RayKernels = 33,
    /// Bottom-level acceleration structures built ([`Stream::ray_bottoms`]).
    RayBottoms = 34,
    /// A top-level one ([`Stream::ray_top`]).
    RayTop = 35,
    /// The end of a Metal command buffer ([`Stream::commit`]).
    Commit = 36,
}

/// What [`Stream::clear_rects`] writes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RectClear {
    /// A colour as the words of its channels: floats' bits (`kind` 0),
    /// unsigned (1) or signed (2) integers.
    Color { kind: u64, words: [u32; 4] },
    /// The depth, the stencil or both; the plane not named is kept.
    Depth { depth: Option<f32>, stencil: Option<u8> },
}

/// Parameters for [`Stream::metalfx_interpolate`].
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MetalfxInterpolate {
    pub(crate) color: Handle,
    pub(crate) prev_color: Handle,
    pub(crate) depth: Handle,
    pub(crate) motion: Handle,
    pub(crate) ui: Handle,
    pub(crate) output: Handle,
    /// Motion vector scale in input-depth/motion pixel units (NOT output/input).
    pub(crate) motion_scale: [f32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) delta_time: f32,
    pub(crate) near_plane: f32,
    pub(crate) far_plane: f32,
    pub(crate) fov_deg: f32,
    pub(crate) aspect_ratio: f32,
    pub(crate) reset_history: bool,
    pub(crate) depth_reversed: bool,
    pub(crate) ui_composited: bool,
}

/// What an indirect execution runs per record ([`Stream::indirect`]).
pub(crate) enum Indirect<'a> {
    Draw { primitive: u64 },
    Indexed { primitive: u64, wide: bool, index: (Handle, u64) },
    Dispatch { pipeline: Handle, threads: [u64; 3], heaps: (Handle, Handle), arguments: &'a [u8] },
    Mesh { threads: [u64; 3] },
    Geometry { sizes: GeometrySizes, indices: Option<GeometryIndices> },
}

/// A render pass attachment: texture, mip level, array slice, load (0 load,
/// 1 clear, 2 don't care) and store (0 store, 1 don't care).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Attachment {
    pub(crate) texture: Handle,
    pub(crate) level: u16,
    pub(crate) slice: u16,
    pub(crate) load: u8,
    pub(crate) store: u8,
}

impl Attachment {
    fn place(&self) -> u64 {
        u64::from(self.level) | u64::from(self.slice) << 16
    }

    fn actions(&self) -> u64 {
        u64::from(self.load) | u64::from(self.store) << 8
    }
}

/// A Metal shader stage of a render pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum RenderStage {
    Vertex = 0,
    Fragment = 1,
    Mesh = 2,
    /// A geometry pipeline's vertex program (the converter's emulation).
    Object = 3,
}

/// A geometry pipeline's draw sizes (`Metal::render_pipeline`): vertices per
/// object thread group, input triangles per mesh thread group, instances of
/// the geometry program.
pub(crate) type GeometrySizes = [u64; 3];

/// A geometry draw's indices: 16-bit or 32-bit (`wide`), at a GPU address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GeometryIndices {
    pub(crate) wide: bool,
    pub(crate) address: u64,
}

/// Two floats as one word, the first in the low half.
fn pair(a: f32, b: f32) -> u64 {
    u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32
}

/// A handle the library handed out (a retained object), as it sees it.
pub(crate) type Handle = u64;

/// Where a title address resolved when the stream was recorded went in it,
/// to resolve again when it is submitted ([`Stream::resolved`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fix {
    /// `words[handle]` a buffer, `words[offset]` the byte offset in it.
    Place { handle: usize, offset: usize },
    /// `words[word]` a GPU address.
    Gpu { word: usize },
    /// The 8 bytes at byte `byte` of argument unit `unit`: a GPU address.
    Bytes { unit: usize, byte: usize },
    /// The 4 bytes at byte `byte` of argument unit `unit`: a root view's
    /// heap pair index (`pages::pair_index_of(first, id) + uav`).
    PairIndex { unit: usize, byte: usize, first: u32, uav: bool },
    /// The 4 bytes at byte `byte` of argument unit `unit`: a root view's
    /// byte offset in its wrap.
    WrapOffset { unit: usize, byte: usize },
}

/// One argument-buffer fixup collected while building a stage's arguments.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ArgFix {
    Gpu { byte: usize, va: u64, len: u64 },
    PairIndex { byte: usize, va: u64, first: u32, uav: bool },
    WrapOffset { byte: usize, va: u64 },
}

/// A title address (`va`, `len` bytes from it) and where it went.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fixup {
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) fix: Fix,
}

/// Where a title address is: its buffer, the offset in it, the offset in its
/// wrap or span, its GPU address, and its page-table pair's id.
pub(crate) type Place = (Handle, u64, u64, u64, Option<u32>);

impl Fixup {
    /// Where its address is now. A root view's index and offset name the same
    /// address one after the other: it is looked up once (`last_root`).
    #[inline]
    fn resolved(&self, last_root: &mut Option<(u64, Place)>, resolve: &impl Fn(u64, u64, bool) -> Place) -> Place {
        if !matches!(self.fix, Fix::PairIndex { .. } | Fix::WrapOffset { .. }) {
            return resolve(self.va, self.len, false);
        }
        match *last_root {
            Some((va, place)) if va == self.va => place,
            _ => {
                let place = resolve(self.va, self.len, true);
                *last_root = Some((self.va, place));
                place
            }
        }
    }

    /// Writes `now` where it goes in a copy of the stream.
    #[inline]
    fn write(&self, (handle, offset, wrap_offset, gpu, id): Place, words: &mut [u64], bytes: &mut [u128]) {
        let mut at = |unit: usize, byte: usize| {
            // SAFETY: inside the unit run the command kept, as in `Stream::holds`.
            unsafe { bytes.as_mut_ptr().cast::<u8>().add(unit * 16 + byte) }
        };
        match self.fix {
            Fix::Place { handle: h, offset: o } => (words[h], words[o]) = (handle, offset),
            Fix::Gpu { word } => words[word] = gpu,
            // SAFETY: as above.
            Fix::Bytes { unit, byte } => unsafe { at(unit, byte).cast::<u64>().write_unaligned(gpu) },
            Fix::PairIndex { unit, byte, first, uav } => {
                let value = super::pages::pair_index_of(first, id) + u32::from(uav);
                // SAFETY: as above.
                unsafe { at(unit, byte).cast::<u32>().write_unaligned(value) }
            }
            // SAFETY: as above.
            Fix::WrapOffset { unit, byte } => unsafe { at(unit, byte).cast::<u32>().write_unaligned(wrap_offset as u32) },
        }
    }
}

/// A recorded stream.
#[derive(Default)]
pub(crate) struct Stream {
    words: Vec<u64>,
    /// Root-argument bytes, 16-byte aligned per dispatch.
    bytes: Vec<u128>,
    /// (word index of an argument address, its offset in `bytes` in units of 16 bytes).
    patches: Vec<(usize, usize)>,
    commands: usize,
    /// Title addresses its commands name. A title records a list once and
    /// may execute it frames on, after remapping pages behind those
    /// addresses: as on D3D12, an address means what is mapped there when
    /// the GPU runs it, so each is resolved again at submission (resolved
    /// once, a list kept GPU addresses of pages the title had given to
    /// other data: the GPU wrote into it and the title crashed, and
    /// released ones faulted the GPU).
    fixups: Vec<Fixup>,
    /// The first operand word of the last command recorded.
    last_op: usize,
    /// The argument unit the last command kept.
    last_kept: usize,
    /// Whether the most recently pushed command was a barrier (deduplicates consecutive barriers).
    last_barrier: bool,
    /// Whether it gave its memory on and has just what it needs ([`Stream::finish`]).
    trimmed: bool,
    /// Barriers recorded (`super::two_addresses`).
    pub(crate) barriers: u32,
    /// The word its last render pass begins at, and the barriers before it.
    pass_at: (usize, u32),
    /// For [`super::two_addresses::Order`].
    pub(crate) written: Vec<super::two_addresses::Written>,
    pub(crate) arguments: Vec<super::two_addresses::Arguments>,
}

/// What a stream is recorded in.
#[derive(Default)]
struct Room {
    words: Vec<u64>,
    bytes: Vec<u128>,
    patches: Vec<(usize, usize)>,
    fixups: Vec<Fixup>,
}

impl Room {
    fn size(&self) -> usize {
        self.words.capacity() * size_of::<u64>()
            + self.bytes.capacity() * size_of::<u128>()
            + self.patches.capacity() * size_of::<(usize, usize)>()
            + self.fixups.capacity() * size_of::<Fixup>()
    }
}

/// The memory of streams that went, for the next ones, and its bytes in all.
/// A list's stream has some ten to hundreds of KB. Grown there from nothing
/// it moves over and over to memory the system has to find and clear first,
/// where threads that record at once wait for each other: with eight of them
/// that was half and more of a draw whose tables had not changed.
struct Spares(Mutex<(Vec<Room>, usize)>);

static SPARES: Spares = Spares(Mutex::new((Vec::new(), 0)));

impl Spares {
    /// The most kept in all, and of one stream: a frame's streams, but not a
    /// load screen's for ever.
    const MOST: usize = 32 << 20;
    const MOST_OF_ONE: usize = 4 << 20;

    /// The last to come, whose memory the processor's caches may still have.
    fn take(&self) -> Option<Room> {
        let mut spares = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let room = spares.0.pop()?;
        spares.1 -= room.size();
        Some(room)
    }

    fn keep(&self, mut room: Room) {
        let size = room.size();
        if size > Self::MOST_OF_ONE {
            return;
        }
        room.words.clear();
        room.bytes.clear();
        room.patches.clear();
        room.fixups.clear();
        let mut spares = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if spares.1 + size <= Self::MOST {
            spares.1 += size;
            spares.0.push(room);
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.words.capacity() >= Self::SHORT && !self.trimmed && crate::mac_switches::stream_reuse() {
            SPARES.keep(self.take_room());
        }
    }
}

impl Stream {
    /// Words from which on a stream's memory is worth another's while.
    const SHORT: usize = 512;

    fn take_room(&mut self) -> Room {
        Room {
            words: std::mem::take(&mut self.words),
            bytes: std::mem::take(&mut self.bytes),
            patches: std::mem::take(&mut self.patches),
            fixups: std::mem::take(&mut self.fixups),
        }
    }

    /// Before anything is recorded: memory a stream had before, if there is some.
    fn begin(&mut self) {
        if self.words.capacity() == 0 && self.bytes.is_empty() {
            self.find_room();
        }
    }

    #[cold]
    fn find_room(&mut self) {
        if !crate::mac_switches::stream_reuse() {
            return;
        }
        let room = SPARES.take().unwrap_or_else(|| Room { words: Vec::with_capacity(Self::SHORT), ..Room::default() });
        (self.words, self.bytes, self.patches, self.fixups) = (room.words, room.bytes, room.patches, room.fixups);
    }

    /// Nothing more is recorded. A stream that left most of its memory empty
    /// gives it on and keeps what it holds in memory of that size: most lists
    /// are short, and a title may keep one for long.
    pub(crate) fn finish(&mut self) {
        let has = self.words.capacity();
        if has < Self::SHORT || self.words.len() * 2 > has || !crate::mac_switches::stream_reuse() {
            return;
        }
        let room = self.take_room();
        (self.words, self.bytes) = (room.words.clone(), room.bytes.clone());
        (self.patches, self.fixups) = (room.patches.clone(), room.fixups.clone());
        self.trimmed = true;
        SPARES.keep(room);
    }

    /// Encoded header word of a standalone `Kind::Barrier` command.
    pub(crate) const BARRIER_WORD: u64 = Kind::Barrier as u64 | (1u64 << 16);
    /// Header flag on `Kind::Barrier`: texture-only barrier that cannot
    /// synchronize indirect argument buffers (`metal-bridge.sh::K_BARRIER_NO_IND`).
    pub(crate) const BARRIER_NO_INDIRECT_BIT: u64 = 1u64 << 32;
    pub(crate) const BARRIER_NO_INDIRECT_WORD: u64 = Self::BARRIER_WORD | Self::BARRIER_NO_INDIRECT_BIT;
    /// A barrier between all GPU addresses of the same memory, outside a
    /// render pass (`metal-bridge.sh::K_BARRIER_ADDRESSES`).
    pub(crate) const BARRIER_ADDRESSES_WORD: u64 = Self::BARRIER_WORD | 1u64 << 33;

    fn push(&mut self, kind: Kind, operands: &[u64]) {
        self.begin();
        self.last_barrier = matches!(kind, Kind::Barrier);
        self.barriers += u32::from(self.last_barrier);
        self.last_op = self.words.len() + 1;
        let len = operands.len() as u64 + 1;
        self.words.push(kind as u64 | len << 16);
        self.words.extend_from_slice(operands);
        self.commands += 1;
    }

    /// Copies `arguments` into the stream's bytes; their place, for a patch.
    fn keep(&mut self, arguments: &[u8]) -> usize {
        self.begin();
        let at = self.bytes.len();
        self.last_kept = at;
        let (whole, tail) = arguments.as_chunks::<16>();
        // Only the last, partial unit has bytes to zero.
        self.bytes.extend(whole.iter().map(|unit| u128::from_ne_bytes(*unit)));
        if !tail.is_empty() {
            let mut unit = [0; 16];
            unit[..tail.len()].copy_from_slice(tail);
            self.bytes.push(u128::from_ne_bytes(unit));
        }
        at
    }

    /// A compute dispatch of `pipeline` (its thread-group size `threads`)
    /// with the heaps bound at buffers 0 and 1 and `arguments` at 2.
    pub(crate) fn dispatch(
        &mut self,
        pipeline: Handle,
        threads: [u64; 3],
        heaps: (Handle, Handle),
        arguments: &[u8],
        groups: [u32; 3],
    ) {
        let at = self.keep(arguments);
        self.patches.push((self.words.len() + 4, at));
        self.push(
            Kind::Dispatch,
            &[
                pipeline,
                heaps.0,
                heaps.1,
                0,
                arguments.len() as u64,
                u64::from(groups[0]),
                u64::from(groups[1]),
                u64::from(groups[2]),
                threads[0],
                threads[1],
                threads[2],
            ],
        );
    }

    /// The GPU time of the last command, a dispatch, is taken under `number`
    /// (`metal-bridge.sh::K_TIMED`, `super::rays_guard`).
    pub(crate) fn time_last(&mut self, number: u8) {
        self.words[self.last_op - 1] |= 1 << 32 | u64::from(number) << 33;
    }

    pub(crate) fn barrier(&mut self) {
        if !self.last_barrier {
            self.push(Kind::Barrier, &[]);
        } else if let Some(last) = self.words.last_mut() {
            // Upgrade a preceding texture-only barrier to a full barrier.
            *last &= !Self::BARRIER_NO_INDIRECT_BIT;
        }
    }

    /// Texture-only memory barrier: executes identically to [`Stream::barrier`]
    /// at its stream position, while signalling to the Metal encoder that
    /// indirect argument buffers are unaffected so clamp batches may span it.
    pub(crate) fn barrier_no_indirect(&mut self) {
        if !self.last_barrier {
            self.begin();
            self.last_barrier = true;
            self.barriers += 1;
            self.last_op = self.words.len() + 1;
            self.words.push(Self::BARRIER_NO_INDIRECT_WORD);
            self.commands += 1;
        }
    }

    pub(crate) fn copy(&mut self, from: (Handle, u64), to: (Handle, u64), bytes: u64) {
        self.push(Kind::Copy, &[from.0, from.1, to.0, to.1, bytes]);
    }

    /// ExecuteIndirect of one argument: `records` records `stride` bytes
    /// apart at `at` (buffer, offset), or as many of them as the count word
    /// at `count` says; the library clamps them on the GPU before they run
    /// (`widest`: the most groups in x a dispatch runs).
    pub(crate) fn indirect(
        &mut self,
        what: Indirect<'_>,
        at: (Handle, u64),
        stride: u32,
        records: u32,
        count: Option<(Handle, u64)>,
        widest: u32,
    ) {
        let (kind, rest) = match what {
            Indirect::Draw { primitive } => (0, [primitive, 0, 0, 0, 0, 0, 0, 0]),
            Indirect::Indexed { primitive, wide, index } => (1, [primitive, u64::from(wide), index.0, index.1, 0, 0, 0, 0]),
            Indirect::Dispatch { pipeline, threads, heaps, arguments } => {
                let keep = self.keep(arguments);
                // The arguments' address: operand 11, after the header.
                self.patches.push((self.words.len() + 12, keep));
                (2, [pipeline, heaps.0, heaps.1, 0, arguments.len() as u64, threads[0], threads[1], threads[2]])
            }
            Indirect::Mesh { threads } => (3, [threads[0], threads[1], threads[2], 0, 0, 0, 0, 0]),
            Indirect::Geometry { sizes, indices } => match indices {
                None => (4, [sizes[0], sizes[1], sizes[2], 0, 0, 0, 0, 0]),
                Some(i) => (5, [sizes[0], sizes[1], sizes[2], if i.wide { 2 } else { 1 }, i.address, 0, 0, 0]),
            },
        };
        let (count, count_at) = count.unwrap_or((0, 0));
        let words = [
            kind,
            at.0,
            at.1,
            u64::from(stride),
            u64::from(records),
            count,
            count_at,
            u64::from(widest),
            rest[0],
            rest[1],
            rest[2],
            rest[3],
            rest[4],
            rest[5],
            rest[6],
            rest[7],
        ];
        self.push(Kind::Indirect, &words);
    }

    /// Binds vertex buffers for a pipeline with an input layout: per title
    /// slot, the buffer, offset and stride.
    pub(crate) fn vertex_buffers(&mut self, buffers: &[(u32, Handle, u64, u32)]) {
        let mut words = [0u64; 1 + 4 * 16];
        let n = buffers.len().min(16);
        words[0] = n as u64;
        for (i, &(slot, handle, offset, stride)) in buffers[..n].iter().enumerate() {
            let base = 1 + 4 * i;
            words[base] = u64::from(slot);
            words[base + 1] = handle;
            words[base + 2] = offset;
            words[base + 3] = u64::from(stride);
        }
        self.push(Kind::VertexBuffers, &words[..1 + 4 * n]);
    }

    /// Copies `size` texels of `from` (texture, level, slice) at `origin`
    /// into `to` (texture, level, slice) at `at`; same pixel format.
    pub(crate) fn copy_texture(&mut self, from: (Handle, u32, u32), origin: [u32; 3], size: [u32; 3], to: (Handle, u32, u32), at: [u32; 3]) {
        let w = |v: u32| u64::from(v);
        self.push(
            Kind::CopyTexture,
            &[
                from.0,
                w(from.2),
                w(from.1),
                w(origin[0]),
                w(origin[1]),
                w(origin[2]),
                w(size[0]),
                w(size[1]),
                w(size[2]),
                to.0,
                w(to.2),
                w(to.1),
                w(at[0]),
                w(at[1]),
                w(at[2]),
            ],
        );
    }

    pub(crate) fn fill(&mut self, buffer: Handle, offset: u64, bytes: u64, value: u8) {
        self.push(Kind::Fill, &[buffer, offset, bytes, u64::from(value)]);
    }

    pub(crate) fn spatial_upscale(&mut self, src: Handle, dst: Handle, input: [u32; 2], output: [u32; 2]) {
        self.push(Kind::SpatialUpscale, &[src, dst, input[0].into(), input[1].into(), output[0].into(), output[1].into()]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn temporal_upscale(
        &mut self,
        color: Handle,
        depth: Handle,
        motion: Handle,
        exposure: Handle,
        reactive: Handle,
        dst: Handle,
        input: [u32; 2],
        output: [u32; 2],
        max_render: [u32; 2],
        jitter: [f32; 2],
        mv_scale: [f32; 2],
        pre_exposure: f32,
        sharpness: f32,
        flags: u64,
    ) {
        let pack_u32 = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
        let pack_f32 = |lo: f32, hi: f32| pack_u32(lo.to_bits(), hi.to_bits());
        self.push(
            Kind::TemporalUpscale,
            &[
                color,
                depth,
                motion,
                exposure,
                reactive,
                dst,
                pack_u32(input[0], input[1]),
                pack_u32(output[0], output[1]),
                pack_u32(max_render[0], max_render[1]),
                pack_f32(jitter[0], jitter[1]),
                pack_f32(mv_scale[0], mv_scale[1]),
                pack_f32(pre_exposure, sharpness),
                flags,
                0,
            ],
        );
    }

    /// `ResolveSubresource`: resolves multisampled `src` (`src_level`, `src_slice`)
    /// into single-sampled `dst` (`dst_level`, `dst_slice`). `format` is an optional
    /// Metal pixel format override (`0` keeps `src`'s format).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve(
        &mut self,
        src: Handle,
        src_level: u32,
        src_slice: u32,
        dst: Handle,
        dst_level: u32,
        dst_slice: u32,
        format: u64,
        depth: bool,
    ) {
        self.push(
            Kind::Resolve,
            &[
                src,
                u64::from(src_level) | (u64::from(src_slice) << 16),
                dst,
                u64::from(dst_level) | (u64::from(dst_slice) << 16),
                format,
                u64::from(depth),
            ],
        );
    }

    /// Generates an intermediate frame via `MTLFXFrameInterpolator` (macOS 26+),
    /// falling back to a color copy when frame interpolation is unavailable.
    #[cfg(test)]
    pub(crate) fn metalfx_interpolate(&mut self, desc: &MetalfxInterpolate) {
        let flags = u64::from(desc.reset_history)
            | (u64::from(desc.depth_reversed) << 1)
            | (u64::from(desc.ui_composited) << 2);
        self.push(
            Kind::MetalfxInterpolate,
            &[
                flags,
                desc.color,
                desc.prev_color,
                desc.depth,
                desc.motion,
                desc.ui,
                desc.output,
                pair(desc.motion_scale[0], desc.motion_scale[1]),
                pair(desc.jitter[0], desc.jitter[1]),
                pair(desc.delta_time, desc.near_plane),
                pair(desc.far_plane, desc.fov_deg),
                u64::from(desc.aspect_ratio.to_bits()),
                0,
            ],
        );
    }

    /// Begins a render pass on up to 8 colour targets (their clear colours
    /// beside them), a depth and a stencil target; `size` and `samples` (and
    /// `layers`) matter when it has no target.
    pub(crate) fn pass(
        &mut self,
        colors: &[(Attachment, [f32; 4])],
        depth: Option<(Attachment, f32)>,
        stencil: Option<(Attachment, u8)>,
        size: (u32, u32),
        samples: u32,
        layers: u32,
    ) {
        let mut o = [0u64; 52];
        for (i, (a, c)) in colors.iter().take(8).enumerate() {
            o[5 * i..5 * i + 5].copy_from_slice(&[a.texture, a.place(), a.actions(), pair(c[0], c[1]), pair(c[2], c[3])]);
        }
        if let Some((a, clear)) = depth {
            o[40..44].copy_from_slice(&[a.texture, a.place(), a.actions(), u64::from(clear.to_bits())]);
        }
        if let Some((a, clear)) = stencil {
            o[44..48].copy_from_slice(&[a.texture, a.place(), a.actions(), u64::from(clear)]);
        }
        o[48..52].copy_from_slice(&[u64::from(size.0), u64::from(size.1), u64::from(samples), u64::from(layers)]);
        self.push(Kind::Pass, &o);
        self.pass_at = (self.last_op - 1, self.barriers);
    }

    pub(crate) fn end_pass(&mut self) {
        self.push(Kind::EndPass, &[]);
    }

    pub(crate) fn render_pipeline(&mut self, pipeline: Handle, depth_stencil: Handle) {
        self.push(Kind::RenderPipeline, &[pipeline, depth_stencil]);
    }

    /// Cull (`MTLCullMode`), winding (`MTLWinding`), fill
    /// (`MTLTriangleFillMode`), depth bias, slope and clamp, depth clip
    /// (`MTLDepthClipMode`).
    pub(crate) fn raster(&mut self, cull: u64, winding: u64, fill: u64, bias: [f32; 3], clip: u64) {
        let b = bias.map(|f| u64::from(f.to_bits()));
        self.push(Kind::Raster, &[cull, winding, fill, b[0], b[1], b[2], clip]);
    }

    /// Viewports: x, y, width, height, near, far each.
    pub(crate) fn viewports(&mut self, viewports: &[[f32; 6]]) {
        let mut o = vec![viewports.len() as u64];
        for v in viewports {
            o.extend([pair(v[0], v[1]), pair(v[2], v[3]), pair(v[4], v[5])]);
        }
        self.push(Kind::Viewports, &o);
    }

    /// Scissor rectangles: x, y, width, height each.
    pub(crate) fn scissors(&mut self, rects: &[[u32; 4]]) {
        let mut o = vec![rects.len() as u64];
        for r in rects {
            o.extend([u64::from(r[0]) | u64::from(r[1]) << 32, u64::from(r[2]) | u64::from(r[3]) << 32]);
        }
        self.push(Kind::Scissors, &o);
    }

    pub(crate) fn blend_color(&mut self, c: [f32; 4]) {
        self.push(Kind::BlendColor, &[pair(c[0], c[1]), pair(c[2], c[3])]);
    }

    pub(crate) fn stencil_ref(&mut self, front: u32, back: u32) {
        self.push(Kind::StencilRef, &[u64::from(front), u64::from(back)]);
    }

    /// One stage's root arguments (at buffer 2) and heaps (at 0 and 1).
    pub(crate) fn args(&mut self, stage: RenderStage, heaps: (Handle, Handle), arguments: &[u8]) {
        let at = self.keep(arguments);
        self.patches.push((self.words.len() + 2, at));
        self.push(Kind::Args, &[stage as u64, 0, arguments.len() as u64, heaps.0, heaps.1]);
    }

    /// Non-indexed draw: `MTLPrimitiveType`, first vertex, vertices,
    /// instances, first instance.
    pub(crate) fn draw(&mut self, primitive: u64, start: u32, count: u32, instances: u32, base_instance: u32) {
        self.push(
            Kind::Draw,
            &[primitive, u64::from(start), u64::from(count), u64::from(instances), u64::from(base_instance)],
        );
    }

    /// Indexed draw from `index` (buffer, byte offset), 32-bit indices when
    /// `wide`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_indexed(
        &mut self,
        primitive: u64,
        count: u32,
        wide: bool,
        index: (Handle, u64),
        instances: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        self.push(
            Kind::DrawIndexed,
            &[
                primitive,
                u64::from(count),
                u64::from(wide),
                index.0,
                index.1,
                u64::from(instances),
                base_vertex as i64 as u64,
                u64::from(base_instance),
            ],
        );
    }

    /// Mesh thread groups, each of `threads` (the program's group size).
    /// A triangle-list draw through a geometry pipeline with `sizes`:
    /// `count` vertices (or indices) per instance from `first`; indexed
    /// draws add `base_vertex`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_geometry(
        &mut self,
        sizes: GeometrySizes,
        indices: Option<GeometryIndices>,
        count: u32,
        instances: u32,
        first: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        let (kind, address) = indices.map_or((0, 0), |i| (if i.wide { 2 } else { 1 }, i.address));
        self.push(
            Kind::DrawGeometry,
            &[
                kind,
                address,
                u64::from(count),
                u64::from(instances),
                u64::from(first),
                base_vertex as i64 as u64,
                u64::from(base_instance),
                sizes[0],
                sizes[1],
                sizes[2],
            ],
        );
    }

    pub(crate) fn draw_mesh(&mut self, groups: [u32; 3], threads: [u64; 3]) {
        self.push(
            Kind::DrawMesh,
            &[u64::from(groups[0]), u64::from(groups[1]), u64::from(groups[2]), threads[0], threads[1], threads[2]],
        );
    }

    /// Converts/copies between a 2D depth/stencil view and its compute-writable twin.
    /// `mode`: 0 u16->depth, 1 depth->u16, 2 u32->depth, 3 depth->u32, 4 u8->stencil, 5 stencil->u8.
    pub(crate) fn sync_depth(&mut self, mode: u64, src: Handle, dst: Handle, width: u32, height: u32) {
        self.push(Kind::SyncDepth, &[mode, src, dst, u64::from(width), u64::from(height)]);
    }

    /// Clears a UAV buffer (`mode == 0`) or writable texture view (`mode 1..=9`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clear_uav(&mut self, mode: u64, handle: Handle, p2: u64, p3: u64, p4: u64, values: [u32; 4]) {
        self.push(
            Kind::ClearUav,
            &[
                mode,
                handle,
                p2,
                p3,
                p4,
                u64::from(values[0]) | (u64::from(values[1]) << 32),
                u64::from(values[2]) | (u64::from(values[3]) << 32),
            ],
        );
    }

    /// Clears `rects` (x, y, width, height; not empty, inside the level) of
    /// `slices` slices of `at`'s texture from `at.slice` on, with a pass of
    /// its own for each slice, whatever the number of rectangles. Outside a
    /// pass. The rest of the target is kept.
    pub(crate) fn clear_rects(&mut self, at: Attachment, slices: u32, what: RectClear, rects: &[[u32; 4]]) {
        let (what, words) = match what {
            RectClear::Color { kind, words } => (kind, words),
            RectClear::Depth { depth, stencil } => (
                4 | u64::from(depth.is_some()) | u64::from(stencil.is_some()) << 1,
                [depth.unwrap_or(0.0).to_bits(), u32::from(stencil.unwrap_or(0)), 0, 0],
            ),
        };
        let two = |a: u32, b: u32| u64::from(a) | u64::from(b) << 32;
        // A command's length has 16 bits.
        for rects in rects.chunks(16384) {
            let mut o = vec![what, at.texture, at.place(), u64::from(slices), two(words[0], words[1]), two(words[2], words[3])];
            o.extend(rects.iter().flat_map(|r| [two(r[0], r[1]), two(r[2], r[3])]));
            self.push(Kind::ClearRect, &o);
        }
    }

    /// Schedules GPU-side rectangle-list vertex expansion before the open pass
    /// for the immediately following indirect draw (indexed or non-indexed) of
    /// `records` records, at most `max_rects` rectangles each, and binds the
    /// expanded vertex buffer at `slot` during the pass. With more than one
    /// record every slot's `max_rects` must be the same: it is the distance
    /// between the records' vertices.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expand_rects_indirect(
        &mut self,
        slot: u32,
        src_buf: Handle,
        src_off: u64,
        stride: u32,
        src_verts: u32,
        (max_rects, records): (u32, u32),
        index: Option<(Handle, u64, bool)>,
        elems: &[u64],
    ) {
        let n = elems.len().min(16);
        let mut words = [0u64; 8 + 16];
        let (idx_buf, idx_off, flags) = match index {
            Some((h, off, wide)) => (h, off, (1u64 << 33) | (u64::from(wide) << 32)),
            None => (0, 0, 0),
        };
        words[0] = u64::from(slot) | flags;
        words[1] = src_buf;
        words[2] = src_off;
        words[3] = u64::from(stride) | (u64::from(src_verts) << 32);
        words[4] = u64::from(max_rects) | (u64::from(records.max(1)) << 32);
        words[5] = n as u64;
        words[6] = idx_buf;
        words[7] = idx_off;
        words[8..8 + n].copy_from_slice(&elems[..n]);
        self.push(Kind::ExpandRectsIndirect, &words[..8 + n]);
    }

    /// Copies rows from `buffer` at `offset` (`row` bytes apart, `image`
    /// bytes per depth slice) into `size` texels of `texture`'s level and
    /// slice at `origin`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(
        &mut self,
        buffer: Handle,
        offset: u64,
        row: u64,
        image: u64,
        texture: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
    ) {
        let o = origin.map(u64::from);
        let n = size.map(u64::from);
        self.push(
            Kind::Upload,
            &[buffer, offset, row, image, texture, u64::from(level), u64::from(slice), o[0], o[1], o[2], n[0], n[1], n[2]],
        );
    }

    /// Copies `size` texels of `texture`'s level and slice at `origin` into
    /// `buffer` at `offset`, `row` bytes apart (`image` per depth slice).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download(
        &mut self,
        texture: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
        buffer: Handle,
        offset: u64,
        row: u64,
        image: u64,
    ) {
        let o = origin.map(u64::from);
        let n = size.map(u64::from);
        self.push(
            Kind::Download,
            &[texture, u64::from(level), u64::from(slice), o[0], o[1], o[2], n[0], n[1], n[2], buffer, offset, row, image],
        );
    }

    /// Header bit 32 of an upload or a download: it copies the stencil plane
    /// (`metal-bridge.sh::K_COPY_STENCIL_PLANE`).
    const COPY_STENCIL_PLANE_BIT: u64 = 1u64 << 32;

    /// The last command, an [`Stream::upload`] or [`Stream::download`] of a
    /// combined depth-stencil texture, copies its stencil plane, one byte a
    /// texel, not its depth plane.
    pub(crate) fn stencil_plane(&mut self) {
        let header = &mut self.words[self.last_op - 1];
        debug_assert!([Kind::Upload as u64, Kind::Download as u64].contains(&(*header & 0xffff)));
        *header |= Self::COPY_STENCIL_PLANE_BIT;
    }

    /// Kernels of `metal::rays` with their arguments at `arguments` (buffer,
    /// offset), as `rays::Step` encodes each: which one and how, and its
    /// threads or the thread groups at `level`.
    pub(crate) fn ray_kernels(&mut self, arguments: (Handle, u64), level: (Handle, u64), steps: &[[u64; 2]]) {
        let mut o = vec![arguments.0, arguments.1, level.0, level.1];
        o.extend(steps.iter().flatten());
        self.push(Kind::RayKernels, &o);
    }

    /// Builds bottom-level structures, each (structure, triangles, their
    /// offset in `corners`, its offset in `scratch`), perhaps at once.
    pub(crate) fn ray_bottoms(&mut self, corners: Handle, scratch: Handle, builds: &[[u64; 4]]) {
        let mut o = vec![corners, scratch];
        o.extend(builds.iter().flatten());
        self.push(Kind::RayBottoms, &o);
    }

    /// Builds top-level `structure` of at most `most` instances from
    /// indirect instance descriptors and their count.
    pub(crate) fn ray_top(&mut self, structure: Handle, most: u32, instances: (Handle, u64), count: (Handle, u64), scratch: (Handle, u64)) {
        self.push(
            Kind::RayTop,
            &[structure, u64::from(most), instances.0, instances.1, count.0, count.1, scratch.0, scratch.1],
        );
    }

    /// What was recorded so far goes to the GPU as a command buffer of its
    /// own, and what follows as another after it.
    pub(crate) fn commit(&mut self) {
        self.push(Kind::Commit, &[]);
    }

    /// A word the bridge refuses.
    #[cfg(test)]
    pub(crate) fn no_command(&mut self) {
        self.words.push(0);
        self.commands += 1;
    }

    /// Commands recorded.
    #[cfg(test)]
    pub(crate) fn commands(&self) -> usize {
        self.commands
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.commands == 0
    }

    /// The last command's operands `handle` and `offset` (a buffer and an
    /// offset in it) hold where title address `va` (`len` bytes) is.
    pub(crate) fn fix_place(&mut self, handle: usize, offset: usize, va: u64, len: u64) {
        let fix = Fix::Place { handle: self.last_op + handle, offset: self.last_op + offset };
        self.fixups.push(Fixup { va, len, fix });
    }

    /// The last command, an indirect call, reads the `len` bytes at `va` in
    /// the buffer its operand `handle` names. A draw's are read as its pass
    /// begins.
    pub(crate) fn reads_arguments(&mut self, handle: usize, va: u64, len: u64) {
        let dispatch = self.words[self.last_op] == 2;
        let (at, step) = if dispatch { (self.last_op - 1, self.barriers) } else { self.pass_at };
        self.arguments.push(super::two_addresses::Arguments {
            va,
            len,
            buffer: self.last_op + handle,
            step,
            at,
        });
    }

    /// The last command's operand `operand` holds title address `va`'s GPU
    /// address.
    pub(crate) fn fix_gpu(&mut self, operand: usize, va: u64, len: u64) {
        self.fixups.push(Fixup { va, len, fix: Fix::Gpu { word: self.last_op + operand } });
    }

    /// The last command's argument bytes hold these title-address fixups.
    pub(crate) fn fix_bytes(&mut self, fixes: &[ArgFix]) {
        let unit = self.last_kept;
        for &f in fixes {
            let (va, len, fix) = match f {
                ArgFix::Gpu { byte, va, len } => (va, len, Fix::Bytes { unit, byte }),
                ArgFix::PairIndex { byte, va, first, uav } => (va, 1, Fix::PairIndex { unit, byte, first, uav }),
                ArgFix::WrapOffset { byte, va } => (va, 1, Fix::WrapOffset { unit, byte }),
            };
            self.fixups.push(Fixup { va, len, fix });
        }
    }

    /// The stream as it runs now: when a title address it names resolves
    /// elsewhere than recorded (`resolve`: `(va, len, root_view)` -> [`Place`]),
    /// its words and argument bytes with every one written in, the
    /// argument addresses sealed to those bytes; `None` when nothing moved.
    /// Valid while the returned bytes live.
    ///
    /// Every address is resolved, in order, whether one moved or not: what
    /// it is in is pinned by that (`super::memory::collecting`). Nothing is
    /// copied before the first that moved.
    pub(crate) fn resolved(&self, resolve: impl Fn(u64, u64, bool) -> Place) -> Option<(Vec<u64>, Vec<u128>)> {
        let mut last_root = None;
        let mut copy: Option<(Vec<u64>, Vec<u128>)> = None;
        for f in &self.fixups {
            let now = f.resolved(&mut last_root, &resolve);
            if copy.is_none() && self.holds(f, now) {
                continue;
            }
            // From here on every one is written, as recorded or not.
            let (words, bytes) = copy.get_or_insert_with(|| (self.words.clone(), self.bytes.clone()));
            f.write(now, words, bytes);
        }
        copy.map(|(words, bytes)| self.seal_copy(words, bytes))
    }

    /// Tests only: [`Stream::resolved`] by a list of where all of them are
    /// now, as it was, to compare with.
    #[cfg(test)]
    pub(crate) fn resolved_by_list(&self, resolve: impl Fn(u64, u64, bool) -> Place) -> Option<(Vec<u64>, Vec<u128>)> {
        let mut last_root = None;
        let now: Vec<Place> = self.fixups.iter().map(|f| f.resolved(&mut last_root, &resolve)).collect();
        if self.fixups.iter().zip(&now).all(|(f, &now)| self.holds(f, now)) {
            return None;
        }
        let (mut words, mut bytes) = (self.words.clone(), self.bytes.clone());
        for (f, &now) in self.fixups.iter().zip(&now) {
            f.write(now, &mut words, &mut bytes);
        }
        Some(self.seal_copy(words, bytes))
    }

    /// Whether the stream has `now` where `f` says, as recorded.
    fn holds(&self, f: &Fixup, (handle, offset, wrap_offset, gpu, id): Place) -> bool {
        // SAFETY: inside the unit run the command kept (8 bytes at a root
        // parameter's offset, 4 at a root constant's).
        let at = |unit: usize, byte: usize| unsafe { self.bytes.as_ptr().cast::<u8>().add(unit * 16 + byte) };
        match f.fix {
            Fix::Place { handle: h, offset: o } => self.words[h] == handle && self.words[o] == offset,
            Fix::Gpu { word } => self.words[word] == gpu,
            // SAFETY: as above.
            Fix::Bytes { unit, byte } => unsafe { at(unit, byte).cast::<u64>().read_unaligned() == gpu },
            // SAFETY: as above.
            Fix::PairIndex { unit, byte, first, uav } => unsafe {
                at(unit, byte).cast::<u32>().read_unaligned() == super::pages::pair_index_of(first, id) + u32::from(uav)
            },
            // SAFETY: as above.
            Fix::WrapOffset { unit, byte } => unsafe { at(unit, byte).cast::<u32>().read_unaligned() == wrap_offset as u32 },
        }
    }

    /// `words` and `bytes`, copies of the stream's, with the argument
    /// addresses of `bytes`.
    fn seal_copy(&self, mut words: Vec<u64>, bytes: Vec<u128>) -> (Vec<u64>, Vec<u128>) {
        let base = bytes.as_ptr() as u64;
        for &(word, at) in &self.patches {
            words[word] = base + at as u64 * 16;
        }
        (words, bytes)
    }

    /// The words as they are: sealed once [`Stream::sealed`] ran and nothing
    /// was recorded since.
    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    /// The words, with the argument addresses written in: valid while
    /// `self` lives unchanged (its buffers do not move when it does).
    pub(crate) fn sealed(&mut self) -> &[u64] {
        let base = self.bytes.as_ptr() as u64;
        for &(word, at) in &self.patches {
            self.words[word] = base + at as u64 * 16;
        }
        &self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Argument bytes are kept as they are, the rest of their last 16 zero,
    /// also in memory a stream used before.
    #[test]
    fn kept_arguments_are_padded_with_zeros() {
        let mut s = Stream::default();
        let arguments: Vec<u8> = (0..4097usize).map(|i| (i % 255) as u8 + 1).collect();
        for len in (0..=65).chain([127, 128, 129, 4095, 4096, 4097]) {
            s.bytes.clear();
            s.bytes.resize(300, u128::MAX);
            s.bytes.truncate(3);
            let at = s.keep(&arguments[..len]);
            assert_eq!((at, s.last_kept, s.bytes.len()), (3, 3, 3 + len.div_ceil(16)), "{len}");
            let kept: Vec<u8> = s.bytes[at..].iter().flat_map(|unit| unit.to_ne_bytes()).collect();
            assert_eq!(kept[..len], arguments[..len], "{len}");
            assert!(kept[len..].iter().all(|&b| b == 0), "{len}: the padding");
            assert!(s.bytes[..at].iter().all(|&unit| unit == u128::MAX), "{len}: what was there");
        }
    }

    /// `n` commands that name `of`, each in every part of the stream.
    fn some(n: u64, of: u64) -> Stream {
        let mut s = Stream::default();
        for i in 0..n {
            s.copy((of, i), (of + 1, i * 16), 32);
            s.fix_place(0, 1, of << 20 | i, 32);
            s.dispatch(of, [i, 1, 1], (3, 4), &vec![(of + i) as u8; 8 + i as usize % 60], [1, 1, 1]);
            s.fix_bytes(&[ArgFix::Gpu { byte: 0, va: i, len: of }]);
        }
        s
    }

    fn held(s: &Stream) -> (Vec<u64>, Vec<u128>, Vec<(usize, usize)>, String) {
        (s.words.clone(), s.bytes.clone(), s.patches.clone(), format!("{:?}", s.fixups))
    }

    /// A stream holds what was recorded in it and nothing else, in whosever
    /// memory, also once its own went on to another.
    #[test]
    fn streams_that_pass_their_memory_on_hold_only_their_own() {
        let kinds: [(u64, u64); 3] = [(2000, 7), (3, 9), (300, 11)];
        let expected = kinds.map(|(n, of)| held(&some(n, of)));
        for ((n, of), (words, bytes, patches, _)) in kinds.iter().zip(&expected) {
            let units: u64 = (0..*n).map(|i| (8 + i % 60).div_ceil(16)).sum();
            assert_eq!((patches.len() as u64, bytes.len() as u64), (*n, units), "{of}");
            assert_eq!((words[1], bytes[0] as u8), (*of, *of as u8));
        }
        std::thread::scope(|scope| {
            for t in 0..4 {
                let expected = &expected;
                scope.spawn(move || {
                    let mut kept = std::collections::VecDeque::new();
                    for round in 0..60 {
                        let kind = (round * 5 + t) % 3;
                        let mut s = some(kinds[kind].0, kinds[kind].1);
                        if round % 2 == 0 {
                            s.finish();
                            let (has, needs) = (s.words.capacity(), s.words.len());
                            assert!(has < Stream::SHORT || has < needs * 2, "{has} words of memory for {needs}");
                        }
                        assert!(held(&s) == expected[kind], "round {round}");
                        kept.push_back((s, kind));
                        if kept.len() > 3 {
                            let (s, kind) = kept.pop_front().unwrap();
                            assert!(held(&s) == expected[kind], "round {round}: one kept");
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn memory_kept_for_streams_is_empty_and_bounded() {
        let spares = Spares(Mutex::new((Vec::new(), 0)));
        assert!(spares.take().is_none());
        let room = |words: usize| Room { words: vec![1; words], bytes: vec![2; 9], ..Room::default() };
        spares.keep(room(1000));
        spares.keep(room(Spares::MOST_OF_ONE / 8));
        let found = spares.take().expect("the first");
        assert_eq!((found.words.len(), found.bytes.len()), (0, 0));
        assert!(found.words.capacity() >= 1000 && found.bytes.capacity() >= 9);
        assert!(spares.take().is_none(), "one as large as that goes");
        assert_eq!(spares.0.lock().unwrap().1, 0);
        (0..100).for_each(|_| spares.keep(room(1 << 17)));
        let (kept, size) = &*spares.0.lock().unwrap();
        assert_eq!(*size, kept.iter().map(Room::size).sum::<usize>());
        assert_eq!(kept.len(), Spares::MOST / room(1 << 17).size());
    }

    #[test]
    fn title_addresses_resolve_again_at_submission() {
        let mut s = Stream::default();
        s.copy((7, 0x10), (8, 0x20), 32);
        s.fix_place(0, 1, 0x1000, 32);
        s.fix_place(2, 3, 0x2000, 32);
        let mut args = [0u8; 24];
        args[8..16].copy_from_slice(&0xaaaa_0000u64.to_le_bytes());
        s.dispatch(9, [64, 1, 1], (3, 4), &args, [1, 1, 1]);
        s.fix_bytes(&[ArgFix::Gpu { byte: 8, va: 0x3000, len: 4 }]);
        // Where they were recorded: nothing to patch.
        let same = |va: u64, _len: u64, _root: bool| match va {
            0x1000 => (7, 0x10, 0x10, 0, None),
            0x2000 => (8, 0x20, 0x20, 0, None),
            _ => (0, 0, 0, 0xaaaa_0000, None),
        };
        assert!(s.resolved(same).is_none());
        // The destination remapped: its place and the root view move.
        let moved = |va: u64, _len: u64, _root: bool| match va {
            0x1000 => (7, 0x10, 0x10, 0, None),
            0x2000 => (11, 0x40, 0x40, 0, None),
            _ => (0, 0, 0, 0xbbbb_0000, None),
        };
        let (words, bytes) = s.resolved(moved).expect("patched");
        assert_eq!(&words[1..5], &[7, 0x10, 11, 0x40], "the copy's destination");
        // The dispatch's argument address points into the patched bytes.
        let dispatch = 6;
        assert_eq!(words[dispatch + 4], bytes.as_ptr() as u64);
        // SAFETY: the first unit's 8 bytes at byte 8.
        let gpu = unsafe { bytes.as_ptr().cast::<u8>().add(8).cast::<u64>().read_unaligned() };
        assert_eq!(gpu, 0xbbbb_0000, "the root view's GPU address");
    }

    #[test]
    fn root_view_pair_and_offset_resolve_again_at_submission() {
        let mut s = Stream::default();
        let mut args = [0u8; 16];
        // Pair index for id=5 (first=100, uav=true -> 100 + 2*5 + 1 = 111) and offset 0x40.
        args[0..4].copy_from_slice(&111u32.to_le_bytes());
        args[4..8].copy_from_slice(&0x40u32.to_le_bytes());
        s.dispatch(9, [64, 1, 1], (3, 4), &args, [1, 1, 1]);
        s.fix_bytes(&[
            ArgFix::PairIndex { byte: 0, va: 0x4000, first: 100, uav: true },
            ArgFix::WrapOffset { byte: 4, va: 0x4000 },
        ]);
        assert!(s.resolved(|_, _, root| { assert!(root); (1, 0x10040, 0x40, 0, Some(5)) }).is_none());
        let (_, bytes) = s.resolved(|_, _, root| { assert!(root); (2, 0x20080, 0x80, 0, Some(9)) }).expect("patched");
        // SAFETY: the first unit's two dwords at bytes 0 and 4.
        let pair = unsafe { bytes.as_ptr().cast::<u32>().read_unaligned() };
        // SAFETY: as above.
        let offset = unsafe { bytes.as_ptr().cast::<u32>().add(1).read_unaligned() };
        assert_eq!((pair, offset), (119, 0x80));
    }

    /// Whatever moves, first, last or in between, the copy is the one made
    /// from a list of all, every address is asked once and in the same order,
    /// and nothing is copied if nothing moved.
    #[test]
    fn addresses_resolved_in_place_give_what_a_list_of_them_gave() {
        let mut s = Stream::default();
        let place = |va: u64| (va + 1, va + 2, va + 3, va << 8, Some(va as u32));
        let mut args = [0u8; 32];
        for (n, va) in (0..4u64).map(|n| (n, 0x1000 * (n + 1))) {
            let (own, root) = (va + 0x10, va + 0x20);
            s.copy((place(va).0, place(va).1), (place(own).0, place(own).1), 32);
            s.fix_place(0, 1, va, 32);
            s.fix_place(2, 3, own, 32);
            args[..8].copy_from_slice(&place(own).3.to_le_bytes());
            args[8..12].copy_from_slice(&(super::super::pages::pair_index_of(100, place(root).4) + 1).to_le_bytes());
            args[12..16].copy_from_slice(&(place(root).2 as u32).to_le_bytes());
            args[16..20].copy_from_slice(&(place(va).2 as u32).to_le_bytes());
            s.dispatch(9 + n, [64, 1, 1], (3, 4), &args, [1, 1, 1]);
            s.fix_bytes(&[
                ArgFix::Gpu { byte: 0, va: own, len: 4 },
                ArgFix::PairIndex { byte: 8, va: root, first: 100, uav: true },
                ArgFix::WrapOffset { byte: 12, va: root },
                ArgFix::WrapOffset { byte: 16, va },
            ]);
        }
        // Without the argument bytes' own address, which no two copies share.
        let plain = |copy: Option<(Vec<u64>, Vec<u128>)>| {
            copy.map(|(mut words, bytes)| {
                for &(word, at) in &s.patches {
                    assert_eq!(words[word], bytes.as_ptr() as u64 + at as u64 * 16);
                    words[word] = 0;
                }
                (words, bytes)
            })
        };
        let addresses: Vec<u64> = (1..=4).flat_map(|n| [0, 0x10, 0x20].map(|k| 0x1000 * n + k)).collect();
        // Nothing, each alone, then more and more of them.
        let one = (0..addresses.len()).map(|k| vec![addresses[k]]);
        let many = (1..=addresses.len()).map(|n| addresses[addresses.len() - n..].to_vec());
        for gone in std::iter::once(Vec::new()).chain(one).chain(many) {
            let asked = [const { std::cell::RefCell::new(Vec::new()) }; 2];
            let resolve = |list: usize, va: u64, root: bool| {
                asked[list].borrow_mut().push((va, root));
                place(if gone.contains(&va) { va + 0x77_0000 } else { va })
            };
            let now = plain(s.resolved(|va, _, root| resolve(0, va, root)));
            let before = plain(s.resolved_by_list(|va, _, root| resolve(1, va, root)));
            assert_eq!(now.is_some(), !gone.is_empty(), "{gone:x?}");
            assert!(now == before, "{gone:x?}");
            assert_eq!(asked[0], asked[1], "{gone:x?}");
            assert_eq!(asked[0].borrow().len(), 4 * 5, "a root view's address is asked once");
        }
    }

    #[test]
    fn commands_are_framed_and_argument_addresses_sealed_in() {
        let mut s = Stream::default();
        s.fill(7, 64, 128, 0xab);
        s.dispatch(9, [64, 1, 1], (3, 4), &[1u8; 20], [2, 1, 1]);
        s.barrier();
        s.copy((7, 0), (8, 16), 32);
        assert_eq!(s.commands(), 4);
        let base = s.bytes.as_ptr() as u64;
        let w = s.sealed().to_vec();
        assert_eq!(w[0], 4 | 5 << 16);
        assert_eq!(&w[1..5], &[7, 64, 128, 0xab]);
        assert_eq!(w[5], 1 | 12 << 16);
        assert_eq!(&w[6..9], &[9, 3, 4]);
        assert_eq!(w[9], base);
        assert_eq!(w[10], 20);
        assert_eq!(&w[11..17], &[2, 1, 1, 64, 1, 1]);
        assert_eq!(w[17], 2 | 1 << 16);
        assert_eq!(w[18], 3 | 6 << 16);
        // SAFETY: the sealed address points at the stream's own bytes.
        let copied = unsafe { std::slice::from_raw_parts(w[9] as *const u8, 20) };
        assert_eq!(copied, &[1u8; 20]);
    }

    /// The rectangles of a clear are one command, and more than its length
    /// can say are several.
    #[test]
    fn rectangle_clears_are_framed_and_split_at_the_longest_command() {
        let mut s = Stream::default();
        let at = Attachment { texture: 9, level: 2, slice: 3, ..Default::default() };
        s.clear_rects(at, 1, RectClear::Color { kind: 1, words: [1, 2, 3, 4] }, &[[5, 6, 7, 8], [9, 10, 11, 12]]);
        let two = |a: u64, b: u64| a | b << 32;
        assert_eq!(
            s.words(),
            &[32 | 11 << 16, 1, 9, 2 | 3 << 16, 1, two(1, 2), two(3, 4), two(5, 6), two(7, 8), two(9, 10), two(11, 12)]
        );
        for (depth, stencil, what) in [(Some(0.5), None, 5), (None, Some(7), 6), (Some(0.5), Some(7), 7)] {
            let mut s = Stream::default();
            s.clear_rects(at, 1, RectClear::Depth { depth, stencil }, &[[0, 0, 1, 1]]);
            assert_eq!(s.words()[1], what);
            let bits = depth.unwrap_or(0.0f32).to_bits();
            assert_eq!(s.words()[5], two(u64::from(bits), u64::from(stencil.unwrap_or(0))));
        }
        let mut s = Stream::default();
        s.clear_rects(at, 1, RectClear::Color { kind: 0, words: [0; 4] }, &vec![[0, 0, 1, 1]; 16385]);
        assert_eq!(s.commands(), 2);
        assert_eq!(s.words()[0] >> 16, 7 + 2 * 16384);
        assert_eq!(s.words()[7 + 2 * 16384] >> 16, 9);
    }

    #[test]
    fn ray_commands_are_framed() {
        let mut s = Stream::default();
        s.ray_kernels((1, 2), (3, 4), &[[5, 6], [7, 8]]);
        s.ray_bottoms(9, 10, &[[11, 12, 13, 14]]);
        s.ray_top(15, 16, (17, 18), (19, 20), (21, 22));
        let words: Vec<u64> = [33 | 9 << 16].into_iter().chain(1..=8).chain([34 | 7 << 16]).chain(9..=14).chain([35 | 9 << 16]).chain(15..=22).collect();
        assert_eq!(s.words(), words);
    }

    #[test]
    fn barrier_no_indirect_flag_and_upgrade() {
        let mut s = Stream::default();
        s.barrier_no_indirect();
        s.barrier_no_indirect();
        assert_eq!(s.words(), &[Stream::BARRIER_NO_INDIRECT_WORD]);
        // A full barrier immediately following upgrades the word in place.
        s.barrier();
        assert_eq!(s.words(), &[Stream::BARRIER_WORD]);
        // A texture-only barrier after a full barrier does not downgrade it.
        s.barrier_no_indirect();
        assert_eq!(s.words(), &[Stream::BARRIER_WORD]);
        // After another command, a fresh texture-only barrier carries the bit.
        s.fill(7, 0, 16, 0);
        s.barrier_no_indirect();
        assert_eq!(s.words().last().copied(), Some(Stream::BARRIER_NO_INDIRECT_WORD));
    }
}
