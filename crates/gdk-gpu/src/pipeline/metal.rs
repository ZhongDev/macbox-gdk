//! mac: a title pipeline as a Metal pipeline (`MACBOX_GPU=metal`).
//!
//! The same stages and root signature as the D3D12 path (`super::layout`);
//! each stage's part of the root signature goes into that stage's DXIL
//! container, and Apple's shader converter turns the containers into Metal
//! programs (`crate::metal`). The render state becomes Metal's: target
//! formats and blending in the pipeline, depth and stencil in a state of
//! their own, and the rasterizer state the recorder sets with each draw.
//!
//! Rectangle lists take the geometry shader the D3D12 path gives them
//! (`gdk_shader::emit::rectangle_gs`), run through the converter's
//! geometry emulation: the vertex shader as an object program, the geometry
//! shader as a mesh program. Quads are drawn as triangle lists, as on the
//! D3D12 path.
//!
//! Conservative rasterization, which Apple's GPUs have not, is dropped (said
//! once for each pipeline) unless `MACBOX_CONSERVATIVE_GRID=1`: then triangle
//! lists of pipelines without targets whose pixel program runs the same all
//! over a triangle go through a geometry shader too, which draws a shape over
//! every pixel the triangle touches (`gdk_shader::emit::conservative_gs`).
//!
//! Input layouts are Metal's vertex fetch (`metal-bridge.sh`): each element
//! by its semantic, the title's slot at buffer 6 + slot, strides with each
//! draw's buffers. A rectangle list drawn with an input layout is expanded
//! into triangles (`crate::primitive::expand_rects`), on rectangle- and
//! triangle-type pipelines ([`takes_rect_lists`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gdk_shader::emit::root::{Visibility, with_root_signature};
use windows::Win32::Graphics::Direct3D12::*;

use super::Shader;
use super::host::{GraphicsState, QUADS, RECTANGLES, host_blend};
use super::layout::{Layout, layout};
use crate::metal::format::{self, mtl};
use crate::metal::stream::GeometrySizes;
use crate::metal::{DepthArgs, Handle, Program, RenderPipeline, RenderTargets, VertexInput, blend_word};

/// What a draw sets besides the pipeline: `MTLCullMode`, `MTLWinding`,
/// `MTLTriangleFillMode`, depth bias, slope and clamp, `MTLDepthClipMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Raster {
    pub(crate) cull: u64,
    pub(crate) winding: u64,
    pub(crate) fill: u64,
    pub(crate) bias: [f32; 3],
    pub(crate) clip: u64,
}

/// [`MetalPipeline::ray_time`] of a compute program translated to `dxil`:
/// none without a query, or where it asks whatever the host says.
fn ray_time(shader: &super::Shader, dxil: &[u8]) -> Option<u8> {
    let options = shader.options.unwrap_or_else(crate::runtime_options);
    let chooses = options.hw_rays == gdk_shader::rays::HwRays::Auto && gdk_shader::rays::has_query(dxil);
    chooses.then(|| crate::metal::rays_guard::number_of(&shader.hash)).flatten()
}

/// A title pipeline on Metal.
pub(crate) struct MetalPipeline {
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    /// The compute or render pipeline.
    pub(crate) handle: Handle,
    /// A compute program's or a mesh program's thread-group size.
    pub(crate) threads: [u64; 3],
    /// A compute program that makes a ray query (`crate::mac_switches::hw_rays`):
    /// structure builds that wait are recorded before it.
    pub(crate) ray_query: bool,
    /// The number its dispatches are timed under (`crate::metal::rays_guard`).
    pub(crate) ray_time: Option<u8>,
    /// The depth-stencil state (0: none, for compute).
    pub(crate) depth: Handle,
    /// Whether it was made for passes with a depth or stencil target.
    pub(crate) depth_target: bool,
    pub(crate) raster: Raster,
    /// Where each stage's bindings are (the stages in `stages`' order).
    pub(crate) layout: Layout,
    pub(crate) stages: Vec<(Arc<Shader>, Visibility)>,
    /// A pipeline with a geometry program: its draw sizes. Its vertex
    /// program's arguments go to the object stage.
    pub(crate) geometry: Option<GeometrySizes>,
    /// Its state asks for conservative rasterization, which Apple's GPUs
    /// have not.
    pub(crate) conservative: bool,
    /// The pipeline that stands in for that in triangle lists
    /// ([`conservative_stand_in`]). It leaves out the faces the state culls
    /// itself, and its vertex program's arguments go to the object stage.
    pub(crate) stand_in: Option<RenderPipeline>,
    /// The title's vertex buffer slots its input layout reads (bit per slot).
    pub(crate) vertex_slots: u32,
    /// Per-vertex input elements `(slot, byte_offset, dxgi_format)` when this
    /// pipeline has an input layout and can draw a rectangle list
    /// ([`takes_rect_lists`]; expanded to triangles by
    /// `crate::primitive::expand_rects` on `DrawInstanced`).
    pub(crate) rect_inputs: Vec<(u32, u32, u32)>,
    /// Per-stage GPU address of its static samplers' table (in `stages` order,
    /// matching `layout.root.for_stage(v).samplers`), which the converter reads
    /// after that stage's root arguments (0: none).
    pub(crate) static_samplers: Vec<u64>,
    /// Samples a pixel, and the state's static sample mask (1 and all ones
    /// for compute): what a per-quad mask is read against
    /// (`crate::quad_mask::class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// How its programs make 64-bit image atomics, if they do.
    pub(crate) atomics64: Option<Atomics64>,
}

/// How a pipeline's 64-bit image atomics are made: programs of the two
/// kinds must not run at the same time (`crate::list::metal`,
/// `Recording::order_atomics64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Atomics64 {
    /// Metal's own (`crate::mac_switches::native_image_minmax`).
    Native,
    /// Under lock words (`gdk_shader::emit`, "Atomic locks").
    Locked,
}

impl Atomics64 {
    /// Of a pipeline of these translations. Without view marks, which Metal
    /// runs without, only the locks bind their buffer.
    fn of(host: &[(&gdk_shader::emit::HostShader, Visibility)]) -> Option<Atomics64> {
        if host.iter().any(|(h, _)| h.view_marks) {
            Some(Atomics64::Locked)
        } else if host.iter().any(|(h, _)| gdk_shader::emit::has_native_atomics64(&h.dxil)) {
            Some(Atomics64::Native)
        } else {
            None
        }
    }
}

/// An input layout as the bridge takes it, its slots, and per-vertex
/// `(slot, byte_offset, dxgi_format)` descriptors for rectangle expansion;
/// `None` for one Metal's vertex fetch cannot read (a format, more than 16
/// elements or slots past 15).
fn vertex_inputs(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Option<(Vec<VertexInput>, u32, Vec<(u32, u32, u32)>)> {
    if inputs.len() > 16 {
        return None;
    }
    let mut ends = [0u64; 16];
    let mut slots = 0u32;
    let mut out = Vec::new();
    let mut rect_elems = Vec::new();
    for e in inputs {
        let slot = e.InputSlot as usize;
        if slot >= 16 {
            return None;
        }
        let format = format::vertex(e.Format.0 as u32)?;
        let bytes = crate::resource::element(e.Format.0 as u32)?.0;
        // D3D12_APPEND_ALIGNED_ELEMENT: after the slot's last element, aligned up to 4 bytes.
        let align = bytes.clamp(1, 4);
        let offset = if e.AlignedByteOffset == u32::MAX {
            ends[slot].next_multiple_of(align)
        } else {
            u64::from(e.AlignedByteOffset)
        };
        ends[slot] = offset + bytes;
        // SAFETY: the element's name points into the state's own strings.
        let semantic = unsafe { e.SemanticName.to_string() }.ok()?;
        let name = format!("{}{}", semantic.to_ascii_lowercase(), e.SemanticIndex);
        let instanced = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        if !instanced {
            rect_elems.push((slot as u32, offset as u32, e.Format.0 as u32));
        }
        let mut input = VertexInput {
            format,
            offset,
            slot: slot as u64,
            instanced: u64::from(instanced),
            step_rate: u64::from(e.InstanceDataStepRate),
            ..Default::default()
        };
        let n = name.len().min(39);
        input.name[..n].copy_from_slice(&name.as_bytes()[..n]);
        out.push(input);
        slots |= 1 << slot;
    }
    Some((out, slots, rect_elems))
}

/// Whether a pipeline of topology type `kind` with an input layout draws
/// a rectangle list by expanding it into triangles: a rectangle type, or
/// with `any` (`rect_any_pso`) a triangle type too, as the D3D12 path
/// does (the list's topology is set apart from the pipeline on console).
/// Point, line and patch types are left out: Metal would refuse triangles
/// on their pipelines.
fn takes_rect_lists(kind: i32, any: bool) -> bool {
    kind == RECTANGLES || (any && kind == 3)
}

/// `MACBOX_METAL_RECT_ANY_PSO=0`: only rectangle-type pipelines with an
/// input layout draw rectangle lists, as before (a triangle-type one's
/// draws are dropped, counted in the fourth `dropped` slot). On by
/// default.
fn rect_any_pso() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(std::env::var("MACBOX_METAL_RECT_ANY_PSO").as_deref(), Ok("0"));
        if !on {
            tracing::info!("MACBOX_METAL_RECT_ANY_PSO=0: only rectangle-type pipelines draw rectangle lists");
        }
        on
    })
}

impl Drop for MetalPipeline {
    // Lists recorded or running may still use it (command buffers keep no
    // references): released frames on (`metal::memory::bury`).
    fn drop(&mut self) {
        for h in [self.handle, self.depth, self.stand_in.map_or(0, |p| p.handle)] {
            if h != 0 {
                crate::metal::memory::bury(h);
            }
        }
    }
}

/// Pipelines made: compute, vertex, mesh, geometry.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Pipelines refused: input layout, rectangle list, unsupported/converter, untranslated stage, mesh>32KiB.
static REFUSED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// (compute, vertex, mesh, geometry) pipelines made so far.
pub(crate) fn made() -> [u64; 4] {
    MADE.each_ref().map(|r| r.load(Ordering::Relaxed))
}

/// (input_layout, rect_list, unsupported_or_converter, untranslated, mesh_over_32k) pipelines refused so far.
pub(crate) fn refused() -> [u64; 5] {
    REFUSED.each_ref().map(|r| r.load(Ordering::Relaxed))
}

fn refuse(why: usize, text: &str, shaders: &[Arc<Shader>]) -> Option<MetalPipeline> {
    REFUSED[why.min(REFUSED.len() - 1)].fetch_add(1, Ordering::Relaxed);
    tracing::debug!(why, ?shaders, "metal: pipeline refused: {text}");
    None
}

/// `D3D12_BLEND` as `MTLBlendFactor`.
fn blend_factor(b: D3D12_BLEND) -> u64 {
    match b.0 {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 8,
        8 => 9,
        9 => 6,
        10 => 7,
        11 => 10,
        14 => 11,
        15 => 12,
        16 => 15,
        17 => 16,
        18 => 17,
        19 => 18,
        20 => 13,
        21 => 14,
        _ => 1,
    }
}

/// `D3D12_BLEND_OP` as `MTLBlendOperation`.
fn blend_op(o: D3D12_BLEND_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(4)
}

/// `D3D12_COMPARISON_FUNC` as `MTLCompareFunction` (0, none, as always).
pub(crate) fn compare(c: D3D12_COMPARISON_FUNC) -> u64 {
    match c.0 {
        1..=8 => c.0 as u64 - 1,
        _ => 7,
    }
}

/// `D3D12_STENCIL_OP` as `MTLStencilOperation`.
fn stencil_op(o: D3D12_STENCIL_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(7)
}

/// The D3D12 write mask (red 1, green 2, blue 4, alpha 8) as Metal's
/// (red 8, green 4, blue 2, alpha 1).
fn write_mask(m: u8) -> u64 {
    u64::from(m & 1) << 3 | u64::from(m & 2) << 1 | u64::from(m & 4) >> 1 | u64::from(m & 8) >> 3
}

/// A pipeline asked for the depth bounds test, which is not built here.
static DEPTH_BOUNDS_TOLD: std::sync::Once = std::sync::Once::new();

/// The targets, blending, depth state and raster state of `g`.
fn graphics(g: &GraphicsState) -> Result<(RenderTargets, DepthArgs, bool, Raster), &'static str> {
    let mut t = RenderTargets { samples: u64::from(g.samples.Count.max(1)), ..Default::default() };
    let blend = host_blend(&g.blend, &g.targets);
    let independent = blend.IndependentBlendEnable.as_bool();
    for i in 0..(g.targets.NumRenderTargets as usize).min(8) {
        let format = format::pixel(g.targets.RTFormats[i].0 as u32);
        if format == mtl::INVALID && g.targets.RTFormats[i].0 != 0 {
            return Err("a target format Metal has not");
        }
        t.colors[i] = format;
        let b = &blend.RenderTarget[if independent { i } else { 0 }];
        t.blend[i] = blend_word(
            b.BlendEnable.as_bool(),
            [blend_factor(b.SrcBlend), blend_factor(b.DestBlend), blend_op(b.BlendOp)],
            [blend_factor(b.SrcBlendAlpha), blend_factor(b.DestBlendAlpha), blend_op(b.BlendOpAlpha)],
            write_mask(b.RenderTargetWriteMask),
        );
    }
    t.alpha_to_coverage = blend.AlphaToCoverageEnable.as_bool();
    let depth_format = format::pixel(g.depth_format.0 as u32);
    if format::has_depth(depth_format) {
        t.depth = depth_format;
    }
    let stencil_target = format::has_stencil(depth_format);
    if stencil_target {
        t.stencil = depth_format;
    }
    t.topology = match g.topology.0 {
        0..=3 => g.topology.0 as u64,
        QUADS | RECTANGLES => 3,
        _ => return Err("a topology Metal has not"),
    };
    if g.depth_bounds {
        DEPTH_BOUNDS_TOLD.call_once(|| {
            tracing::warn!("metal: a pipeline asks for the depth bounds test, which this backend does not do: its draws are not limited by depth (logged once)");
        });
    }
    let d = &g.depth;
    let depth_on = d.DepthEnable.as_bool() && t.depth != 0;
    let stencil_on = d.StencilEnable.as_bool() && stencil_target;
    let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
        [stencil_op(f.StencilFailOp), stencil_op(f.StencilDepthFailOp), stencil_op(f.StencilPassOp), compare(f.StencilFunc)]
    };
    let depth = DepthArgs {
        compare: if depth_on { compare(d.DepthFunc) } else { 7 },
        write: u64::from(depth_on && d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL),
        stencil: u64::from(stencil_on),
        front: face(&d.FrontFace),
        back: face(&d.BackFace),
        read_mask: u64::from(d.StencilReadMask),
        write_mask: u64::from(d.StencilWriteMask),
        ..Default::default()
    };
    let r = g.host_rasterizer();
    let raster = Raster {
        cull: match r.CullMode.0 {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        winding: u64::from(r.FrontCounterClockwise.as_bool()),
        fill: u64::from(r.FillMode == D3D12_FILL_MODE_WIREFRAME),
        bias: [r.DepthBias as f32, r.SlopeScaledDepthBias, r.DepthBiasClamp],
        clip: u64::from(!r.DepthClipEnable.as_bool()),
    };
    Ok((t, depth, depth_on || stencil_on, raster))
}

impl MetalPipeline {
    /// A Metal pipeline for one compute shader, or vertex (or mesh) and
    /// pixel shaders with the graphics state `g`; `None` (said once per
    /// reason, counted in [`refused`]) when it cannot be made.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<MetalPipeline> {
        let m = crate::metal::metal()?;
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse(2, "only vertex, mesh, pixel and compute stages are translated", shaders);
        }
        let mesh = find("mesh");
        // A pixel program discarding by the quad mask (`crate::quad_mask`).
        let quad = find("pixel").is_some_and(|ps| ps.quad_masked());
        let mut stages: Vec<(Arc<Shader>, Visibility)> = if let Some(cs) = compute {
            vec![(cs.clone(), Visibility::All)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms.clone(), Visibility::Mesh),
                (None, Some(vs)) => (vs.clone(), Visibility::Vertex),
                (None, None) => return refuse(2, "no vertex or mesh shader", shaders),
            };
            let mut v = vec![first];
            v.extend(find("pixel").map(|ps| (ps.clone(), Visibility::Pixel)));
            v
        };
        if stages.iter().any(|(s, _)| s.translated().is_none()) {
            return refuse(3, "a stage not translated", shaders);
        }
        // Mesh outputs over Metal's 32 KiB: translated again together with
        // the pixel shader, as the D3D12 path does.
        if let Some(ms) = mesh.filter(|_| super::link_mesh_outputs())
            && let Some(bytes) = gdk_shader::emit::mesh_outputs(&ms.translated()?.host.dxil)
                .map(|o| o.bytes().max(o.metal_bytes()))
            && bytes > super::link_mesh_over()
        {
            // A linked pair is translated with this run's options, so the
            // quad mask's variant would be the plain pair: refused, and its
            // draws drawn whole (`crate::quad_mask`).
            if quad {
                return refuse(2, "a quad-masked pixel shader of a linked mesh pair", shaders);
            }
            if let Some((ms, ps)) = super::translate_linked(ms, find("pixel").map(Arc::as_ref)) {
                stages = vec![(ms, Visibility::Mesh)];
                stages.extend(ps.map(|ps| (ps, Visibility::Pixel)));
            }
        }
        if mesh.is_some()
            && super::refuse_over_limit_mesh()
            && let Some(o) = gdk_shader::emit::mesh_outputs(&stages[0].0.translated()?.host.dxil)
            && o.metal_bytes() > gdk_shader::emit::METAL_MESH_OUTPUT_BYTES
        {
            tracing::warn!(
                mesh = %stages[0].0.hash,
                bytes = o.bytes(),
                metal_bytes = o.metal_bytes(),
                "metal: refusing mesh pipeline still over Metal's 32 KiB limit after linking"
            );
            return refuse(4, "mesh outputs over 32 KiB", shaders);
        }
        let host: Vec<(&gdk_shader::emit::HostShader, Visibility)> =
            stages.iter().map(|(s, v)| Some((&s.translated()?.host, *v))).collect::<Option<_>>()?;
        let atomics64 = Atomics64::of(&host);
        let layout = layout(&host, compute.is_some(), true);
        let stage_samplers = |v: Visibility| {
            let s = layout.root.for_stage(v).samplers;
            if s.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&s).unwrap_or(0) }
        };
        let container = |shader: &gdk_shader::emit::HostShader, v: Visibility| {
            with_root_signature(&shader.dxil, &layout.root.for_stage(v).serialize())
        };
        if compute.is_some() {
            let c = match container(host[0].0, Visibility::All) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: a translated container would not take its root signature");
                    return refuse(2, "container", shaders);
                }
            };
            let compute_samplers = vec![stage_samplers(Visibility::All)];
            if super::profile_id::on() {
                tracing::info!(
                    profile_id = format_args!("{:08x}", super::profile_id::id(&c)),
                    shader = %stages[0].0.hash,
                    "metal: compute pipeline profile id (the id gpu_hot/frame lists)"
                );
            }
            return match m.compute_pipeline(&c, bounds_checked(&stages[0].0.hash)) {
                Ok(p) => Some(count_made(0, MetalPipeline {
                    compute: true,
                    mesh: false,
                    handle: p.handle,
                    threads: p.threads,
                    ray_query: gdk_shader::rays::has_query(&host[0].0.dxil),
                    ray_time: ray_time(&stages[0].0, &host[0].0.dxil),
                    depth: 0,
                    depth_target: false,
                    raster: Raster::default(),
                    layout,
                    stages,
                    geometry: None,
                    conservative: false,
                    stand_in: None,
                    vertex_slots: 0,
                    rect_inputs: Vec::new(),
                    static_samplers: compute_samplers,
                    samples: 1,
                    sample_mask: u32::MAX,
                    atomics64,
                })),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: compute pipeline refused");
                    refuse(2, "compute pipeline", shaders)
                }
            };
        }
        let Some(g) = g else {
            return refuse(2, "a graphics pipeline without its state", shaders);
        };
        let Some((inputs, vertex_slots, rect_elems)) = vertex_inputs(&g.inputs) else {
            return refuse(0, "an input layout Metal's vertex fetch cannot read", shaders);
        };
        let rect_inputs = if !inputs.is_empty() && takes_rect_lists(g.topology.0, rect_any_pso()) {
            rect_elems
        } else {
            Vec::new()
        };
        // Rectangle lists without input layouts: the geometry shader that adds
        // each rectangle's fourth corner, as on the D3D12 path (which refuses
        // those whose pixel shader reads non-provoking vertex values too).
        // Rectangle lists with input layouts run as plain vertex pipelines and
        // expand rectangles into triangles at submission (`primitive::expand_rects`).
        let geometry = if inputs.is_empty() && g.topology.0 == RECTANGLES {
            if stages[0].1 != Visibility::Vertex {
                return refuse(1, "a rectangle list without a vertex shader", shaders);
            }
            if host.get(1).is_some_and(|(ps, _)| gdk_shader::emit::needs_vertex_deltas(&ps.dxil)) {
                return refuse(1, "non-provoking vertex values in a rectangle list", shaders);
            }
            match gdk_shader::emit::rectangle_gs(&host[0].0.dxil) {
                Ok(gs) => Some(gs),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: no rectangle geometry shader");
                    return refuse(1, "no rectangle geometry shader", shaders);
                }
            }
        } else {
            None
        };
        let (targets, depth_args, depth_used, raster) = match graphics(g) {
            Ok(t) => t,
            Err(why) => return refuse(2, why, shaders),
        };
        let containers: Option<Vec<Vec<u8>>> = host.iter().map(|&(s, v)| container(s, v).ok()).collect();
        let Some(containers) = containers else {
            return refuse(2, "container", shaders);
        };
        let is_mesh = stages[0].1 == Visibility::Mesh;
        let fragment = (containers.len() > 1).then(|| containers[1].as_slice());
        let first = match &geometry {
            Some(gs) => Program::Geometry { vertex: &containers[0], geometry: gs },
            None if is_mesh => Program::Mesh(&containers[0]),
            None => Program::Vertex(&containers[0]),
        };
        let pipeline = match m.render_pipeline(first, fragment, &targets, &inputs) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "metal: render pipeline refused");
                return refuse(2, "render pipeline", shaders);
            }
        };
        let conservative = g.rasterizer.ConservativeRaster == D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
        let mut stand_in = None;
        if conservative {
            let made = match conservative_refusal(g, &targets, &host) {
                Some(why) => Err(why.to_owned()),
                None if !crate::mac_switches::conservative_grid() => {
                    Err("MACBOX_CONSERVATIVE_GRID=1 would, for its triangle lists".to_owned())
                }
                None => conservative_stand_in(m, &targets, &raster, &host[0].0.dxil, &containers),
            };
            // What a run is asked first: whether the title does this at all.
            tracing::info!(
                honoured = made.is_ok(),
                why_not = made.as_ref().err().map_or("", String::as_str),
                ?shaders,
                "metal: a pipeline asks for conservative rasterization"
            );
            stand_in = made.ok();
        }
        let depth = if depth_used { m.depth_state(depth_args).unwrap_or(0) } else { 0 };
        let static_samplers = stages.iter().map(|&(_, v)| stage_samplers(v)).collect();
        Some(count_made(if geometry.is_some() { 3 } else if is_mesh { 2 } else { 1 }, MetalPipeline {
            compute: false,
            mesh: is_mesh,
            handle: pipeline.handle,
            threads: pipeline.threads,
            ray_query: false,
            ray_time: None,
            depth,
            depth_target: targets.depth != 0 || targets.stencil != 0,
            raster,
            layout,
            stages,
            geometry: geometry.map(|_| pipeline.threads),
            conservative,
            stand_in,
            vertex_slots,
            rect_inputs,
            static_samplers,
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            atomics64,
        }))
    }
}

/// Why triangle lists of this conservatively rasterized pipeline cannot be
/// drawn as `gdk_shader::emit::conservative_gs` draws them (`None`: they
/// can). By the pipeline's state and what its programs declare alone.
fn conservative_refusal(
    g: &GraphicsState,
    targets: &RenderTargets,
    host: &[(&gdk_shader::emit::HostShader, Visibility)],
) -> Option<&'static str> {
    let &[(_, Visibility::Vertex), (ps, Visibility::Pixel)] = host else {
        return Some("not a vertex and a pixel program");
    };
    if targets.colors.iter().any(|&c| c != 0) || targets.depth != 0 || targets.stencil != 0 {
        return Some("it draws into targets");
    }
    if !g.inputs.is_empty() {
        return Some("an input layout");
    }
    if g.topology != D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE {
        return Some("not of the triangle type");
    }
    if g.rasterizer.FillMode == D3D12_FILL_MODE_WIREFRAME {
        return Some("wireframe");
    }
    if gdk_shader::emit::needs_vertex_deltas(&ps.dxil) {
        return Some("non-provoking vertex values");
    }
    gdk_shader::emit::same_over_a_box(&ps.dxil)
}

/// The pipeline that draws every pixel a triangle touches, for the vertex
/// program `vertex`; `containers` are its and the pixel program's, with
/// their root signatures.
fn conservative_stand_in(
    m: &crate::metal::Metal,
    targets: &RenderTargets,
    raster: &Raster,
    vertex: &[u8],
    containers: &[Vec<u8>],
) -> Result<RenderPipeline, String> {
    use gdk_shader::emit::Cull;
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout};
    let cull = [Cull::None, Cull::Front, Cull::Back][raster.cull as usize];
    let geometry = gdk_shader::emit::conservative_gs(vertex, cull, raster.winding != 0, raster.clip == 0).map_err(|e| e.to_string())?;
    // The size of a pixel, set with each draw.
    let constants = Param {
        kind: ParamKind::Constants { dwords: 4 },
        register: 0,
        space: gdk_shader::emit::USER_DATA_SPACE,
        visibility: Visibility::All,
    };
    let root = RootLayout { params: vec![constants], samplers: Vec::new(), flags: RootLayout::flags_for(false) };
    let geometry = with_root_signature(&geometry, &root.serialize())?;
    let program = Program::Geometry { vertex: &containers[0], geometry: &geometry };
    m.render_pipeline(program, Some(&containers[1]), targets, &[])
}

/// `MACBOX_METAL_BOUNDS_SHADERS=<hash>,...` or `*`: compute shaders that keep
/// the converter's bounds checks whatever the flag mask drops (level 1 of
/// `MACBOX_METAL_FAST_IR` drops them), so that an access past a raw or
/// structured view's end reads 0 and writes nothing, as on D3D12, rather
/// than reaching the memory after the view. Read once.
fn bounds_checked(hash: &str) -> bool {
    static LIST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| {
        let list = std::env::var("MACBOX_METAL_BOUNDS_SHADERS").unwrap_or_default();
        if !list.trim().is_empty() {
            tracing::info!(list = %list, "MACBOX_METAL_BOUNDS_SHADERS: these compute shaders keep the converter's bounds checks");
        }
        list
    });
    !list.is_empty() && super::bounds_listed(list, hash)
}

/// Counts a pipeline made of kind `kind` (compute, vertex, mesh, geometry).
fn count_made(kind: usize, p: MetalPipeline) -> MetalPipeline {
    MADE[kind].fetch_add(1, Ordering::Relaxed);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d12_render_state_values_become_metals() {
        // ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA, DEST_COLOR, BLEND_FACTOR.
        let got: Vec<u64> = [1, 2, 5, 6, 9, 14].iter().map(|&b| blend_factor(D3D12_BLEND(b))).collect();
        assert_eq!(got, [0, 1, 4, 5, 6, 11]);
        assert_eq!(blend_op(D3D12_BLEND_OP_REV_SUBTRACT), 2);
        assert_eq!(compare(D3D12_COMPARISON_FUNC_LESS_EQUAL), 3);
        assert_eq!(compare(D3D12_COMPARISON_FUNC(0)), 7);
        assert_eq!(stencil_op(D3D12_STENCIL_OP_REPLACE), 2);
        assert_eq!(write_mask(0xf), 0xf);
        assert_eq!(write_mask(1), 8, "red");
        assert_eq!(write_mask(8), 1, "alpha");
    }

    /// A program with a ray query that Metal does not take (its groups are
    /// too large) gives the pipeline of its container translated without.
    #[test]
    fn a_pipeline_refused_with_a_ray_query_is_made_without() {
        use super::super::{Shader, Translated, make, thread_dispatch_tests};
        use gdk_shader::emit::Options;
        use gdk_shader::native::{ComputeIo, StageIo};
        use gdk_shader::rays::{HwRays, has_query, walk};
        if !crate::metal::on() || crate::metal::metal().is_none() {
            println!("SKIPPED a_pipeline_refused_with_a_ray_query_is_made_without: no Metal bridge");
            return;
        }
        let options = Options { hw_rays: HwRays::First, ..crate::runtime_options() };
        let container = thread_dispatch_tests::texel_per_thread_container();
        let shader = Shader::own("compute", &container, options);
        let mut native = walk::walk(1, false);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 2 << 1 | 1 << 7 | 4 << 15, threads: [32, 32, 4] });
        let host = walk::translate(&native, options);
        assert!(has_query(&host.dxil));
        assert!(shader.translated.set(Some(Translated { host, used: Vec::new() })).is_ok());
        let before = make::queries_refused();
        let p = std::sync::Arc::new(make::Pending::new(vec![shader.clone()], None, &[]));
        make::begin(&p);
        let started = std::time::Instant::now();
        while make::state(&p).is_none() {
            assert!(started.elapsed().as_secs() < 60, "never made");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let made = make::made_metal(&p).expect("made without the query");
        assert_eq!(made.threads, [64, 1, 1], "the container's program");
        let (stage, _) = &made.stages[0];
        assert!(!std::sync::Arc::ptr_eq(stage, &shader));
        assert!(!has_query(&stage.translated().expect("translated").host.dxil));
        assert_eq!(make::queries_refused(), before + 1);
    }

    #[test]
    fn graphics_state_becomes_targets_depth_and_raster() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        g.targets.RTFormats[1] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(10);
        g.depth_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.FrontCounterClockwise = true.into();
        let (t, d, used, r) = graphics(&g).unwrap();
        assert_eq!(t.colors[..3], [mtl::RGBA8_UNORM, mtl::RGBA16_FLOAT, 0]);
        assert_eq!((t.depth, t.stencil), (mtl::DEPTH32_FLOAT_STENCIL8, mtl::DEPTH32_FLOAT_STENCIL8));
        assert_eq!(t.topology, 3);
        assert!(used);
        assert_eq!((d.compare, d.write, d.stencil), (1, 1, 0), "less, written, no stencil");
        assert_eq!((r.cull, r.winding, r.clip), (0, 1, 0));
        // D3D12's default blend: one, zero, add, every channel.
        assert_eq!(t.blend[0], blend_word(false, [1, 0, 0], [1, 0, 0], 15));
    }

    #[test]
    fn a_pipeline_asking_for_depth_bounds_is_told() {
        #[repr(C, align(8))]
        struct Depth1(u32, D3D12_DEPTH_STENCIL_DESC1);
        let mut g = GraphicsState::default();
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        for asked in [false, true] {
            let depth = Depth1(21, D3D12_DEPTH_STENCIL_DESC1 { DepthBoundsTestEnable: asked.into(), ..Default::default() });
            // SAFETY: a whole subobject of kind 21.
            unsafe { g.read(21, std::ptr::from_ref(&depth).cast()) };
            assert!(graphics(&g).is_ok());
            assert_eq!(DEPTH_BOUNDS_TOLD.is_completed(), asked);
        }
    }

    #[test]
    fn rectangle_lists_expand_on_rectangle_and_triangle_type_pipelines() {
        let triangle = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0;
        assert!(takes_rect_lists(RECTANGLES, true));
        assert!(takes_rect_lists(RECTANGLES, false));
        assert!(takes_rect_lists(triangle, true));
        assert!(!takes_rect_lists(triangle, false), "MACBOX_METAL_RECT_ANY_PSO=0");
        for other in [D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH] {
            assert!(!takes_rect_lists(other.0, true), "{other:?}");
        }
        assert!(!takes_rect_lists(QUADS, true));
    }

    #[test]
    fn append_aligned_vertex_elements_align_to_four_bytes() {
        use windows::Win32::Graphics::Direct3D12::D3D12_INPUT_ELEMENT_DESC;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        let name = c"TEXCOORD";
        let desc = [
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT(61), // R8_UNORM (1 byte)
                InputSlot: 0,
                AlignedByteOffset: u32::MAX,
                ..Default::default()
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT(41), // R32_FLOAT (4 bytes)
                InputSlot: 0,
                AlignedByteOffset: u32::MAX,
                ..Default::default()
            },
        ];
        let (inputs, slots, _) = vertex_inputs(&desc).expect("vertex inputs");
        assert_eq!(slots, 1);
        assert_eq!(inputs[0].offset, 0);
        assert_eq!(inputs[1].offset, 4);
    }
}
