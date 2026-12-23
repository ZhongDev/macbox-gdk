//! Native Metal upscaling for applications using the MIT FidelityFX upscaler
//! C ABI: drives Apple MetalFX temporal (`MTLFXTemporalScaler`, default) or
//! spatial (`MTLFXSpatialScaler`) scaling, with a bilinear fallback.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UpscaleMode {
    Temporal = 0,
    Spatial = 1,
    Bilinear = 2,
}

fn mode_for(value: Option<&str>) -> UpscaleMode {
    match value.map(str::trim) {
        Some("spatial") => UpscaleMode::Spatial,
        Some("bilinear") => UpscaleMode::Bilinear,
        _ => UpscaleMode::Temporal,
    }
}

fn mode() -> UpscaleMode {
    static MODE: OnceLock<UpscaleMode> = OnceLock::new();
    *MODE.get_or_init(|| mode_for(std::env::var("MACBOX_FIDELITYFX_METALFX").ok().as_deref()))
}

/// Upscale flag bit 20: MetalFX temporal scaling reads a copy of the colour
/// in which channels below 0 and not finite are 0.
const CLAMP_COLOUR: u64 = 1 << 20;

/// `MACBOX_METALFX_CLAMP=1`: [`CLAMP_COLOUR`]. Such texels come from a title's
/// own shading, and one spoils its neighbours, or through auto exposure the
/// whole frame. Opt-in: it costs a pass over the colour, and not every title
/// has any.
fn clamp_colour() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_METALFX_CLAMP").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("MACBOX_METALFX_CLAMP=1: MetalFX temporal scaling gets no negative or non-finite colour");
        }
        on
    })
}

/// Upscale flag bits 32 to 63: the exposure (`f32` bits) MetalFX temporal
/// scaling is held at instead of its auto exposure where the title asked for
/// auto or passed no exposure texture; 0: auto.
const HELD_EXPOSURE: u32 = 32;

/// [`held_exposure`]'s rule: `unit` is 1, a number above 0 is itself, 0.01 to
/// 100; anything else is `auto`.
fn held_exposure_for(value: Option<&str>) -> Option<f32> {
    let value = value?.trim();
    if value == "unit" {
        return Some(1.0);
    }
    value.parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).map(|v| v.clamp(0.01, 100.0))
}

/// `MACBOX_METALFX_EXPOSURE=unit|<number>`: a fixed exposure for MetalFX
/// temporal scaling. Auto exposure reduces the whole colour input to one
/// value, so a single +Inf or NaN texel can black out a whole frame; with a
/// fixed exposure the damage stays at that texel. Opt-in: a fixed exposure
/// does not follow the scene, which can show as ghosting or flicker on
/// bright HDR content, so the default stays `auto`. The brightness at which
/// history holds on moves with the number: below 1 it does for brighter light.
fn held_exposure() -> Option<f32> {
    static HELD: OnceLock<Option<f32>> = OnceLock::new();
    *HELD.get_or_init(|| {
        let held = held_exposure_for(std::env::var("MACBOX_METALFX_EXPOSURE").ok().as_deref());
        if let Some(held) = held {
            tracing::info!(held, "MACBOX_METALFX_EXPOSURE: MetalFX temporal scaling uses a fixed exposure instead of auto");
        }
        held
    })
}

fn selected_for(gpu: Option<&str>, spatial: Option<&str>) -> bool {
    gpu == Some("metal") && spatial.map(str::trim) != Some("0")
}

pub(super) fn selected() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        selected_for(
            std::env::var("MACBOX_GPU").ok().as_deref(),
            std::env::var("MACBOX_FIDELITYFX_SPATIAL").ok().as_deref(),
        )
    })
}

struct Spatial {
    flags: u32,
    max_render: [u32; 2],
    max_output: [u32; 2],
}

#[repr(C)]
struct Ratio { header: Header, quality: u32, out: *mut f32 }
#[repr(C)]
struct Resolution { header: Header, width: u32, height: u32, quality: u32, w: *mut u32, h: *mut u32 }
#[repr(C)]
struct Phase { header: Header, render: u32, display: u32, out: *mut i32 }
#[repr(C)]
struct Jitter { header: Header, index: i32, phases: i32, x: *mut f32, y: *mut f32 }

const NAME: &CStr = c"MacBox MetalFX";
const PROVIDER: u64 = u64::from_le_bytes(*b"MBoxScal");

/// `MACBOX_FIDELITYFX_NATIVE=1`: every quality mode renders at the output
/// size (ratio 1.0), so the upscaler only antialiases. A fidelity reference,
/// at the GPU cost of rendering every pixel; off by default.
fn native() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_FIDELITYFX_NATIVE").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("MACBOX_FIDELITYFX_NATIVE=1: every FidelityFX quality mode renders at the output size");
        }
        on
    })
}

/// `MACBOX_RENDER_SCALE=<0.35..1.0>`: what the title is told to render at,
/// as a part of each quality mode's size (0.75: three quarters of the width
/// and height of the mode), MetalFX making the output from fewer pixels.
/// Costs fidelity (more reconstruction, ghosting or shimmer from 2x up), so
/// it is 1.0, the modes' own sizes, unless set. It acts only where the title
/// sizes its render from `ffxQuery`.
fn render_scale() -> f32 {
    static SCALE: OnceLock<f32> = OnceLock::new();
    *SCALE.get_or_init(|| {
        let scale = scale_for(std::env::var("MACBOX_RENDER_SCALE").ok().as_deref());
        if scale != 1.0 {
            tracing::info!(scale, "MACBOX_RENDER_SCALE: FidelityFX render sizes scaled for MetalFX");
        }
        scale
    })
}

/// [`render_scale`]'s rule: a number, clamped to 0.35..1.0; else 1.0.
fn scale_for(value: Option<&str>) -> f32 {
    value
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(1.0, |v| v.clamp(0.35, 1.0))
}

fn ratio(quality: u32) -> Option<f32> {
    ratio_for(quality, native(), render_scale())
}

/// The upscale ratio of quality mode `quality`: FidelityFX's own, 1.0 when
/// `native`, else the mode's divided by `scale`, at most MetalFX temporal's
/// 3.0. At scale 1.0 it is the mode's own, bit for bit.
fn ratio_for(quality: u32, native: bool, scale: f32) -> Option<f32> {
    let r = [1.0, 1.5, 1.7, 2.0, 3.0].get(quality as usize).copied()?;
    if native {
        return Some(1.0);
    }
    Some((r / scale.clamp(0.35, 1.0)).clamp(1.0, 3.0))
}

/// The render size for a display of `width` x `height` at ratio `r`,
/// truncated as FidelityFX does.
fn render_size(width: u32, height: u32, r: f32) -> (u32, u32) {
    ((width as f32 / r).max(1.0) as u32, (height as f32 / r).max(1.0) as u32)
}

fn halton(mut index: i32, base: i32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv = 1.0f32 / base as f32;
    while index > 0 {
        f *= inv;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

fn jitter_phases(render: u32, display: u32, m: UpscaleMode) -> i32 {
    if m != UpscaleMode::Temporal {
        return 1;
    }
    let scale = display as f32 / render.max(1) as f32;
    (8.0 * scale * scale).ceil().max(1.0) as i32
}

fn jitter_offset(index: i32, phases: i32, m: UpscaleMode) -> (f32, f32) {
    if m != UpscaleMode::Temporal {
        return (0.0, 0.0);
    }
    let count = phases.max(1);
    let sample = index.rem_euclid(count) + 1;
    (halton(sample, 2) - 0.5, halton(sample, 3) - 0.5)
}

extern "C" fn ffxCreateContext(context: *mut *mut c_void, desc: *mut Header, memory: *const c_void) -> u32 {
    if context.is_null() || desc.is_null() || !memory.is_null() { return PARAMETER; }
    // SAFETY: The caller supplies a writable context slot and a typed descriptor.
    unsafe {
        if (*desc).kind != CREATE_UPSCALE { return NO_PROVIDER; }
        let config = &*desc.cast::<CreateUpscale>();
        if config.max_render.contains(&0) || config.max_output.contains(&0) { return PARAMETER; }
        once!(
            info,
            mode = ?mode(),
            flags = format_args!("{:#x}", config.flags),
            max_render = ?config.max_render,
            max_output = ?config.max_output,
            "MetalFX upscaler context created"
        );
        *context = Box::into_raw(Box::new(Spatial {
            flags: config.flags,
            max_render: config.max_render,
            max_output: config.max_output,
        }))
        .cast();
    }
    OK
}

extern "C" fn ffxDestroyContext(context: *mut *mut c_void, memory: *const c_void) -> u32 {
    if context.is_null() || !memory.is_null() { return PARAMETER; }
    // SAFETY: The caller owns this context, created by ffxCreateContext.
    unsafe {
        let ptr = context.replace(null_mut());
        if ptr.is_null() { return PARAMETER; }
        drop(Box::from_raw(ptr.cast::<Spatial>()));
    }
    OK
}

extern "C" fn ffxConfigure(_: *mut *mut c_void, _: *mut Header) -> u32 { UNKNOWN_TYPE }

extern "C" fn ffxQuery(_: *mut *mut c_void, desc: *mut Header) -> u32 {
    if desc.is_null() { return PARAMETER; }
    // SAFETY: Each descriptor type defines its layout and writable output slots.
    unsafe {
        match (*desc).kind {
            GET_VERSIONS => {
                let q = &mut *desc.cast::<GetVersions>();
                if q.count.is_null() || q.create_kind != CREATE_UPSCALE { return NO_PROVIDER; }
                let capacity = *q.count;
                *q.count = 1;
                if capacity > 0 {
                    if !q.ids.is_null() { *q.ids = PROVIDER; }
                    if !q.names.is_null() { *q.names = NAME.as_ptr(); }
                }
            }
            GET_PROVIDER_VERSION => {
                let v = &mut *desc.cast::<ProviderVersion>();
                v.id = PROVIDER;
                v.name = NAME.as_ptr();
            }
            0x1_0002 => {
                let q = &*desc.cast::<Ratio>();
                let Some(r) = ratio(q.quality) else { return PARAMETER };
                if q.out.is_null() { return PARAMETER; }
                once!(info, quality = q.quality, ratio = r, "FidelityFX: the title asked for an upscale ratio");
                *q.out = r;
            }
            0x1_0003 => {
                let q = &*desc.cast::<Resolution>();
                let Some(r) = ratio(q.quality) else { return PARAMETER };
                if q.w.is_null() || q.h.is_null() || q.width == 0 || q.height == 0 { return PARAMETER; }
                let (w, h) = render_size(q.width, q.height, r);
                once!(
                    info,
                    quality = q.quality,
                    display = ?(q.width, q.height),
                    render = ?(w, h),
                    "FidelityFX: the title asked for a render size"
                );
                *q.w = w;
                *q.h = h;
            }
            0x1_0004 => {
                let q = &*desc.cast::<Phase>();
                if q.out.is_null() || q.render == 0 || q.display == 0 { return PARAMETER; }
                *q.out = jitter_phases(q.render, q.display, mode());
            }
            0x1_0005 => {
                let q = &*desc.cast::<Jitter>();
                if q.x.is_null() || q.y.is_null() { return PARAMETER; }
                let (jx, jy) = jitter_offset(q.index, q.phases, mode());
                *q.x = jx;
                *q.y = jy;
            }
            _ => return UNKNOWN_TYPE,
        }
    }
    OK
}

extern "C" fn ffxDispatch(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    if context.is_null() || desc.is_null() { return PARAMETER; }
    // SAFETY: The application passes an active context and a dispatch descriptor.
    unsafe {
        if (*desc).kind != DISPATCH_UPSCALE { return UNKNOWN_TYPE; }
        let Some(ctx) = (*context).cast::<Spatial>().as_ref() else { return PARAMETER };
        let d = &*desc.cast::<DispatchUpscale>();
        let input = [d.rest[4], d.rest[5]];
        let mut output = [d.rest[6], d.rest[7]];
        if output == [0; 2] { output = ctx.max_output; }
        if (0..2).any(|i| input[i] > ctx.max_render[i] || output[i] > ctx.max_output[i]) {
            once!(
                warn,
                ?input,
                ?output,
                max_render = ?ctx.max_render,
                max_output = ?ctx.max_output,
                "FidelityFX: a dispatch larger than its context was refused"
            );
            return PARAMETER;
        }
        let m = mode();
        if m == UpscaleMode::Bilinear {
            if !gdk_gpu::external::spatial_upscale(d.list.cast(), d.resources[0].resource.cast(), d.resources[6].resource.cast(), input, output) {
                once!(warn, ?input, ?output, "Metal spatial upscaling rejected the resources");
                return PARAMETER;
            }
            once!(info, ?input, ?output, "Metal bilinear upscaling recorded");
            return OK;
        }
        let reset = (d.rest[12] & 0xff) != 0;
        let sharpen = (d.rest[8] & 0xff) != 0;
        let flags = u64::from(ctx.flags & 0xffff)
            | (u64::from(reset) << 16)
            | (u64::from(sharpen) << 17)
            | ((m as u64) << 18)
            | if clamp_colour() { CLAMP_COLOUR } else { 0 }
            | (u64::from(held_exposure().map_or(0, f32::to_bits)) << HELD_EXPOSURE);
        let udesc = gdk_gpu::external::TemporalUpscale {
            color: d.resources[0].resource.cast(),
            depth: d.resources[1].resource.cast(),
            motion: d.resources[2].resource.cast(),
            exposure: d.resources[3].resource.cast(),
            reactive: d.resources[4].resource.cast(),
            output: d.resources[6].resource.cast(),
            input_size: input,
            output_size: output,
            max_render: ctx.max_render,
            jitter: [f32::from_bits(d.rest[0]), f32::from_bits(d.rest[1])],
            mv_scale: [f32::from_bits(d.rest[2]), f32::from_bits(d.rest[3])],
            pre_exposure: f32::from_bits(d.rest[11]),
            sharpness: f32::from_bits(d.rest[9]),
            flags,
        };
        if !gdk_gpu::external::temporal_upscale(d.list.cast(), &udesc) {
            once!(warn, ?input, ?output, "MetalFX upscaling rejected the resources");
            return PARAMETER;
        }
        once!(info, ?m, ?input, ?output, "MetalFX upscaling recorded");
    }
    OK
}

pub(super) fn module() -> HleModule {
    HleModule {
        name: "fidelityfx",
        dlls: &["amd_fidelityfx_loader_xbox.dll"],
        exports: vec![hle_export!(ffxConfigure), hle_export!(ffxCreateContext), hle_export!(ffxDestroyContext), hle_export!(ffxDispatch), hle_export!(ffxQuery)],
    }
}

#[cfg(test)]
mod tests {
    use super::{UpscaleMode, held_exposure_for, jitter_offset, jitter_phases, mode_for, ratio_for, render_size, scale_for, selected_for};

    const TABLE: [f32; 5] = [1.0, 1.5, 1.7, 2.0, 3.0];

    /// At scale 1.0 (the default) every mode keeps FidelityFX's ratio, and
    /// mode 5 is none.
    #[test]
    fn the_default_scale_keeps_every_mode() {
        for (q, r) in TABLE.into_iter().enumerate() {
            assert_eq!(ratio_for(q as u32, false, 1.0), Some(r));
        }
        assert_eq!(ratio_for(5, false, 1.0), None);
        assert_eq!(ratio_for(5, true, 0.75), None);
        // 1920x1080 at mode 2 (1.7x) stays 1129x635, FidelityFX's truncation.
        assert_eq!(render_size(1920, 1080, ratio_for(2, false, 1.0).unwrap()), (1129, 635));
    }

    #[test]
    fn a_scale_divides_the_ratio_up_to_three() {
        assert_eq!(ratio_for(1, false, 0.75), Some(2.0));
        assert_eq!(render_size(1920, 1080, 2.0), (960, 540));
        assert_eq!(ratio_for(4, false, 0.75), Some(3.0), "clamped to MetalFX's 3x");
        assert_eq!(ratio_for(0, false, 0.5), Some(2.0));
        // Below 0.35 is 0.35.
        assert_eq!(ratio_for(0, false, 0.1), ratio_for(0, false, 0.35));
    }

    #[test]
    fn native_renders_every_mode_at_output_size() {
        assert_eq!(ratio_for(3, false, 1.0), Some(2.0));
        for q in 0..5 {
            assert_eq!(ratio_for(q, true, 1.0), Some(1.0));
            assert_eq!(ratio_for(q, true, 0.5), Some(1.0));
        }
    }

    #[test]
    fn the_scale_switch_is_one_unless_a_number_in_range() {
        assert_eq!(scale_for(None), 1.0);
        assert_eq!(scale_for(Some("")), 1.0);
        assert_eq!(scale_for(Some("x")), 1.0);
        assert_eq!(scale_for(Some("0")), 1.0);
        assert_eq!(scale_for(Some("-1")), 1.0);
        assert_eq!(scale_for(Some("NaN")), 1.0);
        assert_eq!(scale_for(Some(" 0.75 ")), 0.75);
        assert_eq!(scale_for(Some("2")), 1.0, "never above the mode's own size");
        assert_eq!(scale_for(Some("0.2")), 0.35);
    }

    /// The exposure switch is `auto` unless set to `unit` or a number, which
    /// is kept between 0.01 and 100.
    #[test]
    fn the_exposure_switch_is_auto_unless_unit_or_a_number() {
        for auto in [None, Some(""), Some("auto"), Some("0"), Some("-1"), Some("NaN"), Some("inf"), Some("1,5")] {
            assert_eq!(held_exposure_for(auto), None, "{auto:?}");
        }
        for (value, held) in [("unit", 1.0), (" unit ", 1.0), ("1", 1.0), (" 0.03 ", 0.03), ("0.001", 0.01), ("1e6", 100.0)] {
            assert_eq!(held_exposure_for(Some(value)), Some(held), "{value}");
        }
    }

    #[test]
    fn metal_spatial_upscaler_defaults_on_for_metal() {
        assert!(selected_for(Some("metal"), None));
        assert!(selected_for(Some("metal"), Some("")));
        assert!(selected_for(Some("metal"), Some("1")));
        assert!(!selected_for(Some("metal"), Some("0")));
        assert!(!selected_for(None, Some("1")));
    }

    #[test]
    fn metalfx_mode_and_halton_jitter_sequence() {
        assert_eq!(mode_for(None), UpscaleMode::Temporal);
        assert_eq!(mode_for(Some("temporal")), UpscaleMode::Temporal);
        assert_eq!(mode_for(Some("spatial")), UpscaleMode::Spatial);
        assert_eq!(mode_for(Some("bilinear")), UpscaleMode::Bilinear);
        assert_eq!(jitter_phases(1280, 1920, UpscaleMode::Temporal), 18);
        assert_eq!(jitter_phases(1280, 1920, UpscaleMode::Spatial), 1);
        assert_eq!(jitter_offset(0, 18, UpscaleMode::Spatial), (0.0, 0.0));
        for i in 0..18 {
            let (jx, jy) = jitter_offset(i, 18, UpscaleMode::Temporal);
            assert!((-0.5..=0.5).contains(&jx), "jx out of bounds: {jx}");
            assert!((-0.5..=0.5).contains(&jy), "jy out of bounds: {jy}");
        }
        // Index 0 -> sample 1: Halton(1,2)-0.5 = 0.0, Halton(1,3)-0.5 = -1/6.
        let (jx0, jy0) = jitter_offset(0, 18, UpscaleMode::Temporal);
        assert!((jx0 - 0.0).abs() < 1e-6);
        assert!((jy0 - (1.0 / 3.0 - 0.5)).abs() < 1e-6);
    }
}
