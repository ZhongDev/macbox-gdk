//! HDR10 output's present pass (`crate::hdr`, `MACBOX_HDR`), drawn into a
//! texture of ours in place of a drawable (`Call::PresentInto`) and checked
//! against PQ (SMPTE ST 2084) and sRGB worked out here on the CPU.

use super::bridge;
use crate::metal::bridge::{PLANE_BASE_PQ, PLANE_LINEAR_BLEND, PLANE_OVERLAY_PQ};
use crate::metal::{Metal, TextureArgs, format, texture};

/// Read by shaders, and drawn into.
const READ: u64 = 1;
const READ_AND_DRAW: u64 = 5;
const PAPER_WHITE: f64 = 203.0;

fn new_texture(m: &Metal, format: u64, width: u32, usage: u64) -> u64 {
    m.texture(TextureArgs {
        kind: texture::kind::TWO,
        format,
        width: u64::from(width),
        height: 1,
        usage,
        storage: 0,
        ..Default::default()
    })
    .expect("texture")
    .handle
}

fn upload(m: &Metal, handle: u64, width: u32, texels: &mut [u32]) {
    m.texture_region(
        handle,
        true,
        (width, 1),
        texels.as_mut_ptr().cast(),
        4 * width as usize,
    );
}

fn read(m: &Metal, handle: u64, width: u32) -> Vec<u32> {
    let mut texels = vec![0u32; width as usize];
    m.texture_region(
        handle,
        false,
        (width, 1),
        texels.as_mut_ptr().cast(),
        4 * width as usize,
    );
    texels
}

/// An RGB10A2 texel of these codes, opaque.
fn rgb10(r: u32, g: u32, b: u32) -> u32 {
    r | g << 10 | b << 20 | 3 << 30
}

fn codes10(texel: u32) -> [u32; 3] {
    [texel & 0x3ff, texel >> 10 & 0x3ff, texel >> 20 & 0x3ff]
}

/// An RGBA8 texel (bytes R, G, B, A).
fn rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_le_bytes([r, g, b, a])
}

/// A BGRA8 texel's R, G and B.
fn rgb8_of_bgra(texel: u32) -> [u32; 3] {
    let [b, g, r, _] = texel.to_le_bytes();
    [u32::from(r), u32::from(g), u32::from(b)]
}

fn pq(nits: f64) -> f64 {
    let y = (nits / 10_000.0).clamp(0.0, 1.0).powf(0.159_301_757_812_5);
    ((0.835_937_5 + 18.851_562_5 * y) / (1.0 + 18.687_5 * y)).powf(78.843_75)
}

fn pq_nits(e: f64) -> f64 {
    let p = e.clamp(0.0, 1.0).powf(1.0 / 78.843_75);
    10_000.0
        * ((p - 0.835_937_5).max(0.0) / (18.851_562_5 - 18.687_5 * p))
            .powf(1.0 / 0.159_301_757_812_5)
}

fn srgb_linear(c: f64) -> f64 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_encode(l: f64) -> f64 {
    let l = l.clamp(0.0, 1.0);
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

fn code(v: f64, max: f64) -> u32 {
    (v * max).round() as u32
}

fn near(got: [u32; 3], want: [u32; 3], within: u32, what: &str) {
    for c in 0..3 {
        assert!(
            got[c].abs_diff(want[c]) <= within,
            "{what}: got {got:?}, want {want:?} (within {within})"
        );
    }
}

/// A PQ plane passes through to a PQ target as it is; an sRGB overlay is
/// mixed over it in sRGB's encoding at the paper white (white opaque: PQ of
/// 203 nits, 10-bit code 594; half alpha over black: the nits of sRGB's
/// half, as without HDR), or with `PLANE_LINEAR_BLEND` in linear light
/// (half the nits); a highlight under a translucent panel stays brighter
/// than paper white; an sRGB base is converted from BT.709 to BT.2020.
#[test]
fn hdr_present_passes_pq_through_and_draws_srgb_planes_at_the_paper_white() {
    let Some(m) = bridge("hdr_present_passes_pq_through_and_draws_srgb_planes_at_the_paper_white")
    else {
        return;
    };
    const W: u32 = 8;
    let base = new_texture(m, format::mtl::RGB10A2_UNORM, W, READ);
    let target = new_texture(m, format::mtl::RGB10A2_UNORM, W, READ_AND_DRAW);
    let mut texels: Vec<u32> = (0..W)
        .map(|i| rgb10(i * 146, 1023 - i * 146, 512 + i))
        .collect();
    upload(m, base, W, &mut texels);

    assert!(
        m.present_into(target, base, 0, PLANE_BASE_PQ, Some(PAPER_WHITE)),
        "drawn"
    );
    for (i, (&got, &want)) in read(m, target, W).iter().zip(&texels).enumerate() {
        near(
            codes10(got),
            codes10(want),
            1,
            &format!("PQ pixel {i} as it is"),
        );
    }

    // White, opaque over the left half; anything, transparent, over the rest.
    let overlay = new_texture(m, format::mtl::RGBA8_UNORM, W, READ);
    let mut over: Vec<u32> = (0..W)
        .map(|i| {
            if i < 4 {
                rgba8(255, 255, 255, 255)
            } else {
                rgba8(200, 10, 90, 0)
            }
        })
        .collect();
    upload(m, overlay, W, &mut over);
    assert!(
        m.present_into(target, base, overlay, PLANE_BASE_PQ, Some(PAPER_WHITE)),
        "drawn"
    );
    let white = code(pq(PAPER_WHITE), 1023.0);
    assert_eq!(white, 594, "PQ of 203 nits");
    for (i, &got) in read(m, target, W).iter().enumerate() {
        if i < 4 {
            near(
                codes10(got),
                [white; 3],
                1,
                &format!("white overlay pixel {i}"),
            );
        } else {
            near(
                codes10(got),
                codes10(texels[i]),
                1,
                &format!("transparent overlay pixel {i}"),
            );
        }
    }

    // Half alpha over black, paper white and a highlight of four times it,
    // in sRGB's encoding and in linear light.
    let half = 128.0 / 255.0;
    let curve = |l: f64| if l <= 1.0 { srgb_encode(l) } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    for (scene, panel) in [(0.0, 255u8), (1.0, 0), (4.0, 0)] {
        let under = code(pq(scene * PAPER_WHITE), 1023.0);
        // What that code stands for.
        let scene = pq_nits(f64::from(under) / 1023.0) / PAPER_WHITE;
        upload(m, base, W, &mut vec![rgb10(under, under, under); W as usize]);
        upload(m, overlay, W, &mut vec![rgba8(panel, panel, panel, 128); W as usize]);
        let white = f64::from(panel) / 255.0;
        let encoded = srgb_linear(curve(scene) * (1.0 - half) + white * half);
        let linear = scene * (1.0 - half) + white * half;
        for (flags, nits) in [(PLANE_BASE_PQ, encoded), (PLANE_BASE_PQ | PLANE_LINEAR_BLEND, linear)] {
            assert!(m.present_into(target, base, overlay, flags, Some(PAPER_WHITE)), "drawn");
            let want = code(pq(nits * PAPER_WHITE), 1023.0);
            near(codes10(read(m, target, W)[0]), [want; 3], 1, &format!("half {panel} over {scene} paper whites, flags {flags}"));
        }
    }

    // An sRGB base (a boot screen) with no PQ plane: greys and a red.
    let srgb = new_texture(m, format::mtl::RGBA8_UNORM, W, READ);
    let mut greys: Vec<u32> = (0..W)
        .map(|i| {
            if i == 7 {
                rgba8(255, 0, 0, 255)
            } else {
                let v = (i * 36) as u8;
                rgba8(v, v, v, 255)
            }
        })
        .collect();
    upload(m, srgb, W, &mut greys);
    assert!(
        m.present_into(target, srgb, 0, 0, Some(PAPER_WHITE)),
        "drawn"
    );
    let got = read(m, target, W);
    for (i, &texel) in got.iter().enumerate().take(7) {
        let want = code(
            pq(srgb_linear(f64::from(i as u32 * 36) / 255.0) * PAPER_WHITE),
            1023.0,
        );
        near(codes10(texel), [want; 3], 1, &format!("grey {i}"));
    }
    // BT.709 red in BT.2020: the first column of the conversion.
    let red = [0.627_403_9, 0.069_097_3, 0.016_391_4].map(|l| code(pq(l * PAPER_WHITE), 1023.0));
    near(codes10(got[7]), red, 1, "red");
    for handle in [base, target, overlay, srgb] {
        m.release(handle);
    }
    assert_eq!(m.errors(), 0);
}

/// On a display without extended range the layer stays SDR: a PQ plane is
/// tone-mapped into a BGRA8 target (relative to the paper white, rolled off
/// past 0.75), and an sRGB overlay over it is drawn as it is.
#[test]
fn hdr_present_tone_maps_pq_planes_into_an_sdr_target() {
    let Some(m) = bridge("hdr_present_tone_maps_pq_planes_into_an_sdr_target") else {
        return;
    };
    const W: u32 = 4;
    let base = new_texture(m, format::mtl::RGB10A2_UNORM, W, READ);
    let target = new_texture(m, format::mtl::BGRA8_UNORM, W, READ_AND_DRAW);
    let levels = [
        0,
        code(pq(PAPER_WHITE / 2.0), 1023.0),
        code(pq(PAPER_WHITE), 1023.0),
        1023,
    ];
    let mut texels: Vec<u32> = levels.iter().map(|&c| rgb10(c, c, c)).collect();
    upload(m, base, W, &mut texels);
    assert!(
        m.present_into(target, base, 0, PLANE_BASE_PQ, Some(PAPER_WHITE)),
        "drawn"
    );
    let got = read(m, target, W);
    let tone = |c: u32| {
        let x = pq_nits(f64::from(c) / 1023.0) / PAPER_WHITE;
        let knee = 0.75;
        let x = if x > knee {
            knee + (1.0 - knee) * (1.0 - (-(x - knee) / (1.0 - knee)).exp())
        } else {
            x
        };
        code(srgb_encode(x), 255.0)
    };
    for (i, (&texel, &c)) in got.iter().zip(&levels).enumerate() {
        near(rgb8_of_bgra(texel), [tone(c); 3], 1, &format!("level {i}"));
    }
    assert_eq!(rgb8_of_bgra(got[0]), [0; 3], "black stays black");
    assert!(
        rgb8_of_bgra(got[3])[0] >= 250,
        "the brightest code is near white: {:?}",
        rgb8_of_bgra(got[3])
    );

    let overlay = new_texture(m, format::mtl::RGBA8_UNORM, W, READ);
    let mut white = vec![rgba8(255, 255, 255, 255); W as usize];
    upload(m, overlay, W, &mut white);
    assert!(
        m.present_into(target, base, overlay, PLANE_BASE_PQ, Some(PAPER_WHITE)),
        "drawn"
    );
    for texel in read(m, target, W) {
        assert_eq!(
            rgb8_of_bgra(texel),
            [255; 3],
            "the interface is not tone-mapped"
        );
    }
    // Half black: half the plane's code, as without HDR, or half its light.
    upload(m, overlay, W, &mut vec![rgba8(0, 0, 0, 128); W as usize]);
    let half = 1.0 - 128.0 / 255.0;
    for flags in [PLANE_BASE_PQ, PLANE_BASE_PQ | PLANE_LINEAR_BLEND] {
        assert!(m.present_into(target, base, overlay, flags, Some(PAPER_WHITE)), "drawn");
        for (i, (&texel, &c)) in read(m, target, W).iter().zip(&levels).enumerate() {
            let alone = f64::from(tone(c)) / 255.0;
            let want = if flags & PLANE_LINEAR_BLEND == 0 { alone * half } else { srgb_encode(srgb_linear(alone) * half) };
            near(rgb8_of_bgra(texel), [code(want, 255.0); 3], 1, &format!("half black over level {i}, flags {flags}"));
        }
    }
    // A PQ overlay is tone-mapped as the base is.
    let pq_overlay = new_texture(m, format::mtl::RGB10A2_UNORM, W, READ);
    upload(m, pq_overlay, W, &mut texels);
    let mut srgb_black = vec![rgba8(0, 0, 0, 255); W as usize];
    let srgb = new_texture(m, format::mtl::RGBA8_UNORM, W, READ);
    upload(m, srgb, W, &mut srgb_black);
    assert!(
        m.present_into(
            target,
            srgb,
            pq_overlay,
            PLANE_OVERLAY_PQ,
            Some(PAPER_WHITE)
        ),
        "drawn"
    );
    for (i, (&texel, &c)) in read(m, target, W).iter().zip(&levels).enumerate() {
        near(
            rgb8_of_bgra(texel),
            [tone(c); 3],
            1,
            &format!("PQ overlay level {i}"),
        );
    }
    for handle in [base, target, overlay, pq_overlay, srgb] {
        m.release(handle);
    }
    assert_eq!(m.errors(), 0);
}

/// Without HDR output the present pass draws the plane as it always did
/// (whatever the plane flags say), and with HDR output sRGB planes into an
/// SDR target take the same path; a PQ target is refused without HDR.
#[test]
fn without_hdr_the_present_pass_draws_the_plane_as_it_is() {
    let Some(m) = bridge("without_hdr_the_present_pass_draws_the_plane_as_it_is") else {
        return;
    };
    const W: u32 = 64;
    let base = new_texture(m, format::mtl::RGBA8_UNORM, W, READ);
    let target = new_texture(m, format::mtl::BGRA8_UNORM, W, READ_AND_DRAW);
    let mut texels: Vec<u32> = (0..W)
        .map(|i| {
            rgba8(
                (i * 4) as u8,
                (255 - i * 3) as u8,
                (i * 37 % 256) as u8,
                255,
            )
        })
        .collect();
    upload(m, base, W, &mut texels);
    let want: Vec<[u32; 3]> = texels
        .iter()
        .map(|t| {
            let [r, g, b, _] = t.to_le_bytes();
            [u32::from(r), u32::from(g), u32::from(b)]
        })
        .collect();
    for (flags, hdr) in [
        (0, None),
        (PLANE_BASE_PQ | PLANE_OVERLAY_PQ, None),
        (0, Some(PAPER_WHITE)),
    ] {
        assert!(m.present_into(target, base, 0, flags, hdr), "drawn");
        let got: Vec<[u32; 3]> = read(m, target, W).into_iter().map(rgb8_of_bgra).collect();
        assert_eq!(got, want, "flags {flags}, HDR {hdr:?}");
    }
    let pq_target = new_texture(m, format::mtl::RGB10A2_UNORM, W, READ_AND_DRAW);
    assert!(
        !m.present_into(pq_target, base, 0, 0, None),
        "a PQ target without HDR"
    );
    for handle in [base, target, pq_target] {
        m.release(handle);
    }
    assert_eq!(m.errors(), 0);
}

/// The HDR decision asks AppKit for the displays' range: a potential EDR
/// headroom of at least 1 when it could be asked.
#[test]
fn the_displays_range_is_asked_through_appkit() {
    let Some(m) = bridge("the_displays_range_is_asked_through_appkit") else {
        return;
    };
    match m.display_headroom() {
        Some(h) => {
            assert!(h.is_finite() && h >= 1.0, "headroom {h}");
            println!("the displays' largest potential EDR headroom: {h}");
        }
        None => println!("the displays could not be asked (no display driver in this run)"),
    }
}

/// Pad input counts as the player being there (`gdk_gpu::user_activity`):
/// macOS takes it, and again for the same assertion.
#[test]
fn macos_takes_user_activity() {
    let Some(m) = bridge("macos_takes_user_activity") else {
        return;
    };
    assert!(m.user_activity());
    assert!(m.user_activity());
}
