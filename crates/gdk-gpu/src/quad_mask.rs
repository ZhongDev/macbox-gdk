//! mac: the console's per-quad sample mask on the Metal backend
//! (`MACBOX_QUAD_MASK`, on by default).
//!
//! Newer lists' method 0x470 (`OMSetSampleMaskX(u64)`) is a sample mask
//! over a 2x2 quad: 16 bits for pixel `i` at bits `16 i`, pixel `i` the one
//! at `(x & 1) | (y & 1) << 1` (`gdk_shader::emit::Options::quad_mask`).
//! Titles use partial masks in complementary pairs (25/50/75 %) to dither
//! one level of detail into the next; drawn whole, both levels cover every
//! pixel and fight in depth. Metal has no pipeline sample mask, so a draw
//! under a mask that leaves pixels out runs a variant of its pipeline whose
//! pixel program discards those pixels at entry, with no early depth
//! (`crate::pipeline::metal_quad_pipeline`); a pipeline without one that
//! writes no render target gets a pixel program that only does that
//! (`gdk_shader::emit::quad_mask_ps`).
//! Each variant is made once, by
//! the pipeline workers, the first time a draw needs it, and kept; no draw
//! waits for one. Until it is made, the draw is drawn whole, as before. A
//! run lists the variants it drew with, so the next starts them at the
//! title pipeline's creation.
//!
//! What a mask does to a draw ([`class`]): within the pipeline's sample
//! count and static sample mask, a mask that keeps every sample of every
//! pixel is no mask; one that keeps none skips the draw if no stage of it
//! stores (else it runs with every pixel discarded, the vertex stage's
//! stores kept); otherwise a pixel with at least one sample kept is drawn,
//! whole (exact with one sample). A mask whose pixels each keep a sample
//! but not all of them (multisampled only) is drawn whole.
//!
//! How long a mask lasts is inferred: by default until the list sets a
//! pipeline (or is reset), as the other hosts that apply it do; worst case
//! a draw that should be masked is drawn whole, as before. `list` keeps it
//! until the list's reset (`MACBOX_MASK_COUNT=1` counts the draws the two
//! rules tell apart). Not applied: pixel programs that store or run atomics
//! (refused by the translation, drawn whole), mesh pipelines translated
//! together with their pixel program (linked to fit Metal's mesh output
//! limit), pipelines without a pixel program that write a render target,
//! and the D3D12 backend.
//!
//! `MACBOX_QUAD_MASK=0`: every draw whole, as before (the mask is logged
//! and counted only); `list`: the mask lasts until the list's reset.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;

/// How the mask is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Not at all (`MACBOX_QUAD_MASK=0`).
    Off,
    /// Until the list sets a pipeline or is reset (the default).
    Pipeline,
    /// Until the list's reset (`MACBOX_QUAD_MASK=list`).
    List,
}

/// The mode a value of the switch asks for.
fn mode_of(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("0") => Mode::Off,
        Some(v) if v.eq_ignore_ascii_case("list") => Mode::List,
        _ => Mode::Pipeline,
    }
}

/// `MACBOX_QUAD_MASK`, read once.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = mode_of(std::env::var("MACBOX_QUAD_MASK").ok().as_deref());
        match mode {
            Mode::Off => tracing::info!("MACBOX_QUAD_MASK=0: draws under the per-quad sample mask (0x470) are drawn whole, as before"),
            Mode::List => tracing::info!("MACBOX_QUAD_MASK=list: the per-quad sample mask (0x470) is applied and lasts until the list's reset"),
            Mode::Pipeline => {}
        }
        mode
    })
}

/// Whether the mask is applied (`MACBOX_QUAD_MASK` is not `0`).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// What a draw under a mask does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Every sample of every pixel: as without a mask.
    Whole,
    /// The pixels (bit `i` for pixel `i`) that keep a sample; some are out.
    Pixels(u8),
    /// No sample at all.
    Skip,
}

/// What `mask` does to a draw with `samples` samples a pixel and the static
/// sample mask `pso` of its pipeline.
pub(crate) fn class(mask: u64, samples: u32, pso: u32) -> Class {
    let all = if samples >= 16 { 0xffff } else { (1u64 << samples.max(1)) - 1 };
    let enabled = all & u64::from(pso);
    let mut keep = 0u8;
    let mut every = true;
    for i in 0..4 {
        let field = mask >> (16 * i) & enabled;
        if field != 0 {
            keep |= 1 << i;
        }
        every &= field == enabled;
    }
    match keep {
        0 => Class::Skip,
        _ if every => Class::Whole,
        0xf => Class::Whole,
        bits => Class::Pixels(bits),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_sample_masks_name_their_pixels() {
        assert_eq!(class(0x0000_ffff_ffff_0000, 1, u32::MAX), Class::Pixels(0b0110));
        assert_eq!(class(0xffff_0000_0000_ffff, 1, u32::MAX), Class::Pixels(0b1001));
        assert_eq!(class(0xffff, 1, u32::MAX), Class::Pixels(0b0001));
        assert_eq!(class(0xffff_ffff_ffff_0000, 1, u32::MAX), Class::Pixels(0b1110));
        assert_eq!(class(0x0001_0001_0001_0001, 1, u32::MAX), Class::Whole);
        assert_eq!(class(u64::MAX, 1, u32::MAX), Class::Whole);
        assert_eq!(class(0, 1, u32::MAX), Class::Skip);
        // Samples past the first do not count with one.
        assert_eq!(class(0xfffe_fffe_fffe_fffe, 1, u32::MAX), Class::Skip);
        // Complementary pairs: every pixel in exactly one.
        for (a, b) in [(0x0000_ffff_ffff_0000u64, 0xffff_0000_0000_ffffu64), (0xffff, !0xffff)] {
            let (Class::Pixels(x), Class::Pixels(y)) = (class(a, 1, !0), class(b, 1, !0)) else { panic!() };
            assert_eq!((x & y, x | y), (0, 0xf));
        }
    }

    #[test]
    fn multisampled_masks_keep_a_pixel_with_any_sample() {
        // Four samples, half of each pixel's: drawn whole (approximate).
        assert_eq!(class(0x0003_0003_0003_0003, 4, u32::MAX), Class::Whole);
        // Every sample of two pixels, none of the others.
        assert_eq!(class(0x0000_000f_000f_0000, 4, u32::MAX), Class::Pixels(0b0110));
        // One sample of pixel 0 only.
        assert_eq!(class(0x0000_0000_0000_0008, 4, u32::MAX), Class::Pixels(0b0001));
        // Bits past the sample count are not samples.
        assert_eq!(class(0x00f0_00f0_00f0_00f0, 4, u32::MAX), Class::Skip);
        assert_eq!(class(0x000f_000f_000f_000f, 4, u32::MAX), Class::Whole);
    }

    #[test]
    fn the_pipelines_static_mask_limits_the_samples() {
        // Static mask 0b0101 of four samples: pixel fields 0b1010 keep none.
        assert_eq!(class(0x000a_000a_0005_0005, 4, 0b0101), Class::Pixels(0b0011));
        // A field equal to the enabled samples is every sample.
        assert_eq!(class(0x0005_0005_0005_0005, 4, 0b0101), Class::Whole);
        assert_eq!(class(u64::MAX, 4, 0), Class::Skip);
    }

    #[test]
    fn the_switch_reads_off_list_or_on() {
        assert_eq!(mode_of(None), Mode::Pipeline);
        assert_eq!(mode_of(Some("1")), Mode::Pipeline);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some(" 0 ")), Mode::Off);
        assert_eq!(mode_of(Some("list")), Mode::List);
        assert_eq!(mode_of(Some("LIST")), Mode::List);
    }
}
