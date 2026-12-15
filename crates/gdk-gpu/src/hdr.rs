//! mac: HDR10 output, `MACBOX_HDR=1` (off by default).
//!
//! The title asks for HDR at start (`XDisplayTryEnableHdrMode`, in
//! `gdk_hle`), and several times more after. Told yes, it renders its scene
//! as PQ (SMPTE ST 2084) over BT.2020, a plane in colour space 12, and
//! often its interface as a second, sRGB plane. The Metal presenter then
//! shows the PQ plane through an extended-range layer with HDR10 metadata
//! and converts sRGB planes to PQ at a paper white. One decision, made once
//! here ([`active`]), serves both the title's answer and the presenter, so
//! they cannot disagree.
//!
//! HDR is on only when `MACBOX_HDR` asks for it, the Metal presenter is in
//! use (`MACBOX_GPU=metal`; the D3DMetal path shows nothing as HDR) and a
//! display can show extended range (its potential EDR headroom is above
//! 1). Otherwise the title is told no and renders SDR as it always did.
//! If the window later sits on a display without headroom, the presenter
//! tone-maps the PQ plane to SDR itself (`tools/macos/metal-bridge.sh`).
//! `MACBOX_HDR=force` skips the display check, for testing.

use std::ffi::OsStr;
use std::sync::OnceLock;

/// What `MACBOX_HDR` asks for: off, on when a display can show it, or on
/// whatever the displays say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Asked {
    Off,
    On,
    Force,
}

/// `MACBOX_HDR`'s value as the other switches read theirs
/// (`crate::switch`): unset or `0` is off, anything else on; `force`
/// (any case, spaces around it left out) skips the display check.
pub(crate) fn asked_from(value: Option<&OsStr>) -> Asked {
    if !crate::switch::value_is_on(value) {
        return Asked::Off;
    }
    match value.and_then(OsStr::to_str).map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("force") => Asked::Force,
        _ => Asked::On,
    }
}

/// The display luminance the title is told, in nits: least, most, and
/// most over the whole frame (`XDisplayHdrModeInfo`), from
/// `MACBOX_HDR_MIN_NITS` (finite and at least 0, below the peak; default
/// 0), `MACBOX_HDR_NITS` (finite and above 0; default 1000) and
/// `MACBOX_HDR_FULL_NITS` (finite and above 0, at most the peak; default
/// the peak). Values are trimmed; a refused value takes the default. The
/// presenter's HDR10 metadata uses the same numbers.
pub(crate) fn nits_from(min: Option<&str>, max: Option<&str>, full: Option<&str>) -> [f32; 3] {
    let number = |v: Option<&str>| {
        v.and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
    };
    let peak = number(max).filter(|&v| v > 0.0).unwrap_or(1000.0);
    let least = number(min).filter(|&v| v >= 0.0 && v < peak).unwrap_or(0.0);
    let whole = number(full)
        .filter(|&v| v > 0.0)
        .map_or(peak, |v| v.min(peak));
    [least, peak, whole]
}

/// Whether `MACBOX_HDR_INTERFACE_BLEND`'s `value` asks for `linear`: under
/// HDR an sRGB interface plane is mixed over the scene in linear light, as
/// before. By default it is mixed in sRGB's encoding, as without HDR and as
/// titles draw their translucent panels for.
#[cfg(any(windows, test))]
pub(crate) fn linear_blend_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("linear"))
}

/// [`linear_blend_from`] for this run's variable (read once).
#[cfg(windows)]
pub(crate) fn linear_blend() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| linear_blend_from(std::env::var("MACBOX_HDR_INTERFACE_BLEND").ok().as_deref()))
}

/// The paper white sRGB planes are shown at under HDR, in nits:
/// `MACBOX_HDR_PAPER_WHITE`, clamped to 80..=500; default 203 (the
/// graphics white of ITU-R BT.2408).
pub(crate) fn paper_white_from(value: Option<&str>) -> f32 {
    value
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_PAPER_WHITE)
        .clamp(80.0, 500.0)
}

const DEFAULT_PAPER_WHITE: f32 = 203.0;

/// Whether HDR is on, and why not when it is not: `asked` (the switch),
/// `metal` (the Metal presenter is in use), `headroom` (the largest
/// potential EDR headroom of the displays; `None`: not known).
pub(crate) fn decide(asked: Asked, metal: bool, headroom: Option<f64>) -> Result<(), &'static str> {
    match (asked, metal, headroom) {
        (Asked::Off, ..) => Err("MACBOX_HDR is off"),
        (_, false, _) => Err("HDR output needs the Metal presenter (MACBOX_GPU=metal)"),
        (Asked::Force, true, _) => Ok(()),
        (Asked::On, true, None) => {
            Err("the displays could not be asked for their range (MACBOX_HDR=force skips it)")
        }
        (Asked::On, true, Some(h)) if h > 1.0 => Ok(()),
        (Asked::On, true, Some(_)) => Err("no display shows extended range (EDR headroom 1)"),
    }
}

/// Whether HDR output is on for this run (decided once, at the first
/// question; the title's answer and the presenter both ask here).
pub fn active() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = asked_from(std::env::var_os("MACBOX_HDR").as_deref());
        if asked == Asked::Off {
            return false;
        }
        let metal = metal_presenter();
        let headroom = if metal && asked == Asked::On {
            display_headroom()
        } else {
            None
        };
        match decide(asked, metal, headroom) {
            Ok(()) => {
                tracing::info!(
                    ?asked,
                    headroom,
                    nits = ?nits(),
                    paper_white = paper_white(),
                    "HDR10 output on: PQ planes are shown as HDR, sRGB planes at the paper white"
                );
                true
            }
            Err(why) => {
                tracing::warn!(
                    ?asked,
                    headroom,
                    "HDR10 output off: {why}; the title is told SDR"
                );
                false
            }
        }
    })
}

/// [`nits_from`] for this run's variables (read once).
pub fn nits() -> [f32; 3] {
    static NITS: OnceLock<[f32; 3]> = OnceLock::new();
    *NITS.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        nits_from(
            var("MACBOX_HDR_MIN_NITS").as_deref(),
            var("MACBOX_HDR_NITS").as_deref(),
            var("MACBOX_HDR_FULL_NITS").as_deref(),
        )
    })
}

/// [`paper_white_from`] for this run's variable (read once).
pub fn paper_white() -> f32 {
    static NITS: OnceLock<f32> = OnceLock::new();
    *NITS.get_or_init(|| paper_white_from(std::env::var("MACBOX_HDR_PAPER_WHITE").ok().as_deref()))
}

fn metal_presenter() -> bool {
    #[cfg(windows)]
    {
        crate::metal::on()
    }
    #[cfg(not(windows))]
    false
}

/// The largest potential EDR headroom of the displays, through the bridge.
fn display_headroom() -> Option<f64> {
    #[cfg(windows)]
    {
        crate::metal::metal().and_then(crate::metal::Metal::display_headroom)
    }
    #[cfg(not(windows))]
    None
}

/// The colour space of an HDR10 plane: PQ over BT.2020
/// (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`).
#[cfg(any(windows, test))]
pub(crate) const HDR10_COLOUR_SPACE: u32 = 12;

/// The size of a present plane's description, and where its colour space
/// is in it (after the frame token, the resource count and list, and two
/// pointers to the part of each resource shown and where).
#[cfg(any(windows, test))]
pub(crate) const PLANE_BYTES: usize = 72;
#[cfg(any(windows, test))]
pub(crate) const PLANE_COLOUR_SPACE: usize = 40;

/// Each found plane's colour space, read with `read_u32` (a checked read)
/// from the planes at `base`: only where the layout is known, that is
/// the planes lie [`PLANE_BYTES`] apart (`stride`), or there is one plane.
#[cfg(any(windows, test))]
pub(crate) fn colour_spaces(
    base: usize,
    found: usize,
    stride: Option<usize>,
    read_u32: impl Fn(usize) -> Option<u32>,
) -> Vec<Option<u32>> {
    let known = match stride {
        Some(s) => s == PLANE_BYTES,
        None => found == 1,
    };
    (0..found)
        .map(|k| {
            if known {
                read_u32(base + k * PLANE_BYTES + PLANE_COLOUR_SPACE)
            } else {
                None
            }
        })
        .collect()
}

/// The plane shown as the base under HDR: the first in the HDR10 colour
/// space. Under HDR a title can give its interface first (sRGB, 8 bits)
/// and its scene second (PQ, 10 bits); taking the first as the base would
/// lay an opaque scene over the interface and show an sRGB plane as PQ.
#[cfg(any(windows, test))]
pub(crate) fn hdr_base(spaces: &[Option<u32>]) -> Option<usize> {
    spaces.iter().position(|&s| s == Some(HDR10_COLOUR_SPACE))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_is_off_unless_asked_and_force_skips_the_display() {
        let asked = |v: Option<&str>| asked_from(v.map(OsStr::new));
        assert_eq!(asked(None), Asked::Off);
        assert_eq!(asked(Some("0")), Asked::Off);
        for v in ["1", "yes", " 1"] {
            assert_eq!(asked(Some(v)), Asked::On, "{v:?}");
        }
        for v in ["force", "FORCE", " force "] {
            assert_eq!(asked(Some(v)), Asked::Force, "{v:?}");
        }
    }

    #[test]
    fn the_interface_is_mixed_as_without_hdr_unless_linear_is_asked() {
        for v in [None, Some(""), Some("0"), Some("gamma")] {
            assert!(!linear_blend_from(v), "{v:?}");
        }
        assert!(linear_blend_from(Some("linear")) && linear_blend_from(Some(" Linear ")));
    }

    #[test]
    fn hdr_needs_the_metal_presenter_and_a_display_with_headroom() {
        assert!(decide(Asked::Off, true, Some(16.0)).is_err());
        assert!(decide(Asked::On, false, Some(16.0)).is_err());
        assert!(decide(Asked::Force, false, None).is_err());
        assert!(decide(Asked::On, true, None).is_err());
        assert!(decide(Asked::On, true, Some(1.0)).is_err());
        assert!(decide(Asked::On, true, Some(16.0)).is_ok());
        assert!(decide(Asked::Force, true, Some(1.0)).is_ok());
        assert!(decide(Asked::Force, true, None).is_ok());
    }

    #[test]
    fn luminance_defaults_and_refused_values() {
        assert_eq!(nits_from(None, None, None), [0.0, 1000.0, 1000.0]);
        assert_eq!(nits_from(None, Some(" 800 "), None), [0.0, 800.0, 800.0]);
        assert_eq!(
            nits_from(Some("0.005"), Some("1600"), Some("600")),
            [0.005, 1600.0, 600.0]
        );
        for bad in ["0", "-1", "NaN", "inf", "-inf", "x", ""] {
            assert_eq!(
                nits_from(None, Some(bad), None),
                [0.0, 1000.0, 1000.0],
                "peak {bad:?}"
            );
            assert_eq!(
                nits_from(None, None, Some(bad)),
                [0.0, 1000.0, 1000.0],
                "full {bad:?}"
            );
        }
        for bad in ["-1", "NaN", "inf", "1000", "2000"] {
            assert_eq!(nits_from(Some(bad), None, None)[0], 0.0, "min {bad:?}");
        }
        assert_eq!(
            nits_from(None, Some("600"), Some("900")),
            [0.0, 600.0, 600.0],
            "the whole frame is at most the peak"
        );
    }

    #[test]
    fn paper_white_defaults_to_bt2408_and_is_clamped() {
        assert_eq!(paper_white_from(None), 203.0);
        assert_eq!(paper_white_from(Some(" 300 ")), 300.0);
        assert_eq!(paper_white_from(Some("10")), 80.0);
        assert_eq!(paper_white_from(Some("4000")), 500.0);
        assert_eq!(paper_white_from(Some("NaN")), 203.0);
        assert_eq!(paper_white_from(Some("inf")), 203.0);
    }

    /// Synthetic present planes, 72 bytes each, with these colour spaces.
    fn planes(spaces: &[u32]) -> Vec<u8> {
        let mut bytes = vec![0u8; PLANE_BYTES * spaces.len()];
        for (k, s) in spaces.iter().enumerate() {
            let at = k * PLANE_BYTES + PLANE_COLOUR_SPACE;
            bytes[at..at + 4].copy_from_slice(&s.to_le_bytes());
        }
        bytes
    }

    fn read(bytes: &[u8]) -> impl Fn(usize) -> Option<u32> + '_ {
        |at| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    }

    #[test]
    fn the_hdr_base_is_the_first_pq_plane() {
        let two = planes(&[0, 12]);
        let spaces = colour_spaces(0, 2, Some(PLANE_BYTES), read(&two));
        assert_eq!(spaces, [Some(0), Some(12)]);
        assert_eq!(
            hdr_base(&spaces),
            Some(1),
            "the interface first, the scene second"
        );

        let two = planes(&[12, 0]);
        let spaces = colour_spaces(0, 2, Some(PLANE_BYTES), read(&two));
        assert_eq!(hdr_base(&spaces), Some(0));

        let one = planes(&[12]);
        let spaces = colour_spaces(0, 1, None, read(&one));
        assert_eq!(spaces, [Some(12)]);
        assert_eq!(hdr_base(&spaces), Some(0));

        let sdr = planes(&[0, 0]);
        assert_eq!(
            hdr_base(&colour_spaces(0, 2, Some(PLANE_BYTES), read(&sdr))),
            None,
            "SDR planes: the usual rule"
        );
    }

    #[test]
    fn colour_spaces_are_read_only_where_the_layout_is_known() {
        let two = planes(&[0, 12]);
        assert_eq!(
            colour_spaces(0, 2, Some(64), read(&two)),
            [None, None],
            "another stride"
        );
        assert_eq!(
            colour_spaces(0, 2, None, read(&two)),
            [None, None],
            "two planes, no stride"
        );
        assert_eq!(colour_spaces(0, 1, None, |_| None), [None], "a failed read");
    }
}
