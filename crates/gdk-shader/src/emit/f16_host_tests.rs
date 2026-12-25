//! `MACBOX_F16_HOST=1` (`lower::host16`, `Mac::f16_host`): 16-bit float
//! results through the host's conversion, the fused `v_fma_f16` through an
//! f32 multiply-add.
//!
//! What runs on any host: CPU models of both forms over every f16 and the
//! f32 values around and between them, and of the multiply-add at its edge
//! cases, saying exactly where they differ (`lower::host16`'s notes); and
//! what the switch changes in a translation. What D3DMetal's conversion
//! does is the GPU test at the end (Windows, under Wine on the Mac: run by
//! `tools/macos/f16-host-probe.sh`, which holds the shared lock).
//!
//! The host form's defined behaviour is D3D's: `f32tof16`
//! (`dx.op.legacyF32ToF16`) rounds to nearest even or toward zero, the
//! implementation's choice; `f16tof32` is exact. The models take both.

use super::lower::{self, Mac};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

// ---- f16 models ----

/// The value of every f16, by its bits (NaN for a NaN pattern).
fn values() -> &'static [f64] {
    static VALUES: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    VALUES.get_or_init(|| (0..=0xFFFFu16).map(value16_of).collect())
}

/// The value of the f16 `h`.
fn value16(h: u16) -> f64 {
    values()[usize::from(h)]
}

fn value16_of(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from(h >> 10 & 0x1F), f64::from(h & 0x3FF));
    sign * match e {
        0 => m * 2f64.powi(-24),
        0x1F if m == 0.0 => f64::INFINITY,
        0x1F => f64::NAN,
        _ => (1024.0 + m) * 2f64.powi(e - 25),
    }
}

/// `f16tof32`: exact for every f16 (D3D, and `legacyF16ToF32`).
fn widen(h: u16) -> f32 {
    if h & 0x7FFF > 0x7C00 {
        // A NaN keeps its payload's top bits.
        return f32::from_bits(
            u32::from(h & 0x8000) << 16 | 0x7F80_0000 | u32::from(h & 0x3FF) << 13,
        );
    }
    value16(h) as f32
}

/// The quieted NaN of the f32 NaN `x` as the exact form makes it: the top 10
/// bits of the payload, quieted, and the sign.
fn nan16(x: u32) -> u16 {
    (x >> 16 & 0x8000 | 0x7E00 | x >> 13 & 0x3FF) as u16
}

/// The neighbours of `a` (finite, not negative) among the f16 magnitudes:
/// the largest at or below it and the next above it (0x7C00 above 65,504,
/// with the value 65,536 that rounding gives it).
fn neighbours(a: f64) -> (u16, u16) {
    // Positive f16 magnitudes increase with their bit patterns.
    let lo = values()[..0x7C00].partition_point(|&v| v <= a) - 1;
    (lo as u16, lo as u16 + 1)
}

/// Whether `x` (finite) lies halfway between two f16 magnitudes (65,520
/// between 65,504 and the step past it): the f16 rounding's tie.
fn f16_midpoint(x: f32) -> bool {
    let a = f64::from(x.abs());
    let (lo, hi) = neighbours(a);
    a == (value16(lo) + step_value(hi)) / 2.0
}

/// `value16`, with 0x7C00 as 65,536 (the step past 65,504).
fn step_value(h: u16) -> f64 {
    if h == 0x7C00 { 65536.0 } else { value16(h) }
}

/// The f32 `x` rounded to f16, to nearest even (IEEE 754, f16 denormals
/// kept, 65,520 and above to infinity), NaN as [`nan16`].
fn rne16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    if x.is_nan() {
        return nan16(bits);
    }
    let a = f64::from(x.abs());
    if a.is_infinite() || a >= 65536.0 {
        return sign | 0x7C00;
    }
    let (lo, hi) = neighbours(a);
    if value16(lo) == a {
        return sign | lo;
    }
    // The midpoint of two f16s is exact in f64, and so the compare.
    let mid = (value16(lo) + step_value(hi)) / 2.0;
    let r = if a < mid {
        lo
    } else if a > mid {
        hi
    } else if lo & 1 == 0 {
        lo
    } else {
        hi
    };
    sign | r
}

/// The f32 `x` rounded to f16 toward zero (65,504 for finite values above
/// it), NaN as [`nan16`].
fn rtz16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    if x.is_nan() {
        return nan16(bits);
    }
    let a = f64::from(x.abs());
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    if a >= 65504.0 {
        return sign | 0x7BFF;
    }
    sign | neighbours(a).0
}

/// `Lower::narrow16`, the exact form, operation for operation (`rtz`: its
/// toward-zero form).
fn exact_narrow16(x: u32, rtz: bool) -> u16 {
    let sign = x >> 16 & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let rebased = a.wrapping_sub(0x3800_0000);
    let normal = if rtz {
        rebased >> 13
    } else {
        let lsb = rebased >> 13 & 1;
        rebased.wrapping_add(0xFFF).wrapping_add(lsb) >> 13
    };
    let normal = if normal >= 0x7C00 {
        if rtz { 0x7BFF } else { 0x7C00 }
    } else {
        normal
    };
    let normal = if a == 0x7F80_0000 { 0x7C00 } else { normal };
    let e = a >> 23;
    let s = 126u32.wrapping_sub(e).min(31);
    let mant = if e == 0 { 0 } else { a & 0x7F_FFFF | 0x80_0000 };
    let q = mant >> s;
    let den = if rtz {
        q
    } else {
        let s1 = s.wrapping_sub(1);
        let half = mant.wrapping_shr(s1) & 1;
        let below = 1u32.wrapping_shl(s1).wrapping_sub(1);
        let rest = u32::from(mant & below != 0);
        q + (half & (rest | q & 1))
    };
    let r = if a < 0x3880_0000 { den } else { normal };
    let r = if a > 0x7F80_0000 {
        a >> 13 & 0x3FF | 0x7E00
    } else {
        r
    };
    (r | sign) as u16
}

/// The switch's toward-zero form (`Lower::f16_toward_zero`) over a host
/// conversion `host`: its result, one step back where it rounded away.
fn toward_zero_form(x: f32, host: fn(f32) -> u16) -> u16 {
    let h = host(x);
    let back = widen(h);
    // Ordered: never for NaN.
    if back.abs() > x.abs() { h - 1 } else { h }
}

/// f32 inputs for the conversion: every finite f16 of either sign, and
/// between each and the next magnitude its quarter points, the midpoint and
/// the f32s next to it and to both ends; then infinities, NaNs, f32
/// denormals, the least f16 denormal's half and the overflow edge.
fn conversion_inputs() -> Vec<u32> {
    let mut xs = Vec::new();
    for h in 0..0x7C00u16 {
        let (v, next) = (value16(h) as f32, step_value(h + 1) as f32);
        let mid = (value16(h) + step_value(h + 1)) / 2.0;
        let q = (next - v) / 4.0;
        let mid = mid as f32;
        let up = |x: f32| f32::from_bits(x.to_bits() + 1);
        let down = |x: f32| f32::from_bits(x.to_bits() - 1);
        for x in [
            v,
            up(v),
            v + q,
            down(mid),
            mid,
            up(mid),
            next - q,
            down(next),
        ] {
            xs.push(x.to_bits());
            xs.push(x.to_bits() | 0x8000_0000);
        }
    }
    xs.extend([
        0x7F80_0000,
        0xFF80_0000, // infinities
        0x7FC0_0000,
        0xFFC0_0000,
        0x7F80_0001,
        0x7FA0_0000,
        0x7FFF_FFFF,
        0x7FC0_1000,
        0x7FBF_E000, // NaNs
        0x0000_0001,
        0x8000_0001,
        0x007F_FFFF,
        0x807F_FFFF,
        0x0040_0000, // f32 denormals
        0x3300_0000,
        0x3300_0001,
        0x32FF_FFFF, // 2^-25: half the least f16 denormal
        0x477F_F000,
        0x477F_EFFF,
        0x477F_F001,
        0x4780_0000,
        0x4F00_0000,
        0x7F7F_FFFF,
        0xFF7F_FFFF, // overflow
    ]);
    xs
}

/// The exact form is IEEE rounding (nearest even, or toward zero in its
/// toward-zero form) for every input, NaNs as [`nan16`]: what the host form
/// is where the host rounds to nearest even.
#[test]
fn the_exact_narrowing_is_ieee_rounding() {
    let mut bad = Vec::new();
    for x in conversion_inputs() {
        let f = f32::from_bits(x);
        for (rtz, want) in [(false, rne16(f)), (true, rtz16(f))] {
            let got = exact_narrow16(x, rtz);
            if got != want && bad.len() < 10 {
                bad.push(format!(
                    "{x:#010x} rtz {rtz}: exact {got:#06x}, IEEE {want:#06x}"
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Over all 65,536 f16s: the widening is exact and both roundings give
/// every f16 back, so a host form of nearest-even conversion changes no f16
/// value that passes through it; a NaN comes back quieted with its payload.
#[test]
fn every_f16_comes_back_from_both_roundings() {
    for h in 0..=0xFFFFu16 {
        let f = widen(h);
        let nan = h & 0x7FFF > 0x7C00;
        let want = if nan { h | 0x0200 } else { h };
        assert!(
            nan || f64::from(f).to_bits() == value16(h).to_bits(),
            "{h:#06x}"
        );
        for (what, got) in [
            ("nearest even", rne16(f)),
            ("toward zero", rtz16(f)),
            ("exact form", exact_narrow16(f.to_bits(), false)),
            ("exact toward-zero form", exact_narrow16(f.to_bits(), true)),
            (
                "toward-zero form on a nearest-even host",
                toward_zero_form(f, rne16),
            ),
            (
                "toward-zero form on a toward-zero host",
                toward_zero_form(f, rtz16),
            ),
        ] {
            assert_eq!(got, want, "{h:#06x}: {what}");
        }
    }
}

/// Where the host form's nearest-even result differs from the exact form's,
/// and by how much: nowhere on a host that rounds to nearest even; on one
/// that rounds toward zero, exactly at the inputs that are not f16s, one
/// ulp nearer zero (65,504 for infinity at the top). The toward-zero form
/// is exact on both.
#[test]
fn the_host_form_differs_only_on_a_host_that_rounds_toward_zero() {
    let (mut inexact, mut differ) = (0usize, 0usize);
    for x in conversion_inputs() {
        let f = f32::from_bits(x);
        let exact = exact_narrow16(x, false);
        // A nearest-even host: the same, NaN bits aside.
        if !f.is_nan() {
            assert_eq!(rne16(f), exact, "{x:#010x}");
        }
        assert_eq!(
            toward_zero_form(f, rne16),
            exact_narrow16(x, true),
            "{x:#010x}"
        );
        assert_eq!(
            toward_zero_form(f, rtz16),
            exact_narrow16(x, true),
            "{x:#010x}"
        );
        if f.is_nan() {
            continue;
        }
        // A toward-zero host: an f16 stays; a value that is none comes out
        // one step nearer zero where the nearest even one is above it
        // (65,504 for an overflow to infinity).
        let host = rtz16(f);
        let inexact_here = f64::from(f) != value16(exact);
        inexact += usize::from(inexact_here);
        if host != exact {
            differ += 1;
            assert!(inexact_here, "{x:#010x}: an f16 changed");
            assert_eq!(exact - host, 1, "{x:#010x}: {host:#06x} for {exact:#06x}");
        }
    }
    eprintln!("toward-zero host: {differ} of {inexact} inexact inputs differ");
    assert!(inexact > 300_000 && differ > 100_000, "{inexact} {differ}");
}

// ---- the fused multiply-add ----

/// A finite f16 as `m * 2^e`, `m` signed.
fn parts(h: u16) -> (i128, i32) {
    let (e, m) = (i32::from(h >> 10 & 0x1F), i128::from(h & 0x3FF));
    let (m, e) = if e == 0 { (m, -24) } else { (1024 + m, e - 25) };
    (if h & 0x8000 != 0 { -m } else { m }, e)
}

/// A finite f16 as an integer times 2^-48 (every f16 product and sum is a
/// whole number of those).
fn units(h: u16) -> i128 {
    let (m, e) = parts(h);
    m << (e + 48)
}

/// The exact product of two finite f16s in units of 2^-48 (below 2^81).
fn product_units(a: u16, b: u16) -> i128 {
    let ((ma, ea), (mb, eb)) = (parts(a), parts(b));
    (ma * mb) << (ea + eb + 48)
}

/// `n` times 2^-48 rounded once to f16, nearest even; `negative_zero` says
/// the sign of an exact zero.
fn round_units(n: i128, negative_zero: bool) -> u16 {
    if n == 0 {
        return if negative_zero { 0x8000 } else { 0 };
    }
    let sign = if n < 0 { 0x8000 } else { 0 };
    let a = n.unsigned_abs();
    let msb = 127 - a.leading_zeros();
    let shift = msb.saturating_sub(10).max(24);
    let (mut q, r, half) = (a >> shift, a & ((1 << shift) - 1), 1u128 << (shift - 1));
    if r > half || r == half && q & 1 != 0 {
        q += 1;
    }
    let bits = ((shift - 24) << 10) as u128 + q;
    sign | if bits >= 0x7C00 { 0x7C00 } else { bits as u16 }
}

/// `v_fma_f16` as the console computes it: `a * b + c` rounded once.
fn fma_exact(a: u16, b: u16, c: u16) -> u16 {
    let finite = |h: u16| h & 0x7C00 != 0x7C00;
    if !(finite(a) && finite(b) && finite(c)) {
        return rne16((value16(a) * value16(b) + value16(c)) as f32);
    }
    let product_negative = (a ^ b) & 0x8000 != 0;
    let p = product_units(a, b);
    let s = p + units(c);
    // An exact zero is -0 only as -0 + -0 (round to nearest).
    let negative_zero = p == 0 && units(c) == 0 && product_negative && c & 0x8000 != 0;
    round_units(s, negative_zero)
}

/// The host form: the f32 multiply-add (the product is exact; fused or not
/// gives the same), then the conversion (nearest even).
fn fma_host(a: u16, b: u16, c: u16) -> u16 {
    rne16(widen(a) * widen(b) + widen(c))
}

/// Where the host form of `v_fma_f16` differs from the console's single
/// rounding, it is because the f32 sum is not exact and lies on an f16
/// midpoint, and the tie goes the way the exact sum does not lie: then by
/// one ulp. `None` where they agree; else the reason checked.
fn fma_difference(a: u16, b: u16, c: u16) -> Option<String> {
    let (exact, host) = (fma_exact(a, b, c), fma_host(a, b, c));
    let finite = |h: u16| h & 0x7C00 != 0x7C00;
    let sum = widen(a) * widen(b) + widen(c);
    let tie = finite(a) && finite(b) && finite(c) && f16_midpoint(sum) && {
        // The f32 sum is a whole number of 2^-48 too: exact below 2^-25,
        // and its last place no finer than that above.
        let s = product_units(a, b) + units(c);
        let s32 = (f64::from(sum) * 2f64.powi(48)) as i128;
        // The tie goes to the even neighbour; the exact sum lies above or
        // below the f32 one.
        let even_up = neighbours(f64::from(sum.abs())).0 & 1 != 0;
        let exact_up = s.abs() > s32.abs();
        s != s32 && even_up != exact_up
    };
    assert_eq!(
        host != exact,
        tie,
        "fma({a:#06x}, {b:#06x}, {c:#06x}): exact {exact:#06x}, host {host:#06x}"
    );
    (host != exact).then(|| {
        assert_eq!(host & 0x8000, exact & 0x8000);
        assert_eq!((host & 0x7FFF).abs_diff(exact & 0x7FFF), 1);
        format!("fma({a:#06x}, {b:#06x}, {c:#06x}): exact {exact:#06x}, host {host:#06x}")
    })
}

/// The product of two finite f16s is exact in f32 and never an f32
/// denormal, so `FMad` fused or not gives the same f32 sum: every
/// mantissa pair, at the extreme exponents.
#[test]
fn f16_products_are_exact_in_f32() {
    for x in 0..2048u32 {
        for y in (0..2048u32).step_by(7) {
            // Mantissas of 11 bits make a product of 22.
            assert!(x * y < 1 << 22);
        }
    }
    for (a, b) in [
        (0x0001u16, 0x0001u16),
        (0x7BFF, 0x7BFF),
        (0x03FF, 0x7BFF),
        (0x0001, 0x3C00),
    ] {
        let p = widen(a) * widen(b);
        assert_eq!(f64::from(p), value16(a) * value16(b));
        assert!(p.is_normal());
    }
}

/// The edge cases of `v_fma_f16`: the GPU test's (`valu_tests`) midpoint
/// witnesses, the two named in `lower::host16`, signs, zeros, saturation
/// ends, denormals, overflow and the non-finite values.
#[test]
fn the_host_fma_differs_only_where_the_f32_sum_lands_on_an_f16_midpoint() {
    // (a, b, c, exact, host)
    let cases: &[(u16, u16, u16, u16, u16)] = &[
        (0x3E00, 0x6C03, 0x0400, 0x6E05, 0x6E04), // 1.5 * 4108 + 2^-14
        (0x3E00, 0x6C01, 0x8400, 0x6E01, 0x6E02), // 1.5 * 4100 - 2^-14
        (0x3E00, 0x3956, 0x0001, 0x3C01, 0x3C00), // 1.5 * (683 / 1024) + 2^-24
        (0xBE00, 0x6C03, 0x8400, 0xEE05, 0xEE04), // the negative witness
        (0x3E00, 0x4000, 0x3C00, 0x4400, 0x4400), // 1.5 * 2 + 1
        (0x3E00, 0x6C03, 0, 0x6E04, 0x6E04),      // an exact tie, lower even
        (0x3E00, 0x6C01, 0, 0x6E02, 0x6E02),      // an exact tie, upper even
        (0x0400, 0x1000, 0, 0, 0),                // half the least denormal
        (0x0400, 0x1000, 1, 2, 2),                // a tie between denormals
        (0x7BFF, 0x3C00, 0x4C00, 0x7C00, 0x7C00), // 65,504 + 16: overflow at the midpoint
        (0x7BFF, 0x3C00, 0x4BFF, 0x7BFF, 0x7BFF), // just below it
        (0x8000, 0x3C00, 0x8000, 0x8000, 0x8000), // -0 * 1 + -0
        (0x8000, 0x3C00, 0x0000, 0x0000, 0x0000), // -0 * 1 + 0
        (0x3C00, 0x3C00, 0xBC00, 0x0000, 0x0000), // 1 - 1: +0
        (0x3C00, 0x3C00, 0x0000, 0x3C00, 0x3C00), // the saturation end
        (0x7C00, 0x3C00, 0xFC00, 0x7E00, 0x7E00), // inf - inf: NaN
        (0x7C00, 0x0000, 0x3C00, 0x7E00, 0x7E00), // inf * 0: NaN
        (0x7C00, 0x3C00, 0x3C00, 0x7C00, 0x7C00), // inf + 1
    ];
    for &(a, b, c, exact, host) in cases {
        let nan = |h: u16| h & 0x7FFF > 0x7C00;
        let (e, h) = (fma_exact(a, b, c), fma_host(a, b, c));
        if nan(exact) {
            assert!(nan(e) && nan(h), "fma({a:#06x}, {b:#06x}, {c:#06x})");
            continue;
        }
        assert_eq!((e, h), (exact, host), "fma({a:#06x}, {b:#06x}, {c:#06x})");
        fma_difference(a, b, c);
    }
    assert!(fma_difference(0x3E00, 0x3956, 0x0001).is_some());
}

/// The same characterisation over random triples of finite f16s, and over
/// products that are f16 midpoints with tiny addends (where the host form's
/// differences live): it holds for every one, and both kinds of difference
/// turn up.
#[test]
fn the_host_fma_differences_are_the_midpoint_ties_of_random_triples() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let finite = |h: u16| h & 0x7C00 != 0x7C00;
    let mut differ = 0;
    let mut checked = 0;
    while checked < 200_000 {
        let r = next();
        let (a, b, c) = (r as u16, (r >> 16) as u16, (r >> 32) as u16);
        if !(finite(a) && finite(b) && finite(c)) {
            continue;
        }
        checked += 1;
        differ += usize::from(fma_difference(a, b, c).is_some());
    }
    // Products on an f16 midpoint (factors of few bits make many), with
    // addends at and below half an f32 ulp of it.
    let mut ties = 0;
    let mut tie_differ = 0;
    for a in 0x0400u16..0x7800 {
        for b in [0x3E00u16, 0x3D00, 0x3F00, 0x3A00, 0x3956] {
            if !f16_midpoint(widen(a) * widen(b)) {
                continue;
            }
            ties += 1;
            for c in [0x0001u16, 0x8001, 0x0002, 0x8002, 0x0003, 0x0100, 0x8100] {
                tie_differ += usize::from(fma_difference(a, b, c).is_some());
            }
        }
    }
    eprintln!(
        "random: {differ} of {checked} differ; midpoint products: {tie_differ} of {} differ",
        7 * ties
    );
    assert!(ties > 1000, "{ties}");
    assert!(
        tie_differ > 0 && differ < checked / 100,
        "{differ} of {checked}, {tie_differ} at {ties} ties"
    );
}

// ---- the fused multiply-add rounded to odd ----

/// `n` times 2^-48 rounded once to f16 toward zero (65,504 for finite
/// values above it); `negative_zero` says the sign of an exact zero.
fn round_units_toward_zero(n: i128, negative_zero: bool) -> u16 {
    if n == 0 {
        return if negative_zero { 0x8000 } else { 0 };
    }
    let sign = if n < 0 { 0x8000 } else { 0 };
    let a = n.unsigned_abs();
    let msb = 127 - a.leading_zeros();
    let shift = msb.saturating_sub(10).max(24);
    let bits = ((shift - 24) << 10) as u128 + (a >> shift);
    sign | if bits >= 0x7C00 { 0x7BFF } else { bits as u16 }
}

/// The console's fused f16 multiply-add, `a * b + c` rounded once, to
/// nearest even or (`rtz`, MODE's 16-bit round mode 3) toward zero.
fn fma_exact_in(a: u16, b: u16, c: u16, rtz: bool) -> u16 {
    if !rtz {
        return fma_exact(a, b, c);
    }
    let finite = |h: u16| h & 0x7C00 != 0x7C00;
    if !(finite(a) && finite(b) && finite(c)) {
        return rtz16((value16(a) * value16(b) + value16(c)) as f32);
    }
    let product_negative = (a ^ b) & 0x8000 != 0;
    let p = product_units(a, b);
    let negative_zero = p == 0 && units(c) == 0 && product_negative && c & 0x8000 != 0;
    round_units_toward_zero(p + units(c), negative_zero)
}

/// `Lower::fused_half_sum`, operation for operation: the f32 sum of the
/// widened operands rounded to odd (its bits).
fn fused_half_sum(a: u16, b: u16, c: u16) -> u32 {
    let (a, b, c) = (widen(a), widen(b), widen(c));
    let product = a * b;
    let sum = product + c;
    let addend_hi = sum - product;
    let product_hi = sum - addend_hi;
    let error = (product - product_hi) + (c - addend_hi);
    let bits = sum.to_bits();
    let down = ((bits ^ error.to_bits()) as i32 >> 31) as u32;
    if error.abs() > 0.0 {
        bits.wrapping_add(down) | 1
    } else {
        bits
    }
}

/// The lowered forms of a fused f16 multiply-add with the exact narrowing
/// ([`exact_narrow16`]): rounded to odd first (the default), and an f32
/// multiply-add as before (`MACBOX_F16_FUSED_ODD=0` outside round mode 0
/// of `v_fma_f16`, and for `v_fmac_f16` and `v_pk_fma_f16` always).
fn fused_forms(a: u16, b: u16, c: u16, rtz: bool) -> (u16, u16) {
    let odd = exact_narrow16(fused_half_sum(a, b, c), rtz);
    let twice = exact_narrow16((widen(a) * widen(b) + widen(c)).to_bits(), rtz);
    (odd, twice)
}

/// Whether two f16 results agree: the same bits, or both NaN.
fn same16(x: u16, y: u16) -> bool {
    let nan = |h: u16| h & 0x7FFF > 0x7C00;
    x == y || nan(x) && nan(y)
}

/// Rounded to odd in f32 and then narrowed, a fused f16 multiply-add is
/// the console's single rounding, to nearest even and toward zero, over
/// the edge cases above, the GPU tests' witnesses, random triples of f16s
/// (non-finite ones too) and products on an f16 midpoint with tiny
/// addends; the f32 multiply-add rounded twice misses some in each mode.
#[test]
fn the_fused_multiply_add_rounded_to_odd_rounds_once() {
    let mut triples: Vec<(u16, u16, u16)> = vec![
        (0x3E00, 0x6C03, 0x0400),
        (0x3E00, 0x6C01, 0x8400),
        (0x3E00, 0x3956, 0x0001),
        (0xBE00, 0x6C03, 0x8400),
        (0x0400, 0x1000, 0),
        (0x0400, 0x1000, 1),
        (0x7BFF, 0x3C00, 0x4C00),
        (0x7BFF, 0x3C00, 0x4BFF),
        (0x8000, 0x3C00, 0x8000),
        (0x8000, 0x3C00, 0x0000),
        (0x3C00, 0x3C00, 0xBC00),
        (0x7C00, 0x3C00, 0xFC00),
        (0x7C00, 0x0000, 0x3C00),
        (0x7C00, 0x3C00, 0x3C00),
        (0x7E01, 0x3C00, 0x3C00),
        (0x3C00, 0x3C00, 0xFE01),
    ];
    // The witnesses of the GPU tests (`valu_tests`, the Metal test
    // `fused_f16_multiply_adds_round_once`), both halves of each.
    for (a, b, c, _, _) in FUSED_WITNESSES {
        for shift in [0, 16] {
            triples.push((
                (a >> shift) as u16,
                (b >> shift) as u16,
                (c >> shift) as u16,
            ));
        }
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..300_000 {
        let r = next();
        triples.push((r as u16, (r >> 16) as u16, (r >> 32) as u16));
    }
    for a in 0x0400u16..0x7800 {
        for b in [0x3E00u16, 0x3D00, 0x3F00, 0x3A00, 0x3956] {
            if f16_midpoint(widen(a) * widen(b)) {
                for c in [0x0001u16, 0x8001, 0x0002, 0x8002, 0x0003, 0x0100, 0x8100] {
                    triples.push((a, b, c));
                }
            }
        }
    }
    for rtz in [false, true] {
        let mut twice_missed = 0;
        for &(a, b, c) in &triples {
            let want = fma_exact_in(a, b, c, rtz);
            let (odd, twice) = fused_forms(a, b, c, rtz);
            assert!(
                same16(odd, want),
                "fma({a:#06x}, {b:#06x}, {c:#06x}), toward zero {rtz}: {odd:#06x}, want {want:#06x}"
            );
            twice_missed += usize::from(!same16(twice, want));
        }
        eprintln!(
            "toward zero {rtz}: rounded to odd, all {} exact; rounded twice, {twice_missed} missed",
            triples.len()
        );
        assert!(twice_missed > 0);
    }
    // The witnesses' own expectations are the single rounding.
    for (a, b, c, nearest, toward_zero) in FUSED_WITNESSES {
        for shift in [0, 16] {
            let h = |x: u32| (x >> shift) as u16;
            assert!(same16(fma_exact_in(h(a), h(b), h(c), false), h(nearest)));
            assert!(same16(fma_exact_in(h(a), h(b), h(c), true), h(toward_zero)));
        }
    }
}

/// Fused f16 multiply-adds whose f32 sum rounds onto (or across) an f16
/// rounding boundary, as pairs of halves: (a, b, c, a * b + c rounded to
/// nearest even, rounded toward zero). After larp 11f4b76bf's GPU test.
#[rustfmt::skip]
pub(super) const FUSED_WITNESSES: [(u32, u32, u32, u32, u32); 8] = [
    (0x3802_3E00, 0x4100_3C01, 0x0001_8001, 0x3D03_3E01, 0x3D02_3E01),
    (0x2014_BE00, 0x2BD9_3C01, 0x3C00_0001, 0x3C01_BE01, 0x3C00_BE01),
    (0x0001_4450, 0x3800_40E0, 0x0001_8002, 0x0002_4941, 0x0001_4941),
    (0x7BFF_3E00, 0x3C01_3C01, 0, 0x7C00_3E02, 0x7BFF_3E01),
    (0x7C00_8000, 0xBC00_3C00, 0x0000_8000, 0xFC00_8000, 0xFC00_8000),
    (0x0001_3C00, 0x0001_3C00, 0xBC00_8001, 0xBC00_3C00, 0xBBFF_3BFF),
    (0x3C00_3C00, 0x3C00_3C00, 0xBC00_0000, 0x0000_3C00, 0x0000_3C00),
    (0x7C00_7C00, 0x0000_3C00, 0x3C00_FC00, 0x7E00_7E00, 0x7E00_7E00),
];

/// The fused multiply-adds' translations with the exact narrowing: rounded
/// to odd by default, as before with `no_f16_fused_odd`; under
/// `f16_host` the switch changes nothing, nor in programs without them.
#[test]
fn fused_f16_multiply_adds_round_to_odd_unless_switched_off() {
    if forced() {
        return;
    }
    let (v1, v2, v3) = (v(1), v(2), v(3));
    let toward_zero = |body: &[u32]| [&[ROUND16_TOWARD_ZERO][..], body].concat();
    let fma = vop3(0x34B, 0, [v1, v2, v3], false).to_vec();
    let fmac = vec![0x36 << 25 | 2 << 9 | u32::from(v1)]; // v_fmac_f16 v0, v1, v2
    let pk = vop3p(0x0E, 0, [v1, v2, v3]).to_vec();
    let before = Mac {
        no_f16_fused_odd: true,
        ..Mac::default()
    };
    for (what, body) in [
        ("v_fma_f16", fma.clone()),
        ("v_fma_f16 toward zero", toward_zero(&fma)),
        ("v_fmac_f16", fmac.clone()),
        ("v_pk_fma_f16", pk.clone()),
        ("v_pk_fma_f16 toward zero", toward_zero(&pk)),
    ] {
        let (new, old) = (lowered(&body, Mac::default()), lowered(&body, before));
        assert_ne!(new.dxil, old.dxil, "{what}");
        // `v_fma_f16` in round mode 0 had the 55-operation form.
        if what == "v_fma_f16" {
            assert!(
                new.shape.instructions + 25 < old.shape.instructions,
                "{what}: {} -> {}",
                old.shape.instructions,
                new.shape.instructions
            );
        }
        let host = |no_f16_fused_odd| Mac {
            f16_host: true,
            no_f16_fused_odd,
            ..Mac::default()
        };
        assert_eq!(
            lowered(&body, host(false)).dxil,
            lowered(&body, host(true)).dxil,
            "{what}"
        );
    }
    for body in [
        vop3(0x132, 0, [v1, v2, 0], false).to_vec(), // v_add_f16
        vop3(0x14B, 0, [v1, v2, v3], false).to_vec(), // v_fma_f32
        vop3p(0x10, 0, [v1, v2, 0x80]).to_vec(),     // v_pk_mul_f16
    ] {
        assert_eq!(lowered(&body, Mac::default()).dxil, lowered(&body, before).dxil);
    }
}

// ---- the translation ----

/// `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

/// VOP1 `op vdst, src0`.
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP3 `op vdst, src0, src1, src2`, `clamp` set or not.
const fn vop3(op: u16, vdst: u8, src: [u16; 3], clamp: bool) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | (clamp as u32) << 15 | vdst as u32,
        (src[0] as u32 & 0x1FF) | (src[1] as u32 & 0x1FF) << 9 | (src[2] as u32 & 0x1FF) << 18,
    ]
}

/// VOP3P `op vdst, src0, src1, src2`, both halves of each source.
const fn vop3p(op: u16, vdst: u8, src: [u16; 3]) -> [u32; 2] {
    [
        0xCC00_0000 | (op as u32) << 16 | 1 << 14 | vdst as u32,
        3 << 27
            | (src[2] as u32 & 0x1FF) << 18
            | (src[1] as u32 & 0x1FF) << 9
            | (src[0] as u32 & 0x1FF),
    ]
}

/// `buffer_store_dword v<vdata>, off, s[8:11], 0`.
const STORE_V0: [u32; 2] = [0x38 << 26 | 0x1C << 18, 0x80 << 24 | 2 << 16];
const S_ENDPGM: u32 = 0xBF81_0000;
/// `s_round_mode`: 16- and 64-bit results toward zero.
const ROUND16_TOWARD_ZERO: u32 = 0xBF80_0000 | 0x24 << 16 | 3 << 2;

const fn v(n: u8) -> u16 {
    256 + n as u16
}

/// A one-thread compute program: root constants s0..s3 in v1..v4, `body`
/// (its result in v0), v0 stored through the view in the table at s4.
fn lowered(body: &[u32], mac: Mac) -> lower::Lowered {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend(s_load_dwordx4(8, 4));
    words.extend((0..4).map(|i| vop1(0x001, i + 1, u16::from(i))));
    words.push(vop1(0x001, 0, 128)); // v0 = 0
    words.extend_from_slice(body);
    words.extend(STORE_V0);
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
    })
    .expect("lower")
}

/// The Mac settings with the switch on or off, the others off.
fn mac(f16_host: bool) -> Mac {
    Mac {
        f16_host,
        ..Mac::default()
    }
}

/// Whether this test run forces the switch on everywhere (`host16::forced`):
/// then "off" cannot be had and the comparisons are skipped.
fn forced() -> bool {
    std::env::var("MACBOX_F16_HOST").is_ok_and(|v| v == "1")
}

/// The f16 operations the title's matrix multiplies use, and the others
/// that narrow: with the switch each result is one conversion (and the
/// fused multiply-add one `FMad` before it), much shorter than the exact
/// form; the toward-zero mode takes the conversion and a step back.
#[test]
fn the_switch_narrows_through_the_hosts_conversion() {
    if forced() {
        eprintln!("MACBOX_F16_HOST=1 forces the switch: skipped");
        return;
    }
    let (v1, v2, v3) = (v(1), v(2), v(3));
    // (what, body, conversions with the switch, multiply-adds with it)
    let cases: Vec<(&str, Vec<u32>, usize, usize)> = vec![
        (
            "v_add_f16",
            vop3(0x132, 0, [v1, v2, 0], false).to_vec(),
            1,
            0,
        ),
        (
            "v_mul_f16",
            vop3(0x135, 0, [v1, v2, 0], false).to_vec(),
            1,
            0,
        ),
        ("v_cvt_f16_f32", vec![vop1(0x00A, 0, v1)], 1, 0),
        (
            "v_fma_f16",
            vop3(0x34B, 0, [v1, v2, v3], false).to_vec(),
            1,
            1,
        ),
        (
            "v_fma_f16 clamp",
            vop3(0x34B, 0, [v1, v2, v3], true).to_vec(),
            1,
            1,
        ),
        ("v_pk_fma_f16", vop3p(0x0E, 0, [v1, v2, v3]).to_vec(), 2, 2),
        (
            "v_pk_mul_f16",
            vop3p(0x10, 0, [v1, v2, 0x80]).to_vec(),
            2,
            0,
        ),
        (
            "v_pk_add_f16",
            vop3p(0x0F, 0, [v1, v2, 0x80]).to_vec(),
            2,
            0,
        ),
        (
            "v_add_f16 toward zero",
            [
                &[ROUND16_TOWARD_ZERO][..],
                &vop3(0x132, 0, [v1, v2, 0], false)[..],
            ]
            .concat(),
            1,
            0,
        ),
        (
            "v_fma_f16 toward zero",
            [
                &[ROUND16_TOWARD_ZERO][..],
                &vop3(0x34B, 0, [v1, v2, v3], false)[..],
            ]
            .concat(),
            1,
            1,
        ),
    ];
    for (what, body, conversions, fmads) in cases {
        let (exact, host) = (lowered(&body, mac(false)), lowered(&body, mac(true)));
        assert_ne!(exact.dxil, host.dxil, "{what}");
        assert_eq!(
            exact.f16_calls[0], 0,
            "{what}: the exact form converts in integers"
        );
        assert_eq!(host.f16_calls, [conversions, fmads], "{what}");
        // The feature flag of native 16-bit types.
        let halves = [&exact, &host].map(|l| super::has_feature(&l.dxil, 0x4_0000));
        assert_eq!(halves, [false, true], "{what}");
        // The exact rounding is some 20 to 50 operations a result.
        let saved = exact.shape.instructions - host.shape.instructions;
        assert!(
            saved >= 15 * conversions,
            "{what}: {} -> {}",
            exact.shape.instructions,
            host.shape.instructions
        );
    }
}

/// Programs without 16-bit float results translate as they did.
#[test]
fn the_switch_leaves_other_programs_alone() {
    if forced() {
        return;
    }
    let (v1, v2) = (v(1), v(2));
    for body in [
        vop3(0x103, 0, [v1, v2, 0], false).to_vec(), // v_add_f32
        vec![vop1(0x00B, 0, v1)],                    // v_cvt_f32_f16: exact either way
        vop3(0x14B, 0, [v1, v2, v(3)], false).to_vec(), // v_fma_f32
    ] {
        assert_eq!(
            lowered(&body, mac(false)).dxil,
            lowered(&body, mac(true)).dxil,
            "{body:08x?}"
        );
    }
}

/// The GPU test of the host form (Windows; under Wine on the Mac by
/// `tools/macos/f16-host-probe.sh`, holding `shared/game.lock`): what the
/// GPU's `legacyF32ToF16` gives for every input of [`conversion_inputs`],
/// and whether the switch's forms then match the exact ones. Ignored: it is
/// a measurement, run on purpose.
#[cfg(windows)]
mod gpu {
    use super::super::host::{Dispatch, Host, Root, Stride, View};
    use super::super::{HostShader, validator};
    use super::*;

    /// VOP2 `op vdst, src0, vsrc1`.
    const fn vop2(op: u16, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// MUBUF `op v<vdata>, v<vaddr>, s[srsrc:srsrc+3], 0 offen`.
    const fn mubuf(op: u32, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
        [
            0xE000_0000 | op << 18 | 1 << 12,
            0x80 << 24 | ((srsrc as u32) >> 2) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// Groups of 64 threads; each thread reads four dwords into v1..v4 and
    /// stores v5..v8 (zeros, then whatever `body` writes); the views are in
    /// the table at s4, the group id in s6.
    fn probe(body: &[u32], mac: Mac) -> HostShader {
        let mut w = vec![s_mov_b32(5, 0x80)];
        w.extend(s_load_dwordx4(8, 4));
        let mut uav = s_load_dwordx4(12, 4);
        uav[1] |= 0x20; // offset 0x20
        w.extend(uav);
        // v10 = (group * 64 + thread) * 16
        w.extend(vop3(0x346, 10, [6, 128 + 6, v(0)], false));
        w.push(vop2(0x1A, 10, 128 + 4, 10));
        w.extend(mubuf(0x0E, 1, 10, 8)); // buffer_load_dwordx4 v[1:4]
        w.extend((5..9u8).map(|k| vop1(0x001, k, 128)));
        w.extend_from_slice(body);
        w.extend(mubuf(0x1E, 5, 10, 12)); // buffer_store_dwordx4 v[5:8]
        w.push(S_ENDPGM);
        let used = |kind, table_offset_dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 0,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 0,
            }],
            used: vec![used(ResourceType::Srv, 0), used(ResourceType::Uav, 8)],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 6 << 1 | 1 << 7,
                threads: [64, 1, 1],
            }),
            code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            host_wave32: false,
            narrow_waves: false,
            halves_local: Default::default(),
            mac,
        })
        .expect("lower");
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            samplers: l.samplers,
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_srv_bytes: l.root_srv_bytes,
            memory: l.memory,
            memory_writes: l.memory_writes,
            view_addresses: l.view_addresses,
            heap: l.heap,
            heap_writes: l.heap_writes,
            view_marks: l.view_marks,
            host_reads: Default::default(),
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone())
                .expect("DXIL validation");
        }
        shader
    }

    /// `shader` over `inputs` (four dwords a thread): v5..v8 of each.
    fn run(host: &Host, shader: &HostShader, inputs: &[[u32; 4]]) -> Vec<[u32; 4]> {
        let (root, pso) = host.compute_pipeline(shader).expect("pipeline");
        let groups = inputs.len().div_ceil(64);
        let mut data: Vec<u32> = inputs.iter().flatten().copied().collect();
        data.resize(groups * 64 * 4, 0);
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            assert_eq!((u.root, u.slot), (RootType::Table, 0), "user data {u:?}");
            ud[u.index as usize] = 0;
        }
        let views = [
            View::Buffer {
                data: &data,
                stride: Stride::Raw,
            },
            View::RawUav(groups as u32 * 64 * 4),
        ];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &views,
                    samplers: &[],
                    groups: [groups as u32, 1, 1],
                },
            )
            .expect("dispatch");
        (0..inputs.len())
            .map(|t| out[0][4 * t..4 * t + 4].try_into().expect("4 dwords"))
            .collect()
    }

    /// Which kind of conversion input `x` is, for the table.
    fn class(x: u32) -> &'static str {
        let f = f32::from_bits(x);
        let a = f64::from(f.abs());
        if f.is_nan() {
            return "NaN";
        }
        if f.is_infinite() {
            return "infinity";
        }
        if x & 0x7F80_0000 == 0 && x & 0x7F_FFFF != 0 {
            return "f32 denormal";
        }
        if a >= 65504.0 {
            return "65,504 and above";
        }
        let (lo, hi) = neighbours(a);
        let mid = (value16(lo) + step_value(hi)) / 2.0;
        if value16(lo) == a {
            "an f16"
        } else if a == mid {
            "midpoint (tie)"
        } else if a < 2f64.powi(-14) {
            "between f16 denormals"
        } else {
            "between f16s"
        }
    }

    /// Prints, for each kind of input, how many results the GPU gave to
    /// nearest even, toward zero, or otherwise; the first few of the last
    /// two; and returns the inputs that are not nearest even (NaNs aside).
    fn conversion_table(label: &str, xs: &[u32], got: &[u16], want: fn(f32) -> u16) -> Vec<String> {
        use std::collections::BTreeMap;
        let mut rows = BTreeMap::<&str, [usize; 4]>::new();
        let mut odd = Vec::new();
        let mut nan_bits = BTreeMap::<u16, usize>::new();
        for (&x, &h) in xs.iter().zip(got) {
            let f = f32::from_bits(x);
            let row = rows.entry(class(x)).or_default();
            row[0] += 1;
            if f.is_nan() {
                *nan_bits.entry(h).or_default() += 1;
                row[if h & 0x7FFF > 0x7C00 { 1 } else { 3 }] += 1;
                continue;
            }
            if h == want(f) {
                row[1] += 1;
            } else if h == rtz16(f) {
                row[2] += 1;
                odd.push(format!(
                    "{x:#010x} ({f:e}): {h:#06x}, want {:#06x} (toward zero)",
                    want(f)
                ));
            } else {
                row[3] += 1;
                odd.push(format!(
                    "{x:#010x} ({f:e}): {h:#06x}, want {:#06x}",
                    want(f)
                ));
            }
        }
        eprintln!("{label}: {} inputs", xs.len());
        eprintln!(
            "  {:<24} {:>8} {:>8} {:>8} {:>8}",
            "input", "count", "as want", "rtz", "other"
        );
        for (what, [n, ok, rtz, other]) in &rows {
            eprintln!("  {what:<24} {n:>8} {ok:>8} {rtz:>8} {other:>8}");
        }
        eprintln!("  NaN results: {:x?}", nan_bits);
        for line in odd.iter().take(12) {
            eprintln!("  {line}");
        }
        odd
    }

    /// What the GPU makes of the switch's forms (and, as the control, the
    /// exact ones): `v_cvt_f16_f32` of every input of
    /// [`conversion_inputs`] to nearest even and in the toward-zero mode,
    /// `v_cvt_f32_f16` of all 65,536 f16s, and `v_fma_f16` at its edge
    /// cases and at random triples. Fails where the switch's forms are not
    /// what `lower::host16` says they are on a host that rounds to nearest
    /// even and keeps f16 denormals; the printed table says what the GPU
    /// does instead.
    #[test]
    #[ignore]
    fn host_f16_forms_on_this_gpu() {
        let _one = super::super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let host = match Host::new(false) {
            Ok(host) => host,
            Err(e) => panic!("no SM 6.6 hardware device: {e}"),
        };
        let mut failures = Vec::new();

        // The conversion, four inputs a thread.
        let xs = conversion_inputs();
        let lanes: Vec<[u32; 4]> = xs
            .chunks(4)
            .map(|c| std::array::from_fn(|k| c.get(k).copied().unwrap_or(0)))
            .collect();
        let cvt: Vec<u32> = (0..4u8).map(|k| vop1(0x00A, 5 + k, v(1 + k))).collect();
        let rtz = [&[ROUND16_TOWARD_ZERO][..], &cvt[..]].concat();
        for (label, body, on, want) in [
            (
                "host form, nearest even (legacyF32ToF16)",
                &cvt,
                true,
                rne16 as fn(f32) -> u16,
            ),
            ("host form, toward-zero mode", &rtz, true, rtz16),
            ("exact form, nearest even (control)", &cvt, false, rne16),
            ("exact form, toward-zero mode (control)", &rtz, false, rtz16),
        ] {
            let out = run(&host, &probe(body, mac(on)), &lanes);
            let got: Vec<u16> = out
                .iter()
                .flatten()
                .take(xs.len())
                .map(|&d| d as u16)
                .collect();
            let odd = conversion_table(label, &xs, &got, want);
            if !odd.is_empty() {
                failures.push(format!(
                    "{label}: {} results not as the exact form",
                    odd.len()
                ));
            }
        }

        // The widening of all 65,536 f16s (both forms use it).
        let hs: Vec<u32> = (0..=0xFFFFu32).collect();
        let lanes: Vec<[u32; 4]> = hs.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        let body: Vec<u32> = (0..4u8).map(|k| vop1(0x00B, 5 + k, v(1 + k))).collect();
        let out = run(&host, &probe(&body, mac(true)), &lanes);
        let mut wrong = Vec::new();
        for (&h, &f) in hs.iter().zip(out.iter().flatten()) {
            let want = widen(h as u16);
            let ok = if want.is_nan() {
                f32::from_bits(f).is_nan()
            } else {
                f == want.to_bits()
            };
            if !ok {
                wrong.push(format!(
                    "{h:#06x}: {f:#010x}, want {:#010x}",
                    want.to_bits()
                ));
            }
        }
        eprintln!(
            "v_cvt_f32_f16 of every f16: {} of 65,536 not exact",
            wrong.len()
        );
        for line in wrong.iter().take(12) {
            eprintln!("  {line}");
        }
        if !wrong.is_empty() {
            failures.push(format!("widening: {} not exact", wrong.len()));
        }

        // The multiply-add: edge cases, then random finite triples.
        let mut triples: Vec<[u16; 3]> = vec![
            [0x3E00, 0x6C03, 0x0400],
            [0x3E00, 0x6C01, 0x8400],
            [0x3E00, 0x3956, 0x0001],
            [0xBE00, 0x6C03, 0x8400],
            [0x3E00, 0x4000, 0x3C00],
            [0x3E00, 0x6C03, 0],
            [0x3E00, 0x6C01, 0],
            [0x0400, 0x1000, 0],
            [0x0400, 0x1000, 1],
            [0x7BFF, 0x3C00, 0x4C00],
            [0x7BFF, 0x3C00, 0x4BFF],
            [0x8000, 0x3C00, 0x8000],
            [0x3C00, 0x3C00, 0xBC00],
            [0x7C00, 0x3C00, 0x3C00],
        ];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        while triples.len() < 262_144 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let t = [seed as u16, (seed >> 16) as u16, (seed >> 32) as u16];
            if t.iter().all(|h| h & 0x7C00 != 0x7C00) {
                triples.push(t);
            }
        }
        let lanes: Vec<[u32; 4]> = triples
            .iter()
            .map(|t| [t[0].into(), t[1].into(), t[2].into(), 0])
            .collect();
        let fma = vop3(0x34B, 5, [v(1), v(2), v(3)], false);
        for (label, on, want) in [
            (
                "v_fma_f16, host form",
                true,
                fma_host as fn(u16, u16, u16) -> u16,
            ),
            ("v_fma_f16, exact form (control)", false, fma_exact),
        ] {
            let out = run(&host, &probe(&fma, mac(on)), &lanes);
            let mut wrong = Vec::new();
            let mut exact_differs = 0;
            for (t, o) in triples.iter().zip(&out) {
                let (got, want) = (o[0] as u16, want(t[0], t[1], t[2]));
                let nan = |h: u16| h & 0x7FFF > 0x7C00;
                exact_differs += usize::from(got != fma_exact(t[0], t[1], t[2]));
                if got != want && !(nan(got) && nan(want)) {
                    wrong.push(format!(
                        "fma({:#06x}, {:#06x}, {:#06x}): {got:#06x}, want {want:#06x}",
                        t[0], t[1], t[2]
                    ));
                }
            }
            eprintln!(
                "{label}: {} triples, {} not as the model, {exact_differs} not as the exact fma",
                triples.len(),
                wrong.len()
            );
            for line in wrong.iter().take(12) {
                eprintln!("  {line}");
            }
            if !wrong.is_empty() {
                failures.push(format!("{label}: {} not as the model", wrong.len()));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
