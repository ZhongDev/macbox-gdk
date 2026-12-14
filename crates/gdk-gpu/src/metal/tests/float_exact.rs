//! Float operations whose rounding the translation relies on, measured bit
//! for bit through the bridge and the converter on the GPU this runs on,
//! with the harness of [`super::valu_lanes`] (lane `i` reads four dwords
//! into `v1..v4` and stores `v0`).

use super::bridge;
use super::valu_lanes::{run, v, vop3};
use gdk_shader::emit::Options;

const V_MUL_F32: u16 = 0x108;
const V_CEIL_F32: u16 = 0x180 + 0x22;
const V_RCP_F32: u16 = 0x180 + 0x2A;
/// 0.5 as an inline constant.
const HALF: u16 = 240;

/// A small deterministic generator (xorshift64*), so that a failure names
/// the same divisor on every run.
struct Bits(u64);

impl Bits {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

/// The divisors of [`v_rcp_f32_is_the_correctly_rounded_reciprocal`]:
/// both signs of every power of two whose reciprocal is a normal float
/// and its two neighbours either side, every whole number to 8192 (the
/// halves of the even widths to 16384), and random floats of every
/// exponent field 1..=252, about 2^20 in all.
fn divisors() -> Vec<u32> {
    let mut d = Vec::with_capacity(1 << 20);
    for e in 1u32..=252 {
        let p = e << 23;
        for n in [p - 2, p - 1, p, p + 1, p + 2] {
            // The two below 2^-126 are denormals: not divisors here.
            if n >> 23 != 0 {
                d.push(n);
            }
        }
    }
    d.extend((1..=8192u32).map(|w| (w as f32).to_bits()));
    d.extend([984.0f32.to_bits(), 640.0f32.to_bits(), 1280.0f32.to_bits()]);
    let mut bits = Bits(0x9E37_79B9_7F4A_7C15);
    while d.len() < (1 << 20) - 8192 {
        let e = 1 + bits.next() % 252;
        d.push(e << 23 | bits.next() & 0x7F_FFFF);
    }
    let positive = d.len();
    for i in 0..positive {
        if i % 64 == 0 {
            d.push(d[i] | 0x8000_0000);
        }
    }
    d
}

/// The correctly rounded reciprocal of `a` (f64 holds every quotient of
/// two floats to more than twice their precision, so rounding it again to
/// f32 is single rounding).
fn rcp_rounded(a: u32) -> u32 {
    ((1.0 / f64::from(f32::from_bits(a))) as f32).to_bits()
}

/// `v_rcp_f32` translates to a division of 1 by its operand
/// (`gdk_shader`'s `lower::valu`). A rounding that reads a reciprocal
/// one step high gives the wrong whole number: `ceil(w * rcp(w / 2))` is
/// 3 for an even `w` where `rcp(w / 2)` is a step above `2 / w`. Here the
/// converter's division on this GPU is measured against the correctly
/// rounded reciprocal over about 2^20 divisors whose reciprocals are
/// normal floats, and that rounding over every even width to 16384.
#[test]
fn v_rcp_f32_is_the_correctly_rounded_reciprocal() {
    let name = "v_rcp_f32_is_the_correctly_rounded_reciprocal";
    let Some(m) = bridge(name) else { return };
    let d = divisors();
    let cases: Vec<[u32; 4]> = d.iter().map(|&a| [a, 0, 0, 0]).collect();
    let body = vop3(V_RCP_F32, 0, v(1), 0, 0);
    let Some((got, bytes)) = run(m, name, &body, &cases, Options::default()) else {
        return;
    };
    let mut off = Vec::new();
    let mut gap = 0u32;
    for (&a, &g) in d.iter().zip(&got) {
        let w = rcp_rounded(a);
        if g != w {
            gap = gap.max(g.abs_diff(w));
            off.push((a, g, w));
        }
    }
    println!(
        "v_rcp_f32 over {} divisors (DXIL {bytes} bytes): {} not correctly rounded, largest gap {gap} steps",
        d.len(),
        off.len()
    );
    for &(a, g, w) in off.iter().take(8) {
        println!(
            "  1/{} ({a:#010x}): {g:#010x}, correctly rounded {w:#010x}",
            f32::from_bits(a)
        );
    }

    // ceil(w * rcp(w * 0.5)) over every even width w to 16384.
    let widths: Vec<u32> = (1..=8192u32)
        .map(|k| (2 * k) as f32)
        .map(f32::to_bits)
        .collect();
    let cases: Vec<[u32; 4]> = widths.iter().map(|&w| [w, 0, 0, 0]).collect();
    let body = [
        vop3(V_MUL_F32, 5, HALF, v(1), 0),
        vop3(V_RCP_F32, 6, v(5), 0, 0),
        vop3(V_MUL_F32, 7, v(1), v(6), 0),
        vop3(V_CEIL_F32, 0, v(7), 0, 0),
    ]
    .concat();
    let Some((ceils, _)) = run(m, name, &body, &cases, Options::default()) else {
        return;
    };
    let two = 2.0f32.to_bits();
    let wrong: Vec<f32> = widths
        .iter()
        .zip(&ceils)
        .filter(|&(_, &c)| c != two)
        .map(|(&w, _)| f32::from_bits(w))
        .collect();
    println!(
        "ceil(w * rcp(w / 2)) over {} even widths: {} not 2 {:?}",
        widths.len(),
        wrong.len(),
        &wrong[..wrong.len().min(8)]
    );
    assert!(
        off.is_empty(),
        "{} reciprocals are not correctly rounded (largest gap {gap} steps)",
        off.len()
    );
    assert!(
        wrong.is_empty(),
        "ceil(w * rcp(w / 2)) is not 2 for widths {wrong:?}"
    );
}

/// Fused f16 multiply-adds whose f32 sum rounds onto (or across) an f16
/// rounding boundary, as pairs of halves: (a, b, c, a * b + c rounded once
/// to nearest even, toward zero). The same as `gdk_shader`'s
/// `f16_host_tests::FUSED_WITNESSES` (checked there against exact sums).
const FUSED_WITNESSES: [(u32, u32, u32, u32, u32); 8] = [
    (
        0x3802_3E00,
        0x4100_3C01,
        0x0001_8001,
        0x3D03_3E01,
        0x3D02_3E01,
    ),
    (
        0x2014_BE00,
        0x2BD9_3C01,
        0x3C00_0001,
        0x3C01_BE01,
        0x3C00_BE01,
    ),
    (
        0x0001_4450,
        0x3800_40E0,
        0x0001_8002,
        0x0002_4941,
        0x0001_4941,
    ),
    (0x7BFF_3E00, 0x3C01_3C01, 0, 0x7C00_3E02, 0x7BFF_3E01),
    (
        0x7C00_8000,
        0xBC00_3C00,
        0x0000_8000,
        0xFC00_8000,
        0xFC00_8000,
    ),
    (
        0x0001_3C00,
        0x0001_3C00,
        0xBC00_8001,
        0xBC00_3C00,
        0xBBFF_3BFF,
    ),
    (
        0x3C00_3C00,
        0x3C00_3C00,
        0xBC00_0000,
        0x0000_3C00,
        0x0000_3C00,
    ),
    (
        0x7C00_7C00,
        0x0000_3C00,
        0x3C00_FC00,
        0x7E00_7E00,
        0x7E00_7E00,
    ),
];

/// `v_fma_f16`, `v_fmac_f16` and `v_pk_fma_f16` with the exact 16-bit
/// narrowing (`MACBOX_F16_HOST` off) round `a * b + c` once on this GPU, to
/// nearest even and toward zero (MODE's 16-bit round mode 0 and 3): the
/// f32 sum rounded to odd first (`gdk_shader`'s `lower::ops`,
/// `fused_half_sum`). The forms before (`no_f16_fused_odd`) are a step off
/// in some halves.
#[test]
fn fused_f16_multiply_adds_round_once() {
    let name = "fused_f16_multiply_adds_round_once";
    let Some(m) = bridge(name) else { return };
    let nan = |h: u16| h & 0x7FFF > 0x7C00;
    let fma = vop3(0x34B, 0, v(1), v(2), v(3)).to_vec();
    let fmac = vec![0x36 << 25 | 2 << 9 | u32::from(v(1))]; // v_fmac_f16 v0, v1, v2
    // v_pk_fma_f16 v0, v1, v2, v3 (op_sel_hi: the upper halves above).
    let pk = vec![
        0xCC0E_4000,
        3 << 27 | u32::from(v(3)) << 18 | u32::from(v(2)) << 9 | u32::from(v(1)),
    ];
    let mut off = 0;
    for mode in [0u32, 3] {
        let cases: Vec<[u32; 4]> = FUSED_WITNESSES
            .iter()
            .flat_map(|&(a, b, c, nearest, toward_zero)| {
                let case = [a, b, c, if mode == 0 { nearest } else { toward_zero }];
                [case, case.map(|x| x.rotate_left(16))]
            })
            .collect();
        for (what, op, packed) in [
            ("v_fma_f16", &fma, false),
            ("v_fmac_f16", &fmac, false),
            ("v_pk_fma_f16", &pk, true),
        ] {
            // s_round_mode (MODE[3:2]); v0 = c, the accumulator and the
            // half a scalar form keeps.
            let mut body = vec![0xBFA4_0000 | mode << 2, 0x7E00_0200 | u32::from(v(3))];
            body.extend_from_slice(op);
            for no_f16_fused_odd in [false, true] {
                let options = Options {
                    no_f16_fused_odd,
                    ..Options::default()
                };
                let Some((got, _)) = run(m, name, &body, &cases, options) else {
                    return;
                };
                for (&[a, b, c, want], &g) in cases.iter().zip(&got) {
                    let want = if packed {
                        want
                    } else {
                        c & 0xFFFF_0000 | want & 0xFFFF
                    };
                    for shift in [0, 16] {
                        let (gh, wh) = ((g >> shift) as u16, (want >> shift) as u16);
                        let same = gh == wh || nan(gh) && nan(wh);
                        if no_f16_fused_odd {
                            off += usize::from(!same);
                        } else {
                            assert!(
                                same,
                                "{what} mode {mode}: {a:08x} * {b:08x} + {c:08x} = {g:08x}, want {want:08x}"
                            );
                        }
                    }
                }
            }
        }
    }
    println!(
        "fused f16 multiply-adds: all round once; the forms before are {off} halves a step off"
    );
    assert!(off > 0);
}
