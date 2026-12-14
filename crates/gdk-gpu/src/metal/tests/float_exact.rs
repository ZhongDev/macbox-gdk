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
    let widths: Vec<u32> = (1..=8192u32).map(|k| (2 * k) as f32).map(f32::to_bits).collect();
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
    assert!(wrong.is_empty(), "ceil(w * rcp(w / 2)) is not 2 for widths {wrong:?}");
}
