//! `v_ldexp_f32` (`lower::ops`, `Lower::ldexp`) against a model of the
//! console's, read from the constants the translated programs store (any
//! host).

use super::fast_math_tests::lowered;
use super::lower::Mac;

const EXP: u32 = 0x7F80_0000;
const SIGN: u32 = 0x8000_0000;

/// `x * 2^n` in the console's float mode: a denormal reads as a zero of its
/// sign, and a result below the smallest normal is written as one. Exact in
/// an f64 for the exponents that can give a normal result; further out it
/// is an infinity or a zero whatever the rest of `n`.
fn model(x: u32, n: i32) -> u32 {
    let sign = x & SIGN;
    if x & EXP == EXP {
        return x;
    }
    if x & EXP == 0 {
        return sign;
    }
    let r = f64::from(f32::from_bits(x)) * 2f64.powi(n.clamp(-400, 400));
    if r.abs() < f64::from(f32::MIN_POSITIVE) {
        sign
    } else if r.abs() > f64::from(f32::MAX) {
        sign | EXP
    } else {
        (r as f32).to_bits()
    }
}

/// What the translation stores for `v_ldexp_f32 v0, v1, v2` of each pair.
fn stored(cases: &[(u32, i32)], mac: Mac) -> Vec<Option<u32>> {
    let mut body = Vec::new();
    for (i, &(x, n)) in (1..).zip(cases) {
        body.extend([0x7E02_02FF, x, 0x7E04_02FF, n as u32]); // v_mov_b32 of v1 and v2
        body.extend([0xD762_0000, 0x101 | 0x102 << 9]);
        body.extend([0xE070_0000 | (4 * i), 0x8002_0000]); // stores v0
    }
    let mut got = lowered(&body, mac).stored_constants;
    got.truncate(cases.len());
    got
}

#[test]
fn a_scaled_float_is_the_models() {
    let sizes = [
        0, 1, 0x1234, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x00C0_0000, 0x00FF_FFFF, 0x0100_0000, 0x1F80_0000,
        0x3F00_0000, 0x3F7F_FFFF, 0x3F80_0000, 0x3FC0_0001, 0x4000_0000, 0x5F80_0000, 0x7F00_0000, 0x7F7F_FFFF,
        0x7F80_0000, 0x7F80_0001, 0x7FC0_0000, 0x7FFF_FFFF,
    ];
    let mut exponents = vec![i32::MIN, i32::MIN + 1, -0x0080_0000, -65_536, -1000, 1000, 65_536, 0x0080_0000, i32::MAX - 1, i32::MAX];
    // Exponents whose low nine bits alone would be in range.
    exponents.extend([0x0000_0200, 0x0100_0001, -0x0000_0200]);
    exponents.extend([0, 1, 2, 3, 23, 24, 64, 125, 126, 127, 128, 129, 149, 150, 252, 253, 254, 255, 256, 300]);
    exponents.extend([1, 2, 3, 23, 24, 64, 125, 126, 127, 128, 129, 149, 150, 252, 253, 254, 255, 256, 300].map(|n: i32| -n));
    let cases: Vec<(u32, i32)> = sizes
        .iter()
        .flat_map(|&x| [x, x | SIGN])
        .flat_map(|x| exponents.iter().map(move |&n| (x, n)))
        .collect();
    let flush = Mac { fast_flush: true, fast_math: true, ..Mac::default() };
    for mac in [Mac::default(), flush] {
        for cases in cases.chunks(500) {
            for (&(x, n), got) in cases.iter().zip(stored(cases, mac)) {
                assert_eq!(got, Some(model(x, n)), "{x:#010x} * 2^{n}");
            }
        }
    }
}

/// The model itself, by hand: both ends, and the results below the smallest
/// normal, one of which would round up to it.
#[test]
fn the_model_flushes_and_saturates() {
    let one = 0x3F80_0000;
    assert_eq!(model(one, 127), 0x7F00_0000);
    assert_eq!(model(one, 128), EXP);
    assert_eq!(model(one | SIGN, i32::MAX), SIGN | EXP);
    assert_eq!(model(one, -126), 0x0080_0000);
    assert_eq!(model(one, -127), 0);
    assert_eq!(model(one | SIGN, i32::MIN), SIGN);
    assert_eq!(model(0x00FF_FFFF, -1), 0);
    assert_eq!(model(0x0080_0000, 253), 0x7F00_0000);
    assert_eq!(model(0x0000_0001, 149), 0);
    assert_eq!(model(0x7FC0_0000, 5), 0x7FC0_0000);
}
