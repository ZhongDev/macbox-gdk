//! mac: float clear values for integer render targets. D3D11.3 functional
//! spec 5.2.3.1: converting a float clear colour to a UINT or SINT format,
//! "the closest value is chosen"; 3.2.2: integer targets round to nearest
//! even; 5.2.3.3 (`ClearView`): NaN gives 0 and infinities clamp to the
//! target's range. Plain std, so its tests run everywhere.

/// A float clear value for an unsigned channel `bits` wide (1 to 32).
pub(crate) fn unsigned(v: f32, bits: u32) -> u32 {
    let bits = bits.clamp(1, 32);
    closest(v, 0.0, f64::from(u32::MAX >> (32 - bits))) as u32
}

/// A float clear value for a signed channel `bits` wide (1 to 32), as an
/// `i32` (the channel's value, not its bit pattern).
pub(crate) fn signed(v: f32, bits: u32) -> i32 {
    let bits = bits.clamp(1, 32);
    let max = f64::from(i32::MAX >> (32 - bits));
    closest(v, -max - 1.0, max) as i32
}

/// `v` rounded to the nearest integer, ties to even, clamped to
/// `[lo, hi]`. Every `f32` and both bounds are exact in `f64`. NaN stays NaN
/// here, and the callers' `as` casts turn it into 0 (Rust's float-to-integer
/// casts give 0 for NaN), as the rule wants.
fn closest(v: f32, lo: f64, hi: f64) -> f64 {
    f64::from(v).round_ties_even().clamp(lo, hi)
}

#[cfg(test)]
mod tests {
    use super::{signed, unsigned};

    #[test]
    fn unsigned_channels_take_the_closest_value() {
        // NaN and the infinities.
        assert_eq!(unsigned(f32::NAN, 32), 0);
        assert_eq!(unsigned(f32::INFINITY, 32), u32::MAX);
        assert_eq!(unsigned(f32::NEG_INFINITY, 32), 0);
        // Negative values clamp to 0.
        assert_eq!(unsigned(-1.0, 32), 0);
        assert_eq!(unsigned(-0.6, 8), 0);
        // Halves round to even.
        assert_eq!(unsigned(0.5, 8), 0);
        assert_eq!(unsigned(1.5, 8), 2);
        assert_eq!(unsigned(2.5, 8), 2);
        assert_eq!(unsigned(254.5, 8), 254);
        // Other fractions round to the nearest.
        assert_eq!(unsigned(1.4, 16), 1);
        assert_eq!(unsigned(1.6, 16), 2);
        // Each width's range.
        assert_eq!(unsigned(300.0, 8), 255);
        assert_eq!(unsigned(70_000.0, 16), 65_535);
        assert_eq!(unsigned(5_000.0, 10), 1_023);
        assert_eq!(unsigned(7.0, 2), 3);
        assert_eq!(unsigned(4_294_967_296.0, 32), u32::MAX);
        // Exact values stay exact.
        assert_eq!(unsigned(235.0, 8), 235);
        assert_eq!(unsigned(16_777_216.0, 32), 16_777_216);
    }

    #[test]
    fn signed_channels_take_the_closest_value() {
        assert_eq!(signed(f32::NAN, 32), 0);
        assert_eq!(signed(f32::INFINITY, 32), i32::MAX);
        assert_eq!(signed(f32::NEG_INFINITY, 32), i32::MIN);
        assert_eq!(signed(-2.5, 32), -2);
        assert_eq!(signed(-1.5, 8), -2);
        assert_eq!(signed(2.5, 16), 2);
        assert_eq!(signed(-0.4, 8), 0);
        assert_eq!(signed(200.0, 8), 127);
        assert_eq!(signed(-200.0, 8), -128);
        assert_eq!(signed(40_000.0, 16), 32_767);
        assert_eq!(signed(-40_000.0, 16), -32_768);
        assert_eq!(signed(3e9, 32), i32::MAX);
        assert_eq!(signed(-3e9, 32), i32::MIN);
        assert_eq!(signed(-100.0, 8), -100);
    }
}
