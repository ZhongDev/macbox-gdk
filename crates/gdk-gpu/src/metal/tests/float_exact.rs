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
/// normal floats, and that rounding over every even width to 16384. So is
/// the short form of the reciprocal (`Options::short_rcp`).
#[test]
fn v_rcp_f32_is_the_correctly_rounded_reciprocal() {
    let name = "v_rcp_f32_is_the_correctly_rounded_reciprocal";
    let Some(m) = bridge(name) else { return };
    for short_rcp in [false, true] {
        rounds_reciprocals(m, name, Options { short_rcp, ..Options::default() });
    }
}

fn rounds_reciprocals(m: &crate::metal::Metal, name: &str, options: Options) {
    let d = divisors();
    let cases: Vec<[u32; 4]> = d.iter().map(|&a| [a, 0, 0, 0]).collect();
    let body = vop3(V_RCP_F32, 0, v(1), 0, 0);
    let Some((got, bytes)) = run(m, name, &body, &cases, options) else {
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
        "v_rcp_f32 (short form {}) over {} divisors (DXIL {bytes} bytes): {} not correctly rounded, largest gap {gap} steps",
        options.short_rcp,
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
    let Some((ceils, _)) = run(m, name, &body, &cases, options) else {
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

/// VOP2 `op v<vdst>, src0, v<vsrc1>`.
const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

/// One result more in a hash. A result that differs always changes it, and
/// several cancel out once in 2^32, also where all differ in the same way
/// (which a sum of products, one bit over and over, does not promise).
fn stir(h: u32, result: u32) -> u32 {
    let h = (h ^ result).wrapping_mul(0x9E37_79B1);
    h ^ h >> 15
}

/// [`stir`] of the hash in `v<h>` and the result in `v<r>`, which is lost
/// (`v12` holds the factor).
fn stirred(h: u8, r: u8) -> Vec<u32> {
    let (vh, vr) = (u32::from(h), u32::from(r));
    let mut w = vec![vop2(0x1D, vh, u32::from(v(r)), vh)]; // v_xor_b32 vh, vr, vh
    w.extend(vop3(0x169, h, v(h), v(12), 0)); // v_mul_lo_u32 vh, vh, v12
    w.push(vop2(0x16, vr, 128 + 15, vh)); // v_lshrrev_b32 vr, 15, vh
    w.push(vop2(0x1D, vh, u32::from(v(r)), vh)); // v_xor_b32 vh, vr, vh
    w
}

/// The body of a program whose lane `i` takes the floats with the bits
/// `4096 i` to `4096 i + 4095`, one at a time, through `form` (from `v10`
/// into `v11`; `v13` up are free) and leaves a hash of all the results in
/// `v0` ([`stir`]).
fn sweep(form: &[u32]) -> Vec<u32> {
    let mut w = vec![
        vop2(0x1A, 9, 128 + 12, 6), // v_lshlrev_b32 v9, 12, v6 (the lane)
        0x7E00_0280,                // v_mov_b32 v0, 0
        0x7E00_0200 | 12 << 17 | 255, // v_mov_b32 v12, 0x9E3779B1
        0x9E37_79B1,
        0xBE95_0380, // s_mov_b32 s21, 0
    ];
    let start = w.len();
    w.push(vop2(0x25, 10, 21, 9)); // v_add_nc_u32 v10, s21, v9
    w.extend_from_slice(form);
    w.extend(stirred(0, 11));
    w.push(0x8015_8115); // s_add_u32 s21, s21, 1
    w.extend([0xBF0A_FF15, 4096]); // s_cmp_lt_u32 s21, 4096
    let back = start as i32 - (w.len() as i32 + 1);
    w.push(0xBF85_0000 | back as u32 & 0xFFFF); // s_cbranch_scc1 start
    w
}

/// The short form of a reciprocal (`gdk_shader`'s `lower::ops`,
/// `Lower::rcp`: the GPU's estimate and one step from its error) gives the
/// bits the division gives for each of the 2^32 floats, by itself and next
/// to operations a compiler might fold it into. The compiler makes another
/// estimate of a square root, and one instruction of a half's division:
/// those keep the division (`bitcode::reciprocals`), whatever the title's
/// own selects and signs put between.
///
/// This is what lets `MACBOX_RCP_EXACT_SHORT` be on for a GPU family
/// (`mac_switches::SHORT_RCP_FAMILIES`): run it on a new one before adding
/// it there. It also fails if a later converter or compiler rounds the
/// products in between, or makes a worse estimate.
#[test]
fn the_short_reciprocal_is_the_division_for_every_float() {
    let name = "the_short_reciprocal_is_the_division_for_every_float";
    let Some(m) = bridge(name) else { return };
    // VOP1 `op v<vdst>, v<src>`, and its VOP3 form with |src|, -|src| or a
    // clamp.
    let vop1 = |op: u32, vdst: u32, src: u8| vec![0x7E00_0000 | vdst << 17 | op << 9 | u32::from(v(src))];
    let with = |vdst: u8, src: u8, first: u32, second: u32| {
        let [a, b] = vop3(V_RCP_F32, vdst, v(src), 0, 0);
        vec![a | first, b | second]
    };
    let (abs, clamp, neg) = (1 << 8, 1 << 15, 1 << 29);
    let (rcp, iflag, sqrt, exp, from_u32, rcp16, widen) = (0x2A, 0x2B, 0x33, 0x25, 0x06, 0x54, 0x0B);
    let mul = |src0: u8| vop3(V_MUL_F32, 11, v(src0), v(13), 0).to_vec();
    let of = |op: u32| [vop1(op, 13, 10), vop1(rcp, 11, 13)].concat();
    // v15 or v14 into v13, by a bit of x.
    let either = [
        vop2(0x1B, 13, 128 + 32, 10), // v_and_b32 v13, 32, v10
        0x7C00_0000 | 0xC5 << 17 | 13 << 9 | 128, // v_cmp_ne_u32 vcc, 0, v13
        vop2(0x01, 13, u32::from(v(14)), 15), // v_cndmask_b32 v13, v14, v15, vcc
    ];
    let roots = [
        vop1(sqrt, 14, 10),
        vec![vop2(0x08, 15, 255, 10), 3.0f32.to_bits()], // v_mul_f32 v15, 3.0, v10
        vop1(sqrt, 15, 15),
        either.to_vec(),
        vop1(rcp, 11, 13),
    ];
    // The last five keep the division (the short form differs on some).
    let forms: [(&str, Vec<u32>); 14] = [
        ("rcp(x)", vop1(rcp, 11, 10)),
        ("rcp(-|x|)", with(11, 10, abs, neg)),
        ("clamp(rcp(x))", with(11, 10, clamp, 0)),
        ("rcp(exp2(x))", of(exp)),
        ("rcp(rcp(x))", of(rcp)),
        ("x * rcp(x)", [vop1(rcp, 13, 10), mul(10)].concat()),
        ("rcp(x) * rcp(x)", [vop1(rcp, 13, 10), mul(13)].concat()),
        ("rcp_iflag(float(x))", [vop1(from_u32, 13, 10), vop1(iflag, 11, 13)].concat()),
        ("rcp(-half)", [vop1(widen, 13, 10), with(11, 13, 0, neg)].concat()),
        ("rcp(half)", of(widen)),
        ("rcp_f16(x)", vop1(rcp16, 11, 10)),
        ("rcp(sqrt(x))", of(sqrt)),
        ("rcp(-sqrt(x))", [vop1(sqrt, 13, 10), with(11, 13, 0, neg)].concat()),
        ("rcp(a ? sqrt(3 x) : sqrt(x))", roots.concat()),
    ];
    let cases = vec![[0u32; 4]; 1 << 20];
    let mut wrong = Vec::new();
    for (what, form) in &forms {
        let body = sweep(form);
        let start = std::time::Instant::now();
        let of = |short_rcp| run(m, name, &body, &cases, Options { short_rcp, ..Options::default() });
        let (Some((division, long)), Some((short, bytes))) = (of(false), of(true)) else {
            return;
        };
        assert_ne!(long, bytes, "{what}: the same program twice");
        let lanes: Vec<usize> = (0..cases.len()).filter(|&i| division[i] != short[i]).collect();
        println!("{what}: {} of {} runs of 4096 floats differ ({:.2?})", lanes.len(), cases.len(), start.elapsed());
        if let Some(first) = lanes.first() {
            wrong.push(format!("{what}: {} runs of floats, the first from {:#010x}", lanes.len(), first << 12));
        }
        if *what != "rcp(x)" {
            continue;
        }
        // The hash is of the reciprocals: 64 runs worked out here, of
        // operands from 1 up.
        for lane in (0x3F80_0000usize >> 12..).take(64) {
            let h = (0..4096).fold(0u32, |h, k| stir(h, rcp_rounded((lane as u32) << 12 | k)));
            assert_eq!(short[lane], h, "the reciprocals of {:#010x} up", lane << 12);
        }
    }
    // Constants, which the compiler works out itself, with denormals kept.
    for x in [1, 0x007F_FFFF, 0x807F_FFFF, 0x3FFF_FFFF, 0x7F7F_FFFF, 0x7F80_0000] {
        let body = [vop1(rcp, 0, 0)[0] & !0x1FF | 255, x];
        let of = |short_rcp| run(m, name, &body, &cases[..32], Options { short_rcp, ..Options::default() });
        if let (Some((division, _)), Some((short, _))) = (of(false), of(true))
            && division != short
        {
            wrong.push(format!("rcp({x:#010x}), a constant: {:#010x}, not {:#010x}", short[0], division[0]));
        }
    }
    assert!(wrong.is_empty(), "the short reciprocal is not the division on this GPU:\n{}", wrong.join("\n"));
}

/// The multiply where a zero (or a denormal) wins gives the same bits when it
/// looks for one by the smaller operand's size as by the exponent bits of both
/// (`gdk_shader`'s `lower::ops`, `Lower::either_zero`,
/// `Options::short_zero_mul`): this GPU compares denormals as zeros, and its
/// minimum of a NaN and a number is the number.
///
/// The product is the same instruction in both, so only which pairs are +0
/// could differ, and that hangs on what each operand is: a zero, a denormal, a
/// number, an infinity or a NaN (quiet or not), of either sign. So: every
/// float against 28 values of those kinds, the ends of each among them, in
/// either place; 2^34 pairs more made by hashing, a quarter of them with a
/// denormal, an infinity or a NaN; the forms with an addition and with signs
/// changed; and constants.
#[test]
fn a_zero_wins_by_size_as_by_exponent_bits() {
    let name = "a_zero_wins_by_size_as_by_exponent_bits";
    let Some(m) = bridge(name) else { return };
    let r = |n: u8| u32::from(v(n));
    let (mac_legacy, mul_legacy, xor, add) = (0x06, 0x07, 0x1D, 0x25);
    let more = stirred(11, 13);
    let four = [
        vec![vop2(mul_legacy, 11, r(10), 1), vop2(mul_legacy, 13, r(2), 10)],
        more.clone(),
        vec![vop2(mul_legacy, 13, r(10), 3)],
        more.clone(),
        vec![vop2(mul_legacy, 13, r(4), 10)],
        more.clone(),
    ]
    .concat();
    let sizes: [u32; 14] = [
        0, 1, 0x0040_0000, 0x007F_FFFF, // zero, denormals
        0x0080_0000, 0x0080_0001, 0x3F80_0000, 0x4049_0FDB, 0x7F7F_FFFF, // numbers
        0x7F80_0000, // infinity
        0x7F80_0001, 0x7FBF_FFFF, 0x7FC0_0000, 0x7FFF_FFFF, // NaNs: two signalling, two quiet
    ];
    let values: Vec<u32> = sizes.iter().flat_map(|&s| [s, s | 0x8000_0000]).collect();
    // Two hashes of x and the lane's values, one with its exponent all zeros
    // or all ones now and then, by the low bits of x.
    let pairs = [
        vop3(0x169, 13, v(10), v(12), 0).to_vec(), // v_mul_lo_u32 v13, v10, v12
        vec![vop2(xor, 13, r(1), 13), vop2(add, 14, r(2), 10)],
        vop3(0x169, 14, v(14), v(3), 0).to_vec(),
        vec![
            vop2(0x16, 15, 128 + 15, 14), // v_lshrrev_b32 v15, 15, v14
            vop2(xor, 14, r(15), 14),
            vop2(0x1B, 15, 128 + 7, 10),              // v_and_b32 v15, 7, v10
            0x7C00_0000 | 0xC2 << 17 | 15 << 9 | 128, // v_cmp_eq_u32 vcc, 0, v15
            vop2(0x1B, 11, 255, 14),                  // v_and_b32 v11, 0x807FFFFF, v14
            0x807F_FFFF,
            vop2(0x01, 14, r(14), 11), // v_cndmask_b32 v14, v14, v11, vcc
            0x7C00_0000 | 0xC2 << 17 | 15 << 9 | 129,
            vop2(0x1C, 11, 255, 14), // v_or_b32 v11, 0x7F800000, v14
            0x7F80_0000,
            vop2(0x01, 14, r(14), 11),
        ],
    ]
    .concat();
    let hashed = [&pairs[..], &[vop2(mul_legacy, 11, r(13), 14)]].concat();
    let [a, b] = vop3(0x107, 11, v(13), v(14), 0); // v_mul_legacy_f32, VOP3
    // -a times |b|; then the multiplies that add.
    let signs = [&pairs[..], &[a | 2 << 8, b | 1 << 29]].concat();
    let added = [&pairs[..], &vop3(0x140, 11, v(13), v(14), v(4))].concat();
    let summed = [&pairs[..], &[vop2(0x1D, 11, 128, 4), vop2(mac_legacy, 11, r(13), 14)]].concat();
    let mut sweeps: Vec<(String, Vec<u32>, [u32; 4])> = Vec::new();
    for b in values.as_chunks::<4>().0 {
        sweeps.push((format!("x times {b:x?}"), four.clone(), *b));
        sweeps.push(("the other way round".into(), four.clone(), [b[1], b[0], b[3], b[2]]));
    }
    for (k, seed) in [0u32, 0x1234_5678, 0xDEAD_BEEF, 0x0F0F_0F0F].into_iter().enumerate() {
        let c = [seed, seed.rotate_left(9) ^ 0x5555_5555, 0x85EB_CA6B ^ (seed << 1), 0];
        sweeps.push((format!("hashed pairs, {k}"), hashed.clone(), c));
    }
    let c = [7, 11, 0x85EB_CA6B, 0x3F9D_70A4];
    sweeps.push(("-a times |b|".into(), signs, c));
    sweeps.push(("a times b plus c".into(), added, c));
    sweeps.push(("c plus a times b".into(), summed, c));
    for k in [1, 0x8000_0000, 0x3FC0_0000, 0xC040_0000, 0x0080_0000, 0xFF80_0000, 0x7FC0_0000] {
        sweeps.push((format!("x times the constant {k:#x}"), vec![vop2(mul_legacy, 11, 255, 10), k], [0; 4]));
    }
    let flush = Options { fast_flush: true, ..Options::default() };
    let play = Options { fast_math: true, shader_clean: 31, ..flush };
    let mut wrong = Vec::new();
    for (what, form, values) in &sweeps {
        let body = sweep(form);
        let cases = vec![*values; 1 << 20];
        for (options, with) in [(flush, ""), (play, ", as played")] {
            let of = |short_zero_mul| run(m, name, &body, &cases, Options { short_zero_mul, ..options });
            let (Some((bits, long)), Some((size, short))) = (of(false), of(true)) else { return };
            assert!(long != short || what.contains("constant"), "{what}{with}: the same program twice");
            let lanes: Vec<usize> = (0..cases.len()).filter(|&i| bits[i] != size[i]).collect();
            println!("{what}{with}: {} of {} runs of 4096 pairs differ", lanes.len(), cases.len());
            if let Some(first) = lanes.first() {
                wrong.push(format!("{what}{with}: {} runs, the first from {:#010x}", lanes.len(), first << 12));
            }
            // And what they are: a denormal times anything, and 1 and up.
            if values[0] == 0x3F80_0000 && form == &four {
                let hash = |lane: usize| {
                    (0..4096).fold(0u32, |h, k| {
                        let x = (lane as u32) << 12 | k;
                        let zero = |x: u32| x & 0x7F80_0000 == 0;
                        let [a, b, c, d] = values.map(|v| {
                            let p = f32::from_bits(x) * f32::from_bits(v);
                            if zero(x) || zero(v) { 0 } else { p.to_bits() }
                        });
                        stir(h, stir(stir(stir(a, b), c), d))
                    })
                };
                for lane in (0..16).chain(0x3F800..0x3F840) {
                    assert_eq!(size[lane], hash(lane), "{what}: {:#010x} up", lane << 12);
                }
            }
        }
    }
    assert!(wrong.is_empty(), "the products differ on this GPU:\n{}", wrong.join("\n"));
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

/// The compiler's IEEE f32 division sequence dividing `v1` (n) by `v2`
/// (d) into `v0`, in `v9..v13`, the numerator's or the denominator's
/// `v_div_scale_f32` writing VCC (`numerator_vcc`), the other `s20`: the
/// same as `gdk_shader`'s `ieee_div_tests::sequence`.
fn division(numerator_vcc: bool) -> Vec<u32> {
    let v = |n: u8| 256 + u32::from(n);
    let (d_flag, n_flag) = if numerator_vcc { (20, 106) } else { (106, 20) };
    let scale = |vdst: u32, sdst: u32, src: [u32; 3]| {
        [
            0xD56D_0000 | sdst << 8 | vdst,
            src[0] | src[1] << 9 | src[2] << 18,
        ]
    };
    let vop3 = |op: u32, vdst: u32, src: [u32; 3], neg: u32| {
        [
            0xD400_0000 | op << 16 | vdst,
            src[0] | src[1] << 9 | src[2] << 18 | neg << 29,
        ]
    };
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| op << 25 | vdst << 17 | vsrc1 << 9 | src0;
    let mut w = Vec::new();
    w.extend(scale(9, d_flag, [v(2), v(2), v(1)]));
    w.extend(scale(10, n_flag, [v(1), v(2), v(1)]));
    w.push(0x7E00_0000 | 11 << 17 | 0x2A << 9 | v(9)); // v_rcp_f32 v11, v9
    w.extend(vop3(0x14B, 12, [v(9), v(11), 242], 1)); // v_fma_f32 v12, -v9, v11, 1.0
    w.push(vop2(0x2B, 11, v(12), 11)); // v_fmac_f32 v11, v12, v11
    w.push(vop2(0x08, 13, v(10), 11)); // v_mul_f32 v13, v10, v11
    w.extend(vop3(0x14B, 12, [v(9), v(13), v(10)], 1)); // v_fma_f32 v12, -v9, v13, v10
    w.push(vop2(0x2B, 13, v(12), 11)); // v_fmac_f32 v13, v12, v11
    w.extend(vop3(0x14B, 12, [v(9), v(13), v(10)], 1)); // v_fma_f32 v12, -v9, v13, v10
    w.extend(vop3(0x16F, 12, [v(12), v(11), v(13)], 0)); // v_div_fmas_f32 v12, v12, v11, v13
    w.extend(vop3(0x15F, 0, [v(12), v(2), v(1)], 0)); // v_div_fixup_f32 v0, v12, v2, v1
    w
}

/// The IEEE f32 division sequence (`v_div_scale_f32`, `v_div_fmas_f32`,
/// `v_div_fixup_f32` around FMA steps; `gdk_shader`'s `lower::ieee_div`)
/// gives the correctly rounded quotient on this GPU: over every pair of
/// exponent fields (six significands each, both signs, zeros, denormals,
/// infinities and NaNs) and random operands, in both conventions of which
/// scale writes VCC, every quotient that is a normal float, a zero, an
/// infinity or a NaN is n / d bit for bit; a denormal one is that or, on a
/// GPU that flushes denormal results, a zero of its sign.
#[test]
fn the_ieee_division_sequence_rounds_correctly() {
    let name = "the_ieee_division_sequence_rounds_correctly";
    let Some(m) = bridge(name) else { return };
    let mut xs = Vec::new();
    for e in 0..=255u32 {
        for frac in [0, 1, 0x40_0000, 0x7F_FFFF, 0x2A_AAAB, 0x55_5555] {
            xs.push(e << 23 | frac);
        }
    }
    let mut cases = Vec::new();
    for (i, &n) in xs.iter().enumerate() {
        for (j, &d) in xs.iter().enumerate() {
            if (i + j) % 3 == 0 {
                let sign = if (i ^ j) & 1 == 0 { 0 } else { 0x8000_0000 };
                cases.push([n ^ sign, d, 0, 0]);
                cases.push([n, d ^ 0x8000_0000, 0, 0]);
            }
        }
    }
    let mut bits = Bits(0x2545_F491_4F6C_DD1D);
    for _ in 0..200_000 {
        cases.push([bits.next(), bits.next(), 0, 0]);
    }
    for numerator_vcc in [true, false] {
        let Some((got, bytes)) = run(
            m,
            name,
            &division(numerator_vcc),
            &cases,
            Options::default(),
        ) else {
            return;
        };
        let mut gaps = std::collections::BTreeMap::new();
        let (mut flushed, mut wrong) = (0, Vec::new());
        for (&[n, d, _, _], &g) in cases.iter().zip(&got) {
            let want = f32::from_bits(n) / f32::from_bits(d);
            let w = want.to_bits();
            if g == w || want.is_nan() && f32::from_bits(g).is_nan() {
                continue;
            }
            // Below 2^-126 before rounding: a zero where the GPU flushes.
            if w & 0x7FFF_FFFF <= 0x0080_0000 && g == w & 0x8000_0000 {
                flushed += 1;
                continue;
            }
            let gap = if (g ^ w) >> 31 == 0 {
                g.abs_diff(w)
            } else {
                u32::MAX
            };
            *gaps.entry(gap.min(16)).or_insert(0) += 1;
            wrong.push((n, d, g, w));
        }
        println!(
            "division, numerator's VCC {numerator_vcc} (DXIL {bytes} bytes): {} quotients, {} not n / d (steps off: {gaps:?}), {flushed} denormals flushed",
            cases.len(),
            wrong.len()
        );
        for &(n, d, g, w) in wrong.iter().take(8) {
            println!(
                "  {:e} ({n:#010x}) / {:e} ({d:#010x}): {g:#010x}, want {w:#010x}",
                f32::from_bits(n),
                f32::from_bits(d)
            );
        }
        assert!(wrong.is_empty(), "{} quotients are not n / d", wrong.len());
    }
}

/// `v_dot2_f32_f16` and `v_dot2c_f32_f16` on this GPU give, bit for bit, the
/// f32 sums `gdk_shader`'s `lower::valu16` (`dot2_f16`) means: the sum plus
/// the low halves' product, rounded, plus the high halves', rounded; f16
/// denormals kept, f32 denormals zeros of their sign. With each half
/// picked and negated, the sum negated, the result clamped, and a source
/// from another lane. How many cases would differ with the high halves
/// first is printed: the console's own order is not known.
#[test]
fn half_precision_dot_products_are_exact() {
    let name = "half_precision_dot_products_are_exact";
    let Some(m) = bridge(name) else { return };
    let widen = |h: u32| {
        let (e, f) = (h >> 10 & 31, (h & 0x3FF) as f32);
        let x = match e {
            0 => f * 2f32.powi(-24),
            31 if f == 0.0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1024.0 + f) * 2f32.powi(e as i32 - 25),
        };
        if h >> 15 & 1 != 0 { -x } else { x }
    };
    let flush = |x: f32| if x.is_subnormal() { 0f32.copysign(x) } else { x };
    let edges = [
        0x0000, 0x8000, 0x0001, 0x83FF, 0x0400, 0x3C00, 0xBC00, 0x3C01, 0x7BFF, 0xFBFF, 0x7C00,
        0xFC00, 0x7E00,
    ];
    let sums = [0, 0x8000_0000, 1, 0x3F80_0000, 0xC770_0000, 0x3380_0001, 0x7F80_0000];
    let mut cases = Vec::new();
    for (i, &a) in edges.iter().enumerate() {
        for (j, &b) in edges.iter().enumerate() {
            for (k, &c) in sums.iter().enumerate() {
                let other = |n: usize| edges[n % edges.len()] << 16;
                cases.push([a | other(i + j + k), b | other(3 * i + j + 5 * k), c, 0]);
            }
        }
    }
    let mut bits = Bits(0x1234_5678_9ABC_DEF1);
    while cases.len() < 1 << 15 {
        // Halves and sums of sizes near enough to round against each other.
        let half = |x: u32| x & 0x83FF_83FF | (x >> 4 & 0x0F0F_0F0F) * 4 & 0x3C00_3C00 | 0x2000_2000;
        let (a, b, c) = (half(bits.next()), half(bits.next()), bits.next());
        cases.push([a, b, c & 0x807F_FFFF | (104 + (c >> 23 & 31)) << 23, 0]);
    }
    /// What a form reads: which half (by source, low product then high),
    /// its sign, the sum's sign, the clamp, and the lane `a` comes from.
    #[derive(Clone, Copy)]
    struct Form {
        high: [[bool; 2]; 2],
        neg: [[bool; 2]; 2],
        neg_sum: bool,
        clamp: bool,
        lane: usize,
    }
    let plain = Form {
        high: [[false; 2], [true; 2]],
        neg: [[false; 2]; 2],
        neg_sum: false,
        clamp: false,
        lane: 0,
    };
    let vop3p = |f: Form| {
        let bit = |b: bool, at: u32| u32::from(b) << at;
        vec![
            0xCC13_4000
                | bit(f.clamp, 15)
                | bit(f.high[0][0], 11)
                | bit(f.high[0][1], 12)
                | bit(f.neg[1][0], 8)
                | bit(f.neg[1][1], 9),
            0x040E_0501 // v1, v2, v3
                | bit(f.high[1][0], 27)
                | bit(f.high[1][1], 28)
                | bit(f.neg[0][0], 29)
                | bit(f.neg[0][1], 30)
                | bit(f.neg_sum, 31),
        ]
    };
    let modified = Form {
        high: [[true, false], [false, true]],
        neg: [[false, true], [true, false]],
        neg_sum: true,
        ..plain
    };
    let clamped = Form {
        clamp: true,
        ..modified
    };
    let v0_is_v3 = 0x7E00_0303; // v_mov_b32 v0, v3
    let neighbour = Form { lane: 1, ..plain };
    for (what, body, form) in [
        ("v_dot2_f32_f16", vop3p(plain), plain),
        ("v_dot2_f32_f16, halves and signs", vop3p(modified), modified),
        ("v_dot2_f32_f16, clamped", vop3p(clamped), clamped),
        ("v_dot2c_f32_f16", vec![v0_is_v3, 0x0400_0501], plain),
        // quad_perm:[1,0,3,2]: src0 of the lane beside.
        ("v_dot2c_f32_f16, DPP", vec![v0_is_v3, 0x0400_04FA, 0xFF00_B101], neighbour),
    ] {
        let Some((got, _)) = run(m, name, &body, &cases, Options::default()) else {
            return;
        };
        let (mut wrong, mut order) = (Vec::new(), 0);
        for (i, &g) in got.iter().enumerate() {
            let [_, b, c, _] = cases[i];
            let srcs = [cases[i ^ form.lane][0], b];
            let sum = |first: usize| {
                let mut s = flush(f32::from_bits(c));
                if form.neg_sum {
                    s = -s;
                }
                for p in [first, 1 - first] {
                    let x = |k: usize| {
                        let x = widen(srcs[k] >> if form.high[p][k] { 16 } else { 0 });
                        if form.neg[p][k] { -x } else { x }
                    };
                    s = flush(x(0) * x(1) + s);
                }
                if form.clamp { if s > 0.0 { s.min(1.0) } else { 0.0 } } else { s }
            };
            let want = sum(0);
            let same = |x: f32, y: f32| x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
            order += usize::from(!same(want, sum(1)));
            if !same(want, f32::from_bits(g)) {
                wrong.push(format!("{:08x?}: {g:#010x}, want {:#010x}", cases[i], want.to_bits()));
            }
        }
        println!(
            "{what}: {} cases, {} wrong; {order} would differ with the high halves first",
            got.len(),
            wrong.len()
        );
        assert!(wrong.is_empty(), "{what}:\n{}", wrong[..wrong.len().min(8)].join("\n"));
    }
}

/// `v_ldexp_f32` (`gdk_shader`'s `Lower::ldexp`, all on the bits) over every
/// pair of edge values and exponents, and random ones: exact, with denormal
/// operands and results as zeros of their sign and overflows as infinities.
#[test]
fn scaling_by_a_power_of_two_is_exact() {
    let name = "scaling_by_a_power_of_two_is_exact";
    let Some(m) = bridge(name) else { return };
    let sizes = [
        0, 1, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x00FF_FFFF, 0x3F80_0000, 0x3FC0_0001, 0x7F00_0000, 0x7F7F_FFFF,
        0x7F80_0000, 0x7F80_0001, 0x7FC0_0000,
    ];
    let steps = [0, 1, 2, 24, 126, 127, 128, 149, 252, 253, 254, 255, 256, 0x0100_0001, i32::MAX];
    let mut cases = Vec::new();
    for x in sizes.into_iter().flat_map(|x: u32| [x, x | 0x8000_0000]) {
        for n in steps.into_iter().flat_map(|n: i32| [n, -n]).chain([i32::MIN]) {
            cases.push([x, n as u32, 0, 0]);
        }
    }
    let mut bits = Bits(0x9E37_79B9_7F4A_7C15);
    for _ in 0..8192 {
        cases.push([bits.next(), (bits.next() as i32 >> 23) as u32, 0, 0]);
    }
    let model = |x: u32, n: i32| {
        let (sign, exp) = (x & 0x8000_0000, x & 0x7F80_0000);
        if exp == 0x7F80_0000 {
            return x;
        }
        let r = f64::from(f32::from_bits(x)) * 2f64.powi(n.clamp(-400, 400));
        if exp == 0 || r.abs() < f64::from(f32::MIN_POSITIVE) {
            sign
        } else if r.abs() > f64::from(f32::MAX) {
            sign | 0x7F80_0000
        } else {
            (r as f32).to_bits()
        }
    };
    for fast in [false, true] {
        let options = Options { fast_math: fast, fast_flush: fast, ..Default::default() };
        let Some((got, _)) = run(&m, name, &vop3(0x362, 0, v(1), v(2), 0), &cases, options) else {
            return;
        };
        for (case, &got) in cases.iter().zip(&got) {
            let (x, n) = (case[0], case[1] as i32);
            assert_eq!(got, model(x, n), "fast {fast}: {x:#010x} * 2^{n}");
        }
    }
}
