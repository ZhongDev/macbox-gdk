//! The IEEE f32 division sequence (`lower::ieee_div`): a CPU model of its
//! three steps as lowered, run through the compiler's sequence against
//! Rust's division; and what translates with and without the switch. The
//! GPU tests are `valu_tests::the_ieee_division_sequence_*` (D3D12) and
//! gdk-gpu's Metal test `the_ieee_division_sequence_rounds_correctly`.

use super::lower::{self, Mac};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

// ---- the model ----

const UP: f32 = 18_446_744_073_709_551_616.0; // 2^64
const DOWN: f32 = 1.0 / UP;

/// The host's float arithmetic: IEEE, or (`flush`) as Apple GPUs do it,
/// denormal operands read as zeros and denormal results flushed.
#[derive(Clone, Copy)]
struct Host {
    flush: bool,
}

impl Host {
    fn z(self, x: f32) -> f32 {
        if self.flush && x.is_subnormal() {
            f32::from_bits(x.to_bits() & 0x8000_0000)
        } else {
            x
        }
    }
    fn mul(self, a: f32, b: f32) -> f32 {
        self.z(self.z(a) * self.z(b))
    }
    fn fma(self, a: f32, b: f32, c: f32) -> f32 {
        self.z(self.z(a).mul_add(self.z(b), self.z(c)))
    }
    fn rcp(self, a: f32) -> f32 {
        self.z(1.0 / self.z(a))
    }
}

/// `Lower::up64`.
fn up64(h: Host, x: f32) -> f32 {
    let b = x.to_bits();
    if b & 0x7F80_0000 == 0 {
        // The fraction converted and scaled by 2^-85: exact.
        let scaled = h.mul((b & 0x7F_FFFF) as f32, f32::from_bits(0x1500_0000));
        f32::from_bits(scaled.to_bits() | b & 0x8000_0000)
    } else {
        h.mul(x, UP)
    }
}

/// `Lower::tiny_quotient`: `|n / d| < 2^-126`, for finite nonzero operands.
fn tiny_quotient(n_abs: u32, d_abs: u32) -> bool {
    let parts = |a: u32| {
        let e = a >> 23;
        if e == 0 {
            (a & 0x7F_FFFF, 1)
        } else {
            (a & 0x7F_FFFF | 0x80_0000, e)
        }
    };
    let ((mn, en), (md, ed)) = (parts(n_abs), parts(d_abs));
    let k = en as i32 - ed as i32 + 126;
    let shift = k.unsigned_abs().min(31);
    if k > 0 {
        mn <= (md - 1) >> shift
    } else {
        mn >> shift < md
    }
}

/// `Lower::div_scale`: (D, VCC).
fn div_scale(h: Host, s0: f32, d: f32, n: f32) -> (f32, bool) {
    let (xi, di, ni) = (s0.to_bits(), d.to_bits(), n.to_bits());
    let (d_abs, n_abs) = (di & 0x7FFF_FFFF, ni & 0x7FFF_FFFF);
    let (ed, en) = (d_abs >> 23, n_abs >> 23);
    if d_abs == 0 || n_abs == 0 {
        return (f32::from_bits(0x7FC0_0000), false);
    }
    let tiny = en < 255 && ed < 255 && tiny_quotient(n_abs, d_abs);
    let (up, down, vcc) = if en as i32 - ed as i32 >= 96 {
        (xi == di, false, true)
    } else if ed == 0 {
        (true, false, false)
    } else if d_abs > 0x7E80_0000 && d_abs < 0x7F80_0000 {
        (false, !tiny || xi == di, tiny)
    } else if tiny {
        (xi == ni, false, true)
    } else {
        (en <= TINY_NUMERATOR, false, false)
    };
    let r = if up {
        up64(h, s0)
    } else if down {
        h.mul(s0, DOWN)
    } else {
        s0
    };
    (r, vcc)
}

/// `lower::ieee_div`'s `TINY_NUMERATOR`.
const TINY_NUMERATOR: u32 = 55;

/// `Lower::div_fmas`.
fn div_fmas(h: Host, a: f32, b: f32, acc: f32, vcc: bool) -> f32 {
    let r = h.fma(a, b, acc);
    if !vcc {
        r
    } else if acc.to_bits() & 0x7FFF_FFFF >= 0x4000_0000 {
        h.mul(r, UP)
    } else {
        h.mul(r, DOWN)
    }
}

/// `Lower::div_fixup`.
fn div_fixup(q: f32, d: f32, n: f32) -> f32 {
    let (qi, di, ni) = (q.to_bits(), d.to_bits(), n.to_bits());
    let sign = (ni ^ di) & 0x8000_0000;
    let (q_abs, d_abs, n_abs) = (qi & 0x7FFF_FFFF, di & 0x7FFF_FFFF, ni & 0x7FFF_FFFF);
    let inf = 0x7F80_0000;
    let r = if n_abs > inf {
        ni | 0x40_0000
    } else if d_abs > inf {
        di | 0x40_0000
    } else if n_abs == 0 && d_abs == 0 || n_abs == inf && d_abs == inf {
        0xFFC0_0000
    } else if d_abs == 0 || n_abs == inf {
        sign | inf
    } else if d_abs == inf || n_abs == 0 || (n_abs >> 23) as i32 - ((d_abs >> 23) as i32) < -150 {
        // x/inf, 0/x, then an exponent gap below -150.
        sign
    } else if q_abs > inf {
        sign | inf
    } else {
        sign | q_abs
    };
    f32::from_bits(r)
}

/// The compiler's sequence (the module notes of `lower::ieee_div`) on the
/// model, the VCC of the numerator's scale or the denominator's
/// (`numerator_vcc`): the quotient and whether both scales gave the same
/// VCC.
fn divide(h: Host, n: f32, d: f32, numerator_vcc: bool) -> (f32, bool) {
    let (ds, d_vcc) = div_scale(h, d, d, n);
    let (ns, n_vcc) = div_scale(h, n, d, n);
    let vcc = if numerator_vcc { n_vcc } else { d_vcc };
    let mut r = h.rcp(ds);
    let e = h.fma(-ds, r, 1.0);
    r = h.fma(e, r, r);
    let mut q = h.mul(ns, r);
    let e = h.fma(-ds, q, ns);
    q = h.fma(e, r, q);
    let e = h.fma(-ds, q, ns);
    let q = div_fmas(h, e, r, q, vcc);
    (div_fixup(q, d, n), d_vcc == n_vcc)
}

/// Whether `got` is `want` (any NaN for a NaN).
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan()
}

/// Operands of every exponent field, with a few significands each, both
/// signs, and the special values: (n, d) pairs.
fn operand_pairs() -> Vec<(f32, f32)> {
    let mut xs = Vec::new();
    for e in 0..=255u32 {
        for frac in [0, 1, 0x40_0000, 0x7F_FFFF, 0x2A_AAAB, 0x55_5555] {
            xs.push(f32::from_bits(e << 23 | frac));
        }
    }
    let mut pairs = Vec::new();
    for (i, &n) in xs.iter().enumerate() {
        for (j, &d) in xs.iter().enumerate() {
            // Every exponent pair, the significands paired off.
            if (i + j) % 3 == 0 {
                let s = if (i ^ j) & 1 == 0 { 1.0 } else { -1.0 };
                pairs.push((n * s, d));
                pairs.push((n, -d));
            }
        }
    }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..200_000 {
        let r = next();
        pairs.push((f32::from_bits(r as u32), f32::from_bits((r >> 32) as u32)));
    }
    pairs
}

/// On the model, the sequence gives Rust's (IEEE) quotient, bit for bit,
/// for every normal or zero result, infinities and NaNs of every exponent
/// pair and of random operands, in both VCC conventions (whose VCC is the
/// same). A denormal quotient is within one step (the scale back after the
/// last step rounds a second time). On a host that flushes denormals
/// (Apple GPUs) the same, but a quotient whose exact value is below 2^-126
/// may be a zero of its sign; at the ISA's tiny-numerator threshold
/// (exponent field 23) some quotients there were a step off instead,
/// and at 63 some came out zero because a scaled denominator's
/// reciprocal was a denormal.
#[test]
fn the_sequence_divides_correctly_on_the_model() {
    let pairs = operand_pairs();
    for h in [Host { flush: false }, Host { flush: true }] {
        let (mut denormal, mut denormal_off) = (0, 0);
        for &(n, d) in &pairs {
            let want = n / d;
            let w = want.to_bits();
            for numerator_vcc in [true, false] {
                let (got, alike) = divide(h, n, d, numerator_vcc);
                let g = got.to_bits();
                assert!(alike, "{n:e} / {d:e}: the two scales' VCC differ");
                let below = w & 0x7FFF_FFFF < 0x0080_0000
                    || w & 0x7FFF_FFFF == 0x0080_0000
                        && f64::from(n) / f64::from(d) != f64::from(want);
                if below && w & 0x7FFF_FFFF != 0 {
                    denormal += 1;
                    let gap = g.abs_diff(w);
                    denormal_off += usize::from(gap != 0);
                    let zero = h.flush && g == w & 0x8000_0000;
                    assert!(
                        zero || gap <= 1 && (g ^ w) >> 31 == 0,
                        "flush {}: {n:e} / {d:e}: {got:e} ({g:#010x}), want {want:e} ({w:#010x})",
                        h.flush
                    );
                    continue;
                }
                assert!(
                    same(got, want),
                    "flush {}: {n:e} ({:#010x}) / {d:e} ({:#010x}), numerator's VCC {numerator_vcc}: {got:e} ({g:#010x}), want {want:e} ({w:#010x})",
                    h.flush,
                    n.to_bits(),
                    d.to_bits(),
                );
            }
        }
        eprintln!(
            "flush {}: {} divisions, both conventions; {denormal} quotients below 2^-126, {denormal_off} not n / d",
            h.flush,
            pairs.len()
        );
    }
}

/// The cases the siblings' scale got wrong, and the fixup's corners: the
/// model's steps give what the ISA describes.
#[test]
fn the_scale_and_fixup_cases() {
    let p = |e: i32| 2f32.powi(e);
    // (n, d, n / d) through the whole sequence.
    for (n, d, want) in [
        (7.0, 3.0, 7.0f32 / 3.0),
        (p(-100), p(-110), 1024.0),
        (1.0, p(110), p(-110)),
        (1e-20, 1e-35, 1e-20f32 / 1e-35),
        (1e30, 1e-10, f32::INFINITY),
        (p(100), p(4), p(96)),
        (p(-100), p(-4), p(-96)),
        (p(127), p(127), 1.0),
        (1.0, p(127) * 1.5, 1.0 / (p(127) * 1.5)),
        (3.0, f32::MAX, 3.0 / f32::MAX),
        (f32::MAX, 0.5, f32::INFINITY),
        (0.0, 5.0, 0.0),
        (-0.0, 5.0, -0.0),
        (5.0, f32::INFINITY, 0.0),
        (5.0, f32::NEG_INFINITY, -0.0),
        (f32::INFINITY, 5.0, f32::INFINITY),
        (5.0, 0.0, f32::INFINITY),
        (-5.0, 0.0, f32::NEG_INFINITY),
        (0.0, 0.0, f32::NAN),
        (f32::INFINITY, f32::INFINITY, f32::NAN),
        (f32::NAN, 1.0, f32::NAN),
        (1.0, f32::NAN, f32::NAN),
        (f32::from_bits(1), 1.0, f32::from_bits(1)),
        (1.0, f32::from_bits(0x0040_0000), p(127)),
    ] {
        for numerator_vcc in [true, false] {
            let (got, _) = divide(Host { flush: false }, n, d, numerator_vcc);
            assert!(same(got, want), "{n:e} / {d:e}: {got:e}, want {want:e}");
        }
    }
    // The scale's flag depends on the operands only.
    for (n, d, vcc) in [
        (p(100), p(1), true),               // a gap of 99
        (p(-100), p(20), false),            // 2^-120: no denormal
        (p(-110), p(20), true),             // 2^-130: a denormal quotient
        (p(-10), p(127), true),             // 1/d and n/d denormals
        (p(-40), f32::from_bits(1), false), // a denormal d: both scaled
        (1.0, f32::from_bits(1), true),     // and with a gap of 127
    ] {
        assert_eq!(
            div_scale(Host { flush: false }, n, d, n).1,
            vcc,
            "{n:e} / {d:e}"
        );
        assert_eq!(
            div_scale(Host { flush: false }, d, d, n).1,
            vcc,
            "{n:e} / {d:e}"
        );
    }
    // 1 / 2^127: n/d is 2^-127, a denormal, and so is 1/d.
    assert!(div_scale(Host { flush: false }, 1.0, p(127), 1.0).1);
    // The fixup's corners, in priority (q, d, n): minixs 7ee9045d's.
    let nan = f32::from_bits(0x7FC0_0000);
    for (q, d, n, want) in [
        (nan, 2.0, f32::from_bits(0x7F80_0001), 0x7FC0_0001), // n NaN, quieted
        (1.0, f32::from_bits(0xFF80_0002), 1.0, 0xFFC0_0002), // d NaN, quieted
        (1.0, 0.0, 0.0, 0xFFC0_0000),                         // 0/0
        (1.0, f32::INFINITY, f32::NEG_INFINITY, 0xFFC0_0000), // inf/inf
        (1.0, -0.0, 3.0, 0xFF80_0000),                        // x/0
        (1.0, 3.0, f32::NEG_INFINITY, 0xFF80_0000),           // inf/x
        (nan, f32::INFINITY, -3.0, 0x8000_0000),              // x/inf, before q NaN
        (nan, 3.0, 0.0, 0x0000_0000),                         // 0/x, before q NaN
        (1.0, p(100), p(-60), 0x0000_0000),                   // an exponent gap below -150
        (nan, -3.0, 3.0, 0xFF80_0000),                        // q NaN: an overflow
        (-2.5, -3.0, 3.0, 0xC020_0000),                       // -|q|
        (-2.5, 3.0, 3.0, 0x4020_0000),                        // +|q|
    ] {
        assert_eq!(
            div_fixup(q, d, n).to_bits(),
            want,
            "fixup({q:e}, {d:e}, {n:e})"
        );
    }
}

// ---- the translation ----

/// VOP3B `v_div_scale_f32 v<vdst>, s<sdst>, src0, src1, src2`.
pub(super) const fn div_scale_op(vdst: u8, sdst: u8, src: [u16; 3]) -> [u32; 2] {
    [
        0xD56D_0000 | (sdst as u32) << 8 | vdst as u32,
        src[0] as u32 | (src[1] as u32) << 9 | (src[2] as u32) << 18,
    ]
}

/// VOP3 `op v<vdst>, src0, src1, src2`, `neg` its negate bits.
const fn vop3(op: u16, vdst: u8, src: [u16; 3], neg: u32) -> [u32; 2] {
    [
        0xD400_0000 | (op as u32) << 16 | vdst as u32,
        src[0] as u32 | (src[1] as u32) << 9 | (src[2] as u32) << 18 | neg << 29,
    ]
}

/// The compiler's sequence dividing `v1` (n) by `v2` (d) into `v0`, in
/// `v9..v13`; the numerator's scale or the denominator's writes VCC
/// (`numerator_vcc`), the other `s20` (`s[20:21]` in wave64).
pub(super) fn sequence(numerator_vcc: bool) -> Vec<u32> {
    let v = |n: u8| 256 + u16::from(n);
    let (vcc, other) = (crate::ir::VCC, 20u8);
    let (d_flag, n_flag) = if numerator_vcc {
        (other, vcc)
    } else {
        (vcc, other)
    };
    let vop2 = |op: u32, vdst: u8, src0: u16, vsrc1: u8| {
        op << 25 | u32::from(vdst) << 17 | u32::from(vsrc1) << 9 | u32::from(src0)
    };
    let mut w = Vec::new();
    w.extend(div_scale_op(9, d_flag, [v(2), v(2), v(1)])); // d'
    w.extend(div_scale_op(10, n_flag, [v(1), v(2), v(1)])); // n'
    w.push(0x7E00_0000 | 11 << 17 | 0x2A << 9 | u32::from(v(9))); // v_rcp_f32 v11, v9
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

/// A compute program of one wave: root constants s0..s3 in v1..v4,
/// `body` (its result in v0), v0 stored through the view at s4.
fn translate(
    body: &[u32],
    wave64: bool,
    host_wave32: bool,
    mac: Mac,
) -> Result<lower::Lowered, crate::ShaderError> {
    let mut words = vec![0xBE85_0380]; // s_mov_b32 s5, 0
    words.extend([0xF408_0202, 0xFA00_0000]); // s_load_dwordx4 s[8:11], s[4:5], 0
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i)); // v_mov_b32 v(i + 1), s(i)
    words.extend_from_slice(body);
    words.extend([0xE070_0000, 0x8002_0000]); // buffer_store_dword v0, off, s[8:11], 0
    words.push(0xBF81_0000);
    let lanes = if wave64 { 64 } else { 32 };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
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
            threads: [lanes, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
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
        host_wave32,
        narrow_waves: host_wave32,
        halves_local: Default::default(),
        mac,
    })
}

/// The sequence translates in wave32 and wave64 (on a host of 64- and of
/// 32-lane waves), with VCC from either scale; with `no_ieee_div` it is
/// refused, as before.
#[test]
fn the_sequence_translates_unless_switched_off() {
    let off = Mac {
        no_ieee_div: true,
        ..Mac::default()
    };
    for numerator_vcc in [true, false] {
        let body = sequence(numerator_vcc);
        for (wave64, host_wave32) in [(false, false), (false, true), (true, false), (true, true)] {
            let what = format!(
                "numerator's VCC {numerator_vcc}, wave64 {wave64}, host wave32 {host_wave32}"
            );
            let lowered = translate(&body, wave64, host_wave32, Mac::default())
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(!lowered.dxil.is_empty(), "{what}");
            let refused = translate(&body, wave64, host_wave32, off);
            assert!(refused.is_err(), "{what}: translated with the switch off");
        }
    }
    // Each step alone, on operands it cannot see.
    let v = |n: u8| 256 + u16::from(n);
    for body in [
        div_scale_op(0, crate::ir::VCC, [v(1), v(2), v(1)]).to_vec(),
        vop3(0x15F, 0, [v(3), v(2), v(1)], 0).to_vec(),
    ] {
        assert!(translate(&body, false, false, Mac::default()).is_ok());
        assert!(translate(&body, false, false, off).is_err());
    }
}
