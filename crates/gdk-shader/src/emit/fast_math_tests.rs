//! The float shortcuts (`lower::fast_math`, `Options::fast_math`, after
//! staged-copy's `FAST_MATH`). A model of the lowering's minimum, maximum
//! and legacy multiply, with the host's choices left open, gives the same
//! bits with and without each shortcut over edge values; the translation
//! tests show where the shortcuts act and that elsewhere the translation is
//! the one without the switch, byte for byte.

use super::lower::{self, Mac};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{gfx10, io, ir, resource, structure};

// ---- the model ----

const EXP: u32 = 0x7F80_0000;
const SIGN: u32 = 0x8000_0000;
const MAGNITUDE: u32 = 0x7FFF_FFFF;

/// What the host may do where the lowering leaves it a choice: which of two
/// zeros (or two NaNs) its minimum or maximum gives, and whether it reads
/// denormals as zeros and flushes denormal results.
#[derive(Clone, Copy, Debug)]
struct Host {
    first_of_equal: bool,
    ftz: bool,
}

const HOSTS: [Host; 4] = [
    Host { first_of_equal: true, ftz: false },
    Host { first_of_equal: false, ftz: false },
    Host { first_of_equal: true, ftz: true },
    Host { first_of_equal: false, ftz: true },
];

fn is_nan(x: u32) -> bool {
    x & MAGNITUDE > EXP
}

fn ftz(x: u32) -> u32 {
    if x & EXP == 0 { x & SIGN } else { x }
}

impl Host {
    fn input(self, x: u32) -> f32 {
        f32::from_bits(if self.ftz { ftz(x) } else { x })
    }

    /// DXIL's FMax / FMin: the number where one operand is a NaN, the
    /// larger (smaller); of equal ones (two zeros) either.
    fn max_min(self, max: bool, a: u32, b: u32) -> u32 {
        let (x, y) = (self.input(a), self.input(b));
        let (a, b) = (x.to_bits(), y.to_bits());
        match (is_nan(a), is_nan(b)) {
            (true, true) => {
                if self.first_of_equal { a } else { b }
            }
            (true, false) => b,
            (false, true) => a,
            _ if x == y => {
                if self.first_of_equal { a } else { b }
            }
            _ => {
                if (x > y) == max { a } else { b }
            }
        }
    }

    fn mul(self, a: u32, b: u32) -> u32 {
        let r = (self.input(a) * self.input(b)).to_bits();
        if self.ftz { ftz(r) } else { r }
    }
}

/// `Lower::max_min` as it is without the switch.
fn max_min(h: Host, max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (ftz(a), ftz(b));
    let r = h.max_min(max, a, b);
    if (a | b) & MAGNITUDE == 0 {
        if max { a & b } else { a | b }
    } else {
        r
    }
}

/// `Lower::legacy_mul` as it is without the switch.
fn legacy_mul(h: Host, a: u32, b: u32) -> u32 {
    if a & EXP == 0 || b & EXP == 0 { 0 } else { h.mul(a, b) }
}

/// `Lower::max_min_known` where it applies (`constant`: which operand is a
/// known constant, 0 or 1), the way it writes the result.
fn max_min_known(h: Host, max: bool, a: u32, b: u32, constant: Option<usize>) -> Option<u32> {
    if constant.is_none() {
        return (a == b).then(|| {
            let f = ftz(a);
            h.max_min(max, f, f)
        });
    }
    let k = if constant == Some(1) { b } else { a };
    let other = if constant == Some(1) { a } else { b };
    if k == if max { 0 } else { SIGN } {
        let o = f32::from_bits(other);
        let past = if max { o >= f32::MIN_POSITIVE } else { o <= -f32::MIN_POSITIVE };
        return Some(if past { other } else { k });
    }
    if k & EXP == 0 {
        return None;
    }
    let size = k & MAGNITUDE;
    let beats = (0x0080_0000..=EXP).contains(&size) && (k >> 31 == 0) == max;
    let other = if constant == Some(1) { a } else { b };
    let other = if beats { other } else { ftz(other) };
    Some(if constant == Some(1) { h.max_min(max, other, k) } else { h.max_min(max, k, other) })
}

/// `Lower::legacy_mul_known` where it applies: `constant` as above, `int`
/// whether the other operand is a value converted from an integer.
fn legacy_mul_known(h: Host, a: u32, b: u32, constant: Option<usize>, int: bool) -> Option<u32> {
    let k = constant.map(|c| if c == 1 { b } else { a });
    if k.is_some_and(|k| k & EXP == 0) {
        return Some(0);
    }
    let positive_normal = k.is_some_and(|k| (0x0080_0000..EXP).contains(&k));
    (a == b && constant.is_none() || positive_normal && int).then(|| h.mul(a, b))
}

/// Floats at the edges of the console's float mode: zeros, denormals,
/// the smallest normals, ordinary numbers, the largest, infinities, NaNs.
fn edges() -> Vec<u32> {
    let mut v = vec![
        0x0000_0000, 0x0000_0001, 0x0000_1234, 0x007F_FFFF, 0x0080_0000, 0x0080_0001,
        0x3F00_0000, 0x3F80_0000, 0x4000_0000, 0x3DCC_CCCD, 0x4B80_0000, 0x7F7F_FFFF,
        0x7F80_0000, 0x7FC0_0000, 0x7F80_0001, 0x7FFF_FFFF, 0x1F80_0000, 0x5F80_0000,
    ];
    let negative: Vec<u32> = v.iter().map(|x| x | SIGN).collect();
    v.extend(negative);
    v
}

/// What `v_cvt_f32_u32` / `v_cvt_f32_i32` give.
fn from_ints() -> Vec<u32> {
    let mut v: Vec<u32> = [0u32, 1, 2, 3, 255, 65_535, 65_536, 16_777_217, 0x7FFF_FFFF, u32::MAX]
        .iter()
        .map(|&n| (n as f32).to_bits())
        .collect();
    v.extend([0i32, -1, -2, -255, i32::MIN].iter().map(|&n| (n as f32).to_bits()));
    v
}

/// `Lower::max_min_flushed`: of operands the host finds equal, their bits
/// and-ed (max) or or-ed (min); else the host's result, an operand's own
/// bits (Apple GPUs return them unflushed).
fn max_min_flushed(h: Host, max: bool, a: u32, b: u32) -> u32 {
    let (x, y) = (h.input(a), h.input(b));
    match (is_nan(a), is_nan(b)) {
        (true, _) => b,
        (false, true) => a,
        _ if x == y => {
            if max { a & b } else { a | b }
        }
        _ => {
            if (x > y) == max { a } else { b }
        }
    }
}

#[test]
fn a_minimum_or_maximum_without_denormals_gives_the_same_bits() {
    let operands: Vec<u32> = edges().into_iter().filter(|x| x & EXP != 0 || x & MAGNITUDE == 0).collect();
    for h in HOSTS {
        for max in [false, true] {
            for &a in &operands {
                for &b in &operands {
                    let (got, want) = (max_min_flushed(h, max, a, b), max_min(h, max, a, b));
                    assert!(got == want || is_nan(got) && is_nan(want), "{h:?} max={max} {a:#x} {b:#x}");
                }
            }
        }
    }
}

/// With `Mac::fast_flush` the operands are not flushed first: the host's
/// own reading of denormals as zeros, then the flush of the result.
#[test]
fn a_minimum_or_maximum_on_a_host_reading_denormals_as_zeros_gives_the_same_bits() {
    for h in HOSTS.into_iter().filter(|h| h.ftz) {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let (got, want) = (ftz(max_min_flushed(h, max, a, b)), max_min(h, max, a, b));
                    assert!(got == want || is_nan(got) && is_nan(want), "{h:?} max={max} {a:#x} {b:#x}");
                }
            }
        }
    }
}

/// The same on a host that keeps denormals would not hold: what the GPU
/// test in `gdk-gpu` (`apple_gpus_read_denormals_as_zeros_and_flush_float_results`)
/// is there to rule out on the Mac it runs on.
#[test]
fn reading_denormals_as_zeros_is_what_the_short_form_needs() {
    let h = HOSTS[0];
    assert!(!h.ftz);
    let (denormal, minus_zero) = (0x0000_0001, SIGN);
    assert_ne!(ftz_ieee(max_min_flushed(h, true, denormal, minus_zero)), max_min(h, true, denormal, minus_zero));
}

/// The flush as a compare with zero on a host that keeps denormals.
fn ftz_ieee(x: u32) -> u32 {
    if f32::from_bits(x) == 0.0 { x & SIGN } else { x }
}

#[test]
fn a_minimum_or_maximum_with_a_known_operand_gives_the_same_bits() {
    let mut cases = 0;
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                if let Some(r) = max_min_known(h, max, a, a, None) {
                    assert_eq!(r, max_min(h, max, a, a), "{h:?} max={max} {a:#x} twice");
                    cases += 1;
                }
                for &b in &edges() {
                    for constant in [0, 1] {
                        if let Some(r) = max_min_known(h, max, a, b, Some(constant)) {
                            let want = max_min(h, max, a, b);
                            assert_eq!(r, want, "{h:?} max={max} {a:#x} {b:#x} constant {constant}");
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(cases > 4000, "{cases}");
}

#[test]
fn a_legacy_multiply_with_a_known_operand_gives_the_same_bits() {
    let mut cases = 0;
    let mut operands = edges();
    operands.extend(from_ints());
    for h in HOSTS {
        for &a in &operands {
            if let Some(r) = legacy_mul_known(h, a, a, None, false) {
                assert_eq!(r, legacy_mul(h, a, a), "{h:?} {a:#x} squared");
                cases += 1;
            }
            for &b in &operands {
                for constant in [0, 1] {
                    let int = from_ints().contains(if constant == 1 { &a } else { &b });
                    if let Some(r) = legacy_mul_known(h, a, b, Some(constant), int) {
                        let want = legacy_mul(h, a, b);
                        assert_eq!(r, want, "{h:?} {a:#x} * {b:#x} constant {constant} int {int}");
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 1000, "{cases}");
}

/// `Lower::either_zero` (`Options::short_zero_mul`): `constant` says which
/// operand is a constant that is no zero and no denormal.
fn either_zero(h: Host, a: u32, b: u32, constant: Option<usize>) -> bool {
    let smaller = match constant {
        Some(0) => b,
        Some(_) => a,
        None => h.max_min(false, a & MAGNITUDE, b & MAGNITUDE),
    };
    h.input(smaller) == 0.0
}

/// The size of the smaller operand finds the pairs a zero wins on a host
/// that reads denormals as zeros, and there alone.
#[test]
fn a_zero_is_found_by_the_smaller_size() {
    for h in HOSTS.into_iter().filter(|h| h.ftz) {
        for &a in &edges() {
            for &b in &edges() {
                let zero = [a, b].map(|x| x & EXP == 0);
                assert_eq!(either_zero(h, a, b, None), zero[0] || zero[1], "{h:?} {a:#x} {b:#x}");
                for constant in [0, 1] {
                    if !zero[constant] {
                        let found = either_zero(h, a, b, Some(constant));
                        assert_eq!(found, zero[1 - constant], "{h:?} {a:#x} {b:#x} constant {constant}");
                    }
                }
            }
        }
    }
    let (keeps, denormal, one) = (HOSTS[0], 1, 0x3F80_0000);
    assert!(!keeps.ftz && !either_zero(keeps, denormal, one, None));
}

/// The option reaches the multiply and its add forms, and nothing else, and
/// only where denormals are taken to be read as zeros.
#[test]
fn the_short_zero_test_is_the_legacy_multiplys() {
    let of = |body: &[u32], fast_flush, short_zero_mul| {
        let options = super::Options { short_zero_mul, fast_flush, ..super::Options::default() };
        crate::rays::walk::translate(&crate::rays::walk::compute(body, 8, false), options).dxil
    };
    let store = [0x3404_0082, 0xD834_0000, 0x0000_0002, S_ENDPGM]; // v2 = lane * 4: ds_write_b32 v2, v0
    for (what, first, short) in [
        ("v_mul_legacy_f32", vec![vop2(V_MUL_LEGACY_F32, 0, vg(0), 1)], true),
        ("v_mac_legacy_f32", vec![vop2(0x06, 0, vg(0), 1)], true),
        ("v_mad_legacy_f32", vec![0xD540_0000, 0x0402_0300], true),
        ("v_mul_f32", vec![vop2(0x08, 0, vg(0), 1)], false),
    ] {
        let body = [&[0x7E02_0D00][..], &first, &store].concat(); // v_cvt_f32_u32 v1, v0
        assert_eq!(of(&body, true, true) != of(&body, true, false), short, "{what}");
        assert!(of(&body, false, true) == of(&body, false, false), "{what}, denormals kept");
    }
}

/// The model's shortcuts are not all of them: the constant cases do not
/// hold for operands the module notes leave out (so the rules are needed).
#[test]
fn the_rules_left_out_would_change_results() {
    let h = HOSTS[0];
    // A maximum with a negative constant still flushes the other operand.
    let (denormal, minus_one) = (0x0000_0001, 0xBF80_0000);
    assert_ne!(h.max_min(true, denormal, minus_one), max_min(h, true, denormal, minus_one));
    // A legacy multiply by a negative constant of a converted 0 is -0.
    assert_ne!(h.mul(minus_one, 0), legacy_mul(h, minus_one, 0));
    // An infinity times a converted 0 is a NaN, legacy +0.
    assert_ne!(h.mul(0x7F80_0000, 0), legacy_mul(h, 0x7F80_0000, 0));
    // A zero and the other zero: the fix-up decides.
    let host_first = Host { first_of_equal: true, ftz: false };
    assert_ne!(host_first.max_min(true, SIGN, 0), max_min(host_first, true, SIGN, 0));
}

// ---- translations ----

const S_ENDPGM: u32 = 0xBF81_0000;

/// VOP2 `op v<dst>, <src0>, v<src1>`.
const fn vop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | dst << 17 | src1 << 9 | src0
}

const V_MUL_LEGACY_F32: u32 = 0x07;
const V_MIN_F32: u32 = 0x0F;
const V_MAX_F32: u32 = 0x10;
/// Source operands: VGPR n, the inline floats.
const fn vg(n: u32) -> u32 {
    256 + n
}
const ZERO: u32 = 128;
const HALF: u32 = 240;
const ONE: u32 = 242;
const MINUS_ONE: u32 = 243;
/// `v_cvt_f32_u32 v2, v1`.
const CVT_V2_V1: u32 = 0x7E04_0D01;
/// `v_max_f32 v0, v1, v1 clamp` (VOP3).
const MAX_V1_V1_CLAMP: [u32; 2] = [0xD510_8000, 0x101 | 0x101 << 9];

/// A one-thread compute program that copies four root constants (s0..s3)
/// into v1..v4, runs `body`, and stores v0 to a raw buffer, lowered with
/// `mac`.
pub(super) fn lowered(body: &[u32], mac: Mac) -> lower::Lowered {
    let mut words = vec![0xBE85_0380, 0xF408_0202, 0xFA00_0000];
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[0xE070_0000, 0x8002_0000, S_ENDPGM]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let root = |root, user_data, slot, sgprs| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![root(RootType::Constants, 0, 0, 4), root(RootType::Table, 4, 1, 1)],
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
            rsrc2: 1 << 15 | 5 << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        host_wave32: false,
    })
    .expect("lowers")
}

fn fast() -> Mac {
    Mac { fast_math: true, ..Mac::default() }
}

/// (instructions without the switch, with it, whether the DXIL differs).
fn compare(body: &[u32]) -> (usize, usize, bool) {
    let (off, on) = (lowered(body, Mac::default()), lowered(body, fast()));
    (off.shape.instructions, on.shape.instructions, off.dxil != on.dxil)
}

#[test]
fn the_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)]), "v_mul_legacy_f32 v0, v1, v1");
    assert_eq!(text(&[vop2(V_MAX_F32, 0, ONE, 1)]), "v_max_f32 v0, 1.0, v1");
    assert_eq!(text(&[vop2(V_MIN_F32, 0, MINUS_ONE, 1)]), "v_min_f32 v0, -1.0, v1");
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, ZERO, 1)]), "v_mul_legacy_f32 v0, 0, v1");
    assert_eq!(text(&[CVT_V2_V1]), "v_cvt_f32_u32 v2, v1");
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, HALF, 2)]), "v_mul_legacy_f32 v0, 0.5, v2");
    assert_eq!(text(&MAX_V1_V1_CLAMP), "v_max_f32 v0, v1, v1 clamp");
}

#[test]
fn known_operands_take_fewer_instructions() {
    for (what, body) in [
        ("legacy square", vec![vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)]),
        ("legacy by 0", vec![vop2(V_MUL_LEGACY_F32, 0, ZERO, 1)]),
        ("0.5 by a converted u32", vec![CVT_V2_V1, vop2(V_MUL_LEGACY_F32, 0, HALF, 2)]),
        ("max with 1.0", vec![vop2(V_MAX_F32, 0, ONE, 1)]),
        ("min with -1.0", vec![vop2(V_MIN_F32, 0, MINUS_ONE, 1)]),
        ("min with 1.0", vec![vop2(V_MIN_F32, 0, ONE, 1)]),
        ("saturate", MAX_V1_V1_CLAMP.to_vec()),
    ] {
        let (off, on, differs) = compare(&body);
        assert!(differs && on < off, "{what}: {off} -> {on}");
    }
    // A maximum with a positive constant also leaves the other operand's
    // flush out; a minimum with one keeps it.
    let (_, max_one, _) = compare(&[vop2(V_MAX_F32, 0, ONE, 1)]);
    let (_, min_one, _) = compare(&[vop2(V_MIN_F32, 0, ONE, 1)]);
    assert!(max_one < min_one, "{max_one} {min_one}");
}

#[test]
fn unknown_operands_translate_as_without_the_switch() {
    for (what, body) in [
        ("legacy", vec![vop2(V_MUL_LEGACY_F32, 0, vg(2), 1)]),
        ("max", vec![vop2(V_MAX_F32, 0, vg(2), 1)]),
        ("min", vec![vop2(V_MIN_F32, 0, vg(2), 1)]),
        // A negative constant times a converted integer: -0 for 0.
        ("-1.0 by a converted u32", vec![CVT_V2_V1, vop2(V_MUL_LEGACY_F32, 0, MINUS_ONE, 2)]),
        // A positive constant times what is not converted from an integer.
        ("0.5 by v1", vec![vop2(V_MUL_LEGACY_F32, 0, HALF, 1)]),
    ] {
        let (off, on, differs) = compare(&body);
        assert!(!differs && off == on, "{what}: {off} -> {on}");
    }
}

// ---- values known flushed (`Mac::fast_flush`) ----

fn denormal(x: u32) -> bool {
    x & EXP == 0 && x & MAGNITUDE != 0
}

/// What the module notes take as no denormal is none: the flush's result
/// (and the flush of it is itself), a minimum or maximum with or without the
/// shortcuts, a converted integer.
#[test]
fn values_taken_as_flushed_are_no_denormals() {
    for &x in &edges() {
        assert!(!denormal(ftz(x)) && ftz(ftz(x)) == ftz(x), "{x:#x}");
    }
    for &x in &from_ints() {
        assert!(!denormal(x), "{x:#x}");
    }
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let r = max_min(h, max, a, b);
                    assert!(!denormal(r), "{h:?} max={max} {a:#x} {b:#x}: {r:#x}");
                    for constant in [None, Some(0), Some(1)] {
                        if let Some(r) = max_min_known(h, max, a, b, constant) {
                            assert!(!denormal(r), "{h:?} max={max} {a:#x} {b:#x} {constant:?}: {r:#x}");
                        }
                    }
                }
            }
        }
    }
}

const V_MAX3_V1_V2_V3: [u32; 2] = [0xD554_0000, 0x101 | 0x102 << 9 | 0x103 << 18];

fn flush() -> Mac {
    Mac { fast_flush: true, ..Mac::default() }
}

#[test]
fn the_flush_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&V_MAX3_V1_V2_V3), "v_max3_f32 v0, v1, v2, v3");
    assert_eq!(text(&[vop2(0x03, 4, vg(1), 2)]), "v_add_f32 v4, v1, v2");
    assert_eq!(
        text(&[vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
        "v_max_f32 v0, 0, v1\nv_min_f32 v0, 1.0, v0"
    );
}

#[test]
fn values_known_flushed_are_not_flushed_again() {
    let both = Mac { fast_math: true, ..flush() };
    for (what, body) in [
        ("max3", V_MAX3_V1_V2_V3.to_vec()),
        ("min of a max", vec![vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
        ("max of a converted u32", vec![CVT_V2_V1, vop2(V_MAX_F32, 0, vg(1), 2)]),
    ] {
        let off = lowered(&body, Mac::default());
        let on = lowered(&body, flush());
        assert!(on.shape.instructions < off.shape.instructions, "{what}: {} -> {}", off.shape.instructions, on.shape.instructions);
        let fast = lowered(&body, fast());
        let all = lowered(&body, both);
        assert!(all.shape.instructions <= fast.shape.instructions.min(on.shape.instructions), "{what}");
    }
    // Nothing known: the host's own reading of denormals (`Lower::daz`).
    let body = [vop2(V_MAX_F32, 0, vg(2), 1)];
    assert!(lowered(&body, flush()).shape.instructions < lowered(&body, Mac::default()).shape.instructions);
    // As before (`MACBOX_FAST_MIN_MAX=0`): nothing known is the translation
    // without the switch.
    let old = |mac: Mac| Mac { no_fast_min_max: true, ..mac };
    assert_eq!(lowered(&body, old(flush())).dxil, lowered(&body, old(Mac::default())).dxil);
}

/// The forms for hosts that read denormals as zeros take fewer
/// instructions than the ones before them (`MACBOX_FAST_MIN_MAX=0`), each
/// switch on its own and all together, and the switch brings the old ones
/// back.
#[test]
fn minimums_and_maximums_take_fewer_instructions_than_before() {
    let old = |mac: Mac| Mac { no_fast_min_max: true, ..mac };
    let all = Mac { fast_math: true, ..flush() };
    // v4 = v1 + v2 (a sum the host flushes), then a maximum with it.
    let v_add_v4 = vop2(0x03, 4, vg(1), 2);
    for (what, body) in [
        ("max", vec![vop2(V_MAX_F32, 0, vg(2), 1)]),
        ("min", vec![vop2(V_MIN_F32, 0, vg(2), 1)]),
        ("max with 0", vec![vop2(V_MAX_F32, 0, ZERO, 1)]),
        ("max3", V_MAX3_V1_V2_V3.to_vec()),
        ("max of two sums", vec![v_add_v4, vop2(0x03, 5, vg(3), 2), vop2(V_MAX_F32, 0, vg(4), 5)]),
    ] {
        for (switches, mac) in [("neither", Mac::default()), ("fast flush", flush()), ("both", all)] {
            let (before, now) = (lowered(&body, old(mac)).shape.instructions, lowered(&body, mac).shape.instructions);
            println!("{what}, {switches}: {before} -> {now} DXIL instructions");
            assert!(now <= before, "{what}, {switches}: {before} -> {now}");
        }
        let (before, now) = (lowered(&body, old(all)).shape.instructions, lowered(&body, all).shape.instructions);
        assert!(now < before, "{what}: {before} -> {now}");
    }
}

// ---- a median with 0 and 1 ----

/// `v_med3_f32 v0` of three source operands.
const fn med3(src: [u32; 3]) -> [u32; 2] {
    [0xD557_0000, src[0] | src[1] << 9 | src[2] << 18]
}

/// Every order of 0, 1.0 and `x`.
fn unit_orders(x: u32) -> [[u32; 3]; 6] {
    [[x, ZERO, ONE], [x, ONE, ZERO], [ZERO, x, ONE], [ONE, x, ZERO], [ZERO, ONE, x], [ONE, ZERO, x]]
}

/// The console's `v_med3_f32`: operands flushed, -0 below +0, and with a
/// NaN among them the smallest number.
fn med3_model(a: u32, b: u32, c: u32) -> u32 {
    let mut v: Vec<u32> = [a, b, c].into_iter().map(ftz).filter(|&x| !is_nan(x)).collect();
    v.sort_by(|&x, &y| f32::from_bits(x).total_cmp(&f32::from_bits(y)));
    if v.len() == 3 { v[1] } else { v[0] }
}

/// The translation of a median with 0 and 1 gives the model's bits (read
/// from the constants it stores, which the general form's host operations
/// would not be), in every order and with each setting.
#[test]
fn a_median_with_0_and_1_is_the_models() {
    let mut values = edges();
    values.extend([0x3F7F_FFFF, 0x3F80_0001, 0xBF7F_FFFF, 0xBF80_0001, 0x00C0_0000, 0x80C0_0000]);
    let mut seed = 0x9E37_79B9_u32;
    for _ in 0..64 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        values.push(seed);
        // As many of them between 0 and 1, where the operand itself is it.
        values.push(seed % 0x3F80_0000);
    }
    for mac in [Mac::default(), fast(), flush(), Mac { fast_math: true, ..flush() }] {
        for order in 0..6 {
            let mut body = Vec::new();
            for (i, &x) in (1..).zip(&values) {
                body.extend([0x7E02_02FF, x]); // v_mov_b32 v1, <x>
                body.extend(med3(unit_orders(vg(1))[order]));
                body.extend([0xE070_0000 | (4 * i), 0x8002_0000]); // stores v0
            }
            let got = lowered(&body, mac).stored_constants;
            for (&x, got) in values.iter().zip(got) {
                assert_eq!(got, Some(med3_model(x, 0, 0x3F80_0000)), "{x:#010x}, order {order}");
            }
        }
    }
}

/// It takes fewer instructions than the general form, which
/// `Mac::no_fast_min_max` brings back and any other bounds keep: -0, 2.0,
/// two registers, and the constants with a modifier on one.
#[test]
fn only_a_median_with_0_and_1_takes_the_short_form() {
    let old = |mac: Mac| Mac { no_fast_min_max: true, ..mac };
    let count = |body: &[u32], mac| lowered(body, mac).shape.instructions;
    let all = Mac { fast_math: true, ..flush() };
    let mut short = 0;
    for mac in [Mac::default(), all] {
        for src in unit_orders(vg(1)) {
            let (before, now) = (count(&med3(src), old(mac)), count(&med3(src), mac));
            println!("{src:?}: {before} -> {now} DXIL instructions");
            assert!(now + 10 < before, "{src:?}: {before} -> {now}");
            short = now;
        }
    }
    let minus_one = [med3([vg(1), ZERO, ONE])[0], med3([vg(1), ZERO, ONE])[1] | 4 << 29];
    let minus_zero = [0x7E04_02FF, SIGN]; // v_mov_b32 v2, -0.0
    for (what, body) in [
        ("2.0", med3([vg(1), ZERO, 244]).to_vec()),
        ("0.5", med3([vg(1), ZERO, HALF]).to_vec()),
        ("-0", [minus_zero, med3([vg(1), vg(2), ONE])].concat()),
        ("-(1.0)", minus_one.to_vec()),
        ("registers", med3([vg(1), vg(2), vg(3)]).to_vec()),
        ("integer 1", med3([vg(1), ZERO, 129]).to_vec()),
    ] {
        for mac in [Mac::default(), all] {
            let now = count(&body, mac);
            assert!(now > short + 5, "{what}: {now} instructions");
        }
    }
}
