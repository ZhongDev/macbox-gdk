//! `v_cvt_f32_f64` on any host. Its GPU test is in `valu_tests`, which needs
//! a D3D12 device (Windows). Here every operand is a constant of the
//! program, so the translation's integer steps are over constants alone:
//! the test works them out on the CPU ([`Module::constant_call_args`], which
//! also refuses a shift LLVM leaves undefined) and compares the result with
//! the host CPU's own conversion.
//!
//! And the whole-wave sum of 64-bit floats such a conversion reads in the
//! title (`lower::f64_sum`): that the console compiler's expansion of it
//! translates where the summand is 1.0, without DXIL doubles, and what
//! refuses it otherwise; and the count's steps to a 64-bit float.
//!
//! [`Module::constant_call_args`]: super::bitcode::Module

use super::bitcode::Module;
use super::halves_local_tests::wave_sum;
use super::lower::{self, Mac};
use super::walk_tests::translated;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{gfx10, io, ir, range, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
/// Operand codes: a literal dword follows; VGPR n; the constant 0.
const LITERAL: u32 = 255;
const V1: u32 = 256 + 1;
/// `v_cvt_f32_f64` as VOP1, and as VOP3 (0x180 more).
const CVT: u32 = 0x00f;

/// `s_mov_b32 s<dst>, <src>`.
const fn s_mov(dst: u32, src: u32) -> u32 {
    0xBE80_0300 | dst << 16 | src
}

/// VOP1 `op v<dst>, <src>`.
const fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}

/// VOP3 `op v<dst>, <src>` of a VOP1 operation, with `abs` and `neg` of the
/// operand.
const fn vop3(op: u32, dst: u32, src: u32, abs: bool, neg: bool) -> [u32; 2] {
    [
        0x35 << 26 | (0x180 + op) << 16 | (abs as u32) << 8 | dst,
        src | (neg as u32) << 29,
    ]
}

/// One conversion: the words that leave its result in v0.
#[derive(Clone, Copy)]
enum Form {
    /// Of v[1:2], set from literals.
    Vector(u64),
    /// Of s[2:3], set from literals.
    Scalar(u64),
    /// Of v[1:2] with the operand's absolute value taken, negated, or both.
    Modified(u64, bool, bool),
    /// Of an operand code by itself: an inline constant, or a literal
    /// (which is the high dword).
    Operand(u32, Option<u32>),
}

fn words(form: Form) -> Vec<u32> {
    let pair = |x: u64| [x as u32, (x >> 32) as u32];
    match form {
        Form::Vector(x) | Form::Modified(x, ..) => {
            let [lo, hi] = pair(x);
            let mut w = vec![vop1(1, 1, LITERAL), lo, vop1(1, 2, LITERAL), hi];
            match form {
                Form::Modified(_, abs, neg) => w.extend(vop3(CVT, 0, V1, abs, neg)),
                _ => w.push(vop1(CVT, 0, V1)),
            }
            w
        }
        Form::Scalar(x) => {
            let [lo, hi] = pair(x);
            vec![
                s_mov(2, LITERAL),
                lo,
                s_mov(3, LITERAL),
                hi,
                vop1(CVT, 0, 2),
            ]
        }
        Form::Operand(code, literal) => {
            let mut w = vec![vop1(CVT, 0, code)];
            w.extend(literal);
            w
        }
    }
}

/// What the translation stores for each of `forms`, in order: a one-thread
/// compute program that runs each and stores v0 to its own dword of the raw
/// unordered view of the table at user data 4. `None` where the stored
/// value is not made from constants alone.
fn converted(forms: &[Form]) -> Vec<Option<u32>> {
    assert!(forms.len() <= 1024);
    let mut code = vec![
        s_mov(5, 128), // s[4:5]: the table's address
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
    ];
    for (i, &form) in forms.iter().enumerate() {
        code.extend(words(form));
        // buffer_store_dword v0, off, s[8:11], 0 offset:4 * i
        code.extend([0xE070_0000 | (4 * i as u32), 0x8002_0000]);
    }
    code.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 1,
        }],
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
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (p, st) = range::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = st.unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac: Default::default(),
        view_marks: false,
    })
    .unwrap();
    assert_eq!(lowered.stored_constants.len(), forms.len());
    lowered.stored_constants
}

/// The 32-bit float nearest to `x` (ties to even), as bits: the CPU's own
/// conversion, and for a NaN its sign and the top of its payload, quiet.
fn nearest(x: u64) -> u32 {
    let f = f64::from_bits(x);
    if f.is_nan() {
        let sign = ((x >> 63) as u32) << 31;
        return sign | 0x7FC0_0000 | (x >> 29) as u32 & 0x007F_FFFF;
    }
    (f as f32).to_bits()
}

fn check(values: &[u64], form: impl Fn(u64) -> Form, want: impl Fn(u64) -> u32) {
    for chunk in values.chunks(256) {
        let forms: Vec<Form> = chunk.iter().map(|&x| form(x)).collect();
        for (&x, got) in chunk.iter().zip(converted(&forms)) {
            let want = want(x);
            assert_eq!(
                got,
                Some(want),
                "v_cvt_f32_f64({x:#018x} = {:e}): want {want:#010x}",
                f64::from_bits(x),
            );
        }
    }
}

/// The values the fork's GPU test has, and the ends of every range the
/// lowering tells apart.
fn edges() -> Vec<u64> {
    let mut v: Vec<u64> = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.5,
        -123_456.75,
        f64::from(f32::MAX),
        f64::from(f32::MAX) * 1.000_001,
        -f64::from(f32::MAX) * 1.000_001,
        1e300,
        f64::from(f32::MIN_POSITIVE),
        f64::from(f32::MIN_POSITIVE) * 0.5,
        f64::from(f32::MIN_POSITIVE) * 0.75,
        f64::from(f32::from_bits(0x007F_FFFF)),
        f64::from(f32::from_bits(1)),
        1e-200,
        -1e-200,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ]
    .iter()
    .map(|x: &f64| x.to_bits())
    .collect();
    v.extend([
        0x3FF0_0000_1000_0000, // 1 + half a step: to even, 1
        0x3FF0_0000_3000_0000, // 1 + a step and a half: to even, 1 + 2 steps
        0x3FF0_0000_1000_0001, // just over half a step: up
        0x3FF0_0000_0FFF_FFFF, // just under: down
        0x47EF_FFFF_F000_0000, // the largest float + half a step: infinity
        0x47EF_FFFF_EFFF_FFFF, // just under: the largest float
        0x380F_FFFF_F000_0000, // the largest subnormal + half a step: the least normal
        0x3690_0000_0000_0000, // half the least subnormal: to even, 0
        0x3690_0000_0000_0001, // just over: the least subnormal
        0xB690_0000_0000_0001,
        0x368F_FFFF_FFFF_FFFF, // just under: 0
        0x36A8_0000_0000_0000, // a subnormal and a half: to even, 2
        0x0000_0000_0000_0001, // the least 64-bit subnormal
        0x000F_FFFF_FFFF_FFFF,
        0x7FF8_0000_0000_0000, // NaNs: quiet, signalling, with a sign, payloads
        0x7FF0_0000_0000_0001,
        0xFFF0_0000_2000_0000,
        0xFFF4_5678_9ABC_DEF0,
        0x7FFF_FFFF_FFFF_FFFF,
    ]);
    v
}

/// Reproducible values: `n` from each of the lowering's exponent ranges,
/// with fractions that are random, ties, and next to ties.
fn spread(n: usize) -> Vec<u64> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Exponents: all, and around 32-bit subnormals, 1, the largest float,
    // 64-bit subnormals, infinity.
    let ranges = [
        (0u64, 2047u64),
        (870, 900),
        (1020, 1026),
        (1146, 1153),
        (0, 2),
        (2045, 2047),
    ];
    let mut out = Vec::new();
    for (low, high) in ranges {
        for i in 0..n {
            let r = next();
            let exponent = low + (r >> 52) % (high - low + 1);
            let mut fraction = next() & 0x000F_FFFF_FFFF_FFFF;
            match i % 4 {
                // A tie of the normal range, and its neighbours.
                1 => fraction = fraction & !0x1FFF_FFFF | 0x1000_0000,
                2 => fraction = (fraction & !0x1FFF_FFFF | 0x1000_0000) + (r & 2) - 1,
                // Few bits set: ties of the subnormal range.
                3 => fraction &= next() & next(),
                _ => {}
            }
            out.push(r & 1 << 63 | exponent << 52 | fraction);
        }
    }
    out
}

#[test]
fn v_cvt_f32_f64_gives_the_nearest_float_in_integer_steps() {
    let edges = edges();
    check(&edges, Form::Vector, nearest);
    check(&edges, Form::Scalar, nearest);
    check(&spread(2048), Form::Vector, nearest);
}

#[test]
fn v_cvt_f32_f64_takes_the_absolute_value_then_the_negative() {
    let mut values = edges();
    values.extend(spread(64));
    const SIGN: u64 = 1 << 63;
    check(
        &values,
        |x| Form::Modified(x, true, false),
        |x| nearest(x & !SIGN),
    );
    check(
        &values,
        |x| Form::Modified(x, false, true),
        |x| nearest(x ^ SIGN),
    );
    check(
        &values,
        |x| Form::Modified(x, true, true),
        |x| nearest(x | SIGN),
    );
    check(&values, |x| Form::Modified(x, false, false), nearest);
}

#[test]
fn v_cvt_f32_f64_reads_inline_constants_and_a_literal_as_the_high_dword() {
    let inline = [
        (128, 0.0f32),
        (240, 0.5),
        (241, -0.5),
        (242, 1.0),
        (243, -1.0),
        (244, 2.0),
        (245, -2.0),
        (246, 4.0),
        (247, -4.0),
        (248, (1.0 / std::f64::consts::TAU) as f32),
    ];
    let mut forms: Vec<Form> = inline
        .iter()
        .map(|&(c, _)| Form::Operand(c, None))
        .collect();
    let mut want: Vec<u32> = inline.iter().map(|&(_, f)| f.to_bits()).collect();
    for x in [100.0f64, -0.375, 65_536.0] {
        assert_eq!(x.to_bits() as u32, 0);
        forms.push(Form::Operand(LITERAL, Some((x.to_bits() >> 32) as u32)));
        want.push((x as f32).to_bits());
    }
    // An inline integer is the operand's 64 bits as they are.
    for (code, x) in [(129, 1), (192, 64), (193, -1i64)] {
        forms.push(Form::Operand(code, None));
        want.push(nearest(x as u64));
    }
    let got = converted(&forms);
    for (i, (got, want)) in got.into_iter().zip(want).enumerate() {
        assert_eq!(got, Some(want), "operand {i}");
    }
}

/// The count of a wave's lanes in a mask, as the console compiler makes it
/// in 64-bit floats: the sum over the wave of `high` (with a low dword of
/// 0; 1.0 is `0x3FF0_0000`) in the lanes of thread ids above 29 and 0.0 in
/// the others, by DPP moves, `v_permlanex16_b32`, `v_readlane_b32` and
/// `v_add_f64`, its two dwords copied before EXEC is restored; then
/// converted and stored by every lane (34.0 on the console's wave64).
fn count_of_lanes(high: u32) -> Vec<u32> {
    const fn sop1(sdst: u32, op: u32, src: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | src
    }
    const fn vop3(op: u32, dst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [0xD400_0000 | op << 16 | dst, src0 | src1 << 9 | src2 << 18]
    }
    const fn v(reg: u32) -> u32 {
        256 + reg
    }
    const K0: u32 = 128;
    const DPP8: u32 = 0xE9;
    const DPP16: u32 = 0xFA;
    const VCC: u32 = 106;
    let add = vop3(0x164, 2, v(4), v(2), 0); // v_add_f64 v[2:3], v[4:5], v[2:3]
    let mut w = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7D82_009D, // v_cmp_lt_u32 vcc, 29, v0
        vop1(1, 19, K0),
        vop1(1, 20, LITERAL),
        high,
        sop1(6, 0x25, 193), // s_or_saveexec_b64 s[6:7], -1
        vop1(1, 2, K0),
        vop1(1, 3, K0),
        0x8788_066A, // s_and_b64 s[8:9], vcc, s[6:7]
    ];
    assert_eq!(w[13] & 0xFF, VCC);
    w.extend(vop3(0x101, 2, v(2), v(19), 8)); // v_cndmask_b32 v2, v2, v19, s[8:9]
    w.extend(vop3(0x101, 3, v(3), v(20), 8));
    // Pairs, fours and eights of lanes by DPP8, then the two eights of a
    // row by its mirror image.
    for lanes in [
        [1, 0, 3, 2, 5, 4, 7, 6],
        [2, 2, 0, 0, 6, 6, 4, 4],
        [4, 4, 4, 4, 0, 0, 0, 0],
    ] {
        let sel = (0..8).fold(0, |s, i| s | lanes[i] << (3 * i));
        w.extend([
            vop1(1, 4, DPP8),
            sel << 8 | 2,
            vop1(1, 5, DPP8),
            sel << 8 | 3,
        ]);
        w.extend(add);
    }
    let mirror = 0xFF00_0000 | 1 << 19 | 0x140 << 8;
    w.extend([vop1(1, 4, DPP16), mirror | 2, vop1(1, 5, DPP16), mirror | 3]);
    w.extend(add);
    // The two rows of a half, then the two halves.
    w.extend(vop3(0x378, 4, v(2), K0, K0)); // v_permlanex16_b32 v4, v2, 0, 0
    w.extend(vop3(0x378, 5, v(3), K0, K0));
    w.extend(add);
    w.extend(vop3(0x360, 8, v(2), K0 + 32, 0)); // v_readlane_b32 s8, v2, 32
    w.extend(vop3(0x360, 9, v(3), K0 + 32, 0));
    w.extend(vop3(0x164, 2, 8, v(2), 0)); // v_add_f64 v[2:3], s[8:9], v[2:3]
    w.extend(vop3(0x360, 8, v(2), K0, 0)); // v_readlane_b32 s8, v2, 0
    w.extend(vop3(0x360, 9, v(3), K0, 0));
    w.extend([
        sop1(12, 0x03, 8),  // s_mov_b32 s12, s8
        sop1(13, 0x03, 9),  // s_mov_b32 s13, s9
        sop1(126, 0x04, 6), // s_mov_b64 exec, s[6:7]
        vop1(CVT, 1, 12),   // v_cvt_f32_f64 v1, s[12:13]
        0xE070_1000,
        0x800A_0110, // buffer_store_dword v1, v16, s[40:43], 0 offen
        S_ENDPGM,
    ]);
    w
}

/// `words` as a wave64 compute program of one row of 64 threads (s0: the
/// address of a table with a raw unordered view at dword 16), lowered for a
/// host of 32-lane waves (`host_wave32`) or of 64, with half-local reads
/// (`local`) or without.
fn lowered_wave64(
    words: &[u32],
    host_wave32: bool,
    local: bool,
) -> Result<lower::Lowered, crate::ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [64, 1, 1],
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
        halves_local: lower::HalvesLocal {
            reads: local,
            lds: false,
        },
        mac: Default::default(),
        host_wave32,
    })
}

/// The hand-encoded words are the instructions their comments name.
#[test]
fn the_count_of_lanes_is_the_expansion_its_comments_say() {
    let code: Vec<u8> = count_of_lanes(0x3FF0_0000)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let all = gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| i.text(true))
        .collect::<Vec<_>>()
        .join("\n");
    for want in [
        "v_cmp_lt_u32 vcc, 29, v0",
        "v_mov_b32 v19, 0",
        "v_mov_b32 v20, lit(0x3ff00000)",
        "s_or_saveexec_b64 s[6:7], -1",
        "s_and_b64 s[8:9], vcc, s[6:7]",
        "v_cndmask_b32 v2, v2, v19, s[8:9]",
        "v_cndmask_b32 v3, v3, v20, s[8:9]",
        "v_mov_b32 v4, v2 dpp8:[1,0,3,2,5,4,7,6]",
        "v_mov_b32 v5, v3 dpp8:[2,2,0,0,6,6,4,4]",
        "v_mov_b32 v4, v2 dpp8:[4,4,4,4,0,0,0,0]",
        "v_mov_b32 v5, v3 row_mirror bound_ctrl:1",
        "v_add_f64 v[2:3], v[4:5], v[2:3]",
        "v_permlanex16_b32 v5, v3, 0, 0",
        "v_readlane_b32 s9, v3, 32",
        "v_add_f64 v[2:3], s[8:9], v[2:3]",
        "v_readlane_b32 s8, v2, 0",
        "s_mov_b32 s12, s8",
        "s_mov_b32 s13, s9",
        "s_mov_b64 exec, s[6:7]",
        "v_cvt_f32_f64 v1, s[12:13]",
        "buffer_store_dword v1, v16, s[40:43], 0 offen",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
}

/// The count translates, as a wave operation and not from constants; on a
/// host of 32-lane waves as the 32-bit wave sums do: the halves' counts
/// added by the Mac port's hand-over or this line's exchange, refused where
/// neither answers (the walk on, no exchange), in waves of 32 with
/// half-local reads.
#[test]
fn a_whole_wave_sum_of_the_64_bit_float_one_translates() {
    let words = count_of_lanes(0x3FF0_0000);
    let whole = lowered_wave64(&words, false, false).expect("one wave64");
    assert!(whole.wave_ops);
    assert_eq!(whole.wave_size, Some(64));
    assert_eq!(whole.stored_constants, [None]);
    let halves = |reads, mac| translated(&words, 64, true, reads, mac);
    let across = halves(false, Mac::default()).expect("handed over");
    assert!(across.port_exchange && across.exchanges == 0);
    assert_eq!(across.wave_size, Some(32));
    let exchanged = halves(false, exchange()).expect("exchanged");
    assert!(!exchanged.port_exchange && exchanged.exchanges == 1);
    let walk = Mac {
        walk: true,
        ..Mac::default()
    };
    let refused = halves(false, walk).map(drop).unwrap_err();
    assert!(
        refused
            .to_string()
            .contains("a wave reduction over both 32-lane halves"),
        "{refused}"
    );
    let local = halves(true, Mac::default()).expect("in halves");
    assert!(local.wave_ops && local.exchanges == 0 && !local.port_exchange);
    assert_eq!(local.wave_size, Some(32));
    assert!(exchanged.barriers > local.barriers);
    // A group one host wave holds needs neither.
    let one = translated(&words, 32, true, false, Mac::default()).expect("one host wave");
    assert!(one.exchanges == 0 && !one.port_exchange);
}

/// The count of lanes 30 to 63 is refused once the high word of the mask
/// that chooses them is another (of lanes 30 and 31 alone then), before both
/// selects or between them. A mask given back to EXEC a word at a time is
/// the mask still.
#[test]
fn a_whole_wave_count_needs_both_words_of_its_mask() {
    let count = count_of_lanes(0x3FF0_0000);
    let and = count.iter().position(|&w| w == 0x8788_066A).unwrap();
    for after in [1, 3] {
        let mut words = count.clone();
        words.insert(and + after, 0xBE89_0380); // s_mov_b32 s9, 0
        let why = lowered_wave64(&words, false, false).map(drop).unwrap_err();
        assert!(why.to_string().contains("a whole-wave section step"), "{why}");
    }
    let mut words = count;
    let restore = words.iter().position(|&w| w == 0xBEFE_0406).unwrap();
    // s_mov_b32 exec_lo, s6 and s_mov_b32 exec_hi, s7
    words.splice(restore..=restore, [0xBEFE_0306, 0xBEFF_0307]);
    assert!(lowered_wave64(&words, false, false).expect("the whole mask").wave_ops);
}

fn exchange() -> Mac {
    Mac {
        exchange: true,
        ..Mac::default()
    }
}

/// A 32-bit wave sum (the thread ids, stored at `+0`) and then the count
/// (stored at `+4`), both where every lane runs.
fn sum_and_count() -> Vec<u32> {
    let mut w = wave_sum();
    assert_eq!(w.pop(), Some(S_ENDPGM));
    let count = count_of_lanes(0x3FF0_0000);
    // After the count's prologue; its store at `+4`.
    let at = count.iter().position(|&x| x == 0x7D82_009D).unwrap();
    w.extend(
        count[at..]
            .iter()
            .map(|&x| if x == 0xE070_1000 { 0xE070_1004 } else { x }),
    );
    w
}

/// A count and a 32-bit sum in one block are taken alike: both exchanged,
/// both handed over, or both their half's own, never a wave's sum over a
/// half's count.
#[test]
fn a_count_and_a_32_bit_sum_are_taken_across_the_halves_alike() {
    let words = sum_and_count();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let all: Vec<String> = gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| i.text(true))
        .collect();
    let stores: Vec<&String> = all
        .iter()
        .filter(|t| t.starts_with("buffer_store"))
        .collect();
    assert_eq!(
        stores,
        [
            "buffer_store_dword v3, v16, s[40:43], 0 offen",
            "buffer_store_dword v1, v16, s[40:43], 0 offen offset:4"
        ],
        "{all:#?}"
    );
    let halves = |reads, mac| translated(&words, 64, true, reads, mac);
    let exchanged = halves(false, exchange()).expect("exchanged");
    assert!(!exchanged.port_exchange && exchanged.exchanges == 2);
    assert_eq!(
        halves(true, exchange()).expect("exchanged").dxil,
        exchanged.dxil
    );
    let across = halves(false, Mac::default()).expect("handed over");
    assert!(across.port_exchange && across.exchanges == 0);
    let local = halves(true, Mac::default()).expect("half-local");
    assert!(!local.port_exchange && local.exchanges == 0);
}

/// The count inside an `if` over the lanes from 30 on, whose whole-wave
/// code runs in every lane (`s_or_saveexec_b64 s, -1`); its summand's
/// dwords set before the `if`. Each lane inside stores 34.0, the others
/// nothing. No block every lane runs holds the count.
fn count_in_an_if() -> Vec<u32> {
    let count = count_of_lanes(0x3FF0_0000);
    // `v_cmp_lt_u32 vcc, 29, v0`, then v19 and v20 (the summand).
    let at = count.iter().position(|&x| x == 0x7D82_009D).unwrap();
    let mut w = count[..at].to_vec();
    w.extend(&count[at + 1..at + 4]);
    let mut body = vec![count[at]];
    body.extend(&count[at + 4..count.len() - 1]);
    w.extend([
        0xBE82_047E,                     // s_mov_b64 s[2:3], exec
        0x7DA2_009D,                     // v_cmpx_lt_u32 exec, 29, v0
        0xBF88_0000 | body.len() as u32, // s_cbranch_execz over the body
    ]);
    w.extend(body);
    w.extend([0xBEFE_0402, S_ENDPGM]); // s_mov_b64 exec, s[2:3]
    w
}

/// No block every lane runs holds the count in an `if`, so without the walk
/// it is refused, or each half's own; the walk opens the `if` (its
/// whole-wave code run in every lane, `Mac::whole_wave`) and the count is
/// exchanged there.
#[test]
fn a_count_in_an_if_is_exchanged_where_the_walk_opens_it() {
    let words = count_in_an_if();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let all: Vec<String> = gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| i.text(true))
        .collect();
    let skip = all
        .iter()
        .position(|t| t.starts_with("s_cbranch_execz"))
        .unwrap();
    assert_eq!(all[skip - 1], "v_cmpx_lt_u32 exec, 29, v0");
    assert_eq!(all[skip - 3], "v_mov_b32 v20, lit(0x3ff00000)");
    assert_eq!(all[skip + 1], "v_cmp_lt_u32 vcc, 29, v0");
    let end = all
        .iter()
        .position(|t| t == "s_mov_b64 exec, s[2:3]")
        .unwrap();
    assert_eq!(
        all[end - 1],
        "buffer_store_dword v1, v16, s[40:43], 0 offen"
    );
    assert!(
        all[skip].ends_with(&format!("{:04X}", 4 * (words.len() - 2))),
        "{all:#?}"
    );
    let halves = |reads, mac| translated(&words, 64, true, reads, mac);
    let walking = |whole_wave| Mac {
        walk: true,
        whole_wave,
        ..exchange()
    };
    let walked = halves(false, walking(true)).expect("walked");
    assert_eq!(walked.exchanges, 1);
    assert_eq!(
        halves(true, walking(true)).expect("walked").dxil,
        walked.dxil
    );
    assert!(halves(false, walking(false)).is_err());
    let local = halves(true, walking(false)).expect("half-local");
    assert!(local.exchanges == 0 && !local.port_exchange);
}

#[cfg(windows)]
mod gpu {
    use super::super::walk_tests::gpu::run;
    use super::*;

    /// 34.0, 64.0, 2.0 and 32.0 as 32-bit floats.
    const K34: u32 = 0x4208_0000;
    const K64: u32 = 0x4280_0000;
    const K2: u32 = 0x4000_0000;
    const K32: u32 = 0x4200_0000;

    /// The count is the console's in both halves on every hardware
    /// adapter: 34 lanes above 29 in the first wave and 64 in a second,
    /// stored by every lane; by this line's exchange and by the Mac port's
    /// hand-over. With half-local reads alone (the control) each half
    /// counts its own: 2 and 32. In an `if` the walk opens, the lanes
    /// inside store 34.0 and the others nothing.
    #[test]
    fn the_count_is_the_consoles_in_both_halves_on_every_gpu() {
        let words = count_of_lanes(0x3FF0_0000);
        let two: Vec<u32> = [[K34; 64], [K64; 64]].concat();
        let mut failed = Vec::new();
        for (what, mac) in [("exchange", exchange()), ("hand-over", Mac::default())] {
            for (threads, want) in [(64, &[K34; 64][..]), (128, &two[..])] {
                let l = translated(&words, threads, true, false, mac).expect(what);
                failed.extend(run(&format!("{what}, {threads}"), l, threads, want));
            }
        }
        let local = translated(&words, 64, true, true, Mac::default()).expect("half-local");
        let own: Vec<u32> = [[K2; 32], [K32; 32]].concat();
        failed.extend(run("half-local", local, 64, &own));
        let walking = Mac {
            walk: true,
            whole_wave: true,
            ..exchange()
        };
        let walked = translated(&count_in_an_if(), 64, true, false, walking).expect("walked");
        let inside: Vec<u32> = (0..64).map(|l| if l < 30 { 0 } else { K34 }).collect();
        failed.extend(run("if", walked, 64, &inside));
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }
}

/// The summand set under EXEC, over an older value: 1.0 in every lane of a
/// mask made under the same EXEC, so counted; with EXEC given back before
/// the mask is made, the mask may have lanes with the older value: refused.
#[test]
fn a_summand_set_in_the_masks_lanes_only_is_counted() {
    let count = count_of_lanes(0x3FF0_0000);
    let at = count.iter().position(|&x| x == 0x7D82_009D).unwrap();
    let program = |given_back: bool| {
        let mut w = count[..at].to_vec();
        w.extend([vop1(1, 19, 128), vop1(1, 20, 128)]); // both 0
        w.extend([0xBE82_047E, 0x7DA2_009D]); // s_mov_b64 s[2:3], exec; v_cmpx_lt_u32 exec, 29, v0
        w.extend(&count[at + 1..at + 4]);
        if given_back {
            w.push(0xBEFE_0402); // s_mov_b64 exec, s[2:3]
        }
        w.push(count[at]);
        w.extend(&count[at + 4..]);
        w
    };
    assert!(lowered_wave64(&program(false), false, false).expect("counted").wave_ops);
    let why = lowered_wave64(&program(true), false, false).map(drop).unwrap_err().to_string();
    assert!(why.contains("other than of the constant 1.0"), "{why}");
}

/// Any other summand would need 64-bit float additions, which the host
/// does not have: refused, by name.
#[test]
fn a_whole_wave_sum_of_other_64_bit_floats_is_refused() {
    for high in [0x3FF8_0000, 0x4000_0000, 0xBFF0_0000, 0] {
        let why = lowered_wave64(&count_of_lanes(high), false, false)
            .map(drop)
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("a whole-wave sum of 64-bit floats other than of the constant 1.0"),
            "{high:#x}: {why}"
        );
    }
}

/// A count's high dword as a 64-bit float, in the integer steps the
/// translation emits: every count a wave can have and beyond, as far as
/// the low dword stays 0.
#[test]
fn a_count_becomes_a_64_bit_float_in_integer_steps() {
    let counts = (0..=4096u32)
        .chain((12..21).flat_map(|b| [(1 << b) - 1, 1 << b, (1 << b) + 1]))
        .chain([(1 << 21) - 1]);
    for n in counts {
        let mut m = Module::default();
        let block = m.new_block();
        let k = m.i32(n);
        let high = lower::count_f64_high(&mut m, block, k);
        let want = f64::from(n).to_bits();
        assert_eq!(want as u32, 0, "{n}");
        assert_eq!(m.constant_value(high), Some((want >> 32) as u32), "{n}");
    }
}
