//! Tests of the lowering (`super`). In a file of their own so that
//! `lower.rs` stays under the asset policy's file size limit (512 KiB).

use super::{
    Lowered, Numeric, Parts, barycentric_signature, buffer_format, code_table_start, half_shift,
    lower, packed_half,
};
use crate::emit::LdsBarriers;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// A program's constant table starts after its instructions, unless a
/// load at a fixed offset reads below that.
#[test]
fn the_code_table_starts_after_the_instructions() {
    // s_nop 0, s_endpgm, then 1,000 dwords of constants.
    let mut words = vec![0xBF80_0000, S_ENDPGM];
    words.extend(0..1000u32);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).unwrap();
    let at = |offset: u32, dynamic: bool| resource::Address {
        param: resource::CODE,
        offset,
        dynamic: dynamic.then_some(ir::Value(0)),
    };
    let (computed, fixed_after, fixed_inside) = (at(0, true), at(12, false), at(4, false));
    // A load at a computed offset from the code's start: the table is
    // the constants only, not the whole program.
    assert_eq!(code_table_start(&p, &[&computed], 0), 8);
    assert_eq!(code_table_start(&p, &[&computed, &fixed_after], 0), 8);
    // A load at a fixed offset inside the instructions keeps the start.
    assert_eq!(code_table_start(&p, &[&computed, &fixed_inside], 0), 0);
    // Loads past the instructions only: from the lowest of them.
    assert_eq!(code_table_start(&p, &[&fixed_after], 12), 12);
}

#[test]
fn direct_barycentric_modes_match_dxil_semantics() {
    use crate::io::Barycentric::*;

    assert_eq!(barycentric_signature(PerspectiveSample), Some((0, 6)));
    assert_eq!(barycentric_signature(PerspectiveCenter), Some((0, 2)));
    assert_eq!(barycentric_signature(PerspectiveCentroid), Some((0, 3)));
    assert_eq!(barycentric_signature(LinearSample), Some((1, 7)));
    assert_eq!(barycentric_signature(LinearCenter), Some((1, 4)));
    assert_eq!(barycentric_signature(LinearCentroid), Some((1, 5)));
    assert_eq!(barycentric_signature(PerspectivePullModel), None);
}

/// Whether a synthetic compute program translates with these input registers.
fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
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
    .map(|_| ())
}

/// Lowers a compute program with the root parameters `layout` (in user
/// SGPRs from s0 on) and the used resources `used`.
fn lower_with(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Result<Lowered, crate::ShaderError> {
    lower_wave(words, layout, used, false)
}

/// [`lower_with`] in wave64 if `wave64`.
fn lower_wave(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
) -> Result<Lowered, crate::ShaderError> {
    lower_mac(words, layout, used, wave64, Default::default())
}

/// [`lower_wave`] with the Mac line's switches `mac`.
fn lower_mac(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
    mac: super::Mac,
) -> Result<Lowered, crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            // The layout's user SGPRs (at least two), 512 bytes of LDS.
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, wave64, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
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
        mac,
        view_marks: false,
    })
}

/// Root parameter `slot` in user SGPRs from `user_data` on.
fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

/// Lowers a one-thread compute program that copies four root constants
/// (s0..s3) into v1..v4, runs `body`, and stores v0 to a raw buffer from a
/// descriptor table, so the vector instructions in `body` have an effect.
fn lower_valu(body: &[u32]) -> Result<Lowered, crate::ShaderError> {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    // v_mov_b32 v1..v4, s0..s3
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        S_ENDPGM,
    ]);
    let constants = RootParam {
        sgprs: 4,
        ..root(RootType::Constants, 0, 0)
    };
    let buffer = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    lower_with(
        &words,
        vec![constants, root(RootType::Table, 4, 1)],
        vec![buffer],
    )
}

fn lowers_valu(body: &[u32]) -> Result<(), crate::ShaderError> {
    lower_valu(body).map(|_| ())
}

#[test]
fn vop3_conversion_modifiers_affect_the_lowering() {
    for (op, first, second, modifier) in [
        (0x0Au32, 1 << 15, 0, "clamp"),
        (0x0B, 1 << 8, 0, "abs"),
        (0x0B, 0, 1 << 29, "neg"),
    ] {
        let vop1 = lower_valu(&[0x7E00_0000 | op << 9 | 0x101])
            .unwrap()
            .dxil;
        let vop3 = |first: u32, second: u32| {
            lower_valu(&[
                0xD400_0000 | (0x180 + op) << 16 | first,
                0x101 | second,
            ])
            .unwrap()
            .dxil
        };
        assert_eq!(vop1, vop3(0, 0), "VOP1/VOP3 control for op {op:#x}");
        assert_ne!(
            vop1,
            vop3(first, second),
            "VOP3 {modifier} was dropped for op {op:#x}"
        );
    }
}

#[test]
fn vop3_accumulator_modifiers_affect_the_lowering() {
    // v_fmac_f32, v_mac_f32, v_mac_legacy_f32 and v_fmac_f16 v0, v1, v2 in
    // VOP3: abs[2] and neg[2] name the accumulator v0.
    for op in [0x12Bu32, 0x11F, 0x106, 0x136] {
        let word0 = 0xD400_0000 | op << 16;
        let srcs = 0x0002_0501; // v1, v2
        let plain = lower_valu(&[word0, srcs]).unwrap().dxil;
        let abs = lower_valu(&[word0 | 4 << 8, srcs]).unwrap().dxil;
        let neg = lower_valu(&[word0, srcs | 4 << 29]).unwrap().dxil;
        assert_ne!(plain, abs, "abs[2] was dropped for op {op:#x}");
        assert_ne!(plain, neg, "neg[2] was dropped for op {op:#x}");
        assert_ne!(abs, neg, "op {op:#x}");
    }
}

/// The half-precision dot products translate, each modifier makes another
/// program, and forms whose meaning is not known are refused.
#[test]
fn half_precision_dot_products_lower() {
    // v_dot2c_f32_f16 v0, v1, v2, adding to v0 = v3.
    let dot2c = |op: &[u32]| lower_valu(&[&[0x7E00_0303], op].concat());
    let l = dot2c(&[0x0400_0501]).unwrap();
    assert_eq!(l.f16_calls[1], 2, "two multiply-adds");
    // A literal (both halves are its own) is read, an inline constant not.
    assert!(dot2c(&[0x0400_04FF, 0x3C00_4000]).is_ok());
    assert!(dot2c(&[0x0400_04F2]).is_err());
    // DPP reads src0 from another lane; its neg is refused.
    assert!(dot2c(&[0x0400_04FA, 0xFF00_B101]).is_ok());
    assert!(dot2c(&[0x0400_04FA, 0xFF10_B101]).is_err());

    // v_dot2_f32_f16 v0, v1, v2, v3 with op_sel_hi as assemblers write it.
    let dot2 = |first: u32, second: u32| lower_valu(&[0xCC13_4000 ^ first, 0x1C0E_0501 ^ second]);
    let plain = dot2(0, 0).unwrap();
    assert_eq!(plain.f16_calls[1], 2, "two multiply-adds");
    let mut seen = vec![plain.dxil];
    for (first, second, what) in [
        (1 << 11, 0, "op_sel[0]"),
        (1 << 12, 0, "op_sel[1]"),
        (0, 1 << 27, "op_sel_hi[0]"),
        (0, 1 << 28, "op_sel_hi[1]"),
        (0, 1 << 29, "neg_lo[0]"),
        (0, 1 << 30, "neg_lo[1]"),
        (0, 1 << 31, "neg_lo[2]"),
        (1 << 8, 0, "neg_hi[0]"),
        (1 << 9, 0, "neg_hi[1]"),
        (1 << 15, 0, "clamp"),
    ] {
        let made = dot2(first, second).unwrap().dxil;
        assert!(!seen.contains(&made), "{what} was dropped");
        seen.push(made);
    }
    assert!(dot2(1 << 10, 0).is_err(), "neg_hi[2]");
    assert!(dot2(1 << 13, 0).is_err(), "op_sel[2]");
}

#[test]
fn inline_floats_on_16_bit_integer_operands_are_their_f32_bits() {
    let dxil = |body: &[u32]| lower_valu(body).unwrap().dxil;
    // 248 is 1/(2pi): f32 0x3E22_F983, f16 0x3118. 16-bit integer sources
    // read the f32 bits (op_sel: their high half), as packed ones do.
    let inv_2pi = 0x3E22_F983;
    for op in [
        0x303u32, 0x304, 0x305, 0x307, 0x308, 0x309, 0x30A, 0x30B, 0x30C, 0x314,
    ] {
        for opsel in [0, 0x800] {
            let word0 = 0xD400_0000 | op << 16 | opsel;
            // op v0, 248, v1 against op v0, literal, v1.
            assert_eq!(
                dxil(&[word0, 0x0002_02F8]),
                dxil(&[word0, 0x0002_02FF, inv_2pi]),
                "op {op:#x} op_sel {opsel:#x}"
            );
        }
    }
    // v_cvt_f16_u16 and v_cvt_f16_i16 v0, 248.
    for word in [0x7E00_A0F8u32, 0x7E00_A2F8] {
        assert_eq!(dxil(&[word]), dxil(&[word | 0x07, inv_2pi]), "{word:#x}");
    }
    // v_cmp_eq_u16 vcc, 248, v1, then v_cndmask_b32 v0, 0, 1, vcc.
    let select = [0xD501_0000, 0x01A9_0280];
    assert_eq!(
        dxil(&[0x7D54_02F8, select[0], select[1]]),
        dxil(&[0x7D54_02FF, inv_2pi, select[0], select[1]]),
    );
    // f16 sources keep the f16 value: v_add_f16 v0, 248, v1, and
    // v_pack_b32_f16 v0, v1, 1.0.
    assert_eq!(dxil(&[0x6400_02F8]), dxil(&[0x6400_02FF, 0x3118]));
    assert_eq!(
        dxil(&[0xD711_0000, 0x0001_E501]),
        dxil(&[0xD711_0000, 0x0001_FF01, 0x3C00]),
    );
}

#[test]
fn the_24_bit_multiplies_lower_both_halves() {
    // VOP2 `op v0, v1, v2`: v_mul_i32_i24 and v_mul_u32_u24 (the low
    // dword) and v_mul_hi_i32_i24 and v_mul_hi_u32_u24 (the high one).
    for op in [0x09u32, 0x0A, 0x0B, 0x0C] {
        let word = op << 25 | 2 << 9 | 0x101;
        lowers_valu(&[word]).unwrap_or_else(|e| panic!("VOP2 {op:#x}: {e}"));
    }
}

#[test]
fn sums_of_absolute_differences_lower() {
    // VOP3 `op v0, v1, v2, v3`: v_sad_u8, v_sad_hi_u8, v_sad_u16,
    // v_sad_u32 and v_msad_u8.
    for op in [0x15Au32, 0x15B, 0x15C, 0x15D, 0x171] {
        let words = [0xD400_0000 | op << 16, 0x101 | 0x102 << 9 | 0x103 << 18];
        lowers_valu(&words).unwrap_or_else(|e| panic!("VOP3 {op:#x}: {e}"));
    }
}

#[test]
fn buffer_cache_invalidations_lower_as_no_ops() {
    // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
    // host to invalidate its cached view of a buffer.
    assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
    assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
}

/// A full typed store to element `s0` through the table at `s1`, with
/// `soffset` in the MUBUF instruction's scalar-source field.
fn typed_store_words(soffset: u8) -> Vec<u32> {
    let mut words = vec![
        0xBE84_0301, // s_mov_b32 s4, s1
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x7E00_0200, // v_mov_b32 v0, s0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    words.extend((1..=4).map(|v| 0x7E00_0000 | (v as u32) << 17 | 0x01 << 9 | 0x80));
    words.extend([
        0xE01C_2000,
        0x8002_0100 | (soffset as u32) << 24, // buffer_store_format_xyzw v[1:4], v0, s[8:11], 0 idxen
        S_ENDPGM,
    ]);
    words
}

#[test]
fn typed_stores_refuse_register_and_immediate_soffsets() {
    let layout = || vec![root(RootType::Constants, 0, 0), root(RootType::Table, 1, 1)];
    // RGBA32 and RGB32 use the same full-store MUBUF form. The mark width
    // comes from the host's stride table; the used-resource stride here
    // keeps both descriptor layouts in the regression matrix.
    for (format, stride) in [("RGBA32", 16), ("RGB32", 12)] {
        let used = || {
            vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride,
                dwords: 4,
                user_data: 1,
                slot: 1,
            }]
        };
        // A register and an inline constant both make an instruction-valued
        // offset. Neither may be silently dropped until offsets can fold into
        // the typed element index. Inline zero is the accepted no-offset form.
        for (source, soffset) in [("register", 6), ("immediate", 132)] {
            let Err(crate::ShaderError::Unsupported { what, .. }) =
                lower_with(&typed_store_words(soffset), layout(), used())
            else {
                panic!("translated a {format} typed store with a {source} soffset");
            };
            assert_eq!(
                what, "a typed buffer store at an offset",
                "{format} {source} soffset"
            );
        }
        lower_with(&typed_store_words(128), layout(), used())
            .unwrap_or_else(|e| panic!("{format} inline zero soffset: {e}"));
    }
}

#[test]
fn a_scalar_carry_chain_reaches_the_select() {
    // The high dword of a 64-bit add or subtract, then a select on the
    // carry (borrow) the high half leaves in SCC, and a branch on it
    // (only code with an effect needs its operands).
    let add = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0x8201_8001, // s_addc_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let sub = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8080_8100, // s_sub_u32 s0, s0, 1
        0x8281_8001, // s_subb_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];

    for words in [add, sub] {
        lowers(&words, 0).unwrap();
    }
}

#[test]
fn signed_scalar_adds_give_scc_their_overflow() {
    // s_add_i32, s_sub_i32 and s_addk_i32 set SCC to their signed overflow;
    // a select on it, a carry in reading it and a branch on it all need
    // that value (only code with an effect needs its operands).
    let head = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0381, // s_mov_b32 s1, 1
    ];
    let tail = [
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let select = 0x8502_0001; // s_cselect_b32 s2, s1, s0
    let bodies: [&[u32]; 5] = [
        &[0x8102_0100, select],      // s_add_i32 s2, s0, s1
        &[0x8182_0100, select],      // s_sub_i32 s2, s0, s1
        &[0xB780_8000, select],      // s_addk_i32 s0, 0x8000
        &[0x8102_0100, 0x8202_8001], // s_add_i32 s2, s0, s1; s_addc_u32 s2, s1, 0
        &[
            0x8182_0100, // s_sub_i32 s2, s0, s1
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
        ],
    ];
    for body in bodies {
        let words: Vec<u32> = head.iter().chain(body).chain(&tail).copied().collect();
        lowers(&words, 0).unwrap_or_else(|e| panic!("{body:08x?}: {e}"));
    }
}

#[test]
fn v_cndmask_accepts_uniform_and_constant_masks() {
    // Uniform select (`s_cselect_b32`) and inline constant masks in `v_cndmask_b32`
    // (resolved in `Structured::other` or directly as constants).
    let words = [
        0xBF06_8000u32, // s_cmp_eq_u32 s0, 0
        0x8500_80C1,    // s_cselect_b32 s0, -1, 0
        0xD501_0001,
        0x0001_0080,    // v_cndmask_b32 v1, 0, 1, s0
        0xD501_0002,
        0x0201_02C1,    // v_cndmask_b32 v2, 1, v1, -1
        0xD834_0000,
        0x0000_0200,    // ds_write_b32 v0, v2
        S_ENDPGM,
    ];
    lowers(&words, 0x8001).unwrap();
}

fn perm_features(selector: u32) -> u64 {
    // Synthetic compute shader:
    // v0 is the thread ID and can supply a dynamic selector.
    // Store the result in LDS to keep the permutation live.
    let words = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (selector << 18),
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, false, 256).unwrap();

    assert!(
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_perm_b32")
    );

    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

    let io = io::raise(&p, &native).unwrap();

    let emitted = lower(&Parts {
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

    let container = crate::Container::parse(&emitted.dxil).unwrap();

    let features = container.part(crate::FourCC::SFI0).unwrap();

    u64::from_le_bytes(features.data.try_into().unwrap())
}

#[test]
fn perm_constant_selector_needs_no_int64() {
    assert_eq!(perm_features(128) & 0x8000, 0);
}

#[test]
fn perm_dynamic_selector_needs_no_int64() {
    assert_eq!(
        perm_features(256) & 0x8000,
        0,
        "dynamic v_perm_b32 must not require INT64"
    );
}

#[test]
fn a_descriptor_selected_by_scc_picks_its_heap_index() {
    // Two buffer descriptors loaded from the table at s0, one picked by
    // a root constant (s1) with s_cselect_b64 per half, and loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
        0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
        0xE030_2000,
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    // Both are structured buffers of dwords in the table's range.
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    lower_with(&words, layout(), used()).unwrap();
}

/// Tables of 2D textures at s0 and samplers at s1.
fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let range = |kind, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data,
        slot,
    };
    (
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            range(ResourceType::Srv, 0, 0),
            range(ResourceType::Sampler, 1, 1),
        ],
    )
}

#[test]
fn a_descriptor_loaded_only_for_its_size_takes_the_kind_of_its_reload() {
    // The record count of the buffer at s0 (count - 1 as an index), then
    // the same descriptor loaded again for the indexed read.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0x810C_C10A, // s_add_i32 s12, s10, -1
        0xF408_0402,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[4:5], null
        0x7E04_020C, // v_mov_b32 v2, s12
        0xE030_2000,
        0x8004_0102, // buffer_load_dword v1, v2, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    let used = vec![UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    lower_with(&words, layout, used).unwrap();
}

#[test]
fn a_waterfall_loop_that_only_sizes_takes_the_kind_of_the_sampled_one() {
    // Each lane names table entry (lane & 1) by its byte offset in v7.
    // A first waterfall loop only reads the width bits of the entry
    // (`v_alignbit_b32`), a second one samples it; the width goes to the
    // buffer at dword 16 of the table.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0203,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x7E04_0D00, // v_cvt_f32_u32 v2, v0
        0x7E06_0302, // v_mov_b32 v3, v2
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0x360E_0081, // v_and_b32 v7, 1, v0
        0x340E_0E85, // v_lshlrev_b32 v7, 5, v7
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBE97_037E, // s_mov_b32 s23, exec_lo
        0xBE95_037E, // s_mov_b32 s21, exec_lo
        0x7E28_0507, // L1: v_readfirstlane_b32 s20, v7
        0x7DA4_0E14, // v_cmpx_eq_u32 exec_lo, s20, v7
        0xF40C_0302,
        0x2800_0000, // s_load_dwordx8 s[12:19], s[4:5], s20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD54E_0008,
        0x0278_1A0E, // v_alignbit_b32 v8, s14, s13, 30
        0xBE95_4715, // s_andn2_wrexec_b32 s21, s21
        0xBF89_FFF7, // s_cbranch_execnz L1
        0xBEFE_0317, // s_mov_b32 exec_lo, s23
        0xBE95_037E, // s_mov_b32 s21, exec_lo
        0x7E28_0507, // L2: v_readfirstlane_b32 s20, v7
        0x7DA4_0E14, // v_cmpx_eq_u32 exec_lo, s20, v7
        0xF40C_0302,
        0x2800_0000, // s_load_dwordx8 s[12:19], s[4:5], s20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:2D
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBE95_4715, // s_andn2_wrexec_b32 s21, s21
        0xBF89_FFF6, // s_cbranch_execnz L2
        0xBEFE_0317, // s_mov_b32 exec_lo, s23
        0xE070_1000,
        0x800A_0810, // buffer_store_dword v8, v16, s[40:43], 0 offen
        S_ENDPGM,
    ];
    let (layout, used) = texture_and_uav_tables();
    lower_wave(&words, layout, used, false).unwrap();
}

#[test]
fn permlanex16_lowers_in_wave32_and_wave64() {
    let words = [
        0xD778_0001,
        0x0004_0100, // v_permlanex16_b32 v1, v0, s0, s1
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = vec![RootParam {
        sgprs: 2,
        ..root(RootType::Constants, 0, 0)
    }];
    for wave64 in [false, true] {
        let result = lower_wave(&words, layout.clone(), vec![], wave64).unwrap();
        assert!(result.wave_ops);
    }
}

#[test]
fn permlane16_lowers_in_wave32_and_wave64() {
    let words = [
        0xD777_0001,
        0x0004_0100, // v_permlane16_b32 v1, v0, s0, s1
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = vec![RootParam {
        sgprs: 2,
        ..root(RootType::Constants, 0, 0)
    }];
    for wave64 in [false, true] {
        let result = lower_wave(&words, layout.clone(), vec![], wave64).unwrap();
        assert!(result.wave_ops);
    }
}

#[test]
fn f16_to_16_bit_integer_conversions_take_abs_and_neg() {
    // v_cvt_u16_f16 / v_cvt_i16_f16 v0, v1 in VOP3: abs and neg are the f16
    // source's modifiers; clamp and the output modifier stay refused.
    for op in [0x1D2u32, 0x1D3] {
        let word0 = 0xD400_0000 | op << 16;
        let plain = lower_valu(&[word0, 0x101]).unwrap().dxil;
        let abs = lower_valu(&[word0 | 1 << 8, 0x101]).unwrap().dxil;
        let neg = lower_valu(&[word0, 0x101 | 1 << 29]).unwrap().dxil;
        assert_ne!(plain, abs, "op {op:#x}");
        assert_ne!(plain, neg, "op {op:#x}");
        assert!(
            lowers_valu(&[word0 | 1 << 15, 0x101]).is_err(),
            "clamp, op {op:#x}"
        );
        assert!(
            lowers_valu(&[word0, 0x101 | 1 << 27]).is_err(),
            "omod, op {op:#x}"
        );
    }
}

#[test]
fn compute_spills_beside_a_descriptor_word_read_back() {
    // Dword 0 of a buffer descriptor (no host value) and a root constant
    // spilled to lanes 0 and 1 of v5 in a compute program; reading lane
    // 1 back is the constant (the descriptor's lane is never read).
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xD761_0005,
        0x0001_0008, // v_writelane_b32 v5, s8, 0
        0xD761_0005,
        0x0001_0201, // v_writelane_b32 v5, s1, 1
        0xD760_000C,
        0x0001_0305, // v_readlane_b32 s12, v5, 1
        0xE030_2000,
        0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen
        0x7E06_020C, // v_mov_b32 v3, s12
        0xD834_0000,
        0x0000_0300, // ds_write_b32 v0, v3
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    let used = vec![UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    lower_with(&words, layout, used).unwrap();
}

#[test]
fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
    use crate::resource::tests::{
        WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
    };
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
        (WATERFALL_PICKED_WAVE32, false),
    ] {
        let (layout, used) = texture_tables();
        let l = lower_wave(words, layout, used, wave64).unwrap();
        // The loop's reads of the first lane became each lane's own
        // dwords: no wave operation is left.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

/// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let (layout, mut used) = texture_tables();
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    });
    (layout, used)
}

#[test]
fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
    use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
    for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
        let (layout, used) = texture_and_uav_tables();
        let l = lower_wave(words, layout, used, false).unwrap();
        // One image handle, from the join's per-lane heap index.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

#[test]
fn an_address_half_set_where_only_lanes_that_never_run_skip_is_known() {
    // As `a probe-scheduling compute shader` after its texture: a
    // table address whose high half (s25 = 0) is set inside the region
    // that only a skip no lane takes bypasses; the skip edge would bring
    // the stale input s25.
    let words = [
        0xBE9A_037E, // s_mov_b32 s26, exec_lo
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0xBE98_0300, // s_mov_b32 s24, s0
        0xBE86_3C1A, // s_and_saveexec_b32 s6, s26
        0xBF88_0001, // s_cbranch_execz -> join
        0xBE99_0380, // s_mov_b32 s25, 0
        0xBEFE_0306, // join: s_mov_b32 exec_lo, s6
        0xF408_0A0C,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[24:25], 0x40
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0x7E06_0280, // v_mov_b32 v3, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000,
        0x800A_0310, // buffer_store_dword v3, v16, s[40:43], 0 offen
        S_ENDPGM,
    ];
    let (_, mut used) = texture_and_uav_tables();
    used.retain(|u| u.user_data == 0);
    let layout = vec![root(RootType::Table, 0, 0)];
    lower_with(&words, layout, used).expect("the high half is 0 wherever a lane runs");
}

#[test]
fn a_descriptor_skipped_only_by_lanes_that_never_run_needs_no_source() {
    // As `a probe-scheduling compute shader`: the texture is
    // loaded under the lanes that ran before `s_wqm`, skipped when there
    // are none, and sampled with the helper lanes after the join. With
    // every lane running from the start nothing takes the skip, so the
    // registers it would bring (no descriptor) are never read.
    let words = [
        0xBE9A_037E, // s_mov_b32 s26, exec_lo
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBE86_3C1A, // s_and_saveexec_b32 s6, s26
        0xBF88_0002, // s_cbranch_execz -> join
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xBEFE_0306, // join: s_mov_b32 exec_lo, s6
        0xBE88_03FF,
        0x0000_0092, // s_mov_b32 s8, 0x92 (an immediate sampler)
        0xBE89_0380, // s_mov_b32 s9, 0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8B_0380, // s_mov_b32 s11, 0
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        S_ENDPGM,
    ];
    let (_, mut used) = texture_and_uav_tables();
    used.retain(|u| u.user_data == 0);
    let layout = vec![root(RootType::Table, 0, 0)];
    let l = lower_with(&words, layout, used).unwrap();
    assert_eq!(l.nonuniform_handles, 0);
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut l.dxil.clone())
            .expect("DXIL validation failed");
    }
}

#[test]
fn descriptors_joined_by_nested_control_flow_lower_to_one_uniform_handle() {
    // The view table at s0 (2D textures at entries 0 and 1, a raw UAV at
    // dword 16) and a root constant at s1: entry 0 if s1 is 0, else
    // entry 1 if it is 1, else entry 0 again, the inner if/else joined
    // before the outer one. The join's edges are a load and a join.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBE88_03FF,
        0x0000_0092, // s_mov_b32 s8, 0x92 (an immediate sampler)
        0xBE89_0380, // s_mov_b32 s9, 0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF84_0003, // s_cbranch_scc0 -> 0x38
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xBF82_0008, // s_branch -> 0x58
        0xBF06_8101, // 0x38: s_cmp_eq_u32 s1, 1
        0xBF84_0003, // s_cbranch_scc0 -> 0x4c
        0xF40C_0302,
        0xFA00_0020, // s_load_dwordx8 s[12:19], s[4:5], 0x20
        0xBF82_0002, // s_branch -> 0x54
        0xF40C_0302,
        0xFA00_0000, // 0x4c: s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xBE86_0301, // 0x54: s_mov_b32 s6, s1
        0x7E04_02F0, // 0x58: v_mov_b32 v2, 0.5
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        S_ENDPGM,
    ];
    let (_, mut used) = texture_and_uav_tables();
    used.retain(|u| u.user_data == 0);
    let layout = vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    let l = lower_with(&words, layout, used).unwrap();
    // One image handle from the joins' heap index, the same in all lanes.
    assert_eq!(l.nonuniform_handles, 0);
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut l.dxil.clone())
            .expect("DXIL validation failed");
    }
}

/// A buffer from the resource heap (no used-resource entry, so no stride
/// there) read by element through a descriptor that nested if/else joins:
/// its stride is the one the host's table holds for the joined heap index.
#[test]
fn a_heap_buffer_joined_by_control_flow_takes_its_stride_from_the_table() {
    // A root constant at s0, the heap at s1: entry 0 if s0 is 0, else entry
    // 1 if it is 1, else entry 2, the inner if/else joined first.
    let words = [
        0xBE84_0301, // s_mov_b32 s4, s1
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0003, // s_cbranch_scc0 -> 0x1c
        0xF408_0302,
        0xFA00_0000, // s_load_dwordx4 s[12:15], s[4:5], 0x0
        0xBF82_0008, // s_branch -> 0x3c
        0xBF06_8100, // 0x1c: s_cmp_eq_u32 s0, 1
        0xBF84_0003, // s_cbranch_scc0 -> 0x30
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0xBF82_0002, // s_branch -> 0x38
        0xF408_0302,
        0xFA00_0040, // 0x30: s_load_dwordx4 s[12:15], s[4:5], 0x40
        0xBE86_0300, // 0x38: s_mov_b32 s6, s0
        0xE030_2000, // 0x3c: buffer_load_dword v1, v0, s[12:15], 0 idxen
        0x8003_0100,
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = vec![root(RootType::Constants, 0, 0), root(RootType::ResourceHeap, 1, 1)];
    let l = lower_with(&words, layout, vec![]).unwrap();
    assert!(l.heap);
    assert_eq!(l.root_srvs, [super::super::VIEW_STRIDES]);
    // One handle, the same in all lanes.
    assert_eq!((l.heap_handles, l.nonuniform_handles), (1, 0));
    // The guard's look at the slot, the stride and the element.
    assert_eq!(l.shape.loads, 3);
}

#[test]
fn descriptors_reloaded_from_a_root_table_share_one_handle() {
    // The view table at s0 (2D textures at entries 0 and 1, a raw UAV at
    // dword 16) and a root constant at s1. Entry 0 is loaded and sampled
    // in a branch, then loaded again and sampled after it (the console
    // compiler reloads a descriptor before each use rather than keep it).
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBE88_03FF,
        0x0000_0092, // s_mov_b32 s8, 0x92 (an immediate sampler)
        0xBE89_0380, // s_mov_b32 s9, 0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8B_0380, // s_mov_b32 s11, 0
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF84_0005, // s_cbranch_scc0 -> the reload
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0 (again)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11]
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        S_ENDPGM,
    ];
    let (_, mut used) = texture_and_uav_tables();
    used.retain(|u| u.user_data == 0);
    let layout = vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    let l = lower_with(&words, layout, used).unwrap();
    // One image handle made in the entry block for both loads, and the
    // UAV's.
    assert_eq!(l.heap_handles, 2);
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut l.dxil.clone())
            .expect("DXIL validation failed");
    }
}

#[test]
fn scalar_bit_tests_lower() {
    // Each tests one bit of a constant into SCC and branches on it (only
    // code with an effect needs its operands).
    let tail = [
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let bit_tests: [&[u32]; 4] = [
        &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
        &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
        ],
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
        ],
    ];
    for head in bit_tests {
        let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
        lowers(&words, 0).unwrap();
    }
}

#[test]
fn a_missing_value_stays_missing_through_two_live_joins() {
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // skip the first overwrite
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
        0xBF85_0001, // skip the second overwrite
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // use the result to branch
        0xBE83_0380,
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    // Compare to a direct read so future timestamp support works in both cases.
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[8..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
    words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
    lowers(&words, group_ids_xy).expect("dead timestamp");
}

#[test]
fn a_value_no_lane_from_its_edge_reads_needs_no_form() {
    // s6 is a timestamp (no DXIL form) where the load is skipped and 5
    // where it runs; a flag in v1, set only with the load, guards the
    // read after the join (the console compiler's form, where the
    // skipped path leaves a stale lane mask in the register).
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0002, // s_cbranch_scc1 -> join
        0xBE86_0385, // s_mov_b32 s6, 5
        0x7E02_02C1, // v_mov_b32 v1, -1
        0x7D84_02C1, // join: v_cmp_eq_u32 vcc_lo, -1, v1
        0xBF86_0003, // s_cbranch_vccz -> end
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // s_cbranch_scc1 -> end
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    lowers(&words, group_ids_xy).expect("the timestamp is never read");
    // With the flag set on both paths the timestamp is read: as refused
    // (or accepted) as a direct read.
    words[2] = 0x7E02_02C1; // v_mov_b32 v1, -1
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[9..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
}

#[test]
fn a_mask_joined_with_data_needs_a_uniform_join() {
    // s6: lanes below 24, then shifted (data) on each back edge; read
    // after the loop. Lanes leaving the loop at different iterations
    // (per lane) see different numbers than the console's register:
    // refused. The uniform loop is `synthetic_tests::
    // a_mask_joined_with_data_at_a_uniform_loop_is_its_number`.
    let mut words = [
        0x7D88_0098, // v_cmp_gt_u32 vcc_lo, 24, v0
        0x8706_7E6A, // s_and_b32 s6, vcc_lo, exec_lo
        0xBE87_0380, // s_mov_b32 s7, 0
        0x9006_8406, // header: s_lshr_b32 s6, s6, 4
        0x8007_8107, // s_add_u32 s7, s7, 1
        0x7D88_0007, // v_cmp_gt_u32 vcc_lo, s7, v0
        0x8A7E_6A7E, // s_andn2_b32 exec_lo, exec_lo, vcc_lo
        0xBF89_FFFB, // s_cbranch_execnz header
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // s_cbranch_scc1 +1
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let Err(crate::ShaderError::Unsupported { what, .. }) = lowers(&words, 1 << 7) else {
        panic!("a per-lane loop's mask join translated");
    };
    assert!(what.contains("lane mask"), "{what}");
    // Leaving on a uniform condition instead: the mask's number.
    words[5] = 0xBF0A_8207; // s_cmp_lt_u32 s7, 2
    words[6] = 0xBF80_0000; // s_nop 0
    words[7] = 0xBF85_FFFB; // s_cbranch_scc1 header
    lowers(&words, 1 << 7).expect("a uniform loop's mask join");
}

/// What [`super::Lower::dead_on_edge`] could not show within one limit does
/// not answer for a higher one, nor the other way round.
#[test]
fn a_dead_edge_is_kept_by_the_visits_it_was_given() {
    let mov = |to: u32, from: u32| 0xBE80_0300 | to << 16 | from; // s_mov_b32
    // s20 to s35 are 0 before a loop and move down one in each round, s35
    // from s0: one more of them is unknown after each round, so each round
    // is followed again. s6 is stale all the way and overwritten after it.
    let mut words: Vec<u32> = (20..36).map(|r| mov(r, 128)).collect();
    let header = words.len();
    words.extend((20..35).map(|r| mov(r, r + 1)));
    words.push(mov(35, 0));
    for k in 1..4 {
        // s_cmp_eq_u32 s0, k; s_cbranch_scc1 +1; s_nop 0
        words.extend([0xBF06_8000 | k << 8, 0xBF85_0001, 0xBF80_0000]);
    }
    words.push(0xBF06_8014); // s_cmp_eq_u32 s20, 0
    let back = (header as i64 - words.len() as i64 - 1) as u16;
    words.extend([0xBF85_0000 | u32::from(back), mov(6, 128), S_ENDPGM]); // s_cbranch_scc1 header

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, false, 4).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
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
    };
    let at = p.blocks.iter().position(|b| b.offset == 4 * header).expect("the loop's block");
    let entry = p.blocks[at].preds.iter().position(|&q| q < at).expect("the way in");
    let kept = super::exchange::Kept::default();
    let lower = super::Lower::new(&parts, None, &kept, None);
    let dead = |visits| lower.dead_on_edge(at, entry, ir::Reg::S(6), visits);
    use super::phis::{DATA_VISITS, MASK_VISITS};
    for _ in 0..2 {
        assert!(!dead(DATA_VISITS), "shown within {DATA_VISITS} visits a block");
        assert!(dead(MASK_VISITS), "not shown within {MASK_VISITS} visits a block");
    }
}

#[test]
fn a_scalar_result_needs_no_exec() {
    // s6 is 0 where every lane skips and the saved EXEC where some run:
    // no lane mask at the per-lane join. EXEC taken from it guards only
    // a `v_readlane` (written whatever EXEC holds) before it is restored
    // (`an irradiance shading compute shader`).
    let words = [
        0xBE86_0380, // s_mov_b32 s6, 0
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE84_3C6A, // s_and_saveexec_b32 s4, vcc_lo
        0xBF88_0001, // s_cbranch_execz +1
        0xBE86_0304, // s_mov_b32 s6, s4
        0xBEFE_0306, // s_mov_b32 exec_lo, s6
        0xD760_0002, // v_readlane_b32 s2, v0, 3
        0x0001_0700,
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        S_ENDPGM,
    ];
    lowers(&words, 1 << 7).expect("a lane read under an EXEC with no mask");
}

#[test]
fn guarded_or_modified_v_mov_b32_is_not_folded_as_constant() {
    let group_ids_xy = 3 << 7;
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // s_cbranch_scc1 -> end
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    assert!(refusal(&direct).is_some());

    // Guarded `v_mov_b32 v1, 0`: inactive lanes (v0 != 0) preserve v1 = -1,
    // so they pass the compare after the join and read s6 (`s_memtime`).
    let mut guarded = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0x7E02_02C1, // v_mov_b32 v1, -1
        0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
        0x7E02_0280, // v_mov_b32 v1, 0 (guarded)
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0002, // s_cbranch_scc1 -> join
        0xBE86_0385, // s_mov_b32 s6, 5
        0x7E02_02C1, // v_mov_b32 v1, -1
        0x7D84_02C1, // join: v_cmp_eq_u32 vcc_lo, -1, v1
        0xBF86_0003, // s_cbranch_vccz -> end
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // s_cbranch_scc1 -> end
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    assert_eq!(refusal(&guarded), refusal(&direct));
    // Without the EXEC guard, `v_mov_b32 v1, 0` writes every lane and s6 is dead.
    guarded[3] = 0xBF80_0000; // s_nop 0
    guarded[5] = 0xBF80_0000; // s_nop 0
    lowers(&guarded, group_ids_xy).expect("unguarded v_mov_b32 still folds");

    // VOP3 `v_mov_b32_e64 v1, -(1.0)`: neg modifier flips 1.0f to -1.0f,
    // matching the compare after the join so s6 is live.
    let mut negated = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xD581_0001,
        0x2000_00F2, // v_mov_b32_e64 v1, -(1.0)
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0002, // s_cbranch_scc1 -> join
        0xBE86_0385, // s_mov_b32 s6, 5
        0x7E02_02F3, // v_mov_b32 v1, -1.0
        0x7D84_02F3, // join: v_cmp_eq_u32 vcc_lo, -1.0, v1
        0xBF86_0003, // s_cbranch_vccz -> end
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // s_cbranch_scc1 -> end
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    assert_eq!(refusal(&negated), refusal(&direct));
    // Clearing the neg bit yields unmodified 1.0f (!= -1.0f), so s6 is dead.
    negated[3] = 0x0000_00F2; // v_mov_b32_e64 v1, 1.0
    lowers(&negated, group_ids_xy).expect("unmodified v_mov_b32_e64 still folds");
}

#[test]
fn a_missing_value_on_a_path_no_lane_takes_is_dead() {
    let refusal = |code: &[u32]| match lowers(code, 1 << 7) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    // The timestamp stays in s6 only where s0 == 0, and those lanes
    // overwrite it before the second join: it never reaches the read.
    let mut joins = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // s_cbranch_scc1: s0 == 0 keeps the timestamp
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF84_0001, // s_cbranch_scc0: s0 != 0 keeps that 0
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001,
        0xBE83_0380,
        S_ENDPGM,
    ];
    assert_eq!(refusal(&joins), None);
    // Tested on the other side, the timestamp reaches the read.
    joins[5] = 0xBF85_0001; // s_cbranch_scc1
    assert!(refusal(&joins).is_some());
    // The same through a VGPR whose old value a guarded write keeps
    // (lanes outside it get 0 for a value with no DXIL form, as for any
    // such write): keeping does not make the join live.
    let kept = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0x7E02_0206, // v_mov_b32 v1, s6
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1: s0 == 0 keeps the timestamp
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF84_0004, // s_cbranch_scc0: s0 != 0 keeps that 0
        0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
        0x7E02_0282, // v_mov_b32 v1, 2 (the other lanes keep v1)
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0x7E02_0283, // v_mov_b32 v1, 3
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0xBF87_0001, // s_cbranch_vccnz
        0xBE83_0380,
        S_ENDPGM,
    ];
    assert_eq!(refusal(&kept), None);
}

#[test]
fn a_guarded_scalar_write_kills_a_stale_sgpr() {
    // s6 holds a missing value (timestamp) where s0 == 0 and 5 where
    // s0 != 0; the flag in v1 skips the first read on the s0 == 0 path.
    // After that, inside a guarded region (EXEC narrowed without a
    // branch), `v_readfirstlane_b32` overwrites s6 unconditionally before
    // s6 is read again.
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0002, // s_cbranch_scc1 -> join
        0xBE86_0385, // s_mov_b32 s6, 5
        0x7E02_02C1, // v_mov_b32 v1, -1
        0x7D84_02C1, // join: v_cmp_eq_u32 vcc_lo, -1, v1
        0xBF86_0003, // s_cbranch_vccz -> after
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // s_cbranch_scc1 -> after
        0xBE84_0380, // s_mov_b32 s4, 0
        0x7DA4_0080, // after: v_cmpx_eq_u32 exec_lo, 0, v0 (narrows EXEC)
        0x7E0C_0500, // v_readfirstlane_b32 s6, v0 (guarded, writes SGPR)
        0x7DA4_0006, // v_cmpx_eq_u32 exec_lo, s6, v0 (reads new s6)
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    lowers(&words, group_ids_xy).expect("guarded v_readfirstlane overwrites stale s6");
    // Without the overwrite, the guarded compare reads the stale s6.
    let mut no_kill = words;
    no_kill[13] = 0xBF80_0000; // s_nop 0
    assert!(lowers(&no_kill, group_ids_xy).is_err());
    // With the flag set on both paths, the earlier read sees the stale s6.
    words[2] = 0x7E02_02C1; // v_mov_b32 v1, -1
    assert!(lowers(&words, group_ids_xy).is_err());
}

#[test]
fn buffer_formats_by_number() {
    // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
    // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
    assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
    assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
    assert_eq!(
        buffer_format(50),
        Some((&[10, 10, 10, 2][..], Numeric::Unorm))
    );
    assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
    assert_eq!(
        buffer_format(77),
        Some((&[32, 32, 32, 32][..], Numeric::Float))
    );
    // Invalid, past the table.
    assert_eq!(buffer_format(0), None);
    assert_eq!(buffer_format(78), None);
}

/// The float `norm_quotient` gives for code `a` of width `w`, as it
/// computes it: `x * 2^-w` from the exponent (0 for 0), plus `x * lo`;
/// with `fused`, the add and the second product as one fused
/// multiply-add, as a host compiler may contract them.
fn float_norm(a: u32, w: u32, fused: bool) -> f32 {
    let x = a as f32;
    let hi = f32::from_bits((x.to_bits() as i32 - (w << 23) as i32).max(0) as u32);
    let lo = super::formats::norm_scales(w).1;
    if fused { x.mul_add(lo, hi) } else { hi + x * lo }
}

/// Every code `a < 2^w - 1` of every width 2 to 16 (the UNORM channels and
/// SNORM magnitudes of the buffer formats) converts to the float nearest
/// `a / (2^w - 1)` without division (`Lower::norm_quotient`): the sum
/// apart, with the second product fused into it, and with the first fused
/// (`x * 2^-w` is exact, so that is the sum apart). The first term from
/// the exponent is `x * 2^-w`. Folding the two products into one, `x *
/// (2^-w + lo)`, which the lowering's integer first term keeps a compiler
/// from doing, misses codes of most widths.
#[test]
fn normalized_quotients_without_division_are_the_nearest_floats() {
    let mut folded_misses = 0;
    for w in 2..=16u32 {
        let d = (1u32 << w) - 1;
        let (hi, lo) = super::formats::norm_scales(w);
        assert_eq!(hi, (-(w as f32)).exp2());
        for a in 0..d {
            // Both exact: the division rounds once, to the nearest.
            let want = (a as f32 / d as f32).to_bits();
            let x = a as f32;
            assert_eq!(float_norm(a, w, false).to_bits(), want, "{w}-bit code {a}");
            assert_eq!(float_norm(a, w, true).to_bits(), want, "{w}-bit code {a}, fused");
            assert_eq!(x.mul_add(hi, x * lo).to_bits(), want, "{w}-bit code {a}, first fused");
            let first = (x.to_bits() as i32 - (w << 23) as i32).max(0) as u32;
            assert_eq!(first, (x * hi).to_bits(), "{w}-bit code {a}: the first term");
            folded_misses += usize::from((x * (hi + lo)).to_bits() != want);
        }
    }
    assert!(folded_misses > 0);
    println!("x * (2^-w + lo) misses {folded_misses} codes of widths 2 to 16");
}

/// Signed codes of widths 2 to 17 (the magnitude's width one less, the
/// 2-bit SNORM's 1 a constant 0 below its ends) as `format_load` signs
/// [`float_norm`]'s quotient: the nearest float to `s / top` for every
/// code above the two lowest (-1.0, as `s = top` is 1.0, by selects).
#[test]
fn signed_normalized_quotients_without_division_are_the_nearest_floats() {
    for bits in 2..=17u32 {
        let top = (1i32 << (bits - 1)) - 1;
        for s in -top + 1..top {
            let m = s.unsigned_abs();
            let q = if bits == 2 { 0.0f32 } else { float_norm(m, bits - 1, false) };
            let got = q.to_bits() | if s < 0 { 0x8000_0000 } else { 0 };
            assert_eq!(got, (s as f32 / top as f32).to_bits(), "{bits}-bit code {s}");
        }
    }
}

/// `tbuffer_load_format_xyzw` of buffer format `format` from the buffer in
/// s[8:11], stored back to it, lowered with `mac`.
fn typed_load(format: u8, mac: super::Mac) -> Lowered {
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
        // tbuffer_load_format_xyzw v[0:3], off, s[8:11], 0 format:format
        0x3A << 26 | u32::from(format) << 19 | 3 << 16,
        0x80 << 24 | 2 << 16,
        0xE078_0000, // buffer_store_dwordx4 v[0:3], off, s[8:11], 0
        0x8002_0000,
        S_ENDPGM,
    ];
    let constants = RootParam {
        sgprs: 4,
        ..root(RootType::Constants, 0, 0)
    };
    let buffer = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    lower_mac(&words, vec![constants, root(RootType::Table, 4, 1)], vec![buffer], false, mac).expect("lower")
}

/// A typed load of normalized channels converts them in fewer
/// instructions without division than in integers
/// (`Mac::no_float_norm`), and only those formats change: 8_8_8_8 and
/// 16_16_16_16 UNORM and SNORM, 2_10_10_10 and 10_10_10_2 (2-bit
/// channels: SNORM's magnitude is width 1), 10_11_11 and 11_11_10.
#[test]
fn normalized_typed_loads_take_fewer_instructions_without_division() {
    for (format, name) in [
        (56u8, "8_8_8_8_UNORM"),
        (57, "8_8_8_8_SNORM"),
        (65, "16_16_16_16_UNORM"),
        (66, "16_16_16_16_SNORM"),
        (50, "2_10_10_10_UNORM"),
        (51, "2_10_10_10_SNORM"),
        (44, "10_10_10_2_UNORM"),
        (45, "10_10_10_2_SNORM"),
        (30, "10_11_11_UNORM"),
        (31, "10_11_11_SNORM"),
        (37, "11_11_10_UNORM"),
        (38, "11_11_10_SNORM"),
        (60, "8_8_8_8_UINT"),
        (77, "32_32_32_32_FLOAT"),
    ] {
        let (_, numeric) = buffer_format(format).expect("a format");
        let float = typed_load(format, super::Mac::default());
        let before = typed_load(format, super::Mac { no_float_norm: true, ..Default::default() });
        let (old, new) = (before.shape.instructions, float.shape.instructions);
        println!("{name}: DXIL instructions {old} -> {new}");
        if matches!(numeric, Numeric::Unorm | Numeric::Snorm) {
            assert!(new < old, "{name}: {old} -> {new}");
        } else {
            assert_eq!(float.dxil, before.dxil, "{name}");
        }
    }
}

#[test]
fn packed_buffer_formats_by_number() {
    // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
    // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
    // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
    assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
    assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
    assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
    assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
    assert_eq!(
        buffer_format(44),
        Some((&[2, 10, 10, 10][..], Numeric::Unorm))
    );
    assert_eq!(
        buffer_format(45),
        Some((&[2, 10, 10, 10][..], Numeric::Snorm))
    );
    assert_eq!(
        buffer_format(46),
        Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
    );
    assert_eq!(
        buffer_format(47),
        Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
    );
    assert_eq!(
        buffer_format(48),
        Some((&[2, 10, 10, 10][..], Numeric::Uint))
    );
    assert_eq!(
        buffer_format(49),
        Some((&[2, 10, 10, 10][..], Numeric::Sint))
    );
}

/// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
/// `legacyF16ToF32` widens it.
fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
fn small_floats_widen_as_halves() {
    // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
    // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
    let f11 = |x: u32| half(x << half_shift(11));
    let f10 = |x: u32| half(x << half_shift(10));
    assert_eq!(f11(0), 0.0);
    assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
    assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
    assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
    assert_eq!(f11(0x3C0), 1.0);
    assert_eq!(f11(0x3E0), 1.5);
    assert_eq!(f11(0x7BF), 65024.0); // largest
    assert_eq!(f11(0x7C0), f32::INFINITY);
    assert!(f11(0x7C1).is_nan());
    assert_eq!(f10(0x001), 2f32.powi(-19));
    assert_eq!(f10(0x020), 2f32.powi(-14));
    assert_eq!(f10(0x1E0), 1.0);
    assert_eq!(f10(0x3DF), 64512.0);
    assert_eq!(f10(0x3E0), f32::INFINITY);
    assert!(f10(0x3FF).is_nan());
    // A 16-bit float is a half already, sign included.
    assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
}

#[test]
fn packed_halves_fill_parameters_first_fit() {
    // 16-bit rows as a title's signature has them: row 0 holds two
    // elements (x y and z w), row 3 is 32-bit, row 4 has one channel at w.
    let el = |row: u32, col: u8, cols: u8, half: bool| super::SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 0,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half,
    };
    let sig = [
        el(0, 0, 2, true),
        el(0, 2, 2, true),
        el(1, 0, 4, true),
        el(2, 0, 3, true),
        el(3, 0, 4, false),
        el(4, 0, 3, true),
        el(4, 3, 1, true),
        el(5, 0, 3, true),
    ];
    // Each half as row and channel ("-": padding or past the end).
    let param = |a| {
        (0..8)
            .map(|h| match packed_half(&sig, a, h) {
                Some((r, c)) => format!("{r}{}", ["x", "y", "z", "w"][usize::from(c)]),
                None => "-".into(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    // By first channel, then row: row 0's x y, all of row 1, then (last,
    // as it starts at z) row 0's z w.
    assert_eq!(param(0), "0x 0y 1x 1y 1z 1w 0z 0w");
    // Three channels take two dwords; row 4's w fills the first
    // parameter with room, after row 5.
    assert_eq!(param(2), "2x 2y 2z - 4x 4y 4z -");
    assert_eq!(param(5), "5x 5y 5z - 4w - - -");
    // No parameter starts in rows 1, 3 or 4.
    for a in [1, 3, 4] {
        assert_eq!(param(a), "- - - - - - - -");
    }
}

#[test]
fn ds_bpermute_refuses_gds() {
    // ds_bpermute_b32 with gds=1 (bit 17), consumed by a branch, must fail with GDS.
    let words = [
        0x7E02_0285,           // v_mov_b32 v1, 5
        0xDACC_0000 | 1 << 17, // ds_bpermute_b32 gds
        2 << 24 | 1 << 8,
        0x7E00_0502, // v_readfirstlane_b32 s0, v2
        0xBF07_8000, // s_cmp_lg_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    assert!(matches!(
        lowers(&words, 0),
        Err(crate::ShaderError::Unsupported { what: "GDS", .. })
    ));
}

// ---- one console wave split across host waves ----

const V_LSHLREV_V1_2_V0: u32 = 0x3402_0082; // v_lshlrev_b32 v1, 2, v0
const DS_WRITE_V1_V0: [u32; 2] = [0xD834_0000, 0x0000_0001]; // ds_write_b32 v1, v0
const DS_READ_V2_V1_4: [u32; 2] = [0xD8D8_0004, 0x0200_0001]; // ds_read_b32 v2, v1 offset:4
const SAVE_EXEC: u32 = 0xBE80_047E; // s_mov_b64 s[0:1], exec
const CMPX_V0_EQ_0: u32 = 0x7DA4_0080; // v_cmpx_eq_u32 exec, 0, v0
const RESTORE_EXEC: u32 = 0xBEFE_0400; // s_mov_b64 exec, s[0:1]

/// `s_cbranch_execz` over the next `words` words.
const fn skip(words: u32) -> u32 {
    0xBF88_0000 | words
}

fn wave64(words: &[u32]) -> ir::Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ir::build(&code, true, 256).unwrap()
}

/// [`super::split_wave_barriers`] of a program.
fn barriers_at(p: &ir::Program) -> Option<Vec<(usize, usize)>> {
    barriers_in(p, LdsBarriers::Needed, false)
}

/// [`super::split_wave_barriers_in`] of a program, with the blocks every
/// lane runs together, in `mode`, `strict` or not.
fn barriers_in(p: &ir::Program, mode: LdsBarriers, strict: bool) -> Option<Vec<(usize, usize)>> {
    let st = structure::structure(p).unwrap();
    let step = super::in_step(p, &st);
    let mut at: Vec<_> = super::split_wave_barriers_in(p, &step, strict, mode)?
        .into_iter()
        .collect();
    at.sort_unstable();
    Some(at)
}

/// Lowers a wave64 compute program of `lanes` threads with 512 bytes of
/// LDS: the barriers it got for narrow host waves.
fn split_barriers(words: &[u32], lanes: u32, narrow_waves: bool) -> usize {
    lowered(words, lanes, narrow_waves).split_barriers
}

/// The same program, lowered.
fn lowered(words: &[u32], lanes: u32, narrow_waves: bool) -> super::Lowered {
    lowered_in(words, lanes, narrow_waves, LdsBarriers::Needed)
}

/// [`lowered`] with the LDS barriers of `mode`.
fn lowered_in(words: &[u32], lanes: u32, narrow_waves: bool, mode: LdsBarriers) -> super::Lowered {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15 | 2 << 1,
            threads: [lanes, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, true, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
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
        narrow_waves,
        halves_local: Default::default(),
        mac: super::Mac {
            lds_barriers: mode,
            ..Default::default()
        },
        host_wave32: false,
        view_marks: false,
    })
    .expect("lower")
}

#[test]
fn a_read_after_another_lanes_write_syncs_in_a_split_wave() {
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    assert_eq!(barriers_at(&wave64(&w)).unwrap(), [(0, 2)]);
    assert_eq!(split_barriers(&w, 64, true), 1);
    // Option off, or a group one host wave holds: as before.
    assert_eq!(split_barriers(&w, 64, false), 0);
    assert_eq!(split_barriers(&w, 32, true), 0);
    // Synced, it no longer asks for 64-lane waves a 32-lane host lacks
    // (D3DMetal runs nothing then); without the option it still does.
    assert_eq!(lowered(&w, 64, true).wave_size, None);
    assert_eq!(lowered(&w, 64, false).wave_size, Some(64));
    assert_eq!(lowered(&w, 32, true).wave_size, None);
}

#[test]
fn a_divergent_write_syncs_at_the_join_before_the_read() {
    // 0123456789abcdef's shape: lanes with v0 = 0 write, all read.
    let mut w = vec![V_LSHLREV_V1_2_V0, SAVE_EXEC, CMPX_V0_EQ_0, skip(2)];
    w.extend(DS_WRITE_V1_V0);
    w.push(RESTORE_EXEC);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    let p = wave64(&w);
    let at = barriers_at(&p).unwrap();
    assert_eq!(at.len(), 1);
    let (b, i) = at[0];
    assert!(p.blocks[b].insts[i].name().starts_with("ds_read"));
    assert_eq!(p.blocks[b].preds.len(), 2, "the join");
    assert_eq!(split_barriers(&w, 64, true), 1);
}

#[test]
fn a_write_before_divergent_reads_syncs_where_all_lanes_run() {
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V1_V0);
    w.extend([SAVE_EXEC, CMPX_V0_EQ_0, skip(2)]);
    w.extend(DS_READ_V2_V1_4);
    w.push(RESTORE_EXEC);
    w.push(S_ENDPGM);
    let p = wave64(&w);
    let at = barriers_at(&p).unwrap();
    assert_eq!(at, [(0, p.blocks[0].insts.len())], "the end of the entry");
    assert_eq!(split_barriers(&w, 64, true), 1);
}

#[test]
fn no_barrier_in_divergent_code() {
    // Write and read both under the branch: no barrier can go there.
    let mut w = vec![V_LSHLREV_V1_2_V0, SAVE_EXEC, CMPX_V0_EQ_0, skip(4)];
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.push(RESTORE_EXEC);
    w.push(S_ENDPGM);
    assert!(barriers_at(&wave64(&w)).is_none());
    assert_eq!(split_barriers(&w, 64, true), 0);
}

const S_MOV_S20_0: u32 = 0xBE94_0380; // s_mov_b32 s20, 0
const S_ADD_S20_1: u32 = 0x8014_8114; // s_add_u32 s20, s20, 1
const S_CMP_LT_S20_4: u32 = 0xBF0A_8414; // s_cmp_lt_u32 s20, 4
const S_CMP_LT_S20_S21: u32 = 0xBF0A_1514; // s_cmp_lt_u32 s20, s21
const READFIRSTLANE_S21_V0: u32 = 0x7E2A_0500; // v_readfirstlane_b32 s21, v0

/// `body` in a loop on s20, ending at the compare `cmp` (`s_cbranch_scc1`
/// back to the body's start).
fn looped(before: &[u32], body: &[u32], cmp: u32) -> Vec<u32> {
    let mut w = before.to_vec();
    w.push(S_MOV_S20_0);
    w.extend(body);
    let back = -(body.len() as i32 + 3);
    w.extend([S_ADD_S20_1, cmp, 0xBF85_0000 | (back as u32 & 0xFFFF)]);
    w.push(S_ENDPGM);
    w
}

#[test]
fn the_loop_programs_are_what_their_comments_say() {
    let w = looped(
        &[V_LSHLREV_V1_2_V0, READFIRSTLANE_S21_V0],
        &[DS_WRITE_V1_V0, DS_READ_V2_V1_4].concat(),
        S_CMP_LT_S20_S21,
    );
    let code: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let all = crate::gfx10::decode(&code)
        .unwrap()
        .iter()
        .map(|i| i.text(true))
        .collect::<Vec<_>>()
        .join("\n");
    for want in [
        "v_readfirstlane_b32 s21, v0",
        "s_mov_b32 s20, 0",
        "ds_write_b32 v1, v0",
        "ds_read_b32 v2, v1 offset:4",
        "s_add_u32 s20, s20, 1",
        "s_cmp_lt_u32 s20, s21",
        "s_cbranch_scc1",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
    let w = looped(&[], &[], S_CMP_LT_S20_4);
    let code: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let all = crate::gfx10::decode(&code)
        .unwrap()
        .iter()
        .map(|i| i.text(true))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(all.contains("s_cmp_lt_u32 s20, 4"), "{all}");
}

#[test]
fn lds_in_a_loop_on_a_scalar_count_syncs_inside_the_loop() {
    // Each pass writes, then reads what another lane wrote: a barrier
    // before the read, and one before the write, which the last pass's read
    // of another lane must not miss.
    let w = looped(
        &[V_LSHLREV_V1_2_V0],
        &[DS_WRITE_V1_V0, DS_READ_V2_V1_4].concat(),
        S_CMP_LT_S20_4,
    );
    let p = wave64(&w);
    assert!(p.blocks[1].insts[0].name().starts_with("ds_write"));
    assert_eq!(barriers_at(&p).unwrap(), [(1, 0), (1, 1)]);
    assert_eq!(split_barriers(&w, 64, true), 2);
    assert_eq!(lowered(&w, 64, true).wave_size, None);
}

#[test]
fn lds_in_a_loop_on_a_lane_value_gets_no_barrier() {
    // The count comes from a lane (`v_readfirstlane`): the host waves need
    // not agree on it, so no barrier can go in the loop.
    let w = looped(
        &[V_LSHLREV_V1_2_V0, READFIRSTLANE_S21_V0],
        &[DS_WRITE_V1_V0, DS_READ_V2_V1_4].concat(),
        S_CMP_LT_S20_S21,
    );
    assert!(barriers_at(&wave64(&w)).is_none());
    assert_eq!(split_barriers(&w, 64, true), 0);
    // A loop on a lane's own condition (`s_cbranch_vccnz`) neither.
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.extend([
        0x7D88_0480, // v_cmp_gt_u32 vcc, 0, v2
        0xBF87_FFFA, // s_cbranch_vccnz (back to the write)
        S_ENDPGM,
    ]);
    assert!(barriers_at(&wave64(&w)).is_none());
}

/// `v_readfirstlane_b32 s20, v0`, then `links` of `s_add_u32 s20, s20, 1`
/// and a branch on s20 around an LDS write before a read: a chain of scalar
/// code from a value the host waves need not compute alike.
fn scalar_chain(links: usize) -> Vec<u32> {
    let mut w = vec![V_LSHLREV_V1_2_V0, 0x7E28_0500];
    w.extend(std::iter::repeat_n(S_ADD_S20_1, links));
    w.extend([0xBF06_8014, 0xBF85_0002]); // s_cmp_eq_u32 s20, 0; s_cbranch_scc1
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    w
}

/// [`super::in_step`] works the fixed point out in a few sweeps, however
/// long a chain of scalar code from a value the waves need not compute alike
/// is, and gives the answer of narrowing the whole set a round at a time
/// ([`super::barriers::in_step_reference`]), which takes a round per link.
#[test]
fn in_step_takes_few_sweeps_over_a_long_scalar_chain() {
    for links in [0, 1, 40, 2000] {
        let p = wave64(&scalar_chain(links));
        let st = structure::structure(&p).unwrap();
        let (step, sweeps) = super::barriers::in_step_sweeps(&p, &st);
        assert!(sweeps <= 2, "{links} links: {sweeps} sweeps");
        assert_eq!(step, super::barriers::in_step_reference(&p, &st), "{links} links");
        // The write under the branch on s20 is not in step; the read after
        // the join is.
        let write = (0..p.blocks.len())
            .find(|&b| p.blocks[b].insts.iter().any(|i| i.name().starts_with("ds_write")))
            .unwrap();
        let read = (0..p.blocks.len())
            .find(|&b| p.blocks[b].insts.iter().any(|i| i.name().starts_with("ds_read")))
            .unwrap();
        assert!(!step[write] && step[read], "{links} links: {step:?}");
    }
}

/// A loop whose counter enters from a scalar load (alike in every wave) and
/// comes round from the loop's own scalar code is in step; coming round from
/// a lane (`v_readfirstlane`) it is not. Programs from scalar sources,
/// chains and branches or loops on them give the reference's answer too.
#[test]
fn in_step_matches_the_reference_on_loops_and_generated_programs() {
    const LOAD_S20: [u32; 3] = [0xF400_0500, 0xFA00_0000, 0xBF8C_C07F]; // s_load_dword s20, s[0:1]
    const READ_S20_V2: u32 = 0x7E28_0502; // v_readfirstlane_b32 s20, v2
    for (back, in_step) in [(S_ADD_S20_1, true), (READ_S20_V2, false)] {
        let mut w = vec![V_LSHLREV_V1_2_V0];
        w.extend(LOAD_S20);
        let body = [&DS_WRITE_V1_V0[..], &DS_READ_V2_V1_4, &[back, S_CMP_LT_S20_4]].concat();
        w.extend(&body);
        w.extend([0xBF85_0000 | (-(body.len() as i32 + 1) as u32 & 0xFFFF), S_ENDPGM]);
        let p = wave64(&w);
        let st = structure::structure(&p).unwrap();
        let step = super::in_step(&p, &st);
        let body = (0..p.blocks.len())
            .find(|&b| p.blocks[b].insts.iter().any(|i| i.name().starts_with("ds_write")))
            .unwrap();
        assert!(!p.blocks[body].phis.is_empty(), "the counter's phi");
        assert_eq!(step[body], in_step, "{step:?}");
        assert_eq!(step, super::barriers::in_step_reference(&p, &st));
    }
    let sources: [&[u32]; 3] = [&[S_MOV_S20_0], &[0x7E28_0500], &LOAD_S20];
    for source in sources {
        for links in [0, 1, 7] {
            for looped_too in [false, true] {
                let mut w = vec![V_LSHLREV_V1_2_V0];
                w.extend(source);
                w.extend(std::iter::repeat_n(S_ADD_S20_1, links));
                w.extend([0xBF06_8014, 0xBF85_0002]); // s_cmp_eq_u32 s20, 0; s_cbranch_scc1
                w.extend(DS_WRITE_V1_V0);
                let mut w = if looped_too {
                    looped(&w, &[DS_READ_V2_V1_4, DS_WRITE_V1_V0].concat(), S_CMP_LT_S20_S21)
                } else {
                    w.extend(DS_READ_V2_V1_4);
                    w.push(S_ENDPGM);
                    w
                };
                if looped_too {
                    w.insert(1, READFIRSTLANE_S21_V0);
                }
                let p = wave64(&w);
                let st = structure::structure(&p).unwrap();
                assert_eq!(
                    super::barriers::in_step_sweeps(&p, &st).0,
                    super::barriers::in_step_reference(&p, &st),
                    "{source:x?}, {links} links, loop {looped_too}"
                );
            }
        }
    }
}

/// Time of [`super::in_step`] on [`scalar_chain`]s. Run with `cargo test
/// --release -p gdk-shader bench_in_step -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark: cargo test --release -p gdk-shader bench_in_step -- --ignored --nocapture"]
fn bench_in_step() {
    for links in [500, 2000, 5000] {
        let p = wave64(&scalar_chain(links));
        let st = structure::structure(&p).unwrap();
        let (t, mut runs) = (std::time::Instant::now(), 0u32);
        while runs < 3 || t.elapsed().as_millis() < 300 {
            std::hint::black_box(super::in_step(&p, &st));
            runs += 1;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / f64::from(runs);
        println!("in_step, chain of {links}: {ms:.3} ms over {runs}");
    }
}

#[test]
fn a_write_after_another_lanes_read_syncs_before_it() {
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    assert_eq!(barriers_at(&wave64(&w)).unwrap(), [(0, 2), (0, 3), (0, 4)]);
}

const DS_WRITE_V1_V0_4: [u32; 2] = [0xD834_0004, 0x0000_0001]; // ds_write_b32 v1, v0 offset:4

#[test]
fn a_write_after_another_lanes_write_syncs_before_it_as_the_mode_asks() {
    // Lane l writes dwords l and l + 1, then reads l + 1: lane l + 1's first
    // write and lane l's second hit one dword, and the console keeps the
    // second.
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_WRITE_V1_V0_4);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    let p = wave64(&w);
    assert_eq!(
        barriers_in(&p, LdsBarriers::Needed, false).unwrap(),
        [(0, 3)]
    );
    assert_eq!(
        barriers_in(&p, LdsBarriers::WriteAfterWrite, false).unwrap(),
        [(0, 2), (0, 3)]
    );
    assert_eq!(
        barriers_in(&p, LdsBarriers::All, false).unwrap(),
        [(0, 2), (0, 3)]
    );
    // The mode reaches the lowering.
    assert_eq!(
        lowered_in(&w, 64, true, LdsBarriers::Needed).split_barriers,
        1
    );
    assert_eq!(
        lowered_in(&w, 64, true, LdsBarriers::WriteAfterWrite).split_barriers,
        2
    );
    // Two reads need nothing between them; only `All` puts one there.
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    let p = wave64(&w);
    assert_eq!(
        barriers_in(&p, LdsBarriers::WriteAfterWrite, false).unwrap(),
        [(0, 2)]
    );
    assert_eq!(
        barriers_in(&p, LdsBarriers::All, false).unwrap(),
        [(0, 2), (0, 3)]
    );
}

#[test]
fn a_write_after_a_divergent_write_syncs_at_the_join() {
    // Lanes with v0 = 0 write, then all lanes write and read.
    let mut w = vec![V_LSHLREV_V1_2_V0, SAVE_EXEC, CMPX_V0_EQ_0, skip(2)];
    w.extend(DS_WRITE_V1_V0_4);
    w.push(RESTORE_EXEC);
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    let p = wave64(&w);
    let needed = barriers_in(&p, LdsBarriers::Needed, false).unwrap();
    let waw = barriers_in(&p, LdsBarriers::WriteAfterWrite, false).unwrap();
    let name = |&(b, i): &(usize, usize)| p.blocks[b].insts[i].name();
    assert_eq!(needed.iter().map(name).collect::<Vec<_>>(), ["ds_read_b32"]);
    assert_eq!(
        waw.iter().map(name).collect::<Vec<_>>(),
        ["ds_write_b32", "ds_read_b32"]
    );
    let (b, _) = waw[0];
    assert_eq!(p.blocks[b].preds.len(), 2, "the join");
}

/// No mode refuses a program another orders, or orders one another
/// refuses, strict or not: a write after a write in divergent code stays
/// as it was.
#[test]
fn every_mode_refuses_what_the_needed_barriers_refuse() {
    let under_branch = |body: &[u32]| {
        let mut w = vec![
            V_LSHLREV_V1_2_V0,
            SAVE_EXEC,
            CMPX_V0_EQ_0,
            skip(body.len() as u32),
        ];
        w.extend(body);
        w.push(RESTORE_EXEC);
        w.push(S_ENDPGM);
        w
    };
    let lane_loop = looped(
        &[V_LSHLREV_V1_2_V0, READFIRSTLANE_S21_V0],
        &[DS_WRITE_V1_V0, DS_READ_V2_V1_4].concat(),
        S_CMP_LT_S20_S21,
    );
    let programs = [
        under_branch(&[DS_WRITE_V1_V0, DS_READ_V2_V1_4].concat()),
        under_branch(&[DS_READ_V2_V1_4, DS_WRITE_V1_V0].concat()),
        under_branch(&[DS_WRITE_V1_V0, DS_WRITE_V1_V0_4].concat()),
        lane_loop,
    ];
    for w in programs {
        let p = wave64(&w);
        for strict in [false, true] {
            let needed = barriers_in(&p, LdsBarriers::Needed, strict).is_some();
            for mode in [LdsBarriers::WriteAfterWrite, LdsBarriers::All] {
                assert_eq!(
                    barriers_in(&p, mode, strict).is_some(),
                    needed,
                    "{mode:?}, strict {strict}"
                );
            }
        }
    }
}

#[test]
fn a_read_before_divergent_writes_syncs_where_all_lanes_run() {
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_READ_V2_V1_4);
    w.extend([SAVE_EXEC, CMPX_V0_EQ_0, skip(2)]);
    w.extend(DS_WRITE_V1_V0);
    w.push(RESTORE_EXEC);
    w.push(S_ENDPGM);
    let p = wave64(&w);
    assert_eq!(barriers_at(&p).unwrap(), [(0, p.blocks[0].insts.len())]);
    // A write after a read, both under the branch: no barrier can go
    // there, and the program runs as before.
    let mut w = vec![V_LSHLREV_V1_2_V0, SAVE_EXEC, CMPX_V0_EQ_0, skip(4)];
    w.extend(DS_READ_V2_V1_4);
    w.extend(DS_WRITE_V1_V0);
    w.push(RESTORE_EXEC);
    w.push(S_ENDPGM);
    assert_eq!(barriers_at(&wave64(&w)).unwrap(), []);
}

#[test]
fn ds_bpermute_wave64_preserves_32_lane_half() {
    // Without reading v0 (`thread_id`), only the wave64 half-wave base
    // (`lane_index & !31`) introduces `dx.op.waveGetLaneIndex`.
    let words = [
        0x7E02_02FF,
        0x0000_0104, // v_mov_b32 v1, 0x104
        0x7E04_0285, // v_mov_b32 v2, 5
        0xDACC_000C,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2 offset:12
        0x7E00_0503, // v_readfirstlane_b32 s0, v3
        0xBF07_8000, // s_cmp_lg_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for wave64 in [false, true] {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [if wave64 { 64 } else { 32 }, 1, 1],
            }),
            code: code.clone(),
        };
        let p = ir::build(&native.code, wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let lowered = lower(&Parts {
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
            halves_local: Default::default(),
            mac: Default::default(),
            atomic_lock_rounds: false,
        atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: false,
            view_marks: false,
        })
        .unwrap();
        assert!(lowered.wave_ops);
        assert_eq!(lowered.uses_lane_index, wave64, "wave64={wave64}");
        assert_eq!(lowered.has_half_wave_mask, wave64, "wave64={wave64}");
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            let mut dxil = lowered.dxil;
            v.validate(&mut dxil).unwrap();
        }
    }
}

fn lower_ps_for_early_z(
    extra: &[u32],
    export: [u32; 2],
    outputs: Vec<crate::emit::container::SigElement>,
    db_shader_control: u32,
    view_marks: bool,
) -> Lowered {
    use crate::native::{HwStage, NativeProgram, RootParam, RootType, StageIo};
    const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0302, // s_load_dwordx8 s[12:19], s[4:5], 32
        0xFA00_0020,
        S_WAITCNT_ALL,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xF000_1F08, // image_load v[2:5], v[0:1], s[12:19] dmask:0xf dim:2D unorm
        0x0003_0200,
        S_WAITCNT_ALL,
    ];
    w.extend_from_slice(extra);
    w.extend_from_slice(&export);
    w.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control,
            cb_shader_mask: 0,
            patches: Vec::new(),
        },
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = crate::structure::structure(&p).expect("structure");
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = crate::io::raise(&p, &native).expect("io::raise");
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs,
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        halves_local: Default::default(),
        mac: Default::default(),
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        host_wave32: false,
        view_marks,
    })
    .expect("lower")
}

#[test]
fn pixel_shader_with_only_read_marks_enables_early_depth_stencil() {
    let lowered = lower_ps_for_early_z(&[], [0xF800_180F, 0x0504_0302], Vec::new(), 0, true);
    assert!(lowered.view_marks);
    assert!(lowered.early_depth_stencil);
    #[cfg(windows)]
    if let Ok(mut v) = crate::emit::validator::Validator::load(
        crate::emit::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut lowered.dxil.clone()).unwrap();
    }
}

#[test]
fn pixel_shader_skips_early_depth_stencil_with_discard_depth_or_uav() {
    // 1. No view_marks -> no injected UAV, no need for ForceEarlyDepthStencil.
    let no_marks = lower_ps_for_early_z(&[], [0xF800_180F, 0x0504_0302], Vec::new(), 0, false);
    assert!(!no_marks.early_depth_stencil);

    // 2. Depth export (exp mrtz v2, off, off, off done vm).
    let depth_out = vec![crate::emit::container::SigElement {
        name: "SV_Depth".into(),
        index: 0,
        kind: 17,
        comp: 9,
        interp: 0,
        row: None,
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    }];
    let depth = lower_ps_for_early_z(&[], [0xF800_1881, 0x0000_0002], depth_out, 0, true);
    assert!(!depth.early_depth_stencil);

    // 3. Stencil / POPS (db_shader_control bit 16).
    let pops = lower_ps_for_early_z(&[], [0xF800_180F, 0x0504_0302], Vec::new(), 1 << 16, true);
    assert!(!pops.early_depth_stencil);

    // 4. Conditional discard (divergent forward exit to `exp null done`).
    let discard = lower_ps_for_early_z(
        &[
            0xBE88_037E, // s_mov_b32 s8, exec_lo
            0x7C22_0480, // v_cmpx_lt_f32 exec, 0, v2
            0x8A08_7E08, // s_andn2_b32 s8, s8, exec_lo
            0xBF84_0004, // s_cbranch_scc0 -> kill (past s_mov + exp mrt0 + s_endpgm)
            0xBEFE_0308, // s_mov_b32 exec_lo, s8
            0xF800_180F, // exp mrt0 v2, v3, v4, v5 done vm
            0x0504_0302,
            S_ENDPGM,
        ],
        [0xF800_1890, 0x0000_0000], // kill: exp null done vm
        Vec::new(),
        0,
        true,
    );
    assert!(!discard.early_depth_stencil);

    // 5. Title UAV store (`buffer_store_dword` through heap slot 2).
    let uav = lower_ps_for_early_z(
        &[
            0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 64
            0xFA00_0040,
            0xBF8C_0000, // s_waitcnt lgkmcnt(0)
            0xE070_0000, // buffer_store_dword v2, off, s[8:11], 0
            0x8002_0000,
        ],
        [0xF800_180F, 0x0504_0302],
        Vec::new(),
        0,
        true,
    );
    assert!(!uav.early_depth_stencil);
}

/// GLOBAL `op` with address `s[saddr:saddr+1] + vaddr + offset`.
const fn global(op: u32, vdst: u8, vaddr: u8, saddr: u8, offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (offset & 0xFFF),
        vaddr as u32 | (saddr as u32) << 16 | (vdst as u32) << 24,
    ]
}

/// Lowers a one-thread compute program with a pointer to title memory in
/// root constants s[0:1] (and s2, s3), the raw UAV of table entry 0 (s4) in
/// s[8:11], around `body`.
fn lower_memory(body: &[u32]) -> Lowered {
    lower_memory_mac(body, Default::default())
}

/// [`lower_memory`] with the Mac line's switches `mac`.
fn lower_memory_mac(body: &[u32], mac: super::Mac) -> Lowered {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    let constants = RootParam {
        sgprs: 4,
        ..root(RootType::Constants, 0, 0)
    };
    let buffer = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let l = lower_mac(
        &words,
        vec![constants, root(RootType::Table, 4, 1)],
        vec![buffer],
        false,
        mac,
    )
    .expect("lower");
    assert!(l.memory);
    l
}

/// Each title-memory access reads the page table twice, its level-1 entry
/// and then the page's entry (view and start in one load), and the null
/// pair's view, the same for all, is read once in the entry block: here
/// two loads behind a branch from it.
#[test]
fn the_null_pair_is_read_once_in_the_entry_block() {
    let mut w = vec![
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        0xBF85_000A, // s_cbranch_scc1 -> s_endpgm
        0x7E02_0280, // v_mov_b32 v1, 0
    ];
    w.extend(global(0x0C, 2, 1, 0, 0)); // global_load_dword v2, v1, s[0:1]
    w.extend(global(0x0C, 3, 1, 0, 0x100));
    w.push(0xBF8C_0000); // s_waitcnt
    w.extend([0xE070_0000, 0x8002_0200]); // buffer_store_dword v2, off, s[8:11], 0
    w.extend([0xE070_0004, 0x8002_0300]); // v3 at 4
    let l = lower_memory(&w);
    let [loads, table] = &l.raw_loads;
    assert_eq!(table.len(), 1 + 2 * 2, "{table:?}");
    assert_eq!(loads.len(), 1 + 2 * 3, "{loads:?}");
    assert_eq!(table.iter().filter(|&&b| b == 0).count(), 1, "{table:?}");
    assert_eq!(loads.iter().filter(|&&b| b == 0).count(), 1, "{loads:?}");
}

/// `image_bvh_intersect_ray` of the pointer and ray in s2 and s3 through
/// a descriptor based at the pointer in s[0:1], its result stored; lowered
/// with `mac`.
fn bvh_node_test(mac: super::Mac) -> Lowered {
    // The descriptor in s[12:15], based at the pointer.
    let mut w = vec![
        0x908C_8800, // s_lshr_b64 s[12:13], s[0:1], 8
        0x880D_FF0D, // s_or_b32 s13, s13, 0x80000000
        0x8000_0000,
        0xBE8E_03C1, // s_mov_b32 s14, -1
        0xBE8F_03FF, // s_mov_b32 s15: type 8, barycentrics, no bound
        8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
    ];
    // v2..v12: the node pointer and the ray, from s2 and s3.
    w.extend((0..11u32).map(|k| 0x7E00_0200 | (2 + k) << 17 | (2 + k % 2)));
    // image_bvh_intersect_ray v[20:23], v[2:12], s[12:15]
    w.extend([0xF198_9F01, 20 << 8 | (12 >> 2) << 16 | 2]);
    // buffer_store_dwordx4 v[20:23], off, s[8:11], 0
    w.extend([0xE078_0000, 0x8002_1400]);
    lower_memory_mac(&w, mac)
}

/// A BVH node test reads the node (its page-table lookup and its loads) in
/// a block only lanes at a triangle or box node run, never in the entry
/// block where every lane would; with `Mac::no_bvh_node_guard`, as before,
/// it reads it there. The same loads either way, and the guard adds one
/// branch of its own: box and triangle are one exclusive branch instead
/// of two guards.
#[test]
fn a_bvh_node_is_read_only_for_a_triangle_or_a_box() {
    let guarded = bvh_node_test(super::Mac::default());
    let before = bvh_node_test(super::Mac {
        no_bvh_node_guard: true,
        ..Default::default()
    });
    let [loads, table] = &guarded.raw_loads;
    let [old_loads, old_table] = &before.raw_loads;
    assert_eq!(loads.len(), old_loads.len(), "{loads:?} {old_loads:?}");
    assert_eq!(table.len(), old_table.len(), "{table:?} {old_table:?}");
    // The null pair's view, read once in the entry block either way.
    assert_eq!(old_table[..3], [0; 3], "{old_table:?}");
    assert_eq!(table[0], 0, "{table:?}");
    assert!(table[1..].iter().all(|&b| b != 0), "{table:?}");
    assert_eq!(loads.iter().filter(|&&b| b == 0).count(), 1, "{loads:?}");
    println!(
        "BVH node test: DXIL instructions {} -> {}, blocks {} -> {}, branches {} -> {}",
        before.shape.instructions,
        guarded.shape.instructions,
        before.shape.blocks,
        guarded.shape.blocks,
        before.shape.branches,
        guarded.shape.branches
    );
    assert!(guarded.shape.branches <= before.shape.branches + 1);
}

/// The shorter box test (the default) runs fewer instructions than the one
/// before (`Mac::no_bvh_short_box`), but for a branch of its own that only
/// rays with an inverse direction of 0 or NaN take, and loads the same; that
/// both give the same words is `bvh_tests`'.
#[test]
fn the_shorter_box_test_has_one_branch_more_and_the_same_loads() {
    let short = bvh_node_test(super::Mac::default());
    let before = bvh_node_test(super::Mac {
        no_bvh_short_box: true,
        ..Default::default()
    });
    println!("BVH node test: DXIL instructions {} -> {}", before.shape.instructions, short.shape.instructions);
    assert_eq!(short.shape.branches, before.shape.branches + 1);
    let loads = |l: &super::Lowered| l.raw_loads.clone().map(|of| of.len());
    assert_eq!(loads(&short), loads(&before));
}

/// A box32 node's last 48 bytes are read through its first 64 bytes'
/// page-table lookup, and looked up again only in lanes whose node starts
/// in the last 64 bytes of a page (`raw_load_past`): the head's lookup
/// (in the entry block with `Mac::no_bvh_node_guard`, else in the block
/// of lanes at a triangle or box node) and the null pair's view in the
/// entry block, then the head's 16 dwords and the tail's 12 through that
/// lookup, and the second lookup in a block of its own.
#[test]
fn a_box32_nodes_tail_reuses_its_heads_lookup() {
    for no_bvh_node_guard in [true, false] {
        let l = bvh_node_test(super::Mac {
            no_bvh_node_guard,
            ..Default::default()
        });
        let [loads, table] = &l.raw_loads;
        let at = |b: usize| loads.iter().filter(|&&x| x == b).count();
        assert_eq!(table.len(), 1 + 2 + 2, "{table:?}");
        assert_eq!(loads.len(), 1 + (2 + 4) + 3 + (2 + 3), "{loads:?}");
        let head = if no_bvh_node_guard { 0 } else { table[1] };
        assert_eq!(table[0], 0, "{table:?}");
        assert_eq!(table[1..3], [head; 2], "{table:?}");
        let again = table[3];
        assert!(table[4] == again && at(again) == 2, "{loads:?} {table:?}");
        let through_head = loads.iter().filter(|&&b| b != 0 && b < again);
        assert_eq!(through_head.count(), 4 + 3 + if head != 0 { 2 } else { 0 }, "{loads:?} {table:?}");
    }
}

/// Mac: `s_buffer_load_dword<x4|x8|x16>` (by `count`) at byte `offset` (the
/// immediate) of a raw SRV at table dword 0 (s0), each dword stored to the
/// raw UAV at table dword 4 so all are read, lowered with
/// `Mac::wide_loads` = `wide`: the `rawBufferLoad` calls, as their offset
/// and mask (after 64bitMango 759c4d6b's test).
fn scalar_load_raw_loads(count: u32, offset: i32, wide: bool) -> Vec<(Option<u32>, Option<u32>)> {
    let op = match count {
        4 => 10,
        8 => 11,
        16 => 12,
        _ => unreachable!(),
    };
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF400_0404 | (op << 18),
        0xFA00_0000 | (offset as u32 & 0x1F_FFFF), // s_buffer_load_dword<x4|x8|x16> s[16:..], s[8:11], <offset>
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    for k in 0..count {
        words.extend([
            0x7E02_0210 + k,       // v_mov_b32 v1, s<16 + k>
            0xE070_0000 | (4 * k), // buffer_store_dword v1, off, s[12:15], 0 offset:<4k>
            0x8003_0100,
        ]);
    }
    words.push(S_ENDPGM);
    let view = |kind, table_offset_dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    let mac = super::Mac {
        wide_loads: wide,
        ..Default::default()
    };
    let l = lower_mac(
        &words,
        vec![root(RootType::Table, 0, 0)],
        vec![view(ResourceType::Srv, 0), view(ResourceType::Uav, 4)],
        false,
        mac,
    );
    // The SRV's loads only: the stores read nothing.
    l.unwrap().raw_load_args
}

/// The offset of every dword `calls` (as [`scalar_load_raw_loads`] gives
/// them) read, in order.
fn dword_offsets(calls: &[(Option<u32>, Option<u32>)]) -> Vec<u32> {
    calls
        .iter()
        .flat_map(|&(at, mask)| {
            let (at, mask) = (at.unwrap(), mask.unwrap());
            (0..4)
                .filter(move |k| mask >> k & 1 != 0)
                .map(move |k| at.wrapping_add(4 * k))
        })
        .collect()
}

/// Float minimum and maximum atomics translate with and without their old
/// value, into title memory and through a buffer view, as two integer
/// atomics each; the 64-bit forms are refused.
#[test]
fn float_minimum_and_maximum_atomics_lower_with_their_old_value() {
    let atomic = |op: u32, buffer: bool, glc: u32| {
        let (layout, used) = pointers_and_a_uav();
        let mut words = vec![0xBE85_0380]; // s_mov_b32 s5, 0
        words.extend(s_load(2, 8, 4, 0)); // s_load_dwordx4 s[8:11], s[4:5], 0
        words.push(0x7E02_0202); // v_mov_b32 v1, s2
        words.extend(if buffer {
            // buffer_atomic v1, off, s[8:11], 0
            [0xE000_0000 | op << 18 | glc << 14, 0x8002_0100]
        } else {
            let [w, operands] = global_data(op, 1, 0, 1, 0);
            [w | glc << 16, operands]
        });
        words.extend([
            0xE070_0004, // buffer_store_dword v1, off, s[8:11], 0 offset:4
            0x8002_0100,
            S_ENDPGM,
        ]);
        lower_with(&words, layout, used)
    };
    for op in [63, 64] {
        for (buffer, glc) in [(false, 0), (false, 1), (true, 0), (true, 1)] {
            let atomics = |op| match atomic(op, buffer, glc) {
                Ok(l) => l.shape.atomics.len(),
                Err(e) => panic!("{op}, {buffer}, {glc}: {e}"),
            };
            // Title memory's page marks are atomics too: one more than an
            // integer minimum (smin) has.
            assert_eq!(atomics(op), atomics(53) + 1, "{op}, {buffer}, {glc}");
        }
    }
    for op in [62, 95, 96] {
        assert!(atomic(op, false, 1).is_err() && atomic(op, true, 1).is_err(), "{op}");
    }
}

/// `buffer_atomic_sub` adds the negation of its operand, as the global form
/// does, with and without the old value.
#[test]
fn a_buffer_atomic_subtraction_adds_the_negation() {
    for (op, value) in [(0x32, 5), (0x33, 5u32.wrapping_neg())] {
        for glc in [0, 1] {
            let (layout, used) = pointers_and_a_uav();
            let mut words = vec![0xBE85_0380]; // s_mov_b32 s5, 0
            words.extend(s_load(2, 8, 4, 0)); // s_load_dwordx4 s[8:11], s[4:5], 0
            words.extend([
                0x7E02_0285, // v_mov_b32 v1, 5
                0xE000_0000 | op << 18 | glc << 14,
                0x8002_0100, // buffer_atomic_<add|sub> v1, off, s[8:11], 0
                0xE070_0004,
                0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:4
                S_ENDPGM,
            ]);
            let l = lower_with(&words, layout, used).unwrap_or_else(|e| panic!("{op:#x}: {e}"));
            assert_eq!(l.atomic_constants, [(Some(0), Some(value))], "{op:#x}, glc {glc}");
        }
    }
}

/// The carry into a vector sum may be a mask no compare made, as a select's
/// may: a constant, and SCC spread over the lanes.
#[test]
fn a_carry_in_may_be_a_mask_made_by_scalar_code() {
    for wave64 in [false, true] {
        let spread = if wave64 { 0x85EA_80C1 } else { 0x856A_80C1 };
        for (what, mask, carry) in [
            ("s_mov vcc, -1", vec![if wave64 { 0xBEEA_04C1 } else { 0xBEEA_03C1 }], 1),
            ("s_mov vcc, 0", vec![if wave64 { 0xBEEA_0480 } else { 0xBEEA_0380 }], 0),
            ("s_cselect vcc, -1, 0, SCC set", vec![0xBF06_8080, spread], 1),
            ("s_cselect vcc, -1, 0, SCC clear", vec![0xBF06_8180, spread], 0),
        ] {
            // v_<add|sub|subrev>_co_ci_u32 v1, vcc, 5, v1, vcc
            for (op, sum) in [(0x28, 5 + 9 + carry), (0x29, 5 - 9 - carry), (0x2A, 9 - 5 - carry)] {
                let (layout, used) = pointers_and_a_uav();
                let mut words = vec![0xBE85_0380]; // s_mov_b32 s5, 0
                words.extend(s_load(2, 8, 4, 0)); // s_load_dwordx4 s[8:11], s[4:5], 0
                words.push(0x7E02_0289); // v_mov_b32 v1, 9
                words.extend(&mask);
                words.extend([
                    op << 25 | 1 << 17 | 1 << 9 | 133,
                    0xE070_0000,
                    0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
                    S_ENDPGM,
                ]);
                let l = lower_wave(&words, layout, used, wave64)
                    .unwrap_or_else(|e| panic!("{what}, {op:#x}, wave64 {wave64}: {e}"));
                let sum = Some(sum as u32);
                assert_eq!(l.stored_constants, [sum], "{what}, {op:#x}, wave64 {wave64}");
            }
        }
    }
}

/// Mac: with `wide_loads`, the dwords of one scalar load are read four a
/// call; without it, a call each.
#[test]
fn the_dwords_of_one_scalar_load_are_read_four_a_call_when_wide() {
    for count in [4, 8, 16] {
        let wide = scalar_load_raw_loads(count, 0, true);
        assert_eq!(wide.len(), count as usize / 4, "{count} dwords, wide: {wide:x?}");
        assert!(wide.iter().all(|&(_, mask)| mask == Some(0xF)), "{wide:x?}");
        let narrow = scalar_load_raw_loads(count, 0, false);
        assert_eq!(narrow.len(), count as usize, "{count} dwords, a call each");
        assert_eq!(dword_offsets(&wide), dword_offsets(&narrow), "{count} dwords: the same bytes");
    }
}

/// Mac: a load whose dwords wrap past 32 bits (`0xffff_fffc` plus 4 is 0
/// for a call a dword) reads its wrapping group a dword a call, at the
/// offsets the lowering without the switch reads; the groups after it,
/// and a load whose last dword is at `0xffff_fffc`, four a call.
#[test]
fn a_scalar_load_wrapping_past_32_bits_is_read_a_dword_a_call() {
    // (dwords, the calls the switch makes)
    for (count, calls) in [(4, 4), (8, 5), (16, 7)] {
        let narrow = scalar_load_raw_loads(count, -4, false);
        let wide = scalar_load_raw_loads(count, -4, true);
        let offsets: Vec<u32> = (0..count).map(|k| (4 * k).wrapping_sub(4)).collect();
        assert_eq!(dword_offsets(&narrow), offsets, "{count} dwords, a call each");
        assert_eq!(dword_offsets(&wide), offsets, "{count} dwords, wide");
        assert_eq!(wide.len(), calls, "{count} dwords, wide: {wide:x?}");
    }
    // Its last dword at 0xffff_fffc, its bytes below 2^32: one call.
    let wide = scalar_load_raw_loads(4, -16, true);
    assert_eq!(wide, [(Some(0xffff_fff0), Some(0xF))]);
}

/// The root constants holding two title-memory pointers (`s[0:1]`,
/// `s[2:3]`) and a table holding a UAV (`s4`).
fn pointers_and_a_uav() -> (Vec<RootParam>, Vec<UsedResource>) {
    let layout = vec![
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
    ];
    let used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    }];
    (layout, used)
}

/// `s_load_dword*` (`op` 0-4: 1 to 16 dwords) into `s[sdata..]` from
/// `s[sbase:sbase+1] + offset`.
fn s_load(op: u32, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | op << 18 | u32::from(sdata) << 6 | u32::from(sbase) >> 1,
        0xFA00_0000 | offset,
    ]
}

/// GLOBAL `op` with address `s[saddr:saddr+1] + vaddr`, data from `data`,
/// result to `vdst`.
fn global_data(op: u32, vdst: u8, vaddr: u8, data: u8, saddr: u8) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14,
        u32::from(vaddr) | u32::from(data) << 8 | u32::from(saddr) << 16 | u32::from(vdst) << 24,
    ]
}

/// A program that reads `count` dwords from title memory at the pointer in
/// `s[0:1]` (`s_load_dword*` where `scalar`, else `global_load_dword*`)
/// and stores each to the UAV in its table, so none is unused; lowered
/// with `mac`.
fn title_memory_load(count: u8, scalar: bool, mac: super::Mac) -> Lowered {
    let op = count.trailing_zeros();
    let mut w = vec![0xBE85_0380]; // s_mov_b32 s5, 0: the table at s4
    w.extend(s_load(2, 8, 4, 0)); // s[8:11]: the UAV
    w.push(0x7E00_0280); // v_mov_b32 v0, 0
    if scalar {
        w.extend(s_load(op, 16, 0, 0)); // s[16:]: the dwords
    } else {
        // global_load_dword (12), x2 (13), x3 (15), x4 (14) into v[1:]
        let op = [12, 13, 15, 14][usize::from(count) - 1];
        w.extend(global_data(op, 1, 0, 0, 0));
    }
    w.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    for k in 0..count {
        let v = if scalar {
            w.push(0x7E00_0000 | 20 << 17 | 1 << 9 | (16 + u32::from(k))); // v_mov_b32 v20, s(16+k)
            20
        } else {
            1 + u32::from(k)
        };
        // buffer_store_dword v, off, s[8:11], 0 offset:4k
        w.extend([0xE070_0000 | (4 * u32::from(k)), 0x8002_0000 | v << 8]);
    }
    w.push(S_ENDPGM);
    let (layout, used) = pointers_and_a_uav();
    lower_mac(&w, layout, used, false, mac).expect("lower")
}

/// A program that stores `count` dwords (`global_store_dword*`) at the
/// title-memory pointer in `s[2:3]`; lowered with `mac`.
fn title_memory_store(count: u8, mac: super::Mac) -> Lowered {
    let mut w = vec![0x7E00_0280]; // v_mov_b32 v0, 0
    for k in 0..count {
        // v_mov_b32 v(1+k), k + 1 (inline constants 129 on)
        w.push(0x7E00_0000 | (1 + u32::from(k)) << 17 | 1 << 9 | (129 + u32::from(k)));
    }
    // global_store_dword (28), x2 (29), x3 (31), x4 (30) from v[1:]
    let op = [28, 29, 31, 30][usize::from(count) - 1];
    w.extend(global_data(op, 0, 0, 1, 2));
    w.push(S_ENDPGM);
    let (layout, used) = pointers_and_a_uav();
    lower_mac(&w, layout, used, false, mac).expect("lower")
}

/// The split's own `Mac`: off with `whole`.
fn page_split(whole: bool) -> super::Mac {
    super::Mac {
        no_page_split: whole,
        ..Default::default()
    }
}

/// Mac (`pages`, after larp 9150c78a5): a load of 2 to 16 dwords from title
/// memory that may cross a 64 KiB page gains the next page's lookup (its
/// level-1 block and its entry, two loads of the page table) and a
/// one-dword load of each dword past the first, all in a block apart from
/// the first lookup's, which only lanes whose load crosses run; the load
/// itself is as without the split. A one-dword load gains nothing.
#[test]
fn a_title_memory_load_looks_up_the_next_page_only_where_it_crosses() {
    for (count, scalar) in [
        (2, false),
        (3, false),
        (4, false),
        (2, true),
        (4, true),
        (8, true),
        (16, true),
    ] {
        let label = format!("{count} dwords, scalar {scalar}");
        let whole = title_memory_load(count, scalar, page_split(true));
        let split = title_memory_load(count, scalar, page_split(false));
        assert!(whole.memory && split.memory, "{label}");
        let [loads, table] = &split.raw_loads;
        assert_eq!(
            table.len(),
            whole.raw_loads[1].len() + 2,
            "{label}: the next page's lookup"
        );
        // The next page's lookup: in a block of its own.
        let next = table[table.len() - 1];
        assert_eq!(table[table.len() - 2], next, "{label}: {table:?}");
        assert!(
            !table[..table.len() - 2].contains(&next),
            "{label}: {table:?}"
        );
        // The loads of title memory, by block: the load as before, then
        // one more for each dword past the first, in a block of their own.
        let mut memory = std::collections::BTreeMap::<usize, usize>::new();
        for &b in loads {
            *memory.entry(b).or_default() += 1;
        }
        for b in table {
            *memory.get_mut(b).expect("a table load") -= 1;
        }
        memory.retain(|_, n| *n > 0);
        let (n, more) = (usize::from(count), usize::from(count) - 1);
        let mut counts: Vec<usize> = memory.values().copied().collect();
        counts.sort_unstable();
        assert_eq!(counts, [more, n], "{label}: {loads:?} {table:?}");
        let (&tail, _) = memory
            .iter()
            .find(|&(_, &c)| c == more)
            .expect("the dwords past the first");
        assert!(!table.contains(&tail), "{label}: {loads:?} {table:?}");
        // One dword each, as the level-1 block is read (constant masks).
        let ones = |l: &Lowered| l.raw_load_args.iter().filter(|a| a.1 == Some(1)).count();
        assert_eq!(
            ones(&split),
            ones(&whole) + more + 1,
            "{label}: {:?}",
            split.raw_load_args
        );
    }
    let whole = title_memory_load(1, false, page_split(true));
    let split = title_memory_load(1, false, page_split(false));
    assert_eq!(split.raw_loads, whole.raw_loads, "one dword");
}

/// Mac (`Mac::wide_loads`, after the fork's d2d0cc5): a load of 2 to 16
/// dwords from title memory at a pointer reads them four a call (masks 3,
/// 7 and 15 for the last group) where its offsets in its copy do not wrap,
/// and a dword a call, as with `Mac::no_wide_memory`, in a block of its own
/// where they would. Page split or not, the split's own loads are the same.
#[test]
fn title_memory_loads_at_pointers_are_read_four_dwords_a_call() {
    for (count, scalar) in [(2, false), (3, false), (4, false), (2, true), (4, true), (8, true), (16, true)] {
        for whole in [false, true] {
            let label = format!("{count} dwords, scalar {scalar}, page split {}", !whole);
            let mac = |no_wide_memory| super::Mac {
                wide_loads: true,
                no_wide_memory,
                ..page_split(whole)
            };
            let (wide, narrow) = (title_memory_load(count, scalar, mac(false)), title_memory_load(count, scalar, mac(true)));
            // The loads of more than a dword besides the page table's pairs.
            let masks = |l: &Lowered| -> Vec<u32> {
                let mut m: Vec<u32> = l.raw_load_args.iter().filter_map(|a| a.1).filter(|&m| m != 1).collect();
                m.sort_unstable();
                m
            };
            let mut groups: Vec<u32> = (0..u32::from(count))
                .step_by(4)
                .map(|first| (1 << (u32::from(count) - first).min(4)) - 1)
                .collect();
            let pairs = masks(&narrow);
            assert!(pairs.iter().all(|&m| m == 3), "{label}: {:?}", narrow.raw_load_args);
            groups.extend(&pairs);
            groups.sort_unstable();
            assert_eq!(masks(&wide), groups, "{label}: {:?}", wide.raw_load_args);
            // A dword a call where the offsets would wrap: as without it.
            let ones = |l: &Lowered| l.raw_load_args.iter().filter(|a| a.1 == Some(1)).count();
            assert_eq!(ones(&wide), ones(&narrow), "{label}");
            let [loads, table] = &wide.raw_loads;
            let blocks = |l: &[usize]| l.iter().copied().collect::<std::collections::BTreeSet<_>>();
            let wide_blocks = blocks(loads).len() - blocks(table).len();
            assert!(wide_blocks >= 2, "{label}: {loads:?} {table:?}");
            println!(
                "{label}: DXIL instructions {} -> {}, title-memory loads on the common path {count} -> {}",
                narrow.shape.instructions,
                wide.shape.instructions,
                groups.len() - pairs.len()
            );
        }
    }
}

/// Mac (`Mac::bvh_wide_shift`, `MACBOX_BVH_WIDE_SHIFT=1`): a load of 2 to 4
/// dwords from title memory at a pointer is one call in every lane, with
/// no block for lanes whose offsets would wrap and no call a dword there;
/// a load of 8 or 16 keeps them. Off (the default) the DXIL is the same
/// byte for byte as without the field; that both forms read the same
/// dwords is the GPU's to show (`memory_tests`, the Metal tests).
#[test]
fn wrapping_title_memory_loads_of_up_to_four_dwords_need_no_branch_with_the_shift() {
    for (count, scalar) in [(2, false), (3, false), (4, false), (2, true), (4, true), (8, true), (16, true)] {
        for whole in [false, true] {
            let label = format!("{count} dwords, scalar {scalar}, page split {}", !whole);
            let mac = |bvh_wide_shift| super::Mac {
                wide_loads: true,
                bvh_wide_shift,
                ..page_split(whole)
            };
            let (plain, shift) = (title_memory_load(count, scalar, mac(false)), title_memory_load(count, scalar, mac(true)));
            let off = title_memory_load(count, scalar, super::Mac { wide_loads: true, ..page_split(whole) });
            assert_eq!(plain.dxil, off.dxil, "{label}: off, the same DXIL");
            let ones = |l: &Lowered| l.raw_load_args.iter().filter(|a| a.1 == Some(1)).count();
            if count > 4 {
                assert_eq!(shift.dxil, plain.dxil, "{label}: as before");
                continue;
            }
            // No call a dword for wrapping lanes, and no branch around them.
            assert_eq!(ones(&shift), ones(&plain) - usize::from(count), "{label}");
            assert_eq!(shift.shape.branches, plain.shape.branches - 1, "{label}");
            let mask = (1u32 << count) - 1;
            let calls = |l: &Lowered| l.raw_load_args.iter().filter(|a| a.1 == Some(mask)).count();
            assert_eq!(calls(&shift), calls(&plain), "{label}");
            println!(
                "{label}: DXIL instructions {} -> {}, blocks {} -> {}",
                plain.shape.instructions, shift.shape.instructions, plain.shape.blocks, shift.shape.blocks
            );
        }
    }
}

/// Mac (`pages`): a store of 2 to 4 dwords into title memory that may cross
/// a 64 KiB page is the one store it was (mask `(1 << n) - 1`) in lanes
/// whose store does not cross, and a one-dword store each (mask 1) in a
/// block of their own in lanes whose store does, after the next page's
/// lookup; the next page is marked there and not where the store does not
/// cross. A one-dword store is as without the split.
#[test]
fn a_title_memory_store_is_split_only_where_it_crosses() {
    for count in 2..=4u8 {
        let label = format!("{count} dwords");
        let whole = title_memory_store(count, page_split(true));
        let split = title_memory_store(count, page_split(false));
        assert!(split.memory && split.memory_writes, "{label}");
        let mask = i64::from((1u8 << count) - 1);
        assert_eq!(
            whole.raw_store_args.iter().map(|a| a.1).collect::<Vec<_>>(),
            [Some(mask)],
            "{label}"
        );
        let stores = &split.raw_store_args;
        assert_eq!(stores.len(), 1 + usize::from(count), "{label}: {stores:?}");
        assert_eq!(
            stores[0].1,
            Some(mask),
            "{label}: the store that does not cross"
        );
        let (fast, split_block) = (stores[0].0, stores[1].0);
        assert_ne!(fast, split_block, "{label}: {stores:?}");
        assert!(
            stores[1..]
                .iter()
                .all(|&(b, m)| b == split_block && m == Some(1)),
            "{label}: {stores:?}"
        );
        // The next page's entry, which the mark alone did not need.
        assert_eq!(
            split.raw_loads[1].len(),
            whole.raw_loads[1].len() + 1,
            "{label}"
        );
        // As without the split: the first page's mark and the next page's,
        // only where the store crosses.
        assert_eq!(
            split.shape.atomics.len(),
            whole.shape.atomics.len(),
            "{label}"
        );
    }
    let whole = title_memory_store(1, page_split(true));
    let split = title_memory_store(1, page_split(false));
    assert_eq!(split.raw_store_args, whole.raw_store_args, "one dword");
}

/// With `Mac::frame_seconds_at`, an
/// `s_buffer_load_dwordx4` at byte `offset` of the view at table dword 0
/// (of kind `kind`), each dword stored so all are read, lowered with
/// `frame_seconds_at` = `at`: the user-data dwords the program reads that
/// the host fills with its frame time, and the raw loads made.
fn frame_seconds_reads(
    kind: ResourceType,
    offset: u32,
    at: Option<u32>,
) -> (Vec<super::UserData>, usize) {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF400_0404 | (10 << 18),
        0xFA00_0000 | offset, // s_buffer_load_dwordx4 s[16:19], s[8:11], <offset>
        0xBF8C_C07F,          // s_waitcnt lgkmcnt(0)
    ];
    for k in 0..4 {
        words.extend([
            0x7E02_0210 + k,       // v_mov_b32 v1, s<16 + k>
            0xE070_0000 | (4 * k), // buffer_store_dword v1, off, s[12:15], 0 offset:<4k>
            0x8003_0100,
        ]);
    }
    words.push(S_ENDPGM);
    let view = |kind, table_offset_dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    let mac = super::Mac {
        frame_seconds_at: at,
        ..Default::default()
    };
    let l = lower_mac(
        &words,
        vec![root(RootType::Table, 0, 0)],
        vec![view(kind, 0), view(ResourceType::Uav, 4)],
        false,
        mac,
    )
    .expect("lower");
    let code = RootType::Other(crate::emit::USER_FRAME_SECONDS);
    let reads = l.user_data.into_iter().filter(|u| u.root == code).collect();
    (reads, l.raw_load_args.len())
}

/// Only the selected aligned dword of the synthetic constant buffer reads
/// the host frame time. The other three retain their buffer values.
#[test]
fn only_the_named_constant_dword_is_the_host_frame_time() {
    let (reads, _) = frame_seconds_reads(ResourceType::Cbv, 16, Some(20));
    assert_eq!(reads.len(), 1, "{reads:?}");
    assert_eq!((reads[0].index, reads[0].slot, reads[0].dword), (1 + 3, 0, 0));
    // Off, another offset, a load not covering the byte, an SRV: nothing.
    assert!(frame_seconds_reads(ResourceType::Cbv, 16, None).0.is_empty());
    assert!(frame_seconds_reads(ResourceType::Cbv, 32, Some(20)).0.is_empty());
    assert!(frame_seconds_reads(ResourceType::Cbv, 16, Some(18)).0.is_empty());
    assert!(frame_seconds_reads(ResourceType::Srv, 16, Some(20)).0.is_empty());
    // At the load's first dword too.
    assert_eq!(frame_seconds_reads(ResourceType::Cbv, 20, Some(20)).0.len(), 1);
}

/// Wave64 compute shaders split into 32-lane halves (`host_wave32`) hoist
/// `EXEC` ballots for intra-half cross-lane ops (`ds_swizzle_b32`,
/// `ds_bpermute_b32`, `v_permlanex16_b32`) out of divergent branches into
/// `EXEC`'s defining block (block 0), avoiding in-branch ballots.
#[test]
fn wave64_halves_hoist_exec_ballots_out_of_divergent_branches() {
    // s_mov_b64 s[2:3], exec
    const SAVE_EXEC: u32 = 0xBE82_047E;
    // s_mov_b64 exec, s[2:3]
    const RESTORE_EXEC: u32 = 0xBEFE_0402;
    // v_cmpx_lt_u32 exec, 5, v0 (narrow EXEC to lanes > 5)
    const NARROW_EXEC: u32 = 0x7DA2_0085;
    // s_cbranch_execz +n words
    let execz = |n: u32| 0xBF88_0000 | n;

    let cases: [(&str, &[u32]); 3] = [
        // ds_swizzle_b32 v2, v1 offset:0x80B1 (quad xor-1 swizzle)
        ("ds_swizzle_b32", &[0xD8D4_80B1, 0x0200_0001]),
        // ds_bpermute_b32 v2, v3, v1 (opcode 0x0b3 -> 0xD800_0000 | 0x0b3 << 18)
        ("ds_bpermute_b32", &[0xDACC_0000, 0x0200_0103]),
        // v_permlanex16_b32 v2, v1, s6, s7 (opcode 0x378, FI=0, BOUND_CTRL=1)
        ("v_permlanex16_b32", &[0xD778_1002, 0x001C_0D01]),
    ];

    for (name, op) in cases {
        let mut words = vec![
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBE86_0380, // s_mov_b32 s6, 0
            0xBE87_0380, // s_mov_b32 s7, 0
            0x7E02_0281, // v_mov_b32 v1, 1
            0x7E04_0280, // v_mov_b32 v2, 0
            0x7E06_0280, // v_mov_b32 v3, 0
            SAVE_EXEC,
            NARROW_EXEC,
            execz(op.len() as u32),
        ];
        words.extend_from_slice(op);
        words.extend_from_slice(&[
            RESTORE_EXEC,
            0xE070_0000, // buffer_store_dword v2, off, s[8:11], 0
            0x8002_0200,
            S_ENDPGM,
        ]);

        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![root(RootType::Table, 0, 0)],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, true, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let lowered = lower(&Parts {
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
            halves_local: super::HalvesLocal::default(),
            mac: super::Mac::default(),
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            view_marks: false,
        })
        .unwrap_or_else(|e| panic!("{name}: lower failed: {e}"));
        assert!(
            !lowered.wave_ballot_blocks.is_empty(),
            "{name}: expected hoisted waveActiveBallot"
        );
        assert!(
            lowered.wave_ballot_blocks.iter().all(|&b| b == 0),
            "{name}: waveActiveBallot must be hoisted to entry block 0, got {:?}",
            lowered.wave_ballot_blocks
        );
    }
}

/// Two `global_load_dwordx4` of title memory, at the pointer in s[0:1] and
/// at it plus v0 (an offset the page keys cannot follow), in one IR block,
/// or with `apart` the second after a branch, in a block of its own; their
/// dwords stored. Lowered with `mac`.
fn two_reads(apart: bool, mac: super::Mac) -> Lowered {
    let mut w = vec![0x7E04_0280]; // v_mov_b32 v2, 0
    w.extend(global(14, 4, 2, 0, 0)); // global_load_dwordx4 v[4:7], v2, s[0:1]
    if apart {
        w.extend([
            0xBF06_8002, // s_cmp_eq_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 +1
            0xBF80_0000, // s_nop
        ]);
    }
    w.extend(global(14, 8, 0, 0, 0)); // global_load_dwordx4 v[8:11], v0, s[0:1]
    w.push(0xBF8C_0000); // s_waitcnt
    for k in 0..8u32 {
        // buffer_store_dword v(4+k), off, s[8:11], 0 offset:4k
        w.extend([0xE070_0000 | (4 * k), 0x8002_0000 | ((4 + k) << 8)]);
    }
    lower_memory_mac(&w, mac)
}

/// The Mac settings of a title, as far as reads go, with
/// `Mac::bvh_record_lookup` = `on`.
fn record_lookup(on: bool, wide_loads: bool, drop_read_miss_marks: bool) -> super::Mac {
    super::Mac {
        bvh_record_lookup: on,
        wide_loads,
        drop_read_miss_marks,
        ..Default::default()
    }
}

/// Mac (`Mac::bvh_record_lookup`, `lower::record`): a read whose key no
/// kept lookup has, after a read in its IR block, reads through that
/// read's lookup in the lanes where it lies in its page (one load more, the
/// same masks), and looks its page up as before only in a branch of its
/// own (the same page-table loads, one branch more); the merged lookup's
/// values are read only where they are defined (`mem_cache_sound`, checked
/// by every lowering here). Read misses marked or not, four dwords a call
/// or one.
#[test]
fn a_read_in_a_looked_up_page_takes_that_lookup() {
    for wide in [false, true] {
        for drop in [false, true] {
            let label = format!("wide {wide}, read misses dropped {drop}");
            let off = two_reads(false, record_lookup(false, wide, drop));
            let on = two_reads(false, record_lookup(true, wide, drop));
            let [loads, table] = &on.raw_loads;
            let [off_loads, off_table] = &off.raw_loads;
            assert_eq!(table.len(), off_table.len(), "{label}: {table:?} {off_table:?}");
            let reads = if wide { 1 } else { 4 };
            assert_eq!(loads.len(), off_loads.len() + reads, "{label}: {loads:?} {off_loads:?}");
            // The second lookup: in a block only lanes outside the first's
            // page run, apart from the first's.
            let (first, second) = (table[1], table[table.len() - 1]);
            assert_eq!(table[table.len() - 2], second, "{label}: {table:?}");
            assert_ne!(first, second, "{label}: {table:?}");
            assert!(!loads.iter().filter(|&&b| b != 0).take(2).any(|&b| b == second), "{label}: {loads:?}");
            assert_eq!(on.shape.branches, off.shape.branches + 1, "{label}");
            let masks = |l: &Lowered| {
                let mut m: Vec<Option<u32>> = l.raw_load_args.iter().map(|a| a.1).collect();
                m.sort_unstable();
                m.dedup();
                m
            };
            assert_eq!(masks(&on), masks(&off), "{label}");
            println!(
                "{label}: DXIL instructions {} -> {}, loads {} -> {}",
                off.shape.instructions,
                on.shape.instructions,
                off_loads.len(),
                loads.len()
            );
        }
    }
}

/// Without a read to share a lookup with (one read; the second read in
/// another IR block, whose code starts without a record), the switch
/// changes nothing: the same DXIL.
#[test]
fn the_record_lookup_changes_nothing_without_a_read_in_its_block() {
    for wide in [false, true] {
        for drop in [false, true] {
            let (off, on) = (record_lookup(false, wide, drop), record_lookup(true, wide, drop));
            assert!(two_reads(true, on).dxil == two_reads(true, off).dxil, "wide {wide}, drop {drop}: apart");
            for (count, scalar) in [(2, false), (3, false), (4, false), (2, true), (8, true), (16, true)] {
                let (a, b) = (title_memory_load(count, scalar, on), title_memory_load(count, scalar, off));
                assert!(a.dxil == b.dxil, "wide {wide}, drop {drop}: {count} dwords, scalar {scalar}");
            }
            assert!(bvh_node_test(on).dxil == bvh_node_test(off).dxil, "wide {wide}, drop {drop}: a BVH node");
        }
    }
}

/// A guarded region's record is not reused past it (the one before it is
/// again), and an IR block starts without one (`MemCache::push`, `pop`,
/// `enter_block`).
#[test]
fn a_record_is_not_reused_past_its_region_or_block() {
    use crate::emit::bitcode::V;
    let record = |k: u32| super::mem_cache::Record {
        lo: V::Inst(k),
        hi: V::Inst(k + 1),
        coherent: false,
        active: None,
        view: V::Inst(k + 2),
        start: V::Inst(k + 3),
        entry: V::Inst(k + 4),
        block: V::Inst(k + 5),
        l1: V::Inst(k + 6),
        miss: V::Inst(k + 7),
        handle: V::Inst(k + 8),
    };
    let lo = |m: &super::mem_cache::MemCache| m.record.map(|r| r.lo);
    let mut m = super::mem_cache::MemCache::new(true, true, false);
    m.record = Some(record(10));
    m.push();
    assert_eq!(lo(&m), Some(V::Inst(10)), "the outside's, in the region");
    m.record = Some(record(20));
    m.push();
    m.record = Some(record(30));
    m.pop();
    assert_eq!(lo(&m), Some(V::Inst(20)), "the outer region's");
    m.pop();
    assert_eq!(lo(&m), Some(V::Inst(10)), "the outside's again");
    m.enter_block();
    assert_eq!(lo(&m), None, "a new IR block");
}

/// A BVH node from title memory after a read of the same root in its IR
/// block: its head may take that read's lookup, and a box32 node's tail
/// then goes through the lookup the head leaves (a handle of its merged
/// view where it is read): translated, every reused value defined where
/// it is read, in the guarded node test and the one before.
#[test]
fn a_bvh_node_after_a_read_of_its_page_takes_that_lookup() {
    let mut w = vec![0x7E04_0280]; // v_mov_b32 v2, 0
    w.extend(global(14, 24, 2, 0, 0)); // global_load_dwordx4 v[24:27], v2, s[0:1]
    w.extend([
        0x908C_8800, // s_lshr_b64 s[12:13], s[0:1], 8
        0x880D_FF0D, // s_or_b32 s13, s13, 0x80000000
        0x8000_0000,
        0xBE8E_03C1, // s_mov_b32 s14, -1
        0xBE8F_03FF, // s_mov_b32 s15: type 8, barycentrics, no bound
        8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
    ]);
    w.extend((0..11u32).map(|k| 0x7E00_0200 | (2 + k) << 17 | (2 + k % 2)));
    w.push(0xBF8C_0000); // s_waitcnt
    w.extend([0xF198_9F01, 20 << 8 | (12 >> 2) << 16 | 2]);
    w.extend([0xE078_0000, 0x8002_1400]); // buffer_store_dwordx4 v[20:23]
    w.extend([0xE078_0010, 0x8002_1800]); // buffer_store_dwordx4 v[24:27] offset:16
    for no_bvh_node_guard in [false, true] {
        let mac = |on| super::Mac { no_bvh_node_guard, ..record_lookup(on, true, false) };
        let (off, on) = (lower_memory_mac(&w, mac(false)), lower_memory_mac(&w, mac(true)));
        // The node's lookup in a branch of its own; one load more (the
        // node's head through the read's lookup, four calls).
        let [loads, table] = &on.raw_loads;
        let [off_loads, off_table] = &off.raw_loads;
        assert_eq!(table.len(), off_table.len(), "{table:?} {off_table:?}");
        assert_eq!(loads.len(), off_loads.len() + 4, "{loads:?} {off_loads:?}");
        assert!(on.shape.branches > off.shape.branches);
        println!(
            "node guard {}: DXIL instructions {} -> {}",
            !no_bvh_node_guard, off.shape.instructions, on.shape.instructions
        );
    }
}
