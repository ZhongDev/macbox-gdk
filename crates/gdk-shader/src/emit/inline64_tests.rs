//! Inline constants read by 64-bit operands: a float is a double there, and
//! stays 32 bits wide in a 32-bit operand of a 64-bit instruction. Read from
//! the constants the translated programs store (any host).

use super::halves_local_tests::{PROLOGUE, S_ENDPGM, native, sop1, store, v, vop1, vop3};
use super::lower::Lowered;
use super::mask_join_tests::{lowered, sop2};

const ZERO: u8 = 128;
const ONE: u8 = 129;
const MINUS_ONE: u8 = 193;
/// The inline floats -0.5, 1.0, -4.0 and 1/(2 pi).
const MINUS_HALF: u8 = 241;
const ONE_F: u8 = 242;
const MINUS_FOUR: u8 = 247;
const INV_TAU: u8 = 248;

/// Each inline constant as the two dwords of a 64-bit operand.
const PAIRS: [(u8, [u32; 2]); 7] = [
    (ONE_F, [0, 0x3FF0_0000]),
    (MINUS_HALF, [0, 0xBFE0_0000]),
    (MINUS_FOUR, [0, 0xC010_0000]),
    (INV_TAU, [0x6DC9_C882, 0x3FC4_5F30]),
    (ONE, [1, 0]),
    (192, [64, 0]),
    (MINUS_ONE, [u32::MAX; 2]),
];

fn translated(body: &[u32], results: &[u16], wave64: bool) -> Lowered {
    let mut words = PROLOGUE.to_vec();
    words.push(vop1(16, 1, 128)); // v_mov_b32 v16, 0: the store's address
    words.extend_from_slice(body);
    for (i, &r) in results.iter().enumerate() {
        words.push(vop1(9, 1, r)); // v_mov_b32 v9, <the result>
        words.extend(store(9, 4 * i as u32));
    }
    words.push(S_ENDPGM);
    let mut program = native(&words, 32, 0);
    program.wave64 = wave64;
    lowered(&program, true, false).expect("translates")
}

/// `body` leaves its results in the registers of operand codes `results`:
/// they are `want` in wave32 and in wave64.
fn check(what: &str, body: &[u32], results: &[u16], want: &[u32]) {
    let want: Vec<Option<u32>> = want.iter().copied().map(Some).collect();
    for wave64 in [false, true] {
        let got = translated(body, results, wave64).stored_constants;
        assert_eq!(got, want, "{what}, wave64: {wave64}");
    }
}

#[test]
fn scalar_64_bit_operands_read_inline_floats_as_doubles() {
    for (code, want) in PAIRS {
        let what = |op| format!("{op} of inline constant {code}");
        // As a move in wave64, an integer may be a lane mask instead.
        if code >= 240 {
            check(&what("s_mov_b64"), &[sop1(0, 4, code)], &[0, 1], &want);
        }
        // s_lshl_b64 s[0:1], <code>, 0
        check(&what("s_lshl_b64"), &[sop2(0x1F, 0, code, ZERO)], &[0, 1], &want);
        // s_cmp_eq_u32 0, 0; s_cselect_b64 s[0:1], <code>, 2.0
        let select = [0xBF06_8080, sop2(0x0B, 0, code, 244)];
        check(&what("s_cselect_b64"), &select, &[0, 1], &want);
        // s_bitcmp1_b64 <code>, 54; s_cselect_b32 s0, 1, 0: bit 22 of the
        // high dword.
        let test = [0xBF0F_0000 | 182 << 8 | u32::from(code), sop2(0x0A, 0, ONE, ZERO)];
        check(&what("s_bitcmp1_b64"), &test, &[0], &[want[1] >> 22 & 1]);
    }
}

#[test]
fn vector_64_bit_operands_read_inline_floats_as_doubles() {
    for (code, want) in PAIRS {
        let c = u16::from(code);
        let what = |op| format!("{op} of inline constant {code}");
        // v_lshlrev_b64 v[1:2], 0, <code>
        let shift = vop3(1, 0x2FF, u16::from(ZERO), c, 0);
        check(&what("v_lshlrev_b64"), &shift, &[v(1), v(2)], &want);
        // v_mad_u64_u32 v[1:2], vcc, 0, 0, <code>
        let [a, b] = vop3(1, 0x176, u16::from(ZERO), u16::from(ZERO), c);
        check(&what("v_mad_u64_u32"), &[a | 106 << 8, b], &[v(1), v(2)], &want);
        // v_cmp_eq_u64 vcc, v[1:2], <code>; v_cndmask_b32 v3, 0, 1, vcc,
        // where v[1:2] is the constant, then where it is not.
        for (high, equal) in [(want[1], 1), (want[1] ^ 1, 0)] {
            let mut compare = vec![vop1(1, 1, 255), want[0], vop1(2, 1, 255), high];
            compare.extend(vop3(106, 0x0E2, v(1), c, 0));
            compare.extend(vop3(3, 0x101, u16::from(ZERO), u16::from(ONE), 106));
            check(&what("v_cmp_eq_u64"), &compare, &[v(3)], &[equal]);
        }
    }
}

/// The shift counts and bit numbers of 64-bit instructions are 32-bit
/// operands: 1/(2 pi) is 0x3E22F983 there.
#[test]
fn operands_of_32_bits_keep_the_float() {
    // s_lshl_b64 s[0:1], 1, 1/(2 pi); v_lshlrev_b64 v[1:2], 1/(2 pi), 1
    check("s_lshl_b64's count", &[sop2(0x1F, 0, ONE, INV_TAU)], &[0, 1], &[8, 0]);
    let shift = vop3(1, 0x2FF, u16::from(INV_TAU), u16::from(ONE), 0);
    check("v_lshlrev_b64's count", &shift, &[v(1), v(2)], &[8, 0]);
    // s_bitcmp1_b64 8, 1/(2 pi); s_cselect_b32 s0, 1, 0: bit 3.
    let test = [0xBF0F_0000 | u32::from(INV_TAU) << 8 | 136, sop2(0x0A, 0, ONE, ZERO)];
    check("s_bitcmp1_b64's bit", &test, &[0], &[1]);
    // s_mov_b32 s0, 1.0; s_cmp_eq_u32 0, 0; s_cselect_b32 s1, 1.0, 0
    let moves = [sop1(0, 3, ONE_F), 0xBF06_8080, sop2(0x0A, 1, ONE_F, ZERO)];
    check("32-bit moves", &moves, &[0, 1], &[0x3F80_0000; 2]);
}

/// A constant lane mask is a 64-bit operand in wave64 alone.
#[test]
fn a_select_on_a_constant_mask_takes_the_width_of_the_wave() {
    // v_readlane_b32 s6, v0, 0 (the program needs the console's lanes);
    // v_cndmask_b32 v1, 0, 1, 1.0
    let mut body = vop3(6, 0x360, v(0), u16::from(ZERO), 0).to_vec();
    body.extend(vop3(1, 0x101, u16::from(ZERO), u16::from(ONE), u16::from(ONE_F)));
    for (wave64, word, other) in [
        (false, 0x3F80_0000, 0x3FF0_0000),
        (true, 0x3FF0_0000, 0x3F80_0000),
    ] {
        let consts = translated(&body, &[v(1)], wave64).i32_constants;
        assert!(consts.contains(&word), "wave64: {wave64}");
        assert!(!consts.contains(&other), "wave64: {wave64}");
    }
}
