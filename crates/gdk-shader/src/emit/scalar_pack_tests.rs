//! RDNA2 SOP2 halfword packs, the SCC of `s_lshl<n>_add_u32`, the scalar
//! sign extensions and `s_absdiff_i32`, read from the constants the
//! translated program stores (any host).
use super::halves_local_tests::{PROLOGUE, S_ENDPGM, native, sop1, store, vop1};
use super::mask_join_tests::{lowered, sop2};

/// The stored constants of `words` (wave32 and wave64) after a prologue.
fn stored(words: &[u32]) -> Vec<Vec<Option<u32>>> {
    [false, true]
        .map(|wave64| {
            let mut program = native(words, 32, 0);
            program.wave64 = wave64;
            lowered(&program, true, false).unwrap().stored_constants
        })
        .to_vec()
}

/// `s_pack_{ll,lh,hh}_b32_b16` take the halves the name says and leave the
/// SCC of the comparison before them.
#[test]
fn packed_halfwords_select_both_sources_and_preserve_scc() {
    for (opcode, expected) in [
        (0x32, 0x3210_cdef),
        (0x33, 0x7654_cdef),
        (0x34, 0x7654_89ab),
    ] {
        for (compare, flag) in [(0xBF06_8000, false), (0xBF06_0000, true)] {
            let mut words = PROLOGUE.to_vec();
            words.push(vop1(16, 1, 128));
            words.extend([sop1(0, 3, 255), 0x89ab_cdef, sop1(1, 3, 255), 0x7654_3210]);
            // Compare s0 with 0 or itself. Reuse s0 as the pack destination.
            words.extend([compare, sop2(opcode, 0, 0, 1), sop2(0x0a, 2, 129, 128)]);
            words.push(vop1(1, 1, 0));
            words.extend(store(1, 0));
            words.push(vop1(1, 1, 2));
            words.extend(store(1, 4));
            words.push(S_ENDPGM);
            for got in stored(&words) {
                assert_eq!(got, [Some(expected), Some(u32::from(flag))], "{opcode:#x}");
            }
        }
    }
}

/// `s_lshl<n>_add_u32` sets SCC to the carry out of the 64-bit
/// (S0 << n) + S1: bits shifted out of S0 count, and so does the add's
/// own carry; a non-zero result alone does not.
#[test]
fn shifted_adds_set_scc_from_the_carry() {
    for (n, a, b, sum, carry) in [
        (1u8, 0x8000_0000u32, 0u32, 0u32, true),
        (1, 1, 1, 3, false),
        (1, 0x7FFF_FFFF, 2, 0, true),
        (2, 0x3FFF_FFFF, 4, 0, true),
        (3, 0x1000_0000, 5, 0x8000_0005, false),
        (4, 0x1000_0000, 0, 0, true),
        (4, 0x0800_0000, 0xFFFF_FFFF, 0x7FFF_FFFF, true),
    ] {
        let mut words = PROLOGUE.to_vec();
        words.push(vop1(16, 1, 128));
        words.extend([sop1(0, 3, 255), a, sop1(1, 3, 255), b]);
        // s_lshl<n>_add_u32 s3, s0, s1; s_cselect_b32 s2, 1, 0.
        words.extend([sop2(0x2D + n, 3, 0, 1), sop2(0x0a, 2, 129, 128)]);
        words.push(vop1(1, 1, 3));
        words.extend(store(1, 0));
        words.push(vop1(1, 1, 2));
        words.extend(store(1, 4));
        words.push(S_ENDPGM);
        for got in stored(&words) {
            assert_eq!(
                got,
                [Some(sum), Some(u32::from(carry))],
                "n {n}, {a:#x} + {b:#x}"
            );
        }
    }
}

/// `s_sext_i32_i8` and `s_sext_i32_i16` extend the low byte or word by its
/// own top bit, whatever lies above it, and leave the SCC of the comparison
/// before them.
#[test]
fn sign_extensions_take_the_low_bits_and_preserve_scc() {
    for x in [
        0, 1, 0x7F, 0x80, 0x81, 0xFF, 0x100, 0x17F, 0x180, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0x1_0000, 0x1_7FFF,
        0x1_8000, 0x1234_5678, 0x7FFF_FF80, 0xFFFF_FF7F, 0xFFFF_FF80, 0xFFFF_8000, 0x8000_0000, u32::MAX,
    ] {
        for (opcode, want) in [(0x19, x as u8 as i8 as i32 as u32), (0x1A, x as u16 as i16 as i32 as u32)] {
            for (compare, flag) in [(0xBF06_8000, false), (0xBF06_0000, true)] {
                let mut words = PROLOGUE.to_vec();
                words.push(vop1(16, 1, 128));
                words.extend([sop1(0, 3, 255), 0x55, sop1(1, 3, 255), x]);
                // Compare s0 (0x55) with 0 or itself.
                words.extend([compare, sop1(3, opcode, 1), sop2(0x0a, 2, 129, 128)]);
                words.push(vop1(1, 1, 3));
                words.extend(store(1, 0));
                words.push(vop1(1, 1, 2));
                words.extend(store(1, 4));
                words.push(S_ENDPGM);
                for got in stored(&words) {
                    assert_eq!(got, [Some(want), Some(u32::from(flag))], "{opcode:#x} of {x:#x}");
                }
            }
        }
    }
}

/// `s_absdiff_i32` is the size of the wrapped difference (so 0x80000000 is
/// its own), with SCC set where it is not zero.
#[test]
fn absolute_differences_wrap_and_set_scc_when_not_zero() {
    let values = [
        0, 1, 2, 5, 0x1234_5678, 0x4000_0000, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0xC000_0000, 0xFFFF_FFFE, u32::MAX,
    ];
    let model = |a: u32, b: u32| (a as i32).wrapping_sub(b as i32).wrapping_abs() as u32;
    assert_eq!(model(0x8000_0000, 0), 0x8000_0000);
    assert_eq!(model(0x8000_0000, 1), 0x7FFF_FFFF);
    assert_eq!(model(u32::MAX, 0), 1);
    for a in values {
        for b in values {
            let mut words = PROLOGUE.to_vec();
            words.push(vop1(16, 1, 128));
            words.extend([sop1(0, 3, 255), a, sop1(1, 3, 255), b]);
            words.extend([sop2(0x2C, 3, 0, 1), sop2(0x0a, 2, 129, 128)]);
            words.push(vop1(1, 1, 3));
            words.extend(store(1, 0));
            words.push(vop1(1, 1, 2));
            words.extend(store(1, 4));
            words.push(S_ENDPGM);
            let want = model(a, b);
            for got in stored(&words) {
                assert_eq!(got, [Some(want), Some(u32::from(want != 0))], "{a:#x}, {b:#x}");
            }
        }
    }
}
