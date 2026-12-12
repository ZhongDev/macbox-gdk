//! A descriptor table address whose high half takes the low half's carry
//! through SCC used as an operand (`resource::Tracer::plus_scc`), run on
//! the host GPU: before, the tracker refused it and the program did not
//! translate.

use super::wave_branch_tests::{build, run};

/// `s[6:7] = s4 + (s0 << 5)`, the high half `0 + src_scc`, then the UAV's
/// descriptor loaded from there again: every lane stores 42 through it.
#[test]
fn a_table_address_carried_through_scc_reads_its_descriptor() {
    let body = [
        0x8F01_8500, // s_lshl_b32 s1, s0, 5
        0x8006_0104, // s_add_u32 s6, s4, s1
        0x8007_FD80, // s_add_u32 s7, 0, src_scc
        0xF408_0203,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E06_02AA, // v_mov_b32 v3, 42
    ];
    let shader = build(&body, false);
    if let Some(got) = run(&shader, 0) {
        assert_eq!(got, [42; 32]);
    }
}
