//! Tests only (here and in gdk-gpu, so in no `cfg(test)`): a walk of a BVH
//! written by hand for the console, of the kind a query can answer
//! (`emit::Options::hw_rays`, `emit::lower::rays`): one loop with one node
//! test, triangles first, the pointers yet to be visited in a ring of 16 in
//! group memory, and where the ring has run over a climb through a table of
//! parents, back in the parent's children after the one it came from. The
//! layouts of nodes are those of `crate::emit`'s box and triangle tests and
//! of `crate::rays`.
//!
//! The root constants s[0:1] are the address of a header of 16 dwords:
//!
//! | Dword | |
//! |---|---|
//! | 0, 1 | the top level's address over 8 |
//! | 2, 3 | the rays: origin, farthest distance, direction, and in bit 0 of the last dword whether it starts with the second top level |
//! | 4, 5 | the results, 8 dwords a ray (below) |
//! | 6 | the top level's root pointer |
//! | 7 | bit 0: any hit ends the walk; 1: hits leave the extent as it is; 2: back faces are left out; 3: front faces are; 8-15: the ray's mask; 16-31: bits a hit's table entry must have |
//! | 8, 9, 10 | the second top level's address over 8 and root pointer |
//! | 11 | walks a ray, from either top level in turn |
//! | 12, 13 | the table of hits: 65,536 dwords, a hit's at `(instance / 16 * 977 + triangle * 31) & 0xffff` (pointers) |
//! | 14, 15 | zeros, 16 KiB at a multiple of 64 KiB ([`LIVE`]) |
//!
//! Before a tree's address lies its table of parents: node `n` (64 bytes
//! each) has its parent's pointer, or all ones for the root, at `-4 - 4 n`.
//! A node of two triangles has bit 7 set in the dword at 48; the walk goes
//! on from the first to the second by itself.
//!
//! A result: distance, triangle pointer and instance pointer of the last hit
//! (all ones: none), steps, a sum over the hits taken ([`sum_of`]), how many
//! those were, 0, 0. With more walks than one the sum takes the earlier
//! walks' results in. With two loops ([`walk`]) the last two are the first
//! loop's triangle pointer and distance.
//!
//! Assembled with `llvm-mc -mcpu=gfx1030`.

use crate::emit::{HostShader, Options, emit_with};
use crate::native::{ComputeIo, StageIo};
use crate::{Container, HwStage, NativeProgram, RootParam, RootType, io, ir, resource, structure};

/// Dwords the walk can hold through its loop, as a title's larger ones do.
pub const LIVE: u32 = 96;

/// What a hit adds to a result's sum.
pub fn sum_of(instance: u32, triangle: u32) -> u32 {
    (table_index(instance, triangle) as u32).wrapping_mul(0x1_0DCD)
}

/// A hit's entry in the table of hits.
pub fn table_index(instance: u32, triangle: u32) -> usize {
    ((instance >> 4).wrapping_mul(977).wrapping_add(triangle.wrapping_mul(31)) & 0xFFFF) as usize
}

/// The entry in a table of its own of a hit's triangle in a program made
/// [`by_mesh`]: 32 for each instance, one for the first four nodes, and so on.
pub fn mesh_index(instance: u32, triangle: u32) -> usize {
    ((instance >> 4).wrapping_mul(32).wrapping_add(triangle & 31) & 0xFFFF) as usize
}

/// `of` with hits looked up at [`mesh_index`]: no two of the first 2,048
/// instances have an entry in common.
pub fn by_mesh(of: &NativeProgram) -> NativeProgram {
    // v_mul_u32_u24_e32 v46, 0x3d1, v46 and v_mul_u32_u24_e32 v44, 31, v30
    let was = [0x165C_5CFFu32, 0x3D1, 0x1658_3C9F];
    // v_mul_u32_u24_e32 v46, 32, v46 (32 a literal) and v_and_b32_e32 v44, 31, v30
    let is = [0x165C_5CFFu32, 32, 0x3658_3C9F];
    let mut words: Vec<u32> = of.code.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
    let mut found = 0;
    for at in 0..words.len() - 2 {
        if words[at..at + 3] == was {
            words[at..at + 3].copy_from_slice(&is);
            found += 1;
        }
    }
    assert!(found > 0, "a walk");
    NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..of.clone() }
}

/// The walk: `loops` of it one after the other (1 or 2), with [`LIVE`]
/// dwords held through them if `live`. Groups of 32 threads.
pub fn walk(loops: u32, live: bool) -> NativeProgram {
    let begun = |n| if n == 0 { BEGIN.to_vec() } else { [AGAIN, BEGIN].concat() };
    let code: Vec<u32> = (0..loops).flat_map(|n| [&begun(n)[..], LOOP].concat()).collect();
    whole(&code, live)
}

/// `of` with every SGPR up to s105 its own, so that none is left to choose
/// a copy of its loops by (`crate::ir::fork`).
pub fn no_register_left(of: &NativeProgram) -> NativeProgram {
    // s_mov_b32 s<n>, 0
    let all = (41..=105u32).flat_map(|n| (0xBE80_0380 | n << 16).to_le_bytes());
    NativeProgram { code: all.chain(of.code.iter().copied()).collect(), ..of.clone() }
}

/// One walk that leaves its loop after `steps` steps (1 to 64) and goes on
/// in a second one, with the pointers it has yet to visit.
pub fn parted(steps: u32) -> NativeProgram {
    let (back, end) = (LOOP.len() - 2, LOOP[LOOP.len() - 1]);
    let more = [
        0x7D88_4C80 + steps, // v_cmp_gt_u32_e32 vcc_lo, <steps>, v38
        0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
        LOOP[back] - 2, // s_cbranch_execnz loop
        end,
        0x7D84_6680, // v_cmp_eq_u32_e32 vcc_lo, 0, v51
        0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
    ];
    whole(&[BEGIN, &LOOP[..back], &more, LOOP].concat(), false)
}

/// The program round the walk `of`.
fn whole(of: &[u32], live: bool) -> NativeProgram {
    let mut code = START.to_vec();
    if live {
        // s_and_b32 s22, s22, 0xffff0000
        // v_lshlrev_b32_e32 v162, 9, v0
        // global_load_dwordx4 v[66+4k:69+4k], v162, s[22:23] offset:16k
        // s_waitcnt vmcnt(0) lgkmcnt(0)
        code.extend([0x8716_FF16, 0xFFFF_0000, 0x3544_0089]);
        for k in 0..LIVE / 4 {
            code.extend([0xDC38_8000 | (16 * k), 0x0016_00A2 | (66 + 4 * k) << 24]);
        }
        code.push(0xBF8C_0070);
    }
    code.extend(of);
    if live {
        // v_add_nc_u32_e32 v38, v38, v[66+2k]
        // v_xor_b32_e32 v38, v38, v[67+2k]
        for k in 0..LIVE / 2 {
            code.extend([0x4A4C_0126 | (66 + 2 * k) << 9, 0x3A4C_0126 | (67 + 2 * k) << 9]);
        }
    }
    code.extend(END);
    compute(&code, if live { 164 } else { 66 }, false)
}

/// A compute program of 32 threads a group (64 for `wave64`) and 2 KiB of
/// group memory, with two root constants in s[0:1].
pub fn compute(code: &[u32], vgprs: u16, wave64: bool) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1 | 1 << 7 | 4 << 15,
            threads: [if wave64 { 64 } else { 32 }, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Such a program translated.
pub fn translate(native: &NativeProgram, options: Options) -> HostShader {
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    for w in [1u32, 32, 0] {
        empty.extend(w.to_le_bytes());
    }
    let c = Container::parse(&empty).expect("an empty container");
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, native).expect("io");
    emit_with(&c, native, &p, &st, &io, &res, options).expect("emit")
}

#[rustfmt::skip]
const START: &[u32] = &[
    0xF4100200, 0xFA000000, // s_load_dwordx16 s[8:23], s[0:1], 0x0
    0xBE980380, // s_mov_b32 s24, 0
    0xBE9903FF, 0x80000000, // s_mov_b32 s25, 0x80000000
    0xBE9A03C1, // s_mov_b32 s26, -1
    0xBE9B03FF, 0x890003FF, // s_mov_b32 s27, 0x890003ff
    0xBF8CC07F, // s_waitcnt lgkmcnt(0)
    0x8F1C8502, // s_lshl_b32 s28, s2, 5
    0x4A02001C, // v_add_nc_u32_e32 v1, s28, v0
    0x34040285, // v_lshlrev_b32_e32 v2, 5, v1
    0xDC388000, 0x030A0002, // global_load_dwordx4 v[3:6], v2, s[10:11]
    0xDC388010, 0x070A0002, // global_load_dwordx4 v[7:10], v2, s[10:11] offset:16
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x7E680280, // v_mov_b32_e32 v52, 0
    0x7E6A0280, // v_mov_b32_e32 v53, 0
    0x7E4C0280, // v_mov_b32_e32 v38, 0
    0x7E4602C1, // v_mov_b32_e32 v35, -1
    0x7E4802C1, // v_mov_b32_e32 v36, -1
    0x7E800306, // v_mov_b32_e32 v64, v6
    0x36141481, // v_and_b32_e32 v10, 1, v10
    0x7E7C0280, // v_mov_b32_e32 v62, 0
    0x7E7E0280, // v_mov_b32_e32 v63, 0
];

#[rustfmt::skip]
const BEGIN: &[u32] = &[
    0x7E7A0213, // v_mov_b32_e32 v61, s19
    0x7E160303, // v_mov_b32_e32 v11, v3
    0x7E180304, // v_mov_b32_e32 v12, v4
    0x7E1A0305, // v_mov_b32_e32 v13, v5
    0x7E1C0307, // v_mov_b32_e32 v14, v7
    0x7E1E0308, // v_mov_b32_e32 v15, v8
    0x7E200309, // v_mov_b32_e32 v16, v9
    0x7D8A1480, // v_cmp_ne_u32_e32 vcc_lo, 0, v10
    0x7E580210, // v_mov_b32_e32 v44, s16
    0x023E5808, // v_cndmask_b32_e32 v31, s8, v44, vcc_lo
    0x7E580211, // v_mov_b32_e32 v44, s17
    0x02405809, // v_cndmask_b32_e32 v32, s9, v44, vcc_lo
    0x7E580212, // v_mov_b32_e32 v44, s18
    0x023C580E, // v_cndmask_b32_e32 v30, s14, v44, vcc_lo
    0x7E60031E, // v_mov_b32_e32 v48, v30
    0x7E420280, // v_mov_b32_e32 v33, 0
    0x7E440280, // v_mov_b32_e32 v34, 0
    0x7E4A02C1, // v_mov_b32_e32 v37, -1
    0x7E5E02C1, // v_mov_b32_e32 v47, -1
    0x7E620280, // v_mov_b32_e32 v49, 0
    0x7E660280, // v_mov_b32_e32 v51, 0
    0xBEA8037E, // s_mov_b32 s40, exec_lo
];

#[rustfmt::skip]
const LOOP: &[u32] = &[
    // loop:
    0x4A4C4C81, // v_add_nc_u32_e32 v38, 1, v38
    0x7D843CC1, // v_cmp_eq_u32_e32 vcc_lo, -1, v30
    0xBE9E3C6A, // s_and_saveexec_b32 s30, vcc_lo
    0xBF880043, // s_cbranch_execz have_node
    // the level: its floor in the ring and its bit
    0x7D844AC1, // v_cmp_eq_u32_e32 vcc_lo, -1, v37
    0xD501002B, 0x01A90122, // v_cndmask_b32_e64 v43, v34, 0, vcc_lo
    0xD501002C, 0x01A90282, // v_cndmask_b32_e64 v44, 2, 1, vcc_lo
    0x7D8A5721, // v_cmp_ne_u32_e32 vcc_lo, v33, v43
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0xBF88000F, // s_cbranch_execz popped
    0x4A4242C1, // v_add_nc_u32_e32 v33, -1, v33
    0x365A428F, // v_and_b32_e32 v45, 15, v33
    0x345A5A87, // v_lshlrev_b32_e32 v45, 7, v45
    0xD746002D, 0x04B50500, // v_lshl_add_u32 v45, v0, 2, v45
    0x7E5C02C1, // v_mov_b32_e32 v46, -1
    0xD8B40000, 0x1E002E2D, // ds_wrxchg_rtn_b32 v30, v45, v46
    0xBF8CC07F, // s_waitcnt lgkmcnt(0)
    // written over: the older ones are too
    0x7D843CC1, // v_cmp_eq_u32_e32 vcc_lo, -1, v30
    0xD501002D, 0x01AA5880, // v_cndmask_b32_e64 v45, 0, v44, vcc_lo
    0x38625B31, // v_or_b32_e32 v49, v49, v45
    0x02425721, // v_cndmask_b32_e32 v33, v33, v43, vcc_lo
    0x0260611E, // v_cndmask_b32_e32 v48, v30, v48, vcc_lo
    // popped:
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    0x7D843CC1, // v_cmp_eq_u32_e32 vcc_lo, -1, v30
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0xBF880027, // s_cbranch_execz climbed
    0x365A5931, // v_and_b32_e32 v45, v49, v44
    0x7D8A5A80, // v_cmp_ne_u32_e32 vcc_lo, 0, v45
    0xBEA13C6A, // s_and_saveexec_b32 s33, vcc_lo
    0xBF88000E, // s_cbranch_execz no_parent
    0x2C5A6083, // v_lshrrev_b32_e32 v45, 3, v48
    0x345A5A82, // v_lshlrev_b32_e32 v45, 2, v45
    0x4C5A5AC4, // v_sub_nc_u32_e32 v45, -4, v45
    0xD6FF0028, 0x02023E83, // v_lshlrev_b64 v[40:41], 3, v[31:32]
    0xD70F6A28, 0x02025B28, // v_add_co_u32 v40, vcc_lo, v40, v45
    0x505252C1, // v_add_co_ci_u32_e32 v41, vcc_lo, -1, v41, vcc_lo
    0xDC308000, 0x1E7D0028, // global_load_dword v30, v[40:41], off
    0x7E5E0330, // v_mov_b32_e32 v47, v48
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x7D8A3CC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v30
    0x02603D30, // v_cndmask_b32_e32 v48, v48, v30, vcc_lo
    // no_parent:
    0xBEFE0321, // s_mov_b32 exec_lo, s33
    // the level is through
    0x7D843CC1, // v_cmp_eq_u32_e32 vcc_lo, -1, v30
    0xBEA13C6A, // s_and_saveexec_b32 s33, vcc_lo
    0xBF880011, // s_cbranch_execz climbed
    0x7E5E02C1, // v_mov_b32_e32 v47, -1
    0x7D8A4AC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v37
    0xD5010033, 0x01A90081, // v_cndmask_b32_e64 v51, 1, 0, vcc_lo
    0x02604B30, // v_cndmask_b32_e32 v48, v48, v37, vcc_lo
    0x7D8A1480, // v_cmp_ne_u32_e32 vcc_lo, 0, v10
    0x7E5A0210, // v_mov_b32_e32 v45, s16
    0x023E5A08, // v_cndmask_b32_e32 v31, s8, v45, vcc_lo
    0x7E5A0211, // v_mov_b32_e32 v45, s17
    0x02405A09, // v_cndmask_b32_e32 v32, s9, v45, vcc_lo
    0x7E160303, // v_mov_b32_e32 v11, v3
    0x7E180304, // v_mov_b32_e32 v12, v4
    0x7E1A0305, // v_mov_b32_e32 v13, v5
    0x7E1C0307, // v_mov_b32_e32 v14, v7
    0x7E1E0308, // v_mov_b32_e32 v15, v8
    0x7E200309, // v_mov_b32_e32 v16, v9
    0x7E4A02C1, // v_mov_b32_e32 v37, -1
    // climbed:
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    // have_node:
    0xBEFE031E, // s_mov_b32 exec_lo, s30
    0x7E22550E, // v_rcp_f32_e32 v17, v14
    0x7E24550F, // v_rcp_f32_e32 v18, v15
    0x7E265510, // v_rcp_f32_e32 v19, v16
    0x7D8A3CC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v30
    0xBE9E3C6A, // s_and_saveexec_b32 s30, vcc_lo
    0xBF8800BE, // s_cbranch_execz step_done
    0xD70F6A28, 0x02023D1F, // v_add_co_u32 v40, vcc_lo, v31, v30
    0x50524080, // v_add_co_ci_u32_e32 v41, vcc_lo, 0, v32, vcc_lo
    0xF19C9F07, 0x00061428, 0x0C0B0629, 0x100F0E0D, 0x00131211, // image_bvh64_intersect_ray v[20:23], [v40, v41, v6, v11, v12, v13, v14, v15, v16, v17, v18, v19], s[24:27]
    0x36543C87, // v_and_b32_e32 v42, 7, v30
    0x36563C86, // v_and_b32_e32 v43, 6, v30
    0x7E4E02C1, // v_mov_b32_e32 v39, -1
    // the node's bytes
    0x2C583C83, // v_lshrrev_b32_e32 v44, 3, v30
    0x34585886, // v_lshlrev_b32_e32 v44, 6, v44
    0xD6FF0028, 0x02023E83, // v_lshlrev_b64 v[40:41], 3, v[31:32]
    0xD70F6A28, 0x02025928, // v_add_co_u32 v40, vcc_lo, v40, v44
    0x50525280, // v_add_co_ci_u32_e32 v41, vcc_lo, 0, v41, vcc_lo
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x7D885484, // v_cmp_gt_u32_e32 vcc_lo, 4, v42
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0xBF880037, // s_cbranch_execz not_triangle
    0x7E5A5515, // v_rcp_f32_e32 v45, v21
    0x105A292D, // v_mul_f32_e32 v45, v45, v20
    0x7C065A80, // v_cmp_le_f32_e32 vcc_lo, 0, v45
    0xD4010022, 0x02020D2D, // v_cmp_lt_f32_e64 s34, v45, v6
    0x87226A22, // s_and_b32 s34, s34, vcc_lo
    // flags bit 2: the back faces are left out, bit 3: the front ones
    0xD4010023, 0x02022A80, // v_cmp_lt_f32_e64 s35, 0, v21
    0xD501002E, 0x008D1084, // v_cndmask_b32_e64 v46, 4, 8, s35
    0x365C5C0F, // v_and_b32_e32 v46, s15, v46
    0x7D845C80, // v_cmp_eq_u32_e32 vcc_lo, 0, v46
    0x87226A22, // s_and_b32 s34, s34, vcc_lo
    0xBEA13C22, // s_and_saveexec_b32 s33, s34
    0xBF88001C, // s_cbranch_execz no_hit
    // the program's own test of a hit: a table by triangle and instance
    0x2C5C4A84, // v_lshrrev_b32_e32 v46, 4, v37
    0x165C5CFF, 0x000003D1, // v_mul_u32_u24_e32 v46, 0x3d1, v46
    0x16583C9F, // v_mul_u32_u24_e32 v44, 31, v30
    0x4A5C592E, // v_add_nc_u32_e32 v46, v46, v44
    0x365C5CFF, 0x0000FFFF, // v_and_b32_e32 v46, 0xffff, v46
    0x34585C82, // v_lshlrev_b32_e32 v44, 2, v46
    0xDC308000, 0x2C14002C, // global_load_dword v44, v44, s[20:21]
    0x9024900F, // s_lshr_b32 s36, s15, 16
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x36585824, // v_and_b32_e32 v44, s36, v44
    0x7D845824, // v_cmp_eq_u32_e32 vcc_lo, s36, v44
    0x877E6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
    0x4A6A6A81, // v_add_nc_u32_e32 v53, 1, v53
    0x165C5CFF, 0x00010DCD, // v_mul_u32_u24_e32 v46, 0x10dcd, v46
    0x4A685D34, // v_add_nc_u32_e32 v52, v52, v46
    0x7E46031E, // v_mov_b32_e32 v35, v30
    0x7E480325, // v_mov_b32_e32 v36, v37
    // bit 1: the extent stays, bit 0: any hit ends the walk
    0xD51B002C, 0x0201040F, // v_and_b32_e64 v44, s15, 2
    0x7D845880, // v_cmp_eq_u32_e32 vcc_lo, 0, v44
    0x020C5B06, // v_cndmask_b32_e32 v6, v6, v45, vcc_lo
    0xD51B002C, 0x0201020F, // v_and_b32_e64 v44, s15, 1
    0x38665933, // v_or_b32_e32 v51, v51, v44
    // no_hit:
    0xBEFE0321, // s_mov_b32 exec_lo, s33
    // a node of two: on to the second
    0xDC308030, 0x2C7D0028, // global_load_dword v44, v[40:41], off offset:48
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x365858FF, 0x00000080, // v_and_b32_e32 v44, 0x80, v44
    0x7D8A5880, // v_cmp_ne_u32_e32 vcc_lo, 0, v44
    0xD4C20022, 0x02025480, // v_cmp_eq_u32_e64 s34, 0, v42
    0x876A226A, // s_and_b32 vcc_lo, vcc_lo, s34
    0x38583C81, // v_or_b32_e32 v44, 1, v30
    0x024E5927, // v_cndmask_b32_e32 v39, v39, v44, vcc_lo
    // not_triangle:
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    0x7D845684, // v_cmp_eq_u32_e32 vcc_lo, 4, v43
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0xBF880039, // s_cbranch_execz not_box
    // climbed to: only what comes after the child it was reached from
    0x7D8A5EC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v47
    0xBEA13C6A, // s_and_saveexec_b32 s33, vcc_lo
    0xBF880014, // s_cbranch_execz no_filter
    0xD4C20022, 0x02025F14, // v_cmp_eq_u32_e64 s34, v20, v47
    0xD4C20023, 0x02025F15, // v_cmp_eq_u32_e64 s35, v21, v47
    0xD4C20024, 0x02025F16, // v_cmp_eq_u32_e64 s36, v22, v47
    0xD501002C, 0x00922EC1, // v_cndmask_b32_e64 v44, -1, v23, s36
    0xD501002C, 0x008E2D2C, // v_cndmask_b32_e64 v44, v44, v22, s35
    0xD5010014, 0x008A2B2C, // v_cndmask_b32_e64 v20, v44, v21, s34
    0xD501002D, 0x008E2EC1, // v_cndmask_b32_e64 v45, -1, v23, s35
    0xD5010015, 0x008A2D2D, // v_cndmask_b32_e64 v21, v45, v22, s34
    0xD5010016, 0x008A2EC1, // v_cndmask_b32_e64 v22, -1, v23, s34
    0x7E2E02C1, // v_mov_b32_e32 v23, -1
    0x7E5E02C1, // v_mov_b32_e32 v47, -1
    // no_filter:
    0xBEFE0321, // s_mov_b32 exec_lo, s33
    0x7E4E0314, // v_mov_b32_e32 v39, v20
    0x7D8A2EC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v23
    0xBEA13C6A, // s_and_saveexec_b32 s33, vcc_lo
    0x3658428F, // v_and_b32_e32 v44, 15, v33
    0x34585887, // v_lshlrev_b32_e32 v44, 7, v44
    0xD746002C, 0x04B10500, // v_lshl_add_u32 v44, v0, 2, v44
    0xD8340000, 0x0000172C, // ds_write_b32 v44, v23
    0x4A424281, // v_add_nc_u32_e32 v33, 1, v33
    0xBEFE0321, // s_mov_b32 exec_lo, s33
    0x7D8A2CC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v22
    0xBEA13C6A, // s_and_saveexec_b32 s33, vcc_lo
    0x3658428F, // v_and_b32_e32 v44, 15, v33
    0x34585887, // v_lshlrev_b32_e32 v44, 7, v44
    0xD746002C, 0x04B10500, // v_lshl_add_u32 v44, v0, 2, v44
    0xD8340000, 0x0000162C, // ds_write_b32 v44, v22
    0x4A424281, // v_add_nc_u32_e32 v33, 1, v33
    0xBEFE0321, // s_mov_b32 exec_lo, s33
    0x7D8A2AC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v21
    0xBEA13C6A, // s_and_saveexec_b32 s33, vcc_lo
    0x3658428F, // v_and_b32_e32 v44, 15, v33
    0x34585887, // v_lshlrev_b32_e32 v44, 7, v44
    0xD746002C, 0x04B10500, // v_lshl_add_u32 v44, v0, 2, v44
    0xD8340000, 0x0000152C, // ds_write_b32 v44, v21
    0x4A424281, // v_add_nc_u32_e32 v33, 1, v33
    0xBEFE0321, // s_mov_b32 exec_lo, s33
    0x7D8A4EC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v39
    0x02604F30, // v_cndmask_b32_e32 v48, v48, v39, vcc_lo
    // not_box:
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    0x7D845486, // v_cmp_eq_u32_e32 vcc_lo, 6, v42
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0xBF88002E, // s_cbranch_execz not_instance
    0xDC388030, 0x367D0028, // global_load_dwordx4 v[54:57], v[40:41], off offset:48
    0x93A4FF0F, 0x00080008, // s_bfe_u32 s36, s15, 0x80008
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x2C586C98, // v_lshrrev_b32_e32 v44, 24, v54
    0x36585824, // v_and_b32_e32 v44, s36, v44
    0x7D8A5880, // v_cmp_ne_u32_e32 vcc_lo, 0, v44
    0xBEA13C6A, // s_and_saveexec_b32 s33, vcc_lo
    0xBF880024, // s_cbranch_execz not_instance
    0x7E4A031E, // v_mov_b32_e32 v37, v30
    0x7E440321, // v_mov_b32_e32 v34, v33
    0x36626281, // v_and_b32_e32 v49, 1, v49
    0x364E70FF, 0x3FFFFFFF, // v_and_b32_e32 v39, 0x3fffffff, v56
    0x7E600327, // v_mov_b32_e32 v48, v39
    0x343E7285, // v_lshlrev_b32_e32 v31, 5, v57
    0x2C40729B, // v_lshrrev_b32_e32 v32, 27, v57
    0xDC388040, 0x367D0028, // global_load_dwordx4 v[54:57], v[40:41], off offset:64
    0xDC388050, 0x2B7D0028, // global_load_dwordx4 v[43:46], v[40:41], off offset:80
    0xDC388060, 0x187D0028, // global_load_dwordx4 v[24:27], v[40:41], off offset:96
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x10160739, // v_mul_f32_e32 v11, v57, v3
    0x5616092B, // v_fmac_f32_e32 v11, v43, v4
    0x56160B2C, // v_fmac_f32_e32 v11, v44, v5
    0x06166D0B, // v_add_f32_e32 v11, v11, v54
    0x101C0F39, // v_mul_f32_e32 v14, v57, v7
    0x561C112B, // v_fmac_f32_e32 v14, v43, v8
    0x561C132C, // v_fmac_f32_e32 v14, v44, v9
    0x1018072D, // v_mul_f32_e32 v12, v45, v3
    0x5618092E, // v_fmac_f32_e32 v12, v46, v4
    0x56180B18, // v_fmac_f32_e32 v12, v24, v5
    0x06186F0C, // v_add_f32_e32 v12, v12, v55
    0x101E0F2D, // v_mul_f32_e32 v15, v45, v7
    0x561E112E, // v_fmac_f32_e32 v15, v46, v8
    0x561E1318, // v_fmac_f32_e32 v15, v24, v9
    0x101A0719, // v_mul_f32_e32 v13, v25, v3
    0x561A091A, // v_fmac_f32_e32 v13, v26, v4
    0x561A0B1B, // v_fmac_f32_e32 v13, v27, v5
    0x061A710D, // v_add_f32_e32 v13, v13, v56
    0x10200F19, // v_mul_f32_e32 v16, v25, v7
    0x5620111A, // v_fmac_f32_e32 v16, v26, v8
    0x5620131B, // v_fmac_f32_e32 v16, v27, v9
    // not_instance:
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    0x7E3C0327, // v_mov_b32_e32 v30, v39
    // step_done:
    0xBEFE031E, // s_mov_b32 exec_lo, s30
    // the walk is through: another from the other top level, or none
    0x7D8A6680, // v_cmp_ne_u32_e32 vcc_lo, 0, v51
    0xBE9E3C6A, // s_and_saveexec_b32 s30, vcc_lo
    0xBF880025, // s_cbranch_execz go_on
    0x4A7A7AC1, // v_add_nc_u32_e32 v61, -1, v61
    0x7D8A7A80, // v_cmp_ne_u32_e32 vcc_lo, 0, v61
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0xBF880021, // s_cbranch_execz go_on
    0xD5690034, 0x02013F34, // v_mul_lo_u32 v52, v52, 31
    0x3A684734, // v_xor_b32_e32 v52, v52, v35
    0xD5690034, 0x02013F34, // v_mul_lo_u32 v52, v52, 31
    0x3A684934, // v_xor_b32_e32 v52, v52, v36
    0xD5690034, 0x02013F34, // v_mul_lo_u32 v52, v52, 31
    0x3A680D34, // v_xor_b32_e32 v52, v52, v6
    0x7E4602C1, // v_mov_b32_e32 v35, -1
    0x7E4802C1, // v_mov_b32_e32 v36, -1
    0x7E0C0340, // v_mov_b32_e32 v6, v64
    0x3A141481, // v_xor_b32_e32 v10, 1, v10
    0x7E160303, // v_mov_b32_e32 v11, v3
    0x7E180304, // v_mov_b32_e32 v12, v4
    0x7E1A0305, // v_mov_b32_e32 v13, v5
    0x7E1C0307, // v_mov_b32_e32 v14, v7
    0x7E1E0308, // v_mov_b32_e32 v15, v8
    0x7E200309, // v_mov_b32_e32 v16, v9
    0x7D8A1480, // v_cmp_ne_u32_e32 vcc_lo, 0, v10
    0x7E580210, // v_mov_b32_e32 v44, s16
    0x023E5808, // v_cndmask_b32_e32 v31, s8, v44, vcc_lo
    0x7E580211, // v_mov_b32_e32 v44, s17
    0x02405809, // v_cndmask_b32_e32 v32, s9, v44, vcc_lo
    0x7E580212, // v_mov_b32_e32 v44, s18
    0x023C580E, // v_cndmask_b32_e32 v30, s14, v44, vcc_lo
    0x7E60031E, // v_mov_b32_e32 v48, v30
    0x7E420280, // v_mov_b32_e32 v33, 0
    0x7E440280, // v_mov_b32_e32 v34, 0
    0x7E4A02C1, // v_mov_b32_e32 v37, -1
    0x7E5E02C1, // v_mov_b32_e32 v47, -1
    0x7E620280, // v_mov_b32_e32 v49, 0
    0x7E660280, // v_mov_b32_e32 v51, 0
    // go_on:
    0xBEFE031E, // s_mov_b32 exec_lo, s30
    0x7D846680, // v_cmp_eq_u32_e32 vcc_lo, 0, v51
    0x877E6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
    0xBF89FEC7, // s_cbranch_execnz loop
    0xBEFE0328, // s_mov_b32 exec_lo, s40
];

#[rustfmt::skip]
const AGAIN: &[u32] = &[
    0x7E7C0323, // v_mov_b32_e32 v62, v35
    0x7E7E0306, // v_mov_b32_e32 v63, v6
    0x7E0C0340, // v_mov_b32_e32 v6, v64
    0x7E4602C1, // v_mov_b32_e32 v35, -1
    0x7E4802C1, // v_mov_b32_e32 v36, -1
];

#[rustfmt::skip]
const END: &[u32] = &[
    0x34040285, // v_lshlrev_b32_e32 v2, 5, v1
    0x7E0E0323, // v_mov_b32_e32 v7, v35
    0x7E100324, // v_mov_b32_e32 v8, v36
    0x7E120326, // v_mov_b32_e32 v9, v38
    0x7E6C033E, // v_mov_b32_e32 v54, v62
    0x7E6E033F, // v_mov_b32_e32 v55, v63
    0xDC788000, 0x000C0602, // global_store_dwordx4 v2, v[6:9], s[12:13]
    0xDC788010, 0x000C3402, // global_store_dwordx4 v2, v[52:55], s[12:13] offset:16
    0xBF810000, // s_endpgm
];

/// How [`LOOP`] holds the ray's mask against an instance's: its byte of the
/// flags, the instance's, both, whether any bit is left, and the way past
/// the instance.
pub const MASK_TEST: [u32; 8] = [
    0x93A4_FF0F, 0x0008_0008, 0xBF8C_3F70, 0x2C58_6C98, 0x3658_5824, 0x7D8A_5880, 0xBEA1_3C6A, 0xBF88_0024,
];

/// `native` with the instructions `from` as `to`, as many dwords, the
/// `n`th time they come.
pub fn with(native: &NativeProgram, n: usize, from: &[u32], to: &[u32]) -> NativeProgram {
    let bytes = |of: &[u32]| -> Vec<u8> { of.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let (from, to) = (bytes(from), bytes(to));
    assert_eq!(from.len(), to.len());
    let at = |k: &usize| native.code[*k..].starts_with(&from);
    let at = (0..native.code.len()).step_by(4).filter(at).nth(n).expect("those instructions");
    let mut native = native.clone();
    native.code[at..at + to.len()].copy_from_slice(&to);
    native
}
