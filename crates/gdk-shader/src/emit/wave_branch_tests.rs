//! Lanes outside EXEC at a branch on wave-uniform data, run on the host
//! GPU: synthetic wave32 compute programs of one group of 32 threads,
//! each lane storing a scalar the wave computed after EXEC is restored.
//!
//! The console's wave goes one way at `v_cmp_eq_u32 vcc, s0, 0;
//! s_cbranch_vccz`, and every lane stores the scalars that way computed.
//! Taken per lane (`Options::per_lane_branches`), the lanes outside EXEC
//! went the other way and stored scalars of their own. Inside the branch a
//! `v_readfirstlane_b32` reads the lowest lane of EXEC, not the host's
//! first lane, which can be one outside EXEC whose register the branch
//! never wrote.

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
/// `s_mov_b32 s5, 0`, `s_load_dwordx4 s[8:11], s[4:5], 0`, then
/// `s_waitcnt lgkmcnt(0)`: the UAV's descriptor from the table in `s4`.
const START: [u32; 4] = [0xBE85_0380, 0xF408_0202, 0xFA00_0000, 0xBF8C_C07F];
/// `v_lshlrev_b32 v4, 2, v0`, `buffer_store_dword v3, v4, s[8:11], 0
/// offen`: each lane's `v3` at its own dword.
const STORE: [u32; 3] = [0x3408_0082, 0xE070_1000, 0x8002_0304];

/// Lowers wave32 `body` (between [`START`] and [`STORE`]) for one group of
/// 32 threads, `s0` a root constant and `s4` the UAV's table.
pub(super) fn build(body: &[u32], per_lane_branches: bool) -> HostShader {
    let words: Vec<u32> = START
        .iter()
        .chain(body)
        .chain(&STORE)
        .chain(&[S_ENDPGM])
        .copied()
        .collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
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
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    p.per_lane_branches = per_lane_branches;
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("io");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac: Default::default(),
        host_wave32: false,
        view_marks: false,
    })
    .expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: l.samplers,
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_srv_bytes: l.root_srv_bytes,
        memory: l.memory,
        memory_writes: l.memory_writes,
        view_addresses: l.view_addresses,
        heap: l.heap,
        heap_writes: l.heap_writes,
        view_marks: l.view_marks,
        host_reads: Default::default(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// The 32 lanes' stored dwords with `s0 = s0`; `None` without a hardware
/// device of 32-lane waves.
pub(super) fn run(shader: &HostShader, s0: u32) -> Option<[u32; 32]> {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return None;
    };
    if host.wave32() != Ok(true) {
        eprintln!("no 32-lane waves; skipped");
        return None;
    }
    let (root, pso) = host.compute_pipeline(shader).expect("compute pipeline");
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        ud[u.index as usize] = match (u.root, u.slot, u.dword) {
            (RootType::Constants, 0, 0) => s0,
            _ => 0,
        };
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(32)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");
    let mut got = [0u32; 32];
    got.copy_from_slice(&out[0][..32]);
    Some(got)
}

/// EXEC is lanes 4 to 31; with `s0 = 0` the wave takes the branch, whose
/// loop counts `s20` up to the first lane's `v1`, 5 (lanes 0 to 3, outside
/// EXEC, still hold 7 there), so every lane stores 5; with `s0 = 1` it
/// skips it and every lane stores 0. Per lane, lanes 0 to 3 skipped the
/// branch and stored 0; with the branch taken alike but the host's first
/// lane read, every lane stored 7.
#[test]
fn lanes_outside_exec_take_a_branch_on_scalars_with_the_wave() {
    let body = [
        0x7E02_0287, // v_mov_b32 v1, 7
        0xBE8C_037E, // s_mov_b32 s12, exec_lo
        0xBE94_0380, // s_mov_b32 s20, 0
        0x7DA2_0083, // v_cmpx_lt_u32 exec, 3, v0
        0xD4C2_006A, // v_cmp_eq_u32 vcc, s0, 0
        0x0001_0000,
        0xBF86_0005, // s_cbranch_vccz -> the restore
        0x7E02_0285, // v_mov_b32 v1, 5
        0x7E2A_0501, // v_readfirstlane_b32 s21, v1
        0x8014_8114, // s_add_u32 s20, s20, 1
        0xBF0A_1514, // s_cmp_lt_u32 s20, s21
        0xBF85_FFFD, // s_cbranch_scc1 -> the add
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
        0x7E06_0214, // v_mov_b32 v3, s20
    ];
    let wave = build(&body, false);
    let Some(taken) = run(&wave, 0) else {
        return;
    };
    assert_eq!(taken, [5; 32], "the branch taken");
    assert_eq!(run(&wave, 1), Some([0; 32]), "the branch skipped");
    let mut apart = [5; 32];
    apart[..4].fill(0);
    let per_lane = build(&body, true);
    assert_eq!(run(&per_lane, 0), Some(apart), "per lane, as before");
}

/// `v_readfirstlane_b32` under a straight-line `v_cmpx` (no branch): the
/// lowest lane of EXEC, 4, whose `v1` is 5; the host's first lane, 0, holds
/// the 7 the narrowed code did not overwrite.
#[test]
fn a_first_lane_read_under_a_narrowed_exec_reads_the_lowest_lane_of_exec() {
    let body = [
        0x7E02_0287, // v_mov_b32 v1, 7
        0xBE8C_037E, // s_mov_b32 s12, exec_lo
        0x7DA2_0083, // v_cmpx_lt_u32 exec, 3, v0
        0x7E02_0285, // v_mov_b32 v1, 5
        0x7E2A_0501, // v_readfirstlane_b32 s21, v1
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
        0x7E06_0215, // v_mov_b32 v3, s21
    ];
    let Some(exec) = run(&build(&body, false), 0) else {
        return;
    };
    assert_eq!(exec, [5; 32]);
    assert_eq!(run(&build(&body, true), 0), Some([7; 32]), "as before");
}
