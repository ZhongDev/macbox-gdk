//! `ds_max_f32` and `ds_min_f32` (`lower::lds_float`): synthetic GFX10
//! compute programs that lower on any host and, on Windows (D3DMetal under
//! Wine on macOS), run on the hardware GPU against RDNA2's rules.

use super::{HostShader, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const DS_WRITE_B32: u8 = 0x0D;
const DS_MIN_F32: u8 = 0x12;
const DS_MAX_F32: u8 = 0x13;
const DS_ADD_F32: u8 = 0x15;
const DS_MIN_RTN_F32: u8 = 0x32;
const DS_MAX_RTN_F32: u8 = 0x33;
const DS_READ_B32: u8 = 0x36;

/// VOP1 `op vdst, src0` (`src0`: 0..105 SGPR, 128.. inline, 256.. VGPR).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// DS `op v<dst>, v<addr>, v<data0>, v<data1>` at offset 0.
const fn ds(op: u8, dst: u8, addr: u8, data0: u8, data1: u8) -> [u32; 2] {
    [
        0x36 << 26 | (op as u32) << 18,
        (dst as u32) << 24 | (data1 as u32) << 16 | (data0 as u32) << 8 | addr as u32,
    ]
}

/// A wave32 compute program of `threads` threads in x (thread index in
/// `v0`) with `lds_bytes` of LDS: four root constants copied from `s0..s3`
/// into `v1..v4`, then `body`, then every thread stores `v0` to dword 0 of
/// the raw UAV in the table at `s4`.
fn build(body: &[u32], threads: u32, lds_bytes: u32) -> Result<HostShader, crate::ShaderError> {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    for i in 0..4u16 {
        words.push(vop1(1, i as u8 + 1, i)); // v_mov_b32 v<i+1>, s<i>
    }
    words.extend_from_slice(body);
    // buffer_store_dword v0, off, s[8:11], 0
    words.extend([0xE070_0000, 0x8002_0000, S_ENDPGM]);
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
            rsrc2: 5 << 1 | (lds_bytes / 512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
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
    })?;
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
    #[cfg(windows)]
    {
        use super::validator::Validator;
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
    }
    Ok(shader)
}

/// `v5 = 0`, `LDS[0] = v1`, then `op` with `v2` (and `v3`): `v0` is the old
/// value for a returning `op`, else the dword read back.
fn one_dword(op: u8, returns: bool) -> Vec<u32> {
    let mut body = vec![vop1(1, 5, 128)]; // v_mov_b32 v5, 0
    body.extend(ds(DS_WRITE_B32, 0, 5, 1, 0));
    body.extend(ds(op, 0, 5, 2, 3));
    if !returns {
        body.extend(ds(DS_READ_B32, 0, 5, 0, 0));
    }
    body
}

/// The float atomics translate, plain and returning; `ds_add_f32`, which
/// has no lowering, is refused by its own name.
#[test]
fn lds_float_min_max_translate_and_other_float_atomics_name_themselves() {
    for (op, returns) in [
        (DS_MAX_F32, false),
        (DS_MIN_F32, false),
        (DS_MAX_RTN_F32, true),
        (DS_MIN_RTN_F32, true),
    ] {
        build(&one_dword(op, returns), 1, 512).unwrap_or_else(|e| panic!("{op:#x}: {e}"));
    }
    let refused = build(&one_dword(DS_ADD_F32, false), 1, 512).map(|_| ());
    assert!(format!("{refused:?}").contains("ds_add_f32"), "{refused:?}");
}

#[cfg(windows)]
mod gpu {
    use super::*;
    use crate::emit::host::{Dispatch, Host, Root, View};

    const S_BARRIER: u32 = 0xBF8A_0000;
    const DS_CMPST_B32: u8 = 0x10;

    /// What RDNA2 writes for `ds_max_f32` / `ds_min_f32` over a dword
    /// holding `old` with `data` (bits), as measured on gfx1036 with f32
    /// denormals kept: an sNaN, data first, then memory, is written
    /// quieted; otherwise a NaN loses to a number (two quiet NaNs give the
    /// data); numbers compare as floats with -0 below +0.
    fn lds_min_max_ref(old: u32, data: u32, max: bool) -> u32 {
        let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
        let snan = |x: u32| nan(x) && x & 0x40_0000 == 0;
        let key = |x: u32| {
            let b = x as i32;
            if b < 0 { b ^ 0x7FFF_FFFF } else { b }
        };
        if snan(data) {
            return data | 0x40_0000;
        }
        if snan(old) {
            return old | 0x40_0000;
        }
        match (nan(data), nan(old)) {
            (true, true) | (false, true) => return data,
            (true, false) => return old,
            (false, false) => {}
        }
        let take = if max {
            key(data) > key(old)
        } else {
            key(data) < key(old)
        };
        if take { data } else { old }
    }

    /// Runs `shader` on the hardware GPU once per input set (`s0..s3`) and
    /// gives dword 0 of the UAV each time; `None` without a device.
    fn run(shader: &HostShader, cases: &[[u32; 4]]) -> Option<Vec<u32>> {
        let _one = crate::emit::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return None;
        };
        let (root, pso) = host.compute_pipeline(shader).expect("compute pipeline");
        let mut got = Vec::new();
        for inputs in cases {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => inputs[u.dword as usize],
                    _ => 0,
                };
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(1)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .expect("dispatch");
            got.push(out[0][0]);
        }
        Some(got)
    }

    /// Every pair of ±0, ±1, ±2.5, ±1e-30, ± a denormal, ±inf, ±max and
    /// quiet and signalling NaNs of both signs, in memory and as data: the
    /// dword after the plain form, and the old value from the returning
    /// one. `ds_cmpst_b32`, the compare-exchange the loop is made of, is
    /// checked first.
    #[test]
    fn ds_min_max_f32_order_floats_and_return_the_old_value() {
        let cmpst = build(&one_dword(DS_CMPST_B32, false), 1, 512).expect("translated");
        let Some(swapped) = run(&cmpst, &[[5, 5, 9, 0], [5, 4, 9, 0]]) else {
            return;
        };
        assert_eq!(swapped, [9, 5], "ds_cmpst_b32");
        let values = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            2.5,
            -2.5,
            1e-30,
            -1e-30,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
        ];
        let nans = [
            0x7FC0_0000u32,
            0xFFC0_0000,
            0x7F80_0001,
            0xFFA0_0000,
            0x7FBF_FFFF,
        ];
        let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).chain(nans).collect();
        let cases: Vec<[u32; 4]> = bits
            .iter()
            .flat_map(|&old| bits.iter().map(move |&data| [old, data, 0, 0]))
            .collect();
        for (op, returns, max) in [
            (DS_MAX_F32, false, true),
            (DS_MIN_F32, false, false),
            (DS_MAX_RTN_F32, true, true),
            (DS_MIN_RTN_F32, true, false),
        ] {
            let shader = build(&one_dword(op, returns), 1, 512).expect("translated");
            let got = run(&shader, &cases).expect("a device");
            for (case, got) in cases.iter().zip(got) {
                let want = if returns {
                    case[0]
                } else {
                    lds_min_max_ref(case[0], case[1], max)
                };
                assert_eq!(
                    got, want,
                    "op {op:#x} on {:#010x} with {:#010x}: {got:#010x}, want {want:#010x}",
                    case[0], case[1]
                );
            }
        }
    }

    /// 64 threads, two waves: `LDS[0] = s0`, then every thread applies
    /// `thread - 32` as a float, and all read the dword back.
    #[test]
    fn ds_min_max_f32_are_atomic_across_waves() {
        for (op, init, want) in [
            (DS_MAX_F32, f32::NEG_INFINITY, 31.0f32),
            (DS_MAX_F32, 100.0, 100.0),
            (DS_MIN_F32, f32::INFINITY, -32.0),
            (DS_MIN_F32, -0.0, -32.0),
        ] {
            let mut body = vec![vop1(1, 5, 128)]; // v_mov_b32 v5, 0
            body.extend(ds(DS_WRITE_B32, 0, 5, 1, 0));
            body.push(S_BARRIER);
            body.push(0x4C0C_0700); // v_sub_nc_u32 v6, v0, v3
            body.push(vop1(5, 6, 256 + 6)); // v_cvt_f32_i32 v6, v6
            body.extend(ds(op, 0, 5, 6, 0));
            body.push(S_BARRIER);
            body.extend(ds(DS_READ_B32, 0, 5, 0, 0));
            let shader = build(&body, 64, 512).expect("translated");
            let Some(got) = run(&shader, &[[init.to_bits(), 0, 32, 0]]) else {
                return;
            };
            assert_eq!(f32::from_bits(got[0]), want, "op {op:#x} from {init}");
        }
    }
}
