//! End-to-end tests of synthetic GFX10 image sampling lowered to DXIL,
//! validated by `dxil.dll` when present, and executed on the host GPU and
//! WARP: cube arrays.

use super::host::{Dispatch, Host, Root, View};
use super::valu_tests::{ONE_AT_A_TIME, lower_cs32_mac, user_data_cs32};
use super::{HostShader, lower};
use crate::native::ResourceType;
use windows::Win32::Graphics::Direct3D12::*;

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `s_load_dwordx<4 or 8> s[dst:], s[base:base+1], offset`.
const fn s_load(dwords: u32, dst: u32, base: u32, offset: u32) -> [u32; 2] {
    let op = if dwords == 8 { 3 } else { 2 };
    [
        0x3D << 26 | op << 18 | dst << 6 | base >> 1,
        125 << 25 | offset,
    ]
}

/// VOP1 `v_mov_b32 vdst, literal`.
const fn v_mov_literal(vdst: u8, value: u32) -> [u32; 2] {
    [0x7E00_02FF | (vdst as u32) << 17, value]
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// MIMG `op vdata, v[vaddr:], s[srsrc:srsrc+7], s[ssamp:ssamp+3] dmask dim`
/// (dim 3 is a cube).
const fn mimg(
    op: u32,
    dim: u32,
    dmask: u32,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    [
        0xF000_0000 | (op & 0x7F) << 18 | op >> 7 & 1 | dmask << 8 | dim << 3,
        vaddr as u32 | (vdata as u32) << 8 | (srsrc as u32 >> 2) << 16 | (ssamp as u32 >> 2) << 21,
    ]
}

const IMAGE_GET_RESINFO: u32 = 0x0E;
const IMAGE_SAMPLE_LZ: u32 = 0x27;
const IMAGE_GATHER4_LZ: u32 = 0x47;
const CUBE: u32 = 3;

/// A used resource for [`lower_cs32_mac`]: table user SGPR, kind, table
/// offset in dwords, descriptor dwords.
type Used = (u8, ResourceType, u32, u8);

/// Descriptors: s[8:15] the first texture (heap index 0), s[20:23] the raw
/// UAV (1), s[24:31] the second texture (2), s[16:19] the sampler.
fn prefix() -> (Vec<u32>, [Used; 4]) {
    let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
    for (dwords, dst, base, offset) in [
        (8, 8, 4, 0),
        (4, 20, 4, 0x20),
        (8, 24, 4, 0x40),
        (4, 16, 6, 0),
    ] {
        words.extend(s_load(dwords, dst, base, offset));
    }
    let used = [
        (4, ResourceType::Srv, 0, 8),
        (4, ResourceType::Uav, 8, 4),
        (4, ResourceType::Srv, 16, 8),
        (6, ResourceType::Sampler, 0, 4),
    ];
    (words, used)
}

fn point_sampler() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    }
}

/// Runs `shader` (a [`lower_cs32_mac`] program) on the hardware adapter and
/// WARP and returns each one's first `n` UAV dwords.
fn run(shader: &HostShader, views: &[View], n: usize) -> Vec<(&'static str, Vec<u32>)> {
    let samplers = [point_sampler()];
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let got = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(user_data_cs32(shader, 0)))],
                    views,
                    samplers: &samplers,
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        out.push((label, got[0][..n].to_vec()));
    }
    out
}

/// Faces of the cube samples at the two-cube view, then at the one-cube
/// view: the face operand is 8 × the slice plus the face.
const ARRAY_FACES: [f32; 8] = [8.0, 9.0, 0.0, 5.0, 13.0, 16.0, -1.0, f32::NAN];
const ONE_CUBE_FACES: [f32; 3] = [8.0, 13.0, 3.0];

/// A program of cube samples (`image_sample_lz`, face centre) at the faces
/// above, a size query (`image_get_resinfo`, level 0) of each view and a
/// gather (`image_gather4_lz`) at face operand 9 of the first, stored in
/// that order.
fn cube_program(mac: lower::Mac) -> HostShader {
    let (mut words, used) = prefix();
    let mut at = 0u16;
    let mut store = |words: &mut Vec<u32>, v: u8| {
        words.extend(buffer_store_dword(v, 20, at));
        at += 4;
    };
    for (faces, srsrc) in [(&ARRAY_FACES[..], 8), (&ONE_CUBE_FACES[..], 24)] {
        for &face in faces {
            words.extend(v_mov_literal(1, 1.5f32.to_bits()));
            words.extend(v_mov_literal(2, 1.5f32.to_bits()));
            words.extend(v_mov_literal(3, face.to_bits()));
            words.extend(mimg(IMAGE_SAMPLE_LZ, CUBE, 1, 1, 5, srsrc, 16));
            store(&mut words, 5);
        }
    }
    words.extend(v_mov_literal(10, 0));
    for srsrc in [8, 24] {
        words.extend(mimg(IMAGE_GET_RESINFO, CUBE, 0xF, 10, 6, srsrc, 0));
        for v in 6..10 {
            store(&mut words, v);
        }
    }
    words.extend(v_mov_literal(3, 9.0f32.to_bits()));
    words.extend(mimg(IMAGE_GATHER4_LZ, CUBE, 1, 1, 11, 8, 16));
    for v in 11..15 {
        store(&mut words, v);
    }
    words.push(S_ENDPGM);
    lower_cs32_mac(&words, &used, true, (false, false, false), mac)
}

/// `n` cubes of 4x4 faces, each face's texels all `value(face)` (faces of
/// a cube in turn, cube after cube).
fn cubes(n: usize, value: impl Fn(usize) -> f32) -> Vec<[f32; 4]> {
    (0..6 * n).flat_map(|f| vec![[value(f); 4]; 16]).collect()
}

/// Cube arrays: the face operand of a cube image operation is 8 × the
/// slice plus the face (`cube_direction`), clamped to the view's last cube;
/// a size query gives 6 × the cubes as the depth. Two cubes: cube 0 all
/// 10, cube 1's +X 20 and its other faces 30; one cube whose face `k`
/// holds 100 + k. Before, every slice past the first sampled +X of the
/// first cube (face operand 8 read 10) and the depth was 1.
#[test]
fn cube_arrays_sample_the_slice_of_the_face_operand() {
    let shader = cube_program(lower::Mac::default());
    let two = cubes(2, |f| match f {
        0..=5 => 10.0,
        6 => 20.0,
        _ => 30.0,
    });
    let one = cubes(1, |f| 100.0 + f as f32);
    let views = [
        View::CubeArray(4, 2, &two),
        View::RawUav(27),
        View::Cube(4, &one),
    ];
    let mut want: Vec<u32> = [
        20.0f32, 30.0, 10.0, 10.0, 30.0, 20.0, 10.0, 10.0, 100.0, 105.0, 103.0,
    ]
    .map(f32::to_bits)
    .to_vec();
    want.extend([4, 4, 12, 1, 4, 4, 6, 1]);
    want.extend([30.0f32.to_bits(); 4]);
    for (label, got) in run(&shader, &views, want.len()) {
        assert_eq!(got, want, "{label}");
    }
}

/// With `Mac::no_cube_arrays` (`MACBOX_CUBE_ARRAYS=0`) cubes are sampled
/// as before, through a cube view: the face operand is the face and only
/// 1..5 name one (else +X), and the depth is 1. (The operands -1 and NaN
/// are left out: their conversion to an integer was undefined.)
#[test]
fn without_cube_arrays_cubes_sample_as_before() {
    let shader = cube_program(lower::Mac {
        no_cube_arrays: true,
        ..Default::default()
    });
    let one = cubes(1, |f| 100.0 + f as f32);
    let views = [
        View::PlainCube(4, &one),
        View::RawUav(27),
        View::PlainCube(4, &one),
    ];
    let samples = [
        100.0f32, 100.0, 100.0, 105.0, 100.0, 100.0, 0.0, 0.0, 100.0, 100.0, 103.0,
    ];
    let mut want: Vec<u32> = samples.map(f32::to_bits).to_vec();
    want.extend([4, 4, 1, 1, 4, 4, 1, 1]);
    want.extend([100.0f32.to_bits(); 4]);
    for (label, mut got) in run(&shader, &views, want.len()) {
        got[6..8].fill(0);
        assert_eq!(got, want, "{label}");
    }
}
