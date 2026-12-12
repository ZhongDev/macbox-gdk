//! End-to-end tests of synthetic GFX10 image sampling lowered to DXIL,
//! validated by `dxil.dll` when present, and executed on the host GPU and
//! WARP: cube arrays, 16-bit addresses and gradients.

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
const IMAGE_SAMPLE_D_CL: u32 = 0x23;
const IMAGE_SAMPLE_D_CL_G16: u32 = 0xA3;
/// MIMG dword 1: 16-bit addresses.
const A16: u32 = 1 << 30;
const DIM_2D: u32 = 1;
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

/// Runs `shader` (a [`lower_cs32_mac`] program) with the root constant `k`
/// on the hardware adapter and WARP and returns each one's first `n` UAV
/// dwords.
fn run(shader: &HostShader, views: &[View], k: u32, n: usize) -> Vec<(&'static str, Vec<u32>)> {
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
                    roots: vec![(0, Root::Constants(user_data_cs32(shader, k)))],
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
    for (label, got) in run(&shader, &views, 0, want.len()) {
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
    for (label, mut got) in run(&shader, &views, 0, want.len()) {
        got[6..8].fill(0);
        assert_eq!(got, want, "{label}");
    }
}

/// `image_sample_d_cl` over a 32x32 texture whose level `n` holds `n`,
/// with a point sampler: gradients (1/16, 0) and (0, 1/16), two texels a
/// step at level 0, pick level 1; coordinates (1/4, 1/4); the root
/// constant is the clamp. `op` is `image_sample_d_cl` or its `_g16` form
/// and `a16` sets a16: as on GFX10.3, a16 packs the coordinates and clamp
/// (an f16 clamp in the root constant's low half) and `_g16` each
/// direction's gradients. Each form gives the level of the 32-bit one at
/// clamps 0, 2, 3 and -1. Before, a16 read its 32-bit gradients as halves
/// and its coordinates from the y gradients, and `_g16` was refused.
#[test]
fn a16_and_g16_lay_out_their_own_operands() {
    let (prefix, used) = prefix();
    // f16 bits of 0 and of normal values f16 holds exactly.
    let f16 = |x: f32| -> u32 {
        let b = x.to_bits();
        if x == 0.0 {
            0
        } else {
            (b >> 16 & 0x8000) | ((b >> 23 & 0xFF) - 112) << 10 | (b >> 13 & 0x3FF)
        }
    };
    let step = 0.0625f32;
    let forms = [
        // a16 alone: four f32 gradients, s and t as f16, the f16 clamp.
        (
            IMAGE_SAMPLE_D_CL,
            true,
            vec![step.to_bits(), 0, 0, step.to_bits(), 0x3400_3400],
        ),
        // g16 alone: each direction's gradients as f16, then f32 s, t, clamp.
        (
            IMAGE_SAMPLE_D_CL_G16,
            false,
            vec![
                f16(step),
                f16(step) << 16,
                0.25f32.to_bits(),
                0.25f32.to_bits(),
            ],
        ),
        // Both.
        (
            IMAGE_SAMPLE_D_CL_G16,
            true,
            vec![f16(step), f16(step) << 16, 0x3400_3400],
        ),
    ];
    let views = [View::Levels(32, 6), View::RawUav(4), View::Levels(32, 6)];
    for (op, a16, addresses) in forms {
        let mut words = prefix.clone();
        for (k, &x) in addresses.iter().enumerate() {
            words.extend(v_mov_literal(20 + k as u8, x));
        }
        // The clamp: v_mov_b32 v<next>, s0.
        words.push(0x7E00_0200 | (20 + addresses.len() as u32) << 17);
        let [w0, w1] = mimg(op, DIM_2D, 0xF, 20, 27, 8, 16);
        words.extend([w0, w1 | if a16 { A16 } else { 0 }]);
        words.extend(buffer_store_dword(27, 20, 0));
        words.push(S_ENDPGM);
        let shader = lower_cs32_mac(
            &words,
            &used,
            true,
            (false, false, false),
            Default::default(),
        );
        for (clamp, want) in [(0.0f32, 1.0f32), (2.0, 2.0), (3.0, 3.0), (-1.0, 1.0)] {
            let k = if a16 { f16(clamp) } else { clamp.to_bits() };
            for (label, got) in run(&shader, &views, k, 1) {
                assert_eq!(
                    f32::from_bits(got[0]),
                    want,
                    "{label}: {op:#x}, a16 {a16}, clamp {clamp}"
                );
            }
        }
    }
}

const IMAGE_SAMPLE_CL: u32 = 0x21;
const IMAGE_SAMPLE_B_CL: u32 = 0x26;
const IMAGE_SAMPLE_L_O: u32 = 0x34;
const IMAGE_SAMPLE_LZ_O: u32 = 0x37;

/// Samples with offsets (`_lz_o`, `_l_o`): the offset word is the first
/// address, immediates in DXIL. Over the 4x4 texture whose texel `i`
/// holds `i`, at (0.375, 0.625), texel (1, 2): offsets (1, 0) and (-1, 1)
/// read texels 10 and 12, with 32-bit and with 16-bit (a16) coordinates.
/// Over the texture whose level `n` holds `n`, `_l_o` at LOD 2 (after the
/// offset word) reads 2. All were refused.
#[test]
fn samples_with_offsets_read_the_offset_texel() {
    let (mut words, used) = prefix();
    let mut at = 0;
    for (offset, a16) in [
        (1u32, false),
        (0x013F, false),
        (1, true),
        (0x013F, true),
    ] {
        words.extend(v_mov_literal(1, offset));
        if a16 {
            words.extend(v_mov_literal(2, 0x3900_3600));
        } else {
            words.extend(v_mov_literal(2, 0.375f32.to_bits()));
            words.extend(v_mov_literal(3, 0.625f32.to_bits()));
        }
        let [w0, w1] = mimg(IMAGE_SAMPLE_LZ_O, DIM_2D, 1, 1, 10, 24, 16);
        words.extend([w0, w1 | if a16 { A16 } else { 0 }]);
        words.extend(buffer_store_dword(10, 20, at));
        at += 4;
    }
    // image_sample_l_o v10, v[1:4] (offset (1, 0), s, t, LOD 2) of the levels.
    words.extend(v_mov_literal(1, 1));
    words.extend(v_mov_literal(2, 0.25f32.to_bits()));
    words.extend(v_mov_literal(3, 0.25f32.to_bits()));
    words.extend(v_mov_literal(4, 2.0f32.to_bits()));
    words.extend(mimg(IMAGE_SAMPLE_L_O, DIM_2D, 1, 1, 10, 8, 16));
    words.extend(buffer_store_dword(10, 20, at));
    words.push(S_ENDPGM);
    let shader = lower_cs32_mac(
        &words,
        &used,
        true,
        (false, false, false),
        Default::default(),
    );
    let texels: Vec<[f32; 4]> = (0..16).map(|i| [i as f32, 0.0, 0.0, 1.0]).collect();
    let views = [
        View::Levels(32, 6),
        View::RawUav(5),
        View::Texture(4, 4, &texels),
    ];
    let want = [10.0f32, 12.0, 10.0, 12.0, 2.0].map(f32::to_bits);
    for (label, got) in run(&shader, &views, 0, want.len()) {
        assert_eq!(got, want, "{label}");
    }
}

/// Samples with a least level of detail (`_cl`, `_b_cl`) in compute, with
/// derivatives from the quad: lanes 1/16 apart in u and v over the
/// 32x32 texture whose level `n` holds `n` pick level 1, a bias of 1
/// level 2; the clamp (the root constant, after the coordinates) raises
/// it. Both were refused.
#[test]
fn samples_with_a_clamp_take_the_least_level() {
    let (prefix, used) = prefix();
    let quad = [
        0x1B << 25 | 3 << 17 | 129,          // v_and_b32 v3, 1, v0
        0xD548_0004,                         // v_bfe_u32 v4, v0, 1, 1
        256 | 129 << 9 | 129 << 18,          //
        0x25 << 25 | 3 << 17 | 3 << 9 | 132, // v_add_nc_u32 v3, 4, v3
        0x25 << 25 | 4 << 17 | 4 << 9 | 132, // v_add_nc_u32 v4, 4, v4
        0x7E06_0D03,                         // v_cvt_f32_u32 v3, v3
        0x7E08_0D04,                         // v_cvt_f32_u32 v4, v4
        0x08 << 25 | 3 << 17 | 3 << 9 | 255, // v_mul_f32 v3, 1/16, v3
        0x3D80_0000,
        0x08 << 25 | 4 << 17 | 4 << 9 | 255, // v_mul_f32 v4, 1/16, v4
        0x3D80_0000,
        0x7E0A_0200, // v_mov_b32 v5, s0: the clamp
    ];
    // (opcode, first address, bias, the level at clamps 0, 2, 3 and -1)
    let forms = [
        (IMAGE_SAMPLE_CL, 3, None, [1.0f32, 2.0, 3.0, 1.0]),
        (IMAGE_SAMPLE_B_CL, 2, Some(1.0f32), [2.0, 2.0, 3.0, 2.0]),
    ];
    let views = [View::Levels(32, 6), View::RawUav(1), View::Levels(32, 6)];
    for (op, vaddr, bias, levels) in forms {
        let mut words = prefix.clone();
        words.extend(quad);
        if let Some(b) = bias {
            words.extend(v_mov_literal(2, b.to_bits()));
        }
        words.extend(mimg(op, DIM_2D, 0xF, vaddr, 10, 8, 16));
        words.extend(buffer_store_dword(10, 20, 0));
        words.push(S_ENDPGM);
        // The 1.6 validator refuses implicit derivatives in compute.
        let shader = lower_cs32_mac(
            &words,
            &used,
            false,
            (false, false, false),
            Default::default(),
        );
        for (clamp, want) in [0.0f32, 2.0, 3.0, -1.0].into_iter().zip(levels) {
            for (label, got) in run(&shader, &views, clamp.to_bits(), 1) {
                assert_eq!(
                    f32::from_bits(got[0]),
                    want,
                    "{label}: {op:#x}, clamp {clamp}"
                );
            }
        }
    }
}
