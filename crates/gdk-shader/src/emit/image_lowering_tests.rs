//! Tests of how synthetic GFX10 image instructions lower (no GPU): what
//! translates and what is refused. `image_tests` runs them.

use super::container::SigElement;
use super::lower::{self, Mac};
use crate::native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// MIMG `op vdata, v[vaddr:], s[srsrc:srsrc+7], s[ssamp:ssamp+3] dmask dim`.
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

/// VOP1 `v_mov_b32 vdst, literal`.
const fn v_mov_literal(vdst: u8, value: u32) -> [u32; 2] {
    [0x7E00_02FF | (vdst as u32) << 17, value]
}

/// A view table at s0 and a sampler table at s1, loaded into s[8:15] and
/// s[16:19].
fn tables() -> (Vec<u32>, Vec<RootParam>, Vec<UsedResource>) {
    let words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF40C_0202,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0
        0xF408_0403,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0
    ];
    let root = |user_data, slot| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, user_data, slot, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    (
        words,
        vec![root(0, 0), root(1, 1)],
        vec![
            used(ResourceType::Srv, 0, 0, 8),
            used(ResourceType::Sampler, 1, 1, 4),
        ],
    )
}

/// Lowers a pixel program that runs `body` after [`tables`] and exports v4
/// and v5 to render target 0.
fn pixel(body: &[u32], mac: Mac) -> Result<lower::Lowered, crate::ShaderError> {
    let (mut words, layout, used) = tables();
    words.extend_from_slice(body);
    words.extend([0xF800_180F, 0x0504_0504, S_ENDPGM]); // exp mrt0, v4, v5, v4, v5 done vm
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            cb_shader_mask: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![target],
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

/// Checks `dxil` with `dxil.dll` where there is one.
fn validate(dxil: &[u8]) {
    #[cfg(windows)]
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut dxil.to_vec()).unwrap();
    }
    #[cfg(not(windows))]
    let _ = dxil;
}

/// A pixel program's level of detail on a cube (`image_get_lod`, both
/// channels) translates with cube arrays, from the direction its face
/// coordinates stand for; it was refused, and still is without them.
#[test]
fn a_level_query_on_a_cube_translates_with_cube_arrays() {
    let mut body = Vec::new();
    for (v, x) in [(1, 1.5f32), (2, 1.5), (3, 9.0)] {
        body.extend(v_mov_literal(v, x.to_bits()));
    }
    body.extend(mimg(0x60, 3, 0x3, 1, 4, 8, 16)); // image_get_lod v[4:5], v[1:3] dim:CUBE
    let on = pixel(&body, Mac::default()).expect("a cube level query");
    validate(&on.dxil);
    let off = Mac {
        no_cube_arrays: true,
        ..Default::default()
    };
    let refused = pixel(&body, off).err().map(|e| e.to_string());
    assert!(
        refused
            .as_deref()
            .is_some_and(|e| e.contains("level query")),
        "{refused:?}"
    );
}

/// `image_sample_d_g16` of every spatial dimension, `image_sample_d_cl_g16`
/// on a cube with a16 and an a16 `image_sample_d` translate (GFX10.3's
/// layouts, `image_tests` runs them); the `_g16` forms were refused, and
/// still are with `Mac::no_g16`.
#[test]
fn g16_samples_translate_in_every_dimension() {
    // (opcode, dim, a16, a `_g16` form)
    let forms = [
        (0xA2, 0, false, true),
        (0xA2, 1, false, true),
        (0xA2, 2, false, true),
        (0xA3, 3, true, true),
        (0x22, 1, true, false),
    ];
    let before = Mac {
        no_g16: true,
        ..Default::default()
    };
    for (op, dim, a16, g16) in forms {
        let [w0, w1] = mimg(op, dim, 0x3, 8, 4, 8, 16);
        let body = [w0, w1 | u32::from(a16) << 30];
        let label = format!("{op:#x} dim {dim} a16 {a16}");
        let on = pixel(&body, Mac::default()).unwrap_or_else(|e| panic!("{label}: {e}"));
        validate(&on.dxil);
        let refused = pixel(&body, before).err().map(|e| e.to_string());
        assert_eq!(
            refused.as_deref().is_some_and(|e| e.contains("_g16")),
            g16,
            "{label}: {refused:?}"
        );
    }
}

/// Sample offsets become DXIL's immediates: an offset word that is not a
/// constant, or one with an offset past -8..7, is refused (by name), as
/// is a form with no precedent (`image_sample_b_o`). A comparison sample
/// with a clamp (`image_sample_c_cl`) translates in a pixel program.
#[test]
fn sample_offsets_are_constants_in_range() {
    let lz_o = mimg(0x37, 1, 0x3, 8, 4, 8, 16); // image_sample_lz_o v[4:5], v[8:10]
    let refused = |body: &[u32]| pixel(body, Mac::default()).err().map(|e| e.to_string());
    let mut eight = v_mov_literal(8, 8).to_vec();
    eight.extend(lz_o);
    let e = refused(&eight);
    assert!(
        e.as_deref().is_some_and(|e| e.contains("past -8..7")),
        "{e:?}"
    );
    // v8 = s0, user data (the view table's place).
    let mut computed = vec![0x7E10_0200];
    computed.extend(lz_o);
    let e = refused(&computed);
    assert!(
        e.as_deref().is_some_and(|e| e.contains("not constant")),
        "{e:?}"
    );
    let mut b_o = v_mov_literal(8, 1).to_vec();
    b_o.extend(mimg(0x35, 1, 0x3, 8, 4, 8, 16));
    let e = refused(&b_o);
    assert!(
        e.as_deref().is_some_and(|e| e.contains("image_sample_b_o")),
        "{e:?}"
    );
    let mut ok = v_mov_literal(8, 0x013F).to_vec();
    ok.extend(lz_o);
    validate(
        &pixel(&ok, Mac::default())
            .expect("an offset of (-1, 1)")
            .dxil,
    );
    // image_sample_c_cl v[4:5], v[8:11] (reference, s, t, clamp) dmask:0x1
    let c_cl = mimg(0x29, 1, 0x1, 8, 4, 8, 16);
    validate(
        &pixel(&c_cl, Mac::default())
            .expect("a comparison sample with a clamp")
            .dxil,
    );
}
