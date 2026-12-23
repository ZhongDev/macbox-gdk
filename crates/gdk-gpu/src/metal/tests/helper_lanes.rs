//! Loops of a pixel program that serve one distinct value a round, in quads
//! a triangle covers only partly, on the GPU this runs on and through the
//! converter: the lanes outside the triangle (helpers) must leave the loop
//! too (`gdk_shader`, `Lower::helper_reads_own` and `helper_takes_own`).

use super::{DRAW_VS, Duration, Stream, bridge};
use crate::metal::format::mtl;
use crate::metal::{Metal, Program, RenderTargets, TextureArgs, blend_word, stream};
use gdk_shader::emit::root::{Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::StageIo;
use gdk_shader::{Container, HwStage, NativeProgram};

const EXEC: u32 = 126;
const VCC: u32 = 106;

const fn v(reg: u32) -> u32 {
    256 + reg
}
/// An inline integer constant.
const fn k(n: u32) -> u32 {
    128 + n
}
const MINUS_1: u32 = 193;
const DPP8: u32 = 0xE9;
const DPP16: u32 = 0xFA;

const fn sop1(dst: u32, op: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
const fn vop1(dst: u32, op: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}
const fn vop2(dst: u32, op: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | dst << 17 | src1 << 9 | src0
}
const fn vop3(op: u32, dst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | dst, src0 | src1 << 9 | src2 << 18]
}

/// What a round of the loop picks its value by.
#[derive(Clone, Copy, Debug)]
enum Pick {
    /// `v_readfirstlane_b32`.
    First,
    /// `v_readlane_b32` of EXEC's lowest lane.
    Lane,
    /// The minimum over the lanes left, as the console compiler expands it.
    Min,
    /// The maximum.
    Max,
}

/// A wave32 pixel program. Each lane's value is its place in its quad, the
/// lane's number modulo 4; a round of its loop takes one of the values the
/// lanes in it have (`pick`), and the lanes with that value leave. It
/// exports, for each of the quad's four lanes, the rounds that lane was in,
/// in 255ths.
fn rounds(pick: Pick) -> emit::HostShader {
    let mut w = vec![
        sop1(EXEC, 0x09, EXEC), // s_wqm_b32 exec_lo, exec_lo
        sop1(45, 0x03, EXEC),   // s_mov_b32 s45, exec_lo
        vop1(9, 0x01, k(0)),    // v_mov_b32 v9, 0
    ];
    w.extend(vop3(0x365, 1, MINUS_1, k(0), 0)); // v_mbcnt_lo_u32_b32 v1, -1, 0
    w.push(vop2(1, 0x1B, k(3), 1)); // v_and_b32 v1, 3, v1
    let head = w.len();
    match pick {
        Pick::First => w.push(vop1(2, 0x02, v(1))), // v_readfirstlane_b32 s2, v1
        Pick::Lane => {
            w.push(sop1(3, 0x13, EXEC)); // s_ff1_i32_b32 s3, exec_lo
            w.extend(vop3(0x360, 2, v(1), 3, 0)); // v_readlane_b32 s2, v1, s3
        }
        Pick::Min | Pick::Max => {
            // v_min_u32 or v_max_u32, over pairs, fours, eights, sixteens
            // and the 32 lanes; the lanes outside EXEC have its identity.
            let (op, identity) = if matches!(pick, Pick::Min) { (0x13, MINUS_1) } else { (0x14, k(0)) };
            w.push(sop1(0, 0x3D, MINUS_1)); // s_or_saveexec_b32 s0, -1
            w.extend(vop3(0x101, 5, identity, v(1), 0)); // v_cndmask_b32 v5, <identity>, v1, s0
            for lanes in [[1, 0, 3, 2, 5, 4, 7, 6], [2, 2, 0, 0, 6, 6, 4, 4], [4, 4, 4, 4, 0, 0, 0, 0]] {
                let sel = (0..8).fold(0, |s, i| s | lanes[i] << (3 * i));
                w.extend([vop2(5, op, DPP8, 5), sel << 8 | 5]);
            }
            w.extend([vop2(5, op, DPP16, 5), 0xFF00_0000 | 1 << 19 | 0x140 << 8 | 5]); // row_mirror
            w.extend(vop3(0x378, 8, v(5), k(0), k(0))); // v_permlanex16_b32 v8, v5, 0, 0
            w.push(vop2(5, op, v(8), 5));
            w.extend(vop3(0x360, 2, v(5), k(0), 0)); // v_readlane_b32 s2, v5, 0
            w.push(sop1(EXEC, 0x03, 0)); // s_mov_b32 exec_lo, s0
        }
    }
    w.extend([
        vop2(9, 0x25, k(1), 9),                        // v_add_nc_u32 v9, 1, v9
        0x7C00_0000 | 0xC5 << 17 | 1 << 9 | 2,         // v_cmp_ne_u32 vcc_lo, s2, v1
        0x8700_0000 | EXEC << 16 | VCC << 8 | EXEC,    // s_and_b32 exec_lo, exec_lo, vcc_lo
    ]);
    let back = head as i32 - (w.len() as i32 + 1);
    w.push(0xBF89_0000 | u32::from(back as u16)); // s_cbranch_execnz the loop's head
    w.push(sop1(EXEC, 0x03, 45)); // s_mov_b32 exec_lo, s45
    w.push(vop1(9, 0x06, v(9))); // v_cvt_f32_u32 v9, v9
    w.extend([vop2(9, 0x08, 255, 9), (1.0f32 / 255.0).to_bits()]); // v_mul_f32 v9, 1/255, v9
    for lane in 0..4 {
        // v_mov_b32 v<10 + lane>, v9 quad_perm:[lane, lane, lane, lane]
        w.extend([vop1(10 + lane, 0x01, DPP16), 0xFF00_0000 | (0x55 * lane) << 8 | 9]);
    }
    w.extend([0xF800_180F, 0x0D0C_0B0A, 0xBF81_0000]); // exp mrt0 v10..v13 done vm; s_endpgm
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0xF02, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] },
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let bytes = emit::target0_signature_container();
    let c = Container::parse(&bytes).expect("container");
    let ir = gdk_shader::ir::build(&native.code, false, 16).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Ps, Some(&st)).expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");
    emit::emit_with(&c, &native, &ir, &st, &io, &res, Options::default()).unwrap_or_else(|e| panic!("{pick:?}: {e}"))
}

/// The four lanes' rounds as pixel (0, 0) reads them, `draw`ing it alone of
/// its quad or with the rest of a 4x4 target. `None` without the converter.
fn drawn(m: &Metal, ps: &emit::HostShader, alone: bool) -> Option<[u8; 4]> {
    let layout = crate::pipeline::layout::layout(&[(ps, Visibility::Pixel)], false, true);
    let vs = with_root_signature(DRAW_VS, &layout.root.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(&ps.dxil, &layout.root.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = mtl::RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let p = match m.render_pipeline(Program::Vertex(&vs), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => return None,
        Err(e) => panic!("pipeline: {e}"),
    };
    let t = m
        .texture(TextureArgs { kind: 2, format: mtl::RGBA8_UNORM, width: 4, height: 4, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: t.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (4, 4), 1, 1);
    s.render_pipeline(p.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]);
    let side = if alone { 1 } else { 4 };
    s.scissors(&[[0, 0, side, side]]);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = [0u8; 64];
    m.texture_region(t.handle, false, (4, 4), pixels.as_mut_ptr(), 16);
    m.release(t.handle);
    m.release(p.handle);
    Some([pixels[0], pixels[1], pixels[2], pixels[3]])
}

/// Alone in its quad, the covered pixel is in one round and its helpers in
/// no more than there are values: they do not stay until the loop's limit.
/// With the quad covered each lane waits for its own value's turn.
#[test]
fn helper_lanes_leave_a_loop_that_serves_each_value_once() {
    let name = "helper_lanes_leave_a_loop_that_serves_each_value_once";
    let Some(m) = bridge(name) else { return };
    for pick in [Pick::First, Pick::Lane, Pick::Min, Pick::Max] {
        let ps = rounds(pick);
        let Some(alone) = drawn(m, &ps, true) else {
            println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
            return;
        };
        assert!(alone.iter().all(|r| (1..=4).contains(r)), "{pick:?}, one pixel of the quad: {alone:?} rounds");
        let whole = drawn(m, &ps, false).expect("the converter");
        let want = if matches!(pick, Pick::Max) { [4, 3, 2, 1] } else { [1, 2, 3, 4] };
        assert_eq!(whole, want, "{pick:?}, the whole quad");
    }
}
