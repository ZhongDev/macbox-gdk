//! Wave reductions, lane reads and the loops made of them in pixel programs,
//! in quads a triangle covers only partly, on the GPU this runs on and
//! through the converter (`gdk_shader`, `Lower::helper_reads_own` and
//! `helper_takes_own`): the lanes outside the triangle (helpers) must have
//! what their covered neighbours have while there are any, because the quad's
//! derivatives come of both, and must leave a loop that serves one distinct
//! value a round once they are alone in it.

use super::{DRAW_VS, Duration, Stream, bridge};
use crate::metal::format::mtl;
use crate::metal::{Metal, Object, Program, RenderPipeline, RenderTargets, TextureArgs, blend_word, stream};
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

/// What picks one value for all the lanes in EXEC.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pick {
    /// `v_readfirstlane_b32`.
    First,
    /// `v_readlane_b32` of EXEC's lowest lane.
    Lane,
    /// The minimum over those lanes, as the console compiler expands it.
    Min,
    /// The maximum.
    Max,
    /// All their bits.
    And,
    /// Any of their bits.
    Or,
}

impl Pick {
    /// Puts the value it picks of v`src` into s2.
    fn code(self, src: u32) -> Vec<u32> {
        let mut w = Vec::new();
        // The operation, and its identity for the lanes outside EXEC.
        let (op, identity) = match self {
            Pick::First => return vec![vop1(2, 0x02, v(src))], // v_readfirstlane_b32 s2, v<src>
            Pick::Lane => {
                w.push(sop1(3, 0x13, EXEC)); // s_ff1_i32_b32 s3, exec_lo
                w.extend(vop3(0x360, 2, v(src), 3, 0)); // v_readlane_b32 s2, v<src>, s3
                return w;
            }
            Pick::Min => (0x13, MINUS_1), // v_min_u32
            Pick::Max => (0x14, k(0)),    // v_max_u32
            Pick::And => (0x1B, MINUS_1), // v_and_b32
            Pick::Or => (0x1C, k(0)),     // v_or_b32
        };
        // Over pairs, fours, eights, sixteens and the 32 lanes.
        w.push(sop1(0, 0x3D, MINUS_1)); // s_or_saveexec_b32 s0, -1
        w.extend(vop3(0x101, 5, identity, v(src), 0)); // v_cndmask_b32 v5, <identity>, v<src>, s0
        for lanes in [[1, 0, 3, 2, 5, 4, 7, 6], [2, 2, 0, 0, 6, 6, 4, 4], [4, 4, 4, 4, 0, 0, 0, 0]] {
            let sel = (0..8).fold(0, |s, i| s | lanes[i] << (3 * i));
            w.extend([vop2(5, op, DPP8, 5), sel << 8 | 5]);
        }
        w.extend([vop2(5, op, DPP16, 5), 0xFF00_0000 | 1 << 19 | 0x140 << 8 | 5]); // row_mirror
        w.extend(vop3(0x378, 8, v(5), k(0), k(0))); // v_permlanex16_b32 v8, v5, 0, 0
        w.push(vop2(5, op, v(8), 5));
        w.extend(vop3(0x360, 2, v(5), k(0), 0)); // v_readlane_b32 s2, v5, 0
        w.push(sop1(EXEC, 0x03, 0)); // s_mov_b32 exec_lo, s0
        w
    }
}

/// How every program here starts: all four lanes of a quad in EXEC and in
/// s45, the lane's place in its quad in v1, its number in v7, 0 in v9.
fn start() -> Vec<u32> {
    let mut w = vec![
        sop1(EXEC, 0x09, EXEC), // s_wqm_b32 exec_lo, exec_lo
        sop1(45, 0x03, EXEC),   // s_mov_b32 s45, exec_lo
        vop1(9, 0x01, k(0)),    // v_mov_b32 v9, 0
    ];
    w.extend(vop3(0x365, 7, MINUS_1, k(0), 0)); // v_mbcnt_lo_u32_b32 v7, -1, 0
    w.push(vop2(1, 0x1B, k(3), 7)); // v_and_b32 v1, 3, v7
    w
}

/// Puts `table[v1]` into v2.
fn by_place(table: [u8; 4]) -> [u32; 6] {
    [
        vop1(4, 0x01, 255), // v_mov_b32 v4, <table>
        u32::from_le_bytes(table),
        vop2(3, 0x1A, k(3), 1), // v_lshlrev_b32 v3, 3, v1
        vop2(2, 0x16, v(3), 4), // v_lshrrev_b32 v2, v3, v4
        vop2(2, 0x1B, 255, 2),  // v_and_b32 v2, 0xFF, v2
        0xFF,
    ]
}

/// A loop: a round takes one of the values the lanes in it have in v1
/// (`pick`), and the lanes with that value leave. It adds the rounds a lane
/// was in to v9.
fn served(pick: Pick) -> Vec<u32> {
    let mut w = pick.code(1);
    w.extend([
        vop2(9, 0x25, k(1), 9),                     // v_add_nc_u32 v9, 1, v9
        0x7C00_0000 | 0xC5 << 17 | 1 << 9 | 2,      // v_cmp_ne_u32 vcc_lo, s2, v1
        0x8700_0000 | EXEC << 16 | VCC << 8 | EXEC, // s_and_b32 exec_lo, exec_lo, vcc_lo
    ]);
    let back = -(w.len() as i32 + 1);
    w.push(0xBF89_0000 | u32::from(back as u16)); // s_cbranch_execnz the loop's head
    w
}

/// The loop over the lanes' places in their quad. `before`: the same is
/// picked once ahead of it, where every lane still is, so that the two are
/// not taken for one.
fn rounds(pick: Pick, before: bool) -> emit::HostShader {
    let mut w = start();
    if before {
        w.extend(pick.code(1));
        // v_and_b32 v9, 0x100, s2: read, but 0.
        w.push(vop1(3, 0x01, 2)); // v_mov_b32 v3, s2
        w.extend([vop2(9, 0x1B, 255, 3), 0x100]);
    }
    w.extend(served(pick));
    translated(w, Options::default())
}

/// The pixel program `w` that exports v9 of each of the quad's four lanes,
/// in 255ths.
fn translated(mut w: Vec<u32>, options: Options) -> emit::HostShader {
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
    emit::emit_with(&c, &native, &ir, &st, &io, &res, options).expect("translates")
}

/// The pipeline that draws a triangle over the whole of an RGBA8 target with
/// `ps`. `None` without the converter.
pub(crate) fn pipeline(m: &Metal, ps: &emit::HostShader) -> Option<RenderPipeline> {
    let layout = crate::pipeline::layout::layout(&[(ps, Visibility::Pixel)], false, true);
    let vs = with_root_signature(DRAW_VS, &layout.root.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(&ps.dxil, &layout.root.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = mtl::RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    match m.render_pipeline(Program::Vertex(&vs), Some(&pixel), &targets, &[]) {
        Ok(p) => Some(p),
        Err(e) if e.contains("MACBOX_MSC_LIB") => None,
        Err(e) => panic!("pipeline: {e}"),
    }
}

/// An RGBA8 target.
pub(crate) fn target(m: &Metal, (width, height): (u32, u32)) -> Object {
    let (width, height) = (width.into(), height.into());
    m.texture(TextureArgs { kind: 2, format: mtl::RGBA8_UNORM, width, height, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target")
}

/// Draws the triangle once in each of `parts` (x, y, width, height) of a
/// target.
pub(crate) fn draw(s: &mut Stream, p: &RenderPipeline, target: &Object, (width, height): (u32, u32), parts: &[[u32; 4]]) {
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (width, height), 1, 1);
    s.render_pipeline(p.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, width as f32, height as f32, 0.0, 1.0]]);
    for part in parts {
        s.scissors(&[*part]);
        s.draw(3, 0, 3, 1, 0);
    }
    s.end_pass();
}

/// What pixels (0, 0) and (2, 0), of two quads side by side, read of their
/// quads' four lanes, with the first `size` pixels across and down of a 4x4
/// target drawn. `None` without the converter.
fn drawn(m: &Metal, ps: &emit::HostShader, size: [u32; 2]) -> Option<[[u8; 4]; 2]> {
    let p = pipeline(m, ps)?;
    let t = target(m, (4, 4));
    let mut s = Stream::default();
    draw(&mut s, &p, &t, (4, 4), &[[0, 0, size[0], size[1]]]);
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = [0u8; 64];
    m.texture_region(t.handle, false, (4, 4), pixels.as_mut_ptr(), 16);
    m.release(t.handle);
    m.release(p.handle);
    Some([0, 8].map(|at| std::array::from_fn(|lane| pixels[at + lane])))
}

/// The loop that serves the values of lanes `values` numbers apart one a
/// round, `loops` times over, for `helper_bench`.
pub(crate) fn serving(pick: Pick, values: u32, loops: u32, options: Options) -> emit::HostShader {
    let mut w = start();
    for n in 0..loops {
        // v1 = (v7 >> log2 values) + n, so no loop is taken for another.
        w.push(vop2(1, 0x16, k(values.trailing_zeros()), 7)); // v_lshrrev_b32 v1, .., v7
        w.push(vop2(1, 0x25, k(n), 1)); // v_add_nc_u32 v1, n, v1
        w.extend(served(pick));
        w.push(sop1(EXEC, 0x03, 45)); // s_mov_b32 exec_lo, s45
    }
    translated(w, options)
}

/// Alone in its quad, the covered pixel is in one round and its helpers in
/// one more, which serves them all: they do not stay until the loop's limit.
/// (A first-lane read serves them in the first.) With the quad covered each
/// lane waits for its own value's turn.
#[test]
fn helper_lanes_leave_a_loop_that_serves_each_value_once() {
    let name = "helper_lanes_leave_a_loop_that_serves_each_value_once";
    let Some(m) = bridge(name) else { return };
    for (pick, before) in [Pick::First, Pick::Lane, Pick::Min, Pick::Max].into_iter().flat_map(|p| [(p, false), (p, true)]) {
        let ps = rounds(pick, before);
        let Some([alone, _]) = drawn(m, &ps, [1, 1]) else {
            println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
            return;
        };
        let want = if pick == Pick::First { [1; 4] } else { [1, 2, 2, 2] };
        assert_eq!(alone, want, "{pick:?}, {before}, one pixel of the quad");
        let [whole, _] = drawn(m, &ps, [4, 4]).expect("the converter");
        let want = if pick == Pick::Max { [4, 3, 2, 1] } else { [1, 2, 3, 4] };
        assert_eq!(whole, want, "{pick:?}, {before}, the whole quad");
    }
}

/// What a helper lane has of a reduction or a lane read is what its covered
/// neighbour has, whatever its own value is and also where the reduction is
/// not over it: on the console it is one scalar, whose derivatives are 0.
/// Only where the covered lane is not in it a helper has its own value. With
/// `MACBOX_HELPER_WAVES=0` it is the host's answer throughout.
#[test]
fn a_helper_lane_has_the_reduction_its_covered_neighbour_has() {
    let name = "a_helper_lane_has_the_reduction_its_covered_neighbour_has";
    let Some(m) = bridge(name) else { return };
    // Each reduction of all four is another number than the first lane's.
    let table = [0b10101, 0b10001, 0b11101, 0b11011];
    for pick in [Pick::Lane, Pick::Min, Pick::Max, Pick::And, Pick::Or] {
        for (without, before) in [(None, false), (Some(1), false), (Some(0), false), (None, true), (Some(1), true)] {
            let mut w = start();
            w.extend(by_place(table));
            if let Some(place) = without {
                w.push(0x7C00_0000 | 0xC5 << 17 | 1 << 9 | k(place)); // v_cmp_ne_u32 vcc_lo, <place>, v1
                w.push(0x8700_0000 | EXEC << 16 | VCC << 8 | EXEC); // s_and_b32 exec_lo, exec_lo, vcc_lo
            }
            w.extend(pick.code(2));
            w.push(sop1(EXEC, 0x03, 45)); // s_mov_b32 exec_lo, s45
            w.push(vop1(9, 0x01, 2)); // v_mov_b32 v9, s2
            let ps = translated(w, Options { no_helper_waves: before, ..Options::default() });
            let Some([alone, _]) = drawn(m, &ps, [1, 1]) else {
                println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
                return;
            };
            if without == Some(0) {
                assert_eq!(alone[1..], table[1..], "{pick:?}, helper lanes alone");
            } else {
                assert_eq!(alone, [table[0]; 4], "{pick:?}, without lane {without:?}, as before: {before}");
            }
        }
    }
}

/// A loop over the bits of a mask all lanes made together: a helper lane is
/// at the same bit as its covered neighbour in each round, so what is
/// sampled there has its derivatives.
#[test]
fn helper_lanes_go_through_a_reduced_mask_with_their_quad() {
    let name = "helper_lanes_go_through_a_reduced_mask_with_their_quad";
    let Some(m) = bridge(name) else { return };
    let mut w = start();
    w.extend(by_place([0b10100, 0b01001, 0b00110, 0b10010]));
    w.extend(Pick::Or.code(2));
    let head = w.len();
    w.push(sop1(3, 0x13, 2)); // s_ff1_i32_b32 s3, s2
    w.push(vop1(10, 0x01, 3)); // v_mov_b32 v10, s3
    // v_mov_b32 v11, v10 quad_perm:[1, 0, 3, 2]
    w.extend([vop1(11, 0x01, DPP16), 0xFF00_0000 | 0xB1 << 8 | 10]);
    w.push(0x7C00_0000 | 0xC2 << 17 | 11 << 9 | v(10)); // v_cmp_eq_u32 vcc_lo, v10, v11
    w.extend(vop3(0x101, 12, k(0), k(1), VCC)); // v_cndmask_b32 v12, 0, 1, vcc_lo
    w.extend([
        vop2(9, 0x25, v(12), 9), // v_add_nc_u32 v9, v12, v9: a round both were at one bit
        vop2(9, 0x25, k(16), 9), // v_add_nc_u32 v9, 16, v9: a round
        sop1(2, 0x1B, 3),        // s_bitset0_b32 s2, s3
        0xBF07_8002,             // s_cmp_lg_u32 s2, 0
    ]);
    let back = head as i32 - (w.len() as i32 + 1);
    w.push(0xBF85_0000 | u32::from(back as u16)); // s_cbranch_scc1 the loop's head
    let ps = translated(w, Options::default());
    let Some([alone, _]) = drawn(m, &ps, [1, 1]) else {
        println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
        return;
    };
    assert_eq!(alone, [0x22; 4], "one pixel of the quad: two rounds, both at its neighbour's bit");
    let [whole, _] = drawn(m, &ps, [4, 4]).expect("the converter");
    assert_eq!(whole, [0x55; 4], "the whole quad");
}

/// Two quads with a value each, both covered in part: a helper lane is
/// served in its neighbours' round, not in the first. (Not so with a
/// first-lane read, which gives it its own value at once.)
#[test]
fn helper_lanes_are_served_in_the_round_of_their_quad() {
    let name = "helper_lanes_are_served_in_the_round_of_their_quad";
    let Some(m) = bridge(name) else { return };
    for pick in [Pick::Lane, Pick::Min, Pick::Max] {
        let mut w = start();
        w.push(vop2(1, 0x16, k(2), 7)); // v_lshrrev_b32 v1, 2, v7: the quad's number
        w.extend(served(pick));
        let ps = translated(w, Options::default());
        let Some(quads) = drawn(m, &ps, [3, 1]) else {
            println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
            return;
        };
        let of = quads.map(|q| q[0]);
        assert!(of == [1, 2] || of == [2, 1], "{pick:?}, a quad a round: {quads:?}");
        assert_eq!(quads, of.map(|round| [round; 4]), "{pick:?}");
    }
}
