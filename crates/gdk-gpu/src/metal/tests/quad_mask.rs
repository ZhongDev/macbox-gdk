//! The per-quad sample mask's form of a pixel program
//! (`gdk_shader::emit::Options::quad_mask`, `crate::quad_mask`) on the GPU
//! this runs on, through the converter: a synthetic RDNA2 pixel program
//! that exports white, behind draw-test.hlsl's full-screen triangle.

use super::{DRAW_PS, DRAW_VS, Duration, Stream, bridge};
use crate::metal::format::mtl;
use crate::metal::{DepthArgs, Metal, Program, RenderTargets, TextureArgs, blend_word, stream};
use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::StageIo;
use gdk_shader::{Container, HwStage, NativeProgram};

const SIZE: u32 = 4;

/// The console pixel program: 1.0 into each channel of target 0. Its
/// `DB_SHADER_CONTROL` asks for depth before the shader (bit 12), so the
/// translation would take the early depth flag without the mask.
fn white(quad_mask: bool) -> emit::HostShader {
    let v_mov = |dst: u32, src: u32| 0x7E00_0200 | dst << 17 | src;
    let mut words: Vec<u32> = (0..4).map(|k| v_mov(k, 242)).collect();
    words.extend([0xF800_180F, 0x0302_0100, 0xBF81_0000]); // exp mrt0 v0..v3 done vm; s_endpgm
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0xF02,
            db_shader_control: 0x1450,
            cb_shader_mask: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let bytes = emit::target0_signature_container();
    let c = Container::parse(&bytes).expect("container");
    let ir = gdk_shader::ir::build(&native.code, false, 16).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Ps, Some(&st)).expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");
    let options = Options { early_depth: true, quad_mask, ..Default::default() };
    emit::emit_with(&c, &native, &ir, &st, &io, &res, options).expect("translates")
}

/// A pipeline of draw-test.hlsl's vertex program and `ps`, whose user data
/// its root signature takes as the backend lays it out; and its user data's
/// size in dwords. `None` without the converter.
fn pipeline(m: &Metal, ps: &emit::HostShader, depth: bool) -> Option<(crate::metal::RenderPipeline, u32)> {
    let layout = crate::pipeline::layout::layout(&[(ps, Visibility::Pixel)], false, true);
    let vs = with_root_signature(DRAW_VS, &layout.root.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(&ps.dxil, &layout.root.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = mtl::RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    if depth {
        targets.depth = mtl::DEPTH32_FLOAT;
    }
    match m.render_pipeline(Program::Vertex(&vs), Some(&pixel), &targets, &[]) {
        Ok(p) => Some((p, ps.user_data_dwords())),
        Err(e) if e.contains("MACBOX_MSC_LIB") => None,
        Err(e) => panic!("pipeline: {e}"),
    }
}

/// The user data of the white program with the mask's pixels `bits`.
fn arguments(dwords: u32, bits: u32) -> Vec<u8> {
    let mut words = vec![0u32; dwords as usize];
    words[4] = bits;
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn target(m: &Metal) -> crate::metal::Object {
    m.texture(TextureArgs { kind: 2, format: mtl::RGBA8_UNORM, width: SIZE.into(), height: SIZE.into(), usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target")
}

fn read(m: &Metal, t: &crate::metal::Object) -> Vec<[u8; 4]> {
    let mut pixels = vec![0u8; (SIZE * SIZE * 4) as usize];
    m.texture_region(t.handle, false, (SIZE, SIZE), pixels.as_mut_ptr(), (SIZE * 4) as usize);
    pixels.chunks(4).map(|p| [p[0], p[1], p[2], p[3]]).collect()
}

fn run(m: &Metal, s: &mut Stream) {
    let serial = m.submit(s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
}

fn kept(bits: u32, i: usize) -> bool {
    let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
    bits >> ((x & 1) | (y & 1) << 1) & 1 != 0
}

/// Each of the 16 masks writes exactly the pixels whose bit
/// `(x & 1) | (y & 1) << 1` it sets; the program translated without the
/// mask writes every pixel whatever the word says.
#[test]
fn a_quad_masked_pixel_program_writes_only_the_pixels_its_mask_keeps() {
    let name = "a_quad_masked_pixel_program_writes_only_the_pixels_its_mask_keeps";
    let Some(m) = bridge(name) else { return };
    let quad = white(true);
    let plain = white(false);
    let Some((masked, dwords)) = pipeline(m, &quad, false) else {
        println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
        return;
    };
    let (whole, plain_dwords) = pipeline(m, &plain, false).expect("plain pipeline");
    assert_eq!(plain_dwords, 0, "the plain form reads no mask");
    for bits in 0..16u32 {
        for (p, dwords, label) in [(&masked, dwords, "masked"), (&whole, plain_dwords, "plain")] {
            let t = target(m);
            let mut s = Stream::default();
            let attachment = stream::Attachment { texture: t.handle, load: 1, ..Default::default() };
            s.pass(&[(attachment, [0.0; 4])], None, None, (SIZE, SIZE), 1, 1);
            s.render_pipeline(p.handle, 0);
            s.raster(0, 0, 0, [0.0; 3], 0);
            s.viewports(&[[0.0, 0.0, SIZE as f32, SIZE as f32, 0.0, 1.0]]);
            s.scissors(&[[0, 0, SIZE, SIZE]]);
            if dwords > 0 {
                s.args(stream::RenderStage::Fragment, (0, 0), &arguments(dwords, bits));
            }
            s.draw(3, 0, 3, 1, 0);
            s.end_pass();
            run(m, &mut s);
            let pixels = read(m, &t);
            for (i, px) in pixels.iter().enumerate() {
                let want = if label == "plain" || kept(bits, i) { [255; 4] } else { [0; 4] };
                assert_eq!(*px, want, "{label}, mask {bits:#06b}: pixel ({}, {})", i as u32 % SIZE, i as u32 / SIZE);
            }
            m.release(t.handle);
        }
    }
    m.release(masked.handle);
    m.release(whole.handle);
}

/// A pixel the mask leaves out writes no depth, though the console program
/// asks for depth first and the setting would give it the early flag: a
/// second draw at the same depth with `less` passes exactly there. Then a
/// complementary pair at equal depth covers every pixel once.
#[test]
fn a_pixel_the_quad_mask_leaves_out_writes_no_depth() {
    let name = "a_pixel_the_quad_mask_leaves_out_writes_no_depth";
    let Some(m) = bridge(name) else { return };
    let quad = white(true);
    let Some((masked, dwords)) = pipeline(m, &quad, true) else {
        println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
        return;
    };
    // draw-test.hlsl's own pixel program: the colour in its user data.
    let colour_layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vs = with_root_signature(DRAW_VS, &colour_layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let ps = with_root_signature(DRAW_PS, &colour_layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, depth: mtl::DEPTH32_FLOAT, ..Default::default() };
    targets.colors[0] = mtl::RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let coloured = m.render_pipeline(Program::Vertex(&vs), Some(&ps), &targets, &[]).expect("colour pipeline");
    let face = [0, 0, 0, 7];
    let less = m.depth_state(DepthArgs { compare: 1, write: 1, front: face, back: face, read_mask: 0xff, write_mask: 0xff, ..Default::default() }).expect("less");
    let less_equal = m.depth_state(DepthArgs { compare: 3, write: 1, front: face, back: face, read_mask: 0xff, write_mask: 0xff, ..Default::default() }).expect("less equal");
    let blue: Vec<u8> = [0.0f32, 0.0, 1.0, 1.0].iter().flat_map(|c| c.to_le_bytes()).collect();
    for bits in [0b0110u32, 0b1001, 0b0001, 0b1110] {
        let t = target(m);
        let depth = m
            .texture(TextureArgs { kind: 2, format: mtl::DEPTH32_FLOAT, width: SIZE.into(), height: SIZE.into(), usage: 4, storage: 2, ..Default::default() })
            .expect("depth");
        let mut s = Stream::default();
        let colour = stream::Attachment { texture: t.handle, load: 1, ..Default::default() };
        let z = stream::Attachment { texture: depth.handle, load: 1, ..Default::default() };
        s.pass(&[(colour, [0.0; 4])], Some((z, 1.0)), None, (SIZE, SIZE), 1, 1);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, SIZE as f32, SIZE as f32, 0.0, 1.0]]);
        s.scissors(&[[0, 0, SIZE, SIZE]]);
        // White where the mask keeps, at depth 0.
        s.render_pipeline(masked.handle, less);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments(dwords, bits));
        s.draw(3, 0, 3, 1, 0);
        // Blue at depth 0 with `less`: only where the first wrote no depth.
        s.render_pipeline(coloured.handle, less);
        s.args(stream::RenderStage::Fragment, (0, 0), &blue);
        s.draw(3, 0, 3, 1, 0);
        s.end_pass();
        run(m, &mut s);
        for (i, px) in read(m, &t).iter().enumerate() {
            let want = if kept(bits, i) { [255; 4] } else { [0, 0, 255, 255] };
            assert_eq!(*px, want, "mask {bits:#06b}: pixel ({}, {})", i as u32 % SIZE, i as u32 / SIZE);
        }
        // The pair: this mask and its complement at equal depth, `less_equal`.
        let mut s = Stream::default();
        s.pass(&[(colour, [0.0; 4])], Some((z, 1.0)), None, (SIZE, SIZE), 1, 1);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, SIZE as f32, SIZE as f32, 0.0, 1.0]]);
        s.scissors(&[[0, 0, SIZE, SIZE]]);
        s.render_pipeline(masked.handle, less_equal);
        for half in [bits, !bits & 0xf] {
            s.args(stream::RenderStage::Fragment, (0, 0), &arguments(dwords, half));
            s.draw(3, 0, 3, 1, 0);
        }
        s.end_pass();
        run(m, &mut s);
        assert!(read(m, &t).iter().all(|px| *px == [255; 4]), "mask {bits:#06b} and its complement cover every pixel");
        m.release(t.handle);
        m.release(depth.handle);
    }
    for h in [masked.handle, coloured.handle, less, less_equal] {
        m.release(h);
    }
}

/// A depth-only pipeline's form (`gdk_shader::emit::quad_mask_ps`) writes
/// depth only where its mask keeps: a coloured draw at the same depth with
/// `less`, in a pass after it, passes exactly elsewhere.
#[test]
fn a_depth_only_quad_mask_form_writes_depth_only_where_its_mask_keeps() {
    let name = "a_depth_only_quad_mask_form_writes_depth_only_where_its_mask_keeps";
    let Some(m) = bridge(name) else { return };
    let quad = emit::quad_mask_ps();
    let layout = crate::pipeline::layout::layout(&[(&quad, Visibility::Pixel)], false, true);
    let vs = with_root_signature(DRAW_VS, &layout.root.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(&quad.dxil, &layout.root.for_stage(Visibility::Pixel).serialize()).unwrap();
    let depth_only = RenderTargets { samples: 1, topology: 3, depth: mtl::DEPTH32_FLOAT, ..Default::default() };
    let masked = match m.render_pipeline(Program::Vertex(&vs), Some(&pixel), &depth_only, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let colour_layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let cvs = with_root_signature(DRAW_VS, &colour_layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let cps = with_root_signature(DRAW_PS, &colour_layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, depth: mtl::DEPTH32_FLOAT, ..Default::default() };
    targets.colors[0] = mtl::RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let coloured = m.render_pipeline(Program::Vertex(&cvs), Some(&cps), &targets, &[]).expect("colour pipeline");
    let face = [0, 0, 0, 7];
    let less = m.depth_state(DepthArgs { compare: 1, write: 1, front: face, back: face, read_mask: 0xff, write_mask: 0xff, ..Default::default() }).expect("less");
    let blue: Vec<u8> = [0.0f32, 0.0, 1.0, 1.0].iter().flat_map(|c| c.to_le_bytes()).collect();
    for bits in [0b0110u32, 0b1001, 0b0001, 0b0111] {
        let t = target(m);
        let depth = m
            .texture(TextureArgs { kind: 2, format: mtl::DEPTH32_FLOAT, width: SIZE.into(), height: SIZE.into(), usage: 4, storage: 2, ..Default::default() })
            .expect("depth");
        let mut s = Stream::default();
        // Depth only: cleared to 1, then 0 where the mask keeps.
        let z = stream::Attachment { texture: depth.handle, load: 1, ..Default::default() };
        s.pass(&[], Some((z, 1.0)), None, (SIZE, SIZE), 1, 1);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, SIZE as f32, SIZE as f32, 0.0, 1.0]]);
        s.scissors(&[[0, 0, SIZE, SIZE]]);
        s.render_pipeline(masked.handle, less);
        // Its one user-data word is the mask's pixels.
        let mut words = vec![0u32; quad.user_data_dwords() as usize];
        words[0] = bits;
        s.args(stream::RenderStage::Fragment, (0, 0), &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        s.draw(3, 0, 3, 1, 0);
        s.end_pass();
        // Blue at depth 0 with `less`, the depth loaded.
        let colour = stream::Attachment { texture: t.handle, load: 1, ..Default::default() };
        let z = stream::Attachment { texture: depth.handle, load: 0, ..Default::default() };
        s.pass(&[(colour, [0.0; 4])], Some((z, 1.0)), None, (SIZE, SIZE), 1, 1);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, SIZE as f32, SIZE as f32, 0.0, 1.0]]);
        s.scissors(&[[0, 0, SIZE, SIZE]]);
        s.render_pipeline(coloured.handle, less);
        s.args(stream::RenderStage::Fragment, (0, 0), &blue);
        s.draw(3, 0, 3, 1, 0);
        s.end_pass();
        run(m, &mut s);
        for (i, px) in read(m, &t).iter().enumerate() {
            let want = if kept(bits, i) { [0; 4] } else { [0, 0, 255, 255] };
            assert_eq!(*px, want, "mask {bits:#06b}: pixel ({}, {})", i as u32 % SIZE, i as u32 / SIZE);
        }
        m.release(t.handle);
        m.release(depth.handle);
    }
    for h in [masked.handle, coloured.handle, less] {
        m.release(h);
    }
}
