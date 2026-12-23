//! 64-bit image maxima and minima on the GPU this runs on, translated and
//! through the converter: as Metal's own texture atomics
//! (`gdk_shader::emit::Options::native_image_minmax`) and under the lock
//! words (`gdk_shader::emit`, "Atomic locks"), against the CPU's answer.

use super::{DRAW_VS, Duration, Entry, Memory, Stream, bridge};
use crate::atomics64_bench::{DESCRIPTOR, DIM_2D, DIM_2D_ARRAY, DIM_3D, SIDE, Threads, UMAX, UMIN, arguments, image_atomic, pipeline, roots, translated, vop2, vop3};
use crate::metal::format::mtl;
use crate::metal::texture::{SHADER_ATOMIC, kind};
use crate::metal::{ComputePipeline, Metal, Program, RenderTargets, TextureArgs, ViewArgs, blend_word, stream};
use gdk_shader::emit::root::{Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::StageIo;
use gdk_shader::{HwStage, NativeProgram};

fn locks() -> Options {
    Options { atomic_locks: true, atomic_lock_rounds: true, ..Options::default() }
}

fn native() -> Options {
    Options { native_image_minmax: true, ..locks() }
}

/// The bridge, on a GPU with 64-bit texture atomics.
fn capable(name: &str) -> Option<&'static Metal> {
    let m = bridge(name)?;
    let family = m.gpu_family();
    if family < 1009 {
        println!("SKIPPED {name}: Apple GPU family {family} has no 64-bit texture atomics");
        return None;
    }
    Some(m)
}

/// Rows of the [`SIDE`] pixels wide texture these tests use.
const ROWS: u32 = 16;
const ROW: u64 = SIDE as u64 * 8;

/// A private texture of `format` and `usage` seen through an R32G32_UINT
/// view in a heap's first entry, with what fills and reads its slice 1 (or
/// all there is).
struct Target {
    m: &'static Metal,
    texture: u64,
    view: u64,
    dim: u32,
    memory: [(Memory, u64); 3],
}

impl Target {
    fn new(m: &'static Metal, format: u64, usage: u64, dim: u32) -> Target {
        let (kind, layers, depth) = match dim {
            DIM_2D_ARRAY => (kind::TWO_ARRAY, 2, 1),
            DIM_3D => (kind::THREE, 1, 2),
            _ => (kind::TWO, 1, 1),
        };
        let texture = m
            .texture(TextureArgs { kind, format, width: SIDE.into(), height: ROWS.into(), layers, depth, usage, storage: 2, ..Default::default() })
            .expect("texture");
        let view = m
            .texture_view(ViewArgs { texture: texture.handle, format: mtl::RG32_UINT, kind, level: 0, levels: 1, slice: 0, slices: layers, ..Default::default() })
            .expect("view");
        let memory = [ROW * u64::from(ROWS), 1 << 16, ROW * u64::from(ROWS)].map(|bytes| {
            let memory = Memory::new(bytes as usize);
            let wrapped = m.wrap(memory.at, memory.len).expect("wrap").handle;
            (memory, wrapped)
        });
        // SAFETY: the heap holds well over an entry.
        unsafe { memory[1].0.at.cast::<Entry>().write(Entry { gpu: 0, view: view.resource_id, metadata: 0 }) };
        Target { m, texture: texture.handle, view: view.handle, dim, memory }
    }

    fn heap(&self) -> u64 {
        self.memory[1].1
    }

    /// The texels after what `record` records, each `start` before it.
    fn after(&self, start: u64, record: impl FnOnce(&mut Stream)) -> Vec<u64> {
        let [staging, _, out] = &self.memory;
        for w in staging.0.words().chunks_exact_mut(2) {
            w.copy_from_slice(&[start as u32, (start >> 32) as u32]);
        }
        let slice = u32::from(self.dim == DIM_2D_ARRAY);
        let origin = [0, 0, u32::from(self.dim == DIM_3D)];
        let mut s = Stream::default();
        s.upload(staging.1, 0, ROW, ROW * u64::from(ROWS), self.texture, 0, slice, origin, [SIDE, ROWS, 1]);
        s.barrier();
        record(&mut s);
        s.barrier();
        s.download(self.texture, 0, slice, origin, [SIDE, ROWS, 1], out.1, 0, ROW, ROW * u64::from(ROWS));
        let serial = self.m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(self.m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        assert_eq!(self.m.errors(), 0, "a command buffer ended in an error");
        out.0.words()[..(SIDE * ROWS * 2) as usize].chunks_exact(2).map(|w| u64::from(w[1]) << 32 | u64::from(w[0])).collect()
    }
}

impl Drop for Target {
    fn drop(&mut self) {
        for h in [self.view, self.texture].into_iter().chain(self.memory.iter().map(|m| m.1)) {
            self.m.release(h);
        }
    }
}

const GROUPS: u32 = 2048;

/// Few high dwords, so that the low ones decide often.
fn threads(texels: u32, first: u32) -> Threads {
    Threads { texels: texels - 1, first, random: 0xF, rising: 0 }
}

/// The texels as the CPU has them after dispatches of `all`.
fn expected(op: u32, start: u64, all: &[Threads]) -> Vec<u64> {
    let mut want = vec![start; (SIDE * ROWS) as usize];
    for threads in all {
        for id in 0..GROUPS * 32 {
            let (texel, value) = threads.of(id);
            let w = &mut want[texel as usize];
            *w = if op == UMAX { value.max(*w) } else { value.min(*w) };
        }
    }
    want
}

fn compare(got: &[u64], want: &[u64], what: &str) {
    let wrong: Vec<usize> = (0..want.len()).filter(|&i| got[i] != want[i]).collect();
    if let Some(&i) = wrong.first() {
        panic!("{what}: {} texels wrong; texel {i} is {:#x}, not {:#x}", wrong.len(), got[i], want[i]);
    }
}

fn dispatch(s: &mut Stream, p: &ComputePipeline, heap: u64, arguments: &[u8]) {
    s.dispatch(p.handle, p.threads, (heap, 0), arguments, [GROUPS, 1, 1]);
}

const PLAIN: u64 = 1 | 2 | 0x10;

/// Metal's own 64-bit maximum and minimum of 65,536 threads on one, 16 and
/// 4,096 texels leave each texel exactly what the CPU finds, and so do the
/// locks: on R32G32_UINT textures made with the atomic usage, as they are
/// by default (2D, a 2D array, a volume), and on ones without it, whose memory a title
/// may see through an R32G32_UINT view (other 64-bit formats).
#[test]
fn native_maxima_and_minima_are_exact() {
    let name = "native_maxima_and_minima_are_exact";
    let Some(m) = capable(name) else { return };
    for (how, options) in [("native", native()), ("locks", locks())] {
        for op in [UMAX, UMIN] {
            let own = emit::has_native_atomics64(&crate::atomics64_bench::compute(op, DIM_2D, options).dxil);
            assert_eq!(own, how == "native", "{how}: the program's feature flags");
            let start = if op == UMAX { 0 } else { u64::MAX };
            for (format, usage, dim, what) in [
                (mtl::RG32_UINT, PLAIN | SHADER_ATOMIC, DIM_2D, "RG32Uint, atomic usage"),
                (mtl::RG32_UINT, PLAIN | SHADER_ATOMIC, DIM_2D_ARRAY, "RG32Uint array, atomic usage"),
                (mtl::RG32_UINT, PLAIN | SHADER_ATOMIC, DIM_3D, "RG32Uint volume, atomic usage"),
                (mtl::RG32_UINT, PLAIN, DIM_2D, "RG32Uint"),
                (mtl::RG32_FLOAT, PLAIN, DIM_2D, "RG32Float"),
                (mtl::RGBA16_FLOAT, PLAIN, DIM_2D, "RGBA16Float"),
            ] {
                let Some((p, arguments)) = pipeline(m, op, dim, options) else {
                    println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
                    return;
                };
                let target = Target::new(m, format, usage, dim);
                for texels in [1, 16, 4096] {
                    let threads = threads(texels, 0);
                    let want = expected(op, start, &[threads]);
                    // Several rounds: a lost update may show only now and then.
                    for round in 0..4 {
                        let got = target.after(start, |s| dispatch(s, &p, target.heap(), &arguments(&threads)));
                        compare(&got, &want, &format!("{how}, op {op:#x}, {what}, {texels} texels, round {round}"));
                    }
                }
                m.release(p.handle);
            }
        }
    }
    assert_eq!(crate::metal::pages::take_locks_given_up(), 0);
}

/// Dispatches with Metal's own atomics and with locks in turn on the same
/// texels, with the barrier a list puts between them
/// (`crate::list::metal`, `Recording::order_atomics64`), lose nothing.
#[test]
fn native_and_locked_atomics_in_turn_lose_nothing() {
    let name = "native_and_locked_atomics_in_turn_lose_nothing";
    let Some(m) = capable(name) else { return };
    let (Some((native, native_arguments)), Some((locked, locked_arguments))) =
        (pipeline(m, UMAX, DIM_2D, native()), pipeline(m, UMAX, DIM_2D, locks()))
    else {
        println!("SKIPPED {name}: no converter (MACBOX_MSC_LIB)");
        return;
    };
    let target = Target::new(m, mtl::RG32_UINT, PLAIN | SHADER_ATOMIC, DIM_2D);
    let turns: Vec<Threads> = (0..8).map(|n| Threads { random: !0, ..threads(64, n * GROUPS * 32) }).collect();
    let want = expected(UMAX, 0, &turns);
    for round in 0..4 {
        let got = target.after(0, |s| {
            for (n, threads) in turns.iter().enumerate() {
                if n % 2 == 0 {
                    dispatch(s, &native, target.heap(), &native_arguments(threads));
                } else {
                    dispatch(s, &locked, target.heap(), &locked_arguments(threads));
                }
                s.barrier();
            }
        });
        compare(&got, &want, &format!("round {round}"));
    }
    m.release(native.handle);
    m.release(locked.handle);
}

/// A pixel program: the root constants' value, its low dword plus the
/// lane's place in its quad, into texel (`texels`, 0) by the image atomic
/// `op`.
fn pixel(op: u32, options: Options) -> emit::HostShader {
    let mut w = DESCRIPTOR.to_vec();
    w.extend(vop3(0x365, 1, 193, 128, 0)); // v_mbcnt_lo_u32_b32 v1, -1, 0
    w.push(vop2(1, 0x1B, 128 + 3, 1)); // v_and_b32 v1, 3, v1
    w.push(vop2(6, 0x25, 1, 1)); // v_add_nc_u32 v6, s1, v1
    let mov = |dst: u32, src: u32| 0x7E00_0000 | dst << 17 | 1 << 9 | src;
    w.extend([mov(7, 2), mov(3, 0), mov(4, 128)]); // v_mov_b32 v7, s2; v3, s0; v4, 0
    w.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    w.extend(image_atomic(op, DIM_2D));
    w.extend([0xF800_180F, 0x0404_0404, 0xBF81_0000]); // exp mrt0 v4, v4, v4, v4 done vm; s_endpgm
    let (layout, used) = roots();
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Ps { inputs: vec![], input_addr: 0xF02, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] },
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    translated(&native, &emit::target0_signature_container(), options)
}

/// In pixel programs too: draws over one pixel of a quad raise its texel to
/// the largest of their values, and the quad's three helper lanes, whose
/// values are larger, write nothing.
#[test]
fn native_maxima_of_pixel_programs_leave_helper_lanes_out() {
    let name = "native_maxima_of_pixel_programs_leave_helper_lanes_out";
    let Some(m) = capable(name) else { return };
    let color = m
        .texture(TextureArgs { kind: 2, format: mtl::RGBA8_UNORM, width: 4, height: 4, usage: 1 | 4, storage: 2, ..Default::default() })
        .expect("target");
    for (how, options) in [("native", native()), ("locks", locks())] {
        let ps = pixel(UMAX, options);
        let layout = crate::pipeline::layout::layout(&[(&ps, Visibility::Pixel)], false, true);
        let vs = with_root_signature(DRAW_VS, &layout.root.for_stage(Visibility::Vertex).serialize()).unwrap();
        let program = with_root_signature(&ps.dxil, &layout.root.for_stage(Visibility::Pixel).serialize()).unwrap();
        let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
        targets.colors[0] = mtl::RGBA8_UNORM;
        targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
        let p = match m.render_pipeline(Program::Vertex(&vs), Some(&program), &targets, &[]) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        let target = Target::new(m, mtl::RG32_UINT, PLAIN | SHADER_ATOMIC, DIM_2D);
        // Texel 5; the largest value is neither the first nor the last.
        let draws: Vec<[u32; 2]> = (0..64u32).map(|n| [n.wrapping_mul(0x9E37_79B1) >> 16 & !3, n * 37 % 64 >> 3]).collect();
        let got = target.after(0, |s| {
            let attachment = stream::Attachment { texture: color.handle, load: 1, ..Default::default() };
            s.pass(&[(attachment, [0.0; 4])], None, None, (4, 4), 1, 1);
            s.render_pipeline(p.handle, 0);
            s.raster(0, 0, 0, [0.0; 3], 0);
            s.viewports(&[[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]);
            s.scissors(&[[0, 0, 1, 1]]);
            for &[low, high] in &draws {
                let constants = Threads { texels: 5, first: low, random: high, rising: 0 };
                s.args(stream::RenderStage::Fragment, (target.heap(), 0), &arguments(&ps, &layout, &constants));
                s.draw(3, 0, 3, 1, 0);
            }
            s.end_pass();
        });
        let mut want = vec![0; got.len()];
        want[5] = draws.iter().map(|&[low, high]| u64::from(high) << 32 | u64::from(low)).max().expect("draws");
        compare(&got, &want, how);
        m.release(p.handle);
    }
    m.release(color.handle);
}
