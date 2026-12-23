//! What the usages a render target is made with cost on the GPU, with no
//! title running: pixel-format views (every texture of ours has it) and
//! shader write (single-sample colour targets have it, unless
//! `MACBOX_METAL_RT_COMPRESS=1`). Either may keep Metal from compressing the
//! texture without loss, which would cost memory traffic wherever it is
//! stored, loaded and sampled.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib usage_bench -- --ignored --nocapture`
//!
//! For each format and size one target is made for each usage, in the
//! bridge's own heaps. It is drawn as a title draws: four passes, of which
//! the first clears and the others load what the last one stored, with
//! triangles about four deep, blended (colour) or depth tested. Then a
//! compute pass reads it, four places a pixel. The colour is smooth, or
//! noise, which no compression makes smaller: a usage that matters shows
//! with the smooth one more than with noise. The depth is of large triangles
//! or of small ones. Every target of a row must read the same.
//!
//! To read it: the size is what Metal gave the texture. A compressed one has
//! some more, for its headers: on an M5 Max depth always has, and colour only
//! without format views, with shader write or not. The times are the GPU's own for one drawing
//! and one reading, a median over the rounds. Beside each stands the median
//! of the difference to the first line, the usages of today, in the same
//! round, and in brackets its quartiles. `today again` is a second texture
//! of the same usages: a difference no larger than that line's is none.
//!
//! Not modelled: a title's own shaders, whose arithmetic hides a part of the
//! traffic; other work at the same time, which makes traffic dearer; several
//! targets in one pass; multisampling. Whether views in another format are
//! still possible is not asked: without the usage they are not.
//!
//! `MACBOX_BENCH_ROUNDS` sets the rounds (150, about half a minute).

use std::time::{Duration, Instant};

use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};

use crate::descriptor::metal::Entry;
use crate::metal::format::mtl;
use crate::metal::stream::{Attachment, RenderStage, Stream};
use crate::metal::{ComputePipeline, DepthArgs, Handle, Metal, Program, RenderTargets, SharedBuffer, TextureArgs, blend_word};

const VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-usage-bench-vs.dxil"));
const PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-usage-bench-ps.dxil"));
const CS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-usage-bench-cs.dxil"));

const READ: u64 = 1;
const WRITE: u64 = 2;
const TARGET: u64 = 4;
const VIEWS: u64 = 0x10;

/// The first of each is today's.
const COLOUR: [(&str, u64); 5] =
    [("both (today)", WRITE | VIEWS), ("today again", WRITE | VIEWS), ("shader write", WRITE), ("format views", VIEWS), ("neither", 0)];
/// Depth never takes shader writes.
const DEPTH: [(&str, u64); 3] = [("format views (today)", VIEWS), ("today again", VIEWS), ("neither", 0)];

const FORMATS: [(&str, u64); 7] = [
    ("RGBA16 float", mtl::RGBA16_FLOAT),
    ("RG11B10 float", mtl::RG11B10_FLOAT),
    ("RGB10A2", mtl::RGB10A2_UNORM),
    ("RGBA8", mtl::RGBA8_UNORM),
    ("RG16 float", mtl::RG16_FLOAT),
    ("depth 32", mtl::DEPTH32_FLOAT),
    ("depth 32, stencil 8", mtl::DEPTH32_FLOAT_STENCIL8),
];
const SIZES: [(u32, u32); 2] = [(1280, 720), (2560, 1440)];

const PASSES: u32 = 4;
/// Drawings and readings in a command buffer, at 1280x720.
const TIMES: u32 = 8;
const SUMS: usize = 4096;

struct Bench {
    m: &'static Metal,
    read: ComputePipeline,
    heap: SharedBuffer,
    sums: SharedBuffer,
    less: Handle,
}

/// A row's picture: triangles, their reach and the share of noise.
#[derive(Clone, Copy)]
struct Picture {
    triangles: u32,
    reach: f32,
    noise: f32,
}

fn is_depth(format: u64) -> bool {
    matches!(format, mtl::DEPTH32_FLOAT | mtl::DEPTH32_FLOAT_STENCIL8)
}

fn root() -> RootLayout {
    let all = |kind, register| Param { kind, register, space: 0, visibility: Visibility::All };
    RootLayout {
        params: vec![all(ParamKind::Constants { dwords: 8 }, 0), all(ParamKind::Uav, 0)],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    }
}

impl Bench {
    fn new() -> Bench {
        // Only ever run on purpose: no skipping.
        let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
        let read = m.compute_pipeline(&with_root_signature(CS, &root().serialize()).expect("container"), true).expect("pipeline");
        let heap = m.new_buffer(1 << 16).expect("a heap");
        let sums = m.new_buffer(SUMS * 4).expect("sums");
        let less = m.depth_state(DepthArgs { compare: 1, write: 1, ..Default::default() }).expect("a depth state");
        Bench { m, read, heap, sums, less }
    }

    fn arguments(&self, first: u32, picture: Picture, slot: u32, size: (u32, u32)) -> Vec<u8> {
        let words = [first, picture.reach.to_bits(), picture.noise.to_bits(), slot, size.0, size.1, 0, 0];
        words.iter().flat_map(|w| w.to_le_bytes()).chain(self.sums.gpu.to_le_bytes()).collect()
    }

    fn pipeline(&self, format: u64) -> Handle {
        let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
        let stage = |code, visibility| with_root_signature(code, &root().for_stage(visibility).serialize()).expect("container");
        let (vs, ps) = (stage(VS, Visibility::Vertex), stage(PS, Visibility::Pixel));
        if is_depth(format) {
            targets.depth = format;
            targets.stencil = if format == mtl::DEPTH32_FLOAT_STENCIL8 { format } else { 0 };
        } else {
            targets.colors[0] = format;
            // Source alpha over one minus it.
            targets.blend[0] = blend_word(true, [4, 5, 0], [4, 5, 0], 15);
        }
        let ps = (!is_depth(format)).then_some(&ps[..]);
        self.m.render_pipeline(Program::Vertex(&vs), ps, &targets, &[]).expect("render pipeline").handle
    }

    /// The target drawn `times` times over.
    fn draw(&self, target: Handle, format: u64, pipeline: Handle, size: (u32, u32), picture: Picture, times: u32) -> Stream {
        let mut s = Stream::default();
        for pass in (0..times).flat_map(|_| 0..PASSES) {
            let a = Attachment { texture: target, load: u8::from(pass == 0), ..Default::default() };
            if is_depth(format) {
                let stencil = (format == mtl::DEPTH32_FLOAT_STENCIL8).then_some((a, 0));
                s.pass(&[], Some((a, 1.0)), stencil, size, 1, 1);
            } else {
                s.pass(&[(a, [0.0; 4])], None, None, size, 1, 1);
            }
            s.render_pipeline(pipeline, if is_depth(format) { self.less } else { 0 });
            s.raster(0, 0, 0, [0.0; 3], 0);
            s.viewports(&[[0.0, 0.0, size.0 as f32, size.1 as f32, 0.0, 1.0]]);
            s.scissors(&[[0, 0, size.0, size.1]]);
            let each = picture.triangles / PASSES;
            let arguments = self.arguments(pass * each, picture, 0, size);
            for stage in [RenderStage::Vertex, RenderStage::Fragment] {
                s.args(stage, (self.heap.handle, 0), &arguments);
            }
            s.draw(3, 0, 3, each, 0);
            s.end_pass();
        }
        s
    }

    /// The texture in heap slot `slot` read `times` times.
    fn read(&self, slot: u32, size: (u32, u32), times: u32) -> Stream {
        let mut s = Stream::default();
        let arguments = self.arguments(0, Picture { triangles: 0, reach: 0.0, noise: 0.0 }, slot, size);
        for _ in 0..times {
            s.barrier();
            s.dispatch(self.read.handle, self.read.threads, (self.heap.handle, 0), &arguments, [size.0.div_ceil(8), size.1.div_ceil(8), 1]);
        }
        s
    }

    /// Runs a stream; the GPU's microseconds.
    fn run(&self, s: &mut Stream) -> f64 {
        crate::metal::take_gpu_ns();
        let serial = self.m.submit(s).expect("submit");
        assert!(self.m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        assert_eq!(self.m.errors(), 0, "a command buffer ended in an error");
        let since = Instant::now();
        // The library adds each buffer's time before it is counted as done.
        loop {
            match crate::metal::take_gpu_ns() {
                0 if since.elapsed() < Duration::from_secs(2) => std::thread::yield_now(),
                0 => panic!("no GPU time came back"),
                ns => return ns as f64 / 1e3,
            }
        }
    }

    /// What the last readings summed up to, and zeros for the next.
    fn take_sums(&self) -> Vec<u32> {
        // SAFETY: the buffer's own shared memory; the GPU is done with it.
        let sums = unsafe { std::slice::from_raw_parts_mut(self.sums.cpu as *mut u32, SUMS) };
        let was = sums.to_vec();
        sums.fill(0);
        was
    }

    fn row(&self, format: u64, size: (u32, u32), picture: Picture, rounds: usize) {
        let cases: &[(&str, u64)] = if is_depth(format) { &DEPTH } else { &COLOUR };
        let pipeline = self.pipeline(format);
        let times = if size == SIZES[0] { TIMES } else { TIMES / 4 };
        let mut made = Vec::new();
        for (slot, &(_, usage)) in cases.iter().enumerate() {
            let desc = TextureArgs {
                kind: 2,
                format,
                width: size.0.into(),
                height: size.1.into(),
                usage: READ | TARGET | usage,
                storage: 2,
                ..Default::default()
            };
            let (texture, bytes) = self.m.texture_and_bytes(desc).expect("a target");
            // SAFETY: the heap holds well over five entries.
            unsafe { (self.heap.cpu as *mut Entry).add(slot).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 }) };
            let draw = self.draw(texture.handle, format, pipeline, size, picture, times);
            made.push((texture.handle, bytes, draw, self.read(slot as u32, size, times)));
        }
        let mut spent = vec![[Vec::new(), Vec::new()]; cases.len()];
        let mut first = None;
        // A round before those that count, for the clocks and to compare.
        for r in 0..=rounds {
            for k in 0..made.len() {
                let k = if r % 2 == 0 { k } else { made.len() - 1 - k };
                let (_, _, draw, read) = &mut made[k];
                let t = [self.run(draw), self.run(read)];
                let sums = self.take_sums();
                if r == 0 {
                    assert!(sums.iter().any(|&s| s != 0), "{}: nothing was read", cases[k].0);
                    assert!(*first.get_or_insert_with(|| sums.clone()) == sums, "{}: another picture", cases[k].0);
                    continue;
                }
                for (all, t) in spent[k].iter_mut().zip(t) {
                    all.push(t / f64::from(times));
                }
            }
        }
        for (k, (what, _)) in cases.iter().enumerate() {
            let mut line = format!("  {what:<21}{:8.2}", made[k].1 as f64 / f64::from(1 << 20));
            for (all, today) in spent[k].iter().zip(&spent[0]) {
                line += &format!("  {:8.1}", quantile(all.clone(), 0.5));
                if k > 0 {
                    let less: Vec<f64> = all.iter().zip(today).map(|(a, b)| a - b).collect();
                    let [low, mid, high] = [0.25, 0.5, 0.75].map(|q| quantile(less.clone(), q));
                    line += &format!(" {mid:+7.1} {:<18}", format!("({low:+.1} to {high:+.1})"));
                } else {
                    line += &" ".repeat(27);
                }
            }
            println!("{}", line.trim_end());
        }
        for (texture, ..) in made {
            self.m.release(texture);
        }
        self.m.release(pipeline);
    }
}

fn quantile(mut v: Vec<f64>, q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn render_target_usages() {
    let b = Bench::new();
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(150usize).max(1);
    println!("usage, MiB, us to draw (and against today), us to read (and against today); {rounds} rounds");
    for (name, format) in FORMATS {
        for size in SIZES {
            let large = Picture { triangles: 512, reach: 0.2, noise: 0.0 };
            let other = if is_depth(format) {
                ("small triangles", Picture { triangles: 8192, reach: 0.05, noise: 0.0 })
            } else {
                ("noise", Picture { noise: 1.0, ..large })
            };
            let first = if is_depth(format) { "large triangles" } else { "smooth" };
            for (what, picture) in [(first, large), other] {
                println!("{name}, {}x{}, {what}", size.0, size.1);
                b.row(format, size, picture, rounds);
            }
        }
    }
}
