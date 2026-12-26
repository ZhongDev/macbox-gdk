//! Conservative rasterization's stand-in (`MACBOX_CONSERVATIVE_GRID=1`,
//! `gdk_shader::emit::conservative_gs`) against the plain rasterizer, with no
//! title running: which cells of a coarse grid each triangle gets, and what
//! that costs on the GPU.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib conservative_bench -- --ignored --nocapture`
//!
//! It models a renderer that finds which cells of the screen a light or a
//! probe touches: small boxes drawn with no target into a view of one pixel a
//! cell, a pixel program noting each. A cell a box touches but whose centre
//! it misses is what the plain rasterizer loses. The scenes are such boxes,
//! single triangles of every size, thin ones, ones of no area, and ones that
//! reach off the screen or behind the camera, on a 40x23 grid and on a finer
//! one. The processor works out every triangle's cells in 64-bit floats: a
//! cell is missed when the triangle reaches in by more than 1/256 of a pixel
//! (what D3D12 leaves a device open) and it was not drawn, and extra when it
//! was drawn and the triangle stays more than 1/64 of a pixel away.
//!
//! To read it: the first columns are cells, all triangles' together: those
//! touched, those missed and those extra. The stand-in must miss none. The
//! times are the GPU's own for the scene drawn once, a median over the
//! rounds, and beside the stand-in's the median of the difference in the same
//! round with its quartiles.
//!
//! All of it twice: with a pixel program of a single atomic, and with one that
//! first does some thirty operations. `MACBOX_METAL_SMALL_TILES=1` is read once
//! by the bridge: compare whole runs, with and without it in turn.
//!
//! Not modelled: a title's own pixel program, which tests the cell itself, so
//! that extra cells cost it time and change nothing; what a title loses to the
//! missed cells.
//!
//! `MACBOX_BENCH_ROUNDS` sets the rounds (200, about a minute).

use std::time::{Duration, Instant};

use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
use gdk_shader::emit::{Cull, ROOT_CBV_SPACE, USER_DATA_SPACE, conservative_constants, conservative_gs};

use crate::metal::stream::{RenderStage, Stream};
use crate::metal::{Metal, Program, RenderPipeline, RenderTargets, SharedBuffer};

pub(crate) const VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-conservative-vs.dxil"));
pub(crate) const PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-conservative-ps.dxil"));
/// [`PS`] with a pixel's worth of arithmetic before the atomic.
const HEAVY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-conservative-heavy.dxil"));

/// A corner before the division, as the vertex shader gives it.
pub(crate) type Corner = [f32; 4];
pub(crate) type Triangle = [Corner; 3];

pub(crate) const GRIDS: [(u32, u32); 2] = [(40, 23), (160, 90)];

/// The rasterizer state's part in what is drawn.
#[derive(Clone, Copy, Debug)]
pub(crate) struct State {
    pub(crate) cull: Cull,
    /// Counter-clockwise triangles are front faces.
    pub(crate) ccw: bool,
    pub(crate) clip: bool,
}

pub(crate) const PLAIN: State = State { cull: Cull::None, ccw: true, clip: true };

/// The plain pipeline and buffers for both ways to draw.
pub(crate) struct Bench {
    m: &'static Metal,
    pixel: &'static [u8],
    plain: RenderPipeline,
    corners: SharedBuffer,
    marks: SharedBuffer,
}

const CORNERS: usize = 8192 * 3 * 16;
const MARKS: usize = 16 << 20;

fn roots(views: bool) -> RootLayout {
    let all = |kind, register, space| Param { kind, register, space, visibility: Visibility::All };
    let mut params = vec![all(ParamKind::Constants { dwords: 4 }, 0, USER_DATA_SPACE)];
    if views {
        params.extend([all(ParamKind::Srv, 1, ROOT_CBV_SPACE), all(ParamKind::Uav, 2, ROOT_CBV_SPACE)]);
    }
    RootLayout { params, samplers: Vec::new(), flags: RootLayout::flags_for(false) }
}

pub(crate) fn words(grid: (u32, u32)) -> usize {
    (grid.0 * grid.1).div_ceil(32) as usize
}

impl Bench {
    pub(crate) fn new(m: &'static Metal, pixel: &'static [u8]) -> Result<Bench, String> {
        let targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
        let stage = |code| with_root_signature(code, &roots(true).serialize()).expect("container");
        let plain = m.render_pipeline(Program::Vertex(&stage(VS)), Some(&stage(pixel)), &targets, &[])?;
        let buffer = |len| m.new_buffer(len).expect("a buffer");
        Ok(Bench { m, pixel, plain, corners: buffer(CORNERS), marks: buffer(MARKS) })
    }

    pub(crate) fn stand_in(&self, state: State) -> RenderPipeline {
        let targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
        let stage = |code: &[u8], layout: RootLayout| with_root_signature(code, &layout.serialize()).expect("container");
        let geometry = conservative_gs(VS, state.cull, state.ccw, state.clip).expect("the geometry shader");
        let (vertex, pixel) = (stage(VS, roots(true)), stage(self.pixel, roots(true)));
        let program = Program::Geometry { vertex: &vertex, geometry: &stage(&geometry, roots(false)) };
        self.m.render_pipeline(program, Some(&pixel), &targets, &[]).expect("the stand-in's pipeline")
    }

    fn load(&self, scene: &[Triangle], grid: (u32, u32)) {
        assert!(size_of_val(scene) <= CORNERS && scene.len() * words(grid) * 4 <= MARKS);
        // SAFETY: the buffers' own shared memory, large enough; the GPU is
        // done with them.
        unsafe {
            std::ptr::copy_nonoverlapping(scene.as_ptr(), self.corners.cpu as *mut Triangle, scene.len());
            std::ptr::write_bytes(self.marks.cpu as *mut u8, 0, scene.len() * words(grid) * 4);
        }
    }

    /// The scene drawn once: with `stand_in` (made for `state`), or plainly.
    fn draw(&self, stand_in: Option<&RenderPipeline>, triangles: usize, grid: (u32, u32), state: State) -> Stream {
        let mut s = Stream::default();
        s.pass(&[], None, None, grid, 1, 1);
        s.render_pipeline(stand_in.unwrap_or(&self.plain).handle, 0);
        let cull = if stand_in.is_some() { 0 } else { state.cull as u64 };
        s.raster(cull, u64::from(state.ccw), 0, [0.0; 3], u64::from(!state.clip));
        s.viewports(&[[0.0, 0.0, grid.0 as f32, grid.1 as f32, 0.0, 1.0]]);
        s.scissors(&[[0, 0, grid.0, grid.1]]);
        let constants = [grid.0, words(grid) as u32, 0, 0];
        let arguments: Vec<u8> = (constants.iter().flat_map(|w| w.to_le_bytes()))
            .chain([self.corners.gpu, self.marks.gpu].iter().flat_map(|a| a.to_le_bytes()))
            .collect();
        s.args(RenderStage::Fragment, (0, 0), &arguments);
        let count = 3 * triangles as u32;
        match stand_in {
            None => {
                s.args(RenderStage::Vertex, (0, 0), &arguments);
                s.draw(3, 0, count, 1, 0);
            }
            Some(p) => {
                s.args(RenderStage::Object, (0, 0), &arguments);
                let half: Vec<u8> =
                    conservative_constants(grid.0 as f32, grid.1 as f32).iter().flat_map(|w| w.to_le_bytes()).collect();
                s.args(RenderStage::Mesh, (0, 0), &half);
                s.draw_geometry(p.threads, None, count, 1, 0, 0, 0);
            }
        }
        s.end_pass();
        s
    }

    /// Runs a stream; the GPU's microseconds.
    fn run(&self, s: &mut Stream) -> f64 {
        crate::metal::take_gpu_ns();
        let serial = self.m.submit(s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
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

    /// The cells each triangle was given, a bit each.
    pub(crate) fn cells(&self, stand_in: Option<&RenderPipeline>, scene: &[Triangle], grid: (u32, u32), state: State) -> Vec<Vec<u32>> {
        self.load(scene, grid);
        self.run(&mut self.draw(stand_in, scene.len(), grid, state));
        // SAFETY: as `load`.
        let marks = unsafe { std::slice::from_raw_parts(self.marks.cpu as *const u32, scene.len() * words(grid)) };
        marks.chunks(words(grid)).map(<[u32]>::to_vec).collect()
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        for h in [self.plain.handle, self.corners.handle, self.marks.handle] {
            self.m.release(h);
        }
    }
}

/// What the near and far planes and the camera's leave of a triangle, in
/// pixels.
fn seen(t: &Triangle, grid: (u32, u32), clip: bool) -> Vec<[f64; 2]> {
    let mut left: Vec<[f64; 4]> = t.iter().map(|c| c.map(f64::from)).collect();
    let most = left.iter().fold(0.0f64, |m, c| m.max(c[3]));
    let mut planes: Vec<Box<dyn Fn(&[f64; 4]) -> f64>> = vec![Box::new(move |c| c[3] - most / f64::from(1 << 20))];
    if most <= 0.0 {
        return Vec::new();
    }
    if clip {
        planes.push(Box::new(|c| c[2]));
        planes.push(Box::new(|c| c[3] - c[2]));
    }
    for d in planes {
        let mut kept = Vec::new();
        for (i, a) in left.iter().enumerate() {
            let b = &left[(i + 1) % left.len()];
            let (da, db) = (d(a), d(b));
            if da >= 0.0 {
                kept.push(*a);
            }
            if (da < 0.0) != (db < 0.0) {
                kept.push(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * (da / (da - db))));
            }
        }
        left = kept;
    }
    let (w, h) = (f64::from(grid.0), f64::from(grid.1));
    left.iter().map(|c| [(c[0] / c[3] + 1.0) / 2.0 * w, (1.0 - c[1] / c[3]) / 2.0 * h]).collect()
}

/// A convex shape by its reach along the directions that can part it from an
/// upright square: across and along the screen, and across each side.
struct Reach(Vec<([f64; 2], f64, f64)>);

impl Reach {
    fn of(shape: &[[f64; 2]]) -> Reach {
        let sides = shape.iter().zip(shape.iter().cycle().skip(1)).map(|(a, b)| [a[1] - b[1], b[0] - a[0]]);
        let along = |n: [f64; 2]| {
            let all = shape.iter().map(|p| p[0] * n[0] + p[1] * n[1]);
            let (low, high) = all.fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(v), h.max(v)));
            (n, low, high)
        };
        Reach([[1.0, 0.0], [0.0, 1.0]].into_iter().chain(sides).map(along).collect())
    }

    /// Whether it reaches the pixel's square grown by `grow` on every side.
    fn touches(&self, x: u32, y: u32, grow: f64) -> bool {
        let (middle, half) = ([f64::from(x) + 0.5, f64::from(y) + 0.5], 0.5 + grow);
        self.0.iter().all(|&(n, low, high)| {
            let (at, reach) = (middle[0] * n[0] + middle[1] * n[1], half * (n[0].abs() + n[1].abs()));
            low <= at + reach && high >= at - reach
        })
    }
}

/// Cells of all triangles together.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Tally {
    pub(crate) touched: u32,
    pub(crate) missed: u32,
    pub(crate) extra: u32,
    /// A triangle and a cell of the first missed and extra one.
    pub(crate) first_missed: Option<(usize, u32, u32)>,
    pub(crate) first_extra: Option<(usize, u32, u32)>,
}

/// `cells` against the exact answer.
pub(crate) fn tally(scene: &[Triangle], cells: &[Vec<u32>], grid: (u32, u32), clip: bool) -> Tally {
    let mut all = Tally::default();
    for (n, (t, cells)) in scene.iter().zip(cells).enumerate() {
        let shape = Reach::of(&seen(t, grid, clip));
        for (y, x) in (0..grid.1).flat_map(|y| (0..grid.0).map(move |x| (y, x))) {
            let bit = x + y * grid.0;
            let drawn = cells[bit as usize / 32] >> (bit % 32) & 1 != 0;
            all.touched += u32::from(shape.touches(x, y, 0.0));
            if !drawn && shape.touches(x, y, -1.0 / 256.0) {
                all.missed += 1;
                all.first_missed.get_or_insert((n, x, y));
            }
            if drawn && !shape.touches(x, y, 1.0 / 64.0) {
                all.extra += 1;
                all.first_extra.get_or_insert((n, x, y));
            }
        }
    }
    all
}

/// Numbers spread over -1 to 1, the same every time.
struct Numbers(u32);

impl Numbers {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

/// A point of view space (z away from the camera), projected: 90 degrees
/// wide, the near plane at 0.1 and the far one at 100.
fn project([x, y, z]: [f32; 3]) -> Corner {
    let (near, far) = (0.1, 100.0);
    [x, y * 16.0 / 9.0, far / (far - near) * (z - near), z]
}

/// The scenes: `n` triangles or so each.
pub(crate) fn scenes(n: usize) -> Vec<(&'static str, Vec<Triangle>)> {
    let mut r = Numbers(0x1234_5678);
    let flat = |r: &mut Numbers, size: f32, middle: [f32; 2]| -> Triangle {
        std::array::from_fn(|_| [middle[0] + r.next() * size, middle[1] + r.next() * size, 0.5 + 0.4 * r.next(), 1.0])
    };
    // Boxes of view space turned about y; `far` of them stand further away.
    let boxes = |r: &mut Numbers, size: f32, near: f32, far: f32| -> Vec<Triangle> {
        const FACES: [[usize; 4]; 6] = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
        (0..n.div_ceil(12))
            .flat_map(|_| {
                let z = near + (far - near) * (r.next() * 0.5 + 0.5);
                let middle = [r.next() * z.max(1.0), r.next() * z.max(1.0) * 9.0 / 16.0, z];
                let half: [f32; 3] = std::array::from_fn(|_| size * (0.6 + 0.4 * r.next()));
                let (s, c) = (r.next() * 3.0).sin_cos();
                let at: [Corner; 8] = std::array::from_fn(|k| {
                    let p: [f32; 3] = std::array::from_fn(|i| if k >> i & 1 != 0 { half[i] } else { -half[i] });
                    project([middle[0] + c * p[0] + s * p[2], middle[1] + p[1], middle[2] - s * p[0] + c * p[2]])
                });
                FACES.iter().flat_map(move |f| [[at[f[0]], at[f[1]], at[f[2]]], [at[f[0]], at[f[2]], at[f[3]]]])
            })
            .collect()
    };
    let mut all = vec![("small boxes", boxes(&mut r, 0.4, 5.0, 40.0)), ("boxes about the camera", boxes(&mut r, 1.5, -1.0, 3.0))];
    let mut each = |what, f: &mut dyn FnMut(&mut Numbers) -> Triangle| all.push((what, (0..n).map(|_| f(&mut r)).collect()));
    let place = |r: &mut Numbers| [r.next(), r.next()];
    each("large", &mut |r| flat(r, 1.0, [0.0; 2]));
    each("small", &mut |r| {
        let at = place(r);
        flat(r, 0.05, at)
    });
    each("tiny", &mut |r| {
        let at = place(r);
        flat(r, 0.001, at)
    });
    each("thin", &mut |r| {
        let (a, b, off) = (place(r), place(r), r.next() * 0.002);
        [[a[0], a[1], 0.5, 1.0], [b[0], b[1], 0.5, 1.0], [b[0] + off, b[1] - off, 0.5, 1.0]]
    });
    each("of no area", &mut |r| {
        let (a, b) = (place(r), place(r));
        let (a, b) = ([a[0], a[1], 0.5, 1.0], [b[0], b[1], 0.5, 1.0]);
        match r.next() {
            x if x < -0.3 => [a, a, a],
            x if x < 0.3 => [a, b, b],
            _ => [a, b, std::array::from_fn(|i| (a[i] + b[i]) / 2.0)],
        }
    });
    each("partly off the screen", &mut |r| flat(r, 4.0, [0.0; 2]));
    each("partly behind the camera", &mut |r| {
        let mut corner = || project([r.next() * 4.0, r.next() * 3.0, r.next() * 5.0 + 1.0]);
        [corner(), corner(), corner()]
    });
    each("through the far plane", &mut |r| {
        let mut corner = || project([r.next() * 120.0, r.next() * 70.0, r.next() * 60.0 + 90.0]);
        [corner(), corner(), corner()]
    });
    all
}

fn quantile(mut v: Vec<f64>, q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn cells_and_times() {
    // Only ever run on purpose: no skipping.
    let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200usize).max(1);
    println!("cells touched, then missed and extra, and us a scene: the plain rasterizer | the stand-in (and against plain); {rounds} rounds");
    for (program, pixel) in [("a single atomic a pixel", PS), ("a heavier pixel program", HEAVY)] {
        let b = Bench::new(m, pixel).expect("the plain pipeline");
        let stand_in = b.stand_in(PLAIN);
        for grid in GRIDS {
            println!("{}x{}, {program}", grid.0, grid.1);
            for (what, scene) in scenes(4096) {
                let plain = tally(&scene, &b.cells(None, &scene, grid, PLAIN), grid, true);
                let ours = tally(&scene, &b.cells(Some(&stand_in), &scene, grid, PLAIN), grid, true);
                let (mut old, mut new) = (b.draw(None, scene.len(), grid, PLAIN), b.draw(Some(&stand_in), scene.len(), grid, PLAIN));
                let mut spent = [Vec::new(), Vec::new()];
                // A round before those that count, for the clocks.
                for r in 0..=rounds {
                    let mut t = [0.0; 2];
                    for k in if r % 2 == 0 { [0, 1] } else { [1, 0] } {
                        t[k] = b.run(if k == 0 { &mut old } else { &mut new });
                    }
                    if r > 0 {
                        spent.iter_mut().zip(t).for_each(|(all, t)| all.push(t));
                    }
                }
                let more: Vec<f64> = spent[1].iter().zip(&spent[0]).map(|(a, b)| a - b).collect();
                let [low, mid, high] = [0.25, 0.5, 0.75].map(|q| quantile(more.clone(), q));
                let [old, new] = spent.map(|t| quantile(t, 0.5));
                println!(
                    "  {what:<25}{:9} | {:8} {:6} {old:8.1} | {:6} {:6} {new:8.1} {mid:+8.1} ({low:+.1} to {high:+.1})",
                    plain.touched, plain.missed, plain.extra, ours.missed, ours.extra,
                );
            }
        }
        m.release(stand_in.handle);
    }
}
