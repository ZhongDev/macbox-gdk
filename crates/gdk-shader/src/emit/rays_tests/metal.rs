//! Programs with ray queries run on this Mac's GPU against the same programs
//! without: `cargo test --release -p gdk-shader --lib rays_tests::metal --
//! --ignored --nocapture`. The trees and the ray data are written from the
//! CPU (`crate::rays::scene`) and the Metal structures are built by a
//! program of its own (`harness.sh`), not by the bridge: neither Wine nor
//! the bridge is part of these tests. The converter is `MACBOX_MSC_LIB`'s,
//! or that of the Wine under `target`.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use super::*;
use crate::rays::scene::{Instance, Leaf, Part, Rng, Scene, V3, add, meet, placed};
use crate::rays::{AT_TOPS, LEAF_POINTER, RAY_DATA, RAY_FIRST, TOP_BYTES};

const NONE: u32 = u32::MAX;
/// Title addresses: what the CPU writes, the results, the trees.
const INPUT: u64 = 0x12_3450_0000;
const OUTPUT: u64 = 0x13_0000_0000;
const TREES: u64 = 0x14_0000_0000;
/// Heap slots of their views, in pairs (a read-only and a writable one).
const VIEWS: [u32; 3] = [4, 6, 8];
const NULLS: u32 = 2;

/// The converter, or none to test with.
fn converter() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("MACBOX_MSC_LIB") {
        return Some(p.into());
    }
    let from = "target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib";
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    here.ancestors().map(|a| a.join(from)).find(|p| p.is_file())
}

/// The page table (`emit`, "Title memory") for these stretches of title
/// memory: address, bytes, view.
fn page_table(of: &[(u64, usize, u32)]) -> Vec<u32> {
    let mut t = vec![0u32; 4096];
    let block = |t: &mut Vec<u32>| {
        t.extend([NULLS, 0].repeat(4096));
        t.len() / 8192 // 4096 dwords, then 8192 a block
    };
    block(&mut t);
    for &(at, bytes, view) in of {
        for page in at >> 16..(at + bytes as u64).div_ceil(1 << 16) {
            let l1 = (page >> 12) as usize;
            if t[l1] == 0 {
                t[l1] = block(&mut t) as u32 - 1;
            }
            let entry = 4096 + 2 * (t[l1] as usize * 4096 + (page & 0xFFF) as usize);
            t[entry..entry + 2].copy_from_slice(&[view, at as u32]);
        }
    }
    t
}

/// The options a title's programs are translated with (`tools/macos/run.sh`
/// and the Mac runtime's defaults).
fn settings(hw_rays: HwRays) -> Options {
    Options {
        hw_rays,
        wide_loads: true,
        shader_clean: clean::ALL,
        fast_math: true,
        fast_flush: true,
        f16_host: true,
        descriptor_as_data: true,
        code_table_loads: true,
        uav_size_level0: true,
        drop_read_miss_marks: true,
        bvh_record_lookup: true,
        bvh_wide_shift: true,
        ..Options::default()
    }
}

#[derive(Clone, Copy)]
struct Ray {
    origin: V3,
    far: f32,
    dir: V3,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Data {
    Whole,
    /// Every entry is being changed: no root pointer.
    Invalid,
    /// The view of it is empty.
    Empty,
}

/// One dispatch: a program over a set of rays.
struct Run<'a> {
    program: usize,
    rays: &'a [Ray],
    /// The top levels a walk starts from, and the header's dword 7.
    tops: [usize; 2],
    flags: u32,
    walks: u32,
    /// Those the ray data has, and what is wrong with it.
    known: &'a [usize],
    data: Data,
    times: u32,
}

/// The results of a run, 8 dwords a ray, and the GPU's milliseconds.
struct Ran {
    out: Vec<[u32; 8]>,
    ms: Vec<f64>,
}

const ANY: u32 = 1;
const EXTENT_STAYS: u32 = 2;
const NO_BACK: u32 = 4;
const NO_FRONT: u32 = 8;
/// The ray's mask, and the bits an accepted hit's table entry has.
const fn mask(of: u32) -> u32 {
    of << 8
}
const fn refuse(bits: u32) -> u32 {
    bits << 16
}
const EVERY: u32 = mask(0xFF);

/// The table of hits: random, but the nodes an instance is split into have
/// the same entries, as a title looks hits up by the instance's index.
fn table(scene: &Scene) -> Vec<u32> {
    let mut rng = Rng(77);
    let mut of: Vec<usize> = (0..65536).collect();
    fn first(of: &[usize], mut k: usize) -> usize {
        while of[k] != k {
            k = of[k];
        }
        k
    }
    for top in &scene.tops {
        for (node, row) in top.nodes() {
            for (word, _) in &scene.models[row.model].triangles {
                let [a, b] = [node, row.node].map(|n| first(&of, walk::table_index(n, word & LEAF_POINTER)));
                of[a.max(b)] = a.min(b);
            }
        }
    }
    let values: Vec<u32> = (0..65536).map(|_| rng.next()).collect();
    (0..65536).map(|k| values[first(&of, k)]).collect()
}

/// Runs `runs` with the programs (translated: native, options).
fn run(name: &str, scene: &Scene, programs: &[(NativeProgram, Options)], runs: &[Run]) -> Vec<Ran> {
    let dir = std::env::temp_dir().join(format!("macbox-rays-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let mut blob: Vec<u8> = Vec::new();
    let mut script = String::new();
    let mut put = |w: &[u32]| {
        let at = blob.len();
        blob.extend(w.iter().flat_map(|x| x.to_le_bytes()));
        (at, w.len() * 4)
    };
    // What the CPU writes: the headers, the table of hits, zeros, the rays.
    let mut input = vec![0u32; 0x4000 * 7];
    let (hits, zeros) = (0x1_0000, 0x6_0000);
    input[hits / 4..hits / 4 + 65536].copy_from_slice(&table(scene));
    let most = runs.iter().map(|r| r.rays.len()).max().expect("a run");
    let mut sets: Vec<(*const Ray, u64)> = Vec::new();
    for (n, r) in runs.iter().enumerate() {
        assert!(n < 1024 && r.rays.len().is_multiple_of(32));
        let known = sets.iter().find(|s| s.0 == r.rays.as_ptr()).map(|s| s.1);
        let rays = known.unwrap_or_else(|| {
            let at = INPUT + 4 * input.len() as u64;
            for (k, x) in r.rays.iter().enumerate() {
                input.extend(x.origin.map(f32::to_bits));
                input.push(x.far.to_bits());
                input.extend(x.dir.map(f32::to_bits));
                input.push(k as u32);
            }
            sets.push((r.rays.as_ptr(), at));
            at
        });
        let [a, b] = r.tops.map(|t| &scene.tops[t]);
        let two = |x: u64| [x as u32, (x >> 32) as u32];
        let h = [
            two(a.base >> 3),
            two(rays),
            two(OUTPUT),
            [a.root, r.flags],
            two(b.base >> 3),
            [b.root, r.walks],
            two(INPUT + hits as u64),
            two(INPUT + zeros as u64),
        ];
        input[16 * n..16 * n + 16].copy_from_slice(&h.concat());
    }
    let pages = page_table(&[
        (INPUT, input.len() * 4, VIEWS[0]),
        (OUTPUT, most * 32, VIEWS[1]),
        (TREES, scene.words.len() * 4, VIEWS[2]),
    ]);
    let mut buffers = 0;
    let mut buffer = |script: &mut String, bytes: usize, (at, len): (usize, usize)| {
        writeln!(script, "buffer {} {at} {len}", bytes.max(len)).unwrap();
        buffers += 1;
        buffers - 1
    };
    let data = [put(&input), (0, 0), put(&scene.words)];
    let copies = [data[0].1, most * 32, data[2].1];
    let memory: Vec<usize> = (0..3).map(|k| buffer(&mut script, copies[k], data[k])).collect();
    let nulls = buffer(&mut script, 0x1_0000, (0, 0));
    let pages = buffer(&mut script, 0, put(&pages));
    let bitmap = buffer(&mut script, 1 << 20, (0, 0));
    for m in &scene.models {
        let corners: Vec<u32> = m.triangles.iter().flat_map(|t| t.1).flatten().map(f32::to_bits).collect();
        let (at, _) = put(&corners);
        writeln!(script, "blas {at} {}", m.triangles.len()).unwrap();
    }
    for t in &scene.tops {
        let mut w = Vec::new();
        for r in &t.rows {
            w.extend([r.model as u32, u32::from(r.mask)]);
            w.extend((0..4).flat_map(|c| r.to_world.map(|row| row[c].to_bits())));
        }
        let (at, _) = put(&w);
        writeln!(script, "tlas {at} {}", t.rows.len()).unwrap();
    }
    let mut arguments = Vec::new();
    for (n, (native, options)) in programs.iter().enumerate() {
        let sh = translate(native, *options);
        let dwords = sh.user_data_dwords();
        let param = |kind, space| root::Param { kind, register: 0, space, visibility: root::Visibility::All };
        let layout = root::RootLayout {
            params: vec![
                param(root::ParamKind::Constants { dwords }, USER_DATA_SPACE),
                param(root::ParamKind::Srv, MEMORY_SPACE),
                param(root::ParamKind::Uav, MEMORY_SPACE),
            ],
            samplers: Vec::new(),
            flags: root::RootLayout::flags_for(true),
        };
        assert!(sh.memory && sh.memory_writes && !sh.view_marks && dwords % 2 == 0);
        let dxil = root::with_root_signature(&sh.dxil, &layout.serialize()).expect("a container");
        let path = dir.join(format!("{n}.dxil"));
        std::fs::write(&path, dxil).expect("a container's file");
        let bounds = if std::env::var_os("RAYS_BOUNDS").is_some() { " bounds" } else { "" };
        writeln!(script, "pipeline {} 32{bounds}", path.display()).unwrap();
        arguments.push(sh.user_data.clone());
    }
    let mut heaps = Vec::new();
    for (n, r) in runs.iter().enumerate() {
        let heap = heaps.iter().find(|h: &&(_, usize)| h.0 == (r.known, r.data)).map(|h| h.1).unwrap_or_else(|| {
            let mut data = scene.ray_data(r.known);
            if r.data == Data::Invalid {
                (0..r.known.len()).for_each(|k| data[(AT_TOPS as usize + TOP_BYTES as usize * k) / 4 + 2] = 0);
            }
            let rays = put(&data);
            let rays = buffer(&mut script, 0, rays);
            let heap = buffer(&mut script, HEAP_VIEWS as usize * 24, (0, 0));
            let mut entry = |slot: u32, kind: &str, of: usize, bytes: usize| {
                let at = slot as usize * 24;
                writeln!(script, "address {heap} {at} {kind} {of} 0").unwrap();
                writeln!(script, "size {heap} {} {bytes}", at + 16).unwrap();
            };
            for k in 0..3 {
                entry(VIEWS[k], "b", memory[k], copies[k]);
                entry(VIEWS[k] + 1, "b", memory[k], copies[k]);
            }
            for k in [0, NULLS] {
                entry(k, "b", nulls, 0);
                entry(k + 1, "b", nulls, 0);
            }
            if r.data != Data::Empty {
                entry(RAY_DATA, "b", rays, 4 * data.len());
            }
            for (k, &t) in r.known.iter().enumerate() {
                entry(RAY_FIRST + k as u32, "s", t, 0);
            }
            heaps.push(((r.known, r.data), heap));
            heap
        });
        let header = INPUT + 64 * n as u64;
        let of = &arguments[r.program];
        let mut ud = vec![0u32; of.iter().map(|u| u.index + 1).max().unwrap_or(0).next_multiple_of(4) as usize];
        for u in of.iter().filter(|u| u.root == RootType::Constants) {
            ud[u.index as usize] = (header >> (32 * u.dword)) as u32;
        }
        let args = put(&ud);
        let args = buffer(&mut script, args.1 + 16, args);
        for (k, b) in [pages, bitmap].into_iter().enumerate() {
            writeln!(script, "address {args} {} b {b} 0", 4 * ud.len() + 8 * k).unwrap();
        }
        writeln!(
            script,
            "run {} {heap} {args} {} {} {} {} {}",
            r.program,
            4 * ud.len() + 16,
            r.rays.len() / 32,
            r.times,
            memory[1],
            dir.join(format!("out{n}")).display()
        )
        .unwrap();
    }
    std::fs::write(dir.join("script"), &script).expect("the script");
    std::fs::write(dir.join("blob"), &blob).expect("the blob");
    let harness = dir.join("harness");
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/src/emit/rays_tests/harness.sh");
    assert!(Command::new("sh").arg(source).arg(&harness).status().expect("sh").success(), "the harness does not build");
    let said = Command::new(&harness)
        .arg(converter().expect("a converter (MACBOX_MSC_LIB)"))
        .args([dir.join("script"), dir.join("blob")])
        .output()
        .expect("the harness");
    let text = String::from_utf8_lossy(&said.stdout).into_owned();
    assert!(text.ends_with("DONE\n"), "{name}: {text}{}", String::from_utf8_lossy(&said.stderr));
    let mut times = text.lines().filter_map(|l| l.strip_prefix("ran "));
    let ran = runs
        .iter()
        .enumerate()
        .map(|(n, r)| {
            let bytes = std::fs::read(dir.join(format!("out{n}"))).expect("results");
            let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            Ran {
                out: words.chunks_exact(8).take(r.rays.len()).map(|o| o.try_into().unwrap()).collect(),
                ms: times.next().expect("times").split(' ').map(|x| x.parse().unwrap()).collect(),
            }
        })
        .collect();
    std::fs::remove_dir_all(&dir).expect("the folder goes");
    ran
}

/// A sheet of quads at `at` with sides `u` and `v`, each corner moved.
fn sheet(at: V3, u: V3, v: V3, n: [usize; 2], mut bump: impl FnMut(V3) -> V3) -> Vec<[V3; 4]> {
    let p = |i: usize, j: usize| add(add(at, u, i as f32 / n[0] as f32), v, j as f32 / n[1] as f32);
    let w = n[0] + 1;
    let grid: Vec<V3> = (0..w * (n[1] + 1)).map(|k| bump(p(k % w, k / w))).collect();
    let quad = |i: usize, j: usize| [grid[j * w + i], grid[j * w + i + 1], grid[(j + 1) * w + i], grid[(j + 1) * w + i + 1]];
    (0..n[1]).flat_map(|j| (0..n[0]).map(move |i| (i, j))).map(|(i, j)| quad(i, j)).collect()
}

/// A town of every kind of tree and instance: top level 0, and 1 over about
/// half of it.
fn town(side: f32, count: usize) -> Scene {
    use crate::rays::scene::Halves;
    let mut rng = Rng(0x70_3713);
    let mut s = Scene::new(TREES);
    let pairs = |q: Vec<[V3; 4]>| q.into_iter().map(Leaf::Pair).collect::<Vec<_>>();
    let ground = s.model(&pairs(sheet([-20.0, 0.0, -20.0], [40.0, 0.0, 0.0], [0.0, 0.0, 40.0], [24, 24], |p| {
        [p[0], 0.4 * (p[0] * 0.9).sin() * (p[2] * 0.7).cos(), p[2]]
    })), Halves::Lowest);
    let mut whole = Vec::new();
    for n in 0..6 {
        let (w, h) = (rng.within(3.0, 7.0), rng.within(6.0, 30.0));
        let mut q = Vec::new();
        for (at, u) in [
            ([-w, 0.0, -w], [2.0 * w, 0.0, 0.0]),
            ([w, 0.0, -w], [0.0, 0.0, 2.0 * w]),
            ([w, 0.0, w], [-2.0 * w, 0.0, 0.0]),
            ([-w, 0.0, w], [0.0, 0.0, -2.0 * w]),
        ] {
            q.extend(sheet(at, u, [0.0, h, 0.0], [8, 12], |p| p));
        }
        q.extend(sheet([-w, h, -w], [2.0 * w, 0.0, 0.0], [0.0, 0.0, 2.0 * w], [5, 5], |p| p));
        whole.push(s.model(&pairs(q), [Halves::Lowest, Halves::None, Halves::All][n % 3]));
    }
    // A closed, curved surface with a pointer a triangle.
    let ball = sheet([0.0; 3], [6.2831855, 0.0, 0.0], [0.0, 3.1415927, 0.0], [32, 16], |p| {
        let ((s, c), (t, y)) = (p[0].sin_cos(), p[1].sin_cos());
        [1.5 * t * c, 1.5 - 1.5 * y * (1.0 + 0.2 * (3.0 * p[0]).sin()), 1.5 * t * s]
    });
    whole.push(s.model(&ball.into_iter().map(Leaf::Two).collect::<Vec<_>>(), Halves::Lowest));
    // Leaves in no order, each kind of node.
    let mut litter = |n: usize, r: f32, kinds: u32| -> Vec<Leaf> {
        (0..n)
            .map(|_| {
                let a = add([0.0, r, 0.0], rng.unit(), rng.within(0.1, r));
                let (u, v) = (rng.unit(), rng.unit());
                let size = r * 0.25;
                let (b, c) = (add(a, u, size), add(a, v, size));
                match rng.next() % kinds {
                    0 => Leaf::Pair([a, b, c, add(b, v, size)]),
                    1 => Leaf::First([a, b, c]),
                    2 => Leaf::Second([a, b, c]),
                    _ => Leaf::Two([a, b, c, add(b, v, size)]),
                }
            })
            .collect()
    };
    for (n, r) in [(700, 3.0), (200, 2.0)] {
        whole.push(s.model(&litter(n, r, 4), Halves::Lowest));
    }
    whole.push(s.model(&litter(3, 2.0, 4), Halves::All));
    whole.push(s.model(&litter(4, 2.0, 4), Halves::None));
    // One node: the root is a triangle.
    for k in 0..6 {
        whole.push(s.model(&litter(1, 3.0, if k < 3 { 1 } else { 3 }), Halves::None));
    }
    // Two that instances are split into: with boxes under the root, and
    // with triangles alone.
    let split = [s.model(&litter(60, 3.0, 4), Halves::Lowest), s.model(&litter(2, 3.0, 1), Halves::None)];
    let parts = [4, 2];
    let mut list = Vec::new();
    let mut index = 0;
    let tiles = (side / 40.0) as i32;
    for x in -tiles..tiles {
        for z in -tiles..tiles {
            let at = [x as f32 * 40.0 + 20.0, 0.0, z as f32 * 40.0 + 20.0];
            list.push(Instance { model: ground, to_world: placed(0.0, 0.0, [1.0; 3], at), mask: 0xFF, index, part: Part::Whole });
            index += 1;
        }
    }
    for _ in 0..count {
        let k = rng.next() as usize % (whole.len() + 3);
        let size = rng.within(0.5, 1.6);
        let mirror = if rng.one_in(4) { -1.0 } else { 1.0 };
        let stretch = if rng.one_in(3) { rng.within(0.6, 1.5) } else { 1.0 };
        let lean = if rng.one_in(3) { rng.within(-0.6, 0.6) } else { 0.0 };
        let at = [rng.within(-side, side), rng.within(0.0, 3.0), rng.within(-side, side)];
        let to_world = placed(rng.within(0.0, 6.0), lean, [size * mirror, size * stretch, size], at);
        // Bit 0 for nearly half of them, bit 1 for the rest, bit 7 for all.
        let mask = if rng.one_in(2) { 0x81 } else { 0x82 };
        let mut put = |model, part| list.push(Instance { model, to_world, mask, index, part });
        match k.checked_sub(whole.len()) {
            None => put(whole[k], Part::Whole),
            Some(k) => (0..parts[k % 2]).for_each(|c| put(split[k % 2], Part::Child(c))),
        }
        index += 1;
    }
    s.top(&list, Halves::None);
    list.retain(|i| i.index % 2 == 0 || i.model == ground);
    s.top(&list, Halves::Lowest);
    s
}

/// `n` rays from over the town in any direction, most of them level.
fn rays(n: usize, side: f32, seed: u64) -> Vec<Ray> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| {
            let mut dir = rng.unit();
            if !rng.one_in(3) {
                dir[1] *= 0.2;
            }
            Ray {
                origin: [rng.within(-side, side), rng.within(0.5, 12.0), rng.within(-side, side)],
                far: if rng.one_in(4) { rng.within(1.0, 40.0) } else { 2000.0 },
                dir,
            }
        })
        .collect()
}

/// How the results of a program with a query differ from the plain one's.
#[derive(Debug, Default)]
struct Differs {
    hits: usize,
    lost: usize,
    extra: usize,
    other: usize,
    /// The same triangle at another distance (bits).
    distance: usize,
    /// More than a millimetre apart in distance.
    far: usize,
    /// Of `lost`, `extra` and `other`, those that no edge explains: neither
    /// hit is within 0.1% of one, they are not at one distance, and the ray
    /// does not start on either's triangle.
    unexplained: usize,
    /// The same triangle in the end, but not the same hits on the way.
    sums: usize,
}

/// The place of a hit (triangle and instance pointers) in the ray's way: its
/// distance and least weight.
fn place(scene: &Scene, top: usize, ray: &Ray, triangle: u32, instance: u32) -> Option<(f64, f64)> {
    let r = scene.tops[top].row_of(instance)?;
    let of = &scene.models[r.model].triangles;
    let (_, v) = of.iter().find(|t| t.0 & LEAF_POINTER == triangle)?;
    let (t, w) = meet(r, v, ray.origin, ray.dir)?;
    Some((t, w.into_iter().fold(f64::INFINITY, f64::min)))
}

fn compare(scene: &Scene, top: usize, rays: &[Ray], any: bool, want: &Ran, got: &Ran) -> Differs {
    let mut d = Differs::default();
    for (n, ray) in rays.iter().enumerate() {
        let (w, g) = (&want.out[n], &got.out[n]);
        d.hits += usize::from(w[1] != NONE);
        // The nodes an instance is split into are one to Metal.
        let row = |o: &[u32; 8]| scene.tops[top].row_of(o[2]).map(|r| r.node);
        if any && w[1] != NONE && g[1] != NONE {
            // Any hit will do, if it is one.
            let p = place(scene, top, ray, g[1], g[2]).expect("a triangle of the tree");
            let t = f64::from(f32::from_bits(g[0]));
            assert!((p.0 - t).abs() < 1e-2 * t.max(1.0) && p.1 > -1e-3 && t < f64::from(ray.far), "ray {n}: {p:?}, {t}");
            continue;
        }
        if w[1] == g[1] && row(w) == row(g) {
            d.distance += usize::from(w[0] != g[0]);
            d.sums += usize::from(w[4..6] != g[4..6]);
            continue;
        }
        match (w[1] != NONE, g[1] != NONE) {
            (true, false) => d.lost += 1,
            (false, true) => d.extra += 1,
            _ => d.other += 1,
        }
        let (a, b) = (f32::from_bits(w[0]), f32::from_bits(g[0]));
        d.far += usize::from((a - b).abs() > 1e-3);
        let of = |o: &[u32; 8]| if o[1] == NONE { None } else { place(scene, top, ray, o[1], o[2]) };
        let places = [of(w), of(g)];
        let edge = places.iter().flatten().any(|p| p.1.abs() < 1e-3 || p.0.abs() < 1e-4);
        let level = (a - b).abs() <= 1e-5 * a.abs().max(1.0);
        if !edge && !level {
            d.unexplained += 1;
            if d.unexplained <= 4 {
                println!("    ray {n} {:x?}, with the query {:x?}: {places:?}", &w[..6], &g[..6]);
            }
        }
    }
    d
}

/// Rays from one eye, a tile of 8 by 4 a group.
fn camera(n: usize, side: f32) -> Vec<Ray> {
    let wide = 1usize << (n.ilog2() / 2);
    let high = n / wide;
    (0..n)
        .map(|k| {
            let (tile, at) = (k / 32, k % 32);
            let x = (tile % (wide / 8)) * 8 + at % 8;
            let y = (tile / (wide / 8)) * 4 + at / 8;
            let [u, v] = [(x, wide), (y, high)].map(|(p, of)| (p as f32 + 0.5) / of as f32 * 2.0 - 1.0);
            Ray { origin: [-side, 14.0, -side], far: 2000.0, dir: [0.7 + 0.6 * u, -0.1 - 0.5 * v, 0.7 - 0.6 * u] }
        })
        .collect()
}

struct Case<'a> {
    name: &'static str,
    rays: &'a [Ray],
    tops: [usize; 2],
    flags: u32,
    walks: u32,
    known: &'a [usize],
    data: Data,
    live: bool,
    /// Software answers all of it: the same bits.
    same: bool,
}

#[test]
#[ignore = "this Mac's GPU"]
fn walks_with_queries_find_what_the_walk_finds() {
    let side = 120.0;
    let s = town(side, 1500);
    // More of them for times that mean something (`RAYS=21`).
    let n = 1 << std::env::var("RAYS").map_or(17, |n| n.parse().expect("a power of two"));
    println!("{} models, {} and {} rows, {} KiB of nodes, {n} rays", s.models.len(), s.tops[0].rows.len(), s.tops[1].rows.len(), s.words.len() / 256);
    let r = rays(n, side, 9);
    let eye = camera(n, side);
    let odd = odd_rays(n / 4, side);
    // Rays that end at the distance of their nearest hit.
    let mut ends = r.clone();
    let near = Run { program: 0, rays: &r, tops: [0, 0], flags: EVERY, walks: 1, known: &[], data: Data::Whole, times: 1 };
    let found = run("ends", &s, &[(walk::walk(1, false), settings(HwRays::Off))], &[near]);
    for (x, o) in ends.iter_mut().zip(&found[0].out).filter(|(_, o)| o[1] != NONE) {
        x.far = f32::from_bits(o[0]);
    }
    let base = Case { name: "all taken", rays: &r, tops: [0, 0], flags: EVERY, walks: 1, known: &[0, 1], data: Data::Whole, live: false, same: false };
    let cases = [
        Case { ..base },
        Case { name: "1 in 2 refused", flags: EVERY | refuse(1), ..base },
        Case { name: "7 in 8 refused", flags: EVERY | refuse(7), ..base },
        Case { name: "all refused at the ray's end", rays: &ends, ..base },
        Case { name: "any hit", flags: EVERY | ANY, ..base },
        Case { name: "any hit, 7 in 8 refused", flags: EVERY | ANY | refuse(7), ..base },
        Case { name: "half of the instances", flags: mask(1), ..base },
        Case { name: "the other half, 1 in 2 refused", flags: mask(2) | refuse(1), ..base },
        Case { name: "the ground alone", flags: mask(4), ..base },
        Case { name: "no back faces", flags: EVERY | NO_BACK, ..base },
        Case { name: "no front faces, 1 in 2 refused", flags: EVERY | NO_FRONT | refuse(1), ..base },
        Case { name: "values held", live: true, ..base },
        Case { name: "values held, 7 in 8 refused", live: true, flags: EVERY | refuse(7), ..base },
        Case { name: "the other top level", tops: [1, 1], ..base },
        Case { name: "four walks in turn", tops: [1, 0], walks: 4, ..base },
        Case { name: "four walks, one tree unknown", tops: [1, 0], walks: 4, known: &[1], ..base },
        Case { name: "four walks, the other unknown", tops: [1, 0], walks: 4, known: &[0], ..base },
        Case { name: "from one eye", rays: &eye, ..base },
        Case { name: "from one eye, 1 in 2 refused", rays: &eye, flags: EVERY | refuse(1), ..base },
        Case { name: "from one eye, 7 in 8 refused", rays: &eye, flags: EVERY | refuse(7), ..base },
        Case { name: "not a ray", rays: &odd, same: true, ..base },
        Case { name: "unknown", known: &[], same: true, ..base },
        Case { name: "another known", known: &[1], same: true, ..base },
        Case { name: "being changed", data: Data::Invalid, same: true, ..base },
        Case { name: "no ray data", data: Data::Empty, same: true, ..base },
    ];
    let mut programs = Vec::new();
    for live in [false, true] {
        for (h, m) in [(HwRays::Off, false), (HwRays::First, false), (HwRays::All, false), (HwRays::First, true)] {
            programs.push((walk::walk(1, live), Options { hw_rays_mask: m, ..settings(h) }));
        }
    }
    let mut runs = Vec::new();
    for c in &cases {
        for p in 0..4 {
            let program = p + if c.live { 4 } else { 0 };
            runs.push(Run { program, rays: c.rays, tops: c.tops, flags: c.flags, walks: c.walks, known: c.known, data: c.data, times: 5 });
        }
    }
    let ran = run("cases", &s, &programs, &runs);
    let mut wrong = Vec::new();
    for (c, four) in cases.iter().zip(ran.chunks(4)) {
        println!("{}", c.name);
        for (g, what) in four.iter().zip(["off", "first", "all", "masks"]) {
            // The last walk's tree.
            let top = c.tops[(c.walks as usize - 1) % 2];
            let d = compare(&s, top, c.rays, c.flags & ANY != 0, &four[0], g);
            let steps: u64 = g.out.iter().map(|o| u64::from(o[3])).sum();
            let ms = g.ms.iter().copied().fold(f64::INFINITY, f64::min);
            println!("  {what:<5} {ms:.3} ms, {:.1} steps, {d:?}", steps as f64 / c.rays.len() as f64);
            let bits = c.same && four[0].out.iter().zip(&g.out).any(|(a, b)| (&a[..3], &a[4..]) != (&b[..3], &b[4..]));
            if bits || d.unexplained > 0 || d.distance > 0 || d.far * 20_000 > c.rays.len() {
                wrong.push(format!("{} ({what}): {d:?}", c.name));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Rays no walk should lose the GPU over: no numbers, zeros, infinities.
fn odd_rays(n: usize, side: f32) -> Vec<Ray> {
    let mut r = rays(n, side, 5);
    for (k, x) in r.iter_mut().enumerate() {
        let of = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0][k / 3 % 4];
        match k / 12 % 4 {
            0 => x.dir[k % 3] = if of == 0.0 { f32::NAN } else { of },
            1 => x.origin[k % 3] = if of == 0.0 { f32::NAN } else { of },
            2 => x.dir = [0.0; 3],
            _ => x.far = if of > 0.0 { f32::NAN } else { of },
        }
    }
    r
}
