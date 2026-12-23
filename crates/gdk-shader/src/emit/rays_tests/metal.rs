//! Programs with ray queries run on this Mac's GPU against the same programs
//! without: `cargo test --release -p gdk-shader --lib rays_tests::metal --
//! --ignored --nocapture`. The trees and the ray data are written from the
//! CPU (`crate::rays::scene`) and the Metal structures are built by a
//! program of its own (`harness.sh`), not by the bridge: neither Wine nor
//! the bridge is part of these tests. The converter is `MACBOX_MSC_LIB`'s,
//! or that of the Wine under `target`.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use super::*;
use crate::rays::scene::{Instance, Leaf, Part, Rng, Scene, V3, add, apply, meet, placed};
use crate::rays::{AT_HELD, AT_TOPS, HELD, LEAF_POINTER, RAY_DATA, RAY_FIRST, SCORES, TOP_BYTES, TRIED, TRIED_MORE};

#[cfg(test)]
mod speed;

const NONE: u32 = u32::MAX;
/// Title addresses: what the CPU writes, the results, the trees.
const INPUT: u64 = 0x12_3450_0000;
const OUTPUT: u64 = 0x13_0000_0000;
const TREES: u64 = 0x14_0000_0000;
/// Heap slots of their views, in pairs (a read-only and a writable one).
const VIEWS: [u32; 3] = [4, 6, 8];
const NULLS: u32 = 2;
/// Bytes behind the results that nothing writes to ([`Data::Other`]).
const BEHIND: usize = 1 << 16;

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
    /// The host holds every program back, but for the groups that keep
    /// trying, or one in 8.
    Tried,
    TriedMore,
    /// All of it.
    Held,
    /// Every entry is being changed: no root pointer.
    Invalid,
    /// The view of it is empty.
    Empty,
    /// The slot names something else: memory behind the results, which
    /// looks like one entry in use, but has no [`MARK`](crate::rays::MARK).
    Other,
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
    /// Hits are looked up in the second table ([`meshes`]).
    by_mesh: bool,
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

/// The bits of a [`meshes`] entry a hit must have, for: whole instances but
/// the ground refused, 1 in 2 or 7 in 8 of them; the loose triangles alone,
/// 7 in 8 of each instance's.
const MESHES_HALF: u32 = 1;
const MESHES_MOST: u32 = 7;
const LEAVES_MOST: u32 = 7 << 3;
/// 1 in 4 or in 8 of any triangles.
const FEW: u32 = 1 << 6;
const FEWER: u32 = 1 << 7;

/// The second table of hits, by instance (`walk::by_mesh`).
fn meshes(scene: &Scene) -> Vec<u32> {
    let (mut rng, mut other) = (Rng(78), Rng(81));
    let mut of = vec![0; 65536];
    for (node, row) in scene.tops[0].nodes() {
        let whole = if row.mask == 0xFF { 7 } else { rng.next() & 7 };
        for k in 0..32 {
            let each = if row.model >= LOOSE { rng.next() & 7 } else { 7 };
            // 3 in 4 have bit 6, 7 in 8 bit 7, of any triangle's.
            let some = u32::from(!other.one_in(4)) << 6 | u32::from(!other.one_in(8)) << 7;
            of[walk::mesh_index(node, k)] = whole | each << 3 | some;
        }
    }
    of
}

/// A program translated, and its container with the root signature the host
/// gives it.
fn container(native: &NativeProgram, options: Options) -> (HostShader, Vec<u8>) {
    let sh = translate(native, options);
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
    assert!(sh.memory && sh.memory_writes && !sh.view_marks && dwords.is_multiple_of(2));
    let dxil = root::with_root_signature(&sh.dxil, &layout.serialize()).expect("a container");
    (sh, dxil)
}

/// What the harness says to `script`.
fn harness(name: &str, dir: &std::path::Path, script: &str, blob: &[u8]) -> String {
    std::fs::write(dir.join("script"), script).expect("the script");
    std::fs::write(dir.join("blob"), blob).expect("the blob");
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
    text
}

/// Runs `runs` with the programs (translated: native, options).
fn run(name: &str, scene: &Scene, programs: &[(NativeProgram, Options)], runs: &[Run]) -> Vec<Ran> {
    run_with(name, scene, programs, runs, |_, dxil| dxil)
}

/// [`run`] with program `n`'s container put through `instead`.
fn run_with(
    name: &str,
    scene: &Scene,
    programs: &[(NativeProgram, Options)],
    runs: &[Run],
    instead: impl Fn(usize, Vec<u8>) -> Vec<u8>,
) -> Vec<Ran> {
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
    let mut input = vec![0u32; 0x4000 * 11];
    let (hits, zeros, second) = (0x1_0000, 0x6_0000, 0x7_0000);
    input[second / 4..second / 4 + 65536].copy_from_slice(&meshes(scene));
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
            two(INPUT + if r.by_mesh { second } else { hits } as u64),
            two(INPUT + zeros as u64),
        ];
        input[16 * n..16 * n + 16].copy_from_slice(&h.concat());
    }
    let pages = page_table(&[
        (INPUT, input.len() * 4, VIEWS[0]),
        (OUTPUT, most * 32 + BEHIND, VIEWS[1]),
        (TREES, scene.words.len() * 4, VIEWS[2]),
    ]);
    let mut buffers = 0;
    let mut buffer = |script: &mut String, bytes: usize, (at, len): (usize, usize)| {
        writeln!(script, "buffer {} {at} {len}", bytes.max(len)).unwrap();
        buffers += 1;
        buffers - 1
    };
    let data = [put(&input), (0, 0), put(&scene.words)];
    let copies = [data[0].1, most * 32 + BEHIND, data[2].1];
    let memory: Vec<usize> = (0..3).map(|k| buffer(&mut script, copies[k], data[k])).collect();
    let nulls = buffer(&mut script, 0x1_0000, (0, 0));
    let pages = buffer(&mut script, 0, put(&pages));
    let bitmap = buffer(&mut script, 1 << 20, (0, 0));
    for m in &scene.models {
        let corners: Vec<u32> = m.triangles.iter().flat_map(|t| t.1).flatten().map(f32::to_bits).collect();
        let (at, _) = put(&corners);
        writeln!(script, "blas {at} {}", m.triangles.len()).unwrap();
    }
    for t in scene.tops.iter().filter(|t| !t.rows.is_empty()) {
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
        let (sh, dxil) = container(native, *options);
        let dxil = instead(n, dxil);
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
            let held = match r.data {
                Data::Held => HELD,
                Data::Tried => TRIED,
                Data::TriedMore => TRIED_MORE,
                _ => 0,
            };
            data[AT_HELD as usize / 4..][..SCORES as usize].fill(held);
            let rays = put(&data);
            let rays = buffer(&mut script, 0, rays);
            let heap = buffer(&mut script, HEAP_VIEWS as usize * 24, (0, 0));
            let mut entry = |slot: u32, kind: &str, of: usize, add: usize, bytes: usize| {
                let at = slot as usize * 24;
                writeln!(script, "address {heap} {at} {kind} {of} {add}").unwrap();
                writeln!(script, "size {heap} {} {bytes}", at + 16).unwrap();
            };
            for k in 0..3 {
                entry(VIEWS[k], "b", memory[k], 0, copies[k]);
                entry(VIEWS[k] + 1, "b", memory[k], 0, copies[k]);
            }
            for k in [0, NULLS] {
                entry(k, "b", nulls, 0, 0);
                entry(k + 1, "b", nulls, 0, 0);
            }
            if matches!(r.data, Data::Whole | Data::Held | Data::Tried | Data::TriedMore | Data::Invalid) {
                entry(RAY_DATA, "b", rays, 0, 4 * data.len());
            } else if r.data == Data::Other {
                entry(RAY_DATA, "b", memory[1], most * 32, BEHIND);
            }
            for (k, &t) in r.known.iter().enumerate() {
                entry(RAY_FIRST + k as u32, "s", t, 0, 0);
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
        // Dword 0 behind the results.
        let behind = if r.data == Data::Other { format!(" {} 1", most * 32) } else { String::new() };
        writeln!(
            script,
            "run {} {heap} {args} {} {} {} {} {}{behind}",
            r.program,
            4 * ud.len() + 16,
            r.rays.len() / 32,
            r.times,
            memory[1],
            dir.join(format!("out{n}")).display()
        )
        .unwrap();
    }
    let text = harness(name, &dir, &script, &blob);
    let mut times = text.lines().filter_map(|l| l.strip_prefix("ran "));
    let ran = runs
        .iter()
        .enumerate()
        .map(|(n, r)| {
            let bytes = std::fs::read(dir.join(format!("out{n}"))).expect("results");
            let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
            let (rest, behind) = words[r.rays.len() * 8..].split_at((most - r.rays.len()) * 8);
            let kept = rest.iter().chain(&behind[1..]).all(|&w| w == 0) && behind[0] == u32::from(r.data == Data::Other);
            assert!(kept, "{name}, run {n}: written behind the results");
            Ran {
                out: words.as_chunks::<8>().0.iter().take(r.rays.len()).copied().collect(),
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

/// Which instances are split into nodes for parts of them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    None,
    Some,
    /// All, into two triangle nodes.
    Leaves,
}

/// The first model of a town whose triangles lie loose.
const LOOSE: usize = 8;

/// A town of every kind of tree and instance: top level 0, and 1 over about
/// half of it.
fn town(side: f32, count: usize, split: Split) -> Scene {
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
    let ball = sheet([0.0; 3], [2.0 * PI, 0.0, 0.0], [0.0, PI, 0.0], [32, 16], |p| {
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
    let parted = [s.model(&litter(60, 3.0, 4), Halves::Lowest), s.model(&litter(2, 3.0, 1), Halves::None)];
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
        let k = match split {
            Split::None => rng.next() as usize % whole.len(),
            Split::Some => rng.next() as usize % (whole.len() + 3),
            Split::Leaves => whole.len() + 1,
        };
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
            Some(k) => (0..parts[k % 2]).for_each(|c| put(parted[k % 2], Part::Child(c))),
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
    /// Hits at a distance where the ray is more than 5 cm away from all of
    /// the triangle (from its bounds).
    astray: usize,
    /// Other hits on the way.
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

/// Whether the ray runs within 0.1% of some triangle's edge, or starts or
/// ends on one.
fn grazes(scene: &Scene, top: usize, ray: &Ray) -> bool {
    scene.tops[top].rows.iter().any(|r| {
        let of = &scene.models[r.model].triangles;
        // The model's middle and how far it reaches, in the world.
        let points = || of.iter().flat_map(|t| t.1).map(|p| apply(&r.to_world, p, 1.0));
        let middle = points().fold([0.0; 3], |a, p| add(a, p, 1.0 / (3 * of.len()) as f32));
        let from = |p: V3, q: V3| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>();
        let reach = points().map(|p| from(p, middle)).fold(0.0, f32::max);
        let along = (0..3).map(|k| (middle[k] - ray.origin[k]) * ray.dir[k]).sum::<f32>() / from(ray.dir, [0.0; 3]);
        if from(add(ray.origin, ray.dir, along), middle) > 1.01 * reach {
            return false;
        }
        of.iter().filter_map(|t| meet(r, &t.1, ray.origin, ray.dir)).any(|(t, w)| {
            let least = w.into_iter().fold(f64::INFINITY, f64::min);
            let far = f64::from(ray.far);
            least > -1e-3 && t > -1e-4 && t < far + 1e-3 && (least < 1e-3 || t < 1e-4 || t > far - 1e-3)
        })
    })
}

/// The distance of the nearest triangle, of all of them.
fn nearest(scene: &Scene, top: usize, ray: &Ray) -> Option<f64> {
    let rows = scene.tops[top].rows.iter();
    let all = rows.flat_map(|r| scene.models[r.model].triangles.iter().map(move |t| (r, t)));
    all.filter_map(|(r, t)| meet(r, &t.1, ray.origin, ray.dir))
        .filter(|(t, w)| w.iter().all(|&w| w >= 0.0) && *t >= 0.0 && *t < f64::from(ray.far))
        .map(|(t, _)| t)
        .min_by(f64::total_cmp)
}

fn compare(scene: &Scene, c: &Case, want: &Ran, got: &Ran) -> Differs {
    let any = c.flags & ANY != 0;
    let mut d = Differs::default();
    for (n, ray) in c.rays.iter().enumerate() {
        let top = c.last_top(n);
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
        d.sums += usize::from(w[4..6] != g[4..6]);
        if c.flags & EXTENT_STAYS == 0 && g[1] != NONE {
            let row = scene.tops[top].row_of(g[2]).expect("an instance of the top level");
            let of = &scene.models[row.model].triangles;
            let v = of.iter().find(|t| t.0 & LEAF_POINTER == g[1]).expect("a triangle of it").1;
            let p = apply(&row.to_node, add(ray.origin, ray.dir, f32::from_bits(g[0])), 1.0);
            let off = |k: usize| {
                let of = v.map(|v| v[k]);
                let (a, b) = (of.into_iter().fold(f32::MAX, f32::min), of.into_iter().fold(f32::MIN, f32::max));
                p[k] < a - 0.05 || p[k] > b + 0.05
            };
            d.astray += usize::from((0..3).any(off));
        }
        if let Some(r) = scene.tops[top].row_of(g[2]).filter(|r| r.root & 7 < 4) {
            assert_eq!(g[1] & !7, r.root & !7, "ray {n}: a triangle not of that part");
        }
        if w[1] == g[1] && row(w) == row(g) {
            // The first loop walked as the second did.
            assert_eq!(w[6..], g[6..], "ray {n}: the first of two walks");
            d.distance += usize::from(w[0] != g[0]);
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

/// Layers over each other, `n` of them, that a ray down through them meets
/// all of, in an instance with mask 1; and one far below with every mask.
fn layers(n: usize) -> Scene {
    use crate::rays::scene::Halves;
    let mut s = Scene::new(TREES);
    let leaves: Vec<Leaf> = (0..n)
        .map(|k| {
            let y = -0.01 * k as f32;
            Leaf::First([[-9.0, y, -9.0], [9.0, y, -9.0], [0.0, y, 12.0]])
        })
        .collect();
    let models = [s.model(&leaves, Halves::Lowest), s.model(&leaves[..5], Halves::Lowest)];
    let list = [(0, 1, 0.0), (1, 0xFF, -200.0)].map(|(k, mask, y)| Instance {
        model: models[k],
        to_world: placed(0.0, 0.0, [1.0; 3], [0.0, y, 0.0]),
        mask,
        index: k as u16,
        part: Part::Whole,
    });
    // Its root has the other box type than the towns'.
    s.top(&list, Halves::All);
    assert_eq!(s.tops[0].root & 7, 4);
    s
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Same {
    /// But for rays along an edge, or that start on a triangle.
    Hits,
    /// And the same hits on the way, the extent staying as it is.
    Ways,
    /// The rays are aimed at edges, to a bit: Metal itself finds neither
    /// triangle for 1 in 500 of them; or they end on triangles, to 8 bits.
    /// No more than 1 in 100 lost.
    Edges,
    /// The rays run along the triangles, where any test finds what it will:
    /// what is found is where the triangle is.
    Near,
    /// Software answers all of it: every bit and as many steps.
    Bits,
}

#[derive(Clone, Copy)]
enum Kind {
    Plain,
    /// With 96 dwords held through the walk.
    Live,
    /// The walk twice, each a loop of its own.
    Two,
    /// None of the translator's other options.
    Bare,
    /// A walk that goes on in a second loop after 6 or 9 steps.
    Parted,
    PartedLater,
    /// One that goes on after a step in a loop with a mask of its own, 1 or
    /// a constant.
    OtherMask,
    /// A ray's mask of 2, held with a bit more that no instance has: the
    /// query is not given it, and the program refuses them itself.
    NotProven,
    /// No register is left to choose a copy of the loop by.
    Full,
}

/// The loop's mask test with a constant for the ray's mask:
/// `v_and_b32 v44, <by>, v54` and `v_cmp_ne_u32 vcc_lo, 0, v44`.
const fn masked(by: u32) -> [u32; 8] {
    let [.., save, branch] = walk::MASK_TEST;
    [0xBF80_0000, 0xBF80_0000, 0x3658_6CFF, by, 0x7D8A_5880, 0xBF80_0000, save, branch]
}
const ONE: [u32; 8] = masked(1 << 24);
const UNPROVEN: [u32; 8] = masked(2 << 24 | 1 << 23);

#[derive(Clone, Copy)]
struct Case<'a> {
    name: &'static str,
    rays: &'a [Ray],
    tops: [usize; 2],
    flags: u32,
    walks: u32,
    known: &'a [usize],
    data: Data,
    program: Kind,
    same: Same,
}

impl<'a> Case<'a> {
    fn of(rays: &'a [Ray], known: &'a [usize]) -> Self {
        Case { name: "all taken", rays, tops: [0, 0], flags: EVERY, walks: 1, known, data: Data::Whole, program: Kind::Plain, same: Same::Hits }
    }

    /// The top level of ray `n`'s last walk: odd ones start with the second,
    /// and each walk but a loop's last changes over.
    fn last_top(&self, n: usize) -> usize {
        let loops = if matches!(self.program, Kind::Two) { 2 } else { 1 };
        self.tops[(n + loops * (self.walks as usize - 1)) % 2]
    }
}

/// Runs `cases` without queries and with, and says what differs. The steps a
/// ray takes: without, with the nearest hit asked for, and with all of them.
fn check(name: &str, s: &Scene, cases: &[Case]) -> HashMap<&'static str, [f64; 3]> {
    let rows: Vec<usize> = s.tops.iter().map(|t| t.rows.len()).collect();
    println!("{name}: {} models, {rows:?} rows, {} KiB of nodes", s.models.len(), s.words.len() / 256);
    let mut programs = Vec::new();
    for kind in [Kind::Plain, Kind::Live, Kind::Two, Kind::Bare, Kind::Parted, Kind::PartedLater, Kind::OtherMask, Kind::NotProven, Kind::Full] {
        for (h, m) in [(HwRays::Off, false), (HwRays::First, false), (HwRays::All, false), (HwRays::First, true), (HwRays::Auto, false)] {
            let (native, mut options) = match kind {
                Kind::Plain => (walk::walk(1, false), settings(h)),
                Kind::Live => (walk::walk(1, true), settings(h)),
                Kind::Two => (walk::walk(2, false), settings(h)),
                Kind::Bare => (walk::walk(1, false), Options { hw_rays: h, ..Options::default() }),
                Kind::Parted => (walk::parted(6), settings(h)),
                Kind::PartedLater => (walk::parted(9), settings(h)),
                Kind::OtherMask => (walk::with(&walk::parted(1), 1, &walk::MASK_TEST, &ONE), settings(h)),
                Kind::NotProven => (walk::with(&walk::walk(1, false), 0, &walk::MASK_TEST, &UNPROVEN), settings(h)),
                Kind::Full => (walk::no_register_left(&walk::walk(1, false)), settings(h)),
            };
            options.hw_rays_mask = m;
            programs.push((native, options));
        }
    }
    let mut runs = Vec::new();
    for c in cases {
        for p in 0..5 {
            let program = p + 5 * c.program as usize;
            runs.push(Run { program, rays: c.rays, tops: c.tops, flags: c.flags, walks: c.walks, known: c.known, data: c.data, times: 5, by_mesh: false });
        }
    }
    let ran = run(name, s, &programs, &runs);
    let mut wrong = Vec::new();
    for (c, five) in cases.iter().zip(ran.chunks(5)) {
        println!("{}", c.name);
        for (g, what) in five.iter().zip(["off", "first", "all", "masks", "auto"]) {
            let d = compare(s, c, &five[0], g);
            let steps: u64 = g.out.iter().map(|o| u64::from(o[3])).sum();
            let ms = g.ms.iter().copied().fold(f64::INFINITY, f64::min);
            println!("  {what:<5} {ms:.3} ms, {:.1} steps, {d:?}", steps as f64 / c.rays.len() as f64);
            let same = match c.same {
                Same::Hits | Same::Near => true,
                Same::Edges => d.lost * 100 <= c.rays.len(),
                Same::Ways => {
                    let both = five[0].out.iter().zip(&g.out).zip(c.rays);
                    // A few tell, and each is looked for in all triangles.
                    let other = both.filter(|((a, b), ray)| a[4..6] != b[4..6] && !grazes(s, c.tops[0], ray)).take(20).count();
                    println!("        {other} rays with other hits on the way that no edge explains");
                    other == 0
                }
                Same::Bits => five[0].out.iter().zip(&g.out).all(|(a, b)| a == b),
            };
            if c.same == Same::Near && d.astray == 0 {
                continue;
            }
            if !same || d.astray > 0 || d.unexplained > 0 || d.distance > 0 || c.same != Same::Edges && d.far * 20_000 > c.rays.len() {
                wrong.push(format!("{} ({what}): {d:?}", c.name));
            }
        }
    }
    assert!(wrong.is_empty(), "{name}: {wrong:#?}");
    let steps = |g: &Ran| g.out.iter().map(|o| f64::from(o[3])).sum::<f64>() / g.out.len() as f64;
    cases.iter().zip(ran.chunks(5)).map(|(c, five)| (c.name, [0, 1, 2].map(|k| steps(&five[k])))).collect()
}

/// How many rays: more of them for times that mean something (`RAYS=21`).
fn count() -> usize {
    1 << std::env::var("RAYS").map_or(17, |n| n.parse().expect("a power of two"))
}

#[test]
#[ignore = "this Mac's GPU"]
fn walks_with_queries_find_what_the_walk_finds() {
    let (side, n) = (120.0, count());
    let s = town(side, 1500, Split::Some);
    let r = rays(n, side, 9);
    let eye = camera(n, side);
    let odd = odd_rays(n / 4, side);
    let any_length = lengths(&r);
    // Rays that end at the distance of their nearest hit.
    let mut ends = r.clone();
    let near = Run { program: 0, rays: &r, tops: [0, 0], flags: EVERY, walks: 1, known: &[], data: Data::Whole, times: 1, by_mesh: false };
    let found = run("ends", &s, &[(walk::walk(1, false), settings(HwRays::Off))], &[near]);
    for (x, o) in ends.iter_mut().zip(&found[0].out).filter(|(_, o)| o[1] != NONE) {
        x.far = f32::from_bits(o[0]);
    }
    // The walk itself, against every triangle.
    for (ray, o) in r.iter().zip(&found[0].out).take(300) {
        let (t, want) = (f64::from(f32::from_bits(o[0])), nearest(&s, 0, ray));
        let same = want.map_or(o[1] == NONE, |w| o[1] != NONE && (w - t).abs() < 1e-4 * w.max(1.0));
        assert!(same || grazes(&s, 0, ray), "{want:?}, and the walk {o:x?} at {t}");
    }
    let base = Case::of(&r, &[0, 1]);
    // Rays at the edges of the ground's triangles.
    let mut rng = Rng(31);
    let ground: Vec<_> = s.tops[0].rows.iter().filter(|r| r.mask == 0xFF).collect();
    let at_edges: Vec<Ray> = (0..n)
        .map(|k| {
            let row = ground[k % ground.len()];
            let of = &s.models[row.model].triangles;
            let v = of[rng.next() as usize % of.len()].1;
            let side = k % 3;
            let p = add(v[side], add(v[(side + 1) % 3], v[side], -1.0), rng.within(0.0, 1.0));
            let p = apply(&row.to_world, p, 1.0);
            let origin = add(p, [rng.within(-3.0, 3.0), 9.0, rng.within(-3.0, 3.0)], 1.0);
            Ray { origin, far: 2000.0, dir: add(p, origin, -1.0) }
        })
        .collect();
    let steps = check("town", &s, &[
        Case { ..base },
        Case { name: "1 in 2 refused", flags: EVERY | refuse(1), ..base },
        Case { name: "7 in 8 refused", flags: EVERY | refuse(7), ..base },
        Case { name: "all refused at the ray's end", rays: &ends, ..base },
        Case { name: "any hit", flags: EVERY | ANY, ..base },
        Case { name: "any hit, 7 in 8 refused", flags: EVERY | ANY | refuse(7), ..base },
        Case { name: "half of the instances", flags: mask(1), ..base },
        Case { name: "the other half, 1 in 2 refused", flags: mask(2) | refuse(1), ..base },
        Case { name: "the ground alone", flags: mask(4), ..base },
        Case { name: "the mask's top bit", flags: mask(0x80), ..base },
        Case { name: "a mask not proven", program: Kind::NotProven, flags: mask(2), ..base },
        Case { name: "a mask not proven, 1 in 2 refused", program: Kind::NotProven, flags: mask(2) | refuse(1), ..base },
        Case { name: "no back faces", flags: EVERY | NO_BACK, ..base },
        Case { name: "no front faces, 1 in 2 refused", flags: EVERY | NO_FRONT | refuse(1), ..base },
        Case { name: "values held", program: Kind::Live, ..base },
        Case { name: "values held, 7 in 8 refused", program: Kind::Live, flags: EVERY | refuse(7), ..base },
        Case { name: "two walks in a row, 1 in 2 refused", program: Kind::Two, flags: EVERY | refuse(1), ..base },
        Case { name: "no other option, 1 in 2 refused", program: Kind::Bare, flags: EVERY | refuse(1), ..base },
        Case { name: "two walks each, the first's tree unknown", program: Kind::Two, tops: [1, 0], walks: 2, known: &[0], ..base },
        Case { name: "a walk of two loops", program: Kind::Parted, ..base },
        Case { name: "a walk of two loops, 1 in 2 refused", program: Kind::Parted, flags: EVERY | refuse(1), ..base },
        Case { name: "a walk of two loops, the second later", program: Kind::PartedLater, flags: EVERY | refuse(1), ..base },
        Case { name: "a walk of two loops, the first's mask the ground's", program: Kind::OtherMask, flags: mask(4), ..base },
        Case { name: "a walk of two loops, the second's mask alone, 1 in 2 refused", program: Kind::OtherMask, flags: mask(2) | refuse(1), ..base },
        Case { name: "a walk of two loops, unknown", program: Kind::Parted, known: &[1], same: Same::Bits, ..base },
        Case { name: "at edges, the ground alone", rays: &at_edges, flags: mask(4), same: Same::Edges, ..base },
        Case { name: "the other top level", tops: [1, 1], ..base },
        Case { name: "four walks in turn", tops: [1, 0], walks: 4, ..base },
        Case { name: "four walks, one tree unknown", tops: [1, 0], walks: 4, known: &[1], ..base },
        Case { name: "four walks, the other unknown", tops: [1, 0], walks: 4, known: &[0], ..base },
        Case { name: "the last of 16 known", known: &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], ..base },
        Case { name: "from one eye", rays: &eye, ..base },
        Case { name: "from one eye, 1 in 2 refused", rays: &eye, flags: EVERY | refuse(1), ..base },
        Case { name: "from one eye, 7 in 8 refused", rays: &eye, flags: EVERY | refuse(7), ..base },
        Case { name: "any length, along axes", rays: &any_length, ..base },
        Case { name: "any length, along axes, 1 in 2 refused", rays: &any_length, flags: EVERY | refuse(1), ..base },
        Case { name: "not a ray", rays: &odd, same: Same::Bits, ..base },
        Case { name: "unknown", known: &[], same: Same::Bits, ..base },
        Case { name: "another known", known: &[1], same: Same::Bits, ..base },
        Case { name: "being changed", data: Data::Invalid, same: Same::Bits, ..base },
        Case { name: "no ray data", data: Data::Empty, same: Same::Bits, ..base },
        Case { name: "something else in its place", data: Data::Other, same: Same::Bits, ..base },
        Case { name: "no copy of the loop, 1 in 2 refused", program: Kind::Full, flags: EVERY | refuse(1), ..base },
        Case { name: "no copy, no ray data", program: Kind::Full, data: Data::Empty, same: Same::Bits, ..base },
        Case { name: "no copy, something else in its place", program: Kind::Full, data: Data::Other, same: Same::Bits, ..base },
    ]);
    let less = |name, by: f64| {
        let [off, first, _] = steps[name];
        assert!(first < by * off, "{name}: a query answers ({off} steps, {first} with it)");
    };
    less("all taken", 0.3);
    // The query has the ray's mask: with all in it, a third.
    less("the ground alone", 0.15);
    // The second loop starts anew, whatever the first came to.
    less("two walks each, the first's tree unknown", 0.8);
}

/// Two triangle nodes of one bottom level are two Metal instances of all of
/// it: each gives the program its own part, and is refused for that alone.
#[test]
#[ignore = "this Mac's GPU"]
fn instances_split_into_triangles_keep_their_own() {
    let side = 40.0;
    let s = town(side, 1500, Split::Leaves);
    let r = rays(count(), side, 13);
    let base = Case::of(&r, &[0]);
    let steps = check("parts", &s, &[
        Case { ..base },
        Case { name: "1 in 2 refused", flags: EVERY | refuse(1), ..base },
        Case { name: "7 in 8 refused", flags: EVERY | refuse(7), ..base },
        Case { name: "half of the instances, 1 in 2 refused", flags: mask(1) | refuse(1), ..base },
        Case { name: "each counted", flags: EVERY | EXTENT_STAYS, same: Same::Ways, ..base },
    ]);
    // An instance is not handed out for another part's triangle.
    let [off, _, all] = steps["all taken"];
    assert!(all < 0.125 * off, "{all} steps of {off}");
}

/// A walk that takes every hit and leaves its extent as it is meets each
/// triangle once.
#[test]
#[ignore = "this Mac's GPU"]
fn each_triangle_comes_once_where_the_extent_stays() {
    let side = 120.0;
    let s = town(side, 1500, Split::None);
    let r = rays(count(), side, 11);
    let base = Case { same: Same::Ways, ..Case::of(&r, &[0, 1]) };
    check("ways", &s, &[
        Case { name: "all counted", flags: EVERY | EXTENT_STAYS, ..base },
        Case { name: "half of them", flags: EVERY | EXTENT_STAYS | refuse(1), ..base },
        Case { name: "half of the instances", flags: mask(1) | EXTENT_STAYS, ..base },
        Case { name: "the others, by a mask not proven", program: Kind::NotProven, flags: mask(2) | EXTENT_STAYS, ..base },
    ]);
}

/// An instance the program refuses for its mask, with more triangles on the
/// ray than a query is asked for in one test.
#[test]
#[ignore = "this Mac's GPU"]
fn a_long_query_goes_on_in_software() {
    let s = layers(6000);
    let mut rng = Rng(3);
    let r: Vec<Ray> = (0..4096)
        .map(|_| Ray { origin: [rng.within(-2.0, 2.0), 1.0, rng.within(-3.0, 2.0)], far: 1000.0, dir: [rng.within(-0.01, 0.01), -1.0, rng.within(-0.01, 0.01)] })
        .collect();
    let base = Case::of(&r, &[0]);
    check("layers", &s, &[
        Case { ..base },
        Case { name: "1 in 4096 taken", flags: EVERY | refuse(0xFFF), ..base },
        Case { name: "1 in 65536 taken", flags: EVERY | refuse(0xFFFF), ..base },
        Case { name: "the last alone", flags: mask(2), ..base },
        Case { name: "the last alone, by a mask not proven", program: Kind::NotProven, flags: mask(2), ..base },
    ]);
}

/// Triangles that lie on each other, of which the program may take but one,
/// and rays that end just behind them: a nearest hit that is refused there
/// ends nothing.
#[test]
#[ignore = "this Mac's GPU"]
fn triangles_on_each_other_are_all_looked_at() {
    use crate::rays::scene::Halves;
    let mut rng = Rng(51);
    let mut s = Scene::new(TREES);
    let leaves: Vec<Leaf> = (0..300)
        .flat_map(|_| {
            let at = add([0.0; 3], rng.unit(), rng.within(1.0, 8.0));
            let v = [at, add(at, rng.unit(), 2.0), add(at, rng.unit(), 2.0)];
            [Leaf::First(v), Leaf::Second(v), Leaf::First(v)]
        })
        .collect();
    let model = s.model(&leaves, Halves::Lowest);
    let list = [0.0, 40.0].map(|x| Instance { model, to_world: placed(0.0, 0.0, [1.0; 3], [x, 0.0, 0.0]), mask: 0xFF, index: x as u16, part: Part::Whole });
    s.top(&list, Halves::None);
    let mut r = rays(count(), 8.0, 17);
    r.iter_mut().for_each(|x| x.far = 2000.0);
    let near = Run { program: 0, rays: &r, tops: [0, 0], flags: EVERY, walks: 1, known: &[], data: Data::Whole, times: 1, by_mesh: false };
    let found = run("near", &s, &[(walk::walk(1, false), settings(HwRays::Off))], &[near]);
    let mut ends = r.clone();
    for (x, o) in ends.iter_mut().zip(&found[0].out).filter(|(_, o)| o[1] != NONE) {
        x.far = f32::from_bits(o[0] + 8);
    }
    let base = Case::of(&r, &[0]);
    check("coplanar", &s, &[
        Case { name: "1 in 2 refused", flags: EVERY | refuse(1), ..base },
        Case { name: "7 in 8 refused", flags: EVERY | refuse(7), ..base },
        Case { name: "rays to the nearest", rays: &ends, same: Same::Edges, ..base },
        Case { name: "rays to the nearest, 1 in 2 refused", rays: &ends, flags: EVERY | refuse(1), same: Same::Edges, ..base },
    ]);
}

/// A walk of a bottom level alone, after one that ended in an instance of
/// it: it starts anew, though it comes to the root of that instance.
#[test]
#[ignore = "this Mac's GPU"]
fn a_walk_of_a_bottom_level_starts_anew() {
    use crate::rays::scene::Halves;
    let mut rng = Rng(61);
    let mut s = Scene::new(TREES);
    let leaves: Vec<Leaf> = (0..200)
        .map(|_| {
            let at = add([0.0; 3], rng.unit(), rng.within(1.0, 8.0));
            Leaf::First([at, add(at, rng.unit(), 3.0), add(at, rng.unit(), 3.0)])
        })
        .collect();
    let model = s.model(&leaves, Halves::Lowest);
    let list = [0.0, 40.0].map(|x| Instance { model, to_world: placed(0.3, 0.0, [1.0; 3], [x, 0.0, 1.0]), mask: 0xFF, index: x as u16, part: Part::Whole });
    let top = s.top(&list, Halves::None);
    let alone = s.alone(model);
    let r = rays(count(), 8.0, 19);
    let known = [top];
    for flags in [EVERY | ANY, EVERY | ANY | refuse(1), EVERY] {
        // Both walks in one loop, or two loops of them. Where the last is
        // the top level's, any hit will do.
        for loops in [1, 2] {
            let programs = [HwRays::Off, HwRays::First, HwRays::All, HwRays::Auto].map(|h| (walk::walk(loops, false), settings(h)));
            let runs = [0, 1, 2, 3].map(|program| Run { program, rays: &r, tops: [top, alone], flags, walks: 2, known: &known, data: Data::Whole, times: 1, by_mesh: false });
            let ran = run("alone", &s, &programs, &runs);
            for (g, what) in ran[1..].iter().zip(["first", "all", "auto"]) {
                let last = |n: usize, o: &[u32; 8]| ((n + loops as usize) % 2 == 1).then_some([o[0], o[1], o[2]]);
                let wrong = (0..r.len()).filter(|&n| last(n, &ran[0].out[n]) != last(n, &g.out[n])).count();
                assert_eq!(wrong, 0, "{what}, flags {flags:x}, {loops} loops");
            }
        }
    }
}

/// A program that chooses for itself ([`HwRays::Auto`]) asks queries while it
/// takes what they find, stops where it refuses that, but for a few thread
/// groups, and starts again.
#[test]
#[ignore = "this Mac's GPU"]
fn queries_go_on_where_they_pay() {
    let side = 60.0;
    let s = town(side, 300, Split::None);
    let r = rays(1 << 17, side, 23);
    let programs = [HwRays::Off, HwRays::First, HwRays::Auto].map(|h| (walk::walk(1, false), settings(h)));
    let refused = EVERY | refuse(7);
    // The program's runs share its score, as they share the ray data. After
    // each few, how many of 100 rays took the plain walk's steps, of those
    // that take others with a query.
    let runs: Vec<Run> = [(EVERY, 3), (refused, 8), (EVERY, 12), (refused, 8)]
        .into_iter()
        .flat_map(|(flags, times)| {
            [0, 1, 2].map(|program| Run { program, rays: &r, tops: [0, 0], flags, walks: 1, known: &[0], data: Data::Whole, times, by_mesh: false })
        })
        .collect();
    let steps = |x: &Ran, n: usize| x.out[n][3];
    let got: Vec<f64> = run("chosen", &s, &programs, &runs)
        .chunks(3)
        .map(|x| {
            let other: Vec<usize> = (0..r.len()).filter(|&n| steps(&x[0], n) != steps(&x[1], n)).collect();
            let plain = other.iter().filter(|&&n| steps(&x[0], n) == steps(&x[2], n)).count();
            100.0 * plain as f64 / other.len() as f64
        })
        .collect();
    println!("{got:.1?}");
    assert!(got[0] < 1.0, "every walk asks a query: {got:?}");
    assert!((90.0..99.5).contains(&got[1]), "few do, and some: {got:?}");
    assert!(got[2] < 1.0, "all again: {got:?}");
    assert!((90.0..99.5).contains(&got[3]), "and few again: {got:?}");
}

/// A wall 10,000 deep that the program refuses for a mask the query is not
/// told, before what its rays are after: no walk asks a query for all of it,
/// and the program finds out that queries do not pay.
#[test]
#[ignore = "this Mac's GPU"]
fn a_masked_wall_is_left_to_software() {
    let s = layers(10_000);
    let mut rng = Rng(3);
    let r: Vec<Ray> = (0..1 << 15)
        .map(|_| Ray { origin: [rng.within(-2.0, 2.0), 1.0, rng.within(-3.0, 2.0)], far: 1000.0, dir: [rng.within(-0.01, 0.01), -1.0, rng.within(-0.01, 0.01)] })
        .collect();
    let native = walk::with(&walk::walk(1, false), 0, &walk::MASK_TEST, &UNPROVEN);
    let programs = [HwRays::Off, HwRays::First, HwRays::Auto].map(|h| (native.clone(), settings(h)));
    let runs = [(0, 5), (1, 5), (2, 3), (2, 5)].map(|(program, times)| Run {
        program,
        rays: &r,
        tops: [0, 0],
        flags: mask(2),
        walks: 1,
        known: &[0],
        data: Data::Whole,
        times,
        by_mesh: false,
    });
    let ran = run("wall", &s, &programs, &runs);
    let least = |x: &Ran| x.ms.iter().copied().fold(f64::INFINITY, f64::min);
    println!("off, first, auto at first and later: {:.3?} ms", [0, 1, 2, 3].map(|k| least(&ran[k])));
    for x in &ran[1..] {
        assert!(x.out.iter().zip(&ran[0].out).all(|(a, b)| a[..3] == b[..3]), "other hits");
    }
    let plain = ran[3].out.iter().zip(&ran[0].out).filter(|(a, b)| a[3] == b[3]).count();
    assert!(plain * 100 > r.len() * 95, "{plain} of {} walks read their nodes", r.len());
}

/// A program the host holds back takes the plain walk's steps to the plain
/// walk's hits in every thread group, those that keep trying too; one with
/// no register left to choose a copy of its loop by as well.
#[test]
#[ignore = "this Mac's GPU"]
fn a_program_held_back_asks_no_query() {
    let side = 60.0;
    let s = town(side, 300, Split::Some);
    let r = rays(1 << 17, side, 23);
    let full = walk::no_register_left(&walk::walk(1, false));
    let programs: Vec<_> = [walk::walk(1, false), walk::walk(2, false), full]
        .into_iter()
        .flat_map(|native| [HwRays::Off, HwRays::Auto].map(|h| (native.clone(), settings(h))))
        .collect();
    let runs: Vec<Run> = (0..programs.len())
        .flat_map(|program| {
            [Data::Whole, Data::Held, Data::Tried, Data::TriedMore].map(|data| Run { program, rays: &r, tops: [0, 0], flags: EVERY | refuse(1), walks: 1, known: &[0], data, times: 5, by_mesh: false })
        })
        .collect();
    for (n, x) in run("held", &s, &programs, &runs).chunks(8).enumerate() {
        let [off, _, _, _, free, held, tried, more] = x else { unreachable!() };
        assert!(held.out == off.out, "program {n}: held back it is not as without queries");
        assert!(free.out != off.out, "program {n}: it asks queries where it may");
        // The fourth dword is the steps, which a query makes fewer.
        for (tried, one_in) in [(tried, 128), (more, 8)] {
            let asked = tried.out.chunks(32).zip(off.out.chunks(32)).filter(|(a, b)| a != b).count();
            println!("program {n}: {asked} of {} thread groups tried", r.len() / 32);
            let about = r.len() / 32 / one_in;
            assert!((about / 2..about * 2).contains(&asked), "program {n}: {asked} thread groups tried");
        }
        let kind = [Kind::Plain, Kind::Two, Kind::Full][n];
        let case = Case { name: "tried", rays: &r, tops: [0, 0], flags: EVERY | refuse(1), walks: 1, known: &[0], data: Data::Tried, program: kind, same: Same::Hits };
        let d = compare(&s, &case, off, more);
        assert!(d.astray == 0 && d.unexplained == 0 && d.distance == 0, "program {n}: {d:?}");
    }
}

/// Blades the rays run nearly along: a hit there has weights of little but
/// rounding, and a distance made of them may be anything.
#[test]
#[ignore = "this Mac's GPU"]
fn a_blade_is_met_where_it_is() {
    use crate::rays::scene::Halves;
    let mut rng = Rng(41);
    let mut s = Scene::new(TREES);
    // Upright, all with the same plane directions, 1 to 5 long.
    let leaves: Vec<Leaf> = (0..4000)
        .map(|_| {
            let at = [rng.within(-10.0, 10.0), rng.within(-1.0, 1.0), rng.within(-10.0, 10.0)];
            let (long, high) = (rng.within(1.0, 5.0), rng.within(0.1, 1.0));
            Leaf::First([at, add(at, [1.0, 0.0, 0.37], long), add(at, [0.3, 1.0, 0.111], high)])
        })
        .collect();
    let model = s.model(&leaves, Halves::Lowest);
    let one = Instance { model, to_world: placed(0.4, 0.0, [1.0; 3], [3.0, 0.0, 5.0]), mask: 0xFF, index: 0, part: Part::Whole };
    let below = Instance { model, to_world: placed(0.4, 0.0, [1.0; 3], [3.0, -500.0, 5.0]), mask: 0xFF, index: 1, part: Part::Whole };
    s.top(&[one, below], Halves::None);
    let row = &s.tops[0].rows[0];
    let r: Vec<Ray> = (0..count())
        .map(|_| {
            let v = s.models[model].triangles[rng.next() as usize % 4000].1;
            let (a, b) = (rng.within(0.0, 0.5), rng.within(0.0, 0.5));
            let p = add(add(v[0], add(v[1], v[0], -1.0), a), add(v[2], v[0], -1.0), b);
            let off = 10f32.powf(rng.within(-7.5, -3.0));
            let dir = add([1.0, rng.within(-0.2, 0.2), 0.37], rng.unit(), off);
            let from = add(p, dir, -rng.within(5.0, 20.0));
            Ray { origin: apply(&row.to_world, from, 1.0), far: 1000.0, dir: apply(&row.to_world, dir, 0.0) }
        })
        .collect();
    let base = Case { same: Same::Near, ..Case::of(&r, &[0]) };
    check("blades", &s, &[Case { ..base }, Case { name: "1 in 2 refused", flags: EVERY | refuse(1), ..base }]);
}

/// `r` with directions of other lengths, some along an axis or in a plane of
/// two.
fn lengths(r: &[Ray]) -> Vec<Ray> {
    let mut rng = Rng(21);
    let scale = |x: Ray, by: f32| Ray { dir: x.dir.map(|d| d * by), far: x.far / by, ..x };
    r.iter()
        .map(|&x| {
            let mut x = x;
            let k = rng.next() as usize % 9;
            match k {
                0..3 => x.dir[k] = 0.0,
                3..6 => (x.dir[k - 3], x.dir[(k - 2) % 3]) = (0.0, -0.0),
                _ => {}
            }
            if x.dir == [0.0; 3] {
                x.dir[1] = -1.0;
            }
            scale(x, [1.0, 1e-3, 100.0][rng.next() as usize % 3])
        })
        .collect()
}

/// Rays no walk should lose the GPU over: no numbers, zeros, infinities.
fn odd_rays(n: usize, side: f32) -> Vec<Ray> {
    let mut r = rays(n, side, 5);
    for (k, x) in r.iter_mut().enumerate() {
        let of = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0][k / 3 % 4];
        match k / 12 % 4 {
            0 => x.dir[k % 3] = if of == 0.0 { f32::NAN } else { of },
            1 => x.origin[k % 3] = if of == 0.0 { f32::NAN } else { of },
            2 => x.dir = [if of == 0.0 { 1e-40 } else { 0.0 }; 3],
            _ => x.far = if of == 0.0 { -1.0 } else if of > 0.0 { f32::NAN } else { of },
        }
    }
    r
}
