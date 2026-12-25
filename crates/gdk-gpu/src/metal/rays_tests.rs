//! Tests of the acceleration structures built from the title's trees: made-up
//! trees in title memory go through the kernels and Metal's builder, rays of
//! ours through the result, and each closest hit is what a walk of the nodes
//! on the CPU finds: the same triangle pointer, instance and distance.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};

use super::*;
use crate::metal::tests::{Memory, bridge};
use crate::metal::{memory, pages};

#[path = "rays_old_tests.rs"]
mod old;

type V3 = [f64; 3];
/// Rows of a matrix with the offset last.
type M34 = [[f64; 4]; 3];
const NONE: u32 = u32::MAX;
const NO_ROOT: u32 = ROOT_POINTER;
/// The vertices of each triangle type.
const CORNERS: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    fn within(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * f64::from(self.next()) / 4_294_967_296.0
    }

    fn point(&mut self, r: f64) -> V3 {
        std::array::from_fn(|_| self.within(-r, r))
    }

    fn one_in(&mut self, n: u32) -> bool {
        self.next().is_multiple_of(n)
    }
}

#[derive(Clone, Copy)]
struct Bounds([V3; 2]);

impl Bounds {
    const EMPTY: Bounds = Bounds([[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]]);

    fn with(self, o: Bounds) -> Bounds {
        Bounds([std::array::from_fn(|k| self.0[0][k].min(o.0[0][k])), std::array::from_fn(|k| self.0[1][k].max(o.0[1][k]))])
    }

    fn of(points: &[V3]) -> Bounds {
        points.iter().fold(Bounds::EMPTY, |b, &p| b.with(Bounds([p, p])))
    }
}

fn half_value(h: u32) -> f64 {
    let (e, m) = ((h >> 10 & 31) as i32, f64::from(h & 0x3FF));
    let v = if e == 0 { m * 2f64.powi(-24) } else { (1024.0 + m) * 2f64.powi(e - 25) };
    if h & 0x8000 != 0 { -v } else { v }
}

/// The half at or outside `x`.
fn half(x: f64, up: bool) -> u32 {
    let mut m = 0;
    for bit in (0..15).rev() {
        let next = m | 1 << bit;
        if next < 0x7C00 && half_value(next) <= x.abs() {
            m = next;
        }
    }
    if half_value(m) < x.abs() && (x < 0.0) != up {
        m += 1;
    }
    m | if x < 0.0 { 0x8000 } else { 0 }
}

/// Box nodes over `leaves` appended to `words`, the lowest box16 where
/// `halves`; child pointers have flags above their 29 bits.
fn over(words: &mut Vec<u32>, leaves: &mut [(Bounds, u32)], halves: bool, rng: &mut Rng) -> (Bounds, u32) {
    let lowest = leaves.len() <= 4;
    let small = lowest && halves;
    let at = words.len();
    words.resize(at + if small { 16 } else { 32 }, 0);
    let mut children = Vec::new();
    if lowest {
        children.extend_from_slice(leaves);
    } else {
        let all = leaves.iter().fold(Bounds::EMPTY, |b, l| b.with(l.0));
        let k = (0..3).max_by(|&a, &b| (all.0[1][a] - all.0[0][a]).total_cmp(&(all.0[1][b] - all.0[0][b]))).unwrap();
        leaves.sort_unstable_by(|a, b| (a.0.0[0][k] + a.0.0[1][k]).total_cmp(&(b.0.0[0][k] + b.0.0[1][k])));
        let each = leaves.len().div_ceil(4);
        for part in leaves.chunks_mut(each) {
            children.push(if part.len() == 1 { part[0] } else { over(words, part, halves, rng) });
        }
    }
    let first = rng.next() as usize;
    for i in 0..4 {
        let slot = (first + i) % 4;
        let Some(&(b, child)) = children.get(i) else {
            words[at + slot] = NONE;
            continue;
        };
        // All flags set and the rest too would be an empty slot.
        words[at + slot] = child | rng.next() << 29;
        let planes: [f64; 6] = std::array::from_fn(|j| b.0[j / 3][j % 3]);
        if small {
            let h: [u32; 6] = std::array::from_fn(|j| half(planes[j], j >= 3));
            for k in 0..3 {
                words[at + 4 + 3 * slot + k] = h[2 * k] | h[2 * k + 1] << 16;
            }
        } else {
            for (j, p) in planes.iter().enumerate() {
                let p = *p as f32;
                words[at + 4 + 6 * slot + j] = (if j < 3 { p.next_down() } else { p.next_up() }).to_bits();
            }
        }
    }
    let bounds = children.iter().fold(Bounds::EMPTY, |b, c| b.with(c.0));
    (bounds, (at as u32 * 4) >> 3 | if small { 4 } else { 5 })
}

/// A bottom level as its words from its address on.
#[derive(Clone)]
struct Model {
    words: Vec<u32>,
    root: u32,
    bounds: Bounds,
    triangles: u32,
}

/// `nodes` triangle nodes: some of two triangles with one pointer to the
/// first, some of one, of every type; `soup`: how large they are.
fn model(rng: &mut Rng, nodes: usize, halves: bool) -> Model {
    let mut words = vec![0; 32];
    let mut leaves = Vec::new();
    let mut triangles = 0;
    for _ in 0..nodes {
        let at = words.len();
        let (c, size) = (rng.point(2.0), rng.within(0.3, 1.0));
        let v: [V3; 5] = std::array::from_fn(|_| {
            let p = rng.point(size);
            std::array::from_fn(|k| f64::from((c[k] + p[k]) as f32))
        });
        words.extend(v.iter().flatten().map(|&x| (x as f32).to_bits()));
        words.push(0x0909);
        let pair = rng.one_in(2);
        let ty = if pair { 0 } else { rng.next() as usize % 4 };
        if ty < 2 {
            // The dword the fifth vertex would start in: flags, of which bit
            // 7 says there are two triangles; a pointer to the second alone
            // is one whatever it says.
            words[at + 12] = rng.next() & !0x80 | if pair || ty == 1 { 0x80 } else { 0 };
        }
        let corners: Vec<V3> = if pair { v[..4].to_vec() } else { CORNERS[ty].map(|k| v[k]).to_vec() };
        leaves.push((Bounds::of(&corners), (at as u32 * 4) >> 3 | ty as u32));
        triangles += if pair { 2 } else { 1 };
    }
    let (bounds, root) = if nodes == 1 { leaves[0] } else { over(&mut words, &mut leaves, halves, rng) };
    words[12] = root | (rng.next() & 3) << 29;
    Model { words, root, bounds, triangles }
}

/// Title memory with a page table and entries that name it, as a view heap
/// twin has them.
pub(super) struct World {
    pub(super) m: &'static Metal,
    memory: std::mem::ManuallyDrop<Memory>,
    used: usize,
    table: Arc<pages::Table>,
    entries: pages::Ours,
}

impl World {
    /// In several wraps: a node can lie across two.
    pub(super) fn new(m: &'static Metal, bytes: usize) -> World {
        World::over(m, bytes, true)
    }

    /// Of memory that is in no buffer, and so in no page table by itself.
    fn unnamed(m: &'static Metal, bytes: usize) -> World {
        World::over(m, bytes, false)
    }

    fn over(m: &'static Metal, bytes: usize, named: bool) -> World {
        let memory = std::mem::ManuallyDrop::new(Memory::new(bytes.next_multiple_of(1 << 16)));
        let mut at = 0;
        while at < memory.len {
            let len = (memory.len - at).min(if at == 0 { 1 << 16 } else { 4 << 20 });
            memory::wrap(memory.at as usize + at, len);
            if named {
                pages::name_buffer(memory.at as u64 + at as u64, len as u64);
            }
            at += len;
        }
        let bytes = pages::PAIR_ENTRIES as usize * size_of::<Entry>();
        let entries = pages::Ours::new(bytes.next_multiple_of(1 << 16)).expect("entries");
        let table = pages::table(entries.at.cast(), 0).expect("a page table");
        World { m, memory, used: 0, table, entries }
    }

    /// Room for `words` more words, at an address a structure may have.
    fn room(&mut self, words: usize) -> u64 {
        let at = self.used;
        self.used = (at + words * 4).next_multiple_of(256);
        assert!(self.used <= self.memory.len);
        self.memory.at as u64 + at as u64
    }

    /// Room for `bytes` at a multiple of 64 KiB.
    pub(super) fn block(&mut self, bytes: usize) -> u64 {
        self.used = self.used.next_multiple_of(1 << 16);
        self.room(bytes.div_ceil(4))
    }

    pub(super) fn words(&self, at: u64, n: usize) -> &[u32] {
        &self.memory.words()[(at - self.memory.at as u64) as usize / 4..][..n]
    }

    pub(super) fn write(&self, at: u64, words: &[u32]) {
        let first = (at - self.memory.at as u64) as usize / 4;
        self.memory.words()[first..first + words.len()].copy_from_slice(words);
    }

    pub(super) fn put(&mut self, words: &[u32]) -> u64 {
        let at = self.room(words.len());
        self.write(at, words);
        at
    }

    fn node(&self, base: u64, p: u32) -> &[u32] {
        let first = ((base - self.memory.at as u64) as usize + (p as usize >> 3) * 64) / 4;
        &self.memory.words()[first..]
    }

    fn tables(&self) -> (u64, u64) {
        (self.table.gpu(), self.entries.gpu)
    }

    fn list(&self, r: &Rays, asks: &[Ask]) -> (Stream, Vec<Arc<Lease>>) {
        let (mut s, mut keep) = (Stream::default(), Vec::new());
        r.record(&mut s, &mut keep, self.tables(), asks);
        (s, keep)
    }

    fn run(&self, s: &mut Stream) {
        let serial = self.m.submit(s).expect("submit");
        assert!(self.m.wait(serial, Duration::from_secs(10)) >= serial, "the GPU did not finish");
        assert_eq!(self.m.errors(), 0, "a command buffer ended in an error");
    }

    fn build(&self, r: &Rays, asks: &[Ask]) {
        let (mut s, _keep) = self.list(r, asks);
        self.run(&mut s);
    }
}

impl Drop for World {
    fn drop(&mut self) {
        memory::unwrap(self.memory.at as usize, self.memory.len);
        pages::forget(&self.table);
        // The pages go, their addresses stay taken: they are named for the
        // run (`pages::name_holding`), and a test after this one may look for
        // memory that is not.
        // SAFETY: our allocation, no longer used.
        unsafe { VirtualFree(self.memory.at.cast(), 0, MEM_DECOMMIT) };
    }
}

/// One node of a top level.
#[derive(Clone)]
struct Instance {
    base: u64,
    root: u32,
    bounds: Bounds,
    /// From the bottom level's space to the world.
    to_world: M34,
    /// What +0 has is this times that: a tree whose vertices are scaled.
    scaled: f64,
    identity: bool,
    mask: u32,
    index: u32,
}

fn times(m: &M34, p: V3, w: f64) -> V3 {
    std::array::from_fn(|i| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] * w)
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn inverse(m: &M34) -> M34 {
    let r: [V3; 3] = std::array::from_fn(|i| [m[i][0], m[i][1], m[i][2]]);
    let c = [cross(r[1], r[2]), cross(r[2], r[0]), cross(r[0], r[1])];
    let det = dot(r[0], c[0]);
    std::array::from_fn(|i| {
        let row: V3 = std::array::from_fn(|k| c[k][i] / det);
        [row[0], row[1], row[2], -dot(row, [m[0][3], m[1][3], m[2][3]])]
    })
}

const IDENTITY: M34 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// Turned any way, scaled along its axes (mirrored at times), moved.
fn placed(rng: &mut Rng, spread: f64) -> M34 {
    let q: [f64; 4] = std::array::from_fn(|_| rng.within(-1.0, 1.0));
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-3);
    let [w, x, y, z] = q.map(|v| v / n);
    let turn = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ];
    let mut scale: V3 = std::array::from_fn(|_| rng.within(0.5, 2.0));
    if rng.one_in(4) {
        scale[0] = -scale[0];
    }
    let at = rng.point(spread);
    std::array::from_fn(|i| [turn[i][0] * scale[0], turn[i][1] * scale[1], turn[i][2] * scale[2], at[i]])
}

impl Instance {
    fn of(m: &Model, base: u64, to_world: M34, index: u32) -> Instance {
        let identity = (0..3).all(|i| to_world[i][..3] == IDENTITY[i][..3]);
        Instance { base, root: m.root, bounds: m.bounds, to_world, scaled: 1.0, identity, mask: 0xFF, index }
    }

    fn words(&self, rng: &mut Rng) -> [u32; 32] {
        let mut w = [0; 32];
        let bits = |x: f64| (x as f32).to_bits();
        let to_local = inverse(&self.to_world);
        for i in 0..3 {
            for k in 0..3 {
                w[4 * i + k] = bits(self.to_world[i][k] * self.scaled);
                // With the flag they are not read.
                w[19 + 3 * i + k] = if self.identity { rng.next() } else { bits(to_local[i][k]) };
            }
            w[4 * i + 3] = bits(self.to_world[i][3]);
            w[16 + i] = bits(to_local[i][3]);
        }
        w[12] = rng.next() & 0xFF_FFFF | self.mask << 24;
        w[13] = rng.next();
        w[14] = self.root | u32::from(self.identity) << 31 | (rng.next() & 1) << 30;
        w[15] = (self.base >> 8) as u32;
        w[28] = self.index | rng.next() << 16;
        w
    }

    fn world_bounds(&self) -> Bounds {
        let Bounds(b) = self.bounds;
        let corners: Vec<V3> =
            (0..8).map(|c| times(&self.to_world, std::array::from_fn(|k| b[c >> k & 1][k]), 1.0)).collect();
        let Bounds([lo, hi]) = Bounds::of(&corners);
        Bounds([lo.map(|x| x - 0.01), hi.map(|x| x + 0.01)])
    }
}

/// A top level over `of` as its words.
fn top(of: &[Instance], rng: &mut Rng) -> Vec<u32> {
    let mut words = vec![0; 32];
    let mut leaves = Vec::new();
    for i in of {
        leaves.push((i.world_bounds(), (words.len() as u32 * 4) >> 3 | 6));
        words.extend(i.words(rng));
    }
    words[12] = over(&mut words, &mut leaves, false, rng).1;
    words
}

#[derive(Clone, Copy)]
struct Ray {
    from: V3,
    to: V3,
    far: f64,
    mask: u32,
}

fn rays(rng: &mut Rng, n: usize, spread: f64) -> Vec<Ray> {
    let f = |p: V3| p.map(|x| f64::from(x as f32));
    (0..n)
        .map(|_| {
            let (from, at) = (f(rng.point(spread * 1.5)), rng.point(spread));
            let to = f(std::array::from_fn(|k| at[k] - from[k]));
            let far = if rng.one_in(4) { f64::from(rng.within(0.2, 1.5) as f32) } else { 1000.0 };
            Ray { from, to, far, mask: if rng.one_in(4) { 1 << (rng.next() % 8) } else { 0xFF } }
        })
        .collect()
}

/// A triangle met: its distance, leaf word and instance.
type Hit = (f64, u32, u32);
/// A ray's closest, if it has one.
type Closest = Option<Hit>;

/// What the title's walk meets, and whether a triangle is met too near an
/// edge or an end to compare.
struct Met {
    hits: Vec<Hit>,
    close: bool,
}

impl World {
    #[allow(clippy::too_many_arguments)]
    fn visit(&self, base: u64, p: u32, from: V3, to: V3, ray: &Ray, index: u32, met: &mut Met) {
        let p = p & LEAF_POINTER;
        let w = self.node(base, p);
        let f = |i: usize| f64::from(f32::from_bits(w[i]));
        match p & 7 {
            ty @ (4 | 5) => {
                for i in 0..4 {
                    if w[i] == NONE {
                        continue;
                    }
                    let plane = |j: usize| match ty {
                        5 => f(4 + 6 * i + j),
                        _ => half_value(w[4 + 3 * i + j / 2] >> (j % 2 * 16) & 0xFFFF),
                    };
                    let (mut near, mut far) = (0f64, ray.far);
                    for k in 0..3 {
                        let (a, b) = ((plane(k) - from[k]) / to[k], (plane(k + 3) - from[k]) / to[k]);
                        near = near.max(a.min(b) - 1e-6);
                        far = far.min(a.max(b) + 1e-6);
                    }
                    if near <= far {
                        self.visit(base, w[i], from, to, ray, index, met);
                    }
                }
            }
            6 => {
                let root = w[14] & NO_ROOT;
                if root == NO_ROOT || w[12] >> 24 & ray.mask == 0 {
                    return;
                }
                let rows: M34 = std::array::from_fn(|i| {
                    let own = w[14] >> 31 != 0;
                    std::array::from_fn(|k| match k {
                        3 => f(16 + i),
                        _ if own => f64::from(u32::from(i == k)),
                        _ => f(19 + 3 * i + k),
                    })
                });
                let (from, to) = (times(&rows, from, 1.0), times(&rows, to, 0.0));
                self.visit(u64::from(w[15]) << 8, root, from, to, ray, w[28] & 0xFFFF, met);
            }
            ty @ 0..4 => {
                // The pointer to a node of two is followed by the second.
                let pair = ty == 0 && w[12] & 0x80 != 0;
                for ty in if pair { 0..2 } else { ty..ty + 1 } {
                    let v = CORNERS[ty as usize].map(|k| -> V3 { std::array::from_fn(|c| f(3 * k + c) - from[c]) });
                    let e = |a: V3, b: V3| dot(to, cross(a, b));
                    let (a, b, c) = (e(v[1], v[2]), e(v[2], v[0]), e(v[0], v[1]));
                    let sum = a + b + c;
                    let (a, b, c) = (a / sum, b / sum, c / sum);
                    let least = a.min(b).min(c);
                    let t = (a * dot(v[0], to) + b * dot(v[1], to) + c * dot(v[2], to)) / dot(to, to);
                    if !least.is_finite() || least < -1e-3 || t < -1e-3 || t > ray.far + 1e-3 {
                        continue;
                    }
                    met.close |= least < 1e-3 || t < 1e-3 || t > ray.far - 1e-3;
                    let word = p & !7 | ty | if pair { LEAF_PAIR } else { 0 };
                    met.hits.push((t, word, index));
                }
            }
            _ => panic!("a node of type 7"),
        }
    }

    /// The closest hit; `None`: too close a call.
    fn walk(&self, top: u64, ray: &Ray) -> Option<Closest> {
        let mut met = Met { hits: Vec::new(), close: false };
        self.visit(top, self.node(top, 0)[12], ray.from, ray.to, ray, 0, &mut met);
        met.hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        met.hits.dedup();
        let near = met.hits.windows(2).next().is_some_and(|h| h[1].0 - h[0].0 < 1e-4);
        (!met.close && !near).then(|| met.hits.first().copied())
    }

    fn walks(&self, top: u64, of: &[Ray]) -> Vec<Option<Closest>> {
        of.iter().map(|ray| self.walk(top, ray)).collect()
    }

    /// The same rays by Metal: distance, leaf word, instance node, triangles.
    fn trace(&self, r: &Rays, top: u64, of: &[Ray], all: bool) -> Vec<[u32; 4]> {
        let k = r.state().tops[&top].k;
        let out_at = of.len() * 32;
        let b = self.m.new_buffer((out_at + of.len() * 16 + 256).next_multiple_of(1 << 16)).expect("a buffer");
        // SAFETY: a fresh shared buffer of ours, used by the GPU below only.
        let words = unsafe { std::slice::from_raw_parts_mut(b.cpu as *mut u32, out_at / 4 + of.len() * 4 + 64) };
        let args_at = out_at / 4 + of.len() * 4;
        for (w, ray) in words.as_chunks_mut::<8>().0.iter_mut().zip(of) {
            let (f, t) = (ray.from.map(|x| (x as f32).to_bits()), ray.to.map(|x| (x as f32).to_bits()));
            w.copy_from_slice(&[f[0], f[1], f[2], (ray.far as f32).to_bits(), t[0], t[1], t[2], ray.mask]);
        }
        let mut args = Vec::new();
        for a in [b.gpu, b.gpu + out_at as u64, r.data.gpu, r.headers.gpu] {
            args.extend([a as u32, (a >> 32) as u32]);
        }
        args.extend([k, u32::from(all), RAY_FIRST, 0]);
        let args_at = args_at.next_multiple_of(4);
        words[args_at..args_at + args.len()].copy_from_slice(&args);
        let mut s = Stream::default();
        s.ray_kernels((b.handle, args_at as u64 * 4), (0, 0), &[beside(Kernel::Trace, of.len() as u32)]);
        self.run(&mut s);
        let out = words[out_at / 4..].as_chunks::<4>().0.iter().take(of.len()).copied().collect();
        self.m.release(b.handle);
        out
    }

    /// Every ray's closest hit through Metal is the walk's.
    fn same(&self, r: &Rays, top: u64, of: &[Ray], want: &[Option<Closest>]) {
        assert!(valid(r, top), "the top level is not valid: {:?}", r.counts());
        for all in [false, true] {
            let got = self.trace(r, top, of, all);
            let (mut compared, mut hits) = (0, 0);
            for ((g, w), ray) in got.iter().zip(want).zip(of) {
                let Some(w) = w else { continue };
                compared += 1;
                let t = f64::from(f32::from_bits(g[0]));
                match w {
                    None => assert_eq!(g[1], NONE, "a hit the walk does not have at {t} (all {all}, {:?})", ray.from),
                    Some((at, leaf, index)) => {
                        hits += 1;
                        assert_eq!(g[1], *leaf, "{:#x} at {t}, the walk {leaf:#x} at {at} (all {all})", g[1]);
                        assert!((t - at).abs() < 1e-3 * at.max(1.0), "{t}, the walk {at}");
                        assert_eq!(self.node(top, g[2])[28] & 0xFFFF, *index, "another instance");
                    }
                }
            }
            assert!(compared * 10 > of.len() * 7 && hits * 20 > of.len(), "{compared} compared, {hits} hits");
        }
    }
}

pub(super) fn valid(r: &Rays, top: u64) -> bool {
    r.state().tops.get(&top).is_some_and(|t| r.top_word(t.k, 8) != 0)
}

/// Whether a top level holds the structure of the tree at `bottom`.
fn named(r: &Rays, bottom: u64) -> bool {
    let index = r.state().bottoms.get(&bottom).and_then(|b| b.live.as_ref()).map(|l| l.index);
    index.is_some_and(|i| r.named(i))
}

const SMALL: Limits = Limits { data: 8 << 20, budget: 1 << 30, cold: 600 };

/// `n` models in title memory and what asks for them.
fn models(w: &mut World, rng: &mut Rng, nodes: &[usize]) -> (Vec<(Model, u64)>, Vec<Ask>) {
    let made: Vec<_> = nodes
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let m = model(rng, n, i % 2 == 0);
            let at = w.put(&m.words);
            (m, at)
        })
        .collect();
    let asks = made.iter().map(|(m, dest)| Ask::Bottom { dest: *dest, triangles: m.triangles }).collect();
    (made, asks)
}

/// `n` instances of `of`, a few as titles have them: the identity, a tree in
/// parts, a tree scaled, nothing.
fn instances(rng: &mut Rng, of: &[(Model, u64)], n: u32, spread: f64) -> Vec<Instance> {
    let mut out = Vec::new();
    for index in 0..n {
        let (m, base) = &of[rng.next() as usize % of.len()];
        let mut i = Instance::of(m, *base, placed(rng, spread), index);
        match index % 8 {
            1 => {
                let at = rng.point(spread);
                i.to_world = std::array::from_fn(|r| [IDENTITY[r][0], IDENTITY[r][1], IDENTITY[r][2], at[r]]);
                i.identity = true;
            }
            2 => i.scaled = 1.25,
            3 => i.mask = 1 << (rng.next() % 8),
            // Nothing: neither its matrix nor its tree is looked at.
            4 => (i.root, i.base) = (NO_ROOT, 0x100),
            5 => (i.mask, i.base) = (0, 0x100),
            // Every part has a leaf for its root, and all of them stay.
            7 if let Some((m, base)) = of.iter().find(|(m, _)| m.root & 6 == 4 && m.words.len() <= 32 + 5 * 16) => {
                let w = &m.words[(m.root as usize >> 3) * 16..];
                let one = Instance::of(m, *base, i.to_world, index);
                out.extend((0..4).filter(|&k| w[k] != NONE).map(|k| Instance { root: w[k] & LEAF_POINTER, ..one.clone() }));
                continue;
            }
            6 if m.root & 6 == 4 => {
                let w = &m.words[(m.root as usize >> 3) * 16..];
                for child in (0..4).filter(|&k| w[k] != NONE) {
                    out.push(Instance { root: w[child] & LEAF_POINTER, ..i.clone() });
                }
                continue;
            }
            _ => {}
        }
        out.push(i);
    }
    out
}

fn small(m: &'static Metal, limits: Limits) -> Rays {
    Rays::new(m, limits).expect("the kernels and their memory")
}

#[test]
fn rays_through_metals_structures_hit_what_the_titles_walk_does() {
    let Some(m) = bridge("rays_through_metals_structures_hit_what_the_titles_walk_does") else { return };
    let r = small(m, SMALL);
    for seed in 1..=4u64 {
        let mut rng = Rng(seed);
        let mut w = World::new(m, 4 << 20);
        // From one node, which is the root itself, to several levels.
        let (of, mut asks) = models(&mut w, &mut rng, &[1, 1, 2, 4, 5, 17, 60, 300, 1000]);
        let on = instances(&mut rng, &of, 60, 8.0);
        let at = w.put(&top(&on, &mut rng));
        asks.push(Ask::Top { dest: at, instances: on.len() as u32 });
        let before = r.counts();
        w.build(&r, &asks);
        let now = r.counts();
        assert_eq!((now.bottoms - before.bottoms, now.bottoms_invalid), (9, 0), "{now:?}");
        assert_eq!((now.tops - before.tops, now.tops_invalid), (1, 0), "{now:?}");
        assert_eq!(now.triangles - before.triangles, of.iter().map(|(m, _)| m.triangles).sum::<u32>());
        assert!(now.inverted - before.inverted >= 5, "scaled trees need their matrix inverted: {now:?}");
        let to = rays(&mut rng, 4000, 8.0);
        w.same(&r, at, &to, &w.walks(at, &to));
        assert_eq!(r.known(at), Some(Ask::Top { dest: at, instances: on.len() as u32 }));
        assert_eq!(r.known(of[3].1), Some(asks[3]));
        for a in &asks {
            w.build(&r, &[Ask::Forget { dest: a.dest() }]);
        }
        assert_eq!(r.known(at), None);
    }
}

/// The entry and rows are as `gdk_shader::rays` has them, and the view heap
/// slot's structure header names the object and the zeros.
#[test]
fn the_ray_data_is_as_the_walks_read_it() {
    let Some(m) = bridge("the_ray_data_is_as_the_walks_read_it") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(5);
    let mut w = World::new(m, 1 << 20);
    let (of, mut asks) = models(&mut w, &mut rng, &[1, 20]);
    let on: Vec<_> = (0..4).map(|i| Instance::of(&of[i % 2].0, of[i % 2].1, placed(&mut rng, 4.0), 40 + i as u32)).collect();
    let at = w.put(&top(&on, &mut rng));
    asks.push(Ask::Top { dest: at, instances: 4 });
    // The programs' scores are 0 at first, and no build's to write.
    use gdk_shader::rays::{AT_MARK, AT_SCORES, MARK, SCORES};
    // SAFETY: inside the ray data, which no program runs with here.
    let scores = unsafe { std::slice::from_raw_parts_mut((r.data.cpu + AT_SCORES as usize) as *mut u32, SCORES as usize) };
    assert!(scores.iter().all(|&s| s == 0));
    scores.fill(0x5C0_4E5);
    w.build(&r, &asks);
    assert!(scores.iter().all(|&s| s == 0x5C0_4E5));
    let data = |byte: u32| {
        // SAFETY: inside the ray data; the GPU is done.
        unsafe { *((r.data.cpu + byte as usize) as *const u32) }
    };
    let root = w.node(at, 0)[12] & LEAF_POINTER;
    let node = |base: u64, p: u32| base + (u64::from(p) & !7) * 8;
    let address = |byte: u32| u64::from(data(byte)) | u64::from(data(byte + 4)) << 32;
    assert_eq!((data(AT_LIMIT), data(AT_MARK)), (1, MARK));
    let entry = AT_TOPS;
    assert_eq!(address(entry), node(at, root));
    assert_eq!((data(entry + 8), data(entry + 16), data(entry + 20), data(entry + 28)), (root, 4, RAY_FIRST, 0));
    assert_ne!(data(entry + 24), 0, "a build has a serial");
    let rows = data(entry + 12);
    assert!(rows >= AT_REST && rows.is_multiple_of(256));
    let mut seen = Vec::new();
    for row in (0..4).map(|i| rows + i * ROW_BYTES) {
        let n = w.node(at, data(row));
        assert_eq!(data(row) & 7, 6);
        let which = &of[(n[28] & 0xFFFF) as usize % 2];
        assert_eq!((data(row + 4), address(row + 8)), (which.0.root, node(which.1, which.0.root)));
        assert_eq!((data(row + 20), data(row + 24), data(row + 28)), (0xFF, n[28] & 0xFFFF, 0));
        let leaf = data(data(row + 16));
        assert!(leaf & 7 < 4 && leaf & !LEAF_PAIR & !LEAF_POINTER == 0);
        seen.push(data(row + 24));
    }
    seen.sort_unstable();
    assert_eq!(seen, [40, 41, 42, 43]);
    let entries = r.heap_entries();
    assert_eq!((entries[0].gpu, entries[0].metadata), (r.data.gpu, u64::from(SMALL.data)));
    assert_eq!(entries.len() as u32, RAY_STRUCTURES + 1);
    assert_eq!((entries[1].gpu, entries[2].gpu), (r.headers.gpu, r.headers.gpu + 64));
    assert_ne!(r.header(0)[0].load(Ordering::Relaxed), 0);
    // SAFETY: the zeros are in the headers' buffer.
    let zeros = unsafe { std::slice::from_raw_parts((r.headers.cpu + ZEROS_AT) as *const u32, MOST_INSTANCES as usize) };
    assert_eq!(r.header(31)[1].load(Ordering::Relaxed), r.headers.gpu + ZEROS_AT as u64);
    assert!(zeros.iter().all(|&z| z == 0));
}

/// Trees in memory of no buffer, which only their own naming (as
/// `list::metal` does it before a build) lets the GPU read: the end of one
/// lies in the window after that of its start, more pages on than the least
/// it could take. One such tree cost every top level it was in.
#[test]
fn a_tree_over_the_end_of_a_window_is_read_whole() {
    let Some(m) = bridge("a_tree_over_the_end_of_a_window_is_read_whole") else { return };
    const WINDOW: usize = 4 << 20;
    let r = small(m, SMALL);
    let mut rng = Rng(77);
    let mut w = World::unnamed(m, 3 * WINDOW);
    let of = model(&mut rng, 3000, false);
    let ask = |dest| Ask::Bottom { dest, triangles: of.triangles };
    // The least it takes ends at the window's end.
    let end = (w.memory.at as usize).next_multiple_of(WINDOW) + WINDOW;
    let base = (end - of.triangles as usize * 40) as u64 & !0xFF;
    assert!(base + of.words.len() as u64 * 4 > end as u64 + (1 << 16), "it ends pages past the window");
    w.write(base, &of.words);
    let on: Vec<_> = (0..5).map(|i| Instance::of(&of, base, placed(&mut rng, 12.0), i)).collect();
    let words = top(&on, &mut rng);
    w.used = 0;
    let at = w.put(&words);
    let asks = [ask(base), Ask::Top { dest: at, instances: 5 }];
    for a in asks {
        assert!(a.most_bytes() >= if a.dest() == base { of.words.len() } else { words.len() } as u64 * 4);
        pages::name_tree(a.dest(), a.most_bytes());
    }
    w.build(&r, &asks);
    let now = r.counts();
    assert_eq!((now.bottoms, now.bottoms_invalid, now.tops, now.tops_invalid), (1, 0, 1, 0), "{now:?}");
    let to = rays(&mut rng, 2000, 12.0);
    w.same(&r, at, &to, &w.walks(at, &to));
}

/// What the log says of a place no kernel could read: the tree and node, how
/// far on it lies, and what the page tables lack there; each once. A top
/// level that is not valid for a tree's sake says that it is the tree.
#[test]
fn a_place_that_cannot_be_read_is_told_once() {
    let Some(m) = bridge("a_place_that_cannot_be_read_is_told_once") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(5);
    let mut w = World::new(m, 2 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[40, 200]);
    let on: Vec<_> = (0..6).map(|i| Instance::of(&of[i % 2].0, of[i % 2].1, placed(&mut rng, 5.0), i as u32)).collect();
    let good = top(&on, &mut rng);
    let at = w.put(&good);
    let ask = Ask::Top { dest: at, instances: 6 };
    // What a frame says is what the kernels had said by the one before.
    let told = || {
        let mut s = r.state();
        assert_eq!(r.misses(&mut s), [""; 0], "too early");
        r.misses(&mut s)
    };
    w.build(&r, &[&asks[..], &[ask]].concat());
    assert_eq!(told(), [""; 0]);
    // A child 4 GiB on, where nothing of these tests is.
    let (m0, base) = &of[1];
    let root = (m0.root as usize >> 3) * 16;
    let mut words = m0.words.clone();
    words[root] = 0x1FFF_FF05;
    w.write(*base, &words);
    w.build(&r, &[&asks[..], &[ask]].concat());
    let said = told();
    assert_eq!(said.len(), 1, "{said:?}");
    for part in [
        "a node of a bottom level: node 0x1fffff05, type 5, at",
        &format!("{} bytes from the start of the tree at {base:#x}", 0x1FFF_FF00u64 << 3),
        &format!("a bottom level of up to {} triangles", m0.triangles),
        "not named",
    ] {
        assert!(said[0].contains(part), "{part}: {said:?}");
    }
    let now = r.counts();
    assert_eq!((now.of_bad, now.of_bad_last), (3, 1 << 4), "three instances of it: {now:?}");
    assert!(now.line().contains("instances of trees not valid themselves 3, the last of which: unnamed page 1;"), "{}", now.line());
    // The same again, and an instance node nowhere.
    let mut high = good.clone();
    let mut first = (good[12] as usize >> 3) * 16;
    while let Some(k) = (0..4).find(|&k| good[first + k] != NONE && good[first + k] & 6 == 4) {
        first = ((good[first + k] & LEAF_POINTER) as usize >> 3) * 16;
    }
    let slot = (0..4).find(|&k| good[first + k] != NONE).expect("an instance");
    high[first + slot] = 0x1FFF_FE06;
    w.write(at, &high);
    w.build(&r, &[&asks[..], &[ask]].concat());
    let said = told();
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(said[0].contains("a node of a top level: node 0x1ffffe06, type 6") && said[0].contains("a top level of 6 instances"), "{said:?}");
    // More than are kept between two frames, and still each is counted.
    let before = r.word(Book::STATS + 48 * 4).load(Ordering::Relaxed);
    w.build(&r, &[asks[1], ask]);
    for _ in 0..20 {
        w.build(&r, &[asks[1]]);
    }
    assert!(r.word(Book::STATS + 48 * 4).load(Ordering::Relaxed) - before > MISSES);
    assert_eq!(told(), [""; 0], "both were told");
    // Room again for the next.
    words[root] = 0x1FFF_0005;
    w.write(*base, &words);
    w.build(&r, &[asks[1]]);
    assert_eq!(told().len(), 1);
}

/// Each reason a structure is not valid, then what makes it so again.
#[test]
fn a_top_level_with_any_part_wrong_is_not_valid_until_it_is_right() {
    let Some(m) = bridge("a_top_level_with_any_part_wrong_is_not_valid_until_it_is_right") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(11);
    let mut w = World::new(m, 2 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[40, 200, 5]);
    let on: Vec<_> = (0..12).map(|i| Instance::of(&of[i % 3].0, of[i % 3].1, placed(&mut rng, 5.0), i as u32)).collect();
    let good = top(&on, &mut rng);
    let at = w.room(good.len() + 256);
    w.write(at, &good);
    let ask = Ask::Top { dest: at, instances: 12 };
    let to = rays(&mut rng, 1500, 5.0);
    let want = w.walks(at, &to);
    // The top level built after `asks` is not valid for `why`, and is once
    // everything is as it was.
    let wrong = |w: &World, why: &str, asks_now: &[Ask]| {
        let bit = WHY.iter().position(|x| *x == why).unwrap();
        let before = r.counts();
        w.build(&r, &[asks_now, &[ask]].concat());
        let now = r.counts();
        assert!(!valid(&r, at), "{why}: valid");
        assert!(!of.iter().any(|(_, dest)| named(&r, *dest)), "{why}: it holds trees that no walk reaches");
        assert_eq!(now.tops_not[bit], before.tops_not[bit] + 1, "{why}: {now:?}");
        assert_eq!((now.tops_invalid, now.tops), (before.tops_invalid + 1, before.tops), "{why}");
        w.write(at, &good);
        for (m, dest) in &of {
            w.write(*dest, &m.words);
        }
        w.build(&r, &[&asks[..], &[ask]].concat());
        w.same(&r, at, &to, &want);
    };

    // A bottom level never asked for.
    wrong(&w, "unknown", &asks[..2]);
    wrong(&w, "unknown", &[Ask::Forget { dest: of[0].1 }]);
    // A tree changed since it was built.
    let root = (of[1].0.root as usize >> 3) * 16;
    let mut words = of[1].0.words.clone();
    words[root + 31] ^= 1;
    w.write(of[1].1, &words);
    wrong(&w, "stale", &[]);
    // More triangles than were asked for (and the slack for them), in a
    // structure made for that.
    w.build(&r, &[Ask::Forget { dest: of[1].1 }]);
    wrong(&w, "overflow", &[Ask::Bottom { dest: of[1].1, triangles: 10 }]);
    // Deeper than what is walked: a node that is its own child, and with four
    // of them as many nodes as there is room for.
    for (children, why) in [(1, "levels"), (4, "overflow")] {
        let mut words = of[1].0.words.clone();
        words[root..root + 4].fill(NONE);
        words[root..root + children].fill(of[1].0.root);
        w.write(of[1].1, &words);
        wrong(&w, why, &asks);
    }
    // A child in memory no page table names, and one of no kind.
    for (child, why) in [(0x1FFF_FF05, "unnamed page"), (0x1FFF_FF01, "unnamed page"), (0x17, "odd node"), (0x16, "odd node")] {
        let mut words = of[1].0.words.clone();
        words[root] = child;
        w.write(of[1].1, &words);
        wrong(&w, why, &asks);
    }
    // One instance in two nodes that lie apart.
    let mut split = on.clone();
    split.push(Instance { to_world: placed(&mut rng, 5.0), ..on[0].clone() });
    w.write(at, &top(&split, &mut rng));
    wrong(&w, "split mismatch", &[]);
    // Two nodes of one instance that a ray's mask tells apart.
    let mut split = on.clone();
    split.push(Instance { mask: 0x7F, ..on[0].clone() });
    w.write(at, &top(&split, &mut rng));
    wrong(&w, "split mismatch", &[]);
    // One instance of a part of its tree and nothing of the rest, for a box
    // and for a triangle.
    for (which, kind) in [(1, 4..6), (2, 0..4)] {
        let words = &of[which].0.words;
        let nodes = (of[which].0.root as usize >> 3) * 16..words.len();
        let child = words[nodes][..4].iter().find(|&&c| c != NONE && kind.contains(&(c & 7)));
        let mut part = on.clone();
        part[which].root = child.expect("such a child") & LEAF_POINTER;
        w.write(at, &top(&part, &mut rng));
        wrong(&w, "part of a tree", &[]);
    }
    // A matrix with no inverse, and none at all.
    let first = 32;
    for (rows, value) in [(19..22, 0f32), (16..17, f32::INFINITY), (16..17, 1e30)] {
        let mut words = good.clone();
        words[first..][rows].fill(value.to_bits());
        w.write(at, &words);
        wrong(&w, "matrix", &[]);
    }
    // One scaled to nothing, whose matrix is NaN or 0, is hit by no ray and
    // hides nothing else.
    for (rows, value) in [(19..28, 0f32), (19..28, f32::NAN), (21..22, f32::NAN), (17..18, f32::NAN)] {
        let mut words = good.clone();
        words[first..][rows].fill(value.to_bits());
        w.write(at, &words);
        w.build(&r, &[&asks[..], &[ask]].concat());
        let hidden = w.walks(at, &to);
        assert!(hidden != want);
        w.same(&r, at, &to, &hidden);
    }
    w.write(at, &good);
    // Nor is a triangle without sound corners.
    let mut words = of[1].0.words.clone();
    let leaf = |words: &[u32]| (32..words.len()).step_by(16).find(|&n| words[n + 15] == 0x0909).expect("a triangle node");
    let node = leaf(&words);
    for value in [f32::NAN, f32::INFINITY, 1e30, f32::MAX] {
        words[node..node + 12].fill(value.to_bits());
        w.write(of[1].1, &words);
        w.build(&r, &[&asks[..], &[ask]].concat());
        w.same(&r, at, &to, &w.walks(at, &to));
    }
    w.write(of[1].1, &of[1].0.words);
    w.build(&r, &[&asks[..], &[ask]].concat());
    w.same(&r, at, &to, &want);
    // More instances or triangles than there may be are not taken at all.
    w.build(&r, &[Ask::Top { dest: at, instances: MOST_INSTANCES + 1 }]);
    assert_eq!((r.counts().too_many, r.known(at)), (1, None));
    w.build(&r, &[Ask::Bottom { dest: of[0].1, triangles: MOST_TRIANGLES + 1 }]);
    assert_eq!((r.counts().too_many, r.known(of[0].1)), (2, None));
    // Nor an address no node can name.
    w.build(&r, &[Ask::Top { dest: at + 64, instances: 1 }]);
    assert_eq!((r.counts().odd_asks, r.known(at + 64)), (1, None));
}

#[test]
fn a_build_in_the_same_place_reuses_what_it_fits_and_the_last_ask_wins() {
    let Some(m) = bridge("a_build_in_the_same_place_reuses_what_it_fits_and_the_last_ask_wins") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(21);
    let mut w = World::new(m, 1 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[100, 30]);
    let mut on: Vec<_> = (0..8).map(|i| Instance::of(&of[i % 2].0, of[i % 2].1, placed(&mut rng, 4.0), i as u32)).collect();
    let words = top(&on, &mut rng);
    let at = w.room(words.len());
    w.write(at, &words);
    let ask = Ask::Top { dest: at, instances: 8 };
    w.build(&r, &[&asks[..], &[ask]].concat());
    let was = r.counts();
    let to = rays(&mut rng, 1000, 4.0);
    // Another tree of as many nodes, and other places.
    let other = model(&mut rng, 100, true);
    w.write(of[0].1, &other.words);
    for i in on.iter_mut().filter(|i| i.base == of[0].1) {
        (i.root, i.bounds, i.to_world) = (other.root, other.bounds, placed(&mut rng, 4.0));
    }
    w.write(at, &top(&on, &mut rng));
    // Of the asks for one address only the last counts.
    let bottom = Ask::Bottom { dest: of[0].1, triangles: other.triangles };
    w.build(&r, &[ask, Ask::Forget { dest: of[0].1 }, bottom, Ask::Forget { dest: at }, ask]);
    let now = r.counts();
    assert_eq!((now.standing, now.bytes, now.retired_bytes, now.data_bytes), (was.standing, was.bytes, 0, was.data_bytes));
    assert_eq!((now.bottoms, now.tops), (was.bottoms + 1, was.tops + 1));
    // The log's lines count from the one before.
    for _ in 0..LOG_FRAMES {
        assert_eq!(r.state().logged, Counts::default());
        r.frame();
    }
    assert_eq!(r.state().logged, now);
    w.same(&r, at, &to, &w.walks(at, &to));
}

/// A tree that grows needs another structure. The one before stays while the
/// GPU has not come to that, and a top level that names it is valid until
/// then; lists run in any order.
#[test]
fn a_structure_outgrown_goes_when_nothing_can_name_it() {
    let Some(m) = bridge("a_structure_outgrown_goes_when_nothing_can_name_it") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(31);
    let mut w = World::new(m, 1 << 20);
    let old = model(&mut rng, 20, true);
    let new = model(&mut rng, 400, false);
    let base = w.room(new.words.len());
    w.write(base, &old.words);
    let on = |m: &Model, rng: &mut Rng| -> Vec<Instance> {
        (0..6).map(|i| Instance::of(m, base, placed(rng, 4.0), i)).collect()
    };
    let words = top(&on(&old, &mut rng), &mut rng);
    let at = w.room(words.len());
    w.write(at, &words);
    let ask = Ask::Top { dest: at, instances: 6 };
    let to = rays(&mut rng, 1500, 4.0);
    let want = w.walks(at, &to);

    // Recorded together, run one after the other, frames in between.
    let (mut first, first_keep) = w.list(&r, &[Ask::Bottom { dest: base, triangles: old.triangles }, ask]);
    let (mut second, second_keep) = w.list(&r, &[Ask::Bottom { dest: base, triangles: new.triangles }]);
    r.frame();
    w.run(&mut first);
    w.same(&r, at, &to, &want);
    drop(first_keep);
    for _ in 0..4 {
        r.frame();
    }
    assert_ne!(r.counts().retired_bytes, 0, "the old structure is in use");
    w.same(&r, at, &to, &want);
    w.write(base, &new.words);
    let struck = r.counts().struck;
    w.run(&mut second);
    drop(second_keep);
    // The top level has not been built since: its triangles are of nodes that
    // are gone, so walks read the new ones.
    assert_eq!((valid(&r, at), r.counts().struck), (false, struck + 1));
    assert!(w.trace(&r, at, &to, false).iter().all(|g| g[1] == NONE));
    for _ in 0..2 {
        r.frame();
    }
    assert_eq!(r.counts().retired_bytes, 0, "nothing names the old structure");
    let words = top(&on(&new, &mut rng), &mut rng);
    w.write(at, &words);
    w.build(&r, &[ask]);
    let want = w.walks(at, &to);
    w.same(&r, at, &to, &want);

    // Run the other way round, the older list builds in its own structure,
    // which it still holds.
    let (mut first, a) = w.list(&r, &[Ask::Bottom { dest: base, triangles: 2 * new.triangles }]);
    let (mut second, b) = w.list(&r, &[Ask::Bottom { dest: base, triangles: 9 * new.triangles }]);
    w.run(&mut second);
    r.frame();
    w.run(&mut first);
    drop((a, b));
    r.frame();
    w.build(&r, &[ask]);
    for _ in 0..2 {
        r.frame();
    }
    w.same(&r, at, &to, &want);
    w.build(&r, &[Ask::Bottom { dest: base, triangles: 9 * new.triangles }, ask]);
    for _ in 0..2 {
        r.frame();
    }
    w.same(&r, at, &to, &want);
    assert_eq!(r.counts().retired_bytes, 0);
}

/// A tree built again in place has other bounds than the standing top level
/// was made for, and one forgotten is not to be used at all.
#[test]
fn a_standing_top_level_is_not_valid_once_a_tree_of_it_is_another() {
    let Some(m) = bridge("a_standing_top_level_is_not_valid_once_a_tree_of_it_is_another") else { return };
    // With the first numbers a record and a structure can have, and the last.
    for first in [0, MOST_BOTTOMS - 6] {
        strikes(m, first);
    }
}

fn strikes(m: &'static Metal, first: u32) {
    let r = small(m, SMALL);
    (r.state().recs.used, r.state().structures.used) = (first, first);
    let mut rng = Rng(35);
    let mut w = World::new(m, 1 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[60, 60, 40]);
    let mut top_of = |w: &mut World, i: usize| {
        let on: Vec<_> = (0..4).map(|k| Instance::of(&of[i].0, of[i].1, placed(&mut rng, 3.0), k)).collect();
        let words = top(&on, &mut rng);
        w.put(&words)
    };
    let tops = [top_of(&mut w, 0), top_of(&mut w, 1)];
    let ask = |dest| Ask::Top { dest, instances: 4 };
    let all = [&asks[..], &tops.map(ask)[..]].concat();
    w.build(&r, &all);
    assert_eq!(tops.map(|t| valid(&r, t)), [true, true]);
    for again in [asks[0], Ask::Forget { dest: of[0].1 }] {
        let struck = r.counts().struck;
        w.build(&r, &[again]);
        assert_eq!((tops.map(|t| valid(&r, t)), r.counts().struck), ([false, true], struck + 1), "{again:?}");
        // No top level names this one.
        w.build(&r, &[asks[2]]);
        assert_eq!((valid(&r, tops[1]), r.counts().struck), (true, struck + 1));
        w.build(&r, &all);
        assert_eq!(tops.map(|t| valid(&r, t)), [true, true]);
    }
    // A forgotten tree's record still tells of a structure whose number
    // another has by now: that one's top level stays.
    w.build(&r, &[Ask::Forget { dest: of[2].1 }]);
    for _ in 0..2 {
        r.frame();
    }
    w.build(&r, &[Ask::Forget { dest: of[0].1 }]);
    w.build(&r, &all[..1]);
    w.build(&r, &[ask(tops[0])]);
    let struck = r.counts().struck;
    w.build(&r, &[asks[2]]);
    assert_eq!((tops.map(|t| valid(&r, t)), r.counts().struck), ([true, true], struck));
    let to = rays(&mut rng, 500, 3.0);
    for t in tops {
        w.same(&r, t, &to, &w.walks(t, &to));
    }
    assert!(r.state().structures.used > first + 3 && r.counts().no_room == 0, "{:?}", r.counts());
}

/// Trees that touch: one that ends where the next starts is not under it.
#[test]
fn a_tree_next_to_another_is_not_taken_for_one_under_it() {
    let Some(m) = bridge("a_tree_next_to_another_is_not_taken_for_one_under_it") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(37);
    let mut w = World::new(m, 1 << 20);
    // 256 bytes, the last 64 a triangle or a box16.
    let leaf = model(&mut rng, 1, false);
    let node = &leaf.words[32..48];
    let mut triangle = vec![0; 48];
    triangle.extend(node);
    triangle[12] = 192 >> 3 | leaf.root & 7;
    let mut small_box = vec![0; 32];
    small_box.extend(node);
    small_box[12] = over(&mut small_box, &mut [(leaf.bounds, leaf.root)], true, &mut rng).1;
    for words in [triangle, small_box] {
        let [a, b] = [w.put(&words), w.put(&words)];
        assert_eq!((words.len(), b - a), (64, 256));
        for dest in [a, b] {
            w.build(&r, &[Ask::Bottom { dest, triangles: 2 }]);
        }
        assert_eq!(r.counts().bottoms_invalid, 0);
        assert!(r.known(a).is_some() && r.known(b).is_some());
    }
    // One built again with fewer nodes, and another where its last were.
    let [large, less, other] = [90, 10, 20].map(|n| model(&mut rng, n, false));
    let a = w.put(&large.words);
    w.build(&r, &[Ask::Bottom { dest: a, triangles: large.triangles }]);
    let b = a + (less.words.len() as u64 * 4).next_multiple_of(256);
    assert!(b < a + large.words.len() as u64 * 4);
    w.write(a, &less.words);
    w.write(b, &other.words);
    let asks = [Ask::Bottom { dest: a, triangles: less.triangles }, Ask::Bottom { dest: b, triangles: other.triangles }];
    w.build(&r, &asks);
    assert_eq!([r.known(a), r.known(b)], asks.map(Some));
}

#[test]
fn an_address_forgotten_or_unmapped_is_not_known_until_built_again() {
    let Some(m) = bridge("an_address_forgotten_or_unmapped_is_not_known_until_built_again") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(41);
    let mut w = World::new(m, 1 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[50, 70]);
    let on: Vec<_> = (0..6).map(|i| Instance::of(&of[i % 2].0, of[i % 2].1, placed(&mut rng, 4.0), i as u32)).collect();
    let at = w.put(&top(&on, &mut rng));
    let all = [&asks[..], &[Ask::Top { dest: at, instances: 6 }]].concat();
    let to = rays(&mut rng, 800, 4.0);
    let want = w.walks(at, &to);
    w.build(&r, &all);
    w.same(&r, at, &to, &want);
    // By the list that asks for it.
    let k = r.state().tops[&at].k;
    assert!(r.any_top());
    w.build(&r, &[Ask::Forget { dest: at }, Ask::Forget { dest: of[0].1 }]);
    assert!(!r.any_top());
    assert_eq!((r.top_word(k, 8), r.known(at), r.known(of[0].1)), (0, None, None));
    assert_eq!(r.known(of[1].1), Some(asks[1]));
    r.frame();
    r.frame();
    assert_eq!((r.counts().standing, r.counts().retired_bytes), (1, 0));
    w.build(&r, &all);
    w.same(&r, at, &to, &want);
    // Its last node's page unmapped: with the next list recorded, whatever
    // that asks for.
    let k = r.state().tops[&at].k;
    r.unmapped(of[1].1 + of[1].0.words.len() as u64 * 4 - 64, 64);
    r.unmapped(at + 64, 64);
    assert_eq!((r.known(of[1].1), r.known(at)), (None, None));
    assert_eq!(r.known(of[0].1), Some(asks[0]));
    w.build(&r, &[]);
    assert_eq!(r.top_word(k, 8), 0);
    w.build(&r, &all);
    w.same(&r, at, &to, &want);
    // A structure that starts inside an older one takes its place.
    let inside = of[1].1 + 256;
    w.build(&r, &[Ask::Bottom { dest: inside, triangles: 1 }]);
    assert_eq!(r.known(of[1].1), None);
}

/// A range over two wraps is named through a buffer of its own; that is said
/// of the memory from then on, and a place in one wrap is still the wrap's.
#[test]
fn memory_with_a_second_buffer_is_known() {
    let Some(m) = bridge("memory_with_a_second_buffer_is_known") else { return };
    let w = World::new(m, 1 << 20);
    let first = w.memory.at as u64;
    let next = first + (1 << 16);
    let places = || [next - 16, next].map(|at| memory::translate(at, 16).map(|p| (p.handle, p.offset, p.left)));
    let [Some(a), Some(b)] = places() else { panic!("both in a wrap") };
    assert!(a.0 != b.0 && a.1 == 0xFFF0 && a.2 == 16 && b.1 == 0, "{a:?} {b:?}");
    let doubled = |at: u64| memory::doubled_in(at, 1);
    assert!(![first, next].into_iter().any(doubled) && !memory::doubled_in(first, 1 << 20));
    let both = memory::translate(next - 16, 32).expect("a span");
    assert!(both.handle != a.0 && both.handle != b.0 && both.left >= 32);
    assert!([first, next - 16, next, next + 16].into_iter().all(doubled));
    assert!(!doubled(first - 1) && !doubled(first + (1 << 20)));
    // The whole length counts, not only where it starts.
    assert!(memory::doubled_in(first - 4096, 4097) && !memory::doubled_in(first - 4096, 4096));
    assert_eq!(places(), [Some(a), Some(b)], "as before");
    drop(w);
    assert!(!doubled(next) && memory::translate(next, 16).is_none());
    // Two views that are slices of one buffer have no other over them.
    let of = Memory::new(1 << 17);
    let (at, half) = (of.at as usize, 1 << 16);
    let whole = m.wrap(of.at, of.len).expect("a wrap");
    for k in [0, half] {
        memory::wrap_slice(at + k, half, whole.handle, k, whole.gpu + k as u64);
    }
    let across = memory::translate((at + half - 16) as u64, 32).expect("a span");
    assert!(across.handle == whole.handle && across.left >= 32 && !doubled((at + half) as u64));
    memory::unwrap(at, of.len);
    memory::bury(whole.handle);
}

/// Past the budget bottom levels no top level has named for a while go, and
/// one named again after that is said to be missing for it.
#[test]
fn memory_past_the_budget_is_given_up_oldest_first() {
    let Some(m) = bridge("memory_past_the_budget_is_given_up_oldest_first") else { return };
    let r = small(m, Limits { budget: 1, cold: 3, ..SMALL });
    let mut rng = Rng(51);
    let mut w = World::new(m, 1 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[50, 70]);
    let top_of = |w: &mut World, rng: &mut Rng, i: usize| {
        let on = [Instance::of(&of[i].0, of[i].1, placed(rng, 2.0), 0), Instance::of(&of[i].0, of[i].1, placed(rng, 2.0), 1)];
        let words = top(&on, rng);
        w.put(&words)
    };
    let (used, other) = (top_of(&mut w, &mut rng, 0), top_of(&mut w, &mut rng, 1));
    let ask = |dest| Ask::Top { dest, instances: 2 };
    w.build(&r, &asks);
    for _ in 0..8 {
        w.build(&r, &[ask(used)]);
        assert!(valid(&r, used), "a tree in use went");
        r.frame();
    }
    assert_eq!((r.counts().evicted, r.known(of[1].1)), (1, None));
    assert_eq!(r.known(of[0].1), Some(asks[0]));
    w.build(&r, &[ask(other)]);
    assert!(!valid(&r, other));
    assert_eq!(r.counts().tops_not[8], 1, "{:?}", r.counts());
    w.build(&r, &[asks[1], ask(other)]);
    assert!(valid(&r, other));
    // A list that forgot a tree and never ran leaves its structure where it
    // is, until one runs that has the tree built again.
    let (_, keep) = w.list(&r, &[Ask::Forget { dest: of[1].1 }]);
    drop(keep);
    for _ in 0..3 {
        r.frame();
    }
    assert!(valid(&r, other) && r.counts().retired_bytes != 0);
    w.build(&r, &[asks[1]]);
    for _ in 0..2 {
        r.frame();
    }
    assert_eq!((valid(&r, other), r.counts().retired_bytes), (false, 0));
}

/// Past the budget a tree that a standing top level names stays however long
/// ago that was built, and a top level nobody asks for any more goes.
#[test]
fn memory_in_use_is_not_given_up_for_the_budget() {
    let Some(m) = bridge("memory_in_use_is_not_given_up_for_the_budget") else { return };
    let r = small(m, Limits { cold: 3, ..SMALL });
    let mut rng = Rng(55);
    let mut w = World::new(m, 1 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[50]);
    let on = [Instance::of(&of[0].0, of[0].1, placed(&mut rng, 2.0), 0)];
    let words = top(&on, &mut rng);
    let at = w.put(&words);
    let all = [asks[0], Ask::Top { dest: at, instances: 1 }];
    w.build(&r, &all);
    for _ in 0..8 {
        r.frame();
        w.build(&r, &[]);
    }
    assert!(valid(&r, at) && r.known(asks[0].dest()).is_some());
    let r = small(m, Limits { budget: 1, cold: 3, ..SMALL });
    w.build(&r, &all);
    for i in 0..8 {
        r.frame();
        assert_eq!(r.counts().evicted, 0, "frame {i}: a tree in use went before its top level");
        if r.known(at).is_none() {
            break;
        }
        w.build(&r, &[]);
        assert!(i < 7, "the top level stays past the budget");
    }
    for _ in 0..4 {
        w.build(&r, &[]);
        r.frame();
    }
    let now = r.counts();
    assert_eq!((now.evicted, now.standing, now.standing_tops, now.retired_bytes), (1, 0, 0, 0), "{now:?}");
}

/// Leaf tables take what ray data there is; an ask past that is forgotten,
/// and there is room again once others went.
#[test]
fn asks_past_the_ray_data_are_forgotten_until_there_is_room() {
    let Some(m) = bridge("asks_past_the_ray_data_are_forgotten_until_there_is_room") else { return };
    let r = small(m, Limits { data: 64 << 10, cold: 3, ..SMALL });
    let mut rng = Rng(57);
    let mut w = World::new(m, 1 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[9, 9, 9]);
    let big = |i: usize, triangles| Ask::Bottom { dest: of[i].1, triangles };
    w.build(&r, &[big(0, 8000), big(1, 8000), asks[2]]);
    assert_eq!((r.counts().no_room, r.known(of[1].1)), (1, None));
    assert!(r.known(of[0].1).is_some() && r.known(of[2].1).is_some());
    // The one that stood there does not stay for what is there now.
    w.build(&r, &[big(2, 14000)]);
    assert_eq!((r.counts().no_room, r.known(of[2].1)), (2, None));
    let on: Vec<_> = (0..6).map(|i| Instance::of(&of[2].0, of[2].1, placed(&mut rng, 2.0), i)).collect();
    let at = w.put(&top(&on, &mut rng));
    // Nor is there room for the rows of a top level.
    let ask = Ask::Top { dest: at, instances: 6 };
    w.build(&r, &[ask]);
    assert_eq!((r.counts().no_room, r.known(at)), (3, None));
    // While it is asked for, what nothing names goes as for the budget.
    for i in 0.. {
        assert!(i < 12, "no room was made: {:?}", r.counts());
        r.frame();
        w.build(&r, &[ask]);
        if r.known(at).is_some() {
            break;
        }
    }
    assert_eq!((r.counts().evicted, r.known(of[0].1)), (1, None));
    w.build(&r, &[asks[2], ask]);
    let to = rays(&mut rng, 400, 2.0);
    w.same(&r, at, &to, &w.walks(at, &to));
}

/// Trees whose bounds on triangles do not fit one batch.
#[test]
fn a_recording_in_several_batches_builds_every_tree() {
    let Some(m) = bridge("a_recording_in_several_batches_builds_every_tree") else { return };
    let r = small(m, Limits { data: 16 << 20, ..SMALL });
    let mut rng = Rng(59);
    let mut w = World::new(m, 1 << 20);
    let (of, mut asks) = models(&mut w, &mut rng, &[30, 60, 90, 20]);
    for i in [1, 2] {
        asks[i] = Ask::Bottom { dest: of[i].1, triangles: BATCH / 2 + 1000 };
    }
    let on: Vec<_> = (0..12).map(|i| Instance::of(&of[i % 4].0, of[i % 4].1, placed(&mut rng, 4.0), i as u32)).collect();
    let at = w.put(&top(&on, &mut rng));
    asks.push(Ask::Top { dest: at, instances: 12 });
    w.build(&r, &asks);
    assert_eq!((r.counts().bottoms, r.counts().bottoms_invalid), (4, 0));
    let to = rays(&mut rng, 1000, 4.0);
    w.same(&r, at, &to, &w.walks(at, &to));
}

/// Lists recorded and run by several threads at once.
#[test]
fn threads_record_at_once() {
    let Some(m) = bridge("threads_record_at_once") else { return };
    let r = &small(m, Limits { data: 16 << 20, ..SMALL });
    let errors = m.errors();
    std::thread::scope(|s| {
        for t in 0..4u64 {
            s.spawn(move || {
                let mut rng = Rng(63 + t);
                let mut w = World::new(m, 1 << 20);
                let (of, mut asks) = models(&mut w, &mut rng, &[30, 1, 90]);
                let on: Vec<_> = (0..9).map(|i| Instance::of(&of[i % 3].0, of[i % 3].1, placed(&mut rng, 4.0), i as u32)).collect();
                let at = w.put(&top(&on, &mut rng));
                asks.push(Ask::Top { dest: at, instances: 9 });
                let to = rays(&mut rng, 300, 4.0);
                let want = w.walks(at, &to);
                for round in 0..20 {
                    // Outgrown every few rounds.
                    asks[0] = Ask::Bottom { dest: of[0].1, triangles: of[0].0.triangles << (round % 5 * 2) };
                    w.build(r, &asks);
                    if round % 4 == 0 {
                        w.same(r, at, &to, &want);
                    }
                    r.frame();
                }
            });
        }
    });
    let now = r.counts();
    assert_eq!((m.errors(), now.bottoms, now.bottoms_invalid, now.tops, now.tops_invalid), (errors, 240, 0, 80, 0), "{now:?}");
}

/// A list that builds a top level whose entry another has by the time it
/// runs leaves that one alone.
#[test]
fn a_late_list_does_not_take_another_top_levels_entry() {
    let Some(m) = bridge("a_late_list_does_not_take_another_top_levels_entry") else { return };
    let r = small(m, Limits { data: 32 << 20, ..SMALL });
    let mut rng = Rng(65);
    let mut w = World::new(m, 2 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[50, 40]);
    let tops: Vec<Ask> = (0..17)
        .map(|i| {
            let (m, base) = &of[usize::from(i == 0)];
            let on: Vec<_> = (0..4).map(|k| Instance::of(m, *base, placed(&mut rng, 3.0), k)).collect();
            Ask::Top { dest: w.put(&top(&on, &mut rng)), instances: 4 }
        })
        .collect();
    w.build(&r, &asks);
    let (mut late, _keep) = w.list(&r, &tops[..1]);
    r.frame();
    w.build(&r, &tops[1..]);
    assert_eq!(r.known(tops[0].dest()), None);
    let to = rays(&mut rng, 300, 3.0);
    // Twice: a list may run again.
    for _ in 0..2 {
        w.run(&mut late);
        assert!(named(&r, of[0].1) && !named(&r, of[1].1));
        for t in tops[1..].iter().map(|t| t.dest()) {
            w.same(&r, t, &to, &w.walks(t, &to));
        }
    }
}

/// More top levels than there are entries: the one asked for longest ago
/// makes way. A larger one takes a larger object, and its own slot.
#[test]
fn top_levels_share_entries_and_objects() {
    let Some(m) = bridge("top_levels_share_entries_and_objects") else { return };
    let r = small(m, Limits { data: 64 << 20, ..SMALL });
    let mut rng = Rng(61);
    let mut w = World::new(m, 4 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[50]);
    let words: Vec<_> = (0..17)
        .map(|i| {
            let on: Vec<_> = (0..3 + i).map(|i| Instance::of(&of[0].0, of[0].1, placed(&mut rng, 3.0), i)).collect();
            top(&on, &mut rng)
        })
        .collect();
    let tops: Vec<u64> = words.iter().map(|t| w.put(t)).collect();
    w.build(&r, &asks);
    for (i, &dest) in tops.iter().enumerate() {
        w.build(&r, &[Ask::Top { dest, instances: 3 + i as u32 }]);
        r.frame();
    }
    assert_eq!(r.known(tops[0]), None);
    let to = rays(&mut rng, 300, 3.0);
    for &t in &tops[1..] {
        w.same(&r, t, &to, &w.walks(t, &to));
    }
    let slots: BTreeMap<u32, u64> = tops[1..].iter().map(|t| (r.state().tops[t].object.slot, *t)).collect();
    assert_eq!(slots.len(), 16, "two top levels in one object");
    // All in one list, one more than there are entries.
    let every: Vec<_> = tops.iter().enumerate().map(|(i, &dest)| Ask::Top { dest, instances: 3 + i as u32 }).collect();
    w.build(&r, &every);
    let stand = tops.iter().filter(|t| valid(&r, **t)).count();
    assert!((14..=16).contains(&stand), "{stand}");
    assert_eq!(r.state().objects.len() as u32, RAY_STRUCTURES, "every object is in use");
    // Grown past its object.
    let on: Vec<_> = (0..3000).map(|i| Instance::of(&of[0].0, of[0].1, placed(&mut rng, 30.0), i)).collect();
    let at = w.put(&top(&on, &mut rng));
    let few = Ask::Top { dest: at, instances: 5 };
    w.build(&r, &[few]);
    assert!(!valid(&r, at), "3000 instances in a structure for 1024");
    let was = r.state().tops[&at].object.slot;
    w.build(&r, &[Ask::Top { dest: at, instances: 3000 }]);
    assert_ne!(r.state().tops[&at].object.slot, was);
    let to = rays(&mut rng, 1000, 30.0);
    assert!(valid(&r, at));
    let got = w.trace(&r, at, &to, false);
    for (g, want) in got.iter().zip(w.walks(at, &to)) {
        let Some(want) = want else { continue };
        assert_eq!(g[1], want.map_or(NONE, |h| h.1));
    }
}

#[test]
fn an_unmap_reaches_the_structures_of_the_run() {
    let name = "an_unmap_reaches_the_structures_of_the_run";
    let Some(m) = bridge(name) else { return };
    assert!(turn_on_for_tests());
    let mut rng = Rng(71);
    let mut w = World::new(m, 1 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[50, 70]);
    let (mut s, mut keep) = (Stream::default(), Vec::new());
    record(&mut s, &mut keep, w.tables(), &asks);
    w.run(&mut s);
    assert_eq!((known(of[0].1), known(of[1].1)), (Some(asks[0]), Some(asks[1])));
    assert!(heap_entries().is_some() && counts().standing >= 2);
    drop(w);
    assert_eq!((known(of[0].1), known(of[1].1)), (None, None));
    frame();
}

/// With `MACBOX_HW_RAYS` unset there is nothing: no entries, no commands.
#[test]
fn nothing_is_made_or_recorded_with_the_switch_unset() {
    if std::env::var_os("MACBOX_HW_RAYS").is_some() {
        println!("MACBOX_HW_RAYS is set: nothing to see here");
        return;
    }
    NOT_HERE.set(true);
    assert!(!ready());
    assert!(heap_entries().is_none());
    let (mut s, mut keep) = (Stream::default(), Vec::new());
    record(&mut s, &mut keep, (0, 0), &[Ask::Bottom { dest: 0x10000, triangles: 1 }, Ask::Top { dest: 0x20000, instances: 1 }]);
    frame();
    assert!(s.words().is_empty() && keep.is_empty());
    assert_eq!((known(0x10000), counts()), (None, Counts::default()));
    if !ON_FOR_TESTS.load(Ordering::Acquire) {
        assert!(RAYS.get().is_none(), "memory was made");
    }
}

#[test]
fn ranges_of_the_ray_data_are_joined_again() {
    let mut s = Space(BTreeMap::from([(4096, 4096)]));
    let a = s.take(1).unwrap();
    let b = s.take(257).unwrap();
    let c = s.take(256).unwrap();
    assert_eq!((a, b, c, s.left()), (4096, 4352, 4864, 4096 - 1024));
    s.give(b, 257);
    assert_eq!(s.take(512), Some(b), "the first that fits");
    s.give(a, 1);
    s.give(c, 256);
    s.give(b, 512);
    assert_eq!(s.0, BTreeMap::from([(4096, 4096)]));
    assert_eq!(s.take(4097), None);
}

#[test]
fn a_batch_has_so_many_triangles_and_each_tree_its_own_slots() {
    let mut jobs: Vec<Job> = [BATCH / 2, BATCH / 2, 64, 2 * BATCH, 128].map(|most| Job { most, ..Default::default() }).into();
    assert_eq!(batches(&mut jobs), [0..2, 2..3, 3..4, 4..5]);
    assert_eq!(jobs.iter().map(|j| j.slot0).collect::<Vec<_>>(), [0, BATCH / 2, 0, 0, 0]);
    assert!(batches(&mut []).is_empty());
}

/// 104 trees of 1,000 to 10,000 triangles and 8,000 instances of them, all
/// built again: at most 3.5 ms of the GPU's time on an M5 Max.
#[test]
fn the_time_of_a_frames_worst() {
    let Some(m) = bridge("the_time_of_a_frames_worst") else { return };
    let r = small(m, Limits { data: 32 << 20, ..SMALL });
    let mut rng = Rng(81);
    let nodes: Vec<usize> = (0..100).map(|i| (670.0 * 10f64.powf(f64::from(i) / 99.0)) as usize).chain([1; 4]).collect();
    let mut w = World::new(m, 64 << 20);
    let (of, asks) = models(&mut w, &mut rng, &nodes);
    let on: Vec<_> = (0..8000)
        .map(|i| {
            let (m, base) = &of[rng.next() as usize % of.len()];
            Instance::of(m, *base, placed(&mut rng, 300.0), i)
        })
        .collect();
    let at = w.put(&top(&on, &mut rng));
    let ask = Ask::Top { dest: at, instances: 8000 };
    let (mut best, mut recorded) = ([f64::INFINITY; 3], f64::INFINITY);
    // The clock rises with the load and the machine may be shared: the least
    // of some rounds, more while that is over the goal.
    let mut rounds = 0;
    while rounds < 12 || (rounds < 60 && best[2] > 3.5) {
        rounds += 1;
        for (i, asks) in [&asks[..], &[ask], &[&asks[..], &[ask]].concat()].into_iter().enumerate() {
            crate::metal::take_gpu_ns();
            let start = std::time::Instant::now();
            let (mut s, _keep) = w.list(&r, asks);
            let took = start.elapsed().as_secs_f64() * 1e3;
            if i == 2 {
                recorded = recorded.min(took);
            }
            w.run(&mut s);
            let ms = crate::metal::take_gpu_ns() as f64 / 1e6;
            best[i] = best[i].min(ms);
            if rounds == 1 {
                println!("first of {i}: {ms:.2} ms");
            }
        }
        r.frame();
    }
    let now = r.counts();
    assert!(valid(&r, at), "{now:?}");
    println!(
        "{} triangles in {} trees {:.2} ms, 8000 instances {:.2} ms, both {:.2} ms (least of {rounds}), recorded in {recorded:.3} ms; structures {} MiB",
        of.iter().map(|(m, _)| m.triangles).sum::<u32>(),
        of.len(),
        best[0],
        best[1],
        best[2],
        now.bytes >> 20
    );
    // Twice the goal: the machine may be busy; validation has its own time.
    if std::env::var_os("MTL_SHADER_VALIDATION").is_none() {
        assert!(best[2] < 7.0, "{best:?}");
    }
}

/// Structures in a ring of memory, each frame's at addresses none had
/// before: what stands stays as many as the memory can hold, however long it
/// goes on.
#[test]
fn trees_that_move_every_frame_leave_nothing_behind() {
    let Some(m) = bridge("trees_that_move_every_frame_leave_nothing_behind") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(82);
    let mut w = World::new(m, 16 << 20);
    let made: Vec<_> = (0..40).map(|_| model(&mut rng, 60, false)).collect();
    let bytes = |m: &Model| (m.words.len() as u64 * 4).next_multiple_of(256);
    let size = made.iter().map(bytes).sum::<u64>() + 256 * 500;
    let ring = w.block(size as usize * 4);
    let table = w.block(64 << 10);
    let mut most = [Counts::default(), Counts::default()];
    for frame in 0..400u64 {
        let mut at = ring + frame % 4 * size + 256 * (u64::from(rng.next()) % 500);
        let (mut asks, mut on) = (Vec::new(), Vec::new());
        for (i, m) in made.iter().enumerate() {
            w.write(at, &m.words);
            asks.push(Ask::Bottom { dest: at, triangles: m.triangles });
            on.push(Instance::of(m, at, placed(&mut rng, 5.0), i as u32));
            at += bytes(m);
        }
        let words = top(&on, &mut rng);
        assert!(words.len() * 4 <= 64 << 10);
        w.write(table, &words);
        asks.push(Ask::Top { dest: table, instances: on.len() as u32 });
        w.build(&r, &asks);
        assert!(valid(&r, table), "frame {frame}: {:?}", r.counts());
        r.frame();
        let now = r.counts();
        let most = &mut most[usize::from(frame >= 100)];
        if now.standing >= most.standing {
            *most = now;
        }
    }
    let [early, late] = most;
    println!("{}", late.line());
    assert!(late.standing <= early.standing * 5 / 4 && late.bytes <= early.bytes * 5 / 4, "{early:?} {late:?}");
    // The sums kept are those of what stands.
    let s = r.state();
    let live: Vec<_> = s.bottoms.iter().filter_map(|(&d, b)| Some((d, b.live.as_ref()?.bytes))).collect();
    assert_eq!(s.bytes, live.iter().map(|l| l.1).sum::<u64>());
    assert!(live.iter().map(|l| l.0).eq(s.standing.iter().copied()));
}

/// Trees with words that are none of a tree's: the memory was used for other
/// things, or is being written. Whatever is made of them, the GPU gets to
/// the end, rays too, and the trees built after are as they should be.
#[test]
fn memory_that_holds_no_tree_is_no_fault() {
    let Some(m) = bridge("memory_that_holds_no_tree_is_no_fault") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(84);
    let mut w = World::new(m, 2 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[40, 200, 5]);
    let on: Vec<_> = (0..12).map(|i| Instance::of(&of[i % 3].0, of[i % 3].1, placed(&mut rng, 5.0), i as u32)).collect();
    let good = top(&on, &mut rng);
    let at = w.put(&good);
    let ask = Ask::Top { dest: at, instances: 12 };
    let to = rays(&mut rng, 200, 5.0);
    let mut stood = 0;
    for round in 0..300 {
        // A few words wrong, or most of them.
        let some = [1, 3, 20, 2000][round % 4];
        let spoil = |rng: &mut Rng, words: &[u32]| {
            let mut words = words.to_vec();
            for _ in 0..some {
                let i = rng.next() as usize % words.len();
                words[i] = match rng.next() % 6 {
                    0 => rng.next(),
                    1 => rng.next() % (words.len() as u32 / 2),
                    2 => f32::NAN.to_bits(),
                    3 => f32::MAX.to_bits(),
                    4 => 0,
                    _ => words[rng.next() as usize % words.len()],
                };
            }
            words
        };
        for (m, dest) in &of {
            w.write(*dest, &spoil(&mut rng, &m.words));
        }
        w.write(at, &if round % 3 == 0 { good.clone() } else { spoil(&mut rng, &good) });
        w.build(&r, &[&asks[..], &[ask]].concat());
        if valid(&r, at) {
            stood += 1;
            w.trace(&r, at, &to, false);
        }
    }
    let c = r.counts();
    println!("{stood} top levels stood; {}", c.line());
    assert!(stood > 0 && c.tops_invalid > 100, "{c:?}");
    for (m, dest) in &of {
        w.write(*dest, &m.words);
    }
    w.write(at, &good);
    w.build(&r, &[&asks[..], &[ask]].concat());
    w.same(&r, at, &to, &w.walks(at, &to));
}

/// After an error of the GPU's no top level from before it is walked, until
/// it is built again; the log says what an unknown tree's address was.
#[test]
fn an_error_of_the_gpu_leaves_no_top_level() {
    let Some(m) = bridge("an_error_of_the_gpu_leaves_no_top_level") else { return };
    let r = small(m, SMALL);
    let mut rng = Rng(85);
    let mut w = World::new(m, 1 << 20);
    let (of, asks) = models(&mut w, &mut rng, &[40, 50]);
    let on = [0, 1].map(|i| Instance::of(&of[i].0, of[i].1, placed(&mut rng, 5.0), i as u32));
    let at = w.put(&top(&on, &mut rng));
    let ask = Ask::Top { dest: at, instances: 2 };
    w.build(&r, &[&asks[..], &[ask]].concat());
    r.frame();
    w.build(&r, &[]);
    assert!(valid(&r, at));
    // As if one more had ended in an error since.
    r.state().errors += 1;
    r.frame();
    w.build(&r, &[]);
    assert!(!valid(&r, at) && r.known(of[0].1).is_some());
    w.build(&r, &[ask]);
    assert!(valid(&r, at));
    let unknown = |asks: &[Ask], says: &str| {
        w.build(&r, asks);
        let c = r.counts();
        assert!(!valid(&r, at) && c.unknown_last == says, "{c:?}");
    };
    unknown(&[Ask::Forget { dest: of[1].1 }, ask], "was built again unseen or not of triangles");
    r.unmapped(of[0].1, 64);
    unknown(&[asks[1], ask], "was unmapped");
}
