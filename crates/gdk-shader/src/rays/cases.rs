//! Tests only (here and in gdk-gpu, so in no `cfg(test)`): scenes and rays
//! for [`super::walk`], and what may differ between the results of a program
//! without ray queries and of the same with them. gdk-gpu runs them on
//! structures the host builds. `emit::rays_tests::metal` still has its own
//! copy of these.

use std::collections::HashMap;
use std::f32::consts::PI;

use super::scene::{Halves, Instance, Leaf, Part, Rng, Row, Scene, V3, add, apply, meet, placed};
use super::{LEAF_POINTER, walk};

const NONE: u32 = u32::MAX;

/// A result of the walk (`walk`).
pub type Found = [u32; 8];

#[derive(Clone, Copy)]
pub struct Ray {
    pub origin: V3,
    pub far: f32,
    pub dir: V3,
}

impl Ray {
    /// As the walk reads it: `last`, the dword after the direction.
    pub fn words(&self, last: u32) -> [u32; 8] {
        let ([a, b, c], [d, e, f]) = (self.origin.map(f32::to_bits), self.dir.map(f32::to_bits));
        [a, b, c, self.far.to_bits(), d, e, f, last]
    }
}

// Bits of the header's dword 7.
pub const ANY: u32 = 1;
pub const EXTENT_STAYS: u32 = 2;
pub const NO_BACK: u32 = 4;
pub const NO_FRONT: u32 = 8;
/// The ray's mask, and the bits an accepted hit's table entry has.
pub const fn mask(of: u32) -> u32 {
    of << 8
}
pub const fn refuse(bits: u32) -> u32 {
    bits << 16
}
pub const EVERY: u32 = mask(0xFF);

/// The table of hits: random, but the nodes an instance is split into have
/// the same entries, as a title looks hits up by the instance's index.
pub fn table(scene: &Scene) -> Vec<u32> {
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
pub enum Split {
    None,
    Some,
    /// All, into two triangle nodes.
    Leaves,
}

/// A town of every kind of tree and instance: top level 0, and 1 over about
/// half of it. At `at`.
pub fn town(at: u64, side: f32, count: usize, split: Split) -> Scene {
    let mut rng = Rng(0x70_3713);
    let mut s = Scene::new(at);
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
pub fn rays(n: usize, side: f32, seed: u64) -> Vec<Ray> {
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

/// Rays from one eye, a tile of 8 by 4 a group.
pub fn camera(n: usize, side: f32) -> Vec<Ray> {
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
pub fn layers(at: u64, n: usize) -> Scene {
    let mut s = Scene::new(at);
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

/// Triangles that lie on each other, three at each place, in two instances.
pub fn coplanar(at: u64) -> Scene {
    let mut rng = Rng(51);
    let mut s = Scene::new(at);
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
    s
}

/// `r` with directions of other lengths, some along an axis or in a plane of
/// two.
pub fn lengths(r: &[Ray]) -> Vec<Ray> {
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
pub fn odd_rays(n: usize, side: f32) -> Vec<Ray> {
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

/// `n` rays at the edges of the ground's triangles (a [`town`]'s).
pub fn at_edges(s: &Scene, n: usize) -> Vec<Ray> {
    let mut rng = Rng(31);
    let ground: Vec<_> = s.tops[0].rows.iter().filter(|r| r.mask == 0xFF).collect();
    (0..n)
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
        .collect()
}

/// How the results of a program with a query differ from the plain one's.
#[derive(Clone, Copy, Debug, Default)]
pub struct Differs {
    pub hits: usize,
    pub lost: usize,
    pub extra: usize,
    pub other: usize,
    /// The same triangle at another distance (bits).
    pub distance: usize,
    /// More than a millimetre apart in distance.
    pub far: usize,
    /// Of `lost`, `extra` and `other`, those that no edge explains: neither
    /// hit is within 0.1% of one, they are not at one distance, and the ray
    /// does not start on either's triangle.
    pub unexplained: usize,
    /// Hits at a distance where the ray is more than 5 cm away from all of
    /// the triangle (from its bounds).
    pub astray: usize,
    /// Other hits on the way.
    pub sums: usize,
}

/// A scene, to look the hits of many rays up in.
pub struct Places<'a> {
    pub scene: &'a Scene,
    /// By top level: the row of each instance node.
    rows: Vec<HashMap<u32, &'a Row>>,
    /// By model: each triangle's corners by its pointer.
    triangles: Vec<HashMap<u32, [V3; 3]>>,
}

impl<'a> Places<'a> {
    pub fn new(scene: &'a Scene) -> Places<'a> {
        let triangles = |m: &super::scene::Model| m.triangles.iter().map(|t| (t.0 & LEAF_POINTER, t.1)).collect();
        Places {
            scene,
            rows: scene.tops.iter().map(|t| t.nodes().collect()).collect(),
            triangles: scene.models.iter().map(triangles).collect(),
        }
    }

    fn row(&self, top: usize, instance: u32) -> Option<&'a Row> {
        self.rows[top].get(&instance).copied()
    }

    /// The place of a hit (triangle and instance pointers) in the ray's way:
    /// its distance and least weight.
    fn place(&self, top: usize, ray: &Ray, triangle: u32, instance: u32) -> Option<(f64, f64)> {
        let r = self.row(top, instance)?;
        let v = self.triangles[r.model].get(&triangle)?;
        let (t, w) = meet(r, v, ray.origin, ray.dir)?;
        Some((t, w.into_iter().fold(f64::INFINITY, f64::min)))
    }

    /// How `got` differs from `want`, the results of `rays` from the top
    /// levels `top` gives by the ray's index, for the header's `flags`.
    pub fn compare(&self, rays: &[Ray], flags: u32, top: impl Fn(usize) -> usize, want: &[Found], got: &[Found]) -> Differs {
        let any = flags & ANY != 0;
        let mut d = Differs::default();
        for (n, ray) in rays.iter().enumerate() {
            let top = top(n);
            let (w, g) = (&want[n], &got[n]);
            d.hits += usize::from(w[1] != NONE);
            // The nodes an instance is split into are one to Metal.
            let row = |o: &[u32; 8]| self.row(top, o[2]).map(|r| r.node);
            if any && w[1] != NONE && g[1] != NONE {
                // Any hit will do, if it is one.
                let p = self.place(top, ray, g[1], g[2]).expect("a triangle of the tree");
                let t = f64::from(f32::from_bits(g[0]));
                assert!((p.0 - t).abs() < 1e-2 * t.max(1.0) && p.1 > -1e-3 && t < f64::from(ray.far), "ray {n}: {p:?}, {t}");
                continue;
            }
            d.sums += usize::from(w[4..6] != g[4..6]);
            if flags & EXTENT_STAYS == 0 && g[1] != NONE {
                let row = self.row(top, g[2]).expect("an instance of the top level");
                let v = self.triangles[row.model].get(&g[1]).expect("a triangle of it");
                let p = apply(&row.to_node, add(ray.origin, ray.dir, f32::from_bits(g[0])), 1.0);
                let off = |k: usize| {
                    let of = v.map(|v| v[k]);
                    let (a, b) = (of.into_iter().fold(f32::MAX, f32::min), of.into_iter().fold(f32::MIN, f32::max));
                    p[k] < a - 0.05 || p[k] > b + 0.05
                };
                d.astray += usize::from((0..3).any(off));
            }
            if let Some(r) = self.row(top, g[2]).filter(|r| r.root & 7 < 4) {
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
            let of = |o: &[u32; 8]| if o[1] == NONE { None } else { self.place(top, ray, o[1], o[2]) };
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

    /// Whether the ray runs within 0.1% of some triangle's edge, or starts or
    /// ends on one.
    pub fn grazes(&self, top: usize, ray: &Ray) -> bool {
        self.scene.tops[top].rows.iter().any(|r| {
            let of = &self.scene.models[r.model].triangles;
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
}

/// What may differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Same {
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

impl Same {
    /// Whether results that differ by `d` are as good.
    pub fn holds(self, d: &Differs, places: &Places, rays: &[Ray], top: impl Fn(usize) -> usize, want: &[Found], got: &[Found]) -> bool {
        let same = match self {
            Same::Hits => true,
            Same::Near => return d.astray == 0,
            Same::Edges => d.lost * 100 <= rays.len(),
            Same::Ways => (0..rays.len()).all(|n| want[n][4..6] == got[n][4..6] || places.grazes(top(n), &rays[n])),
            Same::Bits => return want == got,
        };
        same && d.astray == 0 && d.unexplained == 0 && d.distance == 0 && (self == Same::Edges || d.far * 20_000 <= rays.len())
    }
}
