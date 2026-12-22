//! Tests only (here and in gdk-gpu, so in no `cfg(test)`): made-up trees in
//! the console's layout for [`super::walk`], and the ray data and instances
//! a host makes of them (`crate::rays`), written from the CPU.

use super::*;

pub type V3 = [f32; 3];
/// Rows of a matrix and a translation.
pub type M34 = [[f32; 4]; 3];

const NONE: u32 = u32::MAX;

/// xorshift64*.
pub struct Rng(pub u64);

impl Rng {
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// In [a, b).
    pub fn within(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * ((self.next() >> 8) as f32 / (1 << 24) as f32)
    }

    pub fn one_in(&mut self, n: u32) -> bool {
        self.next().is_multiple_of(n)
    }

    /// A direction.
    pub fn unit(&mut self) -> V3 {
        loop {
            let v: V3 = std::array::from_fn(|_| self.within(-1.0, 1.0));
            let l = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if l > 0.1 && l <= 1.0 {
                return v.map(|x| x / l);
            }
        }
    }
}

pub fn add(a: V3, b: V3, t: f32) -> V3 {
    std::array::from_fn(|k| a[k] + t * b[k])
}

/// A triangle node.
#[derive(Clone, Copy)]
pub enum Leaf {
    /// Two triangles, 0-1-2 and 1-3-2, under one pointer (bit 7 at 48).
    Pair([V3; 4]),
    /// The same with a pointer each.
    Two([V3; 4]),
    /// One, as the first or the second of its node.
    First([V3; 3]),
    Second([V3; 3]),
}

#[derive(Clone, Copy)]
struct Bounds([V3; 2]);

impl Bounds {
    const EMPTY: Bounds = Bounds([[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]]);

    fn of(points: &[V3]) -> Bounds {
        points.iter().fold(Bounds::EMPTY, |b, &p| b.with(&Bounds([p, p])))
    }

    fn with(&self, o: &Bounds) -> Bounds {
        let k = |f: fn(f32, f32) -> f32, i: usize| std::array::from_fn(|a| f(self.0[i][a], o.0[i][a]));
        Bounds([k(f32::min, 0), k(f32::max, 1)])
    }
}

/// f16 bits of `x`, toward minus or plus infinity.
fn half(x: f32, up: bool) -> u32 {
    let value = |h: u32| -> f32 {
        let (e, m) = (h >> 10 & 0x1F, (h & 0x3FF) as f32);
        if e == 0 { m * 2f32.powi(-24) } else { (1024.0 + m) * 2f32.powi(e as i32 - 25) }
    };
    let a = x.abs();
    assert!(a < 60000.0);
    let mut m = 0;
    for bit in (0..15).rev() {
        let t = m | 1 << bit;
        if t < 0x7C00 && value(t) <= a {
            m = t;
        }
    }
    if value(m) < a && (x < 0.0) != up {
        m += 1;
    }
    m | if x < 0.0 { 0x8000 } else { 0 }
}

/// Which box nodes are box16.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Halves {
    None,
    Lowest,
    All,
}

/// What a tree starts with, as a title's builder has it: its root's pointer
/// at 48, by which the host finds the nodes (`rays_seed` in the bridge). The
/// nodes follow, so none has pointer 0.
const HEADER_BYTES: u32 = 128;

/// The words of a tree yet without nodes.
fn header() -> Vec<u32> {
    vec![0; HEADER_BYTES as usize / 4]
}

/// Nodes of one tree, with its table of parents.
struct Tree {
    words: Vec<u32>,
    parents: Vec<u32>,
    root: u32,
    bounds: Bounds,
}

impl Tree {
    /// Box nodes over `leaves` (bounds and pointer), whose nodes `words`
    /// already holds.
    fn over(words: Vec<u32>, mut leaves: Vec<(Bounds, u32)>, halves: Halves) -> Tree {
        let parents = vec![NONE; words.len() / 16];
        let mut t = Tree { words, parents, root: NONE, bounds: Bounds::EMPTY };
        (t.bounds, t.root) = if let [one] = leaves[..] { one } else { t.node(&mut leaves, halves) };
        t.words[12] = t.root;
        t
    }

    fn node(&mut self, of: &mut [(Bounds, u32)], halves: Halves) -> (Bounds, u32) {
        type Part<'a> = &'a mut [(Bounds, u32)];
        // Halved on the longest axis, twice.
        fn halve(of: Part) -> (Part, Part) {
            let middle = |b: &Bounds, k: usize| b.0[0][k] + b.0[1][k];
            let all = Bounds::of(&of.iter().map(|l| std::array::from_fn(|k| middle(&l.0, k))).collect::<Vec<_>>());
            let size = |k: usize| all.0[1][k] - all.0[0][k];
            let k = (0..3).max_by(|&a, &b| size(a).total_cmp(&size(b))).unwrap_or(0);
            let at = of.len() / 2;
            if at > 0 {
                of.select_nth_unstable_by(at, |a, b| middle(&a.0, k).total_cmp(&middle(&b.0, k)));
            }
            of.split_at_mut(at)
        }
        let lowest = of.len() <= 4;
        let small = halves == Halves::All || lowest && halves == Halves::Lowest;
        let at = self.words.len();
        self.words.resize(at + if small { 16 } else { 32 }, 0);
        self.parents.resize(self.words.len() / 16, NONE);
        let pointer = (at as u32 * 4) >> 3 | if small { 4 } else { 5 };
        let mut children = Vec::new();
        if lowest {
            children.extend(of.iter().copied());
        } else {
            let (a, b) = halve(of);
            for half in [a, b] {
                let (a, b) = halve(half);
                for part in [a, b] {
                    match part {
                        [] => {}
                        [one] => children.push(*one),
                        _ => children.push(self.node(part, halves)),
                    }
                }
            }
        }
        for i in 0..4 {
            // A free slot has no pointer and planes no ray is between.
            let (b, child) = children.get(i).copied().unwrap_or((Bounds([[f32::NAN; 3]; 2]), NONE));
            self.words[at + i] = child;
            if child != NONE {
                self.parents[child as usize >> 3] = pointer;
            }
            if small {
                let h: [u32; 6] = std::array::from_fn(|j| {
                    if child == NONE { 0x7E00 } else { half(b.0[j / 3][j % 3], j >= 3) }
                });
                for k in 0..3 {
                    self.words[at + 4 + 3 * i + k] = h[2 * k] | h[2 * k + 1] << 16;
                }
            } else {
                for j in 0..6 {
                    self.words[at + 4 + 6 * i + j] = b.0[j / 3][j % 3].to_bits();
                }
            }
        }
        (children.iter().fold(Bounds::EMPTY, |a, c| a.with(&c.0)), pointer)
    }
}

/// A bottom level in place.
pub struct Model {
    /// The address its pointers count from, and its root's pointer.
    pub base: u64,
    pub root: u32,
    /// Each Metal primitive: its leaf word and corners.
    pub triangles: Vec<(u32, [V3; 3])>,
    /// Its bytes from `base` on.
    pub bytes: usize,
    bounds: Bounds,
}

/// Which part of a model an instance's root is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Whole,
    /// A child of its root box.
    Child(usize),
}

pub struct Instance {
    pub model: usize,
    pub to_world: M34,
    pub mask: u8,
    pub index: u16,
    pub part: Part,
}

/// One Metal instance of a top level.
pub struct Row {
    pub node: u32,
    pub root: u32,
    pub model: usize,
    pub mask: u8,
    pub index: u16,
    /// World to node as the instance node has it, and its inverse.
    pub to_node: M34,
    pub to_world: M34,
}

pub struct Top {
    pub base: u64,
    /// Its bytes from `base` on.
    pub bytes: usize,
    pub root: u32,
    pub rows: Vec<Row>,
    /// Which of `rows` stands for each instance node, by pointer.
    row_of: Vec<(u32, usize)>,
}

impl Top {
    /// The instance nodes, each with its row.
    pub fn nodes(&self) -> impl Iterator<Item = (u32, &Row)> {
        self.row_of.iter().map(|r| (r.0, &self.rows[r.1]))
    }

    pub fn row_of(&self, node: u32) -> Option<&Row> {
        self.row_of.iter().find(|r| r.0 == node).map(|r| &self.rows[r.1])
    }
}

/// Trees at an address (a multiple of 64 KiB).
pub struct Scene {
    pub at: u64,
    pub words: Vec<u32>,
    pub models: Vec<Model>,
    pub tops: Vec<Top>,
}

impl Scene {
    pub fn new(at: u64) -> Scene {
        Scene { at, words: Vec::new(), models: Vec::new(), tops: Vec::new() }
    }

    /// Puts a tree after its table of parents; its address.
    fn place(&mut self, t: &Tree) -> u64 {
        self.words.resize((self.words.len() + t.parents.len()).next_multiple_of(64), 0);
        for (n, &p) in t.parents.iter().enumerate() {
            let at = self.words.len() - 1 - n;
            self.words[at] = p;
        }
        let base = self.at + 4 * self.words.len() as u64;
        self.words.extend(&t.words);
        base
    }

    pub fn model(&mut self, leaves: &[Leaf], halves: Halves) -> usize {
        let mut words = header();
        let (mut of, mut triangles) = (Vec::new(), Vec::new());
        for (n, leaf) in leaves.iter().enumerate() {
            let p = (HEADER_BYTES + n as u32 * 64) >> 3;
            let far = [9999.0; 3];
            let v = match *leaf {
                Leaf::Pair(q) | Leaf::Two(q) => q,
                Leaf::First([a, b, c]) => [a, b, c, far],
                Leaf::Second([a, b, c]) => [far, a, c, b],
            };
            let (first, second) = ([v[0], v[1], v[2]], [v[1], v[3], v[2]]);
            let mut bits = 0;
            match leaf {
                Leaf::Pair(_) => {
                    bits = 0x80;
                    of.push((Bounds::of(&v), p));
                    triangles.extend([(p | LEAF_PAIR, first), (p | 1 | LEAF_PAIR, second)]);
                }
                Leaf::Two(_) => {
                    of.extend([(Bounds::of(&first), p), (Bounds::of(&second), p | 1)]);
                    triangles.extend([(p, first), (p | 1, second)]);
                }
                Leaf::First(_) => {
                    of.push((Bounds::of(&first), p));
                    triangles.push((p, first));
                }
                Leaf::Second(_) => {
                    of.push((Bounds::of(&second), p | 1));
                    triangles.push((p | 1, second));
                }
            }
            words.extend(v.iter().flatten().map(|x| x.to_bits()));
            words.extend([bits, 0, 0, 0x0909]);
        }
        let t = Tree::over(words, of, halves);
        let base = self.place(&t);
        self.models.push(Model { base, root: t.root, triangles, bytes: 4 * t.words.len(), bounds: t.bounds });
        self.models.len() - 1
    }

    pub fn top(&mut self, instances: &[Instance], halves: Halves) -> usize {
        let mut words = header();
        let (mut of, mut rows) = (Vec::new(), Vec::<Row>::new());
        let mut nodes = Vec::new();
        for (n, i) in instances.iter().enumerate() {
            let model = &self.models[i.model];
            let to_node = inverse(&i.to_world);
            let root = match i.part {
                Part::Whole => model.root,
                Part::Child(k) => {
                    self.words[((model.base - self.at) >> 2) as usize + (model.root as usize >> 3) * 16 + k]
                }
            };
            // The matrix to the world; some have none that a host could use.
            let own = if n % 3 == 2 { [[0.0; 4]; 3] } else { inverse(&to_node) };
            words.extend(own.iter().flatten().map(|x| x.to_bits()));
            words.extend([u32::from(i.mask) << 24, 0, root, (model.base >> 8) as u32]);
            words.extend(to_node.map(|r| r[3].to_bits()));
            words.extend(to_node.iter().flat_map(|r| r[..3].iter().map(|x| x.to_bits())));
            words.extend([u32::from(i.index), 0, 0, 0]);
            let b = model.bounds.0;
            let corners: [V3; 8] = std::array::from_fn(|m| {
                apply(&i.to_world, std::array::from_fn(|a| b[m >> a & 1][a]), 1.0)
            });
            let b = Bounds::of(&corners);
            // A little wider: the matrix and its inverse round apart.
            let room = |x: f32| 0.01 + x.abs() * 1e-5;
            let wide = Bounds([b.0[0].map(|x| x - room(x)), b.0[1].map(|x| x + room(x))]);
            let node = (HEADER_BYTES + n as u32 * 128) >> 3 | 6;
            of.push((wide, node));
            nodes.push((node, i.index, root));
            let row = Row {
                node,
                root,
                model: i.model,
                mask: i.mask,
                index: i.index,
                to_node,
                to_world: inverse(&to_node),
            };
            // One row an index; one a node only where no node of the index
            // has a box for a root.
            let is_box = root & 7 >= 4;
            match rows.iter().position(|r| r.index == i.index && r.root & 7 >= 4) {
                Some(_) => {}
                None if is_box => {
                    rows.retain(|r| r.index != i.index);
                    rows.push(row);
                }
                None => rows.push(row),
            }
        }
        let t = Tree::over(words, of, halves);
        let base = self.place(&t);
        let row_of = nodes.iter().filter_map(|&(node, index, root)| {
            let leaf = |r: &&Row| r.root & 7 < 4 && r.root == root;
            let own = rows.iter().filter(|r| r.index == index).find(leaf);
            let of = own.or_else(|| rows.iter().find(|r| r.index == index))?;
            Some((node, rows.iter().position(|r| r.node == of.node)?))
        });
        let row_of = row_of.collect();
        self.tops.push(Top { base, bytes: 4 * t.words.len(), root: t.root, rows, row_of });
        self.tops.len() - 1
    }

    /// Bottom level `model` as a walk may start from it: a top level with no
    /// rows, for no entry of the ray data.
    pub fn alone(&mut self, model: usize) -> usize {
        let Model { base, root, bytes, .. } = self.models[model];
        self.tops.push(Top { base, bytes, root, rows: Vec::new(), row_of: Vec::new() });
        self.tops.len() - 1
    }

    /// The ray data with the top levels `known` as its entries, their
    /// structures in the slots from [`RAY_FIRST`] on in that order.
    pub fn ray_data(&self, known: &[usize]) -> Vec<u32> {
        let mut w = vec![0u32; AT_REST as usize / 4];
        w[AT_LIMIT as usize / 4] = known.len() as u32;
        w[AT_MARK as usize / 4] = MARK;
        let leaves: Vec<u32> = self
            .models
            .iter()
            .map(|m| {
                let at = 4 * w.len() as u32;
                w.extend(m.triangles.iter().map(|t| t.0));
                w.resize(w.len().next_multiple_of(64), 0);
                at
            })
            .collect();
        for (k, &t) in known.iter().enumerate() {
            let top = &self.tops[t];
            let at = 4 * w.len() as u32;
            let root = top.base + (u64::from(top.root & !7) << 3);
            let entry = (AT_TOPS + TOP_BYTES * k as u32) as usize / 4;
            w[entry..entry + 8].copy_from_slice(&[
                root as u32,
                (root >> 32) as u32,
                top.root,
                at,
                top.rows.len() as u32,
                RAY_FIRST + k as u32,
                1,
                0,
            ]);
            for r in &top.rows {
                let root = self.models[r.model].base + (u64::from(r.root & !7) << 3);
                w.extend([
                    r.node,
                    r.root,
                    root as u32,
                    (root >> 32) as u32,
                    leaves[r.model],
                    u32::from(r.mask),
                    u32::from(r.index),
                    0,
                ]);
            }
            w.resize(w.len().next_multiple_of(64), 0);
        }
        w
    }
}

/// `m` times `p` (a point for `w` 1, a direction for 0).
pub fn apply(m: &M34, p: V3, w: f32) -> V3 {
    m.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3] * w)
}

pub fn inverse(m: &M34) -> M34 {
    let a = m.map(|r| r.map(f64::from));
    let cof = |i: usize, j: usize| {
        let (r, s) = ((i + 1) % 3, (i + 2) % 3);
        let (c, d) = ((j + 1) % 3, (j + 2) % 3);
        a[r][c] * a[s][d] - a[r][d] * a[s][c]
    };
    let det: f64 = (0..3).map(|j| a[0][j] * cof(0, j)).sum();
    std::array::from_fn(|i| {
        let row: [f64; 3] = std::array::from_fn(|j| cof(j, i) / det);
        let t = -(0..3).map(|k| row[k] * a[k][3]).sum::<f64>();
        [row[0] as f32, row[1] as f32, row[2] as f32, t as f32]
    })
}

/// Turned about y by `turn` and x by `lean`, scaled by axis (negative: also
/// mirrored), moved.
pub fn placed(turn: f32, lean: f32, scale: V3, at: V3) -> M34 {
    let ((s, c), (u, v)) = (turn.sin_cos(), lean.sin_cos());
    let r = [[c, s * u, s * v], [0.0, v, -u], [-s, c * u, c * v]];
    std::array::from_fn(|i| {
        [r[i][0] * scale[0], r[i][1] * scale[1], r[i][2] * scale[2], at[i]]
    })
}

/// Where `ray` (origin and direction in the world) meets a triangle of `row`,
/// in doubles: the distance and the three weights of its corners.
pub fn meet(row: &Row, corners: &[V3; 3], origin: V3, dir: V3) -> Option<(f64, [f64; 3])> {
    let m = row.to_node.map(|r| r.map(f64::from));
    let to = |p: V3, w: f64| m.map(|r| (0..3).map(|k| r[k] * f64::from(p[k])).sum::<f64>() + r[3] * w);
    let (o, d) = (to(origin, 1.0), to(dir, 0.0));
    let v = corners.map(|c| c.map(f64::from));
    let sub = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { std::array::from_fn(|k| a[k] - b[k]) };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
    let (e, f, s) = (sub(v[1], v[0]), sub(v[2], v[0]), sub(o, v[0]));
    let h = cross(d, f);
    let det = dot(e, h);
    if det == 0.0 {
        return None;
    }
    let q = cross(s, e);
    let (b, c) = (dot(s, h) / det, dot(d, q) / det);
    Some((dot(f, q) / det, [1.0 - b - c, b, c]))
}
