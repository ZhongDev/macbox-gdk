//! The BVH intersection emulation (`lower::bvh`): a CPU reference of the
//! box and triangle tests with their edge cases, and synthetic GFX10
//! programs running `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`
//! over random nodes and rays on the host GPU and WARP, compared with the
//! reference word for word. The nodes come from a root SRV whose address
//! the program shifts into the descriptor, or from a pointer in root
//! constants; both are title memory (`Lower::memory`) in such a program.

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const INVALID: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct Ray {
    extent: f32,
    origin: [f32; 3],
    dir: [f32; 3],
    inv: [f32; 3],
}

impl Ray {
    fn new(origin: [f32; 3], dir: [f32; 3], extent: f32) -> Self {
        Ray {
            extent,
            origin,
            dir,
            inv: dir.map(|d| 1.0 / d),
        }
    }
}

// ---- the reference, in the lowering's order of operations ----

/// The instruction's four result dwords for the node `w` (its dwords, 28 for
/// a box32 node, 16 otherwise) behind a pointer of type `ty`.
fn intersect(w: &[u32], ty: u32, ray: &Ray) -> [u32; 4] {
    match ty & 7 {
        0..=3 => triangle(w, ty & 7, ray),
        4 => boxes(w, true, ray),
        5 => boxes(w, false, ray),
        _ => [INVALID; 4],
    }
}

fn half(bits: u32) -> f32 {
    let bits = bits & 0xFFFF;
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let (e, m) = ((bits >> 10) & 0x1F, bits & 0x3FF);
    sign * match e {
        0 => m as f32 * 2f32.powi(-24),
        0x1F if m == 0 => f32::INFINITY,
        0x1F => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    }
}

fn boxes(w: &[u32], box16: bool, ray: &Ray) -> [u32; 4] {
    let mut child = [INVALID; 4];
    let mut key = [0f32; 4];
    for i in 0..4 {
        let b: [f32; 6] = std::array::from_fn(|j| {
            if box16 {
                half(w[4 + 3 * i + j / 2] >> (16 * (j % 2)))
            } else {
                f32::from_bits(w[4 + 6 * i + j])
            }
        });
        let (mut nan, mut near, mut far) = (false, 0f32, f32::INFINITY);
        for a in 0..3 {
            let (dlo, dhi) = (b[a] - ray.origin[a], b[3 + a] - ray.origin[a]);
            let (tlo, thi) = (dlo * ray.inv[a], dhi * ray.inv[a]);
            let pos = ray.inv[a] >= 0.0;
            let (mut n, mut x) = if pos { (tlo, thi) } else { (thi, tlo) };
            let (dn, dx) = if pos { (dlo, dhi) } else { (dhi, dlo) };
            if dn == 0.0 && n.is_nan() {
                n = f32::NEG_INFINITY;
            }
            if dx == 0.0 && x.is_nan() {
                x = f32::INFINITY;
            }
            nan |= n.is_nan() || x.is_nan();
            if n > near {
                near = n;
            }
            if x < far {
                far = x;
            }
        }
        if ray.extent < far {
            far = ray.extent;
        }
        if !nan && near <= far {
            child[i] = w[i];
        }
        key[i] = near;
    }
    for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
        if child[b] != INVALID && key[b] < key[a] || child[a] == INVALID {
            child.swap(a, b);
            key.swap(a, b);
        }
    }
    child
}

fn triangle(w: &[u32], ty: u32, ray: &Ray) -> [u32; 4] {
    let vertex = |k: usize| -> [f32; 3] { std::array::from_fn(|j| f32::from_bits(w[3 * k + j])) };
    let [p0, p1, p2] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]][ty as usize].map(vertex);
    let ad = ray.dir.map(f32::abs);
    let x_ge_y = ad[0] >= ad[1];
    let z0 = x_ge_y && ad[0] >= ad[2];
    let z1 = !x_ge_y && ad[1] >= ad[2];
    let by = |v: [f32; 3], k: [usize; 3]| {
        if z0 {
            v[k[0]]
        } else if z1 {
            v[k[1]]
        } else {
            v[k[2]]
        }
    };
    let neg = by(ray.dir, [0, 1, 2]) < 0.0;
    let perm = |v: [f32; 3]| {
        let (x, y, z) = (by(v, [1, 2, 0]), by(v, [2, 0, 1]), by(v, [0, 1, 2]));
        if neg { [y, x, z] } else { [x, y, z] }
    };
    let d = perm(ray.dir);
    let sz = 1.0 / d[2];
    let (sx, sy) = (d[0] * sz, d[1] * sz);
    let sheared = |p: [f32; 3]| {
        let r = perm(std::array::from_fn(|k| p[k] - ray.origin[k]));
        [r[0] - sx * r[2], r[1] - sy * r[2], sz * r[2]]
    };
    let (a, b, c) = (sheared(p0), sheared(p1), sheared(p2));
    let edge = |p: [f32; 3], q: [f32; 3]| p[0] * q[1] - p[1] * q[0];
    let (u, v, ww) = (edge(c, b), edge(a, c), edge(b, a));
    let inside = u >= 0.0 && v >= 0.0 && ww >= 0.0 || u <= 0.0 && v <= 0.0 && ww <= 0.0;
    let det = u + (v + ww);
    let t = (u * a[2] + v * b[2]) + ww * c[2];
    let ahead = det > 0.0 && t >= 0.0 || det < 0.0 && t <= 0.0;
    if !(inside && ahead) {
        return [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0];
    }
    let id = w[15] >> (8 * ty);
    let bary = |s: u32| [u, v, ww].get(s as usize & 3).map_or(0, |x| x.to_bits());
    [t.to_bits(), det.to_bits(), bary(id), bary(id >> 2)]
}

// ---- reference tests ----

/// A box32 node of four boxes (min xyz, max xyz) with children 1..=4.
fn box32(boxes: [[f32; 6]; 4]) -> Vec<u32> {
    let mut w = vec![1, 2, 3, 4];
    w.extend(boxes.iter().flatten().map(|x| x.to_bits()));
    w
}

fn unit(at: f32) -> [f32; 6] {
    [at, -1.0, -1.0, at + 1.0, 1.0, 1.0]
}

/// A box nothing hits (min above max).
const EMPTY: [f32; 6] = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0];

fn along_x() -> Ray {
    Ray::new([0.0; 3], [1.0, 0.0, 0.0], 100.0)
}

#[test]
fn boxes_come_sorted_by_distance_misses_last() {
    let w = box32([unit(30.0), EMPTY, unit(10.0), unit(-5.0)]);
    assert_eq!(boxes(&w, false, &along_x()), [3, 1, INVALID, INVALID]);
    let w = box32([unit(3.0), unit(2.0), unit(1.0), unit(0.0)]);
    assert_eq!(boxes(&w, false, &along_x()), [4, 3, 2, 1]);
}

#[test]
fn equal_distances_keep_the_networks_order() {
    let w = box32([unit(5.0); 4]);
    assert_eq!(boxes(&w, false, &along_x()), [1, 2, 3, 4]);
    // An invalid first child moves, which reorders equal ones.
    let w = box32([EMPTY, unit(5.0), unit(5.0), unit(5.0)]);
    assert_eq!(boxes(&w, false, &along_x()), [3, 2, 4, INVALID]);
    // A box around the origin is at distance 0, as one that starts there.
    let w = box32([unit(0.0), unit(-0.5), EMPTY, EMPTY]);
    assert_eq!(boxes(&w, false, &along_x()), [1, 2, INVALID, INVALID]);
}

#[test]
fn a_ray_parallel_to_a_slab_hits_only_between_its_planes() {
    // Direction 0 along y and z: inverses +-inf.
    for dir in [[1.0, 0.0, 0.0], [1.0, -0.0, -0.0]] {
        let ray = Ray::new([0.0; 3], dir, 100.0);
        let inside = [2.0, -1.0, -1.0, 3.0, 1.0, 1.0];
        let outside = [2.0, 0.5, -1.0, 3.0, 1.0, 1.0];
        // The origin on a plane (0 * inf): conservatively inside.
        let on_min = [2.0, 0.0, -1.0, 3.0, 1.0, 1.0];
        let on_max = [2.0, -1.0, -1.0, 3.0, 1.0, 0.0];
        let w = box32([inside, outside, on_min, on_max]);
        assert_eq!(boxes(&w, false, &ray), [1, 4, 3, INVALID], "{dir:?}");
    }
}

#[test]
fn extent_and_origin_bound_the_interval_inclusively() {
    let ray = Ray::new([0.0; 3], [1.0, 0.0, 0.0], 10.0);
    let w = box32([unit(10.0), unit(10.5), unit(-1.0), unit(-2.0)]);
    // At the extent: a hit; behind the origin, touching it: a hit at 0.
    assert_eq!(boxes(&w, false, &ray), [3, 1, INVALID, INVALID]);
    let w = box32([unit(-3.0), [0.0; 6], EMPTY, EMPTY]);
    // Entirely behind; a point box at the origin.
    assert_eq!(boxes(&w, false, &ray), [2, INVALID, INVALID, INVALID]);
    // A NaN extent bounds nothing.
    let ray = Ray::new([0.0; 3], [1.0, 0.0, 0.0], f32::NAN);
    let w = box32([unit(1e30), EMPTY, EMPTY, EMPTY]);
    assert_eq!(boxes(&w, false, &ray), [1, INVALID, INVALID, INVALID]);
}

#[test]
fn nan_bounds_miss() {
    let mut nan_min = unit(1.0);
    nan_min[0] = f32::NAN;
    let mut nan_max = unit(2.0);
    nan_max[5] = f32::NAN;
    let w = box32([nan_min, nan_max, unit(3.0), EMPTY]);
    assert_eq!(boxes(&w, false, &along_x()), [3, INVALID, INVALID, INVALID]);
    let mut ray = along_x();
    ray.origin[1] = f32::NAN;
    assert_eq!(boxes(&w, false, &ray), [INVALID; 4]);
}

#[test]
fn box16_holds_halves_in_pairs() {
    // minx|miny, minz|maxx, maxy|maxz; 2.0 = 0x4000, 3.0 = 0x4200,
    // -1.0 = 0xBC00, 1.0 = 0x3C00.
    let b = [0xBC00_4000, 0x4200_BC00, 0x3C00_3C00];
    let mut w = vec![7, 8, 9, 10];
    for k in 0..4 {
        w.extend(if k == 1 { b } else { [0x3C00_3C00, 0x3C00, 0] });
    }
    assert_eq!(intersect(&w, 4, &along_x()), [8, INVALID, INVALID, INVALID]);
}

/// A triangle node of `v` as vertices V0..V2 (type 0), triangle id 9.
fn tri0(v: [[f32; 3]; 3]) -> Vec<u32> {
    let mut w: Vec<u32> = v.iter().flatten().map(|x| x.to_bits()).collect();
    w.resize(15, 0);
    w.push(9);
    w
}

fn ratio(r: [u32; 4]) -> (f32, f32, f32, f32) {
    let f = r.map(f32::from_bits);
    (f[0] / f[1], f[2] / f[1], f[3] / f[1], f[1])
}

#[test]
fn a_triangle_returns_t_and_barycentrics_over_one_denominator() {
    let ray = Ray::new([0.25, 0.25, -1.0], [0.0, 0.0, 1.0], 100.0);
    let v = [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]];
    let (t, i, j, det) = ratio(triangle(&tri0(v), 0, &ray));
    assert_eq!((t, i, j), (3.0, 0.25, 0.25));
    // The ray runs along (V1 - V0) x (V2 - V0): a back face.
    assert!(det < 0.0);
    let (_, _, _, det) = ratio(triangle(&tri0([v[0], v[2], v[1]]), 0, &ray));
    assert!(det > 0.0);
    // Behind the origin: a miss; no extent test.
    let mut back = ray;
    back.origin[2] = 3.0;
    assert_eq!(
        triangle(&tri0(v), 0, &back),
        [0x7F80_0000, 0x3F80_0000, 0, 0]
    );
    let mut short = ray;
    short.extent = 1.0;
    assert_eq!(ratio(triangle(&tri0(v), 0, &short)).0, 3.0);
}

#[test]
fn parallel_rays_zero_area_and_nan_miss() {
    let miss = [0x7F80_0000, 0x3F80_0000, 0, 0];
    let v = [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]];
    // In the triangle's plane, through it.
    let ray = Ray::new([-1.0, 0.25, 2.0], [1.0, 0.0, 0.0], 100.0);
    assert_eq!(triangle(&tri0(v), 0, &ray), miss);
    let ray = Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
    // A degenerate triangle whose segment the ray crosses.
    let line = [[-1.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 0.0, 2.0]];
    assert_eq!(triangle(&tri0(line), 0, &ray), miss);
    let point = [[0.0, 0.0, 2.0]; 3];
    assert_eq!(triangle(&tri0(point), 0, &ray), miss);
    let mut nan = v;
    nan[1][0] = f32::NAN;
    assert_eq!(triangle(&tri0(nan), 0, &ray), miss);
}

#[test]
fn shared_edges_and_vertices_leave_no_gap() {
    // A fan of triangles around the origin's projection: a ray through the
    // shared vertex or along a shared edge hits on both sides of it.
    let ray = Ray::new([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 100.0);
    let hub = [0.0, 0.0, 1.0];
    let rim: Vec<[f32; 3]> = (0..6)
        .map(|k| {
            let a = k as f32 * std::f32::consts::FRAC_PI_3;
            [a.cos(), a.sin(), 1.0]
        })
        .collect();
    let mut hits = 0;
    for k in 0..6 {
        let r = triangle(&tri0([hub, rim[k], rim[(k + 1) % 6]]), 0, &ray);
        hits += usize::from(f32::from_bits(r[0]).is_finite());
    }
    assert_eq!(hits, 6);
    // Random points on the shared diagonal of a quad hit at least one half,
    // and the halves agree where both hit.
    let (p, q) = ([0.3f32, -0.7, 1.0], [-0.9f32, 0.6, 1.3]);
    let (s, t) = ([1.1f32, 0.9, 0.7], [-1.2f32, -0.8, 1.1]);
    let mut rng = Rng(0x1234_5678);
    for _ in 0..10_000 {
        let k = rng.unit();
        let at: [f32; 3] = std::array::from_fn(|i| p[i] + k * (q[i] - p[i]));
        let o = [rng.unit() - 0.5, rng.unit() - 0.5, -2.0];
        let d: [f32; 3] = std::array::from_fn(|i| at[i] - o[i]);
        let ray = Ray::new(o, d, 100.0);
        let one = triangle(&tri0([p, q, s]), 0, &ray);
        let two = triangle(&tri0([q, p, t]), 0, &ray);
        let hit = |r: [u32; 4]| f32::from_bits(r[0]).is_finite();
        assert!(hit(one) || hit(two), "{ray:?}");
    }
}

#[test]
fn the_triangle_id_names_vertices_and_barycentrics() {
    let ray = Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
    // V0..V4: V1, V3, V2 (type 1) and V2, V4, V0 (type 3) cover the origin.
    let v: [[f32; 3]; 5] = [
        [-1.0, 3.0, 1.0],
        [-1.0, -1.0, 1.0],
        [3.0, -1.0, 1.0],
        [1.0, 3.0, 1.0],
        [-4.0, -4.0, 1.0],
    ];
    let mut w: Vec<u32> = v.iter().flatten().map(|x| x.to_bits()).collect();
    // Type 1: I from 2, J from 1; type 3: I from 0, J from 3 (undefined).
    w.push((2 | 1 << 2) << 8 | (3 << 2) << 24);
    let r = triangle(&w, 1, &ray);
    let (b1, b2) = (f32::from_bits(r[2]), f32::from_bits(r[3]));
    let plain = {
        let mut p = w.clone();
        p[15] = 9 << 8;
        triangle(&p, 1, &ray)
    };
    assert_eq!((r[0], r[1]), (plain[0], plain[1]));
    assert_eq!((b1.to_bits(), b2.to_bits()), (plain[3], plain[2]));
    let r = triangle(&w, 3, &ray);
    assert!(f32::from_bits(r[0]).is_finite());
    assert_eq!(r[3], 0);
    // Weights sum to the denominator: the first vertex's from source 0.
    let f = r.map(f32::from_bits);
    let i = triangle(
        &{
            let mut p = w.clone();
            p[15] = (1 | 2 << 2) << 24;
            p
        },
        3,
        &ray,
    )
    .map(f32::from_bits);
    assert!((f[2] + i[2] + i[3] - f[1]).abs() <= 1e-5 * f[1].abs());
    // Types 2 and 3 read V4 from byte 48; types 6 and 7 return nothing.
    assert_eq!(intersect(&w, 6, &ray), [INVALID; 4]);
    assert_eq!(intersect(&w, 7, &ray), [INVALID; 4]);
}

#[test]
fn the_denominators_sign_and_ratios_match_moller_trumbore() {
    let mut rng = Rng(42);
    let mut hits = 0;
    for _ in 0..20_000 {
        let v: [[f32; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| rng.unit() * 4.0 - 2.0));
        let o: [f32; 3] = std::array::from_fn(|_| rng.unit() * 4.0 - 2.0);
        let d: [f32; 3] = std::array::from_fn(|_| rng.unit() * 2.0 - 1.0);
        let ray = Ray::new(o, d, 100.0);
        let r = triangle(&tri0(v), 0, &ray);
        // Moller-Trumbore in f64: det = (d x e2) . e1, the hardware's sign.
        let f = |a: [f32; 3]| a.map(f64::from);
        let (v0, v1, v2, o, d) = (f(v[0]), f(v[1]), f(v[2]), f(o), f(d));
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (e1, e2, e3) = (sub(v1, v0), sub(v2, v0), sub(o, v0));
        let (s1, s2) = (cross(d, e2), cross(e3, e1));
        let det = dot(s1, e1);
        let (t, i, j) = (dot(e2, s2) / det, dot(e3, s1) / det, dot(d, s2) / det);
        let inside = i > 1e-4 && j > 1e-4 && i + j < 1.0 - 1e-4 && t > 1e-4 && det.abs() > 1e-3;
        let outside = i < -1e-4 || j < -1e-4 || i + j > 1.0 + 1e-4 || t < -1e-4;
        let ours = ratio(r);
        if inside {
            hits += 1;
            assert!(ours.0.is_finite(), "{v:?} {ray:?}");
            assert_eq!(ours.3 > 0.0, det > 0.0);
            for (a, b) in [(ours.0, t), (ours.1, i), (ours.2, j)] {
                assert!((f64::from(a) - b).abs() < 1e-3 * (1.0 + b.abs()), "{a} {b}");
            }
        } else if outside {
            assert!(!ours.0.is_finite(), "{v:?} {ray:?}");
        }
    }
    assert!(hits > 500, "{hits}");
}

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// In [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 24) as f32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    /// A multiple of 1/64 in [-range, range].
    fn grid(&mut self, range: f32) -> f32 {
        let n = (range * 64.0) as u32;
        (self.below(2 * n + 1) as f32 - n as f32) / 64.0
    }
}

// ---- the lowering on the GPU ----

/// SOP1 `s_mov_b32 sdst, src0`.
fn s_mov(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | u32::from(sdst) << 16 | 0x03 << 8 | u32::from(src0)
}

/// SOP2 `op sdst, src0, src1`.
fn sop2(op: u32, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
}

const LITERAL: u8 = 255;

/// A synthetic wave32 program of 256 threads: lane n reads its ray from the
/// root SRV at s[0:1] (16 dwords at byte 64n: pointer, extent, origin,
/// direction, inverse direction, pointer high), intersects it with a
/// descriptor based at that SRV, and stores the four dwords to the raw UAV
/// at table entry 0 (s2), at byte 16n.
fn program(wide: bool) -> Vec<u32> {
    let global_load_x4 =
        |vdst: u32, offset: u32| [0x37 << 26 | 0x0E << 18 | 2 << 14 | offset, 1 | vdst << 24];
    let mut w = vec![
        s_mov(3, 0x80),
        // s_load_dwordx4 s[8:11], s[2:3], 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2 >> 1,
        125 << 25,
        // v_lshlrev_b32 v1, 6, v0
        0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 6),
    ];
    for (k, v) in [2, 6, 10].into_iter().enumerate() {
        w.extend(global_load_x4(v, 16 * k as u32));
    }
    w.extend([
        sop2(0x21, 12, 0, 128 + 8),  // s_lshr_b64 s[12:13], s[0:1], 8
        sop2(0x10, 13, 13, LITERAL), // s_or_b32 s13, s13, 0x80000000
        0x8000_0000,
        s_mov(14, 193), // -1
        // Type 8, barycentrics, the page-size hint, no bound.
        s_mov(15, LITERAL),
        8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
    ]);
    // Result v[20:23], descriptor s[12:15].
    let rest = 20 << 8 | (12 >> 2) << 16;
    if wide {
        // NSA: pointer low, high, then the ray from v3.
        let regs = [2u32, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        w.extend([0xF19C_9F07, rest | regs[0]]);
        for k in 0..3 {
            let reg = |j: usize| regs.get(1 + 4 * k + j).map_or(0, |r| r << (8 * j));
            w.push((0..4).map(reg).fold(0, |a, b| a | b));
        }
    } else {
        w.extend([0xF198_9F01, rest | 2]);
    }
    w.extend([
        // v_lshlrev_b32 v1, 4, v0
        0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 4),
        // buffer_store_dwordx4 v[20:23], v1, s[8:11], 0 offen
        0x38 << 26 | 0x1E << 18 | 1 << 12,
        0x80 << 24 | (8 >> 2) << 16 | 20 << 8 | 1,
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// The program, lowered with the Mac line's settings `mac`.
fn build_with(wide: bool, memory: bool, mac: lower::Mac) -> HostShader {
    build_code(&program(wide), 3 << 1, memory, mac)
}

/// The shader of a 256-thread wave32 program `code` with `COMPUTE_PGM_RSRC2`
/// `rsrc2`, the layout of [`program`]'s: its BVH in the root SRV, or with
/// `memory` at a pointer in root constants.
fn build_code(code: &[u32], rsrc2: u32, memory: bool, mac: lower::Mac) -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: if memory {
                    RootType::Constants
                } else {
                    RootType::Descriptor
                },
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 1,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 1,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [256, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    assert_eq!(
        res.descriptors
            .iter()
            .any(|d| matches!(d.source, resource::Source::Built { .. })),
        !memory,
        "the BVH's base traced to the root SRV, or read from the operand"
    );
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        view_marks: false,
    })
    .expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_srv_bytes: lowered.root_srv_bytes,
        memory: lowered.memory,
        memory_writes: lowered.memory_writes,
        view_addresses: lowered.view_addresses,
        heap: lowered.heap,
        heap_writes: lowered.heap_writes,
        view_marks: lowered.view_marks,
        host_reads: Default::default(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

const LANES: usize = 256;

/// f16 bits of a multiple of 1/16 in [-64, 64] (exact).
fn to_half(x: f32) -> u32 {
    if x == 0.0 {
        return 0;
    }
    let bits = x.to_bits();
    if !x.is_finite() {
        return (bits >> 16 & 0x8000) | if x.is_nan() { 0x7E00 } else { 0x7C00 };
    }
    let e = (bits >> 23 & 0xFF) as i32 - 127 + 15;
    (bits >> 16 & 0x8000) | (e as u32) << 10 | (bits >> 13 & 0x3FF)
}

/// One random case: the node's dwords (32), its pointer type, the ray.
fn case(rng: &mut Rng) -> (Vec<u32>, u32, Ray) {
    // The dominant direction component a power of two (exact shear), the
    // others smaller; now and then 0 (inverse +-inf).
    let kz = rng.below(3) as usize;
    let big =
        [0.5f32, 1.0, 2.0][rng.below(3) as usize] * if rng.below(2) == 0 { 1.0 } else { -1.0 };
    let dir: [f32; 3] = std::array::from_fn(|k| match k {
        _ if k == kz => big,
        _ if rng.below(6) == 0 => [0.0, -0.0][rng.below(2) as usize],
        _ => rng.grid(big.abs()),
    });
    let origin: [f32; 3] = std::array::from_fn(|_| rng.grid(8.0));
    let extent = [f32::INFINITY, 5.0, 40.0, rng.grid(64.0).abs()][rng.below(4) as usize];
    let ray = Ray::new(origin, dir, extent);
    let near = |rng: &mut Rng| -> [f32; 3] {
        let t = rng.grid(24.0);
        std::array::from_fn(|k| ((origin[k] + t * dir[k]) * 16.0).round() / 16.0 + rng.grid(1.0))
    };
    let mut w: Vec<u32> = (0..28).map(|_| rng.next()).collect();
    let ty = match rng.below(20) {
        0 => 6 + rng.below(2),
        1..=7 => 5,
        8..=11 => 4,
        _ => rng.below(4),
    };
    match ty {
        4 | 5 => {
            for i in 0..4 {
                let c = near(rng);
                let mut b: [f32; 6] = std::array::from_fn(|j| {
                    let s = rng.grid(2.0);
                    if j < 3 {
                        c[j] - s.abs()
                    } else {
                        c[j - 3] + s.abs()
                    }
                });
                match rng.below(8) {
                    // Inverted: empty.
                    0 => b.swap(0, 3),
                    // A plane through the origin (rays with a zero direction
                    // component lie in it).
                    1 => b[rng.below(6) as usize] = origin[rng.below(3) as usize],
                    // A NaN or infinite plane (empty children hold such boxes).
                    2 => b[rng.below(6) as usize] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][rng.below(3) as usize],
                    _ => {}
                }
                if ty == 4 {
                    let h = b.map(|x| to_half((x * 16.0).round() / 16.0));
                    w[4 + 3 * i] = h[0] | h[1] << 16;
                    w[5 + 3 * i] = h[2] | h[3] << 16;
                    w[6 + 3 * i] = h[4] | h[5] << 16;
                } else {
                    for (j, x) in b.iter().enumerate() {
                        w[4 + 6 * i + j] = x.to_bits();
                    }
                }
            }
        }
        0..=3 => {
            let c = near(rng);
            let mut v: [[f32; 3]; 5] = std::array::from_fn(|_| c.map(|x| x + rng.grid(3.0)));
            if rng.below(2) == 0 {
                // The tested triangle's centroid on the ray: a hit unless behind.
                let [p, q, r] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]][ty as usize];
                v[r] = std::array::from_fn(|k| 3.0 * c[k] - v[p][k] - v[q][k]);
            }
            for (k, x) in v.iter().flatten().enumerate() {
                w[k] = x.to_bits();
            }
            if rng.below(10) == 0 {
                // A zero-area triangle.
                w.copy_within(0..3, 3);
            }
        }
        _ => {}
    }
    (w, ty, ray)
}

fn run_cases(wide: bool, batches: usize, memory: bool) {
    run_cases_with(wide, batches, memory, false);
}

/// [`run_cases`]; with `miss`, the lowering of `lower::Mac::bvh_miss`,
/// against every node's miss.
fn run_cases_with(wide: bool, batches: usize, memory: bool, miss: bool) {
    run_cases_mac(wide, batches, memory, lower::Mac { bvh_miss: miss, ..Default::default() });
}

/// [`run_cases`] with the Mac line's settings `mac`.
fn run_cases_mac(wide: bool, batches: usize, memory: bool, mac: lower::Mac) {
    let mut rng = Rng(if wide { 77 } else { 7 });
    let batches = batches_of(batches, || case(&mut rng));
    run_batches(wide, &batches, memory, mac);
}

/// A node's dwords, its pointer type and the ray: one lane's work.
type Case = (Vec<u32>, u32, Ray);

fn batches_of(n: usize, mut case: impl FnMut() -> Case) -> Vec<Vec<Case>> {
    (0..n).map(|_| (0..LANES).map(|_| case()).collect()).collect()
}

/// `batches` through the lowering with the settings `mac` on each host GPU,
/// against the reference.
fn run_batches(wide: bool, batches: &[Vec<Case>], memory: bool, mac: lower::Mac) {
    let miss = mac.bvh_miss;
    for (label, out) in results(wide, batches, memory, mac) {
        let (mut hits, mut tris) = (0, 0);
        for (cases, out) in batches.iter().zip(&out) {
            for (n, (w, ty, ray)) in cases.iter().enumerate() {
                let want = if miss { missed(*ty) } else { intersect(w, *ty, ray) };
                let got = &out[4 * n..4 * n + 4];
                assert_eq!(got, want, "{label}: type {ty}, {ray:?}, node {w:08x?}");
                match ty {
                    0..=3 => tris += usize::from(f32::from_bits(want[0]).is_finite()),
                    4 | 5 => hits += want.iter().filter(|&&c| c != INVALID).count(),
                    _ => {}
                }
            }
        }
        eprintln!("{label}: equal ({hits} boxes and {tris} triangles hit)");
    }
}

/// What each host GPU (at least one) gives for `batches`: four dwords a
/// lane, a batch at a time.
fn results(wide: bool, batches: &[Vec<Case>], memory: bool, mac: lower::Mac) -> Vec<(&'static str, Vec<Vec<u32>>)> {
    let shader = build_with(wide, memory, mac);
    // A program with the BVH instruction reads its root SRV as title
    // memory too.
    assert!(shader.memory);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match (u.root, u.slot) {
                (RootType::Table, 1) => 0,
                (RootType::Constants, 0) if memory => (TITLE >> (32 * u.dword)) as u32,
                (RootType::Descriptor, 0) if !memory => (TITLE >> (32 * u.dword)) as u32,
                _ => panic!("{u:?}"),
            };
        }
        let run = |cases: &Vec<Case>| {
            // Rays, then the nodes, 128 bytes each.
            let nodes = (LANES * 64) as u32;
            let mut data = vec![0u32; LANES * 16 + LANES * 32];
            for (n, (w, ty, ray)) in cases.iter().enumerate() {
                let ptr = (nodes + 128 * n as u32) >> 3 | ty;
                let r = &mut data[16 * n..16 * n + 12];
                r[0] = ptr;
                r[1] = ray.extent.to_bits();
                for k in 0..3 {
                    r[2 + k] = ray.origin[k].to_bits();
                    r[5 + k] = ray.dir[k].to_bits();
                    r[8 + k] = ray.inv[k].to_bits();
                }
                let at = LANES * 16 + 32 * n;
                data[at..at + 28].copy_from_slice(w);
            }
            let roots = vec![
                (0, Root::Constants(ud.clone())),
                (1, Root::View { srv: true, data: page_table(1, 3) }),
                (2, Root::Uav(2 * 4096 / 32)),
            ];
            let views = [
                View::RawUav((LANES * 4) as u32),
                View::Memory(&data),
                View::Pair,
                View::NullPair,
                View::Pair,
            ];
            let work = Dispatch { roots, views: &views, samplers: &[], groups: [1, 1, 1] };
            let mut out = host
                .dispatch(&root, &pso, &work)
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            out.swap_remove(0)
        };
        ran.push((label, batches.iter().map(run).collect()));
    }
    assert!(!ran.is_empty(), "neither hardware nor WARP SM 6.6 device available");
    ran
}

/// A box node under an extreme ray: directions and inverses that are NaN,
/// infinite or 0, an extent that is NaN, negative or 0, origins on planes,
/// and children whose pointer is all ones though their box is hit.
fn extreme_case(rng: &mut Rng) -> Case {
    let (mut w, ty, mut ray) = std::iter::repeat_with(|| case(rng)).find(|c| c.1 == 4 || c.1 == 5).expect("a box node");
    const ODD: [f32; 5] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
    for k in 0..3 {
        if rng.below(3) == 0 {
            ray.dir[k] = ODD[rng.below(5) as usize];
            ray.inv[k] = 1.0 / ray.dir[k];
        }
        if rng.below(8) == 0 {
            // An inverse the program did not divide for.
            ray.inv[k] = ODD[rng.below(5) as usize];
        }
        if rng.below(4) == 0 {
            // A plane on the origin, in the first box.
            let x = if ty == 4 { half(w[4 + k / 2] >> (16 * (k % 2))) } else { f32::from_bits(w[4 + k]) };
            ray.origin[k] = if x.is_finite() { x } else { ODD[rng.below(5) as usize] };
        }
    }
    if rng.below(4) == 0 {
        ray.extent = [f32::NAN, -1.0, 0.0, -0.0, f32::NEG_INFINITY][rng.below(5) as usize];
    }
    for child in &mut w[..4] {
        if rng.below(4) == 0 {
            *child = INVALID;
        }
    }
    (w, ty, ray)
}

/// What `lower::Mac::bvh_miss` gives for a node behind a pointer of type
/// `ty`: a triangle's miss, else no child.
fn missed(ty: u32) -> [u32; 4] {
    match ty & 7 {
        0..=3 => [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0],
        _ => [INVALID; 4],
    }
}

/// With `Mac::bvh_miss` (`MACBOX_BVH_MISS`) every node misses, whatever
/// it holds, in both pointer widths and from title memory.
#[test]
fn with_bvh_miss_every_node_misses_on_the_gpu() {
    run_cases_with(false, 2, false, true);
    run_cases_with(true, 2, false, true);
    run_cases_with(false, 2, true, true);
}

#[test]
fn intersections_on_the_gpu_equal_the_reference() {
    run_cases(false, 16, false);
}

#[test]
fn intersections_with_64_bit_pointers_on_the_gpu_equal_the_reference() {
    run_cases(true, 8, false);
}

/// With `Mac::no_bvh_node_guard` (`MACBOX_BVH_NODE_GUARD=0`) every lane
/// reads its node, as before: the same results.
#[test]
fn intersections_reading_every_node_on_the_gpu_equal_the_reference() {
    let mac = lower::Mac { no_bvh_node_guard: true, ..Default::default() };
    run_cases_mac(false, 4, false, mac);
    run_cases_mac(true, 4, true, mac);
}

/// Box nodes under extreme rays ([`extreme_case`]) give the reference's
/// children, in the shorter box test (the default) and the longer one
/// (`Mac::no_bvh_short_box`, `MACBOX_BVH_SHORT_BOX=0`).
#[test]
fn boxes_under_extreme_rays_on_the_gpu_equal_the_reference() {
    let mut rng = Rng(0xE7);
    let batches = batches_of(16, || extreme_case(&mut rng));
    let hit = |(w, ty, ray): &Case| intersect(w, *ty, ray) != [INVALID; 4];
    let hits = batches.iter().flatten().filter(|c| hit(c)).count();
    let undefined = |r: &Ray| r.inv.iter().any(|x| x.is_nan());
    let odd = batches.iter().flatten().filter(|c| undefined(&c.2)).count();
    assert!(hits > 400 && odd > 400, "{hits} nodes hit, {odd} NaN inverses");
    for no_bvh_short_box in [false, true] {
        run_batches(false, &batches, false, lower::Mac { no_bvh_short_box, ..Default::default() });
    }
    // Also from title memory behind 64-bit pointers, and in the test every
    // lane reads its node for.
    run_batches(true, &batches, true, Default::default());
    run_batches(false, &batches, false, lower::Mac { no_bvh_node_guard: true, ..Default::default() });
}

/// The shorter box test and the longer one give the same words for planes,
/// origins, inverses, extents and pointers of any bits at all, numbers the
/// host may flush to 0 among them (why no reference is asked).
#[test]
fn the_two_box_tests_agree_on_any_bits_on_the_gpu() {
    let batches = any_bits(0xB1, 64);
    let of = |no_bvh_short_box| results(false, &batches, false, lower::Mac { no_bvh_short_box, ..Default::default() });
    let (short, long) = (of(false), of(true));
    for ((label, short), (_, long)) in short.iter().zip(&long) {
        let hits = long.iter().flatten().filter(|&&w| w != INVALID).count();
        assert!(hits > 1000, "{label}: {hits} children hit");
        for (b, cases) in batches.iter().enumerate() {
            for (n, (w, ty, ray)) in cases.iter().enumerate() {
                let at = 4 * n..4 * n + 4;
                assert_eq!(short[b][at.clone()], long[b][at], "{label}: type {ty}, {ray:?}, node {w:08x?}");
            }
        }
        eprintln!("{label}: equal ({hits} children hit)");
    }
}

/// `n` batches of box nodes and rays of any bits at all
/// ([`the_two_box_tests_agree_on_any_bits_on_the_gpu`]).
fn any_bits(seed: u64, n: usize) -> Vec<Vec<Case>> {
    let mut rng = Rng(seed);
    // Any bits, or near each other: one exponent, or tiny.
    let mut word = move |like: u32| match rng.below(8) {
        0 => rng.next(),
        1 => rng.next() & 0x807F_FFFF,
        2 => [0x7FC0_0000, 0x7F80_0000, 0xFF80_0000, 0, 0x8000_0000, INVALID][rng.below(6) as usize],
        _ => like & 0xFF80_0000 | rng.next() & 0x807F_FFFF,
    };
    batches_of(n, || {
        let like = [0x3F80_0000, 0x4000_0000, 0x0080_0000, 0x7E80_0000][(word(0) & 3) as usize];
        let mut w: Vec<u32> = (0..28).map(|_| word(like)).collect();
        let ty = 4 + (word(0) & 1);
        if word(0) & 3 != 0 {
            // In order, so that some are hit.
            for i in 0..4 {
                for a in 0..3 {
                    let (lo, hi) = (4 + 6 * i + a, 7 + 6 * i + a);
                    if f32::from_bits(w[lo]) > f32::from_bits(w[hi]) {
                        w.swap(lo, hi);
                    }
                }
            }
        }
        let mut three = || std::array::from_fn(|_| f32::from_bits(word(like)));
        let (origin, dir, inv) = (three(), three(), three());
        (w, ty, Ray { extent: f32::from_bits(word(0x7F00_0000)), origin, dir, inv })
    })
}

/// Mac (`Mac::bvh_record_lookup`, `lower::record`): reads of a ray's
/// three parts and of its node through the lookup of the page last looked
/// up give the words they give without, on the GPU: random nodes of every
/// type in one wave (and pointers of all ones, a node no copy holds),
/// box nodes under extreme rays (NaN, infinite and zero directions and
/// inverses, extents NaN, negative or 0, origins on planes, children of
/// all ones whose box is hit) and box nodes and rays of any bits (NaN
/// planes beside valid children, denormals); 32- and 64-bit pointers, a
/// root SRV's address or a pointer in root constants, the node guarded or
/// not, read misses marked or not, four dwords a call or one.
#[test]
fn the_record_lookup_gives_the_same_words_on_the_gpu() {
    let mut rng = Rng(0x2EC0);
    let mut batches = batches_of(6, || {
        let (w, ty, ray) = case(&mut rng);
        // Now and then a pointer of all ones (type 7: no node read but
        // where every lane reads, and then in no copy).
        let ty = if rng.below(16) == 0 { u32::MAX } else { ty };
        (w, ty, ray)
    });
    batches.extend(batches_of(6, || extreme_case(&mut rng)));
    batches.extend(any_bits(0x2EC1, 6));
    let title = lower::Mac { wide_loads: true, drop_read_miss_marks: true, ..Default::default() };
    let macs = [
        lower::Mac::default(),
        title,
        lower::Mac { no_bvh_node_guard: true, ..title },
        lower::Mac { no_bvh_node_guard: true, ..Default::default() },
    ];
    for (wide, memory) in [(false, true), (true, true), (false, false), (true, false)] {
        for mac in macs {
            let label = format!(
                "64-bit {wide}, pointer in constants {memory}, node guard {}, wide loads {}",
                !mac.no_bvh_node_guard, mac.wide_loads
            );
            let with = lower::Mac { bvh_record_lookup: true, ..mac };
            // Rays read from title memory: the second and third parts and
            // the node take the first part's lookup. A root SRV's rays are
            // read through its view, the node alone from title memory.
            let changed = build_with(wide, memory, with).dxil != build_with(wide, memory, mac).dxil;
            assert_eq!(changed, memory, "{label}: the translation changes");
            let off = results(wide, &batches, memory, mac);
            let on = results(wide, &batches, memory, with);
            for ((host, off), (_, on)) in off.iter().zip(&on) {
                for (b, cases) in batches.iter().enumerate() {
                    for (n, (w, ty, ray)) in cases.iter().enumerate() {
                        let at = 4 * n..4 * n + 4;
                        assert_eq!(on[b][at.clone()], off[b][at], "{label}, {host}: type {ty}, {ray:?}, node {w:08x?}");
                    }
                }
                let hits = on.iter().flatten().filter(|&&w| w != INVALID).count();
                eprintln!("{label}, {host}: equal ({hits} words not 0xffffffff)");
            }
        }
    }
}

/// With title-memory loads four dwords a call (`Mac::wide_loads`), the
/// rays' loads with selects instead of a branch for offsets that would wrap
/// (`Mac::bvh_wide_shift`, `MACBOX_BVH_WIDE_SHIFT=1`) give the reference's
/// words and the default's, bit for bit: random nodes of every type mixed
/// in a wave and extreme rays (NaN, infinite and zero directions and
/// inverses, origins on planes, odd extents, children all ones), behind
/// 32- and 64-bit pointers, from a root view and at a pointer in root
/// constants, with the node guard and without, in either box test. (The
/// node reads themselves do not change: `bvh::raw_dwords`.)
#[test]
fn intersections_with_the_wide_shift_on_the_gpu_equal_the_default() {
    let mut rng = Rng(0x5F);
    let mut batches = batches_of(4, || case(&mut rng));
    batches.extend(batches_of(4, || extreme_case(&mut rng)));
    let mut compared = 0;
    for wide in [false, true] {
        for memory in [false, true] {
            for (no_bvh_node_guard, no_bvh_short_box) in [(false, false), (true, false), (false, true)] {
                let mac = |bvh_wide_shift| lower::Mac {
                    wide_loads: true,
                    bvh_wide_shift,
                    no_bvh_node_guard,
                    no_bvh_short_box,
                    ..Default::default()
                };
                let label = format!("64-bit {wide}, at a pointer {memory}, unguarded {no_bvh_node_guard}, long box {no_bvh_short_box}");
                run_batches(wide, &batches, memory, mac(true));
                let (plain, shift) = (results(wide, &batches, memory, mac(false)), results(wide, &batches, memory, mac(true)));
                for ((device, plain), (_, shift)) in plain.iter().zip(&shift) {
                    for (b, cases) in batches.iter().enumerate() {
                        for (n, (w, ty, ray)) in cases.iter().enumerate() {
                            let at = 4 * n..4 * n + 4;
                            assert_eq!(shift[b][at.clone()], plain[b][at], "{label}, {device}: type {ty}, {ray:?}, node {w:08x?}");
                        }
                    }
                    compared += 1;
                }
            }
        }
    }
    assert!(compared >= 12, "{compared} runs compared");
}

/// The title address of the rays and nodes in the title-memory runs.
const TITLE: u64 = 0x12_3450_0000;

/// The page table (`emit` "Title memory") for one copy of title memory at
/// [`TITLE`] (under 64 KiB) with its views at heap index `view`, the null
/// pair at `null`.
fn page_table(view: u32, null: u32) -> Vec<u32> {
    let (hi, lo) = ((TITLE >> 32) as u32, TITLE as u32);
    let mut t = vec![0u32; 4096];
    t[(hi << 4 | lo >> 28) as usize] = 1;
    for _ in 0..2 * 4096 {
        t.extend([null, 0]);
    }
    let entry = 4096 + 2 * (4096 + (lo >> 16 & 0xFFF) as usize);
    t[entry..entry + 2].copy_from_slice(&[view, lo]);
    t
}

/// The BVH at a pointer the program has in root constants: nodes (and
/// rays) read through title memory.
#[test]
fn intersections_on_nodes_in_title_memory_equal_the_reference() {
    run_cases(false, 4, true);
    run_cases(true, 4, true);
}

/// A box32 node in the last 64 bytes of a 64 KiB page has its last 48
/// bytes in the next page, here another copy's: lanes whose node crosses
/// look its tail up again (`Lower::raw_load_past`), the others read theirs
/// through their node's first lookup; both equal the reference.
#[test]
fn box32_nodes_across_a_page_boundary_equal_the_reference() {
    box32_across_a_page_boundary(Default::default());
}

/// [`box32_nodes_across_a_page_boundary_equal_the_reference`] with
/// `Mac::bvh_record_lookup` (`lower::record`): the rays' reads and the
/// nodes' heads take the page lookup of the first ray read, in the page
/// both lie in; the tail through the lookup the head leaves, or in lanes
/// whose node crosses, its own; with read misses marked and dropped.
#[test]
fn box32_nodes_across_a_page_boundary_with_the_record_lookup_equal_the_reference() {
    for drop_read_miss_marks in [false, true] {
        box32_across_a_page_boundary(lower::Mac {
            bvh_record_lookup: true,
            wide_loads: true,
            drop_read_miss_marks,
            ..Default::default()
        });
    }
}

fn box32_across_a_page_boundary(mac: lower::Mac) {
    let shader = build_with(false, true, mac);
    let mut rng = Rng(17);
    let cases: Vec<(Vec<u32>, u32, Ray)> = std::iter::repeat_with(|| case(&mut rng))
        .filter(|c| c.1 == 5)
        .take(LANES)
        .collect();
    // Copy A holds the page at TITLE: the rays, the even lanes' nodes, and
    // in its last 64 bytes the odd lanes' one node (lane 1's), whose tail
    // copy B holds, the next page.
    let (nodes, across) = (LANES * 64, 0x1_0000 - 64);
    let shared = &cases[1].0;
    let mut a = vec![0u32; 0x1_0000 / 4];
    a[across / 4..].copy_from_slice(&shared[..16]);
    let b = shared[16..28].to_vec();
    for (n, (w, _, ray)) in cases.iter().enumerate() {
        let node = if n % 2 == 1 { across } else { nodes + 128 * n };
        let r = &mut a[16 * n..16 * n + 12];
        r[0] = (node >> 3 | 5) as u32;
        r[1] = ray.extent.to_bits();
        for k in 0..3 {
            r[2 + k] = ray.origin[k].to_bits();
            r[5 + k] = ray.dir[k].to_bits();
            r[8 + k] = ray.inv[k].to_bits();
        }
        if n % 2 == 0 {
            a[node / 4..node / 4 + 28].copy_from_slice(w);
        }
    }
    // The next page's entry names copy B's views (heap index 5).
    let mut table = page_table(1, 3);
    let next = TITLE as u32 + 0x1_0000;
    let entry = 4096 + 2 * (4096 + (next >> 16 & 0xFFF) as usize);
    table[entry..entry + 2].copy_from_slice(&[5, next]);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match (u.root, u.slot) {
                (RootType::Table, 1) => 0,
                (RootType::Constants, 0) => (TITLE >> (32 * u.dword)) as u32,
                _ => panic!("{u:?}"),
            };
        }
        let views = [
            View::RawUav((LANES * 4) as u32),
            View::Memory(&a),
            View::Pair,
            View::NullPair,
            View::Pair,
            View::Memory(&b),
            View::Pair,
        ];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(ud)),
                        (
                            1,
                            Root::View {
                                srv: true,
                                data: table.clone(),
                            },
                        ),
                        (2, Root::Uav(2 * 4096 / 32)),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        for (n, (w, _, ray)) in cases.iter().enumerate() {
            let node = if n % 2 == 1 { shared } else { w };
            let want = intersect(node, 5, ray);
            let got = &out[0][4 * n..4 * n + 4];
            assert_eq!(got, want, "{label}: lane {n}, {ray:?}, node {node:08x?}");
        }
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}

// ---- a timed walk ----

/// A walk: lane n of group g (`s3`, rsrc2 bit 7) reads its ray from title
/// memory at byte 64 (256 g + n), as [`program`] does, then `steps` times
/// intersects it with the node its pointer names and follows the nearest
/// child (on a miss, back to its first node); the last result goes to the
/// raw UAV at byte 16 (256 g + n).
fn walk_program(steps: u32) -> Vec<u32> {
    let global_load_x4 =
        |vdst: u32, offset: u32| [0x37 << 26 | 0x0E << 18 | 2 << 14 | offset, 1 | vdst << 24];
    // VOP2 `op vdst, src0, vsrc1`: src0 a 9-bit operand, vsrc1 a VGPR.
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| op << 25 | vdst << 17 | vsrc1 << 9 | src0;
    let mut w = vec![
        s_mov(16, 3), // s16: the group id
        s_mov(3, 0x80),
        // s_load_dwordx4 s[8:11], s[2:3], 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2 >> 1,
        125 << 25,
        vop2(0x1A, 1, 128 + 6, 0),    // v_lshlrev_b32 v1, 6, v0
        sop2(0x1E, 17, 16, 128 + 14), // s_lshl_b32 s17, s16, 14
        vop2(0x25, 1, 17, 1),         // v_add_nc_u32 v1, s17, v1
    ];
    for (k, v) in [2, 6, 10].into_iter().enumerate() {
        w.extend(global_load_x4(v, 16 * k as u32));
    }
    w.extend([
        sop2(0x21, 12, 0, 128 + 8),  // s_lshr_b64 s[12:13], s[0:1], 8
        sop2(0x10, 13, 13, LITERAL), // s_or_b32 s13, s13, 0x80000000
        0x8000_0000,
        s_mov(14, 193), // -1
        s_mov(15, LITERAL),
        8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
        0x7E00_0000 | 24 << 17 | 1 << 9 | (256 + 2), // v_mov_b32 v24, v2
        s_mov(20, LITERAL),
        steps,
    ]);
    let top = w.len() as i32;
    w.extend([
        // image_bvh_intersect_ray v[20:23], v[2:12], s[12:15]
        0xF198_9F01,
        20 << 8 | (12 >> 2) << 16 | 2,
        0x7C00_0000 | 0xC5 << 17 | 20 << 9 | 193, // v_cmp_ne_u32 vcc, -1, v20
        vop2(0x01, 2, 256 + 24, 20),              // v_cndmask_b32 v2, v24, v20, vcc
        sop2(0x01, 20, 20, 129),                  // s_sub_u32 s20, s20, 1
        0xBF00_0000 | 0x07 << 16 | 128 << 8 | 20, // s_cmp_lg_u32 s20, 0
    ]);
    let back = top - (w.len() as i32 + 1);
    w.push(0xBF80_0000 | 0x05 << 16 | u32::from(back as u16)); // s_cbranch_scc1
    w.extend([
        vop2(0x1A, 1, 128 + 4, 0),    // v_lshlrev_b32 v1, 4, v0
        sop2(0x1E, 18, 16, 128 + 12), // s_lshl_b32 s18, s16, 12
        vop2(0x25, 1, 18, 1),         // v_add_nc_u32 v1, s18, v1
        // buffer_store_dwordx4 v[20:23], v1, s[8:11], 0 offen
        0x38 << 26 | 0x1E << 18 | 1 << 12,
        0x80 << 24 | (8 >> 2) << 16 | 20 << 8 | 1,
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// [`page_table`] naming the one copy at [`TITLE`] for every 64 KiB page of
/// its first `bytes`.
fn page_table_over(view: u32, null: u32, bytes: usize) -> Vec<u32> {
    let mut t = page_table(view, null);
    let lo = TITLE as u32;
    for p in 1..bytes.div_ceil(0x1_0000) as u32 {
        let entry = 4096 + 2 * (4096 + ((lo + 0x1_0000 * p) >> 16 & 0xFFF) as usize);
        t[entry..entry + 2].copy_from_slice(&[view, lo]);
    }
    t
}

/// Title memory for a walk: the rays of `lanes` lanes (one ray along
/// (1, 1, 1) from the origin, each its own first node), then `nodes` box
/// nodes in 128-byte slots, box16 with probability `box16` in 4. Each box
/// node's four children have boxes that are cubes around points along the
/// ray, so every child is hit; the nearest, in a random one of the four
/// places, is the node's successor in one random cycle through them all,
/// the others random nodes further on. A walk so visits nodes it has not
/// seen for as long as there are nodes, spread over all of the memory (a
/// walk to any nearest child would soon circle a few nodes the caches
/// hold). Returns the memory and the first node of each lane.
fn walk_memory(lanes: usize, nodes: usize, box16: u32, rng: &mut Rng) -> (Vec<u32>, Vec<u32>) {
    let base = lanes * 64;
    let mut data = vec![0u32; (base + 128 * nodes) / 4];
    let ty: Vec<u32> = (0..nodes)
        .map(|_| if rng.below(4) < box16 { 4 } else { 5 })
        .collect();
    let ptr = |n: usize| (base + 128 * n) as u32 >> 3 | ty[n];
    // One cycle through every node, in random order (Fisher-Yates).
    let mut order: Vec<usize> = (0..nodes).collect();
    for i in (1..nodes).rev() {
        order.swap(i, rng.below(i as u32 + 1) as usize);
    }
    let mut next = vec![0; nodes];
    for i in 0..nodes {
        next[order[i]] = order[(i + 1) % nodes];
    }
    for n in 0..nodes {
        let w = &mut data[(base + 128 * n) / 4..(base + 128 * n) / 4 + 28];
        let nearest = rng.below(4) as usize;
        for i in 0..4 {
            // A cube of side 1 around d (1, 1, 1): the successor's at d in
            // [2, 3), the others' in [4, 60), in 1/16ths.
            let d = if i == nearest {
                w[i] = ptr(next[n]);
                2.0 + rng.below(16) as f32 / 16.0
            } else {
                w[i] = ptr(rng.below(nodes as u32) as usize);
                4.0 + rng.below(56 * 16) as f32 / 16.0
            };
            let b = [d - 0.5, d - 0.5, d - 0.5, d + 0.5, d + 0.5, d + 0.5];
            if ty[n] == 4 {
                let h = b.map(to_half);
                w[4 + 3 * i] = h[0] | h[1] << 16;
                w[5 + 3 * i] = h[2] | h[3] << 16;
                w[6 + 3 * i] = h[4] | h[5] << 16;
            } else {
                for (j, x) in b.iter().enumerate() {
                    w[4 + 6 * i + j] = x.to_bits();
                }
            }
        }
    }
    let ray = Ray::new([0.0; 3], [1.0; 3], f32::INFINITY);
    let mut first = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let start = ptr(rng.below(nodes as u32) as usize);
        first.push(start);
        let r = &mut data[16 * lane..16 * lane + 12];
        r[0] = start;
        r[1] = ray.extent.to_bits();
        for k in 0..3 {
            r[2 + k] = ray.origin[k].to_bits();
            r[5 + k] = ray.dir[k].to_bits();
            r[8 + k] = ray.inv[k].to_bits();
        }
    }
    (data, first)
}

/// The walk of [`walk_program`] from `first` on the CPU: the last result.
fn walk_reference(data: &[u32], first: u32, steps: u32) -> [u32; 4] {
    let ray = Ray::new([0.0; 3], [1.0; 3], f32::INFINITY);
    let (mut at, mut r) = (first, [INVALID; 4]);
    for _ in 0..steps {
        let node = ((at & !7) * 8 / 4) as usize;
        r = intersect(&data[node..node + 28], at & 7, &ray);
        at = if r[0] != INVALID { r[0] } else { first };
    }
    r
}

/// Times walks over 128 MiB of box nodes on the host GPU: 1024 groups of
/// lanes walking 64 nodes and 1088 nodes, the same memory, the best of
/// three each; the difference is 1024 node visits per lane. The long walk's
/// first lanes and last group equal the CPU's. Not a check of anything but
/// that equality: `--ignored --nocapture` prints the time per node visit.
#[test]
#[ignore = "a benchmark (--ignored --nocapture)"]
fn walk_benchmark() {
    const GROUPS: u32 = 1024;
    const STEPS: [u32; 2] = [64, 64 + 1024];
    let lanes = GROUPS as usize * LANES;
    let shaders = STEPS.map(|steps| {
        build_code(
            &walk_program(steps),
            3 << 1 | 1 << 7,
            true,
            Default::default(),
        )
    });
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return;
    };
    let pipelines = shaders
        .each_ref()
        .map(|s| host.compute_pipeline(s).expect("compute_pipeline"));
    let mut ud = vec![0u32; shaders[0].user_data_dwords().max(1) as usize];
    for u in &shaders[0].user_data {
        ud[u.index as usize] = match (u.root, u.slot) {
            (RootType::Table, 1) => 0,
            (RootType::Constants, 0) => (TITLE >> (32 * u.dword)) as u32,
            _ => panic!("{u:?}"),
        };
    }
    for (label, box16) in [("box32", 0), ("half box16", 2)] {
        let mut rng = Rng(99 + u64::from(box16));
        let (data, first) = walk_memory(lanes, 1 << 20, box16, &mut rng);
        let table = page_table_over(1, 3, data.len() * 4);
        let views = [
            View::RawUav((lanes * 4) as u32),
            View::Memory(&data),
            View::Pair,
            View::NullPair,
            View::Pair,
        ];
        let run = |k: usize| {
            let (root, pso) = &pipelines[k];
            let started = std::time::Instant::now();
            let out = host
                .dispatch(
                    root,
                    pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(ud.clone())),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: table.clone(),
                                },
                            ),
                            (2, Root::Uav(2 * 4096 / 32)),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [GROUPS, 1, 1],
                    },
                )
                .expect("dispatch");
            (started.elapsed().as_secs_f64() * 1e3, out)
        };
        let (_, out) = run(1);
        for lane in (0..256).chain(lanes - 256..lanes) {
            let want = walk_reference(&data, first[lane], STEPS[1]);
            assert_eq!(
                &out[0][4 * lane..4 * lane + 4],
                want,
                "{label}: lane {lane}"
            );
        }
        let best = |k: usize| (0..3).map(|_| run(k).0).fold(f64::INFINITY, f64::min);
        let (short, long) = (best(0), best(1));
        let visits = lanes as f64 * f64::from(STEPS[1] - STEPS[0]);
        eprintln!(
            "walk {label}: {:.1} ms for {:.0} M node visits ({:.3} ns each; {} steps {short:.1} ms, {} steps {long:.1} ms)",
            long - short,
            visits / 1e6,
            (long - short) * 1e6 / visits,
            STEPS[0],
            STEPS[1],
        );
    }
}
