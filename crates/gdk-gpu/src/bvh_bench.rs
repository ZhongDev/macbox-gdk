//! The time a synthetic ray-tracing walk takes on the Metal backend, for an
//! A/B of the translator's settings with no title running: a GFX10 compute
//! program of one ray a thread, with a stack in LDS, walks a made-up city (a
//! tree of turned instances over trees of box16, box32 and triangle nodes) in
//! title memory, through `image_bvh64_intersect_ray` (`gdk_shader`'s
//! `lower::bvh`). Each setting is translated, checked to give every ray the
//! same hit and step count bit for bit, and timed against the default, once
//! with the converter's bounds checks (`MACBOX_METAL_BOUNDS_SHADERS=*`) and
//! once without (as `tools/macos/run.sh` starts a title); each also with
//! many values live through the walk, as in a title's larger walks.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib bvh_bench -- --ignored --nocapture`
//!
//! Times are the GPU's own (`GPUStartTime` to `GPUEndTime`), one dispatch a
//! command buffer, in the order A B B A; a figure is the median over the
//! rounds of B's time over A's, with the 95% interval of a bootstrap: above
//! 0, the setting is slower than the default. The first pair is the default
//! against itself: its interval is what the machine can tell apart today.
//! `MACBOX_BENCH_ROUNDS` sets the rounds (40); 0 only checks the results. The scene is not a title's: take the sign
//! and the order of a difference from here, not its share of a frame.
//!
//! [`hardware_walks_of_a_synthetic_city`] is the same city for
//! `MACBOX_HW_RAYS`: Metal's structures built of it as of a title's, and a
//! walk a ray query can answer (`gdk_shader::rays::walk`).

use std::time::{Duration, Instant};

use gdk_shader::emit::root::{Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::{ComputeIo, StageIo};
use gdk_shader::rays::cases::{EVERY, Found, Places, Ray, Same, mask, refuse};
use gdk_shader::rays::{HwRays, scene};
use gdk_shader::{Container, HwStage, NativeProgram, RootParam, RootType};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

use crate::metal::{ComputePipeline, Metal, memory, pages, stream::Stream};

mod hard;

type V3 = [f32; 3];

const NONE: u32 = u32::MAX;
/// Rays a set, a multiple of the group's 32 threads.
const RAYS: usize = 1 << 21;
/// Entries a lane's stack holds before it wraps.
const STACK: u32 = 64;

/// The walk, for closest hits: wave32, 32 threads, `STACK` LDS dwords a lane.
/// s[0:1]: a header of the top tree's address / 8, the rays' and the results'
/// addresses (two dwords each), the top tree's root pointer, a dword unused
/// and the address of [`LIVE`]'s memory; s2: the group; v0: the lane. A ray
/// is origin, farthest t, direction, 0; a result t, the triangle's pointer,
/// the instance's pointer, the steps. Assembled with `llvm-mc -mcpu=gfx1030`,
/// in three parts: up to the loop, the loop, after it ([`walk`]).
#[rustfmt::skip]
const WALK: &[u32] = &[
    0xF40C0200, 0xFA000000, // s_load_dwordx8 s[8:15], s[0:1], 0x0
    0xBE980380, // s_mov_b32 s24, 0
    0xBE9903FF, 0x80000000, // s_mov_b32 s25, 0x80000000
    0xBE9A03C1, // s_mov_b32 s26, -1
    0xBE9B03FF, 0x890003FF, // s_mov_b32 s27, 0x890003ff
    0xBF8CC07F, // s_waitcnt lgkmcnt(0)
    0x8F158502, // s_lshl_b32 s21, s2, 5
    0x4A020015, // v_add_nc_u32_e32 v1, s21, v0
    0x34040285, // v_lshlrev_b32_e32 v2, 5, v1
    0xDC388000, 0x030A0002, // global_load_dwordx4 v[3:6], v2, s[10:11]
    0xDC388010, 0x070A0002, // global_load_dwordx4 v[7:10], v2, s[10:11] offset:16
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x7E160303, // v_mov_b32_e32 v11, v3
    0x7E180304, // v_mov_b32_e32 v12, v4
    0x7E1A0305, // v_mov_b32_e32 v13, v5
    0x7E1C0307, // v_mov_b32_e32 v14, v7
    0x7E1E0308, // v_mov_b32_e32 v15, v8
    0x7E200309, // v_mov_b32_e32 v16, v9
    0x7E3C020E, // v_mov_b32_e32 v30, s14
    0x7E3E0208, // v_mov_b32_e32 v31, s8
    0x7E400209, // v_mov_b32_e32 v32, s9
    0x7E420280, // v_mov_b32_e32 v33, 0
    0x7E4402C1, // v_mov_b32_e32 v34, -1
    0x7E4602C1, // v_mov_b32_e32 v35, -1
    0x7E4802C1, // v_mov_b32_e32 v36, -1
    0x7E4A02C1, // v_mov_b32_e32 v37, -1
    0x7E4C0280, // v_mov_b32_e32 v38, 0
    0xBEA8037E, // s_mov_b32 s40, exec_lo
];

#[rustfmt::skip]
const WALK_LOOP: &[u32] = &[
    // loop:
    0x7E22550E, // v_rcp_f32_e32 v17, v14
    0x7E24550F, // v_rcp_f32_e32 v18, v15
    0x7E265510, // v_rcp_f32_e32 v19, v16
    0xD70F6A28, 0x02023D1F, // v_add_co_u32 v40, vcc_lo, v31, v30
    0x50524080, // v_add_co_ci_u32_e32 v41, vcc_lo, 0, v32, vcc_lo
    0x4A4C4C81, // v_add_nc_u32_e32 v38, 1, v38
    0xF19C9F07, 0x00061428, 0x0C0B0629, 0x100F0E0D, 0x00131211, // image_bvh64_intersect_ray v[20:23], [v40, v41, v6, v11, v12, v13, v14, v15, v16, v17, v18, v19], s[24:27]
    0x36543C87, // v_and_b32_e32 v42, 7, v30
    0x7E4E02C1, // v_mov_b32_e32 v39, -1
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x36563C86, // v_and_b32_e32 v43, 6, v30
    0x7D845684, // v_cmp_eq_u32_e32 vcc_lo, 4, v43
    0xBE9E3C6A, // s_and_saveexec_b32 s30, vcc_lo
    0xBF88001F, // s_cbranch_execz not_box
    0x7E4E0314, // v_mov_b32_e32 v39, v20
    0x7D8A2EC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v23
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0x365842BF, // v_and_b32_e32 v44, 63, v33
    0x34585887, // v_lshlrev_b32_e32 v44, 7, v44
    0xD746002C, 0x04B10500, // v_lshl_add_u32 v44, v0, 2, v44
    0xD8340000, 0x0000172C, // ds_write_b32 v44, v23
    0x4A424281, // v_add_nc_u32_e32 v33, 1, v33
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    0x7D8A2CC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v22
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0x365842BF, // v_and_b32_e32 v44, 63, v33
    0x34585887, // v_lshlrev_b32_e32 v44, 7, v44
    0xD746002C, 0x04B10500, // v_lshl_add_u32 v44, v0, 2, v44
    0xD8340000, 0x0000162C, // ds_write_b32 v44, v22
    0x4A424281, // v_add_nc_u32_e32 v33, 1, v33
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    0x7D8A2AC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v21
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0x365842BF, // v_and_b32_e32 v44, 63, v33
    0x34585887, // v_lshlrev_b32_e32 v44, 7, v44
    0xD746002C, 0x04B10500, // v_lshl_add_u32 v44, v0, 2, v44
    0xD8340000, 0x0000152C, // ds_write_b32 v44, v21
    0x4A424281, // v_add_nc_u32_e32 v33, 1, v33
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    // not_box:
    0xBEFE031E, // s_mov_b32 exec_lo, s30
    0x7D885484, // v_cmp_gt_u32_e32 vcc_lo, 4, v42
    0xBE9E3C6A, // s_and_saveexec_b32 s30, vcc_lo
    0xBF880009, // s_cbranch_execz not_tri
    0x7E5A5515, // v_rcp_f32_e32 v45, v21
    0x105A292D, // v_mul_f32_e32 v45, v45, v20
    0x7C065A80, // v_cmp_le_f32_e32 vcc_lo, 0, v45
    0xD401001F, 0x02020D2D, // v_cmp_lt_f32_e64 s31, v45, v6
    0x876A1F6A, // s_and_b32 vcc_lo, vcc_lo, s31
    0x020C5B06, // v_cndmask_b32_e32 v6, v6, v45, vcc_lo
    0x02463D23, // v_cndmask_b32_e32 v35, v35, v30, vcc_lo
    0x02484B24, // v_cndmask_b32_e32 v36, v36, v37, vcc_lo
    // not_tri:
    0xBEFE031E, // s_mov_b32 exec_lo, s30
    0x7D845486, // v_cmp_eq_u32_e32 vcc_lo, 6, v42
    0xBE9E3C6A, // s_and_saveexec_b32 s30, vcc_lo
    0xBF88002A, // s_cbranch_execz not_instance
    0x2C5C3C83, // v_lshrrev_b32_e32 v46, 3, v30
    0x345C5C86, // v_lshlrev_b32_e32 v46, 6, v46
    0xD6FF0030, 0x02023E83, // v_lshlrev_b64 v[48:49], 3, v[31:32]
    0xD70F6A30, 0x02025D30, // v_add_co_u32 v48, vcc_lo, v48, v46
    0x50626280, // v_add_co_ci_u32_e32 v49, vcc_lo, 0, v49, vcc_lo
    0xDC388030, 0x327D0030, // global_load_dwordx4 v[50:53], v[48:49], off offset:48
    0xDC388040, 0x367D0030, // global_load_dwordx4 v[54:57], v[48:49], off offset:64
    0xDC388050, 0x3A7D0030, // global_load_dwordx4 v[58:61], v[48:49], off offset:80
    0xDC388060, 0x3E7D0030, // global_load_dwordx4 v[62:65], v[48:49], off offset:96
    0xBF8C3F70, // s_waitcnt vmcnt(0)
    0x7E4A031E, // v_mov_b32_e32 v37, v30
    0x7E440321, // v_mov_b32_e32 v34, v33
    0x7E4E0332, // v_mov_b32_e32 v39, v50
    0x7E3E0334, // v_mov_b32_e32 v31, v52
    0x7E400335, // v_mov_b32_e32 v32, v53
    0x10160736, // v_mul_f32_e32 v11, v54, v3
    0x56160937, // v_fmac_f32_e32 v11, v55, v4
    0x56160B38, // v_fmac_f32_e32 v11, v56, v5
    0x0616730B, // v_add_f32_e32 v11, v11, v57
    0x101C0F36, // v_mul_f32_e32 v14, v54, v7
    0x561C1137, // v_fmac_f32_e32 v14, v55, v8
    0x561C1338, // v_fmac_f32_e32 v14, v56, v9
    0x1018073A, // v_mul_f32_e32 v12, v58, v3
    0x5618093B, // v_fmac_f32_e32 v12, v59, v4
    0x56180B3C, // v_fmac_f32_e32 v12, v60, v5
    0x06187B0C, // v_add_f32_e32 v12, v12, v61
    0x101E0F3A, // v_mul_f32_e32 v15, v58, v7
    0x561E113B, // v_fmac_f32_e32 v15, v59, v8
    0x561E133C, // v_fmac_f32_e32 v15, v60, v9
    0x101A073E, // v_mul_f32_e32 v13, v62, v3
    0x561A093F, // v_fmac_f32_e32 v13, v63, v4
    0x561A0B40, // v_fmac_f32_e32 v13, v64, v5
    0x061A830D, // v_add_f32_e32 v13, v13, v65
    0x10200F3E, // v_mul_f32_e32 v16, v62, v7
    0x5620113F, // v_fmac_f32_e32 v16, v63, v8
    0x56201340, // v_fmac_f32_e32 v16, v64, v9
    // not_instance:
    0xBEFE031E, // s_mov_b32 exec_lo, s30
    0x7D844EC1, // v_cmp_eq_u32_e32 vcc_lo, -1, v39
    0xBE9E3C6A, // s_and_saveexec_b32 s30, vcc_lo
    0xBF880019, // s_cbranch_execz have_next
    0x7D844521, // v_cmp_eq_u32_e32 vcc_lo, v33, v34
    0x0216070B, // v_cndmask_b32_e32 v11, v11, v3, vcc_lo
    0x0218090C, // v_cndmask_b32_e32 v12, v12, v4, vcc_lo
    0x021A0B0D, // v_cndmask_b32_e32 v13, v13, v5, vcc_lo
    0x021C0F0E, // v_cndmask_b32_e32 v14, v14, v7, vcc_lo
    0x021E110F, // v_cndmask_b32_e32 v15, v15, v8, vcc_lo
    0x02201310, // v_cndmask_b32_e32 v16, v16, v9, vcc_lo
    0x7E580208, // v_mov_b32_e32 v44, s8
    0x023E591F, // v_cndmask_b32_e32 v31, v31, v44, vcc_lo
    0x7E580209, // v_mov_b32_e32 v44, s9
    0x02405920, // v_cndmask_b32_e32 v32, v32, v44, vcc_lo
    0xD5010022, 0x01A98322, // v_cndmask_b32_e64 v34, v34, -1, vcc_lo
    0x7D8A4280, // v_cmp_ne_u32_e32 vcc_lo, 0, v33
    0xBE9F3C6A, // s_and_saveexec_b32 s31, vcc_lo
    0x4A4242C1, // v_add_nc_u32_e32 v33, -1, v33
    0x365842BF, // v_and_b32_e32 v44, 63, v33
    0x34585887, // v_lshlrev_b32_e32 v44, 7, v44
    0xD746002C, 0x04B10500, // v_lshl_add_u32 v44, v0, 2, v44
    0x7E5E02C1, // v_mov_b32_e32 v47, -1
    0xD8B40000, 0x27002F2C, // ds_wrxchg_rtn_b32 v39, v44, v47
    0xBF8CC07F, // s_waitcnt lgkmcnt(0)
    0xBEFE031F, // s_mov_b32 exec_lo, s31
    // have_next:
    0xBEFE031E, // s_mov_b32 exec_lo, s30
    0x7E3C0327, // v_mov_b32_e32 v30, v39
    0x7D8A3CC1, // v_cmp_ne_u32_e32 vcc_lo, -1, v30
    0x877E6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
    0xBF89FF71, // s_cbranch_execnz loop
    0xBEFE0328, // s_mov_b32 exec_lo, s40
];

#[rustfmt::skip]
const WALK_END: &[u32] = &[
    0x34040284, // v_lshlrev_b32_e32 v2, 4, v1
    0x7E0E0323, // v_mov_b32_e32 v7, v35
    0x7E100324, // v_mov_b32_e32 v8, v36
    0x7E120326, // v_mov_b32_e32 v9, v38
    0xDC788000, 0x000C0602, // global_store_dwordx4 v2, v[6:9], s[12:13]
    0xBF810000, // s_endpgm
];

/// Dwords [`walk`] holds through the loop with many live values, as the
/// larger walks of a title do (over 100 at their peak).
const LIVE: u32 = 96;

/// Before the loop, the walk with many live values loads [`LIVE`] dwords
/// (zeros) from the header's address (64 KiB aligned) at 512 bytes a lane
/// into v[66:161]; after it, it adds and xors them into the steps, one by
/// one, which no reordering can do before the loop: they stay in registers
/// throughout, and every ray's result is the plain walk's. The address's
/// alignment is spelled out, so the loads share one page lookup and cost
/// little before the loop.
///
/// ```text
/// s_load_dwordx2 s[16:17], s[0:1], 0x20
/// s_waitcnt lgkmcnt(0)
/// s_and_b32 s16, s16, 0xffff0000
/// v_lshlrev_b32_e32 v162, 9, v0
/// global_load_dwordx4 v[66+4k:69+4k], v162, s[16:17] offset:16k  ; k < 24
/// s_waitcnt vmcnt(0) lgkmcnt(0)
/// loop ...
/// v_add_nc_u32_e32 v38, v38, v[66+2k]
/// v_xor_b32_e32 v38, v38, v[67+2k]                               ; k < 48
/// ```
fn walk(live: bool) -> Vec<u32> {
    let mut code = WALK.to_vec();
    if live {
        code.extend([0xF4040400, 0xFA000020, 0xBF8CC07F, 0x8710FF10, 0xFFFF0000, 0x35440089]);
        for k in 0..LIVE / 4 {
            code.extend([0xDC388000 | (16 * k), 0x001000A2 | (66 + 4 * k) << 24]);
        }
        code.push(0xBF8C0070);
    }
    code.extend(WALK_LOOP);
    if live {
        for k in 0..LIVE / 2 {
            code.extend([0x4A4C0126 | (66 + 2 * k) << 9, 0x3A4C0126 | (67 + 2 * k) << 9]);
        }
    }
    code.extend(WALK_END);
    code
}

// ---- the scene ----

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// In [a, b).
    fn within(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * ((self.next() >> 8) as f32 / (1 << 24) as f32)
    }
}

fn add(a: V3, b: V3, t: f32) -> V3 {
    std::array::from_fn(|k| a[k] + t * b[k])
}

fn unit(a: V3) -> V3 {
    let l = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    a.map(|x| x / l)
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

/// Four corners of two triangles, 0-1-2 and 1-3-2.
type Quad = [V3; 4];

/// What a box node's child pointer leads to, and its bounds.
type Leaf = (Bounds, u32);

/// The quad at `at` with sides `u` and `v`, cut `nu` by `nv`, each corner
/// moved by `bump`.
fn patch(out: &mut Vec<Quad>, at: V3, u: V3, v: V3, n: [usize; 2], mut bump: impl FnMut(V3) -> V3) {
    let p = |i: usize, j: usize| add(add(at, u, i as f32 / n[0] as f32), v, j as f32 / n[1] as f32);
    let grid: Vec<V3> = (0..=n[1]).flat_map(|j| (0..=n[0]).map(move |i| (i, j))).map(|(i, j)| bump(p(i, j))).collect();
    let w = n[0] + 1;
    for j in 0..n[1] {
        out.extend((0..n[0]).map(|i| [grid[j * w + i], grid[j * w + i + 1], grid[(j + 1) * w + i], grid[(j + 1) * w + i + 1]]));
    }
}

/// A block of four walls and a roof with ledges standing out of the walls.
fn building(rng: &mut Rng) -> Vec<Quad> {
    let (w, d, h) = (rng.within(8.0, 14.0), rng.within(8.0, 14.0), rng.within(10.0, 70.0));
    let mut q = Vec::new();
    let floors = (h / 3.5) as usize;
    let same = |p: V3| p;
    for (at, u) in [
        ([-w, 0.0, -d], [2.0 * w, 0.0, 0.0]),
        ([w, 0.0, -d], [0.0, 0.0, 2.0 * d]),
        ([w, 0.0, d], [-2.0 * w, 0.0, 0.0]),
        ([-w, 0.0, d], [0.0, 0.0, -2.0 * d]),
    ] {
        patch(&mut q, at, u, [0.0, h, 0.0], [10, floors], same);
        let out = unit([u[2], 0.0, -u[0]]);
        for f in 1..floors {
            let y = h * f as f32 / floors as f32;
            for k in 0..10 {
                let a = add(add(at, u, (k as f32 + 0.2) / 10.0), [0.0, y, 0.0], 1.0);
                patch(&mut q, a, u.map(|x| x * 0.06), out.map(|x| x * 0.4), [1, 1], same);
                patch(&mut q, add(a, out, 0.4), u.map(|x| x * 0.06), [0.0, 0.5, 0.0], [1, 1], same);
            }
        }
    }
    patch(&mut q, [-w, h, -d], [2.0 * w, 0.0, 0.0], [0.0, 0.0, 2.0 * d], [6, 6], same);
    q
}

/// A car's size of closed, curved surface.
fn car(rng: &mut Rng) -> Vec<Quad> {
    let (a, b) = (rng.within(1.8, 2.6), rng.within(0.6, 0.9));
    let mut q = Vec::new();
    let turn = std::f32::consts::TAU;
    patch(&mut q, [0.0; 3], [turn, 0.0, 0.0], [0.0, turn / 2.0, 0.0], [48, 24], |p| {
        let (s, c) = p[0].sin_cos();
        let (t, y) = p[1].sin_cos();
        [a * t * c, 0.8 - b * y * (1.0 + 0.2 * (3.0 * p[0]).sin()), 0.9 * t * s]
    });
    q
}

/// A trunk and a crown of leaves in no order, many over each other.
fn tree(rng: &mut Rng) -> Vec<Quad> {
    let mut q = Vec::new();
    patch(&mut q, [-0.2, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 4.0, 0.0], [2, 8], |p| p);
    patch(&mut q, [0.0, 0.0, -0.2], [0.0, 0.0, 0.4], [0.0, 4.0, 0.0], [2, 8], |p| p);
    let any = |rng: &mut Rng, r: f32| -> V3 { std::array::from_fn(|_| rng.within(-r, r)) };
    for _ in 0..1500 {
        let at = add([0.0, 5.0, 0.0], unit(any(rng, 1.0)), rng.within(0.5, 2.5));
        let (u, v) = (any(rng, 0.3), any(rng, 0.3));
        q.push([at, add(at, u, 1.0), add(at, v, 1.0), add(add(at, u, 1.0), v, 1.0)]);
    }
    q
}

/// f16 bits of `x`, toward minus or plus infinity.
fn half(x: f32, up: bool) -> u32 {
    let value = |h: u32| -> f32 {
        let (e, m) = (h >> 10 & 0x1F, (h & 0x3FF) as f32);
        let v = if e == 0 { m * 2f32.powi(-24) } else { (1024.0 + m) * 2f32.powi(e as i32 - 25) };
        if h & 0x8000 != 0 { -v } else { v }
    };
    assert!(x.abs() < 60000.0);
    // The largest f16 at or below |x|, then one on where that is inside.
    let a = x.abs();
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

/// Nodes of one tree: pointers are from `words`' start, whose address is a
/// multiple of 64 bytes.
struct Tree {
    words: Vec<u32>,
    root: u32,
    bounds: Bounds,
}

impl Tree {
    /// A tree over `leaves` (bounds and pointer) whose nodes `words` already
    /// holds. Its lowest box nodes are box16 where `halves`.
    fn over(words: Vec<u32>, mut leaves: Vec<Leaf>, halves: bool) -> Tree {
        let mut t = Tree { words, root: NONE, bounds: Bounds::EMPTY };
        (t.bounds, t.root) = t.node(&mut leaves, halves);
        t
    }

    fn node(&mut self, of: &mut [Leaf], halves: bool) -> Leaf {
        // Halved on the longest axis, twice.
        fn halve(of: &mut [Leaf]) -> (&mut [Leaf], &mut [Leaf]) {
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
        let small = lowest && halves;
        let at = self.words.len();
        self.words.resize(at + if small { 16 } else { 32 }, 0);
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
            // A free slot repeats the first child with a NaN plane (min x),
            // which no ray hits.
            let (b, child, nan) = match children.get(i) {
                Some(&(b, child)) => (b, child, false),
                None => (children[0].0, children[0].1, true),
            };
            self.words[at + i] = child;
            if small {
                let mut h: [u32; 6] = std::array::from_fn(|j| half(b.0[j / 3][j % 3], j >= 3));
                if nan {
                    h[0] = 0x7E00;
                }
                for k in 0..3 {
                    self.words[at + 4 + 3 * i + k] = h[2 * k] | h[2 * k + 1] << 16;
                }
            } else {
                for j in 0..6 {
                    self.words[at + 4 + 6 * i + j] = b.0[j / 3][j % 3].to_bits();
                }
                if nan {
                    self.words[at + 4 + 6 * i] = f32::NAN.to_bits();
                }
            }
        }
        let bounds = children.iter().fold(Bounds::EMPTY, |a, c| a.with(&c.0));
        (bounds, (at as u32 * 4) >> 3 | if small { 4 } else { 5 })
    }

    /// A bottom tree: a triangle node a quad, pointed at once a triangle.
    fn of_quads(quads: &[Quad]) -> Tree {
        let mut words = Vec::new();
        let mut leaves = Vec::new();
        for (n, q) in quads.iter().enumerate() {
            words.extend(q.iter().flatten().map(|x| x.to_bits()));
            // The barycentrics' order (u = 1, v = 2) of both triangles.
            words.extend([0, 0, 0, 0x0909]);
            for (ty, v) in [[q[0], q[1], q[2]], [q[1], q[3], q[2]]].iter().enumerate() {
                leaves.push((Bounds::of(v), (n as u32 * 64) >> 3 | ty as u32));
            }
        }
        Tree::over(words, leaves, true)
    }
}

/// One model in the world: its tree, turned about y, scaled and moved.
struct Instance {
    tree: usize,
    at: V3,
    turn: f32,
    scale: f32,
}

/// Committed memory the GPU reads as title memory, kept to the process's end.
pub(super) fn title_memory(len: usize) -> &'static mut [u32] {
    let len = len.next_multiple_of(64 << 10);
    // SAFETY: a plain allocation of fresh pages, never freed.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!at.is_null(), "no {len} bytes");
    memory::wrap(at as usize, len);
    pages::name_buffer(at as u64, len as u64);
    // SAFETY: those pages; the CPU writes them only while the GPU is done.
    unsafe { std::slice::from_raw_parts_mut(at.cast(), len / 4) }
}

pub(super) fn address(of: &[u32]) -> u64 {
    of.as_ptr() as u64
}

/// The city's models and where each stands; its random numbers go on.
fn plan() -> (Rng, Vec<Vec<Quad>>, Vec<Instance>) {
    plan_of([240, 40, 24])
}

/// The same of as many different buildings, cars and trees.
fn plan_of(kinds: [usize; 3]) -> (Rng, Vec<Vec<Quad>>, Vec<Instance>) {
    let mut rng = Rng(0xC17);
    let mut models: Vec<Vec<Quad>> = Vec::new();
    models.extend((0..kinds[0]).map(|_| building(&mut rng)));
    let cars = models.len();
    models.extend((0..kinds[1]).map(|_| car(&mut rng)));
    let plants = models.len();
    models.extend((0..kinds[2]).map(|_| tree(&mut rng)));
    let ground = models.len();
    let mut q = Vec::new();
    patch(&mut q, [-20.0, 0.0, -20.0], [40.0, 0.0, 0.0], [0.0, 0.0, 40.0], [16, 16], |p| {
        [p[0], 0.05 * (p[0] * 1.3).sin() * (p[2] * 0.9).cos(), p[2]]
    });
    models.push(q);

    // A street grid, 40 m a block: a building, cars at its kerb, trees.
    let mut instances = Vec::new();
    for x in -24i32..24 {
        for z in -24i32..24 {
            let at = |dx: f32, dz: f32| [x as f32 * 40.0 + dx, 0.0, z as f32 * 40.0 + dz];
            let mut put = |tree, at, turn, scale| instances.push(Instance { tree, at, turn, scale });
            put(ground, at(20.0, 20.0), 0.0, 1.0);
            put(rng.next() as usize % cars, at(20.0, 20.0), rng.within(-0.1, 0.1), 1.0);
            for k in 0..5 {
                let along = 4.0 + 7.5 * k as f32 + rng.within(-1.0, 1.0);
                put(cars + rng.next() as usize % (plants - cars), at(along, 3.5), rng.within(-0.2, 0.2), 1.0);
            }
            for k in 0..3 {
                let along = 6.0 + 12.0 * k as f32 + rng.within(-2.0, 2.0);
                put(plants + rng.next() as usize % (ground - plants), at(5.0, along), rng.within(0.0, 6.0), rng.within(0.7, 1.3));
            }
        }
    }
    (rng, models, instances)
}

/// The city in title memory: its top tree's address and root pointer. Each
/// model is there `copies` times and an instance names any of them: the same
/// picture over more memory, for walks that wait on it.
fn city(copies: usize) -> (u64, u32) {
    let (mut rng, models, instances) = plan();
    let trees: Vec<Tree> = models.iter().map(|q| Tree::of_quads(q)).collect();

    // The bottom trees over several allocations, as a title's heaps.
    let mut bases = vec![0u64; trees.len() * copies];
    let (mut nodes, mut bytes) = (0, 0);
    for group in (0..bases.len()).collect::<Vec<_>>().chunks(48) {
        let memory = title_memory(group.iter().map(|&t| trees[t % trees.len()].words.len() * 4).sum());
        let mut at = 0;
        for &t in group {
            let w = &trees[t % trees.len()].words;
            memory[at..at + w.len()].copy_from_slice(w);
            bases[t] = address(&memory[at..]);
            at += w.len();
            nodes += w.len() / 16;
        }
        bytes += memory.len() * 4;
    }

    // An instance node: at 48 the root pointer, 0 and the tree's address / 8,
    // at 64 three rows of the world-to-object matrix.
    let mut words = Vec::new();
    let mut leaves = Vec::new();
    for (n, i) in instances.iter().enumerate() {
        let (s, c) = i.turn.sin_cos();
        let tree = &trees[i.tree];
        let base = bases[i.tree + trees.len() * (rng.next() as usize % copies)] >> 3;
        words.extend([0; 12]);
        words.extend([tree.root, 0, base as u32, (base >> 32) as u32]);
        let k = 1.0 / i.scale;
        for row in [[c * k, 0.0, -s * k], [0.0, k, 0.0], [s * k, 0.0, c * k]] {
            words.extend(row.map(f32::to_bits));
            let moved: f32 = (0..3).map(|a| row[a] * i.at[a]).sum();
            words.push((-moved).to_bits());
        }
        words.extend([0; 4]);
        let corner = |m: usize| -> V3 {
            let p: V3 = std::array::from_fn(|a| tree.bounds.0[m >> a & 1][a] * i.scale);
            [c * p[0] + s * p[2] + i.at[0], p[1] + i.at[1], c * p[2] - s * p[0] + i.at[2]]
        };
        let b = Bounds::of(&(0..8).map(corner).collect::<Vec<_>>());
        // A little wider: the matrix and its inverse round apart.
        let wide = Bounds([b.0[0].map(|x| x - 0.01), b.0[1].map(|x| x + 0.01)]);
        leaves.push((wide, (n as u32 * 128) >> 3 | 6));
    }
    let top = Tree::over(words, leaves, false);
    let memory = title_memory(top.words.len() * 4);
    memory[..top.words.len()].copy_from_slice(&top.words);
    let quads: usize = instances.iter().map(|i| trees[i.tree].words.len() / 16 / 2).sum();
    println!(
        "scene: {} models, {copies} of each, {} instances, about {} thousand quads placed, {} thousand 64-byte nodes, {} MiB",
        trees.len(),
        instances.len(),
        quads / 1000,
        nodes / 1000,
        (bytes + memory.len() * 4) >> 20
    );
    (address(memory), top.root)
}

// ---- the program ----

pub(super) struct Program {
    pub(super) pipeline: ComputePipeline,
    /// What each root parameter takes: the header's address, the page table
    /// or the written-pages bitmap.
    pub(super) arguments: Vec<u8>,
}

/// The settings `tools/macos/run.sh` gives a translation, as far as they
/// reach this program (`cfg!(test)` turns their defaults off), and whatever
/// else the environment sets.
pub(super) fn settings() -> Options {
    Options {
        wide_loads: true,
        shader_clean: emit::clean::ALL,
        fast_math: true,
        fast_flush: true,
        f16_host: true,
        descriptor_as_data: true,
        code_table_loads: true,
        uav_size_level0: true,
        drop_read_miss_marks: true,
        ..crate::shader_cache::runtime_options()
    }
}

/// [`walk`] translated with `options`, `bounds` the converter's checks.
fn program(m: &Metal, options: Options, bounds: bool, live: bool, header: u64, table: u64) -> Program {
    translated(m, &native(live), options, bounds, header, table)
}

fn native(live: bool) -> NativeProgram {
    let rsrc2 = 2 << 1 | 1 << 7 | (STACK * 4 * 32 / 512) << 15;
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: if live { 164 } else { 68 },
        layout: vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2, threads: [32, 1, 1] }),
        code: walk(live).iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `native`, which takes the header's address in its root constants.
pub(super) fn translated(m: &Metal, native: &NativeProgram, options: Options, bounds: bool, header: u64, table: u64) -> Program {
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    for w in [1u32, 32, 0] {
        empty.extend(w.to_le_bytes());
    }
    let container = Container::parse(&empty).expect("an empty container");
    let ir = gdk_shader::ir::build(&native.code, false, native.vgprs).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("resources");
    let io = gdk_shader::io::raise(&ir, native).expect("io");
    let sh = emit::emit_with(&container, native, &ir, &st, &io, &res, options).expect("emit");
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let dxil = with_root_signature(&sh.dxil, &built.root.serialize()).expect("container");
    let pipeline = m.compute_pipeline(&dxil, bounds).expect("pipeline");
    let mut ud = vec![0u32; sh.user_data_dwords() as usize];
    for u in sh.user_data.iter().filter(|u| u.root == RootType::Constants) {
        ud[u.index as usize] = (header >> (32 * u.dword)) as u32;
    }
    let stage = &built.stages[0];
    let mut arguments = Vec::new();
    for i in 0..built.root.params.len() as u32 {
        if stage.user_data.is_some_and(|(p, _)| p == i) {
            arguments.extend(ud.iter().flat_map(|w| w.to_le_bytes()));
            continue;
        }
        let gpu = if stage.memory == Some(i) {
            table
        } else if stage.memory_dirty == Some(i) {
            pages::bitmap().expect("the written-pages bitmap")
        } else {
            panic!("parameter {i} of {:?}", built.root.params);
        };
        arguments.resize(arguments.len().next_multiple_of(8), 0);
        arguments.extend(gpu.to_le_bytes());
    }
    Program { pipeline, arguments }
}

/// One dispatch over every ray; the GPU's milliseconds.
fn run(m: &Metal, heap: u64, p: &Program) -> f64 {
    run_some(m, heap, p, RAYS)
}

/// The same over the first `rays` alone.
fn run_some(m: &Metal, heap: u64, p: &Program, rays: usize) -> f64 {
    let mut s = Stream::default();
    s.dispatch(p.pipeline.handle, p.pipeline.threads, (heap, 0), &p.arguments, [rays as u32 / 32, 1, 1]);
    timed(m, &mut s)
}

/// Runs `s`; the GPU's milliseconds.
pub(super) fn timed(m: &Metal, s: &mut Stream) -> f64 {
    crate::metal::take_gpu_ns();
    let serial = m.submit(s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let since = Instant::now();
    loop {
        match crate::metal::take_gpu_ns() {
            0 if since.elapsed() < Duration::from_secs(2) => std::thread::yield_now(),
            0 => panic!("no GPU time came back"),
            ns => return ns as f64 / 1e6,
        }
    }
}

// ---- the rays ----

/// A pinhole camera in a street, in tiles of 8 by 4 rays a group.
fn camera(rays: &mut [u32]) {
    let (w, h) = (2048, RAYS / 2048);
    for (n, r) in rays.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let (group, lane) = (n / 32, n % 32);
        let x = group % (w / 8) * 8 + lane % 8;
        let y = group / (w / 8) * 4 + lane / 8;
        let d = unit([(x as f32 + 0.5) / w as f32 - 0.5, 0.45 - 0.6 * (y as f32 + 0.5) / h as f32, 0.6]);
        if n % 512 == 300 {
            // One in 512 lies in the plane y = 0 of the walls' and trunks'
            // feet (0 * inf there), as zeros of either sign.
            let zero = if n % 1024 < 512 { 0.0 } else { -0.0 };
            ray(r, [1.3, zero, -410.0], 2000.0, [d[0], zero, d[2]]);
        } else {
            ray(r, [1.3, 1.7, -410.0], 2000.0, d);
        }
    }
}

fn ray(to: &mut [u32], origin: V3, far: f32, dir: V3) {
    to[..3].copy_from_slice(&origin.map(f32::to_bits));
    to[3] = far.to_bits();
    to[4..7].copy_from_slice(&dir.map(f32::to_bits));
    to[7] = 0;
}

/// From where the rays before hit, one in any direction back out of the
/// surface each, as reflections off rough ones; some as corrupt as a title's
/// own: no direction at all, or a NaN or infinite component.
/// `each`: the dwords of a result.
fn bounced(rays: &mut [u32], out: &[u32], each: usize) {
    let mut rng = Rng(0xB0);
    for (r, o) in rays.as_chunks_mut::<8>().0.iter_mut().zip(out.chunks_exact(each)) {
        let f = |k: usize| f32::from_bits(r[k]);
        let (from, d) = ([f(0), f(1), f(2)], [f(4), f(5), f(6)]);
        let t = if o[1] == NONE { 50.0 } else { f32::from_bits(o[0]) };
        let mut to = unit(std::array::from_fn(|_| rng.within(-1.0, 1.0)));
        if (0..3).map(|k| to[k] * d[k]).sum::<f32>() > 0.0 {
            to = to.map(|x| -x);
        }
        if rng.next().is_multiple_of(1024) {
            let k = rng.next() as usize % 3;
            match rng.next() % 3 {
                0 => to = [0.0; 3],
                1 => to[k] = f32::NAN,
                _ => to[k] = f32::INFINITY,
            }
        }
        ray(r, add(from, d, t * 0.999), 500.0, to);
    }
}

// ---- the figures ----

/// The median of `x`, and the 95% interval of it over resamples.
pub(super) fn median(x: &[f64]) -> [f64; 3] {
    let mid = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
    };
    let mut rng = Rng(5);
    let mut of: Vec<f64> = (0..2000).map(|_| mid((0..x.len()).map(|_| x[rng.next() as usize % x.len()]).collect())).collect();
    of.sort_by(f64::total_cmp);
    [mid(x.to_vec()), of[50], of[1949]]
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn walks_of_a_synthetic_city() {
    // Only ever run on purpose: no skipping.
    let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    let rays = title_memory(RAYS * 32);
    let out = title_memory(RAYS * 16);
    let header = title_memory(64);
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");

    let base = settings();
    let long = Options { no_bvh_short_box: true, ..base };
    let record = Options { bvh_record_lookup: true, ..base };
    let shift = Options { bvh_wide_shift: true, ..base };
    // Every kept change together.
    let both = Options { bvh_record_lookup: true, ..shift };
    let held = title_memory(32 * 512);
    header[8] = address(held) as u32;
    header[9] = (address(held) >> 32) as u32;
    // Each setting with the plain walk, then with many live values.
    let walks = [false, true].map(|live| {
        let make = |options, bounds| program(m, options, bounds, live, address(header), table);
        let (checked, unchecked) = (make(base, true), make(base, false));
        // (What B changes, B, the default it is timed against: true for
        // the checked one.)
        let programs = vec![
            ("bounds checks: nothing (the default against itself)", make(base, true), true),
            ("bounds checks: MACBOX_BVH_SHORT_BOX=0", make(long, true), true),
            ("bounds checks: MACBOX_BVH_NODE_GUARD=0", make(Options { no_bvh_node_guard: true, ..base }, true), true),
            ("bounds checks: MACBOX_MEM_CACHE=0", make(Options { no_mem_cache: true, ..base }, true), true),
            ("bounds checks: MACBOX_BVH_RECORD_LOOKUP=1", make(record, true), true),
            ("bounds checks: MACBOX_BVH_WIDE_SHIFT=1", make(shift, true), true),
            ("bounds checks: MACBOX_BVH_WIDE_SHIFT=1 MACBOX_BVH_NODE_GUARD=0", make(Options { no_bvh_node_guard: true, ..shift }, true), true),
            ("bounds checks: MACBOX_BVH_RECORD_LOOKUP=1 MACBOX_BVH_WIDE_SHIFT=1", make(both, true), true),
            ("no bounds checks: MACBOX_BVH_SHORT_BOX=0", make(long, false), false),
            ("no bounds checks: MACBOX_BVH_RECORD_LOOKUP=1", make(record, false), false),
            ("no bounds checks: MACBOX_BVH_WIDE_SHIFT=1", make(shift, false), false),
            ("no bounds checks: MACBOX_BVH_RECORD_LOOKUP=1 MACBOX_BVH_WIDE_SHIFT=1", make(both, false), false),
            ("no bounds checks: MACBOX_RCP_EXACT_SHORT=0", make(Options { short_rcp: false, ..base }, false), false),
            ("bounds checks against none", make(base, true), false),
        ];
        (live, checked, unchecked, programs)
    });
    let checked = &walks[0].1;
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);

    for copies in [1, 8] {
        let (top, root) = city(copies);
        for (k, a) in [top >> 3, address(rays), address(out)].into_iter().enumerate() {
            header[2 * k] = a as u32;
            header[2 * k + 1] = (a >> 32) as u32;
        }
        header[6] = root;
        camera(rays);
        for set in ["camera rays", "bounced rays"] {
            if set == "bounced rays" {
                run(m, heap.handle(), checked);
                bounced(rays, out, 4);
            }
            out.fill(0);
            run(m, heap.handle(), checked);
            let want = out.to_vec();
            let steps: u64 = want.as_chunks::<4>().0.iter().map(|o| u64::from(o[3])).sum();
            let most = want.as_chunks::<4>().0.iter().map(|o| o[3]).max().unwrap_or(0);
            let hits = want.as_chunks::<4>().0.iter().filter(|o| o[1] != NONE).count();
            assert!(hits > RAYS / 4, "{hits} of {RAYS} rays hit");
            // Every setting of either walk gives the plain default's results.
            for (live, _, _, programs) in &walks {
                for (what, p, _) in programs {
                    out.fill(0);
                    run(m, heap.handle(), p);
                    let same = out.as_chunks::<4>().0.iter().zip(want.as_chunks::<4>().0).filter(|(a, b)| a == b).count();
                    let many = if *live { ", many live values" } else { "" };
                    assert_eq!(same, out.len() / 4, "{set}, {what}{many}: rays with the same hit and steps");
                }
            }
            if rounds == 0 {
                println!("{set}: {hits} of {RAYS} rays hit, the same in every setting and walk");
                continue;
            }
            // Two seconds of work bring the clocks up.
            let since = Instant::now();
            while since.elapsed() < Duration::from_secs(2) {
                run(m, heap.handle(), checked);
            }
            println!(
                "{set}: {RAYS} rays, {}% hit, {:.1} steps a ray (at most {most})",
                100 * hits / RAYS,
                steps as f64 / RAYS as f64
            );
            for (live, checked, unchecked, programs) in &walks {
                if *live {
                    println!(" with {LIVE} more live values:");
                }
                for (what, b, against_checked) in programs {
                    let a = if *against_checked { checked } else { unchecked };
                    let mut ratios = Vec::new();
                    let (mut of_a, mut of_b) = (Vec::new(), Vec::new());
                    for _ in 0..rounds {
                        let t = [a, b, b, a].map(|p| run(m, heap.handle(), p));
                        ratios.push(((t[1] + t[2]) / (t[0] + t[3])).ln());
                        of_a.push((t[0] + t[3]) / 2.0);
                        of_b.push((t[1] + t[2]) / 2.0);
                    }
                    let percent = median(&ratios).map(|r| 100.0 * (r.exp() - 1.0));
                    let (of_a, of_b) = (median(&of_a)[0], median(&of_b)[0]);
                    println!(
                        "  {:+6.2}% [{:+.2}, {:+.2}]  {of_a:.2} -> {of_b:.2} ms, {:.3} -> {:.3} ns a step  {what}",
                        percent[0],
                        percent[1],
                        percent[2],
                        of_a * 1e6 / steps as f64,
                        of_b * 1e6 / steps as f64
                    );
                }
            }
        }
    }
}

// ---- the same with ray queries ----

/// The city as a walk that a query can answer reads it, at `at`: two
/// triangles a node under one pointer, each instance with an index of its
/// own, and in one of two halves by its mask.
fn served_city(at: impl FnOnce(usize) -> u64) -> scene::Scene {
    let make = |at: u64| {
        let (mut rng, models, instances) = plan();
        let mut s = scene::Scene::new(at);
        for q in &models {
            s.model(&q.iter().map(|q| scene::Leaf::Pair(*q)).collect::<Vec<_>>(), scene::Halves::Lowest);
        }
        let on: Vec<_> = instances
            .iter()
            .zip(0..)
            .map(|(i, index)| scene::Instance {
                model: i.tree,
                to_world: scene::placed(i.turn, 0.0, [i.scale; 3], i.at),
                mask: 1 << (rng.next() % 2),
                index,
                part: scene::Part::Whole,
            })
            .collect();
        s.top(&on, scene::Halves::None);
        s
    };
    // Its size does not depend on where it is.
    let bytes = make(0).words.len() * 4;
    make(at(bytes))
}

/// `MACBOX_HW_RAYS` against today's walk (as `tools/macos/run.sh` starts a
/// title, no bounds checks), in one city: a walk of the kind a query can
/// answer, closest hits, on structures built from title memory. The figures
/// are the medians over the rounds (`MACBOX_BENCH_ROUNDS`, 24), each of which
/// runs every program once, in an order that turns: the least time would hide
/// a score ("auto") that does not come to rest.
///
/// `tools/macos/test-metal.sh --release -p gdk-gpu --lib bvh_bench::hardware -- --ignored --nocapture`
#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn hardware_walks_of_a_synthetic_city() {
    use crate::metal::rays::{self, Ask};
    let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    assert!(rays::turn_on_for_tests(), "Metal's structures");
    let of = title_memory(RAYS * 32);
    let out = title_memory(RAYS * 32);
    let header = title_memory(64);
    // Random, so hits are refused at random, but each always or never.
    let hits = title_memory(65536 * 4);
    let mut rng = Rng(77);
    hits.fill_with(|| rng.next());
    // A view heap with the ray data, and one that leaves it no room.
    let [heap, bare] = [8, crate::descriptor::metal::TOO_LARGE_FOR_RAYS].map(|n| crate::descriptor::metal::MetalHeap::new(false, n).expect("a view heap twin"));

    let mut memory: &mut [u32] = &mut [];
    let city = served_city(|bytes| {
        memory = title_memory(bytes);
        address(memory)
    });
    memory[..city.words.len()].copy_from_slice(&city.words);
    let top = &city.tops[0];
    let bottoms = city.models.iter().map(|b| Ask::Bottom { dest: b.base, triangles: b.triangles.len() as u32 });
    let tops = [Ask::Top { dest: top.base, instances: top.rows.len() as u32 }];
    let build = |asks: &[Ask]| {
        let (mut s, mut keep) = (Stream::default(), Vec::new());
        rays::record(&mut s, &mut keep, heap.table_and_entries().expect("tables"), asks);
        timed(m, &mut s)
    };
    let all = build(&bottoms.collect::<Vec<_>>());
    let of_top = (0..5).map(|_| build(&tops)).fold(f64::INFINITY, f64::min);
    let counts = rays::counts();
    println!(
        "scene: {} models of {} thousand triangles, built in {all:.1} ms; {} instances, built in {of_top:.2} ms",
        city.models.len(),
        city.models.iter().map(|b| b.triangles.len()).sum::<usize>() / 1000,
        top.rows.len()
    );
    assert!(rays::any_top() && counts.bottoms_invalid + counts.tops_invalid == 0, "{counts:?}");

    let now = Options { bvh_record_lookup: true, bvh_wide_shift: true, ..settings() };
    let native = gdk_shader::rays::walk::walk(1, false);
    // For either heap, whose page table names entries of its own.
    let programs = [&heap, &bare].map(|heap| {
        let (table, _) = heap.memory().expect("the twin's page table");
        [(HwRays::Off, false), (HwRays::First, false), (HwRays::All, false), (HwRays::First, true), (HwRays::Auto, false)]
            .map(|(hw_rays, hw_rays_mask)| translated(m, &native, Options { hw_rays, hw_rays_mask, ..now }, false, address(header), table))
    });
    let mut point = |flags: u32| {
        let two = |x: u64| [x as u32, (x >> 32) as u32];
        let [base, held] = [top.base >> 3, address(hits)].map(two);
        let parts = [base, two(address(of)), two(address(out)), [top.root, flags], base, [top.root, 1], held, held];
        header[..16].copy_from_slice(&parts.concat());
    };
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let places = Places::new(&city);
    println!("{:<14}{:<30}{:>7}{:>9}{:>18}{:>18}{:>18}{:>18}   steps a ray", "", "", "hit", "off", "first", "all", "first + masks", "auto");
    // SAFETY: the CPU looks at these only between runs, which it waits for.
    let (of, out) = unsafe { (std::slice::from_raw_parts_mut(address(of) as *mut u32, of.len()), std::slice::from_raw_parts_mut(address(out) as *mut u32, out.len())) };
    camera(of);
    for set in ["camera rays", "bounced rays"] {
        point(EVERY);
        if set == "bounced rays" {
            run(m, heap.handle(), &programs[0][0]);
            bounced(of, out, 8);
        }
        // No ray may take steps enough to hang the machine: a few first.
        let some = run_some(m, heap.handle(), &programs[0][0], 1 << 14);
        let most = out[..8 << 14].as_chunks::<8>().0.iter().map(|o| o[3]).max().unwrap_or(0);
        assert!(some < 100.0 && most < 200_000, "{set}: {some} ms, {most} steps");
        // One ray in four is looked at.
        let looked: Vec<Ray> = of
            .as_chunks::<8>()
            .0
            .iter()
            .step_by(4)
            .map(|r| {
                let f = |k: usize| f32::from_bits(r[k]);
                Ray { origin: [f(0), f(1), f(2)], far: f(3), dir: [f(4), f(5), f(6)] }
            })
            .collect();
        for (what, flags, data) in [
            ("all accepted", EVERY, true),
            ("1 in 2 refused", EVERY | refuse(1), true),
            ("7 in 8 refused", EVERY | refuse(7), true),
            ("half the instances masked", mask(1), true),
            ("no ray data", EVERY, false),
        ] {
            point(flags);
            let (heap, programs) = if data { (heap.handle(), &programs[0]) } else { (bare.handle(), &programs[1]) };
            let mut found: Vec<Vec<Found>> = Vec::new();
            let mut steps = Vec::new();
            for p in programs {
                out.fill(0);
                run(m, heap, p);
                steps.push(out.as_chunks::<8>().0.iter().map(|o| u64::from(o[3])).sum::<u64>() as f64 / RAYS as f64);
                found.push(out.as_chunks::<8>().0.iter().copied().step_by(4).collect());
            }
            for (g, p) in found[1..].iter().zip(["first", "all", "first + masks", "auto"]) {
                let d = places.compare(&looked, flags, |_| 0, &found[0], g);
                let same = if data { Same::Hits } else { Same::Bits };
                assert!(same.holds(&d, &places, &looked, |_| 0, &found[0], g), "{set}, {what}, {p}: {d:?}");
            }
            let since = Instant::now();
            // And until "auto" has made up its mind about these rays.
            while since.elapsed() < Duration::from_secs(1) {
                run(m, heap, &programs[4]);
            }
            let mut times: [Vec<f64>; 5] = Default::default();
            for round in 0..rounds {
                for k in 0..5 {
                    let k = (k + round) % 5;
                    times[k].push(run(m, heap, &programs[k]));
                }
            }
            let ms = times.map(|t| median(&t)[0]);
            let hit = found[0].iter().filter(|o| o[1] != NONE).count() * 100 / found[0].len();
            let against = |k: usize| format!("{:.2} ({:.2}x)", ms[k], ms[0] / ms[k]);
            println!(
                "{set:<14}{what:<30}{hit:>6}%{:>9.2}{:>18}{:>18}{:>18}{:>18}   {:.1} / {:.1} / {:.1} / {:.1} / {:.1}",
                ms[0],
                against(1),
                against(2),
                against(3),
                against(4),
                steps[0],
                steps[1],
                steps[2],
                steps[3],
                steps[4]
            );
        }
    }
    point(EVERY);
    camera(of);
    timing_costs(m, heap.handle(), &programs[0][0], &programs[0][1]);
}

/// What taking GPU times (`crate::metal::rays_guard`) costs a frame: 1500
/// small passes of `small`, a barrier between any two, and among them 16
/// dispatches of `asks`, marked and not, in thread groups and by a record.
fn timing_costs(m: &Metal, heap: u64, small: &Program, asks: &Program) {
    // The bridge writes the times to where the tests' guard has them; nobody reads.
    let record = m.new_buffer(1 << 16).expect("a buffer");
    // SAFETY: shared memory of ours that no work uses yet.
    unsafe { (record.cpu as *mut [u32; 3]).write_volatile([2048, 1, 1]) };
    for (what, passes, indirect) in [("16 in 1500 passes", 1500, false), ("16 in 1500 passes, by a record", 1500, true), ("16 alone", 16, false), ("16 alone, by a record", 16, true)] {
        let frame = |marked: bool| {
            let mut s = Stream::default();
            for n in 0..passes {
                if n % (passes / 16) == passes / 32 && n / (passes / 16) < 16 {
                    let p = asks;
                    if indirect {
                        let what = crate::metal::stream::Indirect::Dispatch { pipeline: p.pipeline.handle, threads: p.pipeline.threads, heaps: (heap, 0), arguments: &p.arguments };
                        s.indirect(what, (record.handle, 0), 12, 1, None, 65535);
                    } else {
                        s.dispatch(p.pipeline.handle, p.pipeline.threads, (heap, 0), &p.arguments, [2048, 1, 1]);
                    }
                    if marked {
                        s.time_last((n % 256) as u8);
                    }
                } else {
                    s.dispatch(small.pipeline.handle, small.pipeline.threads, (heap, 0), &small.arguments, [8, 1, 1]);
                }
                s.barrier();
            }
            let words = s.sealed();
            crate::metal::take_gpu_ns();
            let since = Instant::now();
            let serial = m.submit_words(words).expect("submit");
            let cpu = since.elapsed().as_secs_f64() * 1e3;
            assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
            (crate::metal::take_gpu_ns() as f64 / 1e6, cpu)
        };
        let mut times: [[Vec<f64>; 2]; 2] = Default::default();
        for round in 0..400 {
            for k in 0..2 {
                let k = (k + round) % 2;
                let (gpu, cpu) = frame(k == 1);
                times[k][0].push(gpu);
                times[k][1].push(cpu);
            }
        }
        let [[gpu, cpu], [gpu_marked, cpu_marked]] = times.map(|t| t.map(|t| median(&t)));
        println!(
            "timing, {what}: GPU {:.3} ms ({:.3} to {:.3}), marked {:.3} ({:.3} to {:.3}): {:+.3} ms; encoding {:.3} ms, marked {:.3}: {:+.3} ms",
            gpu[0], gpu[1], gpu[2], gpu_marked[0], gpu_marked[1], gpu_marked[2], gpu_marked[0] - gpu[0], cpu[0], cpu_marked[0], cpu_marked[0] - cpu[0]
        );
    }
}
