//! The time shading arithmetic takes on the Metal backend under three
//! settings of the translator, with no title running:
//! `MACBOX_RCP_EXACT_SHORT` (reciprocals in four instructions),
//! `MACBOX_ZERO_MUL_SHORT` (the multiply where a zero wins) and
//! `MACBOX_NEED_PASS` (old register values nothing reads are not kept).
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib shading_bench -- --ignored --nocapture`
//!
//! Synthetic GFX10 compute programs of the kind a title shades a tile with:
//! each thread reads a point (four floats) and which of [`LAYERS`] layers it
//! has (a bit each, about half of them), and goes a few rounds of a loop. In
//! a round every layer in turn works out [`VALUES`] values of its own in the
//! lanes that have it, every other one behind a branch; then every layer,
//! under its mask again, adds them up. So each layer's registers keep an old
//! value round the loop that no lane ever reads. [`HELD`] more values stay in
//! registers throughout. Four programs, by what the layers do: mostly
//! reciprocals, mostly multiplies where a zero wins, neither (additions,
//! multiplies and shifts), and a mix. Before it is timed, each setting must
//! give every thread the bits the old forms give.
//!
//! Not here: a title's memory reads, textures and group memory, where a
//! program may spend most of its time, wave operations, and ray walks
//! (`bvh_bench`). A program here has far more of the one thing than a
//! title's, so take the sign and the order of a difference from it, not its
//! share of a frame.
//!
//! Times are the GPU's own, one dispatch a command buffer, in the order
//! A B B A; a figure is the median over the rounds of B's time over A's, with
//! the 95% interval of a bootstrap: below 0, the setting is faster than the
//! old forms. The first line of each program is the old forms against
//! themselves: its interval is what the machine can tell apart today.
//! `MACBOX_BENCH_ROUNDS` sets the rounds (200, under a minute); 0 only checks
//! the results.

use std::time::{Duration, Instant};

use gdk_shader::emit::Options;
use gdk_shader::rays::walk::compute;

use crate::atomics64_bench::{v, vop2, vop3};
use crate::bvh_bench::{Program, address, median, settings, timed, title_memory, translated};
use crate::metal::{Metal, Stream};

const THREADS: usize = 1 << 20;
const LAYERS: u32 = 8;
/// Values a layer works out, in how many steps each, and values held from
/// the start to the end.
const VALUES: u32 = 4;
const STEPS: u32 = 4;
const HELD: u32 = 24;
/// Rounds of the loop.
const ROUNDS: u32 = 10;

const MUL_LEGACY: u32 = 0x07;
const MUL: u32 = 0x08;
const ADD: u32 = 0x03;
const AND: u32 = 0x1B;
const XOR: u32 = 0x1D;
const SHR: u32 = 0x16;

/// What the layers of a program are made of.
#[derive(Clone, Copy, PartialEq)]
enum Work {
    Reciprocals,
    ZeroMultiplies,
    Neither,
    Mix,
}

/// The program: v[3:6] the point (v6's bits which layers the thread has),
/// v7 the sum, v[8:11] scratch, v[16..] what is held, then the layers'
/// values; s[24..] the layers' masks, s20 the round, s22 all lanes.
fn program(work: Work) -> Vec<u32> {
    let (held, own) = (|k: u32| 16 + k % HELD, |layer: u32, k: u32| 16 + HELD + layer * VALUES + k % VALUES);
    let vop1 = |op: u32, dst: u32, src: u32| 0x7E00_0000 | dst << 17 | op << 9 | src;
    // Inline 1.0 and 0.5.
    let (one, half) = (242, 240);
    let mut w = vec![
        0xF40C_0200, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x8F15_8502, // s_lshl_b32 s21, s2, 5
        vop2(1, 0x25, 21, 0), // v_add_nc_u32 v1, s21, v0
        vop2(2, 0x1A, 128 + 4, 1), // v_lshlrev_b32 v2, 4, v1
        0xDC38_8000, 0x030A_0002, // global_load_dwordx4 v[3:6], v2, s[10:11]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        vop1(0x01, 7, 128), // v_mov_b32 v7, 0
        0xBE94_0380, // s_mov_b32 s20, 0
        0xBE96_037E, // s_mov_b32 s22, exec_lo
    ];
    for k in 0..HELD {
        // v_mad_f32 held, point, 0.5, the one before
        w.extend(vop3(0x141, held(k), v(3 + k % 3), half, if k == 0 { v(4) } else { v(held(k - 1)) }));
        w.push(vop2(held(k), MUL, half, held(k)));
    }
    for layer in 0..LAYERS {
        for k in 0..VALUES {
            w.push(vop1(0x01, own(layer, k), v(3 + (layer + k) % 3))); // v_mov_b32
        }
    }
    let start = w.len();
    for layer in 0..LAYERS {
        w.push(vop2(8, AND, 128 + (1 << (layer % 6)), if layer < 6 { 6 } else { 12 })); // v_and_b32 v8, bit, v6
        if layer >= 6 {
            // Bits 6 and up from a shifted copy.
            let and = w.pop().expect("the and");
            w.push(vop2(12, SHR, 128 + 6, 6)); // v_lshrrev_b32 v12, 6, v6
            w.push(and);
        }
        w.push(0x7C00_0000 | 0xC5 << 17 | 8 << 9 | 128); // v_cmp_ne_u32 vcc, 0, v8
        w.push(0xBE80_036A | (24 + layer) << 16); // s_mov_b32 s<24 + layer>, vcc_lo
        w.push(0x877E_007E | (24 + layer) << 8); // s_and_b32 exec_lo, exec_lo, s<24 + layer>
        let mut body = Vec::new();
        for (k, step) in (0..VALUES * STEPS).map(|n| (n / STEPS, n % STEPS)) {
            // The round's point or a value held, and another one or the
            // layer's own so far.
            let a = if step == 0 { 3 + (layer + k) % 3 } else { held(layer * 7 + k * 5 + step * 9) };
            let b = match (k, step) {
                (_, 1..) => own(layer, k),
                (0, _) => held(layer * 3 + 1),
                _ => own(layer, k - 1),
            };
            let to = own(layer, k);
            let kind = match work {
                Work::Mix => [Work::Neither, Work::ZeroMultiplies, Work::Neither, Work::Reciprocals][(k + step) as usize % 4],
                all => all,
            };
            match kind {
                Work::Reciprocals => {
                    let (a, b) = if step == 0 { (a, b) } else { (b, a) };
                    body.push(vop2(9, ADD, one, a)); // v_add_f32 v9, 1.0, a
                    body.push(vop1(0x2A, 9, v(9))); // v_rcp_f32 v9, v9
                    body.push(vop2(to, MUL, v(9), b));
                }
                Work::ZeroMultiplies => {
                    body.push(vop2(9, MUL_LEGACY, v(a), b));
                    body.extend(vop3(0x140, to, v(9), v(b), v(a))); // v_mad_legacy_f32
                    body.push(vop2(to, MUL, half, to));
                }
                _ => {
                    body.push(vop2(9, ADD, v(a), b));
                    body.push(vop2(10, SHR, 128 + 9, a)); // v_lshrrev_b32 v10, 9, a
                    body.push(vop2(10, XOR, v(b), 10));
                    body.extend([vop2(10, AND, 255, 10), 0x3FFF_FFFF]); // of size below 2
                    body.extend(vop3(0x141, to, v(9), half, v(10))); // v_mad_f32
                    body.push(vop2(to, MUL, half, to));
                }
            }
        }
        if layer % 2 == 0 {
            w.push(0xBF88_0000 | body.len() as u32); // s_cbranch_execz past it
        }
        w.extend(body);
        w.push(0xBEFE_0316); // s_mov_b32 exec_lo, s22
    }
    for layer in 0..LAYERS {
        w.push(0x877E_007E | (24 + layer) << 8);
        for k in 0..VALUES {
            w.push(vop2(7, ADD, v(own(layer, k)), 7));
        }
        w.push(vop2(7, MUL, half, 7));
        w.push(0xBEFE_0316);
    }
    // The next round has another point (so that nothing can be worked out
    // once for all of them) and other layers.
    w.push(vop2(11, SHR, 128 + 5, 6)); // v_lshrrev_b32 v11, 5, v6
    w.push(vop2(6, XOR, v(11), 6));
    for k in 3..6 {
        w.push(vop2(k, ADD, v(7), k));
        w.push(vop2(k, MUL, half, k));
    }
    w.extend([0x8014_8114, 0xBF0A_8014 | ROUNDS << 8]); // s_add_u32 s20, s20, 1; s_cmp_lt_u32 s20, ROUNDS
    let back = start as i32 - (w.len() as i32 + 1);
    w.push(0xBF85_0000 | back as u32 & 0xFFFF); // s_cbranch_scc1 start
    for k in 0..HELD {
        w.push(vop2(3 + k % 3, XOR, v(held(k)), 3 + k % 3));
    }
    w.extend([
        vop1(0x01, 6, v(7)),
        0xDC78_8000, 0x000C_0302, // global_store_dwordx4 v2, v[3:6], s[12:13]
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// One dispatch over every thread; the GPU's milliseconds.
fn run(m: &Metal, heap: u64, p: &Program) -> f64 {
    let mut s = Stream::default();
    s.dispatch(p.pipeline.handle, p.pipeline.threads, (heap, 0), &p.arguments, [THREADS as u32 / 32, 1, 1]);
    timed(m, &mut s)
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn shading_bench() {
    // Only ever run on purpose: no skipping.
    let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200usize);
    let (points, out, header) = (title_memory(THREADS * 16), title_memory(THREADS * 16), title_memory(64));
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    for (k, a) in [address(points), address(out)].into_iter().enumerate() {
        header[2 * k + 2] = a as u32;
        header[2 * k + 3] = (a >> 32) as u32;
    }
    // Floats in [0, 1), an eighth of them zeros; and any bits.
    let mut x = 0x9E37_79B9u32;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for p in points.chunks_exact_mut(4) {
        for f in &mut p[..3] {
            let bits = next();
            *f = if bits % 8 == 0 { 0.0 } else { (bits >> 8) as f32 / (1 << 24) as f32 }.to_bits();
        }
        p[3] = next();
    }
    let old = Options { short_rcp: false, short_zero_mul: false, need_pass: false, ..settings() };
    let all = Options { short_rcp: true, short_zero_mul: true, need_pass: true, ..old };
    for (name, work) in [
        ("reciprocals", Work::Reciprocals),
        ("multiplies where a zero wins", Work::ZeroMultiplies),
        ("neither", Work::Neither),
        ("a mix", Work::Mix),
    ] {
        let vgprs = (16 + HELD + LAYERS * VALUES).next_multiple_of(8) as u16;
        let native = compute(&program(work), vgprs, false);
        let make = |options| translated(m, &native, options, false, address(header), table);
        let a = make(old);
        let settings = [
            ("nothing (the old forms against themselves)", make(old)),
            ("MACBOX_RCP_EXACT_SHORT=1", make(Options { short_rcp: true, ..old })),
            ("MACBOX_ZERO_MUL_SHORT=1", make(Options { short_zero_mul: true, ..old })),
            ("MACBOX_NEED_PASS=1", make(Options { need_pass: true, ..old })),
            ("all three", make(all)),
        ];
        run(m, heap.handle(), &a);
        let want = out.to_vec();
        let whole = want.chunks_exact(4).filter(|o| f32::from_bits(o[3]).is_finite() && o[3] != 0).count();
        assert!(whole > THREADS * 9 / 10, "{name}: {whole} of {THREADS} sums are numbers");
        for (what, p) in &settings {
            out.fill(0);
            run(m, heap.handle(), p);
            let same = out.chunks_exact(4).zip(want.chunks_exact(4)).filter(|(a, b)| a == b).count();
            assert_eq!(same, THREADS, "{name}, {what}: threads with the same results");
        }
        println!("{name}: {THREADS} threads, the same results in every setting");
        if rounds == 0 {
            continue;
        }
        // A second of work brings the clocks up.
        let since = Instant::now();
        while since.elapsed() < Duration::from_secs(1) {
            run(m, heap.handle(), &a);
        }
        for (what, b) in &settings {
            let (mut ratios, mut of_a, mut of_b) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..rounds {
                let t = [&a, b, b, &a].map(|p| run(m, heap.handle(), p));
                ratios.push(((t[1] + t[2]) / (t[0] + t[3])).ln());
                of_a.push((t[0] + t[3]) / 2.0);
                of_b.push((t[1] + t[2]) / 2.0);
            }
            let percent = median(&ratios).map(|r| 100.0 * (r.exp() - 1.0));
            println!(
                "  {:+6.2}% [{:+.2}, {:+.2}]  {:.3} -> {:.3} ms  {what}",
                percent[0],
                percent[1],
                percent[2],
                median(&of_a)[0],
                median(&of_b)[0]
            );
        }
    }
}
