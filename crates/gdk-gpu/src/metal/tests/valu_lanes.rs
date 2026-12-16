//! Float lowerings checked bit for bit on the GPU this runs on (some hold
//! on Apple GPUs only), through the bridge and the converter, as a title's
//! programs run.
//! Each program is a synthetic RDNA2 compute program of 32-lane groups in
//! which lane `i` loads four dwords at byte `16 i` of a raw buffer into
//! `v1..v4`, runs a body that leaves its result in `v0`, and stores `v0` at
//! byte `4 i` of another.

use super::{Duration, Entry, Memory, Stream, bridge};
use crate::metal::Metal;
use gdk_shader::emit::root::{Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::{ComputeIo, StageIo};
use gdk_shader::{
    Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource,
};

const S_ENDPGM: u32 = 0xBF81_0000;

/// VOP3 `op v<vdst>, src0, src1, src2` (no modifiers; 256 + n is VGPR n).
pub(super) const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

pub(super) const fn v(n: u8) -> u16 {
    256 + n as u16
}

/// MUBUF `op v<vdata>, v<vaddr>, s[srsrc:srsrc+3], 0 offen`.
const fn mubuf(op: u32, vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    [
        0xE000_0000 | op << 18 | 1 << 12,
        vaddr as u32 | (vdata as u32) << 8 | (srsrc as u32 >> 2) << 16 | 128 << 24,
    ]
}

/// The whole program around `body`.
fn program(body: &[u32]) -> Vec<u32> {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0 (the inputs)
        0xFA00_0000,
        0xF408_0302, // s_load_dwordx4 s[12:15], s[4:5], 32 (the results)
        0xFA00_0020,
        0x8F14_8507, // s_lshl_b32 s20, s7, 5 (the group's first lane)
        0x4A0C_0014, // v_add_nc_u32 v6, s20, v0
        0x340E_0C84, // v_lshlrev_b32 v7, 4, v6
        0x3410_0C82, // v_lshlrev_b32 v8, 2, v6
    ];
    w.extend(mubuf(0x0E, 7, 1, 8)); // buffer_load_dwordx4 v[1:4], v7, s[8:11]
    w.extend_from_slice(body);
    w.extend(mubuf(0x1C, 8, 0, 12)); // buffer_store_dword v0, v8, s[12:15]
    w.push(S_ENDPGM);
    w
}

/// Runs `body` translated with `options` over `cases`, one lane each:
/// the lanes' results, and the DXIL's size in bytes; `None` where the
/// converter is missing (the test is then skipped).
pub(super) fn run(
    m: &Metal,
    name: &str,
    body: &[u32],
    cases: &[[u32; 4]],
    options: Options,
) -> Option<(Vec<u32>, usize)> {
    let mut empty = Vec::with_capacity(32);
    empty.extend_from_slice(b"DXBC");
    empty.extend_from_slice(&[0u8; 16]);
    empty.extend_from_slice(&1u32.to_le_bytes());
    empty.extend_from_slice(&32u32.to_le_bytes());
    empty.extend_from_slice(&0u32.to_le_bytes());
    let container = Container::parse(&empty).expect("empty container");
    let words = program(body);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
        ],
        // 7 user SGPRs, the group's x in s7.
        io: StageIo::Cs(ComputeIo {
            rsrc2: 7 << 1 | 1 << 7,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ir = gdk_shader::ir::build(&native.code, false, 16).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st))
        .expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");
    let options = Options {
        host_wave32: true,
        narrow_waves: true,
        ..options
    };
    let sh =
        emit::emit_with(&container, &native, &ir, &st, &io, &res, options).expect("translates");
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let dxil = with_root_signature(&sh.dxil, &built.root.serialize()).expect("root signature");
    let pipe = match m.compute_pipeline(&dxil, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return None;
        }
        Err(e) => panic!("{name}: pipeline: {e}"),
    };
    let lanes = cases.len().div_ceil(32) * 32;
    let heap = Memory::new(0x1_0000);
    let wrapped = m.wrap(heap.at, heap.len).expect("wrap heap");
    let input = m.new_buffer(lanes * 16).expect("inputs");
    let output = m.new_buffer(lanes * 4).expect("results");
    // SAFETY: new shared buffers of these sizes, and a heap of 64 KiB.
    unsafe {
        let words = std::slice::from_raw_parts_mut(input.cpu as *mut u32, lanes * 4);
        words.fill(0);
        for (i, case) in cases.iter().enumerate() {
            words[4 * i..4 * i + 4].copy_from_slice(case);
        }
        std::slice::from_raw_parts_mut(output.cpu as *mut u32, lanes).fill(0xDEAD_BEEF);
        let e = heap.at.cast::<Entry>();
        e.add(0).write(Entry {
            gpu: input.gpu,
            view: 0,
            metadata: (lanes * 16) as u64,
        });
        e.add(1).write(Entry {
            gpu: output.gpu,
            view: 0,
            metadata: (lanes * 4) as u64,
        });
    }
    let mut s = Stream::default();
    s.dispatch(
        pipe.handle,
        pipe.threads,
        (wrapped.handle, 0),
        &[0u8; 64],
        [(lanes / 32) as u32, 1, 1],
    );
    s.barrier();
    let serial = m.submit(&mut s).expect("submit");
    assert!(
        m.wait(serial, Duration::from_secs(10)) >= serial,
        "{name}: the dispatch did not finish"
    );
    assert_eq!(m.errors(), 0, "{name}: GPU errors");
    // SAFETY: the GPU has finished.
    let results =
        unsafe { std::slice::from_raw_parts(output.cpu as *const u32, cases.len()) }.to_vec();
    for h in [pipe.handle, input.handle, output.handle, wrapped.handle] {
        m.release(h);
    }
    Some((results, sh.dxil.len()))
}

pub(super) fn nan(x: u32) -> bool {
    x & 0x7FFF_FFFF > 0x7F80_0000
}

fn denormal(x: u32) -> bool {
    x & 0x7F80_0000 == 0 && x & 0x007F_FFFF != 0
}

/// What `MACBOX_FAST_FLUSH` (without `MACBOX_FAST_MIN_MAX=0`) takes of the
/// GPU (`gdk_shader`'s `lower::fast_math`, "Hosts that read denormals as
/// zeros"): that it flushes the denormal results of float adds, subtracts,
/// multiplies and multiply-adds of operands it cannot see at compile time,
/// and compares denormals as zeros. Then, that maximums, minimums and
/// medians, of inputs and of such results, give the bits they gave before
/// (`no_fast_min_max`, decided on the bits) over zeros, denormals, normals,
/// infinities and NaNs. On a GPU that keeps denormals this fails, and the
/// switch must be off there.
#[test]
fn apple_gpus_read_denormals_as_zeros_and_flush_float_results() {
    let name = "apple_gpus_read_denormals_as_zeros_and_flush_float_results";
    let Some(m) = bridge(name) else { return };
    let (add, sub, mul, max, min) = (0x103, 0x104, 0x108, 0x110, 0x10F);
    let (fma, mad, max3, med3) = (0x14B, 0x141, 0x154, 0x157);

    // The host's own arithmetic, as the lowering writes it (no flush of
    // its own): operands whose exact result is a denormal.
    let (half, tiny, tinier) = (0x3F00_0000, 0x0D80_0000, 0x3080_0000); // 0.5, 2^-100, 2^-30
    let probes: [(&str, Vec<u32>, [u32; 4]); 8] = [
        (
            "v_sub_f32 of the two smallest normals",
            vop3(sub, 0, v(1), v(2), 0).to_vec(),
            [0x0080_0001, 0x0080_0000, 0, 0],
        ),
        (
            "v_add_f32 of a normal and its negated neighbour",
            vop3(add, 0, v(1), v(2), 0).to_vec(),
            [0x0080_0001, 0x8080_0000, 0, 0],
        ),
        (
            "v_mul_f32 of 1.5 * 2^-126 and 0.5",
            vop3(mul, 0, v(1), v(2), 0).to_vec(),
            [0x00C0_0000, half, 0, 0],
        ),
        (
            "v_mul_f32 of 2^-100 and 2^-30",
            vop3(mul, 0, v(1), v(2), 0).to_vec(),
            [tiny, tinier, 0, 0],
        ),
        (
            "v_mul_f32 of -2^-100 and 2^-30",
            vop3(mul, 0, v(1), v(2), 0).to_vec(),
            [tiny | 0x8000_0000, tinier, 0, 0],
        ),
        (
            "v_fma_f32 (FMad) of 2^-100, 2^-30 and 0",
            vop3(fma, 0, v(1), v(2), v(3)).to_vec(),
            [tiny, tinier, 0, 0],
        ),
        (
            "v_fma_f32 (FMad) of 1.5 * 2^-126, 0.5 and -0",
            vop3(fma, 0, v(1), v(2), v(3)).to_vec(),
            [0x00C0_0000, half, 0x8000_0000, 0],
        ),
        (
            "v_mad_f32 of 2^-100, 2^-30 and 2^-149",
            vop3(mad, 0, v(1), v(2), v(3)).to_vec(),
            [tiny, tinier, 1, 0],
        ),
    ];
    let mut kept = Vec::new();
    for (what, body, case) in &probes {
        let Some((r, _)) = run(m, name, body, &[*case], Options::default()) else {
            return;
        };
        println!("{what}: {:#010x}", r[0]);
        if denormal(r[0]) {
            kept.push(format!("{what}: {:#010x}", r[0]));
        }
    }
    // A maximum of a denormal and -0 through the compare-with-zero forms:
    // +0 only where the compare reads the denormal as zero.
    let flush = Options {
        fast_flush: true,
        fast_math: true,
        ..Options::default()
    };
    let Some((r, _)) = run(
        m,
        name,
        &vop3(max, 0, v(1), v(2), 0),
        &[[1, 0x8000_0000, 0, 0], [0x807F_FFFF, 0, 0, 0]],
        flush,
    ) else {
        return;
    };
    println!("v_max_f32 of a denormal and a zero, compared with zero: {r:#010x?}");
    if r != [0, 0] {
        kept.push(format!(
            "a compare with zero kept a denormal: max gave {r:#010x?}, want [+0, +0]"
        ));
    }
    assert!(
        kept.is_empty(),
        "this GPU keeps denormals; MACBOX_FAST_FLUSH's forms are not exact on it:\n{}",
        kept.join("\n")
    );

    // Maximums, minimums and medians against the lowering on the bits.
    let edges = [
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x007F_FFFF,
        0x807F_FFFF,
        0x0080_0000,
        0x8080_0000,
        0x0080_0001,
        0x00C0_0000,
        half,
        tiny,
        tinier,
        0x3F80_0000,
        0xBF80_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
    ];
    let mut cases = Vec::new();
    for &a in &edges {
        for &b in &edges {
            for c in [
                edges[(a ^ b) as usize % edges.len()],
                edges[(a.wrapping_add(b) >> 3) as usize % edges.len()],
            ] {
                cases.push([a, b, c, 0]);
            }
        }
    }
    let arith = |ops: &[(u16, u8, u16, u16)], last: [u32; 2]| {
        let mut words: Vec<u32> = ops
            .iter()
            .flat_map(|&(op, dst, a, b)| vop3(op, dst, a, b, 0))
            .collect();
        words.extend(last);
        words
    };
    let sums = [
        (add, 4, v(1), v(2)),
        (sub, 5, v(2), v(3)),
        (add, 6, v(3), v(1)),
    ];
    let programs = [
        ("v_max_f32", vop3(max, 0, v(1), v(2), 0).to_vec()),
        ("v_min_f32", vop3(min, 0, v(1), v(2), 0).to_vec()),
        ("v_med3_f32", vop3(med3, 0, v(1), v(2), v(3)).to_vec()),
        ("v_med3_f32 with 0 and 1", vop3(med3, 0, v(1), 128, 242).to_vec()),
        (
            "v_med3_f32 of a difference with 1 and 0",
            arith(&[(sub, 4, v(1), v(2))], vop3(med3, 0, 242, 128, v(4))),
        ),
        ("v_max3_f32", vop3(max3, 0, v(1), v(2), v(3)).to_vec()),
        ("v_max_f32 with 0", vop3(max, 0, v(1), 128, 0).to_vec()),
        (
            "v_max_f32 of a sum and v3",
            arith(&[(add, 4, v(1), v(2))], vop3(max, 0, v(4), v(3), 0)),
        ),
        (
            "v_max_f32 of two differences",
            arith(
                &[(sub, 4, v(1), v(2)), (sub, 5, v(2), v(3))],
                vop3(max, 0, v(4), v(5), 0),
            ),
        ),
        (
            "v_min_f32 of two products",
            arith(
                &[(mul, 4, v(1), v(2)), (mul, 5, v(2), v(3))],
                vop3(min, 0, v(4), v(5), 0),
            ),
        ),
        (
            "v_max3_f32 of three sums",
            arith(&sums, vop3(max3, 0, v(4), v(5), v(6))),
        ),
        (
            "v_med3_f32 of three sums",
            arith(&sums, vop3(med3, 0, v(4), v(5), v(6))),
        ),
        (
            "v_max_f32 of a multiply-add and a product",
            [
                vop3(fma, 4, v(1), v(2), v(3)),
                vop3(mul, 5, v(1), v(3), 0),
                vop3(max, 0, v(4), v(5), 0),
            ]
            .concat(),
        ),
        (
            "v_min_f32 of a v_mad_f32 and a difference",
            [
                vop3(mad, 4, v(1), v(2), v(3)),
                vop3(sub, 5, v(1), v(3), 0),
                vop3(min, 0, v(4), v(5), 0),
            ]
            .concat(),
        ),
    ];
    let before = Options {
        no_fast_min_max: true,
        ..Options::default()
    };
    for (what, body) in &programs {
        let Some((want, old_bytes)) = run(m, name, body, &cases, before) else {
            return;
        };
        for (switches, options) in [
            ("neither", Options::default()),
            ("fast flush and fast math", flush),
        ] {
            let Some((got, bytes)) = run(m, name, body, &cases, options) else {
                return;
            };
            println!("{what}, {switches}: DXIL {old_bytes} -> {bytes} bytes");
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    g == w || nan(g) && nan(w),
                    "{what}, {switches}, {:#010x?}: {g:#010x}, want {w:#010x}",
                    cases[i]
                );
            }
        }
    }
}

/// MTBUF `tbuffer_load_format_<x|xy|xyz|xyzw>` (`op` 0-3) `v<vdata>,
/// v<vaddr>, s[srsrc:srsrc+3], 0 offen format:<format>`.
const fn mtbuf(op: u32, format: u32, vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    [
        0x3A << 26 | (format & 0x7F) << 19 | (op & 7) << 16 | 1 << 12,
        vaddr as u32 | (vdata as u32) << 8 | (srsrc as u32 >> 2) << 16 | 128 << 24,
    ]
}

/// Every code of every normalized channel of the typed buffer formats
/// (8 and 16 bits, the 10_11_11, 11_11_10, 2_10_10_10 and 10_10_10_2
/// packings), UNORM and SNORM, loads (`tbuffer_load_format_*`) as the
/// float nearest its quotient, `a / (2^w - 1)` or `s / (2^(w-1) - 1)` (the
/// two lowest signed codes -1.0): without division (`lower::formats`,
/// `norm_quotient`, the default) as in integers (`no_float_norm`), bit
/// for bit, on the GPU this runs on.
#[test]
fn normalized_typed_loads_give_the_nearest_float_for_every_code() {
    let name = "normalized_typed_loads_give_the_nearest_float_for_every_code";
    let Some(m) = bridge(name) else { return };
    // (format, its name, channel widths from the lowest bits, signed).
    let formats: [(u32, &str, &[u32], bool); 12] = [
        (1, "8_UNORM", &[8], false),
        (2, "8_SNORM", &[8], true),
        (7, "16_UNORM", &[16], false),
        (8, "16_SNORM", &[16], true),
        (30, "10_11_11_UNORM", &[11, 11, 10], false),
        (31, "10_11_11_SNORM", &[11, 11, 10], true),
        (37, "11_11_10_UNORM", &[10, 11, 11], false),
        (38, "11_11_10_SNORM", &[10, 11, 11], true),
        (44, "10_10_10_2_UNORM", &[2, 10, 10, 10], false),
        (45, "10_10_10_2_SNORM", &[2, 10, 10, 10], true),
        (50, "2_10_10_10_UNORM", &[10, 10, 10, 2], false),
        (51, "2_10_10_10_SNORM", &[10, 10, 10, 2], true),
    ];
    let mut checked = 0;
    for (format, label, widths, signed) in formats {
        let mut at = 0;
        let mut seen = Vec::new();
        for (k, &w) in widths.iter().enumerate() {
            let shift = at;
            at += w;
            // Each width once per format: the others are the same code.
            if seen.contains(&w) {
                continue;
            }
            seen.push(w);
            // Load channels 0..=k into v10.., keep channel k.
            let mut body = mtbuf(k as u32, format, 7, 10, 8).to_vec();
            body.push(0x7E00_0200 | (256 + 10 + k as u32)); // v_mov_b32 v0, v(10 + k)
            let codes: Vec<u32> = (0..1u32 << w).collect();
            let cases: Vec<[u32; 4]> = codes.iter().map(|&a| [a << shift, 0, 0, 0]).collect();
            let want: Vec<u32> = codes
                .iter()
                .map(|&a| {
                    if signed {
                        let top = (1i32 << (w - 1)) - 1;
                        let s = ((a << (32 - w)) as i32) >> (32 - w);
                        (s.max(-top) as f32 / top as f32).to_bits()
                    } else {
                        (a as f32 / ((1u32 << w) - 1) as f32).to_bits()
                    }
                })
                .collect();
            let mut sizes = Vec::new();
            for (form, no_float_norm) in [("in integers", true), ("without division", false)] {
                let options = Options {
                    no_float_norm,
                    ..Options::default()
                };
                let Some((got, bytes)) = run(m, name, &body, &cases, options) else {
                    return;
                };
                sizes.push(bytes);
                for (&a, (&g, &w_)) in codes.iter().zip(got.iter().zip(&want)) {
                    assert_eq!(
                        g, w_,
                        "{label} channel {k} ({w} bits), {form}: code {a:#x} loads as {g:#010x}, want {w_:#010x}"
                    );
                }
                checked += codes.len();
            }
            println!(
                "{label} channel {k} ({w} bits): every code exact; DXIL {} -> {} bytes",
                sizes[0], sizes[1]
            );
        }
    }
    println!("{checked} loads checked");
}
