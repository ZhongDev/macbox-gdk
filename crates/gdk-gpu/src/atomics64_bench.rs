//! What 64-bit image maxima cost on the Metal backend, with no title
//! running: as Metal's own texture atomics
//! (`crate::mac_switches::native_image_minmax`) and under the lock words
//! (`gdk_shader::emit`, "Atomic locks"), as `MACBOX_NATIVE_IMAGE_MINMAX=0`
//! goes back to.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib atomics64_bench -- --ignored --nocapture`
//!
//! A translated console program as passes that rasterize in compute have
//! it: each thread keeps the larger of its key and an R32G32_UINT texel
//! (`image_atomic_umax` of two dwords, the old value not read), the high
//! dword a depth, the low one what is drawn there. The threads fall on 16,
//! 4,096 or a million texels, and their depths come at random (soon few
//! lanes can still raise a texel, and the others skip the lock) or each
//! nearer than all before it (every lane can). A command buffer is 8
//! dispatches of 32,768 threads for the few texels and 64 for the others,
//! with nothing between them, over a texture cleared before it. The threads
//! do nothing else, so the differences are larger than a title's; the
//! texels, depths and wave sizes are made up. Not here: pixel programs, and
//! textures the title also draws to or samples.
//!
//! A line gives the GPU time of a command buffer (`GPUStartTime` to
//! `GPUEndTime`): the median over the rounds, the 10th and 90th
//! percentiles, and the longest, which is what a hitch is made of; and for
//! the locks the lanes that gave up waiting, whose keys may be lost. Each
//! round runs every form once, forwards and backwards in turn. "no usage"
//! is Metal's atomics on a texture made without
//! `MTLTextureUsageShaderAtomic`. `MACBOX_BENCH_ROUNDS` sets the rounds
//! (200).

use std::time::{Duration, Instant};

use gdk_shader::emit::root::{ParamKind, Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::{ComputeIo, StageIo};
use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

use crate::metal::format::mtl;
use crate::metal::texture::SHADER_ATOMIC;
use crate::metal::{ComputePipeline, Metal, Stream, TextureArgs, pages};

pub(crate) const UMIN: u32 = 0x15;
pub(crate) const UMAX: u32 = 0x17;

/// Which texels and values the threads of a dispatch have ([`Threads::of`]).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct Threads {
    /// The texels less one: a power of two less one, of [`SIDE`]² at most.
    pub(crate) texels: u32,
    /// The number of the dispatch's first thread.
    pub(crate) first: u32,
    /// The bits of the high dword that are random, and those that are the
    /// thread's number.
    pub(crate) random: u32,
    pub(crate) rising: u32,
}

/// Texels along a side of the texture.
pub(crate) const SIDE: u32 = 1024;

const TEXEL: u32 = 0x9E37_79B1;
const LOW: u32 = 0x85EB_CA77;
const HIGH: u32 = 0xC2B2_AE3D;

impl Threads {
    /// The texel (along rows) and the value of thread `id` of the dispatch,
    /// as [`compute`]'s program has them.
    pub(crate) fn of(&self, id: u32) -> (u32, u64) {
        let n = id + self.first;
        let high = n.wrapping_mul(HIGH) >> 12 & self.random | n & self.rising;
        (n.wrapping_mul(TEXEL) >> 8 & self.texels, u64::from(high) << 32 | u64::from(n.wrapping_mul(LOW)))
    }

    /// The program's root constants, in the order it takes them.
    fn constants(&self) -> [u32; 4] {
        [self.texels, self.first, self.random, self.rising]
    }
}

pub(crate) const fn v(reg: u32) -> u32 {
    256 + reg
}
pub(crate) const fn vop2(dst: u32, op: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | dst << 17 | src1 << 9 | src0
}
pub(crate) const fn vop3(op: u32, dst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | dst, src0 | src1 << 9 | src2 << 18]
}
/// The console's image dimensions.
pub(crate) const DIM_2D: u32 = 1;
pub(crate) const DIM_3D: u32 = 2;
pub(crate) const DIM_2D_ARRAY: u32 = 5;
/// `image_atomic_<op> v[6:7], v[3:4], s[12:19] dmask:0x3 dim:<dim> unorm`,
/// with v5 the slice or the depth of a `dim` that has one.
pub(crate) const fn image_atomic(op: u32, dim: u32) -> [u32; 2] {
    [0xF000_0000 | op << 18 | 1 << 12 | 3 << 8 | dim << 3, 3 | 6 << 8 | 3 << 16]
}
/// `s_mov_b32 s5, 0; s_load_dwordx8 s[12:19], s[4:5], 0x0`: the texture's
/// descriptor, from the table at s4.
pub(crate) const DESCRIPTOR: [u32; 3] = [0xBE85_0380, 0xF40C_0302, 0xFA00_0000];

/// The root parameters of these programs: four constants in s[0:3], and in
/// s4 the table with the texture's unordered view.
pub(crate) fn roots() -> (Vec<RootParam>, Vec<UsedResource>) {
    let param = |root, sgprs, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
    (
        vec![param(RootType::Constants, 4, 0, 0), param(RootType::Table, 1, 4, 1)],
        vec![UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 1 }],
    )
}

/// `native`, translated.
pub(crate) fn translated(native: &NativeProgram, container: &[u8], options: Options) -> emit::HostShader {
    let container = Container::parse(container).expect("a container");
    let ir = gdk_shader::ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = gdk_shader::io::raise(&ir, native).expect("io");
    emit::emit_with(&container, native, &ir, &st, &io, &res, options).expect("emit")
}

/// A wave32 compute program of 32 threads a group: each thread's value
/// ([`Threads::of`]) into its texel by the image atomic `op` on a texture of
/// `dim`, in slice 1 if it has slices.
pub(crate) fn compute(op: u32, dim: u32, options: Options) -> emit::HostShader {
    let mut w = DESCRIPTOR.to_vec();
    w.extend(vop3(0x346, 1, 7, 128 + 5, v(0))); // v_lshl_add_u32 v1, s7, 5, v0
    w.push(vop2(1, 0x25, 1, 1)); // v_add_nc_u32 v1, s1, v1
    let mul = |w: &mut Vec<u32>, dst: u32, by: u32| {
        w.extend([0x7E00_0000 | 9 << 17 | 1 << 9 | 255, by]); // v_mov_b32 v9, by
        w.extend(vop3(0x169, dst, v(1), v(9), 0)); // v_mul_lo_u32 dst, v1, v9
    };
    mul(&mut w, 2, TEXEL);
    w.push(vop2(2, 0x16, 128 + 8, 2)); // v_lshrrev_b32 v2, 8, v2
    w.push(vop2(2, 0x1B, 0, 2)); // v_and_b32 v2, s0, v2
    w.extend([vop2(3, 0x1B, 255, 2), SIDE - 1]); // v_and_b32 v3, SIDE - 1, v2
    w.push(vop2(4, 0x16, 128 + SIDE.ilog2(), 2)); // v_lshrrev_b32 v4, log2(SIDE), v2
    w.push(0x7E00_0000 | 5 << 17 | 1 << 9 | (128 + 1)); // v_mov_b32 v5, 1
    mul(&mut w, 6, LOW);
    mul(&mut w, 7, HIGH);
    w.push(vop2(7, 0x16, 128 + 12, 7)); // v_lshrrev_b32 v7, 12, v7
    w.push(vop2(7, 0x1B, 2, 7)); // v_and_b32 v7, s2, v7
    w.push(vop2(8, 0x1B, 3, 1)); // v_and_b32 v8, s3, v1
    w.push(vop2(7, 0x1C, v(8), 7)); // v_or_b32 v7, v8, v7
    w.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    w.extend(image_atomic(op, dim));
    w.push(0xBF81_0000); // s_endpgm
    let (layout, used) = roots();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [32, 1, 1] }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let empty: Vec<u8> = [*b"DXBC", [0; 4], [0; 4], [0; 4], [0; 4], [1, 0, 0, 0], [32, 0, 0, 0], [0; 4]].concat();
    translated(&native, &empty, options)
}

/// The root arguments of `sh` (`built`, its layout) for `threads`, with the
/// table at the view heap's start.
pub(crate) fn arguments(sh: &emit::HostShader, built: &crate::pipeline::layout::Layout, threads: &Threads) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    for (index, param) in built.root.params.iter().enumerate() {
        if let ParamKind::Constants { dwords } = param.kind {
            let mut data = vec![0u32; dwords as usize];
            for u in sh.user_data.iter().filter(|u| u.root == RootType::Constants) {
                data[u.index as usize] = threads.constants()[u.dword as usize];
            }
            out.extend(data.iter().flat_map(|d| d.to_le_bytes()));
        } else {
            // Only the locks bind anything else: their words, and beside
            // them a table they do not read.
            let (_, words) = built.marks.expect("the locks' bindings");
            let at = if words as usize == index { pages::view_writes().expect("the lock words") } else { 0 };
            out.resize(out.len().next_multiple_of(8), 0);
            out.extend(at.to_le_bytes());
        }
    }
    out
}

/// [`compute`]'s pipeline and what makes its root arguments; `None` without
/// the converter.
pub(crate) fn pipeline(m: &Metal, op: u32, dim: u32, options: Options) -> Option<(ComputePipeline, impl Fn(&Threads) -> Vec<u8> + use<>)> {
    let sh = compute(op, dim, options);
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let program = with_root_signature(&sh.dxil, &built.root.serialize()).expect("container");
    match m.compute_pipeline(&program, false) {
        Ok(p) => Some((p, move |threads: &Threads| arguments(&sh, &built, threads))),
        Err(e) if e.contains("MACBOX_MSC_LIB") => None,
        Err(e) => panic!("pipeline: {e}"),
    }
}

const GROUPS: u32 = 1024;

fn at(sorted: &[f64], part: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * part).round() as usize]
}

#[test]
#[ignore = "a benchmark: run it alone, on a quiet machine"]
fn atomics64_bench() {
    // Only ever run on purpose: no skipping.
    let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200usize).max(1);
    // This run's own locks, whatever its settings make of them.
    let locks = Options { native_image_minmax: false, ..crate::shader_cache::runtime_options() };
    assert!(locks.atomic_locks, "the locks are off (MACBOX_ATOMIC_LOCKS)");
    let native = Options { native_image_minmax: true, ..locks };
    let plain = 1 | 2 | 0x10;
    let forms = [("locks", locks, plain), ("Metal's own", native, plain | SHADER_ATOMIC), ("the same, no usage", native, plain)].map(|(name, options, usage)| {
        let (p, arguments) = pipeline(m, UMAX, DIM_2D, options).expect("the converter (MACBOX_MSC_LIB)");
        let side = u64::from(SIDE);
        let texture = m
            .texture(TextureArgs { kind: 2, format: mtl::RG32_UINT, width: side, height: side, usage, storage: 2, ..Default::default() })
            .expect("a texture");
        let heap = m.new_buffer(1 << 16).expect("a heap");
        // SAFETY: the buffer's own shared memory, before any use of it.
        unsafe { (heap.cpu as *mut crate::descriptor::metal::Entry).write(crate::descriptor::metal::Entry { gpu: 0, view: texture.resource_id, metadata: 0 }) };
        (name, p, arguments, texture.handle, heap.handle)
    });
    let row = u64::from(SIDE) * 8;
    let zeros = m.new_buffer((row * u64::from(SIDE)) as usize).expect("zeros").handle;
    let submit = |s: &mut Stream| {
        let serial = m.submit(s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(60)) >= serial, "the GPU did not finish");
        let since = Instant::now();
        // The library adds a buffer's time before it is counted as done.
        loop {
            match crate::metal::take_gpu_ns() {
                0 if since.elapsed() < Duration::from_secs(2) => std::thread::yield_now(),
                0 => panic!("no GPU time came back"),
                ns => return ns as f64 / 1e6,
            }
        }
    };
    println!("{rounds} rounds; GPU ms of a command buffer");
    println!("{:<44} {:>9} {:>9} {:>9} {:>9}  lanes that gave up", "", "median", "p10", "p90", "longest");
    for (texels, dispatches, at_random) in
        [(16, 8, true), (16, 8, false), (4096, 64, true), (4096, 64, false), (1 << 20, 64, true), (1 << 20, 64, false)]
    {
        let mut times = [const { Vec::new() }; 3];
        let mut gave_up = 0;
        for round in 0..rounds {
            for k in 0..forms.len() {
                let k = if round % 2 == 0 { k } else { forms.len() - 1 - k };
                let (_, p, arguments, texture, heap) = &forms[k];
                let mut s = Stream::default();
                s.upload(zeros, 0, row, row * u64::from(SIDE), *texture, 0, 0, [0; 3], [SIDE, SIDE, 1]);
                submit(&mut s);
                pages::take_locks_given_up();
                let mut s = Stream::default();
                for n in 0..dispatches {
                    let (random, rising) = if at_random { (u32::MAX, 0) } else { (0, u32::MAX) };
                    let threads = Threads { texels: texels - 1, first: n * GROUPS * 32, random, rising };
                    s.dispatch(p.handle, p.threads, (*heap, 0), &arguments(&threads), [GROUPS, 1, 1]);
                }
                times[k].push(submit(&mut s));
                gave_up += pages::take_locks_given_up();
            }
        }
        let depths = if at_random { "depths at random" } else { "each nearer than the last" };
        println!("{texels} texels, {depths}, {dispatches} x {} threads", GROUPS * 32);
        for ((name, ..), mut t) in forms.iter().zip(times) {
            t.sort_by(f64::total_cmp);
            let lost = if *name == "locks" { gave_up.to_string() } else { String::new() };
            println!("    {name:<40} {:>9.3} {:>9.3} {:>9.3} {:>9.3}  {lost}", at(&t, 0.5), at(&t, 0.1), at(&t, 0.9), at(&t, 1.0));
        }
    }
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
}
