//! Wide title-memory loads whose offsets in their copy wrap past 32 bits
//! (`gdk_shader::emit::Options::bvh_wide_shift`, `MACBOX_BVH_WIDE_SHIFT=1`),
//! through the bridge and the converter on this GPU: a copy that starts 16
//! KiB into its first 64 KiB page (a wrap of its own, which takes that page)
//! is read from before its first byte, across its end into the next copy's
//! page, and in between, by loads of two to four dwords, and every dword is
//! the same read a dword a call (`Options::no_wide_memory`), four a call
//! with a branch for the lanes that wrap (the default) and four a call with
//! selects (the switch), with the converter's bounds checks.

use super::{Duration, Memory, Stream, bridge};
use crate::metal::{memory, pages};
use gdk_shader::emit::root::{Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::{ComputeIo, StageIo};
use gdk_shader::{Container, HwStage, NativeProgram, RootParam, RootType};

const KIB: usize = 1 << 10;
/// Where the first copy starts in its memory, and its length.
const FIRST: usize = 16 * KIB;
const FIRST_LEN: usize = 112 * KIB;
/// The second copy, right after the first.
const SECOND_LEN: usize = 128 * KIB;
/// Dwords the program loads: `global_load_dwordx2`, `x3`, `x4`, then
/// `s_load_dwordx2`, `x4`, all at one pointer.
const LOADS: [(u32, bool); 5] = [(2, false), (3, false), (4, false), (2, true), (4, true)];
const OUT: usize = 15;

/// The program: the five loads at the pointer in s[0:1], their dwords
/// stored one by one at the pointer in s[2:3].
fn program() -> Vec<u32> {
    let s_load = |op: u32, sdata: u32| [0xF400_0000 | op << 18 | sdata << 6, 0xFA00_0000];
    // vaddr v0, saddr s[saddr:saddr+1].
    let global = |op: u32, vdst: u32, data: u32, saddr: u32, offset: u32| {
        [0xDC00_0000 | op << 18 | 2 << 14 | offset, data << 8 | saddr << 16 | vdst << 24]
    };
    let v_mov = |vdst: u32, src: u32| 0x7E00_0000 | vdst << 17 | 1 << 9 | src;
    let mut w = Vec::new();
    w.extend(s_load(1, 12)); // s_load_dwordx2 s[12:13], s[0:1], 0
    w.extend(s_load(2, 16)); // s_load_dwordx4 s[16:19], s[0:1], 0
    w.push(v_mov(0, 128)); // v0 = 0
    w.extend(global(13, 1, 0, 0, 0)); // global_load_dwordx2 v[1:2], v0, s[0:1]
    w.extend(global(15, 3, 0, 0, 0)); // global_load_dwordx3 v[3:5], v0, s[0:1]
    w.extend(global(14, 6, 0, 0, 0)); // global_load_dwordx4 v[6:9], v0, s[0:1]
    w.push(0xBF8C_0000); // s_waitcnt 0
    for k in 0..9 {
        w.extend(global(28, 0, 1 + k, 2, 4 * k)); // global_store_dword v0, v(1+k), s[2:3] offset:4k
    }
    for (k, s) in [12, 13, 16, 17, 18, 19].into_iter().enumerate() {
        w.push(v_mov(10, s));
        w.extend(global(28, 0, 10, 2, 4 * (9 + k as u32)));
    }
    w.push(0xBF81_0000); // s_endpgm
    w
}

/// The value of the title dword at byte `p` as the default reads it with
/// bounds checks: a copy's own dword, else 0; `None` for an address that is
/// not a multiple of 4.
fn want_at(p: u64, first: &[u32], second: &[u32], second_at: u64, first_at: u64) -> Option<u32> {
    if !p.is_multiple_of(4) {
        return None;
    }
    let of = |at: u64, words: &[u32]| p.checked_sub(at).and_then(|d| words.get(d as usize / 4)).copied();
    Some(of(first_at, first).or_else(|| of(second_at, second)).unwrap_or(0))
}

#[test]
fn wide_loads_from_before_a_copys_start_read_the_same_with_the_shift() {
    let name = "wide_loads_from_before_a_copys_start_read_the_same_with_the_shift";
    let Some(m) = bridge(name) else { return };

    let code = program();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 11,
        layout: vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut empty_dxbc = b"DXBC".to_vec();
    empty_dxbc.extend([0u8; 16]);
    for w in [1u32, 32, 0] {
        empty_dxbc.extend(w.to_le_bytes());
    }
    let container = Container::parse(&empty_dxbc).expect("empty dxbc");
    let ir = gdk_shader::ir::build(&native.code, false, native.vgprs).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");

    // Memory: [unwrapped 16 KiB][first copy, 112 KiB][second copy, 128 KiB].
    let mem = Memory::new(FIRST + FIRST_LEN + SECOND_LEN);
    let base = mem.at as usize;
    let (first_at, second_at) = (base + FIRST, base + FIRST + FIRST_LEN);
    for (k, w) in mem.words().iter_mut().enumerate() {
        *w = match k * 4 {
            b if b < FIRST => 0x1111_0000 + k as u32,
            b if b < FIRST + FIRST_LEN => 0x5000_0000 + k as u32,
            _ => 0x7000_0000 + k as u32,
        };
    }
    for (at, len) in [(first_at, FIRST_LEN), (second_at, SECOND_LEN)] {
        memory::wrap(at, len);
        pages::name_buffer(at as u64, len as u64);
    }
    let out = Memory::new(64 * KIB);
    memory::wrap(out.at as usize, out.len);
    pages::name_buffer(out.at as u64, out.len as u64);
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    let bitmap = pages::bitmap().expect("the written-pages bitmap");

    let make = |options: Options, bounds: bool| {
        let sh = emit::emit_with(&container, &native, &ir, &st, &io, &res, options).expect("emit");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let dxil = with_root_signature(&sh.dxil, &built.root.serialize()).expect("container");
        let pipeline = m.compute_pipeline(&dxil, bounds).expect("pipeline");
        (sh, built, pipeline)
    };
    let modes = [
        ("a dword a call", Options { wide_loads: true, no_wide_memory: true, ..Default::default() }),
        ("four a call (the default)", Options { wide_loads: true, ..Default::default() }),
        ("four a call, MACBOX_BVH_WIDE_SHIFT=1", Options { wide_loads: true, bvh_wide_shift: true, ..Default::default() }),
    ];
    type Made = (emit::HostShader, crate::pipeline::layout::Layout, crate::metal::ComputePipeline);
    let run = |program: &Made, p: u64| -> Vec<u32> {
        let (sh, built, pipeline) = program;
        out.words()[..OUT].fill(0xdead);
        let mut ud = vec![0u32; sh.user_data_dwords() as usize];
        let pointers = [p, out.at as u64];
        for u in sh.user_data.iter().filter(|u| u.root == RootType::Constants) {
            ud[u.index as usize] = (pointers[u.dword as usize / 2] >> (32 * (u.dword % 2))) as u32;
        }
        let stage = &built.stages[0];
        let mut arguments = Vec::new();
        for i in 0..built.root.params.len() as u32 {
            if stage.user_data.is_some_and(|(q, _)| q == i) {
                arguments.extend(ud.iter().flat_map(|w| w.to_le_bytes()));
                continue;
            }
            let gpu = if stage.memory == Some(i) {
                table
            } else if stage.memory_dirty == Some(i) {
                bitmap
            } else {
                panic!("parameter {i} of {:?}", built.root.params);
            };
            arguments.resize(arguments.len().next_multiple_of(8), 0);
            arguments.extend(gpu.to_le_bytes());
        }
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        out.words()[..OUT].to_vec()
    };

    // Before the first copy's start (offsets 2^32 - 1 to 2^32 - 16 there,
    // aligned or not), far before it, at it, inside, and across its end
    // into the second copy's page.
    let mut deltas: Vec<i64> = (1..=16).map(|d| -d).collect();
    deltas.extend([-20, -0x100, -(FIRST as i64), 0, 1, 2, 3, 4, 6, 0x40]);
    let end = FIRST_LEN as i64;
    deltas.extend([end - 16, end - 14, end - 12, end - 10, end - 8, end - 6, end - 4, end - 2, end - 1]);
    let first: Vec<u32> = mem.words()[FIRST / 4..(FIRST + FIRST_LEN) / 4].to_vec();
    let second: Vec<u32> = mem.words()[(FIRST + FIRST_LEN) / 4..].to_vec();

    for bounds in [true, false] {
        let programs: Vec<_> = modes.iter().map(|&(label, o)| (label, make(o, bounds))).collect();
        let checks = if bounds { "bounds checks" } else { "no bounds checks" };
        let mut differ = Vec::new();
        for &d in &deltas {
            let p = (first_at as i64 + d) as u64;
            let got: Vec<(&str, Vec<u32>)> = programs.iter().map(|(label, prog)| (*label, run(prog, p))).collect();
            let (_, narrow) = &got[0];
            if [-12, -6, -1, end - 8].contains(&d) {
                println!("{name}: {checks}, {d:+}: {narrow:08x?}");
            }
            for (label, words) in &got[1..] {
                if bounds {
                    assert_eq!(words, narrow, "{checks}, {d:+} bytes from the copy's start: {label} against a dword a call");
                } else if words != narrow {
                    differ.push(format!("{d:+} {label}: {words:08x?} against {narrow:08x?}"));
                }
            }
            if bounds && d % 4 == 0 {
                // Aligned: the copies' own dwords, 0 outside them.
                let mut want = Vec::new();
                for (n, _) in LOADS {
                    for k in 0..n {
                        let at = p + 4 * u64::from(k);
                        want.push(want_at(at, &first, &second, second_at as u64, first_at as u64).expect("aligned"));
                    }
                }
                assert_eq!(narrow, &want, "{checks}, {d:+} bytes from the copy's start");
            }
        }
        if bounds {
            println!("{name}: {checks}: {} offsets, every mode the same", deltas.len());
        } else {
            // Undefined by default there (reads past the view's end).
            println!("{name}: {checks}: {} offsets, {} differ from a dword a call: {differ:?}", deltas.len(), differ.len());
        }
        for (_, (_, _, pipeline)) in programs {
            m.release(pipeline.handle);
        }
    }

    for (at, len) in [(first_at, FIRST_LEN), (second_at, SECOND_LEN), (out.at as usize, out.len)] {
        memory::unwrap(at, len);
        pages::buffer_released(at as u64, len as u64);
    }
    drop(heap);
}
