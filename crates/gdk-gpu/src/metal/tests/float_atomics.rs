//! Float minimum and maximum atomics, most returning the old value (`glc`), in
//! title memory (`global_atomic_fmin`, `global_atomic_fmax`) and in a raw
//! buffer (`buffer_atomic_fmin`, `buffer_atomic_fmax`), through the bridge
//! and the converter. Each is two integer atomics here (`gdk_shader`'s
//! `lower::flat`, `FLOAT_MIN`), so which of the two a lane's old value comes
//! from shows only while other lanes write the same dword.

use super::{Duration, Entry, Memory, Stream, bridge, memory, pages};
use crate::metal::Metal;
use gdk_shader::emit::root::{Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::{ComputeIo, StageIo};
use gdk_shader::{
    Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource,
};

/// Groups of 32 lanes a dispatch runs.
const GROUPS: usize = 64;
const LANES: usize = 32 * GROUPS;
/// Dwords a lane has: its own dword (0), its operand (1), the old value its
/// atomic on dword 0 gave (2) and the one on the first lane's dword 4 gave
/// (3); dword 4 is the first lane's alone, shared by all.
const STRIDE: usize = 8;
const SHARED: usize = 4;

/// The program for `global_*` at `s[0:1]` or, `buffer`, for MUBUF through
/// the table in `s0`: `max` the maximum, else the minimum; `returns` the old
/// value (`glc`), else v<data> stays the operand.
fn program(buffer: bool, max: bool, returns: bool) -> Vec<u32> {
    let (load2, store, atomic) = (13, 28, if max { 64 } else { 63 });
    // `op` at v<vaddr> + offset, data (for a load or an atomic that returns,
    // the result too) v<data>.
    let access = |op: u32, data: u32, vaddr: u32, offset: u32| {
        let glc = u32::from(op == atomic && returns);
        if buffer {
            [
                0xE000_0000 | op << 18 | glc << 14 | 1 << 12 | offset,
                128 << 24 | (8 >> 2) << 16 | data << 8 | vaddr, // s[8:11]
            ]
        } else {
            [
                0xDC00_0000 | op << 18 | glc << 16 | 2 << 14 | offset,
                data << 24 | data << 8 | vaddr, // s[0:1]
            ]
        }
    };
    let v_mov = |dst: u32, src: u32| 0x7E00_0200 | dst << 17 | src;
    let mut w = Vec::new();
    if buffer {
        w.extend([
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ]);
    }
    w.extend([
        0x8F06_8502, // s_lshl_b32 s6, s2, 5 (the group's first lane)
        0x4A02_0006, // v_add_nc_u32 v1, s6, v0
        0x3402_0285, // v_lshlrev_b32 v1, 5, v1
        v_mov(6, 128), // v_mov_b32 v6, 0
    ]);
    w.extend(access(load2, 2, 1, 0)); // v[2:3] = the lane's dword and operand
    w.push(0xBF8C_0000); // s_waitcnt 0
    w.push(v_mov(4, 256 + 3));
    w.extend(access(atomic, 4, 1, 0));
    w.push(v_mov(5, 256 + 3));
    w.extend(access(atomic, 5, 6, 4 * SHARED as u32));
    w.push(0xBF8C_0000); // s_waitcnt 0
    w.extend(access(store, 4, 1, 8));
    w.extend(access(store, 5, 1, 12));
    w.push(0xBF81_0000); // s_endpgm
    w
}

fn native(buffer: bool, max: bool, returns: bool) -> NativeProgram {
    let root = |root, sgprs| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data: 0,
        slot: 0,
    };
    let (layout, used) = if buffer {
        let uav = UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        };
        (vec![root(RootType::Table, 1)], vec![uav])
    } else {
        (vec![root(RootType::Constants, 2)], Vec::new())
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout,
        used,
        // Two user SGPRs, the group's x in s2.
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1 | 1 << 7,
            threads: [32, 1, 1],
        }),
        code: program(buffer, max, returns)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect(),
    }
}

/// Runs the program once over `records` ([`STRIDE`] dwords a lane), in
/// place; false where the converter is missing (the test is then skipped).
fn run(m: &Metal, name: &str, [buffer, max, returns]: [bool; 3], records: &mut [u32]) -> bool {
    let native = native(buffer, max, returns);
    let mut empty = Vec::with_capacity(32);
    empty.extend_from_slice(b"DXBC");
    empty.extend_from_slice(&[0u8; 16]);
    for word in [1u32, 32, 0] {
        empty.extend_from_slice(&word.to_le_bytes());
    }
    let container = Container::parse(&empty).expect("empty container");
    let ir = gdk_shader::ir::build(&native.code, false, native.vgprs).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st))
        .expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");
    let options = Options {
        host_wave32: true,
        narrow_waves: true,
        ..Options::default()
    };
    let sh =
        emit::emit_with(&container, &native, &ir, &st, &io, &res, options).expect("translates");
    assert_eq!(sh.memory, !buffer, "title memory");
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let dxil = with_root_signature(&sh.dxil, &built.root.serialize()).expect("root signature");
    let pipe = match m.compute_pipeline(&dxil, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return false;
        }
        Err(e) => panic!("{name}: pipeline: {e}"),
    };
    let data = Memory::new((4 * records.len()).next_multiple_of(1 << 16));
    data.words()[..records.len()].copy_from_slice(records);
    // Title memory as the title's buffers cover it, or one raw view at
    // index 0 of a heap of our own.
    memory::wrap(data.at as usize, data.len);
    pages::name_buffer(data.at as u64, data.len as u64);
    let twin = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = twin.memory().expect("the twin's page table");
    let bitmap = pages::bitmap().expect("the written-pages bitmap");
    let views = Memory::new(1 << 16);
    let wrapped = [&data, &views].map(|x| m.wrap(x.at, x.len).expect("wrap"));
    // SAFETY: the heap holds well over one entry.
    unsafe {
        views.at.cast::<Entry>().write(Entry {
            gpu: wrapped[0].gpu,
            view: 0,
            metadata: data.len as u64,
        });
    }
    let mut ud = vec![0u32; sh.user_data_dwords() as usize];
    for u in sh
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Constants)
    {
        ud[u.index as usize] = (data.at as u64 >> (32 * u.dword)) as u32;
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
            bitmap
        } else {
            panic!("{name}: parameter {i} of {:?}", built.root.params);
        };
        arguments.resize(arguments.len().next_multiple_of(8), 0);
        arguments.extend(gpu.to_le_bytes());
    }
    let heap = if buffer {
        wrapped[1].handle
    } else {
        twin.handle()
    };
    let mut s = Stream::default();
    s.dispatch(
        pipe.handle,
        pipe.threads,
        (heap, 0),
        &arguments,
        [GROUPS as u32, 1, 1],
    );
    let serial = m.submit(&mut s).expect("submit");
    assert!(
        m.wait(serial, Duration::from_secs(10)) >= serial,
        "{name}: the dispatch did not finish"
    );
    assert_eq!(m.errors(), 0, "{name}: GPU errors");
    records.copy_from_slice(&data.words()[..records.len()]);
    memory::unwrap(data.at as usize, 0);
    pages::buffer_released(data.at as u64, data.len as u64);
    drop(twin);
    for handle in [pipe.handle, wrapped[0].handle, wrapped[1].handle] {
        m.release(handle);
    }
    true
}

/// Each lane's atomic on a dword of its own gives the dword's old bits back
/// and leaves the smaller (larger) value, or where the operand is a NaN the
/// dword as it was, whether it returns the old value or not; zeros of both
/// signs, denormals, infinities and NaNs are among values and operands.
/// (What a number leaves of a NaN in memory is not checked.) Then all 2,048 lanes'
/// atomics on one dword, of operands of both signs: there is an order of
/// them in which each found what the one before left, so the old values and
/// the last value are, as a set, the first value and what each lane left.
/// (An old value of the other sign's atomic breaks that: many lanes find
/// the same one.)
#[test]
fn float_minimum_and_maximum_atomics_return_the_old_value() {
    let name = "float_minimum_and_maximum_atomics_return_the_old_value";
    let Some(m) = bridge(name) else { return };
    let edges = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x8000_0001,
        0x3F80_0000,
        0xBF80_0000,
        0x4049_0FDB,
        0xC2F6_0000,
        0x7F7F_FFFF,
        0xFF7F_FFFF,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0xFFC0_0000,
    ];
    let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
    for (buffer, max) in [(false, false), (false, true), (true, false), (true, true)] {
        let what = format!(
            "{}_atomic_{}",
            if buffer { "buffer" } else { "global" },
            if max { "fmax" } else { "fmin" }
        );
        // The value a float minimum or maximum of two numbers leaves.
        let left = |old: u32, x: u32| {
            let (a, b) = (f32::from_bits(old), f32::from_bits(x));
            if max { a.max(b) } else { a.min(b) }
        };
        // Every pair of edges, a lane each; the operands of both signs.
        let mut records = vec![0u32; LANES * STRIDE];
        for (i, r) in records.chunks_mut(STRIDE).enumerate() {
            r[0] = edges[i / edges.len() % edges.len()];
            r[1] = edges[i % edges.len()];
        }
        let before = records.clone();
        for returns in [false, true] {
            records.clone_from(&before);
            if !run(m, name, [buffer, max, returns], &mut records) {
                return;
            }
            for (b, r) in before.chunks(STRIDE).zip(records.chunks(STRIDE)) {
                let (old, x) = (b[0], b[1]);
                let what = format!("{what} of {x:#010x} on {old:#010x}, returns {returns}");
                assert_eq!(r[2], if returns { old } else { x }, "{what}: v<data>");
                // A NaN changes nothing: a number wins over it.
                if nan(x) {
                    assert_eq!(r[0], old, "{what}: left");
                } else if !nan(old) {
                    assert_eq!(f32::from_bits(r[0]), left(old, x), "{what}: left");
                }
            }
        }

        // One dword for all, each lane's operand its own, the signs mixed
        // and the sizes out of order.
        let start = if max { -5000.0f32 } else { 5000.0 };
        for (i, r) in records.chunks_mut(STRIDE).enumerate() {
            let size = (i * 1229 % LANES) as f32 * 0.5;
            let x = if i % 2 == 0 { size } else { -size };
            *<&mut [u32; STRIDE]>::try_from(r).unwrap() = [0, x.to_bits(), 0, 0, 0, 0, 0, 0];
        }
        records[SHARED] = start.to_bits();
        let mut turns = 0;
        for round in 0..8 {
            let mut records = records.clone();
            if !run(m, name, [buffer, max, true], &mut records) {
                return;
            }
            let mut found = vec![f32::from_bits(records[SHARED])];
            let mut made = vec![start];
            for r in records.chunks(STRIDE) {
                found.push(f32::from_bits(r[3]));
                made.push(left(r[3], r[1]));
            }
            let sorted = |mut v: Vec<f32>| {
                v.sort_by(f32::total_cmp);
                v
            };
            let (found, made) = (sorted(found), sorted(made));
            let off = found.iter().zip(&made).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "{what}, round {round}: old values in no order of the lanes");
            turns += found.windows(2).filter(|w| w[0] != w[1]).count();
        }
        println!("{what}: {LANES} lanes on one dword, 8 rounds, {turns} changes of it");
    }
}
