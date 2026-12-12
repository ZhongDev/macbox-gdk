//! Mac: title-memory lookups kept for reuse (`lower::mem_cache`,
//! `Options::no_mem_cache`). Synthetic GFX10 programs read and write
//! records of 128 bytes per lane at an aligned pointer: neighbouring fields
//! (one page), a field past the record's first 64 bytes (another lookup,
//! on the next page for the lane whose record straddles it), four dwords
//! across the page boundary in that lane (split, `lower::pages`), fields
//! only some lanes read or write (guarded), and a page no copy holds
//! (zeros, marked missed). Lowered, the reuse leaves fewer page-table
//! walks and marks; run on the host GPU and WARP (Windows), the values
//! read, the memory written and the pages marked are the same with and
//! without it, and with and without the split.

use super::lower::{self, Lowered, Parts};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
const EXEC_LO: u8 = 126;
/// Inline constant 0; a literal follows.
const ZERO: u16 = 128;
const LITERAL: u16 = 255;
/// The title address of the first copy: above 4 GiB, page aligned.
const TITLE: u64 = 0x12_3450_0000;
const PAGE: u64 = 0x1_0000;
/// Lanes, and the bytes each lane's record takes.
const LANES: u32 = 32;
const RECORD: u64 = 128;
/// The records' pointer: lane 16's record starts 64 bytes before the end
/// of the first copy's page, so its second half lies on the next page.
const RECORDS: u64 = TITLE + PAGE - 16 * RECORD - 64;
/// A pointer into a page no copy holds (three pages on).
#[cfg(windows)]
const MISSING: u64 = TITLE + 3 * PAGE;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SOP2 `s_and_b32 sdst, ssrc0, literal`.
const fn s_and_b32(sdst: u8, ssrc0: u8, literal: u32) -> [u32; 2] {
    [
        0x8000_0000 | 0x0E << 23 | (sdst as u32) << 16 | (LITERAL as u32) << 8 | ssrc0 as u32,
        literal,
    ]
}

/// SMEM `s_load_dwordx4 s[sdata:sdata+3], s[sbase:sbase+1], 0`.
const fn s_load_dwordx4(sdata: u8, sbase: u8) -> [u32; 2] {
    [
        0x3D << 26 | 2 << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        125 << 25,
    ]
}

/// VOP1 `v_mov_b32 vdst, src0`.
const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `v_lshlrev_b32 vdst, shift, vsrc1` (`shift` an inline constant).
const fn v_lshlrev_b32(vdst: u8, shift: u16, vsrc1: u8) -> u32 {
    0x1A << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (128 + shift) as u32
}

/// VOP2 `v_add_nc_u32 vdst, literal, vsrc1`.
const fn v_add_nc_u32(vdst: u8, literal: u32, vsrc1: u8) -> [u32; 2] {
    [
        0x25 << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | LITERAL as u32,
        literal,
    ]
}

/// VOPC `v_cmpx_gt_u32 src0, vsrc1`: EXEC keeps the lanes where `src0 >
/// vsrc1` (`src0` an inline constant).
const fn v_cmpx_gt_u32(src0: u16, vsrc1: u8) -> u32 {
    0x7C00_0000 | 0xD4 << 17 | (vsrc1 as u32) << 9 | (128 + src0) as u32
}

/// GLOBAL `op` with address `s[saddr:saddr+1] + vaddr + offset`.
const fn global(op: u32, vdst: u8, vaddr: u8, data: u8, saddr: u8, offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (offset & 0xFFF),
        vaddr as u32 | (data as u32) << 8 | (saddr as u32) << 16 | (vdst as u32) << 24,
    ]
}

const LOAD: u32 = 12;
const LOAD_X2: u32 = 13;
const LOAD_X4: u32 = 14;
const STORE: u32 = 28;
const STORE_X4: u32 = 30;

/// MUBUF `buffer_store_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen
/// offset:byte_off`.
const fn buffer_store_dword(vdata: u8, vaddr: u8, srsrc: u8, byte_off: u32) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | 1 << 12 | (byte_off & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// The start of both programs: `s[0:1]` (the records' pointer) and
/// `s[2:3]` (the missing page's) cut to 64-byte alignment, as a program
/// that knows its records' alignment does, the UAV at `s[8:11]`, EXEC
/// saved in `s12`, `v1` the lane's record (`lane * 128`).
fn prologue() -> Vec<u32> {
    let mut w = vec![s_mov_b32(5, 0x80)]; // s[4:5]: the table at s4
    w.extend(s_load_dwordx4(8, 4));
    w.extend(s_and_b32(0, 0, !63));
    w.extend(s_and_b32(2, 2, !63));
    w.push(s_mov_b32(12, EXEC_LO));
    w.push(v_lshlrev_b32(1, 7, 0));
    w
}

/// The lanes the guarded part runs: below 16.
const GUARDED: u32 = 16;

/// Reads per lane, into 18 dwords of the UAV at `lane * 128`: dwords 0,
/// 1, 2-3, 4-7 of the record (one 64-byte half), dwords 14-17 (across that
/// half's end: across the page in lane 16), 16 and 31 (the other half), two
/// dwords of the missing page, then in the guarded lanes dwords 8 and 9
/// (0 in the others).
fn reads() -> Vec<u32> {
    let mut w = prologue();
    w.push(v_mov_b32(19, ZERO));
    w.push(v_mov_b32(20, ZERO));
    w.extend(global(LOAD, 2, 1, 0, 0, 0));
    w.extend(global(LOAD, 3, 1, 0, 0, 4));
    w.extend(global(LOAD_X2, 4, 1, 0, 0, 8));
    w.extend(global(LOAD_X4, 6, 1, 0, 0, 16));
    w.extend(global(LOAD_X4, 10, 1, 0, 0, 56));
    w.extend(global(LOAD, 14, 1, 0, 0, 64));
    w.extend(global(LOAD, 15, 1, 0, 0, 124));
    w.extend(global(LOAD, 16, 1, 0, 2, 0));
    w.extend(global(LOAD, 17, 1, 0, 2, 4));
    w.push(v_cmpx_gt_u32(GUARDED as u16, 0));
    w.extend(global(LOAD, 19, 1, 0, 0, 32));
    w.extend(global(LOAD, 20, 1, 0, 0, 36));
    w.push(s_mov_b32(EXEC_LO, 12));
    w.push(S_WAITCNT_ALL);
    let out: Vec<u8> = (2..=17).chain([19, 20]).collect();
    for (k, &v) in out.iter().enumerate() {
        w.extend(buffer_store_dword(v, 1, 8, 4 * k as u32));
    }
    w.push(S_ENDPGM);
    w
}

/// The value a write stores: `tag` in the high byte, the lane below.
const fn stored(tag: u32, lane: u32) -> u32 {
    tag << 24 | lane
}

/// Writes per lane, after reading dword 0 of the record into the UAV at
/// `lane * 128` (a read's lookup the writes then reuse; its miss mark is
/// not theirs): dwords 0 and 1 of the record, dwords 14-17 (across the
/// page in lane 16), dword 24 (the other half), in the guarded lanes
/// dwords 25 and 26, and a dword of the missing page (dropped). Each value
/// is [`stored`] of a tag (`0xA0` on) and the lane.
fn writes() -> Vec<u32> {
    let mut w = prologue();
    w.extend(global(LOAD, 11, 1, 0, 0, 0));
    w.push(S_WAITCNT_ALL);
    w.extend(buffer_store_dword(11, 1, 8, 0));
    for (k, tag) in (0xA0..=0xA8).enumerate() {
        w.extend(v_add_nc_u32(2 + k as u8, stored(tag, 0), 0));
    }
    w.extend(global(STORE, 0, 1, 2, 0, 0));
    w.extend(global(STORE, 0, 1, 3, 0, 4));
    w.extend(global(STORE_X4, 0, 1, 4, 0, 56));
    w.extend(global(STORE, 0, 1, 8, 0, 96));
    w.push(v_cmpx_gt_u32(GUARDED as u16, 0));
    w.extend(global(STORE, 0, 1, 9, 0, 100));
    w.extend(global(STORE, 0, 1, 10, 0, 104));
    w.push(s_mov_b32(EXEC_LO, 12));
    w.extend(global(STORE, 0, 1, 2, 2, 0));
    w.push(S_ENDPGM);
    w
}

/// A write after a read of its page: each lane reads dword 0 of its
/// record into the UAV at `lane * 128`, then stores [`stored`]`(0xB0,
/// lane)` there. The write reuses the read's lookup and is the only one to
/// mark the pages.
#[cfg(windows)]
fn read_then_write() -> Vec<u32> {
    let mut w = prologue();
    w.extend(global(LOAD, 2, 1, 0, 0, 0));
    w.push(S_WAITCNT_ALL);
    w.extend(buffer_store_dword(2, 1, 8, 0));
    w.extend(v_add_nc_u32(3, stored(0xB0, 0), 0));
    w.extend(global(STORE, 0, 1, 3, 0, 0));
    w.push(S_ENDPGM);
    w
}

/// The one-group compute program `words` of [`LANES`] wave32 lanes, with
/// title-memory pointers in root constants (user SGPRs 0-3) and a table
/// holding a raw UAV (SGPR 4).
fn native(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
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
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 8 << 1,
            threads: [LANES, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lowered(words: &[u32], mac: lower::Mac) -> Lowered {
    let native = native(words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&Parts {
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
    assert!(l.memory);
    l
}

/// The settings tried: the reuse on and off, the split on and off, and
/// the reuse with every write marked or with read misses unmarked.
#[cfg(windows)]
fn macs() -> Vec<(String, lower::Mac)> {
    let mut macs: Vec<_> = [(false, false), (true, false), (false, true), (true, true)]
        .into_iter()
        .map(|(off, whole)| {
            let mac = lower::Mac {
                no_mem_cache: off,
                no_page_split: whole,
                ..Default::default()
            };
            (format!("reuse {}, split {}", !off, !whole), mac)
        })
        .collect();
    let every = lower::Mac {
        no_write_mark_elision: true,
        ..Default::default()
    };
    macs.push(("reuse, every write marked".into(), every));
    let unmarked = lower::Mac {
        drop_read_miss_marks: true,
        ..Default::default()
    };
    macs.push(("reuse, read misses unmarked".into(), unmarked));
    macs
}

/// What a lowered program holds of title-memory work: page-table loads
/// (two a walk, and the null pair's once), heap handles, atomics,
/// conditional branches, instructions, bytes.
fn census(l: &Lowered) -> [usize; 6] {
    [
        l.raw_loads[1].len(),
        l.heap_handles as usize,
        l.shape.atomics.len(),
        l.shape.branches,
        l.shape.instructions,
        l.dxil.len(),
    ]
}

/// Lowered, the reads' program walks the page table (two loads of the
/// table a walk) once for the record's first 64 bytes, once each for the
/// fields at 64 and 124 (each access adds 64 to the record's address
/// anew, so their keys differ: the reuse matches SSA values, it does not
/// number them), once for the missing page: the neighbouring fields reuse
/// the walk, the guarded ones too, and a read of the missing page whose
/// miss is marked marks it no more. The 16-byte load inside the record's
/// first half is not split (its alignment keeps it on its page). Off, as
/// before, one walk per load. Likewise the writes, whose dword stores
/// also no longer look up the page of their last byte, and which mark a
/// page once per kept lookup and lanes (unless `no_write_mark_elision`).
/// The census is printed: what the reuse saves in these programs.
#[test]
fn reuse_leaves_one_walk_per_page_key() {
    let mac = |no_mem_cache, no_write_mark_elision, drop_read_miss_marks| lower::Mac {
        no_mem_cache,
        no_write_mark_elision,
        drop_read_miss_marks,
        ..Default::default()
    };
    for (name, program, table_loads, atomics) in [
        ("reads", reads(), [29, 11, 11, 11], [14, 5, 5, 0]),
        ("writes", writes(), [25, 13, 13, 13], [15, 9, 7, 6]),
    ] {
        let settings = [
            mac(true, false, false),
            mac(false, true, false),
            mac(false, false, false),
            mac(false, false, true),
        ];
        let [before, kept, on, metal] = settings.map(|m| census(&lowered(&program, m)));
        eprintln!(
            "{name}: page-table loads, heap handles, atomics, branches, instructions, \
             DXIL bytes: reuse {on:?}, reuse with every write marked {kept:?}, \
             reuse with read misses unmarked {metal:?}, as before {before:?}"
        );
        let loads = [before[0], kept[0], on[0], metal[0]];
        assert_eq!(loads, table_loads, "{name}: table loads");
        let marks = [before[2], kept[2], on[2], metal[2]];
        assert_eq!(marks, atomics, "{name}: atomics");
        for k in 1..6 {
            assert!(
                metal[k] <= on[k] && on[k] <= kept[k] && kept[k] <= before[k],
                "{name}: census {k}: {metal:?} {on:?} {kept:?} {before:?}"
            );
        }
    }
}

/// The value title memory holds at `addr` in the test's copies, 0 where
/// none holds it.
fn held(first: &[u32], second: &[u32], addr: u64) -> u32 {
    let at = |copy: &[u32], from: u64| copy.get(((addr - from) / 4) as usize).copied().unwrap_or(0);
    match addr {
        a if (TITLE..TITLE + PAGE).contains(&a) => at(first, TITLE),
        a if (TITLE + PAGE..TITLE + 2 * PAGE).contains(&a) => at(second, TITLE + PAGE),
        _ => 0,
    }
}

/// The test's copies: the first holds exactly the page at [`TITLE`], the
/// second the next page's first 4 KiB.
fn copies() -> (Vec<u32>, Vec<u32>) {
    let first = (0..PAGE as u32 / 4).map(|k| 0x1000_0000 + k).collect();
    let second = (0..1024).map(|k| 0x2000_0000 + k).collect();
    (first, second)
}

/// The 18 dwords [`reads`] stores for `lane`.
fn read_by(first: &[u32], second: &[u32], lane: u32) -> Vec<u32> {
    let base = RECORDS + RECORD * u64::from(lane);
    let at = |off: u64| held(first, second, base + off);
    let mut want: Vec<u32> = [0, 4, 8, 12, 16, 20, 24, 28, 56, 60, 64, 68, 64, 124]
        .into_iter()
        .map(at)
        .collect();
    want.extend([0, 0]);
    if lane < GUARDED {
        want.extend([at(32), at(36)]);
    } else {
        want.extend([0, 0]);
    }
    want
}

/// What [`writes`] leaves in the copies.
#[cfg(windows)]
fn written(first: &[u32], second: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let (mut first, mut second) = (first.to_vec(), second.to_vec());
    for lane in 0..LANES {
        let base = RECORDS + RECORD * u64::from(lane);
        let mut stores = vec![
            (0, 0xA0),
            (4, 0xA1),
            (56, 0xA2),
            (60, 0xA3),
            (64, 0xA4),
            (68, 0xA5),
            (96, 0xA6),
        ];
        if lane < GUARDED {
            stores.extend([(100, 0xA7), (104, 0xA8)]);
        }
        for (off, tag) in stores {
            let addr = base + off;
            let value = stored(tag, lane);
            if (TITLE..TITLE + PAGE).contains(&addr) {
                first[((addr - TITLE) / 4) as usize] = value;
            } else {
                second[((addr - TITLE - PAGE) / 4) as usize] = value;
            }
        }
    }
    (first, second)
}

#[test]
fn the_models_hold_what_the_programs_reach() {
    // Lane 16's record straddles the page at its 64th byte.
    assert_eq!((RECORDS + 16 * RECORD + 64) % PAGE, 0);
    let (first, second) = copies();
    let lane16 = read_by(&first, &second, 16);
    assert_eq!(
        lane16[8..12],
        [first[16382], first[16383], second[0], second[1]]
    );
    assert!(RECORDS + RECORD * u64::from(LANES) <= TITLE + PAGE + 4 * second.len() as u64);
}

#[cfg(windows)]
mod gpu {
    use super::super::host::{Dispatch, Host, Root, View};
    use super::super::{HostShader, validator};
    use super::*;

    fn shader(words: &[u32], mac: lower::Mac) -> HostShader {
        let l = lowered(words, mac);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            samplers: l.samplers,
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_srv_bytes: l.root_srv_bytes,
            memory: l.memory,
            memory_writes: l.memory_writes,
            view_addresses: l.view_addresses,
            heap: l.heap,
            heap_writes: l.heap_writes,
            view_marks: l.view_marks,
            host_reads: Default::default(),
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone())
                .expect("DXIL validation failed");
        }
        shader
    }

    /// The page table: the first copy (views 1-2) at [`TITLE`]'s page, the
    /// second (views 5-6) at the next; the null pair at 3-4.
    fn table() -> Vec<u32> {
        let mut t = vec![0u32; 4096];
        let (hi, lo) = ((TITLE >> 32) as u32, TITLE as u32);
        t[(hi << 4 | lo >> 28) as usize] = 1;
        for _ in 0..2 * 4096 {
            t.extend([3, 0]);
        }
        let entry = 4096 + 2 * (4096 + page());
        t[entry..entry + 4].copy_from_slice(&[1, lo, 5, lo + PAGE as u32]);
        t
    }

    /// [`TITLE`]'s page in its block.
    fn page() -> usize {
        (TITLE >> 16 & 0xFFF) as usize
    }

    /// The outputs of `words` lowered with `mac` (the UAV, the copies, the
    /// written-pages bitmap), `None` without a device of that kind.
    fn run(words: &[u32], mac: lower::Mac, warp: bool) -> Option<Vec<Vec<u32>>> {
        let shader = shader(words, mac);
        let host = Host::new(warp).ok()?;
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        let mut ud = vec![0u32; shader.user_data_dwords() as usize];
        for u in &shader.user_data {
            if u.root == RootType::Constants {
                let words = [
                    RECORDS as u32,
                    (RECORDS >> 32) as u32,
                    MISSING as u32,
                    (MISSING >> 32) as u32,
                ];
                ud[u.index as usize] = words[u.dword as usize];
            }
        }
        let (first, second) = copies();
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
                                data: table(),
                            },
                        ),
                        (2, Root::Uav(2 * 4096 / 32)),
                    ],
                    views: &[
                        View::RawUav(LANES * 32),
                        View::Memory(&first),
                        View::Pair,
                        View::NullPair,
                        View::Pair,
                        View::Memory(&second),
                        View::Pair,
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("warp {warp}: {e}"));
        Some(out)
    }

    /// A write after a read of its page (whose lookup it reuses, and whose
    /// miss mark is no write mark) still marks the page, here the only
    /// mark each page gets; the read sees the value before the write.
    #[test]
    fn a_write_after_a_read_of_its_page_marks_it() {
        let _one = super::super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (first, second) = copies();
        let words = read_then_write();
        let mut ran = 0;
        for (name, mac) in macs() {
            let (mut want_first, mut want_second) = (first.clone(), second.clone());
            for lane in 0..LANES {
                let addr = RECORDS + RECORD * u64::from(lane);
                match addr.checked_sub(TITLE + PAGE) {
                    None => want_first[((addr - TITLE) / 4) as usize] = stored(0xB0, lane),
                    Some(at) => want_second[(at / 4) as usize] = stored(0xB0, lane),
                }
            }
            for warp in [false, true] {
                let label = format!("{name}, warp {warp}");
                let Some(out) = run(&words, mac, warp) else {
                    eprintln!("no SM 6.6 device ({label}); skipped");
                    continue;
                };
                for lane in 0..LANES {
                    let addr = RECORDS + RECORD * u64::from(lane);
                    let read = out[0][32 * lane as usize];
                    assert_eq!(
                        read,
                        held(&first, &second, addr),
                        "{label}: lane {lane}'s read"
                    );
                }
                assert_eq!(out[1], want_first, "{label}: the first copy");
                assert_eq!(out[2], want_second, "{label}: the second copy");
                let pages = [4096 + page(), 4096 + page() + 1];
                assert_eq!(marked(&out[3]), pages, "{label}: pages marked");
                ran += 1;
            }
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }

    /// The bits set in a written-pages bitmap.
    fn marked(bits: &[u32]) -> Vec<usize> {
        (0..bits.len() * 32)
            .filter(|&b| bits[b / 32] >> (b % 32) & 1 != 0)
            .collect()
    }

    /// Each lane reads its record's fields from the copy holding them (lane
    /// 16's second half and its four dwords across the page from both),
    /// zeros from the missing page, the guarded fields in the guarded
    /// lanes; only the missing page is marked, and nothing with read
    /// misses unmarked. The same with the reuse on and off (and every write
    /// marked), the split on and off (without it, lane 16's dwords past the
    /// first page lie past the first copy's end: 0).
    #[test]
    fn reads_reach_each_lanes_page_with_and_without_reuse() {
        let _one = super::super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (first, second) = copies();
        let words = reads();
        let mut ran = 0;
        for (name, mac) in macs() {
            for warp in [false, true] {
                let label = format!("{name}, warp {warp}");
                let Some(out) = run(&words, mac, warp) else {
                    eprintln!("no SM 6.6 device ({label}); skipped");
                    continue;
                };
                for lane in 0..LANES {
                    let mut want = read_by(&first, &second, lane);
                    if mac.no_page_split && lane == 16 {
                        // Past the first copy's end.
                        want[10..12].copy_from_slice(&[0, 0]);
                    }
                    let at = 32 * lane as usize;
                    assert_eq!(out[0][at..at + 18], want, "{label}: lane {lane}");
                }
                let missed = if mac.drop_read_miss_marks {
                    vec![]
                } else {
                    vec![4096 + page() + 3]
                };
                assert_eq!(marked(&out[3]), missed, "{label}: pages marked");
                ran += 1;
            }
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }

    /// Each lane reads what its record held before it writes; its stores
    /// land in the copy holding them (lane 16's four dwords across the
    /// page in both), the guarded ones in the guarded lanes only, the
    /// missing page's nowhere; both pages are marked written (the first
    /// after a read whose lookup the writes reuse) and the missing one
    /// missed. The same with the reuse on and off, with every write marked,
    /// and with the split on and off (without it, lane 16's dwords past the
    /// first page are dropped past the first copy's end).
    #[test]
    fn writes_land_and_mark_their_pages_with_and_without_reuse() {
        let _one = super::super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (first, second) = copies();
        let words = writes();
        let mut ran = 0;
        for (name, mac) in macs() {
            let (want_first, mut want_second) = written(&first, &second);
            if mac.no_page_split {
                want_second[..2].copy_from_slice(&second[..2]);
            }
            for warp in [false, true] {
                let label = format!("{name}, warp {warp}");
                let Some(out) = run(&words, mac, warp) else {
                    eprintln!("no SM 6.6 device ({label}); skipped");
                    continue;
                };
                for lane in 0..LANES {
                    let addr = RECORDS + RECORD * u64::from(lane);
                    let read = out[0][32 * lane as usize];
                    assert_eq!(
                        read,
                        held(&first, &second, addr),
                        "{label}: lane {lane}'s read"
                    );
                }
                assert_eq!(out[1], want_first, "{label}: the first copy");
                assert_eq!(out[2], want_second, "{label}: the second copy");
                assert_eq!(
                    marked(&out[3]),
                    [4096 + page(), 4096 + page() + 1, 4096 + page() + 3],
                    "{label}: pages marked"
                );
                ran += 1;
            }
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }
}
