//! LDS that a compute group of one console wave64 shares, run on Metal as
//! two 32-lane SIMD groups (`gdk_shader::emit::Options::narrow_waves`): the
//! console's lockstep orders every pair of accesses, the two SIMD groups
//! only what group barriers order. The programs are synthetic RDNA2
//! encodings. Each first holds the upper SIMD group back (lanes 32 to 63
//! run a few thousand rounds of a loop the lower lanes skip), so that an
//! order the barriers leave out shows on every run instead of now and then.

use super::{Duration, Entry, Memory, Stream, bridge};
use gdk_shader::emit::root::{Visibility, with_root_signature};
use gdk_shader::emit::{self, LdsBarriers, Options};
use gdk_shader::native::{ComputeIo, StageIo};
use gdk_shader::{
    Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource,
};

/// Groups a dispatch runs, and dispatches a run.
const GROUPS: u32 = 256;
const ROUNDS: usize = 4;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)
const EXEC: u8 = 126;

const fn sop1(sdst: u8, op: u8, ssrc0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | ssrc0 as u32
}
const fn sop2(op: u32, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    0x8000_0000 | op << 23 | (sdst as u32) << 16 | (ssrc1 as u32) << 8 | ssrc0 as u32
}
/// `v_mov_b32 v<dst>, <k>` (an inline constant, 0 to 64).
const fn v_mov(dst: u8, k: u32) -> u32 {
    0x7E00_0200 | (dst as u32) << 17 | (128 + k)
}
/// `v_cmpx_eq_u32 exec, <k>, v0`.
const fn cmpx_eq_v0(k: u32) -> u32 {
    0x7DA4_0000 | (128 + k)
}
/// A DS instruction: `op` at `v<addr> + offset`, data `v<data>` (and
/// `v<data1>`), result `v<dst>`.
const fn ds(op: u32, offset: u32, addr: u8, data: u8, data1: u8, dst: u8) -> [u32; 2] {
    [
        0xD800_0000 | op << 18 | offset,
        (dst as u32) << 24 | (data1 as u32) << 16 | (data as u32) << 8 | addr as u32,
    ]
}
const DS_WRITE: u32 = 13;
const DS_WRITE2: u32 = 14;
const DS_READ: u32 = 54;
/// `s_cbranch_execz` and `s_cbranch_scc0` by `words` from the next word.
const fn execz(words: i16) -> u32 {
    0xBF88_0000 | words as u16 as u32
}
const fn scc0(words: i16) -> u32 {
    0xBF84_0000 | words as u16 as u32
}
/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
const fn store(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

/// The start of every program: the view's descriptor in `s[40:43]`, each
/// lane's store address (two dwords a thread of the dispatch) in `v16`,
/// `v9 = 0`; then lanes 32 to 63 run `DELAY` rounds of a loop into `v9`
/// that the others skip, EXEC saved in `s[12:13]` round it.
fn start() -> Vec<u32> {
    const DELAY: u32 = 4000;
    let mut w = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0000, // s_load_dwordx4 s[40:43], s[4:5], 0
        S_WAITCNT_LGKM,
        0x8F14_8601, // s_lshl_b32 s20, s1, 6
        0x4A20_0014, // v_add_nc_u32 v16, s20, v0
        0x3420_2083, // v_lshlrev_b32 v16, 3, v16
        v_mov(9, 0),
        sop1(12, 0x04, EXEC), // s_mov_b64 s[12:13], exec
        0x7DA2_009F,          // v_cmpx_lt_u32 exec, 31, v0
        execz(8),
        sop1(21, 0x03, 128), // s_mov_b32 s21, 0
    ];
    let top = w.len();
    w.extend([
        0x3412_1281, // v_lshlrev_b32 v9, 1, v9
        0x3A12_1300, // v_xor_b32 v9, v0, v9
        0x4A12_1215, // v_add_nc_u32 v9, s21, v9
        0x8015_8115, // s_add_u32 s21, s21, 1
        0xBF0A_FF15, // s_cmp_lt_u32 s21, DELAY
        DELAY,
    ]);
    let back = top as i32 - (w.len() as i32 + 1);
    w.push(0xBF85_0000 | (back as u32 & 0xFFFF)); // s_cbranch_scc1 (back)
    w.push(sop1(EXEC, 0x04, 12)); // s_mov_b64 exec, s[12:13]
    w
}

/// The end of every program: each lane stores `v<value>` and the delay
/// loop's `v9` (so that the loop is not left out).
fn end(w: &mut Vec<u32>, value: u8) {
    w.push(S_WAITCNT_LGKM);
    w.extend(store(value, 0));
    w.extend(store(9, 4));
    w.push(S_ENDPGM);
}

/// Translates `words`, a wave64 compute program of one group of 64 threads
/// with 512 bytes of LDS, with `options`, runs it in [`GROUPS`] groups
/// [`ROUNDS`] times, and gives the lanes whose stored dword was not `want`
/// (`None`: no Metal bridge or converter).
fn wrong_lanes(name: &str, words: &[u32], options: Options, want: u32) -> Option<Vec<String>> {
    let m = bridge(name)?;
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        // One user-data SGPR, the group's X in s1, 512 bytes of LDS.
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | 1 << 7 | 1 << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container = Container::parse(&empty_dxbc).expect("empty dxbc");
    let ir = gdk_shader::ir::build(&native.code, true, native.vgprs).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st))
        .expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");
    let sh =
        emit::emit_with(&container, &native, &ir, &st, &io, &res, options).expect("translated");
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let program = with_root_signature(&sh.dxil, &built.root.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&program, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return None;
        }
        Err(e) => panic!("{name}: compute pipeline: {e}"),
    };
    let bytes = GROUPS as usize * 64 * 8;
    let out = m.new_buffer(bytes).expect("output buffer");
    let heap = Memory::new(0x1_0000);
    let wrapped = m.wrap(heap.at, heap.len).expect("wrap heap");
    // SAFETY: the heap holds well over one entry.
    unsafe {
        heap.at.cast::<Entry>().write(Entry {
            gpu: out.gpu,
            view: 0,
            metadata: bytes as u64,
        })
    };
    let arguments = [0u8; 64];
    let mut wrong = Vec::new();
    for round in 0..ROUNDS {
        // SAFETY: our shared buffer, the GPU idle.
        unsafe { std::ptr::write_bytes(out.cpu as *mut u8, 0xEE, bytes) };
        let mut s = Stream::default();
        s.dispatch(
            pipeline.handle,
            pipeline.threads,
            (wrapped.handle, 0),
            &arguments,
            [GROUPS, 1, 1],
        );
        s.barrier();
        let serial = m.submit(&mut s).expect("submit");
        assert!(
            m.wait(serial, Duration::from_secs(10)) >= serial,
            "{name}: the GPU did not finish"
        );
        // SAFETY: the GPU is done with the buffer.
        let words = unsafe { std::slice::from_raw_parts(out.cpu as *const u32, bytes / 4) };
        wrong.extend(
            (words.chunks(2).enumerate())
                .filter(|(_, got)| got[0] != want)
                .map(|(t, got)| {
                    format!(
                        "round {round}, group {}, lane {}: {}, console {want}",
                        t / 64,
                        t % 64,
                        got[0]
                    )
                }),
        );
    }
    for h in [pipeline.handle, out.handle, wrapped.handle] {
        m.release(h);
    }
    println!(
        "{name}: {} of {} lane results differ from the console",
        wrong.len(),
        ROUNDS * GROUPS as usize * 64
    );
    Some(wrong)
}

/// The translation options of the Metal backend (32-lane host waves that
/// run wave64 programs whatever they declare) with `lds_barriers`.
fn metal_options(lds_barriers: LdsBarriers) -> Options {
    Options {
        host_wave32: true,
        narrow_waves: true,
        lds_barriers,
        ..Default::default()
    }
}

/// Lane `l` writes 1 to LDS dword `l`, then 2 to dword `l ^ 32` (in the
/// other half), then reads dword `l`: 2 in every lane on the console, where
/// the second write of every lane comes after the first of every lane.
fn write_after_write() -> Vec<u32> {
    let mut w = start();
    w.extend([
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x3A08_00A0, // v_xor_b32 v4, 32, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        v_mov(2, 1),
        v_mov(3, 2),
    ]);
    w.extend(ds(DS_WRITE, 0, 1, 2, 0, 0)); // ds_write_b32 v1, v2
    w.extend(ds(DS_WRITE, 0, 4, 3, 0, 0)); // ds_write_b32 v4, v3
    w.extend(ds(DS_READ, 0, 1, 0, 0, 5)); // ds_read_b32 v5, v1
    end(&mut w, 5);
    w
}

/// The hand-encoded words are the instructions their comments name.
#[test]
fn the_split_wave_lds_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        (gdk_shader::gfx10::decode(&code).expect("decodes").iter())
            .map(|i| i.text(true))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let all = text(&write_after_write());
    for want in [
        "s_mov_b32 s4, s0\ns_mov_b32 s5, 0\ns_load_dwordx4 s[40:43], s[4:5], null",
        "s_lshl_b32 s20, s1, 6\nv_add_nc_u32 v16, s20, v0\nv_lshlrev_b32 v16, 3, v16\nv_mov_b32 v9, 0\n\
         s_mov_b64 s[12:13], exec\nv_cmpx_lt_u32 exec, 31, v0\ns_cbranch_execz",
        "s_mov_b32 s21, 0\nv_lshlrev_b32 v9, 1, v9\nv_xor_b32 v9, v0, v9\nv_add_nc_u32 v9, s21, v9\n\
         s_add_u32 s21, s21, 1\ns_cmp_lt_u32 s21, lit(0x00000fa0)\ns_cbranch_scc1",
        "s_mov_b64 exec, s[12:13]\nv_lshlrev_b32 v1, 2, v0\nv_xor_b32 v4, 32, v0\nv_lshlrev_b32 v4, 2, v4\n\
         v_mov_b32 v2, 1\nv_mov_b32 v3, 2\nds_write_b32 v1, v2\nds_write_b32 v4, v3\nds_read_b32 v5, v1",
        "buffer_store_dword v5, v16, s[40:43], 0 offen\nbuffer_store_dword v9, v16, s[40:43], 0 offen offset:4",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
}

/// A write after another lane's write to the same dword: with only the
/// barrier before the read (`LdsBarriers::Needed`, as before) the upper
/// half's first writes land after the lower half's second ones and its
/// lanes read 1; with the barrier before the second write
/// (`WriteAfterWrite`, the default; and with `All`) every lane reads the
/// console's 2.
#[test]
fn a_write_after_another_halfs_write_lands_in_the_consoles_order() {
    let name = "a_write_after_another_halfs_write_lands_in_the_consoles_order";
    let Some(before) = wrong_lanes(
        name,
        &write_after_write(),
        metal_options(LdsBarriers::Needed),
        2,
    ) else {
        return;
    };
    for mode in [LdsBarriers::WriteAfterWrite, LdsBarriers::All] {
        let Some(ordered) = wrong_lanes(name, &write_after_write(), metal_options(mode), 2) else {
            return;
        };
        assert!(
            ordered.is_empty(),
            "{mode:?}:\n{}",
            ordered[..ordered.len().min(16)].join("\n")
        );
    }
    assert!(
        !before.is_empty(),
        "without the barrier before the second write the halves raced unseen: the test shows nothing"
    );
}
