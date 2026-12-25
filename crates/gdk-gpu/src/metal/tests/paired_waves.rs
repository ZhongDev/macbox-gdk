//! Paired wave64 (`gdk_shader::emit::Options::paired_waves`,
//! `MACBOX_PAIRED_WAVES=1`) on Metal: each console wave of a compute group
//! runs in one 32-lane SIMD group, each thread running console lanes `n`
//! and `n + 32`, so that ballots, lane reads and LDS between the halves see
//! the console's whole wave. The programs are synthetic RDNA2 encodings
//! whose console results are worked out here; each one reads a lane mask
//! as data, which no exact form other than pairing takes, so that with the
//! switch off they run half-local (each 32-lane half answering for itself)
//! and differ.

use super::{Duration, Entry, Memory, Stream, bridge};
use gdk_shader::emit::root::{Visibility, with_root_signature};
use gdk_shader::emit::{self, Options};
use gdk_shader::native::{ComputeIo, StageIo};
use gdk_shader::{
    Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource,
};

/// Groups a dispatch runs, and dispatches a run.
const GROUPS: u32 = 64;
const ROUNDS: usize = 2;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)
const EXEC: u8 = 126;

const fn sop1(sdst: u8, op: u8, ssrc0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | ssrc0 as u32
}
/// `s_mov_b64 s[<dst>:], s[<src>:]` (EXEC is 126).
const fn mov64(dst: u8, src: u8) -> u32 {
    sop1(dst, 0x04, src)
}
/// `s_bcnt1_i32_b64 s<dst>, s[<src>:]`.
const fn bcnt(dst: u8, src: u8) -> u32 {
    sop1(dst, 0x10, src)
}
/// `v_mov_b32 v<dst>, <k>` (an inline constant, 0 to 64).
const fn v_mov(dst: u8, k: u32) -> u32 {
    0x7E00_0200 | (dst as u32) << 17 | (128 + k)
}
/// A DS instruction: `op` at `v<addr>`, data `v<data>`, result `v<dst>`.
const fn ds(op: u32, addr: u8, data: u8, dst: u8) -> [u32; 2] {
    [
        0xD800_0000 | op << 18,
        (dst as u32) << 24 | (data as u32) << 8 | addr as u32,
    ]
}
const DS_WRITE: u32 = 13;
const DS_READ: u32 = 54;
/// `s_cbranch_execz` by `words` from the next word.
const fn execz(words: i16) -> u32 {
    0xBF88_0000 | words as u16 as u32
}
/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
const fn store(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

/// The start of every program for groups of `threads`: the view's
/// descriptor in `s[40:43]`, the flat thread id in the group in `v15`, its
/// console lane (`v15 & 63`) in `v7`, its console wave's first thread in
/// `v6`, each thread's store address (two dwords a thread of the dispatch)
/// in `v16`, and `v1 = 0`, `v9 = 0`.
fn start(threads: [u32; 3]) -> Vec<u32> {
    let mut w = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0000, // s_load_dwordx4 s[40:43], s[4:5], 0
        S_WAITCNT_LGKM,
    ];
    if threads[1] == 1 {
        w.push(0x7E1E_0300); // v_mov_b32 v15, v0
    } else {
        assert_eq!(threads[0], 8, "rows of 8");
        w.extend([
            0x341E_0283, // v_lshlrev_b32 v15, 3, v1
            0x4A1E_1F00, // v_add_nc_u32 v15, v0, v15
        ]);
    }
    w.extend([
        0x9314_FF01, // s_mul_i32 s20, s1, <the group's threads>
        threads.iter().product(),
        0x4A20_1E14, // v_add_nc_u32 v16, s20, v15
        0x3420_2083, // v_lshlrev_b32 v16, 3, v16
        0x360E_1EBF, // v_and_b32 v7, 63, v15
        0x4C0C_0F0F, // v_sub_nc_u32 v6, v15, v7
        v_mov(1, 0),
        v_mov(9, 0),
    ]);
    w
}

/// Lanes 32 to 63 run a few thousand rounds of a loop into `v9` that the
/// others skip (EXEC saved in `s[24:25]` round it), so that an order of
/// LDS accesses between the halves that nothing keeps shows on every run.
fn delay_upper(w: &mut Vec<u32>) {
    const DELAY: u32 = 4000;
    w.extend([
        mov64(24, EXEC),
        0x7DA2_0E9F, // v_cmpx_lt_u32 exec, 31, v7
        execz(8),
        sop1(21, 0x03, 128), // s_mov_b32 s21, 0
    ]);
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
    w.push(mov64(EXEC, 24));
}

/// The end of every program: each lane stores `v1` and `v9`.
fn end(w: &mut Vec<u32>) {
    w.push(S_WAITCNT_LGKM);
    w.extend(store(1, 0));
    w.extend(store(9, 4));
    w.push(S_ENDPGM);
}

/// The lanes of console wave `flat / 64` in a group of `n` threads.
fn launched(flat: u32, n: u32) -> u32 {
    (n - flat / 64 * 64).min(64)
}

/// A loop the console wave decides: each round every lane adds 1 to `v5`,
/// then the count of lanes whose lane index is above it (`s_bcnt1` of the
/// compare's VCC) and lane 33's `v5` (`v_readlane_b32`) to `v1`; the wave
/// loops while any lane's compare holds. In a wave of `L` lanes every lane
/// ends with `(L - 1)²`.
fn wave_loop(threads: [u32; 3]) -> Vec<u32> {
    let mut w = start(threads);
    w.push(v_mov(5, 0));
    let top = w.len();
    w.extend([
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7D88_0B07, // v_cmp_gt_u32 vcc, v7, v5
        bcnt(12, 106),
        0x4A02_020C, // v_add_nc_u32 v1, s12, v1
        0xD760_000D,
        0x0001_4305, // v_readlane_b32 s13, v5, 33
        0x4A02_020D, // v_add_nc_u32 v1, s13, v1
    ]);
    let back = top as i32 - (w.len() as i32 + 1);
    w.push(0xBF87_0000 | (back as u32 & 0xFFFF)); // s_cbranch_vccnz (back)
    end(&mut w);
    w
}

/// Behind a branch the lanes above 29 take (`s_cbranch_execz` skips it in
/// a wave with none): the first of them (`v_readfirstlane_b32`, 30, in the
/// lower half) plus their count (`s_bcnt1` of a compare's VCC, lanes of
/// both halves), so `L` in those lanes of a wave of `L` lanes, 0
/// elsewhere.
fn first_lane(threads: [u32; 3]) -> Vec<u32> {
    let mut w = start(threads);
    w.extend([
        mov64(2, EXEC),
        0x7DA2_0E9D, // v_cmpx_lt_u32 exec, 29, v7
        execz(5),
        0x7D82_0E9D, // v_cmp_lt_u32 vcc, 29, v7
        bcnt(12, 106),
        0x7E1A_0507, // v_readfirstlane_b32 s13, v7
        0x800D_0C0D, // s_add_u32 s13, s13, s12
        0x7E02_020D, // v_mov_b32 v1, s13
        mov64(EXEC, 2),
    ]);
    end(&mut w);
    w
}

/// Each lane writes its flat thread id plus 1 to LDS dword `v15`; then,
/// behind a branch (`s_cbranch_execz`), the lanes other than lane 5 read
/// the dword of lane `(lane + 33) & 63` of their console wave (the other
/// half, another host thread) into `v1`, and add lane 33's write
/// (`v_readlane_b32`). With `skip_upper_waves` the write sits in the
/// branch too, and only the group's first console wave takes it.
fn lds_across(threads: [u32; 3], delay: bool, skip_upper_waves: bool) -> Vec<u32> {
    let mut w = start(threads);
    if delay {
        delay_upper(&mut w);
    }
    w.extend([
        0x4A04_1E81, // v_add_nc_u32 v2, 1, v15
        0x3406_1E82, // v_lshlrev_b32 v3, 2, v15
        0x4A08_0EA1, // v_add_nc_u32 v4, 33, v7
        0x3608_08BF, // v_and_b32 v4, 63, v4
        0x4A08_0906, // v_add_nc_u32 v4, v6, v4
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        mov64(2, EXEC),
    ]);
    if skip_upper_waves {
        w.extend([
            0x7DA8_1EC0, // v_cmpx_gt_u32 exec, 64, v15
            execz(8),
        ]);
        w.extend(ds(DS_WRITE, 3, 2, 0)); // ds_write_b32 v3, v2
    } else {
        w.extend(ds(DS_WRITE, 3, 2, 0)); // ds_write_b32 v3, v2
        w.extend([
            0x7DAA_0E85, // v_cmpx_ne_u32 exec, 5, v7
            execz(6),
        ]);
    }
    w.extend(ds(DS_READ, 4, 0, 1)); // ds_read_b32 v1, v4
    w.extend([
        0xD760_000C,
        0x0001_4302, // v_readlane_b32 s12, v2, 33
        S_WAITCNT_LGKM,
        0x4A02_020C, // v_add_nc_u32 v1, s12, v1
        mov64(EXEC, 2),
    ]);
    end(&mut w);
    w
}

/// In a branch of the lanes above 29: their count as the console compiler
/// sums it, 1.0 as a 64-bit float over the wave, the 1.0 set in those lanes
/// only. Each of them stores it as a 32-bit float, the others 0.
fn float_count(threads: [u32; 3]) -> Vec<u32> {
    const fn vop3(op: u32, dst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [0xD400_0000 | op << 16 | dst, src0 | src1 << 9 | src2 << 18]
    }
    const V: u32 = 256;
    const DPP8: u32 = 0x7E00_02E9;
    const DPP16: u32 = 0x7E00_02FA;
    let add = vop3(0x164, 2, V + 4, V + 2, 0); // v_add_f64 v[2:3], v[4:5], v[2:3]
    let mut body = vec![
        v_mov(19, 0),
        0x7E28_02FF,
        0x3FF0_0000, // v_mov_b32 v20, 0x3ff00000
        0x7D82_0E9D, // v_cmp_lt_u32 vcc, 29, v7
        sop1(6, 0x25, 193), // s_or_saveexec_b64 s[6:7], -1
        v_mov(2, 0),
        v_mov(3, 0),
        0x8788_066A, // s_and_b64 s[8:9], vcc, s[6:7]
    ];
    body.extend(vop3(0x101, 2, V + 2, V + 19, 8)); // v_cndmask_b32 v2, v2, v19, s[8:9]
    body.extend(vop3(0x101, 3, V + 3, V + 20, 8));
    for lanes in [
        [1, 0, 3, 2, 5, 4, 7, 6],
        [2, 2, 0, 0, 6, 6, 4, 4],
        [4, 4, 4, 4, 0, 0, 0, 0],
    ] {
        let sel = (0..8).fold(0, |s, i| s | lanes[i] << (3 * i));
        body.extend([DPP8 | 4 << 17, sel << 8 | 2, DPP8 | 5 << 17, sel << 8 | 3]);
        body.extend(add);
    }
    let mirror = 0xFF00_0000 | 1 << 19 | 0x140 << 8;
    body.extend([DPP16 | 4 << 17, mirror | 2, DPP16 | 5 << 17, mirror | 3]);
    body.extend(add);
    body.extend(vop3(0x378, 4, V + 2, 128, 128)); // v_permlanex16_b32 v4, v2, 0, 0
    body.extend(vop3(0x378, 5, V + 3, 128, 128));
    body.extend(add);
    body.extend(vop3(0x360, 8, V + 2, 160, 0)); // v_readlane_b32 s8, v2, 32
    body.extend(vop3(0x360, 9, V + 3, 160, 0));
    body.extend(vop3(0x164, 2, 8, V + 2, 0)); // v_add_f64 v[2:3], s[8:9], v[2:3]
    body.extend(vop3(0x360, 8, V + 2, 128, 0)); // v_readlane_b32 s8, v2, 0
    body.extend(vop3(0x360, 9, V + 3, 128, 0));
    body.extend([
        sop1(12, 0x03, 8),
        sop1(13, 0x03, 9),
        mov64(EXEC, 6),
        0x7E02_1E0C, // v_cvt_f32_f64 v1, s[12:13]
    ]);
    let mut w = start(threads);
    w.extend([
        v_mov(19, 0),
        v_mov(20, 0),
        mov64(2, EXEC),
        0x7DA2_0E9D, // v_cmpx_lt_u32 exec, 29, v7
        execz(body.len() as i16),
    ]);
    w.extend(body);
    w.push(mov64(EXEC, 2));
    end(&mut w);
    w
}

/// What [`lds_across`] leaves in the lane of flat thread `flat` on the
/// console.
fn lds_across_wants(flat: u32, skip_upper_waves: bool) -> u32 {
    let lane = flat & 63;
    let left_out = if skip_upper_waves { flat >= 64 } else { lane == 5 };
    let base = flat - lane;
    if left_out {
        0
    } else {
        base + ((lane + 33) & 63) + 1 + base + 34
    }
}

/// The translation options of the Metal backend (32-lane host waves that
/// run wave64 programs whatever they declare) with half-local reads and
/// LDS, as `tools/macos/run.sh` has them, and `paired` waves.
fn options(paired: bool) -> Options {
    Options {
        host_wave32: true,
        narrow_waves: true,
        halves_local: true,
        halves_shared_lds: true,
        paired_waves: paired,
        ..Default::default()
    }
}

/// A run of [`ran`]: the host group's threads, and the lanes whose stored
/// dword was not the console's.
struct Ran {
    host: u64,
    wrong: Vec<String>,
}

/// Translates `words`, a wave64 compute program of groups of `threads`
/// with 4 bytes of LDS a thread, with `options`, runs it in [`GROUPS`]
/// groups [`ROUNDS`] times, and compares each thread's stored dword with
/// `want` of its flat id in the group (`None`: no Metal bridge or
/// converter).
fn ran(
    name: &str,
    words: &[u32],
    threads: [u32; 3],
    options: Options,
    want: &dyn Fn(u32) -> u32,
) -> Option<Ran> {
    let m = bridge(name)?;
    let n: u32 = threads.iter().product();
    let dims = if threads[1] == 1 { 0 } else { 1 };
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
        // One user-data SGPR, the group's X in s1, the thread id's
        // components, and the LDS.
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | 1 << 7 | dims << 11 | (n * 4).div_ceil(512) << 15,
            threads,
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
    let host: u64 = pipeline.threads.iter().product();
    let bytes = (GROUPS * n) as usize * 8;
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
                .map(|(t, got)| (t as u32 / n, t as u32 % n, got[0]))
                .filter(|&(_, flat, got)| got != want(flat))
                .map(|(group, flat, got)| {
                    format!(
                        "round {round}, group {group}, thread {flat}: {got}, console {}",
                        want(flat)
                    )
                }),
        );
    }
    for h in [pipeline.handle, out.handle, wrapped.handle] {
        m.release(h);
    }
    println!(
        "{name} {threads:?} ({host} host threads): {} of {} thread results differ from the console",
        wrong.len(),
        ROUNDS * (GROUPS * n) as usize
    );
    Some(Ran { host, wrong })
}

/// `words` of groups of `threads`, paired: every thread stores the
/// console's value, in a host group of a 32-lane SIMD group per console
/// wave. Gives the half-local run's wrong threads (`None`: no bridge).
fn paired_matches(
    name: &str,
    words: &[u32],
    threads: [u32; 3],
    want: &dyn Fn(u32) -> u32,
) -> Option<usize> {
    let n: u32 = threads.iter().product();
    let paired = ran(name, words, threads, options(true), want)?;
    assert!(
        paired.wrong.is_empty(),
        "{threads:?}, paired:\n{}",
        paired.wrong[..paired.wrong.len().min(16)].join("\n")
    );
    assert_eq!(paired.host, u64::from(n.div_ceil(64) * 32), "{threads:?}: not paired");
    let local = ran(name, words, threads, options(false), want)?;
    assert_eq!(local.host, u64::from(n), "{threads:?}: half-local");
    Some(local.wrong.len())
}

/// The hand-encoded words are the instructions their comments name.
#[test]
fn the_paired_wave_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        (gdk_shader::gfx10::decode(&code).expect("decodes").iter())
            .map(|i| i.text(true))
            // Branches without their labels.
            .map(|t| if t.starts_with("s_cbranch") { t.split(' ').next().unwrap_or("").to_string() } else { t })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let all = text(&wave_loop([8, 8, 1]));
    for want in [
        "s_mov_b32 s4, s0\ns_mov_b32 s5, 0\ns_load_dwordx4 s[40:43], s[4:5], null\ns_waitcnt lgkmcnt(0)\n\
         v_lshlrev_b32 v15, 3, v1\nv_add_nc_u32 v15, v0, v15\ns_mul_i32 s20, s1, lit(0x00000040)\n\
         v_add_nc_u32 v16, s20, v15\nv_lshlrev_b32 v16, 3, v16\nv_and_b32 v7, 63, v15\n\
         v_sub_nc_u32 v6, v15, v7\nv_mov_b32 v1, 0\nv_mov_b32 v9, 0\nv_mov_b32 v5, 0\n\
         v_add_nc_u32 v5, 1, v5\nv_cmp_gt_u32 vcc, v7, v5\ns_bcnt1_i32_b64 s12, vcc\n\
         v_add_nc_u32 v1, s12, v1\nv_readlane_b32 s13, v5, 33\nv_add_nc_u32 v1, s13, v1\ns_cbranch_vccnz",
        "buffer_store_dword v1, v16, s[40:43], 0 offen\nbuffer_store_dword v9, v16, s[40:43], 0 offen offset:4",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
    let all = text(&first_lane([100, 1, 1]));
    for want in [
        "s_waitcnt lgkmcnt(0)\nv_mov_b32 v15, v0\ns_mul_i32 s20, s1, lit(0x00000064)",
        "s_mov_b64 s[2:3], exec\nv_cmpx_lt_u32 exec, 29, v7\ns_cbranch_execz\n\
         v_cmp_lt_u32 vcc, 29, v7\ns_bcnt1_i32_b64 s12, vcc\nv_readfirstlane_b32 s13, v7\ns_add_u32 s13, s13, s12\nv_mov_b32 v1, s13\ns_mov_b64 exec, s[2:3]",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
    let all = text(&lds_across([64, 1, 1], true, false));
    for want in [
        "s_mov_b64 s[24:25], exec\nv_cmpx_lt_u32 exec, 31, v7\ns_cbranch_execz",
        "s_mov_b64 exec, s[24:25]\nv_add_nc_u32 v2, 1, v15\nv_lshlrev_b32 v3, 2, v15\n\
         v_add_nc_u32 v4, 33, v7\nv_and_b32 v4, 63, v4\nv_add_nc_u32 v4, v6, v4\nv_lshlrev_b32 v4, 2, v4\n\
         s_mov_b64 s[2:3], exec\nds_write_b32 v3, v2\nv_cmpx_ne_u32 exec, 5, v7\ns_cbranch_execz",
        "ds_read_b32 v1, v4\nv_readlane_b32 s12, v2, 33\ns_waitcnt lgkmcnt(0)\nv_add_nc_u32 v1, s12, v1\n\
         s_mov_b64 exec, s[2:3]",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
    let all = text(&lds_across([128, 1, 1], false, true));
    let want = "s_mov_b64 s[2:3], exec\nv_cmpx_gt_u32 exec, 64, v15\ns_cbranch_execz";
    assert!(all.contains(want), "{want:?} not in:\n{all}");
}

/// A loop the console wave decides on a count of its lanes and a read of
/// lane 33: paired, every thread of whole, padded (100 threads: a console
/// wave of 36 lanes) and two-dimensional groups ends with the console's
/// value; half-local, the halves count and loop apart.
#[test]
fn paired_waves_count_and_read_lanes_of_the_whole_wave() {
    let name = "paired_waves_count_and_read_lanes_of_the_whole_wave";
    for threads in [[64, 1, 1], [100, 1, 1], [128, 1, 1], [8, 8, 1], [256, 1, 1]] {
        let n: u32 = threads.iter().product();
        let want = |flat| (launched(flat, n) - 1).pow(2);
        let Some(local_wrong) = paired_matches(name, &wave_loop(threads), threads, &want) else {
            return;
        };
        assert!(local_wrong > 0, "{threads:?}: half-local matched: the test shows nothing");
    }
}

/// A first-lane read and a count of lanes under an EXEC of the lanes above
/// 29: paired, every lane the console's; half-local, the upper half reads
/// its own first lane and counts its own lanes.
#[test]
fn paired_waves_read_the_first_lane_of_a_narrowed_exec() {
    let name = "paired_waves_read_the_first_lane_of_a_narrowed_exec";
    for threads in [[64, 1, 1], [100, 1, 1], [128, 1, 1]] {
        let n: u32 = threads.iter().product();
        let want = |flat: u32| if flat & 63 > 29 { launched(flat, n) } else { 0 };
        let Some(local_wrong) = paired_matches(name, &first_lane(threads), threads, &want) else {
            return;
        };
        assert!(local_wrong > 0, "{threads:?}: half-local matched: the test shows nothing");
    }
}

/// A 64-bit float count of the lanes above 29, its 1.0 set in those lanes
/// only: paired, the console's count; half-local, each half's own.
#[test]
fn paired_waves_count_lanes_as_a_64_bit_float() {
    let name = "paired_waves_count_lanes_as_a_64_bit_float";
    for threads in [[64, 1, 1], [100, 1, 1], [128, 1, 1], [8, 8, 1]] {
        let n: u32 = threads.iter().product();
        let want = |flat: u32| if flat & 63 > 29 { ((launched(flat, n) - 30) as f32).to_bits() } else { 0 };
        let Some(local_wrong) = paired_matches(name, &float_count(threads), threads, &want) else {
            return;
        };
        assert!(local_wrong > 0, "{threads:?}: half-local matched: the test shows nothing");
    }
}

/// LDS written by every lane and read across the halves in a branch, the
/// upper half held back: paired, each read sees the console's write (the
/// two halves are one host wave); half-local with shared LDS, the lower
/// half reads before the upper one writes.
#[test]
fn paired_waves_share_lds_across_the_halves() {
    let name = "paired_waves_share_lds_across_the_halves";
    for threads in [[64, 1, 1], [128, 1, 1]] {
        let want = |flat| lds_across_wants(flat, false);
        let words = lds_across(threads, true, false);
        let Some(local_wrong) = paired_matches(name, &words, threads, &want) else {
            return;
        };
        assert!(local_wrong > 0, "{threads:?}: half-local matched: the test shows nothing");
    }
}

/// LDS behind a branch only the group's first console wave takes: the
/// paired form's LDS fences sit where one SIMD group goes and the others do
/// not, so they must not wait for the group. Every run finishes (the
/// GPU wait is bounded) with the console's values.
#[test]
fn paired_waves_fence_lds_where_one_simd_group_goes() {
    let name = "paired_waves_fence_lds_where_one_simd_group_goes";
    for threads in [[128, 1, 1], [256, 1, 1]] {
        let want = |flat| lds_across_wants(flat, true);
        let words = lds_across(threads, false, true);
        if paired_matches(name, &words, threads, &want).is_none() {
            return;
        }
    }
}
