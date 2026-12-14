//! Paired wave64 (`Options::paired_waves`, `lockstep::paired_exact`,
//! `lower::paired`): what the translation declares and holds. The programs
//! are synthetic; the GPU tests are in `gdk-gpu`'s `metal::tests::paired_waves`.

use super::halves_local_tests::{PROLOGUE, S_ENDPGM, V16_IS_32_TIMES_V0, native, sop1, store};
use super::lower::{self, PairedMade};
use super::{HostShader, Options, emit_with};
use crate::dxbc::Container;
use crate::{ShaderError, io, ir, resource, structure};

const EXEC: u8 = 126;
const VCC: u8 = 106;

/// A loop the console wave decides on a count of its lanes (`s_bcnt1` of
/// a compare's VCC, a lane mask read as data) and a read of lane 33.
fn wave_loop() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        V16_IS_32_TIMES_V0,
        0x360E_00BF, // v_and_b32 v7, 63, v0
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E02_0280, // v_mov_b32 v1, 0
    ]);
    let top = w.len();
    w.extend([
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7D88_0B07, // v_cmp_gt_u32 vcc, v7, v5
        sop1(12, 0x10, VCC),
        0x4A02_020C, // v_add_nc_u32 v1, s12, v1
        0xD760_000D,
        0x0001_4305, // v_readlane_b32 s13, v5, 33
        0x4A02_020D, // v_add_nc_u32 v1, s13, v1
    ]);
    let back = top as i32 - (w.len() as i32 + 1);
    w.push(0xBF87_0000 | (back as u32 & 0xFFFF)); // s_cbranch_vccnz
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// Behind a branch the lanes below 64 take (`s_cbranch_execz` skips it
/// elsewhere): each writes LDS dword `v0`, reads that of lane
/// `(v0 + 33) & 63` and adds lane 33's address (`v_readlane_b32`).
fn lds_in_a_branch() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        V16_IS_32_TIMES_V0,
        0x7E02_0280, // v_mov_b32 v1, 0
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0x4A08_00A1, // v_add_nc_u32 v4, 33, v0
        0x3608_08BF, // v_and_b32 v4, 63, v4
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        sop1(2, 0x04, EXEC),
        0x7DA8_00C0, // v_cmpx_gt_u32 exec, 64, v0
        0xBF88_0008, // s_cbranch_execz over 8 words
        0xD834_0000,
        0x0000_0303, // ds_write_b32 v3, v3
        0xD8D8_0000,
        0x0100_0004, // ds_read_b32 v1, v4
        0xD760_000C,
        0x0001_4303, // v_readlane_b32 s12, v3, 33
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A02_020C, // v_add_nc_u32 v1, s12, v1
        sop1(EXEC, 0x04, 2),
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// A program of lane-local code only: every form takes it.
fn lane_local() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([V16_IS_32_TIMES_V0, 0x4A02_0081]); // v_add_nc_u32 v1, 1, v0
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// The Metal backend's options (32-lane host waves) with half-local reads
/// or not, and pairing.
fn options(local: bool, paired: bool) -> Options {
    Options {
        host_wave32: true,
        narrow_waves: true,
        halves_local: local,
        halves_shared_lds: local,
        paired_waves: paired,
        ..Default::default()
    }
}

/// `words` in groups of `threads` with `lds` bytes and `vgprs`, translated
/// with `options`, and what the paired lowering made of it, if it did.
fn translated(
    words: &[u32],
    threads: u32,
    lds: u32,
    vgprs: u16,
    options: Options,
) -> (Result<HostShader, ShaderError>, Option<PairedMade>) {
    let mut n = native(words, threads, lds);
    n.vgprs = vgprs;
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &n).expect("io::raise");
    lower::PAIRED_LAST.set(None);
    let r = emit_with(&c, &n, &p, &st, &io, &res, options);
    (r, lower::PAIRED_LAST.take())
}

/// dxil.dll, where there is one, takes the paired form.
fn validated(sh: &HostShader) {
    #[cfg(windows)]
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut sh.dxil.clone()).unwrap();
    }
    #[cfg(not(windows))]
    let _ = sh;
}

/// A wave-decided loop on a count of its lanes: refused without half-local
/// reads and not paired as before; paired, one 32-lane host wave per
/// console wave (padded groups too), with no group barrier.
#[test]
fn paired_waves_take_a_count_of_the_whole_wave() {
    for threads in [64, 100, 128, 256] {
        let (off, made) = translated(&wave_loop(), threads, 0, 32, options(false, false));
        assert!(off.is_err() && made.is_none(), "{threads}: {off:?}");
        let (on, made) = translated(&wave_loop(), threads, 0, 32, options(false, true));
        validated(&on.expect("paired"));
        let made = made.expect("paired");
        assert_eq!(made.threads, [threads.div_ceil(64) * 32, 1, 1], "{threads}");
        assert_eq!(made.wave_size, Some(32));
        assert_eq!((made.syncs, made.fences), (0, 0), "{threads}");
    }
}

/// Half-local reads on: pairing comes first where it takes the program,
/// and `Options::paired_max_vgprs` leaves programs of more VGPRs to the
/// half-local form, as with pairing off.
#[test]
fn the_vgpr_cap_leaves_bigger_programs_half_local() {
    let local = translated(&wave_loop(), 128, 0, 48, options(true, false));
    assert!(local.1.is_none());
    let local = local.0.expect("half-local").dxil;
    let paired = translated(&wave_loop(), 128, 0, 48, options(true, true));
    assert!(paired.1.is_some());
    assert_ne!(paired.0.expect("paired").dxil, local);
    for cap in [16, 32] {
        let capped = Options {
            paired_max_vgprs: cap,
            ..options(true, true)
        };
        let (sh, made) = translated(&wave_loop(), 128, 0, 48, capped);
        assert!(made.is_none(), "cap {cap}");
        assert_eq!(sh.expect("half-local").dxil, local, "cap {cap}");
    }
    let capped = Options {
        paired_max_vgprs: 48,
        ..options(true, true)
    };
    assert!(translated(&wave_loop(), 128, 0, 48, capped).1.is_some());
}

/// LDS behind a branch only some console waves take: the paired form
/// fences LDS (`dx.op.barrier` mode 8) but never syncs the group, so a
/// SIMD group that skips the branch leaves no other waiting.
#[test]
fn paired_lds_fences_never_sync_the_group() {
    for threads in [128, 256] {
        let (sh, made) = translated(&lds_in_a_branch(), threads, threads * 4, 32, options(false, true));
        validated(&sh.unwrap_or_else(|e| panic!("{threads}: {e:?}")));
        let made = made.expect("paired");
        assert_eq!(made.syncs, 0, "{threads}");
        assert!(made.fences > 0, "{threads}: no LDS fence");
    }
}

/// A program every form takes is translated as before with pairing on.
#[test]
fn pairing_leaves_programs_others_take() {
    for local in [false, true] {
        for threads in [64, 128] {
            let (off, _) = translated(&lane_local(), threads, 0, 32, options(local, false));
            let (on, made) = translated(&lane_local(), threads, 0, 32, options(local, true));
            assert!(made.is_none());
            assert_eq!(on.unwrap().dxil, off.unwrap().dxil);
        }
    }
}

/// The hand-encoded words are the instructions their comments name.
#[test]
fn the_paired_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        (crate::gfx10::decode(&code).expect("decodes").iter())
            .map(|i| i.text(true))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let all = text(&wave_loop());
    let want = "v_and_b32 v7, 63, v0\nv_mov_b32 v5, 0\nv_mov_b32 v1, 0\nv_add_nc_u32 v5, 1, v5\n\
                v_cmp_gt_u32 vcc, v7, v5\ns_bcnt1_i32_b64 s12, vcc\nv_add_nc_u32 v1, s12, v1\n\
                v_readlane_b32 s13, v5, 33\nv_add_nc_u32 v1, s13, v1\ns_cbranch_vccnz";
    assert!(all.contains(want), "{want:?} not in:\n{all}");
    let all = text(&lds_in_a_branch());
    let want = "v_mov_b32 v1, 0\nv_lshlrev_b32 v3, 2, v0\nv_add_nc_u32 v4, 33, v0\nv_and_b32 v4, 63, v4\n\
                v_lshlrev_b32 v4, 2, v4\n\
                s_mov_b64 s[2:3], exec\nv_cmpx_gt_u32 exec, 64, v0\ns_cbranch_execz label_0058\nds_write_b32 v3, v3\nds_read_b32 v1, v4\n\
                v_readlane_b32 s12, v3, 33\ns_waitcnt lgkmcnt(0)\nv_add_nc_u32 v1, s12, v1\ns_mov_b64 exec, s[2:3]";
    assert!(all.contains(want), "{want:?} not in:\n{all}");
    let all = text(&lane_local());
    assert!(all.contains("v_add_nc_u32 v1, 1, v0"), "{all}");
}
