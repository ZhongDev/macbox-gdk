//! Tests of the box nodes a ray query answers (`lower::rays`). Those of what
//! it answers run on the GPU (`metal`).

use super::*;
use crate::rays::{HwRays, walk};

#[cfg(target_os = "macos")]
mod metal;

fn translate(native: &NativeProgram, options: Options) -> HostShader {
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    for w in [1u32, 32, 0] {
        empty.extend(w.to_le_bytes());
    }
    let c = Container::parse(&empty).expect("an empty container");
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, native).expect("io");
    emit_with(&c, native, &p, &st, &io, &res, options).expect("emit")
}

/// `image_bvh64_intersect_ray v[20:23], [v40, v41, v6, v11, .. v19], s[24:27]`.
const NODE_TEST: [u32; 5] = [0xF19C_9F07, 0x0006_1428, 0x0C0B_0629, 0x100F_0E0D, 0x0013_1211];
/// `s_sub_u32 s8, s8, 1` and `s_cbranch_scc0`, `n` words back from its end.
fn again(n: usize) -> [u32; 2] {
    [0x8088_8108, 0xBF84_0000 | (n as u32).wrapping_neg() & 0xFFFF]
}
const S_ENDPGM: u32 = 0xBF81_0000;

/// `of` in a loop of its own.
fn looped(of: &[u32]) -> Vec<u32> {
    [of, &again(of.len() + 2)].concat()
}

/// The registers [`NODE_TEST`] and [`again`] read, set.
fn start() -> Vec<u32> {
    // s_mov_b32 s<r>, <x>; v_mov_b32 v<r>, 1.0
    let s = [(8, 0), (24, 0), (25, 1 << 31), (26, u32::MAX), (27, 0x8900_03FF)];
    let s = s.map(|(r, x)| [0xBE80_03FF | r << 16, x]).concat();
    let v = [6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 40, 41].map(|r| 0x7E00_02F2 | r << 17);
    [&s[..], &v].concat()
}

/// How many node tests of `code` a query may answer.
fn planned(code: &[u32]) -> usize {
    let code = [&start()[..], code, &[S_ENDPGM]].concat();
    let native = walk::compute(&code, 64, false);
    let p = ir::build(&native.code, false, 64).expect("ir");
    lower::rays::plan(&p, &ir::reverse_postorder(&p.blocks)).len()
}

/// Whether the program makes a query: its container says so.
fn has_query(sh: &HostShader) -> bool {
    let c = Container::parse(&sh.dxil).expect("a container");
    let features = c.part(FourCC(*b"SFI0")).expect("the features");
    features.data[2] & 0x10 != 0
}

/// A test is a walk's when it lies in one loop alone, which holds no other.
#[test]
fn which_node_tests_are_a_walk() {
    let test = &NODE_TEST[..];
    let one = looped(test);
    assert_eq!(planned(test), 0, "no loop");
    assert_eq!(planned(&one), 1);
    assert_eq!(planned(&[&one[..], &one].concat()), 2, "two walks in a row");
    assert_eq!(planned(&looped(&[test, test].concat())), 0, "two tests in a loop");
    assert_eq!(planned(&looped(&[&start()[..], &one].concat())), 0, "a loop round the walk");
    assert_eq!(planned(&looped(&[test, &one].concat())), 0, "tests in both loops of a nest");
    assert_eq!(planned(&looped(&[test, &looped(&start())].concat())), 1, "a loop beside the test in its loop");
    let walk = |n| {
        let w = walk::walk(n, false);
        let p = ir::build(&w.code, false, w.vgprs).expect("ir");
        lower::rays::plan(&p, &ir::reverse_postorder(&p.blocks)).len()
    };
    assert_eq!([walk(1), walk(2)], [1, 2]);
}

/// Queries are made with the option alone, in compute programs of 32 lanes
/// whose nodes are read from memory.
#[test]
fn which_programs_get_a_query() {
    let code = [&start()[..], &looped(&NODE_TEST), &[S_ENDPGM]].concat();
    let with = |hw_rays, o: Options, wave64| {
        has_query(&translate(&walk::compute(&code, 64, wave64), Options { hw_rays, ..o }))
    };
    let plain = Options::default();
    for h in [HwRays::First, HwRays::All] {
        assert!(with(h, plain, false), "{h:?}");
        assert!(!with(h, plain, true), "64 lanes");
        assert!(!with(h, Options { bvh_miss: true, ..plain }, false), "nodes all miss");
    }
    assert!(!with(HwRays::Off, plain, false));
    assert!(!with(HwRays::Off, Options { hw_rays_mask: true, ..plain }, false));
}

/// A program without a walk is the same, byte for byte, with the option;
/// and so is a walk without it, whatever goes with it.
#[test]
fn the_option_changes_walks_alone() {
    let of = |code: &[u32], wave64, options| translate(&walk::compute(code, 64, wave64), options).dxil;
    let all = |code: &[u32]| [&start()[..], code, &[S_ENDPGM]].concat();
    let plain = Options { shader_clean: clean::ALL, ..Options::default() };
    let twice = [NODE_TEST; 2].concat();
    for (code, wave64) in [(all(&NODE_TEST), false), (all(&looped(&twice)), false), (all(&looped(&NODE_TEST)), true)] {
        let off = of(&code, wave64, plain);
        for hw_rays in [HwRays::First, HwRays::All] {
            assert!(of(&code, wave64, Options { hw_rays, hw_rays_mask: true, ..plain }) == off, "{hw_rays:?}");
        }
    }
    let walk = walk::walk(1, false);
    let off = translate(&walk, plain).dxil;
    assert!(translate(&walk, Options { hw_rays_mask: true, ..plain }).dxil == off);
    assert!(translate(&walk, Options { hw_rays: HwRays::First, ..plain }).dxil != off);
}

/// The clean-up leaves a walk with a query doing what it did: the effects of
/// both, step by step, and no value read where it is not defined.
#[test]
fn the_clean_up_keeps_what_a_query_does() {
    use bitcode::opt::check;
    for (loops, live) in [(1, false), (2, false), (1, true)] {
        let native = walk::walk(loops, live);
        for (hw_rays, hw_rays_mask) in [(HwRays::First, false), (HwRays::First, true), (HwRays::All, false)] {
            check::arm(true);
            let sh = translate(&native, Options { hw_rays, hw_rays_mask, shader_clean: clean::ALL, ..Options::default() });
            let report = check::take(&sh.dxil).expect("the passes ran on the module written");
            check::arm(false);
            assert!(has_query(&sh));
            assert_eq!(report.differs, None);
            assert_eq!((report.ssa_before, report.ssa_after), (None, None));
        }
    }
}
