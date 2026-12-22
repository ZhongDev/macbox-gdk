//! Tests of the box nodes a ray query answers (`lower::rays`). Those of what
//! it answers run on the GPU (`metal`).

use super::*;
use crate::rays::walk::translate;
use crate::rays::{HwRays, has_query, walk};

#[cfg(all(test, target_os = "macos"))]
mod metal;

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

/// A test is a walk's when it lies in one loop alone, which holds no other,
/// and the program comes to none that is not a walk's afterwards.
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
    let two = looped(&[test, test].concat());
    assert_eq!(planned(&[&one[..], test].concat()), 0, "a test after the loop");
    assert_eq!(planned(&[&one[..], &two].concat()), 0, "two in a loop after it");
    assert_eq!(planned(&[&two[..], &one].concat()), 1, "two in a loop before it");
    assert_eq!(planned(&[test, &one, &one].concat()), 2, "a test before them");
    assert_eq!([walk::walk(1, false), walk::walk(2, false), walk::parted(6)].map(|w| planned_of(&w)), [1, 2, 2]);
}

/// What the log says of a program's node tests: as many as a query answers
/// where they are walks, and for the others the reason.
#[test]
fn the_reasons_a_node_test_is_not_served() {
    let sites = |code: &[u32], wave64| {
        let code = [&start()[..], code, &[S_ENDPGM]].concat();
        ray_sites(&crate::native::compute_container(&walk::compute(&code, 64, wave64)), Options::default(), true)
    };
    let test = &NODE_TEST[..];
    let (one, two) = (looped(test), looped(&[test, test].concat()));
    let of = |served, not: &[(usize, u32)]| {
        let mut s = RaySites { served, ..RaySites::default() };
        not.iter().for_each(|&(k, n)| s.not[k] = n);
        Some(s)
    };
    let why = |of: &str| RAY_SITE_WHY.iter().position(|w| *w == of).unwrap();
    assert_eq!(sites(&start(), false), None, "none at all");
    assert_eq!(sites(&one, false), of(1, &[]));
    assert_eq!(sites(&[&one[..], &one].concat(), true), of(0, &[(why("64 lanes"), 2)]));
    assert_eq!(sites(&[test, &one].concat(), false), of(1, &[(why("in no loop"), 1)]));
    assert_eq!(sites(&two, false), of(0, &[(why("with others in its loop"), 2)]));
    assert_eq!(sites(&looped(&[&start()[..], &one].concat()), false), of(0, &[(why("in loops in each other"), 1)]));
    let after = of(0, &[(why("with others after it"), 1), (why("in no loop"), 1)]);
    assert_eq!(sites(&[&one[..], test].concat(), false), after);
    // No instruction.
    let refused = sites(&[test, &[u32::MAX]].concat(), false);
    assert_eq!(refused, of(0, &[(why("not translated"), 1)]));
    let walk = crate::native::compute_container(&walk::walk(2, false));
    assert_eq!(ray_sites(&walk, Options::default(), false), of(0, &[(why("not translated"), 2)]));
    for w in [walk::walk(1, true), walk::walk(2, false), walk::parted(6)] {
        let s = ray_sites(&crate::native::compute_container(&w), Options::default(), true).unwrap();
        assert_eq!((s.served, s.not), (planned_of(&w) as u32, [0; RAY_SITE_WHY.len()]));
    }
}

fn planned_of(w: &NativeProgram) -> usize {
    let p = ir::build(&w.code, false, w.vgprs).expect("ir");
    lower::rays::plan(&p, &ir::reverse_postorder(&p.blocks)).len()
}

/// Queries are made with the option alone, in compute programs of 32 lanes
/// whose nodes are read from memory.
#[test]
fn which_programs_get_a_query() {
    let code = [&start()[..], &looped(&NODE_TEST), &[S_ENDPGM]].concat();
    let with = |hw_rays, o: Options, wave64| {
        has_query(&translate(&walk::compute(&code, 64, wave64), Options { hw_rays, ..o }).dxil)
    };
    let plain = Options::default();
    for h in [HwRays::Auto, HwRays::First, HwRays::All] {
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
        for hw_rays in [HwRays::Auto, HwRays::First, HwRays::All] {
            assert!(of(&code, wave64, Options { hw_rays, hw_rays_mask: true, ..plain }) == off, "{hw_rays:?}");
        }
    }
    let walk = walk::walk(1, false);
    let off = translate(&walk, plain).dxil;
    assert!(translate(&walk, Options { hw_rays_mask: true, ..plain }).dxil == off);
    assert!(translate(&walk, Options { hw_rays: HwRays::First, ..plain }).dxil != off);
}

/// A program that chooses for itself has each walk twice, one as without the
/// option: more than half of the plain program comes on top (it has loads
/// and stores in common).
#[test]
fn a_program_that_chooses_has_its_walks_twice() {
    for native in [walk::walk(1, false), walk::walk(2, false), walk::walk(1, true), walk::parted(6)] {
        let of = |hw_rays| translate(&native, Options { hw_rays, ..Options::default() }).dxil;
        let [off, first, auto] = [HwRays::Off, HwRays::First, HwRays::Auto].map(of);
        let more = auto.len() - first.len();
        assert!(2 * more > off.len(), "{} {} {}", off.len(), first.len(), auto.len());
    }
}

/// The clean-up leaves a walk with a query doing what it did: the effects of
/// both, step by step, and no value read where it is not defined.
#[test]
fn the_clean_up_keeps_what_a_query_does() {
    use bitcode::opt::check;
    for native in [walk::walk(1, false), walk::walk(2, false), walk::walk(1, true), walk::parted(6)] {
        for (hw_rays, hw_rays_mask) in [(HwRays::First, false), (HwRays::First, true), (HwRays::All, false), (HwRays::Auto, false)] {
            check::arm(true);
            let sh = translate(&native, Options { hw_rays, hw_rays_mask, shader_clean: clean::ALL, ..Options::default() });
            let report = check::take(&sh.dxil).expect("the passes ran on the module written");
            check::arm(false);
            assert!(has_query(&sh.dxil));
            assert_eq!(report.differs, None);
            assert_eq!((report.ssa_before, report.ssa_after), (None, None));
        }
    }
}
