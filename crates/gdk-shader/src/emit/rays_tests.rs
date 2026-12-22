//! Tests of the box nodes a ray query answers (`lower::rays`). Those of what
//! it answers run on the GPU (`metal`).

use super::*;
use crate::rays::walk::translate;
use crate::structure::skipped;
use crate::rays::{HwRays, has_query, walk};

#[cfg(all(test, target_os = "macos"))]
mod metal;
#[cfg(test)]
mod twin;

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
        let of = |hw_rays| {
            let host = translate(&native, Options { hw_rays, ..Options::default() });
            // The score is no write the host should know of.
            assert!(!host.heap_writes, "{hw_rays:?}");
            host.dxil
        };
        let [off, first, auto] = [HwRays::Off, HwRays::First, HwRays::Auto].map(of);
        let more = auto.len() - first.len();
        assert!(2 * more > off.len(), "{} {} {}", off.len(), first.len(), auto.len());
        // Only the first of the two asks queries.
        let p = ir::build(&native.code, false, native.vgprs).expect("ir");
        let plan = |p: &ir::Program| lower::rays::plan(p, &ir::reverse_postorder(&p.blocks));
        let walks = plan(&p);
        let headers: Vec<usize> = walks.iter().map(|w| w.1).collect();
        let twice = ir::fork::forked(&p, &headers).expect("a fork").p;
        assert!(twice.blocks.len() > p.blocks.len());
        assert_eq!(plan(&twice), walks);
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

/// The masks the walks of `native` are proven to hold against an instance's.
fn proven(native: &NativeProgram) -> Vec<Option<skipped::Mask>> {
    let p = ir::build(&native.code, false, native.vgprs).expect("ir");
    let st = crate::structure::structure(&p).expect("a structure");
    let order = ir::reverse_postorder(&p.blocks);
    let walks = lower::rays::plan(&p, &order);
    skipped::masks(&p, &st, &order, &walks)
}

/// Ray masks of all forms, and what must not be taken for one: each is the
/// test walk with a few instructions others.
#[test]
fn which_masks_are_proven() {
    use skipped::Mask;
    use walk::{MASK_TEST, with};
    let plain = walk::walk(1, false);
    let [Some(Mask::Bits { of, at: 8, width: 8 })] = &proven(&plain)[..] else {
        panic!("{:?}", proven(&plain))
    };
    assert!(matches!(**of, Mask::Value(_)));
    let two = proven(&walk::walk(2, false));
    assert!(two.len() == 2 && two[0].is_some() && two[0] == two[1], "{two:?}");
    assert!(proven(&walk::parted(6)).iter().all(Option::is_some));

    // The eight dwords from the ray's mask on to the branch.
    const NOP: u32 = 0xBF80_0000;
    // v_and_b32 v44, <literal>, v54; v_cmp_ne_u32 vcc_lo, 0, v44
    let and = |k: u32| [0x3658_6CFF, k];
    const NOT_ZERO: u32 = 0x7D8A_5880;
    let [.., save, branch] = MASK_TEST;
    let is = |test: &[u32]| {
        let test: Vec<u32> = [test, &[NOP; 8][..6 - test.len()], &[save, branch]].concat();
        proven(&with(&plain, 0, &MASK_TEST, &test)).remove(0)
    };
    let [a, b] = and(0x5800_0000);
    assert_eq!(is(&[a, b, NOT_ZERO]), Some(Mask::Is(0x58)));
    // What is left in a register no one reads: v_cndmask_b32 v46, 1, v46.
    assert_eq!(is(&[a, b, NOT_ZERO, 0x025C_5C81]), Some(Mask::Is(0x58)));

    // Loops of two masks: walks of their own have each its own, one that
    // goes on has none.
    let one = [NOP, NOP, a, 1 << 24, NOT_ZERO, NOP, save, branch];
    for second in [0, 1] {
        let two = proven(&with(&walk::walk(2, false), second, &MASK_TEST, &one));
        let at = |k: usize| if k == second { two[k] == Some(Mask::Is(1)) } else { matches!(two[k], Some(Mask::Bits { .. })) };
        assert!(two.len() == 2 && at(0) && at(1), "{two:?}");
        assert_eq!(proven(&with(&walk::parted(6), second, &MASK_TEST, &one)), [None, None]);
    }

    let not = |what: &str, test: &[u32]| assert_eq!(is(test), None, "{what}");
    let [_, low] = and(0x5800_0001);
    not("a bit below the mask", &[a, low, NOT_ZERO]);
    // The GPU tests' program that refuses instances itself.
    not("another", &[a, 2 << 24 | 1 << 23, NOT_ZERO]);
    not("the dword after it", &[0x3658_6EFF, b, NOT_ZERO]);
    not("refused where a bit is shared: v_cmp_eq_u32", &[a, b, 0x7D84_5880]);
    not("a refused instance ends the walk: v_cndmask_b32 v51, 1, v51", &[a, b, NOT_ZERO, 0x0266_6681]);
    not("or its extent: v_cndmask_b32 v6, 0, v6", &[a, b, NOT_ZERO, 0x020C_0C80]);
    not("something stored: ds_write_b32 v44, v44", &[a, b, 0xD834_0000, 0x0000_2C2C, NOT_ZERO]);
    not("entered for another reason too: s_or_b32 vcc_lo, vcc_lo, s34", &[a, b, NOT_ZERO, 0x886A_226A]);
    // v_readfirstlane_b32 s36, v54; v_mov_b32 v54, s36
    not("another lane's instance", &[0x7E48_0536, 0x7E6C_0224, a, b, NOT_ZERO]);
    // v_lshrrev_b32 v44, 24, v54; v_and_b32 v44, v38, v44: the turns so far.
    not("a mask that changes", &[0x2C58_6C98, 0x3658_5926, NOT_ZERO]);
    not("one another walk of the loop changes: v10", &[0x2C58_6C98, 0x3658_590A, NOT_ZERO]);
    not("not the top byte: v_lshrrev_b32 v44, 16, v54", &[0x93A4_FF0F, 0x0008_0008, 0x2C58_6C90, 0x3658_5824, NOT_ZERO]);

    let other = |what: &str, from: &[u32], to: &[u32]| {
        assert_eq!(proven(&with(&plain, 0, from, to)), [None], "{what}");
    };
    // v_and_b32 v39, 0x3fffffff, v56 (v57)
    other("the root is another dword", &[0x364E_70FF, 0x3FFF_FFFF], &[0x364E_72FF, 0x3FFF_FFFF]);
    // v_add_nc_u32 v38, 1 (v43), v38: the last node's type.
    other("the next turn reads what was left", &[0x4A4C_4C81], &[0x4A4C_4D2B]);
    // v_cmp_eq_u32 vcc_lo, -1, v30 (v43)
    other("the next turn's way is by what was left", &[0x7D84_3CC1, 0xBE9E_3C6A], &[0x7D84_56C1, 0xBE9E_3C6A]);
    // v_cmp_ne_u32 vcc_lo, 0, v51 (v43)
    other("so is the way out of this one", &[0x7D8A_6680, 0xBE9E_3C6A], &[0x7D8A_5680, 0xBE9E_3C6A]);
    // v_mov_b32 v46, -1 (v42), which goes into the ring for what is popped.
    other("a later turn stores it", &[0x7E5C_02C1, 0xD8B4_0000], &[0x7E5C_032A, 0xD8B4_0000]);
    // v_mov_b32 v9, v38 (v43), which is stored.
    other("what comes after the loop reads it", &[0x7E12_0326], &[0x7E12_032B]);
    // v_mov_b32 v30, v39; v_min_u32 v30, v30, v39: the same node again.
    other("the node's own pointer goes on", &[0x7E3C_0327], &[0x263C_4F1E]);
    // v_mov_b32 v39, -1 (v30): and again.
    other("the node stays", &[0x7E4E_02C1, 0x2C58_3C83], &[0x7E4E_031E, 0x2C58_3C83]);
}
