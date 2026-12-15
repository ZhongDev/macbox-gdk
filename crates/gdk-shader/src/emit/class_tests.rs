//! `v_cmp_class_f32` with a constant mask (`lower::compare`, `class_run`):
//! the integer compare answers as the class looked up in the mask does, for
//! every mask and on both sides of every place where the class changes, so
//! for every operand; and it takes fewer instructions.

use super::fast_math_tests::lowered;
use super::lower::{Mac, class_run};

/// Masks programs use: NaN, infinite, finite, normal, not finite, zero,
/// denormal, and the single classes.
const COMMON: [u32; 17] = [
    0x003, 0x204, 0x1F8, 0x108, 0x207, 0x060, 0x090, 1, 2, 4, 8, 0x10, 0x20, 0x40, 0x80, 0x100,
    0x200,
];

/// The class of a float's bits, as the RDNA2 ISA numbers them.
fn class(x: u32) -> u32 {
    let positive = match x & 0x7FFF_FFFF {
        0 => 6,
        1..0x0080_0000 => 7,
        0x0080_0000..0x7F80_0000 => 8,
        0x7F80_0000 => 9,
        0x7F80_0001..0x7FC0_0000 => return 0,
        _ => return 1,
    };
    if x >> 31 != 0 { 11 - positive } else { positive }
}

/// Both sides of every place where the class changes, and one number inside
/// each class, with both signs.
fn numbers() -> Vec<u32> {
    let sizes = [
        0, 1, 2, 0x1234, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x3F80_0000, 0x7F7F_FFFF,
        0x7F80_0000, 0x7F80_0001, 0x7FA1_2345, 0x7FBF_FFFF, 0x7FC0_0000, 0x7FC1_2345, 0x7FFF_FFFF,
    ];
    sizes.iter().flat_map(|&x| [x, x | 1 << 31]).collect()
}

/// Every mask's run holds the numbers of its classes and no others. The
/// class only changes between two neighbours of [`numbers`], and so does
/// being in a run, which starts and ends at such places.
#[test]
fn a_run_holds_the_numbers_of_its_classes() {
    let numbers = numbers();
    let mut runs = 0;
    for mask in 0..0x400u32 {
        let Some((size, first, length)) = class_run(mask) else {
            continue;
        };
        runs += 1;
        for edge in [first, first.wrapping_add(length)] {
            let before = edge.wrapping_sub(1);
            assert!(numbers.contains(&edge), "{mask:#x}");
            assert!(numbers.contains(&before), "{mask:#x}");
        }
        for &x in &numbers {
            let n = if size { x & 0x7FFF_FFFF } else { x };
            let inside = n.wrapping_sub(first) < length;
            assert_eq!(inside, mask >> class(x) & 1 != 0, "{mask:#x} of {x:#010x}");
        }
    }
    // Not all have one: two infinities and a normal, say.
    assert!(runs >= COMMON.len() && class_run(0x20C).is_none());
    assert!(class_run(0).is_none() && class_run(0x3FF).is_none());
    assert!(COMMON.iter().all(|&mask| class_run(mask).is_some()));
}

/// `v_cmp_class_f32 vcc, v1, <mask>` with the operand's modifiers, and
/// `v_cndmask_b32 v0, 0, 1, vcc`.
fn test(mask: u32, abs: bool, neg: bool) -> [u32; 5] {
    let word = 0xD488_0000 | u32::from(abs) << 8 | 106;
    let sources = 0x101 | 255 << 9 | u32::from(neg) << 29;
    [word, sources, mask, 0xD501_0000, 128 | 129 << 9 | 106 << 18]
}

/// The translation answers as the ISA does, with the compare and as before
/// (`Mac::no_class_runs`), with the operand's modifiers on its sign bit.
#[test]
fn constant_masks_answer_as_the_class_does() {
    let before = Mac { no_class_runs: true, ..Mac::default() };
    // Also: no one run (NaN or one infinity, none, all), all negative, all
    // but those (a run past the last number), and bits past the classes.
    let others = [0x007, 0x203, 0, 0x3FF, 0x3C, 0x3C3, 0xFFFF_FC03];
    for mask in COMMON.into_iter().chain(others) {
        for (abs, neg) in [(false, false), (true, false), (false, true), (true, true)] {
            let (mut body, mut want) = (Vec::new(), Vec::new());
            for (i, x) in (1..).zip(numbers()) {
                body.extend([0x7E02_02FF, x]); // v_mov_b32 v1, <x>
                body.extend(test(mask, abs, neg));
                body.extend([0xE070_0000 | (4 * i), 0x8002_0000]); // stores v0
                let x = if abs { x & 0x7FFF_FFFF } else { x } ^ u32::from(neg) << 31;
                want.push(Some(mask >> class(x) & 1));
            }
            for mac in [Mac::default(), before] {
                let got = lowered(&body, mac).stored_constants;
                assert_eq!(got[..want.len()], want, "{mask:#x}, abs {abs}, neg {neg}");
            }
        }
    }
}

#[test]
fn constant_masks_take_fewer_instructions() {
    let before = Mac { no_class_runs: true, ..Mac::default() };
    for mask in COMMON {
        let body = test(mask, false, false);
        let count = |mac| lowered(&body, mac).shape.instructions;
        let (old, new) = (count(before), count(Mac::default()));
        println!("mask {mask:#05x}: {old} -> {new} DXIL instructions");
        assert!(new + 15 <= old, "mask {mask:#05x}: {old} -> {new}");
    }
}
