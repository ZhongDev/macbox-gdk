//! The pass over programs translated before: a folder of containers this
//! crate wrote (a shader cache's), of which the console code is not at
//! hand. It reads each back ([`Module::read`]), runs the pass, checks what
//! it did as the random programs' tests do, times it, and writes the
//! containers of each form for whoever wants them timed or looked at:
//!
//! ```text
//! MACBOX_NEED_IN=<folder of .dxil> [MACBOX_NEED_OUT=<folder>] \
//!   cargo test --release -p gdk-shader programs_translated_before -- --ignored --nocapture
//! ```
//!
//! In `MACBOX_NEED_OUT`: `old` (as they were), `need` (the pass), `rcp` and
//! `mul` (what `Options::short_rcp` and `Options::short_zero_mul` would have
//! made, put in place of the old forms) and `all` (the three together).
//! Nothing of a title may go into the repository: keep both folders out.

use std::time::{Duration, Instant};

use super::super::check;
use super::super::{ALL, Attr, DEAD, NEED};
use super::tests::differs;
use super::*;
use crate::dxbc::{Container, FourCC};
use crate::emit::container;

/// A call of the `dx.op` float function `name` with operation `op`.
fn float_op(m: &mut Module, b: usize, name: &str, op: u32, args: &[V]) -> V {
    let (f32t, i32t) = (m.float(), m.int(32));
    let ty = m.func_ty(f32t, [&[i32t][..], &vec![f32t; args.len()]].concat());
    m.ptr(ty);
    let f = m.function(name, ty, Some(Attr::ReadNone), false);
    let op = m.i32(op);
    m.call(b, f, [&[op], args].concat())
}

/// Makes each instruction `new` has another form of that form, which it
/// writes before it (`new` gives the last operation, so that what reads the
/// instruction reads it).
fn rewrite(m: &mut Module, new: impl Fn(&mut Module, usize, &Op) -> Option<Op>) -> usize {
    let mut n = 0;
    for b in 0..m.blocks.len() {
        for i in std::mem::take(&mut m.blocks[b].body) {
            let op = m.insts[i as usize].op.clone();
            if let Some(op) = new(m, b, &op) {
                m.insts[i as usize].op = op;
                n += 1;
            }
            m.blocks[b].body.push(i);
        }
    }
    n
}

/// `Lower::rcp` for every division of 1 by a value.
fn short_reciprocals(m: &mut Module) -> usize {
    let (one, minus_zero) = (m.f32(1.0f32.to_bits()), m.f32(0x8000_0000));
    let n = rewrite(m, |m, b, op| {
        let &Op::Bin(Bin::SDiv, a, x @ V::Inst(_)) = op else { return None };
        if a != one {
            return None;
        }
        let r = m.bin(b, Bin::DivEstimate, one, x);
        let minus_x = m.bin(b, Bin::Sub, minus_zero, x);
        let e = float_op(m, b, "dx.op.tertiary.f32", 46, &[minus_x, r, one]);
        let nearer = float_op(m, b, "dx.op.tertiary.f32", 46, &[r, e, r]);
        let size = float_op(m, b, "dx.op.unary.f32", 6, &[e]);
        Some(Op::Select(m.cmp(b, pred::OLT, size, one), nearer, r))
    });
    m.settle_reciprocals();
    n
}

/// `Lower::either_zero` for every multiply where a zero wins.
fn short_zero_multiplies(m: &mut Module) -> usize {
    let zero = m.f32(0);
    let op_of = |m: &Module, v: V| match v {
        V::Inst(i) => Some(m.insts[i as usize].op.clone()),
        _ => None,
    };
    // `v` has no exponent bits set: `v`'s bits.
    let tested = move |m: &Module, c: V| {
        let Some(Op::Cmp(pred::EQ, e, k)) = op_of(m, c) else { return None };
        match op_of(m, e) {
            Some(Op::Bin(Bin::And, x, exp)) if m.int_value(k) == Some(0) && m.int_value(exp) == Some(0x7F80_0000) => {
                Some(x)
            }
            _ => None,
        }
    };
    let same = move |m: &Module, bits: V, f: V| {
        let of = |a: V, b: V| matches!(op_of(m, a), Some(Op::Cast(Cast::Bitcast, x)) if x == b);
        of(bits, f) || of(f, bits)
    };
    rewrite(m, |m, b, op| {
        let &Op::Select(c, z, p) = op else { return None };
        let Some(Op::Bin(Bin::Mul, x, y)) = op_of(m, p) else { return None };
        if z != zero {
            return None;
        }
        let smaller = match op_of(m, c) {
            Some(Op::Bin(Bin::Or, c, d)) => {
                let (c, d) = (tested(m, c)?, tested(m, d)?);
                let these = same(m, c, x) && same(m, d, y) || same(m, c, y) && same(m, d, x);
                if !these || m.maybe_constant(x) || m.maybe_constant(y) {
                    return None;
                }
                let [x, y] = [x, y].map(|v| float_op(m, b, "dx.op.unary.f32", 6, &[v]));
                float_op(m, b, "dx.op.binary.f32", 36, &[x, y])
            }
            // The other one is a constant.
            _ => {
                let bits = tested(m, c)?;
                [x, y].into_iter().find(|&v| same(m, bits, v) && !m.maybe_constant(v))?
            }
        };
        Some(Op::Select(m.cmp(b, pred::OEQ, smaller, zero), zero, p))
    })
}

/// `c` with the program `m`.
fn with_program(c: &Container, m: &Module) -> Vec<u8> {
    let bitcode = m.write();
    let header = &c.part(FourCC::DXIL).expect("a program").data[..24];
    let mut program = header.to_vec();
    program[4..8].copy_from_slice(&((24 + bitcode.len()) as u32 / 4).to_le_bytes());
    program[20..24].copy_from_slice(&(bitcode.len() as u32).to_le_bytes());
    program.extend(&bitcode);
    let hash = container::shader_hash(&program);
    let parts: Vec<(&[u8; 4], &[u8])> = c
        .parts
        .iter()
        .map(|p| match &p.fourcc.0 {
            b"DXIL" => (&p.fourcc.0, &program[..]),
            b"HASH" => (&p.fourcc.0, &hash[..]),
            _ => (&p.fourcc.0, p.data),
        })
        .collect();
    container::build(&parts)
}

#[test]
#[ignore = "reads the folder MACBOX_NEED_IN names (the module notes)"]
fn programs_translated_before() {
    let from = std::env::var("MACBOX_NEED_IN").expect("MACBOX_NEED_IN: a folder of .dxil files");
    let out = std::env::var("MACBOX_NEED_OUT").ok();
    let mut files: Vec<_> = std::fs::read_dir(from).expect("the folder").map(|f| f.unwrap().path()).collect();
    files.retain(|f| f.extension().is_some_and(|e| e == "dxil"));
    files.sort();
    let seeds: Vec<u64> = (1..=8).map(|k| k * 0x9E37_79B1).collect();
    let mut wrong = Vec::new();
    let (mut spent, mut worst) = (Duration::ZERO, (Duration::ZERO, String::new()));
    let mut cleaned = Duration::ZERO;
    let (mut total, mut made) = ([0usize; 5], [0usize; 2]);
    println!("program: instructions before, after; selects and joins gone, entries undefined; the pass's time");
    for file in &files {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(file).unwrap();
        let c = Container::parse(&bytes).expect("a container");
        let program = c.part(FourCC::DXIL).expect("a program").data;
        let old = Module::read(&program[24..]).unwrap_or_else(|| panic!("{name}: not one of ours"));
        let again = old.write();
        let at = again.iter().zip(&program[24..]).position(|(a, b)| a != b);
        assert!(again == program[24..], "{name}: {} bytes written as {}, the first other at {at:?}", program.len() - 24, again.len());
        // To measure the pass by: the whole clean-up once more.
        let mut again = old.clone();
        let start = Instant::now();
        again.optimise(ALL);
        cleaned += start.elapsed();
        let mut need = old.clone();
        let start = Instant::now();
        let (gone, undefined) = need.drop_unneeded();
        need.drop_dead();
        let took = start.elapsed();
        spent += took;
        if took > worst.0 {
            worst = (took, name.clone());
        }
        if let Some(how) = differs(&old, &need, &seeds) {
            wrong.push(format!("{name}: {how}"));
        }
        let (was, is) = (old.written_shape().1, need.written_shape().1);
        println!("{name}: {was} {is}; {gone} {undefined}; {took:.2?}");
        for (t, x) in total.iter_mut().zip([1, was, is, gone, undefined]) {
            *t += x;
        }
        if let Some(out) = &out {
            let (mut rcp, mut mul) = (old.clone(), old.clone());
            made[0] += short_reciprocals(&mut rcp);
            made[1] += short_zero_multiplies(&mut mul);
            let mut all = rcp.clone();
            short_zero_multiplies(&mut all);
            all.optimise(NEED | DEAD);
            for m in [&mut rcp, &mut mul] {
                m.drop_dead();
                assert_eq!(check::ssa(m), Ok(()), "{name}");
            }
            for (form, m) in [("old", &old), ("need", &need), ("rcp", &rcp), ("mul", &mul), ("all", &all)] {
                let folder = std::path::Path::new(out).join(form);
                std::fs::create_dir_all(&folder).unwrap();
                std::fs::write(folder.join(&name), with_program(&c, m)).unwrap();
            }
        }
    }
    let [n, was, is, gone, undefined] = total;
    println!(
        "{n} programs: {was} instructions before, {is} after; {gone} selects and joins gone, {undefined} entries \
         undefined; the pass took {spent:.2?} in all, at most {:.2?} ({}), the clean-up {cleaned:.2?}",
        worst.0, worst.1
    );
    if out.is_some() {
        println!("{} reciprocals and {} multiplies where a zero wins in their short form", made[0], made[1]);
    }
    assert!(wrong.is_empty(), "{} programs differ:\n{}", wrong.len(), wrong.join("\n"));
}
