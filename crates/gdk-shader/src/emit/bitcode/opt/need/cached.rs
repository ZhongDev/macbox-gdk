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
//! In `MACBOX_NEED_OUT`: `old` (as they were), `need` (the pass), `rcp`
//! (reciprocals in their short form, `lower::ops`, `Lower::rcp`) and `both`.
//! Nothing of a title may go into the repository: keep both folders out.

use std::time::{Duration, Instant};

use super::super::check;
use super::super::{ALL, Attr, DEAD, NEED};
use super::tests::differs;
use super::*;
use crate::dxbc::{Container, FourCC};
use crate::emit::container;

/// Makes every division of 1 by a value the short reciprocal, as the
/// lowering would have.
fn short_reciprocals(m: &mut Module) {
    let (f32t, i32t) = (m.float(), m.int(32));
    let (one, minus_zero) = (m.f32(1.0f32.to_bits()), m.f32(0x8000_0000));
    for b in 0..m.blocks.len() {
        for i in std::mem::take(&mut m.blocks[b].body) {
            let Op::Bin(Bin::SDiv, a, x @ V::Inst(_)) = m.insts[i as usize].op else {
                m.blocks[b].body.push(i);
                continue;
            };
            if a != one {
                m.blocks[b].body.push(i);
                continue;
            }
            let op = |m: &mut Module, name: &str, op: u32, args: &[V]| {
                let ty = m.func_ty(f32t, [&[i32t][..], &vec![f32t; args.len()]].concat());
                m.ptr(ty);
                let f = m.function(name, ty, Some(Attr::ReadNone), false);
                let op = m.i32(op);
                m.call(b, f, [&[op], args].concat())
            };
            let r = m.bin(b, Bin::DivEstimate, one, x);
            let minus_x = m.bin(b, Bin::Sub, minus_zero, x);
            let e = op(m, "dx.op.tertiary.f32", 46, &[minus_x, r, one]);
            let nearer = op(m, "dx.op.tertiary.f32", 46, &[r, e, r]);
            let size = op(m, "dx.op.unary.f32", 6, &[e]);
            let small = m.cmp(b, pred::OLT, size, one);
            // The division's own place, so that what reads it reads this.
            m.insts[i as usize].op = Op::Select(small, nearer, r);
            m.blocks[b].body.push(i);
        }
    }
    m.settle_reciprocals();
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
    let mut total = [0usize; 5];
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
            let mut rcp = old.clone();
            short_reciprocals(&mut rcp);
            assert_eq!(check::ssa(&rcp), Ok(()), "{name}");
            let mut both = rcp.clone();
            both.optimise(NEED | DEAD);
            for (form, m) in [("old", &old), ("need", &need), ("rcp", &rcp), ("both", &both)] {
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
    assert!(wrong.is_empty(), "{} programs differ:\n{}", wrong.len(), wrong.join("\n"));
}
