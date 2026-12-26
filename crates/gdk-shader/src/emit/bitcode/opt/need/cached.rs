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
//!
//! It also counts, before and after the pass, the barriers nothing needs
//! ([`barriers`]): what a pass that takes them out could win.

use std::time::{Duration, Instant};

use super::super::check;
use super::super::{ALL, Attr, DEAD, NEED, successors};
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

/// The barriers of `m`; of them those that hand values over through the
/// exchange's slots (`lower::exchange`, `lower::halves`) of which nothing
/// loads one before the slots are stored to again; and those with no access
/// to memory since the barrier before them in their block.
pub(super) fn barriers(m: &Module) -> [usize; 3] {
    let effects = m.effects();
    let shared = |p: V| matches!(m.types[m.type_of(p).0 as usize], TypeDef::Ptr(_, 3));
    let slots = |p: V| match p {
        V::Inst(i) => match m.insts[i as usize].op {
            Op::Gep(_, V::Global(g), _) if shared(p) && m.globals[g as usize].name != "lds" => Some(g),
            _ => None,
        },
        _ => None,
    };
    let loaded = |b: usize, k: usize, g: u32| {
        let (mut work, mut seen) = (vec![(b, k)], vec![false; m.blocks.len()]);
        while let Some((b, k)) = work.pop() {
            let next = m.blocks[b].body[k..].iter().find_map(|&i| match m.insts[i as usize].op {
                Op::Load(p) if slots(p) == Some(g) => Some(true),
                Op::Store(p, _) if slots(p) == Some(g) => Some(false),
                _ => None,
            });
            match next {
                Some(true) => return true,
                Some(false) => {}
                None => {
                    for &s in successors(m.blocks[b].term).iter() {
                        if !std::mem::replace(&mut seen[s], true) {
                            work.push((s, 0));
                        }
                    }
                }
            }
        }
        false
    };
    let [mut all, mut unread, mut idle] = [0; 3];
    for (b, _) in m.reached().iter().enumerate().filter(|(_, r)| **r) {
        // Since the last barrier: slots stored to, and any access at all
        // (the block's start: not known).
        let (mut handed, mut access) = (Vec::new(), true);
        for (k, &i) in m.blocks[b].body.iter().enumerate() {
            match &m.insts[i as usize].op {
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier" => {
                    all += 1;
                    idle += usize::from(!access);
                    unread += usize::from(!handed.is_empty() && !handed.iter().any(|&g| loaded(b, k + 1, g)));
                    (handed, access) = (Vec::new(), false);
                }
                Op::Call(f, _) => access |= matches!(effects[*f as usize], Effect::Reads | Effect::Writes),
                Op::Store(p, _) => {
                    access |= shared(*p);
                    handed.extend(slots(*p));
                }
                Op::Load(p) => access |= shared(*p),
                Op::AtomicRmw(..) | Op::CmpXchg(..) => access = true,
                _ => {}
            }
        }
    }
    [all, unread, idle]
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
    let mut total = [0usize; 11];
    println!("program: instructions before, after; selects and joins gone, entries undefined; the pass's time; barriers");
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
        let met = [barriers(&old), barriers(&need)];
        println!("{name}: {was} {is}; {gone} {undefined}; {took:.2?}; {met:?}");
        for (t, x) in total.iter_mut().zip([1, was, is, gone, undefined].into_iter().chain(met.concat())) {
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
    let [n, was, is, gone, undefined, met @ ..] = total;
    println!(
        "{n} programs: {was} instructions before, {is} after; {gone} selects and joins gone, {undefined} entries \
         undefined; the pass took {spent:.2?} in all, at most {:.2?} ({}), the clean-up {cleaned:.2?}; \
         barriers, those of values nothing loads, those with no access since the last, before and after: {met:?}",
        worst.0, worst.1
    );
    assert!(wrong.is_empty(), "{} programs differ:\n{}", wrong.len(), wrong.join("\n"));
}
