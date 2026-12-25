//! Tests only: reads back what [`Module::write`] writes, so that a pass can
//! be tried on programs translated before (a shader cache's), of which the
//! console code is not at hand. No reader of bitcode in general: every
//! record is taken to be one of the writer's own.

use super::{
    Attr, Bin, Block, CONSTANTS_BLOCK, Cast, Const, FUNCTION_BLOCK, Func, Global, Inst, METADATA_BLOCK, MODULE_BLOCK,
    Md, MdDef, Module, Op, Rmw, TYPE_BLOCK, Term, Ty, TypeDef, V, VALUE_SYMTAB_BLOCK,
};

struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn take(&mut self, width: usize) -> Option<u64> {
        let mut v = 0;
        for k in 0..width {
            let byte = *self.bytes.get(self.at >> 3)?;
            v |= u64::from(byte >> (self.at & 7) & 1) << k;
            self.at += 1;
        }
        Some(v)
    }
    fn vbr(&mut self, width: usize) -> Option<u64> {
        let (mut v, mut shift) = (0, 0);
        loop {
            let x = self.take(width)?;
            v |= (x & ((1 << (width - 1)) - 1)) << shift;
            if x >> (width - 1) == 0 {
                return Some(v);
            }
            shift += width - 1;
        }
    }
}

/// The records of a module: the block each is in, its code and operands.
fn records(bytes: &[u8]) -> Option<Vec<(u64, u64, Vec<u64>)>> {
    let mut b = Bits { bytes: bytes.strip_prefix(b"BC\xC0\xDE")?, at: 0 };
    let mut out = Vec::new();
    let (mut width, mut open) = (2, Vec::new());
    loop {
        match b.take(width)? {
            0 => {
                b.at = b.at.next_multiple_of(32);
                (width, _) = open.pop()?;
                if open.is_empty() {
                    return Some(out);
                }
            }
            1 => {
                let id = b.vbr(8)?;
                open.push((width, id));
                width = b.vbr(4)? as usize;
                b.at = b.at.next_multiple_of(32) + 32;
            }
            3 => {
                let (code, n) = (b.vbr(6)?, b.vbr(6)?);
                let ops = (0..n).map(|_| b.vbr(6)).collect::<Option<_>>()?;
                out.push((open.last()?.1, code, ops));
            }
            _ => return None,
        }
    }
}

fn unsigned(v: u64) -> i64 {
    if v & 1 == 0 { (v >> 1) as i64 } else { ((v >> 1) as i64).wrapping_neg() }
}

fn text(ops: &[u64]) -> String {
    ops.iter().map(|&c| c as u8 as char).collect()
}

const BINS: [Bin; 12] = [
    Bin::Add, Bin::Sub, Bin::Mul, Bin::UDiv, Bin::SDiv, Bin::URem, Bin::Shl, Bin::LShr, Bin::AShr, Bin::And, Bin::Or,
    Bin::Xor,
];
const CASTS: [Cast; 9] = [
    Cast::Trunc, Cast::ZExt, Cast::SExt, Cast::FpToUi, Cast::FpToSi, Cast::UiToFp, Cast::SiToFp, Cast::FpTrunc,
    Cast::Bitcast,
];
const RMWS: [Rmw; 10] = [
    Rmw::Xchg, Rmw::Add, Rmw::Sub, Rmw::And, Rmw::Or, Rmw::Xor, Rmw::Max, Rmw::Min, Rmw::UMax, Rmw::UMin,
];

impl Module {
    /// The module [`Module::write`] wrote as `bytes`.
    pub(crate) fn read(bytes: &[u8]) -> Option<Module> {
        let mut m = Module::default();
        let mut name = String::new();
        let mut const_ty = Ty(0);
        // Ids of values: globals, functions and constants, then the
        // instructions that have a result.
        let mut values: Vec<V> = Vec::new();
        let mut inits: Vec<u64> = Vec::new();
        let mut incoming: Vec<(u32, Vec<(u64, usize)>)> = Vec::new();
        let mut block = 0;
        for (kind, code, ops) in records(bytes)? {
            let t = |k: usize| ops.get(k).map(|&t| Ty(t as u32));
            match (kind, code) {
                (TYPE_BLOCK, 1) => {}
                (TYPE_BLOCK, 19) => name = text(&ops),
                (TYPE_BLOCK, _) => {
                    let list = |k: usize| ops[k..].iter().map(|&t| Ty(t as u32)).collect::<Vec<_>>();
                    let def = match code {
                        2 => TypeDef::Void,
                        3 => TypeDef::Float,
                        10 => TypeDef::Half,
                        7 => TypeDef::Int(ops[0] as u32),
                        8 => TypeDef::Ptr(t(0)?, ops[1] as u32),
                        11 => TypeDef::Array(ops[0] as u32, t(1)?),
                        18 => TypeDef::Struct(None, list(1)),
                        20 => TypeDef::Struct(Some(std::mem::take(&mut name)), list(1)),
                        21 => TypeDef::Func(t(1)?, list(2)),
                        _ => return None,
                    };
                    m.ty(def);
                }
                (MODULE_BLOCK, 7) => {
                    let (ty, space) = (t(0)?, ops[1] as u32 >> 2);
                    let ptr = m.type_ids.get(&TypeDef::Ptr(ty, space)).copied().map(Ty)?;
                    values.push(V::Global(m.globals.len() as u32));
                    inits.push(ops[2]);
                    m.globals.push(Global { name: String::new(), ty, ptr, space, init: None });
                }
                (MODULE_BLOCK, 8) => {
                    values.push(V::Func(m.funcs.len() as u32));
                    let attr = [None, Some(Attr::ReadNone), Some(Attr::NoUnwind), Some(Attr::ReadOnly), Some(Attr::NoDuplicate)];
                    let attr = *attr.get(ops[4] as usize)?;
                    m.funcs.push(Func { name: String::new(), ty: t(0)?, attr, body: ops[2] == 0 });
                }
                (MODULE_BLOCK, _) => {}
                (CONSTANTS_BLOCK, 1) => const_ty = t(0)?,
                (CONSTANTS_BLOCK, _) => {
                    let first = (m.globals.len() + m.funcs.len()) as u64;
                    let c = match code {
                        3 => Const::Undef,
                        4 => Const::Int(unsigned(ops[0])),
                        6 => Const::Float(ops[0] as u32),
                        7 => Const::Aggregate(ops.iter().map(|&i| (i - first) as u32).collect()),
                        _ => return None,
                    };
                    // One of a kind, but for those changed when the module
                    // was finished (`fix_user_data_size`).
                    let i = m.consts.len() as u32;
                    m.consts.push((const_ty, c.clone()));
                    m.const_ids.entry((const_ty, c)).or_insert(i);
                    values.push(V::Const(i));
                }
                (METADATA_BLOCK, 1) => m.mds.push(MdDef::Str(text(&ops))),
                (METADATA_BLOCK, 2) => m.mds.push(MdDef::Value(t(0)?, values[ops[1] as usize])),
                (METADATA_BLOCK, 3) => {
                    let of = ops.iter().map(|&o| (o != 0).then(|| Md(o as u32 - 1))).collect();
                    m.mds.push(MdDef::Node(of));
                }
                (METADATA_BLOCK, 4) => name = text(&ops),
                (METADATA_BLOCK, 10) => {
                    let of = ops.iter().map(|&o| Md(o as u32)).collect();
                    m.named.push((std::mem::take(&mut name), of));
                }
                (VALUE_SYMTAB_BLOCK, 1) => match *values.get(ops[0] as usize)? {
                    V::Global(g) => m.globals[g as usize].name = text(&ops[1..]),
                    V::Func(f) => {
                        let name = text(&ops[1..]);
                        m.func_ids.insert(name.clone(), f);
                        m.funcs[f as usize].name = name;
                    }
                    _ => return None,
                },
                (FUNCTION_BLOCK, 1) => m.blocks = vec![Block::default(); ops[0] as usize],
                (FUNCTION_BLOCK, 10 | 11) => {
                    let to = |k: usize| ops[k] as usize;
                    m.blocks[block].term = Some(match ops.len() {
                        0 => Term::Ret,
                        1 => Term::Br(to(0)),
                        _ => Term::CondBr(values[values.len() - to(2)], to(0), to(1)),
                    });
                    block += 1;
                }
                (FUNCTION_BLOCK, _) => {
                    let i = m.insts.len() as u32;
                    let v = |k: usize| ops.get(k).and_then(|&r| values.len().checked_sub(r as usize)).map(|k| values[k]);
                    let all = |k: usize| (k..ops.len()).map(v).collect::<Option<Vec<V>>>();
                    let pointee = |m: &Module, p: V| match m.types[m.type_of(p).0 as usize] {
                        TypeDef::Ptr(t, space) => Some((t, space)),
                        _ => None,
                    };
                    let known = |m: &Module, t: TypeDef| m.type_ids.get(&t).copied().map(Ty);
                    let (ty, op) = match code {
                        2 => {
                            let bin = *BINS.iter().find(|b| **b as u64 == ops[2])?;
                            let bin = if ops.len() == 4 { Bin::DivEstimate } else { bin };
                            (m.type_of(v(0)?), Op::Bin(bin, v(0)?, v(1)?))
                        }
                        3 => (t(1)?, Op::Cast(*CASTS.iter().find(|c| **c as u64 == ops[2])?, v(0)?)),
                        28 => (known(&m, TypeDef::Int(1))?, Op::Cmp(ops[2] as u8, v(0)?, v(1)?)),
                        29 => (m.type_of(v(0)?), Op::Select(v(2)?, v(0)?, v(1)?)),
                        26 => {
                            let field = match &m.types[m.type_of(v(0)?).0 as usize] {
                                TypeDef::Struct(_, fields) => *fields.get(ops[1] as usize)?,
                                TypeDef::Array(_, of) => *of,
                                _ => return None,
                            };
                            (field, Op::Extract(v(0)?, ops[1] as u32))
                        }
                        34 => {
                            let (TypeDef::Func(ret, _), V::Func(f)) = (&m.types[ops[2] as usize], v(3)?) else {
                                return None;
                            };
                            (*ret, Op::Call(f, all(4)?))
                        }
                        16 => {
                            let of = ops[1..].as_chunks::<2>().0.iter();
                            let of = of.map(|e| ((values.len() as i64 - unsigned(e[0])) as u64, e[1] as usize));
                            incoming.push((i, of.collect()));
                            (t(0)?, Op::Phi(Vec::new()))
                        }
                        43 => {
                            let (p, mut at) = (v(2)?, t(1)?);
                            for _ in 1..ops.len() - 3 {
                                let TypeDef::Array(_, of) = m.types[at.0 as usize] else { return None };
                                at = of;
                            }
                            let space = pointee(&m, p)?.1;
                            (known(&m, TypeDef::Ptr(at, space))?, Op::Gep(t(1)?, p, all(3)?))
                        }
                        19 => (known(&m, TypeDef::Ptr(t(0)?, 0))?, Op::Alloca(t(0)?, values[ops[2] as usize])),
                        20 => (t(1)?, Op::Load(v(0)?)),
                        44 => (known(&m, TypeDef::Void)?, Op::Store(v(0)?, v(1)?)),
                        38 => {
                            let op = *RMWS.iter().find(|r| **r as u64 == ops[2])?;
                            (pointee(&m, v(0)?)?.0, Op::AtomicRmw(op, v(0)?, v(1)?))
                        }
                        46 => {
                            let of = vec![m.type_of(v(1)?), known(&m, TypeDef::Int(1))?];
                            (known(&m, TypeDef::Struct(None, of))?, Op::CmpXchg(v(0)?, v(1)?, v(2)?))
                        }
                        _ => return None,
                    };
                    let into = &mut m.blocks[block];
                    if code == 16 { &mut into.phis } else { &mut into.body }.push(i);
                    if m.types[ty.0 as usize] != TypeDef::Void {
                        values.push(V::Inst(i));
                    }
                    m.insts.push(Inst { ty, op });
                }
                _ => {}
            }
        }
        for (i, of) in incoming {
            let of = of.into_iter().map(|(v, b)| (values[v as usize], b)).collect();
            m.insts[i as usize].op = Op::Phi(of);
        }
        let first = (m.globals.len() + m.funcs.len()) as u64 + 1;
        for (g, init) in m.globals.iter_mut().zip(inits) {
            g.init = (init != 0).then(|| (init - first) as u32);
        }
        Some(m)
    }
}
