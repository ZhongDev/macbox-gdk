//! Old register values that nothing reads ([`super::NEED`]).
//!
//! The lowering writes a console register in the lanes EXEC names and keeps
//! it in the others: `select(exec, new, old)`. What reads the result mostly
//! does so under the same condition (the next guarded write, a branch on
//! it), and then `old` is read by nothing, but still has to be kept: a
//! register of the host for as long as the select may ask for it. This pass
//! finds, for every value, conditions that hold wherever something comes of
//! it, and where those settle a select gives its operand; where they rule an
//! edge into a join out, the join's value from there is undefined.
//!
//! What is read "for good": the operands of an instruction with an effect,
//! branch conditions, and what those are made of. From there the conditions
//! go backwards:
//!
//! - a read in block `b` holds the conditions of the branches that lead
//!   there alone (`way`), and those of the reader;
//! - a select reads its first operand under its condition as well, its
//!   second under the opposite;
//! - a join reads each value under the conditions of its edge. Of its own
//!   it hands on those decided before every round of a loop it is in: the
//!   others may be of the round before;
//! - arithmetic hands its own on. Anything that reads memory, or could trap
//!   or fault for other operands (an address, a divisor), reads them
//!   whatever comes of its result, where it runs;
//! - wave operations over the lanes that run them do so too: a lane's
//!   value may be read for another's result;
//! - what may look at a lane that is not there (differences between the
//!   pixels of a quad, samples that take theirs, a chosen lane's value)
//!   reads its operands under no condition at all: a neighbour may have gone
//!   another way, or be a helper lane, and its register is read all the
//!   same, with what the lane put there when it still ran the same blocks.
//!
//! A value's conditions are those common to all its reads, to a fixpoint.
//! That is enough: take any run of the program. A value something comes of
//! has the value it had before, by the order they are made in: its operands
//! that are used have, and where a select or join was settled, the
//! conditions say that the other operand was not the one taken. The
//! conditions themselves are never made again, so every branch, and with it
//! the lanes that run each block, stays as it was.
//!
//! A condition stays whole also where part of it is known, or of no
//! consequence. What reads memory for that part reads what it did (`kept`),
//! though nothing comes of it.
//!
//! Mac: the idea is itar3's (WinMac, PR 609), written anew.

use std::rc::Rc;

use super::{Bin, Cast, Effect, Module, Op, Term, TypeDef, V, for_each_operand, opposite, pred, resolve};
use crate::structure::{Map, Set};

/// A condition: a node of [`Conditions`], and in bit 0 whether it is meant
/// the other way round.
type Lit = u32;
const YES: Lit = 0;
const NO: Lit = 1;

/// How many conditions an `all` is flattened to, how deep a condition is
/// looked into, and how many steps one question may take: past them it is
/// taken as it stands, or as not known.
const MOST: usize = 40;
const DEPTH: u32 = 8;
const STEPS: u32 = 600;
/// Rounds to the fixpoint before the pass gives up and changes nothing.
const ROUNDS: u32 = 64;
/// How often the pass runs over a module: a select gone may be what read
/// another's result under no condition.
const TIMES: u32 = 3;

#[derive(Clone, PartialEq, Eq, Hash)]
enum Node {
    Yes,
    /// A bit nothing is known about (a comparison, a join, a loaded bit).
    Bit(V),
    All(Rc<[Lit]>),
    Differ(Lit, Lit),
    Choose(Lit, Lit, Lit),
}

/// Tests: ways to get it wrong, which the random programs must find.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Broken {
    No,
    /// A value's conditions are its first reader's.
    FirstReader,
    /// A join hands on conditions of the round before.
    LastRound,
    /// Reads of memory and wave operations hand their conditions on.
    Reads,
    /// Operations that may look at lanes that are elsewhere read under
    /// their block's conditions.
    OtherLanes,
    /// A divisor is read under the quotient's conditions.
    Divisor,
    /// An edge through an empty block is taken for the other one.
    EmptyBlock,
    /// A select's operands are read under each other's condition.
    Sides,
    /// What only a kept condition reads is taken for gone.
    Kept,
}

#[cfg(test)]
thread_local! {
    pub(super) static BROKEN: std::cell::Cell<Broken> = const { std::cell::Cell::new(Broken::No) };
}

macro_rules! broken {
    ($how:ident) => {{
        #[cfg(test)]
        let b = BROKEN.get() == Broken::$how;
        #[cfg(not(test))]
        let b = false;
        b
    }};
}

/// How an instruction reads its operands.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reads {
    /// Bit logic: whoever reads it reads what it is made of.
    Logic,
    Select,
    /// Under the conditions of its result.
    Through,
    /// The first operand so, the second wherever it runs.
    Divide,
    /// Wherever it runs.
    Here,
    /// Under no condition: also the registers of lanes elsewhere.
    OtherLanes,
}

/// The conditions of a module, each one node.
struct Conditions {
    nodes: Vec<Node>,
    ids: Map<Node, u32>,
    /// Per node: the place it is known from, by the block's number in the
    /// walk of the dominator tree and the place in the block.
    place: Vec<(u32, u32)>,
    /// Per instruction with an i1 result: what it is.
    of: Vec<Lit>,
}

impl Conditions {
    fn node(&mut self, n: Node, place: (u32, u32)) -> Lit {
        if let Some(&i) = self.ids.get(&n) {
            return i << 1;
        }
        let i = self.nodes.len() as u32;
        self.nodes.push(n.clone());
        self.place.push(place);
        self.ids.insert(n, i);
        i << 1
    }

    fn at(&self, l: Lit) -> &Node {
        &self.nodes[(l >> 1) as usize]
    }

    fn placed(&self, l: Lit) -> (u32, u32) {
        self.place[(l >> 1) as usize]
    }

    /// Everything that holds when `l` does.
    fn terms(&self, l: Lit) -> Rc<[Lit]> {
        match self.at(l) {
            Node::All(n) if l & 1 == 0 => n.clone(),
            Node::Yes => Rc::new([]),
            _ => Rc::new([l]),
        }
    }

    fn all(&mut self, lits: &[Lit]) -> Lit {
        let mut left = lits.to_vec();
        let mut t: Vec<Lit> = Vec::new();
        loop {
            while let Some(l) = left.pop() {
                if l == YES || t.contains(&l) {
                    continue;
                }
                if l == NO || t.contains(&(l ^ 1)) {
                    return NO;
                }
                match self.at(l) {
                    Node::All(n) if l & 1 == 0 && t.len() + n.len() <= MOST => left.extend(n.iter()),
                    _ => t.push(l),
                }
            }
            // `not all(n)` beside some of `n`: not all of the others.
            let found = t.iter().enumerate().find_map(|(k, &l)| match self.at(l) {
                Node::All(n) if l & 1 != 0 => {
                    if n.iter().any(|x| t.contains(&(x ^ 1))) {
                        return Some((k, None));
                    }
                    let rest: Vec<Lit> = n.iter().copied().filter(|x| !t.contains(x)).collect();
                    (rest.len() < n.len()).then_some((k, Some(rest)))
                }
                _ => None,
            });
            match found {
                None => break,
                Some((k, rest)) => {
                    t.remove(k);
                    if let Some(rest) = rest {
                        left.push(self.all(&rest) ^ 1);
                    }
                }
            }
        }
        match t[..] {
            [] => YES,
            [l] => l,
            _ => {
                t.sort_unstable();
                let place = t.iter().map(|&l| self.placed(l)).max().unwrap_or_default();
                self.node(Node::All(t.into()), place)
            }
        }
    }

    fn differ(&mut self, a: Lit, b: Lit) -> Lit {
        for (k, c) in [(a, b), (b, a)] {
            if k <= NO {
                return c ^ 1 ^ k;
            }
        }
        if a >> 1 == b >> 1 {
            return if a == b { NO } else { YES };
        }
        let (x, y) = ((a & !1).min(b & !1), (a & !1).max(b & !1));
        let place = self.placed(x).max(self.placed(y));
        self.node(Node::Differ(x, y), place) ^ ((a ^ b) & 1)
    }

    /// `p ? x : y`.
    fn choose(&mut self, p: Lit, x: Lit, y: Lit) -> Lit {
        if p <= NO {
            return if p == YES { x } else { y };
        }
        if p & 1 != 0 {
            return self.choose(p ^ 1, y, x);
        }
        let known = |l: Lit, holds: bool| match l ^ p {
            0 => Lit::from(!holds),
            1 => Lit::from(holds),
            _ => l,
        };
        let (x, y) = (known(x, true), known(y, false));
        if x == y {
            return x;
        }
        match (x, y) {
            (NO, _) => self.all(&[p ^ 1, y]),
            (YES, _) => self.all(&[p ^ 1, y ^ 1]) ^ 1,
            (_, NO) => self.all(&[p, x]),
            (_, YES) => self.all(&[p, x ^ 1]) ^ 1,
            _ if x == y ^ 1 => self.differ(p, y),
            _ => {
                let not = x & 1;
                let place = [p, x, y].map(|l| self.placed(l)).into_iter().max().unwrap_or_default();
                self.node(Node::Choose(p, x ^ not, y ^ not), place) ^ not
            }
        }
    }
}

struct Pass<'a> {
    m: &'a Module,
    /// The reached blocks, each after those that dominate it.
    order: Vec<usize>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    /// Per block: its number before and after its part of the tree
    /// (`u32::MAX`: not reached), and per number the block.
    pre: Vec<u32>,
    post: Vec<u32>,
    block_of: Vec<usize>,
    /// Per instruction: its block and place (joins 0, the body from 1).
    place: Vec<(u32, u32)>,
    reads: Vec<Reads>,
    effect: Vec<bool>,
    c: Conditions,
    /// Per block: the conditions its one way in adds to those of the
    /// blocks above it; and per condition the blocks that add it.
    added: Vec<Vec<Lit>>,
    adds: Map<Lit, Vec<usize>>,
    /// [`Pass::left`] without other conditions, by condition and block.
    left_at: Map<(Lit, usize), Lit>,
    /// [`Pass::way`] of the edges into joins.
    edges: Map<(usize, usize), Rc<[Lit]>>,
    steps: u32,
    /// Per instruction: the conditions under which something comes of it
    /// (`None`: nothing does).
    need: Vec<Option<Rc<[Lit]>>>,
    /// Per instruction: it stays, as part of a condition that is not made
    /// again without it, whether or not something comes of it.
    kept: Vec<bool>,
    changed: bool,
}

/// How a call of the `dx.op` function `name` with operation `op` reads.
fn call_reads(name: &str, op: Option<i64>, effect: Effect) -> Reads {
    let name = name.strip_prefix("dx.op.").unwrap_or(name);
    if effect == Effect::Lanes {
        let elsewhere = name.starts_with("quad") || name.contains("LaneAt");
        return if elsewhere { Reads::OtherLanes } else { Reads::Here };
    }
    // Samples that take their level from the quad's coordinates, and the
    // differences themselves (`unary` 83 to 86).
    if ["sample.", "sampleBias.", "sampleCmp.", "sampleCmpBias.", "calculateLOD."].iter().any(|n| name.starts_with(n)) {
        return Reads::OtherLanes;
    }
    let arithmetic = [
        "unary.", "binary.", "tertiary.", "quaternary.", "unaryBits.", "dot2.", "dot3.", "dot4.", "dot4AddPacked.",
        "legacyF16ToF32", "legacyF32ToF16",
    ];
    if effect == Effect::Pure && arithmetic.iter().any(|n| name.starts_with(n)) {
        return match op {
            Some(83..=86) => Reads::OtherLanes,
            Some(_) => Reads::Through,
            None => Reads::Here,
        };
    }
    Reads::Here
}

impl<'a> Pass<'a> {
    fn new(m: &'a Module) -> Self {
        let n = m.blocks.len();
        let tree = m.dominator_tree();
        let mut idom = vec![0; n];
        let (mut pre, mut post) = (vec![u32::MAX; n], vec![u32::MAX; n]);
        let mut block_of = Vec::with_capacity(tree.order.len());
        let mut stack = vec![(0usize, false)];
        while let Some((b, done)) = stack.pop() {
            if done {
                post[b] = block_of.len() as u32;
                continue;
            }
            pre[b] = block_of.len() as u32;
            block_of.push(b);
            stack.push((b, true));
            for &c in tree.children[b].iter().rev() {
                idom[c] = b;
                stack.push((c, false));
            }
        }
        let effects = m.effects();
        let mut p = Pass {
            m,
            order: tree.order,
            preds: tree.preds,
            idom,
            pre,
            post,
            block_of,
            place: vec![(u32::MAX, 0); m.insts.len()],
            reads: vec![Reads::Here; m.insts.len()],
            effect: vec![false; m.insts.len()],
            c: Conditions {
                nodes: Vec::new(),
                ids: Map::default(),
                place: Vec::new(),
                of: vec![Lit::MAX; m.insts.len()],
            },
            added: vec![Vec::new(); n],
            adds: Map::default(),
            left_at: Map::default(),
            edges: Map::default(),
            steps: 0,
            need: vec![None; m.insts.len()],
            kept: vec![false; m.insts.len()],
            changed: false,
        };
        p.c.node(Node::Yes, (0, 0));
        p.conditions(&effects);
        for b in p.order.clone() {
            if let [from] = p.preds[b][..]
                && b != 0
            {
                let way = p.way(from, b);
                for &l in &way {
                    p.adds.entry(l).or_default().push(b);
                }
                p.added[b] = way;
            }
        }
        p
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        self.pre[a] <= self.pre[b] && self.post[b] <= self.post[a]
    }

    /// Where each instruction is, how it reads, and what each bit is.
    fn conditions(&mut self, effects: &[Effect]) {
        let m = self.m;
        let mut compares: Map<(u8, V, V), Vec<u32>> = Map::default();
        let is_bit = |i: u32| matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1));
        for b in self.order.clone() {
            let blk = &m.blocks[b];
            let joins = blk.phis.iter().map(|&i| (i, 0));
            for (i, at) in joins.chain(blk.body.iter().enumerate().map(|(k, &i)| (i, k as u32 + 1))) {
                let here = (self.pre[b], at);
                self.place[i as usize] = (b as u32, at);
                self.effect[i as usize] = m.has_effect(effects, i);
                let op = &m.insts[i as usize].op;
                let int = |v: V| m.int_bits(m.type_of(v)).is_some();
                self.reads[i as usize] = match op {
                    Op::Select(..) => Reads::Select,
                    Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, a, _) if int(*a) => Reads::Divide,
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) => Reads::Through,
                    Op::Call(f, args) => {
                        let op = args.first().and_then(|&a| m.int_value(a));
                        call_reads(&m.funcs[*f as usize].name, op, effects[*f as usize])
                    }
                    _ => Reads::Here,
                };
                if !is_bit(i) {
                    continue;
                }
                let bit = |s: &mut Self| s.c.node(Node::Bit(V::Inst(i)), here);
                let l = match *op {
                    Op::Bin(op @ (Bin::And | Bin::Or | Bin::Xor), x, y) => {
                        self.reads[i as usize] = Reads::Logic;
                        let (x, y) = (self.lit(x), self.lit(y));
                        match op {
                            Bin::And => self.c.all(&[x, y]),
                            Bin::Or => self.c.all(&[x ^ 1, y ^ 1]) ^ 1,
                            _ => self.c.differ(x, y),
                        }
                    }
                    Op::Select(p, x, y) => {
                        self.reads[i as usize] = Reads::Logic;
                        let [p, x, y] = [p, x, y].map(|v| self.lit(v));
                        self.c.choose(p, x, y)
                    }
                    // The same comparison again, or its opposite.
                    Op::Cmp(p, x, y) => {
                        let above = |s: &Self, p: u8| {
                            let same = compares.get(&(p, x, y))?;
                            same.iter().copied().find(|&j| s.dominates(s.place[j as usize].0 as usize, b))
                        };
                        let known_pred = p <= pred::TRUE || (pred::EQ..=pred::SLE).contains(&p);
                        if let Some(j) = above(self, p) {
                            self.c.of[j as usize]
                        } else if known_pred && let Some(j) = above(self, opposite(p)) {
                            self.c.of[j as usize] ^ 1
                        } else {
                            compares.entry((p, x, y)).or_default().push(i);
                            bit(self)
                        }
                    }
                    _ => bit(self),
                };
                self.c.of[i as usize] = l;
            }
        }
    }

    /// The condition the i1 `v` is.
    fn lit(&mut self, v: V) -> Lit {
        match (v, self.m.int_k(v)) {
            (_, Some((_, k))) => Lit::from(k & 1 == 0),
            (V::Inst(i), _) if self.c.of[i as usize] != Lit::MAX => self.c.of[i as usize],
            // An undefined bit: some bit.
            _ => self.c.node(Node::Bit(v), (0, 0)),
        }
    }

    /// Whether the branches that lead to `b` alone say `l`.
    fn holds(&self, l: Lit, b: usize) -> bool {
        self.adds.get(&l).is_some_and(|at| at.iter().any(|&a| self.dominates(a, b)))
    }

    /// The conditions the edge from `from` to `b` adds to those of `from`.
    fn way(&mut self, from: usize, b: usize) -> Vec<Lit> {
        let Some(Term::CondBr(c, t, f)) = self.m.blocks[from].term else {
            return Vec::new();
        };
        if t == f {
            return Vec::new();
        }
        let l = self.lit(c) ^ Lit::from(t != b);
        let left = self.left(l, from, &[]);
        if l <= NO || left <= NO {
            return Vec::new();
        }
        let mut way: Vec<Lit> = Vec::new();
        for x in self.c.terms(l).iter().copied().chain([l]).chain(self.c.terms(left).iter().copied()).chain([left]) {
            if !way.contains(&x) && !self.holds(x, from) {
                way.push(x);
            }
        }
        way
    }

    /// What `l` is in block `b` where the conditions `also` hold too, if
    /// they say.
    fn known(&mut self, l: Lit, b: usize, also: &[Lit]) -> Option<bool> {
        self.steps = STEPS;
        self.known_to(l, b, also, DEPTH)
    }

    fn known_to(&mut self, l: Lit, b: usize, also: &[Lit], depth: u32) -> Option<bool> {
        if l <= NO {
            return Some(l == YES);
        }
        if also.contains(&l) || self.holds(l, b) {
            return Some(true);
        }
        if also.contains(&(l ^ 1)) || self.holds(l ^ 1, b) {
            return Some(false);
        }
        if depth == 0 || self.steps == 0 {
            return None;
        }
        self.steps -= 1;
        let depth = depth - 1;
        let r = match self.c.at(l).clone() {
            Node::Yes | Node::Bit(_) => None,
            Node::All(n) => {
                let mut r = Some(true);
                for &t in n.iter() {
                    match self.known_to(t, b, also, depth) {
                        Some(true) => {}
                        Some(false) => {
                            r = Some(false);
                            break;
                        }
                        None => r = None,
                    }
                }
                r
            }
            Node::Differ(x, y) => {
                let x = self.known_to(x, b, also, depth)?;
                Some(x != self.known_to(y, b, also, depth)?)
            }
            Node::Choose(p, x, y) => match self.known_to(p, b, also, depth) {
                Some(p) => self.known_to(if p { x } else { y }, b, also, depth),
                None => {
                    let x = self.known_to(x, b, also, depth)?;
                    (self.known_to(y, b, also, depth)? == x).then_some(x)
                }
            },
        };
        r.map(|r| r == (l & 1 == 0))
    }

    /// `l` without what is known in block `b` where `also` holds.
    fn left(&mut self, l: Lit, b: usize, also: &[Lit]) -> Lit {
        self.steps = STEPS;
        if !also.is_empty() {
            return self.left_to(l, b, also, DEPTH);
        }
        if let Some(&r) = self.left_at.get(&(l, b)) {
            return r;
        }
        let r = self.left_to(l, b, also, DEPTH);
        self.left_at.insert((l, b), r);
        r
    }

    fn left_to(&mut self, l: Lit, b: usize, also: &[Lit], depth: u32) -> Lit {
        if let Some(k) = self.known_to(l, b, also, 1) {
            return Lit::from(!k);
        }
        if depth == 0 || self.steps == 0 {
            return l;
        }
        let depth = depth - 1;
        let r = match self.c.at(l).clone() {
            Node::Yes | Node::Bit(_) => return l,
            Node::All(n) => {
                let mut rest = Vec::with_capacity(n.len());
                for &t in n.iter() {
                    match self.left_to(t, b, also, depth) {
                        NO => return NO ^ (l & 1),
                        YES => {}
                        t => rest.push(t),
                    }
                }
                if rest[..] == n[..] { l & !1 } else { self.c.all(&rest) }
            }
            Node::Differ(x, y) => {
                let (x, y) = (self.left_to(x, b, also, depth), self.left_to(y, b, also, depth));
                self.c.differ(x, y)
            }
            Node::Choose(p, x, y) => {
                let [p, x, y] = [p, x, y].map(|l| self.left_to(l, b, also, depth));
                self.c.choose(p, x, y)
            }
        };
        r ^ (l & 1)
    }

    /// The i1 `v` stays, with all it is made of, whatever is known of it:
    /// what reads memory for it still does.
    fn keep(&mut self, v: V) {
        if let V::Inst(i) = v
            && !self.kept[i as usize]
        {
            self.kept[i as usize] = true;
            self.changed = true;
        }
    }

    /// `v` is read in block `b` where `also` holds.
    fn read(&mut self, v: V, b: usize, also: &mut Vec<Lit>) {
        let V::Inst(i) = v else { return };
        let l = self.c.of[i as usize];
        if l == Lit::MAX {
            self.read_value(i, b, also);
        } else {
            self.keep(v);
            let l = self.left(l, b, also);
            self.read_bit(l, b, also);
        }
    }

    /// The bits the condition `l` is made of are read.
    fn read_bit(&mut self, l: Lit, b: usize, also: &mut Vec<Lit>) {
        self.steps = STEPS;
        self.read_bit_to(l, b, also, DEPTH);
    }

    fn read_bit_to(&mut self, l: Lit, b: usize, also: &mut Vec<Lit>, depth: u32) {
        if depth == 0 || self.steps == 0 {
            // Each once, with no more conditions than these.
            for v in self.bits(l) {
                self.read_value(v, b, also);
            }
            return;
        }
        self.steps -= 1;
        let depth = depth - 1;
        match self.c.at(l).clone() {
            Node::Yes => {}
            Node::Bit(V::Inst(i)) => self.read_value(i, b, also),
            Node::Bit(_) => {}
            Node::All(n) => n.iter().for_each(|&t| self.read_bit_to(t, b, also, depth)),
            Node::Differ(x, y) => [x, y].into_iter().for_each(|t| self.read_bit_to(t, b, also, depth)),
            Node::Choose(p, x, y) => {
                self.read_bit_to(p, b, also, depth);
                for (v, p) in [(x, p), (y, p ^ 1)] {
                    let n = also.len();
                    also.extend(self.c.terms(p).iter());
                    also.push(p);
                    self.read_bit_to(v, b, also, depth);
                    also.truncate(n);
                }
            }
        }
    }

    /// The bits `l` is made of.
    fn bits(&self, l: Lit) -> Vec<u32> {
        let (mut seen, mut work, mut bits) = (Set::default(), vec![l], Vec::new());
        while let Some(l) = work.pop() {
            let mut to = |x: Lit| {
                if seen.insert(x >> 1) {
                    work.push(x);
                }
            };
            match self.c.at(l) {
                Node::Bit(V::Inst(i)) => bits.push(*i),
                Node::Yes | Node::Bit(_) => {}
                Node::All(n) => n.iter().for_each(|&x| to(x)),
                &Node::Differ(x, y) => [x, y].into_iter().for_each(to),
                &Node::Choose(p, x, y) => [p, x, y].into_iter().for_each(to),
            }
        }
        bits
    }

    /// `v` is read whatever holds, in lanes elsewhere too. They have it from
    /// the block it was made in: what it is made of is read there, as ever.
    /// But a cast is the register it is of, which they may have where they
    /// never came to the cast.
    fn read_always(&mut self, v: V) {
        let V::Inst(i) = v else { return };
        let l = self.c.of[i as usize];
        if l != Lit::MAX {
            self.keep(v);
        }
        for i in if l == Lit::MAX { vec![i] } else { self.bits(l) } {
            if self.need[i as usize].as_ref().is_none_or(|n| !n.is_empty()) {
                self.need[i as usize] = Some(Rc::new([]));
                self.changed = true;
            }
        }
        if let Op::Cast(Cast::Bitcast, x) = self.m.insts[i as usize].op {
            self.read_always(x);
        }
    }

    fn read_value(&mut self, i: u32, b: usize, also: &[Lit]) {
        // Conditions that hold wherever `i` is made say nothing more.
        let made = self.place[i as usize].0 as usize;
        let need = match self.need[i as usize].clone() {
            None => {
                let mut need = Vec::new();
                if self.dominates(made, b) {
                    let mut at = b;
                    while at != made {
                        need.extend(&self.added[at]);
                        at = self.idom[at];
                    }
                }
                for &l in also {
                    if !need.contains(&l) && !self.holds(l, made) {
                        need.push(l);
                    }
                }
                need
            }
            Some(old) => {
                if old.is_empty() || broken!(FirstReader) {
                    return;
                }
                let kept: Vec<Lit> = old.iter().copied().filter(|&l| self.known(l, b, also) == Some(true)).collect();
                if kept.len() == old.len() {
                    return;
                }
                kept
            }
        };
        self.need[i as usize] = Some(need.into());
        self.changed = true;
    }

    /// Of the conditions `need` of a join of block `b`, those decided
    /// before any edge into it: one made in `b` or behind it is of the
    /// round before.
    fn above(&self, need: &[Lit], b: usize) -> Vec<Lit> {
        let decided = |l: Lit| {
            let at = self.block_of[self.c.placed(l).0 as usize];
            at != b && self.dominates(at, b)
        };
        need.iter().copied().filter(|&l| decided(l) || broken!(LastRound)).collect()
    }

    /// The conditions of the edge into `b` a join's entry named `from` is
    /// for. None where another edge has no entry of its own: a block that
    /// only branches on may leave it to the block before it (`Module::write`
    /// leaves such blocks out), and then the entry is for both.
    fn edge(&mut self, from: usize, b: usize, incoming: &[(V, usize)]) -> Rc<[Lit]> {
        let named = |p: usize| p == from || incoming.iter().any(|e| e.1 == p);
        if !self.preds[b].contains(&from) || !self.preds[b].iter().all(|&p| named(p) || broken!(EmptyBlock)) {
            return Rc::new([]);
        }
        if let Some(w) = self.edges.get(&(from, b)) {
            return w.clone();
        }
        let w: Rc<[Lit]> = self.way(from, b).into();
        self.edges.insert((from, b), w.clone());
        w
    }

    /// To the fixpoint; `false`: not in [`ROUNDS`].
    fn run(&mut self) -> bool {
        let m = self.m;
        let mut also: Vec<Lit> = Vec::new();
        for _ in 0..ROUNDS {
            self.changed = false;
            for b in self.order.clone().into_iter().rev() {
                also.clear();
                if let Some(Term::CondBr(c, ..)) = m.blocks[b].term {
                    self.read(c, b, &mut also);
                }
                for &i in m.blocks[b].body.iter().rev() {
                    let reads = self.reads[i as usize];
                    let op = &m.insts[i as usize].op;
                    let kept = self.kept[i as usize] && !broken!(Kept);
                    let need = match &self.need[i as usize] {
                        _ if self.effect[i as usize] => Rc::new([]),
                        Some(n) if reads != Reads::Logic => n.clone(),
                        // Only its reads must be what they were.
                        _ if kept => match (reads, op) {
                            (Reads::Logic | Reads::Select | Reads::Through, op) => {
                                for_each_operand(op, |v| self.keep(v));
                                continue;
                            }
                            (Reads::Divide, &Op::Bin(_, x, y)) => {
                                self.keep(x);
                                also.clear();
                                self.read(y, b, &mut also);
                                continue;
                            }
                            _ => Rc::new([]),
                        },
                        _ => continue,
                    };
                    also.clear();
                    if reads == Reads::OtherLanes && !broken!(OtherLanes) {
                        for_each_operand(op, |v| self.read_always(v));
                        continue;
                    }
                    match (reads, op) {
                        (Reads::Select, &Op::Select(p, t, f)) => {
                            also.extend(need.iter());
                            let c = self.lit(p);
                            let left = self.left(c, b, &also);
                            if left <= NO {
                                self.read(if left == YES { t } else { f }, b, &mut also);
                                continue;
                            }
                            self.keep(p);
                            self.read_bit(left, b, &mut also);
                            for (v, not) in [(t, 0), (f, 1)] {
                                let not = not ^ Lit::from(broken!(Sides));
                                also.truncate(need.len());
                                for l in [left ^ not, c ^ not] {
                                    also.extend(self.c.terms(l).iter());
                                    also.push(l);
                                }
                                self.read(v, b, &mut also);
                            }
                        }
                        (Reads::Divide, &Op::Bin(_, x, y)) => {
                            also.extend(need.iter());
                            self.read(x, b, &mut also);
                            if !broken!(Divisor) {
                                also.clear();
                            }
                            self.read(y, b, &mut also);
                        }
                        (reads, op) => {
                            if reads == Reads::Through || broken!(Reads) {
                                also.extend(need.iter());
                            }
                            for_each_operand(op, |v| self.read(v, b, &mut also));
                        }
                    }
                }
                for &i in &m.blocks[b].phis {
                    let Op::Phi(incoming) = &m.insts[i as usize].op else { continue };
                    let Some(need) = self.need[i as usize].clone() else {
                        if self.kept[i as usize] {
                            incoming.iter().for_each(|e| self.keep(e.0));
                        }
                        continue;
                    };
                    let need = self.above(&need, b);
                    for &(v, from) in incoming {
                        let Some(way) = self.taken(from, b, &need, incoming) else { continue };
                        also.clear();
                        also.extend(way.iter());
                        also.extend(&need);
                        self.read(v, from, &mut also);
                    }
                }
            }
            if !self.changed {
                return true;
            }
        }
        false
    }

    /// The conditions of the edge from `from` to `b`, unless `need` rules it
    /// out (or nothing reaches it).
    fn taken(&mut self, from: usize, b: usize, need: &[Lit], incoming: &[(V, usize)]) -> Option<Rc<[Lit]>> {
        if self.pre[from] == u32::MAX {
            return None;
        }
        let way = self.edge(from, b, incoming);
        let out = need.iter().any(|&l| self.known(l, from, &way) == Some(false));
        (!out).then_some(way)
    }

    /// What the conditions settle: selects and joins that are one of their
    /// operands, and the entries of joins nothing takes.
    fn settled(&mut self) -> (Vec<Option<V>>, Vec<(u32, usize)>) {
        let m = self.m;
        let mut repl = vec![None; m.insts.len()];
        let mut out = Vec::new();
        for b in self.order.clone() {
            for &i in &m.blocks[b].phis {
                let (Some(need), Op::Phi(incoming)) = (self.need[i as usize].clone(), &m.insts[i as usize].op) else {
                    continue;
                };
                let need = self.above(&need, b);
                let mut values: Vec<V> = Vec::new();
                let gone = out.len();
                for (k, &(v, from)) in incoming.iter().enumerate() {
                    if self.pre[from] == u32::MAX {
                        continue;
                    }
                    if self.taken(from, b, &need, incoming).is_none() {
                        out.push((i, k));
                    } else if v != V::Inst(i) && !values.contains(&v) {
                        values.push(v);
                    }
                }
                // One value left, made before the join: that one.
                if let [v] = values[..]
                    && out.len() > gone
                    && match v {
                        V::Inst(j) => {
                            let at = self.place[j as usize].0 as usize;
                            at != b && self.dominates(at, b)
                        }
                        _ => true,
                    }
                {
                    repl[i as usize] = Some(v);
                    out.truncate(gone);
                }
            }
            for &i in &m.blocks[b].body {
                if self.reads[i as usize] == Reads::Select
                    && let Some(need) = self.need[i as usize].clone()
                    && let Op::Select(c, t, f) = m.insts[i as usize].op
                {
                    let c = self.lit(c);
                    match self.left(c, b, &need) {
                        YES => repl[i as usize] = Some(t),
                        NO => repl[i as usize] = Some(f),
                        _ => {}
                    }
                }
            }
        }
        (repl, out)
    }
}

impl Module {
    /// [`super::NEED`]: selects and joins whose other values nothing reads
    /// give the one that is read. Returns how many did, and how many
    /// entries of joins became undefined.
    pub(super) fn drop_unneeded(&mut self) -> (usize, usize) {
        let mut done = (0, 0);
        if self.blocks.is_empty() {
            return done;
        }
        for _ in 0..TIMES {
            let mut pass = Pass::new(self);
            if !pass.run() {
                break;
            }
            let (repl, out) = pass.settled();
            let gone = repl.iter().flatten().count();
            // An entry already undefined is no change.
            let mut entries = 0;
            for (i, k) in out {
                let ty = self.insts[i as usize].ty;
                let undefined = self.undef(ty);
                if let Op::Phi(incoming) = &mut self.insts[i as usize].op
                    && incoming[k].0 != undefined
                {
                    incoming[k].0 = undefined;
                    entries += 1;
                }
            }
            done = (done.0 + gone, done.1 + entries);
            if gone != 0 {
                self.replace(&repl);
            }
            if gone + entries == 0 {
                break;
            }
        }
        done
    }

    /// Everything that read a replaced value reads its replacement, and the
    /// replaced instructions leave their blocks.
    fn replace(&mut self, repl: &[Option<V>]) {
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for blk in blocks {
            blk.phis.retain(|&i| repl[i as usize].is_none());
            blk.body.retain(|&i| repl[i as usize].is_none());
            for &i in blk.phis.iter().chain(&blk.body) {
                super::map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                *c = resolve(repl, *c);
            }
        }
    }
}

#[cfg(test)]
mod cached;
#[cfg(test)]
mod tests;
