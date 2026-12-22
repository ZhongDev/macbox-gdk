//! Mac: which node tests of a program a ray query may answer
//! (`Options::hw_rays`), and why not the others: for the log alone, so that
//! one run of a title tells which of its walks the hardware serves. The
//! translation itself decides by `lower::rays`.

use super::*;
use crate::structure::Set;

/// Why a query does not answer a node test.
pub const RAY_SITE_WHY: [&str; 7] = [
    "64 lanes",
    "in no loop",
    "in loops in each other",
    "with others in its loop",
    "with others after it",
    "in a cycle of two ways in",
    "not translated",
];
const NOT_TRANSLATED: usize = 6;

/// The node tests of a compute program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RaySites {
    /// Those a query may answer, if their nodes are read by address.
    pub served: u32,
    /// The others, by [`RAY_SITE_WHY`].
    pub not: [u32; RAY_SITE_WHY.len()],
}

impl RaySites {
    pub fn all(&self) -> u32 {
        self.served + self.not.iter().sum::<u32>()
    }
}

/// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` instructions of
/// `code`, by their first dword; now and then more than there are.
fn node_tests(code: &[u8]) -> u32 {
    let words = code.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w));
    // MIMG, opcodes 0xE6 and 0xE7 (the top bit is bit 0).
    words.filter(|w| w >> 26 == 0x3C && w & 1 == 1 && w >> 19 & 0x3F == 0x33).count() as u32
}

/// The node tests of the compute program of `container`, which translated
/// as `options` say, or did not (`translated`: false); `None` if it has none,
/// or is no compute program.
pub fn ray_sites(container: &[u8], options: Options, translated: bool) -> Option<RaySites> {
    let c = Container::parse(container).ok()?;
    let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
    let native = crate::native_programs(part.data).ok()?.into_iter().find(|p| p.stage == HwStage::Cs)?;
    let seen = node_tests(&native.code);
    if seen == 0 {
        return None;
    }
    let mut sites = RaySites::default();
    match translated.then(|| prepare(container, options).ok()).flatten() {
        Some(p) => sites_of(&p.p, native.wave64, &mut sites),
        None => sites.not[NOT_TRANSLATED] = seen,
    }
    (sites.all() != 0).then_some(sites)
}

fn sites_of(p: &ir::Program, wave64: bool, to: &mut RaySites) {
    let order = ir::reverse_postorder(&p.blocks);
    let is_test = |name: &str| matches!(name, "image_bvh_intersect_ray" | "image_bvh64_intersect_ray");
    let tests: Vec<_> = order
        .iter()
        .flat_map(|&b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .filter(|&(b, i)| is_test(p.blocks[b].insts[i].name()))
        .collect();
    if wave64 {
        to.not[0] = tests.len() as u32;
        return;
    }
    let planned: Set<_> = lower::rays::plan(p, &order).into_iter().map(|s| s.0).collect();
    let (loops, two_ways) = loops(p, &order);
    for t in &tests {
        if planned.contains(t) {
            to.served += 1;
            continue;
        }
        let around: Vec<_> = loops.iter().filter(|l| l.contains(&t.0)).collect();
        let why = match around[..] {
            _ if two_ways => 5,
            [] => 1,
            [one] if tests.iter().filter(|o| one.contains(&o.0)).count() > 1 => 3,
            [_] => 4,
            _ => 2,
        };
        to.not[why] += 1;
    }
}

/// The blocks of each loop, and whether some cycle has two ways in.
fn loops(p: &ir::Program, order: &[usize]) -> (Vec<Set<usize>>, bool) {
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let (mut loops, mut two_ways) = (Vec::new(), false);
    for &h in order {
        let preds = |b: usize| p.blocks[b].preds.iter().copied().filter(|&q| index[q] != usize::MAX);
        let mut work: Vec<usize> = preds(h).filter(|&q| index[q] >= index[h]).collect();
        if work.is_empty() {
            continue;
        }
        let mut body: Set<usize> = [h].into_iter().collect();
        while let Some(b) = work.pop() {
            if body.insert(b) {
                // Before the header: reached from outside past it.
                two_ways |= index[b] < index[h];
                work.extend(preds(b));
            }
        }
        loops.push(body);
    }
    (loops, two_ways)
}
