//! Trees that the GPU has written through another buffer over their memory.

use super::*;

/// How a tree is written through its span.
#[derive(Clone, Copy, Debug)]
enum By {
    Copy,
    Compute,
}

/// A tree's place over two wraps with a span over both, and memory to write
/// models there from.
struct Spanned {
    w: World,
    at: u64,
    span: memory::Place,
    models: [Model; 2],
    from: [SharedBuffer; 2],
    args: SharedBuffer,
    /// Memory that nothing else uses.
    traffic: SharedBuffer,
}

const TRAFFIC: usize = 32 << 20;

/// The model with its box nodes before its triangles.
fn boxes_first(m: &Model, nodes: usize) -> Model {
    let boxes = m.words.len() - 32 - nodes * 16;
    let to = |p: u32| {
        let at = (p & LEAF_POINTER) as usize >> 3;
        let new = if p & 4 != 0 { at - nodes } else { at + boxes / 16 };
        p & !(LEAF_POINTER & !7) | (new as u32) << 3
    };
    let mut words = m.words[..32].to_vec();
    words[12] = to(words[12]);
    for b in m.words[32 + nodes * 16..].chunks(32) {
        words.extend(b[..4].iter().map(|&p| if p == NONE { p } else { to(p) }));
        words.extend(&b[4..]);
    }
    words.extend(&m.words[32..32 + nodes * 16]);
    Model { words, root: to(m.root), ..m.clone() }
}

impl Spanned {
    fn new(m: &'static Metal, swap: bool) -> Spanned {
        const NODES: usize = 3000;
        let mut rng = Rng(77);
        let mut w = World::new(m, 16 << 20);
        let models = [0, 1].map(|_| {
            let of = model(&mut rng, NODES, false);
            if swap { boxes_first(&of, NODES) } else { of }
        });
        let len = models.iter().map(|m| m.words.len()).max().unwrap();
        // Over the first wrap's end.
        w.used = (1 << 16) - 4096;
        let at = w.room(len);
        let from = models.each_ref().map(|of| {
            let b = m.new_buffer((len * 4).next_multiple_of(1 << 16)).expect("a buffer");
            // SAFETY: a new shared buffer.
            unsafe { std::slice::from_raw_parts_mut(b.cpu as *mut u32, of.words.len()) }.copy_from_slice(&of.words);
            b
        });
        let span = memory::translate(at, len as u64 * 4).expect("a span");
        assert!(memory::doubled_in(at, 1) && span.left >= len * 4);
        let [args, traffic] = [1 << 16, 2 * TRAFFIC].map(|n| m.new_buffer(n).expect("a buffer"));
        Spanned { w, at, span, models, from, args, traffic }
    }

    fn ask(&self, k: usize) -> Ask {
        Ask::Bottom { dest: self.at, triangles: self.models[k].triangles }
    }

    /// Model `k`'s words at the tree's place, by the GPU through the span.
    fn put(&self, s: &mut Stream, k: usize, by: By) {
        let (from, words) = (self.from[k], self.models[k].words.len());
        match by {
            By::Copy => s.copy((from.handle, 0), (self.span.handle, self.span.offset), words as u64 * 4),
            By::Compute => {
                let two = |x: u64| [x as u32, (x >> 32) as u32];
                let args = [two(from.gpu), two(self.span.gpu), [0; 2], [0; 2], [0; 2], [0; 2]].concat();
                // SAFETY: ours; the GPU is done with what was there.
                unsafe { std::ptr::copy_nonoverlapping(args.as_ptr(), self.args.cpu as *mut u32, args.len()) };
                s.ray_kernels((self.args.handle, 0), (0, 0), &[beside(Kernel::Put, words as u32)]);
            }
        }
        s.barrier();
    }

    fn traffic(&self, s: &mut Stream, bytes: u64) {
        if bytes != 0 {
            s.copy((self.traffic.handle, 0), (self.traffic.handle, TRAFFIC as u64), bytes);
            s.barrier();
        }
    }

    /// What the last build, of this tree alone, was given: triangles whose
    /// corners are not model `k`'s, and whether there were as many as it has.
    fn wrong(&self, r: &Rays, k: usize) -> (usize, bool) {
        let s = r.state();
        let b = &s.bottoms[&self.at];
        let live = b.live.as_ref().unwrap();
        let count = r.rec_word(b.rec, std::mem::offset_of!(Rec, count));
        let n = count.min(live.most) as usize;
        let room = BatchRoom::of(1, live.most);
        let work = s.work.as_ref().unwrap().0;
        // SAFETY: shared memory that the GPU is done with.
        let (corners, leaves) = unsafe {
            (
                std::slice::from_raw_parts((work.cpu + room.corners as usize) as *const u32, n * 9),
                std::slice::from_raw_parts((r.data.cpu + live.leaves as usize) as *const u32, n),
            )
        };
        let words = &self.models[k].words;
        let same = |i: usize| {
            let p = leaves[i];
            let node = words.get(((p & LEAF_POINTER) >> 3) as usize * 16..).unwrap_or_default();
            node.len() >= 16 && (0..9).all(|c| corners[9 * i + c] == node[3 * CORNERS[(p & 3) as usize][c / 3] + c % 3])
        };
        ((0..n).filter(|&i| !same(i)).count(), count == self.models[k].triangles)
    }

    /// `rounds` builds, each right after the tree was written through the span
    /// and `between` bytes more elsewhere; those read wrong.
    fn builds(&self, r: &Rays, by: By, between: u64, rounds: usize) -> usize {
        let mut wrong = 0;
        for round in 0..rounds {
            let (old, new) = (round % 2, (round + 1) % 2);
            self.w.write(self.at, &self.models[old].words);
            self.w.build(r, &[self.ask(old)]);
            let (mut s, mut keep) = (Stream::default(), Vec::new());
            // The older tree is in the caches at the wraps' addresses.
            r.record(&mut s, &mut keep, self.w.tables(), &[self.ask(old)]);
            self.put(&mut s, new, by);
            self.traffic(&mut s, between);
            r.record(&mut s, &mut keep, self.w.tables(), &[self.ask(new)]);
            self.w.run(&mut s);
            wrong += usize::from(self.wrong(r, new) != (0, true));
            drop(keep);
            r.frame();
        }
        wrong
    }
}

impl Drop for Spanned {
    fn drop(&mut self) {
        for b in [self.from[0], self.from[1], self.args, self.traffic] {
            memory::bury(b.handle);
        }
    }
}

const ROOM: Limits = Limits { data: 32 << 20, ..SMALL };

fn with(m: &'static Metal, limits: Limits, set: impl FnOnce(&mut Rays)) -> Rays {
    let mut r = small(m, limits);
    set(&mut r);
    r
}

/// The title's builder may write through another buffer than the kernels
/// read. Without the caches pushed out all of these were the older tree. (In
/// a command buffer of its own the push held beside other work on the GPU too:
/// [`FLUSH`].)
#[test]
fn a_tree_written_through_another_buffer_is_read_as_written() {
    let Some(m) = bridge("a_tree_written_through_another_buffer_is_read_as_written") else { return };
    let r = small(m, ROOM);
    let t = Spanned::new(m, false);
    for by in [By::Copy, By::Compute] {
        let flushes = r.counts().old.flushes;
        assert_eq!(t.builds(&r, by, 0, 40), 0, "{by:?}");
        let c = r.counts();
        assert_eq!((c.old.flushes - flushes, c.bottoms_invalid), (120, 0), "{c:?}");
        // To compare with: not a rule, but what the GPU does.
        let without = with(m, ROOM, |r| r.flush = false);
        println!("{by:?}: read wrong without it {} of 40", t.builds(&without, by, 0, 40));
        assert_eq!(without.counts().old.flushes, 0);
    }
}

/// The same with as much written between that part of the tree is in memory
/// by then, box nodes or triangles first.
#[test]
fn a_tree_half_in_the_caches_is_read_as_written() {
    let Some(m) = bridge("a_tree_half_in_the_caches_is_read_as_written") else { return };
    let r = small(m, ROOM);
    let without = with(m, ROOM, |r| r.flush = false);
    for swap in [false, true] {
        let t = Spanned::new(m, swap);
        for kib in [3328, 3584, 3840, 4096, 4224] {
            assert_eq!(t.builds(&r, By::Copy, kib << 10, 8), 0, "{kib} KiB between, box nodes first: {swap}");
            println!("{kib} KiB between, box nodes first {swap}: read wrong without it {} of 8", t.builds(&without, By::Copy, kib << 10, 8));
        }
    }
    assert_eq!(r.counts().bottoms_invalid, 0);
}
