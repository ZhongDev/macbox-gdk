//! What it takes to find room for a texture when the Metal bridge holds
//! hundreds of nearly full texture heaps, with no title running.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib heap_bench -- --ignored --nocapture`
//!
//! The bridge asks its 32 MiB heaps for room from the oldest on, under one
//! lock (`alloc_private_texture`). A long run of an open-world title had 340
//! to 390 of them. Here block-compressed textures of 128 to 2048 texels a side
//! with their mips are made until that many are full; then, a round at a time,
//! twelve at random go and twelve others come, and each one made is timed. The
//! same is done with few heaps: what the times grow by is the walk along the
//! full ones, all that remembering which are full could save.
//!
//! Not modelled: other threads that make or release textures at that time
//! (the lock is free here), and the memory's cost, as nothing is submitted and
//! so none of it is ever wired.
//!
//! `MACBOX_BENCH_ROUNDS` sets the rounds (2,000).

use std::time::Instant;

use crate::metal::{Handle, Metal, TextureArgs, metal};

const HEAPS: [u64; 4] = [4, 100, 200, 370];
const HEAP: u64 = 32 << 20;
/// Textures that go and come in a round: about what a frame makes while
/// driving at the most.
const TURNOVER: usize = 12;

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) % n
    }
}

/// A texture's description and about its bytes.
fn any(rng: &mut Rng) -> (TextureArgs, u64) {
    // BC7, BC7 sRGB and BC5 with 16 bytes a block, BC1 with 8.
    let (format, block) = [(152, 16u64), (153, 16), (142, 16), (130, 8)][rng.below(4) as usize];
    let width = [128u64, 256, 256, 512, 512, 512, 1024, 1024, 1024, 2048][rng.below(10) as usize];
    let height = if rng.below(3) == 0 { width / 2 } else { width };
    let levels = u64::from(width.ilog2()) - 1;
    let bytes = (0..levels).map(|l| (width >> l).div_ceil(4).max(1) * (height >> l).div_ceil(4).max(1) * block).sum();
    // Read by shaders, viewed in other formats; private memory.
    (TextureArgs { kind: 2, format, width, height, levels, usage: 1 | 0x10, storage: 2, ..Default::default() }, bytes)
}

struct Pool {
    m: &'static Metal,
    rng: Rng,
    made: Vec<(Handle, u64)>,
    bytes: u64,
}

impl Pool {
    /// Makes one: how long that took, in us.
    fn make(&mut self) -> f64 {
        let (desc, bytes) = any(&mut self.rng);
        let since = Instant::now();
        let texture = self.m.texture(desc).expect("a texture");
        let us = since.elapsed().as_secs_f64() * 1e6;
        self.made.push((texture.handle, bytes));
        self.bytes += bytes;
        us
    }

    fn release(&mut self, at: usize) {
        let (handle, bytes) = self.made.swap_remove(at);
        self.m.release(handle);
        self.bytes -= bytes;
    }
}

fn at_share(v: &mut [f64], share: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * share).round() as usize]
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn room_among_full_heaps() {
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2000usize).max(1);
    let m = metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    let mut pool = Pool { m, rng: Rng(0x9E37_79B9_7F4A_7C15), made: Vec::new(), bytes: 0 };
    println!("{TURNOVER} textures replaced a round, {rounds} rounds: us to make one, median (quarters), mean, longest");
    let mut first = None;
    for heaps in HEAPS {
        while pool.bytes < heaps * HEAP {
            pool.make();
        }
        let mut times = Vec::new();
        for _ in 0..rounds {
            for _ in 0..TURNOVER {
                let at = pool.rng.below(pool.made.len() as u64) as usize;
                pool.release(at);
            }
            times.extend((0..TURNOVER).map(|_| pool.make()));
        }
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let [low, mid, high, most] = [0.25, 0.5, 0.75, 1.0].map(|share| at_share(&mut times, share));
        let more = mean - *first.get_or_insert(mean);
        println!(
            "  about {heaps:3} heaps, {:5} textures: {mid:6.2} ({low:.2} to {high:.2}), {mean:6.2}, {most:7.1}; \
             {more:+6.2} over few heaps, {:+.3} ms a round",
            pool.made.len(),
            more * TURNOVER as f64 / 1e3
        );
    }
    while !pool.made.is_empty() {
        pool.release(pool.made.len() - 1);
    }
}
