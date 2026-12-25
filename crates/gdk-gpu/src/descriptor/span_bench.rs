//! What a heap sync costs when some of its views lie over two wraps, whose
//! span is a buffer of its own, with those spans kept in the thread's address
//! cache (as before) and without ([`WrapCacheGuard`]).
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib span_bench -- --ignored --nocapture`
//!
//! A heap of 32,768 slots, about as many as a busy frame changes, is written
//! with constant buffer views of 256 bytes to 16 KiB in 64 MiB of title memory
//! wrapped 64 KiB at a time, and mirrored whole, on one thread and on as many
//! as a title's sync takes. A share of the views crosses from one wrap to the
//! next. "In order" are views that follow each other in memory, as a frame's
//! constants do; "scattered" ones lie anywhere, so the cache seldom helps.
//!
//! Not modelled: textures and placed views (they cost the same either way),
//! and other threads that wrap memory or record meanwhile and so hold the
//! same locks. A title's share of crossing views is not known; its log only
//! says how many such spans are alive (some hundred).
//!
//! Every round runs both ways, the first one in turn; a figure is the median
//! over the rounds and, for the difference, over the rounds' own differences
//! with the quarters around it. `MACBOX_BENCH_ROUNDS` sets the rounds (200).
//!
//! [`WrapCacheGuard`]: crate::metal::memory::WrapCacheGuard

use std::sync::atomic::Ordering;
use std::time::Instant;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

use super::metal::MetalHeap;
use super::{VIEW_TAG, View, inline};
use crate::metal::memory::{KEEP_OWN_SPANS, unwrap, wrap};

const SLOTS: u32 = 32768;
const STEP: usize = 32;
const PAGE: u64 = 64 << 10;
const PAGES: u64 = 1024;

fn title_memory(len: usize) -> u64 {
    // SAFETY: a plain allocation of fresh pages.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!at.is_null(), "no {len} bytes");
    at as u64
}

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

/// The records of a heap of views in the memory at `base`, `crossing` in a
/// thousand of them over two wraps.
fn records(base: u64, crossing: u64, scattered: bool, seed: u64) -> Vec<[u32; 2]> {
    let mut rng = Rng(seed);
    let mut next = 0;
    (0..SLOTS)
        .map(|_| {
            let size = 256 << rng.below(7);
            let last = (PAGES - 1) * PAGE;
            let mut at = if scattered { rng.below(last / 256) * 256 } else { next };
            if rng.below(1000) < crossing {
                at = at / PAGE * PAGE + PAGE - 128;
            } else if at % PAGE + size > PAGE {
                at = (at / PAGE + 1) * PAGE;
            }
            next = (at + size).next_multiple_of(256) % last;
            inline::words(&View::Constant(base + at, size as u32), false).expect("a view its record holds")
        })
        .collect()
}

fn at_share(v: &mut [f64], share: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * share).round() as usize]
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn heap_sync_over_spans() {
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200usize).max(2);
    let heap = MetalHeap::new(false, SLOTS).expect("a Metal bridge (tools/macos/test-metal.sh)");
    let base = title_memory((PAGE * PAGES) as usize);
    for page in 0..PAGES {
        wrap((base + page * PAGE) as usize, PAGE as usize);
    }
    let slots = title_memory(SLOTS as usize * STEP);
    println!("{SLOTS} constant buffer views mirrored: ms with the spans cached, without, the difference (quarters)");
    for scattered in [false, true] {
        for crossing in [0, 10, 50, 200] {
            // Two sets of views, so that every sync finds every slot changed.
            let sets = [1, 2].map(|seed| records(base, crossing, scattered, seed));
            for threads in [1, 6] {
                let mut times = [Vec::new(), Vec::new()];
                // The first round makes the spans and is not counted.
                for round in 0..=rounds {
                    for (turn, set) in sets.iter().enumerate() {
                        let without = (round + turn) % 2;
                        KEEP_OWN_SPANS.store(without == 0, Ordering::Relaxed);
                        for (n, &[i, generation]) in set.iter().enumerate() {
                            // SAFETY: inside the slots.
                            unsafe { ((slots as usize + n * STEP) as *mut [u32; 3]).write([VIEW_TAG, i, generation]) };
                        }
                        let since = Instant::now();
                        if threads == 1 {
                            heap.sync_ranges(&[(0, SLOTS)], slots, STEP as u64);
                        } else {
                            heap.sync_ranges_parallel(&[(0, SLOTS)], u64::from(SLOTS), slots, STEP as u64);
                        }
                        if round > 0 {
                            times[without].push(since.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                }
                let mut more: Vec<f64> = times[1].iter().zip(&times[0]).map(|(new, old)| new - old).collect();
                let [old, new] = times.each_mut().map(|t| at_share(t, 0.5));
                let [low, mid, high] = [0.25, 0.5, 0.75].map(|share| at_share(&mut more, share));
                println!(
                    "  {old:7.3} {new:7.3} {mid:+7.3} ({low:+.3} to {high:+.3})  {}, {:4.1}% over two wraps, {}",
                    if scattered { "scattered" } else { "in order " },
                    crossing as f64 / 10.0,
                    if threads == 1 { "one thread" } else { "as a title's sync runs" }
                );
            }
        }
    }
    KEEP_OWN_SPANS.store(false, Ordering::Relaxed);
    unwrap(base as usize, (PAGE * PAGES) as usize);
    drop(heap);
    for at in [base, slots] {
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
