//! What it costs a pixel program on the Metal backend that helper lanes get an
//! answer of their own from wave reductions and lane reads once no covered
//! lane is left (`MACBOX_HELPER_WAVES`, `gdk_shader`,
//! `Lower::helper_takes_own`), with no title running.
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib helper_bench -- --ignored --nocapture`
//!
//! The programs do nothing but loops that serve one distinct value a round
//! ([`LOOPS`] one after another), by what picks the value. Two scenes: a
//! triangle over the whole target, which has no helper lanes, so that the
//! difference is the price of asking for them; and the same in squares of 63
//! pixels, whose right and lower edges cut through quads, where without the
//! answer the helper lanes stay in each loop to its limit. A first-lane read
//! is the same program under both settings: its interval is what the machine
//! can tell apart today.
//!
//! A title's pixel programs spend far less of their time in such loops, so
//! take the sign and the size of a round from this, not a share of a frame.
//!
//! Times are the GPU's own, a draw or the squares a command buffer, in the
//! order A B B A; a figure is the median over the rounds of the time with
//! the answer over the time without, with the 95% interval of a bootstrap:
//! above 0, the answer costs time. `MACBOX_BENCH_ROUNDS` sets the rounds (60).

use std::time::{Duration, Instant};

use gdk_shader::emit::Options;

use crate::bvh_bench::{median, settings, timed};
use crate::metal::Stream;
use crate::metal::tests::helper_lanes::{Pick, draw, pipeline, serving, target};

const SIZE: (u32, u32) = (2560, 1440);
const LOOPS: u32 = 4;

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn helper_bench() {
    // Only ever run on purpose: no skipping.
    let m = crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(60usize).max(1);
    let t = target(m, SIZE);
    let whole = vec![[0, 0, SIZE.0, SIZE.1]; 4];
    let squares: Vec<[u32; 4]> = (0..6).flat_map(|y| (0..10).map(move |x| [x * 64, y * 64, 63, 63])).collect();
    println!("the time with the helpers' own answer over the time without, and both; {rounds} rounds");
    for (scene, parts) in [("the whole target, 4 times", &whole), ("60 squares of 63 pixels", &squares)] {
        println!("{scene}");
        // Lanes 32, 8 and 2 numbers apart share a value: 1, 4 and 16 rounds.
        for (pick, values) in [Pick::First, Pick::Lane, Pick::Min, Pick::Or].into_iter().flat_map(|p| [32, 8, 2].map(|v| (p, v))) {
            // A round of an `or` picks a value no lane may have: once only.
            if pick == Pick::Or && values != 32 {
                continue;
            }
            let [a, b] = [true, false].map(|no_helper_waves| {
                let ps = serving(pick, values, LOOPS, Options { no_helper_waves, ..settings() });
                pipeline(m, &ps).expect("the converter (MACBOX_MSC_LIB)")
            });
            let run = |p| {
                let mut s = Stream::default();
                draw(&mut s, p, &t, SIZE, parts);
                timed(m, &mut s)
            };
            // Some work first brings the clocks up.
            let since = Instant::now();
            while since.elapsed() < Duration::from_millis(500) {
                run(&b);
            }
            let (mut ratios, mut of_a, mut of_b) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..rounds {
                let t = [&a, &b, &b, &a].map(run);
                ratios.push(((t[1] + t[2]) / (t[0] + t[3])).ln());
                of_a.push((t[0] + t[3]) / 2.0);
                of_b.push((t[1] + t[2]) / 2.0);
            }
            let percent = median(&ratios).map(|r| 100.0 * (r.exp() - 1.0));
            println!(
                "  {:+7.2}% [{:+.2}, {:+.2}]  {:.3} -> {:.3} ms  {pick:?}, {} values in 32 lanes",
                percent[0],
                percent[1],
                percent[2],
                median(&of_a)[0],
                median(&of_b)[0],
                32 / values
            );
            m.release(a.handle);
            m.release(b.handle);
        }
    }
    m.release(t.handle);
}
