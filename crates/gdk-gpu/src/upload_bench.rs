//! What detiling a submission's changed textures costs when the thread that
//! submits works beside rayon's workers and when it sleeps until they are done
//! (as before, `MACBOX_SUBMITTER_HELPS=0`).
//!
//! `tools/macos/test-metal.sh --release -p gdk-gpu --lib upload_bench -- --ignored --nocapture`
//!
//! Every page of some BC7 textures with all their mips changes, and the upload
//! pass of the next submission takes, hashes and detiles them: a round of about
//! 75 MB in 60 textures of mixed sizes, as a busy frame streams in, a small
//! round of three, one texture of 4 MB and one of 16. The pass starts right
//! after the writes or after a pause in which the workers fall asleep, and
//! beside other busy threads or none.
//!
//! Not modelled: the copies the GPU then makes (nothing is submitted), and
//! title memory that is not read in place.
//!
//! Every round runs both ways, the first one in turn; a figure is the median
//! over the rounds and, for the difference, over the rounds' own differences
//! with the quarters around it. `MACBOX_BENCH_ROUNDS` sets the rounds (100).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::mac_switches::SUBMITTER_SLEEPS;
use crate::metal::stream::Stream;
use crate::metal::texture;

const BC7_UNORM: u32 = 98;

fn at_share(v: &mut [f64], share: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * share).round() as usize]
}

#[test]
#[ignore = "a benchmark: an idle machine and no title running"]
fn uploads_beside_the_workers() {
    let rounds = std::env::var("MACBOX_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(100usize).max(2);
    crate::metal::metal().expect("a Metal bridge (tools/macos/test-metal.sh)");
    let mut frame = 1u64 << 40;
    println!("an upload pass: ms with the submitting thread asleep, helping, the difference (quarters); 95% within");
    for (what, sides) in [
        ("60 textures", [vec![2048u32; 10], vec![1024; 10], vec![512; 20], vec![256; 20]].concat()),
        ("3 textures", vec![1024, 512, 512]),
        ("one of 4 MB", vec![2048]),
        ("one of 16 MB", vec![4096]),
    ] {
        let textures: Vec<_> = sides
            .iter()
            .map(|&side| {
                let levels = side.ilog2() - 1;
                let resource = crate::resource::test_texture_mips(u64::from(side), side, BC7_UNORM, 0, levels as u16);
                let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
                // A byte a texel.
                let bytes = (0..levels).map(|l| (side as usize >> l).pow(2)).sum::<usize>();
                // Read in place, as a title's physical pages are.
                crate::watch::metal_physical_reserved(memory as usize, bytes);
                let t = texture::texture(resource).expect("a Metal texture");
                texture::add_slot(&t);
                (memory as usize, bytes, t)
            })
            .collect();
        for busy in [0, 10] {
            let stop = AtomicBool::new(false);
            std::thread::scope(|s| {
                for _ in 0..busy {
                    s.spawn(|| {
                        while !stop.load(Ordering::Relaxed) {
                            std::hint::spin_loop();
                        }
                    });
                }
                for pause in [0, 2] {
                    let mut times = [Vec::new(), Vec::new()];
                    for round in 0..=rounds {
                        for turn in 0..2 {
                            let helping = (round + turn) % 2;
                            SUBMITTER_SLEEPS.store(helping == 0, Ordering::Relaxed);
                            frame += 1;
                            for &(memory, bytes, _) in &textures {
                                let _writing = crate::watch::writing(memory, bytes);
                                for at in (0..bytes).step_by(4096) {
                                    // SAFETY: inside the texture's memory, which nothing else uses.
                                    unsafe { ((memory + at) as *mut u64).write(frame) };
                                }
                            }
                            std::thread::sleep(Duration::from_millis(pause));
                            let mut stream = Stream::default();
                            let since = Instant::now();
                            let staging = texture::refresh_viewed(frame, &mut stream);
                            let took = since.elapsed().as_secs_f64() * 1e3;
                            assert!(!staging.is_empty(), "the pass uploads");
                            if round > 0 {
                                times[helping].push(took);
                            }
                        }
                    }
                    let mut more: Vec<f64> = times[1].iter().zip(&times[0]).map(|(new, old)| new - old).collect();
                    let [old, new] = times.each_mut().map(|t| [0.5, 0.95].map(|share| at_share(t, share)));
                    let [low, mid, high] = [0.25, 0.5, 0.75].map(|share| at_share(&mut more, share));
                    println!(
                        "  {:7.3} {:7.3} {mid:+7.3} ({low:+.3} to {high:+.3}); {:7.3} {:7.3}  {what}, {pause} ms between, {busy} busy threads",
                        old[0], new[0], old[1], new[1]
                    );
                }
                stop.store(true, Ordering::Relaxed);
            });
        }
        for (memory, _, t) in &textures {
            texture::remove_slot(t);
            crate::watch::metal_physical_released(*memory);
        }
    }
    SUBMITTER_SLEEPS.store(false, Ordering::Relaxed);
}
