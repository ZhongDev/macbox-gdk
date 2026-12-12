//! Which threads took an exception a moment ago, for code that suspends
//! other threads (the stall watch's stack dumps in `gdk_loader`). Under Wine
//! on Rosetta, a suspension that meets a thread while its exception is
//! being dispatched ends that thread (`gdk_gpu::profile` measured it). The
//! runtime's vectored handlers mark their thread first thing ([`mark`]); a
//! thread marked within the last two ticks of the clock [`tick`] advances
//! (the stall watch ticks every 100 ms) is left alone ([`recent`]). A mark
//! is a load and at most one store: no lock, no system call.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Places in the table; two threads may share one, and then each counts
/// as marked when the other is, which errs on the safe side.
const PLACES: usize = 1024;

/// By place: the tick it was last marked in, plus 1 (0: never).
static MARKED: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];
static TICK: AtomicU64 = AtomicU64::new(0);

/// Ticks a mark keeps a thread alone, besides the one it was made in.
const QUIET_TICKS: u64 = 2;

/// Thread `id`'s place (Wine's thread ids are multiples of four).
fn place(id: u32) -> usize {
    (id as usize / 4) % PLACES
}

/// Thread `id` is taking an exception.
pub fn mark(id: u32) {
    let now = TICK.load(Relaxed) + 1;
    let at = &MARKED[place(id)];
    if at.load(Relaxed) != now {
        at.store(now, Relaxed);
    }
}

/// Advances the clock marks are kept by.
pub fn tick() {
    TICK.fetch_add(1, Relaxed);
}

/// Whether thread `id` was marked in this tick or the [`QUIET_TICKS`]
/// before it.
pub fn recent(id: u32) -> bool {
    let at = MARKED[place(id)].load(Relaxed);
    at != 0 && (TICK.load(Relaxed) + 1).saturating_sub(at) <= QUIET_TICKS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mark_lasts_its_tick_and_two_more() {
        // Thread ids no other test of the crate marks.
        let (id, other) = (4 * 777, 4 * 778);
        assert!(!recent(id));
        mark(id);
        assert!(recent(id));
        assert!(!recent(other));
        for _ in 0..QUIET_TICKS {
            tick();
            assert!(recent(id));
        }
        tick();
        assert!(!recent(id));
        // Marked again, it is left alone again.
        mark(id);
        assert!(recent(id));
    }
}
