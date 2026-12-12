//! Each title frame's own time, present to present, for the frame line.
//!
//! The frame line's `fps` and `frame_ms` are averages over its window, so
//! they hide a single slow frame: one 300 ms frame among 149 of 33.3 ms
//! moves `frame_ms` by under 2 ms. This keeps the window's intervals between
//! presents and gives the frame line their percentiles (nearest rank: the
//! value at rank ceil(p * n) of the sorted window), the longest one, and how
//! many are over [`STALL`]. With `MACBOX_METAL_STATS`, a second line lists
//! every interval, so a run's whole distribution can be rebuilt from its log.
//!
//! The previous present's time carries over from one window to the next, so
//! from the second window on, a window's intervals add up to its duration and
//! their mean is the frame line's `frame_ms`. The first present of a run has
//! no interval, but the frame line counts it as a frame, so the first
//! window's `frame_ms` is a little below the mean of its intervals.

use std::time::{Duration, Instant};

/// An interval between presents longer than this is a stall.
pub(crate) const STALL: Duration = Duration::from_millis(100);

/// The intervals between presents in the current window.
#[derive(Default)]
pub(crate) struct FrameTimes {
    /// The last present, kept across windows.
    last: Option<Instant>,
    /// This window's intervals in nanoseconds, in present order.
    ns: Vec<u64>,
    /// Reused for sorting, so a report allocates nothing once warm.
    sorted: Vec<u64>,
}

/// What the frame line says about a window's intervals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Summary {
    pub(crate) p50_ms: f64,
    pub(crate) p95_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) max_ms: f64,
    /// Intervals over [`STALL`].
    pub(crate) stalls: usize,
}

/// Nanoseconds as milliseconds.
fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

impl FrameTimes {
    /// Notes a present at `now`.
    pub(crate) fn present(&mut self, now: Instant) {
        if let Some(last) = self.last {
            let ns = now.saturating_duration_since(last).as_nanos();
            self.ns.push(u64::try_from(ns).unwrap_or(u64::MAX));
        }
        self.last = Some(now);
    }

    /// The number of intervals in the window.
    pub(crate) fn len(&self) -> usize {
        self.ns.len()
    }

    /// The window's percentiles, longest interval and stalls.
    pub(crate) fn summary(&mut self) -> Summary {
        let n = self.ns.len();
        if n == 0 {
            return Summary::default();
        }
        self.sorted.clear();
        self.sorted.extend_from_slice(&self.ns);
        self.sorted.sort_unstable();
        let sorted = &self.sorted;
        // Nearest rank: the value at rank ceil(percent * n / 100), counted from 1.
        let at = |percent: usize| ms(sorted[(percent * n).div_ceil(100).clamp(1, n) - 1]);
        let stall = STALL.as_nanos() as u64;
        Summary {
            p50_ms: at(50),
            p95_ms: at(95),
            p99_ms: at(99),
            max_ms: ms(sorted[n - 1]),
            stalls: n - sorted.partition_point(|&ns| ns <= stall),
        }
    }

    /// The line that lists the window's intervals.
    pub(crate) fn line(&self) -> String {
        format!(
            "metal frame times intervals={} ms={}",
            self.len(),
            self.list()
        )
    }

    /// Every interval of the window in milliseconds to a tenth, in present
    /// order, separated by commas.
    pub(crate) fn list(&self) -> String {
        let mut line = String::with_capacity(self.ns.len() * 6);
        for (i, &ns) in self.ns.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            line.push_str(&format!("{:.1}", ms(ns)));
        }
        line
    }

    /// Starts the next window. The last present stays, to measure the next
    /// interval from.
    pub(crate) fn clear(&mut self) {
        self.ns.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window whose presents are `micros` apart, after a first present.
    fn after(micros: &[u64]) -> FrameTimes {
        let mut times = FrameTimes::default();
        let mut now = Instant::now();
        times.present(now);
        for &us in micros {
            now += Duration::from_micros(us);
            times.present(now);
        }
        times
    }

    #[test]
    fn percentiles_are_the_nearest_rank_of_single_frames() {
        // 10 ms down to 1 ms: p50 is rank 5, p95 and p99 round up to rank 10.
        let micros: Vec<u64> = (1..=10).rev().map(|ms| ms * 1000).collect();
        let mut times = after(&micros);
        assert_eq!(times.len(), 10);
        assert_eq!(
            times.summary(),
            Summary {
                p50_ms: 5.0,
                p95_ms: 10.0,
                p99_ms: 10.0,
                max_ms: 10.0,
                stalls: 0
            }
        );
    }

    #[test]
    fn one_slow_frame_shows_where_the_average_hides_it() {
        let mut micros = vec![33_300; 149];
        micros.insert(70, 300_000);
        let mut times = after(&micros);
        assert_eq!(
            times.summary(),
            Summary {
                p50_ms: 33.3,
                p95_ms: 33.3,
                p99_ms: 33.3,
                max_ms: 300.0,
                stalls: 1
            }
        );
    }

    #[test]
    fn a_stall_is_over_100_ms_not_at_it() {
        let mut times = after(&[100_000, 100_001, 99_999]);
        assert_eq!(times.summary().stalls, 1);
    }

    #[test]
    fn the_interval_across_a_report_is_kept() {
        let mut times = FrameTimes::default();
        let start = Instant::now();
        times.present(start);
        assert_eq!(
            times.len(),
            0,
            "the first present has nothing to measure from"
        );
        times.present(start + Duration::from_millis(10));
        assert_eq!(times.len(), 1);
        times.clear();
        assert_eq!(times.len(), 0);
        times.present(start + Duration::from_millis(40));
        assert_eq!(
            times.list(),
            "30.0",
            "measured from the present that closed the last window"
        );
        assert_eq!(times.summary().max_ms, 30.0);
    }

    #[test]
    fn an_empty_window_is_all_zero() {
        let mut times = FrameTimes::default();
        assert_eq!(times.summary(), Summary::default());
        assert_eq!(times.list(), "");
    }

    #[test]
    fn the_list_is_in_present_order_to_a_tenth_of_a_ms() {
        let times = after(&[33_340, 101_260, 16_660]);
        assert_eq!(times.list(), "33.3,101.3,16.7");
    }

    #[test]
    fn a_second_window_is_summed_up_on_its_own() {
        let mut times = FrameTimes::default();
        let mut now = Instant::now();
        times.present(now);
        for us in [5_000; 9].into_iter().chain([300_000]) {
            now += Duration::from_micros(us);
            times.present(now);
        }
        assert_eq!(times.summary().stalls, 1);
        times.clear();
        for _ in 0..10 {
            now += Duration::from_millis(50);
            times.present(now);
        }
        assert_eq!(times.len(), 10);
        assert_eq!(
            times.summary(),
            Summary {
                p50_ms: 50.0,
                p95_ms: 50.0,
                p99_ms: 50.0,
                max_ms: 50.0,
                stalls: 0
            }
        );
    }

    #[test]
    fn the_line_names_the_count_and_the_list() {
        assert_eq!(
            after(&[33_340, 16_660]).line(),
            "metal frame times intervals=2 ms=33.3,16.7"
        );
        assert_eq!(
            FrameTimes::default().line(),
            "metal frame times intervals=0 ms="
        );
    }

    #[test]
    fn the_list_stays_in_order_after_a_summary() {
        let mut times = after(&[3_000, 1_000, 2_000]);
        times.summary();
        assert_eq!(times.list(), "3.0,1.0,2.0");
    }
}
