//! `MACBOX_AUDIO_DIAG=1`: what the title's audio threads spend in the audio
//! decoder (`apu`) and DSP (`dsp`), and how regularly its mixer comes back.
//!
//! Opus packets and DSP convolutions run inside the title's own calls, so a
//! burst of them can make its mixer miss a block, which is heard as a
//! crackle. An INFO line about every 20 s (`audio diag: the last 20 s`)
//! gives the result polls (`XApuGetResultCount`) and the largest gap
//! between two of them, how many gaps were over 6 and 10 ms, and the count,
//! total and largest time of the Opus commands and the DSP convolutions.
//! Off by default; off, nothing is timed.
//!
//! The counters sit under their own lock, taken after the decoder's and
//! the DSP's locks are released, so they add no lock order.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use super::lock;

/// How long a window lasts before its summary is logged.
const WINDOW: Duration = Duration::from_secs(20);

/// The counters of one window.
#[derive(Debug)]
pub(crate) struct AudioDiag {
    window_start: Instant,
    last_poll: Option<Instant>,
    polls: u64,
    gap_max_us: u64,
    over_6ms: u64,
    over_10ms: u64,
    opus_calls: u64,
    opus_us_sum: u64,
    opus_us_max: u64,
    dsp_calls: u64,
    dsp_us_sum: u64,
    dsp_us_max: u64,
}

/// What one window counted.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Summary {
    pub span_ms: u64,
    pub polls: u64,
    pub gap_max_us: u64,
    pub over_6ms: u64,
    pub over_10ms: u64,
    pub opus_calls: u64,
    pub opus_us_sum: u64,
    pub opus_us_max: u64,
    pub dsp_calls: u64,
    pub dsp_us_sum: u64,
    pub dsp_us_max: u64,
}

impl AudioDiag {
    pub(crate) fn new(now: Instant) -> AudioDiag {
        AudioDiag {
            window_start: now,
            last_poll: None,
            polls: 0,
            gap_max_us: 0,
            over_6ms: 0,
            over_10ms: 0,
            opus_calls: 0,
            opus_us_sum: 0,
            opus_us_max: 0,
            dsp_calls: 0,
            dsp_us_sum: 0,
            dsp_us_max: 0,
        }
    }

    /// A result poll at `now`: the gap since the last one counts.
    pub(crate) fn record_poll(&mut self, now: Instant) {
        if let Some(last) = self.last_poll {
            let gap = now.saturating_duration_since(last).as_micros() as u64;
            self.gap_max_us = self.gap_max_us.max(gap);
            self.over_6ms += u64::from(gap > 6_000);
            self.over_10ms += u64::from(gap > 10_000);
        }
        self.last_poll = Some(now);
        self.polls += 1;
    }

    pub(crate) fn record_opus(&mut self, us: u64) {
        self.opus_calls += 1;
        self.opus_us_sum += us;
        self.opus_us_max = self.opus_us_max.max(us);
    }

    pub(crate) fn record_dsp(&mut self, us: u64) {
        self.dsp_calls += 1;
        self.dsp_us_sum += us;
        self.dsp_us_max = self.dsp_us_max.max(us);
    }

    /// The window's counts, and a new window from `now`. The last poll is
    /// kept, so the gap across the windows' edge still counts.
    pub(crate) fn take_summary(&mut self, now: Instant) -> Summary {
        let last_poll = self.last_poll;
        let window = std::mem::replace(self, AudioDiag::new(now));
        self.last_poll = last_poll;
        Summary {
            span_ms: now
                .saturating_duration_since(window.window_start)
                .as_millis() as u64,
            polls: window.polls,
            gap_max_us: window.gap_max_us,
            over_6ms: window.over_6ms,
            over_10ms: window.over_10ms,
            opus_calls: window.opus_calls,
            opus_us_sum: window.opus_us_sum,
            opus_us_max: window.opus_us_max,
            dsp_calls: window.dsp_calls,
            dsp_us_sum: window.dsp_us_sum,
            dsp_us_max: window.dsp_us_max,
        }
    }
}

/// 0 unread, 1 off, 2 on; a test can set it.
static ON: AtomicU8 = AtomicU8::new(0);

/// Whether `MACBOX_AUDIO_DIAG=1` is set.
pub(crate) fn on() -> bool {
    match ON.load(Ordering::Relaxed) {
        0 => {
            let on = std::env::var_os("MACBOX_AUDIO_DIAG").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
        state => state == 2,
    }
}

/// Turns the counters on or off for a test, with a new window, and holds
/// other tests that do the same until the guard is dropped.
#[cfg(test)]
pub(crate) fn test_switch(on: bool) -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    let guard = lock(&SERIAL);
    ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    *lock(&DIAG) = Some(AudioDiag::new(Instant::now()));
    guard
}

static DIAG: Mutex<Option<AudioDiag>> = Mutex::new(None);

/// Records into the process's counters, and logs and starts a new window
/// once this one is `WINDOW` old.
fn with(record: impl FnOnce(&mut AudioDiag, Instant)) {
    let now = Instant::now();
    let mut diag = lock(&DIAG);
    let diag = diag.get_or_insert_with(|| AudioDiag::new(now));
    record(diag, now);
    if now.saturating_duration_since(diag.window_start) >= WINDOW {
        log(&diag.take_summary(now));
    }
}

fn ms(us: u64) -> f64 {
    us as f64 / 1000.0
}

fn log(s: &Summary) {
    tracing::info!(
        span_ms = s.span_ms,
        polls = s.polls,
        gap_max_ms = format_args!("{:.2}", ms(s.gap_max_us)),
        over6 = s.over_6ms,
        over10 = s.over_10ms,
        opus_calls = s.opus_calls,
        opus_ms = format_args!("{:.1}", ms(s.opus_us_sum)),
        opus_max_ms = format_args!("{:.2}", ms(s.opus_us_max)),
        dsp_calls = s.dsp_calls,
        dsp_ms = format_args!("{:.1}", ms(s.dsp_us_sum)),
        dsp_max_ms = format_args!("{:.2}", ms(s.dsp_us_max)),
        "audio diag: the last 20 s"
    );
}

/// A result poll by the title, now.
pub(crate) fn poll() {
    with(|d, now| d.record_poll(now));
}

/// An Opus command that took `took`.
pub(crate) fn opus(took: Duration) {
    with(|d, _| d.record_opus(took.as_micros() as u64));
}

/// A DSP convolution that took `took`.
pub(crate) fn dsp(took: Duration) {
    with(|d, _| d.record_dsp(took.as_micros() as u64));
}

/// What the process's counters hold now, for tests.
#[cfg(test)]
pub(crate) fn peek() -> Summary {
    let mut diag = lock(&DIAG);
    let Some(d) = diag.as_mut() else {
        return Summary::default();
    };
    Summary {
        span_ms: 0,
        polls: d.polls,
        gap_max_us: d.gap_max_us,
        over_6ms: d.over_6ms,
        over_10ms: d.over_10ms,
        opus_calls: d.opus_calls,
        opus_us_sum: d.opus_us_sum,
        opus_us_max: d.opus_us_max,
        dsp_calls: d.dsp_calls,
        dsp_us_sum: d.dsp_us_sum,
        dsp_us_max: d.dsp_us_max,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_gaps_and_call_times_are_counted_per_window() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut diag = AudioDiag::new(start);
        for ms in [0, 5, 12, 23] {
            diag.record_poll(at(ms));
        }
        for us in [300, 1_200, 500] {
            diag.record_opus(us);
        }
        for us in [800, 2_000] {
            diag.record_dsp(us);
        }
        let summary = diag.take_summary(at(25));
        assert_eq!(
            summary,
            Summary {
                span_ms: 25,
                polls: 4,
                // gaps of 5, 7 and 11 ms
                gap_max_us: 11_000,
                over_6ms: 2,
                over_10ms: 1,
                opus_calls: 3,
                opus_us_sum: 2_000,
                opus_us_max: 1_200,
                dsp_calls: 2,
                dsp_us_sum: 2_800,
                dsp_us_max: 2_000,
            }
        );
        // A new window: nothing counted, but the gap from the last poll
        // across the edge is.
        diag.record_poll(at(30));
        let next = diag.take_summary(at(40));
        assert_eq!(
            next,
            Summary {
                span_ms: 15,
                polls: 1,
                gap_max_us: 7_000,
                over_6ms: 1,
                ..Summary::default()
            }
        );
    }
}
