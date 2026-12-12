//! The wait past the frame's budget for compute pipelines (see `make`).
//!
//! Past its budget a dispatch whose pipeline is still being made is not
//! encoded. For a pass the title runs every frame that costs a frame; for
//! work it runs once (a table, a cache or simulation state seeded once, a
//! bake) the output is never written, and later passes read stale or zero
//! memory for the rest of the session. So a compute pipeline that misses
//! the budget in the frame it is first waited for, and once more on its
//! next request if that wait ran out too, waits on from an allowance of
//! its own:
//!
//! - At most [`frame_cap`] for all of a frame's such waits together
//!   (`MACBOX_COMPUTE_LASTING_MS`, 2000 ms by default; 0 turns the waits off,
//!   as before).
//! - From a bank of twice that, which refills at a quarter of the time that
//!   passes, so a cold world entry holds a few frames and then no more than a
//!   quarter of any long stretch, and later once-work still finds some.
//!
//! The time is taken before a wait and what the wait did not use is given
//! back, so waits on several threads in one frame share the cap. It is kept
//! apart from the frame's budget, so graphics waits are not squeezed.
//!
//! shortcut: the cap is a guess to tune by A/B; one-time work whose pipeline
//! takes longer than it is still lost. An unbounded wait could hold the
//! title's frame loop past its own watchdog.

use std::time::{Duration, Instant};

/// The default per-frame cap in ms.
const DEFAULT_MS: u64 = 2000;

/// `MACBOX_COMPUTE_LASTING_MS` as read: `None` when 0 (off).
pub(crate) fn parse(value: Option<&str>) -> Option<Duration> {
    let ms = value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MS);
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// The per-frame cap of the waits past the budget, `None` when they are off.
#[cfg(windows)]
pub(crate) fn frame_cap() -> Option<Duration> {
    static CAP: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse(std::env::var("MACBOX_COMPUTE_LASTING_MS").ok().as_deref());
        tracing::info!(
            frame_ms = cap.map_or(0, |c| c.as_millis() as u64),
            bank_ms = cap.map_or(0, |c| bank(c).as_millis() as u64),
            "compute pipelines wait past the frame's budget (MACBOX_COMPUTE_LASTING_MS)"
        );
        cap
    })
}

/// The bank for a per-frame cap.
fn bank(cap: Duration) -> Duration {
    cap * 2
}

/// What the waits past the budget have taken: in the current frame, and
/// what is banked and when that was counted.
pub(crate) struct Allowance {
    frame: u64,
    frame_spent: Duration,
    bank: Option<(Duration, Instant)>,
}

impl Allowance {
    pub(crate) const fn new() -> Allowance {
        Allowance {
            frame: u64::MAX,
            frame_spent: Duration::ZERO,
            bank: None,
        }
    }

    /// Takes what a wait in `frame` at `now` may use under `cap`: what is left
    /// of the frame's cap, at most what is banked.
    pub(crate) fn take(&mut self, frame: u64, now: Instant, cap: Duration) -> Duration {
        let most = bank(cap);
        if self.frame != frame {
            (self.frame, self.frame_spent) = (frame, Duration::ZERO);
        }
        let (banked, at) = self.bank.unwrap_or((most, now));
        let room = (banked + now.saturating_duration_since(at) / 4).min(most);
        let left = cap.saturating_sub(self.frame_spent).min(room);
        self.frame_spent += left;
        self.bank = Some((room - left, now));
        left
    }

    /// Gives back what a wait that took `taken` in `frame` did not use.
    pub(crate) fn refund(&mut self, frame: u64, taken: Duration, used: Duration, cap: Duration) {
        let unused = taken.saturating_sub(used);
        if self.frame == frame {
            self.frame_spent = self.frame_spent.saturating_sub(unused);
        }
        if let Some((banked, _)) = self.bank.as_mut() {
            *banked = (*banked + unused).min(bank(cap));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAP: Duration = Duration::from_secs(2);

    #[test]
    fn the_switch_is_on_by_default_and_zero_turns_it_off() {
        assert_eq!(parse(None), Some(Duration::from_millis(DEFAULT_MS)));
        assert_eq!(parse(Some(" 750 ")), Some(Duration::from_millis(750)));
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("x")), Some(Duration::from_millis(DEFAULT_MS)));
    }

    /// A full bank gives the cap in a frame and twice it over two frames;
    /// then only what refills at a quarter of the time that passed.
    #[test]
    fn a_full_bank_gives_two_frames_then_refills_at_a_quarter() {
        let mut a = Allowance::new();
        let start = Instant::now();
        assert_eq!(a.take(1, start, CAP), CAP);
        assert_eq!(
            a.take(1, start, CAP),
            Duration::ZERO,
            "the frame's cap is spent"
        );
        assert_eq!(a.take(2, start, CAP), CAP);
        assert_eq!(a.take(3, start, CAP), Duration::ZERO, "the bank is spent");
        let later = start + Duration::from_secs(4);
        assert_eq!(a.take(4, later, CAP), Duration::from_secs(1));
        // Never more than the bank holds, however long it rested.
        let much_later = later + Duration::from_secs(3600);
        assert_eq!(a.take(5, much_later, CAP), CAP);
        assert_eq!(a.take(6, much_later, CAP), CAP);
        assert_eq!(a.take(7, much_later, CAP), Duration::ZERO);
    }

    /// Takers in one frame share its cap, and what a wait did not use goes
    /// back to the frame and the bank.
    #[test]
    fn takers_in_a_frame_share_the_cap_and_refunds_return_unused_time() {
        let mut a = Allowance::new();
        let now = Instant::now();
        let first = a.take(1, now, CAP);
        assert_eq!(first, CAP);
        assert_eq!(
            a.take(1, now, CAP),
            Duration::ZERO,
            "a second thread finds the cap taken"
        );
        // The first wait ended after 500 ms: the rest is free again.
        a.refund(1, first, Duration::from_millis(500), CAP);
        assert_eq!(a.take(1, now, CAP), Duration::from_millis(1500));
        // A refund for an earlier frame goes to the bank only.
        a.refund(0, Duration::from_millis(500), Duration::ZERO, CAP);
        assert_eq!(a.take(1, now, CAP), Duration::ZERO);
        // Banked: 4 s - 2 s + 1.5 s - 1.5 s + 0.5 s = 2.5 s.
        assert_eq!(a.take(2, now, CAP), CAP);
        assert_eq!(a.take(3, now, CAP), Duration::from_millis(500));
    }
}
