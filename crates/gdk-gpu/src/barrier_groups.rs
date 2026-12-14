//! mac: the title's enhanced barriers (`ID3D12GraphicsCommandList7::Barrier`,
//! list slot 146) on the Metal backend.
//!
//! The frame summary's `barrier_groups` field counts what the calls cost on
//! the Metal stream ([`Counts`]): calls, full barriers (which stop the
//! bridge's indirect-argument clamp batches and, in compute, start a new
//! encoder under `MACBOX_METAL_DIRECT_INDIRECT_COMPUTE=2`), texture-only
//! (`K_BARRIER_NO_IND`) ones, calls that emitted nothing, render passes the
//! calls ended and deferred clears they flushed into passes of their own.
//!
//! Plain std, so its tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

/// What one call did to the list's Metal stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Outcome {
    /// A full barrier (may order indirect arguments).
    pub(crate) full: bool,
    /// A texture-only barrier (`K_BARRIER_NO_IND`).
    pub(crate) no_indirect: bool,
    /// The call ended an open render pass.
    pub(crate) pass_ended: bool,
    /// Deferred clears the call flushed.
    pub(crate) clears: u32,
}

/// Running totals of [`Outcome`]s, taken by the frame summary.
pub(crate) struct Counts {
    calls: AtomicU64,
    full: AtomicU64,
    no_indirect: AtomicU64,
    passes_ended: AtomicU64,
    clears: AtomicU64,
}

impl Counts {
    pub(crate) const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            full: AtomicU64::new(0),
            no_indirect: AtomicU64::new(0),
            passes_ended: AtomicU64::new(0),
            clears: AtomicU64::new(0),
        }
    }

    pub(crate) fn note(&self, o: &Outcome) {
        let add = |c: &AtomicU64, n: u64| {
            if n != 0 {
                c.fetch_add(n, Ordering::Relaxed);
            }
        };
        add(&self.calls, 1);
        add(&self.full, u64::from(o.full));
        add(&self.no_indirect, u64::from(o.no_indirect));
        add(&self.passes_ended, u64::from(o.pass_ended));
        add(&self.clears, u64::from(o.clears));
    }

    /// The totals since the last call, started again.
    pub(crate) fn take(&self) -> Taken {
        let t = |c: &AtomicU64| c.swap(0, Ordering::Relaxed);
        Taken {
            calls: t(&self.calls),
            full: t(&self.full),
            no_indirect: t(&self.no_indirect),
            passes_ended: t(&self.passes_ended),
            clears: t(&self.clears),
        }
    }
}

/// Totals [`Counts::take`] gives, written as the frame summary shows them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Taken {
    pub(crate) calls: u64,
    pub(crate) full: u64,
    pub(crate) no_indirect: u64,
    pub(crate) passes_ended: u64,
    pub(crate) clears: u64,
}

impl Taken {
    /// Calls that emitted no barrier.
    fn empty(&self) -> u64 {
        self.calls.saturating_sub(self.full + self.no_indirect)
    }
}

impl fmt::Display for Taken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "calls={} full={} no_ind={} none={} passes_ended={} clears={}",
            self.calls,
            self.full,
            self.no_indirect,
            self.empty(),
            self.passes_ended,
            self.clears
        )
    }
}

/// The Metal backend's totals.
pub(crate) static COUNTS: Counts = Counts::new();

/// [`COUNTS`] since the last call, for the frame summary.
pub(crate) fn take() -> Taken {
    COUNTS.take()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_add_up_and_start_again_when_taken() {
        let c = Counts::new();
        c.note(&Outcome { full: true, pass_ended: true, clears: 3, ..Default::default() });
        c.note(&Outcome { no_indirect: true, ..Default::default() });
        c.note(&Outcome::default());
        let t = c.take();
        assert_eq!(t, Taken { calls: 3, full: 1, no_indirect: 1, passes_ended: 1, clears: 3 });
        assert_eq!(t.to_string(), "calls=3 full=1 no_ind=1 none=1 passes_ended=1 clears=3");
        assert_eq!(c.take(), Taken::default());
    }
}
