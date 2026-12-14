//! Counts of the instructions the loader emulates where they trap (AMD-only
//! ones such as `clzero`, and `rdpid`), by kind, so a run shows which of them
//! recur and how often. Here rather than in `gdk_loader`, which counts them,
//! so the GPU crate's frame report can read them ([`frame_line`]). A count
//! is one relaxed atomic add on an exception path.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What trapped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// One `clzero` (a line and the next instruction).
    ClzeroLine,
    /// A whole `clzero` loop done in one trap.
    ClzeroLoop,
    /// One `clwb`.
    ClwbLine,
    /// A whole `clwb` write-back loop done in one trap.
    ClwbLoop,
    Monitorx,
    Mwaitx,
    Rdpru,
    /// `insertq` with its fields as immediates.
    InsertqImmediate,
    /// `insertq` with its fields in a register.
    InsertqRegister,
    ExtrqImmediate,
    ExtrqRegister,
    Rdpid,
    /// A trap at a site already rewritten: Rosetta keeps trapping where a
    /// block starts with an instruction it lacks, whatever the bytes become.
    Retrapped,
}

impl Kind {
    /// Every kind, in report order.
    pub const ALL: [Kind; 13] = [
        Kind::ClzeroLine,
        Kind::ClzeroLoop,
        Kind::ClwbLine,
        Kind::ClwbLoop,
        Kind::Monitorx,
        Kind::Mwaitx,
        Kind::Rdpru,
        Kind::InsertqImmediate,
        Kind::InsertqRegister,
        Kind::ExtrqImmediate,
        Kind::ExtrqRegister,
        Kind::Rdpid,
        Kind::Retrapped,
    ];

    /// The kind's name in reports.
    pub fn name(self) -> &'static str {
        match self {
            Kind::ClzeroLine => "clzero",
            Kind::ClzeroLoop => "clzero_loop",
            Kind::ClwbLine => "clwb",
            Kind::ClwbLoop => "clwb_loop",
            Kind::Monitorx => "monitorx",
            Kind::Mwaitx => "mwaitx",
            Kind::Rdpru => "rdpru",
            Kind::InsertqImmediate => "insertq_imm",
            Kind::InsertqRegister => "insertq_reg",
            Kind::ExtrqImmediate => "extrq_imm",
            Kind::ExtrqRegister => "extrq_reg",
            Kind::Rdpid => "rdpid",
            Kind::Retrapped => "retrapped",
        }
    }
}

const KINDS: usize = Kind::ALL.len();

/// Traps by kind since the process started.
static COUNTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// The counts the last [`frame_line`] reported up to.
static REPORTED: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// One trap of `kind`, emulated.
pub fn count(kind: Kind) {
    COUNTS[kind as usize].fetch_add(1, Relaxed);
}

/// Traps of `kind` since the process started.
pub fn total(kind: Kind) -> u64 {
    COUNTS[kind as usize].load(Relaxed)
}

/// The traps since the last call, per frame over `frames` frames, for the
/// frame report: `; amd_traps=<all> a frame (<kind> <n>, ...)`, the kinds
/// that trapped only, or `(none)`.
pub fn frame_line(frames: f64) -> String {
    let since: [u64; KINDS] = std::array::from_fn(|i| {
        let now = COUNTS[i].load(Relaxed);
        now.saturating_sub(REPORTED[i].swap(now, Relaxed))
    });
    line(&since, frames)
}

fn line(since: &[u64; KINDS], frames: f64) -> String {
    let f = frames.max(1.0);
    let all: u64 = since.iter().sum();
    let kinds: Vec<String> = Kind::ALL
        .iter()
        .zip(since)
        .filter(|&(_, &n)| n != 0)
        .map(|(k, &n)| format!("{} {:.1}", k.name(), n as f64 / f))
        .collect();
    format!(
        "; amd_traps={:.1} a frame ({})",
        all as f64 / f,
        if kinds.is_empty() {
            "none".to_owned()
        } else {
            kinds.join(", ")
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_the_kinds_that_trapped_per_frame() {
        let mut since = [0; KINDS];
        assert_eq!(line(&since, 10.0), "; amd_traps=0.0 a frame (none)");
        since[Kind::ClzeroLoop as usize] = 30;
        since[Kind::Retrapped as usize] = 5;
        assert_eq!(
            line(&since, 10.0),
            "; amd_traps=3.5 a frame (clzero_loop 3.0, retrapped 0.5)"
        );
        // No frames yet: counted as one.
        assert_eq!(
            line(&since, 0.0),
            "; amd_traps=35.0 a frame (clzero_loop 30.0, retrapped 5.0)"
        );
    }

    #[test]
    fn counts_add_up_and_the_report_takes_what_is_new() {
        let before = total(Kind::Rdpid);
        for _ in 0..1000 {
            count(Kind::Rdpid);
        }
        assert_eq!(total(Kind::Rdpid) - before, 1000);
        let first = frame_line(1.0);
        assert!(first.contains("rdpid "), "{first}");
        // Reported once: the next line has only what came after.
        count(Kind::Mwaitx);
        let next = frame_line(1.0);
        assert!(
            next.contains("mwaitx 1.0") && !next.contains("rdpid"),
            "{next}"
        );
        assert_eq!(total(Kind::Rdpid) - before, 1000);
    }
}
