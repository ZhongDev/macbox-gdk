//! The stall watch: what every thread was doing when the title stopped
//! making frames, or crashed.
//!
//! A thread of ours ([`watch_stalls`]) looks at the frame count every
//! 100 ms. Once frames have begun, when none has for `MACBOX_STALL_S`
//! seconds it appends a line to the crash log and writes every other
//! thread's stack to its file (`stacks.txt` beside the crash log), and once
//! more at three times that if frames have still not come back (the same
//! stacks again: stuck, not slow). At most two such dumps a run. A title's
//! own watchdog may end the run after a stall of its own length (often
//! about 30 s), so the first dump comes before it. The crash path
//! also asks it for one dump a run ([`dump_for_crash`]): at the first write
//! to address 0 (how such a watchdog ends the run) or unhandled exception;
//! the crashing thread waits a few seconds for it at most.
//!
//! Every crash report also says how long ago the last frame began
//! ([`frames_line`]): about the watchdog's time for a run it ended after a
//! hang, under a frame's time for a crash in the middle of play.
//!
//! The dumps go to a file opened at the start, written line by line with
//! no allocation (`crate::stacks::dump_raw`), as raw addresses: the module
//! table is written at the start and again after each dump (DLLs loaded
//! since). `MACBOX_STALL_S=0` turns the watch off; unset, it is 20, or 5
//! more than `MACBOX_SCREEN_PASS_WAIT` (the title may wait that long for
//! a pipeline between two frames), whichever is more.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::stacks::{Walker, dump_raw, line, modules};

/// How the frame count is read: frames begun, and how long ago the last
/// began (`gdk_gpu::frame`, which this crate cannot name).
#[derive(Clone, Copy)]
struct Frames {
    begun: fn() -> u64,
    since: fn() -> Option<Duration>,
}

static FRAMES: OnceLock<Frames> = OnceLock::new();
/// The watch's file, once it runs.
static FILE: OnceLock<PathBuf> = OnceLock::new();
/// The watching thread, to wake for a crash, and its id.
static WATCHER: OnceLock<std::thread::Thread> = OnceLock::new();
static WATCHER_ID: AtomicU32 = AtomicU32::new(0);

/// The crash dump's state: none asked yet, being asked, asked, done.
const IDLE: u8 = 0;
const CLAIMED: u8 = 1;
const ASKED: u8 = 2;
const DONE: u8 = 3;
static CRASH: AtomicU8 = AtomicU8::new(IDLE);
/// What the crash dump is for: a `&'static str`'s address and length.
static WHY: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// How long a crashing thread waits for its dump.
const CRASH_WAIT: Duration = Duration::from_secs(5);
/// How often the watch looks.
const PERIOD: Duration = Duration::from_millis(100);
/// Stall dumps a run, at most.
const DUMPS: u32 = 2;

/// Starts the stall watch, writing to `file` (appended to), with the frame
/// count `begun` and the time since the last frame `since`. The frame count
/// goes into every crash report from now on, whether the watch runs or not.
pub fn watch_stalls(file: PathBuf, begun: fn() -> u64, since: fn() -> Option<Duration>) {
    if FRAMES.set(Frames { begun, since }).is_err() {
        return;
    }
    let after = after_s(
        env("MACBOX_STALL_S").as_deref(),
        env("MACBOX_SCREEN_PASS_WAIT").as_deref(),
    );
    if after == 0 {
        return;
    }
    let opened = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file);
    let out = match opened {
        Ok(out) => out,
        Err(error) => {
            tracing::warn!(file = %file.display(), %error, "the stall watch's file could not be opened: no stacks");
            return;
        }
    };
    line(
        &out,
        format_args!(
            "run started: process {}, stall after {after} s",
            std::process::id()
        ),
    );
    modules(&out);
    let _ = FILE.set(file);
    let walker = Walker::new();
    let spawned = std::thread::Builder::new()
        .name("macbox stall watch".into())
        .spawn(move || watch(out, Duration::from_secs(after), walker));
    match spawned {
        Ok(handle) => {
            let _ = WATCHER.set(handle.thread().clone());
        }
        Err(error) => tracing::warn!(%error, "the stall watch could not start"),
    }
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `MACBOX_STALL_S` in seconds (trimmed; 0 is off). Unset or not a number:
/// 20, or `MACBOX_SCREEN_PASS_WAIT` (its whole seconds, at most 25, as
/// `gdk_gpu` reads it) plus 5 if that is more, so a title waiting for a
/// screen pass between two frames is not taken for stalled.
fn after_s(stall: Option<&str>, screen_pass: Option<&str>) -> u64 {
    if let Some(s) = stall.and_then(|v| v.trim().parse().ok()) {
        return s;
    }
    let screen = screen_pass
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(15, |s| s.min(25));
    20.max(screen + 5)
}

/// The watching thread.
fn watch(out: std::fs::File, after: Duration, mut walker: Walker) {
    // SAFETY: a plain query.
    WATCHER_ID.store(
        unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
        Ordering::Relaxed,
    );
    let Some(frames) = FRAMES.get().copied() else {
        return;
    };
    let path = FILE.get().map_or(Path::new(""), PathBuf::as_path);
    let start = Instant::now();
    let mut stall = Stall::default();
    loop {
        std::thread::park_timeout(PERIOD);
        gdk_core::exceptions::tick();
        if CRASH.load(Ordering::Acquire) == ASKED {
            let why = why();
            dump_raw(&out, format_args!("{why}"), &mut walker);
            modules(&out);
            CRASH.store(DONE, Ordering::Release);
            continue;
        }
        let frame = (frames.begun)();
        let now = start.elapsed().as_millis() as u64;
        let Some(said) = stall.step(frame, now, after.as_millis() as u64) else {
            continue;
        };
        let mut text = format!(
            "MacBox: no frame begun for {} s (frame {frame})",
            said.seconds
        );
        if said.again {
            text.push_str(", still");
        }
        if said.dump {
            text.push_str(&format!("; every thread's stack is in {}", path.display()));
        }
        // To the file first: a stuck thread may hold the console.
        let text = crate::crash::with_report_end(&text);
        crate::crash::append_to_log(&text);
        if said.dump {
            dump_raw(
                &out,
                format_args!("{} s without a frame (frame {frame})", said.seconds),
                &mut walker,
            );
            modules(&out);
        }
        crate::crash::say(&text);
    }
}

/// What the crash dump is for.
fn why() -> &'static str {
    let (at, len) = (
        WHY[0].load(Ordering::Relaxed),
        WHY[1].load(Ordering::Relaxed),
    );
    if at == 0 {
        return "a crash";
    }
    // SAFETY: a `&'static str`'s parts, stored by `dump_for_crash` before
    // it published the request (release), read after it (acquire).
    unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(at as *const u8, len)) }
}

/// Asks the watch for every thread's stack (`why` names the moment), the
/// first time only, and waits for it a few seconds at most: the file, if
/// this call's dump was written. Nothing if the watch does not run, or
/// this is its thread. Allocates nothing and takes no lock: called from
/// exception handlers.
pub(crate) fn dump_for_crash(why: &'static str) -> Option<&'static Path> {
    let watcher = WATCHER.get()?;
    // SAFETY: a plain query.
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    if me == WATCHER_ID.load(Ordering::Relaxed) {
        return None;
    }
    let mine = CRASH
        .compare_exchange(IDLE, CLAIMED, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok();
    if mine {
        WHY[0].store(why.as_ptr() as usize, Ordering::Relaxed);
        WHY[1].store(why.len(), Ordering::Relaxed);
        CRASH.store(ASKED, Ordering::Release);
        watcher.unpark();
    }
    // Another thread's dump under way: this one waits for it too, so the
    // process does not end under it. Still inside its exception, it keeps
    // its mark fresh, so the dump leaves it running however long it takes.
    let start = Instant::now();
    while CRASH.load(Ordering::Acquire) != DONE {
        if start.elapsed() >= CRASH_WAIT {
            return None;
        }
        gdk_core::exceptions::mark(me);
        std::thread::sleep(Duration::from_millis(10));
    }
    mine.then(|| FILE.get().map(PathBuf::as_path)).flatten()
}

/// The crash report's line on frames: how many began, and how long ago the
/// last; None before the stall watch knows the frame count. Atomics and
/// the clock only.
pub(crate) fn frames_line() -> Option<String> {
    let frames = FRAMES.get()?;
    let begun = (frames.begun)();
    Some(match (frames.since)() {
        Some(ago) if begun > 0 => format!(
            "  frames: {begun} begun, the last {:.3} s ago",
            ago.as_secs_f64()
        ),
        _ => "  frames: none begun yet".to_owned(),
    })
}

/// The watch's state: the frame last seen, since when, and what was said.
#[derive(Default)]
struct Stall {
    frame: u64,
    since: u64,
    /// Reports of this stall: 0, 1 at the time, 2 at three times it.
    said: u32,
    /// Dumps this run.
    dumps: u32,
}

/// A report of a stall.
#[derive(Debug, PartialEq, Eq)]
struct Said {
    seconds: u64,
    /// The second report of this stall.
    again: bool,
    dump: bool,
}

impl Stall {
    /// Looks at frame count `frame` at `now` (ms): the report due, if any,
    /// for a stall of `after` ms. Nothing before the first frame.
    fn step(&mut self, frame: u64, now: u64, after: u64) -> Option<Said> {
        if frame == 0 || frame != self.frame {
            (self.frame, self.since, self.said) = (frame, now, 0);
            return None;
        }
        let stalled = now.saturating_sub(self.since);
        let due = match self.said {
            0 => after,
            1 => after.saturating_mul(3),
            _ => return None,
        };
        if stalled < due {
            return None;
        }
        self.said += 1;
        let dump = self.dumps < DUMPS;
        self.dumps += u32::from(dump);
        Some(Said {
            seconds: stalled / 1000,
            again: self.said == 2,
            dump,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stall_time_reads_a_padded_number_and_leaves_room_for_screen_passes() {
        assert_eq!(after_s(None, None), 20);
        assert_eq!(after_s(Some(" 30 "), None), 30);
        assert_eq!(
            after_s(Some("0 "), None),
            0,
            "a padded 0 still turns it off"
        );
        assert_eq!(after_s(Some("soon"), None), 20);
        assert_eq!(after_s(Some("-1"), None), 20);
        assert_eq!(after_s(None, Some("15")), 20);
        assert_eq!(after_s(None, Some("22")), 27);
        assert_eq!(
            after_s(None, Some("60")),
            30,
            "the screen budget stops at 25 s"
        );
        assert_eq!(after_s(None, Some("0")), 20);
        assert_eq!(after_s(Some("10"), Some("25")), 10, "set, it is as set");
    }

    /// Disarmed until a frame begins; a stall is said at its time and at
    /// three times it, then not again; a new frame starts over, and dumps
    /// stop after two a run.
    #[test]
    fn stalls_are_said_twice_and_dumped_twice_a_run() {
        let mut stall = Stall::default();
        // No frame yet: a long wait says nothing.
        assert_eq!(stall.step(0, 0, 1000), None);
        assert_eq!(stall.step(0, 60_000, 1000), None);
        assert_eq!(stall.step(5, 60_000, 1000), None);
        assert_eq!(stall.step(5, 60_999, 1000), None);
        assert_eq!(
            stall.step(5, 61_000, 1000),
            Some(Said {
                seconds: 1,
                again: false,
                dump: true
            })
        );
        assert_eq!(stall.step(5, 62_000, 1000), None);
        assert_eq!(
            stall.step(5, 63_100, 1000),
            Some(Said {
                seconds: 3,
                again: true,
                dump: true
            })
        );
        assert_eq!(stall.step(5, 90_000, 1000), None, "said twice");
        // Frames again, then a second stall: said, with no more dumps.
        assert_eq!(stall.step(6, 90_100, 1000), None);
        assert_eq!(
            stall.step(6, 91_100, 1000),
            Some(Said {
                seconds: 1,
                again: false,
                dump: false
            })
        );
    }
}
