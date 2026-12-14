//! `MACBOX_CRASH_DUMP`: an unhandled exception in a child process (this test
//! binary run again) leaves a minidump beside the crash log, read back here
//! with a small reader of the format.
#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Diagnostics::Debug::{
    EXCEPTION_POINTERS, SetUnhandledExceptionFilter,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

/// In the child: the crash log to use and what to do.
const CHILD_LOG: &str = "MACBOX_TEST_DUMP_LOG";
const CHILD_DOES: &str = "MACBOX_TEST_DUMP_DOES";

/// The pattern the full dump must hold, and its size.
const PATTERN: u64 = 0x5eed_d0d0_0000_0000;
const PATTERN_BYTES: usize = 64 << 20;

/// What a child does once crash reports and dumps are on: `null` writes to
/// address 0; `pattern` first fills [`PATTERN_BYTES`] with [`PATTERN`] plus
/// each word's index and prints where; `twice` has a second thread fault
/// as soon as the dump's file appears; `late` faults holding the loader
/// lock, so the dump cannot finish, and its filter then waits for the dump
/// again, as gdk-hle's `exit` after the title's own filter does, and says
/// how long that took.
#[test]
fn child() {
    let Some(log) = std::env::var_os(CHILD_LOG) else {
        return;
    };
    let log = PathBuf::from(log);
    gdk_loader::log_crashes_to(log.clone());
    gdk_loader::report_crashes();
    match std::env::var(CHILD_DOES).as_deref() {
        Ok("pattern") => {
            let words: Vec<u64> = (0..PATTERN_BYTES as u64 / 8).map(|i| PATTERN + i).collect();
            eprintln!("pattern at {:#x}", words.as_ptr() as usize);
            std::hint::black_box(&words);
            fault();
        }
        Ok("twice") => {
            let dir = log.parent().unwrap().to_owned();
            std::thread::spawn(move || {
                let started = Instant::now();
                while started.elapsed() < Duration::from_secs(60) {
                    let part = std::fs::read_dir(&dir)
                        .unwrap()
                        .flatten()
                        .any(|e| e.file_name().to_string_lossy().ends_with(".dmp.part"));
                    if part {
                        fault();
                    }
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            std::thread::sleep(Duration::from_millis(50));
            fault();
        }
        Ok("late") => {
            // SAFETY: our filter, which takes the place of the one
            // `report_crashes` set and calls `report_unhandled` itself.
            unsafe { SetUnhandledExceptionFilter(Some(late_filter)) };
            hold_the_loader_lock();
            fault();
        }
        _ => fault(),
    }
}

/// `late`'s filter: the report (whose dump waits out its bound), then the
/// wait a title's `exit` would make.
unsafe extern "system" fn late_filter(info: *const EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system's exception pointers.
    unsafe { gdk_loader::report_unhandled(info) };
    let began = Instant::now();
    gdk_loader::wait_for_crash_dump();
    eprintln!("waited again for {:.3} s", began.elapsed().as_secs_f64());
    1 // EXCEPTION_EXECUTE_HANDLER: the process ends
}

/// Takes Wine's loader lock and keeps it: a thread that starts now (the
/// one Wine's `MiniDumpWriteDump` starts) waits for it.
fn hold_the_loader_lock() {
    type Lock = unsafe extern "system" fn(u32, *mut u32, *mut usize) -> i32;
    let ntdll: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
    // SAFETY: ntdll is always loaded; the name ends with NUL and the
    // signature is LdrLockLoaderLock's.
    let lock: Lock = unsafe {
        let module = GetModuleHandleW(ntdll.as_ptr());
        let lock = GetProcAddress(module, c"LdrLockLoaderLock".as_ptr().cast())
            .expect("LdrLockLoaderLock");
        std::mem::transmute::<unsafe extern "system" fn() -> isize, Lock>(lock)
    };
    let mut cookie = 0;
    // SAFETY: flags 0 (wait for the lock), no disposition, our cookie.
    assert_eq!(unsafe { lock(0, std::ptr::null_mut(), &mut cookie) }, 0);
}

fn fault() -> ! {
    // SAFETY: faults on purpose; the process ends in the filter.
    unsafe { std::ptr::null_mut::<u64>().write_volatile(1) };
    unreachable!("the write faults")
}

/// Runs the child with `MACBOX_CRASH_DUMP=dump` (unset for `None`) doing
/// `does` in a fresh folder; it must end within `limit`.
fn crash(
    dump: Option<&str>,
    does: &str,
    wait_s: Option<&str>,
    limit: Duration,
) -> (tempfile::TempDir, Output) {
    let dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap());
    child
        .args(["--exact", "child", "--nocapture", "--test-threads", "1"])
        .env(CHILD_LOG, dir.path().join("crashes.log"))
        .env(CHILD_DOES, does)
        .env_remove("MACBOX_CRASH_DUMP")
        .env_remove("MACBOX_CRASH_DUMP_WAIT_S")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(dump) = dump {
        child.env("MACBOX_CRASH_DUMP", dump);
    }
    if let Some(wait) = wait_s {
        child.env("MACBOX_CRASH_DUMP_WAIT_S", wait);
    }
    let mut running = child.spawn().unwrap();
    let started = Instant::now();
    while running.try_wait().unwrap().is_none() {
        if started.elapsed() > limit {
            let _ = running.kill();
            panic!("the child did not end within {limit:?}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let output = running.wait_with_output().unwrap();
    assert!(!output.status.success(), "the fault ends the child");
    (dir, output)
}

/// The files in `dir` whose names end with `suffix`.
fn files(dir: &Path, suffix: &str) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(suffix))
        .map(|e| e.path())
        .collect()
}

/// A minidump's streams by type: (type, bytes).
struct Dump {
    bytes: Vec<u8>,
    streams: Vec<(u32, usize, usize)>,
}

impl Dump {
    fn read(path: &Path) -> Dump {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(&bytes[..4], b"MDMP", "{}", path.display());
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let (count, directory) = (u32_at(8) as usize, u32_at(12) as usize);
        let streams = (0..count)
            .map(|i| {
                let at = directory + 12 * i;
                (u32_at(at), u32_at(at + 8) as usize, u32_at(at + 4) as usize)
            })
            .collect();
        Dump { bytes, streams }
    }

    /// The first stream of `kind`: its bytes.
    fn stream(&self, kind: u32) -> Option<&[u8]> {
        let &(_, at, len) = self.streams.iter().find(|s| s.0 == kind)?;
        self.bytes.get(at..at + len)
    }

    fn u32_in(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    fn u64_in(bytes: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }

    /// ExceptionStream: the exception's code and address.
    fn exception(&self) -> Option<(u32, u64)> {
        let s = self.stream(6)?;
        // ThreadId, alignment, then MINIDUMP_EXCEPTION: code, flags,
        // record, address.
        Some((Self::u32_in(s, 8), Self::u64_in(s, 24)))
    }

    /// The bytes the dump holds at `address`, `len` of them, from its
    /// Memory64ListStream.
    fn memory64(&self, address: u64, len: usize) -> Option<&[u8]> {
        let s = self.stream(9)?;
        let ranges = Self::u64_in(s, 0) as usize;
        let mut data = Self::u64_in(s, 8) as usize;
        for i in 0..ranges {
            let (start, size) = (Self::u64_in(s, 16 + 16 * i), Self::u64_in(s, 24 + 16 * i));
            if (start..start + size).contains(&address) && address + len as u64 <= start + size {
                let at = data + (address - start) as usize;
                return self.bytes.get(at..at + len);
            }
            data += size as usize;
        }
        None
    }
}

#[test]
fn a_small_dump_is_written_beside_the_crash_log() {
    let (dir, output) = crash(Some("small"), "null", None, Duration::from_secs(300));
    let log = std::fs::read_to_string(dir.path().join("crashes.log")).unwrap_or_default();
    let dumps = files(dir.path(), ".dmp");
    assert_eq!(
        dumps.len(),
        1,
        "{log}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(files(dir.path(), ".part").is_empty());
    let name = dumps[0].file_name().unwrap().to_string_lossy().into_owned();
    assert!(name.starts_with("crash-"), "{name}");
    assert!(
        log.contains("MacBox: memory dump (small) written to "),
        "{log}"
    );
    assert!(log.contains(&name), "{log}");
    // The unhandled exception's record comes first.
    assert!(
        log.find("unhandled exception 0xc0000005") < log.find("memory dump"),
        "{log}"
    );
    let dump = Dump::read(&dumps[0]);
    let (code, _) = dump.exception().expect("an exception stream");
    assert_eq!(code, 0xc000_0005);
    // ThreadListStream, and the comment naming the exception.
    assert!(dump.stream(3).is_some());
    let comment = String::from_utf8_lossy(dump.stream(10).expect("a comment stream"));
    assert!(
        comment.contains("unhandled exception 0xc0000005 at "),
        "{comment}"
    );
    println!("small dump: {} bytes", dump.bytes.len());
}

#[test]
fn no_dump_without_the_switch() {
    let (dir, _) = crash(None, "null", None, Duration::from_secs(120));
    let log = std::fs::read_to_string(dir.path().join("crashes.log")).unwrap();
    assert!(log.contains("unhandled exception 0xc0000005"), "{log}");
    assert!(!log.contains("memory dump"), "{log}");
    assert!(files(dir.path(), ".dmp").is_empty() && files(dir.path(), ".part").is_empty());
}

#[test]
fn a_full_dump_holds_the_processes_memory() {
    let began = Instant::now();
    let (dir, output) = crash(Some("full"), "pattern", None, Duration::from_secs(1500));
    let seconds = began.elapsed().as_secs_f64();
    let stderr = String::from_utf8_lossy(&output.stderr);
    let log = std::fs::read_to_string(dir.path().join("crashes.log")).unwrap_or_default();
    let dumps = files(dir.path(), ".dmp");
    assert_eq!(dumps.len(), 1, "{log}\n{stderr}");
    assert!(
        log.contains("MacBox: memory dump (full) written to "),
        "{log}"
    );
    let at = stderr
        .lines()
        .find_map(|l| l.strip_prefix("pattern at 0x"))
        .and_then(|a| u64::from_str_radix(a.trim(), 16).ok())
        .expect("the child says where its pattern is");
    let dump = Dump::read(&dumps[0]);
    for word in [
        0,
        1,
        PATTERN_BYTES as u64 / 16,
        PATTERN_BYTES as u64 / 8 - 1,
    ] {
        let bytes = dump
            .memory64(at + 8 * word, 8)
            .expect("the pattern's pages");
        assert_eq!(
            u64::from_le_bytes(bytes.try_into().unwrap()),
            PATTERN + word
        );
    }
    let gib = dump.bytes.len() as f64 / f64::from(1 << 30);
    println!(
        "full dump: {} bytes ({gib:.2} GiB) in {seconds:.1} s with the child's start, {:.0} s a GiB",
        dump.bytes.len(),
        seconds / gib
    );
}

#[test]
fn a_dump_not_done_in_time_does_not_hold_the_process() {
    // A bound of 0 s: the crashed thread does not wait at all.
    let (dir, _) = crash(Some("small"), "null", Some("0"), Duration::from_secs(120));
    let log = std::fs::read_to_string(dir.path().join("crashes.log")).unwrap();
    assert!(
        log.contains("MacBox: the memory dump was not done within 0 s"),
        "{log}"
    );
}

#[test]
fn a_wait_after_the_bound_ran_out_does_not_wait_again() {
    // The dump cannot finish: the crashed thread holds the loader lock that
    // the thread Wine's dump starts needs.
    let (dir, output) = crash(Some("small"), "late", Some("4"), Duration::from_secs(120));
    let log = std::fs::read_to_string(dir.path().join("crashes.log")).unwrap_or_default();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        log.contains("MacBox: the memory dump was not done within 4 s"),
        "{log}\n{stderr}"
    );
    let again: f64 = stderr
        .lines()
        .find_map(|l| l.strip_prefix("waited again for "))
        .and_then(|s| s.trim().strip_suffix(" s"))
        .and_then(|s| s.parse().ok())
        .expect("the filter says how long it waited again");
    // The bound is one deadline from the crash, not a fresh one per wait.
    assert!(again < 2.0, "waited again for {again} s\n{log}");
    println!("waited again for {again:.3} s after a 4 s bound ran out");
}

#[test]
fn a_second_exception_waits_for_the_dump() {
    let (dir, output) = crash(Some("small"), "twice", None, Duration::from_secs(300));
    let log = std::fs::read_to_string(dir.path().join("crashes.log")).unwrap_or_default();
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The second fault came while the file was written; the process stayed
    // until it was whole.
    assert_eq!(files(dir.path(), ".dmp").len(), 1, "{log}\n{stderr}");
    assert!(files(dir.path(), ".part").is_empty(), "{log}");
    assert!(log.contains("memory dump (small) written to"), "{log}");
    // Whether the second thread's report got out before the first thread's
    // filter ended the process is a race; when it did, it waited.
    let second = log
        .matches("MacBox: unhandled exception 0xc0000005 at")
        .count()
        == 2;
    let waited = log.contains("one was already written for an earlier one");
    assert!(second || !waited, "{log}");
    println!("second exception's record in the log: {second}, its wait noted: {waited}");
}
