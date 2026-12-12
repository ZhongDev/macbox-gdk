#![cfg(windows)]
//! The stall watch, in child processes of this test binary: a frame count
//! that stops, and a write to address 0.

use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS, RaiseException,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

const TEST_DIR: &str = "MACBOX_TEST_STALL_DIR";

/// The child's frame count, and when its last frame began.
static FRAME: AtomicU64 = AtomicU64::new(0);
static BEGUN_MS: AtomicU64 = AtomicU64::new(0);
static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn begun() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

fn since() -> Option<Duration> {
    let now = EPOCH.get()?.elapsed().as_millis() as u64;
    (begun() > 0).then(|| Duration::from_millis(now - BEGUN_MS.load(Ordering::Relaxed)))
}

fn frame() {
    let now = EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64;
    BEGUN_MS.store(now, Ordering::Relaxed);
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// The child's set-up: the crash log, the handlers and the watch, in `dir`.
fn start_child(dir: &Path) {
    gdk_loader::report_crashes();
    gdk_loader::log_crashes_to(dir.join("crashes.log"));
    gdk_loader::watch_stalls(dir.join("stacks.txt"), begun, since);
}

/// Runs this test in a child with `dir` and `env`; its output.
fn child(test: &str, dir: &Path, env: &[(&str, &str)]) -> std::process::Output {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", test, "--nocapture"])
        .env(TEST_DIR, dir)
        .env_remove("MACBOX_STALL_S")
        .env_remove("MACBOX_SCREEN_PASS_WAIT");
    for (name, value) in env {
        command.env(name, value);
    }
    command.output().unwrap()
}

/// The code of the exception the busy thread raises and handles.
const BUSY_CODE: u32 = 0xe000_0b5e;

/// Frames stop after a few: with `MACBOX_STALL_S=1` the stall is said in
/// the crash log at 1 s and 3 s, each time with every other thread's stack
/// in `stacks.txt` (a parked thread's frames), and none after. A thread
/// taking exceptions all the while is left running, and keeps going.
/// `MACBOX_STALL_S=0`: nothing.
#[test]
fn a_stall_is_said_and_every_stack_dumped() {
    if let Some(dir) = std::env::var_os(TEST_DIR) {
        start_child(Path::new(&dir));
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            let _ = rx.recv();
        });
        static RAISED: AtomicU64 = AtomicU64::new(0);
        static STOP: AtomicBool = AtomicBool::new(false);
        unsafe extern "system" fn handle(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: the system passes valid exception pointers.
            if unsafe { (*(*info).ExceptionRecord).ExceptionCode } as u32 == BUSY_CODE {
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            }
        }
        // SAFETY: after MacBox's handler, which marks the thread first.
        assert!(!unsafe { AddVectoredExceptionHandler(0, Some(handle)) }.is_null());
        let busy = std::thread::spawn(|| {
            // SAFETY: a plain query.
            println!("busy thread {}", unsafe { GetCurrentThreadId() });
            while !STOP.load(Ordering::Relaxed) {
                // SAFETY: continuable, and handled above.
                unsafe { RaiseException(BUSY_CODE, 0, 0, std::ptr::null()) };
                RAISED.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        for _ in 0..5 {
            frame();
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(1_600));
        let before = RAISED.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(1_900));
        assert!(
            RAISED.load(Ordering::Relaxed) > before,
            "the busy thread kept going"
        );
        STOP.store(true, Ordering::Relaxed);
        busy.join().unwrap();
        drop(tx);
        parked.join().unwrap();
        return;
    }

    let root = tempfile::tempdir().unwrap();
    for on in [true, false] {
        let dir = root.path().join(format!("on-{on}"));
        std::fs::create_dir(&dir).unwrap();
        let output = child(
            "a_stall_is_said_and_every_stack_dumped",
            &dir,
            &[("MACBOX_STALL_S", if on { "1" } else { "0" })],
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{}\n{stdout}\n{stderr}",
            output.status
        );
        let crashes = std::fs::read_to_string(dir.join("crashes.log")).unwrap_or_default();
        let stacks = std::fs::read_to_string(dir.join("stacks.txt")).unwrap_or_default();
        if !on {
            assert!(!crashes.contains("no frame begun"), "{crashes}");
            assert!(stacks.is_empty(), "{stacks}");
            continue;
        }
        assert!(
            crashes
                .contains("MacBox: no frame begun for 1 s (frame 5); every thread's stack is in "),
            "{crashes}"
        );
        assert!(
            crashes.contains(
                "MacBox: no frame begun for 3 s (frame 5), still; every thread's stack is in "
            ),
            "{crashes}"
        );
        assert_eq!(crashes.matches("no frame begun").count(), 2, "{crashes}");
        assert!(stacks.starts_with("run started: process "), "{stacks}");
        assert!(stacks.lines().any(|l| l.starts_with("module ")), "{stacks}");
        for seconds in [1, 3] {
            let head = format!("dump at {seconds} s without a frame (frame 5)");
            assert!(
                stacks.contains(&format!("{head}: taking a thread snapshot\n")),
                "{stacks}"
            );
            assert!(stacks.contains(&format!("{head}: done\n")), "{stacks}");
        }
        assert_eq!(stacks.matches(": done\n").count(), 2, "{stacks}");
        // The parked thread, waiting in the kernel, several frames down.
        assert!(stacks.contains("\n    #2  0x"), "{stacks}");
        let busy = stdout
            .lines()
            .find_map(|l| l.strip_prefix("busy thread "))
            .unwrap_or_else(|| panic!("{stdout}"));
        assert!(
            stacks.contains(&format!(
                "  thread {busy}: took an exception just now, left running\n"
            )),
            "{stacks}"
        );
        // The module table again after each dump.
        let last = stacks.rfind(": done\n").unwrap();
        assert!(stacks[last..].contains("\nmodule "), "{stacks}");
    }
}

/// A write to address 0 (how a title's watchdog may end it): every
/// thread's stack is written before the process ends, and the crash report
/// says how long ago the last frame began.
#[test]
fn a_write_to_address_zero_dumps_every_stack() {
    if let Some(dir) = std::env::var_os(TEST_DIR) {
        start_child(Path::new(&dir));
        let (_tx, rx) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            let _ = rx.recv();
        });
        for _ in 0..5 {
            frame();
        }
        // SAFETY: faults on purpose, writing address 0; the process ends in
        // the unhandled-exception filter.
        unsafe {
            std::arch::asm!("mov qword ptr [rax], rcx", in("rax") 0usize, in("rcx") 1usize);
        }
        unreachable!("the write faults");
    }

    let dir = tempfile::tempdir().unwrap();
    let started = Instant::now();
    let output = child("a_write_to_address_zero_dumps_every_stack", dir.path(), &[]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0xc000_0005_u32 as i32),
        "{stderr}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(30),
        "{:?}",
        started.elapsed()
    );
    let crashes = std::fs::read_to_string(dir.path().join("crashes.log")).unwrap_or_default();
    assert!(
        crashes.contains("(write 0x0: nothing mapped there)"),
        "{crashes}"
    );
    assert!(
        crashes.contains("\n  frames: 5 begun, the last "),
        "{crashes}"
    );
    assert!(
        crashes.contains("MacBox: every thread's stack at the first write to address 0 is in "),
        "{crashes}"
    );
    assert!(
        !crashes.contains("stack at the first unhandled exception"),
        "one dump: {crashes}"
    );
    let stacks = std::fs::read_to_string(dir.path().join("stacks.txt")).unwrap_or_default();
    assert!(
        stacks.contains("dump at the first write to address 0: done\n"),
        "{stacks}"
    );
    assert!(stacks.contains("\n    #0  0x"), "{stacks}");
    // The faulting thread, inside its exception, is not stopped.
    assert!(
        stacks.contains(": took an exception just now, left running\n"),
        "{stacks}"
    );
}
