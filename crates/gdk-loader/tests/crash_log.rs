#![cfg(windows)]

use std::path::PathBuf;
use std::process::Command;

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS, RaiseException,
};

const TEST_LOG: &str = "MACBOX_TEST_CRASH_LOG";
const TEST_FAULT_LOG: &str = "MACBOX_TEST_FAULT_LOG";
const TEST_THROW_LOG: &str = "MACBOX_TEST_THROW_LOG";
const TEST_TRACE_LOG: &str = "MACBOX_TEST_TRACE_LOG";
const TEST_TRACE_CODE: &str = "MACBOX_TEST_TRACE_CODE";
const TEST_GONE_LOG: &str = "MACBOX_TEST_GONE_STDERR_LOG";
const TEST_HEAP_LOG: &str = "MACBOX_TEST_HEAP_LOCKED_LOG";
const TEST_PRINT_LOG: &str = "MACBOX_TEST_FAULT_IN_PRINT_LOG";

#[test]
fn first_chance_breakpoint_logging() {
    if let Some(log) = std::env::var_os(TEST_LOG) {
        gdk_loader::log_crashes_to(PathBuf::from(log));
        gdk_loader::note_title_output("synthetic title output");
        gdk_loader::report_crashes();

        unsafe extern "system" fn handle_breakpoint(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: the system passes valid exception pointers.
            if unsafe { (*(*info).ExceptionRecord).ExceptionCode } == EXCEPTION_BREAKPOINT {
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            }
        }

        // SAFETY: register after MacBox's vectored handler. This synthetic
        // breakpoint is continuable and the handler needs no extra data.
        unsafe {
            assert!(!AddVectoredExceptionHandler(0, Some(handle_breakpoint)).is_null());
            RaiseException(EXCEPTION_BREAKPOINT as u32, 0, 0, std::ptr::null());
        }
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    for opt_in in [false, true] {
        let log = dir.path().join(format!("breakpoint-{opt_in}.log"));
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", "first_chance_breakpoint_logging", "--nocapture"])
            .env(TEST_LOG, &log)
            .env_remove("MACBOX_CRASH_BREAKPOINTS");
        if opt_in {
            child.env("MACBOX_CRASH_BREAKPOINTS", "1");
        }
        let output = child.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{}\n{stderr}", output.status);
        assert!(stderr.contains("first-chance exception 0x80000003"));

        if cfg!(feature = "diagnostics") && opt_in {
            let report = std::fs::read_to_string(&log).unwrap();
            assert!(report.contains("first-chance exception 0x80000003 at "));
            assert!(report.contains("  #0 "));
            assert!(report.contains("  title said: synthetic title output"));
            assert!(!report.contains("unhandled exception"));
        } else {
            assert!(!log.exists());
        }
    }
}

/// An object whose first word (a table pointer) was zeroed, called through:
/// the unhandled access violation's record is followed by one with the
/// faulting instruction and the object's words, unless
/// `MACBOX_CRASH_MEMORY=0`.
#[test]
fn unhandled_fault_lists_the_memory_at_the_registers() {
    if let Some(log) = std::env::var_os(TEST_FAULT_LOG) {
        gdk_loader::log_crashes_to(PathBuf::from(log));
        gdk_loader::report_crashes();
        let mut object: Box<[u64; 32]> = Box::new(std::array::from_fn(|i| 0x5eed_0000 + i as u64));
        object[4] = 0;
        // SAFETY: faults on purpose, reading the table at 0 + 8; the
        // process ends in the unhandled-exception filter.
        unsafe {
            std::arch::asm!(
                "mov rax, [rsi]",
                "call qword ptr [rax + 8]",
                in("rsi") object.as_ptr().add(4),
                out("rax") _,
                clobber_abi("C"),
            );
        }
        unreachable!("the call faults");
    }

    let dir = tempfile::tempdir().unwrap();
    for listed in [true, false] {
        let log = dir.path().join(format!("fault-{listed}.log"));
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "unhandled_fault_lists_the_memory_at_the_registers",
                "--nocapture",
            ])
            .env(TEST_FAULT_LOG, &log)
            .env_remove("MACBOX_CRASH_MEMORY");
        if !listed {
            child.env("MACBOX_CRASH_MEMORY", "0");
        }
        let output = child.output().unwrap();
        assert!(!output.status.success(), "the fault ends the process");
        let report = std::fs::read_to_string(&log).unwrap_or_default();
        let main = report
            .find("unhandled exception 0xc0000005 at ")
            .unwrap_or_else(|| panic!("no unhandled record: {report}"));
        assert!(report.contains("(read 0x8: "), "{report}");
        let memory = report.find("MacBox: memory at the registers of the unhandled exception");
        if !listed {
            assert_eq!(memory, None, "{report}");
            assert!(!report.contains(" -> "), "{report}");
            continue;
        }
        let memory = memory.unwrap_or_else(|| panic!("no memory record: {report}"));
        assert!(main < memory, "the main record comes first: {report}");
        let listing = &report[memory..];
        // `call [rax + 8]`, the instruction that faulted.
        assert!(listing.contains("\n  code ff 50 08 "), "{report}");
        // rsi at the zeroed word, with its neighbours; rax (0) is no pointer.
        assert!(
            listing.contains(": 5eed0000 5eed0001 5eed0002 5eed0003 0 5eed0005 5eed0006 "),
            "{report}"
        );
        assert!(listing.contains("\n  rsi -> "), "{report}");
        assert!(!listing.contains("\n  rax -> "), "{report}");
    }
}

/// With stderr a pipe whose reader has gone, every write to it fails. The
/// report of an unhandled access violation still reaches the crash log:
/// with `eprintln!` the first line's failed write panicked inside the
/// exception filter, which aborted before the record was appended.
#[test]
fn an_unhandled_fault_is_logged_when_stderr_is_gone() {
    if let Some(log) = std::env::var_os(TEST_GONE_LOG) {
        gdk_loader::log_crashes_to(PathBuf::from(log));
        gdk_loader::report_crashes();
        // SAFETY: faults on purpose, writing address 8; the process ends
        // in the unhandled-exception filter.
        unsafe { std::ptr::write_volatile(std::ptr::without_provenance_mut::<u64>(8), 1) };
        unreachable!("the write faults");
    }

    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("gone.log");
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "an_unhandled_fault_is_logged_when_stderr_is_gone",
            "--nocapture",
        ])
        .env(TEST_GONE_LOG, &log)
        .stderr(writer)
        .output()
        .unwrap();
    assert!(!output.status.success(), "the fault ends the process");
    let report = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        report.contains("unhandled exception 0xc0000005 at "),
        "{report}"
    );
    assert!(report.contains("(write 0x8: "), "{report}");
    assert!(!report.contains("panic on thread"), "{report}");
}

/// A fault while another thread holds the process heap's lock: the report,
/// which allocates, never ends, but its first line is out before that.
#[test]
fn a_fault_with_the_heap_locked_leaves_a_line() {
    use std::io::{BufRead, BufReader};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapLock};

    if let Some(log) = std::env::var_os(TEST_HEAP_LOG) {
        static LOCKED: AtomicBool = AtomicBool::new(false);
        gdk_loader::log_crashes_to(PathBuf::from(log));
        gdk_loader::report_crashes();
        std::thread::spawn(|| {
            // SAFETY: the process's own heap; the parent ends this process.
            assert_ne!(unsafe { HeapLock(GetProcessHeap()) }, 0);
            LOCKED.store(true, Ordering::Release);
            loop {
                std::thread::sleep(Duration::from_secs(1));
            }
        });
        while !LOCKED.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        // SAFETY: faults on purpose, writing address 8.
        unsafe { std::ptr::write_volatile(std::ptr::without_provenance_mut::<u64>(8), 1) };
        unreachable!("the write faults");
    }

    let dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "a_fault_with_the_heap_locked_leaves_a_line", "--nocapture"])
        .env(TEST_HEAP_LOG, dir.path().join("heap.log"))
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let stderr = BufReader::new(child.stderr.take().unwrap());
    let (tell, told) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in stderr.lines().map_while(Result::ok) {
            if line.contains("exception 0xc0000005 on thread ") {
                let _ = tell.send(line);
            }
        }
    });
    let line = told.recv_timeout(Duration::from_secs(20));
    let _ = child.kill();
    let _ = child.wait();
    let _ = reader.join();
    let line = line.expect("no line of the fault on stderr");
    assert!(line.contains(" at 0x"), "{line}");
}

/// A thread that faults inside a print of its own has std's stderr borrowed,
/// and a report printed through std panicked there: the record was lost. std
/// asks `GetStdHandle` for the handle inside each write, so a breakpoint put
/// at its start stops the thread there.
#[test]
fn a_fault_inside_a_print_is_reported() {
    use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering};
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};

    static AT: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());
    static BYTE: AtomicU8 = AtomicU8::new(0);

    /// Ahead of MacBox's handler, which asks for the handle too.
    unsafe extern "system" fn take_it_out(_: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the byte the test wrote, on a page it left writable.
        unsafe { AT.load(Ordering::Relaxed).write_volatile(BYTE.load(Ordering::Relaxed)) };
        EXCEPTION_CONTINUE_SEARCH
    }

    if let Some(log) = std::env::var_os(TEST_PRINT_LOG) {
        use std::io::Write;
        gdk_loader::log_crashes_to(PathBuf::from(log));
        gdk_loader::report_crashes();
        // SAFETY: one byte of a function's code, on a page made writable; no
        // other thread prints.
        unsafe {
            let at = GetProcAddress(GetModuleHandleA(c"kernel32".as_ptr().cast()), c"GetStdHandle".as_ptr().cast())
                .expect("exported") as *mut u8;
            let mut old = 0;
            assert_ne!(VirtualProtect(at.cast(), 1, PAGE_EXECUTE_READWRITE, &mut old), 0);
            AT.store(at, Ordering::Relaxed);
            BYTE.store(at.read_volatile(), Ordering::Relaxed);
            assert!(!AddVectoredExceptionHandler(1, Some(take_it_out)).is_null());
            at.write_volatile(0xcc);
        }
        let _ = std::io::stderr().write_all(b"the interrupted print\n");
        unreachable!("nobody handles the breakpoint");
    }

    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("print.log");
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "a_fault_inside_a_print_is_reported", "--nocapture"])
        .env(TEST_PRINT_LOG, &log)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "the breakpoint ends the process: {stderr}");
    let report = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(!report.contains("panic on thread"), "{report}\n{stderr}");
    for text in [&*report, &*stderr] {
        assert!(text.contains("unhandled exception 0x80000003 at "), "{report}\n{stderr}");
    }
    assert!(stderr.contains("first-chance exception 0x80000003 at "), "{stderr}");
    assert!(!stderr.contains("the interrupted print"), "{stderr}");
}

/// `throw;` with no exception active raises a C++ exception whose
/// metadata is all zeros. Unhandled, it is reported as such: reading the
/// metadata unchecked faulted inside the report, which then lost it.
#[test]
fn an_unhandled_throw_without_metadata_is_reported() {
    if let Some(log) = std::env::var_os(TEST_THROW_LOG) {
        gdk_loader::log_crashes_to(PathBuf::from(log));
        gdk_loader::report_crashes();
        let parameters = [0x1993_0520usize, 0, 0, 0];
        // SAFETY: raises an exception nobody handles; the process ends in
        // the unhandled-exception filter.
        unsafe { RaiseException(0xe06d_7363, 1, 4, parameters.as_ptr()) };
        unreachable!("a noncontinuable exception");
    }

    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("throw.log");
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "an_unhandled_throw_without_metadata_is_reported",
            "--nocapture",
        ])
        .env(TEST_THROW_LOG, &log)
        .output()
        .unwrap();
    assert!(!output.status.success(), "the throw ends the process");
    let report = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        report.contains("unhandled exception 0xe06d7363 at "),
        "{report}"
    );
    assert!(
        report.contains(" (C++ exception metadata unavailable)"),
        "{report}"
    );
    assert!(!report.contains("0xc0000005"), "{report}");
}

/// With `MACBOX_MEMORY_TRACE=1`, an unhandled exception of any kind (an
/// access violation, a breakpoint) writes the events kept until then to a
/// file beside the crash log, after the records there; without it, no file.
#[test]
fn an_unhandled_exception_saves_the_memory_trace() {
    if let Some(log) = std::env::var_os(TEST_TRACE_LOG) {
        use gdk_core::memory_trace::{self, Kind};
        gdk_loader::log_crashes_to(PathBuf::from(log));
        gdk_loader::report_crashes();
        memory_trace::record(
            Kind::VirtualAllocated,
            0x7_0000_0000,
            0x1_0000,
            [0x3000, 0, 4],
        );
        memory_trace::record(
            Kind::PhysicalUnmapping,
            0x7_0000_0000,
            0x1_0000,
            [0xabc0, 0, 5],
        );
        memory_trace::record(
            Kind::StorageVirtualWrite,
            0x7_0000_8000,
            0x100,
            [0, 0x400, 0],
        );
        memory_trace::record(Kind::GpuCompleted, 0, 0, [5, 9, 0]);
        let code: u32 = std::env::var(TEST_TRACE_CODE).unwrap().parse().unwrap();
        let parameters = [0usize, 0x7_0000_8010];
        // SAFETY: raises an exception nobody handles, with the parameters
        // of a read of that address; the process ends in the filter.
        unsafe { RaiseException(code, 1, 2, parameters.as_ptr()) };
        unreachable!("a noncontinuable exception");
    }

    let dir = tempfile::tempdir().unwrap();
    for (code, traced) in [
        (EXCEPTION_ACCESS_VIOLATION as u32, true),
        (EXCEPTION_BREAKPOINT as u32, true),
        (EXCEPTION_ACCESS_VIOLATION as u32, false),
    ] {
        let run = dir.path().join(format!("{code:x}-{traced}"));
        std::fs::create_dir(&run).unwrap();
        let log = run.join("crashes.log");
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "an_unhandled_exception_saves_the_memory_trace",
                "--nocapture",
            ])
            .env(TEST_TRACE_LOG, &log)
            .env(TEST_TRACE_CODE, code.to_string())
            .env_remove("MACBOX_MEMORY_TRACE");
        if traced {
            child.env("MACBOX_MEMORY_TRACE", "1");
        }
        let output = child.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "the exception ends the process: {stderr}"
        );
        let report = std::fs::read_to_string(&log).unwrap_or_default();
        assert!(
            report.contains(&format!("unhandled exception {code:#010x} at ")),
            "{report}"
        );
        let traces: Vec<PathBuf> = std::fs::read_dir(&run)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("memory-trace-")
            })
            .collect();
        if !traced {
            assert!(traces.is_empty(), "{traces:?}");
            assert!(!stderr.contains("memory trace"), "{stderr}");
            continue;
        }
        assert_eq!(traces.len(), 1, "{stderr}");
        assert!(stderr.contains("memory trace saved to "), "{stderr}");
        let trace = std::fs::read_to_string(&traces[0]).unwrap();
        assert!(
            trace.starts_with(&format!("MacBox: unhandled exception {code:#010x} at ")),
            "{trace}"
        );
        assert!(trace.contains("\nrsp 0x"), "{trace}");
        let events = [
            "1 virtual-allocated address=0x700000000 length=0x10000 type=0x3000 flags=0x0 protect=0x4\n",
            "2 physical-unmapping address=0x700000000 length=0x10000 section=0xabc0 offset=0x0 token=0x5\n",
            "3 storage-virtual-write address=0x700008000 length=0x100 options=0x0 file-offset=0x400\n",
            "4 gpu-completed token=0x5 serial=0x9\n",
        ];
        let at: Vec<usize> = events
            .iter()
            .map(|e| {
                trace
                    .find(e)
                    .unwrap_or_else(|| panic!("no {e:?} in {trace}"))
            })
            .collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{trace}");
        assert!(
            trace.contains("memory trace virtual: 1 events kept of 1, from event 1, 0 lost\n"),
            "{trace}"
        );
        if code == EXCEPTION_ACCESS_VIOLATION as u32 {
            assert!(trace.contains("\nfault 0x700008010: "), "{trace}");
        }
    }
}
