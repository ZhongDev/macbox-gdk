#![cfg(windows)]

use std::path::PathBuf;
use std::process::Command;

use windows_sys::Win32::Foundation::EXCEPTION_BREAKPOINT;
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS, RaiseException,
};

const TEST_LOG: &str = "MACBOX_TEST_CRASH_LOG";
const TEST_FAULT_LOG: &str = "MACBOX_TEST_FAULT_LOG";
const TEST_THROW_LOG: &str = "MACBOX_TEST_THROW_LOG";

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
