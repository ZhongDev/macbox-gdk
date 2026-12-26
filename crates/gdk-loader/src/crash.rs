//! Names the faulting code when title code crashes.
//!
//! A vectored handler sees every exception first, so it only prints the
//! kinds that end a process (access violations and the like, and
//! breakpoints: titles assert with `int3`, fatal without a debugger) as
//! first-chance, since a handler may still take them (ntdll's loader does
//! with its own probes). What nobody handles, of any kind (an uncaught C++
//! exception too), is reported from the unhandled-exception filter
//! (`report_unhandled`, which the runtime calls ahead of the title's own)
//! and appended to the crash log, with the title's last debug output, which
//! often states the reason. Diagnostics builds can also append first-chance
//! breakpoints with `MACBOX_CRASH_BREAKPOINTS=1`. Panics of ours go to the
//! crash log too.
//!
//! An unhandled exception other than a C++ throw (raised from the runtime,
//! whose registers say nothing of the cause) is followed by a second record, "memory at the registers": the faulting
//! instruction's bytes (`code`), and for each general register that points
//! at readable data the 16 words around it, from 4 below (`rbx -> start:
//! words`), with what the memory is (private, mapped or in an image, its
//! protection and allocation) and, where the word pointed at is zero, how
//! far the zeros run in its 64 KiB block. An object written over shows
//! there beside its neighbours: zeros, data or another object. Code pages
//! are not listed; an image's writable data is. Memory is read through
//! `ReadProcessMemory` after `VirtualQuery` says it is committed and
//! readable, so a read cannot fault inside the report. The words can hold
//! title data (strings), and logs get shared: `MACBOX_CRASH_MEMORY=0`
//! leaves the record out.
//!
//! Each report says how long ago the last frame began, once the stall
//! watch knows the frame count (`crate::stall`), which also writes every
//! thread's stack to its file at the first write to address 0 (how a title
//! may end itself on purpose) or unhandled exception, waiting for it a few
//! seconds at most.
//!
//! With `MACBOX_MEMORY_TRACE=1` ([`gdk_core::memory_trace`]), an unhandled
//! exception also writes the history of title memory kept until then to a
//! file of its own beside the crash log (`memory-trace-<process>-<time>.log`),
//! after both records: the exception, the region of the address it names
//! and of each register, then the events.

use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_STACK_OVERFLOW, HMODULE,
    INVALID_HANDLE_VALUE,
};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, M128A, RtlLookupFunctionEntry,
    RtlVirtualUnwind, SetUnhandledExceptionFilter, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessorNumber, GetCurrentThreadStackLimits,
};

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// Frames listed per report.
pub(crate) const MAX_FRAMES: usize = 40;

/// Memory saved to files when a crash is reported: (address, length, file).
#[cfg(feature = "diagnostics")]
static SAVE: std::sync::OnceLock<Vec<(usize, usize, std::path::PathBuf)>> =
    std::sync::OnceLock::new();

/// Debugging aid: on a reported crash, also write each `[address, address
/// + len)` (readable title memory, e.g. an engine table) to its file.
#[cfg(feature = "diagnostics")]
pub fn save_on_crash(ranges: Vec<(usize, usize, std::path::PathBuf)>) {
    let _ = SAVE.set(ranges);
}

/// The file crash reports are appended to, besides being printed.
static LOG: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Read before installing the exception handler.
static LOG_FIRST_CHANCE_BREAKPOINTS: AtomicBool = AtomicBool::new(false);

/// Whether unhandled-exception reports list the memory at the registers;
/// `MACBOX_CRASH_MEMORY=0` turns it off.
static REGISTER_MEMORY: AtomicBool = AtomicBool::new(true);

std::thread_local! {
    /// Set while this thread lists the memory at the registers: a fault
    /// in the listing reports without one.
    static LISTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics: title `int3` asserts to step over and resume, the way a
/// debugger continues past one, to see how far init gets. Their RVAs in
/// the title image, from `MACBOX_SKIP_TITLE_INT3=1000,...`.
/// Every other assert still stops the run.
#[cfg(feature = "diagnostics")]
static SKIP_TITLE_INT3: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();

/// The RVAs in a `MACBOX_SKIP_TITLE_INT3` list (hex, `0x` optional,
/// comma-separated); entries that do not parse are left out.
#[cfg(any(feature = "diagnostics", test))]
fn skip_list(value: &str) -> Vec<u32> {
    value
        .split(',')
        .filter_map(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
        .collect()
}

/// Also appends every unhandled-exception report and panic to `file`, so a
/// crash can be read after the console is gone.
pub fn log_crashes_to(file: std::path::PathBuf) {
    // `MACBOX_CRASH_DUMP`: the dump's writer, parked beside the log.
    if let Some(dir) = file.parent() {
        crate::crash_dump::prepare(dir);
    }
    if LOG.set(file).is_ok() {
        let _ = HOST.set(host());
        let print = std::panic::take_hook();
        // To the file first, as everywhere here: the printer may symbolize
        // a backtrace or wait on a console another thread holds.
        std::panic::set_hook(Box::new(move |info| {
            append_to_log(&format!(
                "MacBox: panic on thread {:?}: {info}\n{}",
                std::thread::current().name().unwrap_or("?"),
                report_end()
            ));
            print(info);
        }));
    }
}

/// Appends a failure that is not an exception (the host GPU's) to the crash
/// log, with the title's last debug output, and prints it.
pub fn log_crash(text: &str) {
    let text = with_report_end(text);
    append_to_log(&text);
    say(&text);
}

/// Writes `text` to stderr and ignores a failure. `eprint!` panics when
/// the write fails (a pipe whose reader has gone, say), and a panic in an
/// exception handler aborts the process before the crash log has the
/// record. Through std's stderr still, so lines keep its lock (no
/// splicing with log lines) and its console conversion.
pub(crate) fn say(text: &str) {
    use std::io::Write;
    let _ = std::io::stderr().write_all(text.as_bytes());
}

/// [`say`] for a thread in an exception: to the handle itself, in one write.
/// A thread that faulted inside a print of its own still has std's stderr
/// borrowed, and std panics when it is asked for again; one that waits for its
/// lock could wait for ever. Lines may land inside another thread's.
fn say_in_fault(text: &str) {
    use std::io::Write;
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    let handle = std::io::stderr().as_raw_handle();
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return;
    }
    // SAFETY: the process's stderr handle, which is not closed here.
    let stderr = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_handle(handle) });
    let _ = (&*stderr).write_all(text.as_bytes());
}

/// The exception in one line on stderr, from the stack alone: the rest of a
/// report allocates, and waits for ever if the heap's lock is held or lost.
fn say_first(what: &str, code: i32, at: usize) {
    use std::io::Write;
    let mut line = [0u8; 160];
    let mut rest = &mut line[..];
    // SAFETY: a plain query (it reads the thread's own block).
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let _ = writeln!(
        rest,
        "MacBox: {what} {:#010x} on thread {thread} at {at:#x}, the report follows",
        code as u32
    );
    let len = 160 - rest.len();
    say_in_fault(std::str::from_utf8(&line[..len]).unwrap_or_default());
}

/// `text` as [`log_crash`] records it: then the host and the title's last
/// debug output.
pub(crate) fn with_report_end(text: &str) -> String {
    format!("{text}\n{}", report_end())
}

pub(crate) fn append_to_log(text: &str) {
    let Some(file) = LOG.get() else { return };
    let _ = append_record(file, text);
}

/// Held while a record is appended. Wine appends at the size `fstat` gives
/// and `pwrite`s there, so two threads appending at once can write over each
/// other's records. A bounded spin stands in for a lock: a thread that
/// faults while holding it delays a report but cannot stop it.
static APPENDING: AtomicBool = AtomicBool::new(false);
const APPEND_TRIES: u32 = 1 << 16;

fn append_record(file: &std::path::Path, text: &str) -> std::io::Result<()> {
    let held = (0..APPEND_TRIES).any(|_| {
        let won = APPENDING
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok();
        if !won {
            std::thread::yield_now();
        }
        won
    });
    let appended = append_once(file, text);
    if held {
        APPENDING.store(false, Ordering::Release);
    }
    appended
}

fn append_once(file: &std::path::Path, text: &str) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let record = format!("unix time {now}, process {}\n{text}\n", std::process::id());
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(file)?;
    // Formatting directly into the file can append fragments separately.
    // Use one append, with no lock to acquire from an exception handler.
    if file.write(record.as_bytes())? == record.len() {
        Ok(())
    } else {
        // Retrying a short write could put another report between its pieces.
        Err(Error::new(ErrorKind::WriteZero, "incomplete crash record append"))
    }
}

/// The title's last lines of debug output, kept for crash reports.
static SAID: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const SAID_LINES: usize = 8;

/// Keeps a line of the title's debug output for the next crash report.
pub fn note_title_output(line: &str) {
    if line.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_LINES {
        said.pop_front();
    }
    said.push_back(line.to_owned());
}

/// The kept lines, one per report line; nothing if another thread holds
/// them (it may be the one that faulted).
fn title_output() -> String {
    let Ok(said) = SAID.try_lock() else {
        return String::new();
    };
    said.iter()
        .map(|l| format!("  title said: {l}\n"))
        .collect()
}

/// The host's line in a crash report. Its CPU and Windows build decide what
/// title code runs (Intel CPUs lack some of the console's AMD-only
/// instructions) and which D3D12 runtime there is, so a report needs both.
/// Set along with the crash log, so a crash queries nothing.
static HOST: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// What ends a crash report: the host, then the title's last debug output.
fn report_end() -> String {
    let host = HOST.get().map_or("", String::as_str);
    format!("{host}{}", title_output())
}

/// The line [`HOST`] holds.
fn host() -> String {
    format!("  host: {}, Windows {}\n", cpu_name(), windows_version())
}

/// The CPU's brand string, e.g. `AMD Ryzen 7 5700X3D 8-Core Processor`.
fn cpu_name() -> String {
    use std::arch::x86_64::__cpuid;
    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return "an unnamed CPU".into();
    }
    let bytes: Vec<u8> = (0x8000_0002..=0x8000_0004)
        .flat_map(|leaf| {
            let r = __cpuid(leaf);
            [r.eax, r.ebx, r.ecx, r.edx]
        })
        .flat_map(u32::to_le_bytes)
        .collect();
    let padding = |c: char| c == '\0' || c.is_whitespace();
    let name = String::from_utf8_lossy(&bytes);
    name.trim_matches(padding).to_owned()
}

/// The running Windows as `major.minor.build`. `RtlGetVersion` gives the
/// real one; `GetVersionEx` gives what the executable's manifest declares.
fn windows_version() -> String {
    use windows_sys::Wdk::System::SystemServices::RtlGetVersion;
    use windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW;
    // SAFETY: a zeroed OSVERSIONINFOW is valid; its size field is set.
    let mut info: OSVERSIONINFOW = unsafe { std::mem::zeroed() };
    info.dwOSVersionInfoSize = size_of::<OSVERSIONINFOW>() as u32;
    // SAFETY: fills the structure passed, whose size it was told.
    if unsafe { RtlGetVersion(&mut info) } != 0 {
        return "of unknown version".into();
    }
    let (major, minor, build) = (info.dwMajorVersion, info.dwMinorVersion, info.dwBuildNumber);
    format!("{major}.{minor}.{build}")
}

/// The title's breakpoints a thread goes on behind
/// (`MACBOX_STEP_OVER=<hex offset>[,<hex offset>...]`, offsets into a title
/// image; off unless set), with how often each was met. The word `pool` in
/// the list is [`STEP_OVER_POOLS`].
///
/// A title may assert with `int3` before returning NULL when a fixed-size
/// allocator pool is exhausted. Stepping over that single byte lets the
/// caller receive NULL instead of terminating.
static STEP_OVER: std::sync::OnceLock<Vec<(usize, std::sync::atomic::AtomicU64)>> =
    std::sync::OnceLock::new();

/// `MACBOX_STEP_OVER=pool`: every breakpoint of a title image that is
/// followed by an instruction that zeroes a register (`xor r, r`) is
/// stepped over, without a list of places: that matches pool-allocator
/// exhaustion traps whose next instruction produces NULL.
static STEP_OVER_POOLS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// How often [`STEP_OVER_POOLS`] stepped over a trap.
static POOL_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the bytes behind an `int3` are `xor r, r` of one register with
/// itself (`31 /r` or `33 /r` with both fields the same, under any REX
/// prefix that extends both or neither).
fn zeroes_a_register(behind: &[u8]) -> bool {
    let (rex, rest) = match behind {
        [rex @ 0x40..=0x4f, rest @ ..] => (*rex, rest),
        rest => (0, rest),
    };
    // REX.R and REX.B must agree for the two fields to name one register.
    if (rex >> 2 & 1) != (rex & 1) {
        return false;
    }
    matches!(rest, [0x31 | 0x33, modrm, ..] if modrm >> 6 == 3 && (modrm >> 3 & 7) == (modrm & 7))
}

/// How many title images [`IMAGE_BASES`] has places for.
const IMAGES: usize = 256;

/// Where title images are mapped, for [`STEP_OVER`]'s offsets and
/// [`title_image_base`]: read by the exception handler, which takes no lock.
/// 0 is an empty place.
static IMAGE_BASES: [std::sync::atomic::AtomicUsize; IMAGES] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; IMAGES];

/// The ends of the images of [`IMAGE_BASES`], place by place.
static IMAGE_ENDS: [std::sync::atomic::AtomicUsize; IMAGES] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; IMAGES];

/// A title image of `size` bytes was mapped at `base`.
pub(crate) fn note_image(base: usize, size: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    if IMAGE_BASES.iter().any(|b| b.load(Relaxed) == base) {
        return;
    }
    for (place, end) in IMAGE_BASES.iter().zip(&IMAGE_ENDS) {
        if place.compare_exchange(0, base, Relaxed, Relaxed).is_ok() {
            end.store(base + size, Relaxed);
            return;
        }
    }
    tracing::warn!(IMAGES, "too many title images: threads that start in this one cannot be suspended");
}

/// The title image at `base` is about to be unmapped.
pub(crate) fn forget_image(base: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    for (place, end) in IMAGE_BASES.iter().zip(&IMAGE_ENDS) {
        if place.load(Relaxed) == base {
            // The place is free for another image once its base is 0.
            end.store(0, Relaxed);
            place.store(0, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The base of the title image `address` lies in, if any. Takes no lock: a
/// thread the title has stopped may hold it.
pub(crate) fn title_image_base(address: usize) -> Option<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    IMAGE_BASES.iter().zip(&IMAGE_ENDS).find_map(|(base, end)| {
        let base = base.load(Relaxed);
        (base != 0 && (base..end.load(Relaxed)).contains(&address)).then_some(base)
    })
}

/// Whether the exception is a breakpoint of [`STEP_OVER`]: then the thread
/// continues behind it.
///
/// # Safety
/// `info` comes from the system, for an exception being dispatched.
unsafe fn step_over(info: *mut EXCEPTION_POINTERS) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(list) = STEP_OVER
        .get()
        .filter(|l| !l.is_empty() || STEP_OVER_POOLS.load(Relaxed))
    else {
        return false;
    };
    // SAFETY: the system passes valid exception pointers.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_BREAKPOINT {
        return false;
    }
    let at = record.ExceptionAddress as usize;
    let named = list.iter().find(|(offset, _)| {
        at.checked_sub(*offset)
            .is_some_and(|base| base != 0 && IMAGE_BASES.iter().any(|b| b.load(Relaxed) == base))
    });
    let (offset, n) = if let Some((offset, count)) = named {
        (*offset, count.fetch_add(1, Relaxed) + 1)
    } else {
        if !STEP_OVER_POOLS.load(Relaxed) {
            return false;
        }
        // In a title image, with the bytes behind it in the same image.
        let Some(base) = IMAGE_BASES
            .iter()
            .zip(&IMAGE_ENDS)
            .map(|(b, e)| (b.load(Relaxed), e.load(Relaxed)))
            .find(|&(b, e)| b != 0 && at >= b && at + 4 <= e)
            .map(|(b, _)| b)
        else {
            return false;
        };
        // SAFETY: four bytes of a mapped image's code, where the thread just ran.
        let code = unsafe { std::slice::from_raw_parts(at as *const u8, 4) };
        if code[0] != 0xcc || !zeroes_a_register(&code[1..]) {
            return false;
        }
        (at - base, POOL_STEPS.fetch_add(1, Relaxed) + 1)
    };
    // SAFETY: the faulting thread's context, for the exception being dispatched.
    let ctx = unsafe { &mut *(*info).ContextRecord };
    if ctx.Rip as usize == at {
        ctx.Rip += 1;
    }
    if n <= 3 || n.is_power_of_two() {
        tracing::warn!(
            offset = format_args!("{offset:#x}"),
            n,
            "stepped over the title's breakpoint (MACBOX_STEP_OVER): the code behind the trap goes on"
        );
    }
    true
}

/// Installs the handlers; call once before running title code.
pub fn report_crashes() {
    gdk_core::memory_trace::init();
    STEP_OVER.get_or_init(|| {
        let asked = std::env::var("MACBOX_STEP_OVER").unwrap_or_default();
        if asked
            .split(',')
            .any(|o| o.trim().eq_ignore_ascii_case("pool"))
        {
            STEP_OVER_POOLS.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        asked
            .split(',')
            .filter_map(|o| usize::from_str_radix(o.trim().trim_start_matches("0x"), 16).ok())
            .filter(|&o| o != 0)
            .map(|o| (o, std::sync::atomic::AtomicU64::new(0)))
            .collect()
    });
    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        unsafe { report_unhandled(info) };
        EXCEPTION_CONTINUE_SEARCH
    }
    LOG_FIRST_CHANCE_BREAKPOINTS.store(
        cfg!(feature = "diagnostics")
            && std::env::var_os("MACBOX_CRASH_BREAKPOINTS").is_some_and(|value| value == "1"),
        Ordering::Relaxed,
    );
    REGISTER_MEMORY.store(
        std::env::var_os("MACBOX_CRASH_MEMORY").is_none_or(|value| value != "0"),
        Ordering::Relaxed,
    );
    #[cfg(feature = "diagnostics")]
    SKIP_TITLE_INT3.get_or_init(|| {
        std::env::var("MACBOX_SKIP_TITLE_INT3").map(|v| skip_list(&v)).unwrap_or_default()
    });
    // SAFETY: registers handlers that only read the exception they are
    // given; the title's own filter, once it sets one, takes the place of
    // ours and calls `report_unhandled` first.
    unsafe {
        AddVectoredExceptionHandler(0, Some(handler));
        SetUnhandledExceptionFilter(Some(filter));
    }
}

/// What the vectored handler reports as it happens.
const FATAL: [i32; 6] = [
    EXCEPTION_ACCESS_VIOLATION,
    EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_PRIV_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO,
    EXCEPTION_STACK_OVERFLOW,
    EXCEPTION_BREAKPOINT,
];

/// Console CPUs are Zen 2: titles use AMD-only instructions Intel CPUs
/// lack. Does their job instead: `clzero` (`0f 01 fc`) zeroes the 64-byte
/// line at `rax` (see [`clzero`] for the loops around it);
/// `monitorx`/`mwaitx` (`0f 01 fa`/`fb`) are wait hints, so a spin loop
/// around them works with mwaitx as a yield; `rdpru` (`0f 01 fd`) reads
/// MPERF (`ecx` 0) or APERF (1), cycles at the nominal and the actual
/// frequency, and gets the time-stamp counter for both: a core that never
/// changes frequency. Each site but `clzero` and `clwb` loops is then
/// rewritten to run natively (see [`crate::rewrite`]): `monitorx` as a NOP,
/// `mwaitx` as `pause`, `rdpru` as `rdtsc`, `clwb` as a jump over it and
/// `insertq` as a jump to its translation (see [`crate::insertq`]).
///
/// `rdpid` (see [`rdpid`]) is no AMD-only instruction, but Zen 2 has it and
/// CPUs before it (Intel before Ice Lake) may not: where it traps, its
/// register gets the processor number `GetCurrentProcessorNumber` gives, so
/// it agrees with the title's own calls of that. It keeps its trap (each
/// costs tens of microseconds under Wine on Rosetta); the first and every
/// power-of-two trap is logged, so a hot site shows.
unsafe fn emulate_amd_only(info: *mut EXCEPTION_POINTERS) -> bool {
    use crate::rewrite::{Effect, rewrite};
    use gdk_core::amd_traps::{Kind, count};
    // SAFETY: the system passes valid exception pointers; the faulting
    // instruction's bytes are readable, as the CPU just fetched them.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        let context = &mut *(*info).ContextRecord;
        if record.ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION {
            return false;
        }
        if crate::rewrite::trapped(context) {
            return true;
        }
        let at = context.Rip as usize;
        let code = context.Rip as *const u8;
        match code.cast::<[u8; 3]>().read_unaligned() {
            [0x0f, 0x01, 0xfc] => return clzero(context),
            old @ [0x0f, 0x01, 0xfa] => {
                count(Kind::Monitorx);
                rewrite(at, &old, "monitorx", || Some((vec![0x0f, 0x1f, 0x00], Effect::Skip(3))));
            }
            old @ [0x0f, 0x01, 0xfb] => {
                count(Kind::Mwaitx);
                std::thread::yield_now();
                rewrite(at, &old, "mwaitx", || Some((vec![0xf3, 0x90, 0x90], Effect::Skip(3))));
            }
            old @ [0x0f, 0x01, 0xfd] => {
                count(Kind::Rdpru);
                read_counter(context);
                rewrite(at, &old, "rdpru", || Some((vec![0x0f, 0x31, 0x90], Effect::Counter)));
            }
            _ => {
                // Only bytes inside the faulting instruction's page are read: the next page may
                // not be mapped.
                let room = 0x1000 - (context.Rip as usize & 0xfff);
                let mut bytes = [0u8; 32];
                let n = room.min(bytes.len());
                std::ptr::copy_nonoverlapping(code, bytes.as_mut_ptr(), n);
                if let Some((register, len)) = rdpid(&bytes[..n]) {
                    *gpr(context, register) = u64::from(GetCurrentProcessorNumber());
                    context.Rip += len as u64;
                    count(Kind::Rdpid);
                    let traps = RDPID_TRAPS.fetch_add(1, Ordering::Relaxed) + 1;
                    if traps.is_power_of_two() {
                        tracing::warn!(
                            traps,
                            at = %locate(at),
                            "emulated rdpid where it trapped (the host CPU lacks it)"
                        );
                    }
                    return true;
                }
                if let Some(pass) = clwb_loop(&bytes[..n])
                    && let Some(end) =
                        clwb_loop_end(*gpr(context, pass.base), *gpr(context, pass.limit))
                {
                    // A whole write-back loop in one exception (see `clwb_loop`).
                    let limit = *gpr(context, pass.limit);
                    *gpr(context, pass.base) = end;
                    let flags = cmp_flags(end, limit);
                    context.EFlags = context.EFlags & !CMP_FLAGS | flags;
                    context.Rip += pass.len as u64;
                    count(Kind::ClwbLoop);
                    return true;
                }
                if let Some(len) = clwb_len(&bytes[..n]) {
                    // A write-back hint: the PC's memory is coherent, so it has nothing to do.
                    context.Rip += len as u64;
                    count(Kind::ClwbLine);
                    rewrite(at, &bytes[..len], "clwb", || {
                        Some((vec![0xeb, len as u8 - 2], Effect::Skip(len as u8)))
                    });
                    return true;
                }
                let Some(len) = sse4a(code, &mut context.Anonymous.FltSave.XmmRegisters) else {
                    return false;
                };
                context.Rip += len as u64;
                // sse4a took it: 66 or f2, an optional REX, 0f, then 78 or 79.
                let opcode = bytes[if bytes[1] & 0xf0 == 0x40 { 3 } else { 2 }];
                count(match (bytes[0], opcode) {
                    (0x66, 0x78) => Kind::ExtrqImmediate,
                    (0x66, _) => Kind::ExtrqRegister,
                    (_, 0x78) => Kind::InsertqImmediate,
                    _ => Kind::InsertqRegister,
                });
                if let Some(i) = crate::insertq::decode(&bytes[..n]) {
                    rewrite(at, &bytes[..i.len], "insertq", || {
                        let to = crate::insertq::translate(at, i)?;
                        Some((crate::masked::jump(at as u64, 5, to)?, Effect::Jump(to)))
                    });
                }
                return true;
            }
        }
        context.Rip += 3;
    }
    true
}

/// `rdpid` traps emulated so far.
static RDPID_TRAPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `rdpid r64` (`f3 [rex] 0f c7 /7`, a register operand), which reads the
/// processor's `TSC_AUX`: the register it writes (REX.B extends it) and
/// the instruction's length, or `None` for anything else. Without `f3` the
/// encoding is `rdseed`; `f3` with `/6` is `senduipi`, and the memory forms
/// are other instructions.
fn rdpid(code: &[u8]) -> Option<(u8, usize)> {
    let (rex, at) = match *code.get(1)? {
        rex @ 0x40..=0x4f => (rex, 2),
        _ => (0, 1),
    };
    if *code.first()? != 0xf3 || code.get(at..at + 2)? != [0x0f, 0xc7] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    if modrm >> 6 != 3 || (modrm >> 3) & 7 != 7 {
        return None;
    }
    Some((modrm & 7 | (rex & 1) << 3, at + 3))
}

/// `rdpru` (`0f 01 fd`) on `context`: the time-stamp counter for MPERF
/// (`ecx` 0) and APERF (1), 0 for others, in `edx:eax`. Flags are left as
/// they are: a Zen 3 changes none, for known counters or not (measured in
/// user mode).
pub(crate) fn read_counter(context: &mut CONTEXT) {
    let known = context.Rcx as u32 <= 1;
    // SAFETY: rdtsc is on every x86-64 CPU.
    let cycles = if known { unsafe { std::arch::x86_64::_rdtsc() } } else { 0 };
    context.Rax = cycles & 0xffff_ffff;
    context.Rdx = cycles >> 32;
}

/// `clwb m8` (`66 [rex] 0f ae /6`, a memory operand), which Intel CPUs before
/// Ice Lake lack: its length, or `None` for any other instruction.
fn clwb_len(code: &[u8]) -> Option<usize> {
    let at = if *code.get(1)? & 0xf0 == 0x40 { 2 } else { 1 };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || (modrm >> 3) & 7 != 6 {
        return None;
    }
    let mut len = at + 3;
    let mut base = rm;
    if rm == 4 {
        base = *code.get(len)? & 7;
        len += 1;
    }
    len += match mode {
        0 if rm == 5 || (rm == 4 && base == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    (len <= code.len()).then_some(len)
}

/// A `clwb` write-back loop as the title's compilers build it, one cache line a
/// pass (`base` and `limit` any registers):
///
/// ```text
/// top: clwb [base]
///      add  base, 0x40
///      cmp  base, limit
///      jbe  top
/// ```
///
/// An exception costs about a microsecond and the title writes back whole
/// buffers this way while it loads, so the loop is done in one: `clwb` has
/// nothing to do on the PC, `base` ends past `limit` as the last pass leaves it.
struct ClwbLoop {
    base: u8,
    limit: u8,
    /// Bytes from `clwb` to the instruction after `jbe`.
    len: usize,
}

/// The `base` value left after a `clwb_loop` finishes without wrapping past
/// `u64::MAX`, or `None` if `add base, 0x40` would overflow or wrap (in which
/// case we fall through to single-instruction `clwb` emulation).
fn clwb_loop_end(base: u64, limit: u64) -> Option<u64> {
    let step = if base <= limit {
        ((limit - base) / 64 + 1).checked_mul(64)?
    } else {
        64
    };
    let end = base.checked_add(step)?;
    (end > limit).then_some(end)
}

fn clwb_loop(code: &[u8]) -> Option<ClwbLoop> {
    // clwb [base]: 66 [40|41] 0f ae, ModRM mod 00, reg 6, no SIB or displacement.
    let (rex, at) = match code.get(1)? {
        0x40 | 0x41 => (code[1], 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | (rex & 1) << 3;
    // add base, 0x40: REX.W(+B) 83 /0 ib.
    let add = at + 3;
    if *code.get(add..add + 4)? != [0x48 | base >> 3, 0x83, 0xc0 | (base & 7), 0x40] {
        return None;
    }
    // cmp base, limit: REX.W 39 /r with base in r/m.
    let cmp = add + 4;
    let &[cmp_rex @ 0x48..=0x4f, 0x39, cmp_modrm] = code.get(cmp..cmp + 3)? else {
        return None;
    };
    if cmp_modrm >> 6 != 3 || (cmp_modrm & 7 | (cmp_rex & 1) << 3) != base {
        return None;
    }
    let limit = (cmp_modrm >> 3) & 7 | (cmp_rex & 4) << 1;
    // jbe top.
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    (limit != base).then_some(ClwbLoop { base, limit, len })
}

/// Where `code` has a [`clwb_loop`]: the offset of its `clwb` and that
/// instruction's length (66, an optional REX, 0f ae, ModRM).
fn clwb_loop_sites(code: &[u8]) -> Vec<(usize, usize)> {
    (0..code.len())
        .filter(|&at| code[at] == 0x66)
        .filter_map(|at| {
            clwb_loop(&code[at..(at + 32).min(code.len())])?;
            Some((at, if matches!(code[at + 1], 0x40 | 0x41) { 5 } else { 4 }))
        })
        .collect()
}

/// Turns the `clwb` of every [`clwb_loop`] in the executable sections of
/// the image mapped at `base` into a NOP of its length, and returns how
/// many, and how many loops it found but refused. Under Rosetta `clwb`
/// faults and each loop costs an exception (~300 us through Wine): a
/// title writing back whole buffers while it loads ran ~15,000 a second on
/// job threads and crawled. The loop's `add`/`cmp`/`jbe` stay, so its
/// registers end as before. Before any title thread runs.
///
/// Bytes are only taken for a loop where they are one: the loop lies
/// inside a function the image's `.pdata` names (`RtlLookupFunctionEntry`),
/// and decoding that function from its start lands on the `clwb` (see
/// [`decodes_to`]), or, with no `.pdata` entry, inside a leaf function as
/// [`in_a_leaf`] finds one; so the pattern is not data in a code section or
/// bytes inside another instruction. Any other loop is refused and keeps
/// its trap, where the emulation does the whole loop at once: a title
/// whose leaf loops were left to trap on every call hung loading a save.
pub fn nop_clwb_loops(base: u64, info: &gdk_pe::ImageInfo) -> (usize, usize) {
    use gdk_pe::layout::section_flags::MEM_EXECUTE;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut sites = Vec::new();
    for s in info.sections.iter().filter(|s| s.characteristics & MEM_EXECUTE != 0) {
        let start = base + u64::from(s.rva);
        let len = s.virtual_size.min(s.file_size) as usize;
        // SAFETY: the mapped section, readable code.
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        for (at, n) in clwb_loop_sites(code) {
            let Some(pass) = clwb_loop(&code[at..(at + 32).min(code.len())]) else {
                continue;
            };
            sites.push((start + at as u64, n, pass.len, code));
        }
    }
    let found = sites.len();
    sites.retain(|&(at, _, len, code)| {
        let section = code.as_ptr() as u64;
        in_a_function(at, len) || in_a_leaf(code, section, at)
    });
    let refused = found - sites.len();
    let mut patched = 0;
    for (at, n, _, _) in sites {
        const NOP4: [u8; 4] = [0x0f, 0x1f, 0x40, 0x00];
        const NOP5: [u8; 5] = [0x0f, 0x1f, 0x44, 0x00, 0x00];
        let site = at as *mut u8;
        let mut old = 0;
        // SAFETY: the title's code, writable for the moment of the
        // write, before any title thread runs.
        unsafe {
            if VirtualProtect(site.cast(), n, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                continue;
            }
            let nop: &[u8] = if n == 5 { &NOP5 } else { &NOP4 };
            std::ptr::copy_nonoverlapping(nop.as_ptr(), site, n);
            VirtualProtect(site.cast(), n, old, &mut old);
        }
        patched += 1;
    }
    if found != 0 {
        // SAFETY: flushes the whole instruction cache of our process.
        unsafe { FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0) };
        tracing::info!(
            base = format_args!("{base:#x}"),
            patched,
            refused,
            "clwb write-back loops made NOPs (refused: not where a .pdata or padded leaf function decodes to)"
        );
    }
    (patched, refused)
}

/// Whether the `len` bytes at `at` lie inside one function of the
/// `.pdata` tables the loader registered, and decoding that function (or
/// its chained part) from its start lands on `at`.
fn in_a_function(at: u64, len: usize) -> bool {
    let mut image = 0;
    // SAFETY: looks up the function table entry covering `at`; nothing
    // keeps a reference to the entry past this call.
    let entry = unsafe { RtlLookupFunctionEntry(at, &mut image, null_mut()) };
    if entry.is_null() {
        return false;
    }
    // SAFETY: a non-null entry belongs to `image`, which the lookup wrote.
    let (begin, end) = unsafe {
        (
            image + u64::from((*entry).BeginAddress),
            image + u64::from((*entry).EndAddress),
        )
    };
    if at < begin || at + len as u64 > end {
        return false;
    }
    // SAFETY: the function's bytes up to `at`, mapped code of the image.
    let code = unsafe { std::slice::from_raw_parts(begin as *const u8, (at - begin) as usize) };
    decodes_to(code, begin, at)
}

/// Whether the loop at `at` (in `section`, which starts at `section_at`),
/// which no `.pdata` function covers, lies in a leaf function: one that
/// starts just after `int3` padding, on a 16-byte boundary, at most 4 KiB
/// before it, which no `.pdata` function covers either, and decoding from
/// that start lands on `at`. Compilers pad between functions with `int3`;
/// a match in data or inside another instruction is not reached so.
fn in_a_leaf(section: &[u8], section_at: u64, at: u64) -> bool {
    let covered = |address: u64| {
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `address`;
        // nothing keeps a reference to it.
        !unsafe { RtlLookupFunctionEntry(address, &mut image, null_mut()) }.is_null()
    };
    if covered(at) {
        return false;
    }
    let offset = (at - section_at) as usize;
    let floor = offset.saturating_sub(4096);
    let Some(pad) = section[floor..offset].iter().rposition(|&b| b == 0xcc) else {
        return false;
    };
    let start = floor + pad + 1;
    let from = section_at + start as u64;
    from.is_multiple_of(16) && !covered(from) && decodes_to(&section[start..offset], from, at)
}

/// Whether decoding `code` (at address `from`) instruction by instruction
/// reaches `to` exactly: an instruction starts there.
fn decodes_to(code: &[u8], from: u64, to: u64) -> bool {
    use iced_x86::{Decoder, DecoderOptions, Instruction};
    let mut decoder = Decoder::with_ip(64, code, from, DecoderOptions::NONE);
    let mut ins = Instruction::default();
    while decoder.can_decode() && decoder.ip() < to {
        decoder.decode_out(&mut ins);
        if ins.is_invalid() {
            return false;
        }
    }
    decoder.ip() == to
}

/// `clzero` at `context.Rip`. An exception costs about a microsecond and
/// titles clear tens of kilobytes at a time, a line per pass, so the two
/// loops compilers build around the instruction are done whole in one
/// exception, leaving registers and flags as their last pass would (`a`
/// and `b` any registers but `rax`):
///
/// ```text
/// top: clzero                 top: mov rax, a
///      add rax, 0x40               add a, 0x40
///      cmp rax, b                  clzero
///      jb  top                     cmp a, b
///                                  jb  top
/// ```
///
/// Anything else around it is one line and the next instruction.
///
/// # Safety
/// `context` is the state of a thread that faulted at a `clzero`; the
/// lines its registers name are the title's to zero.
unsafe fn clzero(context: &mut CONTEXT) -> bool {
    // SAFETY: (every use) a line the title asked to zero.
    let zero = |rax: u64| unsafe { ((rax & !63) as *mut u8).write_bytes(0, 64) };
    let at = context.Rip as usize;
    // The loops' other instructions are read only where that stays inside
    // the faulting instruction's page (the next one may not be mapped).
    let page = at & 0xfff;
    if page + 12 <= 0x1000 {
        // SAFETY: inside the page the CPU fetched the instruction from.
        let after = unsafe { &*((at + 3) as *const [u8; 9]) };
        if let [0x48, 0x83, 0xc0, 0x40, cmp @ .., 0x72, 0xf4] = after
            && let Some((0, limit)) = compare_registers(cmp)
            && limit != 0
        {
            let limit = *gpr(context, limit);
            loop {
                zero(context.Rax);
                context.Rax = context.Rax.wrapping_add(0x40);
                if context.Rax >= limit {
                    break;
                }
            }
            context.EFlags = context.EFlags & !CMP_FLAGS | cmp_flags(context.Rax, limit);
            context.Rip += 12;
            gdk_core::amd_traps::count(gdk_core::amd_traps::Kind::ClzeroLoop);
            return true;
        }
    }
    if (7..=0x1000 - 8).contains(&page) {
        // SAFETY: inside the page the CPU fetched the instruction from.
        let (before, after) =
            unsafe { (&*((at - 7) as *const [u8; 7]), &*((at + 3) as *const [u8; 5])) };
        if let [rex @ (0x48 | 0x4c), 0x89, load, add_rex @ (0x48 | 0x49), 0x83, add, 0x40] = *before
            && let [cmp @ .., 0x72, 0xf1] = after
            && let Some((a, b)) = compare_registers(cmp)
            && load & 0xc7 == 0xc0
            && a == (load >> 3) & 7 | (rex & 4) << 1
            && add & 0xf8 == 0xc0
            && a == add & 7 | (add_rex & 1) << 3
            && a != 0
            && b != 0
        {
            let limit = *gpr(context, b);
            loop {
                zero(context.Rax);
                let next = *gpr(context, a);
                if next >= limit {
                    break;
                }
                context.Rax = next;
                *gpr(context, a) = next.wrapping_add(0x40);
            }
            context.EFlags =
                context.EFlags & !CMP_FLAGS | cmp_flags(*gpr(context, a), limit);
            context.Rip += 8;
            gdk_core::amd_traps::count(gdk_core::amd_traps::Kind::ClzeroLoop);
            return true;
        }
    }
    zero(context.Rax);
    context.Rip += 3;
    gdk_core::amd_traps::count(gdk_core::amd_traps::Kind::ClzeroLine);
    true
}

/// `cmp rm, reg` between 64-bit registers (`REX.W 39 /r`): (`rm`, `reg`).
fn compare_registers(code: &[u8]) -> Option<(u8, u8)> {
    let &[rex @ 0x48..=0x4f, 0x39, modrm] = code else {
        return None;
    };
    (modrm >> 6 == 3).then_some((modrm & 7 | (rex & 1) << 3, (modrm >> 3) & 7 | (rex & 4) << 1))
}

/// The general register numbered `n` as instructions encode it.
fn gpr(context: &mut CONTEXT, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut context.Rax,
        1 => &mut context.Rcx,
        2 => &mut context.Rdx,
        3 => &mut context.Rbx,
        4 => &mut context.Rsp,
        5 => &mut context.Rbp,
        6 => &mut context.Rsi,
        7 => &mut context.Rdi,
        8 => &mut context.R8,
        9 => &mut context.R9,
        10 => &mut context.R10,
        11 => &mut context.R11,
        12 => &mut context.R12,
        13 => &mut context.R13,
        14 => &mut context.R14,
        _ => &mut context.R15,
    }
}

/// The status flags `cmp a, b` leaves (CF, PF, AF, ZF, SF, OF) as `EFLAGS` bits.
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}
const CMP_FLAGS: u32 = 0x8d5;

/// SSE4a's `extrq`/`insertq` (register forms, the only ones there are) on
/// the saved XMM registers; returns the instruction's length.
unsafe fn sse4a(code: *const u8, xmm: &mut [M128A; 16]) -> Option<usize> {
    // SAFETY: the caller's code bytes are readable up to the instruction's end.
    let b = |i: usize| unsafe { code.add(i).read() };
    let prefix = b(0);
    let (rex, at) = if b(1) & 0xf0 == 0x40 {
        (b(1), 2)
    } else {
        (0, 1)
    };
    if !matches!(prefix, 0x66 | 0xf2) || b(at) != 0x0f || !matches!(b(at + 1), 0x78 | 0x79) {
        return None;
    }
    let modrm = b(at + 2);
    if modrm >> 6 != 3 {
        return None;
    }
    let dst = usize::from((modrm >> 3) & 7 | (rex & 4) << 1);
    let src = usize::from(modrm & 7 | (rex & 1) << 3);
    let immediate = b(at + 1) == 0x78;
    let (fields, len) = if immediate {
        ((b(at + 3), b(at + 4)), at + 5)
    } else {
        // extrq reads its fields from src's low half, insertq from its high.
        let f = if prefix == 0x66 {
            xmm[src].Low
        } else {
            xmm[src].High as u64
        };
        ((f as u8, (f >> 8) as u8), at + 3)
    };
    let (n, at_bit) = (u32::from(fields.0 & 63), u32::from(fields.1 & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if prefix == 0x66 {
        // extrq: register form takes its fields from src, works on dst.
        if immediate && (modrm >> 3) & 7 != 0 {
            return None;
        }
        let target = if immediate { src } else { dst };
        xmm[target].Low = (xmm[target].Low >> at_bit) & mask;
    } else {
        let value = (xmm[src].Low & mask) << at_bit;
        xmm[dst].Low = xmm[dst].Low & !(mask << at_bit) | value;
    }
    Some(len)
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // First: the stall watch's dumps leave this thread alone for a while.
    // SAFETY: a plain query (it reads the thread's own block).
    gdk_core::exceptions::mark(unsafe {
        windows_sys::Win32::System::Threading::GetCurrentThreadId()
    });
    // A trap of the title's that `MACBOX_STEP_OVER` lets it go on behind.
    // SAFETY: the system passes valid exception pointers.
    if unsafe { step_over(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { emulate_amd_only(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: as above.
    let code = unsafe { (*(*info).ExceptionRecord).ExceptionCode };
    #[cfg(feature = "diagnostics")]
    if code == EXCEPTION_BREAKPOINT
        && let Some(list) = SKIP_TITLE_INT3.get()
        && !list.is_empty()
    {
        // SAFETY: the context record is valid.
        let rip = unsafe { (*(*info).ContextRecord).Rip } as usize;
        if let Some(base) = title_image_base(rip)
            && let Ok(rva) = u32::try_from(rip - base)
            && list.contains(&rva)
        {
            // Logged every time, so a log never hides a patched run.
            tracing::warn!(rva = format_args!("{rva:#x}"), "stepped over a title int3 (MACBOX_SKIP_TITLE_INT3)");
            // Step over the one-byte `int3` and resume, the way a debugger
            // continues past an assert. SAFETY: the context record is valid.
            unsafe { (*(*info).ContextRecord).Rip += 1 };
            return -1; // EXCEPTION_CONTINUE_EXECUTION
        }
    }
    if FATAL.contains(&code) {
        let to_file =
            code == EXCEPTION_BREAKPOINT && LOG_FIRST_CHANCE_BREAKPOINTS.load(Ordering::Relaxed);
        // SAFETY: as above.
        unsafe { report("first-chance exception", info, to_file, false) };
    }
    // SAFETY: as above.
    if writes_zero(unsafe { &*(*info).ExceptionRecord }) {
        // A write to address 0: no bug writes exactly there, a title ending
        // itself on purpose does (a watchdog that saw its frames stop). Every
        // thread's stack, before a handler of the title's takes over.
        stacks_at_crash("the first write to address 0");
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// Whether `record` is an access violation writing address 0.
fn writes_zero(record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD) -> bool {
    record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && record.ExceptionInformation[0] == 1
        && record.ExceptionInformation[1] == 0
}

/// Has the stall watch write every thread's stack, once a run, and says
/// where (`why` names the moment).
fn stacks_at_crash(why: &'static str) {
    if let Some(path) = crate::stall::dump_for_crash(why) {
        let text = format!(
            "MacBox: every thread's stack at {why} is in {}\n",
            path.display()
        );
        append_to_log(&text);
        say_in_fault(&text);
    }
}

/// For an unhandled-exception filter: reports the exception that is about
/// to end the process, and appends it to the crash log.
///
/// # Safety
/// `info` comes from the system, for an exception being dispatched.
pub unsafe fn report_unhandled(info: *const EXCEPTION_POINTERS) {
    // SAFETY: forwarded from the caller.
    unsafe { report("unhandled exception", info, true, true) };
    stacks_at_crash("the first unhandled exception");
    // Last, after the text records are out: with `MACBOX_CRASH_DUMP`, a
    // memory dump, waited for with a bound.
    // SAFETY: the system's exception pointers.
    let record = unsafe { &*(*info).ExceptionRecord };
    let comment = format!(
        "MacBox: unhandled exception {:#010x} at {}",
        record.ExceptionCode as u32,
        locate(record.ExceptionAddress as usize)
    );
    // SAFETY: forwarded from the caller; this thread stays here meanwhile.
    if let Some(line) = unsafe { crate::crash_dump::write(info, comment) } {
        let line = format!("{line}\n");
        append_to_log(&line);
        say_in_fault(&line);
    }
}

/// The bytes at `at` as hex, as many as the longest x86 instruction (15),
/// but none past the end of `at`'s page: the next page may not be mapped.
/// For an instruction the CPU refused, they name it (`0f 01 fd` is
/// `rdpru`), which the address alone does not.
///
/// # Safety
/// `at`'s page is readable.
unsafe fn instruction_bytes(at: usize) -> String {
    let n = (0x1000 - (at & 0xfff)).min(15);
    // SAFETY: `n` bytes from `at` stay inside its page, which the caller
    // says is readable.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, n) };
    let hex: Vec<_> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    hex.join(" ")
}

/// MSVC's code for a C++ `throw`, and its magic first parameter.
const CPP_EXCEPTION: i32 = 0xE06D_7363_u32 as i32;
const CPP_MAGIC: usize = 0x1993_0520;

/// Most catchable types a throw is taken to list: a count past it is not
/// a live throw's.
const MAX_CATCHABLE_TYPES: usize = 64;
/// Longest type name and message read, in bytes.
const MAX_TYPE_NAME: usize = 1024;
const MAX_MESSAGE: usize = 4096;

/// What a C++ throw threw: the decorated name of its type, then its value
/// where that names the cause (an integer, e.g. an HRESULT; a standard
/// exception's message). `p` are the throw's parameters (`p[0]` the
/// magic). Every read is checked ([`read_u32`]): a throw whose metadata is
/// missing or spoiled (`throw;` with no exception active raises all zeros)
/// gives None, and an object or message that cannot be read is left out,
/// instead of a fault inside the crash report, which would lose it.
fn thrown(p: &[usize]) -> Option<String> {
    // The throw's ThrowInfo at `p[2]`, its RVAs relative to `p[3]`:
    // catchable type array at +12 (count, then type RVAs), each type's
    // descriptor at +4, whose decorated name starts at +16; the object is
    // at `p[1]`.
    let [_, object, info, base, ..] = *p else {
        return None;
    };
    if info == 0 || base == 0 {
        return None;
    }
    let rva = |at: usize| read_u32(at).filter(|&v| v != 0).map(|v| v as usize);
    let types = base.checked_add(rva(info.checked_add(12)?)?)?;
    let count = read_u32(types)? as usize;
    if !(1..=MAX_CATCHABLE_TYPES).contains(&count) {
        return None;
    }
    let name = |i: usize| {
        let entry = types.checked_add(4 + 4 * i)?;
        let catchable = base.checked_add(rva(entry)?)?;
        let descriptor = base.checked_add(rva(catchable.checked_add(4)?)?)?;
        read_cstr(descriptor.checked_add(16)?, MAX_TYPE_NAME)
    };
    let first = name(0)?;
    let value = match first.as_str() {
        // int, unsigned, long (HRESULT), unsigned long
        ".H" | ".I" | ".J" | ".K" if object != 0 => read_u32(object)
            .map(|v| format!(" = {v:#010x}"))
            .unwrap_or_default(),
        // std::exception keeps its message after the table pointer.
        _ if object != 0
            && (0..count).any(|i| name(i).as_deref() == Some(".?AVexception@std@@")) =>
        {
            object
                .checked_add(8)
                .and_then(read_usize)
                .filter(|&message| message != 0)
                .and_then(|message| read_cstr(message, MAX_MESSAGE))
                .map(|text| format!(": {text}"))
                .unwrap_or_default()
        }
        _ => String::new(),
    };
    Some(format!("{first}{value}"))
}

/// The `u32` at `at`, if it can be read.
fn read_u32(at: usize) -> Option<u32> {
    let bytes = (at != 0 && readable(at, 4)).then(|| copy(at, 4))??;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

/// The pointer-sized word at `at`, if it can be read.
fn read_usize(at: usize) -> Option<usize> {
    let bytes = (at != 0 && readable(at, 8)).then(|| copy(at, 8))??;
    Some(u64::from_le_bytes(bytes.try_into().ok()?) as usize)
}

/// The NUL-terminated string at `at`, read a page at a time: None if
/// memory stops reading before its NUL; cut at `max` bytes with `...`.
fn read_cstr(at: usize, max: usize) -> Option<String> {
    if at == 0 {
        return None;
    }
    let mut text = Vec::new();
    let mut cur = at;
    while text.len() < max {
        let take = (max - text.len()).min(0x1000 - (cur & 0xfff));
        let bytes = readable(cur, take).then(|| copy(cur, take))??;
        if let Some(nul) = bytes.iter().position(|&b| b == 0) {
            text.extend_from_slice(&bytes[..nul]);
            return Some(String::from_utf8_lossy(&text).into_owned());
        }
        text.extend_from_slice(&bytes);
        cur = cur.checked_add(take)?;
    }
    Some(format!("{}...", String::from_utf8_lossy(&text)))
}

/// Prints the report of an exception, and appends it to the crash log when
/// `to_file`; with `memory` (unhandled ones), then the memory at its
/// registers ([`register_memory`]) as a second record, and the memory
/// trace, if one is kept, to its own file ([`write_memory_trace`]).
///
/// # Safety
/// See [`report_unhandled`].
unsafe fn report(what: &str, info: *const EXCEPTION_POINTERS, to_file: bool, memory: bool) {
    // SAFETY: the system passes valid exception pointers.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    let code = record.ExceptionCode;
    let at = record.ExceptionAddress as usize;
    say_first(what, code, at);
    // Stopped first, so that nothing the report does goes into it.
    let trace = if memory {
        gdk_core::memory_trace::finish()
    } else {
        None
    };
    let p = record.ExceptionInformation;
    let detail = if code == EXCEPTION_ACCESS_VIOLATION && record.NumberParameters >= 2 {
        let kind = match p[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        format!(" ({kind} {:#x}: {})", p[1], memory_at(p[1]))
    } else if code == CPP_EXCEPTION && record.NumberParameters >= 4 && p[0] == CPP_MAGIC {
        match thrown(&p) {
            Some(thrown) => format!(" (C++ {thrown} thrown)"),
            None => " (C++ exception metadata unavailable)".into(),
        }
    } else if (code == EXCEPTION_ILLEGAL_INSTRUCTION || code == EXCEPTION_PRIV_INSTRUCTION)
        && readable(at, 1)
    {
        // SAFETY: `at`'s page is readable, checked above.
        format!(" (code {})", unsafe { instruction_bytes(at) })
    } else {
        String::new()
    };
    // Printed line by line (a fault while unwinding must not lose the
    // lines before it), and kept for the file.
    let mut text = String::new();
    let mut line = |l: String| {
        let at = text.len();
        text.push_str(&l);
        text.push('\n');
        say_in_fault(&text[at..]);
    };
    line(format!(
        "MacBox: {what} {:#010x} at {}{detail}",
        code as u32,
        locate(at)
    ));
    line(format!(
        "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
        context.Rax,
        context.Rbx,
        context.Rcx,
        context.Rdx,
        context.Rsi,
        context.Rdi,
        context.Rsp,
        context.Rbp
    ));
    line(format!(
        "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
        context.R8,
        context.R9,
        context.R10,
        context.R11,
        context.R12,
        context.R13,
        context.R14,
        context.R15
    ));
    if let Some(frames) = crate::stall::frames_line() {
        line(frames);
    }
    for (i, pc) in unwind(*context).into_iter().enumerate() {
        line(format!("  #{i:<2} {}", locate(pc as usize)));
    }
    if to_file {
        let end = report_end();
        say_in_fault(&end);
        text.push_str(&end);
        append_to_log(&text);
    }
    // After the record above is out: whatever happens while the memory is
    // read, it is kept.
    if memory
        && code != CPP_EXCEPTION
        && REGISTER_MEMORY.load(Ordering::Relaxed)
        && !LISTING.replace(true)
    {
        let refused = code == EXCEPTION_ILLEGAL_INSTRUCTION || code == EXCEPTION_PRIV_INSTRUCTION;
        let lines = register_memory(context, at, !refused);
        LISTING.set(false);
        let mut text = format!(
            "MacBox: memory at the registers of the {what} {:#010x} at {}\n",
            code as u32,
            locate(at)
        );
        for l in &lines {
            text.push_str(l);
            text.push('\n');
        }
        if to_file {
            append_to_log(&text);
        }
        say_in_fault(&text);
    }
    // Last: the longest to write, and what the records above need not wait for.
    if let Some(trace) = trace {
        let header = format!(
            "MacBox: {what} {:#010x} at {}{detail}",
            code as u32,
            locate(at)
        );
        match write_memory_trace(&trace, &header, record, context) {
            Ok(Some(path)) => say_in_fault(&format!("  memory trace saved to {}\n", path.display())),
            Ok(None) => {}
            Err(error) => say_in_fault(&format!("  saving the memory trace failed: {error}\n")),
        }
    }
    #[cfg(feature = "diagnostics")]
    for (address, len, file) in SAVE.get().into_iter().flatten() {
        let bytes = read_guarded(*address, *len);
        let saved = std::fs::write(file, &bytes);
        say_in_fault(&format!(
            "  saved {address:#x}+{:#x} of +{len:#x} to {} ({saved:?})\n",
            bytes.len(),
            file.display()
        ));
    }
}

/// Writes `trace` to a new file beside the crash log, after `header` (the
/// report's first line) and the regions of the address an access violation
/// names and of each register: what they were when the history stopped, to
/// set beside its events. None without a crash log.
fn write_memory_trace(
    trace: &gdk_core::memory_trace::Snapshot<'_>,
    header: &str,
    record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD,
    context: &CONTEXT,
) -> std::io::Result<Option<std::path::PathBuf>> {
    use std::io::Write;
    let Some(log) = LOG.get() else {
        return Ok(None);
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |time| time.as_nanos());
    let path = log.with_file_name(format!("memory-trace-{}-{now}.log", std::process::id()));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    let mut out = std::io::BufWriter::with_capacity(1 << 16, file);
    writeln!(out, "{header}")?;
    let c = context;
    let named = (record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2)
        .then(|| ("fault", record.ExceptionInformation[1] as u64));
    let registers = [
        ("rip", c.Rip),
        ("rax", c.Rax),
        ("rbx", c.Rbx),
        ("rcx", c.Rcx),
        ("rdx", c.Rdx),
        ("rsi", c.Rsi),
        ("rdi", c.Rdi),
        ("rsp", c.Rsp),
        ("rbp", c.Rbp),
        ("r8", c.R8),
        ("r9", c.R9),
        ("r10", c.R10),
        ("r11", c.R11),
        ("r12", c.R12),
        ("r13", c.R13),
        ("r14", c.R14),
        ("r15", c.R15),
    ];
    for (name, value) in named.into_iter().chain(registers) {
        let value = value as usize;
        // Small numbers are no addresses.
        if value < 0x1_0000 {
            continue;
        }
        if let Some(region) = query(value) {
            writeln!(
                out,
                "{name} {value:#x}: region {:#x} +{:#x}, allocation {:#x}, state {:#x}, protect {:#x}, type {:#x}",
                region.BaseAddress as usize,
                region.RegionSize,
                region.AllocationBase as usize,
                region.State,
                region.Protect,
                region.Type,
            )?;
        }
    }
    trace.write_to(&mut out)?;
    out.flush()?;
    Ok(Some(path))
}

/// Words listed below and in all around a register's value ([`words_near`]).
const WORDS_BEFORE: usize = 4;
const WORDS_NEAR: usize = 16;
/// The block a zero run is looked for in: XMem's and write tracking's page.
const ZERO_BLOCK: usize = 0x1_0000;

/// The lines of the memory at the registers: the instruction's bytes at
/// `at` (`with_code`, where readable), then the words around each general
/// register that points at readable data ([`words_near`]). A register
/// within [`WORDS_BEFORE`] words of one already listed is not listed again.
fn register_memory(context: &CONTEXT, at: usize, with_code: bool) -> Vec<String> {
    let mut lines = Vec::new();
    if with_code && let Some(code) = code_bytes(at) {
        lines.push(format!("  code {code}"));
    }
    let c = context;
    let registers = [
        ("rax", c.Rax),
        ("rbx", c.Rbx),
        ("rcx", c.Rcx),
        ("rdx", c.Rdx),
        ("rsi", c.Rsi),
        ("rdi", c.Rdi),
        ("rbp", c.Rbp),
        ("r8", c.R8),
        ("r9", c.R9),
        ("r10", c.R10),
        ("r11", c.R11),
        ("r12", c.R12),
        ("r13", c.R13),
        ("r14", c.R14),
        ("r15", c.R15),
    ];
    let mut shown: Vec<usize> = Vec::new();
    for (name, value) in registers {
        let value = value as usize;
        if shown.iter().any(|s| value.abs_diff(*s) < WORDS_BEFORE * 8) {
            continue;
        }
        if let Some(words) = words_near(value) {
            shown.push(value);
            lines.push(format!("  {name} -> {words}"));
        }
    }
    lines
}

/// The bytes of the instruction at `at` as hex, as many as the longest x86
/// instruction (15), fewer where the memory after it is not readable;
/// none where `at` is not.
fn code_bytes(at: usize) -> Option<String> {
    let n = if readable(at, 15) {
        15
    } else {
        (0x1000 - (at & 0xfff)).min(15)
    };
    if !readable(at, n) {
        return None;
    }
    let bytes = copy(at, n)?;
    let hex: Vec<_> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    Some(hex.join(" "))
}

/// The [`WORDS_NEAR`] 8-byte words around `address`, from [`WORDS_BEFORE`]
/// words below it (the address taken down to a word), as hex after the
/// address of the first, then what the memory is (and how far zeros run
/// past the words, where the word at `address` is zero): for a register of
/// a crash report. None for a value that is no pointer to data: a small
/// number, memory that is not there or not readable, or code (an image's
/// executable pages; its writable data is listed).
fn words_near(address: usize) -> Option<String> {
    use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE};
    let start = (address & !7).checked_sub(WORDS_BEFORE * 8)?;
    if start < 0x1_0000 || !readable(start, WORDS_NEAR * 8) {
        return None;
    }
    let region = query(address)?;
    if region.Type == MEM_IMAGE && executable(region.Protect) {
        return None;
    }
    let bytes = copy(start, WORDS_NEAR * 8)?;
    let words: Vec<String> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| format!("{:x}", u64::from_le_bytes(*w)))
        .collect();
    let kind = match region.Type {
        MEM_IMAGE => format!("in {}", locate(address)),
        MEM_MAPPED => "mapped".to_owned(),
        MEM_PRIVATE => "private".to_owned(),
        other => format!("type {other:#x}"),
    };
    let base = region.AllocationBase as usize;
    let mut facts = format!(
        "{kind}, {}, allocation {base:#x} +{:#x}",
        protection(region.Protect),
        address - base
    );
    // Zeros that go on past the words listed: how far.
    if let Some((low, high)) = zero_run(address, &region)
        && (low < start || high > start + WORDS_NEAR * 8)
    {
        facts.push_str(&format!(", zero {low:#x}..{high:#x}"));
        if low % ZERO_BLOCK == 0 && high - low == ZERO_BLOCK {
            facts.push_str(" (its whole 64 KiB block)");
        }
    }
    Some(format!("{start:#x}: {} ({facts})", words.join(" ")))
}

/// Where the zeros around the word at `address` begin and end, within its
/// [`ZERO_BLOCK`] and the readable memory of its allocation (`region`, its
/// page's bookkeeping): None if that word is not zero.
fn zero_run(
    address: usize,
    region: &windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION,
) -> Option<(usize, usize)> {
    let word = address & !7;
    let block = word & !(ZERO_BLOCK - 1);
    // The bookkeeping runs on from the page asked about; below it, the
    // pages down to the block or the allocation's start that read.
    let high = block
        .saturating_add(ZERO_BLOCK)
        .min((region.BaseAddress as usize).saturating_add(region.RegionSize));
    let mut low = block.max(region.AllocationBase as usize);
    while low < word & !0xfff && !readable(low, word - low) {
        low = (low & !0xfff) + 0x1000;
    }
    if !(low..high).contains(&word) || !readable(low, high - low) {
        return None;
    }
    let bytes = copy(low, high - low)?;
    let words = bytes.as_chunks::<8>().0;
    let at = (word - low) / 8;
    if words.get(at)? != &[0; 8] {
        return None;
    }
    let first = words[..at]
        .iter()
        .rposition(|w| w != &[0; 8])
        .map_or(0, |i| i + 1);
    let last = words[at..]
        .iter()
        .position(|w| w != &[0; 8])
        .map_or(words.len(), |i| at + i);
    Some((low + first * 8, low + last * 8))
}

/// `len` bytes at `address`, copied by the system (`ReadProcessMemory` on
/// this process): memory that is gone by now fails the copy instead of
/// faulting in the caller.
fn copy(address: usize, len: usize) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = vec![0u8; len];
    let mut read = 0;
    // SAFETY: the buffer is ours and `len` bytes long; the system checks the
    // source and reports a fault there as a failure.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            bytes.as_mut_ptr().cast(),
            len,
            &mut read,
        )
    };
    (ok != 0 && read == len).then_some(bytes)
}

/// Return addresses of the faulting thread's frames, from the faulting
/// instruction up, by the unwind data of each image (the Windows loader
/// registered it for title images too). Code without unwind data (our
/// thunks, leaf functions) is taken to have its return address at `rsp`.
fn unwind(context: CONTEXT) -> Vec<u64> {
    let (mut low, mut high) = (0, 0);
    // SAFETY: writes the current thread's stack bounds.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    unwind_into(context, low, high, &mut frames);
    frames
}

/// A `CONTEXT` at the 16-byte alignment the unwind and capture functions need.
#[repr(C, align(16))]
pub(crate) struct Aligned16(pub(crate) CONTEXT);

/// [`unwind`] for any thread of the process, its stack being `low..high`;
/// pushes no more than `MAX_FRAMES`, so it does not allocate when `frames`
/// has that capacity (another thread may be suspended holding the heap).
pub(crate) fn unwind_into(context: CONTEXT, low: usize, high: usize, frames: &mut Vec<u64>) {
    // `RtlVirtualUnwind` writes the context with 16-byte aligned stores, and
    // windows-sys declares `CONTEXT` without that alignment: a by-value copy on
    // the stack can land 8 bytes off and fault (seen in a debug build).
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    frames.push(context.Rip);
    while frames.len() < MAX_FRAMES {
        // Stop where reading the stack would fault inside this handler.
        let rsp = context.Rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside this thread's stack.
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else if !frame_register_inside(context, image, entry, low, high) {
            // The unwind would read through it and fault (: the stack
            // dump killed the process in `RtlVirtualUnwind2` reading 0x8).
            break;
        } else {
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            break;
        }
        frames.push(context.Rip);
    }
}

/// [`unwind_into`] over a copy of another thread's stack, taken while the
/// thread was suspended and walked once it runs again, so that no lock of
/// the unwinder's is taken while it stands still: `copy` holds the `len`
/// bytes from `context.Rsp` up, at the same address modulo 16, then zeros
/// (what one step may read past the frames copied). The stack pointer and
/// the registers a function saves or keeps its frame in are moved into the
/// copy where they point into the copied stack; a frame register that
/// points anywhere else ends the walk. Pushes no more than [`MAX_FRAMES`].
pub(crate) fn unwind_copy(context: CONTEXT, copy: &[u8], len: usize, frames: &mut Vec<u64>) {
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    frames.push(context.Rip);
    let (real, start) = (context.Rsp as usize, copy.as_ptr() as usize);
    let len = len.min(copy.len());
    let (low, high) = (start, start + len);
    let moved = |value: u64| {
        let value = value as usize;
        (if (real..real + len).contains(&value) {
            value - real + start
        } else {
            value
        }) as u64
    };
    let move_all = |c: &mut CONTEXT| {
        for register in [
            &mut c.Rsp, &mut c.Rbx, &mut c.Rbp, &mut c.Rsi, &mut c.Rdi, &mut c.R12, &mut c.R13,
            &mut c.R14, &mut c.R15,
        ] {
            *register = moved(*register);
        }
    };
    move_all(context);
    while frames.len() < MAX_FRAMES {
        let rsp = context.Rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside the copy.
            context.Rip = unsafe { (rsp as *const u64).read_unaligned() };
            context.Rsp += 8;
        } else if !frame_register_inside(context, image, entry, low, high) {
            break;
        } else {
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is ours, and
            // what it points the unwind at is the copy, whose zeros after
            // `len` take reads past the frames copied.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
            move_all(context);
        }
        if context.Rip == 0 {
            break;
        }
        frames.push(context.Rip);
    }
}

/// Whether the frame register the function at `entry` unwinds through, if
/// it has one, points into the stack `low..high`. Another thread caught in
/// a prologue, or with a register cleared, can have it anywhere.
fn frame_register_inside(
    context: &CONTEXT,
    image: u64,
    entry: *const windows_sys::Win32::System::Diagnostics::Debug::IMAGE_RUNTIME_FUNCTION_ENTRY,
    low: usize,
    high: usize,
) -> bool {
    // SAFETY: `entry` is the loaded image's own table entry, and its unwind
    // info (version and flags, prologue size, code count, frame register and
    // offset) lies in that image.
    let register = unsafe {
        let info = (image as usize + (*entry).Anonymous.UnwindInfoAddress as usize) as *const u8;
        info.add(3).read() & 0xf
    };
    let c = context;
    let value = [
        c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsp, c.Rbp, c.Rsi, c.Rdi, c.R8, c.R9, c.R10, c.R11, c.R12, c.R13, c.R14, c.R15,
    ][usize::from(register)] as usize;
    register == 0 || (low..high).contains(&value)
}

/// `module+rva`, the wide store trampoline it is in, or the bare address.
pub fn locate(address: usize) -> String {
    module_of(address)
        .or_else(|| in_wide_pool(address))
        .unwrap_or_else(|| format!("{address:#x}"))
}

/// `address` in a wide store trampoline (`MACBOX_PATCH_WIDE`), named by
/// the site it stands for: trampolines lie outside every module.
fn in_wide_pool(address: usize) -> Option<String> {
    use crate::wide::InPool;
    let image = |base: u64| {
        module_of(base as usize)
            .map(|m| m.trim_end_matches("+0x0").to_owned())
            .unwrap_or_else(|| format!("{base:#x}"))
    };
    Some(match crate::wide::find(address as u64)? {
        InPool::Site { image: base, rva, into } => format!(
            "{address:#x} (wide store trampoline for {}+{rva:#x}, +{into:#x} into it)",
            image(base)
        ),
        InPool::Unused { image: base } => format!(
            "{address:#x} (unused part of the wide store trampolines of {})",
            image(base)
        ),
    })
}

/// The first `len` units of `path`, no more than it holds: a crash report
/// must not panic on a length the system should never give.
fn path_name(path: &[u16], len: usize) -> &[u16] {
    &path[..len.min(path.len())]
}

fn module_of(address: usize) -> Option<String> {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(path_name(&path, len as usize));
    let name = path.rsplit('\\').next().unwrap_or(&path);
    Some(format!("{name}+{:#x}", address - module as usize))
}

/// What is at `address`, for an access violation there: nothing, memory
/// reserved but never committed, a guard page, or the protection the access
/// broke (with the module, for an image's pages). Each points at a different
/// cause: a wild pointer, an allocation whose commit failed, a stack
/// overrun, a write to code or constants.
fn memory_at(address: usize) -> String {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_IMAGE, MEM_RESERVE, PAGE_GUARD};
    let Some(info) = query(address) else {
        // Above the process's address space: Windows reports a
        // non-canonical address as all ones.
        return "outside the address space".into();
    };
    let protect = match info.State {
        MEM_FREE => return "nothing mapped there".into(),
        MEM_RESERVE => return "reserved, never committed".into(),
        _ if info.Protect & PAGE_GUARD != 0 => return "a guard page".into(),
        _ => protection(info.Protect),
    };
    match module_of(address) {
        Some(module) if info.Type == MEM_IMAGE => format!("{protect}, in {module}"),
        _ => protect,
    }
}

/// The address space's bookkeeping for the region `address` is in: nothing
/// at `address` is read. None above the address space.
fn query(address: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: reads the address space's bookkeeping, not `address` itself.
    let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

/// A page protection (without the guard and caching flags), in words.
fn protection(protect: u32) -> String {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    match protect & 0xff {
        PAGE_NOACCESS => "no access".into(),
        PAGE_READONLY => "read-only".into(),
        PAGE_READWRITE => "read-write".into(),
        PAGE_WRITECOPY => "copy-on-write".into(),
        PAGE_EXECUTE => "execute-only".into(),
        PAGE_EXECUTE_READ => "read-execute".into(),
        PAGE_EXECUTE_READWRITE => "read-write-execute".into(),
        PAGE_EXECUTE_WRITECOPY => "copy-on-write, executable".into(),
        _ => format!("protection {protect:#x}"),
    }
}

/// Whether a page protection lets code run.
fn executable(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
    };
    matches!(
        protect & 0xff,
        PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}

/// Whether the `len` bytes at `address` are committed memory that reads do
/// not fault on (readable, no guard page), by the address space's
/// bookkeeping: nothing at `address` is read.
fn readable(address: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    let mut at = address;
    while at < end {
        let Some(info) = query(at) else {
            return false;
        };
        let reads = matches!(
            info.Protect & 0xff,
            PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY
        );
        if info.State != MEM_COMMIT || info.Protect & PAGE_GUARD != 0 || !reads {
            return false;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at {
            return false;
        }
        at = next;
    }
    true
}

/// Reads up to `len` bytes from `address`, stopping at the first page that is
/// not committed and readable, so a wild or partly-mapped pointer is safe.
#[cfg(feature = "diagnostics")]
fn read_guarded(address: usize, len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut at = address;
    while out.len() < len {
        let take = ((at & !0xfff) + 0x1000).min(address.saturating_add(len)) - at;
        match readable(at, take).then(|| copy(at, take)).flatten() {
            Some(bytes) => out.extend_from_slice(&bytes),
            None => break,
        }
        at += take;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Diagnostics::Debug::IMAGE_RUNTIME_FUNCTION_ENTRY;

    #[test]
    fn skip_lists_take_hex_rvas() {
        assert_eq!(skip_list("1000, 0x2000,zz,"), vec![0x1000, 0x2000]);
        assert!(skip_list("").is_empty());
    }
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_RECORD, RtlCaptureContext, RtlCaptureStackBackTrace,
    };

    #[test]
    fn concurrent_crash_records_stay_together() {
        const THREADS: usize = 8;
        const RECORDS: usize = 16;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("synthetic-crashes.txt");
        let ready = std::sync::Barrier::new(THREADS);
        let body = "x".repeat(8192);
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (file, ready, body) = (&file, &ready, &body);
                scope.spawn(move || {
                    ready.wait();
                    for record in 0..RECORDS {
                        super::append_record(file, &format!("record {thread}:{record}\n{body}"))
                            .unwrap();
                    }
                });
            }
        });

        let log = std::fs::read_to_string(file).unwrap();
        let mut lines = log.lines();
        let mut seen = std::collections::BTreeSet::new();
        let process = std::process::id().to_string();
        while let Some(header) = lines.next() {
            let (time, pid) = header
                .strip_prefix("unix time ")
                .and_then(|line| line.split_once(", process "))
                .expect("each record starts with a complete header");
            assert!(time.parse::<u64>().is_ok());
            assert_eq!(pid, process);
            assert!(seen.insert(lines.next().expect("record identifier")));
            assert!(lines.next().is_some_and(|line| line == body));
        }
        for thread in 0..THREADS {
            for record in 0..RECORDS {
                assert!(seen.remove(format!("record {thread}:{record}").as_str()));
            }
        }
        assert!(seen.is_empty());
    }

    /// What [`capture_frames`] saw: our [`unwind`], then the system's walk.
    type Captured = (Vec<u64>, Vec<usize>);

    /// A frame we expect [`unwind`] to report: the helper it is in, and the
    /// helper's name for the message.
    type Expected = (&'static str, fn() -> Captured);

    /// The runtime function entry start covering `at`: the image base the
    /// lookup writes, plus the entry's `BeginAddress`. Asking the system for
    /// both sides of the comparison means a thunk or an incremental-link jump
    /// is not mistaken for a different function.
    fn entry_start_at(at: u64) -> Option<u64> {
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `at`; nothing
        // keeps a reference to the entry past this call.
        let entry = unsafe { RtlLookupFunctionEntry(at, &mut image, null_mut()) };
        if entry.is_null() {
            return None;
        }
        // SAFETY: a non-null entry belongs to `image`, which the lookup wrote,
        // and `BeginAddress` is an offset into that image.
        Some(image + u64::from(unsafe { (*entry).BeginAddress }))
    }

    #[test]
    fn an_off_stack_frame_register_ends_the_walk() {
        use windows_sys::Win32::System::Diagnostics::Debug::IMAGE_RUNTIME_FUNCTION_ENTRY;
        // Unwind info at offset 0 of a fake image: version 1, no prologue or
        // codes, frame register 5 (rbp).
        let image = [1u8, 0, 0, 5];
        let entry = IMAGE_RUNTIME_FUNCTION_ENTRY::default();
        // SAFETY: zeroed is a valid CONTEXT.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        let stack = [0u64; 16];
        let (low, high) = (stack.as_ptr() as usize, stack.as_ptr() as usize + size_of_val(&stack));
        assert!(!frame_register_inside(&context, image.as_ptr() as u64, &entry, low, high), "rbp 0");
        context.Rbp = (low + 64) as u64;
        assert!(frame_register_inside(&context, image.as_ptr() as u64, &entry, low, high));
        let none = [1u8, 0, 0, 0];
        context.Rbp = 0;
        assert!(frame_register_inside(&context, none.as_ptr() as u64, &entry, low, high), "no frame register");
    }

    #[test]
    fn unwinds_like_the_system_walk() {
        // Asking the system's own walk whether the stack looks right is not
        // reliable: on Windows 10 x64 debug builds `RtlCaptureStackBackTrace`
        // returns no frames about half the time. The frames above us are
        // known instead (see `level_a`), so check those first.
        let (frames, walked) = level_a();
        // Frame 0 is in `capture_frames`, which took the context; then its
        // callers in call order, each named by its runtime function entry.
        let helpers: [Expected; 4] = [
            ("capture_frames", capture_frames),
            ("level_c", level_c),
            ("level_b", level_b),
            ("level_a", level_a),
        ];
        assert!(frames.len() >= helpers.len(), "{frames:?}");
        for (i, (name, helper)) in helpers.iter().enumerate() {
            let want = entry_start_at(*helper as usize as u64)
                .unwrap_or_else(|| panic!("no unwind data for {name}"));
            let got = entry_start_at(frames[i])
                .unwrap_or_else(|| panic!("no unwind data for frame {i} at {:#x}", frames[i]));
            assert_eq!(got, want, "frame {i} should be {name}: {frames:?}");
        }
        // A walk that repeats an address is not a walk.
        let mut distinct = frames[..helpers.len()].to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), helpers.len(), "repeated: {frames:?}");
        // Where the system's walk does return frames, it must still agree with
        // ours: frame 0 differs (both are in `capture_frames`, at different
        // call sites), and the callers above are the same.
        if walked.len() >= helpers.len() {
            assert!(frames.len() >= walked.len(), "{frames:?} vs {walked:?}");
            let ours: Vec<usize> = frames[1..walked.len()]
                .iter()
                .map(|&f| f as usize)
                .collect();
            assert_eq!(ours.as_slice(), &walked[1..]);
        }
    }

    /// The frames of this call, both ways: our [`unwind`], and the system's
    /// walk, which Windows 10 can come up empty on.
    #[inline(never)]
    fn capture_frames() -> Captured {
        // SAFETY: a zeroed CONTEXT is valid and both calls write buffers of
        // ours; `RtlCaptureContext` wants the context 16-byte aligned too.
        unsafe {
            let mut context = Aligned16(std::mem::zeroed());
            RtlCaptureContext(&mut context.0);
            let mut walked = [null_mut(); 8];
            let n = RtlCaptureStackBackTrace(0, 8, walked.as_mut_ptr(), null_mut());
            let frames = unwind(context.0);
            let walked = walked[..usize::from(n)]
                .iter()
                .map(|&f| f as usize)
                .collect();
            (frames, walked)
        }
    }

    /// `level_a` → `level_b` → `level_c` → [`capture_frames`]: three known
    /// callers above the capture. `black_box` after each call keeps it from
    /// becoming a tail call, which would erase the caller's frame.
    #[inline(never)]
    fn level_a() -> Captured {
        let captured = level_b();
        std::hint::black_box(&captured);
        captured
    }

    /// See [`level_a`].
    #[inline(never)]
    fn level_b() -> Captured {
        let captured = level_c();
        std::hint::black_box(&captured);
        captured
    }

    /// See [`level_a`].
    #[inline(never)]
    fn level_c() -> Captured {
        let captured = capture_frames();
        std::hint::black_box(&captured);
        captured
    }

    #[test]
    fn memory_at_names_what_an_access_hit() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
            PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: reserves four pages of ours and commits three of them;
        // nothing reads or writes them.
        let base = unsafe {
            let base = VirtualAlloc(std::ptr::null(), 0x4000, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null());
            let page = |i: usize, protect| {
                let at = base.cast::<u8>().add(i * 0x1000).cast();
                assert!(!VirtualAlloc(at, 0x1000, MEM_COMMIT, protect).is_null());
            };
            page(1, PAGE_READONLY);
            page(2, PAGE_READWRITE | PAGE_GUARD);
            page(3, PAGE_NOACCESS);
            base as usize
        };
        assert_eq!(memory_at(base + 8), "reserved, never committed");
        assert_eq!(memory_at(base + 0x1008), "read-only");
        assert_eq!(memory_at(base + 0x2008), "a guard page");
        assert_eq!(memory_at(base + 0x3008), "no access");
        // SAFETY: releases the reservation made above.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        // The released range is not asked about: another test's thread can
        // reserve or map it again at once, and the answer is then that
        // thread's memory . Address 0 is free in the same way and
        // stays free.
        assert_eq!(memory_at(0), "nothing mapped there");
        assert_eq!(memory_at(usize::MAX), "outside the address space");
        // This test's own code: an image page, named by its module. Its
        // protection reads as copy-on-write in some runs under Wine.
        let code = memory_at(memory_at_names_what_an_access_hit as *const () as usize);
        let named = ["read-execute", "copy-on-write, executable"]
            .iter()
            .any(|p| code.starts_with(&format!("{p}, in gdk_loader-")));
        assert!(named, "{code}");
    }

    /// Pages of ours, reserved, then committed with the protections given
    /// in order (`None` leaves a page reserved); released when dropped.
    struct Pages(usize);

    impl Pages {
        fn new(protections: &[Option<u32>]) -> Self {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc,
            };
            // SAFETY: reserves and commits pages of ours.
            unsafe {
                let base = VirtualAlloc(
                    std::ptr::null(),
                    0x1000 * protections.len(),
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                );
                assert!(!base.is_null());
                for (i, protect) in protections.iter().enumerate() {
                    if let Some(protect) = *protect {
                        let at = base.cast::<u8>().add(i * 0x1000).cast();
                        assert!(!VirtualAlloc(at, 0x1000, MEM_COMMIT, protect).is_null());
                    }
                }
                Self(base as usize)
            }
        }

        fn page(&self, i: usize) -> usize {
            self.0 + i * 0x1000
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: the reservation made in `new`.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn readable_follows_the_address_space_bookkeeping() {
        use windows_sys::Win32::System::Memory::{
            PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        };
        let pages = Pages::new(&[
            Some(PAGE_READWRITE),
            Some(PAGE_READONLY),
            Some(PAGE_NOACCESS),
            Some(PAGE_READWRITE | PAGE_GUARD),
            None,
        ]);
        assert!(readable(pages.page(0), 8));
        // Read-only, as write tracking leaves title memory: listed.
        assert!(readable(pages.page(1), 8));
        assert!(
            readable(pages.page(0) + 0xff8, 16),
            "across two readable pages"
        );
        assert!(
            !readable(pages.page(1) + 0xff8, 16),
            "into a no-access page"
        );
        assert!(!readable(pages.page(2), 8));
        assert!(!readable(pages.page(3), 8));
        assert!(!readable(pages.page(4), 8), "reserved only");
        assert!(!readable(0, 1));
        assert!(!readable(usize::MAX - 7, 16), "past the end");
        // Asking touched nothing: the guard page is still one.
        assert_eq!(memory_at(pages.page(3)), "a guard page");
        assert!(copy(pages.page(0), 0x1000).is_some());
        // The copy refuses what is not there instead of faulting.
        assert_eq!(copy(pages.page(4), 8), None);
        assert_eq!(copy(pages.page(1) + 0xff8, 16), None);
    }

    #[test]
    fn words_near_lists_the_words_around_a_pointer_and_nothing_for_a_number() {
        let words: Vec<u64> = (0..32).map(|i| 0xa000 + i).collect();
        let at = words.as_ptr() as usize + 8 * 8;
        // From four words below, sixteen words; an address inside a word
        // is taken down to it.
        let want: Vec<String> = words[4..20].iter().map(|w| format!("{w:x}")).collect();
        let want = format!(
            "{:#x}: {} (private, read-write, allocation ",
            at - 32,
            want.join(" ")
        );
        let listed = words_near(at).unwrap();
        assert!(listed.starts_with(&want), "{listed}");
        assert!(words_near(at + 3).unwrap().starts_with(&want));
        // A pointer and a length written over: the zero and the all-ones
        // stand beside their neighbours.
        let spoiled = [
            7u64,
            0x40,
            0,
            u64::MAX,
            9,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let listed = words_near(spoiled.as_ptr() as usize + 4 * 8).unwrap();
        assert!(
            listed.contains(": 7 40 0 ffffffffffffffff 9 0 "),
            "{listed}"
        );
        // Not pointers to data: small numbers, the top of the address
        // space, code.
        for number in [0usize, 4, 0x5f, 0x17ed, usize::MAX - 3, usize::MAX] {
            assert_eq!(words_near(number), None, "{number:#x}");
        }
        let code = words_near_lists_the_words_around_a_pointer_and_nothing_for_a_number as fn();
        assert_eq!(words_near(code as usize), None);
    }

    #[test]
    fn words_near_lists_read_only_memory_and_not_what_is_missing() {
        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};
        let pages = Pages::new(&[
            Some(PAGE_READWRITE),
            Some(PAGE_READONLY),
            Some(PAGE_NOACCESS),
            None,
        ]);
        // SAFETY: the first page is ours and writable.
        unsafe { ((pages.page(0) + 0xff8) as *mut u64).write(0x5eed) };
        let listed = words_near(pages.page(1) + 0x40).unwrap();
        assert!(listed.contains(", read-only, "), "{listed}");
        // The window starts four words below: the last word of page 0.
        assert!(
            words_near(pages.page(1))
                .unwrap()
                .contains(": 0 0 0 5eed 0 ")
        );
        // Its last words in the no-access page, or in it, or reserved.
        assert_eq!(words_near(pages.page(2) - 0x40), None);
        assert_eq!(words_near(pages.page(2) + 0x40), None);
        assert_eq!(words_near(pages.page(3) + 0x40), None);
    }

    /// Writable statics of the test binary's image: listed, named by the
    /// module, as a title's globals would be.
    static GLOBALS: [std::sync::atomic::AtomicU64; 32] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 32];

    #[test]
    fn an_images_data_is_listed_by_its_module() {
        for (i, g) in GLOBALS.iter().enumerate() {
            g.store(0x6100 + i as u64, Ordering::Relaxed);
        }
        let listed = words_near(std::ptr::from_ref(&GLOBALS[8]) as usize).unwrap();
        assert!(listed.contains(": 6104 6105 6106 6107 6108 "), "{listed}");
        assert!(listed.contains("(in gdk_loader-"), "{listed}");
    }

    #[test]
    fn a_zero_word_says_how_far_the_zeros_run() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: two 64 KiB blocks of ours, fresh (zero), released below.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                0x2_0000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        assert_eq!(base % ZERO_BLOCK, 0, "allocations are 64 KiB aligned");
        let listed = words_near(base + 0x8000).unwrap();
        let whole = format!(
            ", zero {base:#x}..{:#x} (its whole 64 KiB block))",
            base + 0x1_0000
        );
        assert!(listed.ends_with(&whole), "{listed}");
        // SAFETY: inside the allocation.
        unsafe {
            ((base + 0x7000) as *mut u64).write(1);
            ((base + 0x9000) as *mut u64).write(2);
        }
        let listed = words_near(base + 0x8000).unwrap();
        let run = format!(", zero {:#x}..{:#x})", base + 0x7008, base + 0x9000);
        assert!(listed.ends_with(&run), "{listed}");
        // A word that is not zero has no run, nor one whose zeros end
        // within the words listed.
        assert!(!words_near(base + 0x7000).unwrap().contains("zero"));
        assert!(words_near(base + 0x7008).unwrap().contains(", zero "));
        // SAFETY: inside the allocation.
        unsafe { ((base + 0x7010) as *mut u64).write(3) };
        assert!(!words_near(base + 0x7008).unwrap().contains("zero"));
        // SAFETY: the allocation made above.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        // The run stops where the memory below stops reading.
        let pages = Pages::new(&[
            Some(windows_sys::Win32::System::Memory::PAGE_NOACCESS),
            Some(PAGE_READWRITE),
            Some(PAGE_READWRITE),
        ]);
        let listed = words_near(pages.page(1) + 0x800).unwrap();
        let run = format!(", zero {:#x}..{:#x})", pages.page(1), pages.page(3));
        assert!(listed.ends_with(&run), "{listed}");
    }

    #[test]
    fn registers_near_each_other_are_listed_once() {
        let words: Vec<u64> = (0..64).map(|i| 0xb000 + i).collect();
        let at = words.as_ptr() as usize + 16 * 8;
        // SAFETY: zeroed is a valid CONTEXT.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rbx = at as u64;
        context.Rsi = at as u64 + 8;
        context.R12 = at as u64 + 0x100;
        context.Rax = 0x10;
        context.Rip = 0x10;
        let lines = register_memory(&context, 0x10, true);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].starts_with("  rbx -> "), "{lines:?}");
        assert!(lines[1].starts_with("  r12 -> "), "{lines:?}");
        // Readable code: its bytes come first.
        let f = registers_near_each_other_are_listed_once as fn() as usize;
        let lines = register_memory(&context, f, true);
        // SAFETY: the start of a function of ours.
        let first = unsafe { *(f as *const u8) };
        assert!(
            lines[0].starts_with(&format!("  code {first:02x} ")),
            "{lines:?}"
        );
        assert_eq!(register_memory(&context, f, false).len(), 2);
    }

    /// A ThrowInfo, catchable type array, catchable type and type
    /// descriptor in the first page of `pages`, with RVAs relative to it,
    /// for a type named `name`.
    fn throw_info(pages: &Pages, name: &[u8]) {
        let put = |at: usize, bytes: &[u8]| {
            // SAFETY: inside the first page, committed and writable.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    (pages.page(0) + at) as *mut u8,
                    bytes.len(),
                );
            }
        };
        put(12, &32u32.to_le_bytes()); // ThrowInfo: catchable type array
        put(32, &1u32.to_le_bytes()); // one type
        put(36, &48u32.to_le_bytes()); // its catchable type
        put(52, &64u32.to_le_bytes()); // its type descriptor
        put(80, name); // the descriptor's name, at +16
    }

    #[test]
    fn a_throw_is_read_only_through_checked_reads() {
        use windows_sys::Win32::System::Memory::PAGE_READWRITE;
        let pages = Pages::new(&[Some(PAGE_READWRITE), None]);
        let (base, missing) = (pages.page(0), pages.page(1));
        let put = |at: usize, bytes: &[u8]| {
            // SAFETY: inside the first page, committed and writable.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + at) as *mut u8, bytes.len());
            }
        };
        // `throw;` with no exception active: all zeros.
        assert_eq!(thrown(&[CPP_MAGIC, 0, 0, 0]), None);
        assert_eq!(thrown(&[CPP_MAGIC, 0, base]), None, "too few parameters");
        // A ThrowInfo that is not there.
        assert_eq!(thrown(&[CPP_MAGIC, 0, missing, base]), None);
        throw_info(&pages, b".?AVexception@std@@\0");
        // No object, or one that is not there: the type alone.
        assert_eq!(
            thrown(&[CPP_MAGIC, 0, base, base]).as_deref(),
            Some(".?AVexception@std@@")
        );
        assert_eq!(
            thrown(&[CPP_MAGIC, missing, base, base]).as_deref(),
            Some(".?AVexception@std@@")
        );
        // The object's message: read, not there, or running into memory
        // that is not there before its NUL.
        let object = base + 0x100;
        put(0x108, &((base + 0x200) as u64).to_le_bytes());
        put(0x200, b"boom\0");
        let p = [CPP_MAGIC, object, base, base];
        assert_eq!(thrown(&p).as_deref(), Some(".?AVexception@std@@: boom"));
        put(0x108, &(missing as u64).to_le_bytes());
        assert_eq!(thrown(&p).as_deref(), Some(".?AVexception@std@@"));
        put(0x108, &((missing - 4) as u64).to_le_bytes());
        put(0xffc, b"boom");
        assert_eq!(thrown(&p).as_deref(), Some(".?AVexception@std@@"));
        // A message at the very end of the page.
        put(0xffb, b"boom\0");
        put(0x108, &((missing - 5) as u64).to_le_bytes());
        assert_eq!(thrown(&p).as_deref(), Some(".?AVexception@std@@: boom"));
        // Counts no live throw has.
        for count in [0u32, 65] {
            put(32, &count.to_le_bytes());
            assert_eq!(thrown(&p), None, "{count} types");
        }
        put(32, &1u32.to_le_bytes());
        // An RVA of 0.
        put(52, &0u32.to_le_bytes());
        assert_eq!(thrown(&p), None);
        put(52, &64u32.to_le_bytes());
        // An integer: its value, or the type alone where it cannot be read.
        put(80, b".H\0");
        put(0x300, &0x8000_4005u32.to_le_bytes());
        assert_eq!(
            thrown(&[CPP_MAGIC, base + 0x300, base, base]).as_deref(),
            Some(".H = 0x80004005")
        );
        assert_eq!(
            thrown(&[CPP_MAGIC, missing, base, base]).as_deref(),
            Some(".H")
        );
        // A name with no NUL before memory stops: None.
        put(0xff0 - 16, &[0u8; 16]);
        put(52, &((0xff0 - 16) as u32).to_le_bytes());
        put(0xff0, &[b'x'; 16]);
        assert_eq!(thrown(&p), None);
    }

    #[test]
    fn strings_are_cut_at_their_cap() {
        use windows_sys::Win32::System::Memory::PAGE_READWRITE;
        let pages = Pages::new(&[Some(PAGE_READWRITE), Some(PAGE_READWRITE), None]);
        let put = |at: usize, text: &std::ffi::CStr| {
            let bytes = text.to_bytes_with_nul();
            // SAFETY: inside the committed pages.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
        };
        put(pages.page(0) + 0x200, c"abcdefghij");
        put(pages.page(1) - 3, c"across");
        assert_eq!(
            read_cstr(pages.page(0) + 0x200, 4).as_deref(),
            Some("abcd...")
        );
        assert_eq!(
            read_cstr(pages.page(0) + 0x200, 64).as_deref(),
            Some("abcdefghij")
        );
        assert_eq!(
            read_cstr(pages.page(1) - 3, 64).as_deref(),
            Some("across"),
            "across a page"
        );
        assert_eq!(read_cstr(pages.page(2), 64), None);
        assert_eq!(read_cstr(0, 64), None);
        assert_eq!(read_u32(pages.page(2) - 2), None);
        assert_eq!(read_usize(0), None);
    }

    #[test]
    fn a_module_path_is_clamped_to_its_buffer() {
        let path = [7u16; 260];
        assert_eq!(path_name(&path, 0).len(), 0);
        assert_eq!(path_name(&path, 10).len(), 10);
        assert_eq!(path_name(&path, 260).len(), 260);
        assert_eq!(path_name(&path, 300).len(), 260);
    }

    /// On an Intel CPU, the real instructions go through the vectored
    /// handler. On an AMD CPU they run natively, and the tests below test
    /// the emulation.
    #[test]
    fn clwb_loops() {
        // clwb [rcx]; add rcx, 0x40; cmp rcx, rax; jbe top
        let a = clwb_loop(&[
            0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3,
        ])
        .expect("rcx loop");
        assert_eq!((a.base, a.limit, a.len), (1, 0, 13));
        // clwb [r9]; add r9, 0x40; cmp r9, rax; jbe top
        let b = clwb_loop(&[
            0x66, 0x41, 0x0f, 0xae, 0x31, 0x49, 0x83, 0xc1, 0x40, 0x49, 0x39, 0xc1, 0x76, 0xf2,
        ])
        .expect("r9 loop");
        assert_eq!((b.base, b.limit, b.len), (9, 0, 14));
        // A different stride, a jump elsewhere, or a cut-off loop is not one.
        assert!(
            clwb_loop(&[
                0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x20, 0x48, 0x39, 0xc1, 0x76, 0xf3
            ])
            .is_none()
        );
        assert!(
            clwb_loop(&[
                0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf0
            ])
            .is_none()
        );
        assert!(clwb_loop(&[0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40]).is_none());
        // The flags the last cmp leaves: base just past limit.
        assert_eq!(cmp_flags(0x1040, 0x1000) & 0x41, 0); // CF and ZF clear: the loop ends
        assert_eq!(cmp_flags(0x1000, 0x1000) & 0x40, 0x40);
    }

    #[test]
    fn clwb_loop_wrapping_ranges_do_not_overflow_and_fall_back_to_single_clwb() {
        assert_eq!(clwb_loop_end(0x1000, 0x1080), Some(0x10c0));
        assert_eq!(clwb_loop_end(0x10c0, 0x1080), Some(0x1100));
        assert_eq!(clwb_loop_end(0, u64::MAX - 10), None);
        assert_eq!(clwb_loop_end(u64::MAX - 16, 0x100), None);
        assert_eq!(clwb_loop_end(u64::MAX - 63, u64::MAX), None);

        // clwb [rcx]; add rcx, 0x40; cmp rcx, rax; jbe top (13 bytes, clwb is 4 bytes).
        let mut bytes = [0xcc_u8; 16];
        bytes[..13].copy_from_slice(&[
            0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3,
        ]);
        let run = |base: u64, limit: u64| -> (u64, u64) {
            let start = bytes.as_ptr() as u64;
            // SAFETY: zeroed record/context are valid; `emulate_amd_only` only
            // reads `bytes` and updates `context`.
            unsafe {
                let mut record: EXCEPTION_RECORD = std::mem::zeroed();
                record.ExceptionCode = EXCEPTION_ILLEGAL_INSTRUCTION;
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = start;
                context.Rcx = base;
                context.Rax = limit;
                let mut pointers = EXCEPTION_POINTERS {
                    ExceptionRecord: &mut record,
                    ContextRecord: &mut context,
                };
                assert!(emulate_amd_only(&mut pointers));
                (context.Rip - start, context.Rcx)
            }
        };
        // Normal range completes the whole 13-byte loop in one exception.
        assert_eq!(run(0x1000, 0x1080), (13, 0x10c0));
        // Overflowing/wrapping ranges must not panic or skip the loop: emulate
        // just the 4-byte `clwb` instruction and let the CPU run add/cmp/jbe.
        assert_eq!(run(0, u64::MAX - 10), (4, 0));
        assert_eq!(run(u64::MAX - 16, 0x100), (4, u64::MAX - 16));
    }

    #[test]
    fn clwb_write_back_loops_are_found_for_nops() {
        // A standalone cache write, a separator, and a loop with rsi as the
        // cursor and rdi as the limit. Compute the branch from the layout.
        let mut code = vec![0x66, 0x0f, 0xae, 0x36, 0x90];
        let start = code.len();
        code.extend([0x66, 0x0f, 0xae, 0x36]); // clwb [rsi]
        code.extend([0x48, 0x83, 0xc6, 64]);   // add rsi, 64
        code.extend([0x48, 0x39, 0xfe]);       // cmp rsi, rdi
        let back = (start as isize - (code.len() + 2) as isize) as i8;
        code.extend([0x76, back as u8]);       // jbe start
        assert_eq!(clwb_loop_sites(&code), vec![(start, 4)]);
        // With REX.B: clwb [r9]; add r9, 0x40; cmp r9, rax.
        let rex = [0x66, 0x41, 0x0f, 0xae, 0x31, 0x49, 0x83, 0xc1, 0x40, 0x49, 0x39, 0xc1, 0x76, 0xf2];
        assert_eq!(clwb_loop_sites(&rex), vec![(0, 5)]);
    }

    /// A page of `functions` (each its bytes, then `int3`s to 64 bytes) as
    /// the executable section of an image based at the page, with a
    /// `.pdata` entry for each function where `listed` says so, registered
    /// as the loader registers an image's. Returns the page, the image,
    /// and the table to unregister and free.
    fn clwb_image(
        functions: &[Vec<u8>],
        listed: impl Fn(usize) -> bool,
    ) -> (
        *mut u8,
        gdk_pe::ImageInfo,
        Box<[IMAGE_RUNTIME_FUNCTION_ENTRY]>,
    ) {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlAddFunctionTable;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualProtect,
        };
        let size = 64 * (functions.len() + 1);
        // SAFETY: fresh memory of ours, filled before it is made executable.
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                size.max(4096),
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!page.is_null());
        let mut table = Vec::new();
        // SAFETY: inside the allocation.
        unsafe {
            std::ptr::write_bytes(page, 0xcc, size);
            // Unwind info at the end: version 1, no prologue, no codes.
            page.add(size - 64)
                .copy_from_nonoverlapping([1u8, 0, 0, 0].as_ptr(), 4);
        }
        for (i, f) in functions.iter().enumerate() {
            assert!(f.len() <= 64);
            // SAFETY: inside the allocation.
            unsafe {
                page.add(64 * i)
                    .copy_from_nonoverlapping(f.as_ptr(), f.len())
            };
            if listed(i) {
                let mut entry = IMAGE_RUNTIME_FUNCTION_ENTRY {
                    BeginAddress: 64 * i as u32,
                    EndAddress: (64 * i + f.len()) as u32,
                    ..Default::default()
                };
                entry.Anonymous.UnwindData = (size - 64) as u32;
                table.push(entry);
            }
        }
        let table = table.into_boxed_slice();
        // SAFETY: the page is ours; the table outlives its registration.
        unsafe {
            assert_ne!(
                VirtualProtect(page.cast(), size, PAGE_EXECUTE_READ, &mut 0),
                0
            );
            if !table.is_empty() {
                assert!(RtlAddFunctionTable(
                    table.as_ptr(),
                    table.len() as u32,
                    page as u64
                ));
            }
        }
        let info = gdk_pe::ImageInfo {
            machine: 0x8664,
            characteristics: 0,
            timestamp: 0,
            subsystem: 0,
            dll_characteristics: 0,
            image_base: page as u64,
            size_of_image: size as u32,
            entry_rva: 0,
            stack_reserve: 0,
            stack_commit: 0,
            sections: vec![gdk_pe::SectionInfo {
                name: ".text".to_owned(),
                rva: 0,
                virtual_size: (size - 64) as u32,
                file_offset: 0,
                file_size: (size - 64) as u32,
                characteristics: gdk_pe::layout::section_flags::MEM_EXECUTE,
            }],
            imports: Vec::new(),
            delay_imports: Vec::new(),
            exports: Vec::new(),
            tls: None,
            has_relocations: false,
            has_exception_table: !table.is_empty(),
            exception_table: None,
            has_load_config: false,
            codeview: None,
        };
        (page, info, table)
    }

    /// Unregisters and frees what [`clwb_image`] made.
    fn free_clwb_image(page: *mut u8, table: &[IMAGE_RUNTIME_FUNCTION_ENTRY]) {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlDeleteFunctionTable;
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: registered and allocated by `clwb_image`.
        unsafe {
            if !table.is_empty() {
                assert!(RtlDeleteFunctionTable(table.as_ptr()));
            }
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// A function with a clwb loop on `base` (a register below 8 but rsp
    /// and rbp; rax is the limit), after a `mov` so it does not start it:
    /// mov rdx, rcx; clwb [base]; add base, 0x40; cmp base, rax; jbe; ret.
    fn clwb_function(base: u8) -> Vec<u8> {
        let mut f = vec![0x48, 0x89, 0xca];
        f.extend([0x66, 0x0f, 0xae, 0x30 | base]);
        f.extend([0x48, 0x83, 0xc0 | base, 0x40]);
        f.extend([0x48, 0x39, 0xc0 | base]);
        f.extend([0x76, 0xf3, 0xc3]);
        f
    }

    #[test]
    fn clwb_loops_in_pdata_functions_are_made_nops_however_many_there_are() {
        for loops in [0, 1, 3, 8, 9] {
            let functions: Vec<Vec<u8>> = (0..loops)
                .map(|i| clwb_function([1, 2, 3, 6, 7][i % 5]))
                .collect();
            let (page, info, table) = clwb_image(&functions, |_| true);
            assert_eq!(
                nop_clwb_loops(page as u64, &info),
                (loops, 0),
                "{loops} loops"
            );
            for (i, function) in functions.iter().enumerate() {
                // SAFETY: inside the page.
                let clwb = unsafe { std::slice::from_raw_parts(page.add(64 * i + 3), 4) };
                assert_eq!(clwb, [0x0f, 0x1f, 0x40, 0x00], "{loops} loops: loop {i}");
                // SAFETY: as above.
                let rest = unsafe { std::slice::from_raw_parts(page.add(64 * i + 7), 10) };
                assert_eq!(rest, &function[7..], "{loops} loops: loop {i}");
            }
            free_clwb_image(page, &table);
        }
    }

    #[test]
    fn clwb_loops_in_padded_leaves_are_made_nops_and_other_unlisted_ones_left() {
        // No .pdata entries: the first function starts the section (no
        // padding before it), the second follows the first's int3 padding
        // on a 16-byte boundary, the third's padding ends one byte into it.
        let mut off_boundary = vec![0xcc];
        off_boundary.extend(clwb_function(3));
        let functions = [clwb_function(1), clwb_function(2), off_boundary];
        let (page, info, table) = clwb_image(&functions, |_| false);
        assert_eq!(nop_clwb_loops(page as u64, &info), (1, 2));
        // SAFETY: inside the page.
        let (first, second, third) = unsafe {
            (
                std::slice::from_raw_parts(page.add(3), 4),
                std::slice::from_raw_parts(page.add(64 + 3), 4),
                std::slice::from_raw_parts(page.add(128 + 4), 4),
            )
        };
        assert_eq!(first, [0x66, 0x0f, 0xae, 0x31], "no padding before it: left");
        assert_eq!(second, [0x0f, 0x1f, 0x40, 0x00], "a padded leaf: made a NOP");
        assert_eq!(third, [0x66, 0x0f, 0xae, 0x33], "padding off a boundary: left");
        free_clwb_image(page, &table);
    }

    #[test]
    fn clwb_loops_inside_other_instructions_are_left() {
        // A loop's bytes whose clwb is the end of a movabs immediate:
        // movabs rax, 0x31ae0f6600000000; add rcx, 0x40; cmp rcx, rax;
        // jbe (back to the immediate's 66); ret. The jbe goes where the
        // pattern starts, but no instruction does.
        let mut inside = vec![0x48, 0xb8, 0, 0, 0, 0, 0x66, 0x0f, 0xae, 0x31];
        inside.extend([0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3, 0xc3]);
        assert_eq!(clwb_loop_sites(&inside), vec![(6, 4)]);
        let (page, info, table) = clwb_image(&[inside.clone()], |_| true);
        assert_eq!(nop_clwb_loops(page as u64, &info), (0, 1));
        // SAFETY: inside the page.
        let left = unsafe { std::slice::from_raw_parts(page, inside.len()) };
        assert_eq!(left, &inside[..]);
        free_clwb_image(page, &table);
    }

    #[test]
    fn decoding_lands_only_on_instruction_starts() {
        // mov rdx, rcx (3); clwb [rcx] (4); movabs rax, imm64 (10)
        let code = [
            0x48, 0x89, 0xca, 0x66, 0x0f, 0xae, 0x31, 0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        for (to, lands) in [
            (0, true),
            (3, true),
            (7, true),
            (17, true),
            (1, false),
            (5, false),
            (9, false),
        ] {
            let upto = &code[..to];
            assert_eq!(
                decodes_to(upto, 0x1000, 0x1000 + to as u64),
                lands,
                "to {to}"
            );
        }
    }

    #[test]
    fn clwb_lengths() {
        assert_eq!(clwb_len(&[0x66, 0x41, 0x0f, 0xae, 0x31]), Some(5)); // clwb [r9]
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x30]), Some(4)); // clwb [rax]
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x70, 0x40]), Some(5)); // clwb [rax+0x40]
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0xb0, 0, 1, 0, 0]), Some(8)); // [rax+disp32]
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x34, 0x24]), Some(5)); // clwb [rsp]
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x35, 0, 0, 0, 0]), Some(8)); // [rip+disp32]
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x38]), None); // clflushopt, /7
        assert_eq!(clwb_len(&[0x0f, 0xae, 0x30]), None); // xsaveopt, no 66
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0xf0]), None); // register form
    }

    #[test]
    fn a_clwb_at_the_end_of_a_page_is_decoded() {
        // Exact-length slices, as at the end of a page.
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x30]), Some(4));
        assert_eq!(clwb_len(&[0x66, 0x41, 0x0f, 0xae, 0x31]), Some(5));
        // Cut short by the slice: returns None without panicking.
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0xb0, 0, 1]), None); // disp32, 6 of 8 bytes
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x70]), None); // disp8, 4 of 5 bytes
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x34]), None); // SIB missing
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x34, 0x25, 0, 0]), None); // SIB disp32 cut short
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae]), None); // ModRM missing
        assert_eq!(clwb_len(&[0x66]), None);
        assert_eq!(clwb_len(&[]), None);

        // Emulation at the last 4 and 5 bytes of a page with an unreadable page after it.
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        // SAFETY: two pages of ours, the second unreadable so reading past the first faults.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x2000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            let mut old = 0;
            let guard = page.add(0x1000).cast();
            assert_ne!(VirtualProtect(guard, 0x1000, PAGE_NOACCESS, &mut old), 0);
            for insn in [
                &[0x66, 0x0f, 0xae, 0x30][..],
                &[0x66, 0x41, 0x0f, 0xae, 0x31][..],
            ] {
                let end = page.add(0x1000 - insn.len());
                end.copy_from_nonoverlapping(insn.as_ptr(), insn.len());
                let mut record: EXCEPTION_RECORD = std::mem::zeroed();
                record.ExceptionCode = EXCEPTION_ILLEGAL_INSTRUCTION;
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = end as u64;
                let mut pointers = EXCEPTION_POINTERS {
                    ExceptionRecord: &mut record,
                    ContextRecord: &mut context,
                };
                assert!(emulate_amd_only(&mut pointers));
                assert_eq!(context.Rip, end as u64 + insn.len() as u64);
            }
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn the_host_line_names_the_cpu_and_windows() {
        // e.g. "  host: AMD EPYC 7763 64-Core Processor, Windows 10.0.26100\n"
        let line = host();
        let framed = line.starts_with("  host: ") && line.ends_with('\n');
        assert!(framed, "{line:?}");
        let inner = line.trim_start_matches("  host: ").trim_end();
        let (cpu, windows) = inner.rsplit_once(", Windows ").expect(&line);
        let named = !cpu.is_empty() && cpu == cpu.trim() && !cpu.contains('\0');
        assert!(named, "{line:?}");
        let version: Vec<u32> = windows.split('.').filter_map(|n| n.parse().ok()).collect();
        assert!(version.len() == 3 && version[0] >= 10, "{line:?}");
        println!("{line}");
    }

    #[test]
    fn clzero_zeroes_its_line_on_any_cpu() {
        report_crashes();
        #[repr(align(64))]
        struct Line([u8; 128]);
        let mut line = Line([0xff; 128]);
        let at = line.0.as_mut_ptr().wrapping_add(5); // inside the first line
        // SAFETY: clzero writes only the 64-byte line holding `at`, ours.
        unsafe { std::arch::asm!(".byte 0x0f, 0x01, 0xfc", in("rax") at) };
        assert!(line.0[..64].iter().all(|&b| b == 0));
        assert!(line.0[64..].iter().all(|&b| b == 0xff));
        // insertq xmm0, xmm1, len 16, at 16; then extrq xmm0, len 8, at 20.
        let out: u64;
        // SAFETY: touches only the named registers.
        unsafe {
            std::arch::asm!(
                "movq xmm0, {a}", "movq xmm1, {b}",
                ".byte 0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10",
                "movq {a}, xmm0",
                ".byte 0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14",
                "movq {b}, xmm0",
                a = inout(reg) 0x1111_2222_3333_4444u64 => _, b = inout(reg) 0xabcdu64 => out,
                out("xmm0") _, out("xmm1") _)
        };
        assert_eq!(out, 0xbc); // 0x1111_2222_abcd_4444 >> 20, 8 bits
        // SAFETY: monitorx/mwaitx are wait hints that write no memory.
        unsafe {
            std::arch::asm!(".byte 0x0f, 0x01, 0xfa", ".byte 0x0f, 0x01, 0xfb",
                in("rax") at, in("ecx") 0, in("edx") 0)
        };
        // rdpru of MPERF: a count in edx:eax, their high halves clear.
        let (low, high): (u64, u64);
        // SAFETY: touches only the named registers.
        unsafe {
            std::arch::asm!(".byte 0x0f, 0x01, 0xfd",
                out("rax") low, inout("rcx") 0u64 => _, out("rdx") high)
        };
        assert_ne!(high << 32 | low, 0);
        assert!(high >> 32 == 0 && low >> 32 == 0);
    }

    /// The flags a native `cmp a, b` leaves.
    fn native_compare(a: u64, b: u64) -> u32 {
        let flags: u64;
        // SAFETY: compares two registers and reads the flags.
        unsafe {
            std::arch::asm!("cmp {a}, {b}", "pushfq", "pop {f}",
                a = in(reg) a, b = in(reg) b, f = out(reg) flags)
        };
        flags as u32 & CMP_FLAGS
    }

    #[test]
    fn compare_sets_flags_like_the_cpu() {
        let values = [0, 1, 0x40, 0x7f, 0x80, 0xff, 1 << 63, (1 << 63) - 1, !0, !0 - 0x40];
        for a in values {
            for b in values {
                assert_eq!(cmp_flags(a, b), native_compare(a, b), "cmp {a:#x}, {b:#x}");
            }
        }
    }

    #[test]
    fn clzero_loops_end_like_their_last_pass() {
        report_crashes();
        #[repr(align(64))]
        struct Lines([u8; 192]);
        let zeroed = |l: &Lines| [l.0[0] == 0, l.0[64] == 0, l.0[128] == 0];
        // clzero; add rax, 0x40; cmp rax, r10; jb
        let mut mem = Lines([0xff; 192]);
        let start = mem.0.as_mut_ptr() as u64;
        let (end, flags): (u64, u64);
        // SAFETY: zeroes the first two lines of `mem`.
        unsafe {
            std::arch::asm!(
                ".byte 0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4",
                "pushfq", "pop {f}",
                inout("rax") start => end, in("r10") start + 100, f = out(reg) flags)
        };
        assert_eq!(end, start + 128);
        assert_eq!(flags as u32 & CMP_FLAGS, native_compare(end, start + 100));
        assert_eq!(zeroed(&mem), [true, true, false]);
        // mov rax, rdx; add rdx, 0x40; clzero; cmp rdx, r8; jb
        let mut mem = Lines([0xff; 192]);
        let start = mem.0.as_mut_ptr() as u64;
        let (last, next, flags): (u64, u64, u64);
        // SAFETY: zeroes the last two lines of `mem`.
        unsafe {
            std::arch::asm!(
                ".byte 0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40, 0x0f, 0x01, 0xfc",
                ".byte 0x4c, 0x39, 0xc2, 0x72, 0xf1",
                "pushfq", "pop {f}",
                out("rax") last, inout("rdx") start + 64 => next, in("r8") start + 192,
                f = out(reg) flags)
        };
        assert_eq!((last, next), (start + 128, start + 192));
        assert_eq!(flags as u32 & CMP_FLAGS, native_compare(next, start + 192));
        assert_eq!(zeroed(&mem), [false, true, true]);
    }

    fn reg(low: u64, high: u64) -> M128A {
        M128A {
            Low: low,
            High: high as i64,
        }
    }

    /// Gives `code` to the emulation as if it faulted with `exception` at
    /// its first byte, with `rax` and `xmm` as the saved registers. The
    /// emulation does not execute `code`, so this works on any CPU. Returns
    /// the number of bytes that the emulation skipped, or `None` if it did
    /// not emulate the instruction. `xmm` gets the saved registers after.
    fn emulate_as(exception: i32, code: &[u8], rax: u64, xmm: &mut [M128A; 16]) -> Option<u64> {
        // `int3` after the instruction, so that a decoder that reads too
        // far sees no valid bytes.
        let mut bytes = [0xcc_u8; 16];
        bytes[..code.len()].copy_from_slice(code);
        let start = bytes.as_ptr() as u64;
        // SAFETY: a zeroed record and context are valid; the emulation
        // reads only `bytes` and writes only `context` (and memory at
        // `rax` for clzero, which the caller owns).
        unsafe {
            let mut record: EXCEPTION_RECORD = std::mem::zeroed();
            record.ExceptionCode = exception;
            let mut context: CONTEXT = std::mem::zeroed();
            context.Rip = start;
            context.Rax = rax;
            context.Anonymous.FltSave.XmmRegisters = *xmm;
            let mut pointers = EXCEPTION_POINTERS {
                ExceptionRecord: &mut record,
                ContextRecord: &mut context,
            };
            let emulated = emulate_amd_only(&mut pointers);
            *xmm = context.Anonymous.FltSave.XmmRegisters;
            emulated.then(|| context.Rip - start)
        }
    }

    fn emulate(code: &[u8], rax: u64, xmm: &mut [M128A; 16]) -> Option<u64> {
        emulate_as(EXCEPTION_ILLEGAL_INSTRUCTION, code, rax, xmm)
    }

    fn low(xmm: &[M128A; 16], i: usize) -> u64 {
        xmm[i].Low
    }

    #[test]
    fn emulated_clzero_zeroes_its_line() {
        #[repr(align(64))]
        struct Line([u8; 128]);
        let mut line = Line([0xff; 128]);
        let at = line.0.as_mut_ptr().wrapping_add(5) as u64; // inside the first line
        let mut xmm = [reg(0, 0); 16];
        assert_eq!(emulate(&[0x0f, 0x01, 0xfc], at, &mut xmm), Some(3));
        assert!(line.0[..64].iter().all(|&b| b == 0));
        assert!(line.0[64..].iter().all(|&b| b == 0xff));
    }

    /// Gives `code` to the emulation as if it faulted at `code[at]` with
    /// `context` as the saved state, on any CPU; returns whether it
    /// emulated and leaves the state after in `context`.
    fn emulate_in(code: &[u8], at: usize, context: &mut CONTEXT) -> bool {
        // At a fixed place in a page, so the loops' neighbours are always
        // read (they are not near a page's edges).
        #[repr(align(4096))]
        struct Page([u8; 4096]);
        let mut page = Box::new(Page([0xcc; 4096]));
        let bytes = &mut page.0[0x800..];
        bytes[..code.len()].copy_from_slice(code);
        context.Rip = bytes.as_ptr() as u64 + at as u64;
        // SAFETY: a zeroed record is valid; the emulation reads only
        // `bytes` and writes `context` and the lines the caller owns.
        unsafe {
            let mut record: EXCEPTION_RECORD = std::mem::zeroed();
            record.ExceptionCode = EXCEPTION_ILLEGAL_INSTRUCTION;
            let mut pointers = EXCEPTION_POINTERS {
                ExceptionRecord: &mut record,
                ContextRecord: context,
            };
            let emulated = emulate_amd_only(&mut pointers);
            context.Rip -= bytes.as_ptr() as u64;
            emulated
        }
    }

    #[test]
    fn emulated_clzero_loops_end_like_their_last_pass() {
        #[repr(align(64))]
        struct Lines([u8; 192]);
        let zeroed = |l: &Lines| [l.0[0] == 0, l.0[64] == 0, l.0[128] == 0];
        // clzero; add rax, 0x40; cmp rax, r10; jb
        let mut mem = Lines([0xff; 192]);
        let start = mem.0.as_mut_ptr() as u64;
        // SAFETY: an all-zero context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rax = start;
        context.R10 = start + 100;
        context.EFlags = 0x202 | CMP_FLAGS;
        let code = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4];
        assert!(emulate_in(&code, 0, &mut context));
        assert_eq!((context.Rip, context.Rax), (12, start + 128));
        assert_eq!(context.EFlags, 0x202 | native_compare(start + 128, start + 100));
        assert_eq!(zeroed(&mem), [true, true, false]);
        // mov rax, rdx; add rdx, 0x40; clzero; cmp rdx, r8; jb (faults at clzero,
        // after the first pass's mov and add)
        let mut mem = Lines([0xff; 192]);
        let start = mem.0.as_mut_ptr() as u64;
        // SAFETY: an all-zero context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rax = start + 64;
        context.Rdx = start + 128;
        context.R8 = start + 192;
        let code = [
            0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40, 0x0f, 0x01, 0xfc, 0x4c, 0x39, 0xc2, 0x72,
            0xf1,
        ];
        assert!(emulate_in(&code, 7, &mut context));
        assert_eq!((context.Rip, context.Rax, context.Rdx), (15, start + 128, start + 192));
        assert_eq!(context.EFlags, native_compare(start + 192, start + 192));
        assert_eq!(zeroed(&mem), [false, true, true]);
        // cmp rax, rax is not the loop (the limit would move with rax): one
        // line, flags untouched.
        let mut mem = Lines([0xff; 192]);
        // SAFETY: an all-zero context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rax = mem.0.as_mut_ptr() as u64;
        context.EFlags = 0x202;
        let code = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc0, 0x72, 0xf4];
        assert!(emulate_in(&code, 0, &mut context));
        assert_eq!((context.Rip, context.EFlags), (3, 0x202));
        assert_eq!(zeroed(&mem), [true, false, false]);
        // Any other neighbours: one line, then the next instruction.
        let mut mem = Lines([0xff; 192]);
        // SAFETY: an all-zero context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rax = mem.0.as_mut_ptr() as u64 + 70;
        context.R10 = !0;
        let code = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x20, 0x4c, 0x39, 0xd0, 0x72, 0xf4];
        assert!(emulate_in(&code, 0, &mut context));
        assert_eq!(context.Rip, 3);
        assert_eq!(zeroed(&mem), [false, true, false]);
    }

    #[test]
    fn emulated_clzero_loop_stops_when_the_limit_is_on_a_line_boundary() {
        #[repr(align(64))]
        struct Lines([u8; 256]);
        // clzero; add rax, 0x40; cmp rax, r10; jb, with r10 exactly two lines
        // on: the loop ends when rax reaches the limit (`>=`, not `>`).
        let mut mem = Lines([0xff; 256]);
        let start = mem.0.as_mut_ptr() as u64;
        // SAFETY: an all-zero context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rax = start;
        context.R10 = start + 128;
        let code = [
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4,
        ];
        assert!(emulate_in(&code, 0, &mut context));
        assert_eq!((context.Rip, context.Rax), (12, start + 128));
        assert_eq!(
            context.EFlags & CMP_FLAGS,
            native_compare(start + 128, start + 128)
        );
        let zeroed: Vec<bool> = (0..4).map(|i| mem.0[i * 64] == 0).collect();
        assert_eq!(zeroed, [true, true, false, false]);
    }

    #[test]
    fn emulated_clzero_second_loop_with_extended_registers() {
        #[repr(align(64))]
        struct Lines([u8; 256]);
        // mov rax, r9; add r9, 0x40; clzero; cmp r9, r12; jb. `a` = r9 needs
        // REX.R in the mov and REX.B in the add and in the cmp; `b` = r12
        // needs REX.R in the cmp.
        let mut mem = Lines([0xff; 256]);
        let start = mem.0.as_mut_ptr() as u64;
        // SAFETY: an all-zero context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rax = start;
        context.R9 = start + 64;
        context.R12 = start + 192;
        let code = [
            0x4c, 0x89, 0xc8, 0x49, 0x83, 0xc1, 0x40, 0x0f, 0x01, 0xfc, 0x4d, 0x39, 0xe1, 0x72,
            0xf1,
        ];
        assert!(emulate_in(&code, 7, &mut context));
        assert_eq!(
            (context.Rip, context.Rax, context.R9),
            (15, start + 128, start + 192)
        );
        assert_eq!(
            context.EFlags & CMP_FLAGS,
            native_compare(start + 192, start + 192)
        );
        let zeroed: Vec<bool> = (0..4).map(|i| mem.0[i * 64] == 0).collect();
        assert_eq!(zeroed, [true, true, true, false]);
        // Every `a` in r9..r15 (r12 as the limit, so skip it as `a`).
        for a in [9_u8, 10, 11, 13, 14, 15] {
            let mut mem = Lines([0xff; 256]);
            let start = mem.0.as_mut_ptr() as u64;
            // SAFETY: an all-zero context is valid.
            let mut context: CONTEXT = unsafe { std::mem::zeroed() };
            context.Rax = start;
            *gpr(&mut context, a) = start + 64;
            context.R12 = start + 192;
            let n = a & 7;
            let code = [
                0x4c,
                0x89,
                0xc0 | n << 3,
                0x49,
                0x83,
                0xc0 | n,
                0x40,
                0x0f,
                0x01,
                0xfc,
                0x4d,
                0x39,
                0xe0 | n,
                0x72,
                0xf1,
            ];
            assert!(emulate_in(&code, 7, &mut context), "r{a}");
            assert_eq!(context.Rip, 15, "r{a}");
            assert_eq!(*gpr(&mut context, a), start + 192, "r{a}");
            assert_eq!(context.Rax, start + 128, "r{a}");
            let zeroed: Vec<bool> = (0..4).map(|i| mem.0[i * 64] == 0).collect();
            assert_eq!(zeroed, [true, true, true, false], "r{a}");
        }
    }

    #[test]
    fn emulated_clzero_loops_with_rax_as_the_limit_are_one_line() {
        #[repr(align(64))]
        struct Lines([u8; 192]);
        let zeroed = |l: &Lines| [l.0[0] == 0, l.0[64] == 0, l.0[128] == 0];
        // mov rax, rdx; add rdx, 0x40; clzero; cmp rdx, rax; jb: the limit
        // would be the line just zeroed, not a loop: one line, the next
        // instruction, flags untouched.
        let mut mem = Lines([0xff; 192]);
        let start = mem.0.as_mut_ptr() as u64;
        // SAFETY: an all-zero context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rax = start + 64;
        context.Rdx = start + 128;
        context.EFlags = 0x202;
        let code = [
            0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40, 0x0f, 0x01, 0xfc, 0x48, 0x39, 0xc2, 0x72,
            0xf1,
        ];
        assert!(emulate_in(&code, 7, &mut context));
        assert_eq!(
            (context.Rip, context.Rax, context.Rdx),
            (10, start + 64, start + 128)
        );
        assert_eq!(context.EFlags, 0x202);
        assert_eq!(zeroed(&mem), [false, true, false]);
    }

    #[test]
    fn emulated_rdpru_reads_known_counters_and_keeps_flags() {
        let cases = [(0, true), (1, true), (2, false), (0x1_0000_0000, true)];
        let starts = [0x202, 0x202 | CMP_FLAGS];
        for ((ecx, known), flags) in cases.into_iter().flat_map(|c| starts.map(|f| (c, f))) {
            // SAFETY: an all-zero context is valid.
            let mut context: CONTEXT = unsafe { std::mem::zeroed() };
            context.Rcx = ecx;
            context.Rax = !0;
            context.Rdx = !0;
            context.EFlags = flags;
            assert!(emulate_in(&[0x0f, 0x01, 0xfd], 0, &mut context));
            assert_eq!(context.Rip, 3);
            assert_eq!(context.EFlags, flags, "ecx {ecx:#x}");
            let count = context.Rdx << 32 | context.Rax;
            assert!(context.Rax >> 32 == 0 && context.Rdx >> 32 == 0);
            assert_eq!(count != 0, known, "ecx {ecx:#x}");
        }
    }

    #[test]
    fn emulated_monitorx_and_mwaitx_are_skipped() {
        let mut xmm = [reg(1, 2); 16];
        assert_eq!(emulate(&[0x0f, 0x01, 0xfa], 0, &mut xmm), Some(3));
        assert_eq!(emulate(&[0x0f, 0x01, 0xfb], 0, &mut xmm), Some(3));
        assert!(xmm.iter().all(|r| r.Low == 1 && r.High == 2));
    }

    #[test]
    fn emulated_insertq_and_extrq_with_immediates() {
        let mut xmm = [reg(0, 0); 16];
        xmm[0] = reg(0x1111_2222_3333_4444, 0x5555);
        xmm[1] = reg(0xabcd, 0x6666);
        // insertq xmm0, xmm1, length 16, index 16
        let insertq = [0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10];
        assert_eq!(emulate(&insertq, 0, &mut xmm), Some(6));
        assert_eq!(low(&xmm, 0), 0x1111_2222_abcd_4444);
        assert_eq!((low(&xmm, 1), xmm[1].High), (0xabcd, 0x6666));
        // extrq xmm0, length 8, index 20
        let extrq = [0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14];
        assert_eq!(emulate(&extrq, 0, &mut xmm), Some(6));
        assert_eq!(low(&xmm, 0), 0xbc);
    }

    #[test]
    fn emulated_insertq_and_extrq_with_fields_in_a_register() {
        let mut xmm = [reg(0, 0); 16];
        // insertq xmm0, xmm1: length and index in xmm1's high half.
        xmm[0] = reg(0x1111_2222_3333_4444, 0);
        xmm[1] = reg(0xabcd, 0x10_10);
        assert_eq!(emulate(&[0xf2, 0x0f, 0x79, 0xc1], 0, &mut xmm), Some(4));
        assert_eq!(low(&xmm, 0), 0x1111_2222_abcd_4444);
        // extrq xmm0, xmm1: length and index in xmm1's low half.
        xmm[1] = reg(0x14_08, 0);
        assert_eq!(emulate(&[0x66, 0x0f, 0x79, 0xc1], 0, &mut xmm), Some(4));
        assert_eq!(low(&xmm, 0), 0xbc);
    }

    #[test]
    fn emulated_sse4a_reaches_xmm8_to_xmm15() {
        let mut xmm = [reg(0, 0); 16];
        xmm[8] = reg(0x1111_2222_3333_4444, 0);
        xmm[9] = reg(0xabcd, 0);
        // insertq xmm8, xmm9, length 16, index 16 (REX.R and REX.B)
        let insertq = [0xf2, 0x45, 0x0f, 0x78, 0xc1, 0x10, 0x10];
        assert_eq!(emulate(&insertq, 0, &mut xmm), Some(7));
        assert_eq!(low(&xmm, 8), 0x1111_2222_abcd_4444);
        assert_eq!((low(&xmm, 0), low(&xmm, 1)), (0, 0));
        // extrq xmm9, length 8, index 4 (REX.B)
        let extrq = [0x66, 0x41, 0x0f, 0x78, 0xc1, 0x08, 0x04];
        assert_eq!(emulate(&extrq, 0, &mut xmm), Some(7));
        assert_eq!(low(&xmm, 9), 0xbc);
        assert_eq!(low(&xmm, 1), 0);
    }

    #[test]
    fn emulated_sse4a_length_0_is_64_bits() {
        let mut xmm = [reg(0, 0); 16];
        xmm[0] = reg(0x1122_3344_5566_7788, 0);
        // extrq xmm0, length 0 (64), index 0. A non-zero index with
        // length 64 goes past bit 63, and AMD leaves that result undefined.
        assert_eq!(
            emulate(&[0x66, 0x0f, 0x78, 0xc0, 0x00, 0x00], 0, &mut xmm),
            Some(6)
        );
        assert_eq!(low(&xmm, 0), 0x1122_3344_5566_7788);
        // insertq xmm0, xmm1, length 0 (64), index 0
        xmm[1] = reg(0xdead_beef_cafe_f00d, 0);
        assert_eq!(
            emulate(&[0xf2, 0x0f, 0x78, 0xc1, 0x00, 0x00], 0, &mut xmm),
            Some(6)
        );
        assert_eq!(low(&xmm, 0), 0xdead_beef_cafe_f00d);
    }

    /// The processors the host has, which `rdpid` numbers.
    fn processors() -> u64 {
        // SAFETY: fills the structure it is given.
        let info = unsafe {
            let mut info = std::mem::zeroed();
            windows_sys::Win32::System::SystemInformation::GetSystemInfo(&mut info);
            info
        };
        u64::from(info.dwNumberOfProcessors)
    }

    #[test]
    fn emulated_rdpid_writes_the_processor_number_to_its_register() {
        // (bytes, register written)
        let cases: [(&[u8], u8); 5] = [
            (&[0xf3, 0x0f, 0xc7, 0xf8], 0),        // rdpid rax
            (&[0xf3, 0x48, 0x0f, 0xc7, 0xf8], 0),  // REX.W changes nothing
            (&[0xf3, 0x41, 0x0f, 0xc7, 0xf9], 9),  // rdpid r9
            (&[0xf3, 0x0f, 0xc7, 0xfc], 4),        // rdpid rsp
            (&[0xf3, 0x49, 0x0f, 0xc7, 0xff], 15), // rdpid r15
        ];
        for (code, register) in cases {
            // SAFETY: an all-zero context is valid.
            let mut context: CONTEXT = unsafe { std::mem::zeroed() };
            for n in 0..16 {
                *gpr(&mut context, n) = 0xdead_beef_0000_0000 | u64::from(n);
            }
            context.EFlags = 0x202 | CMP_FLAGS;
            let before = context;
            assert!(emulate_in(code, 0, &mut context), "{code:02x?}");
            assert_eq!(context.Rip, code.len() as u64, "{code:02x?}");
            assert_eq!(context.EFlags, 0x202 | CMP_FLAGS, "{code:02x?}");
            let id = *gpr(&mut context, register);
            assert!(id < processors(), "{code:02x?}: {id:#x}");
            for n in (0..16).filter(|&n| n != register) {
                let mut was = before;
                assert_eq!(
                    *gpr(&mut context, n),
                    *gpr(&mut was, n),
                    "{code:02x?}: r{n}"
                );
            }
        }
    }

    #[test]
    fn rdpid_is_decoded_only_in_its_register_form() {
        assert_eq!(rdpid(&[0xf3, 0x0f, 0xc7, 0xf8]), Some((0, 4)));
        assert_eq!(rdpid(&[0xf3, 0x41, 0x0f, 0xc7, 0xf9]), Some((9, 5)));
        assert_eq!(rdpid(&[0x0f, 0xc7, 0xf8]), None); // rdseed eax
        assert_eq!(rdpid(&[0x66, 0x0f, 0xc7, 0xf8]), None); // rdseed ax
        assert_eq!(rdpid(&[0xf2, 0x0f, 0xc7, 0xf8]), None);
        assert_eq!(rdpid(&[0xf3, 0x0f, 0xc7, 0x38]), None); // a memory form
        assert_eq!(rdpid(&[0xf3, 0x0f, 0xc7, 0xf0]), None); // senduipi, /6
        assert_eq!(rdpid(&[0xf3, 0x0f, 0xc7, 0xf8 - 0x40]), None); // mod 2
        // Cut short, as at the end of a page.
        assert_eq!(rdpid(&[0xf3, 0x0f, 0xc7]), None);
        assert_eq!(rdpid(&[0xf3, 0x41, 0x0f, 0xc7]), None);
        assert_eq!(rdpid(&[0xf3]), None);
        assert_eq!(rdpid(&[]), None);
    }

    #[test]
    fn an_rdpid_at_the_end_of_a_page_is_emulated() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        // SAFETY: two pages of ours, the second unreadable so reading past the first faults.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x2000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            let mut old = 0;
            assert_ne!(
                VirtualProtect(page.add(0x1000).cast(), 0x1000, PAGE_NOACCESS, &mut old),
                0
            );
            for insn in [
                &[0xf3, 0x0f, 0xc7, 0xf8][..],
                &[0xf3, 0x41, 0x0f, 0xc7, 0xf9][..],
            ] {
                let end = page.add(0x1000 - insn.len());
                end.copy_from_nonoverlapping(insn.as_ptr(), insn.len());
                let mut record: EXCEPTION_RECORD = std::mem::zeroed();
                record.ExceptionCode = EXCEPTION_ILLEGAL_INSTRUCTION;
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = end as u64;
                context.Rax = !0;
                context.R9 = !0;
                let mut pointers = EXCEPTION_POINTERS {
                    ExceptionRecord: &mut record,
                    ContextRecord: &mut context,
                };
                assert!(emulate_amd_only(&mut pointers));
                assert_eq!(context.Rip, end as u64 + insn.len() as u64);
                let written = if insn.len() == 4 {
                    (context.Rax, context.R9)
                } else {
                    (context.R9, context.Rax)
                };
                assert!(written.0 < processors() && written.1 == !0, "{written:x?}");
            }
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn rdpid_runs_on_any_cpu() {
        report_crashes();
        let before = RDPID_TRAPS.load(Ordering::Relaxed);
        let id: u64;
        // SAFETY: rdpid writes only rax (natively, or through the emulation).
        unsafe { std::arch::asm!(".byte 0xf3, 0x0f, 0xc7, 0xf8", out("rax") id) };
        let trapped = RDPID_TRAPS.load(Ordering::Relaxed) != before;
        println!(
            "rdpid gave {id} ({})",
            if trapped {
                "emulated: the CPU trapped"
            } else {
                "native"
            }
        );
        assert!(id < processors(), "{id:#x}");
    }

    #[test]
    fn emulated_traps_are_counted_by_kind() {
        use gdk_core::amd_traps::{Kind, total};
        #[repr(align(64))]
        struct Lines([u8; 192]);
        let mut lines = Lines([0xff; 192]);
        let line = lines.0.as_mut_ptr() as u64;
        // (bytes, kind); rax names `lines` and rcx is above it, so the
        // clzero and clwb loops run one pass.
        let cases: [(&[u8], Kind); 12] = [
            (&[0x0f, 0x01, 0xfc, 0x90], Kind::ClzeroLine),
            (
                &[
                    0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x72, 0xf4,
                ],
                Kind::ClzeroLoop,
            ),
            (&[0x66, 0x0f, 0xae, 0x30], Kind::ClwbLine),
            (
                &[
                    0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x76, 0xf3,
                ],
                Kind::ClwbLoop,
            ),
            (&[0x0f, 0x01, 0xfa], Kind::Monitorx),
            (&[0x0f, 0x01, 0xfb], Kind::Mwaitx),
            (&[0x0f, 0x01, 0xfd], Kind::Rdpru),
            (
                &[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10],
                Kind::InsertqImmediate,
            ),
            (&[0xf2, 0x0f, 0x79, 0xc1], Kind::InsertqRegister),
            (&[0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14], Kind::ExtrqImmediate),
            (&[0x66, 0x0f, 0x79, 0xc1], Kind::ExtrqRegister),
            (&[0xf3, 0x0f, 0xc7, 0xf8], Kind::Rdpid),
        ];
        // Other tests emulate the same kinds at the same time: at least
        // this test's traps are counted.
        for runs in [1, 1000] {
            for (code, kind) in cases {
                let before = total(kind);
                for _ in 0..runs {
                    // SAFETY: an all-zero context is valid.
                    let mut context: CONTEXT = unsafe { std::mem::zeroed() };
                    context.Rax = line;
                    context.Rcx = line + 100;
                    assert!(emulate_in(code, 0, &mut context), "{kind:?}");
                }
                let counted = total(kind) - before;
                assert!(counted >= runs, "{kind:?}: {counted} of {runs}");
            }
        }
    }

    #[test]
    fn other_instructions_and_exceptions_are_not_emulated() {
        let mut xmm = [reg(0, 0); 16];
        assert_eq!(emulate(&[0x0f, 0x0b], 0, &mut xmm), None); // ud2
        // rdseed eax, rdseed ax, a memory operand and senduipi are not rdpid.
        assert_eq!(emulate(&[0x0f, 0xc7, 0xf8], 0, &mut xmm), None);
        assert_eq!(emulate(&[0x66, 0x0f, 0xc7, 0xf8], 0, &mut xmm), None);
        assert_eq!(emulate(&[0xf3, 0x0f, 0xc7, 0x38], 0, &mut xmm), None);
        assert_eq!(emulate(&[0xf3, 0x0f, 0xc7, 0xf0], 0, &mut xmm), None);
        // An rdpid that did not cause an illegal instruction.
        let rdpid = [0xf3, 0x0f, 0xc7, 0xf8];
        assert_eq!(
            emulate_as(EXCEPTION_ACCESS_VIOLATION, &rdpid, 0, &mut xmm),
            None
        );
        // extrq with a memory operand, which does not exist
        assert_eq!(emulate(&[0x66, 0x0f, 0x79, 0x00], 0, &mut xmm), None);
        // extrq with immediates needs ModRM.reg 0
        let bad_extrq = [0x66, 0x0f, 0x78, 0xc8, 0x08, 0x14];
        assert_eq!(emulate(&bad_extrq, 0, &mut xmm), None);
        // a clzero that did not cause an illegal instruction
        let clzero = [0x0f, 0x01, 0xfc];
        assert_eq!(
            emulate_as(EXCEPTION_ACCESS_VIOLATION, &clzero, 0, &mut xmm),
            None
        );
    }

    #[test]
    fn instruction_bytes_stop_at_the_end_of_their_page() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        // rdpru, then the next instruction (mov rcx, rax) and padding.
        let mut code = [0x90_u8; 16];
        code[..6].copy_from_slice(&[0x0f, 0x01, 0xfd, 0x48, 0x89, 0xc1]);
        // SAFETY: two fresh pages of ours, the second made unreadable, so a
        // read past the end of the first faults.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x2000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            let mut old = 0;
            let guard = page.add(0x1000).cast();
            assert_ne!(VirtualProtect(guard, 0x1000, PAGE_NOACCESS, &mut old), 0);
            page.copy_from_nonoverlapping(code.as_ptr(), code.len());
            let whole = "0f 01 fd 48 89 c1 90 90 90 90 90 90 90 90 90";
            assert_eq!(instruction_bytes(page as usize), whole);
            // The page's last three bytes: rdpru, and nothing read after it.
            let end = page.add(0x1000 - 3);
            end.copy_from_nonoverlapping(code.as_ptr(), 3);
            assert_eq!(instruction_bytes(end as usize), "0f 01 fd");
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }
}
