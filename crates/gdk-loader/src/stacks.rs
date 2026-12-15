//! Where every thread is: each thread's unwound stack. The stall watch
//! (`crate::stall`) writes them to a file when frames stop or the title
//! crashes ([`dump_raw`]). Diagnostics builds also take
//! `MACBOX_STACKS=<seconds>[,<seconds>...]`, which prints them as
//! `module+rva` that many seconds after [`dump_stacks_on_schedule`], to find
//! what a title waits on.
//!
//! A thread is stopped only while its registers and the top of its stack
//! are copied, which takes no lock and allocates nothing; the copy is
//! unwound once it runs again (`crate::crash::unwind_copy`): walking a
//! stopped thread's live stack takes the unwinder's locks, which the
//! thread may hold. A thread that took an exception a moment ago
//! (`gdk_core::exceptions`) is not stopped: under Wine on Rosetta a
//! suspension that meets an exception being dispatched ends the thread.

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread,
    THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

#[cfg(any(feature = "diagnostics", test))]
use crate::crash::locate;
use crate::crash::{MAX_FRAMES, unwind_copy};

/// The most of a stack copied for its walk, from its pointer up.
const COPY_BYTES: usize = 512 << 10;
/// Zeros kept after the copy: what one step of the unwind may read past
/// the frames copied (a frame's locals and saved registers).
const COPY_SLACK: usize = 2 << 20;
/// Thread ids a dump has room for.
const THREADS: usize = 8192;

/// What a dump needs, allocated before it stops any thread (a stopped
/// thread may hold the heap's lock).
pub(crate) struct Walker {
    ids: Vec<u32>,
    frames: Vec<u64>,
    /// 16-byte units, so that a copy keeps the stack's alignment, which
    /// the unwinder's vector loads need.
    copy: Box<[u128]>,
}

impl Walker {
    pub(crate) fn new() -> Self {
        Self {
            ids: Vec::with_capacity(THREADS),
            frames: Vec::with_capacity(MAX_FRAMES),
            copy: vec![0; (COPY_BYTES + COPY_SLACK) / 16 + 1].into_boxed_slice(),
        }
    }
}

/// Reads `MACBOX_STACKS` and, if set, starts a thread that prints every
/// thread's stack at each listed time (seconds from now).
#[cfg(feature = "diagnostics")]
pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("MACBOX_STACKS") else {
        return;
    };
    let times = schedule(&list);
    let start = std::time::Instant::now();
    // `MACBOX_STACKS_FILE=<path>`: the dumps go to that file instead, in a
    // form that needs no lock another thread could hold (: in a freeze
    // the dump thread never printed, as if a stuck thread held stderr, the
    // heap or the loader lock). The module table is written now, while
    // all is well; the dumps give raw addresses.
    let raw = std::env::var_os("MACBOX_STACKS_FILE").and_then(|path| {
        let file = std::fs::File::create(path).ok()?;
        modules(&file);
        Some(file)
    });
    // Room for every thread id and a stack's copy, made before any dump.
    let mut walker = Walker::new();
    std::thread::spawn(move || {
        for at in times {
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            match &raw {
                Some(file) => dump_raw(file, format_args!("{} s", at.as_secs()), &mut walker),
                None => dump_stacks(&mut walker),
            }
        }
    });
}

/// A line formatted on the stack, written with one `WriteFile`: no
/// allocation, no stderr lock.
pub(crate) fn line(mut file: &std::fs::File, args: std::fmt::Arguments) {
    use std::io::Write;
    struct Buf([u8; 256], usize);
    impl std::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            let n = s.len().min(self.0.len() - 1 - self.1);
            self.0[self.1..self.1 + n].copy_from_slice(&s.as_bytes()[..n]);
            self.1 += n;
            Ok(())
        }
    }
    let mut b = Buf([0; 256], 0);
    let _ = std::fmt::Write::write_fmt(&mut b, args);
    b.0[b.1] = b'\n';
    let _ = file.write_all(&b.0[..=b.1]);
}

/// Every loaded module's name, base and size, so raw addresses can be
/// placed later.
pub(crate) fn modules(file: &std::fs::File) {
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE,
    };
    // SAFETY: a snapshot of this process's modules.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return;
    }
    // SAFETY: zeroed is a valid MODULEENTRY32W; its size is set before use.
    let mut entry: MODULEENTRY32W = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<MODULEENTRY32W>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Module32FirstW(snapshot, &mut entry) } != 0;
    while more {
        let len = entry.szModule.iter().position(|&c| c == 0).unwrap_or(entry.szModule.len());
        let name = String::from_utf16_lossy(&entry.szModule[..len]);
        line(file, format_args!("module {name} base {:#x} size {:#x}", entry.modBaseAddr as usize, entry.modBaseSize));
        // SAFETY: as above.
        more = unsafe { Module32NextW(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
}

/// Replaces `ids` with the ids of this process's other threads, at most
/// `limit` of them. False if no snapshot could be taken. Allocates nothing
/// itself while `ids` has room for `limit`.
fn other_threads(ids: &mut Vec<u32>, limit: usize) -> bool {
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (me, process, snapshot) = unsafe {
        (
            GetCurrentThreadId(),
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return false;
    }
    ids.clear();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more && ids.len() < limit {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    true
}

/// Held through a dump. Two threads that dump at once (the stall watch and
/// `MACBOX_STACKS`) can each suspend the other, and then neither resumes.
fn one_dump() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Every other thread's stack into `file`, as raw addresses (the module
/// table placed before or after names them), with a line before each step,
/// so a dump that stops shows where. `at` names the dump.
pub(crate) fn dump_raw(file: &std::fs::File, at: std::fmt::Arguments, walker: &mut Walker) {
    let _one = one_dump();
    line(file, format_args!("dump at {at}: taking a thread snapshot"));
    let Walker { ids, frames, copy } = walker;
    if !other_threads(ids, ids.capacity()) {
        line(file, format_args!("dump at {at}: no snapshot"));
        return;
    }
    line(file, format_args!("dump at {at}: {} threads", ids.len()));
    for &id in ids.iter() {
        if gdk_core::exceptions::recent(id) {
            line(
                file,
                format_args!("  thread {id}: took an exception just now, left running"),
            );
            continue;
        }
        line(file, format_args!("  thread {id}: opening"));
        // SAFETY: opens a thread of our own process.
        let thread = unsafe {
            OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id)
        };
        if thread.is_null() {
            continue;
        }
        line(file, format_args!("  thread {id} start {:#x}", start_of(thread)));
        let (priority, base) = frames_of(thread, frames, copy);
        line(file, format_args!("  thread {id} priority {priority} (base {base}), {} frames", frames.len()));
        for (i, pc) in frames.iter().enumerate() {
            line(file, format_args!("    #{i:<2} {pc:#x}"));
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
    line(file, format_args!("dump at {at}: done"));
}

/// The times in a `MACBOX_STACKS` list (seconds, comma-separated), in
/// order. Negative times are now; times no `Duration` holds (`inf`, `NaN`,
/// `1e20`) are left out instead of panicking the dump thread.
#[cfg(any(feature = "diagnostics", test))]
fn schedule(list: &str) -> Vec<std::time::Duration> {
    let mut times: Vec<_> = list
        .split(',')
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .filter(|t| !t.is_nan())
        .filter_map(|t| std::time::Duration::try_from_secs_f64(t.max(0.0)).ok())
        .collect();
    times.sort();
    times
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Prints every other thread's stack to stderr.
#[cfg(any(feature = "diagnostics", test))]
fn dump_stacks(walker: &mut Walker) {
    let _one = one_dump();
    let mut ids = Vec::new();
    if !other_threads(&mut ids, usize::MAX) {
        return;
    }
    eprintln!("MacBox: stacks of {} threads", ids.len());
    for id in ids {
        if gdk_core::exceptions::recent(id) {
            eprintln!("  thread {id}: took an exception just now, left running");
            continue;
        }
        // SAFETY: opens a thread of our own process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        if thread.is_null() {
            continue;
        }
        let (priority, base) = frames_of(thread, &mut walker.frames, &mut walker.copy);
        eprintln!(
            "  thread {id} \"{}\" start {} priority {priority} (base {base})",
            name_of(thread),
            locate(start_of(thread))
        );
        for (i, &pc) in walker.frames.iter().enumerate() {
            eprintln!("    #{i:<2} {}", locate(pc as usize));
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
}

/// The thread's frames, into `frames` (which has room for them), and its
/// current and base scheduling priority (0-31). The thread is stopped only
/// while its registers and the top of its stack are copied into `copy`;
/// the copy is unwound after it runs again.
fn frames_of(thread: HANDLE, frames: &mut Vec<u64>, copy: &mut [u128]) -> (i32, i32) {
    frames.clear();
    let mut info: BasicInfo = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // Suspended first: a running thread may exit and free its TEB between
    // the query and the read below.
    // SAFETY: a thread of this process that is not this one.
    if unsafe { SuspendThread(thread) } == u32::MAX {
        return (0, 0);
    }
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.teb.is_null() {
        // SAFETY: suspended above.
        unsafe { ResumeThread(thread) };
        return (0, 0);
    }
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    let base = copy.as_mut_ptr().cast::<u8>();
    let room = copy.len() * 16;
    // SAFETY: the TEB of a suspended thread of this process: its NT_TIB
    // holds the stack base at +8 and the stack limit at +0x10. Its stack
    // between the stack pointer and the base is in use, so committed; the
    // copy has room for `COPY_BYTES` after 15 bytes of offset. Nothing
    // until the resume allocates or takes a lock.
    let (read, offset, got) = unsafe {
        let (high, low) = (info.teb.add(1).read(), info.teb.add(2).read());
        let read = GetThreadContext(thread, &mut context.0) != 0;
        let rsp = context.0.Rsp as usize;
        let (offset, mut got) = (rsp & 15, 0);
        if read && low < high && (low..high).contains(&rsp) {
            got = (high - rsp).min(COPY_BYTES);
            std::ptr::copy_nonoverlapping(rsp as *const u8, base.add(offset), got);
        }
        ResumeThread(thread);
        (read, offset, got)
    };
    if read {
        // SAFETY: `copy` is ours, `room` bytes; the bytes after the copy
        // are zeroed for the walk to read.
        let copied = unsafe {
            let end = offset + got;
            std::ptr::write_bytes(base.add(end), 0, room - end);
            std::slice::from_raw_parts(base.add(offset), room - offset)
        };
        unwind_copy(context.0, copied, got, frames);
    }
    (info.priority, info.base_priority)
}

fn start_of(thread: HANDLE) -> usize {
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    start
}

#[cfg(any(feature = "diagnostics", test))]
fn name_of(thread: HANDLE) -> String {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::System::Threading::GetThreadDescription;
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A raw dump of this process (a sleeping thread kept for it) writes
    /// its module table and every step's marker, ending in "done".
    #[test]
    fn raw_dumps_write_markers_and_frames() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stacks.txt");
        let file = std::fs::File::create(&path).unwrap();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let sleeper = std::thread::spawn(move || {
            let _ = rx.recv();
        });
        modules(&file);
        dump_raw(&file, format_args!("7 s"), &mut Walker::new());
        drop(tx);
        sleeper.join().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.lines().any(|l| l.starts_with("module ")), "{text}");
        assert!(text.contains("dump at 7 s: taking a thread snapshot"));
        assert!(text.contains("frames"), "{text}");
        assert!(text.contains("    #0  0x"), "{text}");
        assert!(text.trim_end().ends_with("dump at 7 s: done"), "{text}");
    }

    #[test]
    fn another_threads_stack_unwinds_to_its_start() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            stop_rx.recv().ok();
        });
        let id = rx.recv().unwrap();
        // SAFETY: a thread of this process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        assert!(!thread.is_null());
        let mut walker = Walker::new();
        frames_of(thread, &mut walker.frames, &mut walker.copy);
        let frames = &walker.frames;
        // Waiting in the kernel, several frames down from the thread start.
        assert!(frames.len() >= 3, "{frames:?}");
        assert!(start_of(thread) != 0);
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
        dump_stacks(&mut walker);
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
    }

    /// Times no `Duration` holds are left out instead of panicking the dump
    /// thread (`from_secs_f64` panicked on `inf`); the rest come in order.
    #[test]
    fn schedules_skip_times_out_of_range() {
        let secs = |list| {
            schedule(list)
                .iter()
                .map(|d| d.as_secs_f64())
                .collect::<Vec<_>>()
        };
        assert_eq!(secs("30, 5,x,-2,inf,NaN,1e20"), [0.0, 5.0, 30.0]);
        assert!(schedule("").is_empty());
    }
}
