//! A minidump of the process when an unhandled exception ends it, beside
//! the crash log, with `MACBOX_CRASH_DUMP=small|full` (off by default).
//!
//! The text report (`crate::crash`) holds the registers, the stack and the
//! words around each register; a full dump also holds every committed page:
//! the object written over and its neighbours, and Wine's own state. It is
//! as large as the process's committed memory (gigabytes for a title) and
//! Wine writes it a kilobyte at a time, so it takes minutes; a small dump
//! (`MiniDumpNormal | MiniDumpWithThreadInfo`: every thread's context and
//! live stack, the module lists, the exception) takes moments. Dumps hold
//! title memory: they stay in the data folder and are never committed or
//! shared.
//!
//! Wine's `MiniDumpWriteDump` of its own process starts a thread and waits
//! for it without a limit; that thread needs the loader lock to start, which
//! the crashed thread may hold. So the dump is written from a thread parked
//! at start-up ([`prepare`]), which the crashed thread wakes and waits for
//! with a bound (2 minutes for small, 20 for full; `MACBOX_CRASH_DUMP_WAIT_S`
//! sets another): a dump that does not finish leaves a `.dmp.part` file and
//! the process ends as before. While a dump is written, threads that start
//! or end get no title image's thread notices (TLS callbacks and `DllMain`,
//! `crate::threads`; Wine's dump starts such a thread, and a thread the
//! title starts meanwhile still runs its own start routine), and a second
//! unhandled exception or the title's `exit`, `abort` or `TerminateProcess`
//! of itself waits for the dump until the same bound, counted from the
//! crash, runs out ([`wait`]), so a watchdog does not cut it off and nothing
//! waits past it.
//! [`prepare`] also initialises dbghelp for the process without loading
//! every module's symbols, which Wine's dump would otherwise do at the
//! crash.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CommentStreamA, EXCEPTION_POINTERS, MINIDUMP_EXCEPTION_INFORMATION, MINIDUMP_TYPE,
    MINIDUMP_USER_STREAM, MINIDUMP_USER_STREAM_INFORMATION, MiniDumpNormal, MiniDumpWithFullMemory,
    MiniDumpWithThreadInfo,
};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, INFINITE, SetEvent,
    WaitForSingleObject,
};

/// What a dump holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Threads, stacks, modules and the exception.
    Small,
    /// That and every committed page.
    Full,
}

impl Kind {
    /// `MACBOX_CRASH_DUMP`'s value: `small` (or `1`), `full`; anything else
    /// (`0`, unset) is no dump.
    pub(crate) fn parse(value: &str) -> Option<Kind> {
        match value.trim().to_ascii_lowercase().as_str() {
            "small" | "1" => Some(Kind::Small),
            "full" => Some(Kind::Full),
            _ => None,
        }
    }

    fn flags(self) -> MINIDUMP_TYPE {
        let small = MiniDumpNormal | MiniDumpWithThreadInfo;
        match self {
            Kind::Small => small,
            Kind::Full => small | MiniDumpWithFullMemory,
        }
    }

    /// How long a crashed thread waits for the dump.
    fn bound(self) -> Duration {
        match self {
            Kind::Small => Duration::from_secs(120),
            Kind::Full => Duration::from_secs(1200),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Kind::Small => "small",
            Kind::Full => "full",
        }
    }
}

/// Dumps kept in the folder: older ones are deleted after a new one.
const KEEP: usize = 3;

type WriteDump = unsafe extern "system" fn(
    HANDLE,
    u32,
    HANDLE,
    MINIDUMP_TYPE,
    *const MINIDUMP_EXCEPTION_INFORMATION,
    *const MINIDUMP_USER_STREAM_INFORMATION,
    *const c_void,
) -> i32;
type SymInitialize = unsafe extern "system" fn(HANDLE, *const u16, i32) -> i32;

/// The parked writer.
struct Worker {
    dir: PathBuf,
    kind: Kind,
    bound: Duration,
    write: WriteDump,
    /// Set by the crashed thread: write now (auto-reset).
    start: HANDLE,
    /// Set by the writer when done, for every waiter (manual reset).
    done: HANDLE,
}

// SAFETY: the handles are process-wide event handles, usable from any thread.
unsafe impl Send for Worker {}
// SAFETY: as above; nothing in `Worker` changes after it is made.
unsafe impl Sync for Worker {}

static WORKER: OnceLock<Worker> = OnceLock::new();
/// Set once the writer is parked.
static READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

const IDLE: u8 = 0;
const WRITING: u8 = 1;
const FINISHED: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(IDLE);

/// What the crashed thread hands the writer: its exception pointers (as an
/// address), its id and the comment for the dump.
static REQUEST: Mutex<Option<(usize, u32, String)>> = Mutex::new(None);
/// The file being written, once the writer has named it.
static PART: OnceLock<PathBuf> = OnceLock::new();
/// The writer's result: the dump, its size and the seconds it took.
static OUTCOME: OnceLock<Result<(PathBuf, u64, f64), String>> = OnceLock::new();
/// When every wait for the dump ends: the request's time plus the bound
/// (`None`: a bound past what `Instant` holds). One deadline, so a wait
/// after the crashed thread gave up does not start a fresh bound.
static DEADLINE: OnceLock<Option<Instant>> = OnceLock::new();

/// What is left of the bound, set at the first call (the request).
fn left(w: &Worker) -> Duration {
    let now = Instant::now();
    match *DEADLINE.get_or_init(|| now.checked_add(w.bound)) {
        Some(deadline) => deadline.saturating_duration_since(now),
        None => w.bound,
    }
}

/// With `MACBOX_CRASH_DUMP` set, parks the writer for dumps into `dir` (the
/// crash log's folder); also deletes `.dmp.part` files left there by
/// earlier runs. Once, before title code runs.
pub(crate) fn prepare(dir: &Path) {
    let Some(kind) = std::env::var("MACBOX_CRASH_DUMP")
        .ok()
        .as_deref()
        .and_then(Kind::parse)
    else {
        return;
    };
    if WORKER.get().is_some() {
        return;
    }
    let bound = std::env::var("MACBOX_CRASH_DUMP_WAIT_S")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .map_or(kind.bound(), Duration::from_secs);
    prune(dir, KEEP);
    let Some((write, initialize)) = dbghelp() else {
        tracing::warn!("MACBOX_CRASH_DUMP: dbghelp's MiniDumpWriteDump is not there; no dumps");
        return;
    };
    // SAFETY: initialises dbghelp for our own process, loading no symbols;
    // the dump then finds the process known and does not load them all.
    if unsafe { initialize(GetCurrentProcess(), std::ptr::null(), 0) } == 0 {
        tracing::info!(
            error = %std::io::Error::last_os_error(),
            "MACBOX_CRASH_DUMP: SymInitializeW failed; the dump initialises dbghelp itself"
        );
    }
    // SAFETY: unnamed events with default security.
    let (start, done) = unsafe {
        (
            CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()),
            CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()),
        )
    };
    if start.is_null() || done.is_null() {
        tracing::warn!("MACBOX_CRASH_DUMP: no events for the writer; no dumps");
        return;
    }
    let worker = Worker {
        dir: dir.to_owned(),
        kind,
        bound,
        write,
        start,
        done,
    };
    if WORKER.set(worker).is_err() {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("crash dump".into())
        .stack_size(1 << 20)
        .spawn(writer);
    if let Err(error) = spawned {
        tracing::warn!(%error, "MACBOX_CRASH_DUMP: the writer did not start; no dumps");
        return;
    }
    READY.store(true, Ordering::SeqCst);
    tracing::info!(
        kind = kind.name(),
        wait_s = bound.as_secs(),
        dir = %dir.display(),
        "MACBOX_CRASH_DUMP: a memory dump is written at an unhandled exception"
    );
}

/// `MiniDumpWriteDump` and `SymInitializeW` from dbghelp, loaded only when
/// dumps are asked for.
fn dbghelp() -> Option<(WriteDump, SymInitialize)> {
    let name: Vec<u16> = "dbghelp.dll\0".encode_utf16().collect();
    // SAFETY: a NUL-terminated name; the module stays loaded.
    let module = unsafe { LoadLibraryW(name.as_ptr()) };
    if module.is_null() {
        return None;
    }
    // SAFETY: the names end with NUL; the signatures are dbghelp's.
    unsafe {
        let write = GetProcAddress(module, c"MiniDumpWriteDump".as_ptr().cast())?;
        let initialize = GetProcAddress(module, c"SymInitializeW".as_ptr().cast())?;
        Some((
            std::mem::transmute::<unsafe extern "system" fn() -> isize, WriteDump>(write),
            std::mem::transmute::<unsafe extern "system" fn() -> isize, SymInitialize>(initialize),
        ))
    }
}

/// The parked thread: waits for a crash, writes its dump, says it is done.
fn writer() {
    let Some(w) = WORKER.get() else { return };
    // SAFETY: our event.
    unsafe { WaitForSingleObject(w.start, INFINITE) };
    let request = REQUEST.lock().unwrap_or_else(|e| e.into_inner()).take();
    let outcome = match request {
        Some((info, thread, comment)) => {
            write_to(w, info as *mut EXCEPTION_POINTERS, thread, &comment)
        }
        None => Err("no exception was handed over".into()),
    };
    let _ = OUTCOME.set(outcome);
    STATE.store(FINISHED, Ordering::SeqCst);
    // SAFETY: our event.
    unsafe { SetEvent(w.done) };
    // Never ends: an ending thread would tell the title's images, which
    // never saw it start, of its end.
    loop {
        std::thread::park();
    }
}

/// Writes the dump of the exception `info` on thread `thread` into
/// `crash-<unix time>-<process>.dmp.part`, renamed to `.dmp` when whole.
fn write_to(
    w: &Worker,
    info: *mut EXCEPTION_POINTERS,
    thread: u32,
    comment: &str,
) -> Result<(PathBuf, u64, f64), String> {
    use std::os::windows::io::AsRawHandle;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    // SAFETY: a plain query.
    let process = unsafe { GetCurrentProcessId() };
    let path = w.dir.join(format!("crash-{now}-{process}.dmp"));
    let part = path.with_extension("dmp.part");
    let _ = PART.set(part.clone());
    let file = std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    let exception = MINIDUMP_EXCEPTION_INFORMATION {
        ThreadId: thread,
        ExceptionPointers: info,
        ClientPointers: 0,
    };
    let mut text = comment.as_bytes().to_vec();
    text.push(0);
    let mut stream = MINIDUMP_USER_STREAM {
        Type: CommentStreamA as u32,
        BufferSize: text.len() as u32,
        Buffer: text.as_mut_ptr().cast(),
    };
    let streams = MINIDUMP_USER_STREAM_INFORMATION {
        UserStreamCount: 1,
        UserStreamArray: &mut stream,
    };
    let began = Instant::now();
    // SAFETY: our own process and an open file; the exception pointers are
    // the crashed thread's, which waits for us.
    let written = unsafe {
        (w.write)(
            GetCurrentProcess(),
            process,
            file.as_raw_handle(),
            w.kind.flags(),
            &exception,
            &streams,
            std::ptr::null(),
        )
    };
    let error = std::io::Error::last_os_error();
    drop(file);
    let seconds = began.elapsed().as_secs_f64();
    if written == 0 {
        let _ = std::fs::remove_file(&part);
        return Err(format!("MiniDumpWriteDump failed: {error}"));
    }
    std::fs::rename(&part, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = std::fs::metadata(&path).map_or(0, |m| m.len());
    prune(&w.dir, KEEP);
    Ok((path, size, seconds))
}

/// Deletes all but the newest `keep` dumps in `dir`, and every `.dmp.part`
/// (a dump cut off in an earlier run).
pub(crate) fn prune(dir: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut dumps = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("crash-") {
            continue;
        }
        if name.ends_with(".dmp.part") {
            let _ = std::fs::remove_file(entry.path());
        } else if name.ends_with(".dmp") {
            let when = entry.metadata().and_then(|m| m.modified()).ok();
            dumps.push((when, name, entry.path()));
        }
    }
    // Newest first: by time, then by name (which starts with the time).
    dumps.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (_, _, path) in dumps.into_iter().skip(keep) {
        let _ = std::fs::remove_file(path);
    }
}

/// For the crashed thread: has the writer dump the exception `info` and
/// waits for it, with the bound; the line for the crash log, `None` when
/// dumps are off. A second exception while a dump is written waits for
/// that one instead.
///
/// # Safety
/// `info` is the system's, for the exception being dispatched on this
/// thread, which stays in the filter while the dump is written.
pub(crate) unsafe fn write(info: *const EXCEPTION_POINTERS, comment: String) -> Option<String> {
    let w = WORKER.get().filter(|_| READY.load(Ordering::SeqCst))?;
    if STATE
        .compare_exchange(IDLE, WRITING, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        wait();
        return Some(
            "MacBox: no memory dump of this exception: one was already written for an earlier one"
                .into(),
        );
    }
    let left = left(w);
    // SAFETY: a plain query.
    let thread = unsafe { GetCurrentThreadId() };
    *REQUEST.lock().unwrap_or_else(|e| e.into_inner()) = Some((info as usize, thread, comment));
    // SAFETY: our events.
    let waited = unsafe {
        SetEvent(w.start);
        WaitForSingleObject(w.done, millis(left))
    };
    Some(if waited != WAIT_OBJECT_0 {
        format!(
            "MacBox: the memory dump was not done within {} s (MACBOX_CRASH_DUMP_WAIT_S); it is left {}",
            w.bound.as_secs(),
            PART.get()
                .map_or_else(|| "unbegun".into(), |p| format!("as {}", p.display()))
        )
    } else {
        match OUTCOME.get() {
            Some(Ok((path, size, seconds))) => format!(
                "MacBox: memory dump ({}) written to {} ({size} bytes in {seconds:.1} s)",
                w.kind.name(),
                path.display()
            ),
            Some(Err(why)) => format!("MacBox: no memory dump: {why}"),
            None => "MacBox: no memory dump: the writer said nothing".into(),
        }
    })
}

fn millis(d: Duration) -> u32 {
    u32::try_from(d.as_millis()).unwrap_or(INFINITE - 1)
}

/// Whether a dump is being written: threads that start or end now get no
/// title image's thread notices.
pub(crate) fn writing() -> bool {
    STATE.load(Ordering::Relaxed) == WRITING
}

/// Waits for a dump being written until the bound, counted from the
/// crash, runs out; returns at once when none is written or it has run
/// out. For the title's ways of ending the process.
pub fn wait() {
    if let Some(w) = WORKER.get()
        && writing()
    {
        // SAFETY: our event.
        unsafe { WaitForSingleObject(w.done, millis(left(w))) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_parse_from_the_switch() {
        assert_eq!(Kind::parse("small"), Some(Kind::Small));
        assert_eq!(Kind::parse(" Full "), Some(Kind::Full));
        assert_eq!(Kind::parse("1"), Some(Kind::Small));
        for off in ["", "0", "none", "big"] {
            assert_eq!(Kind::parse(off), None, "{off:?}");
        }
        assert_eq!(Kind::Small.flags(), MiniDumpNormal | MiniDumpWithThreadInfo);
        assert_ne!(Kind::Full.flags() & MiniDumpWithFullMemory, 0);
        assert!(Kind::Small.bound() < Kind::Full.bound());
    }

    #[test]
    fn pruning_keeps_the_newest_dumps_and_drops_parts() {
        let dir = tempfile::tempdir().unwrap();
        let names = [
            "crash-100-1.dmp",
            "crash-200-1.dmp",
            "crash-300-1.dmp",
            "crash-400-1.dmp",
        ];
        for (i, name) in names.iter().enumerate() {
            let path = dir.path().join(name);
            std::fs::write(&path, b"MDMP").unwrap();
            let when =
                std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000 + i as u64);
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(when)
                .unwrap();
        }
        std::fs::write(dir.path().join("crash-500-1.dmp.part"), b"MD").unwrap();
        std::fs::write(dir.path().join("crashes.log"), b"text").unwrap();
        std::fs::write(dir.path().join("other.dmp"), b"MDMP").unwrap();
        prune(dir.path(), 3);
        let mut left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(
            left,
            [
                "crash-200-1.dmp",
                "crash-300-1.dmp",
                "crash-400-1.dmp",
                "crashes.log",
                "other.dmp"
            ]
        );
    }
}
