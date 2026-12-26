//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones a console title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success. Fence signals enqueued on
//! a queue complete in the same order, fired once the scheduler is
//! unlocked; a queue's failures also set its error event.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::{c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, SetEvent};

use gdk_core::memory_trace::{self, Kind};
use gdk_formats::bcpack::{self, Tables};

use super::xasync::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_PENDING, E_POINTER,
};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put, text};
use crate::{HleModule, hle_export};

/// The factory interface a console title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
/// COM's `IUnknown`, which every object answers.
const IUNKNOWN: Guid = Guid::new(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;
/// A request whose run panicked: the fault is ours, not the title's.
const WORKER_PANICKED: HRESULT = E_FAIL;

type Out = *mut *mut c_void;

/// Whether the methods past the ones a console title was seen to call are
/// implemented: `QueryInterface` on every object, the factory's older
/// `CreateQueue` (0x18), CPU affinity (0x30) and debug flags (0x38), and
/// the queue's `EnqueueSignal` (0x28), `CancelRequestsWithTag` (0x38),
/// error event (0x48) and error record (0x50). The default;
/// `MACBOX_DSTORAGE_METHODS=0` leaves them logging stubs that return
/// `E_NOTIMPL` and write nothing, as before.
fn methods_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_METHODS").is_none_or(|v| v != "0");
        if !on {
            tracing::info!(
                "MACBOX_DSTORAGE_METHODS=0: DirectStorage's later methods are logging stubs"
            );
        }
        on
    })
}

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, the interface it was created for,
/// then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    /// What the title asked for at creation, which `QueryInterface`
    /// answers besides `IUnknown`.
    iid: Option<Guid>,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, iid: *const Guid, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            // SAFETY: the title passes a GUID (null tolerated).
            iid: unsafe { iid.as_ref() }.copied(),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

/// `QueryInterface`'s answer: `this` for `IUnknown` and the ids in
/// `known` (with a reference taken by `add`), else null and
/// `E_NOINTERFACE`, logged.
fn answer(
    this: *mut c_void,
    area: &str,
    known: Option<Guid>,
    iid: *const Guid,
    out: Out,
    add: impl FnOnce(),
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title passes a GUID (null tolerated).
    let found = unsafe { iid.as_ref() }.is_some_and(|&i| i == IUNKNOWN || Some(i) == known);
    if !found {
        tracing::warn!(
            area,
            iid = iid_text(iid),
            "dstorage: QueryInterface for an unknown interface"
        );
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null_mut()) };
        return E_NOINTERFACE;
    }
    add();
    // SAFETY: as above.
    unsafe { out.write(this) };
    S_OK
}

/// `QueryInterface` on a file, status array or queue.
extern "system" fn query_instance<T>(
    this: *mut Instance<T>,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if !methods_on() {
        return missing::<0>(this.cast());
    }
    // SAFETY: an instance we created and the title still holds.
    let me = unsafe { &*this };
    answer(this.cast(), me.base.area(), me.iid, iid, out, || {
        add_ref_instance(this);
    })
}

/// `QueryInterface` on the factory (static, not counted).
extern "system" fn query_factory(this: Factory, iid: *const Guid, out: Out) -> HRESULT {
    if !methods_on() {
        return missing::<0>(this);
    }
    answer(
        this.cast_mut().cast(),
        "dstorage factory",
        Some(FACTORY),
        iid,
        out,
        || (),
    )
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let file = Instance::create(
        Object::new("dstorage file", &FILE_VTABLE),
        iid,
        File {
            len: file.metadata().ok().map(|m| m.len()),
            file,
            path: name,
        },
    );
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::info!(
        capacity,
        name = text(name).unwrap_or_default(),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        iid,
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus the queue's options, which a console title sets to 1.
/// The console SDK's header: bit 0 is "auto-submit disabled", so the queue
/// waits for the title's Submit instead of submitting itself half full
/// (honoured with [`options_on`]).
#[repr(C)]
struct QueueDesc {
    first: QueueDesc2020,
    options: u64,
}

/// The 2020 queue description, 0x18 bytes.
#[repr(C)]
struct QueueDesc2020 {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
}

/// [`QueueDesc::options`]: the queue submits only at the title's Submit.
const AUTO_SUBMIT_DISABLED: u64 = 1;

/// mac: `MACBOX_DSTORAGE_OPTIONS=1` (off by default): a queue created
/// with auto-submit disabled is not submitted half full, only at the
/// title's Submit (and when it is full while the title waits to enqueue,
/// which it could not get out of otherwise). Without it every queue
/// submits itself half full, holding back its reads into physical pages,
/// whose page lists the title may not have written yet.
fn options_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_OPTIONS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "MACBOX_DSTORAGE_OPTIONS=1: DirectStorage queues created with auto-submit disabled wait for the title's Submit"
            );
        }
        on
    })
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    make_queue(&desc.first, desc.options, iid, out)
}

/// The 2020 queue creation (factory slot 0x18): a description without
/// options, of which only its 0x18 bytes are read.
extern "system" fn create_queue_2020(
    this: Factory,
    desc: *const QueueDesc2020,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if !methods_on() {
        return missing::<3>(this);
    }
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    make_queue(desc, 0, iid, out)
}

fn make_queue(desc: &QueueDesc2020, options: u64, iid: *const Guid, out: Out) -> HRESULT {
    let name = text(desc.name).unwrap_or_default();
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        options,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let mut lane = Lane::new(desc.priority, desc.capacity);
    lane.auto_submit = auto_submits(options_on(), options);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    let queue = Queue {
        id,
        error_event: OnceLock::new(),
    };
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), iid, queue),
    )
}

/// a console title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    tracing::info!(size, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = u64::from(size);
    }
    S_OK
}

/// The 2020 CPU affinity of DirectStorage's threads: logged, ours run
/// where the host puts them.
extern "system" fn set_cpu_affinity(this: Factory, mask: u64) -> HRESULT {
    if !methods_on() {
        return missing::<6>(this);
    }
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            mask = format_args!("{mask:#x}"),
            "dstorage: CPU affinity (not applied)"
        );
    }
    S_OK
}

/// The 2020 debug flags: logged.
extern "system" fn set_debug_flags(this: Factory, flags: u32) {
    if !methods_on() {
        missing::<7>(this);
        return;
    }
    tracing::info!(
        flags = format_args!("{flags:#x}"),
        "dstorage: debug flags (not applied)"
    );
}

static FACTORY_VTABLE: Methods<16> = Methods([
    query_factory as *const (),
    add_ref as *const (),
    add_ref as *const (),
    create_queue_2020 as *const (),   // 0x18 (2020: queue creation)
    open_file as *const (),           // 0x20
    create_status_array as *const (), // 0x28
    set_cpu_affinity as *const (),    // 0x30 (2020: CPU affinity)
    set_debug_flags as *const (),     // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    file: std::fs::File,
    /// Its length, asked for once: no one can write it while it is open
    /// ([`open_file`]), and asking before each read costs a round trip to
    /// the Wine server. `None` where asking failed.
    len: Option<u64>,
    /// As the title named it (diagnostics).
    path: String,
}

static FILE_VTABLE: Methods<8> = Methods([
    query_instance::<File> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// a console title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

/// Spare slots follow (defensive, as on the file): the interface titles ask
/// for has the five above, but `create_status_array` hands this table out
/// whatever interface is asked for.
static STATUS_VTABLE: Methods<8> = Methods([
    query_instance::<StatusArray> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
    missing::<5> as *const (),  // 0x28
    missing::<6> as *const (),  // 0x30
    missing::<7> as *const (),  // 0x38
]);

// Queues.

/// A queue object: its lane in the scheduler, and its error event once the
/// title asked for it.
struct Queue {
    id: u64,
    error_event: OnceLock<usize>,
}

impl Drop for Queue {
    fn drop(&mut self) {
        // The lane, which sets the event, goes first.
        close_lane(self.id);
        if let Some(&event) = self.error_event.get() {
            // SAFETY: an event we created and nobody else closes.
            unsafe { CloseHandle(event as HANDLE) };
        }
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority classes: low, normal, high and real-time.
const CLASSES: usize = 4;
/// Priority weights per class, as the console's: about 10x per level,
/// counted against request sizes.
const COST: [u64; CLASSES] = [1000, 100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// Workers waiting for work, and threads waiting for a read to finish
    /// (a full queue, a closing one): who a wake has to reach.
    idle: usize,
    finish_waiters: usize,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; CLASSES],
    now: u64,
    lane_now: [u64; CLASSES],
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    /// Requests into physical pages.
    pages: u64,
    since: Option<std::time::Instant>,
    /// mac: commands keep the sequence numbers of their enqueue order while
    /// held ([`order_on`], `MACBOX_DSTORAGE_ORDER=1`; macOS Metal port
    /// f28024f6).
    ordered: bool,
    /// mac: Submits that released held commands after reads queued behind
    /// them were numbered, and the reads and status entries they released
    /// (with [`Lanes::ordered`] these keep their place, else they go
    /// behind the later reads).
    overtaken: [u64; 3],
    /// Within a class, start the read submitted first, whichever lane it is
    /// on ([`lanes_oldest`]), rather than sharing the workers among the
    /// lanes by bytes.
    oldest: bool,
    /// Real-time is a class of its own, and a tie in virtual time goes to
    /// the higher class ([`realtime_on`]); else real-time shares high's
    /// class and a tie goes to the lower one, as before.
    realtime: bool,
    /// The order completions taken out of the lanes ([`Lanes::take_due`])
    /// are fired in, outside the lock.
    firing: Arc<Firing>,
}

/// Turns for firing completions: batches taken under the scheduler's lock
/// get tickets in that order and fire in it, so a fence never goes back
/// to an earlier value because two workers raced once unlocked.
#[derive(Default)]
struct Firing {
    /// The next ticket to hand out (under the scheduler's lock).
    next: AtomicU64,
    /// The ticket whose turn it is.
    turn: Mutex<u64>,
    turned: Condvar,
}

/// Completions to fire once the scheduler is unlocked, in their turn. They
/// fire when it is dropped, so a batch taken is never left out of the
/// turns (which would hold up every later one).
struct Due {
    ticket: u64,
    firing: Arc<Firing>,
    completions: Vec<(Completion, Taken)>,
}

/// A completion taken out of its lane ([`Lane::defer`]), counted on the
/// lane until it has completed (or been dropped): while any is, a later
/// status entry of the lane is not written directly but waits its turn.
struct Taken(Arc<AtomicU32>);

impl Drop for Taken {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Due {
    /// Fires them, after every batch taken before.
    fn fire(self) {
        drop(self);
    }
}

impl Drop for Due {
    fn drop(&mut self) {
        /// The next batch's turn, even if a completion panics.
        struct Next<'a>(&'a Firing);
        impl Drop for Next<'_> {
            fn drop(&mut self) {
                *self.0.turn.lock().unwrap_or_else(|e| e.into_inner()) += 1;
                self.0.turned.notify_all();
            }
        }
        let firing = &*self.firing;
        let mut turn = firing.turn.lock().unwrap_or_else(|e| e.into_inner());
        while *turn != self.ticket {
            turn = firing.turned.wait(turn).unwrap_or_else(|e| e.into_inner());
        }
        drop(turn);
        let _next = Next(firing);
        for (completion, taken) in std::mem::take(&mut self.completions) {
            completion.complete();
            drop(taken);
        }
    }
}

/// Fires `due`, if any (with the scheduler unlocked).
fn fire(due: Option<Due>) {
    if let Some(due) = due {
        due.fire();
    }
}

/// Whether, within a priority class, the oldest submitted read starts
/// first: `MACBOX_DSTORAGE_LANES=oldest`, the default, or `fair`.
///
/// A title that keeps one queue per batch slot at one priority (a ring of
/// batches, each waited on or retired in order) has, with the workers
/// shared fairly by bytes, every batch in flight split across the workers,
/// so the oldest finishes about as late as the newest. Oldest first runs
/// the batches in the order they were submitted, with the same total work.
/// A small batch on another queue of the same class now waits for the
/// reads submitted before it to start; `fair` shares as before. The
/// classes' round robin is unchanged either way.
fn lanes_oldest() -> bool {
    static OLDEST: OnceLock<bool> = OnceLock::new();
    *OLDEST.get_or_init(|| std::env::var_os("MACBOX_DSTORAGE_LANES").is_none_or(|v| v != "fair"))
}

/// Whether real-time queues are a priority class of their own, about 10x
/// high's share as each level is the next's, and a tie in virtual time
/// (at start, or when several classes resume in one burst) starts the
/// higher class's read: the default. `MACBOX_DSTORAGE_REALTIME=high`
/// folds real-time into high's class, and a tie starts the lower class,
/// as before.
fn realtime_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_REALTIME").is_none_or(|v| v != "high");
        if !on {
            tracing::info!(
                "MACBOX_DSTORAGE_REALTIME=high: real-time DirectStorage queues share high's class"
            );
        }
        on
    })
}

/// A queue priority's class (0 low to 3 real-time); with `realtime`
/// false, real-time is high's.
fn class_of(priority: i8, realtime: bool) -> usize {
    let top = if realtime { 2 } else { 1 };
    priority.clamp(-1, top).wrapping_add(1) as usize
}

/// `MACBOX_DSTORAGE_STATS=1`: an INFO line about every 10 s with how many
/// status entries were written and how long after their Submit, mean and
/// longest: the time a title waits for a batch.
fn batch_stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_DSTORAGE_STATS").is_some_and(|v| v == "1"))
}

/// Status entries written since the last line, the sum and the longest
/// of their times from Submit, and when the last line was.
struct BatchStats {
    count: u64,
    sum: std::time::Duration,
    longest: std::time::Duration,
    since: Option<std::time::Instant>,
}

static BATCHES: Mutex<BatchStats> = Mutex::new(BatchStats {
    count: 0,
    sum: std::time::Duration::ZERO,
    longest: std::time::Duration::ZERO,
    since: None,
});

/// Counts a status entry written `waited` after its Submit.
fn batch_written(waited: std::time::Duration) {
    let mut b = BATCHES.lock().unwrap_or_else(|e| e.into_inner());
    b.count += 1;
    b.sum += waited;
    b.longest = b.longest.max(waited);
    let now = std::time::Instant::now();
    let since = *b.since.get_or_insert(now);
    if now.duration_since(since).as_secs() >= 10 {
        tracing::info!(
            batches = b.count,
            mean_ms = format_args!("{:.2}", b.sum.as_secs_f64() * 1e3 / b.count as f64),
            longest_ms = format_args!("{:.2}", b.longest.as_secs_f64() * 1e3),
            "dstorage: status entries written, time from Submit"
        );
        *b = BatchStats {
            count: 0,
            sum: std::time::Duration::ZERO,
            longest: std::time::Duration::ZERO,
            since: Some(now),
        };
    }
}

/// mac: whether DirectStorage commands keep the sequence numbers of their
/// enqueue order while a queue that submitted itself holds them (from
/// macOS Metal port f28024f6, their issue): only with
/// `MACBOX_DSTORAGE_ORDER=1`. Without it a held read into physical pages,
/// and a status entry behind it, are numbered only at the title's Submit:
/// after plain reads queued later, so held reads start after those, and a
/// status entry waits for later reads and can report their failure.
fn order_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_ORDER").is_some_and(|v| v != "0");
        if on {
            tracing::info!(
                "MACBOX_DSTORAGE_ORDER=1: held DirectStorage reads and status entries keep their enqueue order"
            );
        }
        on
    })
}

/// Whether a queue created with `options` submits itself half full;
/// `honoured`: [`options_on`].
fn auto_submits(honoured: bool, options: u64) -> bool {
    !(honoured && options & AUTO_SUBMIT_DISABLED != 0)
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Left out when the queue submitted itself, until the title's Submit:
    /// reads into physical pages and the status entries behind them, with
    /// the sequence numbers of their enqueue order when
    /// [`Lanes::ordered`] (else `None`: numbered at the Submit).
    held: Vec<(Option<u64>, Command)>,
    /// mac: a read was numbered while this lane held a read (queued later
    /// than it), since the last Submit that released the held ones.
    overtaken: bool,
    /// Submitted, by sequence number: reads not started, status entries
    /// not written and fence signals not fired, reads running, and
    /// failures not yet reported.
    reads: BTreeMap<u64, Read>,
    statuses: BTreeMap<u64, Completion>,
    running: BTreeSet<u64>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
    /// Whether the queue submits itself half full (unless the title
    /// disabled that, [`options_on`]).
    auto_submit: bool,
    /// Completions whose turn came, a fence signal first, to complete once
    /// the scheduler is unlocked ([`Lanes::take_due`]).
    due: Vec<(Completion, Taken)>,
    /// This lane's completions in `due` or taken from it and not completed
    /// yet (fence signals and the status entries behind them): while any
    /// is, a status entry waits its turn behind them rather than being
    /// written at once, so entries complete in queue order.
    completing: Arc<AtomicU32>,
    /// Failed requests since the title last retrieved the error record,
    /// the first one's result, and the queue's error event, set by a
    /// failure once the title has asked for it.
    errors: u32,
    first_error: HRESULT,
    error_event: Option<usize>,
}

// SAFETY: requests point into title memory, which stays valid until the
// title has seen them complete, and into our own objects: file objects and
// status arrays, on which each read and status entry holds a reference
// (counted atomically).
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Read,
    staging: u64,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: STAGING,
                    idle: 0,
                    finish_waiters: 0,
                    clock: [0; CLASSES],
                    now: 0,
                    lane_now: [0; CLASSES],
                    done: Default::default(),
                    refused: 0,
                    bcpack: Default::default(),
                    pages: 0,
                    since: None,
                    ordered: order_on(),
                    overtaken: [0; 3],
                    oldest: lanes_oldest(),
                    realtime: realtime_on(),
                    firing: Arc::default(),
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        // `MACBOX_DSTORAGE_WORKERS`: more reads in flight for storage
        // with a long wait per read (a network share), else one per core.
        let workers = std::env::var("MACBOX_DSTORAGE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| (1..=256).contains(&n))
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(|| work(scheduler))
                    .is_ok()
            })
            .count();
        let lanes = if lanes_oldest() { "oldest" } else { "fair" };
        tracing::info!(workers = started, lanes, "dstorage: workers");
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wakes up to `reads` idle workers, one per read that can start.
    fn wake(&self, lanes: &Lanes, reads: usize) {
        for _ in 0..reads.min(lanes.idle) {
            self.work.notify_one();
        }
    }

    /// Waits for a read to finish (or a queue to close).
    fn wait_finished<'a>(&self, mut lanes: MutexGuard<'a, Lanes>) -> MutexGuard<'a, Lanes> {
        lanes.finish_waiters += 1;
        let mut lanes = self
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
        lanes.finish_waiters -= 1;
        lanes
    }
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    let mut lanes = scheduler.lock();
    loop {
        let Some(job) = lanes.start() else {
            lanes.idle += 1;
            lanes = scheduler
                .work
                .wait(lanes)
                .unwrap_or_else(|e| e.into_inner());
            lanes.idle -= 1;
            continue;
        };
        // More reads wait: wake one idle worker more, which does the same in
        // turn rather than waking every worker on every submit and finish.
        if lanes.idle > 0 && lanes.lanes.values().any(|l| !l.reads.is_empty()) {
            scheduler.work.notify_one();
        }
        drop(lanes);
        lanes = run_job(scheduler, job, execute, catch_on());
        // Any staging freed by this read is picked up immediately by this
        // worker on the next loop iteration (which then wakes another idle
        // worker if more reads wait).
    }
}

/// Whether a request whose run panics fails with [`WORKER_PANICKED`] and
/// its worker goes on: the default. `MACBOX_DSTORAGE_CATCH=0` lets the
/// panic end the worker, as before: the read never finishes, so its
/// queue's later status entries are never written, the title's enqueues
/// block once they fill the queue, and closing the queue waits forever.
fn catch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_CATCH").is_none_or(|v| v != "0");
        if !on {
            tracing::info!(
                "MACBOX_DSTORAGE_CATCH=0: a panicking DirectStorage request ends its worker"
            );
        }
        on
    })
}

/// Requests whose run panicked (diagnostics).
static PANICKED: AtomicU32 = AtomicU32::new(0);

/// Runs one started read with the scheduler unlocked, then finishes it
/// under the lock, which it returns. With `catch`, a panic in `execute`
/// fails the read with [`WORKER_PANICKED`] (logged with the request, the
/// first time and then at powers of two) instead of unwinding out of the
/// worker with the read still running.
fn run_job<'a>(
    scheduler: &'a Scheduler,
    mut job: Job,
    execute: fn(&Request) -> Result<(), HRESULT>,
    catch: bool,
) -> MutexGuard<'a, Lanes> {
    let started = std::time::Instant::now();
    // Unwind safe: the request is a `Copy` that is only read, per-request
    // state (scratch buffers, open write ranges, page views) unwinds on its
    // own, and shared state sits behind locks that tolerate poisoning.
    let result =
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| execute(&job.request))) {
            Ok(result) => result,
            Err(payload) if catch => {
                let n = PANICKED.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    let panic = payload
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("non-string panic");
                    let request = &job.request;
                    tracing::error!(
                        n,
                        lane = job.lane,
                        seq = job.seq,
                        options = format_args!("{:#x}", request.options),
                        offset = request.offset,
                        source_size = request.source_size,
                        destination_size = request.destination_size,
                        intermediate_size = request.intermediate_size,
                        tag = request.tag,
                        name = text(request.name).unwrap_or_default(),
                        file = file_name(request),
                        panic,
                        "dstorage: request panicked; failing it and keeping the worker"
                    );
                }
                Err(WORKER_PANICKED)
            }
            Err(payload) => std::panic::resume_unwind(payload),
        };
    if super::read_stats::on() {
        super::read_stats::add(file_name(&job.request), u64::from(job.request.source_size));
    }
    // The last reference on the file, if the title has let go of it,
    // goes here: outside the lock, and before the status entry says the
    // read is done.
    drop(job.request.file.take());
    let mut lanes = scheduler.lock();
    lanes.finish(&job, result);
    lanes.count(&job, started);
    if lanes.finish_waiters > 0 {
        scheduler.finished.notify_all();
    }
    // Fence signals the read made due fire unlocked: a signal pumps the
    // GPU queues, which must not hold up every DirectStorage worker.
    if let Some(due) = lanes.take_due() {
        drop(lanes);
        due.fire();
        lanes = scheduler.lock();
    }
    lanes
}

impl Lanes {
    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        if job.request.options & PAGE_DESTINATION != 0 {
            self.pages += 1;
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            tracing::debug!(
                requests = *requests,
                mb_per_s = format_args!("{:.1}", *bytes as f64 / elapsed.as_secs_f64() / 1e6),
                busy_workers = format_args!("{:.2}", busy.as_secs_f64() / elapsed.as_secs_f64()),
                reading_workers = format_args!("{:.2}", reading / elapsed.as_secs_f64()),
                staging_waits = std::mem::take(&mut self.refused),
                bcpack_mb = self.bcpack.0 / 1_000_000,
                bcpack_workers = format_args!("{:.2}", self.bcpack.1.as_secs_f64() / elapsed.as_secs_f64()),
                page_destinations = std::mem::take(&mut self.pages),
                waiting,
                "dstorage: last {:.1} s",
                elapsed.as_secs_f64()
            );
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
        }
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane whose first read was submitted first ([`Lanes::oldest`]) or
    /// that has started the fewest bytes, if the staging buffer has room
    /// for it (or nothing else holds any). When it has not, the
    /// most deserving read that needs no staging (raw, or from memory) goes
    /// ahead of it rather than the worker sleeping: those never take room
    /// the waiting read needs, so it still starts as soon as it fits.
    fn start(&mut self) -> Option<Job> {
        let busy = || self.lanes.iter().filter(|(_, l)| !l.reads.is_empty());
        let (_, _, class) = busy()
            .map(|(_, l)| (self.clock[l.class], self.rank(l.class), l.class))
            .min()?;
        let oldest = self.oldest;
        let (_, _, id) = busy()
            .filter(|(_, l)| l.class == class)
            .filter_map(|(&id, l)| {
                let first = *l.reads.keys().next()?;
                Some(if oldest {
                    (first, 0, id)
                } else {
                    (l.clock, first, id)
                })
            })
            .min()?;
        let (&seq, read) = self.lanes.get(&id)?.reads.first_key_value()?;
        let staging = staging_bytes(read);
        if self.staged > 0 && self.staged + staging > self.staging {
            self.refused += 1;
            let (id, seq) = self.unstaged()?;
            return self.begin(id, seq, 0);
        }
        self.begin(id, seq, staging)
    }

    /// Where a class goes among classes at the same virtual time, lowest
    /// first: the higher class with [`Lanes::realtime`], else the lower.
    fn rank(&self, class: usize) -> usize {
        if self.realtime {
            CLASSES - 1 - class
        } else {
            class
        }
    }

    /// The most deserving read that needs no staging: by class time (a tie
    /// to the higher class with [`Lanes::realtime`]), then lane clock and
    /// sequence number (or the sequence number alone with
    /// [`Lanes::oldest`]), among the first [`UNSTAGED_SCAN`] reads of each
    /// lane.
    fn unstaged(&self) -> Option<(u64, u64)> {
        self.lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (&seq, _) = l
                    .reads
                    .iter()
                    .take(UNSTAGED_SCAN)
                    .find(|(_, r)| staging_bytes(r) == 0)?;
                let clock = if self.oldest { 0 } else { l.clock };
                // Before, a tie between classes had no class term here.
                let rank = if self.realtime { self.rank(l.class) } else { 0 };
                Some(((self.clock[l.class], rank, clock, seq), id, seq))
            })
            .min()
            .map(|(_, id, seq)| (id, seq))
    }

    /// Starts read `seq` of lane `id`, holding `staging` bytes of staging.
    fn begin(&mut self, id: u64, seq: u64, staging: u64) -> Option<Job> {
        let lane = self.lanes.get_mut(&id)?;
        let request = lane.reads.remove(&seq)?;
        let class = lane.class;
        lane.running.insert(seq);
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            staging,
        })
    }

    /// Completions the lanes' flushes left to fire (a fence signal, and
    /// what follows it), with their turn; to fire once unlocked.
    fn take_due(&mut self) -> Option<Due> {
        let mut completions = Vec::new();
        for lane in self.lanes.values_mut() {
            completions.append(&mut lane.due);
        }
        if completions.is_empty() {
            return None;
        }
        Some(Due {
            ticket: self.firing.next.fetch_add(1, Ordering::Relaxed),
            firing: Arc::clone(&self.firing),
            completions,
        })
    }

    /// Drops lane `id`'s reads not yet started whose tag matches (`tag &
    /// mask == value`), and writes what waited only for them. Returns them,
    /// to drop once unlocked (each holds its file).
    fn cancel(&mut self, id: u64, mask: u64, value: u64) -> Vec<Read> {
        let Some(lane) = self.lanes.get_mut(&id) else {
            return Vec::new();
        };
        let tagged = |r: &Read| r.tag & mask == value;
        let mut cancelled = Vec::new();
        let mut kept = Vec::new();
        for command in std::mem::take(&mut lane.unsubmitted) {
            match command {
                Command::Read(r) if tagged(&r) => cancelled.push(r),
                command => kept.push(command),
            }
        }
        lane.unsubmitted = kept;
        let mut kept = Vec::new();
        for (seq, command) in std::mem::take(&mut lane.held) {
            match command {
                Command::Read(r) if tagged(&r) => cancelled.push(r),
                command => kept.push((seq, command)),
            }
        }
        lane.held = kept;
        let waiting: Vec<u64> = lane
            .reads
            .iter()
            .filter(|(_, r)| tagged(r))
            .map(|(&seq, _)| seq)
            .collect();
        cancelled.extend(
            waiting
                .into_iter()
                .filter_map(|seq| lane.reads.remove(&seq)),
        );
        lane.flush();
        cancelled
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        if let Err(hr) = result {
            let request = &job.request.request;
            memory_trace::record(
                Kind::StorageFailed,
                request.destination as usize,
                request.destination_size as usize,
                [request.options, u64::from(hr as u32), 0],
            );
        }
        self.staged -= job.staging;
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            lane.running.remove(&job.seq);
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
                lane.failed(hr);
            }
            lane.flush();
        }
    }

    /// Moves a queue's enqueued commands to the workers (the title's
    /// Submit). Returns the reads moved.
    fn submit(&mut self, id: u64) -> usize {
        self.submit_as(id, true)
    }

    /// As [`Lanes::submit`]; `explicit` false when a half-full queue submits
    /// itself, which leaves reads into physical pages for the title's
    /// Submit: their page lists point into the title's page table, which
    /// a console title fills for the batch in its own submit path, right
    /// before Submit, so until then they name no page or a page that now
    /// holds something else. A status entry behind a held read waits with
    /// it. Returns the reads moved.
    fn submit_as(&mut self, id: u64, explicit: bool) -> usize {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return 0;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return 0;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let before = lane.reads.len();
        // mac: with `ordered` (macOS Metal port f28024f6), commands are
        // numbered in enqueue order as they leave `unsubmitted`, held ones
        // too; without it, held ones get theirs at the Submit, after reads
        // queued later.
        let ordered = self.ordered;
        let mut commands: Vec<(Option<u64>, Command)> = Vec::new();
        if explicit {
            if std::mem::take(&mut lane.overtaken) && !lane.held.is_empty() {
                let reads = lane.held.iter().filter(|(_, c)| matches!(c, Command::Read(_))).count();
                let [submits, overtaken, statuses] = &mut self.overtaken;
                *submits += 1;
                *overtaken += reads as u64;
                *statuses += (lane.held.len() - reads) as u64;
            }
            commands = std::mem::take(&mut lane.held);
        }
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = ordered.then(|| {
                self.next_seq += 1;
                self.next_seq - 1
            });
            commands.push((seq, command));
        }
        for (seq, command) in commands {
            let hold = !explicit
                && match &command {
                    Command::Read(r) => r.options & PAGE_DESTINATION != 0,
                    // A fence signal waits with the reads before it, as a
                    // status entry does.
                    Command::Status(_) | Command::Signal(_) if ordered => lane
                        .held
                        .iter()
                        .any(|(s, c)| *s < seq && matches!(c, Command::Read(_))),
                    Command::Status(_) | Command::Signal(_) => !lane.held.is_empty(),
                };
            if hold {
                lane.held.push((seq, command));
                continue;
            }
            let seq = seq.unwrap_or_else(|| {
                self.next_seq += 1;
                self.next_seq - 1
            });
            match command {
                Command::Read(request) => {
                    if lane.held.iter().any(|(_, c)| matches!(c, Command::Read(_))) {
                        lane.overtaken = true;
                    }
                    lane.reads.insert(seq, request);
                }
                Command::Status(mut status) => {
                    if batch_stats_on() {
                        status.submitted = Some(std::time::Instant::now());
                    }
                    lane.statuses.insert(seq, Completion::Status(status));
                }
                Command::Signal(signal) => {
                    lane.statuses.insert(seq, Completion::Signal(signal));
                }
            }
        }
        lane.flush();
        lane.reads.len() - before
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: class_of(priority, realtime_on()),
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            held: Vec::new(),
            overtaken: false,
            reads: BTreeMap::new(),
            statuses: BTreeMap::new(),
            running: BTreeSet::new(),
            failures: BTreeMap::new(),
            closed: false,
            auto_submit: true,
            due: Vec::new(),
            completing: Arc::default(),
            errors: 0,
            first_error: S_OK,
            error_event: None,
        }
    }

    /// Counts a failed request for the error record and sets the error
    /// event.
    fn failed(&mut self, hr: HRESULT) {
        if self.errors == 0 {
            self.first_error = hr;
        }
        self.errors = self.errors.saturating_add(1);
        if let Some(event) = self.error_event {
            // SAFETY: the queue's event, closed only after its lane is gone.
            unsafe { SetEvent(event as HANDLE) };
        }
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len()
            + self.held.len()
            + self.reads.len()
            + self.statuses.len()
            + self.running.len()
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some((&seq, _)) = self.statuses.first_key_value() {
            // mac: held reads numbered before the entry (only with
            // `Lanes::ordered`; else held reads have no number yet, and the
            // entries behind them are held too).
            let held_read = self
                .held
                .iter()
                .find_map(|(s, c)| s.filter(|_| matches!(c, Command::Read(_))));
            let waiting = self.reads.keys().next().copied();
            if held_read
                .into_iter()
                .chain(waiting)
                .chain(self.running.first().copied())
                .any(|s| s < seq)
            {
                return;
            }
            let Some((_, completion)) = self.statuses.pop_first() else {
                return;
            };
            match completion {
                Completion::Status(mut status) => {
                    let later = self.failures.split_off(&seq);
                    let first = std::mem::replace(&mut self.failures, later)
                        .into_values()
                        .next();
                    status.result = first.unwrap_or(S_OK);
                    // Behind a fence signal, or a status entry, taken and
                    // not completed yet, it waits its turn.
                    if self.completing.load(Ordering::Acquire) == 0 {
                        status.write();
                    } else {
                        self.defer(Completion::Status(status));
                    }
                }
                Completion::Signal(signal) => self.defer(Completion::Signal(signal)),
            }
        }
    }

    /// Leaves a completion to complete once the scheduler is unlocked,
    /// counted until it has.
    fn defer(&mut self, completion: Completion) {
        self.completing.fetch_add(1, Ordering::AcqRel);
        let taken = Taken(Arc::clone(&self.completing));
        self.due.push((completion, taken));
    }
}

/// Reads of a lane looked through for one that needs no staging.
const UNSTAGED_SCAN: usize = 256;

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory) and for the queue's
/// completions already due, which another thread may be firing unlocked
/// (they write status entries and move fences).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    // Dropped once the lock is let go: a read's file reference may be the
    // last, and closing the file need not hold up every queue.
    // Status entries never written release their arrays, fence signals
    // never fired their fences.
    let dropped = (
        std::mem::take(&mut lane.unsubmitted),
        std::mem::take(&mut lane.held),
        std::mem::take(&mut lane.reads),
        std::mem::take(&mut lane.statuses),
    );
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler.wait_finished(lanes);
    }
    // What came due as the last reads finished still completes.
    let due = lanes.take_due();
    let lane = lanes.lanes.remove(&id);
    let firing = Arc::clone(&lanes.firing);
    scheduler.finished.notify_all();
    drop(lanes);
    fire(due);
    // A worker (or a Submit) may have taken this queue's last completions
    // and be firing them unlocked: they are done once the lane counts none
    // (each batch's turn moves on after its completions).
    if let Some(lane) = lane {
        let mut turn = firing.turn.lock().unwrap_or_else(|e| e.into_inner());
        while lane.completing.load(Ordering::Acquire) != 0 {
            turn = firing.turned.wait(turn).unwrap_or_else(|e| e.into_inner());
        }
    }
    drop(dropped);
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; a console title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
/// A source in physical pages; a console title's packages do not use it, so
/// requests with it fail, as do those with bits 5-20 (a further transform).
const PAGE_SOURCE: u64 = 1 << 23;

const PAGE: usize = 64 * 1024;

enum Command {
    Read(Read),
    Status(Status),
    Signal(Signal),
}

/// What completes in queue order once the reads before it are done.
enum Completion {
    Status(Status),
    Signal(Signal),
}

impl Completion {
    /// Writes the status entry, or fires the fence signal.
    fn complete(self) {
        match self {
            Completion::Status(status) => status.write(),
            Completion::Signal(signal) => signal.fire(),
        }
    }
}

/// A fence signal to fire, holding a reference on the fence (a D3D12 fence
/// object of the title's: `AddRef` at 0x08, `Release` at 0x10, the CPU's
/// `Signal` at 0x50).
struct Signal {
    fence: *mut c_void,
    value: u64,
}

impl Signal {
    fn new(fence: *mut c_void, value: u64) -> Signal {
        let add_ref: extern "system" fn(*mut c_void) -> u32 = fence_method(fence, 1);
        add_ref(fence);
        Signal { fence, value }
    }

    /// Moves the fence to the value (what waits on it may run).
    fn fire(self) {
        let signal: extern "system" fn(*mut c_void, u64) -> HRESULT = fence_method(self.fence, 10);
        let hr = signal(self.fence, self.value);
        if hr != S_OK {
            tracing::warn!(
                value = self.value,
                hr = format_args!("{:#010x}", hr as u32),
                "dstorage: a fence signal failed"
            );
        }
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        let release: extern "system" fn(*mut c_void) -> u32 = fence_method(self.fence, 2);
        release(self.fence);
    }
}

/// Method `slot` of a COM object the title passed.
fn fence_method<F: Copy>(object: *mut c_void, slot: usize) -> F {
    // SAFETY: a COM object: its first word points at its method table, which
    // has the slot; `F` is the slot's signature.
    unsafe {
        let table = *object.cast::<*const *const ()>();
        std::mem::transmute_copy(&*table.add(slot))
    }
}

/// A request to run, holding a reference on its file.
struct Read {
    request: Request,
    /// `None` for a source in memory (or a null source).
    file: Option<FileHold>,
}

impl Read {
    fn new(request: Request) -> Read {
        Read {
            file: FileHold::of(&request),
            request,
        }
    }
}

impl std::ops::Deref for Read {
    type Target = Request;

    fn deref(&self) -> &Request {
        &self.request
    }
}

/// A reference on the file object a request reads, from its enqueue until
/// it has run or been dropped, so a title that releases the file meanwhile
/// does not free it (and close its handle) under the read: the console's
/// file stays open for the reads queued on it.
struct FileHold(*mut Instance<File>);

impl FileHold {
    fn of(request: &Request) -> Option<FileHold> {
        if request.options & (MEMORY_SOURCE | PAGE_SOURCE) != 0 || request.source.is_null() {
            return None;
        }
        let file = request.source.cast::<Instance<File>>().cast_mut();
        add_ref_instance(file);
        Some(FileHold(file))
    }
}

impl Drop for FileHold {
    fn drop(&mut self) {
        if release(self.0) == 0 {
            // The title released the file with reads still queued on it.
            static CLOSED: AtomicU64 = AtomicU64::new(0);
            let n = CLOSED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    "dstorage: a file the title released closed after its reads"
                );
            }
        }
    }
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// When it was submitted, with `MACBOX_DSTORAGE_STATS=1`.
    submitted: Option<std::time::Instant>,
    /// What to write, once known.
    result: HRESULT,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    /// Entry `index` of `array`, on which the caller took a reference.
    fn new(array: Array, index: u32) -> Status {
        Status {
            array,
            index,
            submitted: None,
            result: S_OK,
        }
    }

    /// Writes the entry: the requests before it are done.
    fn write(self) {
        let entry = self.entry();
        let hr = self.result;
        memory_trace::record(
            Kind::StorageStatus,
            entry.as_ptr() as usize,
            0,
            [u64::from(hr as u32), 0, 0],
        );
        entry.store(hr, Ordering::Release);
        if let Some(at) = self.submitted {
            batch_written(at.elapsed());
        }
    }

    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    queue(this, Command::Read(Read::new(request)));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(this, Command::Status(Status::new(array, index)));
}

/// `EnqueueSignal(fence, value)`: the fence moves to `value` once every
/// request enqueued before has finished (in order with the status entries
/// around it).
extern "system" fn enqueue_signal(this: QueueRef, fence: *mut c_void, value: u64) {
    if !methods_on() {
        missing::<5>(this.cast());
        return;
    }
    if fence.is_null() {
        tracing::warn!(value, "dstorage: a fence signal without a fence");
        return;
    }
    queue(this, Command::Signal(Signal::new(fence, value)));
}

/// `CancelRequestsWithTag(mask, value)`: drops the reads enqueued, held or
/// submitted but not started whose `tag & mask == value`; reads already
/// running finish. A status entry behind them reports the others alone.
extern "system" fn cancel_requests_with_tag(this: QueueRef, mask: u64, value: u64) {
    if !methods_on() {
        missing::<7>(this.cast());
        return;
    }
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let cancelled = lanes.cancel(id, mask, value);
    let due = lanes.take_due();
    // A title waiting to enqueue on this queue has room now.
    if lanes.finish_waiters > 0 {
        scheduler.finished.notify_all();
    }
    drop(lanes);
    fire(due);
    tracing::debug!(
        mask = format_args!("{mask:#x}"),
        value = format_args!("{value:#x}"),
        cancelled = cancelled.len(),
        "dstorage: requests cancelled"
    );
    drop(cancelled);
}

/// `GetErrorEvent`: a manual-reset event the queue's failed requests set,
/// until the title retrieves the error record.
extern "system" fn get_error_event(this: QueueRef) -> HANDLE {
    if !methods_on() {
        return missing::<9>(this.cast()) as isize as HANDLE;
    }
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    let event = *queue.error_event.get_or_init(|| {
        // SAFETY: plain event creation; manual reset, not set.
        unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) as usize }
    });
    if event == 0 {
        tracing::warn!("dstorage: the queue's error event could not be created");
        return std::ptr::null_mut();
    }
    if let Some(scheduler) = scheduler()
        && let Some(lane) = scheduler.lock().lanes.get_mut(&queue.id)
        && lane.error_event.replace(event).is_none()
        && lane.errors > 0
    {
        // SAFETY: the event we just created.
        unsafe { SetEvent(event as HANDLE) };
    }
    event as HANDLE
}

/// The start of the error record the title passes: the failures since the
/// last retrieval, then the first failure's result and what failed (the
/// public PC header's layout, which a console record is taken to share).
/// The first failure ends in a union holding pointers, so it is 8-byte
/// aligned and starts at 8, after 4 bytes of padding. Only these 16 bytes
/// are known; the padding and the rest of the record are left alone.
#[repr(C)]
struct ErrorRecordStart {
    failures: u32,
    _padding: u32,
    first: HRESULT,
    /// 0: a request; -1: nothing failed.
    command: i32,
}

/// `RetrieveErrorRecord(record)`: writes the record's start, then counts
/// afresh and resets the error event.
extern "system" fn retrieve_error_record(this: QueueRef, record: *mut ErrorRecordStart) {
    if !methods_on() {
        missing::<10>(this.cast());
        return;
    }
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    let (failures, first) = scheduler()
        .and_then(|s| {
            let mut lanes = s.lock();
            let lane = lanes.lanes.get_mut(&queue.id)?;
            let taken = (lane.errors, lane.first_error);
            (lane.errors, lane.first_error) = (0, S_OK);
            if let Some(&event) = queue.error_event.get() {
                // SAFETY: the queue's event.
                unsafe { ResetEvent(event as HANDLE) };
            }
            Some(taken)
        })
        .unwrap_or((0, S_OK));
    if record.is_null() {
        return;
    }
    let command = if failures == 0 { -1 } else { 0 };
    // SAFETY: the title passes room for its record, which starts so; the
    // padding is not written.
    unsafe {
        std::ptr::addr_of_mut!((*record).failures).write_unaligned(failures);
        std::ptr::addr_of_mut!((*record).first).write_unaligned(first);
        std::ptr::addr_of_mut!((*record).command).write_unaligned(command);
    }
}

/// Adds a command to the queue; blocks while the queue is full, and
/// submits on its own once half of it is enqueued, as the console does.
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            // closed: dropped (a status releases its array, a read its
            // file) after the lock, as arguments drop after locals
            return;
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Full with reads held for a Submit the title cannot make while it
        // waits here: they go now, page lists as they are.
        if !lane.held.is_empty() {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!("dstorage: a full queue's reads into physical pages start before the title's Submit");
            }
            let reads = lanes.submit(id);
            scheduler.wake(&lanes, reads);
            // Entries with no read before them are done already, and no
            // read may be left to end the wait below.
            continue;
        } else if !lane.auto_submit && !lane.unsubmitted.is_empty() {
            // mac: full of requests that wait for a Submit the title cannot
            // make while it waits here (`MACBOX_DSTORAGE_OPTIONS`).
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!("dstorage: a full queue with auto-submit disabled submitted before the title's Submit");
            }
            let reads = lanes.submit(id);
            scheduler.wake(&lanes, reads);
            // Entries with no read before them are done already, and no
            // read may be left to end the wait below.
            continue;
        }
        lanes = scheduler.wait_finished(lanes);
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.push(command);
    if lane.auto_submit && lane.unsubmitted.len() >= (lane.capacity / 2).max(1) {
        let capacity = lane.capacity;
        let reads = lanes.submit_as(id, false);
        scheduler.wake(&lanes, reads);
        let held = lanes.lanes.get(&id).map_or(0, |l| l.held.len());
        let n = AUTO_SUBMITS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                capacity,
                held,
                "dstorage: a queue half full submitted itself; reads into physical pages wait for the title's Submit"
            );
        }
    }
    // Submits on the way may have made fence signals due.
    let due = lanes.take_due();
    drop(lanes);
    fire(due);
}

extern "system" fn submit(this: QueueRef) {
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len() + l.held.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    let before = lanes.overtaken[0];
    let reads = lanes.submit(id);
    scheduler.wake(&lanes, reads);
    let due = lanes.take_due();
    let [submits, reads, statuses] = lanes.overtaken;
    if submits != before && submits.is_power_of_two() {
        let order = if lanes.ordered { "1" } else { "off" };
        let place = if lanes.ordered { "they keep their enqueue order" } else { "they go behind the later reads" };
        tracing::info!(
            "dstorage: {submits} Submits released held commands after later reads: reads reordered {reads}, \
             statuses matched {statuses} (MACBOX_DSTORAGE_ORDER={order}: {place})"
        );
    }
    drop(lanes);
    fire(due);
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. a console title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Reads, inflates and/or unpacks, and writes one request.
fn execute(request: &Request) -> Result<(), HRESULT> {
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| {
        tracing::warn!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            intermediate_size = request.intermediate_size,
            tag = request.tag,
            name = text(request.name).unwrap_or_default(),
            file = file_name(request),
            hr = format_args!("{:#010x}", hr as u32),
            "dstorage: request failed: {why}"
        );
        hr
    };
    if options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        return into_destination(request, size, |out| read_into(request, out).map(|()| size))
            .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 {
        Some(bcpack_tables()?)
    } else {
        None
    };
    let mut source_buf = None;
    let source: &[u8] = if options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `source_size` bytes until completion.
        unsafe { std::slice::from_raw_parts(request.source.cast(), request.source_size as usize) }
    } else {
        // Before the buffer is made: `source_size` is the title's, up to
        // 4 GiB.
        check_range(request).map_err(|hr| fail(hr, "reading the source"))?;
        let buf = source_buf.insert(Scratch::new(request.source_size as usize));
        read_into(request, buf).map_err(|hr| fail(hr, "reading the source"))?;
        buf
    };
    // The console's order: zlib first, then BCPack.
    let mut packed = None;
    let source: &[u8] = if bc != 0 && options & ZLIB != 0 {
        let packed = packed.insert(Scratch::new(request.intermediate_size as usize));
        let n = match inflate(source, packed) {
            Ok(n) => n,
            Err(hr) => inflate_cut(request, source, packed).ok_or_else(|| fail(hr, "zlib"))?,
        };
        &packed[..n]
    } else {
        source
    };
    match tables {
        Some(tables) => into_destination(request, size, |out| {
            bcpack::decode(bc, source, out, tables)
                .map(|()| out.len())
                .map_err(|e| fail(INVALID_DATA, &e.to_string()))
        })?,
        None => inflate_into(request, source, size, inflate, zlib_retry_on(), |hr| {
            fail(hr, "zlib")
        })?,
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(())
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    miniz_oxide::inflate::decompress_slice_iter_to_slice(out, std::iter::once(source), true, false)
        .map_err(|status| {
            tracing::debug!(?status, "dstorage: zlib stream");
            INVALID_DATA
        })
}

/// Whether a zlib stream that ends inside its checksum is taken where the
/// rest is right ([`inflate_cut`]): the default.
/// `MACBOX_DSTORAGE_CUT_TRAILER=0` fails it, as before.
fn cut_trailer_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_CUT_TRAILER").is_none_or(|v| v != "0");
        if !on {
            tracing::info!("MACBOX_DSTORAGE_CUT_TRAILER=0: a zlib stream cut inside its checksum fails");
        }
        on
    })
}

/// Zlib streams taken though cut inside their checksum (diagnostics).
static CUT_STREAMS: AtomicU32 = AtomicU32::new(0);

/// For a zlib stream [`inflate`] refused: inflates it into `out` if all that
/// is wrong is that the source size leaves off some or all of the 4-byte
/// checksum at its end. `None` unless the stream's last block ends, what it
/// holds fills `out` exactly, and the checksum's bytes that are there are
/// right. `out` must be a buffer of ours: with the whole checksum missing,
/// nothing would show that a byte changed there during the inflate.
fn inflate_cut(request: &Request, source: &[u8], out: &mut [u8]) -> Option<usize> {
    if !cut_trailer_on() {
        return None;
    }
    let n = inflate_without_trailer(source, out)?;
    let streams = CUT_STREAMS.fetch_add(1, Ordering::Relaxed) + 1;
    if streams.is_power_of_two() {
        tracing::info!(
            streams,
            file = file_name(request),
            offset = request.offset,
            source_size = request.source_size,
            size = n,
            "dstorage: a zlib stream ends inside its checksum; the rest is right, taken"
        );
    }
    Some(n)
}

/// [`inflate_cut`]'s inflate.
fn inflate_without_trailer(source: &[u8], out: &mut [u8]) -> Option<usize> {
    use miniz_oxide::inflate::{TINFLStatus, core};
    // The header: deflate, a window of at most 32 KiB, its check bits, no
    // preset dictionary.
    let (&[method, flags], deflated) = source.split_first_chunk()?;
    if method & 15 != 8
        || method >> 4 > 7
        || !u16::from_be_bytes([method, flags]).is_multiple_of(31)
        || flags & 0x20 != 0
    {
        return None;
    }
    let whole = core::inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
    let (status, read, n) = core::decompress(&mut core::DecompressorOxide::new(), deflated, out, 0, whole);
    let trailer = &deflated[read..];
    (status == TINFLStatus::Done
        && n == out.len()
        && trailer.len() < 4
        && adler32(out).to_be_bytes().starts_with(trailer))
    .then_some(n)
}

/// The Adler-32 checksum zlib streams end with (RFC 1950).
fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    // As many bytes as cannot overflow `b` before the remainder.
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

/// Whether a zlib stream whose inflate into its destination fails is
/// inflated again beside it: the default. `MACBOX_DSTORAGE_ZLIB_RETRY=0`
/// fails the request at once, as before.
fn zlib_retry_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_ZLIB_RETRY").is_none_or(|v| v != "0");
        if !on {
            tracing::info!("MACBOX_DSTORAGE_ZLIB_RETRY=0: a failed zlib inflate is not retried");
        }
        on
    })
}

/// Zlib streams that failed in place and inflated beside (diagnostics).
static ZLIB_RETRIES: AtomicU32 = AtomicU32::new(0);

/// Inflates a zlib-only request's `source` into its destination, in place.
/// The inflate reads its matches back out of the destination and checks
/// the stream's checksum over it at the end, so a byte written there from
/// elsewhere meanwhile (or a memory source that changed under it) fails
/// the stream, and the damage stays. With `retry`, a stream that fails in
/// place is inflated again into a buffer of ours: if that passes, exactly
/// the bytes it produced are copied in, and the hit is logged; if not, the
/// first failure stands (unless the stream is only cut inside its
/// checksum, [`inflate_cut`]), with the bytes inflated in place left as they
/// are. A stream that inflates in place costs nothing more. `failed` sees
/// the inflate's failure (not the destination's, which logs its own).
fn inflate_into(
    request: &Request,
    source: &[u8],
    size: usize,
    decode: fn(&[u8], &mut [u8]) -> Result<usize, HRESULT>,
    retry: bool,
    failed: impl Fn(HRESULT) -> HRESULT,
) -> Result<(), HRESULT> {
    let mut inflated = None;
    let first = into_destination(request, size, |out| {
        let result = decode(source, out);
        inflated = Some(result.is_ok());
        result
    });
    if inflated != Some(false) {
        return first;
    }
    if !retry {
        return first.map_err(failed);
    }
    let mut beside = Scratch::new(size);
    if let Some(n) = inflate_cut(request, source, &mut beside) {
        return into_destination(request, n, |out| {
            out.copy_from_slice(&beside);
            Ok(n)
        });
    }
    let Ok(n) = decode(source, &mut beside) else {
        return first.map_err(failed);
    };
    into_destination(request, n, |out| {
        out.copy_from_slice(&beside[..n]);
        Ok(n)
    })?;
    let retries = ZLIB_RETRIES.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::warn!(
        retries,
        options = format_args!("{:#x}", request.options),
        destination = format_args!("{:#x}", request.destination as usize),
        page_offset = request.page_offset & 0xffff,
        size,
        written = n,
        file = file_name(request),
        offset = request.offset,
        "dstorage: a zlib stream failed in place and inflated beside it: its destination \
         (or memory source) changed during the inflate; copied in"
    );
    Ok(())
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// Load BCPack constant tables from `MACBOX_BCPACK_TABLES` if set, otherwise
/// use the built-in format constant tables bundled in `gdk-formats`.
/// `MACBOX_BCPACK_OLD_BC7=1` reads the BC7 dictionary as before its fix, for
/// an A/B.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    let old_bc7 = std::env::var_os("MACBOX_BCPACK_OLD_BC7").is_some_and(|v| v == "1");
    if old_bc7 {
        tracing::info!("dstorage: BCPack BC7 dictionary read the old way (MACBOX_BCPACK_OLD_BC7)");
    }
    if let Some(path) = std::env::var_os("MACBOX_BCPACK_TABLES").filter(|v| !v.is_empty()) {
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("reading {}: {e}", std::path::Path::new(&path).display()))?;
        return Tables::parse_with(&bytes, old_bc7)
            .map_err(|e| format!("parsing BCPack tables: {e}"));
    }
    Tables::builtin_with(old_bc7).map_err(|e| format!("parsing built-in BCPack tables: {e}"))
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR
        .get()
        .ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// A buffer for one request (a source read from a file, zlib's output on
/// its way to BCPack, a destination's bytes on their way to scattered
/// pages), drawn from a pool left by earlier requests so multi-megabyte
/// requests avoid fresh zeroed allocations. The pool keeps up to
/// [`SCRATCH_KEPT`] bytes.
struct Scratch {
    buffer: Vec<u8>,
    len: usize,
}

/// Bytes the pool of [`Scratch`] buffers keeps between requests.
const SCRATCH_KEPT: usize = 128 << 20;

static SCRATCH: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

impl Scratch {
    /// `len` bytes, of whatever an earlier request left in them: the
    /// smallest kept buffer that is large enough, or a new one.
    fn new(len: usize) -> Scratch {
        let mut pool = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        let fit = (0..pool.len())
            .filter(|&i| pool[i].len() >= len)
            .min_by_key(|&i| pool[i].len());
        let buffer = match fit {
            Some(i) => pool.swap_remove(i),
            None => {
                drop(pool);
                #[cfg(test)]
                tests::ALLOCATED.set(tests::ALLOCATED.get() + len);
                vec![0; len]
            }
        };
        Scratch { buffer, len }
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.buffer[..self.len]
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buffer[..self.len]
    }
}

impl Drop for Scratch {
    /// Returns the buffer to the pool, dropping the smallest kept buffers
    /// while the pool holds more than [`SCRATCH_KEPT`] bytes.
    fn drop(&mut self) {
        let buffer = std::mem::take(&mut self.buffer);
        if buffer.len() > SCRATCH_KEPT {
            return;
        }
        let mut pool = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        pool.push(buffer);
        let mut kept: usize = pool.iter().map(Vec::len).sum();
        while kept > SCRATCH_KEPT {
            let Some(smallest) = (0..pool.len()).min_by_key(|&i| pool[i].len()) else {
                break;
            };
            kept -= pool.swap_remove(smallest).len();
        }
    }
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// Whether the file holds all of a file request's source; what reading
/// past its end gives, if not.
fn check_range(request: &Request) -> Result<(), HRESULT> {
    // SAFETY: a file object we created; the request's `FileHold` keeps it.
    let len = unsafe { &*request.source.cast::<Instance<File>>() }.state.len;
    let end = request.offset.checked_add(u64::from(request.source_size));
    match len {
        Some(len) if request.source_size != 0 && end.is_none_or(|end| end > len) => Err(END_OF_FILE),
        _ => Ok(()),
    }
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len` bytes until completion.
        out.copy_from_slice(unsafe {
            std::slice::from_raw_parts(request.source.cast(), out.len())
        });
        return Ok(());
    }
    // SAFETY: a file object we created; the request's `FileHold` keeps it.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .file;
    let started = std::time::Instant::now();
    let mut done = 0;
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        match file.seek_read(&mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(error) => break Err(from_win32(&error)),
        }
    };
    READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    result
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    if request.options & PAGE_DESTINATION == 0 {
        memory_trace::record(
            Kind::StorageVirtualWrite,
            request.destination as usize,
            len,
            [request.options, request.offset, 0],
        );
        // Raw reads land through the kernel, which does not fault into the
        // GPU side's guard on title buffers; open them first.
        let _writing = gdk_gpu::kernel_will_write(request.destination as usize, len);
        // SAFETY: the title's destination holds `destination_size` bytes, at
        // least `len`, and nothing else writes it until completion.
        let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
        return fill(out).map(drop);
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let count = (offset + len).div_ceil(PAGE);
    // The title's page list, copied: the title may still be filling it
    // (below), so each attempt is judged by the list it wrote through, not
    // by a later read of it.
    let list = || {
        // SAFETY: the title passes a page number per 64 KiB of destination,
        // which holds at least `len` bytes from `offset`.
        unsafe { std::slice::from_raw_parts(request.destination.cast::<usize>(), count) }.to_vec()
    };
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some(mut window) = super::xmem::page_window(&list(), offset, len) {
        return fill(window.bytes()).map(drop);
    }
    let mut data = Scratch::new(len);
    let n = fill(&mut data)?;
    let mut pages = list();
    if super::xmem::write_physical(&pages, offset, &data[..n]) {
        return Ok(());
    }
    // Page number 0 is no page (numbers start at 0x10_0000): a list naming
    // it is one the title has not filled yet. The title writes a request's
    // page list after enqueueing it, and a queue half full is submitted on
    // its own, so a read can start first. Read the list again for a few
    // milliseconds before failing: the title never looks at a request's
    // result, so a failed one is a model or texture left unwritten.
    let mut rereads = 0;
    while pages.contains(&0) && rereads < LATE_LIST_TRIES {
        rereads += 1;
        std::thread::sleep(std::time::Duration::from_millis(1));
        pages = list();
        if !pages.contains(&0) && super::xmem::write_physical(&pages, offset, &data[..n]) {
            let late = LATE_LISTS.fetch_add(1, Ordering::Relaxed) + 1;
            if late.is_power_of_two() {
                tracing::info!(
                    late,
                    rereads,
                    "dstorage: a page list filled after its request started: written late"
                );
            }
            return Ok(());
        }
    }
    // `still_empty`: the list still named page 0 after the last read;
    // else the pages it names could not be written.
    tracing::warn!(
        offset,
        len,
        pages = pages.len(),
        still_empty = pages.contains(&0),
        rereads,
        unknown = super::xmem::unknown_pages(&pages),
        list = format_args!("{:x?}", &pages[..pages.len().min(8)]),
        options = format_args!("{:#x}", request.options),
        file = source_name(request),
        file_offset = request.offset,
        "dstorage: a destination's physical pages could not be written; its request fails"
    );
    Err(E_INVALIDARG)
}

/// The file a request reads, as the title named it, "memory", or "" when
/// its source is not one of our files (null, or options it fails for):
/// safe for any request, unlike [`source_name`].
fn file_name(request: &Request) -> &str {
    let supported = ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE;
    if request.options & MEMORY_SOURCE == 0
        && (request.source.is_null() || request.options & !supported != 0)
    {
        return "";
    }
    source_name(request)
}

/// The file a request reads, as the title named it, or "memory". Only for
/// a request with a file source or a memory one.
fn source_name(request: &Request) -> &str {
    if request.options & MEMORY_SOURCE != 0 {
        return "memory";
    }
    // SAFETY: a file object we created; the request's `FileHold` keeps it
    // until after the last call here.
    &unsafe { &*request.source.cast::<Instance<File>>() }.state.path
}

/// Queues that submitted themselves, half full (diagnostics).
static AUTO_SUBMITS: AtomicU32 = AtomicU32::new(0);

/// Milliseconds a page list naming page 0 is read again for.
const LATE_LIST_TRIES: u32 = 8;
/// Page lists filled after their request started (written late).
static LATE_LISTS: AtomicU32 = AtomicU32::new(0);

/// Slots by the 2020 order, which the argument shapes at a console
/// title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
/// Spare slots follow, as on the factory: `create_queue` hands this table
/// out for whatever queue interface the title asks for, and a method a
/// newer interface adds logs its offset instead of jumping into whatever
/// lies past the table.
static QUEUE_VTABLE: Methods<16> = Methods([
    query_instance::<Queue> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (),          // 0x18
    enqueue_status as *const (),           // 0x20
    enqueue_signal as *const (),           // 0x28 (2020: fence signal)
    submit as *const (),                   // 0x30
    cancel_requests_with_tag as *const (), // 0x38 (2020: cancel by tag)
    close as *const (),                    // 0x40
    get_error_event as *const (),          // 0x48 (2020: error event)
    retrieve_error_record as *const (),    // 0x50 (2020: error record)
    missing::<11> as *const (),            // 0x58 (2020: queue info)
    missing::<12> as *const (),   // 0x60
    missing::<13> as *const (),   // 0x68
    missing::<14> as *const (),   // 0x70
    missing::<15> as *const (),   // 0x78
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::ffi::OsStrExt;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            first: QueueDesc2020 {
                source_type,
                capacity: 0x80,
                priority: 0,
                name: c"test".as_ptr(),
            },
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "system" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    /// A table's slots from `first` on are non-null logging stubs, each its
    /// own.
    fn spares_are_distinct(table: &[*const ()], first: usize) {
        let spares = &table[first..];
        assert!(spares.iter().all(|f| !f.is_null()));
        for (i, f) in spares.iter().enumerate() {
            assert!(!spares[..i].contains(f), "spare slot {} repeats", first + i);
        }
    }

    /// The queue's and the status array's tables have spare slots past the
    /// known ones, so a method a newer interface adds never jumps past the
    /// table.
    #[test]
    fn the_tables_have_room_after_their_last_method() {
        assert!(QUEUE_VTABLE.0.len() >= 16, "{} queue slots", QUEUE_VTABLE.0.len());
        spares_are_distinct(&QUEUE_VTABLE.0, 12);
        assert!(STATUS_VTABLE.0.len() >= 8, "{} status slots", STATUS_VTABLE.0.len());
        spares_are_distinct(&STATUS_VTABLE.0, 5);
    }

    /// A call to a spare slot returns `E_NOTIMPL` (and logs its offset).
    #[test]
    fn spare_slots_answer_not_implemented() {
        assert!(QUEUE_VTABLE.0.len() >= 16 && STATUS_VTABLE.0.len() >= 8);
        let (queue, array) = (new_queue(0), status_array(1));
        for slot in [0x60, 0x68, 0x70, 0x78] {
            let f: extern "system" fn(*mut c_void) -> HRESULT = call(queue, slot);
            assert_eq!(f(queue), E_NOTIMPL, "queue slot {slot:#x}");
        }
        for slot in [0x28, 0x30, 0x38] {
            let f: extern "system" fn(*mut c_void) -> HRESULT = call(array, slot);
            assert_eq!(f(array), E_NOTIMPL, "status slot {slot:#x}");
        }
        void(queue, 0x40);
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, options), 0x18);
        assert_eq!(size_of::<QueueDesc2020>(), 0x18);
        assert_eq!(size_of::<ErrorRecordStart>(), 16);
        assert_eq!(std::mem::offset_of!(ErrorRecordStart, first), 8);
        assert_eq!(std::mem::offset_of!(ErrorRecordStart, command), 12);
    }

    /// Release benchmark of a write to an address, whose way into the guards
    /// (`gdk_gpu::kernel_will_write`) and out again crosses the border of two
    /// crates: what link-time optimization could shorten. No tracker holds
    /// the memory. Alone, then with the bytes copied in, as a read has them.
    /// `MACBOX_FAULT_TRACKING=1 tools/macos/test-wine.sh --release -p gdk-hle
    /// --lib into_destination_time -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn into_destination_time() {
        const ROUNDS: usize = 41;
        let source = pattern(1 << 20);
        let mut memory = vec![0u8; 16 << 20];
        for (len, copied) in [
            (4 << 10, false),
            (64 << 10, false),
            (1 << 20, false),
            (4 << 10, true),
            (64 << 10, true),
        ] {
            let requests: Vec<Request> = memory
                .chunks_exact_mut(len)
                .map(|to| request(0, to.as_mut_ptr().cast(), len, std::ptr::null(), 0, len))
                .collect();
            let calls = 20_000;
            let mut times: Vec<f64> = (0..ROUNDS)
                .map(|_| {
                    let started = Instant::now();
                    for request in requests.iter().cycle().take(calls) {
                        let done = into_destination(std::hint::black_box(request), len, |out| {
                            if copied {
                                out.copy_from_slice(&source[..len]);
                            }
                            out[0] = 1;
                            Ok(len)
                        });
                        assert!(done.is_ok());
                    }
                    started.elapsed().as_nanos() as f64 / calls as f64
                })
                .collect();
            times.sort_by(f64::total_cmp);
            println!(
                "{:5} KiB{}: {:7.1} ns a call (median; best {:.1}, upper quartile {:.1})",
                len >> 10,
                if copied { ", copied in" } else { "           " },
                times[ROUNDS / 2],
                times[0],
                times[ROUNDS * 3 / 4]
            );
        }
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] =
            buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), INVALID_DATA);
        assert_eq!(result(array, 0), END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    #[test]
    fn only_an_honoured_option_stops_a_queue_submitting_itself() {
        assert!(auto_submits(false, AUTO_SUBMIT_DISABLED));
        assert!(auto_submits(true, 0));
        assert!(auto_submits(true, 2));
        assert!(!auto_submits(true, AUTO_SUBMIT_DISABLED));
    }

    #[test]
    fn half_a_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            first: QueueDesc2020 {
                source_type: 0,
                capacity: 4,
                priority: 1,
                name: c"small".as_ptr(),
            },
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        enqueue_status(queue, array, 0); // the second of four: no submit needed
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, pattern(64)[8..24]);
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            idle: 0,
            finish_waiters: 0,
            clock: [0; CLASSES],
            now: 0,
            lane_now: [0; CLASSES],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            pages: 0,
            since: None,
            ordered: false,
            overtaken: [0; 3],
            oldest: false,
            realtime: true,
            firing: Arc::default(),
        }
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        lane.unsubmitted.push(Command::Read(Read {
            request: r,
            file: None,
        }));
    }

    /// Lanes of normal, high and real-time priority, 400 equal reads
    /// each, submitted; with `realtime` false real-time is high's class.
    fn three_priorities(oldest: bool, realtime: bool) -> [u32; 3] {
        let mut l = lanes(STAGING);
        (l.oldest, l.realtime) = (oldest, realtime);
        for (id, priority) in [0, 1, 2].into_iter().enumerate() {
            let mut lane = Lane::new(priority, 4096);
            lane.class = class_of(priority, realtime);
            l.lanes.insert(id as u64, lane);
        }
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        for id in 0..3 {
            l.submit(id);
        }
        let mut started = [0u32; 3];
        for _ in 0..330 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            l.finish(&job, Ok(()));
        }
        started
    }

    /// Each level gets about ten times the bytes of the one below.
    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let started = three_priorities(false, true);
        assert_eq!(started.iter().sum::<u32>(), 330);
        assert_eq!(started, [3, 30, 297], "{started:?}");
        // As before, with MACBOX_DSTORAGE_REALTIME=high: normal gets about a
        // tenth of what high and real-time get together.
        let started = three_priorities(false, false);
        assert_eq!(started[1] + started[2], 300, "{started:?}");
        assert_eq!(started[0], 30, "{started:?}");
        assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
    }

    /// With the oldest batch first, the round robin between priorities
    /// stays; within one, the queue submitted first goes first.
    #[test]
    fn oldest_first_keeps_the_priorities_round_robin() {
        assert_eq!(three_priorities(true, true), [3, 30, 297]);
        assert_eq!(three_priorities(true, false), [30, 300, 0]);
    }

    #[test]
    fn priorities_map_to_four_classes() {
        let classes = [i8::MIN, -1, 0, 1, 2, i8::MAX].map(|p| class_of(p, true));
        assert_eq!(classes, [0, 0, 1, 2, 3, 3]);
        let classes = [i8::MIN, -1, 0, 1, 2, i8::MAX].map(|p| class_of(p, false));
        assert_eq!(classes, [0, 0, 1, 2, 2, 2]);
    }

    /// One lane per class, inserted low to real-time (so sequence numbers
    /// run against priority), one read each: the first starts at equal
    /// virtual time.
    fn first_starts(realtime: bool, oldest: bool) -> Vec<u64> {
        let mut l = lanes(STAGING);
        (l.realtime, l.oldest) = (realtime, oldest);
        for id in 0..4 {
            let mut lane = Lane::new(0, 64);
            lane.class = id as usize;
            l.lanes.insert(id, lane);
            read(&mut l, id, 0, 16);
            l.submit(id);
        }
        (0..4).map(|_| l.start().unwrap().lane).collect()
    }

    /// At equal virtual time the higher class starts first; before, the
    /// lower one did.
    #[test]
    fn a_tie_in_virtual_time_starts_the_higher_class() {
        for oldest in [false, true] {
            assert_eq!(first_starts(true, oldest), [3, 2, 1, 0]);
            assert_eq!(first_starts(false, oldest), [0, 1, 2, 3]);
        }
        // A later tie: ten 1 KiB real-time reads against one 1 KiB high
        // read, after one of each has run, still goes to real-time.
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(1, 64));
        l.lanes.insert(1, Lane::new(2, 64));
        read(&mut l, 0, 0, 1024);
        read(&mut l, 0, 0, 1024);
        for _ in 0..20 {
            read(&mut l, 1, 0, 1024);
        }
        l.submit(0);
        l.submit(1);
        let order: Vec<u64> = (0..12).map(|_| l.start().unwrap().lane).collect();
        assert_eq!(order, [1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
        let next = l.start().unwrap().lane;
        assert_eq!(next, 0, "high's turn after ten real-time reads");
    }

    /// Classes that resume together in one burst start from the same
    /// time (`now`, the class time of the last start): high's read goes
    /// before low's, submitted first; before, low's went first.
    #[test]
    fn a_burst_after_idle_starts_the_higher_class() {
        for realtime in [true, false] {
            let mut l = lanes(STAGING);
            l.realtime = realtime;
            l.lanes.insert(0, Lane::new(-1, 64));
            l.lanes.insert(1, Lane::new(1, 64));
            // Both idle, with credit left behind below the last start.
            (l.clock, l.now) = ([5, 0, 7, 0], 50);
            read(&mut l, 0, 0, 100);
            l.submit(0);
            read(&mut l, 1, 0, 100);
            l.submit(1);
            assert_eq!((l.clock[0], l.clock[2]), (50, 50));
            let first = l.start().unwrap().lane;
            assert_eq!(first, if realtime { 1 } else { 0 });
        }
    }

    /// With staging full, among reads that need none at equal class time,
    /// the higher class's starts.
    #[test]
    fn an_unstaged_tie_starts_the_higher_class() {
        for realtime in [true, false] {
            let mut l = lanes(100);
            l.realtime = realtime;
            for (id, class) in [(0, 0), (1, 1), (2, 2)] {
                let mut lane = Lane::new(0, 64);
                lane.class = class;
                l.lanes.insert(id, lane);
            }
            // Lane 0 (low) takes the staging; the next compressed read waits.
            read(&mut l, 0, ZLIB, 90);
            l.submit(0);
            let staged = l.start().unwrap();
            assert_eq!(staged.lane, 0);
            read(&mut l, 2, ZLIB, 90);
            read(&mut l, 1, 0, 16); // raw: no staging
            read(&mut l, 2, MEMORY_SOURCE | ZLIB, 16); // memory: no staging
            l.submit(1);
            l.submit(2);
            l.clock = [0; CLASSES];
            let next = l.start().unwrap();
            assert_eq!(next.staging, 0);
            // Before, the lower class was picked first, and its read
            // needed no staging.
            assert_eq!(next.lane, if realtime { 2 } else { 1 });
        }
    }

    /// Enqueues status entry `index` of `array` on lane `id`.
    fn status_in(l: &mut Lanes, id: u64, array: Array, index: u32) {
        add_ref_instance(array);
        // SAFETY: an array we created.
        unsafe { (*array).state.entries[index as usize].store(E_PENDING, Ordering::Release) };
        let lane = l.lanes.get_mut(&id).unwrap();
        let status = Status::new(array, index);
        lane.unsubmitted.push(Command::Status(status));
    }

    /// The title's batches, one per queue, start in the order they were
    /// submitted (the order the title retires them in) whatever the bytes
    /// each queue started before; fairly shared, they interleave.
    #[test]
    fn the_oldest_batch_starts_first() {
        for oldest in [false, true] {
            let mut l = lanes(STAGING);
            l.oldest = oldest;
            let array = status_array(3).cast::<Instance<StatusArray>>();
            for id in 0..3 {
                l.lanes.insert(id, Lane::new(2, 4096));
            }
            // Queue 2 has started more bytes before: fairness puts it last.
            l.lanes.get_mut(&2).unwrap().clock = 1 << 30;
            for (index, id) in [2, 0, 1].into_iter().enumerate() {
                for _ in 0..4 {
                    read(&mut l, id, 0, 4096);
                }
                status_in(&mut l, id, array, index as u32);
                l.submit(id);
            }
            let order: Vec<u64> = (0..12)
                .map(|_| {
                    let job = l.start().unwrap();
                    l.finish(&job, Ok(()));
                    job.lane
                })
                .collect();
            if oldest {
                assert_eq!(order, [2, 2, 2, 2, 0, 0, 0, 0, 1, 1, 1, 1]);
            } else {
                assert_ne!(order[..4], [2, 2, 2, 2], "{order:?}");
            }
            for index in 0..3 {
                assert_eq!(result(array.cast(), index), S_OK);
            }
        }
    }

    /// Six workers kept busy, each read taking one step, over four queues
    /// holding a batch of 24 equal reads and a status entry each, submitted
    /// one after another: oldest first writes batch i's entry at step
    /// 24 (i + 1); shared fairly, every entry comes near the end. The last
    /// is written at the same step either way.
    #[test]
    fn oldest_first_completes_batches_in_turn() {
        for oldest in [false, true] {
            let mut l = lanes(STAGING);
            l.oldest = oldest;
            let array = status_array(4).cast::<Instance<StatusArray>>();
            for id in 0..4 {
                l.lanes.insert(id, Lane::new(2, 4096));
                for _ in 0..24 {
                    read(&mut l, id, 0, 4096);
                }
                status_in(&mut l, id, array, id as u32);
                l.submit(id);
            }
            let mut running = std::collections::VecDeque::new();
            let mut written = [0usize; 4];
            for step in 1..=96 {
                while running.len() < 6
                    && let Some(job) = l.start()
                {
                    running.push_back(job);
                }
                let job = running.pop_front().unwrap();
                l.finish(&job, Ok(()));
                for (index, at) in written.iter_mut().enumerate() {
                    if *at == 0 && result(array.cast(), index as u32) == S_OK {
                        *at = step;
                    }
                }
            }
            if oldest {
                assert_eq!(written, [24, 48, 72, 96]);
            } else {
                assert!(written.iter().all(|&at| at > 90), "{written:?}");
            }
        }
    }

    /// Oldest first, a read waiting for staging lets the oldest read that
    /// needs none go ahead, whichever lane it is on; the status entry still
    /// waits for the read that waited.
    #[test]
    fn oldest_first_lets_the_oldest_unstaged_read_go_ahead() {
        let mut l = lanes(100);
        l.oldest = true;
        l.lanes.insert(0, Lane::new(0, 64));
        l.lanes.insert(1, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60); // blocks on staging
        read(&mut l, 0, MEMORY_SOURCE | ZLIB, 60); // memory source: 0 staging
        status_in(&mut l, 0, array, 0);
        read(&mut l, 1, 0, 16); // raw read on another lane, submitted later
        l.submit(0);
        l.submit(1);
        let first = l.start().unwrap();
        assert_eq!((first.lane, first.seq, first.staging), (0, 0, 60));
        let lane0_mem = l.start().unwrap();
        let lane1_raw = l.start().unwrap();
        let mem = (lane0_mem.lane, lane0_mem.seq, lane0_mem.staging);
        assert_eq!(mem, (0, 2, 0));
        assert_eq!((lane1_raw.lane, lane1_raw.staging), (1, 0));
        assert!(l.start().is_none());
        l.finish(&lane0_mem, Ok(()));
        l.finish(&lane1_raw, Ok(()));
        assert_eq!(result(array.cast(), 0), E_PENDING);
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        assert_eq!((second.lane, second.seq, second.staging), (0, 1, 60));
        l.finish(&second, Ok(()));
        assert_eq!(result(array.cast(), 0), S_OK);
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0);
        let first = l.start().unwrap();
        // Second compressed read waits for staging (60 + 60 > 100), so the
        // staging-free raw read goes ahead of it rather than stalling.
        let raw = l.start().unwrap();
        assert_eq!((first.staging, raw.staging), (60, 0));
        assert!(l.start().is_none(), "60 + 60 > 100");
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        assert_eq!(second.staging, 60);
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0);
        assert!(l.start().is_none());
        l.finish(&second, Ok(()));
        assert!(l.start().is_some());
    }

    #[test]
    fn reads_without_staging_go_ahead_of_one_waiting_for_it() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        l.lanes.insert(1, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        add_ref_instance(array);
        // SAFETY: an array we created.
        unsafe { (*array).state.entries[0].store(E_PENDING, Ordering::Release) };
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60); // blocks on staging
        read(&mut l, 0, MEMORY_SOURCE | ZLIB, 60); // memory source: 0 staging
        l.lanes
            .get_mut(&0)
            .unwrap()
            .unsubmitted
            .push(Command::Status(Status::new(array, 0)));
        read(&mut l, 1, 0, 16); // raw read on another lane: 0 staging
        l.submit(0);
        l.submit(1);
        let first = l.start().unwrap();
        assert_eq!((first.lane, first.staging), (0, 60));
        // Lane 1 has lower lane clock (0 < 60), so its raw read goes next,
        // then lane 0's memory-source read, while lane 0's second compressed
        // read still waits for staging.
        let lane1_raw = l.start().unwrap();
        let lane0_mem = l.start().unwrap();
        assert_eq!((lane1_raw.lane, lane1_raw.staging), (1, 0));
        assert_eq!((lane0_mem.lane, lane0_mem.staging), (0, 0));
        assert!(l.start().is_none());
        // Finishing the bypassed read must not release the status entry ahead
        // of the waiting compressed read.
        l.finish(&lane0_mem, Ok(()));
        assert_eq!(result(array.cast(), 0), E_PENDING);
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        assert_eq!((second.lane, second.staging), (0, 60));
        l.finish(&second, Ok(()));
        assert_eq!(result(array.cast(), 0), S_OK);
    }

    /// A scheduler without workers, lanes as [`lanes`].
    fn bare_scheduler(lanes: Lanes) -> Scheduler {
        Scheduler {
            lanes: Mutex::new(lanes),
            work: Condvar::new(),
            finished: Condvar::new(),
        }
    }

    /// One zlib read of 16 bytes (16 of staging) and a status entry
    /// behind it, started: the job, and the array.
    fn one_started_read(l: &mut Lanes) -> (Job, Array) {
        l.lanes.insert(0, Lane::new(0, 8));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        read(l, 0, ZLIB, 16);
        status_in(l, 0, array, 0);
        l.submit(0);
        let job = l.start().unwrap();
        assert_eq!(l.staged, 16);
        (job, array)
    }

    /// A request whose run panics fails with `E_FAIL`: its staging is
    /// freed, it no longer runs, and the status entry behind it is written.
    #[test]
    fn a_panicking_request_fails_and_finishes() {
        let scheduler = bare_scheduler(lanes(STAGING));
        let (job, array) = one_started_read(&mut scheduler.lock());
        let done = run_job(&scheduler, job, |_| panic!("injected"), true);
        assert_eq!(done.staged, 0);
        assert!(done.lanes[&0].running.is_empty());
        assert!(done.lanes[&0].statuses.is_empty());
        assert_eq!(result(array.cast(), 0), E_FAIL);
        drop(done);

        let scheduler = bare_scheduler(lanes(STAGING));
        let (job, array) = one_started_read(&mut scheduler.lock());
        let done = run_job(&scheduler, job, |_| Ok(()), true);
        assert_eq!(done.staged, 0);
        assert_eq!(result(array.cast(), 0), S_OK);
    }

    /// With `MACBOX_DSTORAGE_CATCH=0` the panic goes on, as before: the
    /// read stays running and the status entry pending.
    #[test]
    fn without_the_catch_a_panic_leaves_the_read_running() {
        let scheduler = bare_scheduler(lanes(STAGING));
        let (job, array) = one_started_read(&mut scheduler.lock());
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(run_job(&scheduler, job, |_| panic!("injected"), false));
        }));
        assert!(unwound.is_err());
        let done = scheduler.lock();
        assert_eq!(done.staged, 16);
        assert!(done.lanes[&0].running.contains(&0));
        assert_eq!(result(array.cast(), 0), E_PENDING);
    }

    /// A request with no source is named safely in logs.
    #[test]
    fn file_names_are_safe_for_any_source() {
        let memory = [0u8; 4];
        let named = |options, source: *const c_void| {
            file_name(&request(options, std::ptr::null_mut(), 0, source, 0, 0)).to_owned()
        };
        assert_eq!(named(0, std::ptr::null()), "");
        assert_eq!(named(PAGE_SOURCE, memory.as_ptr().cast()), "");
        assert_eq!(named(MEMORY_SOURCE, memory.as_ptr().cast()), "memory");
        let (dir, file) = file_with(&pattern(4));
        assert!(
            named(ZLIB, file).ends_with("data.bin"),
            "{}",
            named(ZLIB, file)
        );
        drop(dir);
    }

    /// An inflate that writes a byte of its own into its output once (a
    /// write from elsewhere landing mid-inflate) and then fails, as the
    /// checksum would; every later call inflates.
    fn inflate_hit_once(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
        static HIT: AtomicBool = AtomicBool::new(false);
        let n = inflate(source, out)?;
        if !HIT.swap(true, Ordering::Relaxed) {
            out[0] ^= 0xff;
            return Err(INVALID_DATA);
        }
        Ok(n)
    }

    /// A zlib request into `out` from memory.
    fn zlib_from(packed: &[u8], out: &mut [u8]) -> Request {
        request(
            ZLIB | MEMORY_SOURCE,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        )
    }

    /// A stream whose inflate in place was hit is inflated again beside and
    /// copied in, exactly what it produced: a destination longer than the
    /// stream keeps its tail, though the pool's buffers hold old bytes.
    /// Without the retry the request fails with the damaged byte in place.
    #[test]
    fn a_zlib_stream_hit_in_place_is_inflated_beside() {
        // Dirty the pool with a buffer of the destination's size.
        let plain = pattern(5000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let mut out = vec![0xaau8; 6000];
        drop({
            let mut dirty = Scratch::new(out.len());
            dirty.fill(0xcc);
            dirty
        });
        let before = ZLIB_RETRIES.load(Ordering::Relaxed);
        let r = zlib_from(&packed, &mut out);
        assert_eq!(
            inflate_into(&r, &packed, out.len(), inflate_hit_once, true, |hr| hr),
            Ok(())
        );
        assert_eq!(out[..plain.len()], plain);
        assert!(
            out[plain.len()..].iter().all(|&b| b == 0xaa),
            "the tail was written"
        );
        assert!(ZLIB_RETRIES.load(Ordering::Relaxed) > before);

        // As before: the first failure stands.
        let mut out = vec![0u8; plain.len()];
        let r = zlib_from(&packed, &mut out);
        let hit_twice = |source: &[u8], out: &mut [u8]| -> Result<usize, HRESULT> {
            inflate(source, out)?;
            out[0] ^= 0xff;
            Err(INVALID_DATA)
        };
        assert_eq!(
            inflate_into(&r, &packed, out.len(), hit_twice, false, |hr| hr),
            Err(INVALID_DATA)
        );
        assert_eq!(out[0], plain[0] ^ 0xff);
        assert_eq!(out[1..], plain[1..]);
    }

    /// A stream that is bad in itself (its checksum flipped) fails with or
    /// without the retry, and what inflated in place stays there.
    #[test]
    fn a_bad_zlib_stream_fails_with_its_bytes_in_place() {
        let plain = pattern(3000);
        let mut packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let len = packed.len();
        for b in &mut packed[len - 4..] {
            *b ^= 0xff;
        }
        for retry in [true, false] {
            let mut out = vec![0u8; plain.len()];
            let r = zlib_from(&packed, &mut out);
            assert_eq!(
                inflate_into(&r, &packed, out.len(), inflate, retry, |hr| hr),
                Err(INVALID_DATA)
            );
            assert_eq!(out, plain);
        }
    }

    /// A zlib stream whose source size leaves off some or all of its
    /// checksum inflates; one cut further, damaged, with a wrong checksum
    /// (whole or cut), or that does not fill its destination still fails.
    #[test]
    fn a_zlib_stream_cut_inside_its_checksum_inflates() {
        let plain = pattern(70_000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let whole = packed.len();
        assert_eq!(adler32(&plain).to_be_bytes(), packed[whole - 4..]);
        let run = |packed: &[u8], size: usize| {
            let mut out = vec![0u8; size];
            let done = execute(&zlib_from(packed, &mut out));
            done.map(|()| out)
        };
        for cut in 0..=4 {
            assert!(run(&packed[..whole - cut], plain.len()) == Ok(plain.clone()), "{cut} bytes cut");
        }
        let bad = Err(INVALID_DATA);
        for cut in [5, 6, 100, whole - 2, whole - 1] {
            assert!(run(&packed[..whole - cut], plain.len()) == bad, "{cut} bytes cut");
        }
        for (at, cut) in [(whole - 4, 0), (whole - 1, 0), (whole - 4, 3), (whole - 2, 1), (1, 4), (0, 4)] {
            let mut damaged = packed[..whole - cut].to_vec();
            damaged[at] ^= 0x10;
            assert!(run(&damaged, plain.len()) == bad, "byte {at} changed, {cut} cut");
        }
        // A changed byte inside, where part of the checksum is there to see it.
        let mut damaged = packed[..whole - 1].to_vec();
        damaged[whole / 2] ^= 0x10;
        assert!(run(&damaged, plain.len()) == bad, "a byte inside changed");
        for size in [plain.len() - 1, plain.len() + 1] {
            assert!(run(&packed[..whole - 4], size) == bad, "{size} bytes wanted");
        }
    }

    /// The same for a stream that holds BCPack data, and for one into pages
    /// that do not follow each other.
    #[test]
    fn cut_zlib_streams_reach_bcpack_and_scattered_pages() {
        use crate::modules::xmem;
        with_test_tables();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&BC4_STREAM, 6);
        for (cut, want) in [(1, Ok(())), (4, Ok(())), (5, Err(INVALID_DATA))] {
            let (_dir, file) = file_with(&packed);
            let mut out = [0u8; 16];
            let mut r = request(ZLIB | 4 << 1, out.as_mut_ptr().cast(), 16, file, 0, packed.len() - cut);
            r.intermediate_size = BC4_STREAM.len() as u32;
            assert_eq!(execute(&r), want, "{cut} bytes cut");
            assert_eq!(out == bc4_blocks(), want.is_ok());
            release_object(file);
        }
        let plain = pattern(PAGE + 5000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let (mut pages, mut given) = ([0usize; 2], 2);
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()), 1);
        pages.reverse();
        let (_dir, file) = file_with(&packed);
        let to = pages.as_mut_ptr().cast();
        let r = request(ZLIB | PAGE_DESTINATION, to, plain.len(), file, 0, packed.len() - 3);
        assert_eq!(execute(&r), Ok(()));
        release_object(file);
        for (k, part) in plain.chunks(PAGE).enumerate() {
            let mut window = xmem::page_window(&pages[k..=k], 0, part.len()).expect("one page");
            assert!(*window.bytes() == *part, "page {k}");
        }
    }

    thread_local! {
        /// Bytes this thread allocated for [`Scratch`] buffers.
        pub(super) static ALLOCATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// A compressed read that runs past the end of its file fails as before,
    /// but without a buffer of its size; one up to the end is made.
    #[test]
    fn a_compressed_read_past_the_end_allocates_nothing() {
        let plain = pattern(3000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let mut contents = vec![0u8; 7];
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let mut out = vec![0u8; plain.len()];
        let to = out.as_mut_ptr().cast();
        let before = ALLOCATED.get();
        for (offset, size) in [(7, 64 << 20), (7, packed.len() + 1), (contents.len() as u64, 1), (u64::MAX, 2)] {
            let r = request(ZLIB, to, plain.len(), file, offset, size);
            assert_eq!(execute(&r), Err(END_OF_FILE), "{size} bytes at {offset}");
        }
        assert_eq!(ALLOCATED.get(), before);
        assert_eq!(execute(&request(ZLIB, to, plain.len(), file, 7, packed.len())), Ok(()));
        assert_eq!(out, plain);
        release_object(file);
    }

    /// A file request without a source fails, and logging it does not
    /// read through the null source.
    #[test]
    fn a_request_without_a_source_fails_cleanly() {
        let mut out = [0u8; 16];
        let r = request(ZLIB, out.as_mut_ptr().cast(), 16, std::ptr::null(), 0, 16);
        assert_eq!(execute(&r), Err(E_INVALIDARG));
    }

    // The later methods (MACBOX_DSTORAGE_METHODS).

    /// A stand-in for the title's D3D12 fence: its reference count, value
    /// and signals.
    #[repr(C)]
    struct MockFence {
        vtable: *const *const (),
        refs: AtomicU32,
        value: AtomicU64,
        signals: AtomicU32,
    }

    extern "system" fn mock_add_ref(this: *const MockFence) -> u32 {
        // SAFETY: a fence the test keeps alive.
        unsafe { &*this }.refs.fetch_add(1, Ordering::AcqRel) + 1
    }

    extern "system" fn mock_release(this: *const MockFence) -> u32 {
        // SAFETY: as above.
        unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1
    }

    extern "system" fn mock_signal(this: *const MockFence, value: u64) -> HRESULT {
        // SAFETY: as above.
        let fence = unsafe { &*this };
        fence.value.store(value, Ordering::Release);
        fence.signals.fetch_add(1, Ordering::AcqRel);
        S_OK
    }

    static MOCK_FENCE: Methods<11> = {
        let mut slots = [std::ptr::null::<()>(); 11];
        slots[1] = mock_add_ref as *const ();
        slots[2] = mock_release as *const ();
        slots[10] = mock_signal as *const ();
        Methods(slots)
    };

    fn mock_fence() -> Box<MockFence> {
        Box::new(MockFence {
            vtable: MOCK_FENCE.0.as_ptr(),
            refs: AtomicU32::new(1),
            value: AtomicU64::new(0),
            signals: AtomicU32::new(0),
        })
    }

    fn as_object(fence: &MockFence) -> *mut c_void {
        std::ptr::from_ref(fence).cast_mut().cast()
    }

    fn signal_in(l: &mut Lanes, id: u64, fence: &MockFence, value: u64) {
        let signal = Signal::new(as_object(fence), value);
        l.lanes
            .get_mut(&id)
            .unwrap()
            .unsubmitted
            .push(Command::Signal(signal));
    }

    /// A signal fires once the reads before it are done, never under the
    /// scheduler's lock (finish leaves it due), and a status entry behind
    /// it is written after it; the fence's reference goes back.
    #[test]
    fn a_fence_signal_fires_after_the_reads_before_it_unlocked() {
        let fence = mock_fence();
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        read(&mut l, 0, 0, 16);
        signal_in(&mut l, 0, &fence, 7);
        status_in(&mut l, 0, array, 0);
        assert_eq!(fence.refs.load(Ordering::Acquire), 2);
        assert!(l.take_due().is_none(), "nothing before the Submit");
        l.submit(0);
        assert!(l.take_due().is_none(), "the read is not done");
        let job = l.start().unwrap();
        l.finish(&job, Ok(()));
        assert_eq!(
            fence.value.load(Ordering::Acquire),
            0,
            "fired under the lock"
        );
        assert_eq!(
            result(array.cast(), 0),
            E_PENDING,
            "written before the signal"
        );
        l.take_due().unwrap().fire();
        assert_eq!(fence.value.load(Ordering::Acquire), 7);
        assert_eq!(fence.signals.load(Ordering::Acquire), 1);
        assert_eq!(result(array.cast(), 0), S_OK);
        assert_eq!(fence.refs.load(Ordering::Acquire), 1);
        // The lane counts nothing taken: a later status is written at once.
        status_in(&mut l, 0, array, 0);
        l.submit(0);
        assert_eq!(result(array.cast(), 0), S_OK);
        assert!(l.take_due().is_none());
    }

    /// A status entry taken to write behind a signal holds a later one
    /// back even once the signal has fired: entries complete in queue
    /// order. Before, the lane counted only signals out, so the later
    /// entry was written at once while the earlier one still waited.
    #[test]
    fn a_status_waits_for_an_earlier_one_not_yet_written() {
        let fence = mock_fence();
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        read(&mut l, 0, 0, 16);
        signal_in(&mut l, 0, &fence, 1);
        read(&mut l, 0, 0, 16);
        status_in(&mut l, 0, array, 0);
        read(&mut l, 0, 0, 16);
        status_in(&mut l, 0, array, 1);
        l.submit(0);
        let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
        // The first read makes the signal due, the second the entry behind
        // it: two batches, taken in that order.
        l.finish(&jobs[0], Ok(()));
        let signal = l.take_due().unwrap();
        l.finish(&jobs[1], Ok(()));
        let first = l.take_due().unwrap();
        signal.fire();
        assert_eq!(fence.value.load(Ordering::Acquire), 1);
        l.finish(&jobs[2], Ok(()));
        assert_eq!(result(array.cast(), 0), E_PENDING);
        assert_eq!(
            result(array.cast(), 1),
            E_PENDING,
            "written before the entry ahead of it"
        );
        first.fire();
        assert_eq!(result(array.cast(), 0), S_OK);
        assert_eq!(result(array.cast(), 1), E_PENDING);
        l.take_due().unwrap().fire();
        assert_eq!(result(array.cast(), 1), S_OK);
        // Nothing is counted any more: a later entry is written at once.
        assert_eq!(l.lanes[&0].completing.load(Ordering::Acquire), 0);
        status_in(&mut l, 0, array, 0);
        l.submit(0);
        assert_eq!(result(array.cast(), 0), S_OK);
        assert!(l.take_due().is_none());
        assert_eq!(fence.refs.load(Ordering::Acquire), 1);
    }

    /// A queue that submitted itself holds a signal behind a held read into
    /// pages until the title's Submit.
    #[test]
    fn a_held_read_holds_the_signal_behind_it() {
        let fence = mock_fence();
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, PAGE_DESTINATION, 16);
        signal_in(&mut l, 0, &fence, 3);
        l.submit_as(0, false);
        assert!(l.start().is_none());
        assert!(l.take_due().is_none());
        assert_eq!(l.lanes[&0].held.len(), 2);
        l.submit(0);
        let paged = l.start().unwrap();
        assert!(l.take_due().is_none());
        l.finish(&paged, Ok(()));
        l.take_due().unwrap().fire();
        assert_eq!(fence.value.load(Ordering::Acquire), 3);
        assert_eq!(fence.refs.load(Ordering::Acquire), 1);
    }

    struct SendDue(Due);
    // SAFETY: the test's fence outlives the thread, which fires it alone.
    unsafe impl Send for SendDue {}

    /// Batches taken in one order fire in it, whichever thread gets to
    /// them first: the fence never goes back.
    #[test]
    fn signals_fire_in_the_order_taken() {
        let fence = mock_fence();
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        signal_in(&mut l, 0, &fence, 1);
        l.submit(0);
        let first = l.take_due().unwrap();
        signal_in(&mut l, 0, &fence, 2);
        l.submit(0);
        let second = SendDue(l.take_due().unwrap());
        let later = std::thread::spawn(move || {
            let second = second;
            second.0.fire();
        });
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(
            fence.signals.load(Ordering::Acquire),
            0,
            "fired out of turn"
        );
        first.fire();
        later.join().unwrap();
        assert_eq!(fence.value.load(Ordering::Acquire), 2);
        assert_eq!(fence.signals.load(Ordering::Acquire), 2);
        assert_eq!(fence.refs.load(Ordering::Acquire), 1);
    }

    /// A fence whose signal takes 100 ms after counting itself.
    extern "system" fn slow_signal(this: *const MockFence, value: u64) -> HRESULT {
        // SAFETY: as above.
        let fence = unsafe { &*this };
        fence.signals.fetch_add(1, Ordering::AcqRel);
        std::thread::sleep(Duration::from_millis(100));
        fence.value.store(value, Ordering::Release);
        S_OK
    }

    static SLOW_FENCE: Methods<11> = {
        let mut slots = MOCK_FENCE.0;
        slots[10] = slow_signal as *const ();
        Methods(slots)
    };

    fn enqueue_signal(queue: *mut c_void, fence: &MockFence, value: u64) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u64) = call(queue, 0x28);
        f(queue, as_object(fence), value);
    }

    /// Through the queue and its workers: the fence reaches the value after
    /// the read landed; a signal never submitted is released, unfired,
    /// when the queue closes.
    #[test]
    fn a_queue_signals_a_fence() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let fence = mock_fence();
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 64];
        enqueue(
            queue,
            &request(0, out.as_mut_ptr().cast(), 64, file, 100, 64),
        );
        enqueue_signal(queue, &fence, 7);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        let start = Instant::now();
        while fence.value.load(Ordering::Acquire) != 7 {
            assert!(start.elapsed() < Duration::from_secs(10), "never signalled");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(out, contents[100..164]);
        enqueue_signal(queue, &fence, 8);
        assert_eq!(fence.refs.load(Ordering::Acquire), 2);
        void(queue, 0x40);
        assert_eq!(fence.refs.load(Ordering::Acquire), 1);
        assert_eq!(fence.value.load(Ordering::Acquire), 7);
        assert_eq!(fence.signals.load(Ordering::Acquire), 1);
    }

    /// Close returns only once the completions a worker took from the queue
    /// are done: the fence has its value, the status entry behind it is
    /// written and the fence's reference is back. Before, Close found
    /// nothing running and nothing due and returned while the worker was
    /// still signalling.
    #[test]
    fn close_waits_for_completions_being_fired() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let mut fence = mock_fence();
        fence.vtable = SLOW_FENCE.0.as_ptr();
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 64];
        enqueue(
            queue,
            &request(0, out.as_mut_ptr().cast(), 64, file, 100, 64),
        );
        enqueue_signal(queue, &fence, 7);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        let start = Instant::now();
        while fence.signals.load(Ordering::Acquire) == 0 {
            assert!(start.elapsed() < Duration::from_secs(10), "never signalled");
            std::thread::sleep(Duration::from_millis(1));
        }
        void(queue, 0x40);
        assert_eq!(
            fence.value.load(Ordering::Acquire),
            7,
            "Close returned before the signal fired"
        );
        assert_eq!(result(array, 0), S_OK);
        assert_eq!(fence.refs.load(Ordering::Acquire), 1);
        assert_eq!(out, contents[100..164]);
    }

    fn read_tagged(l: &mut Lanes, id: u64, tag: u64) {
        read(l, id, 0, 16);
        let lane = l.lanes.get_mut(&id).unwrap();
        if let Some(Command::Read(r)) = lane.unsubmitted.last_mut() {
            r.request.tag = tag;
        }
    }

    /// Cancelling drops the matching reads not started, enqueued or
    /// submitted, and a status entry that waited only for them is written
    /// at once, `S_OK`.
    #[test]
    fn cancelled_reads_never_run_and_release_their_status() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        read_tagged(&mut l, 0, 1);
        read_tagged(&mut l, 0, 2);
        l.submit(0);
        read_tagged(&mut l, 0, 1); // not submitted
        status_in(&mut l, 0, array, 0);
        assert_eq!(l.cancel(0, !0, 1).len(), 2);
        l.submit(0);
        let job = l.start().unwrap();
        assert_eq!(job.request.tag, 2);
        assert!(l.start().is_none());
        assert_eq!(result(array.cast(), 0), E_PENDING);
        l.finish(&job, Ok(()));
        assert_eq!(result(array.cast(), 0), S_OK);

        read_tagged(&mut l, 0, 0x15);
        read_tagged(&mut l, 0, 0x25);
        status_in(&mut l, 0, array, 1);
        l.submit(0);
        assert_eq!(result(array.cast(), 1), E_PENDING);
        assert_eq!(l.cancel(0, 0xf, 5).len(), 2);
        assert_eq!(result(array.cast(), 1), S_OK, "no Submit needed");
        assert!(l.start().is_none());
    }

    /// Through the queue: reads tagged 1, 2 and 1, cancelled by tag 1
    /// before the Submit; only tag 2's destination is written.
    #[test]
    fn a_queue_cancels_by_tag() {
        let contents = pattern(256);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [[0u8; 16]; 3];
        for (i, (buffer, tag)) in out.iter_mut().zip([1, 2, 1]).enumerate() {
            let mut r = request(0, buffer.as_mut_ptr().cast(), 16, file, 16 * i as u64, 16);
            r.tag = tag;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        let cancel: extern "system" fn(*mut c_void, u64, u64) = call(queue, 0x38);
        cancel(queue, !0, 1);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out[1], contents[16..32]);
        assert_eq!(out[0], [0; 16]);
        assert_eq!(out[2], [0; 16]);
        void(queue, 0x40);
    }

    /// The 2020 creation (factory 0x18) reads its 0x18 bytes and nothing
    /// after: the queue submits itself half full.
    #[test]
    fn the_2020_queue_creation_makes_a_queue() {
        #[repr(C)]
        struct Padded {
            desc: QueueDesc2020,
            tail: [u8; 16],
        }
        let padded = Padded {
            desc: QueueDesc2020 {
                source_type: 0,
                capacity: 4,
                priority: 1,
                name: c"2020".as_ptr(),
            },
            tail: [0xff; 16],
        };
        let create: extern "system" fn(
            *mut c_void,
            *const QueueDesc2020,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x18);
        let mut queue = std::ptr::null_mut();
        assert_eq!(
            create(factory(), &padded.desc, std::ptr::null(), &mut queue),
            S_OK
        );
        let (_dir, file) = file_with(&pattern(64));
        let array = status_array(1);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        enqueue_status(queue, array, 0); // the second of four
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, pattern(64)[8..24]);
        void(queue, 0x40);
        let affinity: extern "system" fn(*mut c_void, u64) -> HRESULT = call(factory(), 0x30);
        assert_eq!(affinity(factory(), 0xff), S_OK);
        let flags: extern "system" fn(*mut c_void, u32) = call(factory(), 0x38);
        flags(factory(), 1);
    }

    fn query(object: *mut c_void, iid: &Guid) -> (HRESULT, *mut c_void) {
        let f: extern "system" fn(*mut c_void, *const Guid, Out) -> HRESULT = call(object, 0);
        let mut out = 0x5a5a as *mut c_void;
        let hr = f(object, iid, &mut out);
        (hr, out)
    }

    /// Objects answer `IUnknown` and the interface they were created for
    /// with themselves and a reference; anything else with null and
    /// `E_NOINTERFACE`.
    #[test]
    fn query_interface_answers_what_an_object_was_made_for() {
        const MADE_FOR: Guid = Guid::new(0x1234_5678, 1, 2, [3, 4, 5, 6, 7, 8, 9, 10]);
        const OTHER: Guid = Guid::new(0x1234_5678, 1, 2, [3, 4, 5, 6, 7, 8, 9, 11]);
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            first: QueueDesc2020 {
                source_type: 0,
                capacity: 8,
                priority: 0,
                name: c"query".as_ptr(),
            },
            options: 0,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, &MADE_FOR, &mut queue), S_OK);
        let queue_refs = || {
            // SAFETY: a queue we created, held by the test.
            unsafe { &*queue.cast::<Instance<Queue>>() }
                .refs
                .load(Ordering::Acquire)
        };
        assert_eq!(query(queue, &IUNKNOWN), (S_OK, queue));
        assert_eq!(query(queue, &MADE_FOR), (S_OK, queue));
        assert_eq!(queue_refs(), 3);
        assert_eq!(query(queue, &OTHER), (E_NOINTERFACE, std::ptr::null_mut()));
        assert_eq!(queue_refs(), 3);
        let f: extern "system" fn(*mut c_void, *const Guid, Out) -> HRESULT = call(queue, 0);
        assert_eq!(f(queue, &IUNKNOWN, std::ptr::null_mut()), E_POINTER);
        release_object(queue);
        release_object(queue);

        // Made without an interface id: IUnknown only.
        let (_dir, file) = file_with(&pattern(4));
        assert_eq!(query(file, &IUNKNOWN), (S_OK, file));
        assert_eq!(query(file, &OTHER).0, E_NOINTERFACE);
        assert_eq!(refs(file), 2);
        release_object(file);
        let array = status_array(1);
        assert_eq!(query(array, &IUNKNOWN), (S_OK, array));
        release_object(array);

        let factory = factory();
        assert_eq!(query(factory, &FACTORY), (S_OK, factory));
        assert_eq!(query(factory, &IUNKNOWN), (S_OK, factory));
        assert_eq!(
            query(factory, &OTHER),
            (E_NOINTERFACE, std::ptr::null_mut())
        );
    }

    /// A read past the end of its file sets the queue's error event; the
    /// record's start gives one failure, its result and that a request
    /// failed, then counts afresh with the event reset.
    #[test]
    fn a_failure_sets_the_error_event_and_record() {
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        const WAIT_TIMEOUT: u32 = 0x102;
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let event: extern "system" fn(*mut c_void) -> HANDLE = call(queue, 0x48);
        let event = event(queue);
        assert!(!event.is_null());
        // SAFETY: the queue's event, open until the queue goes.
        let set = || unsafe { WaitForSingleObject(event, 0) } == 0;
        assert!(!set());
        let mut out = [0u8; 16];
        enqueue(
            queue,
            &request(0, out.as_mut_ptr().cast(), 16, file, 60, 16),
        );
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), END_OF_FILE);
        assert!(set());
        let retrieve: extern "system" fn(*mut c_void, *mut ErrorRecordStart) = call(queue, 0x50);
        // The public layout, by byte offset: the count at 0, then (after 4
        // bytes of padding) the first failure's result at 8 and its command
        // type at 12; nothing else is written.
        let word = |r: &[u8; 64], at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap());
        let mut record = [0xeeu8; 64];
        retrieve(queue, record.as_mut_ptr().cast());
        assert_eq!(
            (word(&record, 0), word(&record, 8), word(&record, 12)),
            (1, END_OF_FILE as u32, 0)
        );
        assert!(
            record[4..8].iter().chain(&record[16..]).all(|&b| b == 0xee),
            "the padding or past the known start"
        );
        assert!(!set());
        retrieve(queue, record.as_mut_ptr().cast());
        assert_eq!(
            (word(&record, 0), word(&record, 8), word(&record, 12)),
            (0, S_OK as u32, u32::MAX)
        );
        void(queue, 0x40);
        // WAIT_TIMEOUT once more after the queue closed: still the queue's.
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
    }

    #[test]
    fn request_buffers_are_reused() {
        // Use a size well above any test read so parallel tests do not share it.
        const LEN: usize = 3 << 20;
        let ptr = {
            let mut s = Scratch::new(LEN);
            s[0] = 0x5a;
            s.as_ptr() as usize
        };
        let reused = Scratch::new(LEN - 1024);
        assert_eq!(reused.len(), LEN - 1024);
        assert_eq!(reused.as_ptr() as usize, ptr);
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status::new(array, index))
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0);
        let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
        // The last read and the first finish; the second then fails.
        l.finish(&jobs[2], Ok(()));
        l.finish(&jobs[0], Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(&jobs[1], Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&BC4_STREAM, 6);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits), in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let mut t = Vec::new();
            for m in 0..128 {
                let g = m / 16;
                for b in 0..9 {
                    let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                    t.extend_from_slice(&f.to_le_bytes());
                }
            }
            t.extend([0; 256 + 64 + 256]);
            t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            t.resize(bcpack::TABLES_SIZE, 0);
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), t).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(
            queue,
            &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88),
        );
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn physical_page_destinations() {
        use crate::modules::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    #[test]
    fn a_page_list_filled_after_its_request_starts() {
        use crate::modules::xmem;
        let (mut given, mut page) = (1usize, [0usize; 1]);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut given, page.as_mut_ptr()),
            1
        );
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(xmem::XMemMapPhysicalPages(mapped, 1, page.as_ptr()), mapped);

        // The title's list, still empty when the request is submitted.
        let list = Box::leak(Box::new([0usize; 1]));
        let at = std::ptr::from_mut(list) as usize;
        let plain = pattern(4096);
        let (queue, array) = (new_queue(1), status_array(1));
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        let number = page[0];
        let filler = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            // SAFETY: the leaked list, alive for the whole test.
            unsafe { std::ptr::write_volatile(at as *mut usize, number) };
        });
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        filler.join().unwrap();
        // SAFETY: the page is mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), plain.len()) };
        assert_eq!(seen, plain);
    }

    #[test]
    fn a_page_list_never_filled_fails_its_request() {
        let list = [0usize; 1];
        let plain = pattern(4096);
        let (queue, array) = (new_queue(1), status_array(1));
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_ptr().cast_mut().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), E_INVALIDARG);
    }
    #[test]
    fn a_queue_that_submits_itself_holds_reads_into_pages() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        read(&mut l, 0, PAGE_DESTINATION, 16);
        read(&mut l, 0, 0, 16);
        add_ref_instance(array);
        let status = Command::Status(Status::new(array, 0));
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status);
        l.submit_as(0, false);
        // Only the plain read starts; the status waits behind the held one.
        let plain = l.start().unwrap();
        assert_eq!(plain.request.options, 0);
        assert!(l.start().is_none());
        l.finish(&plain, Ok(()));
        assert_eq!(l.lanes[&0].held.len(), 2);
        l.submit(0);
        let paged = l.start().unwrap();
        assert_eq!(paged.request.options, PAGE_DESTINATION);
        assert!(l.lanes[&0].held.is_empty());
        assert!(!l.lanes[&0].statuses.is_empty());
        l.finish(&paged, Ok(()));
        assert!(l.lanes[&0].statuses.is_empty());
    }

    /// The sequence of macOS Metal port f28024f6's test (their issue
    ///): two auto-submits hold a page read and two status entries
    /// while plain reads queued later run, one of them failing.
    /// Reads by (sequence number, size) in start order, the two status
    /// results, and [`Lanes::overtaken`].
    type Outcome = (Vec<(u64, u32)>, (HRESULT, HRESULT), [u64; 3]);

    fn held_auto_submits(ordered: bool) -> Outcome {
        let mut l = lanes(STAGING);
        l.ordered = ordered;
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            // SAFETY: an array we created.
            unsafe { (*array).state.entries[index as usize].store(E_PENDING, Ordering::Release) };
            Command::Status(Status::new(array, index))
        };
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        let mut started = Vec::new();
        // Batch 1 submits itself: a page read and status 0 are held, plain
        // read A runs.
        read(&mut l, 0, PAGE_DESTINATION, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        l.submit_as(0, false);
        let a = l.start().unwrap();
        started.push((a.seq, a.request.destination_size));
        l.finish(&a, Ok(()));
        assert_eq!(result(array.cast(), 0), E_PENDING);
        // Batch 2 submits itself before the title's Submit: plain read B
        // runs and fails, status 1 is held, plain read C waits.
        read(&mut l, 0, 0, 32);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        read(&mut l, 0, 0, 64);
        l.submit_as(0, false);
        let b = l.start().unwrap();
        started.push((b.seq, b.request.destination_size));
        l.finish(&b, Err(INVALID_DATA));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        // The title's Submit; then every read runs.
        l.submit(0);
        while let Some(job) = l.start() {
            started.push((job.seq, job.request.destination_size));
            l.finish(&job, Ok(()));
        }
        (started, results(), l.overtaken)
    }

    /// mac: with `MACBOX_DSTORAGE_ORDER=1` (macOS Metal port
    /// f28024f6), the held page read starts ahead of plain read C, queued
    /// after it, and each status entry reports its own segment: status 0
    /// `S_OK`, status 1 plain read B's failure.
    #[test]
    fn held_auto_submits_keep_sequence_order_status_boundaries_and_errors() {
        let (started, results, overtaken) = held_auto_submits(true);
        // Sequence numbers in enqueue order: page 0, A 1, status 0 2, B 3,
        // status 1 4, C 5.
        assert_eq!(started, [(1, 16), (3, 32), (0, 16), (5, 64)]);
        assert_eq!(results, (S_OK, INVALID_DATA), "status 0 must not take segment 1's failure");
        // One Submit released one read and two status entries held behind
        // later reads.
        assert_eq!(overtaken, [1, 1, 2]);
    }

    /// mac: without the switch (as before), the held page read and status
    /// entries are numbered at the Submit: the page read starts after
    /// plain read C, and status 0 reports read B's failure while status 1,
    /// whose segment it is, reports `S_OK`. The counters see the same.
    #[test]
    fn held_auto_submits_go_behind_later_reads_without_the_switch() {
        let (started, results, overtaken) = held_auto_submits(false);
        assert_eq!(started, [(0, 16), (1, 32), (2, 64), (3, 16)]);
        assert_eq!(results, (INVALID_DATA, S_OK));
        assert_eq!(overtaken, [1, 1, 2]);
    }

    #[test]
    fn a_page_list_the_title_changes_before_its_submit() {
        use crate::modules::xmem;
        let (mut given, mut pages) = (2usize, [0usize; 2]);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()), mapped);
        // The title's page table: still the page's previous owner when the
        // request is enqueued, the right page by its Submit.
        let mut list = [pages[0]];
        let plain = pattern(4096);
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            first: QueueDesc2020 {
                source_type: 0,
                capacity: 4,
                priority: 1,
                name: c"pages".as_ptr(),
            },
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        enqueue(queue, &r);
        let mut out = [0u8; 16];
        enqueue(queue, &request(MEMORY_SOURCE, out.as_mut_ptr().cast(), 16, plain.as_ptr().cast(), 0, 16));
        // Half of four: the queue submitted itself. Time for a read started
        // then to land in the old page.
        std::thread::sleep(std::time::Duration::from_millis(50));
        // SAFETY: the list outlives the request, which reads it when it runs.
        unsafe { std::ptr::write_volatile(list.as_mut_ptr(), pages[1]) };
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain[..16]);
        // SAFETY: both pages are mapped read-write.
        let (first, second) = unsafe {
            (
                std::slice::from_raw_parts(mapped.cast::<u8>(), plain.len()),
                std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE), plain.len()),
            )
        };
        assert_eq!(second, plain);
        assert!(first.iter().all(|&b| b == 0), "the old page was written");
    }

    /// The file object's reference count.
    fn refs(file: *mut c_void) -> u32 {
        // SAFETY: a file object we created, still held by the caller.
        unsafe { &*file.cast::<Instance<File>>() }
            .refs
            .load(Ordering::Acquire)
    }

    /// The title's `Release`.
    fn release_object(object: *mut c_void) -> u32 {
        let f: extern "system" fn(*mut c_void) -> u32 = call(object, 0x10);
        f(object)
    }

    /// A queue that submits itself once `capacity / 2` commands wait.
    fn small_queue(capacity: u16) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            first: QueueDesc2020 {
                source_type: 0,
                capacity,
                priority: 0,
                name: c"small".as_ptr(),
            },
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    /// A full queue of status entries alone, with auto-submit off or held for
    /// a Submit, completes them and takes the next: with no read to finish,
    /// nothing would end a wait for room. (Another test's read would, so this
    /// shows the fault only with one test thread.)
    #[test]
    fn a_full_queue_without_reads_takes_the_next_entry() {
        for held in [false, true] {
            let (queue, array) = (small_queue(4), status_array(4));
            // SAFETY: the queue just created.
            let id = unsafe { &*queue.cast::<Instance<Queue>>() }.state.id;
            let lane = |change: &dyn Fn(&mut Lane)| {
                change(scheduler().unwrap().lock().lanes.get_mut(&id).unwrap());
            };
            lane(&|lane| lane.auto_submit = false);
            for index in 0..3 {
                enqueue_status(queue, array, index);
            }
            if held {
                lane(&|lane| {
                    let commands = std::mem::take(&mut lane.unsubmitted);
                    lane.held = commands.into_iter().map(|c| (None, c)).collect();
                });
            }
            let (done, enqueued) = std::sync::mpsc::channel();
            let (at, statuses) = (queue as usize, array as usize);
            std::thread::spawn(move || {
                enqueue_status(at as *mut c_void, statuses as *mut c_void, 3);
                let _ = done.send(());
            });
            let taken = enqueued.recv_timeout(Duration::from_secs(5));
            assert!(taken.is_ok(), "still waiting for room (held: {held})");
            void(queue, 0x30);
            for index in 0..4 {
                assert_eq!(wait(array, index), S_OK);
            }
            void(queue, 0x40);
        }
    }

    #[test]
    fn a_file_released_with_reads_in_flight_is_read() {
        const CHUNK: usize = 64 * 1024;
        let contents = pattern(8 * CHUNK);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = vec![vec![0u8; CHUNK]; 8];
        for (i, buffer) in out.iter_mut().enumerate() {
            let r = request(
                0,
                buffer.as_mut_ptr().cast(),
                CHUNK,
                file,
                (i * CHUNK) as u64,
                CHUNK,
            );
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        assert_eq!(refs(file), 9);
        // The title lets go of the file before its reads are submitted.
        assert_eq!(release_object(file), 8);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out.concat(), contents);
        void(queue, 0x40);
    }

    #[test]
    fn a_released_file_is_closed_before_its_status_is_written() {
        let contents = pattern(64);
        let (dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 32];
        enqueue(
            queue,
            &request(0, out.as_mut_ptr().cast(), 32, file, 16, 32),
        );
        assert_eq!(refs(file), 2);
        assert_eq!(release_object(file), 1);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, contents[16..48]);
        // Opened without FILE_SHARE_DELETE: the file can go only once its
        // handle is closed.
        std::fs::remove_file(dir.path().join("data.bin")).unwrap();
        void(queue, 0x40);
    }

    #[test]
    fn a_file_released_while_its_page_read_is_held_is_read_at_the_submit() {
        use crate::modules::xmem;
        let plain = pattern(3000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let (_dir, file) = file_with(&packed);
        let (mut pages, mut given) = ([0usize; 1], 1);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        let (queue, array) = (small_queue(4), status_array(1));
        let r = request(
            ZLIB | PAGE_DESTINATION,
            pages.as_mut_ptr().cast(),
            plain.len(),
            file,
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        // the second of four: the queue submits itself, holding the read
        // into pages (and the status behind it) for the title's Submit
        enqueue_status(queue, array, 0);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(refs(file), 2);
        assert_eq!(release_object(file), 1);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 1, pages.as_ptr()),
            mapped
        );
        // SAFETY: the page is mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), plain.len()) };
        assert_eq!(seen, plain);
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 1, std::ptr::null()),
            mapped
        );
        assert_eq!(xmem::XMemFreePhysicalPages(1, pages.as_ptr()), 1);
        void(queue, 0x40);
    }

    #[test]
    fn closing_a_queue_lets_go_of_its_reads_files() {
        let (_dir, file) = file_with(&pattern(64));
        let mut list = [0usize; 1];
        let mut out = [0u8; 16];
        let (queue, array) = (small_queue(4), status_array(1));
        // held for the Submit (with the status behind it), then a read not
        // yet submitted
        enqueue(
            queue,
            &request(PAGE_DESTINATION, list.as_mut_ptr().cast(), 16, file, 0, 16),
        );
        enqueue_status(queue, array, 0);
        enqueue(
            queue,
            &request(0, out.as_mut_ptr().cast(), 16, file, 16, 16),
        );
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(refs(file), 3);
        void(queue, 0x40);
        assert_eq!(refs(file), 1);
        // a read enqueued on the closed queue is dropped at once
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        assert_eq!(refs(file), 1);
        assert_eq!(release_object(file), 0);
    }

    #[test]
    fn only_reads_from_a_file_hold_it() {
        let (_dir, file) = file_with(&pattern(64));
        let memory = [0u8; 16];
        let from = |options, source: *const c_void| {
            FileHold::of(&request(options, std::ptr::null_mut(), 16, source, 0, 16))
        };
        assert!(from(MEMORY_SOURCE, memory.as_ptr().cast()).is_none());
        assert!(
            from(
                ZLIB | MEMORY_SOURCE | PAGE_DESTINATION,
                memory.as_ptr().cast()
            )
            .is_none()
        );
        assert!(from(PAGE_SOURCE, memory.as_ptr().cast()).is_none());
        assert!(from(0, std::ptr::null()).is_none());
        assert_eq!(refs(file), 1);
        let holds =
            [0, PAGE_DESTINATION, ZLIB | BCPACK, ZLIB | PAGE_DESTINATION].map(|o| from(o, file));
        assert!(holds.iter().all(Option::is_some));
        assert_eq!(refs(file), 5);
        assert_eq!(release_object(file), 4);
        drop(holds);
    }

    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }
}
