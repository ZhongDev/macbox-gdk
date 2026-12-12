//! XTaskQueue and XAsync: the runtime's callback queues and async-call
//! blocks, served as the task-queue provider's object from `QueryApiImpl`.
//!
//! As documented for the public API: a queue has a work port and a
//! completion port, each dispatched manually (the title calls dispatch),
//! on a thread pool, serialised on one thread, or immediately on the
//! submitting thread. A null queue handle means the process queue. An
//! async block's system area holds its status and result size, so both
//! stay readable after our state for the call is gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Duration;

use super::lock;
use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing};

/// The task-queue provider; it is also the interface id titles ask for.
pub const PROVIDER: Guid = Guid {
    data1: 0x073b_7dcb,
    data2: 0x1fcf,
    data3: 0x4030,
    data4: [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
};

pub const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007A_u32 as i32;
pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000E_u32 as i32;

const WORK: u32 = 0;
const COMPLETION: u32 = 1;
const INFINITE: u32 = u32::MAX;

type Callback = extern "system" fn(*mut c_void, bool);
type MonitorCallback = extern "system" fn(*mut c_void, *const Queue, u32);
type TerminatedCallback = extern "system" fn(*mut c_void);
type CompletionRoutine = extern "system" fn(*mut AsyncBlock);
type Provider = extern "system" fn(u32, *const ProviderData) -> HRESULT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    fn from_raw(mode: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(mode as usize)
        .copied()
    }
}

/// What a task calls: a queue callback, or an async call's completion
/// routine (copied when the call began, not read from the block again).
#[derive(Clone, Copy)]
enum TaskCallback {
    Queue(Callback),
    Completion(CompletionRoutine),
}

/// A title callback and its context (addresses, so tasks can cross threads).
#[derive(Clone, Copy)]
struct Task {
    context: usize,
    callback: TaskCallback,
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: TaskCallback::Queue(callback),
        }
    }

    /// The completion routine of the call on `block`.
    fn completion(block: *mut AsyncBlock, routine: CompletionRoutine) -> Task {
        Task {
            context: block as usize,
            callback: TaskCallback::Completion(routine),
        }
    }

    fn run(self, canceled: bool) {
        match self.callback {
            TaskCallback::Queue(callback) => callback(self.context as *mut c_void, canceled),
            // A completion routine runs canceled or not: the call is over.
            TaskCallback::Completion(routine) => routine(self.context as *mut AsyncBlock),
        }
    }
}

struct Port {
    mode: Mode,
    tasks: Mutex<VecDeque<Task>>,
    ready: Condvar,
}

impl Port {
    fn new(mode: Mode) -> Arc<Port> {
        let port = Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        });
        if mode == Mode::Serialized {
            // The worker ends once it holds the last reference (every queue
            // using the port is closed) and nothing is left to run.
            let worker = port.clone();
            std::thread::spawn(move || {
                loop {
                    match worker.take(1000, || false) {
                        Some(task) => task.run(false),
                        None if Arc::strong_count(&worker) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    fn submit(&self, task: Task) {
        match self.mode {
            Mode::Immediate => task.run(false),
            Mode::ThreadPool => POOL.submit(task),
            Mode::Manual | Mode::Serialized => {
                lock(&self.tasks).push_back(task);
                self.ready.notify_one();
            }
        }
    }

    /// The next queued task, waiting up to `timeout_ms`, or until `ended`
    /// (checked whenever the port is woken) says no task will come.
    fn take(&self, timeout_ms: u32, ended: impl Fn() -> bool) -> Option<Task> {
        let waiting = |t: &mut VecDeque<Task>| t.is_empty() && !ended();
        let tasks = lock(&self.tasks);
        let mut tasks = if timeout_ms == INFINITE {
            self.ready
                .wait_while(tasks, waiting)
                .unwrap_or_else(|e| e.into_inner())
        } else {
            let timeout = Duration::from_millis(timeout_ms.into());
            self.ready
                .wait_timeout_while(tasks, timeout, waiting)
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        tasks.pop_front()
    }
}

/// The thread pool behind thread-pool ports: idle workers are reused, and a
/// new one starts whenever more tasks wait than workers idle, so a callback
/// that blocks on another never starves it. Workers stay for reuse.
struct Pool {
    /// Queued tasks and the number of idle workers.
    state: Mutex<(VecDeque<Task>, usize)>,
    ready: Condvar,
}

static POOL: Pool = Pool {
    state: Mutex::new((VecDeque::new(), 0)),
    ready: Condvar::new(),
};

impl Pool {
    fn submit(&'static self, task: Task) {
        let mut state = lock(&self.state);
        state.0.push_back(task);
        if state.0.len() > state.1 {
            std::thread::spawn(move || self.work());
        } else {
            self.ready.notify_one();
        }
    }

    fn work(&self) {
        let mut state = lock(&self.state);
        loop {
            while state.0.is_empty() {
                state.1 += 1;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                state.1 -= 1;
            }
            let task = state.0.pop_front();
            drop(state);
            if let Some(task) = task {
                task.run(false);
            }
            state = lock(&self.state);
        }
    }
}

/// A queue handle is `Arc::into_raw` of this; duplicating and closing a
/// handle add and drop a reference.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<(u64, usize, usize)>>,
    terminated: AtomicBool,
    /// Delayed callbacks still waiting out their delay, in submission
    /// order: terminating the queue cancels them with the queued ones.
    delayed: Mutex<BTreeMap<u64, Task>>,
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            terminated: AtomicBool::new(false),
            delayed: Mutex::default(),
        })
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        static NEXT_DELAYED: AtomicU64 = AtomicU64::new(0);
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        if self.terminated.load(Ordering::Acquire) {
            return E_ABORT;
        }
        if delay_ms == 0 {
            self.deliver(port, task);
            return S_OK;
        }
        let id = NEXT_DELAYED.fetch_add(1, Ordering::Relaxed);
        {
            // Checked again under the lock termination drains: the callback
            // is either canceled with the others or refused.
            let mut delayed = lock(&self.delayed);
            if self.terminated.load(Ordering::Acquire) {
                return E_ABORT;
            }
            delayed.insert(id, task);
        }
        let queue = self.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(delay_ms.into()));
            // Gone if the queue was terminated meanwhile, which canceled it.
            let task = lock(&queue.delayed).remove(&id);
            if let Some(task) = task {
                queue.deliver(port, task);
            }
        });
        S_OK
    }

    fn deliver(self: &Arc<Self>, port: u32, task: Task) {
        self.ports[port as usize].submit(task);
        // Copied out: a monitor may unregister itself.
        let monitors = lock(&self.monitors).clone();
        for (_, context, callback) in monitors {
            // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
            let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
            callback(context as *mut c_void, Arc::as_ptr(self), port);
        }
    }
}

/// The process queue: `None` until first used (then a thread-pool queue),
/// `Some(None)` once the title clears it.
static PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn process_queue() -> Option<Arc<Queue>> {
    lock(&PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(Mode::ThreadPool),
                Port::new(Mode::ThreadPool),
            ]))
        })
        .clone()
}

/// A new reference to the queue behind `handle` (null: the process queue).
fn queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return process_queue();
    }
    // SAFETY: a handle we returned, which the title has not closed.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

pub fn XTaskQueueCreate(work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let queue = Queue::new([Port::new(work), Port::new(completion)]);
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

/// A port handle points at the port, which its queue keeps alive.
pub fn XTaskQueueGetPort(handle: *const Queue, port: u32, out: *mut *const c_void) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    if port > COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::as_ptr(&queue.ports[port as usize]).cast()) };
    S_OK
}

pub fn XTaskQueueCreateComposite(
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    if work.is_null() || completion.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let port = |p: *const c_void| {
        // SAFETY: a port handle from `XTaskQueueGetPort`, whose queue is open.
        unsafe {
            Arc::increment_strong_count(p.cast::<Port>());
            Arc::from_raw(p.cast::<Port>())
        }
    };
    let queue = Queue::new([port(work), port(completion)]);
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueDuplicateHandle(handle: *const Queue, out: *mut *const Queue) -> HRESULT {
    match queue(handle) {
        Some(queue) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(Arc::into_raw(queue)) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

pub fn XTaskQueueCloseHandle(handle: *const Queue) {
    if !handle.is_null() {
        // SAFETY: a handle we returned; this drops its reference.
        unsafe { Arc::decrement_strong_count(handle) };
    }
}

/// Runs one queued callback of a manual port; false if none came in time,
/// or none can come: the queue was terminated (which ends a wait under way,
/// as a dispatcher thread's loop expects).
pub fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let Some(queue) = queue(handle) else {
        return false;
    };
    let Some(port) = queue.ports.get(port as usize) else {
        return false;
    };
    if port.mode != Mode::Manual {
        return false;
    }
    match port.take(timeout_ms, || queue.terminated.load(Ordering::Acquire)) {
        Some(task) => {
            task.run(false);
            true
        }
        None => false,
    }
}

pub fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    match (queue(handle), callback) {
        (Some(queue), Some(callback)) => queue.submit(port, delay_ms, Task::new(context, callback)),
        _ => E_INVALIDARG,
    }
}

/// Cancels what is still queued or waiting out a delay (callbacks see
/// `canceled`), refuses new work, then calls `callback`.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    _wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    queue.terminated.store(true, Ordering::Release);
    for port in &queue.ports {
        let pending: Vec<Task> = lock(&port.tasks).drain(..).collect();
        // Dispatches waiting on this queue end: nothing more will come.
        // (Those of other queues on the port see theirs is open and wait
        // on.) After the lock above, so none misses both flag and wake.
        port.ready.notify_all();
        for task in pending {
            task.run(true);
        }
    }
    let delayed = std::mem::take(&mut *lock(&queue.delayed));
    for task in delayed.into_values() {
        task.run(true);
    }
    if let Some(callback) = callback {
        callback(context);
    }
    S_OK
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

pub fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    lock(&queue.monitors).push((id, context as usize, callback as usize));
    // SAFETY: checked non-null.
    unsafe { token.write(id) };
    S_OK
}

pub fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(queue) = queue(handle) {
        lock(&queue.monitors).retain(|m| m.0 != token);
    }
}

/// A new handle to the process queue, if there is one.
pub fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    let found = process_queue();
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(found.clone().map_or(std::ptr::null(), Arc::into_raw)) };
    }
    found.is_some()
}

pub fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    let new = if handle.is_null() {
        None
    } else {
        queue(handle)
    };
    *lock(&PROCESS_QUEUE) = Some(new);
}

/// An async block: what the title fills in, then the system area.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<CompletionRoutine>,
    /// Ours: [unused, status, result size, unused].
    pub internal: [usize; 4],
}

#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

/// One call in flight, until its result is taken or it fails.
struct Call {
    provider: Provider,
    context: usize,
    identity: usize,
    /// Set by the first completion, which then runs without a lock: the
    /// provider's cleanup may wait for a thread completing the same call.
    claimed: AtomicBool,
    /// The status is published.
    done: Mutex<bool>,
    finished: Condvar,
    /// The block's queue, referenced from begin until the call completes:
    /// the title may close its handle while the call is in flight, or as
    /// soon as it sees the status, and the work and completion routine
    /// still need the queue. `None` once completed, or if the block named
    /// the process queue and the title had cleared it.
    queue: Mutex<Option<Arc<Queue>>>,
    /// The block's completion routine, copied at begin as the public
    /// runtime does: once the status is out the block may be freed or
    /// reused, and what it names then is not this call's.
    routine: Option<CompletionRoutine>,
    /// Provider operations under way, and whether the call was released.
    busy: Mutex<Busy>,
}

#[derive(Default)]
struct Busy {
    ops: usize,
    released: bool,
    /// For a cleanup put off until the operations under way return: the
    /// block as it was at release, which the provider gets in place of the
    /// title's (by then the title may have freed or reused it). The public
    /// runtime hands providers its own copy of the block throughout.
    block: Option<BlockCopy>,
}

struct BlockCopy(AsyncBlock);

// SAFETY: plain addresses copied from the title's block, never followed by
// us; only the provider's cleanup reads them.
unsafe impl Send for BlockCopy {}

impl Call {
    /// Runs provider operation `op`, unless the call was released (`None`).
    /// A provider frees its context in cleanup, and a cancel, completion or
    /// result on another thread (or inside the operation itself) may
    /// release the call while `Begin`, `DoWork`, `Cancel` or `GetResult`
    /// runs: the cleanup then waits for the last of them to return, and no
    /// operation starts after it.
    fn run(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        size: usize,
        buffer: *mut c_void,
    ) -> Option<HRESULT> {
        {
            let mut busy = lock(&self.busy);
            if busy.released {
                return None;
            }
            busy.ops += 1;
        }
        let hr = self.provider(op, block, size, buffer);
        let deferred = {
            let mut busy = lock(&self.busy);
            busy.ops -= 1;
            if busy.ops == 0 && busy.released {
                busy.block.take()
            } else {
                None
            }
        };
        if let Some(BlockCopy(mut copy)) = deferred {
            note_deferred_cleanup(op, self.identity);
            self.provider(OP_CLEANUP, &mut copy, 0, std::ptr::null_mut());
        }
        Some(hr)
    }

    /// The provider's cleanup, now, or when the operations under way have
    /// returned. Once only: the caller took the call out of `CALLS`.
    fn cleanup(&self, block: *mut AsyncBlock) {
        let now = {
            let mut busy = lock(&self.busy);
            busy.released = true;
            if busy.ops > 0 {
                // SAFETY: the title's block, still valid at release.
                busy.block = Some(BlockCopy(unsafe {
                    AsyncBlock {
                        queue: (*block).queue,
                        context: (*block).context,
                        callback: (*block).callback,
                        internal: [0; 4],
                    }
                }));
            }
            busy.ops == 0
        };
        if now {
            self.provider(OP_CLEANUP, block, 0, std::ptr::null_mut());
        }
    }

    fn provider(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        size: usize,
        buffer: *mut c_void,
    ) -> HRESULT {
        let data = ProviderData {
            block,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        (self.provider)(op, &data)
    }
}

/// Calls by block address.
static CALLS: LazyLock<Mutex<HashMap<usize, Arc<Call>>>> = LazyLock::new(Default::default);

fn call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    lock(&CALLS).get(&(block as usize)).cloned()
}

/// Whether `call` is still the call in flight on `block`: once it is over,
/// the title may begin another call on the same block.
fn is_current(call: &Arc<Call>, block: *mut AsyncBlock) -> bool {
    lock(&CALLS)
        .get(&(block as usize))
        .is_some_and(|current| Arc::ptr_eq(current, call))
}

/// The block's status and result-size words.
fn words(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: the title's block outlives the call; its system area is ours.
    unsafe {
        let internal = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*internal.add(1), &*internal.add(2))
    }
}

fn status(block: *mut AsyncBlock) -> HRESULT {
    words(block).0.load(Ordering::Acquire) as u32 as i32
}

/// Whether the block's system area is all zero, as in a block not yet used.
fn zeroed(block: *mut AsyncBlock) -> bool {
    // SAFETY: the title's block, whose system area is ours to read.
    unsafe { std::ptr::addr_of!((*block).internal).read_volatile() == [0; 4] }
}

fn release(block: *mut AsyncBlock) {
    // Unlocked before the provider runs: it may call back into us.
    let removed = lock(&CALLS).remove(&(block as usize));
    if let Some(call) = removed {
        call.cleanup(block);
    }
}

/// Counts cleanups put off until a provider operation returned, and says
/// so the first time for each kind of operation: each is a cleanup that
/// would have freed a provider's context while that operation used it.
/// (A provider that completes its call inside its own `Begin` does this as
/// a matter of course, so those are counted but not reported.)
fn note_deferred_cleanup(op: u32, identity: usize) {
    static DEFERRED: AtomicU64 = AtomicU64::new(0);
    static NOTED: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
    let count = DEFERRED.fetch_add(1, Ordering::Relaxed) + 1;
    let first = NOTED
        .get(op as usize)
        .is_some_and(|noted| !noted.swap(true, Ordering::Relaxed));
    if first && op != OP_BEGIN {
        tracing::info!(
            op,
            identity = format_args!("{identity:#x}"),
            count,
            "XAsync: cleanup put off until a provider operation returned"
        );
    }
}

pub fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    if block.is_null() {
        return E_INVALIDARG;
    }
    // Before the provider begins: it may schedule or complete right away.
    // SAFETY: the title's block, valid for the call.
    let (handle, routine) = unsafe { ((*block).queue, (*block).callback) };
    let queue = queue(handle);
    let call = Arc::new(Call {
        provider,
        context: context as usize,
        identity: identity as usize,
        claimed: AtomicBool::new(false),
        done: Mutex::new(false),
        finished: Condvar::new(),
        queue: Mutex::new(queue),
        routine,
        busy: Mutex::default(),
    });
    let left = {
        // Checked and filed under one lock, so two begins on one block
        // cannot both find it free.
        let mut calls = lock(&CALLS);
        let left = match calls.get(&(block as usize)) {
            // Calls are filed by block address, and one that succeeded stays
            // filed until its result is taken. A title that never takes it
            // and frees the block may get the same address for its next one,
            // which it zeroes as every new block must be; the block of a
            // result left behind never reads zero (it holds the result's
            // size). So this is a new block, and the call left behind ends
            // here. A call in flight keeps its address, and a block still
            // holding a result is in use. (Nothing takes this lock while
            // holding a call's `done`.)
            Some(left) if *lock(&left.done) && zeroed(block) => calls.remove(&(block as usize)),
            Some(_) => return E_INVALIDARG,
            None => None,
        };
        let (status, size) = words(block);
        status.store(E_PENDING as u32 as usize, Ordering::Release);
        size.store(0, Ordering::Release);
        calls.insert(block as usize, call.clone());
        left
    };
    if let Some(left) = left {
        // Unlocked first: the provider may call back into us.
        left.cleanup(block);
    }
    // A failed begin fails the call, so the completion routine still runs.
    let hr = call.run(OP_BEGIN, block, 0, std::ptr::null_mut());
    if let Some(hr) = hr.filter(|hr| *hr < 0) {
        complete_call(&call, block, hr, 0);
    }
    S_OK
}

/// Queues the provider's `DoWork` on the block's work port. The work
/// belongs to the call that scheduled it: when it runs, that call may be
/// over and the block may hold another.
pub fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    struct Work {
        call: Arc<Call>,
        block: *mut AsyncBlock,
    }
    extern "system" fn work(context: *mut c_void, canceled: bool) {
        // SAFETY: boxed in `XAsyncSchedule`; a task runs once.
        let Work { call, block } = *unsafe { Box::from_raw(context.cast::<Work>()) };
        // A call already completed (its result not yet taken) has no work
        // left either.
        if !is_current(&call, block) || call.claimed.load(Ordering::Acquire) {
            return;
        }
        let hr = if canceled {
            E_ABORT
        } else {
            match call.run(OP_DO_WORK, block, 0, std::ptr::null_mut()) {
                Some(hr) => hr,
                None => return,
            }
        };
        complete_call(&call, block, hr, 0);
    }
    if block.is_null() {
        return E_INVALIDARG;
    }
    let Some(call) = call(block) else {
        return E_INVALIDARG;
    };
    // The call's own reference: the title may have closed its handle. A
    // call that has completed has none, so the block's is looked up.
    let queue = lock(&call.queue).clone().or_else(|| {
        // SAFETY: a block in flight is valid.
        queue(unsafe { (*block).queue })
    });
    let Some(queue) = queue else {
        return E_INVALIDARG;
    };
    let context = Box::into_raw(Box::new(Work { call, block }));
    let hr = queue.submit(WORK, delay_ms, Task::new(context.cast(), work));
    if hr < 0 {
        // Refused, so the task never runs.
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Records the result (the first one wins), wakes waiters and queues the
/// completion routine on the block's completion port.
pub fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if let Some(call) = call(block) {
        complete_call(&call, block, result, required_size);
    }
}

/// [`XAsyncComplete`] for `call`, which is or was in flight on `block`. Our
/// own completions name the call they belong to, not the block: if the
/// provider already completed it, the title may have begun another call on
/// the block, which a second complete by block would end.
fn complete_call(call: &Call, block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if result == E_PENDING {
        return;
    }
    if call.claimed.swap(true, Ordering::AcqRel) {
        return;
    }
    // Taken before the cleanup and the status: from then on the title may
    // free or reuse the block and close its queue handle, so nothing more
    // is read from either. (No queue: the block named the process queue,
    // which the title had cleared at begin; it may have set another.)
    let routine = call.routine;
    let queue = lock(&call.queue)
        .take()
        .or_else(|| routine.and_then(|_| process_queue()));
    let (status, size) = words(block);
    if result < 0 || required_size == 0 {
        release(block);
    }
    size.store(required_size, Ordering::Release);
    status.store(result as u32 as usize, Ordering::Release);
    *lock(&call.done) = true;
    call.finished.notify_all();
    // Taken after the store, so a waiter that saw the old status under this
    // lock is already waiting.
    drop(lock(&PUBLISHED.0));
    PUBLISHED.1.notify_all();
    if let Some(routine) = routine {
        let task = Task::completion(block, routine);
        match queue {
            Some(queue) => {
                note_closed_in_flight(&queue);
                if queue.submit(COMPLETION, 0, task) != S_OK {
                    task.run(true);
                }
            }
            None => task.run(true),
        }
    }
}

/// Says once when a completion holds the last reference to its queue: the
/// title closed every handle while the call was in flight, so looking the
/// queue up from the block at this point would have found it freed.
fn note_closed_in_flight(queue: &Arc<Queue>) {
    static NOTED: AtomicBool = AtomicBool::new(false);
    if Arc::strong_count(queue) == 1 && !NOTED.swap(true, Ordering::Relaxed) {
        tracing::info!("XAsync: a call completed after the title closed its queue");
    }
}

pub fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    if wait {
        if let Some(call) = call(block) {
            let done = lock(&call.done);
            drop(call.finished.wait_while(done, |d| !*d));
        } else {
            // A failing call leaves the table before its status is published
            // (its cleanup runs then, while the block is still the title's,
            // unless a provider operation is under way), so a pending
            // status here means it is completing right now.
            let published = lock(&PUBLISHED.0);
            drop(
                PUBLISHED
                    .1
                    .wait_while(published, |_| status(block) == E_PENDING),
            );
        }
    }
    status(block)
}

/// Woken whenever a call's status is published, for a waiter that found the
/// call already gone from the table (see [`XAsyncGetStatus`]).
static PUBLISHED: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

pub fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    // Any nonnegative completion carries a result, not just S_OK: S_FALSE
    // is a success code too and a provider may return data with it.
    if hr >= 0 {
        // SAFETY: checked non-null.
        unsafe { out.write(words(block).1.load(Ordering::Acquire)) };
    }
    hr
}

/// Asks the provider to cancel; the call fails with `E_ABORT` unless the
/// provider completed it first. A completed call is left alone.
pub fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(call) = call(block) {
        // A completion that claimed the call may still be running its
        // cleanup, with the status not yet published: leave it alone too.
        if call.claimed.load(Ordering::Acquire) {
            return;
        }
        call.run(OP_CANCEL, block, 0, std::ptr::null_mut());
        complete_call(&call, block, E_ABORT, 0);
    }
}

/// Has the provider write the result into `buffer`, then ends the call.
pub fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    let size = words(block).1.load(Ordering::Acquire);
    if hr < 0 || size == 0 {
        if hr >= 0 && !used.is_null() {
            // SAFETY: checked non-null.
            unsafe { used.write(0) };
        }
        return hr;
    }
    // Checked and taken out under one lock, so of two threads taking the
    // same result one gets it and the other finds the call gone; a check
    // that fails leaves the call for another try.
    let call = {
        let mut calls = lock(&CALLS);
        let Some(call) = calls.get(&(block as usize)) else {
            return E_ILLEGAL_METHOD_CALL;
        };
        if call.identity != identity as usize {
            return E_INVALIDARG;
        }
        if buffer_size < size || buffer.is_null() {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        calls.remove(&(block as usize))
    };
    let Some(call) = call else {
        return E_ILLEGAL_METHOD_CALL;
    };
    let Some(hr) = call.run(OP_GET_RESULT, block, buffer_size, buffer) else {
        return E_ILLEGAL_METHOD_CALL;
    };
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(size) };
    }
    call.cleanup(block);
    hr
}

/// Starts a call on `block` that is already over: it completes with `hr`
/// and no result data, through the block's completion port as usual.
pub fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    finished_with(
        block,
        identity,
        if hr < 0 { Err(hr) } else { Ok(Vec::new()) },
    )
}

/// Like [`finished`], with the bytes `XAsyncGetResult` hands out for
/// `identity` (an error has none).
pub fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type Data = Result<Vec<u8>, HRESULT>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed result until cleanup frees it.
        let data = unsafe { &*data };
        let result = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `finished_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(result) }),
            OP_BEGIN => {
                // SAFETY: as above. Copied out: completing may clean up.
                let (hr, len) = match unsafe { &*result } {
                    Ok(bytes) => (S_OK, bytes.len()),
                    Err(hr) => (*hr, 0),
                };
                XAsyncComplete(data.block, hr, len);
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                if let Ok(bytes) = &*result {
                    data.buffer
                        .cast::<u8>()
                        .copy_from(bytes.as_ptr(), bytes.len());
                }
            },
            _ => {}
        }
        S_OK
    }
    let context = Box::into_raw(Box::new(result));
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // Refused before the call existed, so no cleanup will come.
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Like [`finished_with`], but the result comes from `work`, run on a
/// thread of ours; the call stays pending until it returns (a dialog, say).
/// The call may be canceled meanwhile, and the title may begin another on
/// the same block: the thread then drops its result and completes nothing.
pub fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    type WorkFn = Box<dyn FnOnce() -> Result<Vec<u8>, HRESULT> + Send>;
    /// Shared by the call (its context, until cleanup) and the thread.
    struct Pending {
        state: Mutex<(Option<WorkFn>, Vec<u8>)>,
        /// The call's cleanup ran: it is over and its result unwanted.
        cleaned: AtomicBool,
    }
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is
        // the call's reference to the state, until cleanup drops it.
        let data = unsafe { &*data };
        let pending = data.context.cast_const().cast::<Pending>();
        match op {
            OP_CLEANUP => {
                // SAFETY: the call's reference, from `pending_with`; nothing
                // runs for the call after cleanup.
                let pending = unsafe { Arc::from_raw(pending) };
                pending.cleaned.store(true, Ordering::Release);
            }
            OP_BEGIN => {
                // The thread's own reference: a cancel may clean the call up
                // while the work runs.
                // SAFETY: the call's reference is alive during begin.
                let pending = unsafe {
                    Arc::increment_strong_count(pending);
                    Arc::from_raw(pending)
                };
                // The call this begin is for, found by its context: no other
                // call can have this address while the thread holds it.
                let call =
                    call(data.block).filter(|call| call.context == Arc::as_ptr(&pending) as usize);
                let work = lock(&pending.state).0.take();
                let block = data.block as usize;
                std::thread::spawn(move || {
                    let result = work.map_or(Err(E_ABORT), |work| work());
                    if pending.cleaned.load(Ordering::Acquire) {
                        return;
                    }
                    let Some(call) = call else { return };
                    let (hr, len) = match &result {
                        Ok(bytes) => (S_OK, bytes.len()),
                        Err(hr) => (*hr, 0),
                    };
                    if let Ok(bytes) = result {
                        lock(&pending.state).1 = bytes;
                    }
                    // Its own call, not whatever the block holds now: if a
                    // cancel completed it meanwhile, this does nothing.
                    complete_call(&call, block as *mut AsyncBlock, hr, len);
                });
            }
            OP_GET_RESULT => {
                // SAFETY: the call's reference is alive until cleanup.
                let state = lock(unsafe { &(*pending).state });
                let len = state.1.len().min(data.buffer_size);
                // SAFETY: the runtime checked the buffer, of `buffer_size`.
                unsafe { data.buffer.cast::<u8>().copy_from(state.1.as_ptr(), len) };
            }
            _ => {}
        }
        S_OK
    }
    let pending = Arc::new(Pending {
        state: Mutex::new((Some(Box::new(work)), Vec::new())),
        cleaned: AtomicBool::new(false),
    });
    let context = Arc::into_raw(pending);
    let hr = XAsyncBegin(
        block,
        context.cast_mut().cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // SAFETY: refused before the call existed; still ours.
        drop(unsafe { Arc::from_raw(context) });
    }
    hr
}

/// The result of a call begun with [`finished_with`] for `identity`, as a
/// `T` written through `out`.
pub fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}

/// The bytes of a value, for [`finished_with`].
pub fn bytes<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: a `Copy` value is plain data; padding bytes are never read.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

type Work = extern "system" fn(*mut AsyncBlock) -> HRESULT;

/// Runs `work` on the block's work port as an async call of its own; its
/// return value is the call's result.
pub fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: the context is the `Work` given to `XAsyncRun`.
                let work = unsafe { std::mem::transmute::<*mut c_void, Work>(data.context) };
                work(data.block)
            }
            _ => S_OK,
        }
    }
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    let identity = XAsyncRun as *const c_void;
    XAsyncBegin(
        block,
        work as *mut c_void,
        identity,
        std::ptr::null(),
        Some(provider),
    )
}

// The object `QueryApiImpl` returns. Each method takes the object first,
// then the API's arguments; slot offsets as titles call them.

pub static OBJECT: Object = Object::new("task queue", &VTABLE);

/// Its interface id is the provider's.
pub const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

type This = *const Object;
extern "system" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "system" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "system" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
extern "system" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    XAsyncRun(b, work)
}
extern "system" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "system" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "system" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "system" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "system" fn m_create(
    _: This,
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "system" fn m_create_composite(
    _: This,
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "system" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "system" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "system" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "system" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "system" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "system" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "system" fn m_terminate(
    _: This,
    q: *const Queue,
    wait: u8,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    XTaskQueueTerminate(q, wait != 0, context, callback)
}
extern "system" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "system" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "system" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "system" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
/// The runtime's debug check that the caller is not a time-critical thread,
/// which every runtime call in a title makes first.
extern "system" fn m_check_thread(_: This) {}

static VTABLE: Methods<31> = Methods([
    missing::<0> as *const (),         // 0x00 QueryInterface
    add_ref as *const (),              // 0x08 AddRef
    add_ref as *const (),              // 0x10 Release: the object is static
    m_get_status as *const (),         // 0x18
    m_get_result_size as *const (),    // 0x20
    m_cancel as *const (),             // 0x28
    m_run as *const (),                // 0x30
    m_begin as *const (),              // 0x38
    missing::<8> as *const (),         // 0x40
    m_schedule as *const (),           // 0x48
    m_complete as *const (),           // 0x50
    m_get_result as *const (),         // 0x58
    m_create as *const (),             // 0x60
    m_create_composite as *const (),   // 0x68
    m_get_port as *const (),           // 0x70
    m_duplicate as *const (),          // 0x78
    m_dispatch as *const (),           // 0x80
    m_close as *const (),              // 0x88
    m_submit as *const (),             // 0x90
    m_submit_delayed as *const (),     // 0x98
    missing::<20> as *const (),        // 0xa0 register a wait handle
    missing::<21> as *const (),        // 0xa8 unregister it
    m_terminate as *const (),          // 0xb0
    m_register_monitor as *const (),   // 0xb8
    m_unregister_monitor as *const (), // 0xc0
    m_get_process_queue as *const (),  // 0xc8
    m_set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),        // 0xd8 thread time-sensitivity
    missing::<28> as *const (),        // 0xe0
    m_check_thread as *const (),       // 0xe8
    missing::<30> as *const (),        // 0xf0
]);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    fn slot<F: Copy>(offset: usize) -> F {
        crate::modules::xgameruntime::method(&OBJECT, offset)
    }

    static RAN: AtomicU32 = AtomicU32::new(0);
    extern "system" fn count(context: *mut c_void, canceled: bool) {
        RAN.fetch_add(
            if canceled { 100 } else { context as u32 },
            Ordering::SeqCst,
        );
    }

    #[test]
    fn manual_ports_run_callbacks_when_dispatched() {
        type Create = extern "system" fn(This, u32, u32, *mut *const Queue) -> HRESULT;
        type Submit = extern "system" fn(This, *const Queue, u32, *mut c_void, Callback) -> HRESULT;
        type Dispatch = extern "system" fn(This, *const Queue, u32, u32) -> bool;
        type Close = extern "system" fn(This, *const Queue);
        let this: This = &OBJECT;
        let mut q = std::ptr::null();
        assert_eq!(slot::<Create>(0x60)(this, 0, 0, &mut q), S_OK);
        assert_eq!(
            slot::<Submit>(0x90)(this, q, COMPLETION, 5 as *mut c_void, count),
            S_OK
        );
        assert_eq!(RAN.load(Ordering::SeqCst), 0, "manual: nothing runs yet");
        assert!(
            !slot::<Dispatch>(0x80)(this, q, WORK, 0),
            "work port is empty"
        );
        assert!(slot::<Dispatch>(0x80)(this, q, COMPLETION, 0));
        assert_eq!(RAN.load(Ordering::SeqCst), 5);
        assert!(!slot::<Dispatch>(0x80)(this, q, COMPLETION, 0));
        slot::<Close>(0x88)(this, q);
    }

    /// A provider that schedules its work and returns a u64 result.
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                XAsyncComplete(data.block, S_OK, 8);
                S_OK
            }
            OP_GET_RESULT => {
                // SAFETY: at least 8 bytes, checked by the runtime.
                unsafe { data.buffer.cast::<u64>().write(data.context as u64) };
                S_OK
            }
            _ => S_OK,
        }
    }

    static COMPLETED: AtomicU32 = AtomicU32::new(0);
    extern "system" fn completed(_: *mut AsyncBlock) {
        COMPLETED.fetch_add(1, Ordering::SeqCst);
    }

    /// A title that never takes a call's result and frees its block: the
    /// next block allocated at that address (zeroed, as a new block must
    /// be) begins a call like any other.
    #[test]
    fn a_new_block_where_a_result_was_left_begins_a_call() {
        static CLEANED: AtomicU32 = AtomicU32::new(0);
        /// Completes at once with one byte to fetch; counts its cleanups.
        extern "system" fn left(op: u32, data: *const ProviderData) -> HRESULT {
            match op {
                // SAFETY: the runtime passes valid provider data.
                OP_BEGIN => XAsyncComplete(unsafe { (*data).block }, S_OK, 1),
                OP_CLEANUP => drop(CLEANED.fetch_add(1, Ordering::SeqCst)),
                _ => {}
            }
            S_OK
        }
        /// Never completes by itself.
        extern "system" fn idle(_: u32, _: *const ProviderData) -> HRESULT {
            S_OK
        }
        let fresh = || AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let (none, identity) = (std::ptr::null_mut(), 0x1e as *const c_void);
        let begin = |block: &mut AsyncBlock, provider: Provider| {
            XAsyncBegin(block, none, identity, std::ptr::null(), Some(provider))
        };

        let mut block = fresh();
        assert_eq!(begin(&mut block, left), S_OK);
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        // The block as the call left it is still that call's.
        assert_eq!(begin(&mut block, left), E_INVALIDARG);
        assert_eq!(CLEANED.load(Ordering::SeqCst), 0);

        // Freed with its result never taken, and a new block in its place.
        block = fresh();
        assert_eq!(finished_with(&mut block, identity, Ok(vec![9])), S_OK);
        assert_eq!(CLEANED.load(Ordering::SeqCst), 1, "the call left behind");
        let mut value = 0u8;
        assert_eq!(result(&mut block, identity, &mut value), S_OK);
        assert_eq!(value, 9);
        assert!(call(&mut block).is_none());

        // A call still in flight keeps its address, whatever the block holds.
        let mut block = fresh();
        assert_eq!(begin(&mut block, idle), S_OK);
        block = fresh();
        assert_eq!(begin(&mut block, left), E_INVALIDARG);
        XAsyncComplete(&mut block, E_ABORT, 0);
        assert!(call(&mut block).is_none());
    }

    #[test]
    fn async_calls_complete_and_return_results() {
        let mut q = std::ptr::null();
        // Work on a thread pool, completion dispatched by hand.
        assert_eq!(XTaskQueueCreate(1, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: Some(completed),
            internal: [0; 4],
        };
        let identity = 0x1d as *const c_void;
        assert_eq!(
            XAsyncBegin(
                &mut block,
                42 as *mut c_void,
                identity,
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, true), S_OK);
        let mut size = 0;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_OK);
        assert_eq!(size, 8);
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 0, "completion is manual");
        assert!(XTaskQueueDispatch(q, COMPLETION, INFINITE));
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 1);

        let mut value = 0u64;
        let mut small = 0u32;
        let out = (&mut small as *mut u32).cast();
        assert_eq!(
            XAsyncGetResult(&mut block, identity, 4, out, std::ptr::null_mut()),
            E_NOT_SUFFICIENT_BUFFER
        );
        let out = (&mut value as *mut u64).cast();
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(&mut block, identity, 8, out, &mut used),
            S_OK
        );
        assert_eq!((value, used), (42, 8));
        assert!(call(&mut block).is_none(), "the call ends with its result");
        XTaskQueueCloseHandle(q);
    }

    /// What a test sees of a block that a title reuses: its completion
    /// routine begins the next call on the same block.
    #[derive(Default)]
    struct Reuse {
        completions: AtomicU32,
        next_begun: AtomicBool,
        next_worked: AtomicBool,
    }

    /// A block whose completion routine is [`begin_next`].
    fn reused_block(queue: *const Queue, reuse: &Reuse) -> AsyncBlock {
        AsyncBlock {
            queue,
            context: std::ptr::from_ref(reuse).cast_mut().cast(),
            callback: Some(begin_next),
            internal: [0; 4],
        }
    }

    /// Begins a call without an identity.
    fn begin(block: *mut AsyncBlock, context: *mut c_void, provider: Provider) -> HRESULT {
        let none = std::ptr::null();
        XAsyncBegin(block, context, none, none.cast(), Some(provider))
    }

    /// Begins the next call on the block the first time a call completes,
    /// as a title that keeps one block for repeated calls does.
    extern "system" fn begin_next(block: *mut AsyncBlock) {
        // SAFETY: the block is from `reused_block`, its `Reuse` still alive.
        let context = unsafe { (*block).context };
        // SAFETY: as above.
        let reuse = unsafe { &*context.cast::<Reuse>() };
        if reuse.completions.fetch_add(1, Ordering::SeqCst) == 0 {
            let hr = begin(block, context, next_call);
            reuse.next_begun.store(hr == S_OK, Ordering::SeqCst);
        }
    }

    /// The next call's provider: it never ends on its own, and notes being
    /// asked to work.
    extern "system" fn next_call(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; its context is
        // the test's `Reuse`.
        let reuse = unsafe { &*(*data).context.cast::<Reuse>() };
        if op == OP_DO_WORK {
            reuse.next_worked.store(true, Ordering::SeqCst);
            return E_PENDING;
        }
        S_OK
    }

    /// A provider that ends its call itself, in `DoWork` and on cancel, then
    /// returns `S_OK`, as providers do.
    extern "system" fn ends_itself(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let block = unsafe { (*data).block };
        match op {
            OP_DO_WORK => XAsyncComplete(block, S_OK, 0),
            OP_CANCEL => XAsyncComplete(block, E_ABORT, 0),
            _ => {}
        }
        S_OK
    }

    #[test]
    fn a_finished_calls_work_result_leaves_the_next_call_alone() {
        let mut q = std::ptr::null();
        // Work dispatched by hand; completion routines run where the call
        // completes, inside the provider's `DoWork`.
        assert_eq!(XTaskQueueCreate(0, 3, &mut q), S_OK);
        let reuse = Reuse::default();
        let mut block = reused_block(q, &reuse);
        assert_eq!(begin(&mut block, std::ptr::null_mut(), ends_itself), S_OK);
        assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert!(reuse.next_begun.load(Ordering::SeqCst));
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        assert_eq!(reuse.completions.load(Ordering::SeqCst), 1);

        XAsyncCancel(&mut block);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn a_canceled_call_leaves_the_next_call_alone() {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 3, &mut q), S_OK);
        let reuse = Reuse::default();
        let mut block = reused_block(q, &reuse);
        assert_eq!(begin(&mut block, std::ptr::null_mut(), ends_itself), S_OK);
        assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
        // The provider ends the call on cancel, before its work has run.
        XAsyncCancel(&mut block);
        assert!(reuse.next_begun.load(Ordering::SeqCst));
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        // The canceled call's work is still queued; it runs nothing now.
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert!(!reuse.next_worked.load(Ordering::SeqCst));
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        assert_eq!(reuse.completions.load(Ordering::SeqCst), 1);

        XAsyncCancel(&mut block);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn a_nonnegative_completion_still_returns_its_payload() {
        const S_FALSE: HRESULT = 1;
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => XAsyncSchedule(data.block, 0),
                OP_DO_WORK => {
                    XAsyncComplete(data.block, S_FALSE, 8);
                    S_OK
                }
                OP_GET_RESULT => {
                    // SAFETY: the caller checked eight bytes.
                    unsafe { data.buffer.cast::<u64>().write(0x1234) };
                    S_OK
                }
                _ => S_OK,
            }
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let identity = 0x77 as *const c_void;
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                identity,
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut block, false), S_FALSE);
        let mut size = 0;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_FALSE);
        assert_eq!(size, 8);
        let mut value = 0u64;
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(
                &mut block,
                identity,
                8,
                (&mut value as *mut u64).cast(),
                &mut used
            ),
            S_OK
        );
        assert_eq!((value, used), (0x1234, 8));
        assert!(
            call(&raw mut block).is_none(),
            "the call ends with its result"
        );
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn canceling_a_completed_call_leaves_it_alone() {
        static CANCELS: AtomicU32 = AtomicU32::new(0);
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => {
                    XAsyncComplete(data.block, S_OK, 1);
                    S_OK
                }
                OP_CANCEL => {
                    CANCELS.fetch_add(1, Ordering::SeqCst);
                    S_OK
                }
                OP_GET_RESULT => {
                    // SAFETY: the runtime checked one byte.
                    unsafe { data.buffer.cast::<u8>().write(0x5a) };
                    S_OK
                }
                _ => S_OK,
            }
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let identity = 0x78 as *const c_void;
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                identity,
                std::ptr::null(),
                Some(provider),
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        XAsyncCancel(&mut block);
        assert_eq!(CANCELS.load(Ordering::SeqCst), 0);
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        let mut byte = 0u8;
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(
                &mut block,
                identity,
                1,
                (&mut byte as *mut u8).cast(),
                &mut used,
            ),
            S_OK
        );
        assert_eq!((byte, used), (0x5a, 1));
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn run_returns_the_work_result() {
        extern "system" fn work(_: *mut AsyncBlock) -> HRESULT {
            E_ABORT
        }
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(
            slot::<extern "system" fn(This, *mut AsyncBlock, Option<Work>) -> HRESULT>(0x30)(
                &OBJECT,
                &mut block,
                Some(work)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, true), E_ABORT);
    }

    #[test]
    fn pool_callbacks_may_wait_for_each_other() {
        static SECOND: AtomicBool = AtomicBool::new(false);
        static FIRST: AtomicBool = AtomicBool::new(false);
        extern "system" fn waits(_: *mut c_void, _: bool) {
            let start = std::time::Instant::now();
            while !SECOND.load(Ordering::SeqCst) && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            FIRST.store(SECOND.load(Ordering::SeqCst), Ordering::SeqCst);
        }
        extern "system" fn releases(_: *mut c_void, _: bool) {
            SECOND.store(true, Ordering::SeqCst);
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let none = std::ptr::null_mut();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, none, Some(waits)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, none, Some(releases)),
            S_OK
        );
        let start = std::time::Instant::now();
        while !FIRST.load(Ordering::SeqCst) && start.elapsed().as_secs() < 10 {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(FIRST.load(Ordering::SeqCst));
        XTaskQueueCloseHandle(q);
    }

    /// A dispatcher thread's loop, `while (XTaskQueueDispatch(queue, port,
    /// INFINITE));`, ends when its queue is terminated: nothing can be
    /// submitted to it any more, so nothing else would ever wake it.
    #[test]
    fn terminate_ends_a_waiting_dispatch() {
        static RAN: AtomicU32 = AtomicU32::new(0);
        extern "system" fn ran(_: *mut c_void, _: bool) {
            RAN.fetch_add(1, Ordering::SeqCst);
        }
        /// Dispatches `queue`'s work until a dispatch returns false, then
        /// says so.
        fn dispatcher(queue: *const Queue) -> std::sync::mpsc::Receiver<()> {
            let (done, ended) = std::sync::mpsc::channel();
            let queue = queue as usize;
            std::thread::spawn(move || {
                while XTaskQueueDispatch(queue as *const Queue, WORK, INFINITE) {}
                let _ = done.send(());
            });
            ended
        }
        let run_one = |queue, total| {
            let none = std::ptr::null_mut();
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(queue, WORK, 0, none, Some(ran)),
                S_OK
            );
            for _ in 0..500 {
                if RAN.load(Ordering::SeqCst) == total {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("callback {total} did not run");
        };
        let (long, short) = (Duration::from_secs(5), Duration::from_millis(200));
        let none = std::ptr::null_mut();

        // Two queues on the same manual ports.
        let (mut a, mut b) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueCreate(0, 0, &mut a), S_OK);
        let (mut work, mut completion) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueGetPort(a, WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueGetPort(a, COMPLETION, &mut completion), S_OK);
        assert_eq!(XTaskQueueCreateComposite(work, completion, &mut b), S_OK);

        let ended = dispatcher(a);
        run_one(a, 1);
        // The other queue's end is not this one's: the wait goes on and
        // still runs what comes in.
        assert_eq!(XTaskQueueTerminate(b, false, none, None), S_OK);
        assert!(
            ended.recv_timeout(short).is_err(),
            "ended with another queue"
        );
        run_one(a, 2);
        // Its own queue's end is.
        assert_eq!(XTaskQueueTerminate(a, false, none, None), S_OK);
        assert!(
            ended.recv_timeout(long).is_ok(),
            "still waiting on a terminated queue"
        );
        // And a dispatch that starts after the end returns at once.
        assert!(!XTaskQueueDispatch(a, WORK, INFINITE));
        XTaskQueueCloseHandle(a);
        XTaskQueueCloseHandle(b);
    }

    #[test]
    fn terminate_cancels_what_is_queued() {
        static TERMINATED: AtomicBool = AtomicBool::new(false);
        extern "system" fn terminated(_: *mut c_void) {
            TERMINATED.store(true, Ordering::SeqCst);
        }
        extern "system" fn note(context: *mut c_void, canceled: bool) {
            // SAFETY: the test passes a pointer to its flag.
            unsafe { *context.cast::<bool>() = canceled };
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut canceled = false;
        let flag = (&mut canceled as *mut bool).cast();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, flag, Some(note)),
            S_OK
        );
        assert_eq!(
            XTaskQueueTerminate(q, true, std::ptr::null_mut(), Some(terminated)),
            S_OK
        );
        assert!(canceled && TERMINATED.load(Ordering::SeqCst));
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, flag, Some(note)),
            E_ABORT
        );
        XTaskQueueCloseHandle(q);
    }

    /// A failing call leaves the call table before its status is published
    /// (with no provider operation under way, its cleanup runs then, while
    /// the block is still the title's). A waiter that looks in between must
    /// still wait, not report `E_PENDING`.
    #[test]
    fn waiting_on_a_failing_call_never_reports_pending() {
        use std::sync::mpsc::{Sender, channel};
        // The provider's cleanup holds the call in that gap: it says when it
        // starts, then takes its time.
        static CLEANING: Mutex<Option<Sender<()>>> = Mutex::new(None);
        extern "system" fn provider(op: u32, _: *const ProviderData) -> HRESULT {
            if op == OP_CLEANUP {
                if let Some(tx) = lock(&CLEANING).take() {
                    let _ = tx.send(());
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            S_OK
        }
        let (tx, rx) = channel();
        *lock(&CLEANING) = Some(tx);
        let mut b = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let block: *mut AsyncBlock = &mut b;
        let (context, identity, name) = (std::ptr::null_mut(), std::ptr::null(), std::ptr::null());
        assert_eq!(
            XAsyncBegin(block, context, identity, name, Some(provider)),
            S_OK
        );
        let address = block as usize;
        let worker =
            std::thread::spawn(move || XAsyncComplete(address as *mut AsyncBlock, E_ABORT, 0));
        // The call has left the table and its status is not published yet.
        rx.recv().unwrap();
        assert_eq!(XAsyncGetStatus(block, true), E_ABORT);
        worker.join().unwrap();
    }

    #[test]
    fn terminate_cancels_delayed_callbacks() {
        static EVENTS: Mutex<Vec<&str>> = Mutex::new(Vec::new());
        extern "system" fn delayed(_: *mut c_void, canceled: bool) {
            lock(&EVENTS).push(if canceled { "canceled" } else { "ran" });
        }
        extern "system" fn terminated(_: *mut c_void) {
            lock(&EVENTS).push("terminated");
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let none = std::ptr::null_mut();
        let hr = XTaskQueueSubmitDelayedCallback(q, WORK, 50, none, Some(delayed));
        assert_eq!(hr, S_OK);
        assert_eq!(XTaskQueueTerminate(q, true, none, Some(terminated)), S_OK);
        assert_eq!(*lock(&EVENTS), ["canceled", "terminated"]);
        // Its delay passes without it running.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(*lock(&EVENTS), ["canceled", "terminated"]);
        XTaskQueueCloseHandle(q);
    }

    /// The call a test provider looks at in its cleanup, and what it saw
    /// (1: the completion lock was free, 2: held).
    static CLEANED: Mutex<Option<Arc<Call>>> = Mutex::new(None);
    static SEEN: AtomicU32 = AtomicU32::new(0);

    extern "system" fn cleanup_checks(op: u32, _: *const ProviderData) -> HRESULT {
        if op == OP_CLEANUP {
            let call = CLEANED.lock().unwrap().clone();
            let free = call.is_some_and(|c| c.done.try_lock().is_ok());
            SEEN.store(if free { 1 } else { 2 }, Ordering::SeqCst);
        }
        S_OK
    }

    /// A failed call's cleanup runs without the completion lock: a cleanup
    /// that waits for a thread completing the same call would otherwise
    /// deadlock with it. The status is published after the cleanup.
    #[test]
    fn cleanup_runs_without_the_completion_lock() {
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let (context, none) = (std::ptr::null_mut(), std::ptr::null());
        let provider = Some(cleanup_checks as Provider);
        let begun = XAsyncBegin(&mut block, context, none, none.cast(), provider);
        assert_eq!(begun, S_OK);
        *CLEANED.lock().unwrap() = call(&mut block);
        XAsyncComplete(&mut block, E_ABORT, 0);
        assert_eq!(SEEN.load(Ordering::SeqCst), 1, "cleanup ran under the lock");
        assert_eq!(XAsyncGetStatus(&mut block, true), E_ABORT);
        *CLEANED.lock().unwrap() = None;
    }

    /// Counts its runs in the `AtomicU32` the block's context points at.
    extern "system" fn count_completion(block: *mut AsyncBlock) {
        // SAFETY: the tests point the context at a counter that outlives
        // the call.
        let hits = unsafe { &*(*block).context.cast::<AtomicU32>() };
        hits.fetch_add(1, Ordering::SeqCst);
    }

    /// Never ends its call by itself.
    extern "system" fn idle(_: u32, _: *const ProviderData) -> HRESULT {
        S_OK
    }

    /// A queue handle as `XTaskQueueCreate` makes one, and a way to see
    /// whether the queue behind it is still alive.
    fn watched_queue(work: Mode, completion: Mode) -> (*const Queue, std::sync::Weak<Queue>) {
        let queue = Queue::new([Port::new(work), Port::new(completion)]);
        let weak = Arc::downgrade(&queue);
        (Arc::into_raw(queue), weak)
    }

    /// Waits up to five seconds for `done`.
    fn eventually(done: impl Fn() -> bool) -> bool {
        let start = std::time::Instant::now();
        while !done() {
            if start.elapsed() > Duration::from_secs(5) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// The routine that runs is the one the block named when the call
    /// began: the title may change or reuse the block after it saw the
    /// status, before its completion port runs the routine.
    #[test]
    fn the_completion_routine_is_the_one_named_at_begin() {
        let hits = AtomicU32::new(0);
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut b = AsyncBlock {
            queue: q,
            context: std::ptr::from_ref(&hits).cast_mut().cast(),
            callback: Some(count_completion),
            internal: [0; 4],
        };
        let block: *mut AsyncBlock = &mut b;
        assert_eq!(begin(block, std::ptr::null_mut(), idle), S_OK);
        // SAFETY: the test's block.
        unsafe { (*block).callback = None };
        XAsyncComplete(block, S_OK, 0);
        assert_eq!(XAsyncGetStatus(block, true), S_OK);
        assert!(XTaskQueueDispatch(q, COMPLETION, 0));
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        XTaskQueueCloseHandle(q);
    }

    /// A provider whose cleanup closes the title's only queue handle, as a
    /// title may right after it sees the status. It notes how many
    /// references the queue had then, and closes the handle only if the
    /// call holds one too (so a failure never touches a freed queue).
    #[test]
    fn a_completing_call_keeps_its_queue_when_the_title_closes_it() {
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        static WATCHED: Mutex<Option<std::sync::Weak<Queue>>> = Mutex::new(None);
        extern "system" fn closes(op: u32, data: *const ProviderData) -> HRESULT {
            if op == OP_CLEANUP {
                let refs = lock(&WATCHED)
                    .as_ref()
                    .map_or(0, std::sync::Weak::strong_count);
                SEEN.store(refs, Ordering::SeqCst);
                if refs == 2 {
                    // SAFETY: the block is the test's, alive during cleanup.
                    XTaskQueueCloseHandle(unsafe { (*(*data).block).queue });
                }
            }
            S_OK
        }
        let (q, weak) = watched_queue(Mode::Immediate, Mode::Immediate);
        *lock(&WATCHED) = Some(weak.clone());
        let hits = AtomicU32::new(0);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::from_ref(&hits).cast_mut().cast(),
            callback: Some(count_completion),
            internal: [0; 4],
        };
        assert_eq!(begin(&mut block, std::ptr::null_mut(), closes), S_OK);
        assert_eq!(weak.strong_count(), 2, "the title's handle and the call's");
        XAsyncComplete(&mut block, S_OK, 0);
        assert_eq!(SEEN.load(Ordering::SeqCst), 2, "the call let go too early");
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert!(weak.upgrade().is_none(), "the queue outlived the call");
        *lock(&WATCHED) = None;
    }

    /// A title that closes its queue handle while a call is in flight, and
    /// never waits for it: the routine still runs on the queue's pool, and
    /// the queue goes once the call is over.
    #[test]
    fn a_call_in_flight_keeps_its_queue_after_the_title_closes_it() {
        let (q, weak) = watched_queue(Mode::ThreadPool, Mode::ThreadPool);
        let hits = Box::leak(Box::new(AtomicU32::new(0)));
        let block = Box::leak(Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::from_ref(&*hits).cast_mut().cast(),
            callback: Some(count_completion),
            internal: [0; 4],
        }));
        assert_eq!(begin(block, std::ptr::null_mut(), idle), S_OK);
        XTaskQueueCloseHandle(q);
        assert!(weak.upgrade().is_some(), "the call holds the queue");
        let address = std::ptr::from_mut(block) as usize;
        std::thread::spawn(move || XAsyncComplete(address as *mut AsyncBlock, S_OK, 0))
            .join()
            .unwrap();
        assert!(eventually(|| hits.load(Ordering::SeqCst) == 1));
        assert!(eventually(|| weak.upgrade().is_none()), "queue leaked");
    }

    /// A provider that schedules its work again from `DoWork`, after the
    /// title closed its queue handle, still gets the work it asked for.
    #[test]
    fn work_scheduled_after_the_title_closes_its_queue_still_runs() {
        static WORKED: AtomicU32 = AtomicU32::new(0);
        extern "system" fn twice(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let block = unsafe { (*data).block };
            if op == OP_DO_WORK {
                if WORKED.fetch_add(1, Ordering::SeqCst) == 0 {
                    // Still pending once the work is scheduled again.
                    return match XAsyncSchedule(block, 0) {
                        S_OK => E_PENDING,
                        hr => hr,
                    };
                }
                XAsyncComplete(block, S_OK, 0);
            }
            S_OK
        }
        let (q, weak) = watched_queue(Mode::ThreadPool, Mode::ThreadPool);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(begin(&mut block, std::ptr::null_mut(), twice), S_OK);
        XTaskQueueCloseHandle(q);
        // The provider schedules after the title's handle is gone.
        assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
        assert_eq!(XAsyncGetStatus(&mut block, true), S_OK);
        assert_eq!(WORKED.load(Ordering::SeqCst), 2);
        assert!(eventually(|| weak.upgrade().is_none()), "queue leaked");
    }

    /// A blocking `pending_with` work function, and a way to let it return
    /// and to hear that it has.
    fn held_work(
        result: Result<Vec<u8>, HRESULT>,
    ) -> (
        impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
        std::sync::mpsc::Sender<()>,
        std::sync::mpsc::Receiver<()>,
    ) {
        let (release, wait) = std::sync::mpsc::channel();
        let (returned, returning) = std::sync::mpsc::channel();
        let work = move || {
            let _ = wait.recv();
            let _ = returned.send(());
            result
        };
        (work, release, returning)
    }

    /// Lets a held work function return, then gives its thread time to do
    /// whatever it does next.
    fn let_return(
        release: &std::sync::mpsc::Sender<()>,
        returning: &std::sync::mpsc::Receiver<()>,
    ) {
        release.send(()).unwrap();
        returning.recv_timeout(Duration::from_secs(5)).unwrap();
        std::thread::sleep(Duration::from_millis(100));
    }

    /// A pending call is canceled and the title begins another on the same
    /// block. When the first call's work returns, it completes nothing:
    /// not the call now on the block.
    #[test]
    fn a_canceled_pending_call_leaves_the_next_call_alone() {
        let mut b = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let block: *mut AsyncBlock = &mut b;
        let identity = 0x51 as *const c_void;
        let (work, release, returning) = held_work(Err(E_FAIL));
        assert_eq!(pending_with(block, identity, work), S_OK);
        assert_eq!(XAsyncGetStatus(block, false), E_PENDING);
        XAsyncCancel(block);
        assert_eq!(XAsyncGetStatus(block, false), E_ABORT);

        assert_eq!(begin(block, std::ptr::null_mut(), idle), S_OK);
        let_return(&release, &returning);
        assert_eq!(
            XAsyncGetStatus(block, false),
            E_PENDING,
            "ended by the old work"
        );
        XAsyncComplete(block, E_ABORT, 0);
        assert_eq!(XAsyncGetStatus(block, false), E_ABORT);
    }

    /// As above, with a result the canceled work would store, and a second
    /// text-entry-like call on the block: that call gets its own result.
    #[test]
    fn a_canceled_pending_call_keeps_out_of_the_next_ones_result() {
        let mut b = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let block: *mut AsyncBlock = &mut b;
        let (first, second) = (0x52 as *const c_void, 0x53 as *const c_void);
        let (work, release, returning) = held_work(Ok(vec![1, 2, 3, 4]));
        assert_eq!(pending_with(block, first, work), S_OK);
        XAsyncCancel(block);
        assert_eq!(XAsyncGetStatus(block, false), E_ABORT);

        let (next, release_next, _) = held_work(Ok(vec![9, 8]));
        assert_eq!(pending_with(block, second, next), S_OK);
        let_return(&release, &returning);
        assert_eq!(
            XAsyncGetStatus(block, false),
            E_PENDING,
            "ended by the old work"
        );

        release_next.send(()).unwrap();
        assert_eq!(XAsyncGetStatus(block, true), S_OK);
        let mut out = [0u8; 2];
        let mut used = 0;
        let buffer = out.as_mut_ptr().cast();
        assert_eq!(XAsyncGetResult(block, second, 2, buffer, &mut used), S_OK);
        assert_eq!((out, used), ([9, 8], 2));
    }

    /// What a counting provider saw of its call.
    #[derive(Default)]
    struct Seen {
        results: AtomicU32,
        cleanups: AtomicU32,
    }

    /// Completes at once with four bytes to take, and counts what it is
    /// asked to do in the `Seen` its context points at.
    extern "system" fn counted(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        // SAFETY: the context is the test's `Seen`, alive for the call.
        let seen = unsafe { &*data.context.cast::<Seen>() };
        match op {
            OP_BEGIN => XAsyncComplete(data.block, S_OK, 4),
            OP_GET_RESULT => {
                seen.results.fetch_add(1, Ordering::SeqCst);
                // SAFETY: the runtime checked four bytes.
                unsafe {
                    data.buffer
                        .cast::<[u8; 4]>()
                        .write([0xde, 0xad, 0xbe, 0xef])
                };
            }
            OP_CLEANUP => drop(seen.cleanups.fetch_add(1, Ordering::SeqCst)),
            _ => {}
        }
        S_OK
    }

    /// Two threads take one call's result at once: one gets it, the other
    /// finds the call over, and the provider is asked for it once.
    #[test]
    fn a_result_is_taken_once() {
        let identity = 0x54 as *const c_void;
        for _ in 0..32 {
            let seen = Seen::default();
            let mut b = AsyncBlock {
                queue: std::ptr::null(),
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 4],
            };
            let block: *mut AsyncBlock = &mut b;
            let context = std::ptr::from_ref(&seen).cast_mut().cast();
            let none = std::ptr::null();
            assert_eq!(
                XAsyncBegin(block, context, identity, none, Some(counted)),
                S_OK
            );
            assert_eq!(XAsyncGetStatus(block, true), S_OK);
            // Too small: the call stays for another try.
            let mut small = [0u8; 2];
            let hr = XAsyncGetResult(
                block,
                identity,
                2,
                small.as_mut_ptr().cast(),
                std::ptr::null_mut(),
            );
            assert_eq!(hr, E_NOT_SUFFICIENT_BUFFER);

            let barrier = std::sync::Barrier::new(2);
            let (address, id) = (block as usize, identity as usize);
            let take = || {
                let mut out = [0u8; 4];
                barrier.wait();
                let hr = XAsyncGetResult(
                    address as *mut AsyncBlock,
                    id as *const c_void,
                    4,
                    out.as_mut_ptr().cast(),
                    std::ptr::null_mut(),
                );
                (hr, out)
            };
            let (a, b) = std::thread::scope(|scope| {
                let other = scope.spawn(take);
                (take(), other.join().unwrap())
            });
            let mut hrs = [a.0, b.0];
            hrs.sort_unstable();
            assert_eq!(hrs, [E_ILLEGAL_METHOD_CALL, S_OK]);
            let got = if a.0 == S_OK { a.1 } else { b.1 };
            assert_eq!(got, [0xde, 0xad, 0xbe, 0xef]);
            assert_eq!(seen.results.load(Ordering::SeqCst), 1);
            assert_eq!(seen.cleanups.load(Ordering::SeqCst), 1);
        }
    }

    /// Two threads begin a call on one new block at once: one call begins,
    /// the other is refused.
    #[test]
    fn one_of_two_begins_on_a_block_wins() {
        for _ in 0..32 {
            let mut b = AsyncBlock {
                queue: std::ptr::null(),
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 4],
            };
            let address = std::ptr::from_mut(&mut b) as usize;
            let barrier = std::sync::Barrier::new(2);
            let start = || {
                barrier.wait();
                begin(address as *mut AsyncBlock, std::ptr::null_mut(), idle)
            };
            let mut hrs = std::thread::scope(|scope| {
                let other = scope.spawn(start);
                [start(), other.join().unwrap()]
            });
            hrs.sort_unstable();
            assert_eq!(hrs, [E_INVALIDARG, S_OK]);
            XAsyncComplete(address as *mut AsyncBlock, E_ABORT, 0);
            assert!(call(address as *mut AsyncBlock).is_none());
        }
    }

    /// What a test provider for put-off cleanups saw, through its context.
    #[derive(Default)]
    struct Ops {
        /// `DoWork` is under way.
        working: AtomicBool,
        /// `DoWork` wrote through its context after completing the call.
        wrote: AtomicBool,
        cleanups: AtomicU32,
        /// Cleanups that ran while `DoWork` was under way, or before its
        /// write.
        early: AtomicU32,
        works: AtomicU32,
        /// The queue named by the block the last cleanup got.
        cleanup_queue: AtomicUsize,
    }

    impl Ops {
        fn of(data: *const ProviderData) -> &'static Ops {
            // SAFETY: the tests' providers get a leaked `Ops` as context.
            unsafe { &*(*data).context.cast::<Ops>() }
        }

        fn leaked() -> (&'static Ops, *mut c_void) {
            let ops: &'static Ops = Box::leak(Box::default());
            (ops, std::ptr::from_ref(ops).cast_mut().cast())
        }

        fn cleanup(&self, data: *const ProviderData, expect_write: bool) {
            // SAFETY: the runtime passes valid provider data and a block.
            let queue = unsafe { (*(*data).block).queue };
            self.cleanup_queue.store(queue as usize, Ordering::SeqCst);
            if self.working.load(Ordering::SeqCst)
                || (expect_write && !self.wrote.load(Ordering::SeqCst))
            {
                self.early.fetch_add(1, Ordering::SeqCst);
            }
            self.cleanups.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// A cancel on another thread while the provider's `DoWork` runs: the
    /// call ends at once, but its cleanup (which frees the provider's
    /// context) waits for `DoWork` to return.
    #[test]
    fn cleanup_waits_for_work_under_way() {
        use std::sync::mpsc::{Receiver, Sender, channel};
        static GATE: Mutex<Option<(Sender<()>, Receiver<()>)>> = Mutex::new(None);
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            let ops = Ops::of(data);
            match op {
                // SAFETY: the runtime passes valid provider data.
                OP_BEGIN => return XAsyncSchedule(unsafe { (*data).block }, 0),
                OP_DO_WORK => {
                    ops.working.store(true, Ordering::SeqCst);
                    let gate = lock(&GATE).take();
                    if let Some((entered, go)) = gate {
                        let _ = entered.send(());
                        let _ = go.recv_timeout(Duration::from_secs(10));
                    }
                    ops.working.store(false, Ordering::SeqCst);
                }
                OP_CLEANUP => ops.cleanup(data, false),
                _ => {}
            }
            S_OK
        }
        let (entered, entered_rx) = channel();
        let (go, go_rx) = channel();
        *lock(&GATE) = Some((entered, go_rx));
        let (ops, context) = Ops::leaked();
        let (q, _) = watched_queue(Mode::ThreadPool, Mode::ThreadPool);
        let block = Box::leak(Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }));
        assert_eq!(begin(block, context, provider), S_OK);
        entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        XAsyncCancel(block);
        assert_eq!(XAsyncGetStatus(block, false), E_ABORT);
        assert_eq!(
            ops.cleanups.load(Ordering::SeqCst),
            0,
            "cleaned up under DoWork"
        );
        go.send(()).unwrap();
        assert!(eventually(|| ops.cleanups.load(Ordering::SeqCst) == 1));
        assert_eq!(ops.early.load(Ordering::SeqCst), 0);
        XTaskQueueCloseHandle(q);
    }

    /// A provider that fails its call inside its own `DoWork`, then still
    /// uses its context before returning: the cleanup waits for that, and
    /// gets the block as it was when the call ended, whatever the title
    /// has done with its own since.
    #[test]
    fn a_call_failed_inside_its_work_is_cleaned_up_after_it() {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            let ops = Ops::of(data);
            // SAFETY: the runtime passes valid provider data.
            let block = unsafe { (*data).block };
            match op {
                OP_BEGIN => return XAsyncSchedule(block, 0),
                OP_DO_WORK => {
                    ops.working.store(true, Ordering::SeqCst);
                    XAsyncComplete(block, E_FAIL, 0);
                    // The title, having seen the status, reuses its block.
                    // SAFETY: the test's block.
                    unsafe { (*block).queue = std::ptr::null() };
                    ops.wrote.store(true, Ordering::SeqCst);
                    ops.working.store(false, Ordering::SeqCst);
                }
                OP_CLEANUP => ops.cleanup(data, true),
                _ => {}
            }
            S_OK
        }
        let (ops, context) = Ops::leaked();
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(begin(&mut block, context, provider), S_OK);
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut block, false), E_FAIL);
        assert_eq!(ops.cleanups.load(Ordering::SeqCst), 1);
        assert_eq!(
            ops.early.load(Ordering::SeqCst),
            0,
            "cleaned up under DoWork"
        );
        assert_eq!(ops.cleanup_queue.load(Ordering::SeqCst), q as usize);
        XTaskQueueCloseHandle(q);
    }

    /// A completion routine that runs inside `DoWork` (an immediate
    /// completion port) and takes the result there: the cleanup that comes
    /// with the result waits for `DoWork` to return.
    #[test]
    fn a_result_taken_inside_the_work_is_cleaned_up_after_it() {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            let ops = Ops::of(data);
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => return XAsyncSchedule(data.block, 0),
                OP_DO_WORK => {
                    ops.working.store(true, Ordering::SeqCst);
                    XAsyncComplete(data.block, S_OK, 4);
                    ops.wrote.store(true, Ordering::SeqCst);
                    ops.working.store(false, Ordering::SeqCst);
                }
                // SAFETY: the runtime checked four bytes.
                OP_GET_RESULT => unsafe { data.buffer.cast::<u32>().write(0x600d) },
                OP_CLEANUP => ops.cleanup(data, true),
                _ => {}
            }
            S_OK
        }
        static TAKEN: AtomicU32 = AtomicU32::new(0);
        extern "system" fn take(block: *mut AsyncBlock) {
            let mut value = 0u32;
            let hr = result(block, std::ptr::null(), &mut value);
            if hr == S_OK {
                TAKEN.store(value, Ordering::SeqCst);
            }
        }
        let (ops, context) = Ops::leaked();
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 3, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: Some(take),
            internal: [0; 4],
        };
        assert_eq!(begin(&mut block, context, provider), S_OK);
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(TAKEN.load(Ordering::SeqCst), 0x600d);
        assert_eq!(ops.cleanups.load(Ordering::SeqCst), 1);
        assert_eq!(
            ops.early.load(Ordering::SeqCst),
            0,
            "cleaned up under DoWork"
        );
        XTaskQueueCloseHandle(q);
    }

    /// A call completed (with a result to take) before its queued `DoWork`
    /// was dispatched has no work left: `DoWork` never runs, and the call
    /// is cleaned up once, with its result.
    #[test]
    fn a_call_completed_before_its_work_runs_skips_the_work() {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            let ops = Ops::of(data);
            match op {
                // SAFETY: the runtime passes valid provider data.
                OP_BEGIN => return XAsyncSchedule(unsafe { (*data).block }, 0),
                OP_DO_WORK => drop(ops.works.fetch_add(1, Ordering::SeqCst)),
                // SAFETY: the runtime checked four bytes.
                OP_GET_RESULT => unsafe { (*data).buffer.cast::<u32>().write(7) },
                OP_CLEANUP => ops.cleanup(data, false),
                _ => {}
            }
            S_OK
        }
        let (ops, context) = Ops::leaked();
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut b = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let block: *mut AsyncBlock = &mut b;
        assert_eq!(begin(block, context, provider), S_OK);
        let address = block as usize;
        std::thread::spawn(move || XAsyncComplete(address as *mut AsyncBlock, S_OK, 4))
            .join()
            .unwrap();
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(
            ops.works.load(Ordering::SeqCst),
            0,
            "work ran for a completed call"
        );
        let mut value = 0u32;
        assert_eq!(result(block, std::ptr::null(), &mut value), S_OK);
        assert_eq!(value, 7);
        assert_eq!(ops.cleanups.load(Ordering::SeqCst), 1);
        XTaskQueueCloseHandle(q);
    }

    /// Many threads begin calls whose `DoWork` takes a while, and cancel
    /// them at odd moments, reusing their blocks: no provider operation
    /// ever runs after its call's cleanup, and every call is cleaned up
    /// exactly once.
    #[test]
    fn cancels_racing_work_never_clean_up_under_it() {
        /// Per-call state, leaked: `done` is set by the cleanup.
        #[derive(Default)]
        struct Probe {
            done: AtomicBool,
            delay: AtomicU32,
        }
        static VIOLATIONS: AtomicU32 = AtomicU32::new(0);
        static CLEANUPS: AtomicU32 = AtomicU32::new(0);
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data; the context
            // is the call's leaked `Probe`.
            let (data, probe) = unsafe { (&*data, &*(*data).context.cast::<Probe>()) };
            if probe.done.load(Ordering::SeqCst) {
                VIOLATIONS.fetch_add(1, Ordering::SeqCst);
            }
            match op {
                OP_BEGIN => return XAsyncSchedule(data.block, 0),
                OP_DO_WORK => {
                    let delay = probe.delay.load(Ordering::SeqCst);
                    std::thread::sleep(Duration::from_micros(delay.into()));
                    if probe.done.load(Ordering::SeqCst) {
                        VIOLATIONS.fetch_add(1, Ordering::SeqCst);
                    }
                }
                OP_CLEANUP => {
                    probe.done.store(true, Ordering::SeqCst);
                    CLEANUPS.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
            S_OK
        }
        const THREADS: u32 = 8;
        const CALLS_EACH: u32 = 40;
        let (q, _) = watched_queue(Mode::ThreadPool, Mode::ThreadPool);
        let queue = q as usize;
        std::thread::scope(|scope| {
            for seed in 1..=THREADS {
                scope.spawn(move || {
                    let mut state = seed.wrapping_mul(0x9e37_79b9);
                    let mut next = move || {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        state % 2000
                    };
                    let mut b = AsyncBlock {
                        queue: queue as *const Queue,
                        context: std::ptr::null_mut(),
                        callback: None,
                        internal: [0; 4],
                    };
                    let block: *mut AsyncBlock = &mut b;
                    for _ in 0..CALLS_EACH {
                        let probe: &'static Probe = Box::leak(Box::default());
                        probe.delay.store(next(), Ordering::SeqCst);
                        let context = std::ptr::from_ref(probe).cast_mut().cast();
                        assert_eq!(begin(block, context, provider), S_OK);
                        std::thread::sleep(Duration::from_micros(next().into()));
                        XAsyncCancel(block);
                        let hr = XAsyncGetStatus(block, true);
                        assert!(hr == S_OK || hr == E_ABORT, "status {hr:#x}");
                    }
                });
            }
        });
        let all = THREADS * CALLS_EACH;
        assert!(eventually(|| CLEANUPS.load(Ordering::SeqCst) >= all));
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(CLEANUPS.load(Ordering::SeqCst), all);
        assert_eq!(VIOLATIONS.load(Ordering::SeqCst), 0);
        XTaskQueueCloseHandle(q);
    }
}
