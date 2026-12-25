//! XTaskQueue and XAsync: the runtime's callback queues and async-call
//! blocks, served as the task-queue provider's object from `QueryApiImpl`.
//!
//! As documented for the public API: a queue has a work port and a
//! completion port, each dispatched manually (the title calls dispatch),
//! on a thread pool, serialised on one thread, or immediately on the
//! submitting thread. A null queue handle means the process queue. An
//! async block's system area holds its status and result size, so both
//! stay readable after our state for the call is gone.
//!
//! Each queue counts its callbacks from when it accepts them until they
//! return. Terminating it cancels those not yet running (its own only,
//! where queues share ports), refuses new ones, and calls back once the
//! rest have returned; a terminate that waits returns only then.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::{Duration, Instant};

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

/// A termination callback and its context.
struct TermCallback {
    context: usize,
    callback: TerminatedCallback,
}

impl TermCallback {
    fn run(self) {
        (self.callback)(self.context as *mut c_void);
    }
}

/// What terminating a queue needs to know about its work. Kept apart from
/// the queue, so the queue's tasks can name it without keeping the queue
/// (and with it the ports that hold them) alive.
struct Accounting {
    /// As `TermState::terminated`, for checks that take no lock.
    terminated: AtomicBool,
    state: Mutex<TermState>,
    /// Work or a termination callback ended, or the queue was terminated.
    changed: Condvar,
}

#[derive(Default)]
struct TermState {
    terminated: bool,
    /// Callbacks accepted and not yet returned: queued, waiting out a
    /// delay, or running.
    outstanding: usize,
    /// Termination callbacks to run, in order, once `outstanding` is 0.
    pending_callbacks: Vec<TermCallback>,
    running_callbacks: usize,
    /// Tasks of the queue whose threads wait in a terminate called from
    /// inside them: outstanding, but they end only after those calls
    /// return, so no such call waits for them.
    held_by_waiters: usize,
}

impl Accounting {
    fn new() -> Arc<Accounting> {
        Arc::new(Accounting {
            terminated: AtomicBool::new(false),
            state: Mutex::default(),
            changed: Condvar::new(),
        })
    }

    fn is_terminated(&self) -> bool {
        self.terminated.load(Ordering::Acquire)
    }

    /// Counts a callback in, unless the queue was terminated.
    fn try_acquire(self: &Arc<Self>) -> Option<WorkGuard> {
        let mut state = lock(&self.state);
        if state.terminated {
            return None;
        }
        state.outstanding += 1;
        Some(WorkGuard(self.clone()))
    }

    /// The termination callbacks due now: every callback of the
    /// terminated queue has returned.
    fn ready_callbacks(
        self: &Arc<Self>,
        state: &mut TermState,
    ) -> Option<(Vec<TermCallback>, CallbackGuard)> {
        if !state.terminated || state.outstanding != 0 || state.pending_callbacks.is_empty() {
            return None;
        }
        state.running_callbacks += 1;
        Some((
            std::mem::take(&mut state.pending_callbacks),
            CallbackGuard(self.clone()),
        ))
    }

    /// Runs the termination callbacks due now, on a thread of their own.
    fn dispatch_callbacks(self: &Arc<Self>) {
        let ready = self.ready_callbacks(&mut lock(&self.state));
        if let Some((callbacks, guard)) = ready {
            spawn_callbacks(callbacks, guard);
        }
    }
}

fn spawn_callbacks(callbacks: Vec<TermCallback>, guard: CallbackGuard) {
    std::thread::spawn(move || {
        let _running = Running::enter(&guard.0, true);
        for callback in callbacks {
            callback.run();
        }
        drop(_running);
        drop(guard);
    });
}

/// One callback of a queue counted in [`TermState::outstanding`], from when
/// it is accepted until it has returned or been dropped.
struct WorkGuard(Arc<Accounting>);

impl Drop for WorkGuard {
    fn drop(&mut self) {
        let ready = {
            let mut state = lock(&self.0.state);
            state.outstanding -= 1;
            // A terminate waiting inside a task of the queue waits for
            // `outstanding` to fall to the tasks held by such waits, not to
            // 0: once the queue is terminated, every decrement wakes it.
            if state.outstanding == 0 || state.terminated {
                self.0.changed.notify_all();
            }
            self.0.ready_callbacks(&mut state)
        };
        if let Some((callbacks, guard)) = ready {
            spawn_callbacks(callbacks, guard);
        }
    }
}

/// Termination callbacks running, counted in
/// [`TermState::running_callbacks`].
struct CallbackGuard(Arc<Accounting>);

impl Drop for CallbackGuard {
    fn drop(&mut self) {
        let mut state = lock(&self.0.state);
        state.running_callbacks -= 1;
        if state.running_callbacks == 0 {
            self.0.changed.notify_all();
        }
    }
}

/// A callback accepted by a queue, counted until it has run.
struct ScheduledTask {
    task: Task,
    work: WorkGuard,
}

impl ScheduledTask {
    fn belongs_to(&self, accounting: &Arc<Accounting>) -> bool {
        Arc::ptr_eq(&self.work.0, accounting)
    }

    /// Whether its queue was terminated: it then runs canceled.
    fn is_canceled(&self) -> bool {
        self.work.0.is_terminated()
    }

    fn run(self, canceled: bool) {
        let ScheduledTask { task, work } = self;
        let running = Running::enter(&work.0, false);
        task.run(canceled);
        drop(running);
        drop(work);
    }
}

thread_local! {
    /// The queues whose tasks (`false`) or termination callbacks (`true`)
    /// this thread is running now, innermost last: a terminate called from
    /// inside one cannot wait for it to end.
    static RUNNING: RefCell<Vec<(usize, bool)>> = const { RefCell::new(Vec::new()) };
}

/// Marks a task or termination callback of a queue as running on this
/// thread while it lives.
struct Running;

impl Running {
    fn enter(accounting: &Arc<Accounting>, termination: bool) -> Running {
        let at = Arc::as_ptr(accounting) as usize;
        RUNNING.with(|r| r.borrow_mut().push((at, termination)));
        Running
    }

    /// How many tasks (or termination callbacks) of the queue this thread
    /// is inside.
    fn depth(accounting: &Arc<Accounting>, termination: bool) -> usize {
        let at = (Arc::as_ptr(accounting) as usize, termination);
        RUNNING.with(|r| r.borrow().iter().filter(|&&q| q == at).count())
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        RUNNING.with(|r| r.borrow_mut().pop());
    }
}

/// Takes `accounting`'s queue's tasks out of `tasks`, leaving the others
/// (of queues sharing the port) in order.
fn drain_tasks(
    tasks: &mut VecDeque<ScheduledTask>,
    accounting: &Arc<Accounting>,
) -> Vec<ScheduledTask> {
    let mut mine = Vec::new();
    for task in std::mem::take(tasks) {
        if task.belongs_to(accounting) {
            mine.push(task);
        } else {
            tasks.push_back(task);
        }
    }
    mine
}

/// Counts a callback that met its queue's termination after it was
/// accepted, and says so on powers of two.
fn note_late(what: &str) {
    static LATE: AtomicU64 = AtomicU64::new(0);
    let n = LATE.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            n,
            "XTaskQueue: a callback met its queue's termination on delivery: {what}"
        );
    }
}

struct Port {
    mode: Mode,
    tasks: Mutex<VecDeque<ScheduledTask>>,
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
                        Some(task) => {
                            let canceled = task.is_canceled();
                            task.run(canceled);
                        }
                        None if worker.is_done() => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    /// Whether only the caller holds the port and nothing is left to run.
    /// The tasks are looked at second: the last queue may have submitted one
    /// just before it went, and nothing can be submitted after that.
    fn is_done(self: &Arc<Self>) -> bool {
        Arc::strong_count(self) == 1 && lock(&self.tasks).is_empty()
    }

    /// Queues or runs `task`; gives it back if its queue was terminated,
    /// checked under the lock a terminate drains the port under.
    fn submit(&self, task: ScheduledTask) -> Result<(), ScheduledTask> {
        match self.mode {
            Mode::Immediate => {
                if task.is_canceled() {
                    return Err(task);
                }
                task.run(false);
                Ok(())
            }
            Mode::ThreadPool => POOL.submit(task),
            Mode::Manual | Mode::Serialized => {
                let mut tasks = lock(&self.tasks);
                if task.is_canceled() {
                    return Err(task);
                }
                tasks.push_back(task);
                drop(tasks);
                self.ready.notify_one();
                Ok(())
            }
        }
    }

    /// Takes out the queued tasks of the queue behind `accounting`.
    fn drain_for(&self, accounting: &Arc<Accounting>) -> Vec<ScheduledTask> {
        let mine = drain_tasks(&mut lock(&self.tasks), accounting);
        // Dispatches waiting on this queue end: nothing more will come.
        // (Those of other queues on the port see theirs is open and wait
        // on.) After the lock above, so none misses both flag and wake.
        self.ready.notify_all();
        mine
    }

    /// The next queued task, waiting up to `timeout_ms`; none once `ended`
    /// (checked whenever the port is woken) says no task will come.
    fn take(&self, timeout_ms: u32, ended: impl Fn() -> bool) -> Option<ScheduledTask> {
        let waiting = |t: &mut VecDeque<ScheduledTask>| t.is_empty() && !ended();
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
        if ended() {
            return None;
        }
        tasks.pop_front()
    }
}

/// The thread pool behind thread-pool ports: idle workers are reused, and a
/// new one starts whenever more tasks wait than workers idle, so a callback
/// that blocks on another never starves it. Workers stay for reuse.
struct Pool {
    /// Queued tasks and the number of idle workers.
    state: Mutex<(VecDeque<ScheduledTask>, usize)>,
    ready: Condvar,
}

static POOL: Pool = Pool {
    state: Mutex::new((VecDeque::new(), 0)),
    ready: Condvar::new(),
};

/// Pool workers started, for the timer's report.
static POOL_WORKERS: AtomicU64 = AtomicU64::new(0);

impl Pool {
    fn submit(&'static self, task: ScheduledTask) -> Result<(), ScheduledTask> {
        let mut state = lock(&self.state);
        if task.is_canceled() {
            return Err(task);
        }
        state.0.push_back(task);
        if state.0.len() > state.1 {
            POOL_WORKERS.fetch_add(1, Ordering::Relaxed);
            std::thread::spawn(move || self.work());
        } else {
            self.ready.notify_one();
        }
        Ok(())
    }

    fn drain_for(&self, accounting: &Arc<Accounting>) -> Vec<ScheduledTask> {
        drain_tasks(&mut lock(&self.state).0, accounting)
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
                let canceled = task.is_canceled();
                task.run(canceled);
            }
            state = lock(&self.state);
        }
    }
}

/// Waits out the delays of every queue's delayed callbacks on one thread,
/// and hands each callback that falls due to the thread pool, which
/// delivers it to its port as the thread that slept out its delay used to:
/// one thread for all delays instead of a thread started (and, under Wine,
/// attached to every title image, and detached again) per callback. The
/// timer runs no title code, so a callback that blocks holds up no other
/// callback's delay.
///
/// An entry holds its queue, so a callback still runs when the title closes
/// its last handle during the delay. The queue's `delayed` map stays what
/// decides whether the callback runs: a terminate cancels it there, without
/// the timer's lock, and the entry then finds nothing when it falls due.
struct Timer {
    /// Entries, and whether the thread runs.
    state: Mutex<(TimerEntries, bool)>,
    ready: Condvar,
}

/// Each delayed callback's queue and port, by deadline and callback id.
type TimerEntries = BTreeMap<(Instant, u64), (Arc<Queue>, u32)>;

static TIMER: Timer = Timer {
    state: Mutex::new((BTreeMap::new(), false)),
    ready: Condvar::new(),
};

/// Delayed callbacks submitted, for the timer's report.
static DELAYED: AtomicU64 = AtomicU64::new(0);

/// A delayed callback that fell due, on its way through the thread pool.
struct Due {
    queue: Arc<Queue>,
    port: u32,
    id: u64,
}

/// What the deliveries the timer hands to the pool are counted under: no
/// queue's, so no terminate drains or cancels them (the callback itself is
/// in its queue's `delayed` map until it is delivered).
fn timer_accounting() -> &'static Arc<Accounting> {
    static ACCOUNTING: LazyLock<Arc<Accounting>> = LazyLock::new(Accounting::new);
    &ACCOUNTING
}

/// Whether delayed callbacks wait on the shared timer thread
/// (`MACBOX_XTASKQUEUE_TIMER=0`: a thread of its own each, as before).
fn timer_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_XTASKQUEUE_TIMER").is_none_or(|v| v != "0"))
}

/// Delivers delayed callback `id` of `queue`, whose delay is over, unless
/// a terminate canceled it meanwhile.
fn deliver_delayed(queue: &Arc<Queue>, port: u32, id: u64) {
    let task = lock(&queue.delayed).remove(&id);
    if let Some(task) = task
        && let Err(task) = queue.deliver(port, task)
    {
        // Terminated as its delay ended.
        note_late("canceled");
        task.run(true);
    }
}

extern "system" fn deliver_due(context: *mut c_void, _: bool) {
    // SAFETY: boxed by `Timer::run` for this call alone.
    let Due { queue, port, id } = *unsafe { Box::from_raw(context.cast::<Due>()) };
    deliver_delayed(&queue, port, id);
}

impl Timer {
    /// Has callback `id` of `queue` delivered to `port` at `due`; false if
    /// the timer's thread could not start.
    fn after(&'static self, due: Instant, id: u64, queue: Arc<Queue>, port: u32) -> bool {
        let mut state = lock(&self.state);
        if !state.1 {
            let started = std::thread::Builder::new()
                .name("XTaskQueue timer".into())
                .spawn(move || self.run());
            if started.is_err() {
                return false;
            }
            state.1 = true;
        }
        let earliest = state.0.keys().next().is_none_or(|&(at, _)| due < at);
        state.0.insert((due, id), (queue, port));
        drop(state);
        if earliest {
            self.ready.notify_one();
        }
        true
    }

    fn run(&self) {
        let mut reported = Instant::now();
        let mut state = lock(&self.state);
        loop {
            // The time is read again after every wait: a wait can end late
            // or early, and an entry may have come in meanwhile.
            let now = Instant::now();
            let mut due = Vec::new();
            while let Some(entry) = state.0.first_entry() {
                if entry.key().0 > now {
                    break;
                }
                let ((_, id), (queue, port)) = entry.remove_entry();
                due.push(Due { queue, port, id });
            }
            if due.is_empty() {
                state = match state.0.keys().next() {
                    None => self.ready.wait(state).unwrap_or_else(|e| e.into_inner()),
                    Some(&(at, _)) => {
                        let waited = self.ready.wait_timeout(state, at - now);
                        waited.unwrap_or_else(|e| e.into_inner()).0
                    }
                };
                continue;
            }
            drop(state);
            for due in due {
                let context = Box::into_raw(Box::new(due)).cast::<c_void>();
                let work = timer_accounting()
                    .try_acquire()
                    .expect("the timer's accounting is never terminated");
                let task = ScheduledTask {
                    task: Task::new(context, deliver_due),
                    work,
                };
                if let Err(task) = POOL.submit(task) {
                    task.run(false);
                }
            }
            if reported.elapsed() >= Duration::from_secs(60) {
                reported = Instant::now();
                tracing::info!(
                    delayed = DELAYED.swap(0, Ordering::Relaxed),
                    pool_workers = POOL_WORKERS.load(Ordering::Relaxed),
                    "XTaskQueue: delayed callbacks in the last minute, pool workers started"
                );
            }
            state = lock(&self.state);
        }
    }
}

/// A queue handle is `Arc::into_raw` of this; duplicating and closing a
/// handle add and drop a reference.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Monitors>,
    /// A monitor's call ended.
    monitor_returned: Condvar,
    accounting: Arc<Accounting>,
    /// Delayed callbacks still waiting out their delay, in submission
    /// order: terminating the queue cancels them with the queued ones.
    delayed: Mutex<BTreeMap<u64, ScheduledTask>>,
}

#[derive(Default)]
struct Monitors {
    /// Token, context and callback.
    registered: Vec<(u64, usize, usize)>,
    /// Calls under way, by token and thread.
    running: Vec<(u64, std::thread::ThreadId)>,
}

/// Where a terminate found the queue's callbacks it canceled.
#[derive(Default)]
struct Canceled {
    tasks: Vec<ScheduledTask>,
    from_ports: usize,
    from_pool: usize,
    from_delays: usize,
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            monitor_returned: Condvar::new(),
            accounting: Accounting::new(),
            delayed: Mutex::default(),
        })
    }

    fn is_terminated(&self) -> bool {
        self.accounting.is_terminated()
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        static NEXT_DELAYED: AtomicU64 = AtomicU64::new(0);
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        let Some(work) = self.accounting.try_acquire() else {
            return E_ABORT;
        };
        let task = ScheduledTask { task, work };
        if delay_ms == 0 {
            return match self.deliver(port, task) {
                Ok(()) => S_OK,
                // Terminated meanwhile: refused, so the caller keeps it.
                Err(_) => {
                    note_late("refused");
                    E_ABORT
                }
            };
        }
        let id = NEXT_DELAYED.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        let due = now
            .checked_add(Duration::from_millis(delay_ms.into()))
            .unwrap_or(now + Duration::from_secs(u32::MAX.into()));
        {
            // Checked again under the lock termination drains: the callback
            // is either canceled with the others or refused.
            let mut delayed = lock(&self.delayed);
            if self.is_terminated() {
                drop(delayed);
                return E_ABORT;
            }
            delayed.insert(id, task);
        }
        DELAYED.fetch_add(1, Ordering::Relaxed);
        if !timer_on() || !TIMER.after(due, id, self.clone(), port) {
            let queue = self.clone();
            std::thread::spawn(move || {
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
                deliver_delayed(&queue, port, id);
            });
        }
        S_OK
    }

    /// Hands `task` to its port; gives it back if the queue was terminated.
    fn deliver(self: &Arc<Self>, port: u32, task: ScheduledTask) -> Result<(), ScheduledTask> {
        self.ports[port as usize].submit(task)?;
        // Copied out: a monitor may unregister itself. One unregistered since
        // does not run, and `XTaskQueueUnregisterMonitor` waits for one that
        // runs: the title may free its context after that.
        let monitors = lock(&self.monitors).registered.clone();
        let me = std::thread::current().id();
        for monitor in monitors {
            let (token, context, callback) = monitor;
            {
                let mut monitors = lock(&self.monitors);
                if !monitors.registered.contains(&monitor) {
                    continue;
                }
                monitors.running.push((token, me));
            }
            // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
            let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
            callback(context as *mut c_void, Arc::as_ptr(self), port);
            let mut monitors = lock(&self.monitors);
            if let Some(i) = monitors.running.iter().position(|&r| r == (token, me)) {
                monitors.running.swap_remove(i);
            }
            self.monitor_returned.notify_all();
        }
        Ok(())
    }

    /// Takes out this queue's callbacks not yet running: queued on its
    /// ports (not those of a queue it shares them with), in the thread
    /// pool, or waiting out a delay.
    fn drain_pending(&self) -> Canceled {
        let mut canceled = Canceled::default();
        let mut uses_pool = false;
        for port in &self.ports {
            uses_pool |= port.mode == Mode::ThreadPool;
            canceled.tasks.extend(port.drain_for(&self.accounting));
        }
        canceled.from_ports = canceled.tasks.len();
        if uses_pool {
            canceled.tasks.extend(POOL.drain_for(&self.accounting));
        }
        canceled.from_pool = canceled.tasks.len() - canceled.from_ports;
        let delayed = std::mem::take(&mut *lock(&self.delayed));
        canceled.from_delays = delayed.len();
        canceled.tasks.extend(delayed.into_values());
        canceled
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
    if port.mode != Mode::Manual || queue.is_terminated() {
        return false;
    }
    match port.take(timeout_ms, || queue.is_terminated()) {
        Some(task) => {
            let canceled = task.is_canceled();
            task.run(canceled);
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

/// Cancels the queue's callbacks not yet running (they run with
/// `canceled`), refuses new ones, and calls `callback` once every callback
/// of the queue has returned. Callbacks of a queue it shares ports with are
/// left alone.
///
/// With `wait`, returns once the queue's callbacks have returned and
/// `callback` (after any given by an earlier terminate) has run; the
/// canceled callbacks run on the calling thread. Without, returns at once:
/// the canceled callbacks and `callback` run on threads of ours.
///
/// The GDK says not to wait from a thread running the queue's callbacks.
/// If a callback of the queue does, the call cannot wait for that callback
/// (it ends only after the call returns), nor for those other such calls
/// are inside: it waits for the queue's other callbacks, then returns, and
/// `callback` runs at the end of termination, as without waiting. Called
/// from inside the queue's own termination callback, when every callback
/// has already returned, it runs `callback` before returning.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    let started = std::time::Instant::now();
    let mut callback = callback.map(|callback| TermCallback {
        context: context as usize,
        callback,
    });
    let accounting = queue.accounting.clone();
    {
        let mut state = lock(&accounting.state);
        state.terminated = true;
        accounting.terminated.store(true, Ordering::Release);
        if !wait && let Some(callback) = callback.take() {
            state.pending_callbacks.push(callback);
        }
        accounting.changed.notify_all();
    }
    let canceled = queue.drain_pending();
    let counts = (
        canceled.from_ports,
        canceled.from_pool,
        canceled.from_delays,
    );
    // Callbacks of the queue running now, not counting those just canceled.
    let in_flight = lock(&accounting.state)
        .outstanding
        .saturating_sub(canceled.tasks.len());
    let report = |own: usize| {
        let (ports, pool, delays) = counts;
        let waited_ms = started.elapsed().as_millis() as u64;
        if ports + pool + delays + in_flight > 0 {
            tracing::info!(
                wait,
                own,
                ports,
                pool,
                delays,
                in_flight,
                waited_ms,
                "XTaskQueue: terminated with callbacks canceled or under way"
            );
        } else {
            tracing::debug!(wait, waited_ms, "XTaskQueue: terminated");
        }
    };
    if !wait {
        if !canceled.tasks.is_empty() {
            let tasks = canceled.tasks;
            std::thread::spawn(move || {
                for task in tasks {
                    task.run(true);
                }
            });
        }
        accounting.dispatch_callbacks();
        report(0);
        return S_OK;
    }
    for task in canceled.tasks {
        task.run(true);
    }
    accounting.dispatch_callbacks();
    if Running::depth(&accounting, true) > 0 {
        // Inside the queue's own termination callback: every callback of
        // the queue has returned and none can come, but this one is
        // running, so waiting for the callbacks would never end.
        if let Some(callback) = callback {
            lock(&accounting.state).running_callbacks += 1;
            let guard = CallbackGuard(accounting.clone());
            let running = Running::enter(&accounting, true);
            callback.run();
            drop(running);
            drop(guard);
        }
        report(0);
        return S_OK;
    }
    // Inside a callback of this queue, that callback (and any it runs
    // within) stays outstanding until this returns, so it is not waited
    // for; nor are those other threads' such calls are inside. `callback`
    // waits for them all, as without waiting.
    let own = Running::depth(&accounting, false);
    let mut state = lock(&accounting.state);
    if own > 0 {
        state.held_by_waiters += own;
        accounting.changed.notify_all();
        let mut state = accounting
            .changed
            .wait_while(state, |s| s.outstanding > s.held_by_waiters)
            .unwrap_or_else(|e| e.into_inner());
        state.held_by_waiters -= own;
        if let Some(callback) = callback {
            state.pending_callbacks.push(callback);
        }
        drop(state);
        report(own);
        return S_OK;
    }
    let mut state = accounting
        .changed
        .wait_while(state, |s| {
            s.outstanding > 0 || s.running_callbacks > 0 || !s.pending_callbacks.is_empty()
        })
        .unwrap_or_else(|e| e.into_inner());
    let callback = callback.map(|callback| {
        state.running_callbacks += 1;
        (callback, CallbackGuard(accounting.clone()))
    });
    drop(state);
    if let Some((callback, guard)) = callback {
        let running = Running::enter(&accounting, true);
        callback.run();
        drop(running);
        drop(guard);
    }
    report(0);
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
    lock(&queue.monitors)
        .registered
        .push((id, context as usize, callback as usize));
    // SAFETY: checked non-null.
    unsafe { token.write(id) };
    S_OK
}

/// Returns once no call of the monitor is under way, so the title may free
/// its context; at once from inside such a call, which cannot wait for itself.
pub fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(queue) = queue(handle) {
        let me = std::thread::current().id();
        let mut monitors = lock(&queue.monitors);
        monitors.registered.retain(|m| m.0 != token);
        if !monitors.running.contains(&(token, me)) {
            drop(
                queue
                    .monitor_returned
                    .wait_while(monitors, |m| m.running.iter().any(|r| r.0 == token)),
            );
        }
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

/// Asks the provider to cancel, and no more, as the public runtime does: the
/// provider completes the call (with `E_ABORT`, say) when it is done with
/// the block and its context. Completed here, the title could free both
/// under work still running. A provider that cannot cancel (`XAsyncRun`'s)
/// lets the call finish as usual. A completed call is left alone.
pub fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(call) = call(block) {
        // A completion that claimed the call may still be running its
        // cleanup, with the status not yet published: leave it alone too.
        if call.claimed.load(Ordering::Acquire) {
            return;
        }
        call.run(OP_CANCEL, block, 0, std::ptr::null_mut());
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
        // The call this operation is for, found by its context: no other
        // call can have this address while someone holds the state.
        let own = || call(data.block).filter(|call| call.context == pending as usize);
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
                let call = own();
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
            // At once, though the work goes on: it uses nothing of the
            // title's, and its thread holds the state itself.
            OP_CANCEL => {
                if let Some(call) = own() {
                    complete_call(&call, data.block, E_ABORT, 0);
                }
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

    /// The next call's provider: it ends only when canceled, and notes being
    /// asked to work.
    extern "system" fn next_call(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; its context is
        // the test's `Reuse`.
        let reuse = unsafe { &*(*data).context.cast::<Reuse>() };
        if op == OP_DO_WORK {
            reuse.next_worked.store(true, Ordering::SeqCst);
            return E_PENDING;
        }
        if op == OP_CANCEL {
            // SAFETY: as above.
            XAsyncComplete(unsafe { (*data).block }, E_ABORT, 0);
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

    /// A provider that completes its call on cancel while its `DoWork` runs
    /// on another thread: the call ends at once, but its cleanup (which
    /// frees the provider's context) waits for `DoWork` to return.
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
                // SAFETY: the runtime passes valid provider data.
                OP_CANCEL => XAsyncComplete(unsafe { (*data).block }, E_ABORT, 0),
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

    /// A provider with a thread of its own, told of a cancel, ends the call
    /// when that thread is done: until then nothing is cleaned up and the
    /// block stays taken, so the late completion cannot end another call.
    #[test]
    fn a_canceled_call_stays_until_its_provider_ends_it() {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            let ops = Ops::of(data);
            match op {
                OP_BEGIN => ops.working.store(true, Ordering::SeqCst),
                OP_CANCEL => drop(ops.works.fetch_add(1, Ordering::SeqCst)),
                OP_CLEANUP => ops.cleanup(data, false),
                _ => {}
            }
            S_OK
        }
        let (ops, context) = Ops::leaked();
        let mut b = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let block: *mut AsyncBlock = &mut b;
        assert_eq!(begin(block, context, provider), S_OK);
        XAsyncCancel(block);
        assert_eq!(ops.works.load(Ordering::SeqCst), 1, "told of the cancel");
        assert_eq!(ops.cleanups.load(Ordering::SeqCst), 0, "cleaned up under the provider's thread");
        assert_eq!(XAsyncGetStatus(block, false), E_PENDING);
        assert_eq!(begin(block, context, provider), E_INVALIDARG, "still in flight");
        // The provider's thread is done.
        let address = block as usize;
        std::thread::spawn(move || {
            ops.working.store(false, Ordering::SeqCst);
            XAsyncComplete(address as *mut AsyncBlock, E_ABORT, 0);
        });
        assert_eq!(XAsyncGetStatus(block, true), E_ABORT);
        assert_eq!(ops.cleanups.load(Ordering::SeqCst), 1);
        assert_eq!(ops.early.load(Ordering::SeqCst), 0);
    }

    /// `XAsyncRun` work cannot be canceled: the completion routine, where a
    /// title may free the block, runs only when the work has returned.
    #[test]
    fn canceled_run_work_finishes_before_the_completion_routine() {
        use std::sync::mpsc::{Receiver, Sender, channel};
        static GATE: Mutex<Option<(Sender<()>, Receiver<()>)>> = Mutex::new(None);
        static WORKING: AtomicBool = AtomicBool::new(false);
        /// 1: ran after the work, 2: ran under it.
        static ROUTINE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn work(_: *mut AsyncBlock) -> HRESULT {
            WORKING.store(true, Ordering::SeqCst);
            let (entered, go) = lock(&GATE).take().unwrap();
            let _ = entered.send(());
            let _ = go.recv_timeout(Duration::from_secs(10));
            WORKING.store(false, Ordering::SeqCst);
            S_OK
        }
        extern "system" fn routine(_: *mut AsyncBlock) {
            ROUTINE.store(1 + u32::from(WORKING.load(Ordering::SeqCst)), Ordering::SeqCst);
        }
        let (entered, entered_rx) = channel();
        let (go, go_rx) = channel();
        *lock(&GATE) = Some((entered, go_rx));
        let mut q = std::ptr::null();
        // Completion routines run where the call completes.
        assert_eq!(XTaskQueueCreate(1, 3, &mut q), S_OK);
        let mut b = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: Some(routine),
            internal: [0; 4],
        };
        let block: *mut AsyncBlock = &mut b;
        assert_eq!(XAsyncRun(block, Some(work)), S_OK);
        entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        XAsyncCancel(block);
        assert_eq!(ROUTINE.load(Ordering::SeqCst), 0, "ran under the work");
        assert_eq!(XAsyncGetStatus(block, false), E_PENDING);
        go.send(()).unwrap();
        assert!(eventually(|| ROUTINE.load(Ordering::SeqCst) == 1));
        assert_eq!(XAsyncGetStatus(block, true), S_OK);
        XTaskQueueCloseHandle(q);
    }

    /// Nor does a cancel leave our finished calls pending or change them.
    #[test]
    fn a_canceled_finished_call_keeps_its_result() {
        for hr in [S_OK, E_FAIL] {
            let mut b = AsyncBlock {
                queue: std::ptr::null(),
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 4],
            };
            assert_eq!(finished(&mut b, std::ptr::null(), hr), S_OK);
            XAsyncCancel(&mut b);
            assert_eq!(XAsyncGetStatus(&mut b, false), hr);
        }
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
                OP_CANCEL => XAsyncComplete(data.block, E_ABORT, 0),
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

/// `XTaskQueueTerminate`: what it waits for, what it cancels, and where
/// its callbacks run. Every wait has a timeout, so a regression fails
/// instead of hanging.
#[cfg(test)]
mod terminate_tests {
    use super::*;
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::time::Instant;

    const LONG: Duration = Duration::from_secs(5);
    const SHORT: Duration = Duration::from_millis(100);

    /// A test's own counts, passed as the callbacks' context.
    #[derive(Default)]
    struct Counts {
        ran: AtomicUsize,
        terminated: AtomicUsize,
    }

    extern "system" fn terminated(context: *mut c_void) {
        // SAFETY: the test's `Counts`, alive for the test.
        let counts = unsafe { &*context.cast::<Counts>() };
        counts.terminated.fetch_add(1, Ordering::SeqCst);
    }

    fn ctx<T>(value: &T) -> *mut c_void {
        std::ptr::from_ref(value).cast_mut().cast()
    }

    fn leaked_counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    fn manual_queue() -> *const Queue {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        q
    }

    /// Waits up to 5 s for `flag`.
    fn spin_until(flag: &AtomicBool) {
        let deadline = Instant::now() + LONG;
        while !flag.load(Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "never set");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Waits up to 5 s for `count` to reach `n`, then checks it stays.
    fn eventually(count: &AtomicUsize, n: usize, what: &str) {
        let deadline = Instant::now() + LONG;
        while count.load(Ordering::SeqCst) < n {
            assert!(Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(count.load(Ordering::SeqCst), n, "{what}: once each");
    }

    /// Dispatches one task of `queue`'s work port on a thread of its own:
    /// the receiver gets `XTaskQueueDispatch`'s result.
    fn dispatch_on_a_thread(queue: *const Queue) -> Receiver<bool> {
        let (done, result) = channel();
        let at = queue as usize;
        std::thread::spawn(move || {
            let _ = done.send(XTaskQueueDispatch(at as *const Queue, WORK, 0));
        });
        result
    }

    /// Terminates `queue` on a thread of its own: the receiver gets the
    /// result once the call returns.
    fn terminate_on_a_thread(
        queue: *const Queue,
        context: *mut c_void,
        callback: TerminatedCallback,
    ) -> Receiver<HRESULT> {
        let (done, result) = channel();
        let (queue, context) = (queue as usize, context as usize);
        std::thread::spawn(move || {
            let hr = XTaskQueueTerminate(
                queue as *const Queue,
                true,
                context as *mut c_void,
                Some(callback),
            );
            let _ = done.send(hr);
        });
        result
    }

    /// A callback that says it started, then waits to be let go, and the
    /// events of a test.
    struct Gate {
        entered: Mutex<Option<Sender<()>>>,
        release: Mutex<Option<Receiver<()>>>,
        events: Mutex<Vec<&'static str>>,
    }

    impl Gate {
        fn new() -> (Arc<Gate>, Receiver<()>, Sender<()>) {
            let (entered, entered_rx) = channel();
            let (release_tx, release) = channel();
            let gate = Arc::new(Gate {
                entered: Mutex::new(Some(entered)),
                release: Mutex::new(Some(release)),
                events: Mutex::default(),
            });
            (gate, entered_rx, release_tx)
        }

        fn events(&self) -> Vec<&'static str> {
            lock(&self.events).clone()
        }
    }

    extern "system" fn gated(context: *mut c_void, canceled: bool) {
        // SAFETY: the test's `Gate`, alive for the test.
        let gate = unsafe { &*context.cast::<Gate>() };
        assert!(!canceled, "started after the terminate");
        if let Some(entered) = lock(&gate.entered).take() {
            let _ = entered.send(());
        }
        if let Some(release) = lock(&gate.release).take() {
            let _ = release.recv();
        }
        lock(&gate.events).push("in flight done");
    }

    extern "system" fn queued(context: *mut c_void, canceled: bool) {
        // SAFETY: as in `gated`.
        let gate = unsafe { &*context.cast::<Gate>() };
        lock(&gate.events).push(if canceled {
            "queued canceled"
        } else {
            "queued ran"
        });
    }

    extern "system" fn gate_terminated(context: *mut c_void) {
        // SAFETY: as in `gated`.
        let gate = unsafe { &*context.cast::<Gate>() };
        lock(&gate.events).push("terminated");
    }

    /// A waiting terminate returns only once a callback already running on
    /// a manual or immediate port has returned, and only then runs the
    /// termination callback.
    #[test]
    fn a_waiting_terminate_waits_for_manual_and_immediate_callbacks_under_way() {
        for mode in [0, 3] {
            let mut q = std::ptr::null();
            assert_eq!(XTaskQueueCreate(mode, 0, &mut q), S_OK);
            let (gate, entered, release) = Gate::new();
            let (at, context) = (q as usize, Arc::as_ptr(&gate) as usize);
            let runner = std::thread::spawn(move || {
                let q = at as *const Queue;
                if mode == 0 {
                    assert_eq!(
                        XTaskQueueSubmitDelayedCallback(
                            q,
                            WORK,
                            0,
                            context as *mut c_void,
                            Some(gated)
                        ),
                        S_OK
                    );
                    assert!(XTaskQueueDispatch(q, WORK, INFINITE));
                } else {
                    // An immediate port runs it inside the submit.
                    assert_eq!(
                        XTaskQueueSubmitDelayedCallback(
                            q,
                            WORK,
                            0,
                            context as *mut c_void,
                            Some(gated)
                        ),
                        S_OK
                    );
                }
            });
            entered.recv_timeout(LONG).unwrap();
            let done = terminate_on_a_thread(q, ctx(&*gate), gate_terminated);
            assert!(
                done.recv_timeout(SHORT).is_err(),
                "mode {mode}: returned while a callback ran"
            );
            assert!(
                gate.events().is_empty(),
                "mode {mode}: terminated while a callback ran"
            );
            release.send(()).unwrap();
            assert_eq!(done.recv_timeout(LONG).unwrap(), S_OK);
            runner.join().unwrap();
            assert_eq!(gate.events(), ["in flight done", "terminated"]);
            XTaskQueueCloseHandle(q);
        }
    }

    /// The same for thread-pool and serialized ports, with a callback queued
    /// behind the running one (serialized) or waiting out a delay (pool):
    /// canceled, and the termination callback last.
    #[test]
    fn a_waiting_terminate_waits_for_pool_and_serialized_callbacks_under_way() {
        for mode in [1, 2] {
            let mut q = std::ptr::null();
            assert_eq!(XTaskQueueCreate(mode, mode, &mut q), S_OK);
            let (gate, entered, release) = Gate::new();
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, WORK, 0, ctx(&*gate), Some(gated)),
                S_OK
            );
            entered.recv_timeout(LONG).unwrap();
            let (port, delay) = if mode == 2 {
                (WORK, 0)
            } else {
                (COMPLETION, 5000)
            };
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, port, delay, ctx(&*gate), Some(queued)),
                S_OK
            );
            let done = terminate_on_a_thread(q, ctx(&*gate), gate_terminated);
            assert!(
                done.recv_timeout(SHORT).is_err(),
                "mode {mode}: returned while a callback ran"
            );
            release.send(()).unwrap();
            assert_eq!(done.recv_timeout(LONG).unwrap(), S_OK);
            let events = gate.events();
            assert_eq!(events.len(), 3, "mode {mode}: {events:?}");
            assert!(
                events.contains(&"queued canceled"),
                "mode {mode}: {events:?}"
            );
            assert!(
                events.contains(&"in flight done"),
                "mode {mode}: {events:?}"
            );
            assert_eq!(
                events.last(),
                Some(&"terminated"),
                "mode {mode}: {events:?}"
            );
            XTaskQueueCloseHandle(q);
        }
    }

    /// Without waiting, terminate returns at once and the termination
    /// callback runs on another thread, after the callbacks under way.
    #[test]
    fn a_terminate_without_wait_returns_at_once_and_calls_back_later() {
        struct Blocking {
            allow: Mutex<Option<Receiver<()>>>,
            done: Mutex<Option<Sender<std::thread::ThreadId>>>,
        }
        extern "system" fn blocking(context: *mut c_void) {
            // SAFETY: the test's `Blocking`, alive until `done` is received.
            let ctx = unsafe { &*context.cast::<Blocking>() };
            if let Some(allow) = lock(&ctx.allow).take() {
                let _ = allow.recv();
            }
            if let Some(done) = lock(&ctx.done).take() {
                let _ = done.send(std::thread::current().id());
            }
        }
        // Nothing under way: the callback still does not run inline (it
        // would block this thread before `allow` is sent).
        let q = manual_queue();
        let (allow_tx, allow) = channel();
        let (done, done_rx) = channel();
        let blocker = Blocking {
            allow: Mutex::new(Some(allow)),
            done: Mutex::new(Some(done)),
        };
        assert_eq!(
            XTaskQueueTerminate(q, false, ctx(&blocker), Some(blocking)),
            S_OK
        );
        allow_tx.send(()).unwrap();
        assert_ne!(
            done_rx.recv_timeout(LONG).unwrap(),
            std::thread::current().id()
        );
        XTaskQueueCloseHandle(q);

        // A callback under way: the termination callback waits for it.
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let (gate, entered, release) = Gate::new();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, ctx(&*gate), Some(gated)),
            S_OK
        );
        entered.recv_timeout(LONG).unwrap();
        assert_eq!(
            XTaskQueueTerminate(q, false, ctx(&*gate), Some(gate_terminated)),
            S_OK
        );
        std::thread::sleep(SHORT);
        assert!(gate.events().is_empty(), "terminated while a callback ran");
        release.send(()).unwrap();
        let deadline = Instant::now() + LONG;
        while gate.events().len() < 2 {
            assert!(Instant::now() < deadline, "never terminated");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(gate.events(), ["in flight done", "terminated"]);
        XTaskQueueCloseHandle(q);
    }

    #[derive(Default)]
    struct Record(Mutex<Vec<(&'static str, bool)>>);

    extern "system" fn base_callback(context: *mut c_void, canceled: bool) {
        // SAFETY: the test's `Record`, alive for the test.
        lock(&unsafe { &*context.cast::<Record>() }.0).push(("base", canceled));
    }

    extern "system" fn composite_callback(context: *mut c_void, canceled: bool) {
        // SAFETY: as above.
        lock(&unsafe { &*context.cast::<Record>() }.0).push(("composite", canceled));
    }

    /// Terminating a queue that shares its ports with another cancels its
    /// own callbacks only: the other queue's stay queued and run as usual.
    #[test]
    fn terminating_a_composite_queue_leaves_the_other_queues_callbacks() {
        let base = manual_queue();
        let (mut work, mut completion) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueGetPort(base, WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueGetPort(base, COMPLETION, &mut completion), S_OK);
        let mut composite = std::ptr::null();
        assert_eq!(
            XTaskQueueCreateComposite(work, completion, &mut composite),
            S_OK
        );
        let record = Record::default();
        let r = ctx(&record);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(base, WORK, 0, r, Some(base_callback)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(composite, WORK, 0, r, Some(composite_callback)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(base, WORK, 0, r, Some(base_callback)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(composite, COMPLETION, 0, r, Some(composite_callback)),
            S_OK
        );
        assert_eq!(
            XTaskQueueTerminate(composite, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(*lock(&record.0), [("composite", true), ("composite", true)]);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(composite, WORK, 0, r, Some(composite_callback)),
            E_ABORT
        );
        assert!(!XTaskQueueDispatch(composite, WORK, 0));
        assert!(XTaskQueueDispatch(base, WORK, 0));
        assert!(XTaskQueueDispatch(base, WORK, 0));
        assert!(!XTaskQueueDispatch(base, WORK, 0));
        assert_eq!(
            *lock(&record.0),
            [
                ("composite", true),
                ("composite", true),
                ("base", false),
                ("base", false)
            ]
        );
        XTaskQueueCloseHandle(composite);
        XTaskQueueCloseHandle(base);
    }

    /// The same on a serialized port busy with the other queue's callback:
    /// the terminate does not wait for that callback.
    #[test]
    fn terminating_a_composite_queue_does_not_wait_for_the_other_queues_callbacks() {
        let mut base = std::ptr::null();
        assert_eq!(XTaskQueueCreate(2, 2, &mut base), S_OK);
        let (mut work, mut completion) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueGetPort(base, WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueGetPort(base, COMPLETION, &mut completion), S_OK);
        let mut composite = std::ptr::null();
        assert_eq!(
            XTaskQueueCreateComposite(work, completion, &mut composite),
            S_OK
        );
        let (gate, entered, release) = Gate::new();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(base, WORK, 0, ctx(&*gate), Some(gated)),
            S_OK
        );
        entered.recv_timeout(LONG).unwrap();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(composite, WORK, 0, ctx(&*gate), Some(queued)),
            S_OK
        );
        let record = Record::default();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(base, WORK, 0, ctx(&record), Some(base_callback)),
            S_OK
        );
        assert_eq!(
            XTaskQueueTerminate(composite, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(gate.events(), ["queued canceled"]);
        release.send(()).unwrap();
        let deadline = Instant::now() + LONG;
        while lock(&record.0).is_empty() {
            assert!(
                Instant::now() < deadline,
                "the other queue's callback never ran"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(gate.events(), ["queued canceled", "in flight done"]);
        assert_eq!(*lock(&record.0), [("base", false)]);
        XTaskQueueCloseHandle(composite);
        XTaskQueueCloseHandle(base);
    }

    /// An async call on one queue of two sharing ports keeps its work when
    /// the other is terminated: it runs and succeeds, not `E_ABORT`.
    #[test]
    fn an_async_call_survives_terminating_the_queue_it_shares_ports_with() {
        extern "system" fn work(_: *mut AsyncBlock) -> HRESULT {
            S_OK
        }
        let base = manual_queue();
        let (mut work_port, mut completion) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueGetPort(base, WORK, &mut work_port), S_OK);
        assert_eq!(XTaskQueueGetPort(base, COMPLETION, &mut completion), S_OK);
        let mut composite = std::ptr::null();
        assert_eq!(
            XTaskQueueCreateComposite(work_port, completion, &mut composite),
            S_OK
        );
        let mut block = AsyncBlock {
            queue: base,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(XAsyncRun(&mut block, Some(work)), S_OK);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        assert_eq!(
            XTaskQueueTerminate(composite, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(
            XAsyncGetStatus(&mut block, false),
            E_PENDING,
            "canceled with the other queue"
        );
        assert!(XTaskQueueDispatch(base, WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        XTaskQueueCloseHandle(composite);
        XTaskQueueCloseHandle(base);
    }

    extern "system" fn nothing(_: *mut c_void, _: bool) {}

    /// Unregistering a monitor waits for a call of it on another thread, and
    /// one whose turn had not come is not called any more: the title may free
    /// either's context as soon as the call returns.
    #[test]
    fn an_unregistered_monitor_is_not_called() {
        extern "system" fn held(context: *mut c_void, _: *const Queue, _: u32) {
            gated(context, false);
        }
        extern "system" fn counted(context: *mut c_void, _: *const Queue, _: u32) {
            // SAFETY: the test's `Counts`, alive for the test.
            let counts = unsafe { &*context.cast::<Counts>() };
            counts.ran.fetch_add(1, Ordering::SeqCst);
        }
        let q = manual_queue();
        let (gate, entered, release) = Gate::new();
        let counts = Counts::default();
        let (mut first, mut second) = (0, 0);
        assert_eq!(XTaskQueueRegisterMonitor(q, ctx(&*gate), Some(held), &mut first), S_OK);
        assert_eq!(XTaskQueueRegisterMonitor(q, ctx(&counts), Some(counted), &mut second), S_OK);
        let at = q as usize;
        let submit = std::thread::spawn(move || {
            let q = at as *const Queue;
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, std::ptr::null_mut(), Some(nothing))
        });
        entered.recv_timeout(LONG).unwrap();
        // Its turn comes after the one held now.
        XTaskQueueUnregisterMonitor(q, second);
        let (done, returned) = channel();
        std::thread::spawn(move || {
            XTaskQueueUnregisterMonitor(at as *const Queue, first);
            let _ = done.send(());
        });
        assert!(returned.recv_timeout(SHORT).is_err(), "returned under the monitor's call");
        release.send(()).unwrap();
        returned.recv_timeout(LONG).unwrap();
        assert_eq!(gate.events(), ["in flight done"]);
        assert_eq!(submit.join().unwrap(), S_OK);
        assert_eq!(counts.ran.load(Ordering::SeqCst), 0, "called after it was unregistered");
        XTaskQueueCloseHandle(q);
    }

    /// A monitor may unregister itself from inside its call.
    #[test]
    fn a_monitor_may_unregister_itself() {
        extern "system" fn once(context: *mut c_void, queue: *const Queue, _: u32) {
            // SAFETY: the test's token and count, alive for the test.
            let (token, calls) = unsafe { &*context.cast::<(AtomicU64, AtomicU64)>() };
            calls.fetch_add(1, Ordering::SeqCst);
            XTaskQueueUnregisterMonitor(queue, token.load(Ordering::SeqCst));
        }
        let q = manual_queue();
        let seen = (AtomicU64::new(0), AtomicU64::new(0));
        let mut token = 0;
        assert_eq!(XTaskQueueRegisterMonitor(q, ctx(&seen), Some(once), &mut token), S_OK);
        seen.0.store(token, Ordering::SeqCst);
        for _ in 0..2 {
            let hr = XTaskQueueSubmitDelayedCallback(q, WORK, 0, std::ptr::null_mut(), Some(nothing));
            assert_eq!(hr, S_OK);
        }
        assert_eq!(seen.1.load(Ordering::SeqCst), 1);
        XTaskQueueCloseHandle(q);
    }

    /// A callback queued just before the last queue on a port went is still
    /// there to run, so a serialized port's worker does not end yet.
    #[test]
    fn a_port_with_a_callback_left_is_not_done() {
        // Manual, so no worker takes the callback or holds the port.
        let port = Port::new(Mode::Manual);
        let q = Queue::new([port.clone(), port.clone()]);
        assert_eq!(q.submit(WORK, 0, Task::new(std::ptr::null_mut(), nothing)), S_OK);
        assert!(!port.is_done(), "a queue still uses it");
        drop(q);
        assert!(!port.is_done(), "the callback would be lost");
        port.take(0, || false).unwrap().run(false);
        assert!(port.is_done());
    }

    /// Queued callbacks hold the queue's accounting, not the queue: closing
    /// the last handle frees the queue and its ports at once.
    #[test]
    fn closing_the_last_handle_with_callbacks_queued_frees_the_queue() {
        let q = Queue::new([Port::new(Mode::Manual), Port::new(Mode::Manual)]);
        let (queue, port, accounting) = (
            Arc::downgrade(&q),
            Arc::downgrade(&q.ports[0]),
            Arc::downgrade(&q.accounting),
        );
        let handle = Arc::into_raw(q);
        for _ in 0..2 {
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(
                    handle,
                    WORK,
                    0,
                    std::ptr::null_mut(),
                    Some(nothing)
                ),
                S_OK
            );
        }
        XTaskQueueCloseHandle(handle);
        assert!(
            queue.upgrade().is_none() && port.upgrade().is_none() && accounting.upgrade().is_none()
        );

        // A serialized port's worker holds a running callback (and the one
        // queued behind it) past the close; the queue itself goes at once.
        let q = Queue::new([Port::new(Mode::Serialized), Port::new(Mode::Manual)]);
        let (queue, accounting) = (Arc::downgrade(&q), Arc::downgrade(&q.accounting));
        let handle = Arc::into_raw(q);
        let (gate, entered, release) = Gate::new();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(handle, WORK, 0, ctx(&*gate), Some(gated)),
            S_OK
        );
        entered.recv_timeout(LONG).unwrap();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(handle, WORK, 0, ctx(&*gate), Some(queued)),
            S_OK
        );
        XTaskQueueCloseHandle(handle);
        assert!(queue.upgrade().is_none());
        release.send(()).unwrap();
        let deadline = Instant::now() + LONG;
        while accounting.upgrade().is_some() {
            assert!(
                Instant::now() < deadline,
                "the accounting outlived its callbacks"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(gate.events(), ["in flight done", "queued ran"]);
    }

    /// A terminate without waiting, then the last handle closed while a
    /// callback runs: the termination callback still runs once it returns,
    /// and then everything is freed.
    #[test]
    fn a_terminate_without_wait_then_close_still_calls_back() {
        let q = Queue::new([Port::new(Mode::ThreadPool), Port::new(Mode::ThreadPool)]);
        let (queue, accounting) = (Arc::downgrade(&q), Arc::downgrade(&q.accounting));
        let handle = Arc::into_raw(q);
        let (gate, entered, release) = Gate::new();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(handle, WORK, 0, ctx(&*gate), Some(gated)),
            S_OK
        );
        entered.recv_timeout(LONG).unwrap();
        assert_eq!(
            XTaskQueueTerminate(handle, false, ctx(&*gate), Some(gate_terminated)),
            S_OK
        );
        XTaskQueueCloseHandle(handle);
        assert!(queue.upgrade().is_none());
        release.send(()).unwrap();
        let deadline = Instant::now() + LONG;
        while accounting.upgrade().is_some() {
            assert!(
                Instant::now() < deadline,
                "the accounting outlived its callbacks"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(gate.events(), ["in flight done", "terminated"]);
    }

    /// A callback taken out of the delay map just before a terminate is
    /// refused on delivery and runs canceled, once; the termination
    /// callback waits for it.
    #[test]
    fn a_delayed_callback_due_as_the_queue_terminates_runs_canceled_once() {
        let q = Queue::new([Port::new(Mode::Manual), Port::new(Mode::Manual)]);
        let handle = Arc::into_raw(q.clone());
        let (gate, _, _) = Gate::new();
        // What the delay thread holds once its delay is over.
        let work = q.accounting.try_acquire().unwrap();
        let late = ScheduledTask {
            task: Task::new(ctx(&*gate), queued),
            work,
        };
        assert_eq!(
            XTaskQueueTerminate(handle, false, ctx(&*gate), Some(gate_terminated)),
            S_OK
        );
        std::thread::sleep(SHORT);
        assert!(
            gate.events().is_empty(),
            "terminated before the late callback ran"
        );
        let Err(late) = q.deliver(WORK, late) else {
            panic!("delivered to a terminated queue");
        };
        late.run(true);
        let deadline = Instant::now() + LONG;
        while gate.events().len() < 2 {
            assert!(Instant::now() < deadline, "never terminated");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(gate.events(), ["queued canceled", "terminated"]);
        assert!(!XTaskQueueDispatch(handle, WORK, 0));
        XTaskQueueCloseHandle(handle);
    }

    /// A waiting terminate from inside the queue's own termination callback
    /// returns, having run its callback.
    #[test]
    fn a_waiting_terminate_from_the_termination_callback_returns() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        static NESTED_RAN_FIRST: AtomicBool = AtomicBool::new(false);
        extern "system" fn first(context: *mut c_void) {
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueTerminate(queue, true, context, Some(terminated)),
                S_OK
            );
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            NESTED_RAN_FIRST.store(
                counts.terminated.load(Ordering::SeqCst) == 1,
                Ordering::SeqCst,
            );
            counts.ran.fetch_add(1, Ordering::SeqCst);
        }
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        assert_eq!(
            XTaskQueueTerminate(queue, false, ctx(counts), Some(first)),
            S_OK
        );
        eventually(&counts.ran, 1, "the termination callback never returned");
        assert!(
            NESTED_RAN_FIRST.load(Ordering::SeqCst),
            "the nested callback had not run"
        );
        assert_eq!(counts.terminated.load(Ordering::SeqCst), 1);
        // The same, waiting: the outer call runs the callback on its thread.
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        let done = terminate_on_a_thread(queue, ctx(counts), first);
        assert_eq!(
            done.recv_timeout(LONG)
                .expect("the nested terminate waited for itself"),
            S_OK
        );
        assert_eq!(
            (
                counts.ran.load(Ordering::SeqCst),
                counts.terminated.load(Ordering::SeqCst)
            ),
            (1, 1)
        );
    }

    // A callback of the queue that terminates it and waits (the GDK says
    // not to, but a title may): it must not wait for itself.

    /// It returns, and its termination callback runs once it has returned.
    #[test]
    fn a_waiting_terminate_from_a_callback_of_the_queue_returns() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn terminates(context: *mut c_void, _: bool) {
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueTerminate(queue, true, context, Some(terminated)),
                S_OK
            );
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            assert_eq!(
                counts.terminated.load(Ordering::SeqCst),
                0,
                "called back while the callback ran"
            );
            counts.ran.fetch_add(1, Ordering::SeqCst);
        }
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(queue, WORK, 0, ctx(counts), Some(terminates)),
            S_OK
        );
        assert!(
            dispatch_on_a_thread(queue)
                .recv_timeout(LONG)
                .expect("the callback waited for itself")
        );
        assert_eq!(counts.ran.load(Ordering::SeqCst), 1);
        eventually(
            &counts.terminated,
            1,
            "called back once the callback returned",
        );
        XTaskQueueCloseHandle(queue);
    }

    /// It still waits for another callback of the queue running elsewhere.
    #[test]
    fn a_waiting_terminate_from_a_callback_still_waits_for_another() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        static STARTED: AtomicBool = AtomicBool::new(false);
        static RELEASE: AtomicBool = AtomicBool::new(false);
        static HELD_DONE: AtomicBool = AtomicBool::new(false);
        extern "system" fn held(_: *mut c_void, _: bool) {
            STARTED.store(true, Ordering::SeqCst);
            spin_until(&RELEASE);
            HELD_DONE.store(true, Ordering::SeqCst);
        }
        extern "system" fn terminates(context: *mut c_void, _: bool) {
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueTerminate(queue, true, context, Some(terminated)),
                S_OK
            );
            assert!(
                HELD_DONE.load(Ordering::SeqCst),
                "returned before the other callback did"
            );
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            assert_eq!(counts.terminated.load(Ordering::SeqCst), 0);
            counts.ran.fetch_add(1, Ordering::SeqCst);
        }
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(queue, WORK, 0, std::ptr::null_mut(), Some(held)),
            S_OK
        );
        let holder = dispatch_on_a_thread(queue);
        spin_until(&STARTED);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(queue, WORK, 0, ctx(counts), Some(terminates)),
            S_OK
        );
        let done = dispatch_on_a_thread(queue);
        assert!(
            done.recv_timeout(SHORT).is_err(),
            "returned while another callback ran"
        );
        assert_eq!(counts.terminated.load(Ordering::SeqCst), 0);
        RELEASE.store(true, Ordering::SeqCst);
        assert!(holder.recv_timeout(LONG).unwrap());
        assert!(done.recv_timeout(LONG).expect("never returned"));
        assert_eq!(counts.ran.load(Ordering::SeqCst), 1);
        eventually(&counts.terminated, 1, "called back once both returned");
        XTaskQueueCloseHandle(queue);
    }

    /// From a callback dispatched inside another callback of the queue, it
    /// waits for neither.
    #[test]
    fn a_waiting_terminate_from_a_nested_callback_returns() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn inner(context: *mut c_void, _: bool) {
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueTerminate(queue, true, context, Some(terminated)),
                S_OK
            );
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            assert_eq!(counts.terminated.load(Ordering::SeqCst), 0);
            counts.ran.fetch_add(1, Ordering::SeqCst);
        }
        extern "system" fn outer(context: *mut c_void, _: bool) {
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(queue, WORK, 0, context, Some(inner)),
                S_OK
            );
            assert!(
                XTaskQueueDispatch(queue, WORK, 0),
                "the nested callback was not dispatched"
            );
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            assert_eq!(counts.terminated.load(Ordering::SeqCst), 0);
            counts.ran.fetch_add(1, Ordering::SeqCst);
        }
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(queue, WORK, 0, ctx(counts), Some(outer)),
            S_OK
        );
        assert!(
            dispatch_on_a_thread(queue)
                .recv_timeout(LONG)
                .expect("waited for its own thread")
        );
        assert_eq!(counts.ran.load(Ordering::SeqCst), 2);
        eventually(&counts.terminated, 1, "called back once both returned");
        XTaskQueueCloseHandle(queue);
    }

    /// After a terminate without waiting from the same callback, both
    /// termination callbacks run at the end, in the order given.
    #[test]
    fn a_waiting_terminate_from_a_callback_after_one_without_wait_returns() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        static FIRST_BEFORE_SECOND: AtomicUsize = AtomicUsize::new(usize::MAX);
        extern "system" fn second(context: *mut c_void) {
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            FIRST_BEFORE_SECOND.store(counts.terminated.load(Ordering::SeqCst), Ordering::SeqCst);
            counts.terminated.fetch_add(1, Ordering::SeqCst);
        }
        extern "system" fn terminates_twice(context: *mut c_void, _: bool) {
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueTerminate(queue, false, context, Some(terminated)),
                S_OK
            );
            assert_eq!(
                XTaskQueueTerminate(queue, true, context, Some(second)),
                S_OK
            );
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            assert_eq!(counts.terminated.load(Ordering::SeqCst), 0);
            counts.ran.fetch_add(1, Ordering::SeqCst);
        }
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(queue, WORK, 0, ctx(counts), Some(terminates_twice)),
            S_OK
        );
        assert!(
            dispatch_on_a_thread(queue)
                .recv_timeout(LONG)
                .expect("waited for a deferred callback")
        );
        assert_eq!(counts.ran.load(Ordering::SeqCst), 1);
        eventually(
            &counts.terminated,
            2,
            "both called back once the callback returned",
        );
        assert_eq!(
            FIRST_BEFORE_SECOND.load(Ordering::SeqCst),
            1,
            "in the order given"
        );
        XTaskQueueCloseHandle(queue);
    }

    /// A terminate without waiting from outside defers its callback behind
    /// two callbacks under way; one of them then terminates and waits. It
    /// waits for the other and returns; both callbacks run at the end, the
    /// deferred one first.
    #[test]
    fn a_waiting_terminate_from_a_callback_runs_a_callback_deferred_behind_another() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        static HELD_STARTED: AtomicBool = AtomicBool::new(false);
        static RELEASE: AtomicBool = AtomicBool::new(false);
        static WAITER_STARTED: AtomicBool = AtomicBool::new(false);
        static GO: AtomicBool = AtomicBool::new(false);
        static FIRST_BEFORE_SECOND: AtomicUsize = AtomicUsize::new(usize::MAX);
        extern "system" fn held(_: *mut c_void, _: bool) {
            HELD_STARTED.store(true, Ordering::SeqCst);
            spin_until(&RELEASE);
        }
        extern "system" fn second(context: *mut c_void) {
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            FIRST_BEFORE_SECOND.store(counts.terminated.load(Ordering::SeqCst), Ordering::SeqCst);
            counts.terminated.fetch_add(1, Ordering::SeqCst);
        }
        extern "system" fn waits(context: *mut c_void, _: bool) {
            WAITER_STARTED.store(true, Ordering::SeqCst);
            spin_until(&GO);
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueTerminate(queue, true, context, Some(second)),
                S_OK
            );
            // SAFETY: as in `terminated`.
            let counts = unsafe { &*context.cast::<Counts>() };
            assert_eq!(counts.terminated.load(Ordering::SeqCst), 0);
            counts.ran.fetch_add(1, Ordering::SeqCst);
        }
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(queue, WORK, 0, std::ptr::null_mut(), Some(held)),
            S_OK
        );
        let holder = dispatch_on_a_thread(queue);
        spin_until(&HELD_STARTED);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(queue, WORK, 0, ctx(counts), Some(waits)),
            S_OK
        );
        let done = dispatch_on_a_thread(queue);
        spin_until(&WAITER_STARTED);
        assert_eq!(
            XTaskQueueTerminate(queue, false, ctx(counts), Some(terminated)),
            S_OK
        );
        GO.store(true, Ordering::SeqCst);
        assert!(
            done.recv_timeout(SHORT).is_err(),
            "returned while the held callback ran"
        );
        assert_eq!(counts.terminated.load(Ordering::SeqCst), 0);
        RELEASE.store(true, Ordering::SeqCst);
        assert!(holder.recv_timeout(LONG).unwrap());
        assert!(done.recv_timeout(LONG).expect("never returned"));
        assert_eq!(counts.ran.load(Ordering::SeqCst), 1);
        eventually(
            &counts.terminated,
            2,
            "both called back once the callbacks returned",
        );
        assert_eq!(
            FIRST_BEFORE_SECOND.load(Ordering::SeqCst),
            1,
            "the deferred one first"
        );
        XTaskQueueCloseHandle(queue);
    }

    /// A callback queued for the same (only) dispatching thread is canceled
    /// by the call, not waited for.
    #[test]
    fn a_waiting_terminate_from_a_callback_cancels_one_queued_for_its_thread() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        // 1: ran canceled, 2: ran.
        static QUEUED_RAN: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn queued_after(_: *mut c_void, canceled: bool) {
            QUEUED_RAN.store(if canceled { 1 } else { 2 }, Ordering::SeqCst);
        }
        extern "system" fn terminates(context: *mut c_void, _: bool) {
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueTerminate(queue, true, context, Some(terminated)),
                S_OK
            );
            assert_eq!(
                QUEUED_RAN.load(Ordering::SeqCst),
                1,
                "not canceled within the call"
            );
            // SAFETY: as in `terminated`.
            unsafe { &*context.cast::<Counts>() }
                .ran
                .fetch_add(1, Ordering::SeqCst);
        }
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(queue, WORK, 0, ctx(counts), Some(terminates)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(
                queue,
                WORK,
                0,
                std::ptr::null_mut(),
                Some(queued_after)
            ),
            S_OK
        );
        assert!(
            dispatch_on_a_thread(queue)
                .recv_timeout(LONG)
                .expect("waited for its own thread")
        );
        assert_eq!(counts.ran.load(Ordering::SeqCst), 1);
        eventually(
            &counts.terminated,
            1,
            "called back once the callback returned",
        );
        XTaskQueueCloseHandle(queue);
    }

    /// Two callbacks of the queue, on two threads, each terminate it and
    /// wait: neither waits for the other.
    #[test]
    fn waiting_terminates_from_two_callbacks_at_once_return() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        static INSIDE: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn terminates(context: *mut c_void, _: bool) {
            INSIDE.fetch_add(1, Ordering::SeqCst);
            let deadline = Instant::now() + LONG;
            while INSIDE.load(Ordering::SeqCst) < 2 {
                assert!(
                    Instant::now() < deadline,
                    "the other callback never started"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            let queue = QUEUE.load(Ordering::SeqCst) as *const Queue;
            assert_eq!(
                XTaskQueueTerminate(queue, true, context, Some(terminated)),
                S_OK
            );
            // SAFETY: as in `terminated`.
            unsafe { &*context.cast::<Counts>() }
                .ran
                .fetch_add(1, Ordering::SeqCst);
        }
        let counts = leaked_counts();
        let queue = manual_queue();
        QUEUE.store(queue as usize, Ordering::SeqCst);
        for _ in 0..2 {
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(queue, WORK, 0, ctx(counts), Some(terminates)),
                S_OK
            );
        }
        let (a, b) = (dispatch_on_a_thread(queue), dispatch_on_a_thread(queue));
        for done in [a, b] {
            assert!(
                done.recv_timeout(LONG)
                    .expect("the two calls waited for each other")
            );
        }
        assert_eq!(counts.ran.load(Ordering::SeqCst), 2);
        eventually(&counts.terminated, 2, "both called back once both returned");
        XTaskQueueCloseHandle(queue);
    }

    /// A delayed callback on an immediate port runs on the thread that
    /// delivers it.
    fn immediate_queue() -> Arc<Queue> {
        Queue::new([Port::new(Mode::Immediate), Port::new(Mode::Immediate)])
    }

    /// Records the thread a callback runs on and how many ran, in its
    /// context.
    #[derive(Default)]
    struct Threads {
        ids: Mutex<Vec<std::thread::ThreadId>>,
        ran: AtomicUsize,
    }

    extern "system" fn note_thread(context: *mut c_void, canceled: bool) {
        assert!(!canceled);
        // SAFETY: a leaked `Threads` the test passed.
        let threads = unsafe { &*context.cast::<Threads>() };
        lock(&threads.ids).push(std::thread::current().id());
        threads.ran.fetch_add(1, Ordering::SeqCst);
    }

    /// Delayed callbacks due one after another are delivered by threads
    /// that are reused, not by a thread started for each (`ThreadId`s are
    /// never reused: one thread each makes 20). The pool's workers are
    /// shared with the other tests, so how many are reused varies.
    #[test]
    fn delayed_callbacks_reuse_threads() {
        let q = immediate_queue();
        let threads: &'static Threads = Box::leak(Box::default());
        for k in 0..20 {
            let task = Task::new(ctx(threads), note_thread);
            assert_eq!(q.submit(WORK, 10 + 10 * k, task), S_OK);
        }
        eventually(&threads.ran, 20, "every delayed callback ran");
        let mut ids = lock(&threads.ids).clone();
        ids.sort_unstable_by_key(|id| format!("{id:?}"));
        ids.dedup();
        assert!(ids.len() < 20, "a thread for each of 20 callbacks");
    }

    /// A delayed callback that blocks holds up no other delayed callback.
    #[test]
    fn a_blocked_delayed_callback_holds_up_no_other() {
        static RELEASED: AtomicBool = AtomicBool::new(false);
        extern "system" fn blocks(context: *mut c_void, _: bool) {
            let deadline = Instant::now() + LONG;
            while !RELEASED.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            note_thread(context, false);
        }
        extern "system" fn releases(context: *mut c_void, _: bool) {
            RELEASED.store(true, Ordering::SeqCst);
            note_thread(context, false);
        }
        let q = immediate_queue();
        let threads: &'static Threads = Box::leak(Box::default());
        assert_eq!(q.submit(WORK, 5, Task::new(ctx(threads), blocks)), S_OK);
        assert_eq!(q.submit(WORK, 30, Task::new(ctx(threads), releases)), S_OK);
        eventually(&threads.ran, 2, "the second released the first");
    }

    /// Delayed callbacks reach a manual port in the order of their
    /// deadlines, not of their submits; one submitted after the timer has
    /// been idle a while is not late.
    #[test]
    fn delayed_callbacks_arrive_in_deadline_order() {
        static ORDER: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        extern "system" fn record(context: *mut c_void, _: bool) {
            lock(&ORDER).push(context as usize);
        }
        let queue = manual_queue();
        for (delay, n) in [(60, 3), (20, 1), (40, 2)] {
            let hr =
                XTaskQueueSubmitDelayedCallback(queue, WORK, delay, n as *mut c_void, Some(record));
            assert_eq!(hr, S_OK);
        }
        std::thread::sleep(Duration::from_millis(150));
        while XTaskQueueDispatch(queue, WORK, 0) {}
        assert_eq!(*lock(&ORDER), [1, 2, 3]);
        // Idle a while, then one more: due on time, give or take.
        std::thread::sleep(Duration::from_millis(50));
        let start = Instant::now();
        let hr = XTaskQueueSubmitDelayedCallback(queue, WORK, 20, 4 as *mut c_void, Some(record));
        assert_eq!(hr, S_OK);
        assert!(XTaskQueueDispatch(queue, WORK, INFINITE));
        let waited = start.elapsed();
        assert!(waited >= Duration::from_millis(20), "{waited:?}");
        assert!(waited < Duration::from_secs(1), "{waited:?}");
        assert_eq!(*lock(&ORDER), [1, 2, 3, 4]);
        XTaskQueueCloseHandle(queue);
    }

    /// A delayed callback still runs once the title has closed the last
    /// handle to its queue during the delay, and the queue is then freed.
    #[test]
    fn a_delayed_callback_outlives_its_queues_handle() {
        let queue = immediate_queue();
        let weak = Arc::downgrade(&queue);
        let handle = Arc::into_raw(queue);
        let threads: &'static Threads = Box::leak(Box::default());
        let hr = XTaskQueueSubmitDelayedCallback(handle, WORK, 20, ctx(threads), Some(note_thread));
        assert_eq!(hr, S_OK);
        XTaskQueueCloseHandle(handle);
        eventually(&threads.ran, 1, "ran after the handle closed");
        let deadline = Instant::now() + LONG;
        while weak.upgrade().is_some() {
            assert!(Instant::now() < deadline, "queue leaked");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Wall time per delayed callback, 2000 of them due over about a
    /// second (`MACBOX_XTASKQUEUE_TIMER=0` for a thread each): run with
    /// `--ignored --nocapture`, under Wine for its thread costs.
    #[test]
    #[ignore]
    fn delayed_callback_cost() {
        let q = immediate_queue();
        let threads: &'static Threads = Box::leak(Box::default());
        let start = Instant::now();
        for k in 0..2000 {
            let task = Task::new(ctx(threads), note_thread);
            assert_eq!(q.submit(WORK, 1 + k / 2, task), S_OK);
        }
        let submitted = start.elapsed();
        eventually(&threads.ran, 2000, "every delayed callback ran");
        let mut ids = lock(&threads.ids).clone();
        ids.sort_unstable_by_key(|id| format!("{id:?}"));
        ids.dedup();
        println!(
            "submit {:.1} us each; all ran after {:?}; {} threads",
            submitted.as_secs_f64() * 1e6 / 2000.0,
            start.elapsed(),
            ids.len()
        );
    }
}
