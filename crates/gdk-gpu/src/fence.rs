//! Fences: a 64-bit value and the events waiting for it, moved by the
//! title's Signals and its queues' (once the work before them has run).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers),
    /// and since when.
    waiters: Mutex<Vec<(u64, usize, std::time::Instant)>>,
    /// Notified under `waiters` each time the value is set: a wait with no
    /// event blocks on it ([`wait_null`]).
    changed: Condvar,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
        changed: Condvar::new(),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
extern "system" fn completed(this: This) -> u64 {
    // A title polling for a value: held work that may run now does first.
    crate::queue::pump_held_if_free(crate::queue::Why::Fence);
    fence(this).value.load(Ordering::Acquire)
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    crate::queue::pump_held_if_free(crate::queue::Why::Fence);
    let fence = fence(this);
    // A wait with no event blocks until the value is reached: a Signal that
    // stands behind a submission left to the host GPU
    // (`crate::host::unwaited::signal_behind`) moves the fence once that
    // submission is finished, here if nothing has yet.
    #[cfg(windows)]
    if event.is_null() && fence.value.load(Ordering::Acquire) < value {
        crate::host::unwaited::settle(crate::host::unwaited::By::Signal);
    }
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        drop(waiters);
        return wait_null(fence, value, null_wait());
    }
    waiters.push((value, event as usize, std::time::Instant::now()));
    S_OK
}

/// Whether a wait with no event blocks until the fence reaches its value,
/// as D3D12 does: by default. `MACBOX_FENCE_NULL_WAIT=0` fails it with
/// E_NOTIMPL instead, as before (a title that ignores the result goes on
/// while the queue's work still runs).
fn null_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(std::env::var("MACBOX_FENCE_NULL_WAIT").as_deref(), Ok("0"));
        if !on {
            tracing::info!(
                "MACBOX_FENCE_NULL_WAIT=0: a fence wait with no event fails instead of blocking"
            );
        }
        on
    })
}

/// How long a blocked wait sleeps before it looks at the value again and
/// lets held work run: a bottom-of-pipe write at the fence's address
/// moves the value without [`set`].
const RECHECK: Duration = Duration::from_millis(50);

/// A wait with no event for `value` (`block`: [`null_wait`]): returns once
/// the fence reaches it, letting held work run between looks, and warns
/// while it lasts (nothing releases held work on Metal but the title).
fn wait_null(fence: &Fence, value: u64, block: bool) -> HRESULT {
    if !block {
        tracing::warn!(
            value,
            "fence wait with no event not reached: E_NOTIMPL (MACBOX_FENCE_NULL_WAIT=0)"
        );
        return E_NOTIMPL;
    }
    let since = Instant::now();
    let mut warn_at = Duration::from_secs(2);
    loop {
        {
            let waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
            if fence.value.load(Ordering::Acquire) >= value {
                break;
            }
            let (_waiters, _) = fence
                .changed
                .wait_timeout(waiters, RECHECK)
                .unwrap_or_else(|e| e.into_inner());
        }
        if fence.value.load(Ordering::Acquire) >= value {
            break;
        }
        // Not under `waiters`: a pump may set this fence on this thread.
        crate::queue::pump_held_if_free(crate::queue::Why::Fence);
        let waited = since.elapsed();
        if waited >= warn_at {
            tracing::warn!(
                value,
                at = fence.value.load(Ordering::Acquire),
                ms = waited.as_millis() as u64,
                "fence wait with no event still blocked"
            );
            warn_at = waited + Duration::from_secs(10);
        }
    }
    WAITED.0.fetch_add(1, Ordering::Relaxed);
    WAITED.1.fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    S_OK
}
/// The title's Signal from the CPU: what queues hold behind a Wait for it
/// may run now (`crate::hold`).
extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let hr = set(this, value);
    crate::queue::pump_held(crate::queue::Why::Fence);
    hr
}

/// Moves a fence to `value` and wakes the events waiting for it (a queue's
/// Signal, when the work before it has run). The events are set once the
/// fence is no longer touched: a woken thread may release it.
pub(crate) fn set(this: This, value: u64) -> HRESULT {
    let fence = fence(this);
    let mut reached = Vec::new();
    {
        let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        fence.value.store(value, Ordering::Release);
        waiters.retain(|&(wanted, event, since)| {
            let now = wanted <= value;
            if now {
                reached.push(event);
                WAITED.0.fetch_add(1, Ordering::Relaxed);
                WAITED.1.fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            !now
        });
        fence.changed.notify_all();
    }
    reached.into_iter().for_each(set_event);
    S_OK
}

/// Events the title waited on for a fence value, and their summed waits in
/// microseconds (the held-work frame line: work held back shows here as the
/// title's own waits).
static WAITED: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// Events set since the last call and how long they waited, summed.
#[cfg(windows)]
pub(crate) fn take_waited() -> (u64, std::time::Duration) {
    let n = WAITED.0.swap(0, Ordering::Relaxed);
    (n, std::time::Duration::from_micros(WAITED.1.swap(0, Ordering::Relaxed)))
}

/// mac: whether an event of the title's waits for the fence to reach
/// `value` or less (E5's counter, `crate::host::unwaited::flights::two`).
#[cfg(windows)]
pub(crate) fn awaited(this: This, value: u64) -> bool {
    fence(this)
        .waiters
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(wanted, _, _)| wanted <= value)
}

/// A fence's value.
#[cfg(windows)]
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}

/// Where a fence's value lives in memory (titles read it there too).
#[cfg(windows)]
pub(crate) fn address(this: This) -> u64 {
    gpu_address(this)
}

/// Keeps a fence alive while a queue holds a Signal or a Wait of it,
/// until [`let_go`].
#[cfg(windows)]
pub(crate) fn keep(this: This) {
    object::add_ref(this);
}
/// Lets go of what [`keep`] kept: the last reference frees the fence, and
/// is counted (the title had released it with queue work still on it).
#[cfg(windows)]
pub(crate) fn let_go(this: This) {
    if release(this) == 0 {
        OUTLIVED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Fences a queue's Signal or Wait outlived the title's last reference to.
#[cfg(windows)]
static OUTLIVED: AtomicU64 = AtomicU64::new(0);

/// Fences freed by a queue since the last call, the title having released
/// them first (the frame summary).
#[cfg(windows)]
pub(crate) fn take_outlived() -> u64 {
    OUTLIVED.swap(0, Ordering::Relaxed)
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, std::ptr::null_mut()), S_OK, "no event, reached");
        assert_eq!(wait_null(fence(f), 9, false), E_NOTIMPL, "MACBOX_FENCE_NULL_WAIT=0");
        // a console title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // A new wait after a rewind uses the current fence value.
        assert_eq!(signal(f, 2), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 2);
        assert_eq!(wait(f, 4, event), S_OK);
        // SAFETY: the event is still live.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(signal(f, 4), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// A fence a queue keeps outlives the title's Release: its events still
    /// fire when the queue sets it, and letting go frees it, counted.
    #[cfg(windows)]
    #[test]
    fn a_kept_fence_outlives_the_titles_release() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        keep(f);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        assert_eq!(wait(f, 7, event), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 1, "the queue's reference");
        assert_eq!(set(f, 7), S_OK);
        // SAFETY: a valid event.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        let_go(f);
        // Other tests may let fences go too.
        assert!(take_outlived() >= 1);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
    }

    type Wait = extern "system" fn(This, u64, *mut c_void) -> HRESULT;

    fn new_fence(initial: u64) -> This {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut f), S_OK);
        f
    }

    fn free(f: This) {
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// A thread blocked in a wait with no event for `value`: its result
    /// arrives on the channel (tests wait on it with a bound).
    fn null_waiter(f: This, value: u64) -> std::sync::mpsc::Receiver<HRESULT> {
        let (tx, rx) = std::sync::mpsc::channel();
        let at = f as usize;
        std::thread::spawn(move || {
            let f = at as This;
            let _ = tx.send(slot::<Wait>(f, 0x48)(f, value, std::ptr::null_mut()));
        });
        rx
    }

    const BOUND: Duration = Duration::from_secs(10);

    #[test]
    fn a_null_event_wait_for_a_reached_value_returns_at_once() {
        let f = new_fence(4);
        let since = Instant::now();
        assert_eq!(slot::<Wait>(f, 0x48)(f, 4, std::ptr::null_mut()), S_OK);
        assert_eq!(slot::<Wait>(f, 0x48)(f, 2, std::ptr::null_mut()), S_OK);
        assert!(since.elapsed() < RECHECK, "no sleep");
        free(f);
    }

    /// D3D12 blocks a wait with no event until the value is reached (it
    /// failed with E_NOTIMPL at once, while queue Signals still ran).
    #[test]
    fn a_null_event_wait_blocks_until_its_value() {
        let f = new_fence(0);
        let done = null_waiter(f, 5);
        assert!(done.recv_timeout(Duration::from_millis(100)).is_err(), "returned before any set");
        set(f, 3);
        assert!(done.recv_timeout(Duration::from_millis(100)).is_err(), "returned at 3 of 5");
        set(f, 5);
        assert_eq!(done.recv_timeout(BOUND), Ok(S_OK));
        free(f);
    }

    #[test]
    fn null_event_waiters_wake_at_their_own_values() {
        let f = new_fence(0);
        let three = null_waiter(f, 3);
        let five = [null_waiter(f, 5), null_waiter(f, 5)];
        std::thread::sleep(Duration::from_millis(50));
        set(f, 3);
        assert_eq!(three.recv_timeout(BOUND), Ok(S_OK));
        for w in &five {
            assert!(w.recv_timeout(Duration::from_millis(50)).is_err(), "woke at 3");
        }
        set(f, 6);
        for w in &five {
            assert_eq!(w.recv_timeout(BOUND), Ok(S_OK));
        }
        free(f);
    }

    /// A set racing the waiter's look at the value is never lost.
    #[test]
    fn a_set_racing_a_null_event_wait_is_not_lost() {
        let f = new_fence(0);
        for round in 1..=64u64 {
            let done = null_waiter(f, round);
            if round % 2 == 0 {
                std::thread::yield_now();
            }
            set(f, round);
            assert_eq!(done.recv_timeout(BOUND), Ok(S_OK), "round {round}");
        }
        free(f);
    }

    /// A value moved in memory without a set (a bottom-of-pipe write at the
    /// fence's address) is seen at the next look.
    #[test]
    fn a_null_event_wait_sees_a_value_written_in_memory() {
        let f = new_fence(0);
        let done = null_waiter(f, 2);
        assert!(done.recv_timeout(Duration::from_millis(30)).is_err());
        fence(f).value.store(2, Ordering::Release);
        assert_eq!(done.recv_timeout(BOUND), Ok(S_OK));
        free(f);
    }

    #[test]
    fn the_switch_off_fails_a_null_event_wait() {
        let f = new_fence(1);
        assert_eq!(wait_null(fence(f), 9, false), E_NOTIMPL);
        assert_eq!(wait_null(fence(f), 1, true), S_OK);
        free(f);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }
}
