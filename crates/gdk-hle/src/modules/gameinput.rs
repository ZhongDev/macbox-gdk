//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::lock;
use super::xasync::{E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

// macOS port: input switches of our own (`MACBOX_INPUT_*`), off by default.
#[path = "gameinput_mac.rs"]
mod mac;
/// A `MACBOX_KEYS` key: a letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`,
/// `Up`, `Down`, `Left`, `Right` (the stand-in pad's table maps them to
/// buttons). Also `MACBOX_KEYS_FILE`'s.
#[cfg(any(windows, test))]
fn virtual_key(name: &str) -> Option<u8> {
    Some(match name.trim() {
        "Enter" => 0x0D,
        "Esc" => 0x1B,
        "Tab" => 0x09,
        "Back" => 0x08,
        "Up" => 0x26,
        "Down" => 0x28,
        "Left" => 0x25,
        "Right" => 0x27,
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => k.as_bytes()[0].to_ascii_uppercase(),
        _ => return None,
    })
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
const POLL: Duration = Duration::from_millis(8);
/// macOS port: a rumble level waiting for the rumble thread.
const RUMBLE_SET: u64 = 1 << 32;

/// The keyboard's stand-in gamepad (virtual key, button); `docs/macos.md`
/// lists it under Controllers.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
/// macOS port: a letter names the key at that letter's place on a US
/// keyboard (`us_scan`), whatever the layout prints on it; the other keys
/// are matched by virtual key (`MACBOX_INPUT_KEY_LABELS=1` matches letters
/// by virtual key too, as before).
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Scripted diagnostic keys (`MACBOX_KEYS`), independent of focus.
    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        Vec::new()
    }
    /// Motor speeds: low frequency (left), high frequency (right), and the
    /// title calls they stand for (the rumble thread sends only the newest
    /// of several; 0 for a level sent again). False when the host may not
    /// be told now (`MACBOX_PAD_REARM` re-arms XInput): the rumble thread
    /// tries again.
    fn rumble(&mut self, slot: usize, low: u16, high: u16, calls: u32) -> bool;
}

/// macOS port: the set-1 scan code of the key at letter or digit `vk`'s
/// place on a US keyboard, 0 for other keys. Wine's macOS driver names a
/// letter's virtual key by what the layout prints but gives its scan code
/// by the key's place (`winemac.drv/keyboard.c`, `default_map`), so on
/// AZERTY the key at the US W place reads virtual key Z and scan code 0x11.
const fn us_scan(vk: u8) -> u32 {
    const LETTERS: [u8; 26] = [
        0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32, // A-M
        0x31, 0x18, 0x19, 0x10, 0x13, 0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C, // N-Z
    ];
    match vk {
        b'1'..=b'9' => (vk - b'1' + 0x02) as u32,
        b'0' => 0x0B,
        b'A'..=b'Z' => LETTERS[(vk - b'A') as usize] as u32,
        _ => 0,
    }
}

/// The stand-in pad from the keys down. `labels`: letters match by virtual
/// key (`MACBOX_INPUT_KEY_LABELS`), not by place.
fn fallback(keys: &[KeyState], labels: bool) -> PadState {
    let on = |vk: u8| {
        let place = us_scan(vk);
        // A key with no scan code (none found for it) by its virtual key.
        let held = |k: &KeyState| match place {
            0 => k.virtual_key == vk,
            _ if labels || k.scan_code == 0 => k.virtual_key == vk,
            _ => k.scan_code == place,
        };
        if keys.iter().any(held) { 1.0 } else { 0.0 }
    };
    PadState {
        buttons: FALLBACK_BUTTONS
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: on(b'Z'),
        right_trigger: on(b'C'),
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Combines `extra` (from `MACBOX_KEYS`) onto `base` (a physical host pad).
#[cfg(any(test, feature = "diagnostics"))]
fn merge_pad(base: PadState, extra: PadState) -> PadState {
    PadState {
        buttons: base.buttons | extra.buttons,
        left_trigger: base.left_trigger.max(extra.left_trigger),
        right_trigger: base.right_trigger.max(extra.right_trigger),
        left_x: (base.left_x + extra.left_x).clamp(-1.0, 1.0),
        left_y: (base.left_y + extra.left_y).clamp(-1.0, 1.0),
        right_x: (base.right_x + extra.right_x).clamp(-1.0, 1.0),
        right_y: (base.right_y + extra.right_y).clamp(-1.0, 1.0),
    }
}

/// Applies `scripted` keys to the first connected host pad, so `MACBOX_KEYS`
/// works even when an XInput or virtual controller disables `FALLBACK`.
#[cfg(any(test, feature = "diagnostics"))]
fn merge_scripted(pads: &mut [Option<PadState>; PADS], scripted: &[KeyState], labels: bool) {
    if scripted.is_empty() {
        return;
    }
    let extra = fallback(scripted, labels);
    if let Some(pad) = pads.iter_mut().flatten().next() {
        *pad = merge_pad(*pad, extra);
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize, one_pad: bool) -> Device {
        let mut id = [0; 32];
        id[..6].copy_from_slice(b"macbox");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            // macOS port: the one pad's too (`MACBOX_ONE_PAD`).
            rumble_motors: if index < PADS || one_pad && index == FALLBACK {
                0x3
            } else {
                0
            },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

impl Value {
    /// Whether a title that reads this has seen what the input latch holds
    /// in `newest`: the same buttons, and no trigger much further in. A
    /// trigger being pulled has another value in every reading, so a little
    /// further is the same pull.
    fn shows(&self, newest: &Value) -> bool {
        const PULL: f32 = 0.25;
        match (self, newest) {
            (Value::Pad(seen), Value::Pad(new)) => {
                seen.buttons == new.buttons
                    && new.left_trigger <= seen.left_trigger + PULL
                    && new.right_trigger <= seen.right_trigger + PULL
            }
            _ => false,
        }
    }
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    /// Host slots that have reported non-rest input on their current connection.
    seen_input: [bool; PADS],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// macOS port: our input switches.
    mac: mac::Mac,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// macOS port: the title sees one pad (`MACBOX_ONE_PAD`, gameinput_mac.rs).
    one_pad: bool,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
    /// macOS port: rumble the title set and the rumble thread has not sent
    /// yet (`MACBOX_RUMBLE_THREAD`, gameinput_mac.rs), per host slot and,
    /// last, the one pad's: `RUMBLE_SET | low << 16 | high`, 0 once taken.
    rumble: [AtomicU64; PADS + 1],
    /// Title calls since the rumble thread last took the level.
    rumble_calls: [AtomicU32; PADS + 1],
    /// Set, with `rumble_woken` notified, when a level was stored.
    rumble_wake: Mutex<bool>,
    rumble_woken: Condvar,
    /// The rumble thread runs; until it does, rumble is sent on the
    /// title's thread.
    rumble_thread: AtomicBool,
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(|index| Device::new(index, one_pad)),
            source: Mutex::new(source),
            one_pad,
            state: Mutex::new(State {
                slots: Default::default(),
                seen_input: [false; PADS],
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
                mac: mac::Mac::default(),
            }),
            returned: Condvar::new(),
            rumble: Default::default(),
            rumble_calls: Default::default(),
            rumble_wake: Mutex::new(false),
            rumble_woken: Condvar::new(),
            rumble_thread: AtomicBool::new(false),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source, mac::one_pad_from_env());
        hub.state().mac = mac::Mac::from_env();
        hub.poll();
        std::thread::spawn(move || {
            let mut panics = 0;
            loop {
                std::thread::sleep(POLL);
                hub.poll_again(&mut panics);
            }
        });
        if mac::rumble_thread_from_env() {
            hub.start_rumble();
        }
        hub
    }

    /// macOS port: starts the thread that sends the title's rumble
    /// (`MACBOX_RUMBLE_THREAD`, gameinput_mac.rs); false if it could not.
    /// It waits for a level, and while one is held back (a re-arm runs) it
    /// tries again each `POLL`.
    fn start_rumble(&'static self) -> bool {
        let spawned = std::thread::Builder::new()
            .name("gameinput rumble".into())
            .spawn(move || {
                let mut held = false;
                loop {
                    {
                        let mut woken = lock(&self.rumble_wake);
                        while !*woken {
                            if held {
                                let (w, waited) = self
                                    .rumble_woken
                                    .wait_timeout(woken, POLL)
                                    .unwrap_or_else(PoisonError::into_inner);
                                woken = w;
                                if waited.timed_out() {
                                    break;
                                }
                            } else {
                                woken = self
                                    .rumble_woken
                                    .wait(woken)
                                    .unwrap_or_else(PoisonError::into_inner);
                            }
                        }
                        *woken = false;
                    }
                    held = self.send_rumble(true);
                }
            });
        match spawned {
            Ok(_) => {
                self.rumble_thread.store(true, Ordering::Release);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no rumble thread: rumble is sent on the title's thread");
                false
            }
        }
    }

    /// The title set rumble entry `entry` (a host slot, or `FALLBACK` for
    /// the one pad). With the rumble thread a store and a wake-up: the
    /// title's thread never waits for the source lock or for XInput.
    fn set_rumble(&self, entry: usize, low: u16, high: u16) {
        self.rumble_calls[entry].fetch_add(1, Ordering::Relaxed);
        self.rumble[entry].store(
            RUMBLE_SET | u64::from(low) << 16 | u64::from(high),
            Ordering::Release,
        );
        if self.rumble_thread.load(Ordering::Acquire) {
            *lock(&self.rumble_wake) = true;
            self.rumble_woken.notify_one();
        } else {
            self.send_rumble(false);
        }
    }

    /// Sends the levels set since the last call, under the source lock as
    /// the poll reads (so `MACBOX_PAD_REARM`'s gate and the send stay one
    /// step); whether one was held back. `threaded`: a level held back is
    /// put back to be sent later, unless a newer one came; on the title's
    /// thread it is dropped, as before the rumble thread.
    fn send_rumble(&self, threaded: bool) -> bool {
        let mut held = false;
        for entry in 0..=PADS {
            let bits = self.rumble[entry].swap(0, Ordering::AcqRel);
            if bits & RUMBLE_SET == 0 {
                continue;
            }
            let calls = self.rumble_calls[entry].swap(0, Ordering::Relaxed);
            let (low, high) = ((bits >> 16) as u16, bits as u16);
            // The one pad's goes to the host pads it takes in (asking the
            // host again here would move the pad watchdog's and watch's
            // counts).
            let hosts: [bool; PADS] = if entry == FALLBACK {
                self.state().seen_input
            } else {
                std::array::from_fn(|slot| slot == entry)
            };
            let mut sent = true;
            {
                let mut source = lock(&self.source);
                for slot in (0..PADS).filter(|&slot| hosts[slot]) {
                    sent &= source.rumble(slot, low, high, calls);
                }
            }
            if !sent
                && threaded
                && self.rumble[entry]
                    .compare_exchange(0, bits, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                held = true;
            }
        }
        held
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// The poll thread's [`Hub::poll`], which one panic must not end: the
    /// title would get no more input for the rest of the run. The poll that
    /// panicked is lost and the next one reads the host afresh. The first
    /// few are logged.
    fn poll_again(&self, panics: &mut u32) {
        const LOGGED: u32 = 5;
        // Unwind safe: what a poll changes sits behind our locks, which
        // tolerate poisoning. A callback cannot unwind into us.
        let poll = std::panic::AssertUnwindSafe(|| self.poll());
        if let Err(payload) = std::panic::catch_unwind(poll) {
            *panics = panics.saturating_add(1);
            if *panics <= LOGGED {
                let panic = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("non-string panic");
                tracing::error!(panic, n = *panics, "input poll panicked; input goes on");
            }
        }
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, keys, scripted) = {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            #[cfg(any(test, feature = "diagnostics"))]
            let scripted = source.scripted_keys();
            #[cfg(not(any(test, feature = "diagnostics")))]
            let scripted: [KeyState; 0] = [];
            (pads, source.keys(), scripted)
        };
        let events = self
            .state()
            .poll(&self.devices, self.one_pad, pads, keys, &scripted);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        one_pad: bool,
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        scripted: &[KeyState],
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        // A wireless receiver answers for a switched-off pad with an all-zero
        // report; ignore a slot until its current connection reports input.
        let mut pads: [Option<PadState>; PADS] = std::array::from_fn(|slot| {
            let Some(pad) = pads[slot] else {
                self.seen_input[slot] = false;
                return None;
            };
            if pad != PadState::default() {
                self.seen_input[slot] = true;
            }
            self.seen_input[slot].then_some(pad)
        });
        self.mac.dead_zones(&mut pads);
        if one_pad {
            return self.poll_one_pad(devices, pads, keys, scripted, now, events);
        }
        let labels = self.mac.key_labels();
        #[cfg(any(test, feature = "diagnostics"))]
        merge_scripted(&mut pads, scripted, labels);
        #[cfg(not(any(test, feature = "diagnostics")))]
        let _ = (&mut pads, scripted);
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            let pad = self.mac.latch(slot, pad, now);
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then(|| {
            let base = fallback(&keys, labels);
            #[cfg(any(test, feature = "diagnostics"))]
            if !scripted.is_empty() {
                return merge_pad(base, fallback(scripted, labels));
            }
            base
        });
        let fallback = self.mac.latch(FALLBACK, fallback, now);
        self.update(
            devices,
            FALLBACK,
            fallback.map(Value::Pad),
            now,
            &mut events,
        );
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// macOS port: [`State::poll`] with `MACBOX_ONE_PAD` (gameinput_mac.rs):
    /// the host slots stay empty and the keyboard's stand-in, always there,
    /// takes the keys, scripted keys and every host pad.
    fn poll_one_pad(
        &mut self,
        devices: &[Device; DEVICES],
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        scripted: &[KeyState],
        now: u64,
        mut events: Vec<Event>,
    ) -> Vec<Event> {
        for slot in 0..PADS {
            let _ = self.mac.latch(slot, None, now);
            self.update(devices, slot, None, now, &mut events);
        }
        let labels = self.mac.key_labels();
        let base = fallback(&keys, labels);
        #[cfg(any(test, feature = "diagnostics"))]
        let base = if scripted.is_empty() {
            base
        } else {
            merge_pad(base, fallback(scripted, labels))
        };
        #[cfg(not(any(test, feature = "diagnostics")))]
        let _ = scripted;
        let pad = self
            .mac
            .latch(FALLBACK, Some(mac::one_pad(base, &pads)), now);
        self.update(devices, FALLBACK, pad.map(Value::Pad), now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16, _: u32) -> bool {
            true
        }
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let mut state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    let handed = found.and_then(|r| hub.index(r.device));
    let hr = hand(out, found);
    if hr == S_OK
        && let Some(index) = handed
    {
        state.mac.handed(index, now());
    }
    hr
}

/// The reading after (`forward`) or before `reference`: on `device`, or with
/// none given on any device, in time order (ties by device, then sequence).
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    if state.slots[index]
        .history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    // On one device this order is its sequence order.
    let at = (reference.timestamp, index, reference.sequence);
    let devices = if device.is_null() {
        0..DEVICES
    } else {
        index..index + 1
    };
    let candidates = devices
        .flat_map(|i| {
            let history = &state.slots[i].history;
            history
                .iter()
                .map(move |r| ((r.timestamp, i, r.sequence), r))
        })
        .filter(|(_, r)| r.kind() & kind != 0);
    let found = if forward {
        candidates
            .filter(|(key, _)| *key > at)
            .min_by_key(|(key, _)| *key)
    } else {
        candidates
            .filter(|(key, _)| *key < at)
            .max_by_key(|(key, _)| *key)
    };
    hand(out, found.map(|(_, r)| r))
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let mut state = hub.state();
    let history = &state.slots[index].history;
    let found = history.iter().rev().find(|r| r.timestamp <= time);
    // The title has seen what the latch holds only if this reading shows it:
    // one from before a tap must not use the tap up. What is pressed is
    // compared, not the reading itself, for a title that asks for a time a
    // little back while a stick moves or a trigger is being pulled: it never
    // gets the newest one, and its taps would stay down all that time.
    let shown = match (found, history.back()) {
        (Some(found), Some(newest)) => found.value.shows(&newest.value),
        _ => false,
    };
    let hr = hand(out, found);
    if hr == S_OK && shown {
        state.mac.handed(index, now());
    }
    hr
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; a console title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; a console title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    // macOS port: the one pad is every host pad (`MACBOX_ONE_PAD`).
    let one_pad = device.hub().one_pad && device.index == FALLBACK;
    if device.index >= PADS && !one_pad {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    // macOS port: sent from the rumble thread (`MACBOX_RUMBLE_THREAD`).
    device
        .hub()
        .set_rumble(device.index, speed(low), speed(high));
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
        /// macOS port: `MACBOX_INPUT_REFOCUS`.
        refocus: super::mac::Refocus,
        /// macOS port: `MACBOX_INPUT_WATCH`.
        watch: super::mac::Watch,
        /// macOS port: `MACBOX_PAD_REARM`.
        rearm: super::mac::PadRearm,
        /// macOS port: `MACBOX_KEYS_FILE`.
        keys_file: super::mac::KeysFile,
        /// macOS port: `MACBOX_RUMBLE_RESEND`, the re-arms it has seen, and
        /// whether our window had the focus at the last poll.
        hold: super::mac::RumbleHold,
        rearms: u64,
        focused: bool,
        /// macOS port: `MACBOX_PAD_ACTIVITY`, and whether the first was
        /// logged.
        activity: super::mac::PadActivity,
        activity_said: bool,
    }

    fn key_state(vk: u8) -> KeyState {
        KeyState {
            // SAFETY: plain query.
            scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
            virtual_key: vk,
            // shortcut: no characters (code point 0); a console
            // title reads scan codes and virtual keys only.
            ..Default::default()
        }
    }

    /// macOS port: a scripted key (`MACBOX_KEYS`): a letter or digit has
    /// its US place's scan code, so a script presses the same stand-in
    /// control on every layout (unless `MACBOX_INPUT_KEY_LABELS`).
    pub(super) fn scripted_state(vk: u8) -> KeyState {
        match us_scan(vk) {
            0 => key_state(vk),
            _ if super::mac::key_labels() => key_state(vk),
            place => KeyState {
                scan_code: place,
                virtual_key: vk,
                ..Default::default()
            },
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            // macOS port: `MACBOX_HOST_PADS=0` leaves every XInput slot empty, so
            // only the keyboard's stand-in pad exists (bench runs: a controller
            // waking over Bluetooth took over from the scripted keys and paused
            // the title, queue89).
            static HOST_PADS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if !*HOST_PADS.get_or_init(|| std::env::var("MACBOX_HOST_PADS").as_deref() != Ok("0")) {
                return self.rearm.pad(slot, Some(None), now());
            }
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                self.watch.pad(slot, None, now());
                return self.rearm.pad(slot, Some(None), now());
            }
            // macOS port: XInput is not asked while `MACBOX_PAD_REARM`
            // re-arms its reads; the slot reports what the watchdog says.
            if !self.rearm.may_ask(now()) {
                return self.rearm.pad(slot, None, now());
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                self.watch.pad(slot, None, now());
                self.hold.forget(slot);
                return self.rearm.pad(slot, Some(None), now());
            }
            self.empty_until[slot] = None;
            self.resend_rumble(slot);
            let pad = convert(&state.Gamepad);
            let packet = state.dwPacketNumber;
            self.watch.pad(slot, Some((pad, packet)), now());
            if super::mac::pad_activity_on()
                && self.activity.due(slot, &pad, packet, self.focused, now())
            {
                // Not told while there is no Metal backend yet.
                let told = gdk_gpu::user_activity();
                if told && !std::mem::replace(&mut self.activity_said, true) {
                    tracing::info!(
                        "pad input counts as the player being there, so the display stays on (MACBOX_PAD_ACTIVITY=0: it does not)"
                    );
                }
            }
            self.rearm.pad(slot, Some(Some((pad, packet))), now())
        }

        fn keys(&mut self) -> Vec<KeyState> {
            // macOS port: scripted keys also in the normal build, so a test
            // run needs nobody at the keyboard (empty unless MACBOX_KEYS is set).
            let mut down = self.scripted();
            let scripted = down.len();
            let focused = focused();
            let mut held = Vec::new();
            if focused {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                held = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
            }
            self.focused = focused;
            self.refocus.filter(focused, &mut held);
            down.extend(held);
            self.watch.keys(&down, now());
            let (scripted, held) = down.split_at(scripted);
            let scripted = scripted.iter().map(|&vk| scripted_state(vk));
            scripted
                .chain(held.iter().map(|&vk| key_state(vk)))
                .collect()
        }

        #[cfg(any(test, feature = "diagnostics"))]
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            #[cfg(feature = "diagnostics")]
            {
                self.scripted().into_iter().map(scripted_state).collect()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                Vec::new()
            }
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16, calls: u32) -> bool {
            self.watch.rumble(slot, low, high, calls, now());
            // macOS port: `MACBOX_PAD_RUMBLE=0` drops it; not while
            // `MACBOX_PAD_REARM` re-arms XInput (held back for later).
            if super::mac::rumble_dropped() {
                return true;
            }
            if !self.rearm.rumble(slot, low, high, now()) {
                return false;
            }
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
            self.hold.sent(slot, low, high, now());
            true
        }
    }

    impl Host {
        /// The scripted keys down now: `MACBOX_KEYS`'s and, macOS port,
        /// `MACBOX_KEYS_FILE`'s.
        fn scripted(&mut self) -> Vec<u8> {
            let mut down = scripted();
            for vk in self.keys_file.keys(now()) {
                if !down.contains(&vk) {
                    down.push(vk);
                }
            }
            down
        }

        /// macOS port: `MACBOX_RUMBLE_RESEND`: sends the level the title
        /// holds on `slot` again when it is due, while our window has the
        /// focus. Called after XInput answered for the slot, so not while a
        /// re-arm runs.
        fn resend_rumble(&mut self, slot: usize) {
            if !super::mac::rumble_resend_on() || super::mac::rumble_dropped() {
                return;
            }
            let rearms = self.rearm.rearms_finished();
            if rearms != self.rearms {
                self.rearms = rearms;
                self.hold.zeroed();
            }
            if !self.focused {
                return;
            }
            if let Some((low, high)) = self.hold.due(slot, now()) {
                self.watch.resent(slot);
                let speeds = XINPUT_VIBRATION {
                    wLeftMotorSpeed: low,
                    wRightMotorSpeed: high,
                };
                // SAFETY: a valid vibration.
                unsafe { XInputSetState(slot as u32, &speeds) };
            }
        }
    }

    /// Debugging aid: `MACBOX_KEYS=<seconds>:<key>,...` holds each key for
    /// 0.2 s that long after input starts, with or without focus. A key is a
    /// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
    /// `Left`, `Right` (the stand-in pad's table maps them to buttons).
    /// In every build, so that unattended runs can get past the title's
    /// prompts; unset, it holds nothing.
    fn scripted() -> Vec<u8> {
        type Script = (Instant, Vec<(Duration, u8, Duration)>);
        static SCRIPT: LazyLock<Script> = LazyLock::new(|| {
            let list = std::env::var("MACBOX_KEYS").unwrap_or_default();
            let keys = list.split(',').filter_map(|entry| {
                let (at, key) = entry.split_once(':')?;
                let (key, held) = match key.split_once(':') {
                    Some((key, held)) => (
                        key,
                        Duration::try_from_secs_f64(held.trim().parse().ok()?).ok()?,
                    ),
                    None => (key, Duration::from_millis(200)),
                };
                let vk = super::virtual_key(key)?;
                Some((
                    Duration::try_from_secs_f64(at.trim().parse().ok()?).ok()?,
                    vk,
                    held,
                ))
            });
            (Instant::now(), keys.collect())
        });
        let (start, keys) = &*SCRIPT;
        let now = start.elapsed();
        keys.iter()
            .filter(|&&(at, _, held)| (at..at + held).contains(&now))
            .map(|&(_, vk, _)| vk)
            .collect()
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

    /// `MACBOX_KEYS_FILE`: the keys a file names are down in the host's
    /// keys, with or without the focus, until the file goes.
    #[test]
    fn a_keys_file_holds_keys_down() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys");
        std::fs::write(&path, "Enter\n").unwrap();
        let mut host = Host {
            keys_file: super::mac::KeysFile::at(path.clone()),
            ..Host::default()
        };
        let enter = host.keys().into_iter().find(|k| k.virtual_key == 0x0D);
        assert!(enter.is_some(), "Enter is down");
        assert_eq!(fallback(&host.keys(), false).buttons & A, A);
        std::fs::remove_file(&path).unwrap();
        std::thread::sleep(Duration::from_millis(40));
        assert!(!host.keys().iter().any(|k| k.virtual_key == 0x0D));
    }

    /// Scripted letters and digits have their US place's scan code;
    /// named keys ask the host.
    #[test]
    fn scripted_letters_have_their_us_place() {
        assert_eq!(scripted_state(b'W').scan_code, 0x11);
        assert_eq!(scripted_state(b'Z').scan_code, 0x2C);
        assert_eq!(scripted_state(b'1').scan_code, 0x02);
        assert_eq!(scripted_state(0x0D), key_state(0x0D));
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use gdk_loader::Provenance;
    use gdk_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        scripted: Vec<KeyState>,
        rumble: Vec<(usize, u16, u16)>,
        /// Title calls the levels asked for stood for (as the watch counts
        /// them, sent or not).
        rumble_calls: u32,
        /// Sends asked for, refused ones too.
        rumble_asked: usize,
        /// Refuse every send (as while a re-arm runs).
        refuse: bool,
        /// A send waits for this lock (as for a slow HID write).
        hold: Option<Arc<Mutex<()>>>,
        /// The next look at the keys panics.
        panic: bool,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            let panic = std::mem::take(&mut self.0.lock().unwrap().panic);
            assert!(!panic, "this look at the keys panics");
            self.0.lock().unwrap().keys.clone()
        }
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().scripted.clone()
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16, calls: u32) -> bool {
            let hold = {
                let mut h = self.0.lock().unwrap();
                h.rumble_asked += 1;
                h.rumble_calls += calls;
                if h.refuse {
                    return false;
                }
                h.hold.clone()
            };
            if let Some(hold) = hold {
                drop(hold.lock().unwrap());
            }
            let mut h = self.0.lock().unwrap();
            h.rumble.push((slot, low, high));
            true
        }
    }

    /// Waits up to 5 s for `done`.
    fn wait_for(mut done: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        while !done() {
            if start.elapsed() > Duration::from_secs(5) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// A fake hub with host pad 1 connected and the rumble thread running.
    fn rumble_hub() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let (hub, host) = fake();
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        assert!(hub.start_rumble());
        (hub, host)
    }

    /// The rumble thread: `SetRumbleState` returns while the source lock is
    /// held (by the poll, or a slow send), and the level goes out after.
    #[test]
    fn rumble_never_waits_for_the_source() {
        let (hub, host) = rumble_hub();
        let source = lock(&hub.source);
        let (done, returned) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            set_rumble(&hub.devices[1], &[1.0, 0.5, 0.0, 0.0]);
            let _ = done.send(());
        });
        let quick = returned.recv_timeout(Duration::from_millis(100)).is_ok();
        drop(source);
        assert!(quick, "SetRumbleState waited for the source lock");
        assert!(wait_for(|| !host.lock().unwrap().rumble.is_empty()));
        assert_eq!(host.lock().unwrap().rumble, [(1, u16::MAX, 32767)]);
    }

    /// Levels set while one is being sent: only the newest follows it, and
    /// it stands for all the calls.
    #[test]
    fn the_newest_rumble_level_wins() {
        let (hub, host) = rumble_hub();
        let hold = Arc::new(Mutex::new(()));
        let held = hold.lock().unwrap();
        host.lock().unwrap().hold = Some(Arc::clone(&hold));
        let device = &hub.devices[1];
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert!(wait_for(|| host.lock().unwrap().rumble_asked == 1));
        set_rumble(device, &[0.5, 0.0, 0.0, 0.0]);
        set_rumble(device, &[0.0, 1.0, 0.0, 0.0]);
        drop(held);
        assert!(wait_for(|| host.lock().unwrap().rumble.len() == 2));
        std::thread::sleep(Duration::from_millis(30));
        let h = host.lock().unwrap();
        assert_eq!(h.rumble, [(1, u16::MAX, 0), (1, 0, u16::MAX)]);
        assert_eq!(h.rumble_calls, 3);
    }

    /// A level the host refuses (a re-arm runs) is tried again and sent
    /// once, when it may be; before the rumble thread it was dropped.
    #[test]
    fn a_held_back_rumble_level_is_sent_once_allowed() {
        let (hub, host) = rumble_hub();
        host.lock().unwrap().refuse = true;
        set_rumble(&hub.devices[1], &[0.25, 0.0, 0.0, 0.0]);
        assert!(wait_for(|| host.lock().unwrap().rumble_asked >= 3));
        assert!(host.lock().unwrap().rumble.is_empty());
        host.lock().unwrap().refuse = false;
        assert!(wait_for(|| !host.lock().unwrap().rumble.is_empty()));
        std::thread::sleep(Duration::from_millis(30));
        let h = host.lock().unwrap();
        assert_eq!(h.rumble, [(1, 16383, 0)]);
        assert_eq!(h.rumble_calls, 1, "the retries are no calls");
    }

    /// With nothing set the thread sends nothing, and after a send it does
    /// not send again.
    #[test]
    fn an_idle_rumble_thread_sends_nothing() {
        let (hub, host) = rumble_hub();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(host.lock().unwrap().rumble_asked, 0);
        set_rumble(&hub.devices[1], &[0.0, 0.0, 0.0, 0.0]);
        assert!(wait_for(|| host.lock().unwrap().rumble_asked == 1));
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(host.lock().unwrap().rumble_asked, 1);
    }

    /// The one pad's level goes to each host pad it takes in, from the
    /// rumble thread.
    #[test]
    fn the_rumble_thread_fans_the_one_pad_out() {
        let (hub, host) = fake_with(true);
        for slot in [0, 3] {
            host.lock().unwrap().pads[slot] = Some(PadState {
                buttons: B,
                ..Default::default()
            });
        }
        hub.poll();
        assert!(hub.start_rumble());
        set_rumble(&hub.devices[FALLBACK], &[0.0, 1.0, 0.0, 0.0]);
        assert!(wait_for(|| host.lock().unwrap().rumble.len() == 2));
        assert_eq!(
            host.lock().unwrap().rumble,
            [(0, 0, u16::MAX), (3, 0, u16::MAX)]
        );
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with(false)
    }

    fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
        hub.poll();
        (hub, host)
    }

    /// A key as a US layout reports it: letters and digits at their place,
    /// other keys with a scan code of their own.
    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: match us_scan(virtual_key) {
                0 => u32::from(virtual_key) + 0x100,
                place => place,
            },
            virtual_key,
            ..Default::default()
        }
    }

    /// A key as another layout reports it: what it prints, where it is.
    fn placed(virtual_key: u8, scan_code: u32) -> KeyState {
        KeyState {
            scan_code,
            virtual_key,
            ..Default::default()
        }
    }

    /// Letters match by their US place, whatever the layout prints there;
    /// named keys by virtual key; a key with no scan code by virtual key.
    #[test]
    fn the_stand_in_binds_letters_by_place() {
        let pad = |keys: &[KeyState]| fallback(keys, false);
        // AZERTY: Z at the US W place walks forward and is no trigger.
        let p = pad(&[placed(b'Z', 0x11)]);
        assert_eq!((p.left_y, p.left_trigger), (1.0, 0.0));
        // W at the US Z place is the left trigger only.
        let p = pad(&[placed(b'W', 0x2C)]);
        assert_eq!((p.left_trigger, p.left_y), (1.0, 0.0));
        // Q at the US A place is left, not the left shoulder.
        let p = pad(&[placed(b'Q', 0x1E)]);
        assert_eq!((p.left_x, p.buttons), (-1.0, 0));
        // A at the US Q place is the left shoulder.
        assert_eq!(pad(&[placed(b'A', 0x10)]).buttons, LEFT_SHOULDER);
        // QWERTZ: Z at the US Y place is Y; Y at the US Z place the trigger.
        assert_eq!(pad(&[placed(b'Z', 0x15)]).buttons, Y);
        let p = pad(&[placed(b'Y', 0x2C)]);
        assert_eq!((p.left_trigger, p.buttons), (1.0, 0));
        // A US layout: as before.
        let us = [key(b'W'), key(b'D'), key(b'Q'), key(b'C'), key(b'X')];
        assert_eq!(pad(&us), fallback(&us, true));
        // Named keys by virtual key, whatever their scan code.
        let named = [placed(0x0D, 0x1C), placed(0x26, 0x48), placed(0x1B, 0x99)];
        assert_eq!(pad(&named).buttons, A | UP | MENU);
        // No scan code: the virtual key.
        assert_eq!(pad(&[placed(b'E', 0)]).buttons, RIGHT_SHOULDER);
        // A key at no bound place binds nothing, whatever it prints.
        assert_eq!(pad(&[placed(b'W', 0x27)]), PadState::default());
    }

    /// `MACBOX_INPUT_KEY_LABELS`: letters by what the layout prints, as
    /// before.
    #[test]
    fn with_key_labels_the_stand_in_binds_letters_by_label() {
        let pad = |keys: &[KeyState]| fallback(keys, true);
        let p = pad(&[placed(b'Z', 0x11)]);
        assert_eq!((p.left_y, p.left_trigger), (0.0, 1.0));
        assert_eq!(pad(&[placed(b'Q', 0x1E)]).buttons, LEFT_SHOULDER);
        assert_eq!(pad(&[placed(b'W', 0x27)]).left_y, 1.0);
    }

    /// The hub feeds the stand-in from keys as an AZERTY layout reports
    /// them; the keyboard device gets them as they are.
    #[test]
    fn an_azerty_keyboard_drives_the_stand_in_by_place() {
        let (hub, host) = fake();
        let keys = vec![placed(b'Z', 0x11), placed(b'Q', 0x1E)];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let p = pad(r);
        assert_eq!((p.left_x, p.left_y, p.buttons), (-1.0, 1.0, 0));
        release(r);
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        let mut got = [KeyState::default(); 4];
        assert_eq!(state(r, 4, got.as_mut_ptr()), 2);
        assert_eq!(got[..2], keys[..]);
        release(r);
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    /// `MACBOX_ONE_PAD` (from trustno1 e878a2dd1): a host pad switched on
    /// feeds the stand-in beside the keyboard and the scripted keys, takes
    /// its rumble, and no device comes or goes.
    #[test]
    fn a_host_pad_feeds_the_one_pad_which_never_goes() {
        let (hub, host) = fake_with(true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        let one = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            Value::Keys(_) => unreachable!(),
        };
        host.lock().unwrap().keys = vec![key(b'D')];
        hub.poll();
        assert_eq!(one(hub).left_x, 1.0);
        host.lock().unwrap().pads[2] = Some(PadState {
            buttons: A,
            left_y: -0.5,
            ..Default::default()
        });
        host.lock().unwrap().scripted = vec![key(b'X')];
        hub.poll();
        let p = one(hub);
        assert_eq!((p.buttons, p.left_x, p.left_y), (A | X, 1.0, -0.5));
        assert!(!hub.state().slots[2].connected);
        assert_eq!(hub.devices[FALLBACK].info.rumble_motors, 0x3);
        let device: *const Device = &hub.devices[FALLBACK];
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(host.lock().unwrap().rumble, [(2, u16::MAX, 0)]);
        // And off again.
        {
            let mut h = host.lock().unwrap();
            h.pads[2] = None;
            h.keys.clear();
            h.scripted.clear();
        }
        hub.poll();
        assert_eq!(one(hub), PadState::default());
        assert_eq!(log.lock().unwrap().len(), 1);
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(host.lock().unwrap().rumble.len(), 1);
    }

    /// Off (the default), the stand-in has no motors and its rumble goes
    /// nowhere.
    #[test]
    fn without_one_pad_the_stand_in_has_no_rumble() {
        let (hub, host) = fake();
        assert_eq!(hub.devices[FALLBACK].info.rumble_motors, 0);
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        set_rumble(&hub.devices[FALLBACK], &[1.0, 0.0, 0.0, 0.0]);
        assert!(host.lock().unwrap().rumble.is_empty());
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn with_no_device_readings_are_walked_across_devices_in_time_order() {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let any = |hub: &Hub, offset, from, kind| {
            let mut out = std::ptr::null();
            let walk = slot::<Walk, _>(&hub.object, offset);
            result(
                walk(&hub.object, from, kind, std::ptr::null(), &mut out),
                out,
            )
        };
        let both = GAMEPAD_KIND | KEYBOARD_KIND;
        let tick = || std::thread::sleep(Duration::from_millis(2));
        let (hub, host) = fake();
        // The first poll: the stand-in pad and the keyboard, at one time.
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let no_keys = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        let pad_a = current(hub, GAMEPAD_KIND, 1).unwrap();
        tick();
        host.lock().unwrap().keys = vec![key(b'W')];
        hub.poll();
        let w = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let pad_b = current(hub, GAMEPAD_KIND, 1).unwrap();

        let order = [stand_in, no_keys, pad_a, w, pad_b];
        for pair in order.windows(2) {
            assert_eq!(any(hub, 0x28, pair[0], both), Ok(pair[1]));
            assert_eq!(any(hub, 0x30, pair[1], both), Ok(pair[0]));
        }
        assert_eq!(any(hub, 0x30, stand_in, both), Err(READING_NOT_FOUND));
        assert_eq!(any(hub, 0x28, pad_b, both), Err(READING_NOT_FOUND));
        // Only gamepads: the keyboard's readings are skipped.
        assert_eq!(any(hub, 0x28, stand_in, GAMEPAD_KIND), Ok(pad_a));
        assert_eq!(any(hub, 0x28, pad_a, GAMEPAD_KIND), Ok(pad_b));
        assert_eq!(any(hub, 0x30, pad_a, GAMEPAD_KIND), Ok(stand_in));
        // Naming the device keeps the walk on it.
        assert_eq!(walk(hub, 0x30, pad_a), Err(READING_NOT_FOUND));
        for r in order {
            release(r);
        }
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(
                &hub.object,
                std::ptr::null(),
                GAMEPAD_KIND,
                1,
                0,
                context,
                Some(slow),
                &mut token
            ),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(
            !unregister(&hub.object, token, 5000),
            "times out while it runs"
        );
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }

    #[test]
    fn scripted_keys_merge_into_connected_host_pad() {
        let (hub, host) = fake();
        let physical = PadState {
            buttons: B,
            left_x: -0.5,
            ..Default::default()
        };
        {
            let mut h = host.lock().unwrap();
            h.pads[1] = Some(physical);
            h.scripted = vec![key(0x0D), key(b'W'), key(b'C')];
        }
        hub.poll();

        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: B | A,
                left_x: -0.5,
                left_y: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);

        host.lock().unwrap().scripted.clear();
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(r), physical);
        release(r);
    }

    #[test]
    fn latch_shows_a_tap_between_readings_once_and_held_buttons_while_held() {
        let (hub, host) = fake();
        let set = |buttons| {
            host.lock().unwrap().pads[1] = Some(PadState {
                buttons,
                left_x: 0.1,
                ..Default::default()
            })
        };
        let read = || {
            let r = current(hub, GAMEPAD_KIND, 1).unwrap();
            let buttons = pad(r).buttons;
            release(r);
            buttons
        };
        let tap = || {
            set(A);
            hub.poll();
            set(0);
            hub.poll();
        };
        set(0);
        hub.poll();
        // Off (the default): the title never sees a tap between two readings.
        tap();
        assert_eq!(read(), 0);

        hub.state().mac = mac::latch_for_tests(0);
        hub.poll();
        assert_eq!(read(), 0);
        tap();
        assert_eq!(read(), A, "the tap");
        hub.poll();
        assert_eq!(read(), 0, "once");
        hub.poll();
        assert_eq!(read(), 0);

        // Held across readings: down in each, up in the first after release.
        set(B);
        for _ in 0..3 {
            hub.poll();
            assert_eq!(read(), B);
        }
        set(0);
        hub.poll();
        assert_eq!(read(), 0);
    }

    /// The poll thread outlives a panic in a poll.
    #[test]
    fn a_panic_in_one_poll_does_not_end_input() {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::start(Box::new(Fake(Arc::clone(&host))));
        {
            let mut h = host.lock().unwrap();
            h.panic = true;
            h.pads[1] = Some(PadState {
                buttons: A,
                ..Default::default()
            });
        }
        let started = Instant::now();
        while current(hub, GAMEPAD_KIND, 1).map(|r| buttons(Ok(r))) != Ok(A) {
            assert!(started.elapsed() < Duration::from_secs(10), "no input");
            std::thread::sleep(POLL);
        }
        assert!(!host.lock().unwrap().panic, "a poll panicked");
    }

    /// The device's reading at a time, as the title asks for it.
    fn at(hub: &Hub, time: u64, device: usize) -> Result<*const Reading, HRESULT> {
        type At = extern "system" fn(This, u64, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr =
            slot::<At, _>(&hub.object, 0x38)(&hub.object, time, &hub.devices[device], &mut out);
        result(hr, out)
    }

    /// Pad 1 as the host reports it from one poll on; each reading gets a
    /// time of its own.
    fn set_pad(hub: &Hub, host: &Mutex<FakeHost>, buttons: u32, left_x: f32) {
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons,
            left_x,
            ..Default::default()
        });
        hub.poll();
        std::thread::sleep(Duration::from_millis(2));
    }

    /// The buttons a reading shows.
    fn buttons(reading: Result<*const Reading, HRESULT>) -> u32 {
        let reading = reading.unwrap();
        let buttons = pad(reading).buttons;
        release(reading);
        buttons
    }

    #[test]
    fn a_reading_from_before_a_tap_leaves_the_tap_latched() {
        let (hub, host) = fake();
        hub.state().mac = mac::latch_for_tests(0);
        set_pad(hub, &host, 0, 0.1);
        assert_eq!(buttons(current(hub, GAMEPAD_KIND, 1)), 0);
        let before = now();
        std::thread::sleep(Duration::from_millis(2));
        for state in [0, A, 0] {
            set_pad(hub, &host, state, 0.1);
        }
        assert_eq!(buttons(at(hub, before, 1)), 0, "from before the tap");
        hub.poll();
        assert_eq!(buttons(current(hub, GAMEPAD_KIND, 1)), A, "the tap");
        hub.poll();
        assert_eq!(buttons(current(hub, GAMEPAD_KIND, 1)), 0, "once");
    }

    /// A title that asks for a time a little back never gets the newest
    /// reading while a stick moves; one that shows the tap uses it up.
    #[test]
    fn a_tap_read_a_little_late_while_a_stick_moves_is_let_go() {
        let (hub, host) = fake();
        hub.state().mac = mac::latch_for_tests(0);
        set_pad(hub, &host, 0, 0.1);
        assert_eq!(buttons(current(hub, GAMEPAD_KIND, 1)), 0);
        for (state, x) in [(0, 0.2), (A, 0.3), (0, 0.4), (0, 0.5)] {
            set_pad(hub, &host, state, x);
        }
        let newest = hub.state().slots[1].history.back().unwrap().timestamp;
        assert_eq!(buttons(at(hub, newest - 1, 1)), A, "the tap");
        set_pad(hub, &host, 0, 0.6);
        assert_eq!(buttons(current(hub, GAMEPAD_KIND, 1)), 0, "once");
    }

    /// The same while a trigger is being pulled: each reading has another
    /// value of it, and the tap must not stay down for the whole pull.
    #[test]
    fn a_tap_read_a_little_late_while_a_trigger_is_pulled_is_let_go() {
        let (hub, host) = fake();
        hub.state().mac = mac::latch_for_tests(0);
        let set = |buttons: u32, right_trigger: f32| {
            host.lock().unwrap().pads[1] = Some(PadState {
                buttons,
                right_trigger,
                ..Default::default()
            });
            hub.poll();
            std::thread::sleep(Duration::from_millis(2));
        };
        set(0, 0.1);
        assert_eq!(buttons(current(hub, GAMEPAD_KIND, 1)), 0);
        for (state, pull) in [(0, 0.2), (A, 0.3), (0, 0.4), (0, 0.5)] {
            set(state, pull);
        }
        let newest = hub.state().slots[1].history.back().unwrap().timestamp;
        assert_eq!(buttons(at(hub, newest - 1, 1)), A, "the tap");
        set(0, 0.6);
        assert_eq!(buttons(current(hub, GAMEPAD_KIND, 1)), 0, "once");
    }

    /// A trigger that does not rest at 0, pulled and let go after the time
    /// asked for: the pull is still to be seen.
    #[test]
    fn a_reading_from_before_a_trigger_pull_leaves_the_pull_latched() {
        let (hub, host) = fake();
        hub.state().mac = mac::latch_for_tests(0);
        let set = |right_trigger: f32| {
            host.lock().unwrap().pads[1] = Some(PadState {
                right_trigger,
                ..Default::default()
            });
            hub.poll();
            std::thread::sleep(Duration::from_millis(2));
        };
        let pulled = |reading: Result<*const Reading, HRESULT>| {
            let reading = reading.unwrap();
            let pull = pad(reading).right_trigger;
            release(reading);
            pull
        };
        set(0.02);
        assert_eq!(pulled(current(hub, GAMEPAD_KIND, 1)), 0.02);
        let before = now();
        std::thread::sleep(Duration::from_millis(2));
        for pull in [1.0, 0.02] {
            set(pull);
        }
        assert_eq!(pulled(at(hub, before, 1)), 0.02, "from before the pull");
        hub.poll();
        assert_eq!(pulled(current(hub, GAMEPAD_KIND, 1)), 1.0, "the pull");
    }

    #[test]
    fn switched_off_receiver_does_not_hide_the_keyboard_stand_in() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        // A receiver answering with an all-zero state while its pad is off
        // stays disconnected and leaves the keyboard stand-in active.
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));

        host.lock().unwrap().keys = vec![key(0x0D), key(b'W')];
        hub.poll();
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(stand_in),
            PadState {
                buttons: A,
                left_y: 1.0,
                ..Default::default()
            }
        );
        release(stand_in);

        // Scripted diagnostic keys drive the stand-in without latching the
        // idle receiver slot as an active physical controller.
        {
            let mut h = host.lock().unwrap();
            h.keys.clear();
            h.scripted = vec![key(b'X')];
        }
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        let scripted_r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(scripted_r).buttons, X);
        release(scripted_r);

        host.lock().unwrap().scripted.clear();
        hub.poll();
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);

        // Turning the pad on and pressing a button connects slot 0, drops the
        // stand-in, and preserves that first press as the current reading.
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(0, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );
        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
        let first = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(first).buttons, B);
        release(first);

        // Releasing the button back to rest keeps slot 0 connected.
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        let idle = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(idle), PadState::default());
        release(idle);

        // Unplugging clears `seen_input` so a later neutral receiver on the
        // same slot does not take the stand-in away again.
        host.lock().unwrap().pads[0] = None;
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));

        {
            let mut h = host.lock().unwrap();
            h.pads[0] = Some(PadState::default());
            h.keys = vec![key(0x0D)];
        }
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        let back = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(back).buttons, A);
        release(back);
    }
}
