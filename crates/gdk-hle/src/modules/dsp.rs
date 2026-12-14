//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono convolutions of 1024-frame blocks, the only kind the title has been
//! seen to use, are computed here ([`convolve`]): reverb, and the speakers in
//! the world (TVs, phone calls), whose sound goes through the DSP alone.
//! `MACBOX_DSP_CONVOLVE=0` turns that off.
//!
//! A deactivated stream is not freed: its shell and status block stay
//! allocated until the connection is disconnected, and only its convolution
//! state is dropped. So a second or late deactivate, or a submit after one,
//! finds a known retired stream instead of freed memory that the heap may
//! have handed back to the title, and the stream count stays exact. Each such
//! misuse is reported once with a warning ("audio DSP: ...").
// shortcut: stereo and 512-frame convolutions and the other block transforms
// are not computed; their outputs are zeros.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};

use super::audio_diag;
use super::xasync::{E_INVALIDARG, E_OUTOFMEMORY, E_POINTER};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

mod convolve;

/// Whether mono convolutions are computed (`MACBOX_DSP_CONVOLVE=0`: not).
fn convolve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_DSP_CONVOLVE").is_none_or(|v| v != "0"))
}

/// What the computed convolutions are scaled by: `MACBOX_DSP_GAIN`, else 2.
/// The hardware's own scaling is not known. With the textbook 1/2048 of the
/// inverse FFT, TVs and phone calls sounded quiet next to the rest of the
/// mix; twice that sounded right by ear.
const GAIN: f32 = 2.0;

fn gain() -> f32 {
    static GAIN_SET: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN_SET.get_or_init(|| {
        std::env::var("MACBOX_DSP_GAIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(GAIN)
    })
}

/// `MACBOX_DSP_STATS=1`: an INFO line about every 20 s of what the
/// convolutions did since the last one: blocks convolved, blocks whose
/// output was silence at no cost, and of the convolved blocks' response
/// blocks, how many were summed (the others were silent).
fn report_stats() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("MACBOX_DSP_STATS").is_some_and(|v| v == "1")) {
        return;
    }
    // The clock is read every 256 blocks.
    static BLOCKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !BLOCKS.fetch_add(1, Ordering::Relaxed).is_multiple_of(256) {
        return;
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|at| now.duration_since(at).as_secs() < 20) {
        return;
    }
    let first = last.replace(now).is_none();
    let stats = &convolve::STATS;
    let take = |n: &std::sync::atomic::AtomicU64| n.swap(0, Ordering::Relaxed);
    let (convolved, skipped) = (take(&stats.convolved), take(&stats.skipped));
    let (parts_summed, parts) = (take(&stats.parts_summed), take(&stats.parts));
    if !first {
        tracing::info!(
            convolved,
            skipped,
            parts_summed,
            parts,
            "audio DSP: convolutions in the last 20 s"
        );
    }
}

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
}

/// Logs `message` at warn level the first time `flag` is raised.
fn warn_once(flag: &AtomicBool, message: &str) {
    if !flag.swap(true, Ordering::Relaxed) {
        tracing::warn!("{message}");
    }
}

/// One stream the registry holds, live or retired.
struct Slot {
    /// The connection's address.
    owner: usize,
    live: bool,
    /// The stream's allocation, freed only when its connection disconnects,
    /// so its address is never handed to a later stream while the title may
    /// still hold it.
    shell: *mut Stream,
}

// SAFETY: the shells are only freed under the registry's lock, by
// `XDspDisconnect`; the registry itself only reads and compares the pointers.
unsafe impl Send for Slot {}

/// Every stream activated on a live connection, by address.
/// `XDspDeactivate` gets only the title's pointer, which may name a stream
/// already deactivated, so the registry, not the stream, says whether it is
/// live and which connection it counts against.
#[derive(Default)]
struct Registry {
    slots: HashMap<usize, Slot>,
    /// Live streams per connection, checked against its `max_streams`.
    live_per_owner: HashMap<usize, u32>,
}

/// Lock order: `STREAMS`, then a stream's `state`. Never the other way.
static STREAMS: LazyLock<Mutex<Registry>> = LazyLock::new(Default::default);

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    STREAMS.lock().unwrap_or_else(|e| e.into_inner())
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

/// What a stream's lock guards.
struct State {
    live: bool,
    /// Set for a live stream whose convolution is computed.
    convolver: Option<convolve::Convolver>,
}

pub struct Stream {
    frames: u32,
    channels: u32,
    /// Written under `state`'s lock, read by the title at any time.
    status: Box<UnsafeCell<Status>>,
    state: Mutex<State>,
}

impl Stream {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp { max_streams });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

/// Frees every stream, live or retired, of the connection at `owner`, after
/// any command running on it; returns how many.
fn release_streams(owner: usize) -> usize {
    let shells: Vec<*mut Stream> = {
        let mut registry = registry();
        let shells = registry
            .slots
            .values()
            .filter(|slot| slot.owner == owner)
            .map(|slot| slot.shell)
            .collect();
        registry.slots.retain(|_, slot| slot.owner != owner);
        registry.live_per_owner.remove(&owner);
        shells
    };
    for &shell in &shells {
        // SAFETY: made by `XDspActivate` and just taken out of the registry,
        // which owned it; nothing else frees it.
        let stream = unsafe { Box::from_raw(shell) };
        // wait out a command still running on it
        drop(stream.lock());
        drop(stream);
    }
    shells.len()
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    release_streams(dsp as usize);
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let (ir, ir_floats) = (desc.ir, desc.ir_floats);
    let convolver = if convolve_on() && kind == CONVOLUTION && channels == 1 && frames == 0x400 && !ir.is_null() {
        // SAFETY: the title's description says the impulse response holds this many floats.
        convolve::Convolver::new(unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) })
    } else {
        None
    };
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        computed = convolver.is_some(),
        "audio DSP stream activated"
    );
    let shell = Box::into_raw(Box::new(Stream {
        frames,
        channels,
        status: Box::new(UnsafeCell::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        })),
        state: Mutex::new(State {
            live: true,
            convolver,
        }),
    }));
    {
        let owner = dsp as usize;
        let mut registry = registry();
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let max_streams = unsafe { (*dsp).max_streams };
        let live = registry.live_per_owner.get(&owner).copied().unwrap_or(0);
        // A held shell keeps its address, so a new stream cannot land on one;
        // if it did, the slot is left alone rather than lost.
        let taken = registry.slots.contains_key(&(shell as usize));
        if live >= max_streams || taken {
            drop(registry);
            if taken {
                tracing::error!("audio DSP: a new stream landed on an address still held");
            }
            // SAFETY: just made, and registered nowhere.
            drop(unsafe { Box::from_raw(shell) });
            return E_OUTOFMEMORY;
        }
        *registry.live_per_owner.entry(owner).or_default() += 1;
        registry.slots.insert(
            shell as usize,
            Slot {
                owner,
                live: true,
                shell,
            },
        );
    }
    // SAFETY: checked non-null; the registry keeps the stream and its status
    // block until the connection is disconnected.
    unsafe {
        status.write((*shell).status.get());
        stream.write(shell);
    }
    S_OK
}

/// What a deactivate found.
#[derive(Debug, PartialEq, Eq)]
enum Retire {
    /// A live stream, now retired.
    Retired,
    /// A stream retired before.
    AlreadyRetired,
    /// No stream of a connected DSP.
    Unknown,
}

/// Marks the stream at `stream` retired and drops its convolution state once
/// a command running on it returns. Its shell and status block stay until
/// its connection is disconnected.
fn retire(stream: *mut Stream) -> Retire {
    let mut registry = registry();
    let Some(slot) = registry.slots.get_mut(&(stream as usize)) else {
        return Retire::Unknown;
    };
    if !slot.live {
        return Retire::AlreadyRetired;
    }
    slot.live = false;
    let (owner, shell) = (slot.owner, slot.shell);
    if let Some(live) = registry.live_per_owner.get_mut(&owner) {
        *live -= 1;
    }
    // SAFETY: held by the registry, whose lock is held, so not freed.
    let stream = unsafe { &*shell };
    let convolver = {
        let mut state = stream.lock();
        state.live = false;
        state.convolver.take()
    };
    drop(registry);
    drop(convolver);
    Retire::Retired
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    match retire(stream) {
        Retire::Retired => S_OK,
        Retire::AlreadyRetired => {
            static WARNED: AtomicBool = AtomicBool::new(false);
            warn_once(&WARNED, "audio DSP: a stream was deactivated again");
            S_OK
        }
        Retire::Unknown => {
            static WARNED: AtomicBool = AtomicBool::new(false);
            warn_once(
                &WARNED,
                "audio DSP: deactivate of a stream it does not hold",
            );
            E_INVALIDARG
        }
    }
}

/// Completes the command at once: its output block is the convolution where
/// it is computed, silence otherwise (and on a deactivated stream).
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, kept until its connection is
    // disconnected, and the title's command.
    let (stream, command) = unsafe { (&*stream, &*command) };
    let samples = (stream.frames * stream.channels) as usize;
    let mut state = stream.lock();
    let mut took = None;
    if !state.live {
        static WARNED: AtomicBool = AtomicBool::new(false);
        warn_once(
            &WARNED,
            "audio DSP: a command was submitted to a deactivated stream",
        );
    }
    if !command.output.is_null()
        && !command.input.is_null()
        && let Some(convolver) = state.convolver.as_mut()
    {
        // SAFETY: the title's input and output buffers each hold one block of the stream.
        let (input, output) = unsafe {
            (
                std::slice::from_raw_parts(command.input, samples),
                std::slice::from_raw_parts_mut(command.output, samples),
            )
        };
        let started = audio_diag::on().then(std::time::Instant::now);
        convolver.process(input, output, command.gains[0] * gain());
        took = started.map(|at| at.elapsed());
        report_stats();
    } else if !command.output.is_null() {
        // SAFETY: the title's output buffer holds one block of the stream.
        unsafe { std::ptr::write_bytes(command.output, 0, samples) };
    }
    let status = stream.status.get();
    // SAFETY: the stream's status block; only written under its lock, read by
    // title code on other threads.
    let next = unsafe {
        let next = std::ptr::read_volatile(&raw const (*status).submitted).wrapping_add(1);
        std::ptr::write_volatile(&raw mut (*status).submitted, next);
        std::ptr::write_volatile(&raw mut (*status).result, S_OK);
        std::ptr::write_volatile(&raw mut (*status).completed, next);
        next
    };
    drop(state);
    if let Some(took) = took {
        audio_diag::dsp(took);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicPtr;

    /// The registry is process-wide: a test that checks what it holds, or
    /// replays a freed address, runs alone among the DSP tests.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static SERIAL: Mutex<()> = Mutex::new(());
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn connect(max_streams: u32) -> (Vec<u8>, *mut Dsp) {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                max_streams,
                1,
                &mut dsp
            ),
            S_OK
        );
        (base, dsp)
    }

    /// A block transform: nothing computed, so cheap to activate.
    fn transform() -> StreamDesc {
        StreamDesc {
            kind: 2,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
        }
    }

    fn activate(dsp: *mut Dsp, desc: &StreamDesc) -> Result<(*const Status, *mut Stream), HRESULT> {
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        match XDspActivate(dsp, desc, &mut status, &mut stream) {
            S_OK => Ok((status, stream)),
            hr => Err(hr),
        }
    }

    /// Submits one block of `input` and returns the output and ticket.
    fn submit(stream: *mut Stream, input: &[f32]) -> (Vec<f32>, u32) {
        let mut output = vec![1f32; input.len()];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        (output, ticket)
    }

    /// The response of `a_mono_convolution_is_computed`: 0.5, two samples late.
    fn delayed_half() -> (Vec<f32>, StreamDesc) {
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        (ir, desc)
    }

    fn assert_delayed_half(input: &[f32], output: &[f32]) {
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain();
            assert!(
                (output[n] - want).abs() < 1e-4,
                "sample {n}: {} vs {want}",
                output[n]
            );
        }
    }

    fn ramp() -> Vec<f32> {
        (0..0x400).map(|i| (i % 7) as f32 / 7.0).collect()
    }

    /// A ramp with nothing at the Nyquist frequency: each value twice, so
    /// its alternating sum is 0. The response layout keeps no Nyquist bin,
    /// so the convolver leaves out that bin of the sum it transforms back,
    /// which holds every past block of the stream that the response
    /// reaches. For `delayed_half`, whose single impulse is as strong there
    /// as anywhere, that costs [`ramp`] 7e-5 a sample on a stream's first
    /// block and twice that on every later one, past the tolerance; this
    /// input costs nothing, so any block on a stream can be checked.
    fn paired_ramp() -> Vec<f32> {
        (0..0x400).map(|i| (i / 2 % 7) as f32 / 7.0).collect()
    }

    /// Whether `output` is silence or, from sample 2 on (the first two hold
    /// the end of the stream's previous block), `delayed_half`'s convolution
    /// of `input`.
    fn silence_or_delayed_half(input: &[f32], output: &[f32]) -> bool {
        output.iter().all(|&s| s == 0.0)
            || (2..0x400).all(|n| (output[n] - input[n - 2] * 0.5 * gain()).abs() < 1e-4)
    }

    fn held_by(dsp: *mut Dsp) -> usize {
        registry()
            .slots
            .values()
            .filter(|slot| slot.owner == dsp as usize)
            .count()
    }

    /// With `MACBOX_AUDIO_DIAG=1` each computed convolution is timed; the
    /// output is the same either way, and off nothing is counted.
    #[test]
    fn the_audio_diag_times_convolutions_and_changes_no_output() {
        let run = |on: bool| {
            let _switch = audio_diag::test_switch(on);
            let (_base, dsp) = connect(2);
            let (_ir, desc) = delayed_half();
            let (_, stream) = activate(dsp, &desc).unwrap();
            let before = audio_diag::peek();
            let outputs: Vec<Vec<f32>> = (0..3).map(|_| submit(stream, &paired_ramp()).0).collect();
            let after = audio_diag::peek();
            assert_eq!(XDspDisconnect(dsp), S_OK);
            (outputs, before, after)
        };
        let (off, before, after) = run(false);
        assert_eq!(before, after, "off, nothing is counted");
        let (on, before, after) = run(true);
        assert_eq!(on, off);
        // Other tests convolve meanwhile, and count while it is on.
        assert!(after.dsp_calls - before.dsp_calls >= 3);
        assert!(after.dsp_us_max <= after.dsp_us_sum);
    }

    #[test]
    fn a_second_deactivate_keeps_the_count_exact() {
        let _serial = serial();
        let (_base, dsp) = connect(4);
        let streams: Vec<_> = (0..4)
            .map(|_| activate(dsp, &transform()).unwrap().1)
            .collect();
        assert_eq!(activate(dsp, &transform()), Err(E_OUTOFMEMORY));
        assert_eq!(XDspDeactivate(streams[0]), S_OK);
        // The second deactivate is reported and answered as the first was,
        // and does not give back a second slot.
        assert_eq!(retire(streams[0]), Retire::AlreadyRetired);
        assert_eq!(XDspDeactivate(streams[0]), S_OK);
        let again = activate(dsp, &transform()).unwrap().1;
        assert_eq!(activate(dsp, &transform()), Err(E_OUTOFMEMORY));
        for &stream in &streams[1..] {
            assert_eq!(XDspDeactivate(stream), S_OK);
        }
        assert_eq!(XDspDeactivate(again), S_OK);
        assert_eq!(
            (0..4)
                .filter(|_| activate(dsp, &transform()).is_ok())
                .count(),
            4
        );
        assert_eq!(activate(dsp, &transform()), Err(E_OUTOFMEMORY));
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_stale_deactivate_leaves_the_next_stream_alone() {
        let _serial = serial();
        let (_base, dsp) = connect(4);
        let (_ir, desc) = delayed_half();
        let (_, a) = activate(dsp, &desc).unwrap();
        assert_eq!(XDspDeactivate(a), S_OK);
        let (status_c, c) = activate(dsp, &desc).unwrap();
        // A's shell is still held, so C cannot be given its address.
        assert_ne!(c, a);
        assert_eq!(XDspDeactivate(a), S_OK);
        let input = ramp();
        let (output, ticket) = submit(c, &input);
        assert_delayed_half(&input, &output);
        // SAFETY: C's status block.
        assert_eq!(unsafe { (*status_c).completed }, ticket);
        assert_eq!(XDspDeactivate(c), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_submit_after_deactivate_is_silence() {
        let _serial = serial();
        let (_base, dsp) = connect(4);
        let (_ir, desc) = delayed_half();
        let (status, stream) = activate(dsp, &desc).unwrap();
        let input = ramp();
        let (output, first) = submit(stream, &input);
        assert_delayed_half(&input, &output);
        assert_eq!(XDspDeactivate(stream), S_OK);
        let (output, second) = submit(stream, &input);
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(second, first.wrapping_add(1));
        // SAFETY: the status block stays readable until disconnect.
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
        assert_eq!((completed, result), (second, S_OK));
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn concurrent_deactivates_retire_once() {
        let _serial = serial();
        let (_base, dsp) = connect(2);
        for threads in [2, 4, 8] {
            let stream = AtomicPtr::new(activate(dsp, &transform()).unwrap().1);
            let barrier = Barrier::new(threads);
            let retired = std::thread::scope(|scope| {
                let runs: Vec<_> = (0..threads)
                    .map(|_| {
                        scope.spawn(|| {
                            barrier.wait();
                            retire(stream.load(Ordering::Relaxed))
                        })
                    })
                    .collect();
                runs.into_iter()
                    .map(|run| run.join().unwrap())
                    .filter(|r| *r == Retire::Retired)
                    .count()
            });
            assert_eq!(retired, 1, "{threads} threads");
        }
        // two slots, both given back exactly once
        assert!(activate(dsp, &transform()).is_ok() && activate(dsp, &transform()).is_ok());
        assert_eq!(activate(dsp, &transform()), Err(E_OUTOFMEMORY));
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    /// Blocks after a stream's first carry its past ones in: from sample 2
    /// on, each is the convolution of its own block, and samples 0 and 1
    /// end the block before.
    #[test]
    fn later_blocks_of_a_stream_keep_the_convolution() {
        let _serial = serial();
        let (_base, dsp) = connect(2);
        let (_ir, desc) = delayed_half();
        let (_, stream) = activate(dsp, &desc).unwrap();
        let input = paired_ramp();
        for block in 0..4 {
            let (output, _) = submit(stream, &input);
            assert_delayed_half(&input, &output);
            let carried = if block == 0 { [0.0; 2] } else { [input[0x3fe], input[0x3ff]] };
            for n in 0..2 {
                let want = carried[n] * 0.5 * gain();
                assert!((output[n] - want).abs() < 1e-4, "block {block} sample {n}: {} vs {want}", output[n]);
            }
        }
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn submits_race_deactivates_and_activates() {
        let _serial = serial();
        let (_base, dsp) = connect(2);
        let (_ir, desc) = delayed_half();
        let current = AtomicPtr::new(activate(dsp, &desc).unwrap().1);
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let submitter = scope.spawn(|| {
                // How many blocks land on a stream before it is retired
                // depends on the threads' timing, so the input is one that
                // a stream's first and later blocks convolve alike.
                let input = paired_ramp();
                let mut blocks = 0;
                while !done.load(Ordering::Relaxed) || blocks < 64 {
                    let (output, _) = submit(current.load(Ordering::Acquire), &input);
                    // either the convolution or, once retired, silence
                    assert!(silence_or_delayed_half(&input, &output), "block {blocks}: {:?}", &output[..8]);
                    blocks += 1;
                }
            });
            for _ in 0..200 {
                let (_, next) = activate(dsp, &desc).unwrap();
                let old = current.swap(next, Ordering::AcqRel);
                assert_eq!(XDspDeactivate(old), S_OK);
            }
            done.store(true, Ordering::Relaxed);
            submitter.join().unwrap();
        });
        assert_eq!(held_by(dsp), 201);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn churn_keeps_the_limit_and_a_small_shell() {
        let _serial = serial();
        let (_base, dsp) = connect(8);
        const CHURN: usize = 100_000;
        for _ in 0..CHURN {
            let (_, stream) = activate(dsp, &transform()).unwrap();
            assert_eq!(XDspDeactivate(stream), S_OK);
        }
        assert_eq!(
            (0..8)
                .filter(|_| activate(dsp, &transform()).is_ok())
                .count(),
            8
        );
        assert_eq!(activate(dsp, &transform()), Err(E_OUTOFMEMORY));
        // What a retired stream keeps: its shell, its status block and its
        // registry entry. The convolution state is gone.
        let entry = size_of::<usize>() + size_of::<Slot>();
        let kept = size_of::<Stream>() + size_of::<Status>() + entry;
        assert!(kept <= 256, "{kept} bytes per retired stream");
        assert_eq!(held_by(dsp), CHURN + 8);
        assert_eq!(release_streams(dsp as usize), CHURN + 8);
        assert_eq!(held_by(dsp), 0);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_deactivate_after_disconnect_is_refused() {
        let _serial = serial();
        let (_base, dsp) = connect(2);
        let (_, stream) = activate(dsp, &transform()).unwrap();
        assert_eq!(XDspDisconnect(dsp), S_OK);
        assert_eq!(retire(stream), Retire::Unknown);
        assert_eq!(XDspDeactivate(stream), E_INVALIDARG);
    }

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let _serial = serial();
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_mono_convolution_is_computed() {
        let _serial = serial();
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), 0x10_0000, 24, 0x80, 1, &mut dsp), S_OK);
        // a response of one sample, 0.5, two samples late
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let input: Vec<f32> = (0..0x400).map(|i| (i % 7) as f32 / 7.0).collect();
        let mut output = vec![0f32; 0x400];
        let command = Command { gains: [1.0, 1.0], input: input.as_ptr(), output: output.as_mut_ptr(), reserved: 0 };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain();
            assert!((output[n] - want).abs() < 1e-4, "sample {n}: {} vs {want}", output[n]);
        }
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
