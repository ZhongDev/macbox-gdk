//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out,
//! and its sample-rate converter (Opus decoded then converted, or float PCM
//! converted; [`super::apu_convert`]), driven by a pitch that ramps toward a
//! target.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. We decode each command when it is queued, so its result is ready
//! at once; the order of results is the order of commands. With
//! `MACBOX_APU_WORKERS=<n>` the commands run on `n` threads of ours instead,
//! each stream's on one of them in the order queued, and a result is ready
//! once its worker has run it. Results still come out in command order: a
//! ready result waits for those queued before it.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::apu_convert::{self, Converter};
use super::audio_diag;
use super::xasync::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds: plain decoding, decoding then converting, and
/// converting the title's float PCM.
const DECODE_OPUS: u32 = 1;
const DECODE_CONVERT_OPUS: u32 = 2;
const CONVERT_PCM: u32 = 3;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command options: signal the connection's event when the result is ready;
/// give out converted frames without waiting for a whole output; (with a
/// reset) reset the decoder only, keeping what the converter holds.
const SIGNAL: u32 = 1;
const FLUSH: u32 = 2;
const RESET_DECODER: u32 = 4;
/// Connect options.
const DEINTERLEAVED_INPUT: u32 = 2;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    per_stream: u32,
    shape: Shape,
    state: Arc<Mutex<State>>,
    /// The worker threads (`MACBOX_APU_WORKERS`), stream `n` on worker
    /// `n % workers.len()`; none, and each command runs in the title's call.
    workers: Vec<Worker>,
}

/// What a connection does with each command: its processing kind, its
/// connect options, and the frames of each converted output.
#[derive(Clone, Copy)]
struct Shape {
    process: u32,
    options: u32,
    chunk: usize,
}

/// An active stream: its Opus decoder (decoding kinds) and its converter
/// (converting kinds).
struct Stream {
    decoder: Option<OpusDecoder>,
    converter: Option<Converter>,
}

/// The streams one thread runs commands for: all of a connection's with no
/// workers (under the connection's lock), else a worker's share.
struct Decoders {
    streams: Vec<Option<Stream>>,
    /// Decoders of deactivated streams, kept for the next activation of as
    /// many channels: a decoder holds about 150 KB of buffers, and making
    /// and freeing one takes the process heap's lock several times on the
    /// title's thread. At most one per stream.
    spare: Vec<OpusDecoder>,
    /// Where a packet decodes before its frames are copied out: the
    /// longest packet of two channels, made once per connection rather
    /// than once per packet.
    scratch: Vec<f32>,
}

impl Decoders {
    fn new(streams: usize) -> Decoders {
        Decoders {
            streams: (0..streams).map(|_| None).collect(),
            spare: Vec::new(),
            scratch: if streams == 0 {
                Vec::new()
            } else {
                vec![0.0; MAX_FRAMES * 2]
            },
        }
    }
}

/// A queued command's result, or the place kept for it while a worker
/// runs the command.
struct Pending {
    result: ApuResult,
    ready: bool,
}

struct State {
    /// The streams, with no workers; empty with them.
    decoders: Decoders,
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    /// In command order. Only the ready ones at the front can be dequeued.
    results: VecDeque<Pending>,
    /// The ready results at the front of `results`.
    ready: usize,
    /// Results dequeued since the connection was made: with the length of
    /// `results`, where a command's result goes.
    popped: u64,
    commands: u32,
    dequeued: u32,
}

impl State {
    /// Counts the results at the front that became ready; whether one of
    /// them asked for the connection's event.
    fn release(&mut self) -> bool {
        let mut signal = false;
        while let Some(pending) = self.results.get(self.ready)
            && pending.ready
        {
            signal |= { pending.result.id.options } & SIGNAL != 0;
            self.ready += 1;
        }
        signal
    }
}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    lock_state(&c.state)
}

/// One worker: where its commands go, and its thread.
struct Worker {
    jobs: Option<mpsc::Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

/// A command as the title queued it, copied out of its memory.
enum Command {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset,
    Notify,
    Process(Process),
}

/// A command for a worker, and the number of its result.
struct Job {
    id: CommandId,
    command: Command,
    serial: u64,
}

// SAFETY: the pointers of a process command are the title's buffers in the
// connection's memory, which outlives the workers (`XApuDisconnect` joins
// them first); the title keeps them for the command until its result.
unsafe impl Send for Job {}

/// `MACBOX_APU_WORKERS=<n>`, read once: commands run on `n` threads of
/// ours (at most 8) instead of in the title's call. 0, the default, keeps
/// them in the title's call.
fn apu_workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        let Ok(value) = std::env::var("MACBOX_APU_WORKERS") else {
            return 0;
        };
        match value.trim().parse::<usize>() {
            Ok(n) => n.min(8),
            Err(_) => {
                tracing::warn!(value, "MACBOX_APU_WORKERS is a count; none used");
                0
            }
        }
    })
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    connect_with(input, output, handle, apu_convert::enabled(), apu_workers())
}

/// `XApuConnect`, the converting kinds served when `converting` is set
/// (`MACBOX_APU_CONVERT=0`: refused, as before), with `workers` worker
/// threads.
fn connect_with(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
    converting: bool,
    workers: usize,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    let known = match input.process {
        DECODE_OPUS => true,
        DECODE_CONVERT_OPUS | CONVERT_PCM => converting,
        _ => false,
    };
    if !known {
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    // Converted outputs come in one of these sizes; decoding alone has none.
    let sized = match input.process {
        DECODE_OPUS => input.frames_per_output == 0,
        _ => matches!(input.frames_per_output, 256 | 480 | 512 | 960 | 1024),
    };
    if !sized {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    let shape = Shape {
        process: input.process,
        options: input.options,
        chunk: input.frames_per_output as usize,
    };
    let state = Arc::new(Mutex::new(State {
        decoders: Decoders::new(if workers == 0 { streams } else { 0 }),
        queued: vec![0; streams],
        results: VecDeque::new(),
        ready: 0,
        popped: 0,
        commands: 0,
        dequeued: 0,
    }));
    let workers = match spawn_workers(workers, streams, shape, event, &state) {
        Ok(workers) => workers,
        Err(error) => {
            tracing::error!(%error, "audio decoder: a worker did not start; commands run in the title's calls");
            lock_state(&state).decoders = Decoders::new(streams);
            Vec::new()
        }
    };
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        process = input.process,
        frames_per_output = input.frames_per_output,
        workers = workers.len(),
        "audio decoder connected"
    );
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        per_stream: input.commands_per_stream,
        shape,
        state,
        workers,
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

fn lock_state(state: &Mutex<State>) -> std::sync::MutexGuard<'_, State> {
    state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts `count` workers for a connection of `streams` streams; none if
/// one does not start (those started end with their senders dropped).
fn spawn_workers(
    count: usize,
    streams: usize,
    shape: Shape,
    event: HANDLE,
    state: &Arc<Mutex<State>>,
) -> std::io::Result<Vec<Worker>> {
    let mut workers = Vec::with_capacity(count);
    for n in 0..count {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let state = Arc::clone(state);
        // The event outlives the workers (`XApuDisconnect` joins them first).
        let event = event as usize;
        let thread = std::thread::Builder::new()
            .name(format!("macbox APU worker {n}"))
            .spawn(move || {
                // Stream `s` is this worker's `s / count`.
                let mut decoders = Decoders::new(streams.div_ceil(count));
                while let Ok(job) = inbox.recv() {
                    let local = job.id.stream as usize / count;
                    let ran = run_caught(job.id, || {
                        execute(&mut decoders, local, shape, job.id, &job.command)
                    });
                    let (result, took) = ran.unwrap_or_else(|failed| {
                        // A stream whose command panicked is not run again
                        // in the state it left.
                        decoders.streams[local] = None;
                        (failed, None)
                    });
                    let signal = {
                        let mut state = lock_state(&state);
                        let at = (job.serial - state.popped) as usize;
                        state.results[at] = Pending {
                            result,
                            ready: true,
                        };
                        state.release()
                    };
                    if signal && event != 0 {
                        // SAFETY: the connection's event, open until its
                        // workers are joined.
                        unsafe { SetEvent(event as HANDLE) };
                    }
                    if let Some(took) = took {
                        audio_diag::opus(took);
                    }
                }
            });
        match thread {
            Ok(thread) => workers.push(Worker {
                jobs: Some(jobs),
                thread: Some(thread),
            }),
            Err(error) => {
                stop_workers(&mut workers);
                return Err(error);
            }
        }
    }
    Ok(workers)
}

/// Ends the workers after the commands they hold.
fn stop_workers(workers: &mut [Worker]) {
    for worker in workers.iter_mut() {
        worker.jobs = None;
    }
    for worker in workers.iter_mut() {
        if let Some(thread) = worker.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A result for command `id`, nothing done yet.
fn new_result(id: CommandId) -> ApuResult {
    ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    }
}

/// Runs a worker's command `id`. A panic fails that command (`Err`, with
/// `E_FAIL` in its result) instead of ending the worker, whose streams'
/// commands would otherwise stay queued with no result, their queues full
/// for good.
fn run_caught(
    id: CommandId,
    job: impl FnOnce() -> (ApuResult, Option<Duration>),
) -> Result<(ApuResult, Option<Duration>), ApuResult> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).map_err(|_| {
        let (stream, kind) = (id.stream, id.kind);
        tracing::warn!(stream, kind, "audio decoder: a command panicked; it fails");
        ApuResult {
            error: E_FAIL,
            ..new_result(id)
        }
    })
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let mut connection = unsafe { Box::from_raw(handle) };
    // The workers' commands write into the memory and signal the event.
    stop_workers(&mut connection.workers);
    if !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

/// The command at `command`, copied out of the title's memory; `None` for
/// a kind this does not know.
fn read_command(command: *const CommandId, kind: u32) -> Option<Command> {
    Some(match kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let activate = unsafe { command.cast::<Activate>().read_unaligned() };
            Command::Activate {
                channels: activate.channels,
                start_pitch: activate.start_pitch,
            }
        }
        DEACTIVATE => Command::Deactivate,
        RESET => Command::Reset,
        NOTIFY => Command::Notify,
        // SAFETY: a process command is this struct.
        PROCESS => Command::Process(unsafe { command.cast::<Process>().read_unaligned() }),
        _ => return None,
    })
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let mut state = lock(connection);
    let stream = id.stream as usize;
    if stream >= state.queued.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let Some(command) = read_command(command, id.kind) else {
        return INVALID_COMMAND;
    };
    let mut took = None;
    if connection.workers.is_empty() {
        let (result, time) = execute(&mut state.decoders, stream, connection.shape, id, &command);
        took = time;
        state.results.push_back(Pending {
            result,
            ready: true,
        });
    } else {
        // The worker can deliver only once this lock is released, so the
        // place kept for the result is there by then.
        let serial = state.popped + state.results.len() as u64;
        let worker = &connection.workers[stream % connection.workers.len()];
        let job = Job {
            id,
            command,
            serial,
        };
        if !worker
            .jobs
            .as_ref()
            .is_some_and(|jobs| jobs.send(job).is_ok())
        {
            tracing::warn!(stream, "audio decoder: a worker is gone; command refused");
            return E_FAIL;
        }
        state.results.push_back(Pending {
            result: new_result(id),
            ready: false,
        });
    }
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    let signal = state.release();
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.commands) };
    }
    if signal && !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { SetEvent(connection.event) };
    }
    drop(state);
    if let Some(took) = took {
        audio_diag::opus(took);
    }
    S_OK
}

/// Runs command `id` on stream `local` of `decoders`; its result, and how
/// long a process command took when `MACBOX_AUDIO_DIAG` is on.
fn execute(
    decoders: &mut Decoders,
    local: usize,
    shape: Shape,
    id: CommandId,
    command: &Command,
) -> (ApuResult, Option<Duration>) {
    let mut result = new_result(id);
    let mut took = None;
    let Decoders {
        streams,
        spare,
        scratch,
    } = decoders;
    let most_spares = streams.len();
    let slot = &mut streams[local];
    match *command {
        Command::Activate {
            channels,
            start_pitch,
        } => {
            let stream = id.stream;
            tracing::debug!(stream, channels, "Opus stream activated");
            result.error = if slot.is_some() {
                ALREADY_ACTIVE
            } else if !(1..=2).contains(&channels) {
                E_INVALIDARG
            } else {
                let process = shape.process;
                let decoder = if process == CONVERT_PCM {
                    Ok(None)
                } else {
                    // A kept decoder, reset to what a new one is (opus-pure's
                    // reset is that, in place).
                    let kept = spare
                        .iter()
                        .rposition(|d| d.channels() == channels as usize)
                        .map(|i| spare.swap_remove(i))
                        .and_then(|mut d| d.reset_state().is_ok().then_some(d));
                    kept.map_or_else(|| OpusDecoder::new(48_000, channels as usize), Ok)
                        .map(Some)
                };
                match decoder {
                    Ok(decoder) => {
                        let converter = (process != DECODE_OPUS).then(|| {
                            Converter::new(channels as usize, start_pitch, apu_convert::filter())
                        });
                        *slot = Some(Stream { decoder, converter });
                        S_OK
                    }
                    Err(_) => E_INVALIDARG,
                }
            };
        }
        Command::Deactivate => {
            if let Some(Stream {
                decoder: Some(d), ..
            }) = slot.take()
                && spare.len() < most_spares
            {
                spare.push(d);
            }
        }
        Command::Reset => {
            if let Some(Stream { decoder, converter }) = slot {
                if let Some(d) = decoder {
                    let _ = d.reset_state();
                }
                if let Some(c) = converter
                    && id.options & RESET_DECODER == 0
                {
                    c.reset();
                }
            }
        }
        Command::Notify => {}
        Command::Process(ref command) => {
            let started = audio_diag::on().then(Instant::now);
            match slot {
                Some(Stream {
                    decoder: Some(d),
                    converter: None,
                }) => process(d, scratch, shape.options, command, &mut result),
                Some(Stream {
                    decoder,
                    converter: Some(c),
                }) => convert(decoder.as_mut(), c, scratch, shape, command, &mut result),
                _ => result.error = INVALID_STREAM,
            }
            took = started.map(|at| at.elapsed());
        }
    }
    (result, took)
}

/// Decodes one packet into `scratch`, returning the frames decoded, or
/// `None` for a bad packet.
fn decode(decoder: &mut OpusDecoder, scratch: &mut [f32], packet: &[u8]) -> Option<usize> {
    let channels = decoder.channels();
    let pcm = &mut scratch[..MAX_FRAMES * channels];
    // Zeroed as far as the packet decodes, as the fresh buffer each packet
    // used to get was: the decoder adds into its output on some mode
    // changes, and only those samples are kept.
    let span = opus_pure::packet::samples(packet, 48_000).map_or(MAX_FRAMES, |n| n.min(MAX_FRAMES));
    pcm[..span * channels].fill(0.0);
    let decoded = decoder.decode(packet, MAX_FRAMES, pcm).ok()?;
    debug_assert!(decoded <= span, "decoded past the packet");
    Some(decoded)
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut OpusDecoder,
    scratch: &mut [f32],
    options: u32,
    command: &Process,
    result: &mut ApuResult,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let Some(decoded) = decode(decoder, scratch, packet) else {
        result.error = BAD_PACKET;
        return;
    };
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &scratch[first * channels..(first + frames) * channels];
    let bytes = frames * channels * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

/// One command of a converting kind: its frames (an Opus packet decoded,
/// from `first_frame` on and at most `frame_count` of them, or the title's
/// float PCM) go into the converter, and a whole output of converted frames
/// comes out once there is one (with `FLUSH`, what there is). An empty
/// input only drains: no packet is decoded, so the decoder does not
/// conceal a lost one.
fn convert(
    decoder: Option<&mut OpusDecoder>,
    converter: &mut Converter,
    scratch: &mut [f32],
    shape: Shape,
    command: &Process,
    result: &mut ApuResult,
) {
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if output.is_null() || (input_length > 0 && input.is_null()) {
        result.error = E_INVALIDARG;
        return;
    }
    if input_length > 0 {
        // SAFETY: the title's input in its connection memory, read before
        // its output is written.
        let bytes = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
        match decoder {
            Some(d) => {
                let channels = d.channels();
                let Some(decoded) = decode(d, scratch, bytes) else {
                    result.error = BAD_PACKET;
                    return;
                };
                let first = (command.first_frame as usize).min(decoded);
                let frames = (decoded - first).min(command.frame_count as usize);
                converter.push_frames(&scratch[first * channels..(first + frames) * channels]);
            }
            None => converter.push_pcm(bytes, shape.options & DEINTERLEAVED_INPUT != 0),
        }
    }
    // SAFETY: the title's output buffer of `output_length` bytes, written
    // as bytes: it need not be aligned.
    let out = unsafe { std::slice::from_raw_parts_mut(output, output_length as usize) };
    let given = converter.convert(
        command.target_pitch,
        command.pitch_ramp,
        command.id.options & FLUSH != 0,
        shape.chunk,
        shape.options & DEINTERLEAVED_OUTPUT != 0,
        out,
    );
    result.frames = given.frames;
    result.output_length = given.output_length;
    result.state = given.state;
    result.state_data = given.state_data;
    result.pitch = converter.pitch;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &*handle });
    if state.ready == 0 {
        return PENDING_RESULTS;
    }
    let Some(Pending { result, .. }) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    state.ready -= 1;
    state.popped += 1;
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    if audio_diag::on() {
        audio_diag::poll();
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.ready as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let decoded = unsafe { res.assume_init() };
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// Packets that move between SILK, hybrid and CELT and between frame
    /// sizes, of a tone with noise, for `channels` channels.
    fn mode_changing_packets(channels: usize) -> Vec<Vec<u8>> {
        use opus_pure::{Bandwidth, Signal};
        let mut encoder = OpusEncoder::new(48_000, channels, Application::Audio).unwrap();
        // (signal, bandwidth, bits per second, frame in samples)
        let modes = [
            (Signal::Voice, Bandwidth::Wideband, 12_000, 960),
            (Signal::Voice, Bandwidth::Fullband, 32_000, 960),
            (Signal::Music, Bandwidth::Fullband, 96_000, 480),
            (Signal::Voice, Bandwidth::Narrowband, 10_000, 1920),
            (Signal::Music, Bandwidth::Fullband, 64_000, 960),
            (Signal::Voice, Bandwidth::Superwideband, 24_000, 960),
            (Signal::Voice, Bandwidth::Wideband, 16_000, 2880),
            (Signal::Music, Bandwidth::Fullband, 128_000, 240),
        ];
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut t = 0usize;
        let mut packets = Vec::new();
        for round in 0..3 {
            for &(signal, bandwidth, rate, frames) in &modes {
                encoder.signal_type = Some(signal);
                encoder.force_bandwidth = Some(bandwidth);
                encoder.bitrate_bps = rate + round * 4000;
                let pcm: Vec<f32> = (0..frames * channels)
                    .map(|i| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let n = (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                        let at = (t + i / channels) as f32 / 48_000.0;
                        let f = if i % channels == 0 { 330.0 } else { 523.0 };
                        (at * f * std::f32::consts::TAU).sin() * 0.4 + n * 0.1
                    })
                    .collect();
                t += frames;
                let mut packet = vec![0u8; 4000];
                let n = encoder.encode(&pcm, frames, &mut packet).unwrap();
                packet.truncate(n);
                packets.push(packet);
            }
        }
        // The TOC byte's configuration: 0-11 SILK, 12-15 hybrid, 16-31 CELT.
        let modes =
            |range: std::ops::Range<u8>| packets.iter().any(|p| range.contains(&(p[0] >> 3)));
        assert!(
            modes(0..12) && modes(12..16) && modes(16..32),
            "SILK, hybrid and CELT"
        );
        packets
    }

    /// A connection of `streams` streams, eight commands each.
    fn connect(streams: u32, options: u32) -> (*mut Connection, *mut u8) {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams,
            commands_per_stream: 8,
            memory: 0x8_0000,
            frames_per_output: 0,
            options,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        (handle, output.memory.cast())
    }

    /// Queues a command and takes its result.
    fn run(handle: *mut Connection, command: *const CommandId) -> ApuResult {
        assert_eq!(
            XApuEnqueueCommand(handle, command, std::ptr::null_mut()),
            S_OK
        );
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written by `XApuDequeueResult`.
        unsafe { result.assume_init() }
    }

    fn activate(handle: *mut Connection, stream: u32, channels: u32) -> HRESULT {
        let activate = Activate {
            id: id(ACTIVATE, stream),
            channels,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        run(handle, (&raw const activate).cast()).error
    }

    fn deactivate(handle: *mut Connection, stream: u32) {
        let command = id(DEACTIVATE, stream);
        assert_eq!({ run(handle, &command).error }, S_OK);
    }

    /// Decodes `packet` on `stream`, keeping frames `first..first + count`,
    /// and returns the bytes written.
    fn decode_packet(
        handle: *mut Connection,
        base: *mut u8,
        stream: u32,
        packet: &[u8],
        first: u32,
        count: u32,
    ) -> Vec<u8> {
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, packet.len()) };
        let out = base.wrapping_add(0x1_0000);
        let command = Process {
            id: id(PROCESS, stream),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: first,
            frame_count: count,
            input_length: packet.len() as u32,
            input: base,
            output_length: 0x6_0000,
            output: out,
        };
        let result = run(handle, (&raw const command).cast());
        let (error, length) = (result.error, result.output_length);
        assert_eq!(error, S_OK);
        // SAFETY: the decoder wrote `length` bytes there.
        unsafe { std::slice::from_raw_parts(out, length as usize) }.to_vec()
    }

    /// What a packet gave when each had a new zeroed buffer: a decoder of
    /// its own, every frame kept as the command asks, interleaved or not.
    fn reference(
        decoder: &mut OpusDecoder,
        packet: &[u8],
        first: usize,
        count: usize,
        deinterleaved: bool,
    ) -> Vec<u8> {
        let channels = decoder.channels();
        let mut pcm = vec![0f32; MAX_FRAMES * channels];
        let decoded = decoder.decode(packet, MAX_FRAMES, &mut pcm).unwrap();
        let first = first.min(decoded);
        let frames = (decoded - first).min(count);
        let kept = &pcm[first * channels..(first + frames) * channels];
        if deinterleaved && channels == 2 {
            let (left, right): (Vec<f32>, Vec<f32>) =
                kept.as_chunks::<2>().0.iter().map(|f| (f[0], f[1])).unzip();
            left.iter()
                .chain(&right)
                .flat_map(|s| s.to_le_bytes())
                .collect()
        } else {
            kept.iter().flat_map(|s| s.to_le_bytes()).collect()
        }
    }

    /// A connection decodes every packet into one buffer it keeps: with
    /// that buffer full of NaN before each packet, SILK, hybrid and CELT
    /// packets and the changes between them, mono and stereo, interleaved
    /// and not, trimmed or whole, come out bit for bit as they did into a
    /// new zeroed buffer each.
    #[test]
    fn a_kept_scratch_decodes_bit_for_bit_like_a_fresh_one() {
        for channels in [1u32, 2] {
            let packets = mode_changing_packets(channels as usize);
            for options in [0, DEINTERLEAVED_OUTPUT] {
                let (handle, base) = connect(2, options);
                assert_eq!(activate(handle, 1, channels), S_OK);
                let mut fresh = OpusDecoder::new(48_000, channels as usize).unwrap();
                for (n, packet) in packets.iter().enumerate() {
                    // SAFETY: a connection from `connect`.
                    lock(unsafe { &*handle }).decoders.scratch.fill(f32::NAN);
                    let (first, count) = match n % 4 {
                        0 => (0, u32::MAX),
                        1 => (120, 600),
                        2 => (0, 100),
                        _ => (5000, 10),
                    };
                    let got = decode_packet(handle, base, 1, packet, first, count);
                    let deinterleaved = options != 0;
                    let want = reference(
                        &mut fresh,
                        packet,
                        first as usize,
                        count as usize,
                        deinterleaved,
                    );
                    assert_eq!(
                        got, want,
                        "channels {channels} options {options} packet {n}"
                    );
                }
                assert_eq!(XApuDisconnect(handle), S_OK);
            }
        }
    }

    /// A stream activated again takes a kept decoder of its channel count,
    /// and decodes as a stream of a new connection does; the scratch
    /// buffer stays the same allocation throughout.
    #[test]
    fn a_kept_decoder_decodes_as_a_new_one() {
        for channels in [1u32, 2] {
            let packets = mode_changing_packets(channels as usize);
            let (handle, base) = connect(4, 0);
            // SAFETY: a connection from `connect`.
            let connection = unsafe { &*handle };
            let scratch = |c: &Connection| {
                let state = lock(c);
                (
                    state.decoders.scratch.as_ptr(),
                    state.decoders.scratch.capacity(),
                )
            };
            let before = scratch(connection);
            assert_eq!(activate(handle, 0, channels), S_OK);
            for packet in &packets[..9] {
                decode_packet(handle, base, 0, packet, 0, u32::MAX);
            }
            deactivate(handle, 0);
            assert_eq!(lock(connection).decoders.spare.len(), 1);
            // Another channel count leaves it; the same one takes it.
            assert_eq!(activate(handle, 2, 3 - channels), S_OK);
            assert_eq!(lock(connection).decoders.spare.len(), 1);
            assert_eq!(activate(handle, 3, channels), S_OK);
            assert!(lock(connection).decoders.spare.is_empty());

            let (other, other_base) = connect(1, 0);
            assert_eq!(activate(other, 0, channels), S_OK);
            for (n, packet) in packets.iter().enumerate() {
                let kept = decode_packet(handle, base, 3, packet, 0, u32::MAX);
                let new = decode_packet(other, other_base, 0, packet, 0, u32::MAX);
                assert_eq!(kept, new, "channels {channels} packet {n}");
            }
            // RESET, as before, starts the stream over as well.
            let reset = id(RESET, 3);
            assert_eq!({ run(handle, &reset).error }, S_OK);
            let (third, third_base) = connect(1, 0);
            assert_eq!(activate(third, 0, channels), S_OK);
            for packet in &packets[..6] {
                let kept = decode_packet(handle, base, 3, packet, 0, u32::MAX);
                let new = decode_packet(third, third_base, 0, packet, 0, u32::MAX);
                assert_eq!(kept, new, "channels {channels} after a reset");
            }
            assert_eq!(scratch(connection), before);
            for h in [handle, other, third] {
                assert_eq!(XApuDisconnect(h), S_OK);
            }
        }
    }

    /// With `MACBOX_AUDIO_DIAG=1` each Opus command is timed and each
    /// result poll counted; what is decoded is the same bytes as with it
    /// off, which times and counts nothing.
    #[test]
    fn the_audio_diag_times_opus_commands_and_changes_no_output() {
        let packets = mode_changing_packets(2);
        let decode_all = |on: bool| {
            let _switch = audio_diag::test_switch(on);
            let (handle, base) = connect(1, 0);
            assert_eq!(activate(handle, 0, 2), S_OK);
            let before = audio_diag::peek();
            let out: Vec<Vec<u8>> = packets
                .iter()
                .map(|p| decode_packet(handle, base, 0, p, 0, u32::MAX))
                .collect();
            for _ in 0..3 {
                XApuGetResultCount(handle, std::ptr::null_mut());
            }
            let after = audio_diag::peek();
            assert_eq!(XApuDisconnect(handle), S_OK);
            (out, before, after)
        };
        let (off, before, after) = decode_all(false);
        assert_eq!(before, after, "off, nothing is counted");
        let (on, before, after) = decode_all(true);
        assert_eq!(on, off);
        // Other tests decode meanwhile, and count while it is on.
        assert!(after.opus_calls - before.opus_calls >= packets.len() as u64);
        assert!(after.opus_us_max <= after.opus_us_sum);
        assert!(after.polls - before.polls >= 3);
    }

    /// A connection keeps at most one decoder per stream, whatever the
    /// channel counts of the streams activated and deactivated.
    #[test]
    fn kept_decoders_are_bounded_by_the_streams() {
        let (handle, _) = connect(3, 0);
        // SAFETY: a connection from `connect`.
        let connection = unsafe { &*handle };
        for round in 0..6u32 {
            for stream in 0..3 {
                let channels = 1 + (stream + round) % 2;
                assert_eq!(activate(handle, stream, channels), S_OK);
            }
            for stream in 0..3 {
                deactivate(handle, stream);
            }
            assert!(lock(connection).decoders.spare.len() <= 3);
        }
        assert_eq!(lock(connection).decoders.spare.len(), 3);
        // One over: the stream activated takes one and its deactivate frees
        // it instead of keeping a fourth.
        let extra = OpusDecoder::new(48_000, 2).unwrap();
        lock(connection).decoders.spare.push(extra);
        assert_eq!(activate(handle, 0, 1), S_OK);
        assert_eq!(lock(connection).decoders.spare.len(), 3);
        deactivate(handle, 0);
        assert_eq!(lock(connection).decoders.spare.len(), 3);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
    /// A connection of the kind `process` converting into outputs of
    /// `chunk` frames, four commands per stream.
    fn connect_kind(process: u32, chunk: u32, options: u32) -> (*mut Connection, *mut u8) {
        let input = ConnectInput {
            process,
            streams: 2,
            commands_per_stream: 4,
            memory: 0x8_0000,
            frames_per_output: chunk,
            options,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(
            connect_with(&input, &mut output, &mut handle, true, 0),
            S_OK
        );
        (handle, output.memory.cast())
    }

    fn activate_at(handle: *mut Connection, stream: u32, channels: u32, pitch: f32) -> HRESULT {
        let activate = Activate {
            id: id(ACTIVATE, stream),
            channels,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: pitch,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        run(handle, (&raw const activate).cast()).error
    }

    /// A process command on `stream` with input at `base` and output
    /// 0x4_0000 past it.
    fn convert_command(stream: u32, base: *mut u8, input_length: usize, room: usize) -> Process {
        Process {
            id: id(PROCESS, stream),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: u32::MAX,
            input_length: input_length as u32,
            input: base,
            output_length: room as u32,
            output: base.wrapping_add(0x4_0000),
        }
    }

    fn floats(at: *const u8, count: usize) -> Vec<f32> {
        // SAFETY: inside the connection memory, written by the converter.
        let bytes = unsafe { std::slice::from_raw_parts(at, count * 4) };
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    /// Converted outputs come in a few sizes, decoding alone has none, and
    /// an unknown kind is not implemented; with the converter switched
    /// off the converting kinds are refused as before.
    #[test]
    fn connect_takes_the_converting_kinds_and_their_sizes() {
        let attempt = |process, frames_per_output, converting| {
            let input = ConnectInput {
                process,
                streams: 1,
                commands_per_stream: 1,
                memory: 0x1000,
                frames_per_output,
                options: 0,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            let hr = connect_with(&input, &mut output, &mut handle, converting, 0);
            if hr == S_OK {
                assert_eq!(XApuDisconnect(handle), S_OK);
            }
            hr
        };
        assert_eq!(attempt(DECODE_OPUS, 0, true), S_OK);
        assert_eq!(attempt(DECODE_OPUS, 256, true), E_INVALIDARG);
        for process in [DECODE_CONVERT_OPUS, CONVERT_PCM] {
            for size in [256, 480, 512, 960, 1024] {
                assert_eq!(attempt(process, size, true), S_OK, "{process} {size}");
                assert_eq!(attempt(process, size, false), E_NOTIMPL, "{process} {size}");
            }
            for size in [0, 300, 2048] {
                assert_eq!(
                    attempt(process, size, true),
                    E_INVALIDARG,
                    "{process} {size}"
                );
            }
        }
        assert_eq!(attempt(4, 256, true), E_NOTIMPL);
        assert_eq!(attempt(0, 0, true), E_NOTIMPL);
        assert_eq!(attempt(DECODE_OPUS, 0, false), S_OK);
    }

    /// Float PCM, interleaved or not, in and out, at pitch 1 comes out
    /// sample for sample in whole outputs, the rest kept; a flush gives
    /// out what is left.
    #[test]
    fn pcm_converts_in_whole_outputs() {
        for options in [0, DEINTERLEAVED_INPUT, DEINTERLEAVED_OUTPUT, 6] {
            let (handle, base) = connect_kind(CONVERT_PCM, 256, options);
            assert_eq!(activate_at(handle, 0, 2, 1.0), S_OK);
            // 200 stereo frames: left counts up, right down.
            let frames = 200usize;
            let samples: Vec<f32> = if options & DEINTERLEAVED_INPUT != 0 {
                let left = (0..frames).map(|i| i as f32);
                left.chain((0..frames).map(|i| -(i as f32))).collect()
            } else {
                (0..frames).flat_map(|i| [i as f32, -(i as f32)]).collect()
            };
            // SAFETY: inside the connection memory.
            unsafe {
                std::ptr::copy_nonoverlapping(samples.as_ptr().cast(), base, samples.len() * 4)
            };
            let mut command = convert_command(0, base, samples.len() * 4, 256 * 8);
            let first = run(handle, (&raw const command).cast());
            let (error, given, state, data) =
                (first.error, first.frames, first.state, first.state_data);
            assert_eq!(
                (error, given, state),
                (S_OK, 0, apu_convert::NEED_MORE_INPUT)
            );
            assert_eq!(data & 0xffff, 200, "converted and kept");
            let second = run(handle, (&raw const command).cast());
            let (given, state, data, pitch) =
                (second.frames, second.state, second.state_data, second.pitch);
            assert_eq!(given, 256);
            assert_eq!(state & apu_convert::OUTPUT_READY, apu_convert::OUTPUT_READY);
            assert_eq!((data & 0xffff, pitch), (144, 1.0));
            let pcm = floats(command.output, 512);
            let deinterleaved = options & DEINTERLEAVED_OUTPUT != 0;
            let frame = |i: usize| {
                if deinterleaved {
                    (pcm[i], pcm[256 + i])
                } else {
                    (pcm[2 * i], pcm[2 * i + 1])
                }
            };
            for i in [0, 1, 199, 200, 255] {
                let v = (i % 200) as f32;
                assert_eq!(frame(i), (v, -v), "options {options} frame {i}");
            }
            // Flush with no input: the 144 kept.
            command.id.options = FLUSH;
            command.input_length = 0;
            command.input = std::ptr::null();
            let flushed = run(handle, (&raw const command).cast());
            let (error, given) = (flushed.error, flushed.frames);
            assert_eq!((error, given), (S_OK, 144));
            // A PCM stream has no decoder; it deactivates as any.
            deactivate(handle, 0);
            let stray = run(handle, (&raw const command).cast());
            assert_eq!({ stray.error }, INVALID_STREAM);
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// `count` 20 ms packets of a mono 440 Hz tone.
    fn tone_packets(count: usize) -> Vec<Vec<u8>> {
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        (0..count)
            .map(|p| {
                let tone: Vec<f32> = (0..960)
                    .map(|i| {
                        let t = (p * 960 + i) as f32 / 48_000.0;
                        (t * 440.0 * std::f32::consts::TAU).sin() * 0.5
                    })
                    .collect();
                let mut packet = vec![0u8; 1500];
                let n = encoder.encode(&tone, 960, &mut packet).unwrap();
                packet.truncate(n);
                packet
            })
            .collect()
    }

    /// Feeds `packets` to stream 1 of a decode-convert connection with
    /// outputs of `chunk` frames, then flushes; the frames given out.
    fn decode_convert(packets: &[Vec<u8>], chunk: u32, pitch: f32) -> Vec<f32> {
        let (handle, base) = connect_kind(DECODE_CONVERT_OPUS, chunk, 0);
        assert_eq!(activate_at(handle, 1, 1, pitch), S_OK);
        let mut got = Vec::new();
        let mut take = |command: &mut Process| {
            let result = run(handle, (&raw const *command).cast());
            let (error, frames, state) = (result.error, result.frames, result.state);
            assert_eq!(error, S_OK);
            got.extend(floats(command.output, frames as usize));
            state & apu_convert::MORE_OUTPUT_AVAILABLE != 0
        };
        for packet in packets {
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, packet.len()) };
            let mut command = convert_command(1, base, packet.len(), chunk as usize * 4);
            command.target_pitch = pitch;
            while take(&mut command) {
                command.input_length = 0;
            }
        }
        let mut flush = convert_command(1, base, 0, chunk as usize * 4);
        flush.target_pitch = pitch;
        flush.id.options = FLUSH;
        while take(&mut flush) {}
        assert_eq!(XApuDisconnect(handle), S_OK);
        got
    }

    /// Opus decoded and converted at pitch 2 is the plain decoder's output
    /// through the converter, bit for bit, an octave up and half as long.
    #[test]
    fn decoded_opus_converts_at_its_pitch() {
        let packets = tone_packets(10);
        let (plain, plain_base) = connect(1, 0);
        assert_eq!(activate(plain, 0, 1), S_OK);
        let mut reference = Converter::new(1, 2.0, apu_convert::filter());
        for packet in &packets {
            let decoded = decode_packet(plain, plain_base, 0, packet, 0, u32::MAX);
            let decoded: Vec<f32> = floats(decoded.as_ptr(), decoded.len() / 4);
            reference.push_frames(&decoded);
            reference.run(2.0, 0.0, false, usize::MAX);
        }
        reference.run(2.0, 0.0, true, usize::MAX);
        assert_eq!(XApuDisconnect(plain), S_OK);
        let mut want = vec![0u8; reference.output_frames() * 4];
        let given = reference.convert(2.0, 0.0, true, usize::MAX, false, &mut want);
        let want = floats(want.as_ptr(), given.frames as usize);

        let got = decode_convert(&packets, 480, 2.0);
        assert_eq!(got.len(), 960 * 10 / 2);
        assert_eq!(got, want);
        // 440 Hz read twice as fast: 880 Hz, by its zero crossings past the
        // decoder's start.
        let steady = &got[480..];
        let crossings = steady
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        let hz = crossings as f32 / 2.0 / (steady.len() as f32 / 48_000.0);
        assert!((hz - 880.0).abs() < 880.0 * 0.03, "{hz} Hz");
    }

    /// An empty input drains what is held without decoding (no lost-packet
    /// concealment); a flush gives out the tail; a length with no input
    /// is refused.
    #[test]
    fn decode_convert_opus_drains_and_flushes_empty_input_without_plc() {
        let packets = tone_packets(2);
        let (handle, base) = connect_kind(DECODE_CONVERT_OPUS, 256, 0);
        assert_eq!(activate_at(handle, 1, 1, 1.0), S_OK);
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packets[0].as_ptr(), base, packets[0].len()) };
        let mut command = convert_command(1, base, packets[0].len(), 256 * 4);
        let held = |r: &ApuResult| ((r.state_data & 0xffff) as u32, (r.state_data >> 48) as u32);
        // 960 frames at pitch 1: 256 given, 704 kept, none unconverted.
        let first = run(handle, (&raw const command).cast());
        let (error, frames, state) = (first.error, first.frames, first.state);
        assert_eq!((error, frames), (S_OK, 256));
        assert_ne!(state & apu_convert::MORE_OUTPUT_AVAILABLE, 0);
        assert_eq!(held(&first), (704, 0));
        // Draining with no input pointer, and with one but no length.
        command.input = std::ptr::null();
        command.input_length = 0;
        let drained = run(handle, (&raw const command).cast());
        assert_eq!(({ drained.error }, { drained.frames }), (S_OK, 256));
        assert_eq!(held(&drained), (448, 0), "nothing decoded");
        command.input = base;
        let drained = run(handle, (&raw const command).cast());
        assert_eq!(({ drained.error }, { drained.frames }), (S_OK, 256));
        assert_eq!(held(&drained), (192, 0));
        // The flush gives out exactly the tail.
        command.id.options = FLUSH;
        command.input = std::ptr::null();
        let flushed = run(handle, (&raw const command).cast());
        let (error, frames, state) = (flushed.error, flushed.frames, flushed.state);
        assert_eq!((error, frames, held(&flushed)), (S_OK, 192, (0, 0)));
        assert_eq!(
            state,
            apu_convert::OUTPUT_READY | apu_convert::NEED_MORE_INPUT
        );
        // A length with no input is still refused.
        command.id.options = 0;
        command.input_length = 4;
        let bad = run(handle, (&raw const command).cast());
        assert_eq!({ bad.error }, E_INVALIDARG);
        assert_eq!(XApuDisconnect(handle), S_OK);

        // The drains left the decoder as it was: at pitch 1 the stream gives
        // out exactly what a plain decoder makes of the packets.
        let got = decode_convert(&packets, 256, 1.0);
        let (plain, plain_base) = connect(1, 0);
        assert_eq!(activate(plain, 0, 1), S_OK);
        let want: Vec<f32> = packets
            .iter()
            .flat_map(|p| {
                let bytes = decode_packet(plain, plain_base, 0, p, 0, u32::MAX);
                floats(bytes.as_ptr(), bytes.len() / 4)
            })
            .collect();
        assert_eq!(XApuDisconnect(plain), S_OK);
        assert_eq!(got, want);
    }

    /// A reset of the decoder alone keeps the converter's frames; a full
    /// reset drops them.
    #[test]
    fn a_decoder_reset_keeps_the_converted_frames() {
        let packets = tone_packets(1);
        for (options, kept) in [(RESET_DECODER, 960), (0, 0)] {
            let (handle, base) = connect_kind(DECODE_CONVERT_OPUS, 1024, 0);
            assert_eq!(activate_at(handle, 0, 1, 1.0), S_OK);
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packets[0].as_ptr(), base, packets[0].len()) };
            let mut command = convert_command(0, base, packets[0].len(), 1024 * 4);
            let first = run(handle, (&raw const command).cast());
            assert_eq!(({ first.frames }, first.state_data & 0xffff), (0, 960));
            let mut reset = id(RESET, 0);
            reset.options = options;
            assert_eq!({ run(handle, &reset).error }, S_OK);
            command.id.options = FLUSH;
            command.input_length = 0;
            let flushed = run(handle, (&raw const command).cast());
            assert_eq!({ flushed.frames }, kept, "reset options {options}");
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// What the worker tests queue on a stream.
    #[derive(Clone, Copy)]
    enum Step {
        /// Stream, channels, start pitch.
        Activate(u32, u32, f32),
        Deactivate(u32),
        /// Stream, command options.
        Reset(u32, u32),
        /// Stream, input, first frame, frame count, target pitch.
        Input(u32, usize, u32, u32, f32),
        /// Stream, target pitch.
        Flush(u32, f32),
    }

    /// A result as the worker tests compare it: its fields, where its
    /// output is in the connection memory, and the bytes there.
    type Seen = (u32, u32, i32, u32, u32, u32, u64, u32, usize, Vec<u8>);

    /// Takes one result, waiting for a worker up to 10 s.
    fn take(handle: *mut Connection) -> ApuResult {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
            match XApuDequeueResult(handle, result.as_mut_ptr()) {
                // SAFETY: written by `XApuDequeueResult`.
                S_OK => return unsafe { result.assume_init() },
                PENDING_RESULTS => {
                    assert!(Instant::now() < deadline, "no result in 10 s");
                    std::thread::sleep(Duration::from_millis(1));
                }
                hr => panic!("dequeue failed: {hr:#x}"),
            }
        }
    }

    /// Runs `steps` on a connection of the kind `process`, outputs of
    /// `chunk` frames, with `workers` workers, five commands at a time, and
    /// returns every result in the order dequeued. Each command's input and
    /// output have places of their own in the connection memory, so one a
    /// worker runs later reads and writes only its own.
    fn run_steps(
        process: u32,
        chunk: u32,
        workers: usize,
        inputs: &[Vec<u8>],
        steps: &[Step],
    ) -> Vec<Seen> {
        const INPUTS: usize = 0x1000;
        const OUTPUTS: usize = 0x20_0000;
        const ROOM: usize = 0xc000;
        assert!(steps.len() * INPUTS <= OUTPUTS && OUTPUTS + steps.len() * ROOM <= 0x100_0000);
        let input = ConnectInput {
            process,
            streams: 5,
            commands_per_stream: 16,
            memory: 0x100_0000,
            frames_per_output: chunk,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(
            connect_with(&input, &mut output, &mut handle, true, workers),
            S_OK
        );
        // SAFETY: just made.
        assert_eq!(unsafe { &*handle }.workers.len(), workers);
        let base = output.memory.cast::<u8>();
        let mut seen = Vec::new();
        for (batch, steps) in steps.chunks(5).enumerate() {
            for (k, step) in steps.iter().enumerate() {
                let n = batch * 5 + k;
                let queued = match *step {
                    Step::Activate(stream, channels, start_pitch) => {
                        let activate = Activate {
                            id: id(ACTIVATE, stream),
                            channels,
                            init_length: 0,
                            init: std::ptr::null(),
                            start_pitch,
                            processing_length: 0,
                            processing: std::ptr::null_mut(),
                        };
                        XApuEnqueueCommand(
                            handle,
                            (&raw const activate).cast(),
                            std::ptr::null_mut(),
                        )
                    }
                    Step::Deactivate(stream) => {
                        XApuEnqueueCommand(handle, &id(DEACTIVATE, stream), std::ptr::null_mut())
                    }
                    Step::Reset(stream, options) => {
                        let mut reset = id(RESET, stream);
                        reset.options = options;
                        XApuEnqueueCommand(handle, &reset, std::ptr::null_mut())
                    }
                    Step::Input(stream, at, first_frame, frame_count, pitch) => {
                        let bytes = &inputs[at];
                        assert!(bytes.len() <= INPUTS);
                        let place = base.wrapping_add(n * INPUTS);
                        // SAFETY: inside the connection memory.
                        unsafe {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), place, bytes.len())
                        };
                        let command = Process {
                            id: id(PROCESS, stream),
                            pitch_ramp: 0.25,
                            target_pitch: pitch,
                            first_frame,
                            frame_count,
                            input_length: bytes.len() as u32,
                            input: place,
                            output_length: ROOM as u32,
                            output: base.wrapping_add(OUTPUTS + n * ROOM),
                        };
                        XApuEnqueueCommand(
                            handle,
                            (&raw const command).cast(),
                            std::ptr::null_mut(),
                        )
                    }
                    Step::Flush(stream, pitch) => {
                        let mut command = convert_command(stream, base, 0, ROOM);
                        command.id.options = FLUSH;
                        command.input = std::ptr::null();
                        command.target_pitch = pitch;
                        command.output = base.wrapping_add(OUTPUTS + n * ROOM);
                        XApuEnqueueCommand(
                            handle,
                            (&raw const command).cast(),
                            std::ptr::null_mut(),
                        )
                    }
                };
                assert_eq!(queued, S_OK, "step {n}");
            }
            for _ in steps {
                let r = take(handle);
                let length = r.output_length as usize;
                let (at, bytes) = if r.output.is_null() {
                    (usize::MAX, Vec::new())
                } else {
                    // SAFETY: the command's output place, `length` bytes given out.
                    let bytes = unsafe { std::slice::from_raw_parts(r.output, length) };
                    (r.output as usize - base as usize, bytes.to_vec())
                };
                seen.push((
                    r.id.kind,
                    r.id.stream,
                    r.error,
                    r.frames,
                    r.output_length,
                    r.state,
                    r.state_data,
                    r.pitch.to_bits(),
                    at,
                    bytes,
                ));
            }
        }
        assert_eq!(XApuDisconnect(handle), S_OK);
        seen
    }

    /// Opus decoded on worker threads comes out bit for bit as it does in
    /// the title's call, every result in command order: four streams, mono
    /// and stereo, SILK, hybrid and CELT, trimmed and whole, with a stream
    /// deactivated and activated again (a kept decoder), a reset, an
    /// activation of an active stream and a process on an inactive one.
    #[test]
    fn workers_decode_opus_bit_for_bit_in_command_order() {
        let mono = mode_changing_packets(1);
        let stereo = mode_changing_packets(2);
        let inputs: Vec<Vec<u8>> = mono.iter().chain(&stereo).cloned().collect();
        let (m, st) = (0, mono.len());
        let mut steps = vec![
            Step::Activate(0, 1, 1.0),
            Step::Activate(1, 2, 1.0),
            Step::Activate(2, 1, 1.0),
            Step::Activate(3, 2, 1.0),
        ];
        let trims = [(0, u32::MAX), (120, 600), (0, 100), (5000, 10)];
        for n in 0..mono.len() {
            let (first, count) = trims[n % 4];
            steps.push(Step::Input(0, m + n, first, count, 1.0));
            steps.push(Step::Input(1, st + n, 0, u32::MAX, 1.0));
            steps.push(Step::Input(2, m + (n * 7) % mono.len(), 0, u32::MAX, 1.0));
            steps.push(Step::Input(3, st + n, first, count, 1.0));
            if n == 9 {
                steps.extend([
                    Step::Deactivate(1),
                    Step::Activate(1, 2, 1.0),
                    Step::Reset(2, 0),
                    Step::Activate(3, 2, 1.0),
                    Step::Input(4, m, 0, u32::MAX, 1.0),
                ]);
            }
        }
        let inline = run_steps(DECODE_OPUS, 0, 0, &inputs, &steps);
        assert_eq!(inline.len(), steps.len());
        let errors = |seen: &[Seen], error: HRESULT| seen.iter().filter(|r| r.2 == error).count();
        assert_eq!(errors(&inline, ALREADY_ACTIVE), 1);
        assert_eq!(errors(&inline, INVALID_STREAM), 1);
        assert!(inline.iter().filter(|r| r.0 == PROCESS).any(|r| r.3 > 0));
        for workers in [1, 3] {
            let on_workers = run_steps(DECODE_OPUS, 0, workers, &inputs, &steps);
            assert!(on_workers == inline, "{workers} workers");
        }
    }

    /// Opus decoded then converted, and float PCM converted, at pitches
    /// that ramp, come out bit for bit on workers as in the title's call,
    /// flushes and a decoder-only reset included.
    #[test]
    fn workers_convert_bit_for_bit_in_command_order() {
        let packets = tone_packets(8);
        let mut steps = vec![Step::Activate(0, 1, 1.0), Step::Activate(3, 1, 0.75)];
        for n in 0..packets.len() {
            steps.push(Step::Input(0, n, 0, u32::MAX, 1.5));
            steps.push(Step::Input(3, n, 0, u32::MAX, 0.75));
            if n == 3 {
                steps.push(Step::Reset(0, RESET_DECODER));
            }
        }
        steps.extend([Step::Flush(0, 1.5), Step::Flush(3, 0.75)]);
        let inline = run_steps(DECODE_CONVERT_OPUS, 480, 0, &packets, &steps);
        assert!(inline.iter().any(|r| r.0 == PROCESS && r.3 > 0));
        for workers in [1, 2] {
            let on_workers = run_steps(DECODE_CONVERT_OPUS, 480, workers, &packets, &steps);
            assert!(on_workers == inline, "decode-convert, {workers} workers");
        }

        let pcm: Vec<Vec<u8>> = (0..6)
            .map(|p| {
                (0..300)
                    .flat_map(|i| {
                        let t = (p * 300 + i) as f32 / 48_000.0;
                        let v = (t * 1000.0 * std::f32::consts::TAU).sin() * 0.5;
                        [v.to_le_bytes(), (-v).to_le_bytes()]
                    })
                    .flatten()
                    .collect()
            })
            .collect();
        let mut steps = vec![Step::Activate(1, 2, 1.0), Step::Activate(2, 2, 2.0)];
        for n in 0..pcm.len() {
            steps.push(Step::Input(1, n, 0, u32::MAX, 0.5));
            steps.push(Step::Input(2, n, 0, u32::MAX, 2.0));
        }
        steps.extend([Step::Flush(1, 0.5), Step::Flush(2, 2.0)]);
        let inline = run_steps(CONVERT_PCM, 256, 0, &pcm, &steps);
        assert!(inline.iter().any(|r| r.0 == PROCESS && r.3 > 0));
        let on_workers = run_steps(CONVERT_PCM, 256, 2, &pcm, &steps);
        assert!(on_workers == inline, "PCM convert on workers");
    }

    /// A result a worker made sets the connection's event when its command
    /// asked for that, as in the title's call.
    #[test]
    fn a_worker_signals_the_event_for_a_signalled_command() {
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 2,
            commands_per_stream: 4,
            memory: 0x4_0000,
            frames_per_output: 0,
            options: RESULT_EVENT,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(
            connect_with(&input, &mut output, &mut handle, true, 2),
            S_OK
        );
        assert!(!output.result_event.is_null());
        let mut activate = Activate {
            id: id(ACTIVATE, 1),
            channels: 1,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        activate.id.options = SIGNAL;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );
        // SAFETY: the connection's event; a bounded wait.
        let waited = unsafe { WaitForSingleObject(output.result_event, 5000) };
        assert_eq!(waited, WAIT_OBJECT_0);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 1);
        assert_eq!({ take(handle).error }, S_OK);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// A command for a worker that is gone fails at once and stays off the
    /// stream's queue, so the queue never fills with commands that have no
    /// result; a disconnect with commands still on the workers waits for
    /// them.
    #[test]
    fn a_command_no_worker_takes_fails_and_leaves_the_queue_free() {
        let (handle, base) = connect(4, 0);
        // A worker whose thread ended: sends to it fail.
        let (jobs, inbox) = mpsc::channel();
        drop(inbox);
        // SAFETY: the connection made above; nothing else uses it.
        unsafe {
            (*handle).workers = vec![Worker {
                jobs: Some(jobs),
                thread: None,
            }]
        };
        let command = id(NOTIFY, 1);
        let mut total = 0;
        // More commands than the stream's queue holds (eight): each fails.
        for _ in 0..10 {
            assert_eq!(XApuEnqueueCommand(handle, &command, &mut total), E_FAIL);
        }
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
        // SAFETY: as above. Back to the title's call.
        unsafe { (*handle).workers.clear() };
        assert_eq!(XApuEnqueueCommand(handle, &command, &mut total), S_OK);
        assert_eq!(total, 1);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 1);
        assert_eq!(XApuDisconnect(handle), S_OK);
        let _ = base;

        // Commands left on two workers when the title disconnects.
        let packets = tone_packets(4);
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 2,
            commands_per_stream: 8,
            memory: 0x8_0000,
            frames_per_output: 0,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(
            connect_with(&input, &mut output, &mut handle, true, 2),
            S_OK
        );
        let base = output.memory.cast::<u8>();
        for stream in 0..2 {
            let activate = Activate {
                id: id(ACTIVATE, stream),
                channels: 1,
                init_length: 0,
                init: std::ptr::null(),
                start_pitch: 1.0,
                processing_length: 0,
                processing: std::ptr::null_mut(),
            };
            assert_eq!(
                XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                S_OK
            );
            for (n, packet) in packets.iter().enumerate() {
                let at = base.wrapping_add((stream as usize * 4 + n) * 0x1000);
                // SAFETY: inside the connection memory.
                unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), at, packet.len()) };
                let command = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count: 960,
                    input_length: packet.len() as u32,
                    input: at,
                    output_length: 960 * 4,
                    output: base.wrapping_add(0x1_0000 + (stream as usize * 4 + n) * 0x1000),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const command).cast(), std::ptr::null_mut()),
                    S_OK
                );
            }
        }
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// A panic in a worker's command fails that command alone.
    #[test]
    fn a_panicking_job_fails_only_its_command() {
        let done = run_caught(id(NOTIFY, 2), || (new_result(id(NOTIFY, 2)), None));
        assert_eq!(done.map(|(r, _)| r.error).ok(), Some(S_OK));
        let Err(failed) = run_caught(id(PROCESS, 2), || panic!("decoder bug")) else {
            panic!("a panicking command failed");
        };
        let (kind, stream, error, frames) = (
            failed.id.kind,
            failed.id.stream,
            failed.error,
            failed.frames,
        );
        assert_eq!((kind, stream, error, frames), (PROCESS, 2, E_FAIL, 0));
    }
}
