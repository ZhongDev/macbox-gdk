//! The console's audio hardware (`AcpHal.dll`):
//!
//! * the APU heap: host memory with 32-bit device addresses;
//! * SHAPE context arrays allocated from it;
//! * the audio coprocessor's command and message queues, where every
//!   command completes at once and is acknowledged as the hardware would;
//! * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//!   into their output rings, like the hardware does.
//!
//! SHAPE's other units (rate conversion, EQ, filters, mixing through
//! flowgraphs) are not emulated, so voices that need them stay silent.
//! Mixed audio leaves through the host's WASAPI, which titles and
//! middleware reach through COM like on PC. fmod's console build sets up
//! the coprocessor inside `System_Create` and waits there for its first
//! command to be acknowledged. a console title uses XMA contexts here;
//! its Opus audio goes through the decoder in `apu` (`xapu.dll`).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard};
use std::time::Instant;

use super::lock;
use super::xasync::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

#[cfg(all(windows, feature = "diagnostics"))]
pub mod capture;

// The APU heap.

struct Block {
    size: usize,
    apu: u32,
    layout: Layout,
    /// From the non-cached heap (`ApuAlloc` flag 2).
    non_cached: bool,
}

struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
    /// The cached and non-cached sizes `ApuCreateHeap` was given, or
    /// [`IMPLICIT_SIZES`] for a heap the first allocation made.
    sizes: [u32; 2],
}

static HEAP: Mutex<Heap> = Mutex::new(Heap::EMPTY);

/// The sizes `ApuHeapGetState` reports for a heap the first allocation
/// made, as no `ApuCreateHeap` gave any: 64 MiB cached, 1 MiB non-cached.
// shortcut: guessed sizes, so that an engine sizing its pools from the
// state does not read an empty heap; ours grows past them either way.
const IMPLICIT_SIZES: [u32; 2] = [64 << 20, 1 << 20];

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    const EMPTY: Heap = Heap {
        blocks: BTreeMap::new(),
        by_apu: BTreeMap::new(),
        free: BTreeMap::new(),
        created: false,
        sizes: [0; 2],
    };

    /// First fit in the free ranges.
    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        if self.free.is_empty() && !self.created {
            self.free.insert(APU_BASE, u32::MAX);
        }
        if !self.created {
            self.sizes = IMPLICIT_SIZES;
        }
        self.created = true;
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

/// Why the APU heap could not give a block.
#[derive(Debug)]
enum HeapRefusal {
    /// No free device-address range fits the request.
    NoDeviceRange { size: usize, align: usize },
    /// The host allocator returned null for the block.
    HostAllocator { len_bytes: usize },
}

impl HeapRefusal {
    /// Reports the refusal. Called with no lock held: a host refusal is
    /// written to `crashes.log`, so its cause is on record if the title fails
    /// after it.
    fn report(&self) {
        match *self {
            Self::NoDeviceRange { size, align } => tracing::warn!(
                size,
                align,
                "no free APU device-address range fits the request"
            ),
            #[cfg(windows)]
            Self::HostAllocator { len_bytes } => super::xmem::report_allocator_refusal(len_bytes),
            // `xmem`, and the crash log's report of the host's commit, are
            // Windows only.
            #[cfg(not(windows))]
            Self::HostAllocator { len_bytes } => {
                tracing::warn!(len_bytes, "the host allocator refused APU heap memory")
            }
        }
    }
}

/// Zeroed host memory and its device address.
fn heap_alloc(size: usize, align: usize, non_cached: bool) -> Result<(*mut u8, u32), HeapRefusal> {
    let mut heap = lock(&HEAP);
    let fit = Layout::from_size_align(size.max(1), align.max(16))
        .ok()
        .and_then(|layout| {
            let apu = heap.take(u32::try_from(layout.size()).ok()?, align as u32)?;
            Some((layout, apu))
        });
    let Some((layout, apu)) = fit else {
        return Err(HeapRefusal::NoDeviceRange { size, align });
    };
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        heap.give_back(apu, apu + layout.size() as u32);
        return Err(HeapRefusal::HostAllocator {
            len_bytes: layout.size(),
        });
    }
    heap.blocks.insert(
        ptr as usize,
        Block {
            size,
            apu,
            layout,
            non_cached,
        },
    );
    heap.by_apu.insert(apu, ptr as usize);
    Ok((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let mut heap = lock(&HEAP);
    let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
        return;
    };
    heap.by_apu.remove(&block.apu);
    heap.give_back(block.apu, block.apu + block.layout.size() as u32);
    drop(heap);
    // SAFETY: allocated by `heap_alloc` with this layout.
    unsafe { std::alloc::dealloc(ptr, block.layout) };
}

/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid and what `ApuHeapGetState` reports.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "system" fn ApuCreateHeap(cached: u32, non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = lock(&HEAP);
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.sizes = [cached, non_cached];
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// `ApuHeapState`: one heap's use.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApuHeapState {
    pub bytes_free: u32,
    pub bytes_allocated: u32,
    pub bytes_lost: u32,
    pub largest_free_block: u32,
    pub allocations: u32,
}

impl Heap {
    /// The cached or non-cached heap's state: what was allocated from it,
    /// what blocks were rounded up by (lost: only a block of 0 bytes, which
    /// `ApuAlloc` refuses, is), and what is left of its size (free, also
    /// the largest free block). None before the heap exists.
    // shortcut: blocks are separate host allocations, so the free space is
    // one block, as large as all of it.
    fn state(&self, non_cached: bool) -> Option<ApuHeapState> {
        if !self.created {
            return None;
        }
        let mut s = ApuHeapState::default();
        let mut used = 0u64;
        for block in self.blocks.values().filter(|b| b.non_cached == non_cached) {
            s.allocations += 1;
            s.bytes_allocated = s.bytes_allocated.saturating_add(block.size as u32);
            s.bytes_lost = s
                .bytes_lost
                .saturating_add((block.layout.size() - block.size) as u32);
            used += block.layout.size() as u64;
        }
        s.bytes_free = u64::from(self.sizes[usize::from(non_cached)]).saturating_sub(used) as u32;
        s.largest_free_block = s.bytes_free;
        Some(s)
    }
}

/// `(state out, 1 cached or 2 non-cached)`: [`Heap::state`]; E_INVALIDARG
/// for other flags or a null state, `0x8ACA0002` before the heap exists.
pub extern "system" fn ApuHeapGetState(state: *mut ApuHeapState, flags: u32) -> HRESULT {
    const NOT_ALLOCATED: HRESULT = 0x8ACA_0002_u32 as i32;
    let non_cached = match flags {
        1 => false,
        2 => true,
        _ => return E_INVALIDARG,
    };
    if state.is_null() {
        return E_INVALIDARG;
    }
    let Some(s) = lock(&HEAP).state(non_cached) else {
        return NOT_ALLOCATED;
    };
    // SAFETY: checked non-null; the title passes room for the state.
    unsafe { state.write(s) };
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = lock(&HEAP);
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

/// The host address of a device address, if a heap block holds it.
fn heap_unmap(apu: u32) -> Option<*mut u8> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    (apu < start.saturating_add(block.size.max(1) as u32))
        .then(|| (host + (apu - start) as usize) as *mut u8)
}

/// Runs `f` on `len` bytes of title memory at a device address, if one heap
/// block holds them all, with the heap locked throughout.
///
/// The blocks are host memory: the title's `ApuFree` on another thread
/// gives one back to the host allocator at once, and what the decoder
/// wrote there after that would land in whatever the allocator put there
/// next. With the heap locked, a block is either still the title's for the
/// whole of `f`, or already gone and not touched (`None`). `f` must not
/// call back into the heap.
fn with_heap_bytes<R>(apu: u32, len: usize, f: impl FnOnce(&mut [u8]) -> R) -> Option<R> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let offset = (apu - start) as usize;
    if offset.checked_add(len)? > heap.blocks[&host].size {
        return None;
    }
    // SAFETY: inside a live heap block, which the title and the audio
    // hardware share like on the console; the lock keeps it allocated
    // until `f` returns.
    let bytes = unsafe { std::slice::from_raw_parts_mut((host + offset) as *mut u8, len) };
    Some(f(bytes))
}

pub extern "system" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    let (ptr, address) = match heap_alloc(size as usize, align as usize, flags & 2 != 0) {
        Ok(block) => block,
        Err(refusal) => {
            refusal.report();
            return E_OUTOFMEMORY;
        }
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// SHAPE context arrays.

/// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
/// PCM), then the six arrays and their device addresses.
#[repr(C, packed)]
pub struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Bytes per context: rate conversion, DMA and XMA as fmod clears them;
/// the others (not seen yet) get a generous upper bound.
const CONTEXT_BYTES: [usize; 6] = [32, 256, 256, 16, 64, 256];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = lock(&CONTEXTS);
    if allocated.is_some() {
        return E_FAIL;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let (ptr, apu) = match heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256, false) {
            Ok(block) => block,
            Err(refusal) => {
                arrays.iter().for_each(|&p| heap_free(p.cast()));
                drop(allocated);
                refusal.report();
                return E_OUTOFMEMORY;
            }
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    let mut xma = XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = arrays[4] as usize;
    xma.voices = (0..counts[4]).map(|_| Mutex::new(None)).collect();
    xma.occupied = (0..counts[4].div_ceil(64))
        .map(|_| AtomicU64::new(0))
        .collect();
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match lock(&CONTEXTS).take() {
        Some(arrays) => {
            *XMA.write().unwrap_or_else(|e| e.into_inner()) = Xma::EMPTY;
            std::mem::take(&mut *lock(&SPARE_VOICES));
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => E_FAIL,
    }
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
// shortcut: each enabled context decodes from a cold state and the overlap
// buffer is ignored (titles copy it between consecutive contexts of one
// voice); keep decoder state there if a title's seams turn out audible.
//
// macOS port: only whole output blocks are published (`MACBOX_XMA_WHOLE_
// BLOCKS=0` restores a block per decoding step, padded with silence): a step
// that adds no samples (a heap miss, an input used up, a start or loop skip
// that swallows a frame) used to publish a block of silence the hardware
// would not make. A pass takes up to `STEPS_PER_BLOCK` steps for a block;
// after `EMPTY_STEPS` steps in a row without one, a silent block goes out
// after all, so a stream that never yields samples still moves its ring.
// A context whose inputs ran dry, still enabled, decodes again once the
// title makes an input valid (`MACBOX_XMA_RESUME=0` keeps it silent until
// enabled again, as before): the error status is cleared and the decoder
// rebuilt. An input used up or missing from the heap has its read position
// reset, so a refill in place starts from its first frame.
// An input read from its start begins at its first packet that starts a
// frame (`MACBOX_XMA_FIRST_FRAME=0` takes packet 0's first-frame field
// whatever its frame count, as before): a packet that only finishes a frame
// begun in the previous input says 0x7fff there, which pointed into another
// packet. With the switch on, walking to the next frame also stops at an
// all-ones frame length, as reading a frame does.

use gdk_formats::xma;

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
const INPUT_INVALID: u32 = 4;
/// Decoding steps one pass takes to fill a block.
const STEPS_PER_BLOCK: u32 = 8;
/// Steps in a row with no block before a silent one is published.
const EMPTY_STEPS: u32 = 64;

/// The XMA switches (see the notes above), read once.
#[derive(Clone, Copy, Debug)]
struct XmaSwitches {
    whole_blocks: bool,
    resume: bool,
    first_frame: bool,
}

/// A switch that is on unless set to `0` or `off`.
fn on_unless_off(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim(), "0" | "off"))
}

fn xma_switches() -> XmaSwitches {
    static SWITCHES: OnceLock<XmaSwitches> = OnceLock::new();
    *SWITCHES.get_or_init(|| {
        let var = |name: &str| on_unless_off(std::env::var(name).ok().as_deref());
        let switches = XmaSwitches {
            whole_blocks: var("MACBOX_XMA_WHOLE_BLOCKS"),
            resume: var("MACBOX_XMA_RESUME"),
            first_frame: var("MACBOX_XMA_FIRST_FRAME"),
        };
        xma::set_end_mark_ends_walk(switches.first_frame);
        if !switches.whole_blocks || !switches.resume || !switches.first_frame {
            tracing::info!(?switches, "XMA: older behaviour asked for");
        }
        switches
    })
}

struct Voice {
    decoder: Option<xma::Decoder>,
    pcm: VecDeque<i16>,
    /// Samples per channel still to drop (start or loop subframe skips).
    skip: usize,
    ended: bool,
    /// Decoding steps in a row that made no block.
    empty_steps: u32,
    trace: Trace,
    /// The frame being decoded: its bytes, copied out of the input with
    /// the heap locked, and its samples. Kept with the voice, so decoding
    /// allocates nothing once they have grown to a frame.
    frame_bytes: Vec<u8>,
    frame: Vec<i16>,
}

impl Voice {
    fn new(skip: usize) -> Voice {
        Voice {
            decoder: None,
            pcm: VecDeque::new(),
            skip,
            ended: false,
            empty_steps: 0,
            trace: Trace::new(),
            frame_bytes: Vec::new(),
            frame: Vec::new(),
        }
    }

    /// As `new` leaves a voice, keeping what its buffers have allocated.
    fn reset(&mut self, skip: usize) {
        self.decoder = None;
        self.pcm.clear();
        self.skip = skip;
        self.ended = false;
        self.empty_steps = 0;
        self.trace = Trace::new();
        self.frame_bytes.clear();
        self.frame.clear();
    }
}

/// What a voice did, for the debug log when it is disabled.
struct Trace {
    since: Instant,
    /// Samples per channel written to the ring.
    produced: usize,
    /// Blocks the title took (command 18), how often, how often it found
    /// the ring less than full, and how often it took more blocks than
    /// were written (a starved take: the decoder was late).
    taken: usize,
    takes: u32,
    partial_takes: u32,
    starved_takes: u32,
    frames: u32,
    bad_frames: u32,
    /// The loudest sample written.
    peak: i16,
    /// Milliseconds after enabling when the input ran out.
    ended_ms: Option<u128>,
    /// Steps that made no block and published nothing, silent blocks
    /// published after `EMPTY_STEPS` of them, and inputs made valid after
    /// the voice ran dry.
    held_steps: u32,
    silent_blocks: u32,
    refills: u32,
}

impl Trace {
    fn new() -> Trace {
        Trace {
            since: Instant::now(),
            produced: 0,
            taken: 0,
            takes: 0,
            partial_takes: 0,
            starved_takes: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
            held_steps: 0,
            silent_blocks: 0,
            refills: 0,
        }
    }
}

struct Xma {
    /// Host address of the context array.
    array: usize,
    /// One entry per context, `Some` while enabled. Each has its own lock,
    /// so a command for one voice never waits for others to decode (the
    /// title sends them from its time-critical mixer thread). A voice is
    /// boxed: it holds a decoder of about 11 KB, which would otherwise be
    /// resident for each of the 512 contexts a title asks for, enabled or not.
    voices: Vec<Mutex<Option<Box<Voice>>>>,
    /// Bit `index % 64` of word `index / 64` is set while `voices[index]` is
    /// `Some`, so a pass visits only the enabled voices. Changed only with
    /// the voice's lock held, which keeps the two in step.
    occupied: Vec<AtomicU64>,
}

/// Voices disabled and kept for the next enable, at most one per context:
/// enabling and disabling run on the title's submit with the command lock
/// held, and a boxed voice is a heap allocation of several KB that would
/// take the process heap's lock each time. Filled only by disables, so
/// contexts never enabled cost nothing; freed with the contexts.
static SPARE_VOICES: Mutex<Vec<Box<Voice>>> = Mutex::new(Vec::new());

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        voices: Vec::new(),
        occupied: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    #[cfg(test)]
    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        // In one step: the title sets its own fields of the same word meanwhile.
        // SAFETY: as above; the words are aligned.
        let word = unsafe { AtomicU32::from_ptr(self.0.add(word)) };
        let _ = word.fetch_update(Ordering::AcqRel, Ordering::Acquire, |old| {
            Some((old & !mask) | ((value << shift) & mask))
        });
    }

    fn channels(self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.voices.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let mut slot = lock(&self.voices[index as usize]);
        context.set_field(2, 26, 6, 0);
        tracing::debug!(
            index,
            words = ?(0..10).map(|w| format!("{:08x}", context.get(w))).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        #[cfg(feature = "diagnostics")]
        dump_input(index, context);
        let skip = context.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES;
        // A voice enabled again starts over in its own box; another takes a
        // spare one if there is one.
        match slot.as_mut() {
            Some(voice) => voice.reset(skip),
            None => {
                let spare = lock(&SPARE_VOICES).pop();
                *slot = Some(match spare {
                    Some(mut voice) => {
                        voice.reset(skip);
                        voice
                    }
                    None => Box::new(Voice::new(skip)),
                });
            }
        }
        self.occupied[index as usize / 64].fetch_or(1 << (index % 64), Ordering::Release);
        drop(slot);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let mut slot = lock(&self.voices[index as usize]);
        let Some(voice) = slot.take() else {
            return;
        };
        self.occupied[index as usize / 64].fetch_and(!(1 << (index % 64)), Ordering::Release);
        drop(slot);
        let t = &voice.trace;
        tracing::debug!(
            index,
            ms = t.since.elapsed().as_millis(),
            produced = t.produced,
            taken = t.taken * SAMPLES_PER_BLOCK / context.channels(),
            takes = t.takes,
            partial_takes = t.partial_takes,
            starved_takes = t.starved_takes,
            frames = t.frames,
            bad_frames = t.bad_frames,
            peak = t.peak,
            input_ended_ms = ?t.ended_ms,
            held_steps = t.held_steps,
            silent_blocks = t.silent_blocks,
            refills = t.refills,
            read_bit = context.field(2, 0, 26),
            input_bits = context.field(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
            "XMA voice disabled"
        );
        let mut spare = lock(&SPARE_VOICES);
        if spare.len() < self.voices.len() {
            spare.push(voice);
        }
    }

    /// Moves the title's read block on, which frees output space.
    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        // The decoder writes the same words.
        let mut slot = lock(&self.voices[index as usize]);
        let size = context.field(0, 22, 5).max(1);
        let starved = blocks > blocks_ready(context, size);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        if let Some(voice) = &mut *slot {
            let t = &mut voice.trace;
            t.taken += blocks as usize;
            t.takes += 1;
            t.partial_takes += u32::from(blocks < size);
            t.starved_takes += u32::from(starved);
        }
        drop(slot);
        report_takes(blocks, starved);
        wake_decoder();
    }

    /// The indices of the enabled contexts, in ascending order.
    fn enabled(&self) -> impl Iterator<Item = u32> + '_ {
        self.occupied.iter().enumerate().flat_map(|(n, word)| {
            let mut bits = word.load(Ordering::Acquire);
            std::iter::from_fn(move || {
                (bits != 0).then(|| {
                    let index = n as u32 * 64 + bits.trailing_zeros();
                    bits &= bits - 1;
                    index
                })
            })
        })
    }

    /// Fills every enabled context's output as far as it has room; false
    /// when there was none to fill.
    fn pump(&self) -> bool {
        let start = Instant::now();
        let mut active = 0;
        let switches = xma_switches();
        for index in self.enabled() {
            if let (Some(context), Some(voice)) = (
                self.context(index),
                &mut *lock(&self.voices[index as usize]),
            ) {
                pump(context, voice, switches);
                active += 1;
            }
        }
        let took = start.elapsed();
        if took.as_millis() >= 4 {
            tracing::debug!(active, ms = took.as_millis(), "slow XMA decoding pass");
        }
        active > 0
    }
}

/// The blocks between the title's read block and the decoder's write
/// block: written and not yet taken. With the two on one block the ring is
/// full when it is not writable, else empty.
fn blocks_ready(context: Context, size: u32) -> u32 {
    let write = context.field(0, 27, 5) % size;
    let read = context.field(9, 0, 5) % size;
    match (write + size - read) % size {
        0 if context.field(1, 31, 1) == 0 => size,
        ready => ready,
    }
}

/// `MACBOX_XMA_STATS=1`: an INFO line about every minute of the title's
/// takes from XMA output rings (command 18), the blocks they took, and how
/// many were starved (more blocks taken than the decoder had written).
fn report_takes(blocks: u32, starved: bool) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("MACBOX_XMA_STATS").is_some_and(|v| v == "1")) {
        return;
    }
    static TAKES: AtomicU64 = AtomicU64::new(0);
    static BLOCKS: AtomicU64 = AtomicU64::new(0);
    static STARVED: AtomicU64 = AtomicU64::new(0);
    BLOCKS.fetch_add(u64::from(blocks), Ordering::Relaxed);
    STARVED.fetch_add(u64::from(starved), Ordering::Relaxed);
    // The clock is read every 256 takes.
    if !TAKES.fetch_add(1, Ordering::Relaxed).is_multiple_of(256) {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = lock(&LAST);
    let now = Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs() < 60 {
        return;
    }
    *last = Some(now);
    tracing::info!(
        secs = now.duration_since(since).as_secs(),
        takes = TAKES.swap(0, Ordering::Relaxed),
        blocks = BLOCKS.swap(0, Ordering::Relaxed),
        starved_takes = STARVED.swap(0, Ordering::Relaxed),
        "XMA: output ring takes in the last minute"
    );
}

fn pump(context: Context, voice: &mut Voice, switches: XmaSwitches) {
    let size = context.field(0, 22, 5);
    if size == 0 {
        return;
    }
    while context.field(1, 31, 1) == 1 {
        if !switches.whole_blocks {
            if voice.pcm.len() < SAMPLES_PER_BLOCK && !decode(context, voice, switches) {
                return;
            }
        } else if !whole_block(context, voice, switches) {
            return;
        }
        // The write block is the title's too: taken modulo the ring before
        // the first write, which would otherwise land past the ring's end.
        let write = context.field(0, 27, 5) % size;
        let address = context.get(7) as usize + write as usize * BLOCK_BYTES;
        let written = with_heap_bytes(address as u32, BLOCK_BYTES, |out| {
            write_pcm_block(&mut voice.pcm, &mut voice.trace.peak, out);
        });
        if written.is_none() {
            return;
        }
        voice.trace.produced += SAMPLES_PER_BLOCK / context.channels();
        let write = (write + 1) % size;
        context.set_field(0, 27, 5, write);
        // The read block is the title's: taken modulo the ring like the
        // write block and `advance_read`'s. Compared as it is, one at or
        // past the end would never be met, and a stream that loops would
        // keep this voice (and its lock) filling forever.
        if write == context.field(9, 0, 5) % size {
            // Full: nothing more until the title advances its read block.
            context.set_field(1, 31, 1, 0);
        }
    }
}

/// Moves one output block of samples from the front of `pcm` into `out`,
/// silence after them if there are fewer, and raises `peak` to the
/// loudest. The queue's two runs are read as slices: this runs with the
/// heap locked, which the title's allocations wait on.
fn write_pcm_block(pcm: &mut VecDeque<i16>, peak: &mut i16, out: &mut [u8]) {
    let samples = pcm.len().min(out.len() / 2);
    let (front, back) = pcm.as_slices();
    let front = &front[..samples.min(front.len())];
    let back = &back[..samples - front.len()];
    let (out, silence) = out.split_at_mut(samples * 2);
    let (out_front, out_back) = out.as_chunks_mut::<2>().0.split_at_mut(front.len());
    let mut loudest = *peak;
    for (input, output) in [(front, out_front), (back, out_back)] {
        for (&sample, bytes) in input.iter().zip(output) {
            *bytes = sample.to_le_bytes();
            loudest = loudest.max(sample.saturating_abs());
        }
    }
    *peak = loudest;
    silence.fill(0);
    pcm.drain(..samples);
}

/// Decodes until `voice.pcm` holds a whole block, or what is left of a
/// voice that ran dry; whether there is a block to publish. After
/// `EMPTY_STEPS` steps in a row without one, a silent block.
fn whole_block(context: Context, voice: &mut Voice, switches: XmaSwitches) -> bool {
    let mut steps = 0;
    while voice.pcm.len() < SAMPLES_PER_BLOCK
        && steps < STEPS_PER_BLOCK
        && decode(context, voice, switches)
    {
        steps += 1;
    }
    if voice.pcm.len() >= SAMPLES_PER_BLOCK || voice.ended && !voice.pcm.is_empty() {
        voice.empty_steps = 0;
        return true;
    }
    if voice.ended {
        return false;
    }
    voice.empty_steps += steps;
    if voice.empty_steps < EMPTY_STEPS {
        voice.trace.held_steps += steps;
        return false;
    }
    voice.empty_steps = 0;
    voice.trace.silent_blocks += 1;
    true
}

/// Decodes the next frame of the current input into `voice.pcm`; false
/// when there is nothing left to decode.
fn decode(context: Context, voice: &mut Voice, switches: XmaSwitches) -> bool {
    let valid = context.field(0, 20, 2);
    if voice.ended {
        if !switches.resume || valid == 0 {
            return false;
        }
        // The title made an input valid again: decode it, from a fresh
        // decoder (the tail was flushed) and with the error cleared.
        voice.ended = false;
        voice.decoder = None;
        voice.trace.refills += 1;
        context.set_field(2, 26, 6, 0);
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input: the overlap tail, then nothing.
            if let Some(decoder) = &mut voice.decoder {
                voice.frame.clear();
                decoder.flush(&mut voice.frame);
                voice.pcm.extend(&voice.frame);
            }
            voice.ended = true;
            voice.trace.ended_ms = Some(voice.trace.since.elapsed().as_millis());
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        context.set_field(4, 31, 1, current);
        context.set_field(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (context.get(5), context.field(0, 0, 12)),
        _ => (context.get(6), context.field(1, 0, 12)),
    };
    let read = context.field(2, 0, 26) as usize;
    // The frame is copied out with the heap locked and decoded after.
    let frame_bytes = &mut voice.frame_bytes;
    let Some((at, frame)) = with_heap_bytes(
        address & !0x7ff,
        packets as usize * xma::PACKET_BYTES,
        |data| {
            let at = if read >= 32 {
                read
            } else if switches.first_frame {
                // No packet starts a frame: the input is used up.
                let Some(at) = xma::first_frame(data) else {
                    return (0, None);
                };
                at
            } else {
                32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize)
            };
            (at, xma::read_frame_into(data, at, frame_bytes))
        },
    ) else {
        context.set_field(0, 20 + current, 1, 0);
        if switches.resume {
            context.set_field(2, 0, 26, 0);
        }
        return true;
    };
    let Some(frame) = frame else {
        // This input is used up. A refill in place starts at its first
        // frame.
        context.set_field(0, 20 + current, 1, 0);
        if switches.resume {
            context.set_field(2, 0, 26, 0);
        }
        return true;
    };
    let decoder = voice.decoder.get_or_insert_with(|| {
        const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        xma::Decoder::new(channels, RATES[context.field(1, 27, 2) as usize])
    });
    let pcm = &mut voice.frame;
    pcm.clear();
    voice.trace.frames += 1;
    let data = &voice.frame_bytes;
    if let Err(e) = decoder.decode(data, frame.bits, pcm) {
        voice.trace.bad_frames += 1;
        if voice.trace.bad_frames <= 2 {
            tracing::debug!(
                at,
                bits = frame.bits,
                head = ?&data[..data.len().min(8)],
                %e,
                "XMA frame did not decode"
            );
        }
    }
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        pcm.truncate(keep);
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let skip = (voice.skip * channels).min(pcm.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&pcm[skip..]);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
    }
    if next == 0 {
        context.set_field(0, 20 + current, 1, 0);
    }
    context.set_field(2, 0, 26, next as u32);
    true
}

/// `MACBOX_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`)
/// and input buffer 0 (`.xma`) of the first 32 voices enabled, to test
/// the decoder on a title's streams outside the title.
#[cfg(feature = "diagnostics")]
fn dump_input(index: u32, context: Context) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = std::env::var_os("MACBOX_XMA_DUMP") else {
        return;
    };
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let words: Vec<u8> = (0..16).flat_map(|w| context.get(w).to_le_bytes()).collect();
    let input = with_heap_bytes(
        context.get(5) & !0x7ff,
        context.field(0, 0, 12) as usize * xma::PACKET_BYTES,
        |data| data.to_vec(),
    );
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words);
    let _ = std::fs::write(
        dir.join(format!("{n:02}-{index}.xma")),
        input.unwrap_or_default(),
    );
}

/// Starts the decoding thread on the first enabled voice, and has it fill
/// rings now: a voice just enabled or read from.
///
/// The thread parks with no timeout while no voice is enabled, so this is
/// what wakes it for the next one. Callers enable the voice first and the
/// thread looks for voices before it parks; an unpark that lands before the
/// park leaves a token that makes it return at once. So the thread either
/// sees the voice or is woken, and a wake-up is never missed. If the
/// thread does not start, the log says so and there is nothing to wake.
fn wake_decoder() {
    static DECODER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    let decoder = DECODER.get_or_init(|| {
        decoder_thread(
            std::thread::Builder::new()
                .name("macbox XMA decoder".into())
                .spawn(|| {
                    let priority = decoder_priority();
                    if priority != 0 {
                        let set = set_thread_priority(priority);
                        tracing::info!(
                            priority,
                            set,
                            "XMA decoder: thread priority (MACBOX_XMA_PRIORITY)"
                        );
                    }
                    loop {
                        if xma().pump() {
                            // A 256-byte output block lasts 2.7 ms at 48 kHz
                            // mono. Polling also sees what a title writes to
                            // a context without a command.
                            std::thread::park_timeout(std::time::Duration::from_millis(2));
                        } else {
                            std::thread::park();
                        }
                    }
                }),
        )
    });
    if let Some(decoder) = decoder {
        decoder.unpark();
    }
}

/// The decoder thread's Windows priority, `MACBOX_XMA_PRIORITY`, read once:
/// -2 to 2 (lowest to highest), or 15 (time critical); otherwise 0, normal,
/// the default. Wine maps it to the host scheduler: highest stays
/// timeshare with a higher importance, while time critical becomes a fixed
/// priority, so a runaway fill would hold a core.
fn decoder_priority() -> i32 {
    static PRIORITY: OnceLock<i32> = OnceLock::new();
    *PRIORITY.get_or_init(|| {
        let value = std::env::var("MACBOX_XMA_PRIORITY").ok();
        let priority = parse_priority(value.as_deref());
        if priority.is_none() {
            tracing::warn!(?value, "MACBOX_XMA_PRIORITY is -2 to 2 or 15; normal used");
        }
        priority.unwrap_or(0)
    })
}

/// A priority switch's value: `None` for one it does not take.
fn parse_priority(value: Option<&str>) -> Option<i32> {
    let Some(value) = value else {
        return Some(0);
    };
    value
        .trim()
        .parse::<i32>()
        .ok()
        .filter(|p| (-2..=2).contains(p) || *p == 15)
}

/// Sets the calling thread's Windows priority; whether it took.
fn set_thread_priority(priority: i32) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        // SAFETY: a plain call on the calling thread's pseudo handle.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = priority;
        false
    }
}

/// The decoder thread `spawned`, if it started. One that did not start is
/// logged, and nothing takes its place: it used to be the calling thread,
/// which never decodes, so every XMA voice stayed silent without a word.
fn decoder_thread<T>(
    spawned: std::io::Result<std::thread::JoinHandle<T>>,
) -> Option<std::thread::Thread> {
    match spawned {
        Ok(handle) => Some(handle.thread().clone()),
        Err(error) => {
            tracing::error!(%error, "XMA decoder thread did not start: XMA voices stay silent");
            None
        }
    }
}

/// Runs an XMA command; false for one this does not know.
fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.voices.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

// The audio coprocessor.

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

#[repr(C)]
struct AcpMethods {
    connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "system" fn(*mut Acp) -> u32,
    release: extern "system" fn(*mut Acp),
    /// Eight slots past `release`, so that a method a newer title calls
    /// there logs and fails instead of jumping through whatever follows
    /// the table.
    spare: [extern "system" fn(*mut Acp) -> HRESULT; 8],
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
    spare: [
        beyond::<0x30>,
        beyond::<0x38>,
        beyond::<0x40>,
        beyond::<0x48>,
        beyond::<0x50>,
        beyond::<0x58>,
        beyond::<0x60>,
        beyond::<0x68>,
    ],
};

/// The spare slots called so far, one bit each from 0x30.
static SPARE_SEEN: AtomicU8 = AtomicU8::new(0);

/// The spare slot at byte offset `SLOT`: E_NOTIMPL in RAX (a method that
/// returns a bool or a count reads it as true or 0x80004001), with a
/// warning and a crash-log line the first time each slot is called.
extern "system" fn beyond<const SLOT: usize>(_: *mut Acp) -> HRESULT {
    let bit = 1u8 << ((SLOT - 0x30) / 8);
    if SPARE_SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        tracing::warn!(
            slot = format_args!("{SLOT:#x}"),
            "audio coprocessor method not implemented"
        );
        #[cfg(windows)]
        gdk_loader::log_crash(&format!(
            "MacBox: audio coprocessor method {SLOT:#x} called (not implemented: E_NOTIMPL)"
        ));
    }
    E_NOTIMPL
}

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

/// Done at once: message registrations take effect, a flowgraph completes
/// unprocessed, a command with an id is acknowledged, and its notification
/// word is set.
extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    static SEEN: Mutex<u64> = Mutex::new(0);
    if command < 64 && *lock(&SEEN) & 1 << command == 0 {
        *lock(&SEEN) |= 1 << command;
        tracing::info!(command, "first coprocessor command of this kind");
    }
    let mut state = state(this);
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    match command {
        REGISTER_MESSAGES => state.mask |= word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => state.mask &= !word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        _ if xma_command(command, word) => {}
        // shortcut: context updates and the other SHAPE units' commands are
        // acknowledged but not carried out; add them when a title sends
        // them (each kind is logged once above).
        _ => {}
    }
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&state.frame().to_le_bytes());
        state.post(COMMAND_COMPLETED, &done);
    }
    if notification != 0 {
        // A block freed meanwhile is left alone (`with_heap_bytes`).
        with_heap_bytes(notification, 4, |word| {
            // SAFETY: a u32 in a live heap block, which the title reads as
            // volatile.
            unsafe { word.as_mut_ptr().cast::<u32>().write_volatile(1) };
        });
    }
    S_OK
}

extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "system" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "system" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuHeapGetState),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// The XMA switches as they are by default, and as before them.
    const NOW: XmaSwitches = XmaSwitches {
        whole_blocks: true,
        resume: true,
        first_frame: true,
    };
    const BEFORE: XmaSwitches = XmaSwitches {
        whole_blocks: false,
        resume: false,
        first_frame: false,
    };

    /// The title makes an input valid while the decoder moves its write
    /// block, in the same word.
    #[test]
    fn a_fields_write_keeps_what_the_title_set_in_the_word() {
        let mut words = [0u32; 16];
        let at = words.as_mut_ptr() as usize;
        let done = std::sync::atomic::AtomicBool::new(false);
        let lost = std::thread::scope(|s| {
            s.spawn(|| {
                let context = Context(at as *mut u32);
                let mut n = 0u32;
                while !done.load(Ordering::Relaxed) {
                    context.set_field(0, 27, 5, n);
                    n = n.wrapping_add(1);
                }
            });
            // SAFETY: `words` outlives the scope and is only used atomically.
            let word = unsafe { AtomicU32::from_ptr(at as *mut u32) };
            let lost = (0..1_000_000)
                .filter(|_| {
                    word.fetch_or(1 << 20, Ordering::AcqRel);
                    for _ in 0..8 {
                        std::hint::spin_loop();
                    }
                    word.fetch_and(!(1 << 20), Ordering::AcqRel) & (1 << 20) == 0
                })
                .count();
            done.store(true, Ordering::Relaxed);
            lost
        });
        assert_eq!(lost, 0, "valid bits lost");
    }

    #[test]
    fn heap_state_has_the_libraries_shape() {
        assert_eq!(size_of::<ApuHeapState>(), 20);
        assert_eq!(std::mem::offset_of!(ApuHeapState, bytes_free), 0);
        assert_eq!(std::mem::offset_of!(ApuHeapState, bytes_allocated), 4);
        assert_eq!(std::mem::offset_of!(ApuHeapState, bytes_lost), 8);
        assert_eq!(std::mem::offset_of!(ApuHeapState, largest_free_block), 12);
        assert_eq!(std::mem::offset_of!(ApuHeapState, allocations), 16);
        assert!(module().exports.iter().any(|e| e.name == "ApuHeapGetState"));
    }

    /// A cached and a non-cached block each count in their own heap only.
    /// (Other tests share the heap, so this compares before and after.)
    #[test]
    fn heap_state_counts_each_heap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut first = std::ptr::null_mut();
        assert_eq!(ApuAlloc(&mut first, std::ptr::null_mut(), 16, 16, 1), S_OK);
        let get = |flags| {
            let mut s = ApuHeapState::default();
            assert_eq!(ApuHeapGetState(&mut s, flags), S_OK);
            s
        };
        let (cached, non_cached) = (get(1), get(2));
        let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(ApuAlloc(&mut a, std::ptr::null_mut(), 4096, 256, 1), S_OK);
        assert_eq!(ApuAlloc(&mut b, std::ptr::null_mut(), 100, 64, 2), S_OK);
        let (cached2, non_cached2) = (get(1), get(2));
        assert_eq!(cached2.allocations, cached.allocations + 1);
        assert_eq!(cached2.bytes_allocated, cached.bytes_allocated + 4096);
        assert_eq!(non_cached2.allocations, non_cached.allocations + 1);
        assert_eq!(
            non_cached2.bytes_allocated,
            non_cached.bytes_allocated + 100
        );
        assert_eq!(non_cached2.bytes_lost, non_cached.bytes_lost);
        assert_eq!(cached2.bytes_free, cached.bytes_free.saturating_sub(4096));
        assert_eq!(
            non_cached2.bytes_free,
            non_cached.bytes_free.saturating_sub(100)
        );
        assert_eq!(non_cached2.largest_free_block, non_cached2.bytes_free);
        assert_eq!(
            ApuHeapGetState(&mut ApuHeapState::default(), 3),
            E_INVALIDARG
        );
        assert_eq!(
            ApuHeapGetState(&mut ApuHeapState::default(), 0),
            E_INVALIDARG
        );
        assert_eq!(ApuHeapGetState(std::ptr::null_mut(), 1), E_INVALIDARG);
        ApuFree(a);
        ApuFree(b);
        assert_eq!(get(1), cached);
        assert_eq!(get(2), non_cached);
        ApuFree(first);
    }

    /// On a heap of its own: none before it exists; the sizes it was made
    /// with less what is used; the default sizes for a heap the first
    /// allocation made.
    #[test]
    fn heap_state_of_a_fresh_heap() {
        let mut heap = Heap::EMPTY;
        assert_eq!(heap.state(false), None);
        assert_eq!(heap.state(true), None);
        heap.take(64, 16).unwrap();
        assert_eq!(heap.state(false).unwrap().bytes_free, 64 << 20);
        assert_eq!(heap.state(true).unwrap().bytes_free, 1 << 20);

        let mut heap = Heap::EMPTY;
        heap.created = true;
        heap.sizes = [4096, 1024];
        let layout = Layout::from_size_align(112, 16).unwrap();
        heap.blocks.insert(
            0x1000,
            Block {
                size: 100,
                apu: APU_BASE,
                layout,
                non_cached: true,
            },
        );
        let want = ApuHeapState {
            bytes_free: 1024 - 112,
            bytes_allocated: 100,
            bytes_lost: 12,
            largest_free_block: 1024 - 112,
            allocations: 1,
        };
        assert_eq!(heap.state(true), Some(want));
        let cached = heap.state(false).unwrap();
        assert_eq!((cached.bytes_free, cached.allocations), (4096, 0));
    }

    /// The eight slots after `release` are distinct, return E_NOTIMPL and
    /// note their first call.
    #[test]
    fn the_coprocessor_table_has_room_after_its_last_method() {
        let spare = ACP_METHODS.spare;
        for (i, f) in spare.iter().enumerate() {
            for g in &spare[i + 1..] {
                assert_ne!(*f as usize, *g as usize);
            }
            assert_eq!(f(std::ptr::null_mut()), E_NOTIMPL);
            assert_ne!(SPARE_SEEN.load(Ordering::Relaxed) & 1 << i, 0, "slot {i}");
            assert_eq!(f(std::ptr::null_mut()), E_NOTIMPL);
        }
        assert_eq!(
            size_of::<AcpMethods>(),
            14 * size_of::<usize>(),
            "release at 0x28, spares 0x30 to 0x68"
        );
        assert_eq!(std::mem::offset_of!(AcpMethods, spare), 0x30);
    }

    #[test]
    fn heap_maps_every_byte_of_a_block() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
        assert!(apu != 0 && apu.is_multiple_of(128));
        let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
        assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
        assert!(ApuIsVirtualAddressValid(ptr, 128));
        assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
        ApuFree(ptr);
        assert_eq!(ApuMapVirtualAddress(ptr), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
    }

    /// A block the title freed is not touched: the decoder's write to an
    /// output ring (or a notification word) freed meanwhile is skipped,
    /// rather than landing in host memory the allocator has handed on.
    #[test]
    fn a_freed_block_is_not_written() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 256, 1), S_OK);
        assert_eq!(with_heap_bytes(apu, 0x100, |b| b.len()), Some(0x100));
        assert_eq!(
            with_heap_bytes(apu + 0xfc, 8, |_| ()),
            None,
            "past the block"
        );
        ApuFree(ptr);
        assert_eq!(
            with_heap_bytes(apu, 4, |_| unreachable!("a freed block's bytes")),
            None
        );
    }

    /// While the decoder uses a block's bytes the heap stays locked, so the
    /// title's `ApuFree` (which takes the same lock) waits until it is done:
    /// the free cannot fall between the lookup and the write.
    #[test]
    fn a_block_cannot_be_freed_while_its_bytes_are_used() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 256, 1), S_OK);
        let held = with_heap_bytes(apu, BLOCK_BYTES, |out| {
            out.fill(0x7f);
            HEAP.try_lock().is_err()
        });
        assert_eq!(held, Some(true));
        ApuFree(ptr);
    }

    /// The context arrays and the heap exist once per process: tests that
    /// allocate from them run one at a time (a concurrent allocation could
    /// take a freed range a test expects back).
    static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

    #[test]
    fn heap_reuses_freed_addresses() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut a, mut b, mut c) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
        assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
        assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
        ApuFree(a);
        assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
        // The freed range is free again, whichever part `c` took.
        assert!(
            lock(&HEAP)
                .free
                .iter()
                .any(|(&s, &e)| s <= apu_a + 0x800 && apu_a + 0x1000 <= e)
                || apu_c == apu_a
        );
        assert_eq!(
            ApuMapApuAddress(apu_b + 8),
            b.cast::<u8>().wrapping_add(8).cast()
        );
        assert!(ApuMapApuAddress(0).is_null());
        assert_eq!(
            ApuCreateHeap(64 << 20, 0),
            0x8ACA_0001_u32 as i32,
            "too late"
        );
        ApuFree(b);
        ApuFree(c);
    }

    /// Two packets of three silent mono frames each: a fixed one-subframe
    /// layout, no transmitted coefficients.
    fn silent_stream() -> Vec<u8> {
        let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
        let mut put = |at: usize, value: u32, width: usize| {
            for i in 0..width {
                let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
                data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for packet in 0..2 {
            let base = packet * xma::PACKET_BYTES * 8;
            put(base, 3 << 26, 32);
            for frame in 0..3 {
                let at = base + 32 + frame * 31;
                put(at, 31, 15); // length
                put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
                put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
            }
        }
        data
    }

    /// A decoder thread that does not start leaves no decoder to wake. It
    /// used to be replaced by the calling thread, which never decodes, so
    /// every XMA voice stayed silent and nothing said why.
    #[test]
    fn a_decoder_thread_that_does_not_start_is_not_the_caller() {
        let failed: std::io::Result<std::thread::JoinHandle<()>> =
            Err(std::io::Error::other("injected spawn failure"));
        assert!(decoder_thread(failed).is_none());
        let handle = std::thread::Builder::new().spawn(|| {}).unwrap();
        let id = handle.thread().id();
        let started = decoder_thread(Ok(handle)).expect("a started thread is the decoder");
        assert_eq!(started.id(), id);
        assert_ne!(started.id(), std::thread::current().id());
    }

    /// The decoder's priority switch takes -2 to 2 and 15; anything else
    /// is normal, as is no switch.
    #[test]
    fn xma_priority_takes_the_windows_levels() {
        assert_eq!(parse_priority(None), Some(0));
        for (value, want) in [
            ("2", Some(2)),
            (" -2 ", Some(-2)),
            ("0", Some(0)),
            ("15", Some(15)),
        ] {
            assert_eq!(parse_priority(Some(value)), want, "{value}");
        }
        for value in ["3", "-3", "14", "highest", ""] {
            assert_eq!(parse_priority(Some(value)), None, "{value}");
        }
    }

    /// On Windows (Wine), the decoder's setter raises its own thread to
    /// the level asked for, above the pipeline workers' below normal, and
    /// leaves other threads alone.
    #[cfg(windows)]
    #[test]
    fn xma_priority_raises_only_the_calling_thread() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            THREAD_PRIORITY_HIGHEST,
        };
        // SAFETY: plain queries of the calling thread's pseudo handle.
        let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
        let before = priority();
        let (done, raised) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let set = set_thread_priority(2);
            let _ = done.send((set, priority()));
        });
        let (set, level) = raised
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the thread answered");
        assert!(set);
        assert_eq!(level, THREAD_PRIORITY_HIGHEST);
        assert!(level > THREAD_PRIORITY_BELOW_NORMAL);
        assert_eq!(priority(), before);
    }

    /// What `write_pcm_block` replaced: one sample at a time off the front.
    fn write_pcm_block_by_sample(pcm: &mut VecDeque<i16>, peak: &mut i16, out: &mut [u8]) {
        for pair in out.as_chunks_mut::<2>().0 {
            let sample = pcm.pop_front().unwrap_or(0);
            *peak = (*peak).max(sample.saturating_abs());
            pair.copy_from_slice(&sample.to_le_bytes());
        }
    }

    /// A block read from a queue that wraps, so both of its runs are used,
    /// and a short block padded with silence, give the same bytes, peak and
    /// queue left as the per-sample loop did.
    #[test]
    fn pcm_blocks_read_both_runs_and_pad_only_the_short_block() {
        let mut pcm = VecDeque::with_capacity(SAMPLES_PER_BLOCK + 4);
        let capacity = pcm.capacity();
        pcm.extend((0..capacity).map(|i| i as i16));
        pcm.drain(..capacity - 2);
        let added: Vec<i16> = (0..SAMPLES_PER_BLOCK)
            .map(|i| if i == 11 { i16::MIN } else { -(i as i16) })
            .collect();
        pcm.extend(&added);
        assert_eq!(
            (pcm.as_slices().0.len(), pcm.as_slices().1.len()),
            (2, SAMPLES_PER_BLOCK),
            "the queue wraps"
        );
        let mut old = pcm.clone();
        let mut old_peak = 0;
        let mut peak = 0;
        // A full block, then the short one of two samples, then an empty
        // queue's block of silence.
        for round in 0..3 {
            let mut bytes = [0x55; BLOCK_BYTES];
            let mut old_bytes = [0xaa; BLOCK_BYTES];
            write_pcm_block(&mut pcm, &mut peak, &mut bytes);
            write_pcm_block_by_sample(&mut old, &mut old_peak, &mut old_bytes);
            assert_eq!(bytes, old_bytes, "round {round}");
            assert_eq!((peak, pcm.len()), (old_peak, old.len()), "round {round}");
            assert!(pcm.iter().eq(old.iter()));
        }
        assert_eq!(peak, i16::MAX);
        assert!(pcm.is_empty());
        // A short block from a queue that does not wrap: its samples, then
        // silence.
        let mut pcm: VecDeque<i16> = [7, -9].into_iter().collect();
        let mut bytes = [0x55; BLOCK_BYTES];
        write_pcm_block(&mut pcm, &mut peak, &mut bytes);
        assert_eq!(&bytes[..4], &[7, 0, 0xf7, 0xff]);
        assert!(bytes[4..].iter().all(|&b| b == 0));
    }

    /// A read block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: a stream that loops forever fills blocks 0 and 1 and the
    /// pass ends. It used to fill the ring for good, holding the voice.
    #[test]
    fn xma_read_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last, and read block 6.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 6);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump();
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            context.set_field(1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let (write, writable) = (context.field(0, 27, 5), context.field(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 0 and 1 written (silence), 2 and 3 left for the title.
        assert_eq!((write, writable), (2, 0));
        assert!(ring[..0x200].iter().all(|&b| b == 0));
        assert!(ring[0x200..].iter().all(|&b| b == 0x55));
    }

    /// A write block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: blocks 2, 3 and 0 are filled, up to the read block (1). It
    /// used to write block 6 first, past the ring's end.
    #[test]
    fn xma_write_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x800, 0x100, 2),
            S_OK
        );
        // SAFETY: the allocation was just made: the ring (four blocks) and a guard
        // area after it, which the pass must not touch.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x800) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last; write block 6, read block 1.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22 | 6 << 27);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 1);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump();
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            context.set_field(1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let (write, writable) = (context.field(0, 27, 5), context.field(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x800) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 2, 3 and 0 written (silence), 1 left for the title, and
        // nothing past the ring.
        assert_eq!((write, writable), (1, 0));
        assert!(ring[0x400..].iter().all(|&b| b == 0x55), "written past the ring");
        let block = |n: usize| &ring[n * 0x100..(n + 1) * 0x100];
        assert!([0, 2, 3].iter().all(|&n| block(n).iter().all(|&b| b == 0)));
        assert!(block(1).iter().all(|&b| b == 0x55));
    }

    #[test]
    fn xma_contexts_decode_into_their_output_rings() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));

        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As the title sets one up: two packets, input 0 valid, a ring of
        // four blocks, writable, 48 kHz mono, reading from the first frame.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(5, input_apu);
        context.set(7, output_apu);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        xma().pump();
        // Full: all four blocks written (silence), the write block wrapped
        // onto the read block, and the ring no longer writable.
        assert_eq!(context.field(0, 27, 5), 0);
        assert_eq!(context.field(1, 31, 1), 0);
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
        assert!(ring.iter().all(|&b| b == 0));

        // Read four blocks at a time until the input has run out and the
        // ring keeps room (the decoding thread may fill it too).
        for _ in 0..20 {
            submit(ADVANCE_XMA_READ, &[1, 4]);
            xma().pump();
            if context.field(2, 31, 1) == 1 && context.field(1, 31, 1) == 1 {
                break;
            }
        }
        // Six frames and the flushed tail: 3,328 samples, 26 blocks.
        let produced = |x: &Xma| lock(&x.voices[1]).as_ref().map(|v| v.trace.produced);
        assert_eq!(produced(&xma()), Some(26 * SAMPLES_PER_BLOCK));
        assert_eq!(context.field(0, 20, 2), 0, "input used up");
        assert_eq!(context.field(2, 26, 5), INPUT_INVALID);

        // A count near `u32::MAX` wraps the read block like any other
        // (3 + 0xffff_ffff blocks on a ring of four is block 2); the sum
        // used to overflow.
        context.set_field(9, 0, 5, 3);
        submit(ADVANCE_XMA_READ, &[1, u32::MAX]);
        assert_eq!(context.field(9, 0, 5), 2);

        submit(DISABLE_XMA, &[1]);
        assert_eq!(produced(&xma()), None);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    /// A take of more blocks than the decoder has written counts as starved;
    /// a take of what was written, or of a whole full ring, does not.
    #[test]
    fn xma_takes_past_what_was_written_count_as_starved() {
        let mut contexts = [[0u32; 16]; 1];
        let xma = Xma {
            array: contexts.as_mut_ptr() as usize,
            voices: vec![Mutex::new(None)],
            occupied: vec![AtomicU64::new(0)],
        };
        let context = xma.context(0).unwrap();
        // A ring of four blocks with nothing written: read and write on
        // block 0, writable.
        context.set(0, 4 << 22);
        context.set(1, 1 << 31);
        xma.enable(0);
        let starved = || lock(&xma.voices[0]).as_ref().unwrap().trace.starved_takes;
        xma.advance_read(0, 2);
        assert_eq!(starved(), 1, "two taken, none written");
        // Read on block 2; three written, up to block 1.
        context.set_field(0, 27, 5, 1);
        xma.advance_read(0, 3);
        assert_eq!(starved(), 1, "the three written");
        // Read on block 1 and the ring full: write on read, not writable.
        context.set_field(1, 31, 1, 0);
        xma.advance_read(0, 4);
        assert_eq!(starved(), 1, "a whole full ring");
        // Taken, so empty again: write on read, writable.
        xma.advance_read(0, 1);
        assert_eq!(starved(), 2, "one taken from an empty ring");
        let takes = lock(&xma.voices[0]).as_ref().unwrap().trace.takes;
        assert_eq!(takes, 4);
    }

    /// A slot holds a pointer, not the voice (and its decoder of several KB):
    /// a title asks for 512 contexts, enabled or not.
    #[test]
    fn xma_slots_do_not_hold_voices_inline() {
        fn slot_size<T>(_: &[T]) -> usize {
            size_of::<T>()
        }
        assert!(size_of::<Voice>() > 1024);
        assert!(slot_size(&Xma::EMPTY.voices) <= 32);
    }

    /// A voice disabled and enabled again, on its own context or another,
    /// reuses a box and starts as a new one would: no samples from before,
    /// a fresh trace and decoder, and its own start skip applied. The spare
    /// boxes never outnumber the contexts, and releasing the contexts frees
    /// them.
    #[test]
    fn xma_reenabled_voices_reuse_boxes_and_start_clean() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 2, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let array = request.arrays[4].cast::<u32>();
        let context = |index: usize| Context(array.wrapping_add(16 * index));
        // Two packets, input 0 valid, no output ring (so the decoding thread
        // leaves the voice alone); 48 kHz mono; a start skip of `skip`
        // subframes.
        let set_up = |index: usize, skip: u32| {
            let c = context(index);
            c.set(0, 2 | 1 << 20);
            c.set(1, 3 << 27 | skip << 24);
            c.set(2, 32);
            c.set(5, input_apu);
        };
        let voice_ptr = |index: usize| {
            lock(&xma().voices[index])
                .as_deref()
                .map(|v| v as *const Voice)
        };
        let decode_one = |index: usize| {
            let x = xma();
            let mut slot = lock(&x.voices[index]);
            let voice = slot.as_mut().unwrap();
            assert!(decode(context(index), voice, NOW));
            voice.pcm.len()
        };

        set_up(0, 0);
        xma().enable(0);
        let first = voice_ptr(0).unwrap();
        assert_eq!(decode_one(0), xma::FRAME_SAMPLES);
        assert_eq!(decode_one(0), 2 * xma::FRAME_SAMPLES);
        // Enabled again while enabled: the same box, emptied.
        set_up(0, 1);
        xma().enable(0);
        assert_eq!(voice_ptr(0), Some(first));
        {
            let x = xma();
            let slot = lock(&x.voices[0]);
            let voice = slot.as_ref().unwrap();
            assert!(voice.pcm.is_empty() && voice.decoder.is_none() && !voice.ended);
            assert_eq!((voice.trace.frames, voice.skip), (0, xma::SUBFRAME_SAMPLES));
        }
        // The skip of one subframe is applied to the first frame.
        assert_eq!(decode_one(0), xma::FRAME_SAMPLES - xma::SUBFRAME_SAMPLES);

        // Disabled, its box is kept and the next voice enabled takes it.
        xma().disable(0);
        assert_eq!(lock(&SPARE_VOICES).len(), 1);
        set_up(1, 2);
        xma().enable(1);
        assert_eq!(voice_ptr(1), Some(first));
        assert!(lock(&SPARE_VOICES).is_empty());
        assert_eq!(
            decode_one(1),
            xma::FRAME_SAMPLES - 2 * xma::SUBFRAME_SAMPLES
        );
        assert_eq!(lock(&xma().voices[1]).as_ref().unwrap().trace.frames, 1);

        // Never more spares than contexts: with one box over, a disable
        // frees its voice instead of keeping it.
        set_up(0, 0);
        xma().enable(0);
        xma().disable(0);
        xma().disable(1);
        assert_eq!(lock(&SPARE_VOICES).len(), 2);
        lock(&SPARE_VOICES).push(Box::new(Voice::new(0)));
        xma().enable(0);
        xma().disable(0);
        assert_eq!(lock(&SPARE_VOICES).len(), 2);

        ApuFree(input);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(lock(&SPARE_VOICES).is_empty(), "released with the contexts");
    }

    /// A pass visits the enabled voices and only those, in ascending order
    /// of context, from whichever word of the bitmap their bits are in; it
    /// reports whether there was one.
    #[test]
    fn xma_passes_visit_the_enabled_voices_in_order() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 200, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let enabled = || xma().enabled().collect::<Vec<_>>();
        assert!(enabled().is_empty());
        assert!(!xma().pump(), "nothing is enabled");

        let mut words = [0u32; 7];
        for index in [130, 3, 64, 199] {
            words[index / 32] |= 1 << (index % 32);
        }
        assert!(xma_command(ENABLE_XMAS, |i| words.get(i).copied()));
        assert_eq!(enabled(), [3, 64, 130, 199]);
        xma().enable(63);
        xma().enable(0);
        xma().enable(3);
        // Past the last context: nothing to enable (or to mark).
        xma().enable(200);
        xma().enable(u32::MAX);
        assert_eq!(enabled(), [0, 3, 63, 64, 130, 199]);
        assert!(xma().pump());

        xma().disable(5);
        xma().disable(63);
        xma().disable(130);
        assert_eq!(enabled(), [0, 3, 64, 199]);
        for index in [0, 3, 64, 199] {
            xma().disable(index);
        }
        assert!(enabled().is_empty());
        assert!(!xma().pump(), "nothing is enabled again");
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    /// With no voice enabled the decoding thread sleeps with no timeout to
    /// wake it, so a voice enabled later (right after the last one, or while
    /// the thread is about to park, or long after) must wake it: this
    /// enables one at different moments after the last, and has only the
    /// thread decode it. A wake-up missed once leaves a ring empty for good.
    #[test]
    fn xma_voices_enabled_after_idle_are_decoded() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );

        // Microseconds of idling after a voice, around the thread's 2 ms poll.
        let idle = [0, 100, 500, 1000, 1500, 1900, 2000, 2100, 2500, 3000, 5000];
        let mut filled = 0;
        for round in 0..220 {
            // SAFETY: the ring, which no voice is writing to.
            unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };
            // As in `xma_contexts_decode_into_their_output_rings`.
            context.set(0, 2 | 1 << 20 | 4 << 22);
            context.set(1, 1 << 31 | 3 << 27);
            context.set(2, 32);
            context.set(5, input_apu);
            context.set(7, output_apu);
            context.set(9, 0);
            xma().enable(1);
            // The thread fills the ring; this one only looks.
            let start = Instant::now();
            while context.field(1, 31, 1) == 1 && start.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_micros(20));
            }
            xma().disable(1);
            // SAFETY: the ring, again.
            let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
            if context.field(1, 31, 1) == 1 || !ring.iter().all(|&b| b == 0) {
                break;
            }
            filled += 1;
            std::thread::sleep(Duration::from_micros(idle[round % idle.len()]));
        }

        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert_eq!(filled, 220, "a voice enabled after idling was not decoded");
    }

    /// A context of our own (words on the stack, a voice the decoding
    /// thread never sees) over the silent stream in input 0 and a ring of
    /// four blocks: 48 kHz mono, reading from the first frame.
    struct Rig {
        words: Box<[u32; 16]>,
        input: *mut c_void,
        input_apu: u32,
        output: *mut c_void,
        voice: Voice,
    }

    impl Rig {
        fn new() -> Rig {
            let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
            assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
            let stream = silent_stream();
            // SAFETY: two packets were allocated.
            unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
            let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
            assert_eq!(
                ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
                S_OK
            );
            let mut rig = Rig {
                words: Box::new([0; 16]),
                input,
                input_apu,
                output,
                voice: Voice::new(0),
            };
            let c = rig.context();
            c.set(0, 2 | 1 << 20 | 4 << 22);
            c.set(1, 1 << 31 | 3 << 27);
            c.set(2, 32);
            c.set(5, input_apu);
            c.set(7, output_apu);
            rig
        }

        fn context(&mut self) -> Context {
            Context(self.words.as_mut_ptr())
        }

        /// The title takes every block written, `passes` times; the blocks
        /// the voice has produced.
        fn drain(&mut self, switches: XmaSwitches, passes: usize) -> usize {
            let c = self.context();
            for _ in 0..passes {
                c.set_field(9, 0, 5, c.field(0, 27, 5));
                c.set_field(1, 31, 1, 1);
                pump(c, &mut self.voice, switches);
            }
            self.voice.trace.produced / SAMPLES_PER_BLOCK
        }
    }

    // SAFETY: the blocks are the heap's, and only the rig's owner uses them.
    unsafe impl Send for Rig {}

    impl Drop for Rig {
        fn drop(&mut self) {
            ApuFree(self.input);
            ApuFree(self.output);
        }
    }

    /// mac (`MACBOX_XMA_FIRST_FRAME`): an input read from its start whose
    /// packet 0 starts no frame (it finishes one begun in the previous
    /// input: first-frame field 0x7fff) begins at the next packet's first
    /// frame, and gives the six frames the stream alone gives (26 blocks,
    /// with the flushed tail). Before, the start was 0x7fff bits on, inside
    /// another packet: no frame read, the input used up (with all the
    /// older switches, one silent block).
    #[test]
    fn xma_an_input_whose_first_packet_starts_no_frame_reads_from_the_next() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut stream = vec![0u8; xma::PACKET_BYTES];
        stream[..4].copy_from_slice(&(0x7fffu32 << 11).to_be_bytes());
        stream.extend(silent_stream());
        let old_start = XmaSwitches { first_frame: false, ..NOW };
        for (switches, blocks) in [(NOW, 26), (old_start, 0), (BEFORE, 1)] {
            let mut rig = Rig::new();
            let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
            assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1800, 0x800, 1), S_OK);
            // SAFETY: three packets were allocated.
            unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
            let c = rig.context();
            c.set_field(0, 0, 12, 3);
            c.set(5, input_apu);
            // Read from the input's start.
            c.set(2, 0);
            assert_eq!(rig.drain(switches, 20), blocks, "first_frame {}", switches.first_frame);
            assert_eq!(rig.voice.trace.bad_frames, 0);
            assert!(rig.voice.ended);
            ApuFree(input);
        }
    }

    /// A start skip of five subframes swallows the first frame: the step
    /// that decodes it adds nothing, and used to publish a block of silence.
    #[test]
    fn xma_a_start_skip_publishes_no_silent_block() {
        let _serial = lock(&CONTEXT_TESTS);
        for (switches, blocks) in [(NOW, 21), (BEFORE, 22)] {
            let mut rig = Rig::new();
            rig.context().set_field(1, 24, 3, 5);
            rig.voice.skip = 5 * xma::SUBFRAME_SAMPLES;
            // Six frames and the tail, less five subframes: 2,688 samples.
            assert_eq!(rig.drain(switches, 20), blocks);
            assert!(rig.voice.ended);
        }
    }

    /// Input 1 is valid but not in the heap: the step that finds that adds
    /// nothing, and used to publish a block of silence.
    #[test]
    fn xma_an_input_missing_from_the_heap_publishes_no_silent_block() {
        let _serial = lock(&CONTEXT_TESTS);
        for (switches, blocks) in [(NOW, 26), (BEFORE, 27)] {
            let mut rig = Rig::new();
            let c = rig.context();
            c.set_field(0, 20, 2, 3);
            c.set_field(1, 0, 12, 2);
            c.set(6, 0xffff_f800);
            assert_eq!(rig.drain(switches, 20), blocks);
            assert_eq!(c.field(2, 26, 5), INPUT_INVALID);
        }
    }

    /// A voice that ran dry, still enabled, decodes again when the title
    /// makes an input valid: the other one, then the same one in place
    /// (from its first frame). Before, it stayed silent until enabled again.
    #[test]
    fn xma_a_drained_voice_resumes_when_an_input_is_refilled() {
        let _serial = lock(&CONTEXT_TESTS);
        for (switches, blocks) in [(NOW, [26, 52, 78]), (BEFORE, [26, 26, 26])] {
            let mut rig = Rig::new();
            let c = rig.context();
            // Six frames and the flushed tail.
            assert_eq!(rig.drain(switches, 20), blocks[0]);
            assert_eq!((c.field(2, 26, 5), c.field(2, 31, 1)), (INPUT_INVALID, 1));
            assert_eq!(c.field(0, 20, 2), 0);
            // Input 1 filled and made valid.
            c.set_field(1, 0, 12, 2);
            c.set(6, rig.input_apu);
            c.set_field(0, 21, 1, 1);
            c.set_field(9, 0, 5, c.field(0, 27, 5));
            c.set_field(1, 31, 1, 1);
            pump(c, &mut rig.voice, switches);
            if switches.resume {
                assert_eq!(c.field(2, 26, 6), 0, "the error is cleared");
                assert_eq!(c.field(4, 31, 1), 1, "on input 1");
            }
            assert_eq!(rig.drain(switches, 20), blocks[1]);
            // The same input again, in place.
            c.set_field(0, 21, 1, 1);
            assert_eq!(rig.drain(switches, 20), blocks[2]);
            assert_eq!(rig.voice.trace.refills, if switches.resume { 2 } else { 0 });
            assert_eq!(c.field(2, 26, 5), INPUT_INVALID);
        }
    }

    /// A stream whose steps never yield a sample (a one-frame loop, forever,
    /// whose loop skip swallows the frame) makes a block only every
    /// `EMPTY_STEPS` steps, and a pass ends; before, each step published a
    /// silent block and a pass filled the ring.
    #[test]
    fn xma_a_stream_that_yields_nothing_moves_its_ring_slowly() {
        let _serial = lock(&CONTEXT_TESTS);
        for (switches, after_one, after_nine) in [(NOW, 1, 2), (BEFORE, 4, 36)] {
            let mut rig = Rig::new();
            let c = rig.context();
            c.set_field(0, 12, 8, 255);
            c.set_field(1, 17, 3, 7);
            c.set(3, 32);
            c.set(4, 32);
            // The first frame's first subframe, then nothing.
            let (done, passed) = std::sync::mpsc::channel();
            let rig = std::thread::spawn(move || {
                let first = rig.drain(switches, 1);
                let _ = done.send(());
                let later = rig.drain(switches, 8);
                (first, later, rig.voice.trace.silent_blocks)
            });
            assert!(
                passed.recv_timeout(Duration::from_secs(5)).is_ok(),
                "an XMA pass never ended"
            );
            let (first, later, silent) = rig.join().unwrap();
            assert_eq!((first, later), (after_one, after_nine));
            if switches.whole_blocks {
                assert_eq!(silent, 1, "one silent block after 64 empty steps");
            }
        }
    }

    /// A loop over the first two frames, which ends after the second
    /// frame's second subframe and starts two subframes into the first.
    /// Each end of the loop is cut in its own frame.
    #[test]
    fn a_loop_skips_subframes_of_its_first_frame() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };

        // Frames start at bits 32, 63 and 94 of each packet.
        let (first, second, third) = (32, 63, 94);
        let (end_subframe, skip_subframes) = (1, 2);
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Two packets, one loop, input 0 valid; 48 kHz mono.
        context.set(0, 2 | 1 << 12 | 1 << 20 | 4 << 22);
        context.set(
            1,
            1 << 31 | 3 << 27 | end_subframe << 12 | skip_subframes << 17,
        );
        context.set(2, first);
        context.set(3, first);
        context.set(4, second);
        context.set(5, input_apu);
        let mut voice = Voice::new(0);
        let mut step = |expect_next: u32| {
            let before = voice.pcm.len();
            assert!(decode(context, &mut voice, NOW));
            assert_eq!(context.field(2, 0, 26), expect_next);
            voice.pcm.len() - before
        };
        let subframe = xma::SUBFRAME_SAMPLES;
        // Before the loop: the first frame whole.
        assert_eq!(step(second), 4 * subframe);
        // The loop's last frame: its first two subframes, then back.
        assert_eq!(step(first), 2 * subframe, "the loop's last frame");
        assert_eq!(context.field(0, 12, 8), 0, "one loop, taken");
        // The loop's first frame again: without its first two subframes.
        assert_eq!(step(second), 2 * subframe, "the loop's first frame");
        // No loops left: both frames whole, and on to the third.
        assert_eq!(step(third), 4 * subframe);
        ApuFree(input);
    }

    #[test]
    fn full_message_queues_count_drops() {
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 16, 2), S_OK);
        let mask = COMMAND_COMPLETED;
        assert_eq!(
            (m.submit)(
                acp,
                REGISTER_MESSAGES,
                0,
                u32::MAX,
                (&raw const mask).cast(),
                0
            ),
            S_OK
        );
        for id in 1..=4 {
            assert_eq!((m.submit)(acp, 12, id, u32::MAX, std::ptr::null(), 0), S_OK);
        }
        assert_eq!((m.message_count)(acp), 2);
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message) && (m.pop_message)(acp, &mut message));
        assert_eq!((m.submit)(acp, 12, 5, u32::MAX, std::ptr::null(), 0), S_OK);
        assert!((m.pop_message)(acp, &mut message));
        let dropped = message.dropped;
        assert_eq!(dropped, 2);
        (m.release)(acp);
    }

    #[test]
    fn startup_as_fmod_does_it() {
        let _serial = lock(&CONTEXT_TESTS);
        // Context arrays: rate conversion, DMA and XMA.
        let mut request = ShapeContexts {
            counts: [0x200, 0, 0, 0x400, 0x200, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(size_of::<ShapeContexts>(), 0x60);
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let arrays = request.arrays;
        assert!(!arrays[0].is_null() && !arrays[3].is_null() && !arrays[4].is_null());
        assert!(arrays[1].is_null());
        // SAFETY: 0x200 rate-conversion contexts of 32 bytes were allocated.
        unsafe { arrays[0].cast::<u8>().write_bytes(0, 0x200 << 5) };

        // Connect, register every message but frame starts, then wait for
        // the registration to be acknowledged.
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x804, 0x804), S_OK);
        let mask = 0xfe_u32;
        let data = (&raw const mask).cast();
        assert_eq!(
            (m.submit)(acp, REGISTER_MESSAGES, 1, u32::MAX, data, 0),
            S_OK
        );
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message));
        let (kind, dropped) = (message.kind, message.dropped);
        assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
        assert_eq!(
            u64::from_le_bytes(message.data[4..12].try_into().unwrap()),
            1
        );
        assert!(!(m.pop_message)(acp, &mut message));
        assert_eq!((m.disconnect)(acp), S_OK);
        assert_eq!((m.message_count)(acp), 1, "disconnected");
        (m.release)(acp);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }
}
