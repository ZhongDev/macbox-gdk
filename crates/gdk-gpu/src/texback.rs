//! Textures shaders write that the title's own code then reads on the CPU
//! (`MACBOX_TEXTURE_BACK`, off by default). The idea and its form are
//! Geckomacabre's (hyphennn 895c0b8f, pull request, merge f5c03f3b),
//! with the check of 04df4350 that a landing's memory is still the
//! texture's; the hooks are this line's own.
//!
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it
//! stays in the texture's host copy. The title's water is such a case
//! (macOS port, found with `MACBOX_READ_WATCH=1`): its simulation writes
//! a 256x256 height map (R32_FLOAT, `f41`) and displacement map
//! (R32G32_FLOAT, `f16`), its min/max passes a 64x64 R32G32_FLOAT and a
//! 128x128 R16G16_UINT (`f36`) texture, and its CPU code samples all four.
//! Without them, water-simulation readback misses and floating bodies sink into
//! a pit in the water and the mission fails.
//!
//! For textures of the kinds the switch names:
//!
//! 1. a draw or dispatch that binds one for unordered access through a
//!    table, a root view or a placed view (`crate::draw::readable`) notes
//!    it on its host list, with a [`Ticket`] for the title memory it lies
//!    in ([`Target`]);
//! 2. when the list closes, each one noted is moved to the copy-source
//!    state and copied, subresource by subresource, into a read-back buffer
//!    ([`record`]);
//! 3. once the list has run (`Host::finish`: after the copy-back of
//!    buffers, before the lists' work for after and their bottom-of-pipe
//!    writes, so before any fence of the title's moves past it), the texels
//!    are tiled into the console's layout (`gdk_formats`
//!    `Layout::tile`, the inverse of the detile `crate::texture` uploads
//!    with) and written into the texture's title memory as the layer writes
//!    its other results there (`crate::list::read_back`,
//!    `crate::shadow::Shadow::copy_back`): `crate::watch::writing` around a
//!    kernel copy (`crate::host::write_mapped`), so nothing faults on a
//!    guarded page, an unmapped page is left alone, and every copy holding
//!    the memory takes it again ([`land_all`]). Of a texture several lists
//!    of one submission wrote, the last list's copy alone lands.
//!
//! Only textures whose host texture the GPU writes are taken: such a host
//! texture is never brought up to date from title memory
//! (`crate::texture::title_written`), so our write there is not taken for
//! the title's and uploads nothing.
//!
//! `MACBOX_TEXTURE_BACK=256x256f41,256x256f16,64x64f16,128x128f36`: the
//! water's four kinds, as `<width>x<height>f<DXGI format>` separated by
//! commas. `1` (or `on`) stands for the same four: the forks differ on it
//! (hyphennn and upstream take it as these, DexNom as none). Unset,
//! empty, `0` or `off`: nothing is copied back, and nothing here runs but
//! one check of a stored value per texture bound for unordered access. A
//! value with an entry not of that form turns it off, with a warning.
//!
//! A landing is skipped, and counted, when since the dispatch the title
//! released the texture, made another texture at its address, or mapped or
//! unmapped pages under it ([`Ticket`]: looked at, and the release held off,
//! while the write is made); when a page of its memory is not committed
//! (the read of the bytes the texels do not cover fails); and when its
//! layout cannot be tiled (XOR modes other than one-mip render-target
//! planes of 2-, 4- or 8-byte elements at a 64 KiB boundary: refused when
//! noted, logged once per kind). The bytes written are the texture's console layout, which lies
//! inside the memory the texture was given when the title made it
//! committed or placed (`crate::resource::title_texture`).
//!
//! shortcut: by kind, not by texture: every texture of those kinds that
//! shaders write is copied back, whether the title reads it or not (about
//! a megabyte per list for the water's). Writes through views shaders take
//! from the heap themselves (`crate::bindless`) are not seen, as in every
//! fork: the first-sight lines say which kinds were seen.
//!
//! `mapped` in the list (`MACBOX_TEXTURE_BACK=1,mapped`; `mapped` alone:
//! no kind) adds, whatever their kind, the 2D textures of one sample the
//! title maps (`Map`) to read: asking for the address, with a read range
//! that is null or not empty (`crate::resource::read_mapped`; never
//! cleared). It is off by default: `Map(0, nullptr, &p)` is also
//! how titles map to write, so a texture only ever written on the CPU is
//! copied back after every GPU write too, and a texture mapped to read
//! each time after the GPU wrote it is stale the first time. Then heap
//! slots view every such texture for unordered access as slots that may
//! be copied back (`crate::descriptor::metal`, [`slot_watched`]), as the
//! title may map it only after the slot was made: they are not cached and
//! [`wanted`] decides at each use. While the switch is on, mapped or not,
//! each texture's first such `Map` is told once per shape, format and
//! layout with whether it would land ([`mapped_to_read`]).
//!
//! `linear` in the list (`MACBOX_TEXTURE_BACK=1,linear`; off by default)
//! adds, whatever their kind, the 2D textures of one sample the title laid
//! out linearly and lets the GPU write (`crate::resource::linear_target`):
//! linear costs the GPU, so such a texture is usually meant for the CPU. A
//! landing writes all of it, also over what the CPU wrote where the GPU
//! drew nothing. While the switch is on without the word, the first such
//! texture of each kind the GPU writes, or gets an unordered view of, is
//! told: that is what the word would add.
//!
//! With the frame line ([`log`]): textures landed per frame, their
//! megabytes and milliseconds (part of the frame line's "copying back"
//! time), the copies recorded and the landings skipped; with
//! `MACBOX_NAN_CENSUS=1` ([`census`]), the NaN and infinite float channels
//! in what was read back.

// The host side is Windows-only; the rules are plain std, so that their
// tests run everywhere.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

#[cfg(windows)]
use crate::object::This;

/// A title texture's width, height and DXGI format number.
pub(crate) type Kind = (u64, u32, u32);

/// The water's four kinds (macOS port), and what `1` stands for.
const WATER: &str = "256x256f41,256x256f16,64x64f16,128x128f36";

/// What `MACBOX_TEXTURE_BACK` names: the kinds copied back, and whether
/// textures the title maps to read (`mapped`) and linear ones the GPU
/// writes (`linear`) are too.
#[derive(Debug, Default, PartialEq)]
struct Switch {
    kinds: Vec<Kind>,
    mapped: bool,
    linear: bool,
}

/// The word that adds textures the title maps to read.
const MAPPED: &str = "mapped";
/// The word that adds linear textures the GPU writes.
const LINEAR: &str = "linear";

/// A `<width>x<height>f<DXGI format>` entry.
fn kind(entry: &str) -> Option<Kind> {
    let entry = entry.to_ascii_lowercase();
    let (size, format) = entry.split_once('f')?;
    let (w, h) = size.split_once('x')?;
    Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
        .filter(|&(w, h, _)| w > 0 && h > 0)
}

/// What value `value` of `MACBOX_TEXTURE_BACK` names (none: off), or the
/// first entry not understood. In a list, `1` (or `on`) stands for the
/// water's kinds, `mapped` adds textures the title maps to read and
/// `linear` linear ones the GPU writes.
fn parse(value: Option<&str>) -> Result<Switch, String> {
    let value = value.map(str::trim).unwrap_or_default();
    let mut switch = Switch::default();
    if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("off") {
        return Ok(switch);
    }
    for entry in value.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        if entry.eq_ignore_ascii_case(MAPPED) {
            switch.mapped = true;
            continue;
        }
        if entry.eq_ignore_ascii_case(LINEAR) {
            switch.linear = true;
            continue;
        }
        let named: Vec<Kind> = if entry == "1" || entry.eq_ignore_ascii_case("on") {
            WATER.split(',').filter_map(kind).collect()
        } else {
            vec![kind(entry).ok_or_else(|| entry.to_owned())?]
        };
        for k in named {
            if !switch.kinds.contains(&k) {
                switch.kinds.push(k);
            }
        }
    }
    Ok(switch)
}

/// A kind in a few words.
fn describe(&(w, h, f): &Kind) -> String {
    let name = match f {
        16 => " (R32G32_FLOAT)",
        36 => " (R16G16_UINT)",
        41 => " (R32_FLOAT)",
        _ => "",
    };
    format!("{w}x{h} f{f}{name}")
}

/// The line said at start when the switch is on.
fn start_line(switch: &Switch) -> String {
    let kinds: Vec<String> = switch.kinds.iter().map(describe).collect();
    let mut which = Vec::new();
    if switch.mapped {
        which.push("textures the title maps to read (MACBOX_TEXTURE_BACK mapped)".to_owned());
    }
    if switch.linear {
        which.push("linear textures (MACBOX_TEXTURE_BACK linear)".to_owned());
    }
    if !kinds.is_empty() {
        which.push(format!("these kinds: {}", kinds.join(", ")));
    }
    let which = which.join(" and ");
    format!(
        "MACBOX_TEXTURE_BACK: shaders' writes to {which} are copied back into title memory once their list has run"
    )
}

/// Tests: the water's kinds, whatever the environment.
#[cfg(test)]
static FORCED: AtomicBool = AtomicBool::new(false);

/// Turns the water's kinds on for a test, or back to the environment's.
#[cfg(test)]
pub(crate) fn force(on: bool) {
    FORCED.store(on, Ordering::Relaxed);
}

/// The switch, read once.
fn switch() -> &'static Switch {
    static SWITCH: OnceLock<Switch> = OnceLock::new();
    SWITCH.get_or_init(|| {
        let value = std::env::var("MACBOX_TEXTURE_BACK").ok();
        parse(value.as_deref()).unwrap_or_else(|entry| {
            tracing::warn!(
                value = value.as_deref().unwrap_or_default(),
                entry,
                "MACBOX_TEXTURE_BACK takes kinds as <width>x<height>f<format> separated by commas \
                 (the water's: {WATER}), 1 for those, `mapped` for textures the title maps to \
                 read and `linear` for linear ones the GPU writes: nothing is copied back"
            );
            Switch::default()
        })
    })
}

/// The kinds copied back.
fn kinds() -> &'static [Kind] {
    #[cfg(test)]
    if FORCED.load(Ordering::Relaxed) {
        static WATER_KINDS: OnceLock<Vec<Kind>> = OnceLock::new();
        return WATER_KINDS.get_or_init(|| parse(Some(WATER)).unwrap_or_default().kinds);
    }
    &switch().kinds
}

/// Tests: mapped mode on, whatever the environment ([`ForcedMapped`]).
#[cfg(test)]
static FORCED_MAPPED: AtomicBool = AtomicBool::new(false);

/// Tests: linear mode on, whatever the environment ([`ForcedMapped`]).
#[cfg(test)]
static FORCED_LINEAR: AtomicBool = AtomicBool::new(false);

/// A test's hold on mapped and linear mode: the tests that set it run one at a time,
/// and it is back to the environment's when the hold goes.
#[cfg(test)]
pub(crate) struct ForcedMapped(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

#[cfg(test)]
impl ForcedMapped {
    /// Takes the hold with mapped mode `on`.
    pub(crate) fn new(on: bool) -> ForcedMapped {
        static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
        let hold = ForcedMapped(ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner()));
        hold.set(on);
        hold
    }

    /// Turns mapped mode on or off.
    pub(crate) fn set(&self, on: bool) {
        FORCED_MAPPED.store(on, Ordering::Relaxed);
    }

    /// Turns linear mode on or off.
    pub(crate) fn set_linear(&self, on: bool) {
        FORCED_LINEAR.store(on, Ordering::Relaxed);
    }
}

#[cfg(test)]
impl Drop for ForcedMapped {
    fn drop(&mut self) {
        self.set(false);
        self.set_linear(false);
    }
}

/// Whether GPU writes to textures the title maps to read are copied back
/// (`MACBOX_TEXTURE_BACK=1,mapped`; off by default).
pub(crate) fn mapped() -> bool {
    #[cfg(test)]
    if FORCED_MAPPED.load(Ordering::Relaxed) {
        return true;
    }
    switch().mapped
}

/// Whether GPU writes to linear textures are copied back
/// (`MACBOX_TEXTURE_BACK=1,linear`; off by default).
fn linear() -> bool {
    #[cfg(test)]
    if FORCED_LINEAR.load(Ordering::Relaxed) {
        return true;
    }
    switch().linear
}

/// Whether some texture is copied back.
pub(crate) fn on() -> bool {
    !kinds().is_empty() || mapped() || linear()
}

/// Says what is copied back, once, when the host device is ready.
pub(crate) fn announce() {
    if on() {
        tracing::info!("{}", start_line(switch()));
    }
}

/// Whether a `Map` with read range `range` (`None`: the title passed none,
/// so all of it) reads: a range whose end is not past its start reads
/// nothing (D3D12's `{0, 0}` for a write-only mapping).
pub(crate) fn reads(range: Option<(usize, usize)>) -> bool {
    range.is_none_or(|(begin, end)| end > begin)
}

/// Whether textures of `kind` are copied back.
fn copied_back(kind: Kind) -> bool {
    kinds().contains(&kind)
}

/// A pending landing's claim on title memory: whose texture it is (the
/// title resource object's address) and its DXGI format, the bytes it
/// lands in, and whether they are still that texture's.
pub(crate) struct Ticket {
    owner: usize,
    format: u32,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

impl Ticket {
    fn valid(&self) -> bool {
        self.valid.load(Ordering::Acquire)
    }
}

/// The tickets alive. Their lock is held while a landing writes
/// ([`Tickets::while_valid`]): the title's release of the texture (whose
/// memory goes with it), a texture made at its address and a mapping
/// changed under it wait for the write to end.
struct Tickets {
    held: Mutex<Vec<Weak<Ticket>>>,
    /// A ticket was made once: until then nothing is looked at.
    any: AtomicBool,
}

impl Tickets {
    const fn new() -> Self {
        Tickets { held: Mutex::new(Vec::new()), any: AtomicBool::new(false) }
    }

    fn track(&self, owner: usize, format: u32, at: usize, end: usize) -> Arc<Ticket> {
        let ticket = Arc::new(Ticket { owner, format, at, end, valid: AtomicBool::new(true) });
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.retain(|t| t.strong_count() > 0);
        held.push(Arc::downgrade(&ticket));
        self.any.store(true, Ordering::Release);
        ticket
    }

    /// The tickets `hit` picks no longer hold.
    fn invalidate(&self, hit: impl Fn(&Ticket) -> bool) {
        if !self.any.load(Ordering::Acquire) {
            return;
        }
        self.held.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
            let Some(ticket) = weak.upgrade() else {
                return false;
            };
            if hit(&ticket) {
                ticket.valid.store(false, Ordering::Release);
            }
            true
        });
    }

    /// Runs `write` if `ticket` holds, and nothing invalidates a ticket
    /// meanwhile: whether it ran.
    fn while_valid(&self, ticket: &Ticket, write: impl FnOnce()) -> bool {
        let _held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if !ticket.valid() {
            return false;
        }
        write();
        true
    }

    fn released(&self, owner: usize) {
        self.invalidate(|t| t.owner == owner);
    }

    fn replaced(&self, at: usize) {
        self.invalidate(|t| t.at == at);
    }

    fn remapped(&self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        self.invalidate(|t| at < t.end && t.at < end);
    }
}

static TICKETS: Tickets = Tickets::new();

/// The title released the texture whose object is at `owner`: its pending
/// landings are off (its memory may go with it), and heap slots that
/// still name it no longer find it ([`slot_texture`]).
pub(crate) fn released(owner: usize) {
    TICKETS.released(owner);
    #[cfg(any(windows, test))]
    SLOTS.released(owner);
}

/// A heap slot's note of the title texture it views for unordered access
/// (`crate::descriptor::metal`): the texture's object and the serial
/// [`watch_slot`] gave it there. The slot holds no reference to the
/// texture, and the title may release it while a slot still names it (a
/// slot of a table the GPU does not read is allowed to be stale), so the
/// slot's texture is looked at only through [`slot_texture`].
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotRef {
    owner: usize,
    serial: u64,
}

/// The serial of each texture object some heap slot names, until the
/// title releases it: another texture made at the same address later gets
/// another, so a slot naming the first never finds the second.
#[cfg(any(windows, test))]
struct Slots {
    by_owner: Mutex<(u64, std::collections::BTreeMap<usize, u64>)>,
    /// A slot was noted once: until then a release looks at nothing.
    any: AtomicBool,
}

#[cfg(any(windows, test))]
impl Slots {
    const fn new() -> Self {
        Slots { by_owner: Mutex::new((0, std::collections::BTreeMap::new())), any: AtomicBool::new(false) }
    }

    fn watch(&self, owner: usize) -> SlotRef {
        let mut guard = self.by_owner.lock().unwrap_or_else(|e| e.into_inner());
        let (next, by_owner) = &mut *guard;
        let serial = *by_owner.entry(owner).or_insert_with(|| {
            *next += 1;
            *next
        });
        self.any.store(true, Ordering::Release);
        SlotRef { owner, serial }
    }

    /// Runs `then` if `slot` still names the texture it was made for (not
    /// released since), under the lock a release takes first.
    fn while_current<T>(&self, slot: SlotRef, then: impl FnOnce() -> Option<T>) -> Option<T> {
        let guard = self.by_owner.lock().unwrap_or_else(|e| e.into_inner());
        (guard.1.get(&slot.owner) == Some(&slot.serial)).then(then).flatten()
    }

    fn released(&self, owner: usize) {
        if self.any.load(Ordering::Acquire) {
            self.by_owner.lock().unwrap_or_else(|e| e.into_inner()).1.remove(&owner);
        }
    }
}

#[cfg(any(windows, test))]
static SLOTS: Slots = Slots::new();

/// Notes that a heap slot names title texture `owner` (its object's
/// address) for [`slot_texture`].
#[cfg(windows)]
pub(crate) fn watch_slot(owner: usize) -> SlotRef {
    SLOTS.watch(owner)
}

/// The texture heap slot note `slot` names, held alive while the caller
/// uses it; `None` once the title has released it (`Resource::drop` calls
/// [`released`] first, before it frees the object) or while it is being
/// released.
#[cfg(windows)]
pub(crate) fn slot_texture(slot: SlotRef) -> Option<crate::resource::Held> {
    SLOTS.while_current(slot, || crate::resource::hold(slot.owner as This))
}

/// A texture was made at title address `at`: pending landings of others
/// there are off.
pub(crate) fn replaced(at: usize) {
    TICKETS.replaced(at);
}

/// Pages of `[at, at + len)` are mapped or unmapped: pending landings into
/// them are off.
pub(crate) fn remapped(at: usize, len: usize) {
    TICKETS.remapped(at, len);
}

/// Since the last frame line: copies recorded; textures landed, their
/// bytes and the microseconds landing took; landings left to a later copy
/// of the same texture in the submission; skipped as the memory changed
/// hands, as it was not all committed, as it could not be tiled; with
/// [`census`], the NaN and the infinite float channels found.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const RECORDED: usize = 0;
const LANDED: usize = 1;
const BYTES: usize = 2;
const MICROS: usize = 3;
const LATER: usize = 4;
const STALE: usize = 5;
const UNCOMMITTED: usize = 6;
const UNTILED: usize = 7;
const NANS: usize = 8;
const INFINITIES: usize = 9;

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Ordering::Relaxed);
}

/// The line logged with the frame line, `n` the counts over `frames`
/// frames; with `census` ([`census`]), the float channels found.
fn frame_line(n: [u64; 10], frames: f64, census: bool) -> String {
    let per = |i: usize| n[i] as f64 / frames.max(1.0);
    let census = if census {
        format!(
            "; census (MACBOX_NAN_CENSUS): per frame {:.1} NaN and {:.1} infinite float channels \
             in the textures read back",
            per(NANS),
            per(INFINITIES),
        )
    } else {
        String::new()
    };
    format!(
        "texture copy-back (MACBOX_TEXTURE_BACK): {:.1} textures/frame landed in title memory, \
         {:.2} MB/frame in {:.1} ms/frame (part of the copying back); {:.1}/frame copied on the GPU; \
         per frame {:.1} left to a later copy in the same submission, {:.1} skipped as the title \
         freed, replaced or remapped the memory, {:.1} as it was not all committed, {:.1} not tiled{census}",
        per(LANDED),
        per(BYTES) / 1e6,
        per(MICROS) / 1e3,
        per(RECORDED),
        per(LATER),
        per(STALE),
        per(UNCOMMITTED),
        per(UNTILED),
    )
}

/// With the frame line, over `frames` frames. Nothing while the switch is
/// off.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let n = COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    tracing::info!("{}", frame_line(n, frames, census()));
}

/// mac (`MACBOX_NAN_CENSUS=1`, off by default; a diagnostic): textures
/// copied back count the NaN and infinite channels of their float formats
/// before they are tiled ([`census_subs`]), for the frame line. What lands
/// is not changed. Needs `MACBOX_TEXTURE_BACK`.
fn census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_NAN_CENSUS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!(
                "MACBOX_NAN_CENSUS: textures copied back count their NaN and infinite float channels (frame line)"
            );
        }
        on
    })
}

/// The bytes of one channel of DXGI format `format` if all its channels
/// are floats (32 or 16 bits), else None (integer, normalised, typeless
/// and packed formats).
fn float_channel(format: u32) -> Option<usize> {
    match format {
        // R32G32B32A32, R32G32B32, R32G32 and R32 FLOAT.
        2 | 6 | 16 | 41 => Some(4),
        // R16G16B16A16, R16G16 and R16 FLOAT.
        10 | 34 | 54 => Some(2),
        _ => None,
    }
}

/// The NaN and the infinite channels in `bytes`, texels of DXGI format
/// `format` (none for a format not of float channels): those whose
/// exponent bits are all ones, with a mantissa (NaN) or without.
fn float_census(format: u32, bytes: &[u8]) -> [u64; 2] {
    let mut n = [0u64; 2];
    match float_channel(format) {
        Some(4) => {
            for &c in bytes.as_chunks::<4>().0 {
                let bits = u32::from_le_bytes(c);
                if bits & 0x7f80_0000 == 0x7f80_0000 {
                    n[usize::from(bits & 0x007f_ffff == 0)] += 1;
                }
            }
        }
        Some(2) => {
            for &c in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(c);
                if bits & 0x7c00 == 0x7c00 {
                    n[usize::from(bits & 0x03ff == 0)] += 1;
                }
            }
        }
        _ => {}
    }
    n
}

/// [`float_census`] of the subresources `subs` (in subresource order,
/// `mips` per array slice) of read-back buffer `mapped`, as `layout` sizes
/// them: their rows' texels only, not the padding after them.
fn census_subs(
    format: u32,
    layout: &gdk_formats::texture::Layout,
    mips: u32,
    subs: &[Sub],
    mapped: &[u8],
) -> [u64; 2] {
    let mut n = [0u64; 2];
    if float_channel(format).is_none() {
        return n;
    }
    let mips = mips.max(1) as usize;
    let element = layout.desc.element_bytes as usize;
    for (i, s) in subs.iter().enumerate() {
        let Some(mip) = layout.mips.get(i % mips) else {
            continue;
        };
        let pitch = s.pitch as usize;
        let row = (mip.width as usize).saturating_mul(element).min(pitch);
        for r in 0..(s.rows as usize).saturating_mul(s.depth as usize) {
            let at = usize::try_from(s.offset).unwrap_or(usize::MAX).saturating_add(r.saturating_mul(pitch));
            let Some(texels) = mapped.get(at..at.saturating_add(row)) else {
                break;
            };
            let [nan, inf] = float_census(format, texels);
            n[0] += nan;
            n[1] += inf;
        }
    }
    n
}

/// Where a subresource lies in a read-back buffer, as the host's copyable
/// footprints say: offset, row pitch, rows, depth slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sub {
    offset: u64,
    pitch: u32,
    rows: u32,
    depth: u32,
}

/// Tiles the subresources `subs` (in subresource order, `mips` per array
/// slice) of read-back buffer `mapped` into `tiled`, the texture's title
/// memory as it was read, as `layout` lays them out: what no subresource
/// covers keeps its bytes. On an error, the subresource (mip, slice) and
/// why; nothing of it or of those after it is tiled.
fn tile_all(
    layout: &gdk_formats::texture::Layout,
    mips: u32,
    subs: &[Sub],
    mapped: &[u8],
    tiled: &mut [u8],
) -> Result<(), (gdk_formats::texture::Error, u32, u32)> {
    let mips = mips.max(1);
    for (i, s) in subs.iter().enumerate() {
        let (mip, slice) = (i as u32 % mips, i as u32 / mips);
        let pitch = s.pitch as usize;
        let from = usize::try_from(s.offset).unwrap_or(usize::MAX).min(mapped.len());
        // The host's footprints leave the last row's padding out of the
        // buffer (as `crate::texture::subresource_len` clamps it).
        let len = pitch
            .saturating_mul(s.rows as usize)
            .saturating_mul(s.depth as usize)
            .min(mapped.len() - from);
        let linear = &mapped[from..from + len];
        layout
            .tile(tiled, mip, slice, linear, pitch, pitch * s.rows as usize)
            .map_err(|e| (e, mip, slice))?;
    }
    Ok(())
}

/// Whether this is the first time `kind` is told about as `what` (0: seen,
/// 1: refused, 2: linear and left out).
#[cfg(windows)]
fn first_time(kind: Kind, what: u8) -> bool {
    static TOLD: Mutex<Vec<(Kind, u8)>> = Mutex::new(Vec::new());
    let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    let first = !told.contains(&(kind, what));
    if first {
        told.push((kind, what));
    }
    first
}

/// Whether title texture `resource` is of a kind copied back, or (mapped
/// mode) the title mapped it to read, or (linear mode) it is a linear one
/// the GPU writes (while the switch is off: stored values looked at).
#[cfg(windows)]
pub(crate) fn wanted(resource: This) -> bool {
    on() && crate::resource::texture_kind(resource).is_some_and(|kind| {
        copied_back(kind) || (mapped() && crate::resource::read_mapped(resource)) || linear_wanted(resource, kind)
    })
}

/// Whether `resource` is copied back as a linear texture; one left out as
/// the switch has no `linear` is told once per kind.
#[cfg(windows)]
fn linear_wanted(resource: This, kind: Kind) -> bool {
    if !crate::resource::linear_target(resource) {
        return false;
    }
    if !linear() && first_time(kind, 2) {
        tracing::info!(
            kind = describe(&kind),
            ?resource,
            "a linear texture the GPU writes is not copied back (MACBOX_TEXTURE_BACK has no `linear`)"
        );
    }
    linear()
}

/// Whether a heap slot viewing title texture `resource` for unordered
/// access is kept as one whose writes may be copied back
/// (`crate::descriptor::metal`): one [`wanted`] now, and in mapped mode
/// every 2D texture of one sample, since the title may map it to read
/// only after the slot is made and the slot is not looked at again then;
/// [`wanted`] decides when a draw or dispatch uses it.
#[cfg(windows)]
pub(crate) fn slot_watched(resource: This) -> bool {
    wanted(resource) || (mapped() && crate::resource::texture_kind(resource).is_some())
}

/// The title mapped texture `resource` to read, for the first time: said
/// once per shape, format and layout, with whether shaders' writes to it
/// are copied back (while the switch is on).
#[cfg(windows)]
pub(crate) fn mapped_to_read(resource: This) {
    /// Dimension, width, height, format and layout.
    type Shape = (u32, u64, u32, u32, String);
    static TOLD: Mutex<Vec<Shape>> = Mutex::new(Vec::new());
    let (dimension, width, height, format, _) = crate::resource::brief(resource);
    let layout = crate::resource::title_texture(resource).map(|(layout, _, _)| layout);
    let swizzle = layout
        .as_ref()
        .map_or_else(|| "none".to_owned(), |l| format!("{:?}", l.desc.swizzle));
    {
        let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
        let key = (dimension, width, height, format, swizzle.clone());
        if told.contains(&key) {
            return;
        }
        told.push(key);
    }
    let kind = crate::resource::texture_kind(resource);
    let fate = if kind.is_some_and(copied_back) {
        "its kind is copied back"
    } else if kind.is_none() {
        "not copied back: not a 2D texture of one sample"
    } else if !layout.is_some_and(|l| l.addressable()) {
        "not copied back: its layout cannot be tiled"
    } else if wanted(resource) {
        "GPU writes to it are copied back (MACBOX_TEXTURE_BACK mapped or linear)"
    } else {
        "GPU writes to it are not copied back (MACBOX_TEXTURE_BACK has no `mapped`)"
    };
    tracing::info!(
        dimension,
        width,
        height,
        format,
        swizzle,
        ?resource,
        "a texture is mapped to be read: {fate}"
    );
}

/// A texture a list's shaders write, noted when the draw or dispatch is
/// prepared: its host texture (held, whatever the title releases), its
/// console layout and its ticket.
#[cfg(windows)]
pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: gdk_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

#[cfg(windows)]
impl Target {
    /// For title texture `resource` of a kind copied back; `None` (logged
    /// once per kind) for one that cannot land.
    pub(crate) fn new(resource: This) -> Option<Target> {
        let kind = crate::resource::texture_kind(resource)?;
        let copy = crate::resource::host_copy(resource)?;
        let refused = |why: std::fmt::Arguments| {
            if first_time(kind, 1) {
                tracing::warn!(kind = describe(&kind), ?resource, "a texture of a kind copied back is not: {why}");
            }
        };
        if crate::texture::title_written(&copy.texture) {
            refused(format_args!("its host texture is brought up to date from title memory"));
            return None;
        }
        if copy.twin.get().is_some_and(Option::is_some) {
            refused(format_args!("a depth texture, written through its twin"));
            return None;
        }
        let Some((layout, at, size)) = crate::resource::title_texture(resource) else {
            refused(format_args!("no console layout of one plane inside its memory"));
            return None;
        };
        if !layout.addressable() {
            refused(format_args!("its layout ({:?}) cannot be tiled", layout.desc.swizzle));
            return None;
        }
        let end = at.checked_add(size).filter(|_| at != 0 && size != 0)?;
        if first_time(kind, 0) {
            tracing::info!(
                kind = describe(&kind),
                ?resource,
                at = format_args!("{at:#x}"),
                size,
                swizzle = ?layout.desc.swizzle,
                mips = layout.desc.mips,
                "the first texture of a kind copied back written through a bound view"
            );
        }
        Some(Target { copy, layout, ticket: TICKETS.track(resource as usize, kind.2, at, end) })
    }

    /// The title texture it is of (its object's address).
    pub(crate) fn owner(&self) -> usize {
        self.ticket.owner
    }

    /// Whether its memory is still the texture's.
    pub(crate) fn valid(&self) -> bool {
        self.ticket.valid()
    }
}

/// What a list copies of a [`Target`] when it closes: the read-back buffer
/// and its mapping, where each subresource lies in it, and where its texels
/// go.
#[cfg(windows)]
pub(crate) struct Back {
    /// Given back to [`FREE`] when it goes.
    buffer: Option<ID3D12Resource>,
    data: usize,
    bytes: u64,
    subs: Vec<Sub>,
    mips: u32,
    layout: gdk_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

/// Read-back buffers of copies that are done with, for the next copy of the
/// same bytes (lists copy the same textures every frame, and a buffer is a
/// committed resource of its own): bytes, buffer, mapping.
#[cfg(windows)]
struct Free(Vec<(u64, ID3D12Resource, usize)>);

// SAFETY: D3D12 resources are free-threaded; the mappings are persistent
// mappings of the buffers.
#[cfg(windows)]
unsafe impl Send for Free {}

#[cfg(windows)]
static FREE: Mutex<Free> = Mutex::new(Free(Vec::new()));

/// Buffers kept free at most (a few per kind).
#[cfg(windows)]
const KEPT: usize = 32;

/// A read-back buffer of `bytes` and its mapping: a free one, or new.
#[cfg(windows)]
fn read_back_buffer(host: &crate::host::Host, bytes: u64) -> Option<(ID3D12Resource, usize)> {
    {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = free.0.iter().position(|f| f.0 == bytes) {
            let (_, buffer, data) = free.0.swap_remove(i);
            return Some((buffer, data));
        }
    }
    let (buffer, data) = host.readback_buffer(bytes)?;
    crate::host::name(&buffer, || format!("texture copy-back {bytes:#x}"));
    Some((buffer, data as usize))
}

#[cfg(windows)]
impl Drop for Back {
    /// Its list was reset or let go, so the GPU is done with the buffer
    /// (it ran the list, or never will).
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
            if free.0.len() < KEPT {
                free.0.push((self.bytes, buffer, self.data));
            }
        }
    }
}

/// Records into open list `list` the copy of `target`'s host texture (in
/// the copy-source state) into a read-back buffer: what lands once the
/// list has run ([`land_all`]).
#[cfg(windows)]
pub(crate) fn record(list: &crate::host::HostList, target: Target) -> Option<Back> {
    if !target.valid() {
        count(STALE, 1);
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture, held by the target.
    let desc = unsafe { texture.GetDesc() };
    let (mips, slices) = (u32::from(desc.MipLevels.max(1)), u32::from(desc.DepthOrArraySize.max(1)));
    if (mips, slices) != (target.layout.desc.mips, target.layout.slices) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?desc, layout = ?target.layout.desc, "a texture copied back has other mips or slices on the host: not copied");
        });
        return None;
    }
    let n = (mips * slices) as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: outputs for `n` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            n as u32,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    if total == 0 || total == u64::MAX {
        return None;
    }
    let (buffer, data) = read_back_buffer(host, total)?;
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "texture copy-back of {:#x} ({}x{} f{}, {n} subresources) into a read-back buffer of {total} bytes",
            target.ticket.owner, desc.Width, desc.Height, desc.Format.0
        )
    });
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state and
        // the buffer, a read-back one, in the copy destination state.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    count(RECORDED, 1);
    let subs = footprints
        .iter()
        .zip(&rows)
        .map(|(f, &rows)| Sub { offset: f.Offset, pitch: f.Footprint.RowPitch, rows, depth: f.Footprint.Depth })
        .collect();
    Some(Back { buffer: Some(buffer), data, bytes: total, subs, mips, layout: target.layout, ticket: target.ticket })
}

/// Which of copies `keys` (texture, title address; in the order their lists
/// ran) land: the last of each texture's. The lists have all run, so the
/// last one holds what they left, and landing the others first would only
/// be written over.
fn last_of_each(keys: &[(usize, usize)]) -> Vec<bool> {
    let mut lands = vec![false; keys.len()];
    let mut seen = Vec::new();
    for (i, key) in keys.iter().enumerate().rev() {
        if !seen.contains(key) {
            seen.push(*key);
            lands[i] = true;
        }
    }
    lands
}

/// Once a submission's lists have run (`Host::finish`): the copies `backs`
/// of their textures (in list order) land in title memory, of a texture
/// several lists wrote the last list's alone.
/// mac: the title memory a copy lands in once its list has run (`[at,
/// end)`), for a submission prepared before that list has landed
/// (`crate::host::lander`).
#[cfg(windows)]
impl Back {
    pub(crate) fn lands(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

#[cfg(windows)]
pub(crate) fn land_all(backs: &[Arc<Back>]) {
    if backs.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let keys: Vec<(usize, usize)> = backs.iter().map(|b| (b.ticket.owner, b.ticket.at)).collect();
    for (back, lands) in backs.iter().zip(last_of_each(&keys)) {
        if lands {
            land(back);
        } else {
            count(LATER, 1);
        }
    }
    count(MICROS, started.elapsed().as_micros() as u64);
}

/// Lands one copy, unless its memory changed hands, is not all committed,
/// or its texels cannot be tiled.
#[cfg(windows)]
fn land(back: &Back) {
    land_raw(&back.ticket, &back.layout, back.mips, &back.subs, back.data, back.bytes as usize);
}

#[cfg(windows)]
fn land_raw(
    ticket: &Ticket,
    layout: &gdk_formats::texture::Layout,
    mips: u32,
    subs: &[Sub],
    data: usize,
    bytes: usize,
) {
    if !ticket.valid() {
        count(STALE, 1);
        return;
    }
    let mut tiled = vec![0u8; ticket.end - ticket.at];
    // The bytes no subresource covers keep the title's; a page not
    // committed fails the read, and nothing lands.
    if !crate::host::read_into(ticket.at as *const u8, &mut tiled) {
        count(UNCOMMITTED, 1);
        return;
    }
    // SAFETY: the read-back buffer's persistent mapping, `bytes` long,
    // which the list that has run copied into; the buffer lives with its owner.
    let mapped = unsafe { std::slice::from_raw_parts(data as *const u8, bytes) };
    if census() {
        let [nan, inf] = census_subs(ticket.format, layout, mips, subs, mapped);
        count(NANS, nan);
        count(INFINITIES, inf);
    }
    if let Err((e, mip, slice)) = tile_all(layout, mips, subs, mapped, &mut tiled) {
        count(UNTILED, 1);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(?e, mip, slice, desc = ?layout.desc, "a texture copied back could not be tiled (logged once)"));
        return;
    }
    if TICKETS.while_valid(ticket, || {
        gdk_core::memory_trace::record(
            gdk_core::memory_trace::Kind::TextureBack,
            ticket.at,
            tiled.len(),
            [ticket.owner as u64, 0, 0],
        );
        write_title(ticket.at, &tiled)
    }) {
        count(LANDED, 1);
        count(BYTES, tiled.len() as u64);
    } else {
        count(STALE, 1);
    }
}

/// A Metal texture written by shaders/passes that will be copied back into
/// tiled title memory when its command-list segment closes.
#[cfg(windows)]
pub(crate) struct MetalTarget {
    texture: Arc<crate::metal::texture::MetalTexture>,
    layout: gdk_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

#[cfg(windows)]
impl MetalTarget {
    pub(crate) fn new(resource: This) -> Option<MetalTarget> {
        let kind = crate::resource::texture_kind(resource)?;
        let texture = crate::metal::texture::texture(resource)?;
        let refused = |why: std::fmt::Arguments| {
            if first_time(kind, 1) {
                tracing::warn!(kind = describe(&kind), ?resource, "a texture of a kind copied back is not: {why}");
            }
        };
        if crate::metal::format::has_depth(texture.format) || crate::metal::format::has_stencil(texture.format) {
            refused(format_args!("a depth/stencil texture"));
            return None;
        }
        let Some((layout, at, size)) = crate::resource::title_texture(resource) else {
            refused(format_args!("no console layout of one plane inside its memory"));
            return None;
        };
        if !layout.addressable() {
            refused(format_args!("its layout ({:?}) cannot be tiled", layout.desc.swizzle));
            return None;
        }
        // A packed 16-bit target is kept as RGBA8 (`metal::texture::pixel`):
        // its texels are not the title's, and take more room than
        // `record_metal` gives them.
        if crate::metal::format::texel_bytes(texture.format) != Some(u64::from(layout.desc.element_bytes)) {
            refused(format_args!("kept in Metal format {}, of another texel size", texture.format));
            return None;
        }
        let end = at.checked_add(size).filter(|_| at != 0 && size != 0)?;
        // Mark GPU-written so our tiled write-back to title memory is never
        // mistaken for a title CPU write and re-uploaded to Metal.
        texture.gpu_wrote();
        if first_time(kind, 0) {
            tracing::info!(
                kind = describe(&kind),
                ?resource,
                at = format_args!("{at:#x}"),
                size,
                swizzle = ?layout.desc.swizzle,
                mips = layout.desc.mips,
                "the first texture of a kind copied back written through a bound view (Metal)"
            );
        }
        Some(MetalTarget { texture, layout, ticket: TICKETS.track(resource as usize, kind.2, at, end) })
    }

    pub(crate) fn owner(&self) -> usize {
        self.ticket.owner
    }

    pub(crate) fn valid(&self) -> bool {
        self.ticket.valid()
    }
}

/// Pooled Metal read-back buffers (64 KiB-aligned so they suballocate from
/// `buf_heaps` without dirtying `MTLResidencySet`): `(alloc_bytes, handle, cpu)`.
#[cfg(windows)]
static METAL_FREE: Mutex<Vec<(usize, crate::metal::Handle, usize)>> = Mutex::new(Vec::new());

/// Recorded Metal GPU->CPU texture copy-back awaiting GPU completion.
#[cfg(windows)]
pub(crate) struct MetalBack {
    buffer: crate::metal::Handle,
    data: usize,
    bytes: usize,
    alloc_bytes: usize,
    subs: Vec<Sub>,
    mips: u32,
    layout: gdk_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

// SAFETY: `data` points into Metal shared buffer `buffer`, kept alive until Drop.
#[cfg(windows)]
unsafe impl Send for MetalBack {}
// SAFETY: `data` is only read.
#[cfg(windows)]
unsafe impl Sync for MetalBack {}

#[cfg(windows)]
impl Drop for MetalBack {
    fn drop(&mut self) {
        if self.buffer != 0 {
            let mut free = METAL_FREE.lock().unwrap_or_else(|e| e.into_inner());
            if free.len() < 32 {
                free.push((self.alloc_bytes, self.buffer, self.data));
            } else {
                drop(free);
                crate::metal::memory::bury(self.buffer);
            }
        }
    }
}

/// Records Metal blit downloads for every subresource of `target` into a shared
/// read-back buffer; lands into tiled title memory once the GPU finishes.
#[cfg(windows)]
pub(crate) fn record_metal(
    stream: &mut crate::metal::Stream,
    target: MetalTarget,
) -> Option<(Arc<MetalBack>, Arc<crate::metal::texture::MetalTexture>)> {
    if !target.valid() {
        count(STALE, 1);
        return None;
    }
    let m = crate::metal::metal()?;
    let t = target.texture;
    let mips = t.mips.max(1);
    let slices = if t.kind == crate::metal::texture::kind::THREE { 1 } else { t.depth_or_layers.max(1) };
    if (mips, slices) != (target.layout.desc.mips, target.layout.slices) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                mips,
                slices,
                layout = ?target.layout.desc,
                "a Metal texture copied back has other mips or slices: not copied"
            );
        });
        return None;
    }
    let element = u64::from(target.layout.desc.element_bytes);
    if element == 0 {
        return None;
    }
    let mut subs = Vec::with_capacity((mips * slices) as usize);
    let mut total = 0u64;
    for _slice in 0..slices {
        for mip in 0..mips {
            let info = target.layout.mips.get(mip as usize)?;
            let pitch = (u64::from(info.width) * element).next_multiple_of(256);
            let rows = info.height;
            let depth = info.depth.max(1);
            let image = pitch.checked_mul(u64::from(rows))?;
            let volume = image.checked_mul(u64::from(depth))?;
            let offset = total.next_multiple_of(256);
            total = offset.checked_add(volume)?;
            subs.push(Sub { offset, pitch: u32::try_from(pitch).ok()?, rows, depth });
        }
    }
    let bytes = usize::try_from(total).ok().filter(|&b| b > 0)?;
    // 64 KiB multiple so `make_buffer` suballocates from `buf_heaps` with zero residency churn.
    let alloc_bytes = bytes.next_multiple_of(65536);
    let (buf_handle, buf_cpu) = {
        let mut free = METAL_FREE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = free.iter().position(|&(cap, _, _)| cap == alloc_bytes) {
            let (_, h, c) = free.swap_remove(i);
            (h, c)
        } else {
            drop(free);
            let b = m.new_buffer_unzeroed(alloc_bytes)?;
            (b.handle, b.cpu)
        }
    };
    for slice in 0..slices {
        for mip in 0..mips {
            let s = subs[(slice * mips + mip) as usize];
            let mip_w = (t.width >> mip).max(1);
            let mip_h = (t.height >> mip).max(1);
            let image = u64::from(s.pitch) * u64::from(s.rows);
            stream.download(t.handle, mip, slice, [0, 0, 0], [mip_w, mip_h, s.depth], buf_handle, s.offset, u64::from(s.pitch), image);
        }
    }
    count(RECORDED, 1);
    Some((
        Arc::new(MetalBack {
            buffer: buf_handle,
            data: buf_cpu,
            bytes,
            alloc_bytes,
            subs,
            mips,
            layout: target.layout,
            ticket: target.ticket,
        }),
        t,
    ))
}

/// Lands completed Metal texture copy-backs in submission order (deduplicating
/// multiple writes to the same texture within one completed batch).
#[cfg(windows)]
pub(crate) fn land_all_metal(backs: &[Arc<MetalBack>]) {
    if backs.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let keys: Vec<(usize, usize)> = backs.iter().map(|b| (b.ticket.owner, b.ticket.at)).collect();
    for (back, lands) in backs.iter().zip(last_of_each(&keys)) {
        if lands {
            land_raw(&back.ticket, &back.layout, back.mips, &back.subs, back.data, back.bytes);
        } else {
            count(LATER, 1);
        }
    }
    count(MICROS, started.elapsed().as_micros() as u64);
}

/// Writes `bytes` into title memory at `at` as the layer writes its other
/// results there: its pages open (no fault on a guarded one) and marked
/// changed in every copy holding them while a kernel copy writes them,
/// which leaves a page that is not mapped alone.
#[cfg(windows)]
fn write_title(at: usize, bytes: &[u8]) {
    let _writing = crate::watch::writing(at, bytes.len());
    crate::host::write_mapped(at as *mut u8, bytes.as_ptr(), bytes.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdk_formats::texture::{Dimension, Error, Swizzle, Texture, TextureDesc};

    /// A heap slot's note of a texture stops naming it once the title
    /// releases it, also after another texture is made at the same
    /// address and noted by another slot; notes of other textures stay.
    #[test]
    fn a_slot_note_ends_with_its_texture() {
        let slots = Slots::new();
        let current = |slot: SlotRef| slots.while_current(slot, || Some(())).is_some();
        let (first, other) = (slots.watch(0x1000), slots.watch(0x2000));
        assert_eq!(slots.watch(0x1000), first, "one serial per texture while it lives");
        assert!(current(first) && current(other));
        slots.released(0x1000);
        assert!(!current(first), "released");
        assert!(current(other), "another texture's slots stay");
        let again = slots.watch(0x1000);
        assert_ne!(again, first, "a texture made at the released one's address");
        assert!(current(again));
        assert!(!current(first), "the released texture's slot does not find its successor");
    }

    #[test]
    fn the_switch_names_its_kinds() {
        let water = vec![(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)];
        let kinds = |kinds: Vec<Kind>| {
            Ok(Switch {
                kinds,
                mapped: false,
                linear: false
            })
        };
        for off in [None, Some(""), Some(" 0 "), Some("OFF")] {
            assert_eq!(parse(off), kinds(Vec::new()), "{off:?}");
        }
        assert_eq!(parse(Some(WATER)), kinds(water.clone()));
        // `1` is the same four, not none (as in DexNom's form).
        assert_eq!(parse(Some("1")), kinds(water.clone()));
        assert_eq!(parse(Some("on")), kinds(water));
        assert_eq!(
            parse(Some(" 64x64F16 , 128X128f36,64x64f16, ")),
            kinds(vec![(64, 64, 16), (128, 128, 36)])
        );
        // Anything else turns it off, naming the entry.
        assert_eq!(parse(Some("yes")), Err("yes".into()));
        assert_eq!(parse(Some("256x256f41,256x256")), Err("256x256".into()));
        assert_eq!(parse(Some("0x256f41")), Err("0x256f41".into()));
        assert_eq!(parse(Some("256x256f")), Err("256x256f".into()));
    }

    /// `mapped` adds textures the title maps to read; in a list `1` (or
    /// `on`) stands for the water's kinds; `mapped` alone names no kind.
    #[test]
    fn the_switch_takes_mapped_beside_its_kinds() {
        let water = parse(Some(WATER)).unwrap().kinds;
        assert_eq!(
            parse(Some("1,mapped")),
            Ok(Switch {
                kinds: water.clone(),
                mapped: true,
                linear: false
            })
        );
        assert_eq!(
            parse(Some(" MAPPED , on ")),
            Ok(Switch {
                kinds: water.clone(),
                mapped: true,
                linear: false
            })
        );
        assert_eq!(
            parse(Some("mapped")),
            Ok(Switch {
                kinds: Vec::new(),
                mapped: true,
                linear: false
            })
        );
        assert_eq!(
            parse(Some("64x64f16,1,mapped")),
            Ok(Switch {
                kinds: [
                    vec![(64, 64, 16)],
                    water.into_iter().filter(|k| *k != (64, 64, 16)).collect()
                ]
                .concat(),
                mapped: true,
                linear: false
            })
        );
        let linear = parse(Some("Linear,64x64f16")).unwrap();
        assert!(linear.linear && !linear.mapped && linear.kinds == [(64, 64, 16)]);
        assert_eq!(parse(Some("1,maped")), Err("maped".into()));
        assert_eq!(
            parse(Some("mapped,0")),
            Err("0".into()),
            "0 turns it off only alone"
        );
    }

    /// `linear`: a linear texture the GPU may write is wanted back whatever
    /// its kind; a tiled one, and a linear one it may not write, are not.
    /// Without the word none is, and the first of a kind is told.
    #[cfg(windows)]
    #[test]
    fn a_linear_target_is_wanted_back_in_linear_mode() {
        const RGBA8_UNORM: u32 = 28;
        const TARGET: u32 = 1;
        const UNORDERED: u32 = 4;
        let forced = ForcedMapped::new(true);
        let made = |layout, flags| crate::resource::test_texture_flagged(48, 24, RGBA8_UNORM, layout, 1, 1, flags);
        let linear = [made(1, TARGET), made(0x100, UNORDERED)];
        let others = [made(3, TARGET), made(0x109, UNORDERED), made(1, 0)];
        for on in [false, true] {
            forced.set_linear(on);
            assert_eq!(others.map(wanted), [false; 3], "linear: {on}");
            assert_eq!(linear.map(wanted), [on; 2], "linear: {on}");
        }
        assert!(!first_time((48, 24, RGBA8_UNORM), 2), "told while the word was missing");
        // The word alone is enough.
        forced.set(false);
        assert!(on() && linear.map(slot_watched) == [true; 2]);
        forced.set_linear(false);
        assert_eq!(linear.map(wanted), [false; 2]);
        for r in linear.into_iter().chain(others) {
            crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
        }
    }

    #[test]
    fn the_start_line_names_the_kinds() {
        let line = start_line(&parse(Some("1")).unwrap());
        assert!(
            line.contains("copied back") && !line.contains("mapped"),
            "{line}"
        );
        assert!(line.contains(
            "256x256 f41 (R32_FLOAT), 256x256 f16 (R32G32_FLOAT), 64x64 f16 (R32G32_FLOAT), 128x128 f36 (R16G16_UINT)"
        ));
        let line = start_line(&parse(Some("mapped,128x128f36")).unwrap());
        assert!(line.contains("textures the title maps to read (MACBOX_TEXTURE_BACK mapped) and these kinds: 128x128 f36"), "{line}");
        let line = start_line(&parse(Some("mapped")).unwrap());
        assert!(line.contains("writes to textures the title maps to read (MACBOX_TEXTURE_BACK mapped) are copied back"), "{line}");
        let line = start_line(&parse(Some("linear")).unwrap());
        assert!(line.contains("writes to linear textures (MACBOX_TEXTURE_BACK linear) are copied back"), "{line}");
    }

    /// A `Map` reads unless its read range is empty: null reads all of it;
    /// `{0, 0}` (the write-only idiom) and an end before its start read
    /// nothing.
    #[test]
    fn a_map_reads_unless_its_range_is_empty() {
        assert!(reads(None));
        assert!(reads(Some((0, 16))));
        assert!(reads(Some((8, 9))));
        assert!(!reads(Some((0, 0))));
        assert!(!reads(Some((16, 16))));
        assert!(!reads(Some((16, 8))));
    }

    /// Each kind of change invalidates only the landings it touches, and a
    /// ticket made afterwards holds.
    #[test]
    fn only_landings_whose_memory_changed_hands_are_off() {
        let tickets = Tickets::new();
        let first = tickets.track(91, 0, 0x1000, 0x2000);
        let next = tickets.track(92, 0, 0x2000, 0x3000);
        let far = tickets.track(93, 0, 0x4000, 0x5000);
        tickets.remapped(0x0f00, 0x200);
        assert!(!first.valid() && next.valid() && far.valid(), "a mapping over the first");
        tickets.remapped(0x3000, 0x1000);
        assert!(next.valid() && far.valid(), "a mapping between the two");
        tickets.replaced(0x2000);
        assert!(!next.valid() && far.valid(), "a texture made where the next lies");
        tickets.released(93);
        assert!(!far.valid(), "the far one's texture released");
        assert!(tickets.track(94, 0, 0x2000, 0x3000).valid());
        assert!(!tickets.while_valid(&far, || panic!("a landing whose memory changed hands")));
        let mut wrote = false;
        assert!(tickets.while_valid(&tickets.track(95, 0, 0x6000, 0x7000), || wrote = true));
        assert!(wrote);
    }

    /// A release while a landing writes waits until the write is done:
    /// the memory cannot go from under it.
    #[test]
    fn a_release_waits_for_the_landing_under_way() {
        use std::time::{Duration, Instant};
        let tickets = Arc::new(Tickets::new());
        let ticket = tickets.track(7, 0, 0x1000, 0x2000);
        let (started, ended) = (Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new(None)));
        let writer = {
            let (tickets, ticket, started, ended) = (tickets.clone(), ticket.clone(), started.clone(), ended.clone());
            std::thread::spawn(move || {
                tickets.while_valid(&ticket, || {
                    started.store(true, Ordering::Release);
                    std::thread::sleep(Duration::from_millis(50));
                    *ended.lock().unwrap() = Some(Instant::now());
                })
            })
        };
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        tickets.released(7);
        let released = Instant::now();
        assert!(writer.join().unwrap(), "the write began while the ticket held");
        let ended = ended.lock().unwrap().expect("the write ended");
        assert!(ended <= released, "the release went on before the write ended");
        assert!(!ticket.valid());
    }

    /// The host's copyable footprints of a 2D texture of `element` bytes per
    /// texel: offsets aligned to 512, row pitches to 256.
    fn footprints(width: u32, height: u32, element: u32, mips: u32) -> (Vec<Sub>, usize) {
        let (mut subs, mut at) = (Vec::new(), 0u64);
        let mut end = 0;
        for mip in 0..mips {
            let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
            let pitch = (w * element).next_multiple_of(256);
            at = at.next_multiple_of(512);
            subs.push(Sub { offset: at, pitch, rows: h, depth: 1 });
            // The last row without its padding, as the host counts it.
            end = at as usize + (h as usize - 1) * pitch as usize + (w * element) as usize;
            at += u64::from(pitch) * u64::from(h);
        }
        (subs, end)
    }

    fn layout(swizzle: Swizzle) -> gdk_formats::texture::Layout {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth_or_array: 1,
            mips: 3,
            format: 16,
            samples: 1,
            swizzle,
        })
        .unwrap();
        t.planes[0].layout.clone()
    }

    /// A 64x64 R32G32_FLOAT texture of three mips (one of the water's
    /// kinds), in the read-back buffer as the host lays it out, tiled into
    /// title memory: each texel where the console's layout puts it, the
    /// bytes no texel covers as the title had them.
    #[test]
    fn every_mip_is_tiled_where_the_console_reads_it() {
        let layout = layout(Swizzle::SW_4KB_S);
        let (subs, total) = footprints(64, 64, 8, 3);
        let texel = |mip: u32, x: u32, y: u32| ((u64::from(mip) + 1) << 48 | u64::from(y) << 16 | u64::from(x)).to_le_bytes();
        let mut mapped = vec![0xeeu8; total];
        for (mip, s) in subs.iter().enumerate() {
            for y in 0..s.rows {
                for x in 0..(64 >> mip) {
                    let at = s.offset as usize + (y * s.pitch + x * 8) as usize;
                    mapped[at..at + 8].copy_from_slice(&texel(mip as u32, x, y));
                }
            }
        }
        let mut tiled = vec![0xcdu8; layout.size as usize];
        tile_all(&layout, 3, &subs, &mapped, &mut tiled).unwrap();
        let mut covered = vec![false; tiled.len()];
        for mip in 0..3 {
            for y in 0..64 >> mip {
                for x in 0..64 >> mip {
                    let at = layout.offset(mip, x, y, 0).unwrap() as usize;
                    assert_eq!(tiled[at..at + 8], texel(mip, x, y), "mip {mip} ({x}, {y})");
                    covered[at..at + 8].fill(true);
                }
            }
        }
        let kept = tiled.iter().zip(&covered).filter(|&(_, &c)| !c).all(|(&b, _)| b == 0xcd);
        assert!(kept, "the bytes between and after the mips are the title's");
        // A buffer that ends short is refused before anything of the
        // subresource is written.
        let mut again = vec![0xcdu8; layout.size as usize];
        let short = &mapped[..subs[2].offset as usize + 100];
        assert!(matches!(tile_all(&layout, 3, &subs, short, &mut again), Err((Error::TooSmall, 2, 0))));
    }

    /// mac (`MACBOX_MICROTILE_TILE`): with tiling by whole micro tiles on,
    /// a landing writes the bytes the row walk writes, in each thin mode the
    /// kinds take (below 64 KiB blocks mip 0 by whole micro tiles; in 64 KiB
    /// blocks the three mips lie in the tail, walked).
    #[test]
    fn tiling_by_whole_micro_tiles_lands_the_same_bytes() {
        for swizzle in [
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            let layout = layout(swizzle);
            let (subs, total) = footprints(64, 64, 8, 3);
            let mapped: Vec<u8> = (0..total)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 9) as u8)
                .collect();
            let landed = |micro: bool| {
                gdk_formats::texture::set_microtile_tiling(micro);
                let mut tiled = vec![0xcdu8; layout.size as usize];
                tile_all(&layout, 3, &subs, &mapped, &mut tiled).unwrap();
                gdk_formats::texture::set_microtile_tiling(false);
                tiled
            };
            let walked = landed(false);
            let _ = gdk_formats::texture::take_microtile_tile_count();
            let tiles = landed(true);
            assert!(walked == tiles, "{swizzle:?}");
            let by_tiles = gdk_formats::texture::take_microtile_tile_count();
            if swizzle.block_log2() < Some(16) {
                assert!(by_tiles >= 1, "{swizzle:?}: by whole micro tiles");
            }
        }
    }

    /// A pipe and bank XOR mode is not tiled (these are refused when
    /// noted, before any copy is made).
    #[test]
    fn xor_modes_are_not_tiled() {
        let layout = layout(Swizzle::SW_64KB_R_X);
        assert!(!layout.addressable());
        let (subs, total) = footprints(64, 64, 8, 3);
        let mut tiled = vec![0xcdu8; layout.size as usize];
        assert!(matches!(tile_all(&layout, 3, &subs, &vec![0; total], &mut tiled), Err((Error::Unsupported, 0, 0))));
        assert!(tiled.iter().all(|&b| b == 0xcd));
    }

    /// Of a texture copied by several lists of a submission, the last
    /// list's copy lands (a list named twice too); others land in order.
    #[test]
    fn the_last_copy_of_each_texture_lands() {
        let (a, b, c) = ((1, 0x1000), (2, 0x2000), (3, 0x1000));
        assert_eq!(last_of_each(&[]), Vec::<bool>::new());
        assert_eq!(last_of_each(&[a, b, a, c, b]), [false, false, true, true, true]);
        assert_eq!(last_of_each(&[a, a]), [false, true]);
    }

    #[test]
    fn the_frame_line_counts_per_frame() {
        let line = frame_line([8, 4, 2_000_000, 30_000, 2, 1, 0, 0, 6, 2], 2.0, false);
        assert!(line.contains("2.0 textures/frame landed"), "{line}");
        assert!(line.contains("1.00 MB/frame in 15.0 ms/frame"), "{line}");
        assert!(line.contains("4.0/frame copied on the GPU"), "{line}");
        assert!(line.contains("1.0 left to a later copy"), "{line}");
        assert!(line.contains("0.5 skipped as the title"), "{line}");
        assert!(!line.contains("census"), "{line}");
        let line = frame_line([8, 4, 2_000_000, 30_000, 2, 1, 0, 0, 6, 2], 2.0, true);
        assert!(line.ends_with("per frame 3.0 NaN and 1.0 infinite float channels in the textures read back"), "{line}");
    }

    /// The census counts float channels whose exponent bits are all ones:
    /// NaN with a mantissa, infinite without; never integer formats.
    #[test]
    fn the_census_counts_nan_and_infinite_float_channels() {
        let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let halves = |h: &[u16]| h.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>();
        // R32_FLOAT: quiet and signalling NaN, a negative NaN, +/-inf, a
        // denormal, the largest finite value, 1.0 and -0.
        let r32 = words(&[
            0x7fc0_0000,
            0x7f80_0001,
            0xffc0_0001,
            0x7f80_0000,
            0xff80_0000,
            0x0000_0001,
            0x7f7f_ffff,
            0x3f80_0000,
            0x8000_0000,
        ]);
        assert_eq!(float_census(41, &r32), [3, 2]);
        assert_eq!(float_census(2, &r32[..8]), [2, 0], "R32G32B32A32_FLOAT, a partial texel counted by channel");
        // R16G16B16A16_FLOAT: +inf, -inf, a NaN, the largest finite half,
        // a denormal half, 1.0.
        let r16 = halves(&[0x7c00, 0xfc00, 0x7e00, 0x7bff, 0x0001, 0x3c00, 0xfe01, 0]);
        assert_eq!(float_census(10, &r16), [2, 2]);
        assert_eq!(float_census(34, &r16), [2, 2], "R16G16_FLOAT");
        // Integer and normalised formats count nothing, whatever the bits.
        let ints = halves(&[0x7f80, 0x7c00, 0xffff, 0x7e00]);
        for format in [36, 35, 37, 42, 28, 24, 1, 39] {
            assert_eq!(float_census(format, &ints), [0, 0], "format {format}");
            assert_eq!(float_census(format, &r32), [0, 0], "format {format}");
        }
    }

    /// A read-back buffer's rows are counted to their last texel, not into
    /// the padding the host's pitch leaves after them; every mip counts.
    #[test]
    fn the_census_reads_texels_not_row_padding() {
        let layout = layout(Swizzle::SW_4KB_S);
        let (subs, total) = footprints(64, 64, 8, 3);
        // Padding of NaNs everywhere, then each texel one NaN and one inf
        // channel in the first two rows of each mip.
        let mut mapped = words_of(0x7fc0_0000, total);
        let mut texels = 0;
        for (mip, s) in subs.iter().enumerate() {
            for y in 0..s.rows {
                for x in 0..(64u32 >> mip) {
                    let at = s.offset as usize + (y * s.pitch + x * 8) as usize;
                    let (a, b) = if y < 2 { (0x7fc0_0000u32, 0xff80_0000u32) } else { (0x3f80_0000, 0) };
                    mapped[at..at + 4].copy_from_slice(&a.to_le_bytes());
                    mapped[at + 4..at + 8].copy_from_slice(&b.to_le_bytes());
                    texels += u64::from(y < 2);
                }
            }
        }
        assert_eq!(texels, 2 * (64 + 32 + 16));
        assert_eq!(census_subs(16, &layout, 3, &subs, &mapped), [texels, texels]);
        assert_eq!(census_subs(36, &layout, 3, &subs, &mapped), [0, 0], "not a float format");
    }

    /// `n` bytes of the little-endian word `w` repeated.
    fn words_of(w: u32, n: usize) -> Vec<u8> {
        w.to_le_bytes().iter().copied().cycle().take(n).collect()
    }

    /// A landing writes through pages a copy of the memory guards (the
    /// kernel copy alone leaves them unwritten), and that copy takes the
    /// pages again.
    #[cfg(windows)]
    #[test]
    fn a_landing_writes_through_guarded_pages_and_tells_the_copies_there() {
        use crate::watch::PAGE;
        use crate::watch::tests::{free, pool};
        if !crate::watch::fault_tracking() {
            return; // tracking turned off for this run
        }
        let p = pool(2);
        let copy = crate::watch::track(p, 2 * PAGE, true).expect("a pool is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)], "guarded now");
        let bytes: Vec<u8> = (0..PAGE + 100).map(|i| (i % 251) as u8 + 1).collect();
        // SAFETY: the pool's committed pages.
        let memory = |at: usize, n: usize| unsafe { std::slice::from_raw_parts(at as *const u8, n) }.to_vec();
        crate::host::write_mapped((p + 50) as *mut u8, bytes.as_ptr(), bytes.len());
        assert!(memory(p, 2 * PAGE).iter().all(|&b| b == 0), "a guarded page refuses the kernel's copy");
        assert!(!copy.changed(p / PAGE) && !copy.changed(p / PAGE + 1));
        write_title(p + 50, &bytes);
        assert_eq!(memory(p + 50, bytes.len()), bytes);
        assert!(memory(p, 50).iter().all(|&b| b == 0), "nothing before it");
        assert!(copy.changed(p / PAGE) && copy.changed(p / PAGE + 1), "the copy takes both pages again");
        drop(copy);
        free(p);
    }
}
