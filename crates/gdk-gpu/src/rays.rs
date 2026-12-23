//! mac (`MACBOX_HW_RAYS`): the title's calls into its acceleration-structure
//! builder, read beside the builder.
//!
//! The builder (`XboxBvhBuilder.dll`, `crate::pipeline`) records its work
//! into the title's list like any other code. [`tap`] puts a function of
//! ours in front of three of its exports: it passes every argument on, and
//! once the builder has recorded, reads from the same arguments where each
//! structure goes and how big it can be ([`Ask`]). The list keeps the asks
//! and records them after the builder's dispatches
//! (`crate::list::metal`), so the Metal structures (`crate::metal::rays`)
//! are made from what those dispatches wrote.
//!
//! What the dispatches did decides ([`Tally::fate`]): a builder held back
//! this frame leaves its structures as they were, and one that ran in part
//! leaves them unknown, so walks of them read their nodes.
//!
//! The exports' arguments and the sizes of their entries are from two GPL-3
//! forks of this project, sahib453/WinMac and srt54558's; the inputs are
//! D3D12's public `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gdk_shader::emit::RAY_SITE_WHY;
use gdk_shader::rays::RAY_SLOTS;

use crate::descriptor::metal::Entry;
use crate::metal::Stream;
use crate::metal::rays::{Ask, Lease};
use crate::object::This;

/// The builder's exports by the start of their mangled names, with what
/// stands in front of each. Its prebuild query builds nothing: not here.
const EXPORTS: [(&str, *const ()); 3] = [
    ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", build as *const ()),
    ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", rehydrate as *const ()),
    ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", copy as *const ()),
];
const BUILD: usize = 0;
const REHYDRATE: usize = 1;
const COPY: usize = 2;

/// The builder's own functions, in the order of [`EXPORTS`].
static ORIGINALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
/// Their whole mangled names.
static NAMES: Mutex<[String; 3]> = Mutex::new([const { String::new() }; 3]);

/// Bytes of an entry of the build and rehydrate exports' arrays.
const BUILD_BYTES: usize = 80;
const REHYDRATE_BYTES: usize = 48;
/// Of an entry: the destination, then the inputs.
const ENTRY_READ: usize = 8 + 24;
/// `D3D12_RAYTRACING_GEOMETRY_DESC`.
const GEOMETRY_BYTES: usize = 56;
/// An array longer than this is not read.
const MOST_READ: usize = 64 << 20;

/// What the title gets for export `symbol` (`#n`: by ordinal) of its DLL
/// `dll`, found at `original`: `original`, or with `MACBOX_HW_RAYS` for the
/// builder's exports a function of ours that calls it.
pub fn tap(dll: &str, symbol: &str, original: usize) -> usize {
    if original == 0 || !dll.eq_ignore_ascii_case(crate::pipeline::BVH_BUILDER) || !on() {
        return original;
    }
    if symbol.starts_with('#') {
        static ORDINALS: AtomicU64 = AtomicU64::new(0);
        count(&ORDINALS, |n| {
            tracing::warn!(n, symbol, "MACBOX_HW_RAYS: an export of the BVH builder asked for by ordinal is not read");
        });
        return original;
    }
    let Some(which) = EXPORTS.iter().position(|(name, _)| symbol.starts_with(name)) else {
        if symbol.contains("RaytracingAccelerationStructure") && !symbol.contains("PrebuildInfo") {
            tracing::warn!(symbol, "MACBOX_HW_RAYS: what this BVH builder export builds is not read");
        }
        return original;
    };
    // An overload has other arguments and an original of its own. The same
    // export again may be of the DLL mapped anew: its new address counts.
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if names[which].is_empty() {
        names[which] = symbol.to_owned();
    } else if names[which] != symbol {
        tracing::warn!(symbol, read = names[which], "MACBOX_HW_RAYS: an overload of a BVH builder export is not read");
        return original;
    }
    ORIGINALS[which].store(original, Ordering::Release);
    tracing::info!(symbol, "MACBOX_HW_RAYS: calls of this BVH builder export are read");
    EXPORTS[which].1 as usize
}

fn on() -> bool {
    #[cfg(test)]
    if seam::on() {
        return true;
    }
    crate::metal::rays::asked_for()
}

/// Counts in `counter`, and says so (`say`, with the count) the first time
/// and at some later ones.
fn count(counter: &AtomicU64, say: impl FnOnce(u64)) {
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if matches!(n, 1 | 100 | 10_000 | 1_000_000) {
        say(n);
    }
}

// The exports. Each returns what the builder's own returned (whole, also
// where the export is declared to return nothing).

/// `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`.
extern "system" fn build(this: usize, list: usize, count: u32, descs: usize) -> usize {
    // SAFETY: the export's address, put there before the title had this
    // function; its arguments are passed on as they came.
    let original: extern "system" fn(usize, usize, u32, usize) -> usize =
        unsafe { std::mem::transmute(ORIGINALS[BUILD].load(Ordering::Acquire)) };
    let (result, tally) = tallied(|| original(this, list, count, descs));
    built(list, tally.fate(false), count, descs, BUILD_BYTES);
    result
}

/// `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// sources)`, which returns an `HRESULT`.
extern "system" fn rehydrate(this: usize, list: usize, count: u32, descs: usize, sources: usize) -> usize {
    // SAFETY: as in `build`.
    let original: extern "system" fn(usize, usize, u32, usize, usize) -> usize =
        unsafe { std::mem::transmute(ORIGINALS[REHYDRATE].load(Ordering::Acquire)) };
    let (result, tally) = tallied(|| original(this, list, count, descs, sources));
    let failed = (result as i32) < 0;
    built(list, if failed { Fate::Unknown } else { tally.fate(false) }, count, descs, REHYDRATE_BYTES);
    result
}

/// `CopyRaytracingAccelerationStructure(list, dest, source, mode)`.
extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) -> usize {
    // SAFETY: as in `build`.
    let original: extern "system" fn(usize, usize, u64, u64, u32) -> usize =
        unsafe { std::mem::transmute(ORIGINALS[COPY].load(Ordering::Acquire)) };
    let (result, tally) = tallied(|| original(this, list, dest, source, mode));
    copied(list, tally.fate(true), dest, source, mode);
    result
}

/// What a command recorded while an export runs did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Did {
    /// A dispatch was recorded.
    Ran,
    /// A dispatch was held back with the builder (`crate::pipeline::held_back`).
    Held,
    /// A dispatch or copy was dropped.
    Dropped,
    /// A buffer copy was recorded.
    Copied,
}

/// What an export's commands did, by [`Did`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    ran: u32,
    held: u32,
    dropped: u32,
    copied: u32,
}

/// What a call left at its destinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fate {
    /// What it was asked for.
    Built,
    /// What was there before.
    Kept,
    /// Nobody knows.
    Unknown,
    /// The call recorded no dispatch, so nobody knows here either.
    Unseen,
}

impl Tally {
    /// `copies`: a buffer copy does the export's work as a dispatch does
    /// (the copy export; a build's copies only bring its dispatches data).
    fn fate(self, copies: bool) -> Fate {
        let ran = self.ran + if copies { self.copied } else { 0 };
        match (ran, self.held, self.dropped) {
            (0, 0, 0) => Fate::Unseen,
            (_, 0, 0) => Fate::Built,
            (0, _, 0) => Fate::Kept,
            _ => Fate::Unknown,
        }
    }
}

thread_local! {
    /// The tally of the export this thread is in.
    static TALLY: Cell<Option<Tally>> = const { Cell::new(None) };
}

/// A list recorded a command on this thread (or did not): counted if an
/// export of the builder is what records.
/// `pipeline`: the title pipeline of a dispatch, null for a copy. The
/// builder's own dispatches outside its exports are counted apart: they
/// would be structures we do not see.
#[inline]
pub(crate) fn note(did: Did, pipeline: This) {
    let Some(mut t) = TALLY.get() else {
        if !pipeline.is_null() && on() && crate::pipeline::of_builder(pipeline) {
            OUTSIDE.fetch_add(1, Ordering::Relaxed);
        }
        return;
    };
    *match did {
        Did::Ran => &mut t.ran,
        Did::Held => &mut t.held,
        Did::Dropped => &mut t.dropped,
        Did::Copied => &mut t.copied,
    } += 1;
    TALLY.set(Some(t));
}

/// Whether an export of the builder is recording on this thread: never
/// without the switch.
pub(crate) fn in_export() -> bool {
    TALLY.get().is_some()
}

fn tallied<R>(call: impl FnOnce() -> R) -> (R, Tally) {
    let outer = TALLY.replace(Some(Tally::default()));
    let result = call();
    let tally = TALLY.replace(outer).unwrap_or_default();
    INSIDE.fetch_add(u64::from(tally.ran + tally.held + tally.dropped), Ordering::Relaxed);
    (result, tally)
}

/// `len` bytes of title memory at `at`; none where they cannot be read.
fn read(at: u64, len: usize) -> Option<Vec<u8>> {
    if len > MOST_READ || (at == 0 && len != 0) {
        return None;
    }
    let mut bytes = vec![0; len];
    (len == 0 || crate::host::read_into(at as *const u8, &mut bytes)).then_some(bytes)
}

fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn qword(bytes: &[u8], at: usize) -> u64 {
    u64::from(dword(bytes, at)) | u64::from(dword(bytes, at + 4)) << 32
}

/// The structure an array entry (its first [`ENTRY_READ`] bytes) asks for,
/// and whether it is a top level. One of other things than triangles, or
/// whose geometries are not in an array or cannot be read, is [`Ask::Forget`].
fn entry_ask(entry: &[u8]) -> (Ask, bool) {
    let dest = qword(entry, 0);
    let [kind, _flags, number, layout] = std::array::from_fn(|i| dword(entry, 8 + 4 * i));
    match kind {
        // The instances are read from the finished structure, not here.
        0 => (Ask::Top { dest, instances: number }, true),
        1 if layout == 0 => {
            let geometries = read(qword(entry, 24), number as usize * GEOMETRY_BYTES);
            let unread = geometries.is_none();
            let triangles = geometries.and_then(|g| triangles(&g));
            if triangles.is_none() {
                NOT_TAKEN[if unread { 2 } else { 0 }].fetch_add(1, Ordering::Relaxed);
            }
            (triangles.map_or(Ask::Forget { dest }, |triangles| Ask::Bottom { dest, triangles }), false)
        }
        _ => {
            NOT_TAKEN[1].fetch_add(1, Ordering::Relaxed);
            (Ask::Forget { dest }, false)
        }
    }
}

/// The most triangles geometries described at `geometries` have; none if
/// one is not of triangles.
fn triangles(geometries: &[u8]) -> Option<u32> {
    let mut all = 0u64;
    for g in geometries.as_chunks::<GEOMETRY_BYTES>().0 {
        // D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES.
        if dword(g, 0) != 0 {
            return None;
        }
        // Index count, vertex count, index buffer.
        let corners = if qword(g, 32) != 0 { dword(g, 24) } else { dword(g, 28) };
        all += u64::from(corners / 3);
    }
    u32::try_from(all).ok()
}

/// After a build or rehydrate of `count` entries of `bytes` at `descs`.
fn built(list: usize, fate: Fate, count: u32, descs: usize, bytes: usize) {
    if count == 0 || !ready() {
        return;
    }
    let Some(entries) = read(descs as u64, count as usize * bytes) else {
        static UNREAD: AtomicU64 = AtomicU64::new(0);
        self::count(&UNREAD, |n| {
            tracing::warn!(n, count, "MACBOX_HW_RAYS: a BVH builder call whose descriptions cannot be read");
        });
        return;
    };
    let mut top = false;
    let asks = entries
        .chunks_exact(bytes)
        .map(|e| {
            let (ask, is_top) = entry_ask(&e[..ENTRY_READ]);
            top |= is_top;
            ask
        })
        .collect();
    hand_over(list, fate, asks, top);
}

/// After a copy: a clone (0) or compaction (1) makes at `dest` what stands
/// at `source`, if that is known; other modes write or read other formats.
fn copied(list: usize, fate: Fate, dest: u64, source: u64, mode: u32) {
    if !ready() {
        return;
    }
    let there = (mode <= 1)
        .then(|| crate::list::metal::waiting_ask(list as This, source).or_else(|| known(source)))
        .flatten();
    let ask = match there {
        Some(Ask::Bottom { triangles, .. }) => Ask::Bottom { dest, triangles },
        Some(Ask::Top { instances, .. }) => Ask::Top { dest, instances },
        Some(Ask::Forget { .. }) | None => Ask::Forget { dest },
    };
    // An unknown one may have been a top level.
    hand_over(list, fate, vec![ask], !matches!(ask, Ask::Bottom { .. }));
}

/// Gives what a call asked for to the list it recorded into. `top`: it is
/// needed before the list's next dispatch.
fn hand_over(list: usize, fate: Fate, mut asks: Vec<Ask>, top: bool) {
    asks.retain(|a| a.dest() != 0);
    count(&CALLS[fate as usize], |n| match fate {
        Fate::Unseen => tracing::warn!(
            n,
            "MACBOX_HW_RAYS: a BVH builder call recorded no dispatch, so what it builds is not known to be there: walks of it read its nodes"
        ),
        _ => tracing::info!(n, ?fate, structures = asks.len(), "MACBOX_HW_RAYS: BVH builder calls read"),
    });
    match fate {
        Fate::Built => {}
        Fate::Kept => return,
        Fate::Unknown | Fate::Unseen => forget_all(&mut asks),
    }
    if asks.is_empty() {
        return;
    }
    let list = list as This;
    if crate::list::metal::is_list(list) {
        // One not known any more must not be walked as before either.
        let now = top || asks.iter().any(|a| matches!(a, Ask::Forget { .. }));
        crate::list::metal::take_asks(list, asks, now);
        return;
    }
    static FOREIGN: AtomicU64 = AtomicU64::new(0);
    count(&FOREIGN, |n| {
        tracing::warn!(n, "MACBOX_HW_RAYS: a BVH builder call into a list that is not ours");
    });
    forget_all(&mut asks);
    with_homeless(|h| h.append(&mut asks));
}

/// Turns every ask into [`Ask::Forget`].
pub(crate) fn forget_all(asks: &mut [Ask]) {
    for a in asks {
        *a = Ask::Forget { dest: a.dest() };
    }
}

/// Asks (all [`Ask::Forget`]) of calls without a list of ours: the next
/// segment recorded takes them.
#[cfg(not(test))]
static HOMELESS: Mutex<Vec<Ask>> = Mutex::new(Vec::new());
#[cfg(test)]
thread_local! {
    /// A test's own, so that no other test's list records them.
    static HOMELESS: &'static Mutex<Vec<Ask>> = Box::leak(Box::default());
}
/// How many wait in [`HOMELESS`] (always 0 without the switch).
static ANY_HOMELESS: AtomicUsize = AtomicUsize::new(0);

fn with_homeless<R>(f: impl FnOnce(&mut Vec<Ask>) -> R) -> R {
    #[cfg(not(test))]
    let homeless = &HOMELESS;
    #[cfg(test)]
    let homeless = HOMELESS.with(|h| *h);
    let mut h = homeless.lock().unwrap_or_else(|e| e.into_inner());
    let before = h.len();
    let result = f(&mut h);
    ANY_HOMELESS.fetch_add(h.len().wrapping_sub(before), Ordering::Relaxed);
    result
}

/// Takes the asks that wait for a list.
pub(crate) fn take_homeless() -> Vec<Ask> {
    if ANY_HOMELESS.load(Ordering::Relaxed) == 0 {
        return Vec::new();
    }
    with_homeless(std::mem::take)
}

// What a run says of itself ([`line`]), since its start.

/// Calls of the builder's exports, by [`Fate`].
static CALLS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The builder's dispatches inside those, and outside.
static INSIDE: AtomicU64 = AtomicU64::new(0);
static OUTSIDE: AtomicU64 = AtomicU64::new(0);
/// Bottom levels no structure is made of: one of other things than triangles,
/// described another way than in an array, and descriptions that cannot be
/// read.
static NOT_TAKEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Structures recorded, and those at memory that a second buffer of Metal's
/// covers too, any of it (`crate::metal::memory::doubled_in`): if the builder
/// writes through that one, the GPU's caches have to be pushed out before our
/// kernels read it (`crate::metal::rays`).
static PLACES: AtomicU64 = AtomicU64::new(0);
static DOUBLED: AtomicU64 = AtomicU64::new(0);

/// A structure of up to `bytes` at `dest` is recorded.
pub(crate) fn note_place(dest: u64, bytes: u64) {
    PLACES.fetch_add(1, Ordering::Relaxed);
    DOUBLED.fetch_add(crate::metal::memory::doubled_in(dest, bytes).into(), Ordering::Relaxed);
}

/// Dispatches of programs with a ray query, and those recorded while a valid
/// top level stood (as the CPU sees it, some frames behind the GPU): any top
/// level, not the one the walk starts from.
static WALKS: AtomicU64 = AtomicU64::new(0);
static WALKS_WITH_TOP: AtomicU64 = AtomicU64::new(0);

/// A dispatch of a program with a ray query is recorded.
pub(crate) fn note_walk() {
    WALKS.fetch_add(1, Ordering::Relaxed);
    WALKS_WITH_TOP.fetch_add(crate::metal::rays::any_top().into(), Ordering::Relaxed);
}

/// The title's compute programs with box tests, each once (a program can
/// have several pipelines and forms).
#[derive(Default)]
struct Programs {
    seen: std::collections::HashSet<String>,
    /// With a query for all of their tests, for some of them, and without.
    whole: u32,
    partly: u32,
    without: u32,
    /// Programs with a test that is not served, by reason; a program can
    /// have several.
    why: [u32; WHY_NOT.len()],
}

/// Why a program's box test is not served: as `gdk_shader` says, or that a
/// program with tests a query could answer makes none, their nodes not being
/// read by address.
const WHY_NOT: [&str; RAY_SITE_WHY.len() + 1] = {
    let mut why = ["nodes not read by address"; RAY_SITE_WHY.len() + 1];
    let mut i = 0;
    while i < RAY_SITE_WHY.len() {
        why[i] = RAY_SITE_WHY[i];
        i += 1;
    }
    why
};

static PROGRAMS: Mutex<Option<Programs>> = Mutex::new(None);

impl Programs {
    /// A compute program with these box tests was translated, with a query
    /// or none; whether it is a new one.
    fn note(&mut self, hash: &str, sites: gdk_shader::emit::RaySites, query: bool) -> bool {
        if !self.seen.insert(hash.to_owned()) {
            return false;
        }
        let not = sites.not.iter().sum::<u32>();
        *match (query, not) {
            (false, _) => &mut self.without,
            (true, 0) => &mut self.whole,
            (true, _) => &mut self.partly,
        } += 1;
        let by_address = u32::from(!query && sites.served != 0);
        for (n, k) in self.why.iter_mut().zip(sites.not.into_iter().chain([by_address])) {
            *n += u32::from(k != 0);
        }
        true
    }
}

/// A compute program of the title's was translated as `options` say
/// (`MACBOX_HW_RAYS`: they ask for ray queries) to `dxil`, or not: whether
/// it tests boxes, and a query answers them. Said once a program.
pub(crate) fn note_program(hash: &str, container: &[u8], options: gdk_shader::emit::Options, dxil: Option<&[u8]>) {
    if options.hw_rays == gdk_shader::rays::HwRays::Auto && dxil.is_some_and(gdk_shader::rays::has_query) {
        crate::metal::rays_guard::note_program(hash, container);
    }
    if PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|p| p.seen.contains(hash)) {
        return;
    }
    let Some(sites) = gdk_shader::emit::ray_sites(container, options, dxil.is_some()) else { return };
    let query = dxil.is_some_and(gdk_shader::rays::has_query);
    let new = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().note(hash, sites, query);
    if new {
        tracing::info!(
            hash,
            query,
            translated = dxil.is_some(),
            tests = sites.all(),
            could_be_served = sites.served,
            not_served = %by_reason(&RAY_SITE_WHY, &sites.not),
            "MACBOX_HW_RAYS: a compute program with box tests"
        );
    }
}

/// The reasons that count, with how often.
pub(crate) fn by_reason(why: &[&str], n: &[u32]) -> String {
    let some = why.iter().zip(n).filter(|(_, n)| **n != 0);
    some.map(|(why, n)| format!("{why} {n}")).collect::<Vec<_>>().join(", ")
}

/// What `MACBOX_HW_RAYS` did since the start, in one line: one run of a
/// title is to tell whether its walks are served, and if not, where they
/// fall out. `None` without the switch.
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let get = |n: &AtomicU64| n.load(Ordering::Relaxed);
    let programs = {
        let p = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
        p.as_ref().map_or_else(
            || "none with box tests".to_owned(),
            |p| {
                let why = by_reason(&WHY_NOT, &p.why);
                let why = if why.is_empty() { why } else { format!(" ({why})") };
                format!("{} with a query, {} with one for some of their box tests, {} without{why}", p.whole, p.partly, p.without)
            },
        )
    };
    let builder = if ORIGINALS.iter().all(|o| o.load(Ordering::Relaxed) == 0) {
        "its exports were not asked for".to_owned()
    } else {
        let [built, kept, unknown, unseen] = [Fate::Built, Fate::Kept, Fate::Unknown, Fate::Unseen].map(|f| get(&CALLS[f as usize]));
        format!("calls built {built}, held back {kept}, in part {unknown}, without a dispatch {unseen}")
    };
    let structures = if crate::metal::rays::ready() {
        crate::metal::rays::counts().line()
    } else {
        "not to be had (see the warning)".to_owned()
    };
    let (walks, with_top) = (get(&WALKS), get(&WALKS_WITH_TOP));
    let scores = match crate::metal::rays::scores() {
        [0, 0] => "none".to_owned(),
        [asking, reading] => format!("{asking} programs go on asking queries, {reading} mostly read their nodes"),
    };
    let [boxes, layout, unread] = NOT_TAKEN.each_ref().map(get);
    Some(format!(
        "programs: {programs}, pipelines refused with a query {}; walks: {walks} dispatches, {with_top} while some top level was valid; \
         scores: {scores}; \
         builder: {builder}, its dispatches {} in its exports, {} outside; \
         bottom levels not of triangles {boxes}, not in an array {layout}, not read {unread}; \
         structures recorded: {}, {} of them at memory with a second Metal buffer; {structures}",
        crate::pipeline::queries_refused(),
        get(&INSIDE),
        get(&OUTSIDE),
        get(&PLACES),
        get(&DOUBLED),
    ))
}

/// What became of trees that may have been read half old since the last call:
/// printed before the summary of the same time. `None` without the switch.
pub(crate) fn window() -> Option<String> {
    if !on() {
        return None;
    }
    let (frames, old) = crate::metal::rays::window()?;
    Some(format!("hardware rays in the {frames} frames before this: {}", old.line()))
}

/// Tests: the builder's dispatches inside its exports and outside, walks,
/// and those with a valid top level.
#[cfg(test)]
pub(crate) fn dispatches() -> [u64; 4] {
    [&INSIDE, &OUTSIDE, &WALKS, &WALKS_WITH_TOP].map(|n| n.load(Ordering::Relaxed))
}

/// Frames between lines of [`line`] in the log.
const LINE_FRAMES: u64 = 600;

// `crate::metal::rays`, or what a test put in its place.

fn ready() -> bool {
    #[cfg(test)]
    if seam::on() {
        return true;
    }
    crate::metal::rays::ready()
}

fn known(dest: u64) -> Option<Ask> {
    #[cfg(test)]
    if let Some(known) = seam::with(|s| s.known.iter().rev().find(|a| a.dest() == dest).copied()) {
        return known;
    }
    crate::metal::rays::known(dest)
}

/// See `crate::metal::rays::heap_entries`.
pub(crate) fn heap_entries() -> Option<[Entry; RAY_SLOTS as usize]> {
    #[cfg(test)]
    if let Some(entries) = seam::with(|s| s.entries) {
        return entries;
    }
    crate::metal::rays::heap_entries()
}

/// See `crate::metal::rays::owes`.
pub(crate) fn owes() -> bool {
    #[cfg(test)]
    if let Some(owes) = seam::with(|s| std::mem::take(&mut s.owes)) {
        return owes;
    }
    crate::metal::rays::owes()
}

/// See `crate::metal::rays::record`.
pub(crate) fn record(stream: &mut Stream, keep: &mut Vec<Arc<Lease>>, tables: (u64, u64), asks: &[Ask]) {
    #[cfg(test)]
    if seam::with(|s| s.recorded.push((stream.words().len(), tables, asks.to_vec()))).is_some() {
        return;
    }
    crate::metal::rays::record(stream, keep, tables, asks);
}

/// A frame was presented: `crate::metal::rays::frame`, with the switch.
pub(crate) fn frame() {
    #[cfg(test)]
    if seam::with(|s| s.frames += 1).is_some() {
        return;
    }
    if on() {
        crate::metal::rays::frame();
        crate::metal::rays_guard::frame();
        static FRAMES: AtomicU64 = AtomicU64::new(0);
        if (FRAMES.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(LINE_FRAMES)
            && let Some(line) = line()
        {
            tracing::info!("hardware rays since the start: {line}");
            for line in crate::metal::rays_guard::lines() {
                tracing::info!("hardware rays, {line}");
            }
        }
    }
}

/// Tests: stands in for `crate::metal::rays` on the thread that puts it there.
#[cfg(test)]
pub(crate) mod seam {
    use super::*;

    #[derive(Default)]
    pub(crate) struct Seam {
        /// What stands where, for copies.
        pub(crate) known: Vec<Ask>,
        pub(crate) entries: Option<[Entry; RAY_SLOTS as usize]>,
        /// Something was forgotten that the next recording says.
        pub(crate) owes: bool,
        /// What was recorded: the stream's words before it, the tables and
        /// the asks.
        pub(crate) recorded: Vec<(usize, (u64, u64), Vec<Ask>)>,
        pub(crate) frames: u32,
    }

    thread_local! {
        static SEAM: std::cell::RefCell<Option<Seam>> = const { std::cell::RefCell::new(None) };
    }

    /// The stand-in, taken away with this.
    pub(crate) struct Put(());

    impl Put {
        pub(crate) fn new(seam: Seam) -> Put {
            SEAM.set(Some(seam));
            Put(())
        }
    }

    impl Drop for Put {
        fn drop(&mut self) {
            SEAM.set(None);
        }
    }

    pub(crate) fn on() -> bool {
        SEAM.with_borrow(Option::is_some)
    }

    pub(crate) fn with<R>(f: impl FnOnce(&mut Seam) -> R) -> Option<R> {
        SEAM.with_borrow_mut(|s| s.as_mut().map(f))
    }

    /// What was recorded since the last time.
    pub(crate) fn recorded() -> Vec<(usize, (u64, u64), Vec<Ask>)> {
        with(|s| std::mem::take(&mut s.recorded)).unwrap_or_default()
    }
    type Body = Box<dyn FnMut(&[u64]) -> usize>;
    thread_local! {
        static BODY: std::cell::RefCell<Option<Body>> = const { std::cell::RefCell::new(None) };
    }

    fn body(arguments: &[u64]) -> usize {
        BODY.with_borrow_mut(|b| b.as_mut().map_or(0, |b| b(arguments)))
    }

    extern "system" fn fake_build(this: usize, list: usize, count: u32, descs: usize) -> usize {
        body(&[this as u64, list as u64, count.into(), descs as u64])
    }

    extern "system" fn fake_rehydrate(this: usize, list: usize, count: u32, descs: usize, sources: usize) -> usize {
        body(&[this as u64, list as u64, count.into(), descs as u64, sources as u64])
    }

    extern "system" fn fake_copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) -> usize {
        body(&[this as u64, list as u64, dest, source, mode.into()])
    }

    /// A builder whose exports all do `does` with their arguments (on this
    /// thread), as the title sees it with the switch on.
    pub(crate) struct Builder {
        pub(crate) build: extern "system" fn(usize, usize, u32, usize) -> usize,
        pub(crate) rehydrate: extern "system" fn(usize, usize, u32, usize, usize) -> usize,
        pub(crate) copy: extern "system" fn(usize, usize, u64, u64, u32) -> usize,
    }

    /// The whole mangled name [`builder`]'s export `which` goes by.
    pub(super) fn name(which: usize) -> String {
        format!("{}QEAAXPEAUList@@@Z", EXPORTS[which].0)
    }

    pub(crate) fn builder(does: impl FnMut(&[u64]) -> usize + 'static) -> Builder {
        BODY.set(Some(Box::new(does)));
        let tapped = |which: usize, original: *const ()| {
            let name = name(which);
            let ours = tap("XBOXBVHBUILDER.dll", &name, original as usize);
            assert_ne!(ours, original as usize, "{name}");
            ours
        };
        // SAFETY: the functions of `EXPORTS`, with their own signatures.
        unsafe {
            Builder {
                build: std::mem::transmute::<usize, extern "system" fn(usize, usize, u32, usize) -> usize>(tapped(BUILD, fake_build as *const ())),
                rehydrate: std::mem::transmute::<usize, extern "system" fn(usize, usize, u32, usize, usize) -> usize>(tapped(REHYDRATE, fake_rehydrate as *const ())),
                copy: std::mem::transmute::<usize, extern "system" fn(usize, usize, u64, u64, u32) -> usize>(tapped(COPY, fake_copy as *const ())),
            }
        }
    }

    /// `D3D12_RAYTRACING_GEOMETRY_DESC`: `kind`, indices, vertices and the
    /// index buffer.
    pub(crate) fn geometry(kind: u32, indices: u32, vertices: u32, index_buffer: u64) -> [u8; GEOMETRY_BYTES] {
        let mut g = [0u8; GEOMETRY_BYTES];
        g[0..4].copy_from_slice(&kind.to_le_bytes());
        g[24..28].copy_from_slice(&indices.to_le_bytes());
        g[28..32].copy_from_slice(&vertices.to_le_bytes());
        g[32..40].copy_from_slice(&index_buffer.to_le_bytes());
        g
    }

    /// An entry of `bytes` of an export's array.
    pub(crate) fn entry(bytes: usize, dest: u64, kind: u32, number: u32, layout: u32, at: u64) -> Vec<u8> {
        let mut e = vec![0xEE; bytes];
        e[0..8].copy_from_slice(&dest.to_le_bytes());
        for (i, v) in [kind, 0, number, layout].into_iter().enumerate() {
            e[8 + 4 * i..][..4].copy_from_slice(&v.to_le_bytes());
        }
        e[24..32].copy_from_slice(&at.to_le_bytes());
        e
    }
}

#[cfg(test)]
mod tests {
    const NULL: This = std::ptr::null();

    use super::seam::{Put, Seam, builder, entry, geometry};
    use super::*;

    /// Without the switch no export is tapped. With it, three of the
    /// builder's are, by the start of their mangled names; nothing else of
    /// the builder's, no overload of one that is, and nothing of another DLL.
    #[test]
    fn only_the_builders_exports_are_tapped_and_only_with_the_switch() {
        let names = [BUILD, REHYDRATE, COPY].map(super::seam::name);
        let dll = "XboxBvhBuilder.dll";
        crate::metal::rays::not_here();
        if !on() {
            for n in &names {
                assert_eq!(tap(dll, n, 0x1234), 0x1234, "switch off");
            }
        }
        let _seam = Put::new(Seam::default());
        // Their originals are what other tests of this file have there.
        let _builder = builder(|_| 0);
        for n in &names {
            for (dll, symbol, original) in [
                ("other.dll", n.as_str(), 0x1234),
                (dll, &format!("{n}overload"), 0x1234),
                (dll, &n[1..], 0x1234),
                (dll, &format!("x{n}"), 0x1234),
                (dll, "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAX@Z", 0x1234),
                (dll, "#3", 0x1234),
                (dll, n.as_str(), 0),
            ] {
                assert_eq!(tap(dll, symbol, original), original, "{dll} {symbol}");
            }
        }
    }

    /// Every argument reaches the builder's own function, and its result
    /// the title, whole.
    #[test]
    fn a_tapped_export_passes_arguments_and_result_on() {
        let _seam = Put::new(Seam::default());
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let b = builder({
            let seen = seen.clone();
            move |a| {
                seen.borrow_mut().push(a.to_vec());
                0x1_2345_6789_ABCD
            }
        });
        assert_eq!((b.build)(1, 2, 0, 4), 0x1_2345_6789_ABCD);
        assert_eq!((b.rehydrate)(5, 6, 0, 8, 9), 0x1_2345_6789_ABCD);
        assert_eq!((b.copy)(10, 11, 0x10_0000_000C, 0x10_0000_000D, 14), 0x1_2345_6789_ABCD);
        let want: [&[u64]; 3] = [&[1, 2, 0, 4], &[5, 6, 0, 8, 9], &[10, 11, 0x10_0000_000C, 0x10_0000_000D, 14]];
        assert_eq!(*seen.borrow(), want);
    }

    #[test]
    fn what_a_call_left_follows_from_what_its_commands_did() {
        let t = |ran, held, dropped, copied| Tally { ran, held, dropped, copied };
        for (tally, build, copy) in [
            (t(3, 0, 0, 1), Fate::Built, Fate::Built),
            (t(0, 3, 0, 0), Fate::Kept, Fate::Kept),
            (t(0, 3, 0, 1), Fate::Kept, Fate::Unknown),
            (t(2, 1, 0, 0), Fate::Unknown, Fate::Unknown),
            (t(2, 0, 1, 0), Fate::Unknown, Fate::Unknown),
            (t(0, 2, 1, 0), Fate::Unknown, Fate::Unknown),
            (t(0, 0, 0, 0), Fate::Unseen, Fate::Unseen),
            (t(0, 0, 0, 1), Fate::Unseen, Fate::Built),
        ] {
            assert_eq!((tally.fate(false), tally.fate(true)), (build, copy), "{tally:?}");
        }
        // Commands count only inside an export, and only for it.
        note(Did::Ran, NULL);
        let ((), tally) = tallied(|| [Did::Ran, Did::Held, Did::Dropped, Did::Copied, Did::Ran].into_iter().for_each(|did| note(did, NULL)));
        assert_eq!(tally, t(2, 1, 1, 1));
        note(Did::Ran, NULL);
        assert_eq!(tallied(|| ()).1, t(0, 0, 0, 0));
        // An export that calls another: each counts its own commands.
        let (inner, outer) = tallied(|| {
            note(Did::Held, NULL);
            let inner = tallied(|| note(Did::Ran, NULL)).1;
            note(Did::Held, NULL);
            inner
        });
        assert_eq!((inner, outer), (t(1, 0, 0, 0), t(0, 2, 0, 0)));
    }

    /// Each program with box tests counts once, by whether a query answers
    /// them, and by each reason one does not.
    #[test]
    fn programs_are_counted_by_what_becomes_of_their_box_tests() {
        use gdk_shader::emit::RaySites;
        let not = |of: &[(usize, u32)]| {
            let mut n = [0; RAY_SITE_WHY.len()];
            of.iter().for_each(|&(k, v)| n[k] = v);
            n
        };
        let mut p = Programs::default();
        assert!(p.note("a", RaySites { served: 2, not: not(&[]) }, true));
        assert!(!p.note("a", RaySites { served: 0, not: not(&[(0, 1)]) }, false), "seen");
        assert!(p.note("b", RaySites { served: 1, not: not(&[(1, 3)]) }, true));
        assert!(p.note("c", RaySites { served: 0, not: not(&[(1, 1), (2, 2)]) }, false));
        assert!(p.note("d", RaySites { served: 1, not: not(&[]) }, false));
        assert_eq!((p.whole, p.partly, p.without), (1, 1, 2));
        let last = format!("{} 2, {} 1, nodes not read by address 1", RAY_SITE_WHY[1], RAY_SITE_WHY[2]);
        assert_eq!(by_reason(&WHY_NOT, &p.why), last);
    }

    /// The line that sums a run up names what each counter is of.
    #[test]
    fn a_run_sums_itself_up() {
        crate::metal::rays::not_here();
        if !on() {
            assert_eq!(line(), None, "switch off");
        }
        let _seam = Put::new(Seam::default());
        let _builder = builder(|_| 0);
        let line = line().expect("a line");
        for part in ["programs: ", "pipelines refused with a query ", "walks: ", " while some top level was valid", "calls built ", " outside; ", "structures recorded: ", " with a second Metal buffer; "] {
            assert!(line.contains(part), "{part:?}: {line}");
        }
        let counts = crate::metal::rays::Counts { tops: 7, tops_invalid: 3, ..Default::default() };
        let mut counts = counts;
        counts.tops_not[1] = 3;
        assert!(counts.line().contains("top levels valid 7, 3 not (stale 3), "), "{}", counts.line());
    }

    /// The bounds of a bottom level come from its geometries; one we have no
    /// bound for is forgotten, not guessed.
    #[test]
    fn entries_say_how_big_their_structures_can_be() {
        let ask = |kind, geometries: &[[u8; GEOMETRY_BYTES]], layout| {
            let all = geometries.concat();
            entry_ask(&entry(ENTRY_READ, 0x77, kind, geometries.len() as u32, layout, all.as_ptr() as u64)).0
        };
        let indexed = geometry(0, 30, 999, 0x1000);
        let plain = geometry(0, 0, 12, 0);
        assert_eq!(ask(1, &[indexed, plain], 0), Ask::Bottom { dest: 0x77, triangles: 14 });
        assert_eq!(ask(1, &[], 0), Ask::Bottom { dest: 0x77, triangles: 0 });
        let forget = Ask::Forget { dest: 0x77 };
        assert_eq!(ask(1, &[plain, geometry(1, 0, 12, 0)], 0), forget, "a procedural geometry");
        assert_eq!(ask(1, &[plain], 1), forget, "an array of pointers");
        assert_eq!(ask(7, &[plain], 0), forget, "no such kind");
        let unread = entry(ENTRY_READ, 0x77, 1, 2, 0, 0x10);
        assert_eq!(entry_ask(&unread), (forget, false), "geometries that cannot be read");
        let most = geometry(0, u32::MAX, 0, 0x1000);
        assert_eq!(ask(1, &[most, most, most, most], 0), forget, "more than a u32");
        let top = entry(ENTRY_READ, 0x88, 0, 5, 1, 0);
        assert_eq!(entry_ask(&top), (Ask::Top { dest: 0x88, instances: 5 }, true), "its instances are not read here");
    }

    /// A call into something that is not a list of ours leaves its
    /// structures unknown, and says so to whoever records next.
    #[test]
    fn calls_without_a_list_of_ours_wait_for_the_next_one() {
        let _seam = Put::new(Seam::default());
        let b = builder(|_| {
            note(Did::Ran, NULL);
            0
        });
        let not_a_list = [0u64; 32];
        let triangles = geometry(0, 0, 3, 0);
        let at = triangles.as_ptr() as u64;
        for (bytes, dest) in [(BUILD_BYTES, 0x100u64), (REHYDRATE_BYTES, 0x200)] {
            let descs = [entry(bytes, dest, 1, 1, 0, at), entry(bytes, 0, 1, 1, 0, at), entry(bytes, dest + 1, 0, 1, 0, 0)].concat();
            let (list, descs) = (not_a_list.as_ptr() as usize, descs.as_ptr() as usize);
            match bytes {
                BUILD_BYTES => (b.build)(1, list, 3, descs),
                _ => (b.rehydrate)(1, list, 3, descs, 0),
            };
        }
        (b.copy)(1, 0, 0x300, 0x100, 0);
        let want = [0x100, 0x101, 0x200, 0x201, 0x300].map(|dest| Ask::Forget { dest });
        assert_eq!(take_homeless(), want);
        assert!(take_homeless().is_empty());
        assert!(super::seam::recorded().is_empty(), "nothing is recorded yet");
    }
}
