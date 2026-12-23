//! Workers translate and compile pipelines outside the recording thread.
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//! Pipelines a draw waits for go ahead of those started early (at the
//! title's creation, because an earlier run drew them).
//!
//! Full-screen passes can opt into separate workers and a longer wait (see
//! [`screen`], from upstream 18e57db).
//!
//! On Metal a compute pipeline of one shader is started at the title's
//! creation too, whether or not an earlier run used it
//! (`MACBOX_PREWARM_COMPUTE`, [`prewarms`]): it is made from its shader and
//! root layout alone, so the pipeline made then is the one a dispatch
//! would make, and its translation and Metal compile move into loading.
//! Such starts wait behind every pipeline a draw or dispatch waits for, and
//! do not count as the queue a burst budget is judged by.
//!
//! A compute pipeline that misses the budget in the frame it is first
//! waited for (and on its next request, if that wait ran out too) waits on
//! from an allowance of its own (see [`lasting`]), since what a dispatch
//! writes is often read in later frames and one the title runs once has no
//! next try.
//!
//! shortcut: the budget (half a second of waiting per title frame) is a
//! guess; a graphics pass the title runs only once and whose pipeline takes
//! longer is lost, and so is one-time compute work whose pipeline takes
//! longer than the allowance.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};
use super::{lasting, screen};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queued: AtomicBool,
    /// Whether it went into the queue of pipelines a draw waits for, and
    /// whether a worker took it (it may be in both queues).
    now: AtomicBool,
    taken: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// The Metal pipeline (`MACBOX_GPU=metal`), made where `made` is.
    metal: OnceLock<Option<super::metal::MetalPipeline>>,
    /// A pass over the screen (see [`screen`]).
    screen: bool,
    /// Its shader named by `MACBOX_SKIP_PIPELINES`, if one is: it has no
    /// host pipeline and is never queued.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) skipped_shader: Option<String>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw has used it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// First title frame on which a draw waited for this pipeline (`u64::MAX`
    /// before any wait), so quiet-queue first-use waits do not repeat across
    /// frames for multi-second outlier shaders.
    first_wait_frame: AtomicU64,
    /// A compute pipeline whose wait past the budget ran out in its first
    /// waited frame: its next request waits past the budget once more.
    dropped_once: AtomicBool,
    /// Uses skipped while it was being made, and the frame of the first.
    skips: AtomicU64,
    first_skip_frame: AtomicU64,
    /// Whether a use of it was dropped because it is refused
    /// ([`note_refused`]).
    refused_use: AtomicBool,
    /// Started at creation by [`prewarms`], and whether it still counts in
    /// [`PREWARM_WAITING`] (queued, not made, no use waiting for it; also a
    /// quad mask form, [`begin_unwaited`]).
    prewarmed: AtomicBool,
    prewarm_waiting: AtomicBool,
    /// How long making it takes in tests, in ms (0: as it does).
    #[cfg(test)]
    make_delay_ms: AtomicU64,
    /// Whether making it panics in tests.
    #[cfg(test)]
    make_panics: AtomicBool,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        skip_hashes: &[String],
    ) -> Pending {
        let key = key(&shaders, graphics.as_deref());
        #[cfg(feature = "diagnostics")]
        log("created", &key, || {
            let state = graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
            format!("{shaders:?}\t{state}")
        });
        let skipped_shader = super::skipped_shader(&shaders, skip_hashes).map(str::to_owned);
        let made = OnceLock::new();
        // Publish the completed result before the pipeline can be queued.
        if skipped_shader.is_some() {
            let _ = made.set(None);
        }
        Pending {
            screen: screen::budget().is_some() && screen_pass(&shaders, graphics.as_deref()),
            key,
            shaders,
            graphics,
            queued: AtomicBool::new(false),
            now: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            made,
            metal: OnceLock::new(),
            skipped_shader,
            used: AtomicBool::new(false),
            first_wait_frame: AtomicU64::new(u64::MAX),
            dropped_once: AtomicBool::new(false),
            skips: AtomicU64::new(0),
            first_skip_frame: AtomicU64::new(u64::MAX),
            refused_use: AtomicBool::new(false),
            prewarmed: AtomicBool::new(false),
            prewarm_waiting: AtomicBool::new(false),
            #[cfg(test)]
            make_delay_ms: AtomicU64::new(0),
            #[cfg(test)]
            make_panics: AtomicBool::new(false),
        }
    }

    /// Whether a use's loss can last ([`lasting`]): a compute pipeline's
    /// dispatch, whose output later passes and frames read. Thread-counted
    /// forms included.
    fn lasting(&self) -> bool {
        self.graphics.is_none() && !self.shaders.is_empty() && self.skipped_shader.is_none()
    }

    /// What `make` gives, none if it panics: a mistake of ours then costs
    /// this pipeline's draws, as for one the host refuses, and not the
    /// worker, its count in [`WAITING`] and the waits for a pipeline that
    /// never comes.
    fn or_panicked<T>(&self, make: impl FnOnce() -> Option<T>) -> Option<T> {
        let made = super::caught(|| {
            #[cfg(test)]
            assert!(!self.make_panics.load(Ordering::Relaxed), "asked to by a test");
            make()
        });
        made.unwrap_or_else(|panic| {
            tracing::error!(shaders = ?self.shaders, panic, "making a pipeline panicked; its draws are dropped");
            None
        })
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            #[cfg(test)]
            {
                let ms = self.make_delay_ms.load(Ordering::Relaxed);
                if ms > 0 {
                    std::thread::sleep(Duration::from_millis(ms));
                    return None;
                }
            }
            let (started, cpu) = (Instant::now(), super::thread_cpu());
            if crate::metal::on() {
                let made = self.or_panicked(|| {
                    super::metal::MetalPipeline::new(&self.shaders, self.graphics.as_deref())
                });
                let made = made.or_else(|| {
                    let shaders = without_query(&self.shaders)?;
                    let made = self.or_panicked(|| super::metal::MetalPipeline::new(&shaders, None));
                    let is_made = made.is_some();
                    tracing::warn!(shaders = ?self.shaders, made = is_made, "hardware rays: a pipeline that may make a ray query was refused; tried without");
                    // One refused both ways is not the query's doing.
                    QUERIES_REFUSED.fetch_add(u64::from(is_made), Ordering::Relaxed);
                    made
                });
                tracing::debug!(
                    shaders = ?self.shaders,
                    ms = started.elapsed().as_millis() as u64,
                    made = made.is_some(),
                    "metal pipeline made"
                );
                let _ = self.metal.set(made);
                return None;
            }
            let made = self.or_panicked(|| HostPipeline::new(&self.shaders, self.graphics.as_deref()));
            #[cfg(feature = "diagnostics")]
            log_built(&self.key);
            let (user, kernel) = super::thread_cpu_since(cpu);
            tracing::debug!(
                shaders = ?self.shaders,
                ms = started.elapsed().as_millis() as u64,
                user_ms = user,
                kernel_ms = kernel,
                "pipeline made"
            );
            made
        });
        let skips = self.skips.load(Ordering::Relaxed);
        if skips > 0 && self.lasting() {
            tracing::info!(
                shaders = ?self.shaders,
                first_skipped_frame = self.first_skip_frame.load(Ordering::Relaxed),
                skipped = skips,
                frame = crate::frame::current(),
                "compute pipeline made after dispatches with it were skipped"
            );
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }

    /// Counts a use skipped in `frame` because it is still being made.
    fn skipped(&self, frame: u64) {
        PENDING_SKIPS.fetch_add(1, Ordering::Relaxed);
        if self.graphics.is_none() {
            COMPUTE_SKIPS.fetch_add(1, Ordering::Relaxed);
        }
        self.skips.fetch_add(1, Ordering::Relaxed);
        let _ = self.first_skip_frame.compare_exchange(
            u64::MAX,
            frame,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }
}

/// Compute pipelines made again without ray queries ([`without_query`]).
static QUERIES_REFUSED: AtomicU64 = AtomicU64::new(0);

/// How many compute pipelines were refused with a ray query, and made
/// without, so far.
pub(crate) fn queries_refused() -> u64 {
    QUERIES_REFUSED.load(Ordering::Relaxed)
}

/// The shader of a refused compute pipeline, to be translated without ray
/// queries (`crate::mac_switches::hw_rays`), if it makes one or did not
/// translate with them allowed: a query takes thread memory, and a large
/// program's pipeline may no longer run its group size.
fn without_query(shaders: &[Arc<Shader>]) -> Option<Vec<Arc<Shader>>> {
    use gdk_shader::rays::HwRays;
    let [shader] = shaders else { return None };
    if shader.stage != "compute" || !shader.may_go_without_query(shader.translated().map(|t| &t.host)) {
        return None;
    }
    let options = shader.options.unwrap_or_else(crate::runtime_options);
    let container = {
        let mut container = shader.container.lock().unwrap_or_else(|e| e.into_inner());
        shader.reload_container(&mut container);
        if shader.spilled.get().is_some() { std::mem::take(&mut *container) } else { container.clone() }
    };
    if container.is_empty() {
        tracing::warn!(?shader, "hardware rays: a refused shader's container is gone; its dispatches are dropped");
        return None;
    }
    let options = gdk_shader::emit::Options { hw_rays: HwRays::Off, hw_rays_mask: false, ..options };
    Some(vec![Shader::own("compute", &container, options)])
}

/// Whether a pipeline is a pass over the screen (see [`screen`]): a vertex
/// shader without vertex input or depth. Mesh pipelines have no vertex input
/// either and are not meant.
fn screen_pass(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    shaders.iter().any(|s| s.stage == "vertex") && graphics.is_some_and(GraphicsState::screen_pass)
}

/// What identifies a title pipeline across runs: its shader containers
/// and graphics state.
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    key_with(shaders, graphics, shaders.iter().any(|s| s.quad_masked()))
}

/// The [`key`] of the quad mask's form of a graphics pipeline of `shaders`
/// and `graphics` (`crate::quad_mask`), without making it: the same
/// shaders (its pixel shader keeps the title's hash), or with
/// `super::quad_mask_ps` after them where there is no pixel shader.
pub(crate) fn quad_key(shaders: &[Arc<Shader>], graphics: &GraphicsState) -> String {
    if shaders.iter().any(|s| s.stage == "pixel") {
        return key_with(shaders, Some(graphics), true);
    }
    let mut with = shaders.to_vec();
    with.push(super::quad_mask_ps());
    key_with(&with, Some(graphics), true)
}

fn key_with(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, quad: bool) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    // The quad mask's form (its pixel shader has the title's hash).
    if quad {
        key.update(b"quad mask");
    }
    key.finalize().to_hex()[..32].to_owned()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Logs the library name of the host pipeline this thread just made or
/// loaded for `key` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_built(key: &str) {
    if let Some((name, loaded)) = super::library::LAST.take() {
        log("built", key, || format!("{name}\t{}", if loaded { "loaded" } else { "made" }));
    }
}

/// `MACBOX_PIPELINE_LOG=<file>` (diagnostics): a line per title pipeline
/// key created (`created`, its shaders, its state as described) and first
/// drawn or dispatched with (`used`), and its host pipeline's library name
/// once made or loaded (`built`, also from the pre-build), to compare what
/// a run creates with what the pre-build makes.
#[cfg(feature = "diagnostics")]
fn log(what: &str, key: &str, rest: impl FnOnce() -> String) {
    use std::collections::HashSet;
    use std::io::Write;
    static LOG: Mutex<Option<(std::fs::File, HashSet<String>)>> = Mutex::new(None);
    static PATH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    let Some(path) = PATH.get_or_init(|| std::env::var_os("MACBOX_PIPELINE_LOG")) else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.is_none() {
        if let Err(error) = gdk_core::ensure_outside_repo(std::path::Path::new(path)) {
            tracing::warn!(%error, "pipeline log refused");
            return;
        }
        *log = std::fs::File::create(path).ok().map(|f| (f, HashSet::new()));
    }
    let Some((file, seen)) = log.as_mut() else { return };
    if seen.insert(format!("{what} {key}")) {
        let _ = writeln!(file, "{what}\t{key}\t{}", rest());
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const BUDGET: Duration = Duration::from_millis(500);

/// Default live-gameplay (`frame >= 300`) wait budgets in ms when no explicit
/// override is set:
/// - Quiet/streaming first frame (`waiting <= BURST_QUEUE`): wait longer so
///   single or small parallel batches of new pipelines finish in-frame instead
///   of dropping geometry for one frame.
/// - Compile burst (`waiting > BURST_QUEUE`) or subsequent frames of a slow
///   outlier shader: fall back to the tight floor so gameplay stays responsive
///   while background workers drain the queue.
const GRAPHICS_QUIET_MS: u64 = 80;
const COMPUTE_QUIET_MS: u64 = 100;
const GRAPHICS_BURST_MS: u64 = 12;
const COMPUTE_BURST_MS: u64 = 20;
const BURST_QUEUE: u64 = 8;

/// Optional user override for non-screen graphics pipelines during live
/// gameplay (`MACBOX_GRAPHICS_BUDGET_MS`).
fn graphics_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("MACBOX_GRAPHICS_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Optional user override for compute pipelines during live gameplay
/// (`MACBOX_COMPUTE_BUDGET_MS`).
fn compute_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("MACBOX_COMPUTE_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Per-frame wait budget for a non-screen pipeline.
fn live_budget(
    graphics: bool,
    frame: u64,
    first_frame: bool,
    waiting: u64,
    override_ms: Option<u64>,
) -> Duration {
    if frame < 300 {
        return BUDGET;
    }
    if let Some(ms) = override_ms {
        return Duration::from_millis(ms);
    }
    let ms = if first_frame && waiting <= BURST_QUEUE {
        if graphics { GRAPHICS_QUIET_MS } else { COMPUTE_QUIET_MS }
    } else if graphics {
        GRAPHICS_BURST_MS
    } else {
        COMPUTE_BURST_MS
    };
    Duration::from_millis(ms)
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Of [`WAITING`], those started at creation by [`prewarms`] that no use
/// waits for yet, and the quad mask forms ([`begin_unwaited`]), which none
/// does: left out of the queue a burst budget is judged by, so a backlog of
/// them does not cut every first use to the burst budget.
static PREWARM_WAITING: AtomicU64 = AtomicU64::new(0);

/// Compute pipelines started at creation by [`prewarms`]; of those first
/// used since the last frame summary, made by then and not.
static PREWARMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Uses skipped because the pipeline was still compiling when the frame's wait
/// budget ran out (not refused or explicitly skipped via `MACBOX_SKIP_PIPELINES`).
static PENDING_SKIPS: AtomicU64 = AtomicU64::new(0);
/// Those of them with a compute pipeline.
static COMPUTE_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Draws and dispatches dropped because their Metal pipeline is refused.
static REFUSED_USES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits past the budget ([`wait_lasting`]) that ended with the pipeline
/// made, that ran out (or had no time left), and the microseconds they took.
static LASTING: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Pending-compile skips since the last call (for the frame summary).
pub(crate) fn take_pending_skips() -> u64 {
    PENDING_SKIPS.swap(0, Ordering::Relaxed)
}

/// Of [`take_pending_skips`], those with a compute pipeline, since the last
/// call (for the frame summary).
pub(crate) fn take_compute_skips() -> u64 {
    COMPUTE_SKIPS.swap(0, Ordering::Relaxed)
}

/// mac: a draw or dispatch with `p` was dropped. Counted if that is because
/// its Metal pipeline is refused, not if it is still being made
/// ([`Pending::skipped`]) or left out on purpose; the first with each
/// pipeline names its shaders, whose own warning says why.
pub(crate) fn note_refused(p: &Pending) {
    if p.skipped_shader.is_some() || !matches!(p.metal.get(), Some(None)) {
        return;
    }
    REFUSED_USES[usize::from(p.graphics.is_none())].fetch_add(1, Ordering::Relaxed);
    if !p.refused_use.swap(true, Ordering::Relaxed) {
        tracing::info!(shaders = ?p.shaders, frame = crate::frame::current(), "a refused pipeline is used; its draws or dispatches are dropped");
    }
}

/// `[draws, dispatches]` dropped because their pipeline is refused, since
/// the last call (for the frame summary).
pub(crate) fn take_refused_uses() -> [u64; 2] {
    REFUSED_USES.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
}

/// Tests that take the counts of refused uses, one at a time: a take empties
/// them for all.
#[cfg(test)]
pub(crate) fn refused_uses_alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Compute pipelines started at creation (all so far), and of those first
/// used since the last call, made by their first use and not (for the frame
/// summary).
pub(crate) fn take_prewarms() -> [u64; 3] {
    [
        PREWARMS[0].load(Ordering::Relaxed),
        PREWARMS[1].swap(0, Ordering::Relaxed),
        PREWARMS[2].swap(0, Ordering::Relaxed),
    ]
}

/// Waits past the budget since the last call: made, ran out, and their ms
/// (for the frame summary).
pub(crate) fn take_lasting() -> [u64; 3] {
    let [kept, lost, us] = LASTING.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    [kept, lost, us / 1000]
}

/// Whether this is the first use of `p`. Every draw asks, so it is only
/// written the first time: a write takes the flag, and what lies beside it,
/// from the other threads that draw with `p`.
#[inline]
fn first_use(p: &Pending) -> bool {
    !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    ready_in(p, crate::frame::current(), lasting::frame_cap())
}

/// [`ready`] in title frame `frame`, with waits past the budget capped at
/// `lasting_cap` per frame (`None`: none).
fn ready_in(p: &Arc<Pending>, frame: u64, lasting_cap: Option<Duration>) -> Option<&HostPipeline> {
    // Listed for an early start in later runs from its first use, made or
    // not: one a run never got made is the one it should start early.
    if first_use(p) {
        super::library::note_used(&p.key);
        #[cfg(feature = "diagnostics")]
        log("used", &p.key, String::new);
        if p.prewarmed.load(Ordering::Relaxed) {
            PREWARMS[if p.made.get().is_some() { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        }
    }
    if p.made.get().is_none() {
        // A use waits for it now: it counts as the queue's again.
        leave_prewarm(p);
        start(p, true);
        let first_frame = wait(p, frame);
        if p.made.get().is_none()
            && let Some(cap) = lasting_cap
            && p.lasting()
            && (first_frame || p.dropped_once.swap(false, Ordering::Relaxed))
            && !wait_lasting(p, frame, cap)
            && first_frame
        {
            p.dropped_once.store(true, Ordering::Relaxed);
        }
        if p.made.get().is_none() {
            p.skipped(frame);
        }
    }
    p.made.get()?.as_ref()
}

/// The Metal pipeline (`MACBOX_GPU=metal`), queued on first use and waited for
/// within the per-frame budget just like [`ready`].
pub(crate) fn ready_metal(p: &Arc<Pending>) -> Option<&super::metal::MetalPipeline> {
    let _ = ready(p);
    p.metal.get()?.as_ref()
}

/// mac (`crate::quad_mask`): `p`'s Metal pipeline if it is made; never
/// waits, and never starts it.
pub(crate) fn made_metal(p: &Pending) -> Option<&super::metal::MetalPipeline> {
    p.metal.get()?.as_ref()
}

/// mac (`crate::quad_mask`): a draw wanted `p`, made or not, which
/// [`ready`] notes for the pipelines it gives: listed for an early start in
/// later runs.
pub(crate) fn note_use(p: &Pending) {
    if first_use(p) {
        super::library::note_used(&p.key);
        #[cfg(feature = "diagnostics")]
        log("used", &p.key, String::new);
    }
}

/// Starts making `p` now, without waiting for it.
pub(crate) fn begin(p: &Arc<Pending>) {
    if !p.shaders.is_empty() {
        start(p, false);
    }
}

/// mac (`crate::quad_mask`): [`begin`] for a pipeline no use ever waits
/// for (a quad mask form): while it is queued it counts in
/// [`PREWARM_WAITING`], as one started at creation does, so a run of them
/// does not cut the title pipelines' first uses to the burst budget.
pub(crate) fn begin_unwaited(p: &Arc<Pending>) {
    if !p.shaders.is_empty()
        && let Some(now) = enqueue_as(p, false, true)
    {
        queue(p.clone(), now);
    }
}

/// Whether `p`'s host pipeline is made (`Some(true)`), refused or not
/// translated (`Some(false)`), or not yet (`None`); never waits.
pub(crate) fn state(p: &Pending) -> Option<bool> {
    if crate::metal::on() {
        return p.made.get().map(|_| p.metal.get().is_some_and(Option::is_some));
    }
    p.made.get().map(Option::is_some)
}

/// Queues `p` for the workers: once, and once more ahead of the early
/// starts if a draw waits for it (`now`) while it is still queued.
fn start(p: &Arc<Pending>, now: bool) {
    if let Some(now) = enqueue(p, now) {
        queue(p.clone(), now);
    }
}

/// Which queue `p` goes into now (true: the one draws wait for), if any.
fn enqueue(p: &Pending, now: bool) -> Option<bool> {
    enqueue_as(p, now, false)
}

/// [`enqueue`]; `unwaited`: no use waits for `p`, which counts in
/// [`PREWARM_WAITING`] from its first queueing until it is made (before a
/// worker can take it, so the count is left once).
fn enqueue_as(p: &Pending, now: bool, unwaited: bool) -> Option<bool> {
    let first = !p.queued.swap(true, Ordering::Relaxed);
    if first {
        if unwaited && !p.prewarm_waiting.swap(true, Ordering::Relaxed) {
            PREWARM_WAITING.fetch_add(1, Ordering::Relaxed);
        }
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        if p.screen {
            screen::queued();
        }
    }
    let ahead = now && !p.now.swap(true, Ordering::Relaxed);
    (first || ahead && !p.taken.load(Ordering::Relaxed)).then_some(ahead)
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// else if it is a compute pipeline [`prewarms`] starts.
pub(crate) fn early(p: &Arc<Pending>) {
    super::library::note_created(&p.key);
    if p.made.get().is_some() || p.shaders.is_empty() || p.queued.load(Ordering::Relaxed) {
        return;
    }
    if super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, false);
    } else if prewarms(
        crate::metal::on(),
        prewarm_compute(),
        p.graphics.is_some(),
        p.shaders.len(),
        p.skipped_shader.is_some(),
    ) {
        prewarm(p);
    }
}

/// Starts `p` at its creation ([`prewarms`]).
fn prewarm(p: &Arc<Pending>) {
    PREWARMS[0].fetch_add(1, Ordering::Relaxed);
    p.prewarmed.store(true, Ordering::Relaxed);
    p.prewarm_waiting.store(true, Ordering::Relaxed);
    PREWARM_WAITING.fetch_add(1, Ordering::Relaxed);
    start(p, false);
}

/// Whether a pipeline no earlier run used is started at its creation: on
/// Metal (`metal`), with the switch on (`switch`), a compute pipeline
/// (no `graphics` state) of one shader that is not skipped. Graphics
/// pipelines are left to first use: their state can come in many forms.
fn prewarms(metal: bool, switch: bool, graphics: bool, shaders: usize, skipped: bool) -> bool {
    metal && switch && !graphics && shaders == 1 && !skipped
}

/// `MACBOX_PREWARM_COMPUTE`: on unless `0`.
fn prewarm_compute() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_PREWARM_COMPUTE").ok().as_deref() != Some("0");
        if !on {
            tracing::info!("MACBOX_PREWARM_COMPUTE=0: compute pipelines no earlier run used wait for their first dispatch");
        }
        on
    })
}

/// Takes `p` out of [`PREWARM_WAITING`] (made, or a use waits for it).
fn leave_prewarm(p: &Pending) {
    if p.prewarm_waiting.swap(false, Ordering::Relaxed) {
        PREWARM_WAITING.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The queue a burst budget is judged by: [`WAITING`] without the
/// pipelines started at creation that no use waits for yet.
fn waited_queue() -> u64 {
    queue_waited(WAITING.load(Ordering::Relaxed), PREWARM_WAITING.load(Ordering::Relaxed))
}

/// [`waited_queue`]'s rule: `waiting` pipelines queued, `prewarm` of them
/// started at creation that no use waits for.
fn queue_waited(waiting: u64, prewarm: u64) -> u64 {
    waiting.saturating_sub(prewarm)
}

/// Waits for `p` while frame `frame` has budget left; whether `frame` is the
/// first one in which a draw or dispatch waited for `p`.
fn wait(p: &Pending, frame: u64) -> bool {
    if p.screen && wait_long(p) {
        return false;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static WAITED_US: AtomicU64 = AtomicU64::new(0);
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        WAITED_US.store(0, Ordering::Relaxed);
    }
    let first_frame = match p.first_wait_frame.compare_exchange(
        u64::MAX,
        frame,
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        Ok(_) => true,
        Err(prev) => prev == frame,
    };
    let graphics = p.graphics.is_some();
    let override_ms = if graphics { graphics_budget_override() } else { compute_budget_override() };
    let budget = live_budget(graphics, frame, first_frame, waited_queue(), override_ms);
    let left = budget.saturating_sub(Duration::from_micros(WAITED_US.load(Ordering::Relaxed)));
    if left.is_zero() {
        return first_frame;
    }
    let started = Instant::now();
    until_made(p, left);
    WAITED_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    first_frame
}

/// Waits until `p` is made or `left` has passed.
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// What the waits past the budget have taken ([`lasting::Allowance`]).
static ALLOWANCE: Mutex<lasting::Allowance> = Mutex::new(lasting::Allowance::new());

/// Waits on for compute pipeline `p` after frame `frame`'s budget ran out,
/// with what the allowance has left ([`lasting`]), `p` moved to the front of
/// the queue first; whether it was made. Apart from the budget's own count,
/// so graphics waits keep theirs.
fn wait_lasting(p: &Arc<Pending>, frame: u64, cap: Duration) -> bool {
    let allowance = || ALLOWANCE.lock().unwrap_or_else(|e| e.into_inner());
    let left = allowance().take(frame, Instant::now(), cap);
    if left.is_zero() {
        LASTING[1].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    bump(p);
    let started = Instant::now();
    until_made(p, left);
    let used = started.elapsed().min(left);
    allowance().refund(frame, left, used, cap);
    let made = p.made.get().is_some();
    LASTING[usize::from(!made)].fetch_add(1, Ordering::Relaxed);
    LASTING[2].fetch_add(used.as_micros() as u64, Ordering::Relaxed);
    tracing::debug!(
        shaders = ?p.shaders,
        frame,
        ms = used.as_millis() as u64,
        made,
        "waited for a compute pipeline past the frame's budget"
    );
    made
}

/// Puts `p`, if no worker has taken it yet, at the front of the queue of
/// pipelines draws wait for: it would otherwise wait behind every one asked
/// for before it. The entry further back is passed over once it is taken.
fn bump(p: &Arc<Pending>) {
    if p.screen {
        return;
    }
    let (lock, work) = &QUEUES[0];
    let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
    if !p.taken.load(Ordering::Relaxed) {
        queues[0].push_front(p.clone());
        work.notify_one();
    }
}

/// A screen pass's own wait (see [`screen`]): for `p`, to the end of the
/// time screen passes have before the next present. False if none is left,
/// and `p` waits as the others do.
fn wait_long(p: &Pending) -> bool {
    let Some(left) = screen::left(crate::queue::presented()) else {
        return false;
    };
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    let made = p.made.get().is_some();
    if !made {
        screen::ran_out();
    }
    let ms = started.elapsed().as_millis() as u64;
    if ms >= 100 {
        tracing::info!(shaders = ?p.shaders, ms, made, "waited for a screen-pass pipeline");
    }
    true
}

/// Pipelines for the workers: those draws wait for, then those started
/// early. The second pair is the screen passes' (see [`screen`]).
type Queues = (Mutex<[VecDeque<Arc<Pending>>; 2]>, Condvar);
static QUEUES: [Queues; 2] = [
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
];

/// Hands `p` to the workers (half the logical processors, 2 to 8, and
/// [`screen::WORKERS`] for screen passes), started on first use.
fn queue(p: Arc<Pending>, now: bool) {
    static WORKERS: [OnceLock<usize>; 2] = [const { OnceLock::new() }; 2];
    let kind = usize::from(p.screen);
    let workers = *WORKERS[kind].get_or_init(|| {
        let n = if p.screen {
            tracing::info!(
                workers = screen::WORKERS,
                wait_s = screen::budget().map_or(0, |b| b.as_secs()),
                "screen-pass pipelines have workers and a wait of their own"
            );
            screen::WORKERS
        } else {
            let max_workers = if crate::metal::on() { 12 } else { 8 };
            std::thread::available_parallelism().map_or(2, |n| (n.get() * 2 / 3).clamp(2, max_workers))
        };
        let name = if p.screen { "gdk-pipelines-screen" } else { "gdk-pipelines" };
        (0..n)
            .filter(|i| {
                let spawned = std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || work(kind));
                if let Err(e) = &spawned {
                    tracing::warn!(error = %e, "no pipeline worker");
                }
                spawned.is_ok()
            })
            .count()
    });
    if workers == 0 {
        // No worker: made here instead.
        if !p.taken.swap(true, Ordering::Relaxed) {
            p.make();
            leave_prewarm(&p);
            WAITING.fetch_sub(1, Ordering::Relaxed);
            if p.screen {
                screen::made();
            }
        }
        return;
    }
    let (lock, work) = &QUEUES[kind];
    lock.lock().unwrap_or_else(|e| e.into_inner())[usize::from(!now)].push_back(p);
    work.notify_one();
}

/// A worker: makes queued pipelines (the screen passes if `kind` is 1, else
/// the others), those draws wait for first, and saves the cache when idle
/// (first uses of pipelines made before).
fn work(kind: usize) {
    // Keep non-screen background workers below the title's threads, but leave
    // screen-pass workers (kind == 1) at normal priority on Metal to prevent
    // priority inversion while the render thread waits for a pipeline.
    if kind == 0 || !crate::metal::on() {
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    let (lock, work) = &QUEUES[kind];
    loop {
        let p = {
            let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(p) = queues.iter_mut().find_map(VecDeque::pop_front) {
                    break p;
                }
                let (held, waited) = work
                    .wait_timeout(queues, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                queues = held;
                if waited.timed_out() {
                    drop(queues);
                    super::library::save(false);
                    queues = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        if p.taken.swap(true, Ordering::Relaxed) {
            continue; // its other queue entry
        }
        p.make();
        leave_prewarm(&p);
        if p.screen {
            screen::made();
        }
        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
            drained();
        } else {
            super::library::save(false);
        }
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            started_at_creation = PREWARMS[0].load(Ordering::Relaxed),
            screen_passes = screen::total(),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An early start is queued once; a draw waiting for it puts it ahead,
    /// once, unless a worker has taken it.
    #[test]
    fn draws_go_ahead_of_early_starts() {
        let p = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&p, false), Some(false));
        assert_eq!(enqueue(&p, false), None);
        assert_eq!(enqueue(&p, true), Some(true));
        assert_eq!(enqueue(&p, true), None);
        let q = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&q, false), Some(false));
        q.taken.store(true, Ordering::Relaxed);
        assert_eq!(enqueue(&q, true), None);
        let r = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&r, true), Some(true));
        assert_eq!(enqueue(&r, false), None);
        // Counted as waiting by `enqueue`, never handed to a worker.
        WAITING.fetch_sub(3, Ordering::Relaxed);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(
            Vec::new(),
            None,
            &[],
        ));
        assert!(ready(&p).is_none());
        assert!(p.queued.load(Ordering::Relaxed));
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A vertex shader with no vertex input and no depth is a pass over the
    /// screen; a mesh pipeline with the same state is not, nor is a
    /// pipeline without graphics state.
    #[test]
    fn screen_passes_are_told_apart() {
        use windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let shader = |stage| {
            Arc::new(Shader {
                stage,
                hash: "0123456789abcdef".into(),
                full_hash: [0; 32],
                size: 0,
                container: Mutex::new(Vec::new()),
                translated: OnceLock::new(),
                spilled: OnceLock::new(),
                options: None,
                counted: OnceLock::new(),
            })
        };
        let mut state = GraphicsState::default();
        assert!(!state.screen_pass());
        state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert!(state.screen_pass());
        assert!(screen_pass(&[shader("vertex"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("mesh"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("vertex"), shader("pixel")], None));
        assert!(!screen_pass(&[shader("compute")], None));
    }

    /// A refused compute pipeline is made again without ray queries if its
    /// program makes one, or did not translate where it might.
    #[test]
    fn a_refused_query_is_made_again_without() {
        use gdk_shader::emit::Options;
        use gdk_shader::rays::{HwRays, walk};
        let of = |stage, hw_rays, translation: Option<HwRays>| {
            let shader = Shader::own(stage, b"not a container", Options { hw_rays, hw_rays_mask: true, ..Options::default() });
            let host = translation.map(|hw_rays| {
                walk::translate(&walk::walk(1, false), Options { hw_rays, ..Options::default() })
            });
            let _ = shader.translated.set(host.map(|host| super::super::Translated { host, used: Vec::new() }));
            // A dispatch in threads makes its form meanwhile, from the same
            // container.
            shader.counted_form();
            without_query(&[shader])
        };
        let tries = [
            of("compute", HwRays::Auto, Some(HwRays::Auto)),
            of("compute", HwRays::First, Some(HwRays::First)),
            of("compute", HwRays::All, None),
        ];
        for again in tries {
            let again = again.expect("another try");
            let options = again[0].options.expect("options of its own");
            assert_eq!((options.hw_rays, options.hw_rays_mask), (HwRays::Off, false));
            assert_eq!(*again[0].container.lock().unwrap(), b"not a container");
            assert!(without_query(&again).is_none(), "once");
        }
        assert!(of("compute", HwRays::First, Some(HwRays::Off)).is_none(), "no query to go without");
        assert!(of("compute", HwRays::Off, None).is_none());
        assert!(of("vertex", HwRays::First, None).is_none());
    }

    /// In every build, not only with diagnostics.
    #[test]
    fn skipped_pipeline_stays_off_the_queue() {
        let hashes = crate::pipeline::parse_skip_hashes(" 0123456789ABCDEF ");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "0123456789abcdef".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let cold = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        let warm = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        assert!(ready(&cold).is_none());
        crate::pipeline::library::note_used(&warm.key);
        early(&warm);
        assert_eq!(
            (
                cold.queued.load(Ordering::Relaxed),
                warm.queued.load(Ordering::Relaxed)
            ),
            (false, false)
        );
        assert!(matches!(cold.made.get(), Some(None)));
        assert!(matches!(warm.made.get(), Some(None)));
        assert!(shader.translated.get().is_none());
    }

    #[test]
    fn adaptive_live_budget_waits_longer_on_quiet_first_use_and_drops_on_bursts_or_repeats() {
        // Boot frames (< 300) always keep the 500 ms startup budget.
        assert_eq!(live_budget(true, 100, true, 1, None), BUDGET);
        assert_eq!(live_budget(false, 299, false, 50, Some(0)), BUDGET);
        // Explicit user overrides always win during live gameplay.
        assert_eq!(live_budget(true, 500, true, 1, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(true, 500, false, 50, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(false, 500, true, 1, Some(0)), Duration::ZERO);
        // Quiet queue on a pipeline's first waited frame gets the higher budget.
        assert_eq!(live_budget(true, 500, true, 1, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(true, 500, true, BURST_QUEUE, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(false, 500, true, BURST_QUEUE, None), Duration::from_millis(COMPUTE_QUIET_MS));
        // Compile burst (> BURST_QUEUE) drops to the tight floor.
        assert_eq!(live_budget(true, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(false, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(COMPUTE_BURST_MS));
        // Subsequent frames of a still-compiling slow outlier drop to the tight floor.
        assert_eq!(live_budget(true, 501, false, 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(false, 501, false, 1, None), Duration::from_millis(COMPUTE_BURST_MS));
    }

    /// A compute pipeline with a shader of its own (never translated here:
    /// making it only sleeps `delay_ms`).
    fn slow(stage: &'static str, delay_ms: u64) -> Arc<Pending> {
        let shader = Arc::new(Shader {
            stage,
            hash: "0011223344556677".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let p = Arc::new(Pending::new(vec![shader], None, &[]));
        p.make_delay_ms.store(delay_ms, Ordering::Relaxed);
        p
    }

    /// Of all the uses of a pipeline, on any threads, one is the first.
    #[test]
    fn a_pipeline_has_one_first_use() {
        let p = slow("cs", 0);
        let firsts = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let n = (0..1000).filter(|_| first_use(&p)).count();
                    firsts.fetch_add(n, Ordering::Relaxed);
                });
            }
        });
        assert_eq!(firsts.into_inner(), 1);
        assert!(p.used.load(Ordering::Relaxed));
    }

    /// Waits until `p` is made, for tests that leave it being made.
    fn made_at_last(p: &Pending) {
        until_made(p, Duration::from_secs(20));
        assert!(p.made.get().is_some());
    }

    /// Past frame 300 a compute pipeline that takes longer than the frame's
    /// budget is waited for past it, from the allowance, and its dispatch is
    /// kept; a graphics pipeline is not, nor is a compute one with the
    /// waits switched off (as before). One slower than the allowance is
    /// dropped, and waited for once more on its next request only.
    #[test]
    fn compute_pipelines_wait_past_the_budget_from_their_own_allowance() {
        let cap = Some(Duration::from_millis(1500));
        // Frames of their own, so other tests' waits do not count here.
        let frame = 1 << 40;

        let kept = slow("compute", 300);
        assert!(kept.lasting());
        let started = Instant::now();
        ready_in(&kept, frame, cap);
        assert!(
            kept.made.get().is_some(),
            "made within the wait past the budget"
        );
        assert_eq!(kept.skips.load(Ordering::Relaxed), 0);
        assert!(started.elapsed() < Duration::from_millis(1500));

        // The switch at 0: dropped, as before.
        let off = slow("compute", 300);
        ready_in(&off, frame + 10, None);
        assert!(off.made.get().is_none());
        assert_eq!(off.skips.load(Ordering::Relaxed), 1);
        made_at_last(&off);

        // Graphics pipelines keep the budget alone.
        let graphics = Arc::new(Pending::new(Vec::new(), Some(Box::default()), &[]));
        graphics.make_delay_ms.store(300, Ordering::Relaxed);
        assert!(!graphics.lasting());
        ready_in(&graphics, frame + 20, cap);
        assert!(graphics.made.get().is_none());
        assert_eq!(graphics.skips.load(Ordering::Relaxed), 1);
        made_at_last(&graphics);

        // Slower than the allowance: lost in its first frame, waited for once
        // more in the next, then only within the budget.
        let short = Some(Duration::from_millis(150));
        let lost = slow("compute", 2000);
        ready_in(&lost, frame + 30, short);
        assert_eq!(lost.skips.load(Ordering::Relaxed), 1);
        assert!(lost.dropped_once.load(Ordering::Relaxed));
        let again = Instant::now();
        ready_in(&lost, frame + 31, short);
        assert!(
            again.elapsed() >= Duration::from_millis(150),
            "waited past the budget again"
        );
        assert!(!lost.dropped_once.load(Ordering::Relaxed));
        let third = Instant::now();
        ready_in(&lost, frame + 32, short);
        assert!(
            third.elapsed() < Duration::from_millis(150),
            "no third wait past the budget"
        );
        assert_eq!(lost.skips.load(Ordering::Relaxed), 3);
        assert!(lost.made.get().is_none());
        made_at_last(&lost);
    }

    /// A pipeline whose making panics is one the host gives none for, on
    /// either backend: whoever waits for it sees that, the counts go back,
    /// and the workers go on to the next. More of them than there are
    /// workers, as one used to end its worker.
    #[test]
    fn a_panic_while_making_a_pipeline_ends_no_worker() {
        let broken: Vec<_> = (0..32).map(|_| slow("compute", 0)).collect();
        for p in &broken {
            p.make_panics.store(true, Ordering::Relaxed);
            begin_unwaited(p);
        }
        let next = slow("compute", 1);
        begin(&next);
        for p in broken.iter().chain([&next]) {
            made_at_last(p);
            assert!(matches!(p.made.get(), Some(None)));
        }
        // Other tests' pipelines count here too, none for long.
        let started = Instant::now();
        let counted = || {
            WAITING.load(Ordering::Relaxed) != 0 || broken.iter().any(|p| p.prewarm_waiting.load(Ordering::Relaxed))
        };
        // (Asked again after the loop, one of theirs may count by then.)
        let mut counts = counted();
        while counts && started.elapsed() < Duration::from_secs(30) {
            std::thread::yield_now();
            counts = counted();
        }
        assert!(!counts, "a pipeline still counts as waiting");
    }

    /// A use of a refused pipeline is counted by its kind each time; one of
    /// one being made or left out on purpose is not.
    #[test]
    fn uses_of_refused_pipelines_are_counted() {
        let new = |stage, graphics, refused: bool, skip: bool| {
            let shader = Shader::new(stage, b"no shader");
            let skip: Vec<String> = skip.then(|| shader.hash.clone()).into_iter().collect();
            let p = Pending::new(vec![Arc::new(shader)], graphics, &skip);
            if refused {
                let _ = p.metal.set(None);
            }
            p
        };
        let (compute, graphics) = (new("compute", None, true, false), new("vertex", Some(Box::default()), true, false));
        let (pending, left_out) = (new("compute", None, false, false), new("compute", None, true, true));
        assert!(left_out.skipped_shader.is_some());
        // (Tests with Metal lists may count beside this one.)
        let _alone = refused_uses_alone();
        let _ = take_refused_uses();
        for p in [&pending, &left_out] {
            note_refused(p);
            assert!(!p.refused_use.load(Ordering::Relaxed));
        }
        for p in [&compute, &compute, &graphics] {
            note_refused(p);
            assert!(p.refused_use.load(Ordering::Relaxed));
        }
        let [draws, dispatches] = take_refused_uses();
        assert!(draws >= 1 && dispatches >= 2, "{draws} {dispatches}");
    }

    /// Only on Metal, with the switch on, a compute pipeline of one shader
    /// that is not skipped starts at its creation.
    #[test]
    fn compute_pipelines_of_one_shader_start_at_creation_on_metal() {
        assert!(prewarms(true, true, false, 1, false));
        assert!(!prewarms(false, true, false, 1, false), "not on D3D12");
        assert!(!prewarms(true, false, false, 1, false), "the switch at 0");
        assert!(!prewarms(true, true, true, 1, false), "not graphics");
        assert!(!prewarms(true, true, true, 2, false), "not graphics");
        assert!(!prewarms(true, true, false, 0, false), "no shader");
        assert!(!prewarms(true, true, false, 1, true), "skipped");
    }

    /// A backlog of pipelines started at creation does not cut a first use
    /// to the burst budget: twelve queued, all of them started at creation,
    /// leave the quiet budget; the same twelve waited for do not.
    #[test]
    fn pipelines_started_at_creation_do_not_make_a_burst() {
        let waiting = BURST_QUEUE + 4;
        assert_eq!(
            live_budget(false, 500, true, queue_waited(waiting, waiting), None),
            Duration::from_millis(COMPUTE_QUIET_MS)
        );
        assert_eq!(
            live_budget(true, 500, true, queue_waited(waiting + 1, waiting), None),
            Duration::from_millis(GRAPHICS_QUIET_MS)
        );
        assert_eq!(
            live_budget(false, 500, true, queue_waited(waiting, 0), None),
            Duration::from_millis(COMPUTE_BURST_MS)
        );
    }

    /// A pipeline started at creation counts as one no use waits for until
    /// a use waits for it (which counts whether it was made by then) or it
    /// is made; one made before its first use counts as made by then.
    #[test]
    fn pipelines_started_at_creation_leave_the_prewarm_count_once() {
        let frame = 1 << 41;
        let before = PREWARMS.each_ref().map(|n| n.load(Ordering::Relaxed));
        let waited = slow("compute", 300);
        prewarm(&waited);
        assert!(waited.queued.load(Ordering::Relaxed));
        assert!(waited.prewarm_waiting.load(Ordering::Relaxed));
        // Used while still being made: no longer a prewarm-only entry.
        ready_in(&waited, frame, None);
        assert!(!waited.prewarm_waiting.load(Ordering::Relaxed));
        made_at_last(&waited);

        let ahead = slow("compute", 1);
        prewarm(&ahead);
        made_at_last(&ahead);
        let started = Instant::now();
        while ahead.prewarm_waiting.load(Ordering::Relaxed) && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(!ahead.prewarm_waiting.load(Ordering::Relaxed), "made: no longer counted");
        ready_in(&ahead, frame + 1, None);
        let after = PREWARMS.each_ref().map(|n| n.load(Ordering::Relaxed));
        assert_eq!(after[0] - before[0], 2, "two started at creation");
        assert_eq!(after[1] - before[1], 1, "one made by its first use");
        assert_eq!(after[2] - before[2], 1, "one still being made at its first use");
    }

    /// A pipeline no use waits for (a quad mask form) is left out of the
    /// queue the burst budget is judged by while it is queued, once however
    /// often it is begun, and not once it is made; a plain [`begin`] is not.
    #[test]
    fn unwaited_pipelines_do_not_make_a_burst() {
        let form = slow("pixel", 300);
        begin_unwaited(&form);
        begin_unwaited(&form);
        assert!(form.queued.load(Ordering::Relaxed));
        assert!(form.prewarm_waiting.load(Ordering::Relaxed), "left out of the burst queue");
        assert!(!form.prewarmed.load(Ordering::Relaxed), "not counted as started at creation");
        made_at_last(&form);
        let started = Instant::now();
        while form.prewarm_waiting.load(Ordering::Relaxed) && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(!form.prewarm_waiting.load(Ordering::Relaxed), "made: no longer counted");
        begin_unwaited(&form);
        assert!(!form.prewarm_waiting.load(Ordering::Relaxed), "made: not counted again");

        let title = slow("pixel", 1);
        begin(&title);
        assert!(!title.prewarm_waiting.load(Ordering::Relaxed), "a draw may wait for it");
        made_at_last(&title);
    }

    #[test]
    fn skipped_shader_does_not_increment_pending_skips() {
        let _ = take_pending_skips();
        let hashes = crate::pipeline::parse_skip_hashes("fedcba9876543210");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "fedcba9876543210".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let p = Arc::new(Pending::new(vec![shader], None, &hashes));
        assert!(ready(&p).is_none());
        assert_eq!(take_pending_skips(), 0);
    }
}
