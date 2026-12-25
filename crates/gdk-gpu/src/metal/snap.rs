//! mac: frame snapshots on demand on the Metal backend
//! (`MACBOX_SNAP_DIR=<dir>`, off unless set). While it is set, creating
//! `<dir>/go` saves the next presented frame: the title's image as
//! `frame-<n>-present.png` and, when the title presents one, its UI plane
//! as `frame-<n>-overlay.png` (each before the bridge composites and scales
//! them), and a line per image in `summary.txt` with its size, format,
//! BLAKE3 of its texels and per-channel range, mean and non-zero share.
//! Then `go` is removed and `done` lists the files.
//!
//! With passes named (`MACBOX_SNAP_PASSES`, or the words `go` holds, which
//! win: shader hashes, `name:<text>` for the debug names shader containers
//! may carry, or `*`, [`Filter`]), `go` instead arms the next
//! frame (in the title's present order, on its thread: the lists it
//! records up to its next present, however far the submit worker lags):
//! each draw or dispatch of a pipeline named that lists record from
//! then on ends its render pass and copies, on the GPU right after it, its
//! render target 0, its depth target (from whichever side, the texture or
//! its writable twin, is newer) and the unordered-access views its shaders declare
//! (textures, and buffers' title memory) into a readback buffer its list
//! segment holds ([`PassDump`]). At the next present they are saved with
//! the presented image as `frame-<n>-pass<k>-<item>.png` (its texels as
//! read back beside it as `.raw`, since the PNG clamps; buffers `.bin`),
//! a line each in `summary.txt`; a pass whose list did not run before that
//! present is listed as such, not saved as zeros. `size:<W>x<H>` also
//! copies every texture of about that size at each enhanced barrier that
//! moves it on from a write, which finds what heap-indexed views wrote;
//! `volumes` every 3D one, whole, as one `.bin`. `frames:<n>` takes `n`
//! frames in a row.
//!
//! The copies are encoded on the submit worker right before the present,
//! so they follow the frame's work on the GPU; decoding, hashing and
//! writing run on a thread of their own, so the present never waits for
//! them. The folder is refused inside the source tree: the images are
//! derived from the title. Unset, a present costs one `OnceLock` read, a
//! draw or dispatch one atomic load.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::stream::Stream;
use super::texture::MetalTexture;
use super::{Handle, Metal, SharedBuffer};
use crate::snap_image::{self, Filter, PhotoSlot, Plane, Poll};

/// Readback bytes one snapshot may hold in all.
const BUDGET: usize = 1 << 30;
/// How often a present looks for `go`.
const EVERY: Duration = Duration::from_millis(500);
/// How long the writer waits for the copies.
const WAIT: Duration = Duration::from_secs(10);
/// Passes one snapshot dumps at most.
const PASSES: u32 = 256;
/// Slices (or depth layers) of one view dumped at most.
const LAYERS: u32 = 16;
/// Bytes of one buffer view dumped at most.
pub(crate) const BUFFER_BYTES: u64 = 64 << 20;
/// What a pass dump's last dword holds once the GPU ran its copies.
const RAN: u32 = 0xa5a5_a5a5;
/// How long the writer waits for passes' copies when no present copy
/// follows them.
const PASS_WAIT: Duration = Duration::from_secs(2);

pub(crate) struct Snaps {
    dir: PathBuf,
    poll: Mutex<Poll>,
    /// A snapshot is being written (or the trigger could not be cleared).
    busy: AtomicBool,
    burst: Mutex<Burst>,
}

/// The frames in a row one `go` takes (`frames:<n>`).
#[derive(Default)]
struct Burst {
    filter: Option<Filter>,
    /// Frames still to arm after the armed one.
    more: u32,
    /// Frames not written yet: `go` goes with the last.
    writing: u32,
    files: Vec<PathBuf>,
}

fn snaps() -> Option<&'static Snaps> {
    static SNAPS: OnceLock<Option<Snaps>> = OnceLock::new();
    SNAPS
        .get_or_init(|| {
            let dir = PathBuf::from(std::env::var_os("MACBOX_SNAP_DIR").filter(|v| !v.is_empty())?);
            if let Err(error) = gdk_core::ensure_outside_repo(&dir) {
                tracing::warn!(%error, "metal snapshots off");
                return None;
            }
            if let Err(error) = std::fs::create_dir_all(&dir) {
                tracing::warn!(%error, dir = %dir.display(), "metal snapshots off: no folder");
                return None;
            }
            tracing::info!(dir = %dir.display(), "metal snapshots: create `go` in this folder to save the next presented frame");
            Some(Snaps::new(dir))
        })
        .as_ref()
}

/// One texture to save: its handle and shape, kept alive until copied.
pub(crate) struct Shot {
    pub(crate) name: &'static str,
    pub(crate) handle: u64,
    pub(crate) format: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) samples: u32,
    pub(crate) keep: Option<Arc<MetalTexture>>,
}

impl Shot {
    fn of(name: &'static str, t: &Arc<MetalTexture>) -> Shot {
        Shot {
            name,
            handle: t.handle,
            format: t.format,
            width: t.width,
            height: t.height,
            samples: t.samples,
            keep: Some(t.clone()),
        }
    }
}

/// The title presents frame `frame` (on its own thread, in its present
/// order): whether this present takes a snapshot ([`Due`], handed to
/// [`at_present`] with the present), after it arms or disarms pass dumps.
pub(crate) fn before_present(frame: u64) -> Option<Due> {
    snaps()?.before_present(frame, Instant::now())
}

/// Frame `frame` is about to be presented with `texture` and `overlay`
/// (on the submit worker, or the presenting thread when the layer is
/// refitted): saves them, and the passes dumped, if [`before_present`]
/// said this present takes a snapshot.
pub(crate) fn at_present(
    m: &'static Metal,
    frame: u64,
    texture: Option<&Arc<MetalTexture>>,
    overlay: Option<&Arc<MetalTexture>>,
    due: Option<Due>,
) {
    photo_at_present(&PHOTO, m, frame, texture, overlay);
    if let Some(due) = due
        && let Some(s) = snaps()
    {
        s.write(m, frame, texture, overlay, due);
    }
}

/// A present that takes a snapshot ([`before_present`]): the passes dumped
/// since the present before it, if it armed them.
pub(crate) struct Due {
    armed: bool,
    passes: Vec<Arc<PassDump>>,
}

impl Snaps {
    /// Snapshots into `dir` (checked outside the source tree by the caller).
    pub(crate) fn new(dir: PathBuf) -> Snaps {
        Snaps { dir, poll: Mutex::new(Poll::new(EVERY)), busy: AtomicBool::new(false), burst: Mutex::default() }
    }

    /// [`before_present`] at `now`. Pass dumps are armed and disarmed here,
    /// on the title's thread, so they cover the lists the title records
    /// between two of its presents, however far the submit worker lags.
    pub(crate) fn before_present(&self, frame: u64, now: Instant) -> Option<Due> {
        // Passes armed at the title's last present: their frame is this one.
        if ARMED.load(Ordering::Acquire) {
            let passes = disarm();
            let mut burst = self.burst();
            if burst.more > 0
                && let Some(filter) = burst.filter.clone()
            {
                burst.more -= 1;
                arm(filter);
            }
            drop(burst);
            tracing::info!(frame, passes = passes.len(), "metal snapshot: the armed frame is presented");
            return Some(Due { armed: true, passes });
        }
        if self.busy.load(Ordering::Acquire) || !self.poll.lock().unwrap_or_else(|e| e.into_inner()).due(now) {
            return None;
        }
        // Read rather than asked for its metadata (`crate::read_file` says
        // why under Wine).
        let go = crate::read_file(&self.dir.join("go")).ok()?;
        self.busy.store(true, Ordering::Release);
        if let Some(filter) = Filter::parse(&String::from_utf8_lossy(&go)).or_else(|| passes().cloned()) {
            if filter.by_name() && NAMES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_none_or(|n| n.is_empty()) {
                tracing::warn!("metal snapshot: passes named by debug name, but no shader made so far carries one");
            }
            tracing::info!(frame, ?filter, "metal snapshot: dumping the next frame's passes");
            *self.burst() =
                Burst { filter: Some(filter.clone()), more: filter.frames() - 1, writing: filter.frames(), files: Vec::new() };
            arm(filter);
            return None;
        }
        Some(Due { armed: false, passes: Vec::new() })
    }

    /// Takes snapshot `due` of frame `frame`: the thread writing it, if
    /// something could be copied.
    pub(crate) fn write(
        &'static self,
        m: &'static Metal,
        frame: u64,
        texture: Option<&Arc<MetalTexture>>,
        overlay: Option<&Arc<MetalTexture>>,
        due: Due,
    ) -> Option<std::thread::JoinHandle<Vec<PathBuf>>> {
        let shots: Vec<Shot> =
            [("present", texture), ("overlay", overlay)].into_iter().filter_map(|(name, t)| t.map(|t| Shot::of(name, t))).collect();
        let writer = take(m, &self.dir, frame, shots, due.passes, move |files: &[PathBuf]| self.finish(files));
        if writer.is_none() {
            if !due.armed {
                tracing::warn!(frame, "metal snapshot: nothing presented could be copied");
            }
            self.finish(&[]);
        }
        writer
    }

    /// [`Snaps::before_present`] and then [`Snaps::write`] at `now`, on one
    /// thread.
    #[cfg(test)]
    pub(crate) fn at_present(
        &'static self,
        m: &'static Metal,
        frame: u64,
        texture: Option<&Arc<MetalTexture>>,
        overlay: Option<&Arc<MetalTexture>>,
        now: Instant,
    ) -> Option<std::thread::JoinHandle<Vec<PathBuf>>> {
        let due = self.before_present(frame, now)?;
        self.write(m, frame, texture, overlay, due)
    }

    fn burst(&self) -> std::sync::MutexGuard<'_, Burst> {
        self.burst.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A frame is written (`files`): with the last of the snapshot, `go`
    /// goes and `done` lists them all.
    fn finish(&self, files: &[PathBuf]) {
        let mut burst = self.burst();
        burst.files.extend_from_slice(files);
        burst.writing = burst.writing.saturating_sub(1);
        if burst.writing > 0 {
            return;
        }
        let files = std::mem::take(&mut burst.files);
        drop(burst);
        let cleared = std::fs::remove_file(self.dir.join("go"));
        let list: String = files.iter().map(|f| format!("{}\n", f.display())).collect();
        if let Err(error) = write(&self.dir.join("done"), list.as_bytes()) {
            tracing::warn!(%error, "metal snapshot: `done` not written");
        }
        match cleared {
            Ok(()) => self.busy.store(false, Ordering::Release),
            Err(error) => tracing::warn!(%error, "metal snapshots off: `go` could not be removed"),
        }
    }
}

/// Copies `shots` on the GPU after the work submitted so far, then on a
/// thread of its own waits for them and writes them, and the `passes`
/// dumped in the frame, as frame `frame` into `dir` (checked outside the
/// source tree by the caller), then calls `then` with the files written.
/// The thread, unless there was nothing to save.
pub(crate) fn take(
    m: &'static Metal,
    dir: &Path,
    frame: u64,
    shots: Vec<Shot>,
    passes: Vec<Arc<PassDump>>,
    then: impl FnOnce(&[PathBuf]) + Send + 'static,
) -> Option<std::thread::JoinHandle<Vec<PathBuf>>> {
    let mut s = Stream::default();
    let mut copies = copy_shots(m, &mut s, shots);
    if copies.is_empty() && passes.is_empty() {
        return None;
    }
    let serial = if copies.is_empty() {
        None
    } else {
        match m.submit(&mut s) {
            Ok(serial) => Some(serial),
            Err(bad) => {
                tracing::warn!(bad, "metal snapshot: the copies were refused");
                for (_, buffer, _) in copies.drain(..) {
                    m.release(buffer.handle);
                }
                if passes.is_empty() {
                    return None;
                }
                None
            }
        }
    };
    let dir = dir.to_path_buf();
    std::thread::Builder::new()
        .name("macbox metal snapshot".into())
        .spawn(move || {
            let started = Instant::now();
            if let Some(serial) = serial
                && m.wait(serial, WAIT) < serial
            {
                // The GPU may still write the buffers: they are left alone.
                tracing::warn!(frame, "metal snapshot: the copies did not finish in 10 s; nothing saved");
                then(&[]);
                return Vec::new();
            }
            let mut files = Vec::new();
            let mut summary = String::new();
            for (shot, buffer, row) in copies {
                // SAFETY: a shared buffer of `row * height` bytes the GPU
                // finished writing; released just below.
                let bytes = unsafe { std::slice::from_raw_parts(buffer.cpu as *const u8, row * shot.height as usize) };
                let image = snap_image::convert(shot.format, shot.width, shot.height, row, bytes);
                m.release(buffer.handle);
                drop(shot.keep);
                let Some(image) = image else { continue };
                summary.push_str(&format!("frame {frame} {}", snap_image::summary(shot.name, &image)));
                let path = dir.join(format!("frame-{frame}-{}.png", shot.name));
                match write(&path, &snap_image::png(image.width, image.height, &image.rgb)) {
                    Ok(()) => files.push(path),
                    Err(error) => tracing::warn!(%error, path = %path.display(), "metal snapshot: not saved"),
                }
            }
            // Without a present copy after them, the passes' own copies
            // are waited for (a list not submitted never runs them).
            if serial.is_none() {
                let until = Instant::now() + PASS_WAIT;
                while Instant::now() < until && !passes.iter().all(|p| p.ran()) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
            for pass in &passes {
                write_pass(&dir, frame, pass, &mut summary, &mut files);
            }
            drop(passes);
            let path = dir.join("summary.txt");
            match append(&path, summary.as_bytes()) {
                Ok(()) => files.push(path),
                Err(error) => tracing::warn!(%error, "metal snapshot: summary not saved"),
            }
            tracing::info!(
                frame,
                files = files.len(),
                ms = format_args!("{:.0}", started.elapsed().as_secs_f64() * 1e3),
                dir = %dir.display(),
                "metal snapshot saved"
            );
            then(&files);
            files
        })
        .ok()
}

/// Records into `s` copies of `shots` into readback buffers, within
/// [`BUDGET`]: each with its buffer and row pitch. Those that cannot be
/// copied are left out, said in the log.
fn copy_shots(m: &Metal, s: &mut Stream, shots: Vec<Shot>) -> Vec<(Shot, SharedBuffer, usize)> {
    let mut copies = Vec::new();
    let mut held = 0usize;
    for shot in shots {
        let Some(tb) = snap_image::texel_bytes(shot.format) else {
            tracing::warn!(name = shot.name, format = shot.format, "metal snapshot: a format not decoded here; left out");
            continue;
        };
        if shot.samples > 1 || shot.width == 0 || shot.height == 0 {
            tracing::warn!(name = shot.name, samples = shot.samples, "metal snapshot: multisampled or empty; left out");
            continue;
        }
        let row = (shot.width as usize * tb).next_multiple_of(256);
        let bytes = row * shot.height as usize;
        if held + bytes > BUDGET {
            tracing::warn!(name = shot.name, bytes, "metal snapshot: over the 1 GiB budget; left out");
            continue;
        }
        let Some(buffer) = m.new_buffer_unzeroed(bytes) else {
            tracing::warn!(name = shot.name, bytes, "metal snapshot: no readback buffer; left out");
            continue;
        };
        held += bytes;
        s.download(shot.handle, 0, 0, [0; 3], [shot.width, shot.height, 1], buffer.handle, 0, row as u64, bytes as u64);
        copies.push((shot, buffer, row));
    }
    copies
}

/// The photo `XAppCaptureTakeScreenshot` asks for ([`photo_request`]).
static PHOTO: PhotoSlot = PhotoSlot::new();
/// The frame a photo is of: the title's next present after its request.
const PHOTO_AHEAD: u64 = 1;

/// Asks for a photo of the picture the title presents next, saved into
/// `folder` (checked outside the source tree by the caller): false while
/// an earlier one is still to be saved.
pub(crate) fn photo_request(folder: PathBuf) -> bool {
    PHOTO.request(crate::queue::presented() + PHOTO_AHEAD, folder)
}

/// Lets `slot` take requests again when dropped, however the photo ended.
struct PhotoDone(&'static PhotoSlot);

impl Drop for PhotoDone {
    fn drop(&mut self) {
        self.0.done();
    }
}

/// Frame `frame` is about to be presented with `texture` and `overlay`
/// (as [`at_present`]): if it is the photo `slot` asks for, copies both
/// on the GPU after the frame's work and, on a thread of its own, writes
/// the picture with the overlay over it ([`snap_image::photo`]) as
/// `photo_<date>_<time>_<frame>.png` in the request's folder. The thread
/// (its file, if saved). Unasked, one atomic load.
pub(crate) fn photo_at_present(
    slot: &'static PhotoSlot,
    m: &'static Metal,
    frame: u64,
    texture: Option<&Arc<MetalTexture>>,
    overlay: Option<&Arc<MetalTexture>>,
) -> Option<std::thread::JoinHandle<Option<PathBuf>>> {
    if !slot.busy() {
        return None;
    }
    let folder = slot.claim(frame, texture.is_some())?;
    let done = PhotoDone(slot);
    let shots = [("present", texture), ("overlay", overlay)]
        .into_iter()
        .filter_map(|(name, t)| t.map(|t| Shot::of(name, t)))
        .collect();
    let mut s = Stream::default();
    let mut copies = copy_shots(m, &mut s, shots);
    let release = |copies: Vec<(Shot, SharedBuffer, usize)>| {
        for (_, buffer, _) in copies {
            m.release(buffer.handle);
        }
    };
    if copies.first().is_none_or(|c| c.0.name != "present") {
        tracing::warn!(frame, "photo: not taken, the picture could not be copied");
        release(copies);
        return None;
    }
    if overlay.is_some() && copies.len() < 2 {
        tracing::warn!(frame, "photo: the UI plane could not be copied; the picture alone is saved");
    }
    let serial = match m.submit(&mut s) {
        Ok(serial) => serial,
        Err(bad) => {
            tracing::warn!(bad, frame, "photo: not taken, the copies were refused");
            release(std::mem::take(&mut copies));
            return None;
        }
    };
    std::thread::Builder::new()
        .name("macbox metal photo".into())
        .spawn(move || {
            let _done = done;
            if m.wait(serial, WAIT) < serial {
                // The GPU may still write the buffers: they are left alone.
                tracing::warn!(frame, "photo: not taken, the copies did not finish in 10 s");
                return None;
            }
            let planes: Vec<Plane> = copies
                .iter()
                .map(|(shot, buffer, row)| Plane {
                    format: shot.format,
                    width: shot.width,
                    height: shot.height,
                    row: *row,
                    // SAFETY: a shared buffer of `row * height` bytes the
                    // GPU finished writing; released below, after its use.
                    bytes: unsafe {
                        std::slice::from_raw_parts(buffer.cpu as *const u8, row * shot.height as usize)
                    },
                })
                .collect();
            let rgb = snap_image::photo(&planes[0], planes.get(1));
            let (width, height) = (planes[0].width, planes[0].height);
            drop(planes);
            for (shot, buffer, _) in copies {
                m.release(buffer.handle);
                drop(shot.keep);
            }
            let Some(rgb) = rgb else {
                tracing::warn!(frame, "photo: not taken, a plane's format is not decoded here");
                return None;
            };
            let seconds = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let path = folder.join(snap_image::photo_name(seconds, frame));
            let written = std::fs::create_dir_all(&folder)
                .and_then(|()| write(&path, &snap_image::png(width, height, &rgb)));
            match written {
                Ok(()) => {
                    tracing::info!(frame, width, height, path = %path.display(), "photo saved");
                    Some(path)
                }
                Err(error) => {
                    tracing::warn!(%error, path = %path.display(), "photo: not saved");
                    None
                }
            }
        })
        .ok()
}

/// `MACBOX_SNAP_PASSES`: the passes `go` dumps when it names none.
fn passes() -> Option<&'static Filter> {
    static PASSES: OnceLock<Option<Filter>> = OnceLock::new();
    PASSES.get_or_init(|| Filter::parse(&std::env::var("MACBOX_SNAP_PASSES").unwrap_or_default())).as_ref()
}

/// Lists record pass dumps (a snapshot is armed).
static ARMED: AtomicBool = AtomicBool::new(false);
/// The armed snapshot's passes.
static CAPTURE: Mutex<Option<Capture>> = Mutex::new(None);
/// Bytes pass dumps hold in all (of [`BUDGET`]).
static HELD: AtomicUsize = AtomicUsize::new(0);

struct Capture {
    filter: Filter,
    dumps: Vec<Arc<PassDump>>,
    /// Passes matched so far (dumped up to [`PASSES`]).
    matched: u32,
}

impl Capture {
    /// The next dump's number, up to [`PASSES`].
    fn number(&mut self) -> Option<u32> {
        self.matched += 1;
        if self.matched == PASSES + 1 {
            tracing::warn!("metal snapshot: more than {PASSES} passes matched; the rest are not dumped");
        }
        (self.matched <= PASSES).then(|| self.matched - 1)
    }
}

/// Whether lists dump the passes they record: one atomic load.
#[inline]
pub(crate) fn armed() -> bool {
    ARMED.load(Ordering::Relaxed)
}

/// Lists dump the passes `filter` names from now on.
pub(crate) fn arm(filter: Filter) {
    *CAPTURE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Capture { filter, dumps: Vec::new(), matched: 0 });
    ARMED.store(true, Ordering::Release);
}

/// Lists stop dumping passes: the ones dumped since [`arm`].
pub(crate) fn disarm() -> Vec<Arc<PassDump>> {
    ARMED.store(false, Ordering::Release);
    CAPTURE.lock().unwrap_or_else(|e| e.into_inner()).take().map(|c| c.dumps).unwrap_or_default()
}

/// Held by tests that arm snapshots, record pass dumps or take snapshots:
/// what is armed is the process's, so such tests run one at a time, even
/// with test threads, and it is disarmed when the guard goes, a failed
/// test too, so no other test's draws are claimed.
#[cfg(test)]
pub(crate) struct TestGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
pub(crate) fn test_guard() -> TestGuard {
    static LOCK: Mutex<()> = Mutex::new(());
    let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    disarm();
    TestGuard { _lock: lock }
}

#[cfg(test)]
impl Drop for TestGuard {
    fn drop(&mut self) {
        disarm();
    }
}

/// Debug names of the shaders made while snapshots are on, by hash
/// ([`note_shader`]).
static NAMES: Mutex<Option<std::collections::HashMap<String, String>>> = Mutex::new(None);

/// A shader with hash `hash` (16 hex digits, as logged) was made from
/// `container`: its debug name is kept for the pass filter and the
/// summary, if snapshots are on. Otherwise one `OnceLock` read.
pub(crate) fn note_shader(hash: &str, container: &[u8]) {
    if snaps().is_some() {
        keep_name(hash, container);
    }
}

/// Keeps the debug name of shader `hash`'s `container`, if it has one.
fn keep_name(hash: &str, container: &[u8]) {
    if let Some(name) = snap_image::debug_name(container) {
        NAMES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(hash.to_owned(), name);
    }
}

/// The debug names of shaders with hashes `hashes`, where known.
fn names_of(hashes: &[&str]) -> Vec<String> {
    let names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    hashes.iter().filter_map(|h| names.as_ref()?.get(*h).cloned()).collect()
}

/// The number and summary label of pass `call` of a pipeline whose stages
/// have shader hashes `hashes`, if the armed snapshot dumps it: the call,
/// the hashes and the debug names known.
pub(crate) fn claim(call: &str, hashes: &[&str]) -> Option<(u32, String)> {
    let mut c = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    let c = c.as_mut()?;
    let names = names_of(hashes);
    if !c.filter.matches(hashes.iter().copied(), names.iter().map(String::as_str)) {
        return None;
    }
    let seq = c.number()?;
    let mut label = format!("{call} {}", hashes.join("+"));
    if !names.is_empty() {
        label.push_str(&format!(" ({})", names.join(", ")));
    }
    Some((seq, label))
}

/// Whether the armed snapshot dumps texture `t` when a barrier moves it on
/// from a write.
pub(crate) fn wants_texture(t: &MetalTexture) -> bool {
    CAPTURE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|c| {
        c.filter.wants_size(t.width, t.height) || (c.filter.volumes && t.kind == super::texture::kind::THREE)
    })
}

/// The number of a dump of textures ([`wants_texture`]) in the armed snapshot.
pub(crate) fn claim_written() -> Option<u32> {
    CAPTURE.lock().unwrap_or_else(|e| e.into_inner()).as_mut()?.number()
}

/// What a pass dump copies.
pub(crate) enum Source {
    /// Level `level` of a texture, slices (or, of a 3D one, depth layers)
    /// `first..first + count`, decoded as `decode`.
    Texture { texture: Arc<MetalTexture>, decode: u64, level: u32, first: u32, count: u32 },
    /// `len` bytes of title memory at `va`, in buffer `handle` at `offset`.
    Buffer { handle: Handle, offset: u64, va: u64, len: u64 },
}

/// Texture `t`'s format as dumped: an RGB9E5 texture (DXGI 67) backed by
/// R32_UINT texels as RGB9E5.
pub(crate) fn decode_format(t: &MetalTexture) -> u64 {
    const DXGI_RGB9E5: u32 = 67;
    if t.console_format == DXGI_RGB9E5 && t.format == super::format::mtl::R32_UINT {
        snap_image::fmt::RGB9E5_FLOAT
    } else {
        t.format
    }
}

/// What a dump copies of depth/stencil texture `t` when side `newer`
/// (`texture::DEPTH`, `TWIN` or `BOTH`) holds its latest depth: the
/// texture's depth plane, or its writable twin's first plane (the raw
/// depth bits unordered views wrote, not yet synced back), with the format
/// to decode it as.
pub(crate) fn depth_source(t: &Arc<MetalTexture>, newer: u8) -> (Arc<MetalTexture>, u64) {
    use snap_image::fmt::{DEPTH16_UNORM, DEPTH32_FLOAT};
    if newer == super::texture::TWIN
        && let Some(twin) = t.depth_twin()
        && let Some(plane) = twin.planes.first()
    {
        return (plane.clone(), if twin.is_u16 { DEPTH16_UNORM } else { DEPTH32_FLOAT });
    }
    (t.clone(), t.format)
}

enum Item {
    Image { format: u64, width: u32, height: u32, row: usize },
    Buffer { len: usize },
}

/// One pass's copies: a readback buffer its list segment holds (so a
/// segment run again still writes into it) and the snapshot shares until
/// it is written; its last dword says whether the GPU ran them.
pub(crate) struct PassDump {
    seq: u32,
    label: String,
    buffer: Handle,
    cpu: usize,
    bytes: usize,
    ran_at: usize,
    items: Vec<(String, usize, Item)>,
    notes: Vec<String>,
}

// SAFETY: `cpu` is the shared buffer `buffer`'s memory, owned here.
unsafe impl Send for PassDump {}
// SAFETY: as above.
unsafe impl Sync for PassDump {}

impl Drop for PassDump {
    fn drop(&mut self) {
        if let Some(m) = super::metal() {
            m.release(self.buffer);
        }
        HELD.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

impl PassDump {
    /// Whether the GPU ran its copies.
    pub(crate) fn ran(&self) -> bool {
        // SAFETY: a dword inside the buffer; the GPU writes it at most once
        // per run with the same value.
        unsafe { ((self.cpu + self.ran_at) as *const u32).read_volatile() == RAN }
    }

    /// Its bytes at `offset`, `len` long.
    fn bytes_at(&self, offset: usize, len: usize) -> &[u8] {
        // SAFETY: inside the buffer, laid out by [`record`].
        unsafe { std::slice::from_raw_parts((self.cpu + offset) as *const u8, len) }
    }
}

#[cfg(test)]
impl PassDump {
    /// Item `k`'s bytes as read back.
    pub(crate) fn item(&self, k: usize) -> &[u8] {
        let (_, at, item) = &self.items[k];
        let len = match *item {
            Item::Image { height, row, .. } => row * height as usize,
            Item::Buffer { len } => len,
        };
        self.bytes_at(*at, len)
    }

    /// Clears what says its copies ran (before it runs again).
    pub(crate) fn not_run(&self) {
        // SAFETY: the buffer's last dword; the GPU is done with it.
        unsafe { ((self.cpu + self.ran_at) as *mut u32).write_volatile(0) };
    }
}

/// Records pass `seq`'s (`label`) copies of `parts` into `stream`, after
/// what it holds, into a readback buffer: the dump, also handed to the
/// armed snapshot. `None` past the budget or without a buffer.
pub(crate) fn record(
    m: &Metal,
    stream: &mut Stream,
    seq: u32,
    label: String,
    parts: Vec<(String, Source)>,
    mut notes: Vec<String>,
) -> Option<Arc<PassDump>> {
    enum Copy {
        Texture { handle: Handle, level: u32, slice: u32, z: u32, size: [u32; 2], row: u64, image: u64, to: u64 },
        Buffer { handle: Handle, offset: u64, va: u64, len: u64, to: u64 },
    }
    let mut items = Vec::new();
    let mut copies = Vec::new();
    let mut at = 0usize;
    for (name, source) in parts {
        match source {
            Source::Texture { texture: t, decode, level, first, count } => {
                let Some(tb) = snap_image::texel_bytes(decode) else {
                    notes.push(format!("{name}: format {decode} not decoded here"));
                    continue;
                };
                if t.samples > 1 || level >= t.mips.max(1) {
                    notes.push(format!("{name}: multisampled or no level {level}"));
                    continue;
                }
                let three = t.kind == super::texture::kind::THREE;
                let (w, h) = ((t.width >> level).max(1), (t.height >> level).max(1));
                let layers = if three { (t.depth_or_layers >> level).max(1) } else { t.depth_or_layers.max(1) };
                let whole = three && count == u32::MAX;
                let count = count.min(layers.saturating_sub(first));
                let row = (w as usize * tb).next_multiple_of(256);
                let image = row * h as usize;
                if whole {
                    let name = format!("{name}-{w}x{h}x{count}-{}", snap_image::format_name(decode));
                    items.push((name, at, Item::Buffer { len: image * count as usize }));
                    for z in first..first + count {
                        let (row, image, to) = (row as u64, image as u64, at as u64);
                        copies.push(Copy::Texture { handle: t.handle, level, slice: 0, z, size: [w, h], row, image, to });
                        at += image as usize;
                    }
                    continue;
                }
                if count > LAYERS {
                    notes.push(format!("{name}: {count} slices, the first {LAYERS} dumped"));
                }
                for k in first..first + count.min(LAYERS) {
                    let item = if count > 1 { format!("{name}-s{k}") } else { name.clone() };
                    items.push((item, at, Item::Image { format: decode, width: w, height: h, row }));
                    let (slice, z) = if three { (0, k) } else { (k, 0) };
                    let (row, bytes, to) = (row as u64, image as u64, at as u64);
                    copies.push(Copy::Texture { handle: t.handle, level, slice, z, size: [w, h], row, image: bytes, to });
                    at = (at + image).next_multiple_of(256);
                }
            }
            Source::Buffer { handle, offset, va, len } => {
                if len > BUFFER_BYTES {
                    notes.push(format!("{name}: {len} bytes, the first {BUFFER_BYTES} dumped"));
                }
                let len = len.min(BUFFER_BYTES);
                if len == 0 {
                    continue;
                }
                items.push((name, at, Item::Buffer { len: len as usize }));
                copies.push(Copy::Buffer { handle, offset, va, len, to: at as u64 });
                at = (at + len as usize).next_multiple_of(256);
            }
        }
    }
    let ran_at = at;
    let bytes = (at + 4).next_multiple_of(256);
    if HELD.fetch_add(bytes, Ordering::AcqRel) + bytes > BUDGET {
        HELD.fetch_sub(bytes, Ordering::AcqRel);
        tracing::warn!(seq, bytes, "metal snapshot: a pass over the 1 GiB budget; not dumped");
        return None;
    }
    let Some(buffer) = m.new_buffer_unzeroed(bytes) else {
        HELD.fetch_sub(bytes, Ordering::AcqRel);
        tracing::warn!(seq, bytes, "metal snapshot: no readback buffer for a pass");
        return None;
    };
    // SAFETY: the buffer's last dword, written before the GPU sees it.
    unsafe { ((buffer.cpu + ran_at) as *mut u32).write_volatile(0) };
    stream.barrier();
    for c in copies {
        match c {
            Copy::Texture { handle, level, slice, z, size, row, image, to } => {
                stream.download(handle, level, slice, [0, 0, z], [size[0], size[1], 1], buffer.handle, to, row, image);
            }
            Copy::Buffer { handle, offset, va, len, to } => {
                stream.copy((handle, offset), (buffer.handle, to), len);
                stream.fix_place(0, 1, va, len);
            }
        }
    }
    stream.fill(buffer.handle, ran_at as u64, 4, 0xa5);
    stream.barrier();
    let dump = Arc::new(PassDump { seq, label, buffer: buffer.handle, cpu: buffer.cpu, bytes, ran_at, items, notes });
    if let Some(c) = CAPTURE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        c.dumps.push(dump.clone());
    }
    Some(dump)
}

/// Writes pass dump `pass` of frame `frame` into `dir`: its lines into
/// `summary`, its files into `files`.
fn write_pass(dir: &Path, frame: u64, pass: &PassDump, summary: &mut String, files: &mut Vec<PathBuf>) {
    let ran = pass.ran();
    summary.push_str(&format!(
        "frame {frame} pass {:03} {}{}\n",
        pass.seq,
        pass.label,
        if ran { "" } else { " not run by the present (its list was submitted later or not at all): nothing saved" }
    ));
    for note in &pass.notes {
        summary.push_str(&format!("  {note}\n"));
    }
    if !ran {
        return;
    }
    for (name, offset, item) in &pass.items {
        let stem = format!("frame-{frame}-pass{:03}-{name}", pass.seq);
        let (path, bytes) = match *item {
            Item::Image { format, width, height, row } => {
                let raw = pass.bytes_at(*offset, row * height as usize);
                let Some(image) = snap_image::convert(format, width, height, row, raw) else {
                    continue;
                };
                summary.push_str(&format!("  {}", snap_image::summary(name, &image)));
                let path = dir.join(format!("{stem}.raw"));
                match write(&path, raw) {
                    Ok(()) => files.push(path),
                    Err(error) => tracing::warn!(%error, path = %path.display(), "metal snapshot: not saved"),
                }
                (dir.join(format!("{stem}.png")), snap_image::png(image.width, image.height, &image.rgb))
            }
            Item::Buffer { len } => {
                let bytes = pass.bytes_at(*offset, len);
                summary.push_str(&format!("  {}", snap_image::buffer_summary(name, bytes)));
                (dir.join(format!("{stem}.bin")), bytes.to_vec())
            }
        };
        match write(&path, &bytes) {
            Ok(()) => files.push(path),
            Err(error) => tracing::warn!(%error, path = %path.display(), "metal snapshot: not saved"),
        }
    }
}

// The files have fixed names in the folder checked at start, so they are
// not checked again: the check asks for metadata (see `crate::read_file`).
fn write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, bytes)
}

fn append(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass is claimed by the debug name one of its shaders carries
    /// (`name:` in the filter), numbered in order, and labelled with its
    /// call, hashes and names; passes of other shaders are not, nor any
    /// once the snapshot is disarmed.
    #[test]
    fn passes_are_claimed_by_debug_name_and_labelled_with_it() {
        let _guard = test_guard();
        let mut ildn = vec![0, 0, 10, 0];
        ildn.extend(b"blur_h.pdb\0\0");
        let mut container = b"DXBC".to_vec();
        container.extend([0; 16]);
        container.extend(1u32.to_le_bytes());
        container.extend((36 + 8 + ildn.len() as u32).to_le_bytes());
        container.extend(1u32.to_le_bytes());
        container.extend(36u32.to_le_bytes());
        container.extend(b"ILDN");
        container.extend((ildn.len() as u32).to_le_bytes());
        container.extend(&ildn);
        keep_name("fedcba9876543210", &container);
        arm(Filter::parse("name:BLUR").expect("a filter"));
        assert_eq!(claim("draw", &["0123456789abcdef"]), None, "a shader without the name");
        assert_eq!(
            claim("draw", &["0123456789abcdef", "fedcba9876543210"]),
            Some((0, "draw 0123456789abcdef+fedcba9876543210 (blur_h.pdb)".to_owned()))
        );
        assert_eq!(claim("dispatch", &["fedcba9876543210"]).map(|(seq, _)| seq), Some(1));
        assert!(disarm().is_empty(), "nothing recorded");
        assert!(!armed());
        assert_eq!(claim("draw", &["fedcba9876543210"]), None, "disarmed");
    }

    /// Pass dumps are armed at the title's present that finds `go` and
    /// taken at its next one, both decided on the presenting thread before
    /// the present is queued for the submit worker, so the worker's lag
    /// does not move them; `go` naming no pass takes the present itself.
    #[test]
    fn passes_are_armed_and_taken_at_the_titles_presents() {
        let _guard = test_guard();
        let dir = std::env::temp_dir().join(format!("macbox-snap-order-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("folder");
        let snaps = Snaps::new(dir.clone());
        let (t0, ms) = (Instant::now(), Duration::from_millis);
        assert!(snaps.before_present(1, t0).is_none(), "no go, no snapshot");
        std::fs::write(dir.join("go"), b"*").expect("go");
        assert!(snaps.before_present(2, t0 + ms(600)).is_none(), "the present that finds go takes nothing");
        assert!(armed(), "armed before that present is queued");
        assert_eq!(claim("draw", &["0123456789abcdef"]).map(|(seq, _)| seq), Some(0), "the next frame's passes are dumped");
        let due = snaps.before_present(3, t0 + ms(610)).expect("the armed frame is presented");
        assert!(due.armed, "with the passes dumped since");
        assert!(!armed(), "disarmed before that present is queued");
        assert_eq!(claim("draw", &["0123456789abcdef"]), None, "the frame after is not dumped");
        assert!(snaps.before_present(4, t0 + ms(1200)).is_none(), "nothing more until it is written");
        snaps.finish(&[]);
        assert!(std::fs::File::open(dir.join("go")).is_err(), "go removed");
        std::fs::write(dir.join("go"), b"").expect("go");
        let due = snaps.before_present(5, t0 + ms(1800)).expect("the present alone");
        assert!(!due.armed && due.passes.is_empty() && !armed());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `frames:3` takes three presents in a row, each with its own dumps;
    /// `go` stays until the last is written, and `done` lists them all.
    #[test]
    fn a_burst_takes_frames_in_a_row_and_finishes_with_the_last() {
        let _guard = test_guard();
        let dir = std::env::temp_dir().join(format!("macbox-snap-burst-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("folder");
        let snaps = Snaps::new(dir.clone());
        let t0 = Instant::now();
        std::fs::write(dir.join("go"), b"* frames:3").expect("go");
        assert!(snaps.before_present(1, t0).is_none());
        for frame in 2..5 {
            assert_eq!(claim("draw", &["0123456789abcdef"]).map(|(seq, _)| seq), Some(0), "frame {frame} counts its own passes");
            assert!(snaps.before_present(frame, t0).expect("taken").armed);
            assert_eq!(armed(), frame < 4, "armed again until the last");
        }
        let later = t0 + Duration::from_secs(1);
        assert!(snaps.before_present(5, later).is_none(), "the three are still being written");
        for frame in 2..5 {
            assert!(std::fs::File::open(dir.join("go")).is_ok(), "go stays before frame {frame} is written");
            snaps.finish(&[dir.join(format!("{frame}.png"))]);
        }
        assert!(std::fs::File::open(dir.join("go")).is_err(), "go removed");
        assert_eq!(std::fs::read_to_string(dir.join("done")).expect("done").lines().count(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
