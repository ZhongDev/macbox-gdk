//! mac: frame snapshots on demand on the Metal backend
//! (`MACBOX_SNAP_DIR=<dir>`, off unless set). While it is set, creating
//! `<dir>/go` saves the next presented frame: the title's image as
//! `frame-<n>-present.png` and, when the title presents one, its UI plane
//! as `frame-<n>-overlay.png` (each before the bridge composites and scales
//! them), and a line per image in `summary.txt` with its size, format,
//! BLAKE3 of its texels and per-channel range, mean and non-zero share.
//! Then `go` is removed and `done` lists the files.
//!
//! The copies are encoded on the submit worker right before the present,
//! so they follow the frame's work on the GPU; decoding, hashing and
//! writing run on a thread of their own, so the present never waits for
//! them. The folder is refused inside the source tree: the images are
//! derived from the title. Unset, a present costs one `OnceLock` read.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Metal;
use super::stream::Stream;
use super::texture::MetalTexture;
use crate::snap_image::{self, Poll};

/// Readback bytes one snapshot may hold in all.
const BUDGET: usize = 1 << 30;
/// How often a present looks for `go`.
const EVERY: Duration = Duration::from_millis(500);
/// How long the writer waits for the copies.
const WAIT: Duration = Duration::from_secs(10);

pub(crate) struct Snaps {
    dir: PathBuf,
    poll: Mutex<Poll>,
    /// A snapshot is being written (or the trigger could not be cleared).
    busy: AtomicBool,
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

/// Frame `frame` is about to be presented with `texture` and `overlay`
/// (on the submit worker, or the presenting thread when the layer is
/// refitted): saves them if `go` asked for it.
pub(crate) fn at_present(
    m: &'static Metal,
    frame: u64,
    texture: Option<&Arc<MetalTexture>>,
    overlay: Option<&Arc<MetalTexture>>,
) {
    if let Some(s) = snaps() {
        s.at_present(m, frame, texture, overlay, Instant::now());
    }
}

impl Snaps {
    /// Snapshots into `dir` (checked outside the source tree by the caller).
    pub(crate) fn new(dir: PathBuf) -> Snaps {
        Snaps { dir, poll: Mutex::new(Poll::new(EVERY)), busy: AtomicBool::new(false) }
    }

    /// [`at_present`] at `now`: the thread writing the snapshot, if `go`
    /// asked for one and something could be copied.
    pub(crate) fn at_present(
        &'static self,
        m: &'static Metal,
        frame: u64,
        texture: Option<&Arc<MetalTexture>>,
        overlay: Option<&Arc<MetalTexture>>,
        now: Instant,
    ) -> Option<std::thread::JoinHandle<Vec<PathBuf>>> {
        if self.busy.load(Ordering::Acquire) || !self.poll.lock().unwrap_or_else(|e| e.into_inner()).due(now) {
            return None;
        }
        // Opened rather than asked for its metadata (`crate::read_file`
        // says why under Wine).
        std::fs::File::open(self.dir.join("go")).ok()?;
        self.busy.store(true, Ordering::Release);
        let shots: Vec<Shot> = [("present", texture), ("overlay", overlay)]
            .into_iter()
            .filter_map(|(name, t)| t.map(|t| Shot::of(name, t)))
            .collect();
        let finish = move |files: &[PathBuf]| self.finish(files);
        let writer = take(m, &self.dir, frame, shots, finish);
        if writer.is_none() {
            tracing::warn!(frame, "metal snapshot: nothing presented could be copied");
            self.finish(&[]);
        }
        writer
    }

    /// The snapshot is written (`files`): `go` goes, `done` lists them.
    fn finish(&self, files: &[PathBuf]) {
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
/// thread of its own waits for them and writes them as frame `frame` into
/// `dir` (checked outside the source tree by the caller), then calls
/// `then` with the files written. The thread, unless nothing could be
/// copied.
pub(crate) fn take(
    m: &'static Metal,
    dir: &Path,
    frame: u64,
    shots: Vec<Shot>,
    then: impl FnOnce(&[PathBuf]) + Send + 'static,
) -> Option<std::thread::JoinHandle<Vec<PathBuf>>> {
    let mut s = Stream::default();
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
    if copies.is_empty() {
        return None;
    }
    let serial = match m.submit(&mut s) {
        Ok(serial) => serial,
        Err(bad) => {
            tracing::warn!(bad, "metal snapshot: the copies were refused");
            for (_, buffer, _) in copies {
                m.release(buffer.handle);
            }
            return None;
        }
    };
    let dir = dir.to_path_buf();
    std::thread::Builder::new()
        .name("macbox metal snapshot".into())
        .spawn(move || {
            let started = Instant::now();
            if m.wait(serial, WAIT) < serial {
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

// The files have fixed names in the folder checked at start, so they are
// not checked again: the check asks for metadata (see `crate::read_file`).
fn write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, bytes)
}

fn append(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(bytes)
}
