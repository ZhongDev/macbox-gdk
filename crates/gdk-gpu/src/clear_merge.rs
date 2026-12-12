//! mac: which deferred render-target clears share one render pass
//! (`MACBOX_METAL_MERGE_CLEARS`).
//!
//! The Metal backend defers a whole-target `ClearRenderTargetView` or
//! `ClearDepthStencilView` so the next pass drawing to that target takes it
//! as its load action (`list::metal`). Clears no pass takes are flushed
//! before a dispatch, a barrier, a sync or the end of a segment, and each
//! used to open a render pass of its own: N clears ran as N render encoders,
//! each waiting on the previous one's fence and sweeping its tiles. Here
//! consecutive clears of one size become one pass with each target as an
//! attachment of its own, each with its own clear value, as Metal allows.
//!
//! What merges: single-slice, single-sample clears of 1D or 2D textures, of
//! one size, on distinct textures, at most [`MAX_COLORS`] colour targets
//! whose bytes per pixel add up to at most [`MAX_COLOR_BYTES`], and one
//! depth-stencil target. Layered, 3D and multisampled clears keep a pass of
//! their own, as before. The pending clears never hold two of one texture,
//! so their order within the pass does not matter; their order against all
//! other work stays as it was.
//!
//! Apple GPUs limit the colour attachments' storage per pixel (64 bytes on
//! the Apple 7 family and later, counting each attachment's alignment). A
//! merged pass binds targets the title never bound together, so the cap
//! keeps well under that: 32 bytes of formats at most 16 bytes each leaves
//! room for any alignment padding.
//!
//! Plain std, so its tests run everywhere.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The colour attachments of one Metal render pass.
pub(crate) const MAX_COLORS: usize = 8;

/// The most colour bytes per pixel a merged pass binds.
pub(crate) const MAX_COLOR_BYTES: u32 = 32;

/// What decides whether a clear joins the pass before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    /// One slice, one sample, not 3D.
    pub(crate) mergeable: bool,
    pub(crate) size: (u32, u32),
    /// The texture's own handle (not a view's).
    pub(crate) texture: u64,
    pub(crate) depth: bool,
    /// Bytes per pixel ([`color_bytes`]); 0 for depth.
    pub(crate) bytes: u32,
}

/// Splits clears, in order, into runs that each make one render pass; the
/// runs' lengths. A run of one is a clear emitted as before.
pub(crate) fn runs(shapes: &[Shape]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut len = 0usize;
    let mut size = (0, 0);
    let mut colors = 0usize;
    let mut bytes = 0u32;
    let mut depth = false;
    let mut textures: Vec<u64> = Vec::new();
    for s in shapes {
        let fits = len > 0
            && s.mergeable
            && s.size == size
            && !textures.contains(&s.texture)
            && if s.depth { !depth } else { colors < MAX_COLORS && bytes + s.bytes <= MAX_COLOR_BYTES };
        if !fits {
            if len > 0 {
                out.push(len);
            }
            len = 0;
            colors = 0;
            bytes = 0;
            depth = false;
            textures.clear();
        }
        len += 1;
        if !s.mergeable {
            // Alone: the next clear starts a new run.
            out.push(len);
            len = 0;
            continue;
        }
        size = s.size;
        textures.push(s.texture);
        if s.depth {
            depth = true;
        } else {
            colors += 1;
            bytes += s.bytes;
        }
    }
    if len > 0 {
        out.push(len);
    }
    out
}

/// Bytes per pixel of `MTLPixelFormat` `f` as a colour attachment; an
/// unknown format counts as 16, the widest.
pub(crate) fn color_bytes(f: u64) -> u32 {
    match f {
        1 | 10..=14 => 1,
        20..=25 | 30..=34 | 40..=43 => 2,
        53..=55 | 60..=65 | 70..=74 | 80 | 81 | 90..=94 => 4,
        103..=105 | 110..=115 => 8,
        _ => 16,
    }
}

/// Whether clears merge: by default; `MACBOX_METAL_MERGE_CLEARS=0` gives
/// each its own pass, as before.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_METAL_MERGE_CLEARS").ok().as_deref() != Some("0");
        if !on {
            tracing::info!("MACBOX_METAL_MERGE_CLEARS=0: each deferred clear gets a render pass of its own");
        }
        on
    })
}

/// Render passes merged clears did not open, since the last frame summary.
static SAVED: AtomicU64 = AtomicU64::new(0);

/// Notes a merged pass that took `clears` clears.
pub(crate) fn note_merged(clears: usize) {
    SAVED.fetch_add(clears.saturating_sub(1) as u64, Ordering::Relaxed);
}

/// The passes saved since the last call (the frame summary's `clear_passes_saved`).
pub(crate) fn take_saved() -> u64 {
    SAVED.swap(0, Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn color(texture: u64, size: (u32, u32), bytes: u32) -> Shape {
        Shape { mergeable: true, size, texture, depth: false, bytes }
    }

    fn depth(texture: u64, size: (u32, u32)) -> Shape {
        Shape { mergeable: true, size, texture, depth: true, bytes: 0 }
    }

    const S: (u32, u32) = (1920, 1080);

    #[test]
    fn clears_of_one_size_make_one_pass() {
        let shapes = [color(1, S, 4), color(2, S, 8), color(3, S, 4), depth(4, S)];
        assert_eq!(runs(&shapes), [4]);
    }

    #[test]
    fn a_size_change_splits() {
        let shapes = [color(1, S, 4), color(2, S, 4), color(3, (960, 540), 4), color(4, (960, 540), 4)];
        assert_eq!(runs(&shapes), [2, 2]);
    }

    #[test]
    fn layered_3d_and_multisampled_clears_stay_alone() {
        let mut alone = color(2, S, 4);
        alone.mergeable = false;
        let shapes = [color(1, S, 4), alone, color(3, S, 4), color(4, S, 4)];
        assert_eq!(runs(&shapes), [1, 1, 2]);
        assert_eq!(runs(&[alone, alone]), [1, 1]);
    }

    #[test]
    fn nine_colours_become_eight_and_one() {
        let shapes: Vec<Shape> = (0..9).map(|i| color(i, S, 1)).collect();
        assert_eq!(runs(&shapes), [8, 1]);
    }

    #[test]
    fn a_second_depth_clear_splits() {
        let shapes = [depth(1, S), color(2, S, 4), depth(3, S), color(4, S, 4)];
        assert_eq!(runs(&shapes), [2, 2]);
    }

    #[test]
    fn one_texture_twice_splits() {
        let shapes = [color(1, S, 4), color(1, S, 4)];
        assert_eq!(runs(&shapes), [1, 1]);
    }

    #[test]
    fn colour_bytes_are_capped() {
        // Two 16-byte targets fill the cap; a third starts a new pass.
        let shapes = [color(1, S, 16), color(2, S, 16), color(3, S, 16), color(4, S, 4)];
        assert_eq!(runs(&shapes), [2, 2]);
        // Depth costs no colour bytes.
        let shapes = [color(1, S, 16), color(2, S, 16), depth(3, S)];
        assert_eq!(runs(&shapes), [3]);
    }

    #[test]
    fn colour_bytes_follow_the_format() {
        assert_eq!(color_bytes(10), 1); // R8Unorm
        assert_eq!(color_bytes(25), 2); // R16Float
        assert_eq!(color_bytes(70), 4); // RGBA8Unorm
        assert_eq!(color_bytes(92), 4); // RG11B10Float
        assert_eq!(color_bytes(115), 8); // RGBA16Float
        assert_eq!(color_bytes(125), 16); // RGBA32Float
        assert_eq!(color_bytes(9999), 16);
    }

    #[test]
    fn nothing_makes_no_runs() {
        assert!(runs(&[]).is_empty());
    }
}
