//! mac (`MACBOX_HW_RAYS`): Metal acceleration structures built from the
//! console structures in title memory, and the ray data that translated
//! walks read ([`gdk_shader::rays`]).
//!
//! Not made yet: [`ready`] is false, so nothing asks for a structure and
//! every walk finds no top level and reads its nodes as before.

use std::sync::Arc;

use gdk_shader::rays::RAY_SLOTS;

use super::Stream;
use crate::descriptor::metal::Entry;

/// What the title's builder was asked for, once its dispatches are recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ask {
    /// A bottom level at `dest` of at most `triangles` triangles.
    Bottom { dest: u64, triangles: u32 },
    /// A top level at `dest` of at most `instances` instances.
    Top { dest: u64, instances: u32 },
    /// Whatever stood at `dest` is not known from here on.
    Forget { dest: u64 },
}

impl Ask {
    pub(crate) fn dest(self) -> u64 {
        match self {
            Ask::Bottom { dest, .. } | Ask::Top { dest, .. } | Ask::Forget { dest } => dest,
        }
    }
}

/// Keeps what a recorded build names alive until the queue has run it.
pub(crate) struct Lease(());

/// Whether the switch is on and the bridge made what the builds need.
pub(crate) fn ready() -> bool {
    false
}

/// The entries of `gdk_shader::rays::RAY_DATA` on, the same in every view
/// heap for the whole run.
pub(crate) fn heap_entries() -> Option<[Entry; RAY_SLOTS as usize]> {
    None
}

/// What stands at `dest`, as it was asked for (copies build it again).
pub(crate) fn known(dest: u64) -> Option<Ask> {
    let _ = dest;
    None
}

/// Records `asks` in order: the bottom levels as one batch, then each top
/// level; of several asks for one address, the last. The caller has ended
/// its pass and put a barrier before; this ends with one. `tables`: the GPU
/// addresses of a view heap twin's page table and of its entries.
pub(crate) fn record(stream: &mut Stream, keep: &mut Vec<Arc<Lease>>, tables: (u64, u64), asks: &[Ask]) {
    let _ = (stream, keep, tables, asks);
}

/// Once a frame: what is no longer used goes, and the counts are logged.
pub(crate) fn frame() {}
