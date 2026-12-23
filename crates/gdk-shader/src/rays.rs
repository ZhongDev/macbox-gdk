//! Mac: what a translation with ray queries (`emit::Options::hw_rays`) and
//! the host that builds the Metal structures agree on: descriptor heap slots
//! and the layout of the ray data, a raw buffer of the host's that the GPU
//! writes in the order of its structure builds.
//!
//! All fields are little-endian `u32`. An entry of a top level, at
//! [`AT_TOPS`]` + `[`TOP_BYTES`]` * k`:
//!
//! | Byte | Field |
//! |---|---|
//! | 0, 4 | address of its root box node, low and high dword |
//! | 8 | that root's node pointer (type 4 or 5); 0: unused or not valid |
//! | 12 | byte offset of its instance rows |
//! | 16 | how many rows |
//! | 20 | view-heap slot of its Metal structure |
//! | 24 | serial of the build (diagnosis) |
//! | 28 | 0 |
//!
//! A row, one per Metal instance:
//!
//! | Byte | Field |
//! |---|---|
//! | 0 | the instance's node pointer in the top level (type 6) |
//! | 4 | its root's node pointer in the bottom level (type 0 to 5) |
//! | 8, 12 | address of that root node, low and high dword |
//! | 16 | byte offset of the bottom level's leaf table |
//! | 20 | the instance's mask (bits 0-7) |
//! | 24 | the instance's index (diagnosis) |
//! | 28 | 0 |
//!
//! Before the entries come how many are in use ([`AT_LIMIT`]) and
//! [`MARK`]. Between them and the rows the programs keep their scores
//! ([`AT_SCORES`]) and count what became of their walks ([`AT_TALLIES`]),
//! the only things here that they write, and only where they find the mark;
//! and the host says there which programs are not to ask ([`AT_HELD`]).
//!
//! A leaf table is one dword per Metal primitive: the triangle's own node
//! pointer ([`LEAF_POINTER`]), with [`LEAF_PAIR`].

use crate::emit::NULL_BUFFER_VIEW;

#[doc(hidden)]
pub mod cases;
#[doc(hidden)]
pub mod scene;
#[doc(hidden)]
pub mod walk;

/// Metal top-level structures a view heap names.
pub const RAY_STRUCTURES: u32 = 32;
/// View-heap slots kept for them: the ray data's view, then the structures.
pub const RAY_SLOTS: u32 = 1 + RAY_STRUCTURES;
/// The slot of the raw view of the ray data (`NULL_BUFFER_VIEW - 1` is the
/// null unordered access view).
pub const RAY_DATA: u32 = NULL_BUFFER_VIEW - 1 - RAY_SLOTS;
/// The first structure's slot.
pub const RAY_FIRST: u32 = RAY_DATA + 1;
/// Top levels known at once.
pub const RAY_TOPS: u32 = 16;

/// Byte offset of the number of entries in use (the highest index plus 1).
pub const AT_LIMIT: u32 = 0;
/// Byte offset of [`MARK`], which the host writes once: programs write
/// their scores to nothing that has it not. The slot of a view heap that is
/// not given the ray data may hold any view, or none.
pub const AT_MARK: u32 = 4;
pub const MARK: u32 = 0x7261_7973;
/// Byte offset of the entries.
pub const AT_TOPS: u32 = 0x40;
pub const TOP_BYTES: u32 = 32;
/// Byte offset of the scores: [`SCORES`] dwords that programs keep for
/// themselves ([`HwRays::Auto`]), 0 at first. The host leaves them alone.
pub const AT_SCORES: u32 = 0x400;
pub const SCORES: u32 = 256;
/// Byte offset of a dword for each score that the host alone writes, for
/// programs that choose ([`HwRays::Auto`]). [`HELD`]: they read their nodes
/// in every thread group, those that keep trying too. [`TRIED`]: those that
/// keep trying ask, and no other, whatever the score; [`TRIED_MORE`]: one in
/// 8. With any of these they count nothing. 0: they do as their score says.
pub const AT_HELD: u32 = 0x800;
pub const HELD: u32 = 1;
pub const TRIED: u32 = 2;
pub const TRIED_MORE: u32 = 3;
/// Byte offset of [`TALLY`] dwords for each score, which the thread groups
/// that write the score add to and the host reads: walks that asked a query,
/// triangles they were given beside the nearest, triangles the query found
/// that they were not given, and walks that went on in software for too many
/// of those.
pub const AT_TALLIES: u32 = 0x1000;
pub const TALLY: u32 = 4;
/// Rows and leaf tables lie from here on, aligned to 256 bytes.
pub const AT_REST: u32 = 0x2000;
pub const ROW_BYTES: u32 = 32;
pub const RAY_DATA_BYTES: u32 = 128 << 20;
/// Instances of one top level.
pub const MOST_INSTANCES: u32 = 65_536;

/// The node pointer in a leaf word.
pub const LEAF_POINTER: u32 = 0x1FFF_FFFF;
/// The leaf's node holds two triangles, and a walk that is given its first
/// goes on to the second by itself.
pub const LEAF_PAIR: u32 = 1 << 31;
/// The node pointer in an instance node's root word.
pub const ROOT_POINTER: u32 = 0x3FFF_FFFF;

const _: () = {
    assert!(RAY_FIRST + RAY_STRUCTURES == NULL_BUFFER_VIEW - 1);
    assert!(AT_MARK == AT_LIMIT + 4 && AT_MARK < AT_TOPS);
    assert!(AT_TOPS + RAY_TOPS * TOP_BYTES <= AT_SCORES);
    assert!(AT_SCORES + 4 * SCORES <= AT_HELD && AT_HELD + 4 * SCORES <= AT_TALLIES);
    assert!(AT_TALLIES + 4 * TALLY * SCORES <= AT_REST);
};

/// How box tests of a walk are answered by a Metal ray query.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HwRays {
    /// Not at all: the nodes are read and tested.
    #[default]
    Off,
    /// [`First`](Self::First) in a program that mostly takes what it is
    /// given, and hardly at all in the others: each keeps a score of the
    /// triangles it is given after one it refused.
    Auto,
    /// The nearest triangle first; the others in turn once the program has
    /// refused it.
    First,
    /// Every triangle the ray meets, in the query's order.
    All,
}

/// Which score a program with this code keeps, of [`SCORES`].
pub(crate) fn score_of(code: &[u8]) -> u32 {
    let key = code.iter().fold(0x811C_9DC5u32, |k, &b| (k ^ u32::from(b)).wrapping_mul(0x0100_0193));
    (key ^ key >> 16) % SCORES
}

/// The same for the compute program of a title's container.
pub fn score_of_container(container: &[u8]) -> Option<u32> {
    let c = crate::Container::parse(container).ok()?;
    let part = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
    let native = crate::native_programs(part.data).ok()?.into_iter().find(|p| p.stage == crate::native::HwStage::Cs)?;
    Some(score_of(&native.code))
}

/// Whether a translated container's program makes a ray query: its feature
/// flags say so.
pub fn has_query(dxil: &[u8]) -> bool {
    let c = crate::Container::parse(dxil).ok();
    let features = c.as_ref().and_then(|c| c.part(crate::FourCC(*b"SFI0")));
    features.is_some_and(|p| p.data.get(2).is_some_and(|b| b & 0x10 != 0))
}
