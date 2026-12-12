//! mac: which levels two textures over the same memory share
//! (`MACBOX_METAL_COPY_TWINS`).
//!
//! The title can read one memory as textures Metal keeps apart: in two block
//! formats it makes no views between (BC3 and BC7), or with another level
//! count (its memory key differs). Each is a Private Metal texture of its
//! own, so a GPU copy into one does not reach the other, which keeps what
//! title memory held. The Metal backend copies what a copy wrote into such
//! twins (`list::metal`), and starts a twin made later from one the GPU
//! wrote (`metal::texture`), level by level where the console puts the
//! level at the same bytes.
//!
//! The console's layout decides that, not the level count alone: a texture
//! of one level puts it at offset 0, while a chain puts its tail block or
//! its smallest levels first, and where the tail starts depends on the whole
//! count. So a level is shared only where both layouts have the same mode,
//! element, block, slice size and record for it.

use gdk_formats::texture::Layout;

/// Whether level `level` of a texture laid out as `a` is at the same bytes,
/// in the same arrangement, as level `level` of one laid out as `b`, both at
/// one address. Pipe and bank XOR modes are refused: their addresses also
/// depend on each resource's own XOR value.
pub(crate) fn same_level(a: &Layout, b: &Layout, level: u32) -> bool {
    let (da, db) = (&a.desc, &b.desc);
    let (Some(ma), Some(mb)) = (a.mips.get(level as usize), b.mips.get(level as usize)) else {
        return false;
    };
    da.swizzle == db.swizzle
        && !da.swizzle.xor()
        && da.dimension == db.dimension
        && (da.width, da.height, da.depth, da.samples)
            == (db.width, db.height, db.depth, db.samples)
        && (da.element_bytes, da.block) == (db.element_bytes, db.block)
        && a.block == b.block
        && a.thick == b.thick
        && a.slices == b.slices
        && (a.slices <= 1 || a.slice_size == b.slice_size)
        && ma == mb
}

/// The levels of `a` that `b` shares ([`same_level`]).
pub(crate) fn shared_levels(a: &Layout, b: &Layout) -> Vec<u32> {
    (0..a.mips.len().min(b.mips.len()) as u32)
        .filter(|&level| same_level(a, b, level))
        .collect()
}

/// `MACBOX_METAL_COPY_TWINS`: on unless `0`.
pub(crate) fn parse(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Whether copies reach twins ([`parse`]), read once.
#[cfg(windows)]
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("MACBOX_METAL_COPY_TWINS").ok().as_deref()))
}

#[cfg(all(test, windows))]
thread_local! {
    /// Tests: this thread's setting, in place of the switch.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdk_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    const BC1: u32 = 71;
    const BC3: u32 = 77;
    const BC7: u32 = 98;

    fn layout(
        dimension: Dimension,
        size: u32,
        depth: u32,
        mips: u32,
        format: u32,
        swizzle: Swizzle,
    ) -> Layout {
        let desc = TextureDesc {
            dimension,
            width: size,
            height: size,
            depth_or_array: depth,
            mips,
            format,
            samples: 1,
            swizzle,
        };
        Texture::new(&desc).expect("a layout").planes[0]
            .layout
            .clone()
    }

    fn flat(mips: u32, format: u32, swizzle: Swizzle) -> Layout {
        layout(Dimension::Tex2d, 1024, 1, mips, format, swizzle)
    }

    /// 1024 x 1024 in a 64 KiB mode: the tail starts at the same level for
    /// 11 and 9 levels, so levels 0-8 are at the same bytes, whichever of
    /// the two block formats of 16 bytes reads them.
    #[test]
    fn eleven_and_nine_levels_share_the_first_nine() {
        let (a, b) = (
            flat(11, BC3, Swizzle::SW_64KB_S),
            flat(9, BC7, Swizzle::SW_64KB_S),
        );
        assert_eq!(a.first_tail_mip, b.first_tail_mip);
        assert_eq!(shared_levels(&a, &b), (0..9).collect::<Vec<_>>());
        assert_eq!(shared_levels(&b, &a), (0..9).collect::<Vec<_>>());
    }

    /// One level is at offset 0; in a chain of two the smaller level comes
    /// first, so level 0 is elsewhere.
    #[test]
    fn one_level_and_two_do_not_share_level_0() {
        for swizzle in [Swizzle::SW_64KB_S, Swizzle::SW_4KB_S, Swizzle::LINEAR] {
            for size in [64, 256, 1024] {
                let one = layout(Dimension::Tex2d, size, 1, 1, BC7, swizzle);
                let two = layout(Dimension::Tex2d, size, 1, 2, BC7, swizzle);
                assert!(!same_level(&one, &two, 0), "{swizzle:?} {size}");
                assert!(shared_levels(&one, &two).is_empty(), "{swizzle:?} {size}");
            }
        }
    }

    #[test]
    fn other_modes_elements_dimensions_and_slices_do_not_match() {
        let base = flat(11, BC3, Swizzle::SW_64KB_S);
        assert!(same_level(&base, &base.clone(), 0));
        assert!(
            shared_levels(&base, &flat(11, BC3, Swizzle::SW_4KB_S)).is_empty(),
            "another mode"
        );
        assert!(
            shared_levels(&base, &flat(11, BC1, Swizzle::SW_64KB_S)).is_empty(),
            "8-byte blocks"
        );
        let thin = layout(Dimension::Tex2d, 64, 1, 1, BC3, Swizzle::SW_64KB_S);
        let deep = layout(Dimension::Tex3d, 64, 1, 1, BC3, Swizzle::SW_64KB_S);
        assert!(shared_levels(&thin, &deep).is_empty(), "2D and 3D");
        let four = layout(Dimension::Tex2d, 1024, 4, 11, BC3, Swizzle::SW_64KB_S);
        let six = layout(Dimension::Tex2d, 1024, 6, 11, BC3, Swizzle::SW_64KB_S);
        assert!(shared_levels(&four, &six).is_empty(), "other layer counts");
        let x = flat(11, BC3, Swizzle::SW_64KB_S_X);
        assert!(shared_levels(&x, &x.clone()).is_empty(), "XOR modes");
    }

    #[test]
    fn the_switch_is_on_unless_0() {
        assert!(parse(None));
        assert!(parse(Some("1")));
        assert!(!parse(Some(" 0 ")));
    }
}
