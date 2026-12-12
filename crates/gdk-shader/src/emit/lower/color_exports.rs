//! Which colour target a pixel program's `exp mrt<n>` writes.
//!
//! The console numbers a pixel program's colour exports over the targets
//! `CB_SHADER_MASK` enables (a nibble of channels per target, not 0), in
//! order: with targets 0 and 2 enabled, `mrt0` is target 0 and `mrt1`
//! target 2 (the hardware's own rule; Mesa's radv "removes MRT holes" the
//! same way). The signature names the targets by row (`SV_Target<n>` in
//! row n), so such a program's second export has no row 1, and was dropped
//! or written to the wrong target, and target 2 was left unwritten.
//!
//! The compacted numbering is taken only where it is the one that fits:
//! every enabled target has a signature element, and the colour exports
//! are exactly `mrt0` to `mrt<k-1>` for the k enabled targets. Otherwise
//! (a strict subset of the targets exported, which fits either numbering;
//! a mask of 0, as programs without stage data have; dual-source blending,
//! two exports for one enabled target) `mrt<n>` stays row n, as every
//! program had it before.

use crate::emit::container::SigElement;
use crate::io::{Export, Target};
use crate::native::StageIo;

/// For each `mrt<n>`, the index in `outputs` of the element it writes.
pub(super) fn color_outputs(
    stage: &StageIo,
    outputs: &[SigElement],
    exports: &[Export],
) -> [Option<usize>; 8] {
    let mut direct = [None; 8];
    for (id, output) in outputs.iter().enumerate() {
        if output.kind == 16
            && let Some(row @ 0..=7) = output.row
        {
            direct[row as usize].get_or_insert(id);
        }
    }
    let StageIo::Ps { cb_shader_mask, .. } = *stage else {
        return direct;
    };
    let mut compact = [None; 8];
    let mut enabled = 0;
    for (row, id) in direct.iter().enumerate() {
        if cb_shader_mask >> (4 * row) & 0xF != 0 {
            let Some(id) = *id else {
                return direct;
            };
            compact[enabled] = Some(id);
            enabled += 1;
        }
    }
    let mut slots = 0u16;
    for export in exports {
        if let Target::Color(n @ 0..=7) = export.target {
            slots |= 1 << n;
        }
    }
    if slots == (1 << enabled) - 1 {
        compact
    } else {
        direct
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `color_outputs` of colour elements in `rows` (after a depth element,
    /// so that an element's index is not its row) and exports to `slots`.
    fn routes(rows: &[u32], cb_shader_mask: u32, slots: &[u8]) -> [Option<usize>; 8] {
        let stage = StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            cb_shader_mask,
            patches: vec![],
        };
        let output = |kind, row: Option<u32>| SigElement {
            name: String::new(),
            index: row.unwrap_or(0),
            kind,
            comp: 9,
            interp: 0,
            row,
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let outputs: Vec<_> = std::iter::once(output(17, None))
            .chain(rows.iter().map(|&row| output(16, Some(row))))
            .collect();
        let exports: Vec<_> = slots
            .iter()
            .copied()
            .map(Target::Color)
            .chain([Target::Depth, Target::Null])
            .map(|target| Export {
                site: (0, 0),
                target,
                values: [None; 4],
                compressed: false,
                done: false,
            })
            .collect();
        color_outputs(&stage, &outputs, &exports)
    }

    /// Every set of enabled targets, the signature and the exports listed
    /// from the highest down: exports `mrt0..` in order go to the enabled
    /// targets in order, and exports named by row stay there.
    #[test]
    fn compacted_and_direct_exports_for_every_set_of_targets() {
        for set in 0u16..256 {
            let rows: Vec<u32> = (0..8).rev().filter(|r| set & 1 << r != 0).collect();
            let mask = rows.iter().fold(0, |m, r| m | 0x5 << (4 * r));
            let k = rows.len();
            let compacted: Vec<u8> = (0..k as u8).rev().collect();
            let direct: Vec<u8> = rows.iter().map(|&row| row as u8).collect();
            let by_slot = routes(&rows, mask, &compacted);
            let by_row = routes(&rows, mask, &direct);
            for (n, &row) in rows.iter().rev().enumerate() {
                // Element k - n is the one in row `row` (listed from the top).
                assert_eq!(by_slot[n], Some(k - n), "compacted, set {set:#x}");
                assert_eq!(by_row[row as usize], Some(k - n), "direct, set {set:#x}");
            }
        }
    }

    /// Exports that fit either numbering keep their rows: a strict subset
    /// of the enabled targets, an enabled target the signature does not
    /// have, two exports to one enabled target (dual-source blending), and
    /// a mask of 0.
    #[test]
    fn exports_that_fit_either_numbering_keep_their_rows() {
        let rows = [0, 2, 4];
        let direct = [Some(1), None, Some(2), None, Some(3), None, None, None];
        for (mask, slots) in [
            (0xF0F0F, &[0, 2][..]),
            (0xF0F0F, &[0][..]),
            (0xF000F0F, &[0, 1, 2]),
            (0, &[0, 1, 2]),
        ] {
            assert_eq!(routes(&rows, mask, slots), direct, "{mask:#x} {slots:?}");
        }
        assert_eq!(routes(&[0, 1], 0xF, &[0, 1])[..2], [Some(1), Some(2)]);
        // Targets 0 and 1 enabled: either numbering is the same.
        assert_eq!(routes(&[0, 1], 0xFF, &[0, 1])[..2], [Some(1), Some(2)]);
    }

    /// An export repeated and an enabled target declared after a disabled
    /// one: the compacted numbering over the enabled ones.
    #[test]
    fn repeated_exports_and_declared_but_disabled_targets() {
        let map = routes(&[0, 1, 2, 3, 4], 0xF0F0F, &[2, 0, 1, 2]);
        assert_eq!(map[..3], [Some(1), Some(3), Some(5)]);
    }

    /// Not a pixel program: by row.
    #[test]
    fn other_stages_keep_their_rows() {
        let outputs: Vec<SigElement> = [0, 2]
            .iter()
            .map(|&row| SigElement {
                name: String::new(),
                index: row,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            })
            .collect();
        let map = color_outputs(&StageIo::None, &outputs, &[]);
        assert_eq!(map[..3], [Some(0), None, Some(1)]);
    }
}
