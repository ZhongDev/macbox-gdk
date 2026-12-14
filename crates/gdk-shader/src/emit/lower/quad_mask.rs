//! The console's per-quad sample mask (`OMSetSampleMaskX`, newer lists'
//! method 0x470; `emit::Options::quad_mask`, mac).
//!
//! The mask is 64 bits, 16 for each pixel of a 2x2 quad: pixel `i` is bits
//! `16 i` to `16 i + 15`, one per sample, and pixel `i` of a quad is the one
//! at `(x & 1) | (y & 1) << 1` (inferred, as the hosts that apply it infer
//! it; complementary masks stay complementary under any order that is the
//! same for every draw). The console applies it in the rasterizer. Metal has
//! no sample mask of a pipeline, let alone one per pixel of a quad, so the
//! pixel program does it: the host passes which of the four pixels keep at
//! least one sample (bit `i` for pixel `i`) in user data
//! [`super::super::USER_QUAD_MASK`], past every dword the console's program
//! has, and the program discards a pixel whose bit is clear at its entry,
//! before anything else it does. With one sample a pixel exactly that is so;
//! with more, a pixel keeps all its samples or none (approximate).
//!
//! A discarded pixel must write no depth, so such a program never gets the
//! early depth-stencil flag (`Lower::early_depth_flag` and the second rule
//! in `Lower::finish` see to it). A program that stores to memory or
//! images, or runs atomics, is refused: the console never runs a pixel its
//! mask leaves out, and a discarded lane's stores are not something to rely
//! on. The host then draws such draws whole, as without the mask.

use super::*;

impl Lower<'_> {
    /// At the entry of a pixel program translated with the quad mask: the
    /// pixel is discarded unless its bit of the host's mask word is set.
    /// Declares the position input when the console's signature lacks it.
    pub(super) fn kill_by_quad_mask(&mut self) -> Result<(), Why> {
        if self.writes_uavs {
            return Err("a quad mask over a pixel program that stores");
        }
        let id = match self.s.inputs.iter().position(|e| e.kind == 3) {
            Some(id) => id,
            None => {
                let row = self.s.inputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
                self.s.inputs.push(SigElement {
                    name: "SV_Position".into(),
                    index: 0,
                    kind: 3,
                    comp: 9,
                    interp: 4,
                    row: Some(row),
                    col: 0,
                    cols: 4,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        let entry = self.s.entry;
        let one = self.s.m.i32(1);
        let mut parity = [None; 2];
        for (col, p) in parity.iter_mut().enumerate() {
            self.s.inputs[id].usage |= 1 << col;
            let args = [self.s.m.i32(id as u32), self.s.m.i32(0), self.s.m.i8(col as u8), self.s.m.undef(self.s.t.i32)];
            let f = self.s.op(entry, "loadInput.f32", Attr::ReadNone, self.s.t.f32, 4, &args);
            let i = self.s.m.cast(entry, Cast::FpToUi, f, self.s.t.i32);
            *p = Some(self.s.m.bin(entry, Bin::And, i, one));
        }
        let [Some(x), Some(y)] = parity else { unreachable!("two coordinates") };
        let y2 = self.s.m.bin(entry, Bin::Shl, y, one);
        let pixel = self.s.m.bin(entry, Bin::Or, x, y2);
        // Past every user-data dword the console's program has, and the
        // host's other words there (thread counts 0-2, frame time 3).
        let free = self.x.native.layout.iter().map(|rp| u32::from(rp.user_data) + rp.sgprs).max().unwrap_or(0);
        let word = self.user_at(UserData {
            index: free + 4,
            slot: 0,
            root: RootType::Other(super::super::USER_QUAD_MASK),
            dword: 0,
        });
        let bit = self.s.m.bin(entry, Bin::LShr, word, pixel);
        let bit = self.s.m.bin(entry, Bin::And, bit, one);
        let zero = self.s.m.i32(0);
        let kill = self.s.m.cmp(entry, pred::EQ, bit, zero);
        self.s.op(entry, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
        self.has_discard = true;
        Ok(())
    }
}
