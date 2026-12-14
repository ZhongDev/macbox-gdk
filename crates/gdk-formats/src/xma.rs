//! XMA2, the console's hardware audio codec: mono or stereo WMA Pro frames of
//! 512 samples per channel, packed into 2048-byte packets.
//!
//! A packet starts with a 32-bit header (MSB first): the number of frames
//! that begin in it (6 bits), the number of bits that finish the previous
//! frame before the first new one (15), metadata (3) and how many packets of
//! other streams follow before this stream's next packet (8). Every frame
//! starts with its length in bits (15) and ends with a "more frames" bit.
//!
//! The frame decoder follows FFmpeg's `wmaprodec.c` (LGPL-2.1-or-later, used
//! under GPL-3.0-or-later) restricted to what XMA needs: at most two
//! channels, four subframe sizes (512 down to 128), no LFE channel.
//!
//! FFmpeg copyright (c) 2007 Baptiste Coudurier, Benjamin Larsson, Ulion.
//! Copyright (c) 2008 - 2011 Sascha Sommer, Benjamin Larsson.

mod tables;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use tables::*;

pub const PACKET_BYTES: usize = 2048;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const HEADER_BITS: usize = 32;
/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
const LENGTH_BITS: u32 = 15;
/// 512 >> 2: the smallest subframe.
const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
const BLOCK_SIZES: usize = 3;
const MAX_BANDS: usize = 29;
const MAX_SUBFRAMES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "XMA: {}", self.0)
    }
}

impl std::error::Error for Error {}

// Packets.

/// A packet's header fields.
#[derive(Debug, Clone, Copy)]
pub struct Packet {
    pub frames: u32,
    pub first_frame_bit: u32,
    pub skip: u32,
}

pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let b = data.get(start..)?.get(..4)?;
    let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Packet {
        frames: h >> 26,
        first_frame_bit: (h >> 11) & 0x7fff,
        skip: h & 0xff,
    })
}

/// Bit offset of the first frame of `data`, a buffer of packets of one
/// stream: in the first packet with a frame start, following each packet's
/// skip over other streams' packets from packet 0. A packet that starts no
/// frame (its bits all finish a frame begun before) is passed over; `None`
/// if no packet in the data starts one.
pub fn first_frame(data: &[u8]) -> Option<usize> {
    let mut index = 0usize;
    loop {
        let header = packet(data, index)?;
        if header.frames > 0 {
            let at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
            return (at / 8 < data.len()).then_some(at);
        }
        index = index.checked_add(1 + header.skip as usize)?;
    }
}

/// mac (the audio layer's `MACBOX_XMA_FIRST_FRAME`): finding the frame
/// after another, a length field of all ones (the end of a packet's frames)
/// among the frames before it ends the walk, as [`read_frame`] refuses it.
/// On unless turned off.
static END_MARK_ENDS_WALK: AtomicBool = AtomicBool::new(true);

/// Whether a walk over a packet's frames stops at an all-ones length
/// (`on`), or steps over it as before.
pub fn set_end_mark_ends_walk(on: bool) {
    END_MARK_ENDS_WALK.store(on, Relaxed);
}

/// One frame's bits gathered out of its packets.
#[derive(Debug, Clone)]
pub struct Frame {
    /// The frame from its length field on, MSB first.
    pub data: Vec<u8>,
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Bit positions in a buffer of packets, skipping each packet's header and
/// the packets of other streams.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            // Leaving a packet: jump over the other streams' packets.
            let previous = self.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(self.data, previous - 1)?.skip as usize;
                self.pos = (previous + skip) * PACKET_BITS;
            }
            self.pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    fn bits(&mut self, n: u32) -> Option<u32> {
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }

    /// A payload byte, MSB first. At a packet edge the individual bits
    /// may be separated by a header and other streams' packets.
    fn byte(&mut self) -> Option<u8> {
        let in_packet = self.pos % PACKET_BITS;
        if in_packet == 0 || in_packet > PACKET_BITS - 8 {
            return self.bits(8).map(|v| v as u8);
        }
        let at = self.pos / 8;
        let shift = self.pos % 8;
        let first = *self.data.get(at)?;
        let byte = if shift == 0 {
            first
        } else {
            (first << shift) | (self.data.get(at + 1)? >> (8 - shift))
        };
        self.pos += 8;
        Some(byte)
    }
}

/// Reads the frame starting at bit `start` (a frame start inside a packet's
/// payload) of `data`, a buffer of whole packets of one stream.
pub fn read_frame(data: &[u8], start: usize) -> Option<Frame> {
    let mut out = Vec::new();
    let meta = read_frame_into(data, start, &mut out)?;
    Some(Frame {
        data: out,
        bits: meta.bits,
        start: meta.start,
        next: meta.next,
    })
}

/// What [`read_frame_into`] found besides the frame's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameMeta {
    pub bits: usize,
    pub start: usize,
    pub next: Option<usize>,
}

/// [`read_frame`] into a buffer the caller keeps, which is cleared first:
/// a decoder reading frame after frame allocates nothing once the buffer
/// has grown to the largest frame. On `None` the buffer's contents are
/// unspecified.
pub fn read_frame_into(data: &[u8], start: usize, out: &mut Vec<u8>) -> Option<FrameMeta> {
    out.clear();
    let mut cursor = Cursor { data, pos: start };
    let bits = cursor.bits(LENGTH_BITS)? as usize;
    if bits <= LENGTH_BITS as usize || bits == 0x7fff {
        return None;
    }
    out.reserve(bits.div_ceil(8));
    let mut cursor = Cursor { data, pos: start };
    for _ in 0..bits / 8 {
        out.push(cursor.byte()?);
    }
    let tail = (bits % 8) as u32;
    if tail != 0 {
        out.push((cursor.bits(tail)? << (8 - tail)) as u8);
    }
    let end = cursor.pos;
    let next = next_frame(data, start, end);
    Some(FrameMeta { bits, start, next })
}

/// Where the frame after the one at `start`..`end` begins: right after it,
/// unless it was the last frame to begin in its packet and the rest of that
/// packet is padding.
fn next_frame(data: &[u8], start: usize, end: usize) -> Option<usize> {
    let index = start / PACKET_BITS;
    let header = packet(data, index)?;
    let mut at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    let mut number = 0;
    while at < start {
        let mut cursor = Cursor { data, pos: at };
        let bits = cursor.bits(LENGTH_BITS)? as usize;
        // The same rule as `read_frame`: a length that does not cover its own
        // field is not a frame, and all ones end the packet's frames. A zero
        // length would never move `at`, so a damaged packet would loop here
        // for good.
        if bits <= LENGTH_BITS as usize || (bits == 0x7fff && END_MARK_ENDS_WALK.load(Relaxed)) {
            return None;
        }
        at += bits;
        number += 1;
    }
    let last = number + 1 >= header.frames;
    let mut end = end;
    // A frame that ends in a packet where no frame begins (the tail of a frame
    // that crossed packets, then padding) is the last one before the next
    // packet that has frames.
    let ends_in_packet_without_frames =
        end / PACKET_BITS != index && !end.is_multiple_of(PACKET_BITS) && packet(data, end / PACKET_BITS)?.frames == 0;
    if end.is_multiple_of(PACKET_BITS) || (last && end / PACKET_BITS == index) || ends_in_packet_without_frames {
        // The next frame begins in the next packet of this stream that has one;
        // a packet with none (a frame spans all of it) holds no start.
        let mut next = (end - 1) / PACKET_BITS + 1 + packet(data, (end - 1) / PACKET_BITS)?.skip as usize;
        let mut header = packet(data, next)?;
        while header.frames == 0 {
            next += 1 + header.skip as usize;
            header = packet(data, next)?;
        }
        end = next * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    }
    (end / 8 < data.len()).then_some(end)
}

// Bitstream reading inside a frame.

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl Bits<'_> {
    /// The 32 bits at `pos`, MSB first; past the data there are zeros.
    fn peek32(&self) -> u32 {
        let byte = self.pos / 8;
        let shift = self.pos % 8;
        match self
            .data
            .get(byte..)
            .and_then(|data| data.first_chunk::<8>())
        {
            // One load; the bytes past the word are shifted out.
            Some(bytes) => (u64::from_be_bytes(*bytes) << shift >> 32) as u32,
            None => self.peek32_by_bytes(),
        }
    }

    /// The same, a byte at a time: for the last seven bytes of the data.
    fn peek32_by_bytes(&self) -> u32 {
        let mut v = 0u64;
        let byte = self.pos / 8;
        for i in 0..5 {
            v = v << 8 | *self.data.get(byte + i).unwrap_or(&0) as u64;
        }
        (v << (24 + self.pos % 8) >> 32) as u32
    }

    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.pos += n as usize;
        v
    }

    fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    fn signed(&mut self, n: u32) -> i32 {
        ((self.read(n) << (32 - n)) as i32) >> (32 - n)
    }

    fn consumed(&self) -> usize {
        self.pos
    }

    fn overread(&self) -> bool {
        self.pos > self.end
    }
}

/// One entry of a [`Vlc`]'s lookup table.
#[derive(Clone, Copy)]
struct Entry {
    /// A code's symbol (stored as `i32 as u32`), or the index of the first
    /// entry of a sub-table.
    value: u32,
    /// A code's length, 0 where the primary table holds a sub-table. Every
    /// table here is complete (the `tables` tests check it), so no other
    /// entry is 0.
    len: u8,
    /// A sub-table's width in bits, 0 for a code.
    bits: u8,
}

impl Entry {
    const EMPTY: Entry = Entry {
        value: 0,
        len: 0,
        bits: 0,
    };
}

/// A prefix code built like FFmpeg's `ff_vlc_init_from_lengths`: codes are
/// handed out in table order, each the next free one of its length. Decoding
/// is a lookup: the top `bits` bits of the stream index the primary table,
/// whose entry is the code when that is at most `bits` bits long, and
/// otherwise the root of a sub-table that the next bits index.
struct Vlc {
    /// The 2^`bits` entries of the primary table, then each sub-table.
    table: Vec<Entry>,
    /// The primary table's width in bits.
    bits: u32,
    /// Left-aligned code, length, symbol; sorted by code. What the table is
    /// built from, kept for the tests.
    #[cfg(test)]
    codes: Vec<(u32, u8, i32)>,
}

impl Vlc {
    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Vlc {
        let mut code = 0u64;
        let mut codes = Vec::new();
        for (symbol, len) in entries {
            codes.push((code as u32, len, symbol));
            code += 1 << (32 - len);
        }
        let longest = u32::from(codes.iter().map(|c| c.1).max().unwrap_or(1));
        // The width with the fewest entries, the primary table counted
        // twice: every symbol reads it.
        let bits = (1..=longest)
            .min_by_key(|&bits| entry_count(&codes, bits) + (1usize << bits))
            .unwrap_or(1);
        Vlc {
            table: lookup_table(&codes, bits),
            bits,
            #[cfg(test)]
            codes,
        }
    }

    fn read(&self, bits: &mut Bits) -> i32 {
        let v = bits.peek32();
        let mut e = self.table[(v >> (32 - self.bits)) as usize];
        if e.len == 0 && e.bits > 0 {
            let shift = 32 - self.bits - u32::from(e.bits);
            let index = (v >> shift) & ((1 << e.bits) - 1);
            e = self.table[e.value as usize + index as usize];
        }
        if e.len == 0 {
            // No code (a table that is not complete): an overread, so the
            // frame's loops cannot go on without moving.
            bits.pos = bits.end.saturating_add(1);
            return 0;
        }
        bits.pos += usize::from(e.len);
        e.value as i32
    }
}

/// The primary table indexes (of 2^`bits`) whose codes are longer than
/// `bits` bits, each with the longest code it holds: they get a sub-table.
/// The codes of one primary index are consecutive, the codes being sorted.
fn sub_tables(codes: &[(u32, u8, i32)], bits: u32) -> Vec<(usize, u8)> {
    let mut roots: Vec<(usize, u8)> = Vec::new();
    for &(code, len, _) in codes {
        if u32::from(len) <= bits {
            continue;
        }
        let index = (code >> (32 - bits)) as usize;
        match roots.last_mut() {
            Some(root) if root.0 == index => root.1 = root.1.max(len),
            _ => roots.push((index, len)),
        }
    }
    roots
}

/// The entries of the table [`lookup_table`] builds with a primary table of
/// 2^`bits` entries.
fn entry_count(codes: &[(u32, u8, i32)], bits: u32) -> usize {
    (1usize << bits)
        + sub_tables(codes, bits)
            .iter()
            .map(|&(_, longest)| 1usize << (u32::from(longest) - bits))
            .sum::<usize>()
}

/// The lookup table for `codes` (sorted, left-aligned): the 2^`bits` entries
/// of the primary table, indexed by the top `bits` bits of the stream, then
/// each sub-table after it. Every entry holds the code that the 32 bits
/// ahead starting with its range fall in: what a binary search over `codes`
/// by the 32 bits ahead returns.
fn lookup_table(codes: &[(u32, u8, i32)], bits: u32) -> Vec<Entry> {
    // The index of the last code that is at most `v`.
    let answer = |v: u64| codes.partition_point(|c| u64::from(c.0) <= v) - 1;
    let entry = |i: usize| Entry {
        value: codes[i].2 as u32,
        len: codes[i].1,
        bits: 0,
    };
    let mut table = vec![Entry::EMPTY; 1usize << bits];
    let width = 32 - bits;
    let mut roots = sub_tables(codes, bits).into_iter().peekable();
    for index in 0..1usize << bits {
        let start = (index as u64) << width;
        // The range of the top `bits` bits: one code's, or a sub-table's.
        let sub_width = match roots.peek().copied() {
            Some((root, longest)) if root == index => {
                roots.next();
                u32::from(longest) - bits
            }
            _ => {
                debug_assert_eq!(answer(start), answer(start + (1u64 << width) - 1));
                table[index] = entry(answer(start));
                continue;
            }
        };
        let at = table.len();
        let base = u32::try_from(at).expect("sub-table index overflows u32");
        table[index] = Entry {
            value: base,
            len: 0,
            bits: sub_width as u8,
        };
        table.resize(at + (1usize << sub_width), Entry::EMPTY);
        for sub in 0..1usize << sub_width {
            table[at + sub] = entry(answer(start + ((sub as u64) << (width - sub_width))));
        }
    }
    table
}

struct Codes {
    scale: Vlc,
    scale_rl: Vlc,
    coef: [Vlc; 2],
    vec4: Vlc,
    vec2: Vlc,
    vec1: Vlc,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        let pairs = |t: &'static [(u16, u8)], offset: i32| {
            Vlc::new(t.iter().map(move |&(s, l)| (s as i32 + offset, l)))
        };
        Codes {
            scale: pairs(&SCALE, -60),
            scale_rl: pairs(&SCALE_RL, 0),
            coef: [
                Vlc::new(
                    COEF0_SYMS
                        .iter()
                        .zip(COEF0_LENS)
                        .map(|(&s, l)| (s as i32, l)),
                ),
                pairs(&COEF1, 0),
            ],
            vec4: Vlc::new(
                VEC4_SYMS
                    .iter()
                    .zip(VEC4_LENS)
                    .map(|(&s, l)| (s as i32 - 1, l)),
            ),
            vec2: pairs(&VEC2, -1),
            vec1: pairs(&VEC1, 0),
        }
    })
}

/// `ff_wma_get_large_val`.
fn large_value(bits: &mut Bits) -> u32 {
    let mut n = 8;
    if bits.bit() {
        n += 8;
        if bits.bit() {
            n += 8;
            if bits.bit() {
                n += 7;
            }
        }
    }
    bits.read(n)
}

// The inverse transform.

/// Half-length inverse MDCT as FFmpeg defines it (`av_tx` MDCT, inverse):
/// `n` coefficients to the middle `n` samples of the 2n-sample window,
/// negated and scaled by `scale`. Computed as a DCT-IV through an
/// n/2-point complex FFT.
///
/// The rotations come from [`Rotations`], built once per subframe size, so
/// a subframe costs no sines or cosines and no allocation.
fn imdct_half(input: &[f32], out: &mut [f32], scale: f32) {
    let n = input.len();
    let m = n / 2;
    let built;
    let rotations = match rotations().get(n.max(1).ilog2().wrapping_sub(7) as usize) {
        Some(r) if r.pre_re.len() == m => r,
        _ => {
            built = Rotations::new(n);
            &built
        }
    };
    let mut stack = [0f64; FRAME_SAMPLES];
    let mut heap = Vec::new();
    let (re, im) = if m <= stack.len() / 2 {
        stack.split_at_mut(m)
    } else {
        heap.resize(2 * m, 0f64);
        heap.split_at_mut(m)
    };
    let im = &mut im[..m];
    // Pre-rotation, each point stored at its bit-reversed place, which is
    // where the FFT's input permutation would move it.
    let pre = rotations
        .pre_re
        .iter()
        .zip(&rotations.pre_im)
        .zip(&rotations.reversed);
    for (k, ((&c, &s), &to)) in pre.enumerate() {
        let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
        re[to as usize] = a * c - b * s;
        im[to as usize] = a * s + b * c;
    }
    rotations.butterflies(re, im);
    let post = rotations.post_re.iter().zip(&rotations.post_im);
    for (k, ((&re, &im), (&c, &s))) in re.iter().zip(im.iter()).zip(post).enumerate() {
        let (wr, wi) = (re * c - im * s, re * s + im * c);
        // DCT-IV: c[2k] = Re, c[n-1-2k] = -Im; output j is c[n-1-j].
        out[n - 1 - 2 * k] = (wr as f32) * scale;
        out[2 * k] = -(wi as f32) * scale;
    }
}

/// Everything [`imdct_half`] needs for one size `n` that does not depend on
/// the coefficients: the pre-rotation `exp(-iπk/n)` and post-rotation
/// `exp(-iπ(4k+1)/4n)` of each of the n/2 FFT points, the FFT's bit-reversed
/// order and its butterfly rotations. Each value is computed with the same
/// expression (for the butterflies the same running product) the transform
/// used to work out on every call, so it gives the same bits.
struct Rotations {
    pre_re: Vec<f64>,
    pre_im: Vec<f64>,
    post_re: Vec<f64>,
    post_im: Vec<f64>,
    /// Where the bit-reversal permutation puts each point.
    reversed: Vec<u16>,
    /// The butterfly rotations of every stage, the stage of length `len`
    /// starting at `len / 2 - 1`.
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
}

impl Rotations {
    fn new(n: usize) -> Rotations {
        let m = n / 2;
        let (pre_re, pre_im) = (0..m)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (c, s)
            })
            .unzip();
        let (post_re, post_im) = (0..m)
            .map(|k| {
                let (s, c) =
                    (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
                (c, s)
            })
            .unzip();
        // The swaps of the in-place bit-reversal, applied to the identity.
        let mut reversed: Vec<u16> = (0..m as u16).collect();
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                reversed.swap(i, j);
            }
        }
        let mut twiddle_re = Vec::with_capacity(m.saturating_sub(1));
        let mut twiddle_im = Vec::with_capacity(m.saturating_sub(1));
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for _ in 0..len / 2 {
                twiddle_re.push(cr);
                twiddle_im.push(ci);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
        Rotations {
            pre_re,
            pre_im,
            post_re,
            post_im,
            reversed,
            twiddle_re,
            twiddle_im,
        }
    }

    /// The butterfly stages of an in-place radix-2 forward DFT
    /// (`exp(-2πi nk/N)`) on points already in bit-reversed order.
    fn butterflies(&self, re: &mut [f64], im: &mut [f64]) {
        let m = re.len().min(im.len());
        let mut len = 2;
        while len <= m {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            let blocks = re[..m]
                .chunks_exact_mut(len)
                .zip(im[..m].chunks_exact_mut(len));
            for (re, im) in blocks {
                let (are, bre) = re.split_at_mut(half);
                let (aim, bim) = im.split_at_mut(half);
                butterfly_block(are, aim, bre, bim, wr, wi);
            }
            len <<= 1;
        }
    }
}

/// One block of butterflies: `a + w·b` into `a`, `a − w·b` into `b`.
#[inline(always)]
fn butterfly_block(
    are: &mut [f64],
    aim: &mut [f64],
    bre: &mut [f64],
    bim: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let lanes = are
        .iter_mut()
        .zip(aim)
        .zip(bre.iter_mut().zip(bim))
        .zip(wr.iter().zip(wi));
    for (((ar, ai), (br, bi)), (&cr, &ci)) in lanes {
        let (tr, ti) = (*br * cr - *bi * ci, *br * ci + *bi * cr);
        (*br, *bi) = (*ar - tr, *ai - ti);
        (*ar, *ai) = (*ar + tr, *ai + ti);
    }
}

/// [`Rotations`] for subframes of 128, 256 and 512 samples.
fn rotations() -> &'static [Rotations; 3] {
    static ROTATIONS: OnceLock<[Rotations; 3]> = OnceLock::new();
    ROTATIONS.get_or_init(|| {
        [
            Rotations::new(128),
            Rotations::new(256),
            Rotations::new(512),
        ]
    })
}

/// `ff_sine_windows`: the rising half of a sine window of length `n`.
fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)
        .collect()
}

// The frame decoder.

#[derive(Clone)]
struct Channel {
    prev_block_len: usize,
    transmit_coefs: bool,
    num_subframes: usize,
    subframe_len: [usize; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: usize,
    quant_step: i32,
    reuse_sf: bool,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    /// Which of the two saved sets is in use for this subframe.
    scale_factors: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
    coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl Channel {
    fn new() -> Self {
        Channel {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }
}

/// The scale factor band layout of a sample rate, which every decoder of
/// that rate shares.
struct ScaleFactorBands {
    num_sfb: [usize; BLOCK_SIZES],
    sfb_offsets: [[usize; MAX_BANDS + 1]; BLOCK_SIZES],
    sf_offsets: [[[usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
}

impl ScaleFactorBands {
    const fn new(rate: usize) -> ScaleFactorBands {
        let mut sfb_offsets = [[0usize; MAX_BANDS + 1]; BLOCK_SIZES];
        let mut num_sfb = [0usize; BLOCK_SIZES];
        let mut i = 0;
        while i < BLOCK_SIZES {
            let subframe_len = FRAME_SAMPLES >> i;
            let offsets = &mut sfb_offsets[i];
            let mut band = 1;
            let mut f = 0;
            while f < CRITICAL_FREQ.len() && f < MAX_BANDS - 1 {
                let freq = CRITICAL_FREQ[f];
                f += 1;
                if offsets[band - 1] >= subframe_len {
                    break;
                }
                let offset = ((subframe_len * 2 * freq as usize) / rate + 2) & !3;
                if offset > offsets[band - 1] {
                    offsets[band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
            }
            offsets[band - 1] = subframe_len;
            num_sfb[i] = band - 1;
            i += 1;
        }
        let mut sf_offsets = [[[0usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES];
        i = 0;
        while i < BLOCK_SIZES {
            let mut b = 0;
            while b < num_sfb[i] {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                let mut x = 0;
                while x < BLOCK_SIZES {
                    let mut v = 0;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v;
                    x += 1;
                }
                b += 1;
            }
            i += 1;
        }
        ScaleFactorBands {
            num_sfb,
            sfb_offsets,
            sf_offsets,
        }
    }
}

/// The layouts of the four rates XMA has, worked out at compile time.
static SCALE_FACTOR_BANDS: [ScaleFactorBands; 4] = [
    ScaleFactorBands::new(24_000),
    ScaleFactorBands::new(32_000),
    ScaleFactorBands::new(44_100),
    ScaleFactorBands::new(48_000),
];

/// The dequantisation gains `10^(exp / 20)` for the exponents a stream
/// normally gives, `QUANT_MIN` on: the same `powf`, once.
const QUANT_MIN: i32 = -64;
const QUANT_LEN: usize = 320;

fn quant_table() -> &'static [f32; QUANT_LEN] {
    static QUANT: OnceLock<[f32; QUANT_LEN]> = OnceLock::new();
    QUANT.get_or_init(|| std::array::from_fn(|i| 10f32.powf((i as i32 + QUANT_MIN) as f32 / 20.0)))
}

/// `10^(exp / 20)`, from the table where it has the exponent.
fn quant(table: &[f32; QUANT_LEN], exp: i32) -> f32 {
    match usize::try_from(exp.wrapping_sub(QUANT_MIN)) {
        Ok(i) if i < QUANT_LEN => table[i],
        _ => 10f32.powf(exp as f32 / 20.0),
    }
}

/// Decodes the frames of one mono or stereo stream.
#[derive(Clone)]
pub struct Decoder {
    channels: usize,
    bands: &'static ScaleFactorBands,
    ch: [Channel; 2],
    // Per subframe.
    subframe_len: usize,
    channels_for_cur_subframe: usize,
    channel_indexes: [usize; 2],
    num_bands: usize,
    table_idx: usize,
    esc_len: u32,
    transmit_num_vec_coeffs: bool,
    transform: bool,
    transform_band: [bool; MAX_BANDS],
    parsed_all_subframes: bool,
}

/// What the decoder needs from the stream format: the channel count and
/// the sample rate, which sets the scale factor band layout.
impl Decoder {
    pub fn new(channels: usize, sample_rate: u32) -> Decoder {
        let channels = channels.clamp(1, 2);
        let rate = match sample_rate {
            r if r > 44_100 => 3,
            r if r > 32_000 => 2,
            r if r > 24_000 => 1,
            _ => 0,
        };
        Decoder {
            channels,
            bands: &SCALE_FACTOR_BANDS[rate],
            ch: [Channel::new(), Channel::new()],
            subframe_len: FRAME_SAMPLES,
            channels_for_cur_subframe: 0,
            channel_indexes: [0, 1],
            num_bands: 0,
            table_idx: 0,
            esc_len: 0,
            transmit_num_vec_coeffs: false,
            transform: false,
            transform_band: [false; MAX_BANDS],
            parsed_all_subframes: false,
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forgets the overlap with earlier frames (a new stream or a seek).
    pub fn reset(&mut self) {
        self.ch = [Channel::new(), Channel::new()];
    }

    /// Decodes one frame (`frame.data`, `frame.bits`) and appends
    /// `FRAME_SAMPLES` interleaved samples per channel to `out`.
    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), Error> {
        let mut b = Bits {
            data,
            pos: 0,
            // Past the data there are only zeros to read. A count beyond it
            // would never let a stereo tile header overread, and its loop
            // takes no subframe on zero bits, so it would spin for good.
            end: bits.min(data.len().saturating_mul(8)),
        };
        let len = b.read(LENGTH_BITS) as usize;
        let result = self.frame(&mut b, len);
        if result.is_err() {
            // Whatever the frame held is lost; keep the stream's timing.
            for c in 0..self.channels {
                self.ch[c].out = [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2];
            }
        }
        for i in 0..FRAME_SAMPLES {
            for c in 0..self.channels {
                out.push(to_i16(self.ch[c].out[i]));
            }
        }
        for c in 0..self.channels {
            self.ch[c].out.copy_within(FRAME_SAMPLES.., 0);
        }
        result
    }

    /// The overlap left after the last frame, then silence: half a frame of
    /// samples per channel.
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        for i in 0..FRAME_SAMPLES / 2 {
            for c in 0..self.channels {
                out.push(to_i16(self.ch[c].out[i]));
            }
        }
        self.reset();
    }

    fn frame(&mut self, b: &mut Bits, len: usize) -> Result<(), Error> {
        self.tile_header(b)?;
        // Post-processing transform.
        if self.channels > 1 && b.bit() && b.bit() {
            b.read((self.channels * self.channels * 4) as u32);
        }
        // Dynamic range compression gain, unused.
        b.read(8);
        if b.bit() {
            // Trim at start and end, which only WMA Pro files apply.
            if b.bit() {
                b.read((FRAME_SAMPLES * 2).ilog2());
            }
            if b.bit() {
                b.read((FRAME_SAMPLES * 2).ilog2());
            }
        }
        self.parsed_all_subframes = false;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            ch.decoded_samples = 0;
            ch.cur_subframe = 0;
            ch.reuse_sf = false;
        }
        while !self.parsed_all_subframes {
            self.subframe(b)?;
        }
        // FFmpeg flags `len != consumed + 2` but keeps the samples; so do we.
        if b.overread() || b.consumed() > len {
            return Err(Error("frame overread"));
        }
        Ok(())
    }

    fn subframe_length(&self, b: &mut Bits, offset: usize) -> Result<usize, Error> {
        if offset == FRAME_SAMPLES - MIN_SUBFRAME {
            return Ok(MIN_SUBFRAME);
        }
        // Four subframe sizes: a 1-bit "not maximal", then 1 bit of shift.
        let shift = if b.bit() { 1 + b.read(1) } else { 0 };
        let len = FRAME_SAMPLES >> shift;
        if len < MIN_SUBFRAME {
            return Err(Error("subframe length"));
        }
        Ok(len)
    }

    fn tile_header(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut num_samples = [0usize; 2];
        let mut contains = [false; 2];
        let mut channels_for_cur_subframe = self.channels;
        let mut min_channel_len = 0;
        for c in 0..self.channels {
            self.ch[c].num_subframes = 0;
        }
        let fixed = b.bit();
        loop {
            for c in 0..self.channels {
                contains[c] = num_samples[c] == min_channel_len
                    && (fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME
                        || b.bit());
            }
            let subframe_len = self.subframe_length(b, min_channel_len)?;
            min_channel_len += subframe_len;
            for c in 0..self.channels {
                let ch = &mut self.ch[c];
                if contains[c] {
                    if ch.num_subframes >= MAX_SUBFRAMES {
                        return Err(Error("too many subframes"));
                    }
                    ch.subframe_len[ch.num_subframes] = subframe_len;
                    num_samples[c] += subframe_len;
                    ch.num_subframes += 1;
                    if num_samples[c] > FRAME_SAMPLES {
                        return Err(Error("channel longer than a frame"));
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if min_channel_len >= FRAME_SAMPLES || b.overread() {
                break;
            }
        }
        if b.overread() {
            return Err(Error("tile header"));
        }
        Ok(())
    }

    fn channel_transform(&mut self, b: &mut Bits) -> Result<(), Error> {
        self.transform = false;
        if self.channels == 1 {
            return Ok(());
        }
        if b.bit() {
            return Err(Error("channel transform bit"));
        }
        // One group holding every channel of the subframe.
        if self.channels_for_cur_subframe == 2 {
            if b.bit() {
                if b.bit() {
                    return Err(Error("channel transform type"));
                }
            } else {
                self.transform = true;
            }
        }
        if self.transform {
            if !b.bit() {
                for i in 0..self.num_bands {
                    self.transform_band[i] = b.bit();
                }
            } else {
                self.transform_band = [true; MAX_BANDS];
            }
        }
        Ok(())
    }

    fn coefficients(&mut self, b: &mut Bits, c: usize) -> Result<(), Error> {
        let codes = codes();
        let table = b.bit() as usize;
        let (run, level): (&[u16], &[f32]) = if table == 1 {
            (&COEF1_RUN, &COEF1_LEVEL)
        } else {
            (&COEF0_RUN, &COEF0_LEVEL)
        };
        let subframe_len = self.subframe_len;
        let ch = &mut self.ch[c];
        let mut rl_mode = false;
        let mut cur = 0;
        let mut num_zeros = 0;
        while (self.transmit_num_vec_coeffs || !rl_mode) && cur + 3 < ch.num_vec_coeffs {
            let mut vals = [0u32; 4];
            let idx = codes.vec4.read(b);
            if idx < 0 {
                for i in (0..4).step_by(2) {
                    let idx = codes.vec2.read(b);
                    if idx < 0 {
                        for v in &mut vals[i..i + 2] {
                            let mut x = codes.vec1.read(b) as u32;
                            if x as usize == VEC1.len() - 1 {
                                x += large_value(b);
                            }
                            *v = x;
                        }
                    } else {
                        vals[i] = (idx >> 4) as u32;
                        vals[i + 1] = (idx & 0xf) as u32;
                    }
                }
            } else {
                vals = [
                    (idx >> 12) as u32,
                    ((idx >> 8) & 0xf) as u32,
                    ((idx >> 4) & 0xf) as u32,
                    (idx & 0xf) as u32,
                ];
            }
            for v in vals {
                if v != 0 {
                    let negative = !b.bit();
                    ch.coeffs[cur] = if negative { -(v as f32) } else { v as f32 };
                    num_zeros = 0;
                } else {
                    ch.coeffs[cur] = 0.0;
                    num_zeros += 1;
                    rl_mode |= num_zeros > subframe_len >> 8;
                }
                cur += 1;
            }
            if b.overread() {
                return Err(Error("vector coefficients"));
            }
        }
        if cur < subframe_len {
            ch.coeffs[cur..subframe_len].fill(0.0);
            // `ff_wma_run_level_decode`, version 1.
            let mask = subframe_len - 1;
            let mut offset = cur;
            while offset < subframe_len {
                let code = codes.coef[table].read(b);
                if code > 1 {
                    offset += run[code as usize] as usize;
                    let negative = !b.bit();
                    let v = level[code as usize];
                    ch.coeffs[offset & mask] = if negative { -v } else { v };
                } else if code == 1 {
                    break;
                } else {
                    let value = large_value(b) as i32;
                    if b.bit() {
                        if b.bit() {
                            if b.bit() {
                                // A broken escape ends the channel's
                                // coefficients, as in FFmpeg.
                                break;
                            }
                            offset += b.read(self.esc_len) as usize + 4;
                        } else {
                            offset += b.read(2) as usize + 1;
                        }
                    }
                    let negative = !b.bit();
                    ch.coeffs[offset & mask] = if negative { -value } else { value } as f32;
                }
                if b.overread() {
                    return Err(Error("run level coefficients"));
                }
                offset += 1;
            }
        }
        Ok(())
    }

    fn scale_factors(&mut self, b: &mut Bits) -> Result<(), Error> {
        let codes = codes();
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            let sf_offsets = &self.bands.sf_offsets[self.table_idx][self.ch[c].table_idx];
            let ch = &mut self.ch[c];
            let target = 1 - ch.scale_factor_idx;
            ch.scale_factors = target;
            if ch.reuse_sf {
                let from = ch.saved_scale_factors[ch.scale_factor_idx];
                for (sf, &offset) in ch.saved_scale_factors[target]
                    .iter_mut()
                    .zip(sf_offsets)
                    .take(self.num_bands)
                {
                    *sf = from[offset];
                }
            }
            if ch.cur_subframe == 0 || b.bit() {
                if !ch.reuse_sf {
                    ch.scale_factor_step = b.read(2) as i32 + 1;
                    let mut val = 45 / ch.scale_factor_step;
                    for band in 0..self.num_bands {
                        val += codes.scale.read(b);
                        ch.saved_scale_factors[target][band] = val;
                    }
                } else {
                    let mut band = 0;
                    while band < self.num_bands {
                        let idx = codes.scale_rl.read(b);
                        let (skip, val, negative) = match idx {
                            0 => {
                                let code = b.read(14);
                                ((code & 0x3f) >> 1, (code >> 6) as i32, code & 1 == 0)
                            }
                            1 => break,
                            _ => (
                                SCALE_RL_RUN[idx as usize] as u32,
                                SCALE_RL_LEVEL[idx as usize] as i32,
                                !b.bit(),
                            ),
                        };
                        band += skip as usize;
                        if band >= self.num_bands {
                            return Err(Error("scale factor run"));
                        }
                        ch.saved_scale_factors[target][band] += if negative { -val } else { val };
                        band += 1;
                    }
                }
                ch.scale_factor_idx = target;
                ch.table_idx = self.table_idx;
                ch.reuse_sf = true;
            }
            let sf = &ch.saved_scale_factors[ch.scale_factors][..self.num_bands];
            ch.max_scale_factor = sf.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }

    fn subframe(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut offset = FRAME_SAMPLES;
        let mut subframe_len = FRAME_SAMPLES;
        let mut total_samples = FRAME_SAMPLES * self.channels;
        for c in 0..self.channels {
            let ch = &self.ch[c];
            if offset > ch.decoded_samples {
                offset = ch.decoded_samples;
                subframe_len = ch.subframe_len[ch.cur_subframe.min(MAX_SUBFRAMES - 1)];
            }
        }
        self.channels_for_cur_subframe = 0;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            total_samples -= ch.decoded_samples;
            if offset == ch.decoded_samples
                && ch.cur_subframe < ch.num_subframes
                && subframe_len == ch.subframe_len[ch.cur_subframe]
            {
                total_samples -= subframe_len;
                ch.decoded_samples += subframe_len;
                self.channel_indexes[self.channels_for_cur_subframe] = c;
                self.channels_for_cur_subframe += 1;
            }
        }
        if self.channels_for_cur_subframe == 0 {
            return Err(Error("no channel in subframe"));
        }
        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }
        self.table_idx = (FRAME_SAMPLES / subframe_len).max(1).ilog2() as usize;
        self.num_bands = self.bands.num_sfb[self.table_idx];
        self.subframe_len = subframe_len;
        self.esc_len = (subframe_len - 1).max(1).ilog2() + 1;

        // Extended header: fill bits.
        if b.bit() {
            let mut fill = b.read(2) as usize;
            if fill == 0 {
                let len = b.read(4);
                fill = b.read(len) as usize + 1;
            }
            b.pos += fill;
        }
        if b.bit() {
            return Err(Error("reserved bit"));
        }
        self.channel_transform(b)?;

        let mut transmit_coeffs = false;
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            self.ch[c].transmit_coefs = b.bit();
            transmit_coeffs |= self.ch[c].transmit_coefs;
        }
        if transmit_coeffs {
            self.transmit_num_vec_coeffs = b.bit();
            if self.transmit_num_vec_coeffs {
                let num_bits = subframe_len.div_ceil(4).max(1).ilog2() + 1;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    let n = (b.read(num_bits) << 2) as usize;
                    if n > subframe_len {
                        return Err(Error("vector coefficient count"));
                    }
                    self.ch[c].num_vec_coeffs = n;
                }
            } else {
                for i in 0..self.channels_for_cur_subframe {
                    self.ch[self.channel_indexes[i]].num_vec_coeffs = subframe_len;
                }
            }
            // Quantisation step (16-bit samples: 90 * 16 >> 4).
            let mut quant_step = 90;
            let mut step = b.signed(6);
            quant_step += step;
            if step == -32 || step == 31 {
                let negative = step == -32;
                let mut quant = 0;
                while b.pos + 5 < b.end {
                    step = b.read(5) as i32;
                    if step != 31 {
                        break;
                    }
                    quant += 31;
                }
                quant_step += if negative {
                    -(quant + step)
                } else {
                    quant + step
                };
            }
            if self.channels_for_cur_subframe == 1 {
                self.ch[self.channel_indexes[0]].quant_step = quant_step;
            } else {
                let modifier_len = b.read(3);
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    self.ch[c].quant_step = quant_step;
                    if b.bit() {
                        self.ch[c].quant_step += if modifier_len > 0 {
                            b.read(modifier_len) as i32 + 1
                        } else {
                            1
                        };
                    }
                }
            }
            self.scale_factors(b)?;
        }

        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            if self.ch[c].transmit_coefs && b.pos < b.end {
                self.coefficients(b, c)?;
            } else {
                self.ch[c].coeffs[..subframe_len].fill(0.0);
            }
        }

        // Where this subframe's samples go in the channel output.
        let at = offset + FRAME_SAMPLES / 2;
        if transmit_coeffs {
            self.inverse_channel_transform();
            // Output in [-1, 1] for 16-bit streams.
            let scale = 2.0 / subframe_len as f32 / 32768.0;
            let sfb = &self.bands.sfb_offsets[self.table_idx];
            let quants = quant_table();
            let mut tmp = [0f32; FRAME_SAMPLES];
            for i in 0..self.channels_for_cur_subframe {
                let ch = &mut self.ch[self.channel_indexes[i]];
                let sf = ch.saved_scale_factors[ch.scale_factors];
                for band in 0..self.num_bands {
                    let end = sfb[band + 1].min(subframe_len);
                    let exp =
                        ch.quant_step - (ch.max_scale_factor - sf[band]) * ch.scale_factor_step;
                    let quant = quant(quants, exp);
                    for (t, &c) in tmp[sfb[band]..end]
                        .iter_mut()
                        .zip(&ch.coeffs[sfb[band]..end])
                    {
                        *t = c * quant;
                    }
                }
                imdct_half(
                    &tmp[..subframe_len],
                    &mut ch.out[at..at + subframe_len],
                    scale,
                );
            }
        } else {
            for i in 0..self.channels_for_cur_subframe {
                self.ch[self.channel_indexes[i]].out[at..at + subframe_len].fill(0.0);
            }
        }

        // Window and overlap-add with the previous block.
        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            let mut winlen = ch.prev_block_len;
            let mut start = at - winlen / 2;
            if subframe_len < winlen {
                start += (winlen - subframe_len) / 2;
                winlen = subframe_len;
            }
            window_overlap(
                &mut ch.out[start..start + winlen],
                &windows()[winlen.max(1).ilog2() as usize - 7],
            );
            ch.prev_block_len = subframe_len;
        }

        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            if ch.cur_subframe >= ch.num_subframes {
                return Err(Error("subframe overrun"));
            }
            ch.cur_subframe += 1;
        }
        if b.overread() {
            return Err(Error("subframe overread"));
        }
        Ok(())
    }

    fn inverse_channel_transform(&mut self) {
        if !self.transform || self.channels_for_cur_subframe != 2 {
            return;
        }
        let sfb = &self.bands.sfb_offsets[self.table_idx];
        let [a, b] = &mut self.ch;
        for band in 0..self.num_bands {
            let range = sfb[band]..sfb[band + 1].min(self.subframe_len);
            if self.transform_band[band] {
                for y in range {
                    let (l, r) = (a.coeffs[y], b.coeffs[y]);
                    (a.coeffs[y], b.coeffs[y]) = (l - r, l + r);
                }
            } else {
                for y in range {
                    a.coeffs[y] *= 181.0 / 128.0;
                    b.coeffs[y] *= 181.0 / 128.0;
                }
            }
        }
    }
}

/// Sine windows for blocks of 128, 256 and 512 samples.
fn windows() -> &'static [Vec<f32>; 3] {
    static WINDOWS: OnceLock<[Vec<f32>; 3]> = OnceLock::new();
    WINDOWS.get_or_init(|| [sine_window(128), sine_window(256), sine_window(512)])
}

/// FFmpeg's `vector_fmul_window` in place: the first half of `block` holds
/// the previous block's tail, the second half the current block's head.
fn window_overlap(block: &mut [f32], window: &[f32]) {
    let len = block.len() / 2;
    for k in 0..len {
        let (i, j) = (k, 2 * len - 1 - k);
        let (s0, s1) = (block[i], block[2 * len - 1 - k]);
        let (wi, wj) = (window[i], window[j]);
        block[i] = s0 * wj - s1 * wi;
        block[j] = s0 * wi + s1 * wj;
    }
}

fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `value` as `n` bits, MSB first, at bit `pos`.
    fn put_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            if value >> (n as usize - 1 - i) & 1 == 1 {
                data[(pos + i) / 8] |= 1 << (7 - (pos + i) % 8);
            }
        }
    }

    /// A damaged packet whose first frame says it is 0 bits long: finding
    /// the frame after a later one must give up, not walk in place forever
    /// (found by random-input testing).
    #[test]
    fn a_zero_length_frame_before_the_start_ends_the_search() {
        let mut data = vec![0u8; PACKET_BYTES];
        // Two frames, the first at payload bit 0; its 15-bit length stays 0.
        put_bits(&mut data, 0, 32, 2 << 26);
        let start = HEADER_BITS + 100;
        put_bits(&mut data, start, LENGTH_BITS, 200);
        let frame = read_frame(&data, start).expect("the frame at `start` is well formed");
        assert_eq!(frame.bits, 200);
        assert_eq!(frame.next, None);
    }

    /// mac (larp 4869b4756): an all-ones length among the frames before
    /// `start` ends the packet's frames, as `read_frame` takes it; the walk
    /// does not step over it to a frame after.
    #[test]
    fn the_walk_to_the_next_frame_stops_at_an_end_mark() {
        let mut data = vec![0u8; 2 * PACKET_BYTES];
        put_bits(&mut data, 0, 32, 3 << 26);
        put_bits(&mut data, PACKET_BITS, 32, 1 << 26);
        put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 0x7fff);
        put_bits(&mut data, HEADER_BITS + 64, LENGTH_BITS, 40);
        assert_eq!(next_frame(&data, HEADER_BITS + 64, HEADER_BITS + 104), None);
        assert_eq!(read_frame(&data, HEADER_BITS + 64).unwrap().next, None);
    }

    /// mac (`MACBOX_XMA_FIRST_FRAME`): a buffer's first frame is in its
    /// first packet that starts one: packet 0's own where it does (as
    /// before), else after the packets that only finish a frame, following
    /// the skips over other streams' packets.
    #[test]
    fn a_buffers_first_frame_is_in_its_first_packet_that_starts_one() {
        let set = |data: &mut [u8], index: usize, frames: u32, first: u32, skip: u32| {
            let h = (frames << 26) | (first << 11) | skip;
            data[index * PACKET_BYTES..][..4].copy_from_slice(&h.to_be_bytes());
        };
        let mut data = vec![0u8; 4 * PACKET_BYTES];
        set(&mut data, 0, 3, 0, 0);
        assert_eq!(first_frame(&data), Some(HEADER_BITS));
        set(&mut data, 0, 0, 0x7fff, 0);
        set(&mut data, 1, 2, 100, 0);
        assert_eq!(first_frame(&data), Some(PACKET_BITS + HEADER_BITS + 100));
        // Packet 0 skips two other streams' packets.
        set(&mut data, 0, 0, 0x7fff, 2);
        set(&mut data, 1, 5, 7, 0);
        set(&mut data, 3, 1, 64, 0);
        assert_eq!(first_frame(&data), Some(3 * PACKET_BITS + HEADER_BITS + 64));
        // No packet starts a frame, or the chain runs off the data.
        let mut none = vec![0u8; 2 * PACKET_BYTES];
        set(&mut none, 0, 0, 0x7fff, 0);
        set(&mut none, 1, 0, 0x7fff, 0);
        assert_eq!(first_frame(&none), None);
        set(&mut none, 0, 0, 0x7fff, 9);
        assert_eq!(first_frame(&none), None);
        assert_eq!(first_frame(&[]), None);
    }

    /// A frame that crosses a packet where no frame begins (a full
    /// continuation) and ends in another such packet, followed by padding: the
    /// next frame is the first one of the next packet that has frames, not the
    /// padding the frame ended in.
    #[test]
    fn the_frame_after_continuation_packets_starts_in_the_next_packet_with_frames() {
        let mut data = vec![0u8; 4 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        put_bits(&mut data, 0, 32, header(2, 0));
        // Packet 1 is all of one frame; packet 2 holds only its last 64 bits.
        put_bits(&mut data, PACKET_BITS, 32, header(0, 0x7fff));
        put_bits(&mut data, 2 * PACKET_BITS, 32, header(0, 64));
        put_bits(&mut data, 3 * PACKET_BITS, 32, header(1, 0));
        // A first frame of 16000 bits, then one from the end of its payload
        // through packets 1 and 2.
        let second = HEADER_BITS + 16000;
        put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 16000);
        let tail = PACKET_BITS - second;
        let bits = tail + (PACKET_BITS - HEADER_BITS) + 64;
        put_bits(&mut data, second, LENGTH_BITS, bits as u32);
        put_bits(&mut data, 3 * PACKET_BITS + HEADER_BITS, LENGTH_BITS, 100);
        let first = read_frame(&data, HEADER_BITS).unwrap();
        assert_eq!(first.next, Some(second));
        let frame = read_frame(&data, second).unwrap();
        assert_eq!(frame.bits, bits);
        assert_eq!(frame.next, Some(3 * PACKET_BITS + HEADER_BITS));
        assert_eq!(read_frame(&data, 3 * PACKET_BITS + HEADER_BITS).unwrap().next, None);
    }

    /// The direct sum `imdct_half` stands for (FFmpeg's naive inverse MDCT:
    /// the standard formula, negated).
    fn imdct_reference(input: &[f32]) -> Vec<f32> {
        let n = input.len();
        (0..n)
            .map(|j| {
                let t = (j + n / 2) as f64 + 0.5 + n as f64 / 2.0;
                -(input
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        x as f64 * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                    })
                    .sum::<f64>() as f32)
            })
            .collect()
    }

    #[test]
    fn fast_imdct_matches_the_direct_sum() {
        for n in [128usize, 256, 512] {
            let input: Vec<f32> = (0..n).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
            let mut fast = vec![0f32; n];
            imdct_half(&input, &mut fast, 1.0);
            let reference = imdct_reference(&input);
            for (a, b) in fast.iter().zip(&reference) {
                assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "n {n}: {a} vs {b}");
            }
        }
    }

    /// The transform as it was before [`Rotations`]: every rotation worked
    /// out again on each call, the FFT on two fresh buffers.
    fn imdct_half_untabled(input: &[f32], out: &mut [f32], scale: f32) {
        let n = input.len();
        let m = n / 2;
        let mut re = vec![0f64; m];
        let mut im = vec![0f64; m];
        for k in 0..m {
            let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
            let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
            (re[k], im[k]) = (a * c - b * s, a * s + b * c);
        }
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            for start in (0..m).step_by(len) {
                let (mut cr, mut ci) = (1.0, 0.0);
                for k in 0..len / 2 {
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                    (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                    (re[a], im[a]) = (re[a] + tr, im[a] + ti);
                    (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
                }
            }
            len <<= 1;
        }
        for k in 0..m {
            let (s, c) = (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
            let (wr, wi) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
            out[n - 1 - 2 * k] = (wr as f32) * scale;
            out[2 * k] = -(wi as f32) * scale;
        }
    }

    /// Pseudo-random coefficients spread over many magnitudes, as dequantised
    /// subframes are.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let mantissa = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                mantissa * 2f32.powi((state % 24) as i32 - 4)
            })
            .collect()
    }

    /// The tables change nothing: every subframe size (and sizes the decoder
    /// never uses, which build their tables on the spot) gives the bits the
    /// untabled transform gives.
    #[test]
    fn tabled_imdct_gives_the_same_bits() {
        for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            for seed in 0..16 {
                let input = noise(n, seed * 7919 + n as u64);
                let scale = 2.0 / n as f32 / 32768.0;
                let mut tabled = vec![0f32; n];
                let mut untabled = vec![0f32; n];
                imdct_half(&input, &mut tabled, scale);
                imdct_half_untabled(&input, &mut untabled, scale);
                let tabled: Vec<u32> = tabled.iter().map(|v| v.to_bits()).collect();
                let untabled: Vec<u32> = untabled.iter().map(|v| v.to_bits()).collect();
                assert_eq!(tabled, untabled, "n {n}, seed {seed}");
            }
        }
        let mut out = [0f32; 0];
        imdct_half(&[], &mut out, 1.0);
    }

    /// The cached tables are the ones the sizes ask for.
    #[test]
    fn cached_rotations_match_their_sizes() {
        for (r, n) in rotations().iter().zip([128usize, 256, 512]) {
            let fresh = Rotations::new(n);
            assert_eq!((&r.pre_re, &r.pre_im), (&fresh.pre_re, &fresh.pre_im));
            assert_eq!((&r.post_re, &r.post_im), (&fresh.post_re, &fresh.post_im));
            assert_eq!(r.reversed, fresh.reversed);
            assert_eq!(
                (&r.twiddle_re, &r.twiddle_im),
                (&fresh.twiddle_re, &fresh.twiddle_im)
            );
            assert_eq!(r.pre_re.len(), n / 2);
            assert_eq!(r.twiddle_re.len(), n / 2 - 1);
            // The order is a permutation that undoes itself.
            for (i, &to) in r.reversed.iter().enumerate() {
                assert_eq!(r.reversed[to as usize] as usize, i);
            }
        }
    }

    /// Release benchmark of one inverse transform per subframe size, tabled
    /// against untabled:
    /// `cargo test --release -p gdk-formats imdct_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn imdct_throughput() {
        for n in [128usize, 256, 512] {
            let inputs: Vec<Vec<f32>> = (0..64).map(|seed| noise(n, seed)).collect();
            let mut out = vec![0f32; n];
            let rounds = 20_000;
            let mut time = |f: fn(&[f32], &mut [f32], f32)| {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    for i in 0..rounds {
                        f(
                            std::hint::black_box(&inputs[i % inputs.len()]),
                            &mut out,
                            1.0,
                        );
                        std::hint::black_box(&out);
                    }
                    best = best.min(started.elapsed().as_secs_f64() * 1e9 / rounds as f64);
                }
                best
            };
            let before = time(imdct_half_untabled);
            let after = time(imdct_half);
            println!(
                "n {n}: untabled {before:.0} ns, tabled {after:.0} ns, {:.1}x",
                before / after
            );
        }
    }

    /// Windowed MDCT blocks of a signal, put back together the way the
    /// decoder does (half IMDCT, then window and overlap), give the signal.
    #[test]
    fn imdct_and_window_reconstruct_a_signal() {
        let n = 256;
        let signal: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        // The 2n-sample sine window; its rising half is `sine_window(n)`.
        let window = |i: usize| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin();
        let mut out = vec![0f32; n * 7];
        for block in 0..5 {
            let base = block * n;
            let coeffs: Vec<f32> = (0..n)
                .map(|k| {
                    (0..2 * n)
                        .map(|i| {
                            let t = i as f64 + 0.5 + n as f64 / 2.0;
                            // FFmpeg's forward MDCT pairs with its inverse
                            // by sign.
                            -signal[base + i] as f64
                                * window(i)
                                * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                        })
                        .sum::<f64>() as f32
                })
                .collect();
            // The half output is the middle of the 2n window.
            let at = base + n / 2;
            imdct_half(&coeffs, &mut out[at..at + n], 2.0 / n as f32);
            if block > 0 {
                window_overlap(&mut out[at - n / 2..at + n / 2], &sine_window(n));
            }
        }
        for i in n..5 * n {
            assert!(
                (out[i] - signal[i]).abs() < 1e-3,
                "{i}: {} vs {}",
                out[i],
                signal[i]
            );
        }
    }

    #[test]
    fn packet_rejects_out_of_range_indices_and_partial_headers() {
        assert!(packet(&[0; 4], usize::MAX / PACKET_BYTES + 1).is_none());
        assert!(packet(&[0; 3], 0).is_none());
    }

    #[test]
    fn payload_bytes_match_bit_reads_at_packet_edges() {
        let mut data: Vec<u8> = (0..3 * PACKET_BYTES).map(|i| (i * 37 + 11) as u8).collect();
        data[..4].copy_from_slice(&1u32.to_be_bytes()); // packet 1 belongs to another stream
        data[PACKET_BYTES..2 * PACKET_BYTES].fill(0xee);
        for edge in [HEADER_BITS + 8, PACKET_BITS, 3 * PACKET_BITS] {
            for pos in edge - 8..=edge {
                let mut bytes = Cursor { data: &data, pos };
                let mut bits = Cursor { data: &data, pos };
                let expected = bits.bits(8).map(|v| v as u8);
                assert_eq!(bytes.byte(), expected, "bit {pos}");
                if expected.is_some() {
                    assert_eq!(bytes.pos, bits.pos);
                }
            }
        }
    }

    #[test]
    fn packet_headers_and_frame_walk() {
        // Two packets: frame A (100 bits) and B (16300 bits, crossing into
        // packet 1 by 48 bits), then C (60 bits) in packet 1; the rest is
        // padding.
        let mut data = vec![0xffu8; 2 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        let bits = [(0, header(2, 0), 32), (PACKET_BITS, header(1, 48), 32)];
        let put = |data: &mut Vec<u8>, at: usize, value: u32, width: u32| {
            for i in 0..width as usize {
                let bit = (value >> (width as usize - 1 - i)) & 1;
                let p = at + i;
                data[p / 8] = (data[p / 8] & !(1 << (7 - p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for &(at, v, w) in &bits {
            put(&mut data, at, v, w);
        }
        put(&mut data, 32, 100, 15);
        put(&mut data, 132, 16300, 15);
        let c_start = PACKET_BITS + 32 + 48;
        put(&mut data, c_start, 60, 15);
        let a = read_frame(&data, 32).unwrap();
        assert_eq!((a.bits, a.next), (100, Some(132)));
        let b = read_frame(&data, 132).unwrap();
        assert_eq!((b.bits, b.next), (16300, Some(c_start)));
        // Its last bits come from after packet 1's header.
        assert_eq!(b.data.len(), 16300usize.div_ceil(8));
        assert_eq!(b.data.last(), Some(&0xf0)); // unused bits stay zero
        let c = read_frame(&data, c_start).unwrap();
        assert_eq!(c.bits, 60);
        // C was packet 1's only frame: the next would be in packet 2.
        assert_eq!(c.next, None);
    }

    /// Deterministic noise: xorshift64, as in BCPack's noise test.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A number below `n`.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        /// `len` bytes of even noise, or of mostly zeros (`density` 1) or
        /// mostly ones (2), which take other paths through a frame.
        fn bytes(&mut self, len: usize, density: usize) -> Vec<u8> {
            (0..len)
                .map(|_| {
                    let r = self.next();
                    let (a, b, c) = (r as u8, (r >> 8) as u8, (r >> 16) as u8);
                    match density {
                        0 => a,
                        1 => a & b & c,
                        _ => a | b | c,
                    }
                })
                .collect()
        }
    }

    /// Writes `value` as `n` bits, MSB first, at bit `pos`, over what is there.
    fn set_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            let (p, bit) = (pos + i, (value >> (n as usize - 1 - i)) & 1);
            data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    }

    /// `packets` packets of one stream: back-to-back frames of noise after
    /// their length fields, 300 to 4299 bits long (so every packet but the
    /// last has a frame start, and at most 55 do), then padding of ones.
    /// The headers count the frames that begin in each packet. Also gives
    /// the number of frames.
    fn noise_stream(noise: &mut Noise, packets: usize, density: usize) -> (Vec<u8>, usize) {
        const PAYLOAD: usize = PACKET_BITS - HEADER_BITS;
        let mut data = noise.bytes(packets * PACKET_BYTES, density);
        // Where payload bit `q` of the stream is in the buffer.
        let at = |q: usize| q / PAYLOAD * PACKET_BITS + HEADER_BITS + q % PAYLOAD;
        let mut headers = vec![(0u32, 0u32); packets];
        let (mut q, mut frames) = (0, 0);
        loop {
            let len = 300 + noise.below(4000);
            if q + len > packets * PAYLOAD {
                break;
            }
            let header = &mut headers[q / PAYLOAD];
            if header.0 == 0 {
                header.1 = (q % PAYLOAD) as u32;
            }
            header.0 += 1;
            for i in 0..LENGTH_BITS {
                let bit = (len >> (LENGTH_BITS - 1 - i)) as u32 & 1;
                set_bits(&mut data, at(q + i as usize), 1, bit);
            }
            q += len;
            frames += 1;
        }
        for padding in q..packets * PAYLOAD {
            set_bits(&mut data, at(padding), 1, 1);
        }
        for (p, &(count, first)) in headers.iter().enumerate() {
            set_bits(&mut data, p * PACKET_BITS, 32, count << 26 | first << 11);
        }
        (data, frames)
    }

    /// Packets of noise, streams of frames of noise, and such streams with
    /// headers and bits damaged: walking the frames from the first packet
    /// and decoding each, mono and stereo, gives a frame of samples per
    /// frame and ends within the frames the buffer can hold (each is over
    /// 15 bits and the walk only moves on).
    #[test]
    fn noise_packets_walk_and_decode() {
        let mut noise = Noise(0x2545_f491_4f6c_dd1d);
        for round in 0..60 {
            let packets = 1 + round % 4;
            let density = [0, 0, 1, 2][round / 3 % 4];
            let (mut data, written) = match round % 3 {
                0 => (noise.bytes(packets * PACKET_BYTES, density), 0),
                _ => noise_stream(&mut noise, packets, density),
            };
            if round % 3 == 2 {
                for _ in 0..1 + noise.below(3) {
                    let p = noise.below(packets);
                    set_bits(&mut data, p * PACKET_BITS, 32, noise.next() as u32);
                }
                for _ in 0..noise.below(16) {
                    let bit = noise.below(data.len() * 8);
                    data[bit / 8] ^= 0x80 >> (bit % 8);
                }
            }
            let budget = data.len() * 8 / 16;
            for channels in [1, 2] {
                let mut decoder = Decoder::new(channels, 48_000);
                let per_frame = FRAME_SAMPLES * channels;
                let (mut pcm, mut frames) = (Vec::new(), 0);
                let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
                while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                    frames += 1;
                    let moves_on = frame.next.is_none_or(|next| next > frame.start);
                    assert!(frames <= budget && moves_on, "round {round}");
                    let _ = decoder.decode(&frame.data, frame.bits, &mut pcm);
                    assert_eq!(pcm.len(), frames * per_frame, "round {round}");
                    at = frame.next;
                }
                if round % 3 == 1 {
                    // A clean stream: every frame is walked.
                    assert_eq!(frames, written, "round {round}");
                }
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), frames * per_frame + per_frame / 2);
            }
        }
    }

    /// `read_frame` as it was before `read_frame_into`: a new buffer per frame.
    fn read_frame_reference(data: &[u8], start: usize) -> Option<Frame> {
        let mut cursor = Cursor { data, pos: start };
        let bits = cursor.bits(LENGTH_BITS)? as usize;
        if bits <= LENGTH_BITS as usize || bits == 0x7fff {
            return None;
        }
        let mut out = Vec::with_capacity(bits.div_ceil(8));
        let mut cursor = Cursor { data, pos: start };
        for _ in 0..bits / 8 {
            out.push(cursor.byte()?);
        }
        let tail = (bits % 8) as u32;
        if tail != 0 {
            out.push((cursor.bits(tail)? << (8 - tail)) as u8);
        }
        let next = next_frame(data, start, cursor.pos);
        Some(Frame {
            data: out,
            bits,
            start,
            next,
        })
    }

    /// One buffer reused across frames of noise streams and noise packets,
    /// at frame starts and at arbitrary bits, gives the bytes, length and
    /// next start that a fresh buffer gives.
    #[test]
    fn reading_into_a_kept_buffer_matches_a_fresh_one() {
        let mut noise = Noise(0x6a09_e667_f3bc_c909);
        let mut kept = Vec::new();
        let mut compare = |data: &[u8], start: usize| {
            let fresh = read_frame_reference(data, start);
            let into = read_frame_into(data, start, &mut kept);
            match (&fresh, into) {
                (None, None) => {}
                (Some(f), Some(m)) => {
                    assert_eq!((f.bits, f.start, f.next), (m.bits, m.start, m.next));
                    assert_eq!(f.data, kept);
                }
                _ => panic!("start {start}: {fresh:?} against {into:?}"),
            }
            let wrapped = read_frame(data, start);
            assert_eq!(
                wrapped.map(|f| (f.data, f.bits, f.next)),
                fresh.map(|f| (f.data, f.bits, f.next))
            );
        };
        for round in 0..40 {
            let packets = 1 + round % 4;
            let density = [0, 0, 1, 2][round / 3 % 4];
            let data = match round % 2 {
                0 => noise.bytes(packets * PACKET_BYTES, density),
                _ => noise_stream(&mut noise, packets, density).0,
            };
            let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
            let mut walked = 0;
            while let Some(bit) = at.filter(|_| walked < 64) {
                compare(&data, bit);
                at = read_frame_reference(&data, bit).and_then(|f| f.next);
                walked += 1;
            }
            for _ in 0..64 {
                compare(&data, noise.below(data.len() * 8));
            }
        }
    }

    /// Frames of noise, mono and stereo at each sample rate, with bit
    /// counts up to the end of the data: every decode gives one frame of
    /// samples, whether the frame decodes or not.
    #[test]
    fn noise_frames_decode_to_a_frame_of_samples() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for channels in [1, 2] {
            for rate in [24_000, 32_000, 44_100, 48_000] {
                let mut decoder = Decoder::new(channels, rate);
                let mut pcm = Vec::new();
                for round in 0..48 {
                    let data = noise.bytes(round * 89 % 4096, [0, 0, 1, 2][round % 4]);
                    let bits = match round % 2 {
                        0 => data.len() * 8,
                        _ => noise.below(data.len() * 8 + 1),
                    };
                    pcm.clear();
                    let _ = decoder.decode(&data, bits, &mut pcm);
                    assert_eq!(
                        pcm.len(),
                        FRAME_SAMPLES * channels,
                        "{channels} channels, {rate} Hz, round {round}"
                    );
                    if round % 16 == 15 {
                        decoder.reset();
                    }
                }
                pcm.clear();
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), FRAME_SAMPLES / 2 * channels);
            }
        }
    }

    /// Bit counts past the end of a frame's data, up to `usize::MAX`: the
    /// decoding ends, with a frame of samples. A stereo tile header that ran
    /// out of data used to loop on the zeros past it for good (found by
    /// this test).
    #[test]
    fn noise_frames_with_bit_counts_past_the_data() {
        let mut noise = Noise(0xd1b5_4a32_d192_ed03);
        for channels in [1, 2] {
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            for round in 0..48 {
                let len = [0, 1, 2, 3, 5, 8, 40, 300][round % 8];
                let data = noise.bytes(len, [0, 0, 1, 2][round / 8 % 4]);
                let bits = match round % 3 {
                    0 => data.len() * 8 + 1 + noise.below(1 << 16),
                    1 => usize::MAX / 2 + noise.below(1 << 20),
                    _ => usize::MAX,
                };
                pcm.clear();
                let _ = decoder.decode(&data, bits, &mut pcm);
                assert_eq!(
                    pcm.len(),
                    FRAME_SAMPLES * channels,
                    "{channels} channels, round {round}"
                );
            }
        }
    }

    /// `read_frame` from any bit of a buffer of noise and past it, and
    /// `packet` at any index: a frame read stays inside its limits.
    #[test]
    fn noise_offsets_read_a_frame_or_nothing() {
        let mut noise = Noise(0x6a09_e667_f3bc_c908);
        for round in 0..24 {
            let packets = 1 + round % 3;
            let data = noise.bytes(packets * PACKET_BYTES, [0, 0, 1, 2][round % 4]);
            let all = data.len() * 8;
            let edges = [
                0,
                1,
                HEADER_BITS - 1,
                HEADER_BITS,
                PACKET_BITS - LENGTH_BITS as usize,
                PACKET_BITS - 1,
                PACKET_BITS,
                all - 1,
                all,
                all + 1,
                usize::MAX / 2,
                usize::MAX - PACKET_BITS + 1,
                usize::MAX,
            ];
            let mut starts = edges.to_vec();
            starts.extend((0..32).map(|_| noise.below(all)));
            for start in starts {
                if let Some(frame) = read_frame(&data, start) {
                    let lengths = LENGTH_BITS as usize + 1..0x7fff;
                    assert!(lengths.contains(&frame.bits), "start {start}");
                    assert_eq!(frame.data.len(), frame.bits.div_ceil(8));
                    if let Some(next) = frame.next {
                        assert!(next > start && next / 8 < data.len(), "start {start}");
                    }
                }
            }
            let far = usize::MAX / PACKET_BYTES;
            for index in [0, packets - 1, packets, far, usize::MAX] {
                assert_eq!(packet(&data, index).is_some(), index < packets, "{index}");
            }
        }
    }

    /// Walks and decodes saved input buffers (`MACBOX_XMA_STREAMS=<dir>` of
    /// `*.xma` files with their `*.ctx` context words, made outside the
    /// repository): the frames walked from the first packet must be the
    /// frames the packet headers count, and every frame must decode.
    #[test]
    #[ignore = "needs streams outside the repository"]
    fn walks_saved_streams() {
        let dir = std::env::var("MACBOX_XMA_STREAMS").unwrap();
        let mut bad = 0;
        let mut streams = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "xma") {
                continue;
            }
            streams += 1;
            let data = std::fs::read(&path).unwrap();
            let counted: u32 = (0..data.len() / PACKET_BYTES)
                .map(|i| packet(&data, i).unwrap().frames)
                .sum();
            // Context word 1: sample rate in bits 27-28, stereo in bit 29.
            let ctx = std::fs::read(path.with_extension("ctx")).unwrap();
            let word = u32::from_le_bytes(ctx[4..8].try_into().unwrap());
            let rate = [24_000, 32_000, 44_100, 48_000][(word >> 27 & 3) as usize];
            let mut decoder = Decoder::new(1 + (word >> 29 & 1) as usize, rate);
            let (mut walked, mut errors, mut peak, mut pcm) = (0, 0, 0i16, Vec::new());
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                pcm.clear();
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as u32;
                peak = pcm.iter().fold(peak, |p, s| p.max(s.saturating_abs()));
                walked += 1;
                at = frame.next;
            }
            println!(
                "{}: {} packets, {counted} frames counted, {walked} walked, {errors} bad, peak {peak}",
                path.display(),
                data.len() / PACKET_BYTES
            );
            bad += u32::from(walked != counted || errors > 0);
        }
        assert!(streams > 0, "MACBOX_XMA_STREAMS contains no .xma files");
        assert_eq!(bad, 0);
    }

    /// Decodes a stream's packets and compares with a reference decode of
    /// the same file (16-bit PCM): `MACBOX_XMA_REFERENCE=<dir>` holding
    /// `mono.xmadata`/`mono.ref` and `stereo.xmadata`/`stereo.ref` (made
    /// outside the repository).
    #[test]
    #[ignore = "needs reference files outside the repository"]
    fn matches_a_reference_decoder() {
        let dir = std::path::PathBuf::from(std::env::var("MACBOX_XMA_REFERENCE").unwrap());
        for (name, channels) in [("mono", 1), ("stereo", 2)] {
            let data = std::fs::read(dir.join(format!("{name}.xmadata"))).unwrap();
            let reference: Vec<i16> = std::fs::read(dir.join(format!("{name}.ref")))
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b))
                .collect();
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            let mut errors = 0;
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as usize;
                at = frame.next;
            }
            // Find the decoder delay, then measure the error.
            let best = (0..2048 / channels)
                .map(|d| {
                    let n = reference.len().min(pcm.len() - d * channels);
                    let e: f64 = (0..n)
                        .map(|i| (pcm[d * channels + i] as f64 - reference[i] as f64).powi(2))
                        .sum();
                    (e, d, n)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            let signal: f64 = reference.iter().map(|&s| (s as f64).powi(2)).sum();
            let snr = 10.0 * (signal / best.0.max(1.0)).log10();
            println!(
                "{name}: {} samples, {errors} bad frames, delay {} samples, SNR {snr:.1} dB",
                pcm.len() / channels,
                best.1
            );
            assert!(errors == 0 && snr > 40.0);
        }
    }

    // Synthetic streams: frames built as the decoder reads them, which the
    // noise cannot be (a frame that decodes).

    /// The Huffman tables as `Vlc::new` codes them: left-aligned code,
    /// length, symbol, in table order.
    struct Reference {
        scale: Vec<(u32, u8, i32)>,
        scale_rl: Vec<(u32, u8, i32)>,
        coef: [Vec<(u32, u8, i32)>; 2],
        vec4: Vec<(u32, u8, i32)>,
        vec2: Vec<(u32, u8, i32)>,
        vec1: Vec<(u32, u8, i32)>,
    }

    fn coded(entries: impl Iterator<Item = (i32, u8)>) -> Vec<(u32, u8, i32)> {
        let mut code = 0u64;
        entries
            .map(|(symbol, len)| {
                let entry = (code as u32, len, symbol);
                code += 1 << (32 - len);
                entry
            })
            .collect()
    }

    fn reference() -> Reference {
        let pairs = |t: &'static [(u16, u8)], offset: i32| {
            coded(t.iter().map(move |&(s, l)| (s as i32 + offset, l)))
        };
        Reference {
            scale: pairs(&SCALE, -60),
            scale_rl: pairs(&SCALE_RL, 0),
            coef: [
                coded(
                    COEF0_SYMS
                        .iter()
                        .zip(COEF0_LENS)
                        .map(|(&s, l)| (s as i32, l)),
                ),
                pairs(&COEF1, 0),
            ],
            vec4: coded(
                VEC4_SYMS
                    .iter()
                    .zip(VEC4_LENS)
                    .map(|(&s, l)| (s as i32 - 1, l)),
            ),
            vec2: pairs(&VEC2, -1),
            vec1: pairs(&VEC1, 0),
        }
    }

    /// A frame under construction: its bits, MSB first.
    struct Writer {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl Writer {
        fn new() -> Writer {
            Writer {
                bytes: Vec::new(),
                bits: 0,
            }
        }

        /// Writes the low `n` bits of `value`.
        fn put(&mut self, n: u32, value: u32) {
            for i in (0..n).rev() {
                if self.bits.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                self.bytes[self.bits / 8] |= (((value >> i) & 1) as u8) << (7 - self.bits % 8);
                self.bits += 1;
            }
        }

        /// Writes the code `codes` gives `symbol`.
        fn code(&mut self, codes: &[(u32, u8, i32)], symbol: i32) {
            let &(code, len, _) = codes.iter().find(|&&c| c.2 == symbol).unwrap();
            self.put(u32::from(len), code >> (32 - u32::from(len)));
        }

        /// The symbol of `codes` a source the code fits would send: the one
        /// a random 32-bit word starts with.
        fn pick(noise: &mut Noise, codes: &[(u32, u8, i32)]) -> i32 {
            let word = noise.next() as u32;
            let index = codes.partition_point(|c| c.0 <= word) - 1;
            codes[index].2
        }

        /// Writes a code of `codes` as a source the code fits would send it.
        fn draw(&mut self, noise: &mut Noise, codes: &[(u32, u8, i32)]) -> i32 {
            let symbol = Writer::pick(noise, codes);
            self.code(codes, symbol);
            symbol
        }
    }

    /// Writes a `large_value` and gives it.
    fn put_large(w: &mut Writer, noise: &mut Noise) -> u32 {
        let n = [8, 16, 24, 31][if noise.below(4) == 0 {
            noise.below(4)
        } else {
            0
        }];
        for _ in (8..n).step_by(8) {
            w.put(1, 1);
        }
        if n < 31 {
            w.put(1, 0);
        }
        let value = noise.next() as u32;
        w.put(n, value);
        value & ((1u32 << n) - 1)
    }

    /// One channel of a stream under construction: what `Channel` keeps of
    /// a frame's subframes, and the scale factor set in use, which frames
    /// share.
    struct StreamChannel {
        subframe_len: [usize; MAX_SUBFRAMES],
        num_subframes: usize,
        cur: usize,
        decoded: usize,
        reuse_sf: bool,
        scale_factor_idx: usize,
    }

    /// Makes the frames of a stream for a decoder: every choice the format
    /// offers is made at random and every Huffman code drawn as a source
    /// the code fits would send it, so the decoder reads frames that decode
    /// through all its paths.
    struct Stream {
        noise: Noise,
        channels: [StreamChannel; 2],
    }

    impl Stream {
        fn new(seed: u64) -> Stream {
            Stream {
                noise: Noise(seed),
                channels: [Stream::channel(), Stream::channel()],
            }
        }

        fn channel() -> StreamChannel {
            StreamChannel {
                subframe_len: [0; MAX_SUBFRAMES],
                num_subframes: 0,
                cur: 0,
                decoded: 0,
                reuse_sf: false,
                scale_factor_idx: 0,
            }
        }

        /// One frame of `decoder`'s stream: its bytes from the length field
        /// on, and its bit count.
        fn frame(&mut self, decoder: &Decoder, r: &Reference) -> (Vec<u8>, usize) {
            loop {
                let frame = self.any_frame(decoder, r);
                if frame.1 < 0x7fff {
                    return frame;
                }
            }
        }

        /// The same, whatever its length (the length field holds 15 bits).
        fn any_frame(&mut self, decoder: &Decoder, r: &Reference) -> (Vec<u8>, usize) {
            let channels = decoder.channels();
            let mut w = Writer::new();
            w.put(LENGTH_BITS, 0);
            for ch in &mut self.channels {
                (ch.num_subframes, ch.cur, ch.decoded, ch.reuse_sf) = (0, 0, 0, false);
            }
            // The tile header, as `tile_header` reads it: subframes of sizes
            // that fit, encoded as `subframe_length` reads them.
            let mut num_samples = [0; 2];
            let mut min_channel_len = 0;
            let mut channels_for_cur_subframe = channels;
            let fixed = self.noise.below(2) == 1;
            w.put(1, fixed as u32);
            loop {
                let mut contains = [false; 2];
                for c in 0..channels {
                    let at_min = num_samples[c] == min_channel_len;
                    let forced = fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME;
                    let bit = at_min && !forced && {
                        let bit = self.noise.below(2) == 1;
                        w.put(1, bit as u32);
                        bit
                    };
                    contains[c] = at_min && (forced || bit);
                }
                let len = if min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME {
                    MIN_SUBFRAME
                } else {
                    let sizes: Vec<_> = [
                        (FRAME_SAMPLES, 0, 1),
                        (FRAME_SAMPLES / 2, 0b10, 2),
                        (MIN_SUBFRAME, 0b11, 2),
                    ]
                    .into_iter()
                    .filter(|&(len, _, _)| min_channel_len + len <= FRAME_SAMPLES)
                    .collect();
                    let &(len, bits, n) = &sizes[self.noise.below(sizes.len())];
                    w.put(n, bits);
                    len
                };
                min_channel_len += len;
                for c in 0..channels {
                    let ch = &mut self.channels[c];
                    if contains[c] {
                        ch.subframe_len[ch.num_subframes] = len;
                        ch.num_subframes += 1;
                        num_samples[c] += len;
                    } else if num_samples[c] <= min_channel_len {
                        if num_samples[c] < min_channel_len {
                            channels_for_cur_subframe = 0;
                            min_channel_len = num_samples[c];
                        }
                        channels_for_cur_subframe += 1;
                    }
                }
                if min_channel_len >= FRAME_SAMPLES {
                    break;
                }
            }
            // Post-processing transform, dynamic range gain, trims.
            if channels > 1 {
                let present = self.noise.below(4) == 0;
                w.put(1, present as u32);
                if present {
                    w.put(1, 1);
                    w.put(16, self.noise.next() as u32);
                }
            }
            w.put(8, self.noise.next() as u32);
            let trimmed = self.noise.below(4) == 0;
            w.put(1, trimmed as u32);
            if trimmed {
                for _ in 0..2 {
                    if self.noise.below(2) == 0 {
                        w.put(1, 1);
                        w.put(10, self.noise.next() as u32);
                    } else {
                        w.put(1, 0);
                    }
                }
            }
            // The subframes, in the order `subframe` takes them.
            loop {
                let (mut offset, mut len) = (FRAME_SAMPLES, FRAME_SAMPLES);
                for ch in &self.channels[..channels] {
                    if offset > ch.decoded {
                        offset = ch.decoded;
                        len = ch.subframe_len[ch.cur];
                    }
                }
                let members: Vec<usize> = (0..channels)
                    .filter(|&c| {
                        let ch = &self.channels[c];
                        offset == ch.decoded
                            && ch.cur < ch.num_subframes
                            && len == ch.subframe_len[ch.cur]
                    })
                    .collect();
                assert!(!members.is_empty());
                self.subframe(&mut w, decoder, r, &members, len);
                for &c in &members {
                    let ch = &mut self.channels[c];
                    (ch.decoded, ch.cur) = (ch.decoded + len, ch.cur + 1);
                }
                if self.channels[..channels]
                    .iter()
                    .all(|ch| ch.decoded == FRAME_SAMPLES)
                {
                    break;
                }
            }
            let bits = w.bits;
            set_bits(&mut w.bytes, 0, LENGTH_BITS, bits as u32);
            (w.bytes, bits)
        }

        /// One subframe of `len` samples for `members`, the decoder's
        /// channel indexes: as `subframe`, `scale_factors` and
        /// `coefficients` read it.
        fn subframe(
            &mut self,
            w: &mut Writer,
            decoder: &Decoder,
            r: &Reference,
            members: &[usize],
            len: usize,
        ) {
            let channels = decoder.channels();
            let table_idx = (FRAME_SAMPLES / len).max(1).ilog2() as usize;
            let num_bands = decoder.bands.num_sfb[table_idx];
            // No fill bits, no reserved bit set.
            w.put(1, 0);
            w.put(1, 0);
            // `channel_transform`.
            if channels > 1 {
                w.put(1, 0);
                if members.len() == 2 && self.noise.below(4) == 0 {
                    // A transform, of every band or band by band.
                    w.put(1, 0);
                    if self.noise.below(2) == 0 {
                        w.put(1, 1);
                    } else {
                        w.put(1, 0);
                        for _ in 0..num_bands {
                            w.put(1, self.noise.below(2) as u32);
                        }
                    }
                } else if members.len() == 2 {
                    w.put(1, 1);
                    w.put(1, 0);
                }
            }
            // Coefficients sent, for most channels.
            let transmit: Vec<bool> = members.iter().map(|_| self.noise.below(8) != 0).collect();
            for &t in &transmit {
                w.put(1, t as u32);
            }
            let mut num_vec_coeffs = vec![len; members.len()];
            let mut counted = false;
            if transmit.iter().any(|&t| t) {
                // A count of vector-coded coefficients, at times.
                counted = self.noise.below(4) == 0;
                w.put(1, counted as u32);
                if counted {
                    let num_bits = len.div_ceil(4).max(1).ilog2() + 1;
                    for n in &mut num_vec_coeffs {
                        let quarters = self.noise.below(len / 4 + 1);
                        w.put(num_bits, quarters as u32);
                        *n = quarters << 2;
                    }
                }
                // Quantisation step: a 6-bit signed value, at times an escape.
                let step = self.noise.below(64) as i32 - 32;
                w.put(6, step as u32);
                if step == -32 || step == 31 {
                    while self.noise.below(4) == 0 {
                        w.put(5, 31);
                    }
                    w.put(5, self.noise.below(31) as u32);
                }
                if members.len() > 1 {
                    // Per-channel modifiers.
                    let modifier_len = self.noise.below(8) as u32;
                    w.put(3, modifier_len);
                    for _ in members {
                        if self.noise.below(4) == 0 {
                            w.put(1, 1);
                            if modifier_len > 0 {
                                w.put(modifier_len, self.noise.next() as u32);
                            }
                        } else {
                            w.put(1, 0);
                        }
                    }
                }
                // `scale_factors`.
                for &c in members {
                    let sent = self.channels[c].cur == 0 || {
                        let bit = self.noise.below(4) != 0;
                        w.put(1, bit as u32);
                        bit
                    };
                    if !sent {
                        continue;
                    }
                    let target = 1 - self.channels[c].scale_factor_idx;
                    if self.channels[c].reuse_sf {
                        // Runs over the scale factors of the subframe before.
                        let mut band = 0;
                        while band < num_bands {
                            if self.noise.below(4) == 0 {
                                w.code(&r.scale_rl, 1);
                                break;
                            }
                            let max_run = num_bands - 1 - band;
                            band += if self.noise.below(4) == 0 {
                                // The escape: a 14-bit run, level and sign.
                                let run = self.noise.below(max_run.min(63) + 1) as u32;
                                let level = (self.noise.next() >> 56) as u32;
                                w.code(&r.scale_rl, 0);
                                w.put(14, level << 6 | run << 1 | self.noise.below(2) as u32);
                                run as usize
                            } else {
                                let runs: Vec<usize> = (2..SCALE_RL_RUN.len())
                                    .filter(|&i| usize::from(SCALE_RL_RUN[i]) <= max_run)
                                    .collect();
                                let symbol = runs[self.noise.below(runs.len())];
                                w.code(&r.scale_rl, symbol as i32);
                                w.put(1, self.noise.below(2) as u32);
                                usize::from(SCALE_RL_RUN[symbol])
                            };
                            band += 1;
                        }
                    } else {
                        // A step, then a scale factor per band.
                        w.put(2, self.noise.below(4) as u32);
                        for _ in 0..num_bands {
                            w.draw(&mut self.noise, &r.scale);
                        }
                    }
                    let ch = &mut self.channels[c];
                    ch.scale_factor_idx = target;
                    ch.reuse_sf = true;
                }
            }
            // `coefficients`.
            for (i, _) in members.iter().enumerate() {
                if transmit[i] {
                    self.coefficients(w, r, len, num_vec_coeffs[i], counted);
                }
            }
        }

        /// `coefficients` for one channel: `num_vec_coeffs` vector-coded
        /// coefficients (`counted`: that count was sent), then run-level
        /// coded ones up to the end of the subframe.
        fn coefficients(
            &mut self,
            w: &mut Writer,
            r: &Reference,
            len: usize,
            num_vec_coeffs: usize,
            counted: bool,
        ) {
            let table = self.noise.below(2);
            let coef = &r.coef[table];
            let runs: &[u16] = if table == 1 { &COEF1_RUN } else { &COEF0_RUN };
            w.put(1, table as u32);
            let mut rl_mode = false;
            let mut cur = 0;
            let mut num_zeros = 0;
            while (counted || !rl_mode) && cur + 3 < num_vec_coeffs {
                let mut vals = [0u32; 4];
                let idx = w.draw(&mut self.noise, &r.vec4);
                if idx < 0 {
                    // Two pairs, each in a code or in two single values.
                    for i in [0, 2] {
                        let idx = w.draw(&mut self.noise, &r.vec2);
                        if idx < 0 {
                            for v in &mut vals[i..i + 2] {
                                let x = w.draw(&mut self.noise, &r.vec1);
                                *v = if x as usize == VEC1.len() - 1 {
                                    x as u32 + put_large(w, &mut self.noise)
                                } else {
                                    x as u32
                                };
                            }
                        } else {
                            vals[i..i + 2]
                                .copy_from_slice(&[(idx >> 4) as u32, (idx & 0xf) as u32]);
                        }
                    }
                } else {
                    vals = [
                        (idx >> 12) as u32,
                        ((idx >> 8) & 0xf) as u32,
                        ((idx >> 4) & 0xf) as u32,
                        (idx & 0xf) as u32,
                    ];
                }
                for &v in &vals {
                    if v != 0 {
                        // The sign, read once the group's codes are.
                        w.put(1, self.noise.below(2) as u32);
                        num_zeros = 0;
                    } else {
                        num_zeros += 1;
                        rl_mode |= num_zeros > len >> 8;
                    }
                    cur += 1;
                }
            }
            let esc_len = (len - 1).max(1).ilog2() + 1;
            let mut offset = cur;
            while offset < len {
                // The end of the coefficients, as late as in dense subframes.
                let code = loop {
                    let code = Writer::pick(&mut self.noise, coef);
                    if code != 1 || self.noise.below(4) == 0 {
                        break code;
                    }
                };
                w.code(coef, code);
                if code > 1 {
                    // A run, then the level's sign.
                    offset += usize::from(runs[code as usize]);
                    w.put(1, self.noise.below(2) as u32);
                } else if code == 1 {
                    // The end of the channel's coefficients.
                    break;
                } else {
                    // An escape: a value, an optional run, the sign.
                    put_large(w, &mut self.noise);
                    match self.noise.below(4) {
                        0 => w.put(1, 0),
                        1 | 2 => {
                            // A short run.
                            let extra = self.noise.below(4);
                            w.put(1, 1);
                            w.put(1, 0);
                            w.put(2, extra as u32);
                            offset += extra + 1;
                        }
                        _ => {
                            // A long run, or a broken escape.
                            w.put(1, 1);
                            w.put(1, 1);
                            if self.noise.below(8) == 0 {
                                // A broken escape ends the coefficients.
                                w.put(1, 1);
                                break;
                            }
                            let extra = self.noise.below(len);
                            w.put(1, 0);
                            w.put(esc_len, extra as u32);
                            offset += extra + 4;
                        }
                    }
                    w.put(1, self.noise.below(2) as u32);
                }
                offset += 1;
            }
        }
    }

    /// FNV-1a of a decode's samples: decoders of different versions, or
    /// on different runs, give the same.
    fn checksum(samples: &[i16]) -> u64 {
        samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            })
    }

    /// Synthetic streams, mono and stereo at every sample rate: every frame
    /// decodes to a frame of samples, and the samples are what they were.
    #[test]
    fn synthetic_streams_decode() {
        let r = reference();
        let mut noise = Noise(0x3c6e_f372_fe94_f82b);
        let mut sums = Vec::new();
        for channels in [1, 2] {
            for rate in [24_000, 32_000, 44_100, 48_000] {
                let mut decoder = Decoder::new(channels, rate);
                let mut stream = Stream::new(noise.next() | 1);
                let mut pcm = Vec::new();
                for _ in 0..64 {
                    let (data, bits) = stream.frame(&decoder, &r);
                    decoder
                        .decode(&data, bits, &mut pcm)
                        .unwrap_or_else(|e| panic!("{channels} channels, {rate} Hz: {e}"));
                }
                assert_eq!(pcm.len(), 64 * FRAME_SAMPLES * channels);
                let sum = checksum(&pcm);
                println!("{channels} channels, {rate} Hz: checksum {sum:x}");
                sums.push(sum);
                decoder.flush(&mut pcm);
            }
        }
        // What the decoder gave before its lookup tables, gain table and
        // shared band layouts, on the host (aarch64 macOS) and under Wine
        // (x86-64 Windows) alike. A change that alters the output fails
        // here; one that only alters libm's last bits might too, so check
        // which before updating them.
        assert_eq!(
            sums,
            [
                0x5af9_b94f_8a2e_42bf,
                0x63f4_4ba5_a0cc_e83e,
                0x97ff_4da1_19f2_d66b,
                0x1c66_0ded_54ab_c1a8,
                0xd2bb_728d_248c_b538,
                0x34e6_3be4_49b7_4f6d,
                0x2e09_f4d2_f033_dfbb,
                0x02bb_1ee0_4425_7608,
            ]
        );
    }

    /// Release benchmark of decoding synthetic streams, mono and stereo:
    /// `cargo test --release -p gdk-formats decode_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn decode_throughput() {
        let r = reference();
        for channels in [1, 2] {
            let mut decoder = Decoder::new(channels, 48_000);
            let mut stream = Stream::new(0xa54f_f53a_5f1d_05f7);
            let frames: Vec<(Vec<u8>, usize)> =
                (0..512).map(|_| stream.frame(&decoder, &r)).collect();
            let mut pcm = Vec::new();
            let mut best = f64::MAX;
            for _ in 0..5 {
                decoder.reset();
                pcm.clear();
                let started = std::time::Instant::now();
                for (data, bits) in &frames {
                    decoder.decode(data, *bits, &mut pcm).unwrap();
                }
                best = best.min(started.elapsed().as_secs_f64() * 1e6 / frames.len() as f64);
            }
            println!(
                "{channels} channels: {best:.1} µs per frame ({} bits on average), checksum {:016x}",
                frames.iter().map(|f| f.1).sum::<usize>() / frames.len(),
                checksum(&pcm)
            );
        }
    }

    // The Huffman lookup tables, against the binary search they replaced.

    /// Left-aligned code, length, symbol, as `Vlc::new` hands them out.
    type CodeList = Vec<(u32, u8, i32)>;

    /// The seven tables: each `Vlc` with the codes the binary search ran on.
    fn vlcs() -> Vec<(&'static str, &'static Vlc, CodeList)> {
        let Reference {
            scale,
            scale_rl,
            coef,
            vec4,
            vec2,
            vec1,
        } = reference();
        let [coef0, coef1] = coef;
        let c = codes();
        vec![
            ("scale", &c.scale, scale),
            ("scale_rl", &c.scale_rl, scale_rl),
            ("coef[0]", &c.coef[0], coef0),
            ("coef[1]", &c.coef[1], coef1),
            ("vec4", &c.vec4, vec4),
            ("vec2", &c.vec2, vec2),
            ("vec1", &c.vec1, vec1),
        ]
    }

    /// What `Vlc::read` did before the lookup tables, on the 32 bits read a
    /// byte at a time as they were: a binary search for the last code that
    /// is at most them. Gives the symbol and the bit after the code.
    fn read_by_search(codes: &[(u32, u8, i32)], bits: &mut Bits) -> (i32, usize) {
        let v = bits.peek32_by_bytes();
        let i = codes.partition_point(|c| c.0 <= v) - 1;
        let (_, len, symbol) = codes[i];
        bits.pos += len as usize;
        (symbol, bits.pos)
    }

    /// Every prefix of every table. A code is at most 22 bits, so the first
    /// bits of a word decide what it decodes to: each of the 2^longest is
    /// tried, over noise, at every bit of a byte, and the lookup tables
    /// give the binary search's symbol and length.
    #[test]
    fn vlc_tables_match_the_binary_search_on_every_prefix() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for (name, vlc, codes) in vlcs() {
            let longest = u32::from(codes.iter().map(|c| c.1).max().unwrap());
            let mut data = [0u8; 8];
            for prefix in 0..1u64 << longest {
                let word = prefix << (32 - longest) | noise.next() & ((1 << (32 - longest)) - 1);
                let at = (prefix & 7) as usize;
                // The word from bit `at` on.
                data.copy_from_slice(&(word << (32 - at as u64)).to_be_bytes());
                let mut expected = Bits {
                    data: &data,
                    pos: at,
                    end: 64,
                };
                let mut actual = Bits {
                    data: &data,
                    pos: at,
                    end: 64,
                };
                let (symbol, pos) = read_by_search(&codes, &mut expected);
                assert_eq!(
                    vlc.read(&mut actual),
                    symbol,
                    "{name}, word {word:032b}, bit {at}"
                );
                assert_eq!(actual.pos, pos, "{name}, word {word:032b}, bit {at}");
            }
        }
    }

    /// Noise read at every bit up to past its end, where the zeros past the
    /// data complete the word: the same symbols and lengths as the binary
    /// search.
    #[test]
    fn vlc_tables_match_the_binary_search_on_noise() {
        let mut noise = Noise(0xd1b5_4a32_d192_ed03);
        for (name, vlc, codes) in vlcs() {
            for len in [0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 64, 2048] {
                let data = noise.bytes(len, 0);
                for pos in 0..len * 8 + 40 {
                    let mut expected = Bits {
                        data: &data,
                        pos,
                        end: len * 8,
                    };
                    let mut actual = Bits {
                        data: &data,
                        pos,
                        end: len * 8,
                    };
                    assert_eq!(
                        (vlc.read(&mut actual), actual.pos),
                        read_by_search(&codes, &mut expected),
                        "{name}, {} bytes, bit {pos}",
                        data.len()
                    );
                }
            }
        }
    }

    /// The 8-byte load of `peek32` gives what the five single bytes do, at
    /// every bit of data of many lengths and up to past the end.
    #[test]
    fn peek32_loads_eight_bytes_like_five() {
        let mut noise = Noise(0x6a09_e667_f3bc_c908);
        for len in 0..24 {
            let data = noise.bytes(len, 0);
            for pos in 0..len * 8 + 40 {
                let bits = Bits {
                    data: &data,
                    pos,
                    end: len * 8,
                };
                assert_eq!(
                    bits.peek32(),
                    bits.peek32_by_bytes(),
                    "{} bytes, bit {pos}",
                    data.len()
                );
            }
        }
        let data = noise.bytes(64, 0);
        for pos in [data.len() * 8 + 100, usize::MAX / 2, usize::MAX - 64] {
            let bits = Bits {
                data: &data,
                pos,
                end: 0,
            };
            assert_eq!(bits.peek32(), 0);
        }
    }

    /// The tables' shapes: the primary width is the one leaving the fewest
    /// entries (the primary table counted twice: every symbol reads it):
    /// 16,202 entries of 8 bytes in all, built once.
    #[test]
    fn vlc_tables_are_as_small_as_designed() {
        let shapes: Vec<(&str, usize, usize)> = vlcs()
            .iter()
            .map(|&(name, vlc, ref codes)| {
                let cost = |bits: u32| entry_count(codes, bits) + (1usize << bits);
                let longest = u32::from(codes.iter().map(|c| c.1).max().unwrap());
                assert!(
                    (1..=longest).all(|bits| cost(vlc.bits) <= cost(bits)),
                    "{name}: primary width {}",
                    vlc.bits
                );
                assert_eq!(vlc.table.len(), entry_count(codes, vlc.bits), "{name}");
                (name, 1 << vlc.bits, vlc.table.len())
            })
            .collect();
        assert_eq!(
            shapes,
            [
                ("scale", 512, 1536),
                ("scale_rl", 1024, 3264),
                ("coef[0]", 1024, 3742),
                ("coef[1]", 2048, 6520),
                ("vec4", 128, 478),
                ("vec2", 128, 334),
                ("vec1", 64, 328),
            ]
        );
    }

    /// Release benchmark of a lookup per code over streams the codes fit,
    /// the binary search the tables replace against the tables:
    /// `cargo test --release -p gdk-formats vlc_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn vlc_throughput() {
        let mut noise = Noise(0xbb67_ae85_84ca_a73b);
        let count = 4096;
        for (name, vlc, codes) in vlcs() {
            // A stream of `count` codes a source the code fits would send.
            let mut w = Writer::new();
            for _ in 0..count {
                w.draw(&mut noise, &codes);
            }
            let (data, bits) = (w.bytes, w.bits);
            let by_search = || {
                let mut b = Bits {
                    data: &data,
                    pos: 0,
                    end: bits,
                };
                let mut sum = 0u64;
                for _ in 0..count {
                    sum = sum.wrapping_add(read_by_search(&codes, &mut b).0 as u64);
                }
                sum
            };
            let by_table = || {
                let mut b = Bits {
                    data: &data,
                    pos: 0,
                    end: bits,
                };
                let mut sum = 0u64;
                for _ in 0..count {
                    sum = sum.wrapping_add(vlc.read(&mut b) as u64);
                }
                sum
            };
            assert_eq!(by_search(), by_table());
            // The best of three rounds of reading the stream a hundred
            // times, in nanoseconds per code.
            fn time(read: &dyn Fn() -> u64, count: u32) -> f64 {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    let mut sum = 0;
                    for _ in 0..100 {
                        sum ^= read();
                    }
                    std::hint::black_box(sum);
                    best = best.min(started.elapsed().as_secs_f64() * 1e9 / f64::from(100 * count));
                }
                best
            }
            let (before, after) = (time(&by_search, count), time(&by_table, count));
            println!(
                "{name:8}: {before:5.1} ns a code by binary search, {after:4.1} ns by table, {:.1}x",
                before / after
            );
        }
    }

    /// A table with a slot that holds no code (none here: every code is
    /// complete) ends the frame as an overread rather than reading on
    /// without moving.
    #[test]
    fn empty_entry_marks_overread_instead_of_spinning() {
        // Primary EMPTY entry (len = 0, bits = 0).
        let primary_empty = Vlc {
            table: vec![Entry::EMPTY; 2],
            bits: 1,
            codes: Vec::new(),
        };
        let data = [0u8; 8];
        let mut bits = Bits {
            data: &data,
            pos: 0,
            end: 64,
        };
        assert_eq!(primary_empty.read(&mut bits), 0);
        assert!(bits.overread());

        // Sub-table EMPTY entry (primary points to a sub-table holding EMPTY).
        let sub_empty = Vlc {
            table: vec![
                Entry {
                    value: 2,
                    len: 0,
                    bits: 1,
                },
                Entry::EMPTY,
                Entry::EMPTY,
                Entry::EMPTY,
            ],
            bits: 1,
            codes: Vec::new(),
        };
        let mut bits = Bits {
            data: &data,
            pos: 0,
            end: 64,
        };
        assert_eq!(sub_empty.read(&mut bits), 0);
        assert!(bits.overread());
    }

    /// `Decoder::new`'s band layout as it was worked out for each decoder,
    /// before the shared tables.
    fn bands_reference(sample_rate: u32) -> ScaleFactorBands {
        let rate = match sample_rate {
            r if r > 44_100 => 48_000,
            r if r > 32_000 => 44_100,
            r if r > 24_000 => 32_000,
            _ => 24_000,
        };
        let mut sfb_offsets = [[0usize; MAX_BANDS + 1]; BLOCK_SIZES];
        let mut num_sfb = [0usize; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            let subframe_len = FRAME_SAMPLES >> i;
            let offsets = &mut sfb_offsets[i];
            let mut band = 1;
            for &freq in CRITICAL_FREQ.iter().take(MAX_BANDS - 1) {
                if offsets[band - 1] >= subframe_len {
                    break;
                }
                let offset = ((subframe_len * 2 * freq as usize) / rate + 2) & !3;
                if offset > offsets[band - 1] {
                    offsets[band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
            }
            offsets[band - 1] = subframe_len;
            num_sfb[i] = band - 1;
        }
        let mut sf_offsets = [[[0usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            for b in 0..num_sfb[i] {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                for x in 0..BLOCK_SIZES {
                    let mut v = 0;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v;
                }
            }
        }
        ScaleFactorBands {
            num_sfb,
            sfb_offsets,
            sf_offsets,
        }
    }

    /// A decoder of any rate, the four XMA has and those between, gets the
    /// band layout it used to work out for itself.
    #[test]
    fn shared_band_layouts_match_the_ones_decoders_worked_out() {
        let rates = [0, 8_000, 24_000, 24_001, 32_000, 32_001, 44_100, 44_101];
        for rate in rates.into_iter().chain([48_000, 96_000, u32::MAX]) {
            let decoder = Decoder::new(1, rate);
            let old = bands_reference(rate);
            assert_eq!(decoder.bands.num_sfb, old.num_sfb, "{rate} Hz");
            assert_eq!(decoder.bands.sfb_offsets, old.sfb_offsets, "{rate} Hz");
            assert_eq!(decoder.bands.sf_offsets, old.sf_offsets, "{rate} Hz");
        }
    }

    /// The gain table holds what `powf` gives, bit for bit, and exponents
    /// outside it are worked out as before.
    #[test]
    fn quant_gains_match_powf_bit_for_bit() {
        let table = quant_table();
        for exp in QUANT_MIN - 200..QUANT_MIN + QUANT_LEN as i32 + 200 {
            let direct = 10f32.powf(exp as f32 / 20.0);
            assert_eq!(quant(table, exp).to_bits(), direct.to_bits(), "{exp}");
        }
        for exp in [i32::MIN, i32::MIN + 1, i32::MAX] {
            let direct = 10f32.powf(exp as f32 / 20.0);
            assert_eq!(quant(table, exp).to_bits(), direct.to_bits(), "{exp}");
        }
    }
}
