//! The sample-rate converter behind the audio decoder's converting kinds
//! (`xapu.dll`: Opus decoded then converted, or float PCM converted).
//!
//! A stream's converter reads `pitch` input frames per output frame, the
//! pitch moving toward each command's target by the command's ramp per
//! output frame (no ramp: straight to the target). Converted frames are
//! given out in whole outputs of the connection's size, or all there is
//! (at most one output) with a flush.
//!
//! Kept apart from [`super::apu`], which is Windows-only, so the arithmetic
//! is tested on the host too.
//
// Inferred, not known: the pitch range (1/8 to 8), the packing of the
// result's state data, a flush giving out at most one output per command,
// and a partial deinterleaved output keeping its second channel at the
// output size.
// shortcut: linear interpolation, not the hardware's filter.

use std::collections::VecDeque;

/// The result's state (`state` of a process result).
pub(crate) const OUTPUT_READY: u32 = 1;
pub(crate) const NEED_MORE_INPUT: u32 = 2;
pub(crate) const MORE_OUTPUT_AVAILABLE: u32 = 4;

/// The pitches the converter takes (1/8 to 8).
const PITCHES: std::ops::RangeInclusive<f32> = 0.125..=8.0;
/// Whole outputs a stream converts ahead of the title; past them its input
/// waits unconverted.
const HELD_OUTPUTS: usize = 8;
/// Input frames a stream holds unconverted (a second at 48 kHz); a
/// command's frames past them are dropped ([`Converter::taken`]).
pub(crate) const HELD_INPUT_FRAMES: usize = 48_000;

/// Whether the converting kinds are served (`MACBOX_APU_CONVERT=0`: they
/// are refused with `E_NOTIMPL`, as before).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_on(std::env::var("MACBOX_APU_CONVERT").ok().as_deref()))
}

/// A switch that is on unless set to `0` or `off`.
fn switch_on(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim(), "0" | "off"))
}

/// What one command gave out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Given {
    pub frames: u32,
    pub output_length: u32,
    pub state: u32,
    pub state_data: u64,
}

/// A stream's sample-rate converter.
///
/// What it holds is bounded: converted frames up to [`HELD_OUTPUTS`]
/// outputs (`run` stops there; the rest of the input waits), input up to
/// [`HELD_INPUT_FRAMES`]. Input frames that do not fit are dropped, the
/// newest: they count as taken (the command succeeds), are neither
/// converted nor kept, and the first drop of a stream and every doubling of
/// its total are logged.
pub(crate) struct Converter {
    channels: usize,
    start_pitch: f32,
    pub(crate) pitch: f32,
    /// Input frames not used up yet (interleaved, from `input_head` on),
    /// and where in them the next output frame is read.
    input: Vec<f32>,
    input_head: usize,
    pos: f64,
    /// Converted frames not given out yet (interleaved).
    output: VecDeque<f32>,
    /// Input frames dropped since activation or the last reset.
    dropped: u64,
}

/// A pitch the converter takes: `value` clamped to [`PITCHES`], or
/// `otherwise` when it is no finite number.
fn pitch(value: f32, otherwise: f32) -> f32 {
    if value.is_finite() {
        value.clamp(*PITCHES.start(), *PITCHES.end())
    } else {
        otherwise
    }
}

impl Converter {
    pub(crate) fn new(channels: usize, start_pitch: f32) -> Converter {
        let start_pitch = pitch(start_pitch, 1.0);
        Converter {
            channels,
            start_pitch,
            pitch: start_pitch,
            input: Vec::new(),
            input_head: 0,
            pos: 0.0,
            output: VecDeque::new(),
            dropped: 0,
        }
    }

    /// Back to as activated.
    pub(crate) fn reset(&mut self) {
        self.pitch = self.start_pitch;
        self.input.clear();
        self.input_head = 0;
        self.pos = 0.0;
        self.output.clear();
        self.dropped = 0;
    }

    pub(crate) fn input_frames(&self) -> usize {
        (self.input.len() - self.input_head) / self.channels
    }

    pub(crate) fn output_frames(&self) -> usize {
        self.output.len() / self.channels
    }

    /// Of a command's `frames` input frames, how many the held input takes
    /// (the first ones); the others are dropped, counted and logged.
    fn taken(&mut self, frames: usize) -> usize {
        let fit = HELD_INPUT_FRAMES
            .saturating_sub(self.input_frames())
            .min(frames);
        let dropped = (frames - fit) as u64;
        if dropped > 0 {
            let before = self.dropped;
            self.dropped += dropped;
            if before == 0 || (before + 1).ilog2() != (self.dropped + 1).ilog2() {
                tracing::warn!(
                    dropped,
                    total = self.dropped,
                    held = HELD_INPUT_FRAMES,
                    "audio converter: input frames dropped, a second of input held unconverted"
                );
            }
        }
        fit
    }

    /// Takes interleaved frames (decoded Opus).
    pub(crate) fn push_frames(&mut self, samples: &[f32]) {
        let fit = self.taken(samples.len() / self.channels);
        self.input
            .extend_from_slice(&samples[..fit * self.channels]);
    }

    /// Takes the title's float PCM, interleaved or (stereo) one channel
    /// after the other; a trailing partial frame is ignored.
    pub(crate) fn push_pcm(&mut self, bytes: &[u8], deinterleaved: bool) {
        let channels = self.channels;
        let samples = bytes.as_chunks::<4>().0;
        let count = samples.len() / channels;
        let fit = self.taken(count);
        self.input.reserve(fit * channels);
        if deinterleaved && channels == 2 {
            for i in 0..fit {
                self.input.push(f32::from_le_bytes(samples[i]));
                self.input.push(f32::from_le_bytes(samples[count + i]));
            }
        } else {
            let take = samples[..fit * channels].iter();
            self.input.extend(take.map(|b| f32::from_le_bytes(*b)));
        }
    }

    /// Converts as far as the input reaches while fewer than `max_held`
    /// frames wait to be given out; returns the input frames used up.
    ///
    /// An output frame between two input frames needs both, so the last
    /// input frame waits for the next command's, unless the frame falls on
    /// it exactly or `flush` is set (the stream's end: the last frame is
    /// held past it). A target that is no finite number keeps the pitch; a
    /// ramp that is none, or no finite number, goes straight to the target
    /// before the first frame.
    pub(crate) fn run(&mut self, target: f32, ramp: f32, flush: bool, max_held: usize) -> usize {
        let channels = self.channels;
        let target = pitch(target, self.pitch);
        let ramp = if ramp.is_finite() { ramp.abs() } else { 0.0 };
        if ramp == 0.0 {
            self.pitch = target;
        }
        let active = &self.input[self.input_head..];
        let frames = active.len() / channels;
        while self.output.len() / channels < max_held {
            let i = self.pos as usize;
            let t = (self.pos - i as f64) as f32;
            let ready = i + 1 < frames || (i < frames && (t == 0.0 || flush));
            if !ready {
                break;
            }
            for c in 0..channels {
                let a = active[i * channels + c];
                let b = if i + 1 < frames {
                    active[(i + 1) * channels + c]
                } else {
                    a
                };
                self.output
                    .push_back(if t == 0.0 { a } else { a + (b - a) * t });
            }
            self.pos += f64::from(self.pitch);
            if ramp != 0.0 {
                self.pitch = if self.pitch < target {
                    (self.pitch + ramp).min(target)
                } else {
                    (self.pitch - ramp).max(target)
                };
            }
        }
        let used = (self.pos as usize).min(frames);
        self.input_head += used * channels;
        self.pos -= used as f64;
        self.compact_input();
        used
    }

    /// Reclaims the used-up front of the input without moving it on every
    /// command: at once when all is used, else once half of it is.
    fn compact_input(&mut self) {
        if self.input_head == 0 {
            return;
        }
        let remaining = self.input.len() - self.input_head;
        if remaining == 0 {
            self.input.clear();
            self.input_head = 0;
        } else if self.input_head * 2 >= self.input.len() {
            self.input.copy_within(self.input_head.., 0);
            self.input.truncate(remaining);
            self.input_head = 0;
        }
    }

    /// One command: its input frames (already pushed) converted, and one
    /// whole output of `chunk` frames written to `out` once there is one
    /// (with `flush`, all there is, up to one output).
    pub(crate) fn convert(
        &mut self,
        target: f32,
        ramp: f32,
        flush: bool,
        chunk: usize,
        deinterleaved: bool,
        out: &mut [u8],
    ) -> Given {
        let channels = self.channels;
        let used = self.run(
            target,
            ramp,
            flush,
            chunk.max(1).saturating_mul(HELD_OUTPUTS),
        );
        let deinterleaved = deinterleaved && channels == 2;
        let ready = self.output_frames();
        let mut give = if ready >= chunk {
            chunk
        } else if flush {
            ready
        } else {
            0
        };
        // Room: a deinterleaved output has its second channel at `chunk`.
        let room = out.len() / 4;
        give = give.min(if deinterleaved {
            room.saturating_sub(chunk).min(chunk)
        } else {
            room / channels
        });
        let (out, _) = out.as_chunks_mut::<4>();
        let mut samples = self.output.drain(..give * channels);
        if deinterleaved {
            for i in 0..give {
                if let (Some(l), Some(r)) = (samples.next(), samples.next()) {
                    out[i] = l.to_le_bytes();
                    out[chunk + i] = r.to_le_bytes();
                }
            }
        } else {
            for (dst, sample) in out.iter_mut().zip(samples.by_ref()) {
                *dst = sample.to_le_bytes();
            }
        }
        drop(samples);
        let left = self.output_frames();
        let output_length = match (give, deinterleaved) {
            (0, _) => 0,
            (_, true) => (chunk + give) * 4,
            _ => give * channels * 4,
        };
        // More output: a whole one, or with a flush whatever is left.
        let more = left >= chunk.max(1) || (flush && left > 0);
        let state = (u32::from(give > 0) * OUTPUT_READY)
            | if more {
                MORE_OUTPUT_AVAILABLE
            } else {
                NEED_MORE_INPUT
            };
        // As u16s: converted frames kept, input frames used by this
        // command, (unused), input frames kept unconverted.
        let kept = self.input_frames() as u64;
        let state_data =
            (left as u64).min(0xffff) | (used as u64).min(0xffff) << 16 | kept.min(0xffff) << 48;
        Given {
            frames: give as u32,
            output_length: output_length as u32,
            state,
            state_data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn output(c: &Converter) -> Vec<f32> {
        c.output.iter().copied().collect()
    }

    #[test]
    fn switches_are_on_unless_off() {
        assert!(switch_on(None));
        assert!(switch_on(Some("1")));
        assert!(!switch_on(Some("0")));
        assert!(!switch_on(Some(" off ")));
    }

    #[test]
    fn the_converter_follows_its_pitch() {
        // Pitch 1: the input as it is, none held back (each frame falls on
        // an input frame).
        let mut c = Converter::new(1, 1.0);
        c.input.extend((0..100).map(|i| i as f32));
        assert_eq!(c.run(1.0, 0.0, false, usize::MAX), 100);
        assert_eq!(output(&c), (0..100).map(|i| i as f32).collect::<Vec<_>>());
        // Pitch 2: every other frame; half as many.
        let mut c = Converter::new(2, 2.0);
        c.input
            .extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
        c.run(2.0, 0.0, false, usize::MAX);
        assert_eq!(c.output_frames(), 100);
        assert_eq!((c.output[2], c.output[3]), (2.0, -2.0));
        // Pitch 0.5: between frames, twice as many; the last input frame
        // waits for the next one, or for a flush, which holds it.
        let mut c = Converter::new(1, 0.5);
        c.input.extend([0.0, 1.0, 2.0]);
        assert_eq!(c.run(0.5, 0.0, false, usize::MAX), 2);
        assert_eq!(output(&c), [0.0, 0.5, 1.0, 1.5, 2.0]);
        assert_eq!(c.input_frames(), 1);
        c.input.push(3.0);
        c.run(0.5, 0.0, false, usize::MAX);
        assert_eq!(output(&c), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);
        c.run(0.5, 0.0, true, usize::MAX);
        assert_eq!(output(&c), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0]);
        assert_eq!(c.input_frames(), 0, "a flush uses all the input");
        // A ramp moves the pitch by its rate per output frame, up to the
        // target; no ramp goes straight there.
        let mut c = Converter::new(1, 1.0);
        c.input.extend(std::iter::repeat_n(0.0, 50));
        c.run(1.5, 0.01, false, usize::MAX);
        assert!(c.pitch > 1.3 && c.pitch < 1.5, "{}", c.pitch);
        c.input.extend(std::iter::repeat_n(0.0, 500));
        c.run(1.5, 0.01, false, usize::MAX);
        assert_eq!(c.pitch, 1.5);
        c.run(0.75, 0.0, false, usize::MAX);
        assert_eq!(c.pitch, 0.75);
        // Pitches outside 1/8 to 8 are taken to the nearest.
        assert_eq!(Converter::new(1, 20.0).pitch, 8.0);
        assert_eq!(Converter::new(1, 0.0).pitch, 0.125);
        assert_eq!(Converter::new(1, f32::NAN).pitch, 1.0);
    }

    /// Every input frame comes out once at pitch 1, however the input is
    /// split into commands, with the last flushed.
    #[test]
    fn no_frame_is_lost_at_pitch_one() {
        let mut c = Converter::new(2, 1.0);
        let input: Vec<f32> = (0..1000).flat_map(|i| [i as f32, 0.5 - i as f32]).collect();
        for part in input.chunks(2 * 77) {
            c.push_frames(part);
            c.run(1.0, 0.0, false, usize::MAX);
        }
        c.run(1.0, 0.0, true, usize::MAX);
        assert_eq!(output(&c), input);
    }

    /// Converted frames stop at what may be held, the rest of the input
    /// waiting; input past a second is dropped, counted, and not kept.
    #[test]
    fn the_converter_holds_bounded_input_and_output() {
        // Pitch 1/8: eight output frames per input frame, at most 16 held.
        let mut c = Converter::new(1, 0.125);
        c.push_frames(&(0..100).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(c.run(0.125, 0.0, false, 16), 2);
        assert_eq!(c.output_frames(), 16);
        assert_eq!(c.input_frames(), 98, "the rest waits unconverted");
        // Taking the outputs out lets the next command convert on.
        c.output.clear();
        assert_eq!(c.run(0.125, 0.0, false, 16), 2);
        assert_eq!(c.output_frames(), 16);
        // The held input is full at a second: the newest frames are dropped.
        let mut c = Converter::new(2, 1.0);
        c.push_frames(&vec![0.0; (HELD_INPUT_FRAMES - 10) * 2]);
        assert_eq!(c.input_frames(), HELD_INPUT_FRAMES - 10);
        c.push_frames(&[1.0; 25 * 2]);
        assert_eq!((c.input_frames(), c.dropped), (HELD_INPUT_FRAMES, 15));
        assert_eq!(c.input[c.input.len() - 1], 1.0);
        c.push_pcm(&[0u8; 5 * 8], false);
        assert_eq!((c.input_frames(), c.dropped), (HELD_INPUT_FRAMES, 20));
        c.reset();
        assert_eq!((c.dropped, c.input_frames()), (0, 0));
    }

    /// A ramp or a target that is no number leaves the pitch a pitch.
    #[test]
    fn the_converter_takes_no_ramp_that_is_no_number() {
        for ramp in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut c = Converter::new(1, 1.0);
            c.input.extend(std::iter::repeat_n(0.0, 10));
            c.run(2.0, ramp, false, usize::MAX);
            assert_eq!(c.pitch, 2.0, "ramp {ramp}: straight to the target");
            c.input.extend(std::iter::repeat_n(0.0, 10));
            c.run(f32::NAN, 0.0, false, usize::MAX);
            assert_eq!(c.pitch, 2.0, "a target that is no number keeps the pitch");
            assert!(c.pos.is_finite());
        }
    }

    #[test]
    fn the_input_is_compacted_lazily_in_place() {
        let mut c = Converter::new(2, 0.5);
        c.push_frames(
            &(0..8)
                .flat_map(|f| [f as f32, -(f as f32)])
                .collect::<Vec<_>>(),
        );
        let capacity = c.input.capacity();
        // Seven frames used, one waiting: moved to the front.
        assert_eq!(c.run(0.5, 0.0, false, usize::MAX), 7);
        assert_eq!((c.input_head, &c.input[..]), (0, &[7.0, -7.0][..]));
        assert_eq!(c.input.capacity(), capacity);
        // A used front under half the input stays where it is.
        c.input
            .extend((8..20).flat_map(|f| [f as f32, -(f as f32)]));
        c.input_head = 4;
        c.compact_input();
        assert_eq!((c.input_head, c.input_frames()), (4, 11));
        c.reset();
        assert_eq!(
            (c.input_head, c.input_frames(), c.output_frames()),
            (0, 0, 0)
        );
    }

    #[test]
    fn deinterleaved_pcm_is_taken_a_channel_after_the_other() {
        let mut c = Converter::new(2, 1.0);
        let planar: Vec<u8> = [0.0f32, 1.0, 2.0, 10.0, 11.0, 12.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        c.push_pcm(&planar, true);
        assert_eq!(c.input, [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]);
        // Interleaved, a partial frame at the end is ignored.
        let mut c = Converter::new(2, 1.0);
        c.push_pcm(&planar[..20], false);
        assert_eq!(c.input, [0.0, 1.0, 2.0, 10.0]);
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    /// Whole outputs, interleaved and deinterleaved; the state and its
    /// data; a flush gives out the rest, at most an output at a time.
    #[test]
    fn outputs_come_whole_and_a_flush_gives_the_rest() {
        for deinterleaved in [false, true] {
            let mut c = Converter::new(2, 1.0);
            let mut out = vec![0u8; 256 * 2 * 4];
            let frames: Vec<f32> = (0..200).flat_map(|i| [i as f32, -(i as f32)]).collect();
            c.push_frames(&frames);
            // 200 frames: less than an output, kept.
            let g = c.convert(1.0, 0.0, false, 256, deinterleaved, &mut out);
            assert_eq!(
                (g.frames, g.output_length, g.state),
                (0, 0, NEED_MORE_INPUT)
            );
            assert_eq!(g.state_data, 200 | 200 << 16);
            // 400: one output, 144 kept.
            c.push_frames(&frames);
            let g = c.convert(1.0, 0.0, false, 256, deinterleaved, &mut out);
            assert_eq!(g.frames, 256);
            assert_eq!(g.output_length, 256 * 8);
            assert_eq!(g.state, OUTPUT_READY | NEED_MORE_INPUT);
            assert_eq!(g.state_data, 144 | 200 << 16);
            let pcm = floats(&out);
            let frame = |i: usize| {
                if deinterleaved {
                    (pcm[i], pcm[256 + i])
                } else {
                    (pcm[2 * i], pcm[2 * i + 1])
                }
            };
            for i in [0, 1, 199, 200, 255] {
                let v = (i % 200) as f32;
                assert_eq!(frame(i), (v, -v), "frame {i}");
            }
            // 600 more: two outputs ready, one given.
            for _ in 0..3 {
                c.push_frames(&frames);
            }
            let g = c.convert(1.0, 0.0, false, 256, deinterleaved, &mut out);
            assert_eq!(
                (g.frames, g.state),
                (256, OUTPUT_READY | MORE_OUTPUT_AVAILABLE)
            );
            assert_eq!(g.state_data & 0xffff, 488);
            // Flushing: an output, then the 232 left (a partial
            // deinterleaved output keeps its second channel at 256).
            let g = c.convert(1.0, 0.0, true, 256, deinterleaved, &mut out);
            assert_eq!(
                (g.frames, g.state),
                (256, OUTPUT_READY | MORE_OUTPUT_AVAILABLE)
            );
            out.fill(0);
            let g = c.convert(1.0, 0.0, true, 256, deinterleaved, &mut out);
            assert_eq!(
                (g.frames, g.state, g.state_data),
                (232, OUTPUT_READY | NEED_MORE_INPUT, 0)
            );
            let pcm = floats(&out);
            let last = if deinterleaved {
                (pcm[231], pcm[256 + 231])
            } else {
                (pcm[462], pcm[463])
            };
            assert_eq!(last, (199.0, -199.0));
            let want = if deinterleaved {
                (256 + 232) * 4
            } else {
                232 * 8
            };
            assert_eq!(g.output_length, want as u32);
            // Nothing left: nothing given.
            let g = c.convert(1.0, 0.0, true, 256, deinterleaved, &mut out);
            assert_eq!(
                (g.frames, g.output_length, g.state),
                (0, 0, NEED_MORE_INPUT)
            );
        }
    }

    /// An output buffer too small for an output gets what fits, never more.
    #[test]
    fn outputs_fit_the_room_given() {
        let mut c = Converter::new(2, 1.0);
        c.push_frames(&vec![0.25; 600 * 2]);
        let mut small = vec![0u8; 100 * 8];
        let g = c.convert(1.0, 0.0, false, 256, false, &mut small);
        assert_eq!((g.frames, g.output_length), (100, 800));
        // Deinterleaved, the second channel starts at the output size: less
        // room than two of those gives nothing.
        let g = c.convert(1.0, 0.0, false, 256, true, &mut small);
        assert_eq!(g.frames, 0);
        let mut odd = vec![0u8; 256 * 8 + 3];
        let g = c.convert(1.0, 0.0, false, 256, true, &mut odd);
        assert_eq!((g.frames, g.output_length), (256, 256 * 8));
    }
}
