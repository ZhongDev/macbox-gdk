//! The sample-rate converter behind the audio decoder's converting kinds
//! (`xapu.dll`: Opus decoded then converted, or float PCM converted).
//!
//! A stream's converter reads `pitch` input frames per output frame
//! (between input frames by a four-frame Catmull-Rom cubic, or linearly
//! with `MACBOX_APU_SRC=linear`), the pitch moving toward each command's target by the command's ramp per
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
// shortcut: a Catmull-Rom cubic (or linear interpolation), not the
// hardware's filter.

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

/// How the converter reads between input frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Filter {
    /// Straight between the two neighbouring frames, as before.
    Linear,
    /// A Catmull-Rom cubic through the four neighbouring frames: less
    /// imaging and aliasing, one more input frame waiting at the end of
    /// each command.
    Cubic,
}

/// The filter of new streams: `MACBOX_APU_SRC=linear`, or the cubic.
pub(crate) fn filter() -> Filter {
    static FILTER: std::sync::OnceLock<Filter> = std::sync::OnceLock::new();
    *FILTER.get_or_init(|| filter_named(std::env::var("MACBOX_APU_SRC").ok().as_deref()))
}

fn filter_named(value: Option<&str>) -> Filter {
    match value.map(str::trim) {
        Some("linear") => Filter::Linear,
        _ => Filter::Cubic,
    }
}

/// The Catmull-Rom cubic through `y0..y3` at `t` (0 to 1) between `y1` and
/// `y2`: `y1` exactly at 0, and straight lines and constants exactly.
fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + y1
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
    filter: Filter,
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
    /// The last input frame used up, the cubic's frame before the first
    /// one waiting (none yet: a straight line back from the first two).
    prev: Option<[f32; 2]>,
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
    pub(crate) fn new(channels: usize, start_pitch: f32, filter: Filter) -> Converter {
        let start_pitch = pitch(start_pitch, 1.0);
        Converter {
            channels,
            filter,
            start_pitch,
            pitch: start_pitch,
            input: Vec::new(),
            input_head: 0,
            pos: 0.0,
            output: VecDeque::new(),
            dropped: 0,
            prev: None,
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
        self.prev = None;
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
    /// An output frame between two input frames needs both (the cubic
    /// also the frame after them), so the last input frames wait for the
    /// next command's, unless the frame falls on one exactly or `flush` is
    /// set (the stream's end: the last frame is held past it, and the cubic
    /// takes a straight line from the last two to the frame after them). A target that is no finite number keeps the pitch; a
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
        // Input frames an output frame between two needs after the first.
        let after = match self.filter {
            Filter::Linear => 1,
            Filter::Cubic => 2,
        };
        while self.output.len() / channels < max_held {
            let i = self.pos as usize;
            let t = (self.pos - i as f64) as f32;
            let ready = i + after < frames || (i < frames && (t == 0.0 || flush));
            if !ready {
                break;
            }
            for c in 0..channels {
                let at = |k: usize| active[k * channels + c];
                let y1 = at(i);
                // Past the last frame (a flush): that frame, held.
                if t == 0.0 || i + 1 == frames {
                    self.output.push_back(y1);
                    continue;
                }
                let y2 = at(i + 1);
                let sample = if self.filter == Filter::Linear {
                    y1 + (y2 - y1) * t
                } else {
                    let y0 = match (i, self.prev) {
                        (0, Some(prev)) => prev[c],
                        (0, None) => 2.0 * y1 - y2,
                        _ => at(i - 1),
                    };
                    let y3 = if i + 2 < frames {
                        at(i + 2)
                    } else {
                        2.0 * y2 - y1
                    };
                    catmull_rom(y0, y1, y2, y3, t)
                };
                self.output.push_back(sample);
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
        if used > 0 {
            let last = (used - 1) * channels;
            let mut prev = [0.0; 2];
            prev[..channels].copy_from_slice(&active[last..last + channels]);
            self.prev = Some(prev);
        }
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
        let mut c = Converter::new(1, 1.0, Filter::Linear);
        c.input.extend((0..100).map(|i| i as f32));
        assert_eq!(c.run(1.0, 0.0, false, usize::MAX), 100);
        assert_eq!(output(&c), (0..100).map(|i| i as f32).collect::<Vec<_>>());
        // Pitch 2: every other frame; half as many.
        let mut c = Converter::new(2, 2.0, Filter::Linear);
        c.input
            .extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
        c.run(2.0, 0.0, false, usize::MAX);
        assert_eq!(c.output_frames(), 100);
        assert_eq!((c.output[2], c.output[3]), (2.0, -2.0));
        // Pitch 0.5: between frames, twice as many; the last input frame
        // waits for the next one, or for a flush, which holds it.
        let mut c = Converter::new(1, 0.5, Filter::Linear);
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
        let mut c = Converter::new(1, 1.0, Filter::Linear);
        c.input.extend(std::iter::repeat_n(0.0, 50));
        c.run(1.5, 0.01, false, usize::MAX);
        assert!(c.pitch > 1.3 && c.pitch < 1.5, "{}", c.pitch);
        c.input.extend(std::iter::repeat_n(0.0, 500));
        c.run(1.5, 0.01, false, usize::MAX);
        assert_eq!(c.pitch, 1.5);
        c.run(0.75, 0.0, false, usize::MAX);
        assert_eq!(c.pitch, 0.75);
        // Pitches outside 1/8 to 8 are taken to the nearest.
        assert_eq!(Converter::new(1, 20.0, Filter::Linear).pitch, 8.0);
        assert_eq!(Converter::new(1, 0.0, Filter::Linear).pitch, 0.125);
        assert_eq!(Converter::new(1, f32::NAN, Filter::Linear).pitch, 1.0);
    }

    /// Every input frame comes out once at pitch 1, however the input is
    /// split into commands, with the last flushed.
    #[test]
    fn no_frame_is_lost_at_pitch_one() {
        for filter in [Filter::Linear, Filter::Cubic] {
            let mut c = Converter::new(2, 1.0, filter);
            let input: Vec<f32> = (0..1000).flat_map(|i| [i as f32, 0.5 - i as f32]).collect();
            for part in input.chunks(2 * 77) {
                c.push_frames(part);
                c.run(1.0, 0.0, false, usize::MAX);
            }
            c.run(1.0, 0.0, true, usize::MAX);
            assert_eq!(output(&c), input, "{filter:?}");
        }
    }

    #[test]
    fn the_cubic_is_the_default_filter() {
        assert_eq!(filter_named(None), Filter::Cubic);
        assert_eq!(filter_named(Some("cubic")), Filter::Cubic);
        assert_eq!(filter_named(Some(" linear")), Filter::Linear);
    }

    /// The cubic's half-frame taps on an impulse; constants and straight
    /// lines come through exactly, across commands too (the frame before
    /// the first waiting one is kept).
    #[test]
    fn the_cubic_keeps_constants_and_lines_across_commands() {
        let mut c = Converter::new(1, 0.5, Filter::Cubic);
        c.input.extend([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        c.run(0.5, 0.0, true, usize::MAX);
        let mut want = vec![0.0; 16];
        want[3..10].copy_from_slice(&[-0.0625, 0.0, 0.5625, 1.0, 0.5625, 0.0, -0.0625]);
        let got = output(&c);
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-6, "impulse {i}: {g} for {w}");
        }
        for pitch in [0.37f32, 0.73, 1.37] {
            let mut c = Converter::new(1, pitch, Filter::Cubic);
            c.input.extend(std::iter::repeat_n(0.75f32, 64));
            c.run(pitch, 0.0, false, usize::MAX);
            assert!(c.output.iter().all(|s| (s - 0.75).abs() < 1e-6), "{pitch}");
        }
        let mut c = Converter::new(1, 0.75, Filter::Cubic);
        for part in 0..4 {
            c.input.extend((0..10).map(|k| (part * 10 + k) as f32));
            c.run(0.75, 0.0, false, usize::MAX);
        }
        assert!(c.output_frames() > 40);
        for (i, s) in c.output.iter().enumerate() {
            assert!((s - i as f32 * 0.75).abs() < 1e-4, "line {i}: {s}");
        }
    }

    /// The signal-to-error ratio, in dB, of a sine of `hz` converted at
    /// `pitch` in two commands, away from its ends.
    fn snr(filter: Filter, hz: f64, pitch: f32) -> f64 {
        let omega = std::f64::consts::TAU * hz / 48_000.0;
        let mut c = Converter::new(1, pitch, filter);
        for part in [0..512, 512..1024] {
            c.input
                .extend(part.map(|k| (omega * k as f64).sin() as f32));
            c.run(pitch, 0.0, false, usize::MAX);
        }
        let (mut signal, mut error) = (0.0, 0.0);
        let n = c.output.len();
        for (i, &got) in c.output.iter().enumerate().take(n - 4).skip(4) {
            let want = (omega * i as f64 * f64::from(pitch)).sin();
            signal += want * want;
            error += (f64::from(got) - want).powi(2);
        }
        10.0 * (signal / error.max(1e-18)).log10()
    }

    /// Sines converted at pitches that fall between frames: the cubic
    /// keeps them clean where the straight line does not.
    #[test]
    fn the_cubic_converts_sines_cleanly() {
        for (hz, pitch, least) in [
            (2_000.0, 0.73, 50.0),
            (6_000.0, 0.73, 35.0),
            (2_000.0, 1.37, 50.0),
        ] {
            let cubic = snr(Filter::Cubic, hz, pitch);
            assert!(cubic >= least, "{hz} Hz at {pitch}: {cubic:.1} dB");
        }
        let linear = snr(Filter::Linear, 2_000.0, 0.73);
        assert!(linear < 50.0, "linear {linear:.1} dB");
    }

    /// A flush takes the cubic to the end: a straight line past the last
    /// two frames, the last frame held past the end.
    #[test]
    fn the_cubic_flushes_to_the_last_frame() {
        let mut c = Converter::new(1, 0.5, Filter::Cubic);
        c.input.extend([0.0, 1.0, 2.0, 3.0]);
        c.run(0.5, 0.0, false, usize::MAX);
        assert_eq!(output(&c), [0.0, 0.5, 1.0, 1.5, 2.0]);
        assert_eq!(c.input_frames(), 2, "the cubic waits for two");
        c.run(0.5, 0.0, true, usize::MAX);
        assert_eq!(output(&c), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0]);
        assert_eq!(c.input_frames(), 0);
    }

    /// Converted frames stop at what may be held, the rest of the input
    /// waiting; input past a second is dropped, counted, and not kept.
    #[test]
    fn the_converter_holds_bounded_input_and_output() {
        // Pitch 1/8: eight output frames per input frame, at most 16 held.
        let mut c = Converter::new(1, 0.125, Filter::Linear);
        c.push_frames(&(0..100).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(c.run(0.125, 0.0, false, 16), 2);
        assert_eq!(c.output_frames(), 16);
        assert_eq!(c.input_frames(), 98, "the rest waits unconverted");
        // Taking the outputs out lets the next command convert on.
        c.output.clear();
        assert_eq!(c.run(0.125, 0.0, false, 16), 2);
        assert_eq!(c.output_frames(), 16);
        // The held input is full at a second: the newest frames are dropped.
        let mut c = Converter::new(2, 1.0, Filter::Linear);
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
            let mut c = Converter::new(1, 1.0, Filter::Linear);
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
        let mut c = Converter::new(2, 0.5, Filter::Linear);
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
        let mut c = Converter::new(2, 1.0, Filter::Linear);
        let planar: Vec<u8> = [0.0f32, 1.0, 2.0, 10.0, 11.0, 12.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        c.push_pcm(&planar, true);
        assert_eq!(c.input, [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]);
        // Interleaved, a partial frame at the end is ignored.
        let mut c = Converter::new(2, 1.0, Filter::Linear);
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
        for (deinterleaved, filter) in [
            (false, Filter::Linear),
            (true, Filter::Linear),
            (false, Filter::Cubic),
            (true, Filter::Cubic),
        ] {
            let mut c = Converter::new(2, 1.0, filter);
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
        let mut c = Converter::new(2, 1.0, Filter::Linear);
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
