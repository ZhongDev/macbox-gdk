//! The DSP's convolution, computed on the CPU.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout. Read from the responses the retail title passes to `XDspActivate`
//! (every block below checked against its neighbours): blocks of 2048 floats, each
//! the unscaled 2048-point FFT of a 2048-sample window of the response that
//! starts one block (1024 samples) before that block's own 1024 samples
//! (window k covers samples (k-1)*1024 .. (k+1)*1024, zeros before 0). The
//! bins are interleaved re/im, 0 to 1023 in natural order; bin 0's imaginary
//! slot is 0 (the Nyquist bin is not kept). A last block that starts with
//! the word 0xFFFFACE1 holds the hardware's schedule and is not response data.
//!
//! With windows like that, an input block zero-padded to 2048 samples and
//! multiplied with window k gives, in the second half of the inverse FFT,
//! that block's part of the output k blocks later: each output block is the
//! second half of IFFT(sum over k of X[t-k] * H[k]) / 2048. How the hardware
//! scales its result is not known; `dsp::GAIN` makes up for it.
//!
//! Both transforms are of real signals, so each runs as a complex FFT of
//! half the size over the even and odd samples, with a split (forward) or
//! merge (inverse) pass: half the butterflies of the 2048-point complex
//! FFT, which `MACBOX_DSP_REAL_FFT=0` goes back to. The results differ in
//! the last bits of rounding only.
//!
//! Silence costs nothing. A ring slot whose input block was silent holds a
//! spectrum of zeros, so it is left out of the sum (only the sign of a zero
//! can differ), and once every slot is silent the output is silence without
//! any arithmetic: a decaying tail costs the blocks still sounding, not the
//! whole response. Silent means every sample zero (or not finite) unless
//! `MACBOX_DSP_SILENCE` sets a level (see [`silence_level`]).

const N: usize = 2048;
const B: usize = 1024;
const HALF_B: usize = B / 2;
const TRAILER: u32 = 0xFFFF_ACE1;

use std::sync::atomic::{AtomicU64, Ordering};

/// Whether the transforms run as half-size complex FFTs
/// (`MACBOX_DSP_REAL_FFT=0`: as 2048-point complex FFTs, as before).
fn real_fft_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_DSP_REAL_FFT").is_none_or(|v| v != "0"))
}

/// `MACBOX_DSP_SILENCE=<peak>`: input blocks whose largest sample, times
/// the block's gain where that is over 1, is at most this count as silent.
/// Unset or 0, only blocks of zeros do: exact. A level drops what a quiet
/// block would have added to the output, up to the level times the
/// response's absolute sum, so it is off by default (larp #1354 used 1e-4).
fn silence_level() -> f32 {
    static LEVEL: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = std::env::var("MACBOX_DSP_SILENCE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        if level > 0.0 {
            tracing::info!(level, "audio DSP: quiet blocks count as silent");
        }
        level
    })
}

/// What the convolutions did, for `MACBOX_DSP_STATS`.
pub(super) struct Stats {
    /// Blocks convolved, and blocks whose output was silence at no cost.
    pub(super) convolved: AtomicU64,
    pub(super) skipped: AtomicU64,
    /// Of the convolved blocks' response blocks, those summed, and all.
    pub(super) parts_summed: AtomicU64,
    pub(super) parts: AtomicU64,
}

pub(super) static STATS: Stats = Stats {
    convolved: AtomicU64::new(0),
    skipped: AtomicU64::new(0),
    parts_summed: AtomicU64::new(0),
    parts: AtomicU64::new(0),
};

/// Complex radix-2 FFTs of 2048 and 1024 points, from one table of
/// twiddles `e^(-2 pi i k / 2048)` (which are also the real FFT's).
struct Fft {
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u16>,
}

fn fft() -> &'static Fft {
    static FFT: std::sync::OnceLock<Fft> = std::sync::OnceLock::new();
    FFT.get_or_init(|| {
        let bits = N.trailing_zeros();
        let rev = (0..N).map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16).collect();
        let (cos, sin) = (0..N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        Fft { cos, sin, rev }
    })
}

impl Fft {
    /// `M` points (2048 or 1024), in place; `inverse` flips the sign of the
    /// exponent and does not scale. The 2048-point twiddles serve both: the
    /// 1024-point FFT takes every other one, and its bit reversal is the
    /// 2048-point one of the same index, one bit shorter.
    fn run<const M: usize>(&self, re: &mut [f32; M], im: &mut [f32; M], inverse: bool) {
        const { assert!(M == N || M == B) };
        let shift = (N / M).trailing_zeros();
        let stride = N / M;
        for i in 0..M {
            let j = (self.rev[i] >> shift) as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= M {
            let half = len / 2;
            let step = M / len * stride;
            for start in (0..M).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            len *= 2;
        }
    }

    /// Bins 0 to 1023 of the 2048-point FFT of `input` (at most 1024
    /// samples) zero-padded, bin 0's imaginary part 0: a 1024-point complex
    /// FFT of the samples taken in pairs as z[k] = x[2k] + i x[2k+1], split
    /// into the even and odd samples' spectra, which make the real one.
    fn r2c(&self, input: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let mut zr = [0f32; B];
        let mut zi = [0f32; B];
        for (k, pair) in input.chunks(2).enumerate() {
            zr[k] = pair[0];
            zi[k] = pair.get(1).copied().unwrap_or(0.0);
        }
        self.run(&mut zr, &mut zi, false);
        out_re[0] = zr[0] + zi[0];
        out_im[0] = 0.0;
        out_re[HALF_B] = zr[HALF_B];
        out_im[HALF_B] = -zi[HALF_B];
        for k in 1..HALF_B {
            let m = B - k;
            // E = (Z[k] + conj Z[m]) / 2, O = (Z[k] - conj Z[m]) / 2i, and
            // X[k] = E + W^k O, X[m] = conj(E - W^k O).
            let er = 0.5 * (zr[k] + zr[m]);
            let ei = 0.5 * (zi[k] - zi[m]);
            let or = 0.5 * (zi[k] + zi[m]);
            let oi = 0.5 * (zr[m] - zr[k]);
            let (wr, wi) = (self.cos[k], self.sin[k]);
            let tr = wr * or - wi * oi;
            let ti = wr * oi + wi * or;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
            out_re[m] = er - tr;
            out_im[m] = ti - ei;
        }
    }

    /// Samples 1024 to 2047 of the inverse 2048-point FFT of a real
    /// signal's spectrum given by bins 0 to 1023 (`yi[0]` 0, the Nyquist bin
    /// 0), times `gain / 2048`, into `output` (at most 1024 samples): the
    /// spectra of the even and odd samples merged into a 1024-point one,
    /// whose inverse holds them in pairs.
    fn c2r_second_half(&self, yr: &[f32; B], yi: &[f32; B], output: &mut [f32], gain: f32) {
        debug_assert!(output.len() <= B && yi[0] == 0.0);
        let mut zr = [0f32; B];
        let mut zi = [0f32; B];
        // Halved, which the scale below makes up for.
        zr[0] = 0.5 * yr[0];
        zi[0] = 0.5 * yr[0];
        zr[HALF_B] = yr[HALF_B];
        zi[HALF_B] = -yi[HALF_B];
        for k in 1..HALF_B {
            let m = B - k;
            let er = 0.5 * (yr[k] + yr[m]);
            let ei = 0.5 * (yi[k] - yi[m]);
            let dr = 0.5 * (yr[k] - yr[m]);
            let di = 0.5 * (yi[k] + yi[m]);
            // O = D conj(W^k); Z[k] = E + i O, Z[m] = conj(E - i O).
            let (wr, wi) = (self.cos[k], -self.sin[k]);
            let or = wr * dr - wi * di;
            let oi = wr * di + wi * dr;
            zr[k] = er - oi;
            zi[k] = ei + or;
            zr[m] = er + oi;
            zi[m] = or - ei;
        }
        self.run(&mut zr, &mut zi, true);
        let scale = gain / B as f32;
        for (i, pair) in output.chunks_mut(2).enumerate() {
            let k = HALF_B + i;
            pair[0] = zr[k] * scale;
            if let Some(odd) = pair.get_mut(1) {
                *odd = zi[k] * scale;
            }
        }
    }
}

/// One mono convolution stream's state.
pub(super) struct Convolver {
    /// The response's windows: `parts` blocks of 1024 bins, split re/im.
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    parts: usize,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    head: usize,
    /// Which ring slots hold a block that was not silent; the others hold
    /// whatever they held and are never read. With none, the output is
    /// silence without any arithmetic.
    live: Vec<bool>,
    live_count: usize,
    /// Whether the transforms run as half-size complex FFTs.
    real_fft: bool,
    /// The input level at or below which a block is silent.
    silence: f32,
    /// For the tests: convolve every block in full, as a reference, and
    /// how many response blocks the last block summed.
    #[cfg(test)]
    always: bool,
    #[cfg(test)]
    last_summed: u64,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        Self::with(ir, real_fft_on(), silence_level())
    }

    fn with(ir: &[f32], real_fft: bool, silence: f32) -> Option<Self> {
        if ir.is_empty() || !ir.len().is_multiple_of(N) {
            return None;
        }
        let mut blocks = ir.len() / N;
        if ir[(blocks - 1) * N].to_bits() == TRAILER {
            blocks -= 1;
        }
        // trailing windows of zeros add nothing
        while blocks > 0 && ir[(blocks - 1) * N..blocks * N].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut h_re = vec![0f32; parts * B];
        let mut h_im = vec![0f32; parts * B];
        for k in 0..blocks {
            let block = &ir[k * N..(k + 1) * N];
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                // a non-finite value is not response data; leave it out
                h_re[k * B + bin] = if r.is_finite() { r } else { 0.0 };
                h_im[k * B + bin] = if i.is_finite() { i } else { 0.0 };
            }
        }
        Some(Self {
            h_re,
            h_im,
            parts,
            x_re: vec![0f32; parts * B],
            x_im: vec![0f32; parts * B],
            head: 0,
            live: vec![false; parts],
            live_count: 0,
            real_fft,
            silence,
            #[cfg(test)]
            always: false,
            #[cfg(test)]
            last_summed: 0,
        })
    }

    /// One block: 1024 input samples in, 1024 output samples out, times `gain`.
    /// `input` and `output` may be the same memory: the input is read in
    /// full before the output is written.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        // Without a level, the first sound ends the scan.
        #[allow(unused_mut)]
        let mut silent = if self.silence > 0.0 {
            let peak = input
                .iter()
                .filter(|v| v.is_finite())
                .fold(0f32, |m, v| m.max(v.abs()));
            peak * gain.abs().max(1.0) <= self.silence
        } else {
            input.iter().all(|&v| v == 0.0 || !v.is_finite())
        };
        #[cfg(test)]
        {
            silent &= !self.always;
            self.last_summed = 0;
        }
        self.head = (self.head + 1) % self.parts;
        let slot = self.head * B;
        if silent {
            if std::mem::take(&mut self.live[self.head]) {
                self.live_count -= 1;
            }
        } else {
            let mut re = [0f32; N];
            for (r, &v) in re.iter_mut().zip(input) {
                *r = if v.is_finite() { v } else { 0.0 };
            }
            let (xr, xi) = (
                &mut self.x_re[slot..slot + B],
                &mut self.x_im[slot..slot + B],
            );
            if self.real_fft {
                fft().r2c(&re[..B], xr, xi);
            } else {
                let mut im = [0f32; N];
                fft().run(&mut re, &mut im, false);
                xr.copy_from_slice(&re[..B]);
                xi.copy_from_slice(&im[..B]);
            }
            if !std::mem::replace(&mut self.live[self.head], true) {
                self.live_count += 1;
            }
        }
        let skip = self.live_count == 0 || gain == 0.0;
        #[cfg(test)]
        let skip = skip && !self.always;
        if skip {
            // The sum is of zeros, or is scaled by 0.
            output.fill(0.0);
            STATS.skipped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // sum over k of X[t-k] * H[k], over the slots that are not silent:
        // the first sets the sum, the others add to it
        let mut yr = [0f32; B];
        let mut yi = [0f32; B];
        let mut summed = 0;
        for k in 0..self.parts {
            let at = (self.head + self.parts - k) % self.parts;
            if !self.live[at] {
                continue;
            }
            let x = at * B;
            let h = k * B;
            let (xr, xi) = (&self.x_re[x..x + B], &self.x_im[x..x + B]);
            let (hr, hi) = (&self.h_re[h..h + B], &self.h_im[h..h + B]);
            if summed == 0 {
                for bin in 0..B {
                    yr[bin] = xr[bin] * hr[bin] - xi[bin] * hi[bin];
                    yi[bin] = xr[bin] * hi[bin] + xi[bin] * hr[bin];
                }
            } else {
                for bin in 0..B {
                    yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
                    yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
                }
            }
            summed += 1;
        }
        #[cfg(test)]
        {
            self.last_summed = summed;
        }
        STATS.convolved.fetch_add(1, Ordering::Relaxed);
        STATS.parts_summed.fetch_add(summed, Ordering::Relaxed);
        STATS.parts.fetch_add(self.parts as u64, Ordering::Relaxed);
        yi[0] = 0.0;
        if self.real_fft {
            fft().c2r_second_half(&yr, &yi, output, gain);
            return;
        }
        // the spectrum of a real signal: the upper half mirrors the lower (Nyquist bin stays 0)
        let (mut zr, mut zi) = ([0f32; N], [0f32; N]);
        zr[..B].copy_from_slice(&yr);
        zi[..B].copy_from_slice(&yi);
        for bin in 1..B {
            zr[N - bin] = yr[bin];
            zi[N - bin] = -yi[bin];
        }
        fft().run(&mut zr, &mut zi, true);
        let scale = gain / N as f32;
        for (o, &v) in output.iter_mut().zip(&zr[B..]) {
            *o = v * scale;
        }
    }
}

/// Builds a response in the hardware layout from time-domain samples, as
/// the title's responses were found to be laid out.
#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    // one window more than the response has blocks: its first half holds the last block
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    for k in 0..blocks {
        let mut re = [0f32; N];
        let mut im = [0f32; N];
        for (i, r) in re.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *r = ir[t as usize];
            }
        }
        fft().run(&mut re, &mut im, false);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp()).collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..B * 5).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect();
        let mut got = vec![0f32; B * 5];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, 1.0);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n).filter(|&m| n - m < ir.len()).map(|m| input[m] * ir[n - m]).sum();
            assert!((got[n] - want).abs() < 2e-3, "sample {n}: {} vs {want}", got[n]);
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; B];
        for _ in 0..4 {
            c.process(&[0.0; B], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }

    /// Deterministic noise in [-1, 1).
    fn noise(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// The largest difference between `a` and `b`, over the largest value
    /// of `b`.
    fn relative_error(a: &[f32], b: &[f32]) -> f32 {
        let peak = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        worst / peak.max(f32::MIN_POSITIVE)
    }

    fn signals() -> Vec<Vec<f32>> {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let mut impulse = vec![0f32; B];
        impulse[37] = 1.0;
        vec![
            (0..B).map(|_| noise(&mut seed)).collect(),
            impulse,
            vec![0.75; B],
            (0..B)
                .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect(),
            (0..B).map(|i| (i as f32 * 0.3).sin() * 1e-3).collect(),
            (0..B - 3).map(|_| noise(&mut seed)).collect(),
        ]
    }

    /// The real FFT's bins 0 to 1023 are the 2048-point complex FFT's of
    /// the zero-padded block, for noise, an impulse, DC, the Nyquist
    /// frequency and a quiet tone (and a short block).
    #[test]
    fn the_real_fft_matches_the_complex_one() {
        for (n, signal) in signals().iter().enumerate() {
            let mut re = [0f32; N];
            let mut im = [0f32; N];
            re[..signal.len()].copy_from_slice(signal);
            fft().run(&mut re, &mut im, false);
            let (mut xr, mut xi) = ([0f32; B], [0f32; B]);
            fft().r2c(signal, &mut xr, &mut xi);
            let want: Vec<f32> = re[..B].iter().chain(&im[..B]).copied().collect();
            let got: Vec<f32> = xr.iter().chain(&xi).copied().collect();
            let error = relative_error(&got, &want);
            assert!(error < 1e-5, "signal {n}: {error}");
            assert_eq!(xi[0], 0.0);
        }
    }

    /// The real inverse gives the second half of the 2048-point complex
    /// inverse of the mirrored spectrum, scaled alike.
    #[test]
    fn the_real_inverse_matches_the_complex_one() {
        let mut seed = 0x6a09_e667_f3bc_c909;
        for round in 0..8 {
            let (mut yr, mut yi) = ([0f32; B], [0f32; B]);
            for bin in 0..B {
                yr[bin] = noise(&mut seed) * 30.0;
                yi[bin] = if bin == 0 {
                    0.0
                } else {
                    noise(&mut seed) * 30.0
                };
            }
            if round == 1 {
                // one bin alone
                (yr, yi) = ([0f32; B], [0f32; B]);
                yr[HALF_B] = 5.0;
                yi[HALF_B] = -2.0;
            }
            let (mut zr, mut zi) = ([0f32; N], [0f32; N]);
            zr[..B].copy_from_slice(&yr);
            zi[..B].copy_from_slice(&yi);
            for bin in 1..B {
                zr[N - bin] = yr[bin];
                zi[N - bin] = -yi[bin];
            }
            fft().run(&mut zr, &mut zi, true);
            let gain = 1.5;
            let want: Vec<f32> = zr[B..].iter().map(|v| v * gain / N as f32).collect();
            let mut got = vec![0f32; B];
            fft().c2r_second_half(&yr, &yi, &mut got, gain);
            let error = relative_error(&got, &want);
            assert!(error < 1e-5, "round {round}: {error}");
        }
    }

    /// The direct sum of `input` with `ir`, at sample `n`.
    fn direct(input: &[f32], ir: &[f32], n: usize) -> f32 {
        (n.saturating_sub(ir.len() - 1)..=n)
            .map(|m| f64::from(input[m]) * f64::from(ir[n - m]))
            .sum::<f64>() as f32
    }

    /// A response of 48 blocks, with noise in and blocks of silence, convolved
    /// either way: both match a direct convolution, and each other to f32
    /// rounding.
    #[test]
    fn both_transforms_match_a_long_direct_convolution() {
        let mut seed = 0x3c6e_f372_fe94_f82b;
        let ir: Vec<f32> = (0..47 * B + 300)
            .map(|i| noise(&mut seed) * 0.05 * (-(i as f32) / 20_000.0).exp())
            .collect();
        let layout = layout(&ir);
        let mut real = Convolver::with(&layout, true, 0.0).unwrap();
        let mut complex = Convolver::with(&layout, false, 0.0).unwrap();
        assert_eq!(real.parts, 49);
        let blocks = 56;
        // Each value twice, so nothing is at the Nyquist frequency, which
        // the layout leaves out (see `dsp::tests::paired_ramp`).
        let input: Vec<f32> = (0..blocks * B / 2)
            .map(|i| {
                if (2 * i / B) % 5 == 3 {
                    0.0
                } else {
                    noise(&mut seed)
                }
            })
            .flat_map(|v| [v, v])
            .collect();
        let (mut a, mut b) = (vec![0f32; blocks * B], vec![0f32; blocks * B]);
        for ((i, x), y) in input.chunks(B).zip(a.chunks_mut(B)).zip(b.chunks_mut(B)) {
            real.process(i, x, 2.0);
            complex.process(i, y, 2.0);
        }
        let error = relative_error(&a, &b);
        assert!(error < 1e-5, "real against complex: {error}");
        for n in (0..blocks * B).step_by(97) {
            let want = 2.0 * direct(&input, &ir, n);
            assert!((a[n] - want).abs() < 2e-3, "sample {n}: {} vs {want}", a[n]);
        }
    }

    /// Release benchmark of a block's convolution, by response length,
    /// both transforms: `tools/macos/test-wine.sh --release -p gdk-hle --lib
    /// convolve::tests::process_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn process_throughput() {
        let mut seed = 0xbb67_ae85_84ca_a73b;
        for parts in [1usize, 2, 8, 64, 512] {
            let ir: Vec<f32> = (0..parts * B - B / 2)
                .map(|_| noise(&mut seed) * 0.01)
                .collect();
            let layout = layout(&ir);
            let input: Vec<f32> = (0..B).map(|_| noise(&mut seed)).collect();
            let mut output = vec![0f32; B];
            let mut times = Vec::new();
            for real_fft in [false, true] {
                let mut c = Convolver::with(&layout, real_fft, 0.0).unwrap();
                let rounds = (20_000 / parts).max(20);
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    for _ in 0..rounds {
                        c.process(&input, &mut output, 1.0);
                    }
                    best = best.min(started.elapsed().as_secs_f64() * 1e6 / rounds as f64);
                }
                times.push(best);
            }
            println!(
                "{parts:3} parts: {:7.1} us a block with the complex FFT, {:7.1} us with the real one",
                times[0], times[1]
            );
        }
    }

    /// A convolver that skips silence and one that convolves every block in
    /// full, from one response.
    fn skipping_and_reference(layout: &[f32], silence: f32) -> (Convolver, Convolver) {
        let skipping = Convolver::with(layout, true, silence).unwrap();
        let mut reference = Convolver::with(layout, true, silence).unwrap();
        reference.always = true;
        (skipping, reference)
    }

    /// Runs one block through both; gives the skipping one's output and
    /// how many response blocks it summed.
    fn both(
        pair: &mut (Convolver, Convolver),
        input: &[f32],
        gain: f32,
    ) -> (Vec<f32>, Vec<f32>, u64) {
        let (mut a, mut b) = (vec![f32::NAN; B], vec![f32::NAN; B]);
        pair.0.process(input, &mut a, gain);
        pair.1.process(input, &mut b, gain);
        (a, b, pair.0.last_summed)
    }

    /// Exact silence costs nothing and changes nothing: an impulse, then
    /// more silent blocks than the response has, then noise, then silence,
    /// give the same samples (+0 and -0 alike) as convolving every block
    /// in full. Each silent block sums only the blocks still in the ring,
    /// one fewer each time, and none once the ring is silent.
    #[test]
    fn silent_blocks_cost_nothing_and_change_nothing() {
        let mut seed = 0x510e_527f_ade6_82d1;
        let ir: Vec<f32> = (0..5 * B + 77).map(|_| noise(&mut seed) * 0.1).collect();
        let layout = layout(&ir);
        let mut pair = skipping_and_reference(&layout, 0.0);
        let parts = pair.0.parts;
        assert_eq!(parts, 7);
        let mut impulse = vec![0f32; B];
        impulse[100] = 1.0;
        let loud: Vec<f32> = (0..B).map(|_| noise(&mut seed)).collect();
        let silence = vec![0f32; B];
        let mut blocks = vec![(&impulse, 1u64)];
        // After one loud block: each silent block sums that block alone,
        // until it leaves the ring.
        blocks.extend((1..parts).map(|_| (&silence, 1)));
        blocks.extend([(&silence, 0), (&silence, 0), (&silence, 0)]);
        blocks.extend([(&loud, 1), (&loud, 2), (&silence, 2), (&loud, 3)]);
        // The three loud blocks leave the ring seven blocks after each came.
        blocks.extend([3, 3, 3, 2, 1, 1, 0, 0].map(|summed| (&silence, summed)));
        for (n, &(input, summed)) in blocks.iter().enumerate() {
            let (got, want, visited) = both(&mut pair, input, 2.0);
            assert_eq!(got, want, "block {n}");
            assert_eq!(visited, summed, "block {n}");
        }
        assert_eq!(pair.0.live_count, 0);
    }

    /// Blocks of NaN and infinities are silence, as they were.
    #[test]
    fn blocks_that_are_not_finite_are_silent() {
        let layout = layout(&[1.0, 0.5, 0.25]);
        let mut pair = skipping_and_reference(&layout, 0.0);
        let mut bad = vec![f32::NAN; B];
        bad[3] = f32::INFINITY;
        bad[9] = f32::NEG_INFINITY;
        let (got, want, summed) = both(&mut pair, &bad, 1.0);
        assert_eq!((got.as_slice(), summed), (&[0f32; B][..], 0));
        assert_eq!(got, want);
        assert_eq!(pair.0.live_count, 0);
    }

    /// A block with a gain of 0 outputs exact silence and still enters the
    /// ring, so the next block's output carries its tail.
    #[test]
    fn a_zero_gain_block_still_feeds_the_ring() {
        let mut seed = 0x1f83_d9ab_fb41_bd6b;
        let ir: Vec<f32> = (0..B + 500).map(|_| noise(&mut seed) * 0.1).collect();
        let layout = layout(&ir);
        let mut pair = skipping_and_reference(&layout, 0.0);
        let loud: Vec<f32> = (0..B).map(|_| noise(&mut seed)).collect();
        let (got, want, _) = both(&mut pair, &loud, 0.0);
        assert!(got.iter().all(|&v| v == 0.0));
        assert_eq!(got, want);
        let (got, want, summed) = both(&mut pair, &[0.0; B], 1.0);
        assert_eq!((got, summed), (want, 1));
    }

    /// With a level set, a quiet block after a loud one is left out: what
    /// that drops is at most its peak times the gain times the response's
    /// absolute sum. Blocks over the level, scaled by a gain over 1, are
    /// convolved.
    #[test]
    fn a_silence_level_drops_no_more_than_its_bound() {
        let mut seed = 0x5be0_cd19_137e_2179;
        let ir: Vec<f32> = (0..2 * B + 300).map(|_| noise(&mut seed) * 0.2).collect();
        let l1: f32 = ir.iter().map(|v| v.abs()).sum();
        let layout = layout(&ir);
        let level = 1e-4;
        let gain = 2.0;
        let mut pair = skipping_and_reference(&layout, level);
        let loud: Vec<f32> = (0..B).map(|_| noise(&mut seed)).collect();
        // Silent: its peak times the gain is just under the level.
        let peak = 0.45 * level;
        let quiet: Vec<f32> = (0..B).map(|_| noise(&mut seed) * peak).collect();
        // Not silent: the level alone would let it through, the gain not.
        let louder: Vec<f32> = quiet.iter().map(|v| v * 2.1).collect();
        let (got, want, _) = both(&mut pair, &loud, gain);
        assert_eq!(got, want);
        let mut worst = 0f32;
        // The loud block is summed, then the louder one too, until the loud
        // one leaves the ring of four.
        assert_eq!(pair.0.parts, 4);
        let blocks = [(&quiet, 1), (&quiet, 1), (&louder, 2), (&quiet, 1)];
        for (n, (input, summed)) in blocks.into_iter().enumerate() {
            let (got, want, visited) = both(&mut pair, input, gain);
            assert_eq!(visited, summed, "block {n}");
            let error = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            worst = worst.max(error);
            // At most two quiet blocks are left out of any output block.
            assert!(error <= 2.0 * peak * gain * l1 + 1e-5, "block {n}: {error}");
        }
        assert!(worst > 0.0, "a quiet block was left out");
    }
}
