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

const N: usize = 2048;
const B: usize = 1024;
const HALF_B: usize = B / 2;
const TRAILER: u32 = 0xFFFF_ACE1;

/// Whether the transforms run as half-size complex FFTs
/// (`MACBOX_DSP_REAL_FFT=0`: as 2048-point complex FFTs, as before).
fn real_fft_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_DSP_REAL_FFT").is_none_or(|v| v != "0"))
}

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
    /// Input blocks in a row that were silent: once the ring holds only
    /// silence, the output is silence without any arithmetic.
    quiet: usize,
    /// Whether the transforms run as half-size complex FFTs.
    real_fft: bool,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        Self::with(ir, real_fft_on())
    }

    fn with(ir: &[f32], real_fft: bool) -> Option<Self> {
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
            quiet: usize::MAX,
            real_fft,
        })
    }

    /// One block: 1024 input samples in, 1024 output samples out, times `gain`.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent { self.quiet.saturating_add(1) } else { 0 };
        self.head = (self.head + 1) % self.parts;
        let slot = self.head * B;
        if silent {
            self.x_re[slot..slot + B].fill(0.0);
            self.x_im[slot..slot + B].fill(0.0);
            if self.quiet >= self.parts {
                output.fill(0.0);
                return;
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
        }
        // sum over k of X[t-k] * H[k]
        let mut yr = [0f32; B];
        let mut yi = [0f32; B];
        for k in 0..self.parts {
            let x = ((self.head + self.parts - k) % self.parts) * B;
            let h = k * B;
            let (xr, xi) = (&self.x_re[x..x + B], &self.x_im[x..x + B]);
            let (hr, hi) = (&self.h_re[h..h + B], &self.h_im[h..h + B]);
            for bin in 0..B {
                yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
                yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
            }
        }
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
        let mut real = Convolver::with(&layout, true).unwrap();
        let mut complex = Convolver::with(&layout, false).unwrap();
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
                let mut c = Convolver::with(&layout, real_fft).unwrap();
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
}
