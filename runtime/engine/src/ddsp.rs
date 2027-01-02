//! Source-filter synthesis on the frame clock of experiments/ddsp.py.
use crate::{
    Corrupt, Frames, HOP, RATE,
    acoustic::{MELS, gaussian},
    math::{exp, ln, sin_cos},
    nn::{Block, Linear},
    pack::Weights,
    vocoder::fill,
};
use std::f32::consts::{LN_2, PI, TAU};

const FFT: usize = 1024;
const WIDTH: usize = 64;
pub(crate) const BANDS: usize = 64 + 24;
const DELAY: usize = RATE * 18 / 1000;
const LANES: usize = 4;
type Lane = [f32; LANES];
type Complex = (Lane, Lane);
const ZERO: Complex = ([0.; LANES], [0.; LANES]);

// For the transform of a + i*b, recover the transforms of real signals a and b
// from the pair of bins k and -k. This works for both sources and both cepstra.
#[inline(always)]
fn separate((x, y): Complex, (u, v): Complex) -> [Complex; 2] {
    [
        (std::array::from_fn(|i| (x[i] + u[i]) * 0.5), std::array::from_fn(|i| (y[i] - v[i]) * 0.5)),
        (std::array::from_fn(|i| (y[i] + v[i]) * 0.5), std::array::from_fn(|i| (u[i] - x[i]) * 0.5)),
    ]
}

/// DDSP controls. Timing is set separately by the acoustic model's speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    /// Shift in semitones, -8 to 8.
    pub pitch: f32,
    /// Pitch excursion about the voiced geometric mean, 0 to 1.8.
    pub range: f32,
    /// Formant frequency multiplier, 0.8 to 1.25.
    pub tract: f32,
    /// Periodic source gain, 0 to 1.5.
    pub cord: f32,
    /// Noise source gain, 0 to 2.
    pub air: f32,
    /// Vibrato depth in semitones, 0 to 1.5.
    pub shake: f32,
    /// Number of staggered voices, 1 to 4.
    pub voices: u32,
}

impl Default for Style {
    fn default() -> Self {
        Self { pitch: 0., range: 1., tract: 1., cord: 1., air: 1., shake: 0., voices: 1 }
    }
}

impl Style {
    /// Reject non-finite settings, unsupported ranges and a muted pair of sources.
    pub fn valid(self) -> bool {
        (-8.0..=8.0).contains(&self.pitch)
            && (0.0..=1.8).contains(&self.range)
            && (0.8..=1.25).contains(&self.tract)
            && (0.0..=1.5).contains(&self.cord)
            && (0.0..=2.0).contains(&self.air)
            && self.cord + self.air > 0.
            && (0.0..=1.5).contains(&self.shake)
            && (1..=4).contains(&self.voices)
    }
}

/// Learned envelopes and fixed tables for the 1024-point minimum-phase filters.
pub struct SourceFilter {
    pre: Linear,
    blocks: Vec<Block<WIDTH>>,
    head: Linear,
    roots: Vec<(f32, f32)>,
    swaps: Vec<(usize, usize)>,
    window: Vec<f32>,
}

impl SourceFilter {
    /// Read `filter.bin` after unpacking its two blocks.
    pub fn new(small: &[u8], exact: &[u8]) -> Result<Self, Corrupt> {
        let mut w = Weights::new(small, exact);
        let net = Self {
            pre: Linear::read(&mut w, MELS + 2, WIDTH)?,
            blocks: Block::stack(&mut w, 7, 3)?,
            head: Linear::read(&mut w, WIDTH, BANDS)?,
            swaps: (0..FFT)
                .filter_map(|i| {
                    let j = i.reverse_bits() >> (usize::BITS - FFT.ilog2());
                    (i < j).then_some((i, j))
                })
                .collect(),
            roots: (0..FFT / 2)
                .map(|i| {
                    let (s, c) = sin_cos(-TAU * i as f32 / FFT as f32);
                    (c, s)
                })
                .collect(),
            window: (0..2 * HOP).map(|i| 0.25 * (1. - sin_cos(PI * i as f32 / HOP as f32).1)).collect(),
        };
        w.finish()?;
        Ok(net)
    }

    pub(crate) fn envelopes(&self, frames: &Frames, pitch: &[f32]) -> Vec<[f32; BANDS]> {
        let mut input = vec![[0.; MELS + 2]; pitch.len()];
        for (i, row) in input.iter_mut().enumerate() {
            row.iter_mut().zip(frames.mel[i]).for_each(|(v, m)| *v = (m + 5.) / 3.);
            row[MELS] = ln(pitch[i] / 300.);
            row[MELS + 1] = f32::from(frames.hz[i] > 0.);
        }
        let mut hidden = vec![[0.; WIDTH]; pitch.len()];
        self.pre.apply(input.as_flattened(), MELS + 2, hidden.as_flattened_mut());
        self.blocks.iter().for_each(|b| b.apply(&mut hidden));
        let mut out = vec![[0.; BANDS]; pitch.len()];
        self.head.apply(hidden.as_flattened(), WIDTH, out.as_flattened_mut());
        out.as_flattened_mut().iter_mut().for_each(|v| *v = *v * 2. - 4.);
        out
    }

    /// Render a whole piece. Pitch edits affect the source, not the envelope network.
    #[inline(never)]
    pub fn run(&self, frames: &Frames, style: Style) -> Vec<f32> {
        if !style.valid() || frames.hz.len() < 2 || frames.hz.len() != frames.mel.len() {
            return Vec::new();
        }
        let mut pitch = fill(&frames.hz);
        let bands = self.envelopes(frames, &pitch);
        let mut voiced = frames.hz.iter().copied().filter(|v| *v > 0.);
        let count = voiced.clone().count();
        let center = if count == 0 { ln(300.) } else { voiced.by_ref().map(ln).sum::<f32>() / count as f32 };
        for (i, hz) in pitch.iter_mut().enumerate() {
            let shift = style.pitch + style.shake * sin_cos(TAU * 5.4 * i as f32 / 100.).0;
            *hz = exp(center + (ln(*hz) - center) * style.range + shift * (LN_2 / 12.)).clamp(65., 850.);
        }
        self.render(&bands, &pitch, style, &[])
    }

    #[inline(never)]
    pub(crate) fn render(&self, bands: &[[f32; BANDS]], pitch: &[f32], style: Style, notes: &[crate::Note]) -> Vec<f32> {
        let n = (pitch.len() - 1) * HOP;
        let mut mix = vec![0.; n + (style.voices as usize - 1) * DELAY];
        let mut noise = gaussian(42);
        for v in 0..style.voices as usize {
            let spread = v as f32 - (style.voices - 1) as f32 * 0.5;
            let tract = style.tract * (1. + spread * 0.018);
            let mut hiss: Vec<_> = (0..n).map(|_| noise()).collect();
            let pulse = excitation(pitch, exp(spread * LN_2 / 30.), if notes.is_empty() { &mut [] } else { &mut hiss });
            let out = &mut mix[v * DELAY..][..n];
            let bank = [interpolation(64, tract), interpolation(24, tract)];
            let mut response = vec![ZERO; FFT];
            let mut wave = vec![ZERO; FFT];
            let steps = n / (HOP / 2) + 1;
            for first in (0..steps).step_by(LANES) {
                let mut envelope = [[0.; LANES]; BANDS];
                wave.fill(ZERO);
                let count = LANES.min(steps - first);
                for lane in 0..count {
                    let step = first + lane;
                    let (a, b) = (&bands[step / 2], &bands[step.div_ceil(2)]);
                    for (y, (l, r)) in envelope.iter_mut().zip(a.iter().zip(b)) {
                        y[lane] = (l + r) * 0.5;
                    }
                    let at = step * (HOP / 2);
                    for (i, win) in self.window.iter().enumerate() {
                        if (HOP..n + HOP).contains(&(at + i)) {
                            let j = at + i - HOP;
                            wave[i].0[lane] = pulse[j] * win;
                            wave[i].1[lane] = hiss[j] * win;
                        }
                    }
                }
                for k in 0..=FFT / 2 {
                    let gain = |(i, t): (usize, f32)| {
                        std::array::from_fn(|l| {
                            let x = envelope[i][l];
                            (x + (envelope[i + 1][l] - x) * t).clamp(-13., 3.)
                        })
                    };
                    let (i, t) = bank[1][k];
                    response[k] = (gain(bank[0][k]), gain((64 + i, t)));
                    response[(FFT - k) % FFT] = response[k];
                }
                self.filter(&mut wave, &mut response, style);
                for lane in 0..count {
                    let at = (first + lane) * (HOP / 2);
                    for (sample, v) in out[at.saturating_sub(HOP)..].iter_mut().zip(&wave[HOP.saturating_sub(at)..]) {
                        *sample += v.0[lane];
                    }
                }
            }
        }
        if !notes.is_empty() {
            mix.truncate(n);
            crate::singing::balance(&mut mix, notes);
        }
        let peak = mix.iter().map(|v| v.abs()).fold(0., f32::max);
        if peak > 0. {
            let rms = (mix.iter().map(|v| v * v).sum::<f32>() / mix.len() as f32).sqrt();
            let scale = (0.12 / rms).min(0.95 / peak);
            mix.iter_mut().for_each(|x| *x *= scale);
        }
        mix
    }

    fn filter(&self, wave: &mut [Complex], response: &mut [Complex], style: Style) {
        // Each log magnitude is even, so each cepstrum is real. Apply the same causal lift to both.
        self.fft(response, true);
        for (re, im) in &mut response[1..FFT / 2] {
            for i in 0..LANES {
                re[i] *= 2.;
                im[i] *= 2.;
            }
        }
        response[FFT / 2 + 1..].fill(ZERO);
        self.fft(response, false);
        self.fft(wave, false);
        for k in 0..=FFT / 2 {
            let mirror = (FFT - k) % FFT;
            let filters = separate(response[k], response[mirror]);
            let sources = separate(wave[k], wave[mirror]);
            let mut sum = ZERO;
            for ((gain, (mag, phase)), (x, y)) in [style.cord, style.air].into_iter().zip(filters).zip(sources) {
                let angle: [_; LANES] = std::array::from_fn(|i| sin_cos(phase[i]));
                let amp: Lane = std::array::from_fn(|i| exp(mag[i]) * gain);
                for i in 0..LANES {
                    let (s, c) = angle[i];
                    sum.0[i] += amp[i] * (x[i] * c - y[i] * s);
                    sum.1[i] += amp[i] * (x[i] * s + y[i] * c);
                }
            }
            wave[k] = sum;
            wave[mirror] = (sum.0, sum.1.map(|v| -v));
        }
        self.fft(wave, true);
    }

    #[inline(never)]
    fn fft(&self, data: &mut [Complex], inverse: bool) {
        for &(i, j) in &self.swaps {
            data.swap(i, j);
        }
        let mut half = 1;
        while half < FFT {
            let stride = FFT / (half * 2);
            for chunk in data.chunks_exact_mut(2 * half) {
                let (left, right) = chunk.split_at_mut(half);
                for (i, (a, b)) in left.iter_mut().zip(right).enumerate() {
                    let (c, s) = self.roots[i * stride];
                    let s = if inverse { -s } else { s };
                    for l in 0..LANES {
                        let x = b.0[l] * c - b.1[l] * s;
                        let y = b.0[l] * s + b.1[l] * c;
                        b.0[l] = a.0[l] - x;
                        b.1[l] = a.1[l] - y;
                        a.0[l] += x;
                        a.1[l] += y;
                    }
                }
            }
            half *= 2;
        }
        if inverse {
            for (re, im) in data {
                for l in 0..LANES {
                    re[l] /= FFT as f32;
                    im[l] /= FFT as f32;
                }
            }
        }
    }
}

fn interpolation(size: usize, tract: f32) -> Vec<(usize, f32)> {
    (0..=FFT / 2)
        .map(|k| {
            let hz = k as f32 * RATE as f32 / FFT as f32;
            let pos = (ln(1. + hz / (700. * tract)) / ln(1. + RATE as f32 / 1400.)).min(1.) * (size - 1) as f32;
            let i = (pos as usize).min(size - 2);
            (i, pos - i as f32)
        })
        .collect()
}

fn excitation(pitch: &[f32], shift: f32, breath: &mut [f32]) -> Vec<f32> {
    let mut phase = 0_f64;
    let mut pulse = Vec::with_capacity((pitch.len() - 1) * HOP);
    for pair in pitch.windows(2) {
        for i in 0..HOP {
            let hz = pair[0] + (pair[1] - pair[0]) * ((i as f32 + 0.5) / HOP as f32);
            let turns = hz * shift / RATE as f32;
            phase = (phase + f64::from(turns)).fract();
            // Couple air to the glottal cycle at constant expected noise power.
            if let Some(sample) = breath.get_mut(pulse.len()) {
                let depth = 0.45;
                *sample *= (1. + depth * sin_cos(TAU * phase as f32).0) / (1. + 0.5 * depth * depth).sqrt();
            }
            let limit = 0.47 / turns;
            let count = limit.floor();
            let angle = PI * (phase as f32 - 0.5);
            // Dirichlet kernel, excluding DC. Its limit at the pulse center is count.
            let sum = if angle.abs() < 1e-6 { count } else { 0.5 * (sin_cos((2. * count + 1.) * angle).0 / sin_cos(angle).0 - 1.) };
            let last = (limit - count) * sin_cos(2. * (count + 1.) * angle).1;
            pulse.push((sum + last) * (2. / limit).sqrt());
        }
    }
    pulse
}
