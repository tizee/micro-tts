//! Mel spectrogram and pitch to 24 kHz sound. The network draws a complex spectrum for every frame.

use crate::{
    Corrupt,
    acoustic::{Frames, MELS},
    fft::{Inverse, LANES, Lane},
    math::{exp, ln, sin_cos},
    nn::{Block, Linear, Norm, around},
    pack::Weights,
};
use std::f32::consts::TAU;

/// Samples per second.
pub const RATE: usize = 24_000;
/// Samples in a frame.
pub const HOP: usize = 240;
const FFT: usize = 960;
const BINS: usize = FFT / 2 + 1;
const WIDTH: usize = 128;
const HARMONICS: usize = 32;
const INPUTS: usize = MELS + 2 + 2 * HARMONICS;

/// The network that makes the sound.
pub struct Vocoder {
    pre: Linear,
    blocks: Vec<Block<WIDTH>>,
    norm: Norm<WIDTH>,
    head: Linear,
    inverse: Inverse,
    window: [f32; FFT],
}

impl Vocoder {
    /// Read the weights: INT8 matrices and FP16 vectors.
    #[cold]
    pub fn new(small: &[u8], exact: &[u8]) -> Result<Self, Corrupt> {
        let mut w = Weights::new(small, exact);
        let net = Self {
            pre: Linear::read_conv3(&mut w, INPUTS, WIDTH)?,
            blocks: Block::stack(&mut w, 7, 5)?,
            norm: Norm::read(&mut w)?,
            head: Linear::read(&mut w, WIDTH, 2 * BINS)?,
            inverse: Inverse::new(),
            window: std::array::from_fn(|i| 0.5 - 0.5 * sin_cos(TAU * i as f32 / FFT as f32).1),
        };
        w.finish()?;
        Ok(net)
    }

    /// 24 kHz samples.
    #[inline(never)]
    pub fn run(&self, frames: &Frames) -> Vec<f32> {
        let x = around(inputs(frames).as_flattened(), INPUTS);
        let mut y = vec![[0.0; WIDTH]; frames.hz.len()];
        self.pre.apply(&x, INPUTS, y.as_flattened_mut());
        self.blocks.iter().for_each(|b| b.apply(&mut y));
        y.iter_mut().for_each(|y| self.norm.apply(y));

        // Windows overlap four times. Their squares add up to a constant, except near both ends.
        let mut sound = vec![0.0; (y.len().max(1) - 1) * HOP + FFT];
        let mut weight = vec![0.0; sound.len()];
        let mut drawn = vec![0.0; 2 * BINS * y.len()];
        self.head.apply(y.as_flattened(), WIDTH, &mut drawn);
        for (batch, drawn) in drawn.chunks(2 * BINS * LANES).enumerate() {
            let row = |f: usize| drawn.as_chunks::<{ 2 * BINS }>().0.get(f).map_or(drawn, |row| row); // Empty lanes repeat the first frame.
            let rows: [&[f32]; LANES] = std::array::from_fn(row);
            let bins: [_; BINS] = std::array::from_fn(|k| {
                let size: Lane = std::array::from_fn(|l| exp(rows[l][k].min(6.0)));
                let turn: [_; LANES] = std::array::from_fn(|l| sin_cos(rows[l][BINS + k]));
                (std::array::from_fn(|l| size[l] * turn[l].1), std::array::from_fn(|l| size[l] * turn[l].0))
            });
            let waves = self.inverse.run(&bins);
            for l in 0..drawn.len() / (2 * BINS) {
                let at = (batch * LANES + l) * HOP;
                let wave = waves.iter().map(|v| v[l]);
                for (((s, n), v), w) in sound[at..].iter_mut().zip(&mut weight[at..]).zip(wave).zip(&self.window) {
                    *s += v * w;
                    *n += w * w;
                }
            }
        }
        let inside = FFT / 2..sound.len() - FFT / 2;
        sound[inside.clone()].iter().zip(&weight[inside]).map(|(s, n)| s / n).collect()
    }
}

fn inputs(frames: &Frames) -> Vec<[f32; INPUTS]> {
    let pitch = fill(&frames.hz);
    let (mut cycles, mut before) = (0.0_f64, pitch.first().copied().unwrap_or(0.0));
    let rows = frames.mel.iter().zip(&frames.hz).zip(pitch).map(|((mel, hz), pitch)| {
        // Average neighbouring frames, so harmonics stay aligned while the pitch glides.
        cycles = (cycles + f64::from(before + pitch) / 2.0 * HOP as f64 / RATE as f64).fract();
        before = pitch;
        let mut row = [0.0; INPUTS];
        row.iter_mut().zip(mel).for_each(|(x, m)| *x = (m + 5.0) / 3.0);
        row[MELS + 1] = ln(pitch / 300.0);
        if *hz > 0.0 {
            row[MELS] = 1.0;
            for k in (1..=HARMONICS).take_while(|k| *k as f32 * pitch < RATE as f32 / 2.0) {
                let (sin, cos) = sin_cos(TAU * (cycles * k as f64).fract() as f32);
                row[MELS + 1 + k] = cos;
                row[MELS + 1 + HARMONICS + k] = sin;
            }
        }
        row
    });
    rows.collect()
}

/// Draw straight lines through the frames without pitch. 300 Hz means "no information" to the network.
pub(crate) fn fill(hz: &[f32]) -> Vec<f32> {
    let voiced: Vec<usize> = (0..hz.len()).filter(|i| hz[*i] > 0.0).collect();
    let (Some(first), Some(last)) = (voiced.first(), voiced.last()) else {
        return vec![300.0; hz.len()];
    };
    let mut out = hz.to_vec();
    out[..*first].fill(hz[*first]);
    out[*last..].fill(hz[*last]);
    for gap in voiced.windows(2) {
        let (a, b) = (gap[0], gap[1]);
        for (i, v) in out[a..b].iter_mut().enumerate() {
            *v = hz[a] + (hz[b] - hz[a]) * i as f32 / (b - a) as f32;
        }
    }
    out
}
