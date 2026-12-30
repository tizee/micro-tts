//! Inverse real Fourier transform of 960 points, through a complex one of 480.
//!
//! Eight frames run side by side, so every operation fills whole vectors without any shuffling.

use crate::math::{fma, sin_cos};
use std::f32::consts::TAU;

/// Frames per call.
pub const LANES: usize = 8;
const FULL: usize = 960;
const HALF: usize = FULL / 2;
const STEPS: [usize; 5] = [5, 4, 4, 3, 2];

/// One value of every frame.
pub type Lane = [f32; LANES];

/// Real and imaginary part.
type Complex = (Lane, Lane);

pub struct Inverse {
    /// exp(2 pi i k / 960)
    turn: Vec<(f32, f32)>,
}

#[inline(always)]
fn each(f: impl Fn(usize) -> f32) -> Lane {
    std::array::from_fn(f)
}

/// a + b (c + i s)
#[inline(always)]
fn turned(a: Complex, b: &Complex, (c, s): (f32, f32)) -> Complex {
    (each(|l| fma(b.1[l], -s, fma(b.0[l], c, a.0[l]))), each(|l| fma(b.1[l], c, fma(b.0[l], s, a.1[l]))))
}

impl Inverse {
    pub fn new() -> Self {
        let turn = (0..FULL).map(|k| sin_cos(TAU * k as f32 / FULL as f32)).map(|(s, c)| (c, s)).collect();
        Self { turn }
    }

    /// 481 bins to 960 samples. The imaginary part of the first and the last bin does not count.
    pub fn run(&self, bins: &[Complex; HALF + 1]) -> [Lane; FULL] {
        let zero = ([0.0; LANES], [0.0; LANES]);
        let (mut a, mut b) = ([zero; HALF], [zero; HALF]);
        for (k, a) in a.iter_mut().enumerate() {
            // Even samples go into the real part and odd samples into the imaginary part.
            let (x, y) = (&bins[k], &bins[HALF - k]);
            let real = if k == 0 { 0.0 } else { 1.0 };
            let sum = (each(|l| x.0[l] + y.0[l]), each(|l| real * (x.1[l] - y.1[l])));
            let diff = (each(|l| x.0[l] - y.0[l]), each(|l| real * (x.1[l] + y.1[l])));
            let (c, s) = self.turn[k];
            *a = turned(sum, &diff, (-s, c)); // Times i.
        }
        let mut stride = 1;
        for radix in STEPS {
            self.step(radix, stride, &a, &mut b);
            std::mem::swap(&mut a, &mut b);
            stride *= radix;
        }
        let mut out = [[0.0; LANES]; FULL];
        for (pair, (re, im)) in out.as_chunks_mut().0.iter_mut().zip(&a) {
            *pair = [each(|l| re[l] / FULL as f32), each(|l| im[l] / FULL as f32)];
        }
        out
    }

    /// One Stockham pass: it also sorts, so no bit reversal follows.
    #[inline(never)]
    fn step(&self, radix: usize, stride: usize, x: &[Complex; HALF], y: &mut [Complex; HALF]) {
        let left = HALF / stride / radix;
        for p in 0..left {
            for j in 0..radix {
                // Within the group, j k / radix of a turn. Between groups, j p / (radix left).
                let turns: [_; 5] = std::array::from_fn(|k| self.turn[(j * k * (FULL / radix) + j * p * 2 * stride) % FULL]);
                for i in 0..stride {
                    let mut sum = ([0.0; LANES], [0.0; LANES]);
                    for (k, turn) in turns[..radix].iter().enumerate() {
                        sum = turned(sum, &x[stride * (p + left * k) + i], *turn);
                    }
                    y[stride * (radix * p + j) + i] = sum;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn matches_the_definition() {
        let value = |i: usize, l: usize| ((i * 7919 + l * 31) % 101) as f32 / 50.0 - 1.0;
        let bins: [Complex; HALF + 1] = std::array::from_fn(|k| (each(|l| value(k, l)), each(|l| value(k + 40, l))));
        let out = Inverse::new().run(&bins);
        for (n, got) in out.iter().enumerate() {
            for (l, got) in got.iter().enumerate() {
                let (re, im) = (|k: usize| f64::from(bins[k].0[l]), |k: usize| f64::from(bins[k].1[l]));
                let mut want = re(0) + re(HALF) * if n % 2 == 0 { 1.0 } else { -1.0 };
                for k in 1..HALF {
                    let (s, c) = (TAU * (k * n % FULL) as f64 / FULL as f64).sin_cos();
                    want += 2.0 * (re(k) * c - im(k) * s);
                }
                assert!((f64::from(*got) - want / FULL as f64).abs() < 1e-6, "{n}: {got} {}", want / FULL as f64);
            }
        }
    }
}
