//! The few layers both networks use. Data is frame by frame: all channels of one frame are neighbours.
//!
//! Everything is safe Rust on fixed-size arrays, which the compiler turns into vector code.

use crate::{
    Corrupt,
    math::{fma, gelu},
    pack::Weights,
};

/// Outputs computed side by side, and frames computed together. 6 x 16 sums fill 24 of the 32 NEON registers.
const LANES: usize = 16;
const TILE: usize = 6;
/// Frames per pass through a block, so that the values stay in the cache.
pub const BATCH: usize = 8 * TILE;

fn sum<const W: usize>(x: &[f32; W], f: impl Fn(f32) -> f32) -> f32 {
    let (chunks, rest) = x.as_chunks::<8>();
    let mut lanes = [0.0; 8];
    for c in chunks {
        for (lane, v) in lanes.iter_mut().zip(c) {
            *lane += f(*v);
        }
    }
    lanes.iter().sum::<f32>() + rest.iter().map(|v| f(*v)).sum::<f32>()
}

/// A matrix and an offset. Weights lie in strips of 16 outputs, so a sum never crosses the lanes of a vector.
pub struct Linear {
    inputs: usize,
    outputs: usize,
    strips: Vec<[f32; LANES]>,
    bias: Vec<[f32; LANES]>,
}

impl Linear {
    /// `weight` holds one row per output.
    #[cold]
    fn new(inputs: usize, weight: &[f32], bias: &[f32]) -> Self {
        let outputs = bias.len();
        let count = outputs.div_ceil(LANES);
        let mut strips = vec![[0.0; LANES]; count * inputs];
        let mut offsets = vec![[0.0; LANES]; count];
        for (o, (row, b)) in weight.chunks_exact(inputs).zip(bias).enumerate() {
            offsets[o / LANES][o % LANES] = *b;
            for (i, w) in row.iter().enumerate() {
                strips[o / LANES * inputs + i][o % LANES] = *w;
            }
        }
        Self { inputs, outputs, strips, bias: offsets }
    }

    #[cold]
    pub fn read(w: &mut Weights, inputs: usize, outputs: usize) -> Result<Self, Corrupt> {
        let weight = w.matrix(outputs, inputs)?;
        Ok(Self::new(inputs, &weight, &w.vector(outputs)?))
    }

    /// A convolution over three frames is a matrix on three neighbouring frames. See `around`.
    pub fn read_conv3(w: &mut Weights, inputs: usize, outputs: usize) -> Result<Self, Corrupt> {
        let stored = w.matrix(outputs, 3 * inputs)?;
        let mut weight = vec![0.0; stored.len()];
        for (new, old) in weight.chunks_exact_mut(3 * inputs).zip(stored.chunks_exact(3 * inputs)) {
            for (i, taps) in old.as_chunks::<3>().0.iter().enumerate() {
                for (k, v) in taps.iter().enumerate() {
                    new[k * inputs + i] = *v;
                }
            }
        }
        Ok(Self::new(3 * inputs, &weight, &w.vector(outputs)?))
    }

    /// One row of `out` per `step` values of `x`. Rows of `x` may overlap.
    pub fn apply(&self, x: &[f32], step: usize, out: &mut [f32]) {
        let mut x = x;
        let mut tiles = out.chunks_exact_mut(TILE * self.outputs);
        for rows in &mut tiles {
            self.rows::<TILE>(x, step, rows);
            x = &x[TILE * step..];
        }
        for (t, row) in tiles.into_remainder().chunks_exact_mut(self.outputs).enumerate() {
            self.rows::<1>(&x[t * step..], step, row);
        }
    }

    fn rows<const F: usize>(&self, x: &[f32], step: usize, out: &mut [f32]) {
        let frames: [&[f32]; F] = std::array::from_fn(|f| &x[f * step..][..self.inputs]);
        let columns: Vec<[f32; F]> = (0..self.inputs).map(|i| std::array::from_fn(|f| frames[f][i])).collect();
        for (s, (strip, bias)) in self.strips.chunks_exact(self.inputs).zip(&self.bias).enumerate() {
            let sums = tile(strip, &columns, bias);
            for (row, sums) in out.chunks_exact_mut(self.outputs).zip(&sums) {
                let part = &mut row[s * LANES..];
                match part.first_chunk_mut::<LANES>() {
                    Some(full) => *full = *sums,
                    None => part.copy_from_slice(&sums[..part.len()]),
                }
            }
        }
    }
}

#[inline(never)]
fn tile<const F: usize>(strip: &[[f32; LANES]], x: &[[f32; F]], bias: &[f32; LANES]) -> [[f32; LANES]; F] {
    let mut sums = [*bias; F];
    for (w, x) in strip.iter().zip(x) {
        for (sum, x) in sums.iter_mut().zip(x) {
            for (s, w) in sum.iter_mut().zip(w) {
                *s = fma(*w, *x, *s);
            }
        }
    }
    sums
}

/// Add an empty frame at both ends, for a convolution over three frames.
pub fn around(x: &[f32], width: usize) -> Vec<f32> {
    let edge = std::iter::repeat_n(0.0, width);
    edge.clone().chain(x.iter().copied()).chain(edge).collect()
}

/// Bring every frame to the same mean and spread, then scale and shift each channel.
pub struct Norm<const W: usize> {
    scale: [f32; W],
    shift: [f32; W],
}

fn row<const W: usize>(w: &mut Weights) -> Result<[f32; W], Corrupt> {
    w.vector(W)?.try_into().map_err(|_| Corrupt("row length"))
}

impl<const W: usize> Norm<W> {
    pub fn read(w: &mut Weights) -> Result<Self, Corrupt> {
        Ok(Self { scale: row(w)?, shift: row(w)? })
    }

    pub fn apply(&self, x: &mut [f32; W]) {
        let mean = sum(x, |v| v) / W as f32;
        let spread = sum(x, |v| (v - mean) * (v - mean)) / W as f32;
        let factor = 1.0 / (spread + 1e-5).sqrt();
        for ((v, scale), shift) in x.iter_mut().zip(&self.scale).zip(&self.shift) {
            *v = fma((*v - mean) * factor, *scale, *shift);
        }
    }
}

/// ConvNeXt block: every channel over time, then all channels of one frame.
pub struct Block<const W: usize> {
    scale: [f32; W],
    taps: Vec<[f32; W]>,
    bias: [f32; W],
    norm: Norm<W>,
    up: Linear,
    down: Linear,
}

impl<const W: usize> Block<W> {
    #[cold]
    pub fn read(w: &mut Weights, kernel: usize) -> Result<Self, Corrupt> {
        let scale = row(w)?;
        let stored = w.matrix(W, kernel)?;
        let taps = (0..kernel).map(|k| std::array::from_fn(|c| stored[c * kernel + k])).collect();
        Ok(Self { scale, taps, bias: row(w)?, norm: Norm::read(w)?, up: Linear::read(w, W, 2 * W)?, down: Linear::read(w, 2 * W, W)? })
    }

    pub fn stack(w: &mut Weights, kernel: usize, count: usize) -> Result<Vec<Self>, Corrupt> {
        (0..count).map(|_| Self::read(w, kernel)).collect()
    }

    pub fn apply(&self, x: &mut [[f32; W]]) {
        let half = self.taps.len() / 2;
        let mut over_time = vec![self.bias; x.len()];
        for (t, y) in over_time.iter_mut().enumerate() {
            let first = half.saturating_sub(t);
            for (tap, x) in self.taps[first..].iter().zip(&x[(t + first) - half..]) {
                for ((y, tap), x) in y.iter_mut().zip(tap).zip(x) {
                    *y = fma(*tap, *x, *y);
                }
            }
        }
        let (mut wide, mut change) = (vec![0.0; 2 * W * BATCH], vec![0.0; W * BATCH]);
        for (x, y) in x.chunks_mut(BATCH).zip(over_time.chunks_mut(BATCH)) {
            y.iter_mut().for_each(|y| self.norm.apply(y));
            let (wide, change) = (&mut wide[..2 * W * x.len()], &mut change[..W * x.len()]);
            self.up.apply(y.as_flattened(), W, wide);
            wide.iter_mut().for_each(|v| *v = gelu(*v));
            self.down.apply(wide, 2 * W, change);
            for (x, change) in x.iter_mut().zip(change.as_chunks::<W>().0) {
                for ((x, change), scale) in x.iter_mut().zip(change).zip(&self.scale) {
                    *x = fma(*change, *scale, *x);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_give_the_plain_matrix_product() {
        let (inputs, outputs, rows) = (5, 21, 8); // Neither fits the tile.
        let value = |i: usize| ((i * 7919) % 101) as f32 / 50.0 - 1.0;
        let weight: Vec<f32> = (0..inputs * outputs).map(value).collect();
        let bias: Vec<f32> = (0..outputs).map(|i| value(i + 3)).collect();
        let x: Vec<f32> = (0..rows * inputs).map(|i| value(i + 11)).collect();
        let mut out = vec![0.0; rows * outputs];
        Linear::new(inputs, &weight, &bias).apply(&x, inputs, &mut out);
        for (i, got) in out.iter().enumerate() {
            let (t, o) = (i / outputs, i % outputs);
            let want: f32 = bias[o] + (0..inputs).map(|c| weight[o * inputs + c] * x[t * inputs + c]).sum::<f32>();
            assert!((got - want).abs() < 1e-5, "{t} {o}: {got} {want}");
        }
    }
}
