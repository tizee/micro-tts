//! The voice files: LZMA blocks, and INT8 weights with one FP16 scale per row.

use crate::{Corrupt, lzma};

/// Decode the blocks of one file from `pack.py`.
#[inline(never)]
pub fn read(mut data: &[u8]) -> Result<Vec<Vec<u8>>, Corrupt> {
    let mut blocks = Vec::new();
    while !data.is_empty() {
        // Three bytes of length, then the number of the encoder settings, which LZMA2 repeats itself.
        let ([a, b, c, _], rest) = data.split_first_chunk().ok_or(Corrupt("block header"))?;
        let size = u32::from_le_bytes([*a, *b, *c, 0]) as usize;
        let block;
        (block, data) = size.checked_sub(1).and_then(|n| rest.split_at_checked(n)).ok_or(Corrupt("block size"))?;
        blocks.push(lzma::decode(block)?);
    }
    Ok(blocks)
}

fn half(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(bytes));
    let (sign, exponent, fraction) = (bits >> 15 << 31, bits >> 10 & 31, bits & 1023);
    let size = match exponent {
        0 => fraction as f32 / (1u32 << 24) as f32,
        _ => f32::from_bits((exponent + 112) << 23 | fraction << 13), // The writer refuses infinite weights.
    };
    f32::from_bits(size.to_bits() | sign)
}

/// Hands out the tensors in the order in which PyTorch lists them.
pub struct Weights<'a> {
    small: &'a [u8],
    exact: &'a [u8],
}

impl<'a> Weights<'a> {
    pub fn new(small: &'a [u8], exact: &'a [u8]) -> Self {
        Self { small, exact }
    }

    pub fn vector(&mut self, count: usize) -> Result<Vec<f32>, Corrupt> {
        let (head, rest) = self.exact.split_at_checked(2 * count).ok_or(Corrupt("FP16 weights"))?;
        self.exact = rest;
        Ok(head.as_chunks().0.iter().map(|b| half(*b)).collect())
    }

    /// Row by row.
    pub fn matrix(&mut self, rows: usize, columns: usize) -> Result<Vec<f32>, Corrupt> {
        let (head, rest) = self.small.split_at_checked(rows * columns).ok_or(Corrupt("INT8 weights"))?;
        self.small = rest;
        let scale = self.vector(rows)?;
        Ok(head.chunks_exact(columns).zip(scale).flat_map(|(row, s)| row.iter().map(move |b| f32::from(*b as i8) * s)).collect())
    }

    /// Fail if the file holds more than the network used.
    pub fn finish(self) -> Result<(), Corrupt> {
        if self.small.is_empty() && self.exact.is_empty() { Ok(()) } else { Err(Corrupt("weights do not fit the network")) }
    }
}
