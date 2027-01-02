//! Phones to a mel spectrogram and pitch, one frame every 10 ms.

use crate::{
    Corrupt,
    math::{exp, ln, sin_cos},
    nn::{BATCH, Block, Linear, around},
    pack::Weights,
    phone::{Phone, SYMBOLS},
};
use std::f32::consts::TAU;

const WIDTH: usize = 128;
const TONES: usize = 9;
/// Bands of the mel spectrogram.
pub const MELS: usize = 80;
/// Mel bands below 2.2 kHz, narrow enough to show single harmonics.
const COMB: usize = 40;

/// What the vocoder needs to know about every frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Frames {
    /// Natural logarithm of the mel magnitudes.
    pub mel: Vec<[f32; MELS]>,
    /// Pitch in Hz, 0 where the voice does not vibrate.
    pub hz: Vec<f32>,
    /// How many frames every phone lasts.
    pub lengths: Vec<usize>,
}

impl Frames {
    /// Add breath where there is no pitch. Predicted breath is too smooth: the vocoder would repeat it every frame and buzz at 100 Hz.
    #[inline(never)]
    pub fn breathe(&mut self) {
        let mut noise = gaussian(0);
        for (mel, _) in self.mel.iter_mut().zip(&self.hz).filter(|(_, hz)| **hz <= 0.0) {
            for v in mel {
                *v += 0.3 * noise();
            }
        }
    }
}

pub(crate) fn gaussian(mut state: u64) -> impl FnMut() -> f32 {
    let mut uniform = move || {
        // SplitMix64. The same text always gives the same sound.
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (state ^ state >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ z >> 31) >> 40) as f32 / (1_u32 << 24) as f32
    };
    move || (-2.0 * ln(1.0 - uniform())).sqrt() * sin_cos(TAU * uniform()).1
}

/// The text model.
pub struct Acoustic {
    symbol: Vec<f32>,
    tone: Vec<f32>,
    encoder: Vec<Block<WIDTH>>,
    length: Linear,
    place: Linear,
    melody: Vec<Block<WIDTH>>,
    tune: Linear,
    pitch: Linear,
    decoder: Vec<Block<WIDTH>>,
    head: Linear,
    centers: [f32; COMB],
}

impl Acoustic {
    /// Read the weights: INT8 matrices and FP16 vectors.
    #[cold]
    pub fn new(small: &[u8], exact: &[u8]) -> Result<Self, Corrupt> {
        let mut w = Weights::new(small, exact);
        let net = Self {
            symbol: w.matrix(SYMBOLS.len(), WIDTH)?,
            tone: w.matrix(TONES, WIDTH)?,
            encoder: Block::stack(&mut w, 7, 3)?,
            length: Linear::read_conv3(&mut w, WIDTH, 1)?,
            place: Linear::read(&mut w, 4, WIDTH)?,
            melody: Block::stack(&mut w, 17, 1)?,
            tune: Linear::read(&mut w, WIDTH, 2)?,
            pitch: Linear::read(&mut w, COMB + 2, WIDTH)?,
            decoder: Block::stack(&mut w, 17, 2)?,
            head: Linear::read(&mut w, WIDTH, MELS)?,
            centers: std::array::from_fn(center),
        };
        w.finish()?;
        Ok(net)
    }

    /// `speed` 1 is the natural pace.
    #[inline(never)]
    pub fn run(&self, phones: &[Phone], speed: f32) -> Frames {
        self.run_with_switches(phones, speed, false)
    }

    /// Optional bilingual timing, before frame expansion so pitch and marks follow the new lengths.
    #[inline(never)]
    pub fn run_with_switches(&self, phones: &[Phone], speed: f32, smooth: bool) -> Frames {
        self.decode(phones, speed, smooth, &[], &[])
    }

    /// Keep speech timing, but let voiced vowels follow the register of the song.
    #[inline(never)]
    pub fn for_song(&self, phones: &[Phone], vowels: &[usize], notes: &[crate::Note]) -> Frames {
        self.decode(phones, 1.0, false, vowels, notes)
    }

    fn decode(&self, phones: &[Phone], speed: f32, smooth: bool, vowels: &[usize], notes: &[crate::Note]) -> Frames {
        let (codes, mut counts) = self.encode(phones, speed);
        if smooth {
            // Median residuals in 10 ms frames from aligned mixed speech. Never cross a pause.
            for (pair, frames) in phones.windows(2).zip(&mut counts) {
                let extra = match (pair[0].tone, pair[1].tone) {
                    (2..=5, 6..=8) => 1.,
                    (6..=8, 1..=5) if matches!(SYMBOLS[pair[0].symbol], "P" | "T" | "K" | "B" | "D" | "G") => 3.,
                    _ => continue,
                };
                *frames += (extra / speed).round_ties_even() as usize;
            }
        }
        let mut x = self.expand(&codes, &counts);
        let frames = x.len();
        self.melody.iter().for_each(|b| b.apply(&mut x));
        let mut tune = vec![0.0; 2 * frames];
        self.tune.apply(x.as_flattened(), WIDTH, &mut tune);
        let mut hz: Vec<f32> = tune.as_chunks().0.iter().map(|[pitch, voice]| if *voice > 0.0 { 300.0 * exp(pitch / 4.0) } else { 0.0 }).collect();
        let mut phone = 0;
        let mut at = 0;
        for (&vowel, note) in vowels.iter().zip(notes) {
            at += counts[phone..vowel].iter().sum::<usize>();
            phone = vowel;
            let target = note.hz().clamp(185., 400.);
            for f in &mut hz[at..at + counts[vowel]] {
                if *f > 0. {
                    *f = (*f * target).sqrt();
                }
            }
        }
        // The spectrum follows a known pitch, or its harmonics blur and sound breathy.
        let comb: Vec<[f32; COMB + 2]> = hz.iter().map(|hz| self.harmonics(*hz)).collect();
        let mut part = vec![0.0; WIDTH * BATCH];
        for (x, comb) in x.chunks_mut(BATCH).zip(comb.chunks(BATCH)) {
            let part = &mut part[..WIDTH * x.len()];
            self.pitch.apply(comb.as_flattened(), COMB + 2, part);
            x.as_flattened_mut().iter_mut().zip(part).for_each(|(x, p)| *x += *p);
        }
        self.decoder.iter().for_each(|b| b.apply(&mut x));
        let mut mel = vec![[0.0; MELS]; frames];
        self.head.apply(x.as_flattened(), WIDTH, mel.as_flattened_mut());
        mel.as_flattened_mut().iter_mut().for_each(|v| *v = *v * 3.0 - 5.0);
        Frames { mel, hz, lengths: counts }
    }

    /// A code for every phone, and how many frames it lasts.
    fn encode(&self, phones: &[Phone], speed: f32) -> (Vec<[f32; WIDTH]>, Vec<usize>) {
        let mut x: Vec<[f32; WIDTH]> = phones
            .iter()
            .map(|p| std::array::from_fn(|c| self.symbol[p.symbol * WIDTH + c] + self.tone[usize::from(p.tone) * WIDTH + c]))
            .collect();
        self.encoder.iter().for_each(|b| b.apply(&mut x));
        let mut length = vec![0.0; phones.len()];
        self.length.apply(&around(x.as_flattened(), WIDTH), WIDTH, &mut length);
        let frames = phones.iter().zip(length).map(|(p, length)| {
            let least = if p.is_pause() { 0.0 } else { 2.0 };
            ((exp(length) - 1.0) / speed).round_ties_even().max(least) as usize
        });
        (x, frames.collect())
    }

    /// Repeat each code for its frames and mark the position inside the phone.
    fn expand(&self, codes: &[[f32; WIDTH]], counts: &[usize]) -> Vec<[f32; WIDTH]> {
        let place: Vec<[f32; 4]> = counts
            .iter()
            .flat_map(|n| (0..*n).map(move |i| (i as f32, *n as f32)))
            .map(|(i, n)| {
                let ratio = (i + 0.5) / n;
                [ratio, ratio * ratio, ln(i + 1.0) / 3.0, ln(n) / 3.0]
            })
            .collect();
        let mut x = vec![[0.0; WIDTH]; place.len()];
        self.place.apply(place.as_flattened(), 4, x.as_flattened_mut());
        let repeated = codes.iter().zip(counts).flat_map(|(code, n)| std::iter::repeat_n(code, *n));
        for (x, code) in x.iter_mut().zip(repeated) {
            x.iter_mut().zip(code).for_each(|(x, c)| *x += *c);
        }
        x
    }

    /// Where every low mel band sits between the harmonics: 1 on a harmonic, -1 between two.
    fn harmonics(&self, hz: f32) -> [f32; COMB + 2] {
        if hz <= 0.0 {
            return [0.0; COMB + 2];
        }
        let safe = hz.max(50.0);
        let mut out = [1.0; COMB + 2];
        for (out, center) in out.iter_mut().zip(&self.centers) {
            *out = sin_cos(TAU * center / safe).1;
        }
        out[COMB] = ln(safe / 300.0);
        out
    }
}

/// Middle of a mel band in Hz, on the Slaney scale from 0 to 12 kHz: even steps to 1 kHz, then even ratios.
fn center(band: usize) -> f32 {
    let step = ln(6.4) / 27.0;
    let top = 15.0 + ln(12.0) / step;
    let mel = top * (band + 1) as f32 / (MELS + 1) as f32;
    if mel < 15.0 { mel * 200.0 / 3.0 } else { 1000.0 * exp((mel - 15.0) * step) }
}
