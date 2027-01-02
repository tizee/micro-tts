use crate::{
    Frames, HOP, SourceFilter, Style,
    ddsp::BANDS,
    math::{exp, sin_cos},
    vocoder::fill,
};
use std::f32::consts::{LN_2, TAU};

/// MIDI pitch and exclusive end on the 100 Hz frame clock, measured from phrase start.
#[derive(Clone, Copy, Debug)]
pub struct Note {
    /// Absolute MIDI note number (40 through 79).
    pub midi: u8,
    /// Exclusive end frame, relative to the beginning of the phrase.
    pub end: usize,
}

impl Note {
    pub(crate) fn hz(self) -> f32 {
        440. * exp((self.midi as f32 - 69.) * LN_2 / 12.)
    }
}

// The first 64 bands describe periodic sound. Ignore the noise peak in aspirated attacks.
fn nucleus(bands: &[[f32; BANDS]], hz: &[f32]) -> usize {
    let power = |i: usize| bands[i][..64].iter().map(|v| exp(2. * v)).sum::<f32>();
    let mut best = bands.len() / 2;
    let mut score = 0.;
    for (i, &f) in hz.iter().enumerate() {
        if f == 0. {
            continue;
        }
        let distance = (i as f32 + 0.5) / bands.len() as f32 - 0.5;
        let energy = power(i).min(0.5 * (power(i.saturating_sub(1)) + power((i + 1).min(bands.len() - 1))));
        let weighted = energy * (1. - 3. * distance * distance);
        if weighted > score {
            best = i;
            score = weighted;
        }
    }
    best
}

// Move forward only. Ease into and out of the nucleus without replaying a diphthong backwards.
fn vowel_position(t: usize, length: usize, source: usize, center: usize) -> f32 {
    if length <= source {
        return (t as f32 + 0.5) * source as f32 / length as f32 - 0.5;
    }
    let attack = (center + 2).min(length / 3).min(10) as f32;
    let release = (source - center + 2).min(length / 3).min(12) as f32;
    let last = (source - 1) as f32;
    let center = center as f32;
    let width = center.min(last - center).min(0.45);
    let left = (length - 1 - t) as f32;
    let t = t as f32;
    if t < attack {
        (center - width) * (1. - (1. - t / attack).powi(2))
    } else if left < release {
        center + width + (last - center - width) * (1. - left / release).powi(2)
    } else {
        center + width * (t - attack - left + release) / (length as f32 - 1. - attack - release).max(1.)
    }
}

// Match only part of the level difference. Measure the hold, not a loud initial consonant.
pub(crate) fn balance(samples: &mut [f32], notes: &[Note]) {
    let mut start = 0;
    let mut levels = Vec::with_capacity(notes.len());
    for note in notes {
        let end = note.end * HOP;
        let edge = (end - start) / 4;
        let hold = &samples[start + edge..end - edge];
        levels.push((hold.iter().map(|x| x * x).sum::<f32>() / hold.len() as f32).sqrt().max(1e-6));
        start = end;
    }
    let target = levels.iter().sum::<f32>() / levels.len() as f32;
    let mut gain = 1.;
    start = 0;
    for (note, level) in notes.iter().zip(levels) {
        let next = (target / level).sqrt().clamp(0.65, 1.8);
        let end = note.end * HOP;
        if start == 0 {
            gain = next;
        }
        for sample in &mut samples[start..end] {
            gain += (next - gain) / (2 * HOP) as f32;
            *sample *= gain;
        }
        start = end;
    }
}

impl SourceFilter {
    /// Each span gives the start, vowel start, vowel end and end of a spoken syllable.
    #[inline(never)]
    pub fn sing(&self, spoken: &Frames, style: Style, spans: &[[usize; 4]], notes: &[Note], vibrato: f32) -> Vec<f32> {
        let Some(last) = notes.last() else { return Vec::new() };
        let total = last.end;
        let bands = self.envelopes(spoken, &fill(&spoken.hz));
        let mut sung = Vec::with_capacity(total + 1);
        let mut melody = Vec::with_capacity(total + 1);
        let mut start = 0;
        for (i, (&[a, b, c, d], note)) in spans.iter().zip(notes).enumerate() {
            let duration = note.end - start;
            let lead = if i == 0 { (b - a).min(13).min(duration / 3) } else { start - sung.len() };
            let advance = spans.get(i + 1).map_or(0, |s| (s[1] - s[0]).min(13).min(duration / 3));
            let tail = (d - c).min(14).min(duration / 4);
            let sustain = note.end - advance - sung.len() - lead - tail;
            let center = nucleus(&bands[b..c], &spoken.hz[b..c]);
            for (lo, hi, n) in [(a, b, lead), (b, c, sustain), (c, d, tail)] {
                for t in 0..n {
                    let pos =
                        if lo == b && hi == c { vowel_position(t, n, c - b, center) } else { (t as f32 + 0.5) * (hi - lo) as f32 / n as f32 - 0.5 };
                    let pos = pos.clamp(0., (hi - lo - 1) as f32);
                    let j = lo + pos as usize;
                    let k = (j + 1).min(hi - 1);
                    sung.push(std::array::from_fn(|l| bands[j][l] + pos.fract() * (bands[k][l] - bands[j][l])));
                }
            }
            for t in 0..duration {
                let pitch = note.midi as f32;
                let previous = notes[i.saturating_sub(1)].midi as f32;
                let next = notes.get(i + 1).map_or(pitch, |n| n.midi as f32);
                let blend = |distance: usize| 0.25 * (1. + sin_cos(TAU * distance.min(4) as f32 / 8.).1);
                let glide = (previous - pitch) * blend(t) + (next - pitch) * blend(duration - t);
                let depth = vibrato * (t.saturating_sub(15) as f32 / 20.).min(1.) * ((duration - t) as f32 / 8.).min(1.);
                let midi = pitch + glide + depth * sin_cos(TAU * 5.4 * (start + t) as f32 / 100.).0;
                melody.push(440. * exp((midi - 69.) * LN_2 / 12.));
            }
            start = note.end;
        }
        sung.push(sung[total - 1]);
        melody.push(melody[total - 1]);
        let mut sound = self.render(&sung, &melody, style, notes);
        for i in 0..HOP {
            let gain = i as f32 / HOP as f32;
            sound[i] *= gain;
            sound[total * HOP - 1 - i] *= gain;
        }
        sound
    }
}
