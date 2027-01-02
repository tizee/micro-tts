use crate::{
    Frames, HOP, SourceFilter, Style,
    math::{exp, sin_cos},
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

impl SourceFilter {
    /// Each span gives the start, vowel start, vowel end and end of a spoken syllable.
    #[inline(never)]
    pub fn sing(&self, spoken: &Frames, style: Style, spans: &[[usize; 4]], notes: &[Note], vibrato: f32) -> Vec<f32> {
        let Some(last) = notes.last() else { return Vec::new() };
        let total = last.end;
        let mut sung = Frames { mel: Vec::with_capacity(total + 1), hz: Vec::with_capacity(total + 1), lengths: vec![] };
        let mut melody = Vec::with_capacity(total + 1);
        let mut start = 0;
        for (i, (&[a, b, c, d], note)) in spans.iter().zip(notes).enumerate() {
            let duration = note.end - start;
            let lead = if i == 0 { (b - a).min(13).min(duration / 3) } else { start - sung.hz.len() };
            let advance = spans.get(i + 1).map_or(0, |s| (s[1] - s[0]).min(13).min(duration / 3));
            let tail = (d - c).min(14).min(duration / 4);
            let sustain = note.end - advance - sung.hz.len() - lead - tail;
            // A break in voicing must not land in the held part of a long vowel.
            let (mut left, mut right, mut run) = (b, b, b);
            for (j, &hz) in (b..c).zip(&spoken.hz[b..c]) {
                if hz == 0. {
                    run = j + 1;
                } else if j - run >= right - left {
                    (left, right) = (run, j);
                }
            }
            let center = (left + right) / 2;
            for (lo, hi, n) in [(a, b, lead), (b, c, sustain), (c, d, tail)] {
                for t in 0..n {
                    // Preserve transitions and spend extra time in the voiced middle.
                    let pos = if lo == b && hi == c && n > c - b {
                        let attack = center - b;
                        let release = c - 1 - center;
                        if t < attack {
                            b + t
                        } else if t >= n - release {
                            c - (n - t)
                        } else {
                            let radius = (center - left).min(right - center).min(3);
                            let phase = (t - attack) as f32 / (n - attack - release) as f32;
                            (center as f32 + radius as f32 * sin_cos(TAU * phase).0).round() as usize
                        }
                    } else {
                        lo + t * (hi - lo) / n
                    };
                    sung.mel.push(spoken.mel[pos]);
                    sung.hz.push(spoken.hz[pos]);
                }
            }
            for t in 0..duration {
                let pitch = note.midi as f32;
                let previous = notes[i.saturating_sub(1)].midi as f32;
                let glide = (1.0 - t as f32 / 7.).max(0.);
                let depth = vibrato * (t.saturating_sub(15) as f32 / 20.).min(1.);
                let midi = pitch + (previous - pitch) * glide + depth * sin_cos(TAU * 5.4 * (start + t) as f32 / 100.).0;
                melody.push(440. * exp((midi - 69.) * LN_2 / 12.));
            }
            start = note.end;
        }
        sung.hz.push(sung.hz[total - 1]);
        sung.mel.push(sung.mel[total - 1]);
        melody.push(melody[total - 1]);
        let mut sound = self.render(&sung, style, Some(&melody));
        sound.truncate(total * HOP);
        for i in 0..HOP {
            let gain = i as f32 / HOP as f32;
            sound[i] *= gain;
            sound[total * HOP - 1 - i] *= gain;
        }
        sound
    }
}
