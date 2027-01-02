use crate::{Error, Note, Renderer, SYMBOLS, Voice, text};

impl Voice {
    /// Sing one complete phrase. Each Mandarin syllable or English vowel takes one note.
    pub fn sing(&self, lyrics: &str, notes: &[Note], vibrato: f32) -> Result<Vec<f32>, Error> {
        let Renderer::Ddsp(filter, style) = &self.vocoder else { return Err(Error::Style) };
        if lyrics.len() > 512 || notes.is_empty() || notes.len() > 64 || !(0.0..=1.5).contains(&vibrato) {
            return Err(Error::Score("invalid phrase size or vibrato"));
        }
        let mut end = 0;
        for note in notes {
            if !(40..=79).contains(&note.midi) || note.end < end + 10 || note.end > 3000 {
                return Err(Error::Score("expected MIDI 40..79, at least 100 ms per note and at most 30 seconds"));
            }
            end = note.end;
        }
        let (phones, from) = text::phones(lyrics, &self.lexicon)?;
        if phones.len() > 384 {
            return Err(Error::Score("too many phones"));
        }
        let mut vowels = Vec::new();
        for (i, phone) in phones.iter().enumerate() {
            let symbol = SYMBOLS[phone.symbol];
            let vowel = match phone.tone {
                0 => false,
                1..=5 => match symbol {
                    "m" | "n" => phones[i + 1].is_pause() || from[i] != from[i + 1],
                    _ => matches!(symbol.as_bytes()[0], b'a' | b'e' | b'i' | b'o' | b'u' | b'v') || symbol == "ê",
                },
                _ => matches!(symbol.as_bytes()[0], b'A' | b'E' | b'I' | b'O' | b'U'),
            };
            if vowel {
                vowels.push(i);
            }
        }
        if vowels.len() != notes.len() {
            return Err(Error::Score("expected one note per Mandarin syllable or English vowel"));
        }
        let frames = self.acoustic.for_song(&phones, &vowels, notes);
        let mut offsets = vec![0];
        for (i, len) in frames.lengths.iter().enumerate() {
            offsets.push(offsets[i] + len);
        }
        let mut plan = Vec::new();
        for (k, &v) in vowels.iter().enumerate() {
            let mut first = v;
            while first > 0 && !phones[first - 1].is_pause() && from[first - 1] == from[v] && (k == 0 || first > vowels[k - 1] + 1) {
                first -= 1;
            }
            let mut last = v + 1;
            while !phones[last].is_pause() && from[last] == from[v] && vowels.get(k + 1).is_none_or(|&next| from[next] != from[v]) {
                last += 1;
            }
            plan.push([offsets[first], offsets[v], offsets[v + 1], offsets[last]]);
        }
        Ok(filter.sing(&frames, *style, &plan, notes, vibrato))
    }
}
