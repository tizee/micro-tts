//! The sounds that the text model knows.

use crate::Corrupt;

/// Every sound of the text model, in the order of its table: pauses, Mandarin initials and finals, English phones.
#[rustfmt::skip]
pub static SYMBOLS: [&str; 108] = [
    "^", ",", ".", "!", "?",
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
    "a", "o", "e", "ê", "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "ong", "er", "i", "ii", "iii", "ia", "io", "ie",
    "iao", "iou", "ian", "in", "iang", "ing", "iong", "u", "ua", "uo", "uai", "uei", "uan", "uen", "uang", "ueng", "v",
    "ve", "van", "vn", "n", "ng", "m",
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
];

/// One sound and how it is said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Phone {
    /// Position in [`SYMBOLS`].
    pub symbol: usize,
    /// 0 for a pause, 1 to 5 for Mandarin, 6 to 8 for English stress.
    pub tone: u8,
}

impl Phone {
    /// Look up a sound by its name.
    pub fn new(symbol: &str, tone: u8) -> Result<Self, Corrupt> {
        // m and n stand in the table twice. The model learned the later entry.
        let symbol = SYMBOLS.iter().rposition(|s| *s == symbol).ok_or(Corrupt("unknown sound"))?;
        Ok(Self { symbol, tone })
    }

    /// Whether this is silence.
    pub fn is_pause(self) -> bool {
        self.tone == 0
    }
}
