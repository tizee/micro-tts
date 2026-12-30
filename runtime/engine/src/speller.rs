//! English spelling to phones.

use crate::{
    Corrupt,
    nn::{Block, Linear, Norm},
    pack::Weights,
};

const WIDTH: usize = 40;
/// The network saw words followed by blanks in training.
const PADDED: usize = 24;
const LETTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyz'";

/// Small network that gives zero, one or two phones for every letter.
pub struct Speller {
    letters: Vec<f32>,
    blocks: Vec<Block<WIDTH>>,
    norm: Norm<WIDTH>,
    head: Linear,
    sounds: Vec<String>,
}

impl Speller {
    /// `sounds` has one line for every output of the network.
    #[cold]
    pub fn new(sounds: &str, small: &[u8], exact: &[u8]) -> Result<Self, Corrupt> {
        let sounds: Vec<String> = sounds.split('\n').map(|s| s.replace('_', " ")).collect();
        let mut w = Weights::new(small, exact);
        let net = Self {
            letters: w.matrix(LETTERS.len() + 1, WIDTH)?,
            blocks: Block::stack(&mut w, 7, 4)?,
            norm: Norm::read(&mut w)?,
            head: Linear::read(&mut w, WIDTH, sounds.len())?,
            sounds,
        };
        w.finish()?;
        Ok(net)
    }

    /// Phones such as `HH AH0 L OW1` for a word in lower case.
    #[cold]
    pub fn spell(&self, word: &str) -> String {
        let mut codes: Vec<usize> = word.bytes().filter_map(|b| LETTERS.iter().position(|l| *l == b)).map(|i| i + 1).collect();
        let count = codes.len();
        codes.resize(count.max(PADDED), 0);
        let mut x: Vec<[f32; WIDTH]> = codes.iter().map(|k| std::array::from_fn(|c| self.letters[k * WIDTH + c])).collect();
        self.blocks.iter().for_each(|b| b.apply(&mut x));
        x.truncate(count);
        x.iter_mut().for_each(|x| self.norm.apply(x));
        let mut scores = vec![0.0; count * self.sounds.len()];
        self.head.apply(x.as_flattened(), WIDTH, &mut scores);
        let best = scores.chunks_exact(self.sounds.len()).filter_map(|row| (0..row.len()).max_by(|a, b| row[*a].total_cmp(&row[*b])));
        best.map(|k| self.sounds[k].as_str()).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
    }
}
