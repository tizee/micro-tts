//! Offline Mandarin and English speech in one voice, without dependencies.
//!
//! ```no_run
//! let read = |path| std::fs::read(path).unwrap();
//! let voice = tomorin::Voice::new(&read("lexicon.bin"), &read("text.bin"), &read("vocoder.bin"))?;
//! let sound = voice.speak("你好。", 1.0)?; // 24 kHz, one channel
//!
//! // Say a text while it is still being written.
//! let mut reader = tomorin::Reader::new();
//! for text in ["第一句。第", "二句。"] {
//!     for piece in reader.push(text) {
//!         let sound = voice.read(&piece, 1.0)?.sound; // Play it.
//!     }
//! }
//! # Ok::<(), tomorin::Error>(())
//! ```
#![forbid(unsafe_code)]

mod lexicon;
mod singing;
mod stream;
mod text;

pub use stream::Reader;
pub use tomorin_engine::{Frames, Note, Phone, RATE, SYMBOLS, Style};

use lexicon::Lexicon;
use std::fmt;
use tomorin_engine::{Acoustic, Corrupt, HOP, SourceFilter, Vocoder, read};

/// Why there is no sound.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A voice file is damaged or belongs to another version.
    Corrupt(&'static str),
    /// The text has characters without a known reading.
    Unreadable(String),
    /// Something like 25:70.
    Time(String),
    /// The text has nothing to say.
    Empty,
    /// The speed is not between 0.5 and 2.
    Speed,
    /// Invalid lyrics or score.
    Score(&'static str),
    /// Invalid DDSP controls, or an attempt to style a classic voice.
    Style,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Corrupt(what) => write!(f, "damaged voice file: {what}"),
            Self::Unreadable(characters) => write!(f, "cannot read these characters: {characters}"),
            Self::Time(text) => write!(f, "not a time: {text}"),
            Self::Empty => write!(f, "nothing to say"),
            Self::Style => write!(f, "invalid or unsupported DDSP style"),
            Self::Score(reason) => f.write_str(reason),
            Self::Speed => write!(f, "speed must be between 0.5 and 2"),
        }
    }
}

impl std::error::Error for Error {}

impl From<Corrupt> for Error {
    fn from(Corrupt(what): Corrupt) -> Self {
        Self::Corrupt(what)
    }
}

fn hanzi(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// Brings the usual sentence to an RMS of 0.12.
const GAIN: f32 = 0.89;

/// Seconds of silence after a piece. The networks learned clips with short edges, but longer pauses inside a text.
const AFTER_COMMA: f32 = 0.27;
const AFTER_SENTENCE: f32 = 0.55;

/// When a part of a text begins to sound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mark {
    /// Which character of the text, counted in `char`s.
    pub text: usize,
    /// Which sample of the sound.
    pub sample: usize,
}

/// Sound for a text that may hold anything.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    /// 24 kHz samples. Empty if there was nothing to say.
    pub sound: Vec<f32>,
    /// Characters left out.
    pub skipped: String,
    /// One for every Chinese character, word and number that is said, in order. A number is one, however many words it has.
    pub marks: Vec<Mark>,
}

enum Renderer {
    Classic(Box<Vocoder>),
    Ddsp(Box<SourceFilter>, Style),
}

/// Dictionary and both networks, ready to speak.
pub struct Voice {
    lexicon: Lexicon,
    acoustic: Acoustic,
    vocoder: Renderer,
    smooth_switch: bool,
}

impl Voice {
    /// Load the three files: `lexicon.bin`, the text model and the vocoder.
    pub fn new(lexicon: &[u8], acoustic: &[u8], vocoder: &[u8]) -> Result<Self, Error> {
        Self::load(lexicon, acoustic, vocoder, |small, exact| Ok(Renderer::Classic(Box::new(Vocoder::new(small, exact)?))))
    }

    /// Load a text model and a DDSP `filter.bin` instead of the classic neural vocoder.
    pub fn ddsp(lexicon: &[u8], acoustic: &[u8], filter: &[u8]) -> Result<Self, Error> {
        let mut voice = Self::load(lexicon, acoustic, filter, |small, exact| {
            Ok(Renderer::Ddsp(Box::new(SourceFilter::new(small, exact)?), Style::default()))
        })?;
        voice.set_smooth_switch(true);
        Ok(voice)
    }

    /// Adjust timing at adjacent Mandarin/English phones. On for DDSP, off for classic by default.
    pub fn set_smooth_switch(&mut self, enabled: bool) {
        self.smooth_switch = enabled;
    }

    /// Set controls for subsequent DDSP readings. Invalid controls leave the previous style intact.
    pub fn set_style(&mut self, style: Style) -> Result<(), Error> {
        let Renderer::Ddsp(_, current) = &mut self.vocoder else {
            return Err(Error::Style);
        };
        if !style.valid() {
            return Err(Error::Style);
        }
        *current = style;
        Ok(())
    }

    fn load(
        lexicon: &[u8],
        acoustic: &[u8],
        vocoder: &[u8],
        decode: fn(&[u8], &[u8]) -> Result<Renderer, Corrupt>,
    ) -> Result<Self, Error> {
        let weights = |file| <[_; 2]>::try_from(read(file)?).map_err(|_| Corrupt("number of blocks"));
        let acoustic = || weights(acoustic).and_then(|[small, exact]| Acoustic::new(&small, &exact));
        let vocoder = || weights(vocoder).and_then(|[small, exact]| decode(&small, &exact));
        let lexicon = || Lexicon::new(&read(lexicon)?);
        if cfg!(target_family = "wasm") {
            return Ok(Self { smooth_switch: false, lexicon: lexicon()?, acoustic: acoustic()?, vocoder: vocoder()? });
        }
        // Unpacking is most of the start time, and the files do not depend on each other.
        std::thread::scope(|s| {
            let (acoustic, vocoder) = (s.spawn(acoustic), s.spawn(vocoder));
            let failed = |_| Error::Corrupt("loader stopped");
            Ok(Self { smooth_switch: false, lexicon: lexicon()?, acoustic: acoustic.join().map_err(failed)??, vocoder: vocoder.join().map_err(failed)?? })
        })
    }

    /// Text to 24 kHz samples. `speed` 1 is the natural pace. Fails if a character has no known reading.
    pub fn speak(&self, text: &str, speed: f32) -> Result<Vec<f32>, Error> {
        Ok(self.speak_marked(text, speed)?.0)
    }

    fn speak_marked(&self, text: &str, speed: f32) -> Result<(Vec<f32>, Vec<Mark>), Error> {
        let (phones, from) = text::phones(text, &self.lexicon)?;
        let mut frames = self.frames(&phones, speed)?;
        if matches!(self.vocoder, Renderer::Classic(_)) {
            frames.breathe();
        }
        // The sound begins in the middle of the first frame, so frame n is at sample n * HOP.
        let mut marks: Vec<Mark> = Vec::new();
        let mut frame = 0;
        for ((phone, text), length) in phones.iter().zip(from).zip(&frames.lengths) {
            if !phone.is_pause() && marks.last().is_none_or(|m| m.text < text) {
                marks.push(Mark { text, sample: frame * HOP });
            }
            frame += length;
        }
        let mut sound = self.sound(&frames);
        // The same gain for every text, so that the pieces of a stream fit together.
        if matches!(self.vocoder, Renderer::Classic(_)) {
            sound.iter_mut().for_each(|v| *v = (*v * GAIN).clamp(-1.0, 1.0));
        }
        Ok((sound, marks))
    }

    /// Like `speak`, for one piece of a longer text that nobody checked. Leaves out what cannot be said, and ends with
    /// the pause that belongs before the next piece.
    pub fn read(&self, text: &str, speed: f32) -> Result<Reading, Error> {
        let (mut reading, pause) = self.read_piece(text, speed)?;
        reading.sound.resize(reading.sound.len() + pause, 0.0);
        Ok(reading)
    }

    /// Like `read`, but return the following pause in samples separately. A streaming player can
    /// insert it only when another nonempty piece arrives, without delaying the first piece.
    pub fn read_piece(&self, text: &str, speed: f32) -> Result<(Reading, usize), Error> {
        let pause = if text.trim_end().ends_with(['，', ',']) { AFTER_COMMA } else { AFTER_SENTENCE };
        let (mut text, mut skipped) = (text.to_owned(), String::new());
        loop {
            match self.speak_marked(&text, speed) {
                Ok((sound, marks)) => return Ok((Reading { sound, skipped, marks }, (pause / speed * RATE as f32) as usize)),
                Err(Error::Empty) => return Ok((Reading { sound: Vec::new(), skipped, marks: Vec::new() }, 0)),
                Err(Error::Unreadable(bad)) => {
                    text = text.chars().map(|c| if bad.contains(c) { ' ' } else { c }).collect();
                    skipped += &bad;
                }
                Err(Error::Time(time)) => {
                    // Not a time of day, so say the numbers.
                    text = text.replace(&time, &time.replace(':', " "));
                    skipped.push(':');
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// First step: how the text is said.
    pub fn phones(&self, text: &str) -> Result<Vec<Phone>, Error> {
        Ok(text::phones(text, &self.lexicon)?.0)
    }

    /// Second step: spectrum and pitch.
    pub fn frames(&self, phones: &[Phone], speed: f32) -> Result<Frames, Error> {
        if !(0.5..=2.0).contains(&speed) {
            return Err(Error::Speed);
        }
        Ok(self.acoustic.run_with_switches(phones, speed, self.smooth_switch))
    }

    /// Third step: samples, not yet at an even loudness.
    pub fn sound(&self, frames: &Frames) -> Vec<f32> {
        match &self.vocoder {
            Renderer::Classic(net) => net.run(frames),
            Renderer::Ddsp(net, style) => net.run(frames, *style),
        }
    }
}
