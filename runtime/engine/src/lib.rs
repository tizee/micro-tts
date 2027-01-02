//! The numeric half of the voice: unpacking and the three networks. Built for speed, unlike the text half.
//!
//! The entry points are never inlined: inside a caller that is built for size, their loops would be slow.
#![forbid(unsafe_code)]

mod acoustic;
mod ddsp;
mod singing;
mod fft;
mod lzma;
mod math;
mod nn;
mod pack;
mod phone;
mod speller;
mod vocoder;

pub use acoustic::{Acoustic, Frames};
pub use ddsp::{SourceFilter, Style};
pub use singing::Note;
pub use pack::read;
pub use phone::{Phone, SYMBOLS};
pub use speller::Speller;
pub use vocoder::{HOP, RATE, Vocoder};

/// A voice file is damaged or belongs to another version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Corrupt(pub &'static str);
