//! What `worker.js` calls. Text goes in through `room`, samples come out through `sound`.

use std::cell::RefCell;
use tomorin::{Error, Reader, Style, Voice};

#[derive(Default)]
struct State {
    voice: Option<Voice>,
    reader: Reader,
    pieces: Vec<String>,
    input: Vec<u8>,
    sound: Vec<f32>,
    /// Pairs: a place in the whole text, counted as JavaScript does, and the sample of `sound` at which it begins.
    marks: Vec<u32>,
    /// How much of the text lies before the next piece, counted in the same way.
    before: usize,
    /// Gap owed only if another piece actually makes sound.
    gap: usize,
    /// Characters left out, or what went wrong.
    note: String,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
}

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with_borrow_mut(f)
}

/// Unpack the voice. False if that failed: see `note`.
#[unsafe(no_mangle)]
pub extern "C" fn load() -> bool {
    let voice = Voice::ddsp(
        include_bytes!("../../../voice/lexicon.bin"),
        include_bytes!("../../../voice/text.bin"),
        include_bytes!("../../../runs/vocoder/ddsp/filter.bin"),
    );
    with(|s| match voice {
        Ok(voice) => s.voice = Some(voice),
        Err(e) => s.note = e.to_string(),
    });
    with(|s| s.voice.is_some())
}

/// Where to put `size` bytes of UTF-8 for `add`.
#[unsafe(no_mangle)]
pub extern "C" fn room(size: usize) -> *mut u8 {
    with(|s| {
        s.input.resize(size, 0);
        s.input.as_mut_ptr()
    })
}

/// Take over the text that now lies in `room`.
#[unsafe(no_mangle)]
pub extern "C" fn add() {
    with(|s| {
        let text = std::str::from_utf8(&s.input).unwrap_or_default(); // The browser only makes valid UTF-8.
        s.pieces.extend(s.reader.push(text));
    });
}

/// No more text will come.
#[unsafe(no_mangle)]
pub extern "C" fn end() {
    with(|s| s.pieces.extend(s.reader.finish()));
}

/// Forget all text, for a new reading.
#[unsafe(no_mangle)]
pub extern "C" fn clear() {
    with(|s| {
        s.reader = Reader::new();
        s.pieces.clear();
        s.before = 0;
        s.gap = 0;
    });
}

/// Set timing adjustments at direct Mandarin/English boundaries.
#[unsafe(no_mangle)]
pub extern "C" fn smooth_switch(enabled: bool) {
    with(|s| {
        if let Some(voice) = &mut s.voice {
            voice.set_smooth_switch(enabled);
        }
    });
}

/// Set the style before reading a piece. See `engine.js` for the public options.
#[unsafe(no_mangle)]
pub extern "C" fn style(pitch: f32, range: f32, tract: f32, cord: f32, air: f32, shake: f32, voices: u32) -> bool {
    let style = Style { pitch, range, tract, cord, air, shake, voices };
    with(|s| s.voice.as_mut().is_some_and(|voice| voice.set_style(style).is_ok()))
}

/// Say the next piece. Returns the number of samples, 0 if no piece is ready, -1 for an error: see `note`.
#[unsafe(no_mangle)]
pub extern "C" fn next(speed: f32) -> i32 {
    with(|s| {
        s.note.clear();
        match s.next(speed) {
            Ok(()) => s.sound.len() as i32,
            Err(e) => {
                s.note = e.to_string();
                -1
            }
        }
    })
}

impl State {
    fn next(&mut self, speed: f32) -> Result<(), Error> {
        self.sound.clear();
        self.marks.clear();
        let voice = self.voice.as_ref().ok_or(Error::Corrupt("not loaded"))?;
        while self.sound.is_empty() && !self.pieces.is_empty() {
            let piece = self.pieces.remove(0);
            let (reading, pause) = voice.read_piece(&piece, speed)?;
            let gap = self.gap;
            if !reading.sound.is_empty() {
                self.gap = pause;
                if gap == 0 {
                    self.sound = reading.sound;
                } else {
                    self.sound.resize(gap, 0.0);
                    self.sound.extend_from_slice(&reading.sound);
                }
            }
            let mut places = vec![self.before];
            places.extend(piece.chars().scan(self.before, |place, c| {
                *place += c.len_utf16();
                Some(*place)
            }));
            self.marks = reading.marks.iter().flat_map(|m| [places[m.text] as u32, (gap + m.sample) as u32]).collect();
            self.before += piece.encode_utf16().count();
            self.note += &reading.skipped;
        }
        Ok(())
    }
}

/// The samples that `next` counted.
#[unsafe(no_mangle)]
pub extern "C" fn sound() -> *const f32 {
    with(|s| s.sound.as_ptr())
}

/// When each part of the text begins, for the sound of the last `next`: pairs of a place in the text and a sample.
#[unsafe(no_mangle)]
pub extern "C" fn marks() -> *const u32 {
    with(|s| s.marks.as_ptr())
}

/// How many numbers `marks` has.
#[unsafe(no_mangle)]
pub extern "C" fn marks_size() -> usize {
    with(|s| s.marks.len())
}

/// What `next` or `load` had to say, as UTF-8.
#[unsafe(no_mangle)]
pub extern "C" fn note() -> *const u8 {
    with(|s| s.note.as_ptr())
}

/// Bytes in `note`.
#[unsafe(no_mangle)]
pub extern "C" fn note_size() -> usize {
    with(|s| s.note.len())
}

/// Score records followed by the UTF-8 lyrics in `room`. Does not consume the speech stream.
#[unsafe(no_mangle)]
pub extern "C" fn sing(count: usize, vibrato: f32) -> i32 {
    with(|s| {
        let render = || {
            if count > 64 || s.input.len() < count * 3 {
                return Err(Error::Score("invalid score length"));
            }
            let (score, text) = s.input.split_at(count * 3);
            let notes: Vec<_> =
                score.as_chunks::<3>().0.iter().map(|b| tomorin::Note { midi: b[0], end: u16::from_le_bytes([b[1], b[2]]) as usize }).collect();
            let lyrics = std::str::from_utf8(text).map_err(|_| Error::Score("invalid lyrics"))?;
            s.voice.as_ref().ok_or(Error::Corrupt("not loaded"))?.sing(lyrics, &notes, vibrato)
        };
        match render() {
            Ok(sound) => {
                s.sound = sound;
                s.sound.len() as i32
            }
            Err(error) => {
                s.note = error.to_string();
                -1
            }
        }
    })
}
