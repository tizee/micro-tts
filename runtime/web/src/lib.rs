//! What `worker.js` calls. Text goes in through `room`, samples come out through `sound`.

use std::cell::RefCell;
use tomorin::{Error, Reader, Voice};

#[derive(Default)]
struct State {
    voice: Option<Voice>,
    reader: Reader,
    pieces: Vec<String>,
    input: Vec<u8>,
    sound: Vec<f32>,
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
    let voice = Voice::new(
        include_bytes!("../../../runs/lexicon.bin"),
        include_bytes!("../../../runs/acoustic/tomorin-text.bin"),
        include_bytes!("../../../runs/vocoder/tomorin.bin"),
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
    });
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
        let voice = self.voice.as_ref().ok_or(Error::Corrupt("not loaded"))?;
        while self.sound.is_empty() && !self.pieces.is_empty() {
            let reading = voice.read(&self.pieces.remove(0), speed)?;
            self.sound = reading.sound;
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
