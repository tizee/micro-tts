//! Show the steps for every line of a file, so that `compare.py` can hold them against the Python code.
//!
//! `stages TEXTS` prints the phones. `stages TEXTS FOLDER` also writes spectrum, pitch and sound without breath.

use std::{env, error::Error, fs, io::Write, path::Path};
use tomorin::{SYMBOLS, Voice};

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = env::args().skip(1).collect();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../voice");
    let file = |name| fs::read(root.join(name));
    let voice = if arguments.get(2).is_some_and(|s| s == "ddsp") {
        Voice::ddsp(&file("lexicon.bin")?, &file("text.bin")?, &file("../runs/vocoder/ddsp/filter.bin")?)?
    } else {
        Voice::new(&file("lexicon.bin")?, &file("text.bin")?, &file("vocoder.bin")?)?
    };
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for (i, text) in fs::read_to_string(&arguments[0])?.split('\n').enumerate() {
        match voice.phones(text) {
            Ok(phones) => {
                let names: Vec<String> = phones.iter().map(|p| format!("{}:{}", SYMBOLS[p.symbol], p.tone)).collect();
                writeln!(out, "{}", names.join(" "))?;
                if let Some(folder) = arguments.get(1) {
                    let frames = voice.frames(&phones, 1.0)?;
                    let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
                    fs::write(format!("{folder}/{i}.mel"), bytes(frames.mel.as_flattened()))?;
                    fs::write(format!("{folder}/{i}.hz"), bytes(&frames.hz))?;
                    fs::write(format!("{folder}/{i}.sound"), bytes(&voice.sound(&frames)))?;
                }
            }
            Err(e) => writeln!(out, "ERROR {e}")?,
        }
    }
    Ok(())
}
