//! The voice is part of the program.
//!
//! `tomorin say TEXT OUT.wav [SPEED]` writes a file.
//! `tomorin read [SPEED]` reads text from standard input while it arrives, and writes 24 kHz 16-bit mono samples to
//! standard output. Close the output to interrupt it.

use std::{
    env, fs,
    io::{self, Read, Write},
    process::ExitCode,
    time::Instant,
};
use tomorin::{RATE, Reader, Voice};

const USAGE: &str = "usage: tomorin say TEXT OUT.wav [SPEED]\n       tomorin read [SPEED] < text > samples";

fn samples(sound: &[f32]) -> impl Iterator<Item = u8> {
    sound.iter().flat_map(|v| ((v * 32767.0).round() as i16).to_le_bytes())
}

fn wav(sound: &[f32]) -> Vec<u8> {
    let (rate, size) = (RATE as u32, 2 * sound.len() as u32);
    let mut out = Vec::with_capacity(44 + 2 * sound.len());
    out.extend(b"RIFF");
    out.extend((36 + size).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16_u32.to_le_bytes());
    out.extend([1, 0, 1, 0]); // PCM, one channel.
    out.extend(rate.to_le_bytes());
    out.extend((2 * rate).to_le_bytes());
    out.extend([2, 0, 16, 0]); // Two bytes per sample.
    out.extend(b"data");
    out.extend(size.to_le_bytes());
    out.extend(samples(sound));
    out
}

type Outcome = Result<(), Box<dyn std::error::Error>>;

fn load() -> Result<Voice, tomorin::Error> {
    Voice::new(
        include_bytes!("../../runs/lexicon.bin"),
        include_bytes!("../../runs/acoustic/tomorin-text.bin"),
        include_bytes!("../../runs/vocoder/tomorin.bin"),
    )
}

fn say(text: &str, path: &str, speed: f32) -> Outcome {
    let start = Instant::now();
    let voice = load()?;
    let loaded = start.elapsed();
    let sound = voice.speak(text, speed)?;
    let spoken = start.elapsed() - loaded;
    fs::write(path, wav(&sound))?;
    let ms = |t: std::time::Duration| 1000.0 * t.as_secs_f64();
    println!("{path} {:.2}s, load {:.1} ms, synthesis {:.1} ms", sound.len() as f64 / RATE as f64, ms(loaded), ms(spoken));
    Ok(())
}

fn read(speed: f32) -> Outcome {
    let (voice, mut reader) = (load()?, Reader::new());
    let (mut input, mut output) = (io::stdin().lock(), io::stdout().lock());
    let mut play = |piece: &str| -> Outcome {
        let reading = voice.read(piece, speed)?;
        if !reading.skipped.is_empty() {
            eprintln!("tomorin: left out {:?}", reading.skipped);
        }
        output.write_all(&samples(&reading.sound).collect::<Vec<u8>>())?;
        Ok(output.flush()?)
    };
    let (mut bytes, mut chunk) = (Vec::new(), [0; 4096]);
    loop {
        let count = input.read(&mut chunk)?;
        bytes.extend_from_slice(&chunk[..count]);
        // A character may arrive in two halves.
        let ready = match std::str::from_utf8(&bytes) {
            Ok(text) => text.len(),
            Err(e) if e.error_len().is_none() && count > 0 => e.valid_up_to(),
            Err(e) => return Err(e.into()),
        };
        let text = String::from_utf8(bytes.drain(..ready).collect())?;
        for piece in reader.push(&text) {
            play(&piece)?;
        }
        if count == 0 {
            return reader.finish().map_or(Ok(()), |rest| play(&rest));
        }
    }
}

fn run() -> Outcome {
    let arguments: Vec<String> = env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match arguments[..] {
        ["say", text, path] => say(text, path, 1.0),
        ["say", text, path, speed] => say(text, path, speed.parse()?),
        ["read"] => read(1.0),
        ["read", speed] => read(speed.parse()?),
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tomorin: {e}");
            ExitCode::FAILURE
        }
    }
}
