//! Reading piece by piece says the same as reading at once.

use std::{error::Error, fs, path::Path};
use tomorin::{Phone, Reader, Voice};

fn voice() -> Result<Voice, Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../runs");
    let file = |name| fs::read(root.join(name));
    Ok(Voice::new(&file("lexicon.bin")?, &file("acoustic/tomorin-text.bin")?, &file("vocoder/tomorin.bin")?)?)
}

#[test]
fn pieces_keep_every_phone() -> Result<(), Box<dyn Error>> {
    let voice = voice()?;
    let mut cut = 0;
    for line in fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../runs/corpus4/texts.tsv"))?.lines() {
        let text = line.split('\t').nth(1).unwrap_or_default();
        let mut reader = Reader::new();
        let mut pieces = reader.push(text);
        pieces.extend(reader.finish());
        cut += usize::from(pieces.len() > 1);
        let sounds = |phones: Vec<Phone>| phones.into_iter().filter(|p| !p.is_pause()).collect::<Vec<_>>();
        let mut joined = Vec::new();
        for piece in &pieces {
            joined.extend(voice.phones(piece).map(sounds).unwrap_or_default());
        }
        assert_eq!(joined, sounds(voice.phones(text)?), "{pieces:?}");
    }
    assert!(cut > 1000, "only {cut} texts were cut");
    Ok(())
}

#[test]
fn strange_text_never_stops_the_reading() -> Result<(), Box<dyn Error>> {
    let voice = voice()?;
    let reading = voice.read("好的😀，25:70 岤", 1.0)?;
    assert!(!reading.sound.is_empty());
    assert_eq!(reading.skipped, ":😀岤");
    assert!(voice.read("！\n", 1.0)?.sound.is_empty());
    Ok(())
}
