//! The voice knows when it says what: every mark is a place in the text and the sample at which it begins to sound.

use std::{error::Error, fs, path::Path};
use tomorin::{Mark, RATE, Reading, Voice};

fn voice() -> Result<Voice, Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../voice");
    let file = |name| fs::read(root.join(name));
    Ok(Voice::new(&file("lexicon.bin")?, &file("text.bin")?, &file("vocoder.bin")?)?)
}

/// The characters of the text at which something new begins to sound.
fn said(text: &str, reading: &Reading) -> String {
    let text: Vec<char> = text.chars().collect();
    reading.marks.iter().map(|m| text[m.text]).collect()
}

/// Loudness of 40 ms from a sample on.
fn loud(reading: &Reading, from: usize) -> f32 {
    let part = &reading.sound[from.min(reading.sound.len())..(from + RATE / 25).min(reading.sound.len())];
    (part.iter().map(|v| v * v).sum::<f32>() / part.len().max(1) as f32).sqrt()
}

#[test]
fn every_character_has_its_moment() -> Result<(), Box<dyn Error>> {
    let text = "今天下午，三点寄快递。";
    assert_eq!(said(text, &voice()?.read(text, 1.0)?), "今天下午三点寄快递");
    Ok(())
}

#[test]
fn a_number_is_one_thing_however_long_it_is_said() -> Result<(), Box<dyn Error>> {
    let voice = voice()?;
    for (text, want) in [
        ("退款$19.99到了", "退款$到了"),
        ("今天23~28℃。", "今天2~2"),
        ("你9:30有个会", "你9有个会"),
        ("跑 just ci 就行", "跑jc就行"),
        ("好的😀，“走吧”", "好的走吧"),
    ] {
        assert_eq!(said(text, &voice.read(text, 1.0)?), want, "{text}");
    }
    Ok(())
}

#[test]
fn marks_go_forward_through_the_text_and_the_sound() -> Result<(), Box<dyn Error>> {
    let voice = voice()?;
    for line in fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/everyday.tsv"))?.lines() {
        let text = line.split('\t').next().unwrap_or_default();
        let reading = voice.read(text, 1.0)?;
        assert!(!reading.marks.is_empty(), "{text}");
        assert!(reading.marks.windows(2).all(|m| m[0].text < m[1].text && m[0].sample < m[1].sample), "{text}: {:?}", reading.marks);
        assert!(reading.marks.last().is_some_and(|m| m.text < text.chars().count() && m.sample < reading.sound.len()), "{text}");
    }
    Ok(())
}

#[test]
fn after_a_pause_the_mark_is_where_the_voice_begins_again() -> Result<(), Box<dyn Error>> {
    let voice = voice()?;
    for text in ["买牛奶，大门记得关。", "他走了。大家都睡了。", "第一天！但是没有人来。"] {
        let reading = voice.read(text, 1.0)?;
        let after = text.chars().position(|c| "，。！".contains(c)).unwrap_or_default() + 1;
        let Some(Mark { sample, .. }) = reading.marks.iter().find(|m| m.text == after).copied() else { return Err(text.into()) };
        let (before, behind) = (loud(&reading, sample.saturating_sub(RATE / 12)), loud(&reading, sample + RATE / 20));
        assert!(before < 0.02 && behind > 4.0 * before.max(0.005), "{text}: {before} before, {behind} after");
    }
    Ok(())
}

#[test]
fn a_faster_voice_has_earlier_marks() -> Result<(), Box<dyn Error>> {
    let voice = voice()?;
    let last = |speed| voice.read("今天下午三点寄快递。", speed).map(|r| r.marks.last().map(|m| m.sample).unwrap_or_default());
    let (slow, fast) = (last(1.0)?, last(2.0)?);
    assert!((0.4..0.65).contains(&(fast as f32 / slow as f32)), "{fast} of {slow}");
    Ok(())
}
