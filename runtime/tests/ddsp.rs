//! Integration tests for the compact web voice, without a browser.
use tomorin::{Error, Style, Voice};

const DICT: &[u8] = include_bytes!("../../voice/lexicon.bin");
const TEXT: &[u8] = include_bytes!("../../voice/text.bin");
const FILTER: &[u8] = include_bytes!("../../runs/vocoder/ddsp/filter.bin");

#[test]
fn style_changes_sound_not_marks() -> Result<(), Error> {
    let mut voice = Voice::ddsp(DICT, TEXT, FILTER)?;
    let text = "今天 25℃，check 一下。";
    let plain = voice.read(text, 1.)?;
    for style in [
        Style { pitch: -3., range: 0.8, tract: 0.93, ..Style::default() },
        Style { cord: 0., ..Style::default() },
        Style { air: 0., shake: 1., voices: 3, ..Style::default() },
    ] {
        voice.set_style(style)?;
        let changed = voice.read(text, 1.)?;
        assert_eq!(plain.marks, changed.marks);
        assert_ne!(plain.sound, changed.sound);
        assert!(changed.sound.iter().all(|v| v.abs() <= 0.951));
        assert!(changed.sound.iter().any(|v| v.abs() > 0.01));
    }
    voice.set_style(Style::default())?;
    assert_eq!(voice.set_style(Style { pitch: f32::NAN, ..Style::default() }), Err(Error::Style));
    assert_eq!(voice.set_style(Style { air: 0., cord: 0., ..Style::default() }), Err(Error::Style));
    assert_eq!(voice.read(text, 1.)?, plain);
    assert!(voice.speak(text, 1.4)?.len() < plain.sound.len());
    assert!(Voice::ddsp(DICT, TEXT, &FILTER[..100]).is_err());
    Ok(())
}

#[test]
fn bilingual_timing_defaults_to_ddsp_only() -> Result<(), Error> {
    let text = "请用 Slack 打开。";
    let mut ddsp = Voice::ddsp(DICT, TEXT, FILTER)?;
    let classic = Voice::new(DICT, TEXT, include_bytes!("../../voice/vocoder.bin"))?;
    let phones = ddsp.phones(text)?;
    let original = classic.frames(&phones, 1.)?.lengths;
    let adjusted = ddsp.frames(&phones, 1.)?.lengths;
    assert_eq!(adjusted.iter().sum::<usize>(), original.iter().sum::<usize>() + 4);
    ddsp.set_smooth_switch(false);
    assert_eq!(ddsp.frames(&phones, 1.)?.lengths, original);
    Ok(())
}
