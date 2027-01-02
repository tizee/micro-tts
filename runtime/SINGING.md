# Singing without training (web 0.6)

`Voice.sing(song)` plays one complete phrase. `engine.sing(song)` returns mono 24 kHz samples without consuming pending speech. The browser passes the whole score to the worker: consonant timing depends on the next vowel. See `web/README.md` for notation and limits.

## Why two pitch tracks?

`Acoustic::run` predicts natural phone lengths, voicing and mel frames at 100 Hz. Its decoder conditions the spectrum on the predicted harmonics. `SourceFilter::envelopes` also reads that pitch and uses zero to distinguish unvoiced frames. Replacing it with the score would turn consonants into voiced sounds. Keep the spoken track for the envelope network. Drive only the phase-continuous DDSP excitation with the score. Presets change timbre, not tempo or tuning. Classic and spoken DDSP do not use the planner.

## Timing

1. The JS adapter converts scale degrees or MIDI notes to MIDI and cumulative beat endpoints rounded to 10 ms. Reject oversized phrases before synthesis. The WASM input is a sequence of three-byte records (MIDI, little-endian u16 end frame), then UTF-8 lyrics.
2. Read the line once at speech speed. Match a note to each Mandarin final or English vowel. Keep consonants short; anticipate the next onset so the vowel lands on the beat. The first onset comes out of the first note. Punctuation does not add beats.
3. Stretch the voiced interior of the vowel, not the waveform or the predicted phone duration. Preserve attack and release. Long holds should not repeat a fixed waveform or ask a speech model to sustain a vowel for seconds.
4. Glide between notes in semitones and fade vibrato in after the attack. DDSP emits one hop per pair of frames, so append one endpoint. Trim chorus delay to the score length.

## Evidence and limits

Compare rendered pitch on stable vowels, cumulative length, finite samples, invalid scores and unchanged speech. Listen blind for diction, late attacks, nasal endings, English consonant clusters and long-note decay. Pitch accuracy is not a naturalness rating. No new voice files or training data. This version does not model singing registers, rests or multiple notes per syllable.

References: [lvdou-tts](https://github.com/di404/lvdou-tts) (`web/js/engine.js`, vowel timing and pitch separation) and Mili-TTS 0.3.7 (`web/wasm/src/singing.rs`, speak then stretch). Register conditioning and phase-synchronous noise are follow-up listening experiments, not prerequisites.
