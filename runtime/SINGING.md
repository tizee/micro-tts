# Singing without training (web 0.6)

`Voice.sing(song)` plays one complete phrase. `engine.sing(song)` returns mono 24 kHz samples without consuming pending speech. The browser passes the whole score to the worker: consonant timing depends on the next vowel. See `web/README.md` for notation and limits.

## Why two pitch tracks?

`Acoustic::run` predicts natural phone lengths, voicing and mel frames at 100 Hz. Its decoder conditions the spectrum on the predicted harmonics. `SourceFilter::envelopes` also reads that pitch and uses zero to distinguish unvoiced frames. Replacing it with the score would turn consonants into voiced sounds. For voiced vowel frames only, blend the spoken pitch halfway in log frequency toward the note limited to 185–400 Hz. This is an experimental conditioning range, not a measured training limit. The phase-continuous DDSP excitation follows the full score. Presets change timbre, not tempo or tuning. Classic and spoken DDSP do not use the planner.

## Timing

1. The JS adapter converts scale degrees or MIDI notes to MIDI and cumulative beat endpoints rounded to 10 ms. Reject oversized phrases before synthesis. The WASM input is a sequence of three-byte records (MIDI, little-endian u16 end frame), then UTF-8 lyrics.
2. Read the line once at speech speed. Match a note to each Mandarin final or English vowel. Keep consonants short; anticipate the next onset so the vowel lands on the beat. The first onset comes out of the first note. Punctuation does not add beats.
3. Predict DDSP log envelopes at speech speed. Find a voiced nucleus with strong periodic energy in neighboring frames. Interpolate the envelopes forward through that nucleus, never backward through a diphthong. Preserve attack and release. Long holds should not repeat a fixed waveform or ask a speech model to sustain a vowel for seconds.
4. Center an 80 ms cosine glide on each beat. Fade vibrato in after the attack and out before the next note. Modulate breath with glottal phase at constant expected power. DDSP emits one hop per pair of frames, so append one endpoint. Trim chorus delay to the score length. Before peak normalization, use the middle half of each note to estimate RMS. Smooth bounded gains with a 20 ms time constant to reduce level gaps without flattening the phrase.

## Evidence and limits

Compare rendered pitch on stable vowels, cumulative length, finite samples, invalid scores and unchanged speech. Listen blind for diction, late attacks, nasal endings, English consonant clusters and long-note decay. Pitch accuracy is not a naturalness rating. No new voice files or training data. This version does not model singing registers, rests or multiple notes per syllable.

References: [lvdou-tts](https://github.com/di404/lvdou-tts) (`web/js/engine.js`, vowel timing and pitch separation) and Mili-TTS 0.3.7 (`web/wasm/src/singing.rs`, speak then stretch).

## 0.6.1 listening decision (2027-01-02)

One listener compared 0.6.0 with 0.6.1-rc.1 on three paired phrases (two Mandarin, one mixed). Within each pair the text, score and preset matched, the order was randomized and both waveforms had RMS 0.12. The listener chose 1A, 2B and 3A, all RC1. This is a preference within these pairs, not a quality rating or a comparison with another singing model.

On the six-syllable demo, the range of mean levels across note interiors fell from 14.3 to 5.3 dB. The test excludes 140 ms at both edges and measures variation with 40 ms windows. Not every vowel improved. The listener still reported blurred diction and poor singing quality. Keep singing experimental, retain the existing weights and stop tuning it for now. In the follow-up [spoken comparison](../runs/vocoder/ddsp/README.md#spoken-diction-control-2027-01-02), the listener found ordinary speech clear. The listener judged the singing less natural than covers made with dedicated singing voice conversion models. This was a subjective assessment, not a controlled comparison against those models. Tomorin retimes speech from a score; it has no human vocal performance from which to preserve phrasing, articulation or dynamics.
