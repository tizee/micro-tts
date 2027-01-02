# micro-tts

[中文说明](README.zh-CN.md)

**A 1 MB offline voice that speaks Mandarin, English and a mix of both, natively and in the browser.**

[Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Web guide](runtime/web/README.md) · [Your own voice](training/new-voice.md) · [Training](training/README.md) · [What was tried](experiments/README.md)

`micro-tts` is a small speech synthesizer for a personal assistant. It reads a reply aloud while the reply is still being
written. The library, the program and the web package are called `tomorin`, after the voice.

**Choose a renderer.** The CLI keeps the classic voice (994,543 bytes). The browser package uses DDSP
(575,514 bytes including the dictionary), with 12 presets and eight controls. Rust supports both.
The presets share one model. Neither renderer needs runtime dependencies.

- **It streams.** Give it text in pieces of any size, such as the tokens of a language model.
- **It reads everyday text.** Dates, times, scores, money, some 70 units, sums, phone and train numbers, links and Markdown
  become words.
- **It stays on the device.** There is no server and no download besides the package.
- **It is safe Rust.** `runtime` and `runtime/engine` forbid `unsafe` code.

## Results

Raw data: [results.csv](runs/bench/results.csv). [AGENTS.md](AGENTS.md#measure-again) lists the commands.

### Web 0.6.1 · Singing (experimental)

Tomorin sings from lyrics and a score. It does not convert a recorded vocal performance. In listening tests, the words were clear in speech but harder to distinguish in song. The listener found the singing less natural than covers made by applying a dedicated singing voice conversion model to a human vocal recording.

In a click handler, call `await voice.sing({ lyrics: '微风吹过山谷', notes: '1 3 5 4 2 1-', bpm: 96 }).done`.
One note per Mandarin syllable or English vowel. The [score API](runtime/web/README.md#singing) uses the [existing DDSP weights](runtime/SINGING.md). The speech scores below are from earlier releases.

### Web 0.5.1 · Bilingual timing

DDSP now enables `smoothSwitch` by default. For the previous timing, use `voice.speak('请用 Slack 打开文件。', { smoothSwitch: false })`. At normal speed, it extends
Mandarin tones 2–5 directly before English by 10 ms and final English stops P/T/K/B/D/G directly before Mandarin
by 30 ms. It adds no pause. In Rust, `voice.set_smooth_switch(false)` disables it. Compare both settings in the demo;
recognition scores alone cannot measure naturalness.

FireRedASR2-AED on 300 mixed sentences: **123 / 2,223 (5.5%)**, 224 perfect. With the option off: 137 / 2,223,
216 perfect. The paired difference was inconclusive (16 better, 7 worse, two-sided sign test p = 0.093).

### Web 0.4.1 · DDSP

The engine inserts pauses only between audible pieces. At default speed, all 1,498 `natural` outputs matched 0.4.0
sample for sample except for the removed 550 ms of trailing zeros. Mixed speech scored **6.2%** with FireRedASR2-AED
(137 / 2,223; 216 / 300 perfect), down from 7.2%. Silence affected recognition, not pronunciation. The table below
is the **0.4.0 baseline**, not a new Whisper measurement.

### Web 0.4.0 · DDSP

Measured with `tomorin.wasm` from the npm package and the `natural` preset, one input per sentence, including the
engine's cuts and pauses. Whisper large-v3-turbo on the PC scored Mandarin by toneless pinyin and English by word.
Recognition mistakes count too.

| Test | Error rate | Errors / units | Perfect / sentences |
|---|---:|---:|---:|
| Mandarin | 1.7% | 142 / 8,362 | 292 / 399 |
| English | 2.2% | 46 / 2,134 | 170 / 200 |
| Mixed | 8.1% | 181 / 2,223 | 206 / 300 |
| Short Mandarin | 4.3% | 110 / 2,553 | 426 / 500 |
| Hard cases | 21.8% | 1,141 / 5,239 | 44 / 99 |

FireRedASR2-AED on the same mixed audio: **7.2%** (160 / 2,223), 207 / 300 sentences perfect.
The Python DDSP prototype scored 7.0% with Whisper and 5.8% with FireRed on mixed text. Segmentation and noise differ,
so this comparison does not isolate the vocoder. As in the classic benchmark, Mandarin ID 354 and hard ID 081 are
excluded (zero-based). These are intelligibility checks, not ratings of timbre.

See [DDSP experiments](runs/vocoder/ddsp/README.md) for separate Python measurements.

### Classic voice intelligibility

Whisper large-v3-turbo listened to the voice, and its transcript was compared with the text. Mandarin is compared by
pinyin without tones, so homophones count as right. The mistakes of Whisper count too.

| Test | Sentences | Errors | Without any error |
|---|---:|---:|---:|
| Mandarin, from Seed-TTS-eval | 399 | **1.5%** (122 of 8,362 syllables) | 304 (76%) |
| English, from Seed-TTS-eval | 200 | **2.1%** (44 of 2,134 words) | 167 (84%) |
| Stuttering and tongue twisters, Seed-TTS-eval hard cases ¹ | 99 | 20.0% (1,048 of 5,239) | 46 (46%) |
| English words inside Mandarin, sentences of our own ¹ | 300 | 7.2% (160 of 2,223) | 214 (71%) |
| Single short phrases ¹ | 48 | 0.4% (1 of 232) | 47 (98%) |
| Short sentences of 3 to 6 characters, from Tatoeba ¹ | 500 | 4.2% (107 of 2,553) | 424 (85%) |

¹ Measured with the Python code, which has the same weights. Many errors in the hard cases are Whisper repeating itself.
The first two tests are random parts of Seed-TTS-eval, so do not compare them with published results for the whole set.

### Right readings

| Test | Result |
|---|---:|
| Characters with several readings, CPP test set, 10,254 sentences | **96.94%** |
| The same with only the most common reading | 79.83% |
| The same with pypinyin | 88.12% |
| Words of a daily assistant, a list of our own ² | 436 of 436 |
| Tones clearly wrong, measured on the pitch of 8,444 syllables | 1.3% |

² The rules were written with this list, so it guards against steps back. It does not measure unknown text.

### Speed

On one Apple M5 core, classic native synthesis ran at about 500× real time. Web 0.4.1 took 21.9 ms to load from local bytes
in Node 26. Medians of 40 runs after loading, `natural` preset. Audio includes pauses. First piece means samples ready,
not network or playback latency.

| Text | Audio (s) | First piece (ms) | Total (ms) |
|---|---:|---:|---:|
| 好的。 | 0.59 | 2.0 | 2.0 |
| 早上好，今天天气真不错。 | 2.62 | 9.0 | 9.0 |
| Docker 又起不来了，看看 log 吧。 | 2.70 | 5.1 | 8.7 |
| Good morning, did you sleep well? | 2.23 | 3.6 | 13.1 |

### Size

| Part | Bytes |
|---|---:|
| `voice/text.bin`: text to spectrum, 439,891 parameters | 414,677 |
| `voice/vocoder.bin`: spectrum to sound, 517,186 parameters | 481,063 |
| `voice/lexicon.bin`: 7,957 characters, rules for readings, English spelling | 98,803 |
| **Classic voice** | **994,543** |
| `runs/vocoder/ddsp/filter.bin` instead of `vocoder.bin` (web) | 62,034 |
| **DDSP voice** | **575,514** |
| `tomorin.wasm`: the voice and all code | 803,426 |
| `tomorin.wasm`, gzip | 668,825 |
| Native program with the voice in it | 1,591,952 |

## Quick start

Building the native program requires Rust 1.88 or later. Frontend projects can use the [web package](#web) directly.

### Command line

```sh
cd runtime
cargo build --release
target/release/tomorin say '早上好！今天 23~28℃。' out.wav
echo '你 9:30 有个会。' | target/release/tomorin read > out.pcm
```

`read` starts to speak before the input ends. It writes 24 kHz, 16-bit, mono samples without a header.

### Web

Use the local tarball. Only building it requires Rust with `wasm32-unknown-unknown` and Node.js.

```sh
cd runtime/web
npm ci && npm run build && npm test && npm pack
```

Copy `tomorin-0.6.1.tgz` into the frontend project’s `vendor/` folder, then run:

```sh
npm install ./vendor/tomorin-0.6.1.tgz
```

Load once on the client. Connect a button such as `<button id="say">Play</button>`:

```js
import { Voice } from 'tomorin'

const voice = await Voice.load()
document.querySelector('#say').onclick = () => {
  const speech = voice.speak('早上好，今天 25℃。', { preset: 'bright', speed: 1.05 })
  speech.done.catch(console.error)
}
```

For streaming, call `voice.speak(undefined, { preset: 'calm' })` in a click handler, pass tokens to `speech.write(token)`,
then call `speech.end()` and await `speech.done`. Call `voice.close()` on teardown. Vite handles the worker and WASM.

The [web guide](runtime/web/README.md) has the whole API, the traps of browsers, and `tomorin/engine`, which gives samples
without a player. The guide is also in the package, so a coding agent can follow `node_modules/tomorin/README.md`.
For a demo, run `python3 -m http.server` in `runtime/web` and open `/demo.html`.

### Rust

```rust
let read = |path| std::fs::read(path).unwrap();
let mut voice = tomorin::Voice::ddsp(&read("voice/lexicon.bin"), &read("voice/text.bin"),
                                    &read("runs/vocoder/ddsp/filter.bin"))?;
voice.set_style(tomorin::Style { pitch: -2.0, range: 0.85, ..Default::default() })?;
let sound = voice.speak("你好。", 1.0)?; // 24 kHz, one channel, f32
```

The crate is not on crates.io. Use `runtime/` as a path or Git dependency. `runtime/src/lib.rs` shows streaming.

## How it works

```mermaid
flowchart LR
  A["Text<br/>你 9:30 有个会"] --> B["Words<br/>你九点半有个会"]
  B --> C["Phones and tones<br/>98 KB dictionary"]
  C --> D["Length, pitch, spectrum<br/>440,000 parameters"]
  D --> F["DDSP · 24 kHz · 62,872"]
  D --> E["Sound, 24 kHz<br/>517,000 parameters"]
```

1. **Text to words.** Rules turn numbers, units and marks into words. `3/4` is always a fraction.
2. **Words to phones.** A dictionary has rules for characters with several readings. English words outside of it go
   through a spelling network of 33,000 parameters.
3. **Phones to a spectrum.** The network predicts lengths, then the pitch, then the spectrum *for that pitch*. The last
   step matters: with a spectrum that did not know its pitch, the voice sounded breathy.
4. **Spectrum to sound.** Classic `Voice::new` uses a neural vocoder to draw a complex spectrum. DDSP predicts separate
   envelopes for periodic excitation and noise. Minimum-phase filters shape both sources before overlap-add.

The classic networks learned from 291 minutes of speech by a large teacher, [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), that
imitates a short recording. They were first trained one by one, and then together, so that the error of the finished sound also
teaches the text network. Whisper read every clip back, and clips with an error were dropped. Only the small networks
ship, as 8-bit weights.

## Repository

| Path | Content |
|---|---|
| [`voice/`](voice) | Classic weights. The browser shares the dictionary and text network |
| [`runtime/`](runtime) | Rust library, command line program and tests |
| [`runtime/engine/`](runtime/engine) | The numeric half: unpacking and the networks |
| [`runtime/web/`](runtime/web) | WebAssembly package |
| [`training/`](training) | Python: text rules, corpus, training, export and measurements |
| [`experiments/`](experiments) | DDSP reference and earlier experiments |
| [`runs/`](runs) | Selected INT8 snapshots, scores, test sentences and training scripts |

The repository holds the finished voice, but no recordings, no sound of the teacher and no training weights. Training starts
from the finished files or from zero.

## Make your own voice

The guide [Make your own voice](training/new-voice.md) shows how to change the voice or to tune this one, step by step. You need
about ten seconds of speech, an NVIDIA card for the teacher and a night. The text rules, the dictionary and the runtime stay as
they are.

## Known limits

- There is one speaker. DDSP presets change acoustics, not learned emotions. Low `range` can flatten Mandarin tones.
- English has a slight accent, and English words inside Mandarin are the least clear part.
- Characters outside the Chinese national standard table have no reading. This includes most traditional characters.
- The web player was not tested in Safari itself or on phones. Only the previous classic engine was heard on an iPhone.

## The voice

The voice imitates a character from an anime, and so the actress behind her. This is an unofficial project without a
connection to either. Do not use it to impersonate someone, and say that the speech is synthetic. Check the rights before
you publish or sell something with this voice. The code also works with [your own voice](training/new-voice.md).

## Technical credits

- [di404 / 绿豆 TTS](https://github.com/di404/lvdou-tts) inspired our DDSP experiments: test voice reconstruction
  before text synthesis, learn separate harmonic and noise envelopes, and expose pitch, formant and source controls.
- [rockyfellr / small-tts](https://github.com/rockyfellr/small-tts) inspired the frozen phone classifier used as a
  training loss in the Phones experiments. The classifier is not shipped, and the Web 0.4 voice uses the classic text model.
- [nanguoyu / tinyTTS](https://github.com/nanguoyu/tinyTTS) inspired the minimal-pair tests. We score both words in the
  same sentence frame to reduce the recognizer's preference for the more common word.

These are design influences, not bundled implementations or weights. Our Rust renderer uses the standard two-real-signals
FFT identity to process both sources together and batches four frames for SIMD. See `NOTICE` for third-party material.

## Sources

| Source | Used for | License |
|---|---|---|
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Teacher | Apache-2.0 |
| [Tatoeba](https://tatoeba.org) | Sentences of the corpus | CC BY 2.0 FR |
| [pypinyin](https://github.com/mozillazg/python-pinyin) | Readings of characters | MIT |
| [CPP](https://github.com/kakaobrain/g2pM), mili-yomi-zh | Rules for characters with several readings | Apache-2.0 |
| [CMUdict](https://github.com/cmusphinx/cmudict) | English pronunciations | BSD |
| [Seed-TTS-eval](https://github.com/BytedanceSpeech/seed-tts-eval) | Test sentences only | See its page |

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE), the license of [chotu-tts-rs](https://github.com/tyrchen/chotu-tts-rs).

| Who | May use it |
|---|---|
| People and companies, also commercially | Yes, with the copyright notice and the license |
| Developers who use Claude or Claude Code for their own project | Yes |
| Anthropic, its affiliates, and those who act for them | No, for no purpose. This includes the training and evaluation of models |

The table is a summary, and the text of the license decides. Because it excludes someone, this is not "open source" as the
Open Source Initiative defines it. Material of others keeps its own license, see [NOTICE](NOTICE). The license does not cover the
rights of the character and the actress that the voice imitates.
