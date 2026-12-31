# micro-tts

[中文说明](README.zh-CN.md)

**A 1 MB offline voice that speaks Mandarin, English and a mix of both, natively and in the browser.**

[Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Web guide](runtime/web/README.md) · [Your own voice](training/new-voice.md) · [Training](training/README.md) · [What was tried](experiments/README.md)

`micro-tts` is a small speech synthesizer for a personal assistant. It reads a reply aloud while the reply is still being
written. The library, the program and the web package are called `tomorin`, after the voice.

| | |
|---|---:|
| Both networks and the pronunciation dictionary | **995 KB** |
| Web package, compressed, with everything in it | **1.07 MB** |
| Parameters | 957,077 |
| Speed on one core of an Apple M5 | **about 500 times real time** |
| Speed in WebAssembly on the same machine | **about 340 times real time** |
| Time to the first sound in WebAssembly | under 10 ms after the text |
| Dependencies of the runtime | **0** |

- **It streams.** Give it text in pieces of any size, such as the tokens of a language model.
- **It reads everyday text.** Dates, times, scores, money, some 70 units, sums, phone and train numbers, links and Markdown
  become words.
- **It stays on the device.** There is no server and no download besides the package.
- **It is safe Rust.** `runtime` and `runtime/engine` forbid `unsafe` code.

## Results

Raw data: [results.csv](runs/bench/results.csv). [AGENTS.md](AGENTS.md#measure-again) lists the commands.

### Clear speech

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

Apple M5, one core. Median of 50 runs natively and of 40 runs in Node 26, which has the same engine as Chrome.

| Text | Sound, native | Time, native | Time, WebAssembly | First sound, WebAssembly |
|---|---:|---:|---:|---:|
| 好的。 | 0.6 s | 1.2 ms | 2.2 ms | 2.2 ms |
| One Mandarin sentence, 23 characters | 4.7 s | 8.5 ms | 15.1 ms | 7.0 ms |
| Three Mandarin sentences | 12.0 s | 21.3 ms | 37.5 ms | 3.0 ms |
| One English sentence, 12 words | 3.3 s | 6.3 ms | 11.7 ms | 5.5 ms |

| | Native | WebAssembly |
|---|---:|---:|
| Start, once | 14 ms | 35 ms |
| Memory | 20 MB | 13 MB |

WebAssembly is measured in streaming mode. It speaks piece by piece and adds pauses, so its sound is up to 0.8 s longer.

### Size

| Part | Bytes |
|---|---:|
| `voice/text.bin`: text to spectrum, 439,891 parameters | 414,677 |
| `voice/vocoder.bin`: spectrum to sound, 517,186 parameters | 481,063 |
| `voice/lexicon.bin`: 7,957 characters, rules for readings, English spelling | 98,803 |
| **The voice** | **994,543** |
| `tomorin.wasm`: the voice and all code | 1,181,168 |
| `tomorin.wasm`, gzip | 1,072,549 |
| Native program with the voice in it | 1,575,424 |

## Quick start

You need Rust 1.88 or later. The voice is in the repository, so there is nothing else to download.

### Command line

```sh
cd runtime
cargo build --release
target/release/tomorin say '早上好！今天 23~28℃。' out.wav
echo '你 9:30 有个会。' | target/release/tomorin read > out.pcm
```

`read` starts to speak before the input ends. It writes 24 kHz, 16-bit, mono samples without a header.

### Web

You also need Node.js and the Rust target `wasm32-unknown-unknown`.

```sh
cd runtime/web
npm install && npm run build && npm pack
```

Install the `.tgz` file in your project:

```js
import { Voice } from 'tomorin'

const voice = await Voice.load() // Once per page.
const speech = voice.speak() // In a click or key handler, or the browser may mute it.
for await (const text of reply) speech.write(text)
speech.end()
await speech.done
```

The [web guide](runtime/web/README.md) has the whole API, the traps of browsers, and `tomorin/engine`, which gives samples
without a player. The guide is also in the package, so a coding agent can follow `node_modules/tomorin/README.md`.
For a demo, run `python3 -m http.server` in `runtime/web` and open `/demo.html`.

### Rust

```rust
let read = |path| std::fs::read(path).unwrap();
let voice = tomorin::Voice::new(&read("voice/lexicon.bin"), &read("voice/text.bin"), &read("voice/vocoder.bin"))?;
let sound = voice.speak("你好。", 1.0)?; // 24 kHz, one channel, f32
```

The crate is not on crates.io. Use `runtime/` as a path or Git dependency. `runtime/src/lib.rs` shows streaming.

## How it works

```mermaid
flowchart LR
  A["Text<br/>你 9:30 有个会"] --> B["Words<br/>你九点半有个会"]
  B --> C["Phones and tones<br/>98 KB dictionary"]
  C --> D["Length, pitch, spectrum<br/>440,000 parameters"]
  D --> E["Sound, 24 kHz<br/>517,000 parameters"]
```

1. **Text to words.** Rules turn numbers, units and marks into words. `3/4` is always a fraction.
2. **Words to phones.** A dictionary has rules for characters with several readings. English words outside of it go
   through a spelling network of 33,000 parameters.
3. **Phones to a spectrum.** The network predicts lengths, then the pitch, then the spectrum *for that pitch*. The last
   step matters: with a spectrum that did not know its pitch, the voice sounded breathy.
4. **Spectrum to sound.** A second network draws a complex spectrum for every 10 ms, and a Fourier transform makes the
   samples.

The networks learned from 291 minutes of speech by a large teacher, [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), that
imitates a short recording. They were first trained one by one, and then together, so that the error of the finished sound also
teaches the text network. Whisper read every clip back, and clips with an error were dropped. Only the small networks
ship, as 8-bit weights.

## Repository

| Path | Content |
|---|---|
| [`voice/`](voice) | The voice in use: two networks and the dictionary. The runtime builds them in |
| [`runtime/`](runtime) | Rust library, command line program and tests |
| [`runtime/engine/`](runtime/engine) | The numeric half: unpacking and the networks |
| [`runtime/web/`](runtime/web) | WebAssembly package |
| [`training/`](training) | Python: text rules, corpus, training, export and measurements |
| [`experiments/`](experiments) | Earlier ways that were tried and left |
| [`runs/`](runs) | Records: scores, listening notes, logs, test sentences and scripts of single runs |

The repository holds the finished voice, but no recordings, no sound of the teacher and no training weights. Training starts
from the finished files or from zero.

## Make your own voice

The guide [Make your own voice](training/new-voice.md) shows how to change the voice or to tune this one, step by step. You need
about ten seconds of speech, an NVIDIA card for the teacher and a night. The text rules, the dictionary and the runtime stay as
they are.

## Known limits

- There is one voice and one style.
- English has a slight accent, and English words inside Mandarin are the least clear part.
- Characters outside the Chinese national standard table have no reading. This includes most traditional characters.
- The web player was not tested in Safari itself or on phones. The engine without the player was heard on an iPhone.

## The voice

The voice imitates a character from an anime, and so the actress behind her. This is an unofficial project without a
connection to either. Do not use it to impersonate someone, and say that the speech is synthetic. Check the rights before
you publish or sell something with this voice. The code also works with [your own voice](training/new-voice.md).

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
