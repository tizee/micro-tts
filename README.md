# tomorin

A very small offline voice for a personal assistant. It speaks Mandarin, English and a mix of both, in one voice.

- **Small**: both networks and the pronunciation dictionary take 993,447 bytes. The web package is 1.06 MB to download.
- **Fast**: about 500 times real time on one core of an M5, about 300 times in the browser.
- **Self-contained**: the runtime has no dependencies, needs no server, and says text while it is still being written.

## Use it on the web

```sh
cd runtime/web
npm install && npm run build && npm pack
```

Install the `.tgz` file in your project. To let a coding agent do the rest, point it to
`node_modules/tomorin/README.md`. In short:

```js
import { Voice } from 'tomorin'

const voice = await Voice.load() // Once per page.
const speech = voice.speak() // In a click or key handler, or the browser may mute it.
for await (const text of reply) speech.write(text)
speech.end()
await speech.done
```

For a file instead of a player, for example for an `<audio>` element that goes on when the phone is locked, use `tomorin/engine`.
It takes the bytes of `tomorin.wasm` and gives samples.

[runtime/web/README.md](runtime/web/README.md) has the whole guide, and `runtime/web/demo.html` is a demo.

## Use it on the command line

```sh
cd runtime
cargo build --release
target/release/tomorin say '早上好！今天 23~28℃。' out.wav
echo '你 9:30 有个会。' | target/release/tomorin read > out.pcm
```

`read` starts to speak before the input ends. It writes 24 kHz, 16-bit, mono samples without a header.
Rust programs can use the library: see the example at the top of `runtime/src/lib.rs`.

## How it works

1. **Text to words.** Numbers, dates, money, units, phone numbers and links become words. A `3/4` is always a fraction.
2. **Words to phones.** A dictionary with rules for characters that have several readings. English words outside the
   dictionary go through a tiny spelling network.
3. **Phones to a spectrum.** A 440,000-parameter network predicts lengths, then the pitch, then the spectrum for that
   pitch. Drawing the spectrum from a known pitch keeps the voice from sounding breathy.
4. **Spectrum to sound.** A second network draws a complex spectrum for every 10 ms, and a Fourier transform makes the
   samples.

The networks learned from a teacher, VoxCPM2, that imitates a short recording of the voice. Only the small networks ship.

## Folders

| Path | Content |
|---|---|
| `runtime/` | Rust library, command line program and tests |
| `runtime/engine/` | The numeric half: unpacking and the networks |
| `runtime/web/` | WebAssembly package |
| `frontend.py`, `lexicon.py` | Text rules and dictionary, the reference for the Rust code |
| `acoustic.py`, `vocoder.py`, `pack.py` | Training and export of the two networks |
| `corpus*.py`, `vox_*.py`, `clean.py` | Choose sentences, let the teacher read them, check the result |
| `bench.py`, `tones.py`, `runtime/compare.py` | Measurements |
| `runs/` | Scores, listening notes, logs, corpus texts, test scripts and the voice in use |

The other Python files at the top are earlier experiments: phrase banks, WORLD, RVC, Qwen and GPT-SoVITS.

Sound files, training caches and third-party data are not in the repository. Without them the runtime builds, but
training does not run.

## Results

Whisper read public test sentences back. Its own mistakes count too, so the numbers only compare versions.

| Rust runtime | Errors | Perfect sentences |
|---|---:|---:|
| 399 Mandarin sentences | 187 of 8,362 syllables | 280 |
| 200 English sentences | 61 of 2,134 words | 163 |

`runs/bench/results.csv` holds all measurements. `runs/acoustic/scores.csv` holds the listening notes.

## Known limits

- English has a slight accent, and English words inside Mandarin are the least clear part.
- Characters outside the national standard table have no reading. This includes most traditional characters.
- The player of the web package was not tested in Safari itself or on phones. The engine without it was heard on an iPhone.

## Sources

Teacher: VoxCPM2. Sentences: Tatoeba (CC BY 2.0 FR). Readings: pypinyin (MIT), CMUdict (BSD), CPP and mili-yomi-zh
(both Apache-2.0). The voice imitates a character from an anime, so check the rights before you publish it.
