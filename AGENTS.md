# Notes for coding agents

**Do you want to add the voice to another app?** Then you need none of the rules below, and no change in this repository:

- Web page: follow [runtime/web/README.md](runtime/web/README.md). Install the local `tomorin-0.5.1.tgz`; the same guide ships in the package.
  Load `Voice` once on the client. Start `voice.speak(text, { preset: 'calm' })` in a user gesture and handle `speech.done`.
  For streams, use `voice.speak(undefined, options)`, then `write()` and `end()`. Call `voice.close()` on teardown.
- Any other program: run `tomorin read` and see [Command line](README.md#command-line). Write UTF-8 text to
  its input as it arrives, close the input at the end, and play what comes out. Kill the process to interrupt it.
- Rust: use the crate in `runtime/`. Use `Voice::new` for classic or `Voice::ddsp` plus `Style` for the adjustable renderer.

The rest of this file is for work on the voice itself. Read `README.md` first, and `training/README.md` before you change
Python code or train.

## Rules

- **The user's ear decides.** Do not replace `voice/text.bin` or `voice/vocoder.bin` before he has compared the new
  voice blind and agreed. Training writes to `runs/` for this reason. Better numbers are not enough.
- **Size limit**: the three files in `voice/` stay below 1,000,000 bytes together.
- **Mandarin first.** A change for English must not make Mandarin worse.
- **No dependencies in the runtime.** `binaryen` is only a build tool. `runtime` and `runtime/engine` forbid `unsafe`.
- **Never commit sound files, training checkpoints, or words written down from the recordings.** Only curated INT8 inference snapshots belong in Git. `.gitignore` ignores all of `runs/` and then lists
  what to keep.
- **Code in `training/` never imports from `experiments/`.** The other way is fine.
- **`README.md` and `README.zh-CN.md` say the same.** Change both.
- Commit only when asked.

## Python and Rust say the same

The Python code in `training/` is the reference. A change in one place needs the same change in the other:

| Python | Rust |
|---|---|
| `frontend.py`, `phonemes()` in `acoustic.py` | `runtime/src/text.rs` |
| `lexicon.py`: reading, rules, file layout | `runtime/src/lexicon.rs` |
| `SYMBOLS` in `acoustic.py`, same order | `runtime/engine/src/phone.rs` |
| networks in `acoustic.py`, `vocoder.py` | `runtime/engine/src/` |
| `experiments/ddsp.py`, `experiments/ddsp_listen.py` | `runtime/engine/src/ddsp.rs`, presets in `runtime/web/engine.js` |
| `pack.py` | `runtime/engine/src/{pack,lzma}.rs` |

`m` and `n` stand twice in `SYMBOLS`. The model learned the later entry.

For every misread text, add a line to `runtime/tests/everyday.tsv` first: the text, a tab, and the words as chunks with
spaces between them. Then fix both sides.

## Check a change

```sh
cd runtime
cargo test --release --workspace
cargo clippy --release --workspace --all-targets
cargo build --release --bins --examples     # compare.py runs an example
cd ..
export PYTHONPATH=training NUMBA_CACHE_DIR=$PWD/.cache/numba
.venv/bin/python runtime/compare.py text    # about a minute, must report 0 differences
.venv/bin/python runtime/compare.py sound   # must report the same frame counts
.venv/bin/python runtime/compare.py ddsp    # aligned input and noise, waveform SNR above 35 dB
```

`text` needs data that is not in the repository: `runs/cpp`, `runs/en`. The voice is compiled into the programs, so
rebuild them and the web package after a change to a model or to the dictionary.

`target/release/examples/speed 'text'` prints the time of every step.

## Web package

- Web 0.5 embeds only `voice/{lexicon,text}.bin` and `runs/vocoder/ddsp/filter.bin` (575,514 bytes together).
  Keep this approved pairing unless the listener approves a replacement. The CLI still uses `voice/vocoder.bin`.
- From `runtime/web`: `npm ci && npm run build && npm test && npm pack`. Install the tarball in a separate app for browser tests.
  Keep package and lock versions, both root READMEs, package README, TypeScript declarations and demo in sync.
- For manual integrations, update `engine.js` and `tomorin.wasm` as a pair. Pass the same options to every `next()` of a stream.

- `runtime/web/build.sh` is the only right way to build it. It turns SIMD on and removes the home folder from the file.
- Loops over numbers belong in `runtime/engine`, which is built for speed. All other code is built for size.
- The `web` profile has no link-time optimization on purpose: with it, sound took four times as long as without.
- Entry points of the engine that do much work need `#[inline(never)]`, or they are compiled for size inside the caller.
- `engine.js` is the only file that knows the functions of `tomorin.wasm`. `worker.js` uses it, and so do apps with an own player. A change of
  what it returns needs a new version and a line in `engine.d.ts`.
- The app Bao keeps copies of `tomorin.wasm` and `engine.js`. After a build, `just voice` in its repository takes them over.
- `smoothSwitch` defaults to true for DDSP since 0.5.1. Classic timing is unchanged. Keep `training/acoustic.py:switch_frames` and `runtime/engine/src/acoustic.rs:run_with_switches`
  equivalent. Check both enabled and disabled, including word marks and pauses. Do not infer naturalness from ASR alone.
- Web pauses belong to the next audible piece, including its mark offsets. Do not delay the first piece to find the last.
  Keep the CLI `Voice::read` contract separate. Report ASR scores with the exact package version: trailing silence changes scores.
- `Voice.speak()` must work with text that arrives in pieces of any size. `runtime/src/stream.rs` has the rules for cuts.
- Test in a real browser and with Vite, in development and after a build. Worker and `.wasm` paths break there first.

## Measure again

For a web release, measure the **packed** engine with the `natural` preset. From the repository root, use a fresh tag
and the directory containing the unpacked npm tarball's `engine.js` and `tomorin.wasm`. The ASR scripts require the
configured PC. Run them serially. Store aggregate scores in `runs/bench/results.csv`, never audio or transcripts.

```sh
node runs/bench/run/web_exam.mjs TAG /path/to/node_modules/tomorin
bash runs/bench/run/hear.sh runs/seed/TAG-{zh400,en200,mix300,short500,hard100}
EARS=fire bash runs/bench/run/ears.sh runs/seed/TAG-mix300
PYTHONPATH=training .venv/bin/python runs/bench/run/panel.py runs/seed/TAG-{zh400,en200,mix300,short500,hard100}
```

| Number | Command |
|---|---|
| Speed, native | `runtime/target/release/examples/speed 'text'` |
| Speed, WebAssembly | `node runtime/web/speed.mjs 'text'` |
| Errors, Seed-TTS-eval | `.venv/bin/python runs/bench/run/rust_exam.py TAG`, then `bash runs/bench/run/hear.sh runs/seed/TAG-zh400 runs/seed/TAG-en200`. Whisper runs on the PC. Without it: `.cache/mlx/bin/python training/bench.py read`, slow, and not to mix with numbers from the PC |
| Single sounds, word pairs such as heart/hard | `minimal.py say NAME`, `minimal.sh runs/seed/NAME-minimal`, then `minimal.py report NAME...`, all in `runs/bench/run/`. The voice in use is called `now`. Never train on the words in `runs/seed/minimal.tsv` |
| Readings, CPP | `.venv/bin/python runs/bench/run/poly.py` |
| Readings, assistant words | `PYTHONPATH=training:runs/bench/run .venv/bin/python runs/bench/run/words.py` |
| Tones | `.venv/bin/python training/tones.py speak voice/text.bin runs/seed/zh399.txt` |

All Python commands need `PYTHONPATH=training`. After a change of the voice, write new numbers to `README.md` and
`runs/bench/results.csv`.

## Do not copy from chotu-tts-rs

This repository uses the same license text, but its code was written without copying from there. Keep it that way.
