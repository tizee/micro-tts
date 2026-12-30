# Notes for coding agents

**Do you want to add the voice to another app?** Then you need none of the rules below, and no change in this repository:

- Web page: follow [runtime/web/README.md](runtime/web/README.md). The same file is inside the installed package.
- Any other program: run `tomorin read` and see "Use it on the command line" in [README.md](README.md). Write UTF-8 text to
  its input as it arrives, close the input at the end, and play what comes out. Kill the process to interrupt it.
- Rust: use the crate in `runtime/`. The example is at the top of `runtime/src/lib.rs`.

The rest of this file is for work on the voice itself. Read `README.md` first.

## Rules

- **The user's ear decides.** Do not replace the voice in use (`runs/acoustic/tomorin-text.bin`, `runs/vocoder/tomorin.bin`)
  before he has compared it blind and agreed. Better numbers are not enough.
- **Size limit**: the two networks and `runs/lexicon.bin` stay below 1,000,000 bytes together.
- **Mandarin first.** A change for English must not make Mandarin worse.
- **No dependencies in the runtime.** `binaryen` is only a build tool. `runtime` and `runtime/engine` forbid `unsafe`.
- **Never commit sound files.** `.gitignore` ignores all of `runs/` and then lists what to keep.
- Commit only when asked.

## Python and Rust say the same

The Python code is the reference. A change in one place needs the same change in the other:

| Python | Rust |
|---|---|
| `frontend.py`, `phonemes()` in `acoustic.py` | `runtime/src/text.rs` |
| `lexicon.py`: reading, rules, file layout | `runtime/src/lexicon.rs` |
| `SYMBOLS` in `acoustic.py`, same order | `runtime/engine/src/phone.rs` |
| networks in `acoustic.py`, `vocoder.py` | `runtime/engine/src/` |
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
export PYTHONPATH=. NUMBA_CACHE_DIR=$PWD/.cache/numba
.venv/bin/python runtime/compare.py text    # about a minute, must report 0 differences
.venv/bin/python runtime/compare.py sound   # must report the same frame counts
```

`text` needs data that is not in the repository: `runs/cpp`, `runs/en`. The voice is compiled into the programs, so
rebuild them and the web package after a change to a model or to the dictionary.

`target/release/examples/speed 'text'` prints the time of every step.

## Web package

- `runtime/web/build.sh` is the only right way to build it. It turns SIMD on and removes the home folder from the file.
- Loops over numbers belong in `runtime/engine`, which is built for speed. All other code is built for size.
- The `web` profile has no link-time optimization on purpose: with it, sound took four times as long as without.
- Entry points of the engine that do much work need `#[inline(never)]`, or they are compiled for size inside the caller.
- `engine.js` is the only file that knows the functions of `tomorin.wasm`. `worker.js` uses it, and so do apps with an own player. A change of
  what it returns needs a new version and a line in `engine.d.ts`.
- The app Bao keeps copies of `tomorin.wasm` and `engine.js`. After a build, `just voice` in its repository takes them over.
- `Voice.speak()` must work with text that arrives in pieces of any size. `runtime/src/stream.rs` has the rules for cuts.
- Test in a real browser and with Vite, in development and after a build. Worker and `.wasm` paths break there first.

## Python environments

| Command | For |
|---|---|
| `.venv/bin/python` | Training, export, comparison. Python 3.12, torch 2.8 |
| `.cache/mlx/bin/python` | Whisper: `bench.py read`, `corpus.py verify`. No librosa, so import that only where it is used |
| `.cache/chotu/venv/bin/python` | `bench.py mos` |

Set `HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch`. Teacher and long training runs use a PC with
an NVIDIA card over SSH. `remote_train.sh` and `round4.sh` in `runs/bench/run/` show the whole chain.

## Train and judge

1. Texts go to `runs/NAME/texts.tsv`. The teacher reads them with `vox_speak.py`.
2. `CORPUS_ROOT=runs/NAME`, then `corpus.py clean` and `corpus.py verify`. Clips that Whisper cannot read back are dropped.
3. `acoustic.py prepare`, then `acoustic.py train --minutes N`.
4. Compare with `runs/bench/run/exam.sh`, `tones.py speak` and a blind test. Write the results to
   `runs/bench/results.csv` and the user's words to `runs/acoustic/scores.csv`.

- The last 60 clips of a corpus are held out. In `corpus-short`, never train on ids that start with `t`, `v` or `u`.
- Before a new teacher reads a whole corpus, compare its brightness with the old one (`runs/bench/run/dull_src.py`).
  Round four was rejected because its reference recording was dull, after everything had been read and trained.
- Whisper errors are not always wrong sounds. Of 12 clips that Whisper misheard, the user missed at most 2.
- `runs/bench/run/*_old.py` and `acoustic_r2.py` are copies for older models. Do not update them.

## Do not copy from chotu-tts-rs

Its license excludes some parties, and this code was written without copying from it. Keep it that way.
