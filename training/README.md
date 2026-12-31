# Training

Python code for the voice: from sentences to the three files in [`voice/`](../voice). Run everything from the root of the
repository. **To change or tune the voice, follow [Make your own voice](new-voice.md).** This page is the reference.

| File | Work |
|---|---|
| `frontend.py`, `lexicon.py` | Text rules and dictionary, the reference for the Rust code |
| `corpus.py`, `corpus_en.py`, `corpus_mix.py`, `corpus_short.py` | Choose sentences, check what the teacher read |
| `vox_speak.py`, `vox_lora.py` | Let the teacher read, or tune it on real speech. For a PC with an NVIDIA card |
| `clean.py`, `rmvpe.py` | Soften breaths and air blasts, measure the pitch |
| `acoustic.py` | The network from phones to a spectrum |
| `vocoder.py` | The network from a spectrum to sound |
| `pack.py` | 8-bit weights in LZMA blocks |
| `bench.py`, `tones.py` | Whisper read-back, quality score and tone check |

## Environments

```sh
uv venv --python 3.12 && uv pip install -r training/requirements.txt
```

| Command | For |
|---|---|
| `.venv/bin/python` | Training, export, comparison. Python 3.12, torch 2.8 |
| `.cache/mlx/bin/python` | Whisper: `bench.py read`, `corpus.py verify`. Needs `mlx-whisper`, `pypinyin`, `torch`, `scipy`, `soundfile`. No librosa, so import that only where it is used |
| `.cache/chotu/venv/bin/python` | `bench.py mos` |

Set `HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch` when the models are there already.

## Data that is not in the repository

| Path | Content |
|---|---|
| `audio-data/tomorin-dry.wav` | A long real recording, 16 minutes here. Optional, only for the vocoder |
| `.cache/rvc-assets/rmvpe.onnx` | Pitch model, source in `rmvpe.py` |
| `runs/corpus/tatoeba.tsv`, `runs/en/eng_sentences.tsv.bz2` | Sentences of Tatoeba, only to choose other texts. The chosen ones are in the repository |
| `runs/en/cmudict.dict` | CMUdict, only for a new dictionary |
| `runs/cpp/` | CPP and the labels of mili-yomi-zh, only for a new dictionary |
| `runs/hanzi/level-{1,2,3}.txt` | The Chinese national standard table of characters, only for a new dictionary |
| `runs/en/g2p/40x4.pt` | The spelling network, only for a new dictionary. `runs/bench/run/g2p.py 40 4 MINUTES` makes it |

## Steps

1. Texts go to `runs/NAME/texts.tsv`. The teacher reads them with `vox_speak.py` to `runs/NAME/source/`.
2. `CORPUS_ROOT=runs/NAME`, then `corpus.py clean` and `corpus.py verify`. Clips that Whisper cannot read back are dropped.
3. `acoustic.py prepare`, then `acoustic.py train --minutes N`. The result is `runs/acoustic/tomorin-text.bin`.
4. Compare it with `runs/bench/run/exam.sh`, `tones.py speak` and a blind test. Write the results to
   `runs/bench/results.csv` and the words of the listener to `runs/acoustic/scores.csv`.
5. Only when the listener prefers the new voice, copy it to `voice/text.bin`. Then build the runtime and the web package again.

`vocoder.py train` works the same way for `voice/vocoder.bin`. `lexicon.py build` writes `voice/lexicon.bin` directly.

`remote_train.sh` and `round4.sh` in `runs/bench/run/` run the whole chain with a PC over SSH. Its host is called `mypc`, and
`PC_OPTIONS` holds more options for `ssh`, or nothing: `export PC_OPTIONS=`.

| The voice in use | |
|---|---:|
| Clips of the teacher | 5,503, or 291 minutes |
| Text network | 200,278 steps in 100 minutes |
| Vocoder | 108,069 steps in 2 hours, from an earlier version |
| Both together | 29,594 steps in 60 minutes with `runs/bench/run/joint.py`, then 29,745 more with the clips of `hard.sh`, see `hard_train.sh`, and 28,982 more with those of `brief.sh` |

## Lessons

- The last 60 clips of a corpus are held out. In `corpus-short`, never train on ids that start with `t`, `v` or `u`.
- Before a new teacher reads a whole corpus, compare its brightness with the old one (`runs/bench/run/dull_src.py`).
  Round four was rejected because its reference recording was dull, after everything had been read and trained.
- Whisper errors are not always wrong sounds. Of 12 clips that Whisper misheard, the listener missed at most 2.
- `runs/bench/run/*_old.py` and `acoustic_r2.py` are copies for older models. Do not update them.
