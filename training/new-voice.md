# Make your own voice

[中文](new-voice.zh-CN.md)

The three files in `voice/` are the whole voice. The dictionary fits every voice, so you replace only `text.bin` and
`vocoder.bin`. Training starts from these finished files. You need no other weights.

**Use only a voice that you may use**: your own, that of someone who agreed, or a designed one (step 1). The license of this
repository gives no rights to the voice of a person.

| | |
|---|---|
| Speech | About 10 seconds |
| Teacher | A PC with an NVIDIA card. VoxCPM2 needs about 8 GB of its memory |
| Check with Whisper | A Mac with Apple silicon |
| Training | The PC, or slower on the Mac |
| Time | About 4 hours of reading, 1 hour of checks, 2 × 15 minutes of training |

Run everything from the root of the repository, on both machines. Copy `runs/my-voice` between them.

## Prepare

```sh
# Both machines: training
uv venv --python 3.12 && uv pip install -r training/requirements.txt
mkdir -p .cache/rvc-assets && curl -L -o .cache/rvc-assets/rmvpe.onnx \
  https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.onnx

# PC: the teacher
uv venv vox --python 3.12 && uv pip install --python vox/bin/python voxcpm==2.0.3 soundfile
uvx hf download openbmb/VoxCPM2 --local-dir voxcpm2

# Mac: Whisper
uv venv .cache/mlx --python 3.12
uv pip install --python .cache/mlx/bin/python mlx-whisper==0.4.3 pypinyin==0.56.0 torch scipy soundfile
```

On Windows, write `vox/Scripts/python.exe` and `.venv/Scripts/python.exe`.

## 1. Choose a reference

Take 6 to 12 seconds of calm speech, without music, noise or singing. It decides the sound of the whole voice, so try
several with a few sentences before you go on. A dull recording makes a dull voice: a whole round of ours failed for this
reason.

Without a recording, let the teacher design a voice that belongs to nobody:

```python
import soundfile as sf, torch
from voxcpm import VoxCPM

model = VoxCPM.from_pretrained('voxcpm2', load_denoiser=False)
torch.manual_seed(1)  # Another number gives another voice.
sound = model.generate(text='(A calm man in his thirties, clear and warm voice)早上好，今天的会议改到下午三点，地点在二楼。')
sf.write('ref.wav', sound, model.tts_model.sample_rate)
```

## 2. Let the teacher read

The 3,688 sentences of the voice in use are a good start: Mandarin, English, both mixed, and short phrases.

```sh
mkdir -p runs/my-voice && cp runs/corpus-bi3/texts.tsv runs/my-voice/
vox/bin/python training/vox_speak.py runs/my-voice/texts.tsv ref.wav runs/my-voice/source --seed 42 --limit 20   # Listen first.
vox/bin/python training/vox_speak.py runs/my-voice/texts.tsv ref.wav runs/my-voice/source --seed 42
```

## 3. Clean and check

```sh
export CORPUS_ROOT=runs/my-voice
.venv/bin/python training/corpus.py clean --pitch 80 180
.cache/mlx/bin/python training/corpus.py verify
```

**Set `--pitch` for your voice.** It is the range in Hz for the median pitch of a clip. Without it the range is 195 to 380,
for a high voice, and a low voice loses every clip. The range 80 to 180 fitted a man at 99 Hz.

`verify` keeps the clips that Whisper reads back without an error. About 85% is normal.

## 4. Train

`prepare` finds the time of every sound. The two trainings can run on another machine: copy `runs/acoustic/data.pt` for the
first one, and `runs/my-voice/kept.txt`, `runs/my-voice/target/` and the pitch model for the second one.

```sh
.venv/bin/python training/acoustic.py prepare
.venv/bin/python training/acoustic.py train --minutes 15 --init voice/text.bin
.venv/bin/python training/vocoder.py train --minutes 15 --init voice/vocoder.bin
```

The error on unseen clips falls fast and then rises a little after some minutes. This is normal: from there on the critics
make the sound sharper. What we measured with another teacher voice, on unseen clips, lower is better:

| | Finished file, unchanged | 15 minutes from it | From zero |
|---|---:|---:|---:|
| Text network, spectrum | 1.135 | 0.690 | 0.686 after 120 minutes |
| Vocoder, spectrum | 0.262 | 0.215 | not measured |

The first row used 4,124 clips and the second one 800, on an RTX 4080 SUPER. The text network reached 0.685 in 15 minutes on
a Mac M5 too.

## 5. Listen, then replace

```sh
.venv/bin/python training/acoustic.py speak '早上好！今天 23~28℃。' new.wav \
  --model runs/acoustic/tomorin-text.bin --vocoder runs/vocoder/tomorin.bin
```

Compare several sentences with and without `--vocoder`. Trust your ears more than the numbers. When you like the result:

```sh
cp runs/acoustic/tomorin-text.bin voice/text.bin
cp runs/vocoder/tomorin.bin voice/vocoder.bin
cd runtime && cargo build --release && cd web && npm install && npm run build && npm pack
```

The voice is built into the program and into the `.wasm` file, so both must be built again.

## Tune a voice

| Wish | Way |
|---|---|
| Your own words sound unclear | Add 5 to 10 sentences for each word to `texts.tsv`, and repeat steps 2 to 5 with the same reference |
| A character is read wrong | No training. Add the word to `FIXES` or `HAND` in `lexicon.py`. Building the dictionary needs [more data](README.md#data-that-is-not-in-the-repository) |
| Closer to a real person | Tune the teacher with 5 to 10 minutes of real speech: `vox_lora.py`, then `vox_speak.py --lora`. Stop early: 20 steps were best for us, and more made the English worse |
| Better sound from a long recording | Set `RECORDING` and `HELD_OUT` in `vocoder.py`. The vocoder then learns from it too |

The recording behind the voice in use is not in this repository, so you cannot tune exactly this voice with new sentences.

## What was tested

- The whole way up to step 5 with a designed man's voice, but with only 40 sentences. This shows that the steps work, not how
  good such a voice gets.
- Tuning both networks from the finished files, with the other teacher voice of the table. It was measured, not judged by ear.
- The commands under "Prepare" were written from the environments in use, not run on a new machine.
