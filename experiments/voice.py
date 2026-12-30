#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["qwen-tts==0.1.1", "torch==2.8.0", "torchaudio==2.8.0", "numpy", "soundfile", "huggingface-hub"]
# ///
"""Run from the repository root: uv run experiments/voice.py demo, then uv run experiments/voice.py zh '你好。'"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel

from samples import LANGUAGES, SAMPLES

BASE = Path('.cache/base')
OUT = Path('runs')
VOICE = OUT / 'tomorin.f16'

# Silence-bounded intervals in tomorin-dry.wav. Reserve the final two for comparison.
CLIPS = [(14.18, 21.39), (90.85, 98.98), (222.03, 229.27), (338.66, 346.54),
         (453.70, 461.86), (727.47, 736.00), (783.73, 791.08), (955.04, 964.27)]


def embedding(tts, path):
    prompt = tts.create_voice_clone_prompt(ref_audio=str(path), x_vector_only_mode=True)
    return prompt[0].ref_spk_embedding.detach().float().cpu().numpy()


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError('Invalid speaker embedding')
    return x / norm


def enroll(tts):
    paths = []
    with sf.SoundFile('audio-data/tomorin-dry.wav') as source:
        for start, end in CLIPS:
            source.seek(round(start * source.samplerate))
            frames = round((end - start) * source.samplerate)
            audio = source.read(frames, dtype='float32', always_2d=True)
            if len(audio) != frames or not audio.any():
                raise ValueError(f'Missing reference audio at {start}s')
            path = OUT / f'ref-{start}.wav'
            sf.write(path, audio.mean(axis=1), source.samplerate)
            paths.append(path)
    vectors = np.stack([embedding(tts, path) for path in paths])
    candidates = unit(vectors[:-2])
    best = int(np.argmax(candidates @ candidates.mean(axis=0)))
    vectors[best].astype('<f2').tofile(VOICE)
    vectors[:-2].mean(axis=0).astype('<f2').tofile(OUT / 'mean.f16')
    held_out = unit(vectors[-2:])
    similarity = (held_out @ candidates[best]).mean()
    print(f'reference={paths[best]} held_out_cosine={similarity:.4f} bytes={VOICE.stat().st_size}')
    return held_out


def synthesize(tts, lang, text, held_out):
    vector = np.fromfile(VOICE, dtype='<f2').astype('float32')
    if vector.shape != (1024,) or not np.isfinite(vector).all() or not vector.any():
        raise ValueError(f'Invalid voice: {VOICE}')
    speaker = torch.from_numpy(vector).to(device=tts.model.device, dtype=tts.model.dtype)
    prompt = dict(ref_code=[None], ref_spk_embedding=[speaker],
                  x_vector_only_mode=[True], icl_mode=[False])
    torch.manual_seed(42)
    start = perf_counter()
    waves, rate = tts.generate_voice_clone(text=text, language=LANGUAGES[lang], voice_clone_prompt=prompt)
    elapsed = perf_counter() - start
    audio = np.asarray(waves[0]).reshape(-1)
    if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-4:
        raise ValueError(f'Invalid synthesis: {lang}')
    duration = audio.size / rate
    path = OUT / (f'{lang}.wav' if held_out is not None else 'speech.wav')
    sf.write(path, audio / max(1.0, np.max(np.abs(audio))), rate)
    print(f'{path} {rate}Hz {duration:.2f}s synthesis={elapsed:.2f}s RTF={elapsed/duration:.3f}')
    if held_out is not None:
        similarity = (held_out @ unit(embedding(tts, path))).mean()
        print(f'{lang} held_out_cosine={similarity:.4f}')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['demo', *LANGUAGES])
    parser.add_argument('text', nargs='?')
    args = parser.parse_args()
    if args.mode == 'demo':
        if args.text is not None:
            parser.error('demo uses fixed samples')
        snapshot_download('Qwen/Qwen3-TTS-12Hz-0.6B-Base', local_dir=BASE,
                          revision='5d83992436eae1d760afd27aff78a71d676296fc')
    elif not args.text or not args.text.strip() or not VOICE.exists():
        parser.error('Run demo first, then specify language and nonempty text')
    OUT.mkdir(exist_ok=True)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    # FP16 produced invalid sampling probabilities on MPS. Keep only the voice on disk in FP16.
    dtype = torch.float32
    print(f'device={device} dtype={dtype}')
    tts = Qwen3TTSModel.from_pretrained(str(BASE), device_map=device, dtype=dtype, attn_implementation='sdpa')
    if args.mode == 'demo':
        held_out = enroll(tts)
        for lang, text in SAMPLES.items():
            synthesize(tts, lang, text, held_out)
    else:
        synthesize(tts, args.mode, args.text, None)


if __name__ == '__main__':
    main()
