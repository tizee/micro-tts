#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-audio==0.6.13", "numpy", "soundfile", "huggingface-hub"]
# ///
"""After voice.py demo and fast.py demo, run uv run experiments/blind.py runs/zh-01."""

import argparse
import json
from pathlib import Path
from secrets import SystemRandom

import numpy as np
import soundfile as sf
from mlx_audio.tts import load

from fast import BASE, original_voice, pack, speak, unpack
from samples import LANGUAGES, SAMPLES


def candidates():
    original = original_voice()
    q4 = unpack(pack(original))
    blocks = original.reshape(-1, 32)
    scale = np.maximum(abs(blocks).max(axis=1) / 127, 2**-24).astype('<f2')[:, None]
    codes = np.rint(blocks / scale).astype(np.int8)
    q8 = (codes * scale.astype(np.float32)).ravel()
    return {
        'q4': q4,
        'q8': q8,
        'f16': original,
        'mix25': q4 + 0.25 * (original - q4),
        'mix50': q4 + 0.50 * (original - q4),
        'mix75': q4 + 0.75 * (original - q4),
        'mean': original_voice(Path('runs/mean.f16')),
    }


def match_levels(paths):
    # Use one constant gain per clip, with common RMS and headroom for every peak.
    tracks = [sf.read(path) for path in paths]
    rms = [np.sqrt(np.mean(wave ** 2)) for wave, _ in tracks]
    target = min(0.95 * level / abs(wave).max() for level, (wave, _) in zip(rms, tracks))
    for path, level, (wave, rate) in zip(paths, rms, tracks):
        sf.write(path, wave * (target / level), rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='New session directory')
    parser.add_argument('--lang', choices=LANGUAGES, default='zh')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--text')
    args = parser.parse_args()
    text = (args.text if args.text is not None else SAMPLES[args.lang]).strip()
    if not text or args.out.exists():
        parser.error('Provide nonempty text and a new output directory')
    vectors = candidates()
    order = list(vectors)
    SystemRandom().shuffle(order)
    key = {f'{i:02}': name for i, name in enumerate(order, 1)}
    model = load(str(BASE))
    audio = args.out / 'audio'
    audio.mkdir(parents=True)
    manifest = dict(language=args.lang, text=text, seed=args.seed, key=key)
    (args.out / 'key.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    for label, name in key.items():
        speak(model, LANGUAGES[args.lang], text, label, vector=vectors[name], seed=args.seed, out=audio)
    match_levels([audio / f'{label}.wav' for label in key])
    rows = ['id,similarity,clarity,naturalness,notes', *(f'{label},,,,' for label in key)]
    (args.out / 'scores.csv').write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
