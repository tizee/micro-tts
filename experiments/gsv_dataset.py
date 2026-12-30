"""Slice the dry recording and transcribe it for GPT-SoVITS fine-tuning.

.cache/mlx/bin/python experiments/gsv_dataset.py
"""

from pathlib import Path

import mlx_whisper
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

DRY = Path('audio-data/tomorin-dry.wav')
OUT = Path('runs/gsv/dataset')
HELD_OUT = [(783.73, 791.08), (955.04, 964.27)]  # As in vocoder.py. Keep them unseen.
RATE = 32000
SHORTEST, LONGEST = 2.0, 12.0  # Seconds.


def pieces(x):
    """Cut at the quietest point whenever a phrase would grow past LONGEST."""
    hop = RATE // 100
    level = np.sqrt(np.convolve(x**2, np.ones(4 * hop) / (4 * hop), mode='same')[::hop])
    voiced = level > 0.01
    start, n = 0, len(level)
    while start < n:
        if not voiced[start]:
            start += 1
            continue
        limit = min(n, start + int(LONGEST * 100))
        quiet = np.flatnonzero(np.convolve(~voiced[start:limit], np.ones(25), mode='valid') == 25)
        quiet = quiet[quiet > SHORTEST * 100]
        if len(quiet):
            end = start + int(quiet[-1]) + 10
        elif limit == n:
            end = n
        else:
            low = start + int(SHORTEST * 100)
            end = low + int(np.argmin(level[low:limit]))
        yield start / 100, end / 100
        start = end


def main():
    (OUT / 'wav').mkdir(parents=True, exist_ok=True)
    audio, rate = sf.read(DRY)
    x = resample_poly(audio.mean(axis=1), 320, 441)
    if rate != 44100:
        raise ValueError('Expected the 44.1 kHz recording')
    rows, dropped = [], 0
    for a, b in pieces(x):
        if b - a < SHORTEST or any(a < e and b > s for s, e in HELD_OUT):
            dropped += 1
            continue
        path = OUT / 'wav' / f'{int(a * 100):06}.wav'
        sf.write(path, x[int(a * RATE):int(b * RATE)], RATE)
        result = mlx_whisper.transcribe(str(path), language='ja', temperature=0, condition_on_previous_text=False,
                                        path_or_hf_repo='mlx-community/whisper-large-v3-turbo')
        text = ''.join(result['text'].split())
        score = np.mean([s['avg_logprob'] for s in result['segments']]) if result['segments'] else -9
        pace = len(text) / (b - a)
        # Drop hallucinations and vocalizing: low confidence or an implausible speaking rate.
        if score < -0.6 or not 1 < pace < 14:
            path.unlink()
            dropped += 1
            continue
        rows.append((path.name, b - a, text))
    lines = [f'D:/tiny-tts/gsv/wav/{name}|tomorin|JA|{text}' for name, _, text in rows]
    (OUT / 'tomorin.list').write_text('\n'.join(lines) + '\n', encoding='utf8')
    lengths = [r[1] for r in rows]
    print(f'{len(rows)} clips, {sum(lengths)/60:.1f} min, {min(lengths):.1f}-{max(lengths):.1f} s, dropped {dropped}')


if __name__ == '__main__':
    main()
