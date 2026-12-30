"""Fit a shared differential PCM quantizer and build the Mandarin phrase bank."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from tiny import BLOCK, MODEL, decode

def prepare(unit, rate, source):
    audio, sr = sf.read(source / f'{unit}.wav')
    if sr != 24000 or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError(f'Invalid source: {unit}')
    voiced = np.flatnonzero(abs(audio) > 0.006)
    if not len(voiced):
        raise ValueError(f'Silent source: {unit}')
    pad = sr // 40
    audio = audio[max(0, voiced[0] - pad):voiced[-1] + pad]
    if rate != sr:
        audio = resample_poly(audio, rate, sr)
    fade = np.linspace(0, 1, rate // 100)
    audio[:len(fade)] *= fade
    audio[-len(fade):] *= fade[::-1]
    gain = min(0.76 / abs(audio).max(), 0.12 / np.sqrt(np.mean(audio**2)))
    pcm = np.rint(audio * gain * 32767).astype(np.int32)
    return np.pad(pcm, (0, -len(pcm) % BLOCK)).reshape(-1, BLOCK)


def fit(steps):
    # Symmetric Lloyd-Max levels, reserving zero for silence and block padding.
    x = abs(steps.ravel())
    centers = np.linspace(0, 1, 8) ** 1.5
    for _ in range(24):
        groups = np.searchsorted((centers[:-1] + centers[1:]) / 2, x)
        counts = np.bincount(groups, minlength=8)
        sums = np.bincount(groups, weights=x, minlength=8)
        np.divide(sums, counts, out=centers, where=counts > 0)
        centers[0] = 0
    return np.r_[-centers[:0:-1], centers]


def encode(pcm, levels=None):
    steps = np.diff(pcm, axis=1)
    scales = np.maximum(abs(steps).max(axis=1), 1)
    if levels is None:
        levels = fit(steps / scales[:, None])
    else:
        levels = np.asarray(levels)
    thresholds = (levels[1:] + levels[:-1]) / 2
    # Predict from the decoded sample, not the original, to bound accumulated noise.
    previous = pcm[:, 0].copy()
    codes = np.full(pcm.shape, 7, dtype=np.uint8)
    for i in range(1, BLOCK):
        idx = np.searchsorted(thresholds, (pcm[:, i] - previous) / scales)
        codes[:, i - 1] = idx
        previous += np.rint(levels[idx] * scales).astype(np.int32)
    headers = np.column_stack((pcm[:, 0], scales)).astype('<u2').view('u1')
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    blob = np.column_stack((headers, packed))
    return levels.tolist(), blob.tobytes()


def main():
    from render_units import SOURCE, UNITS

    MODEL.parent.mkdir(exist_ok=True)
    for rate in (24000, 20000, 16000):
        tracks = {unit: prepare(unit, rate, SOURCE) for unit in sorted(UNITS, key=len, reverse=True)}
        units = {}
        offset = 0
        for unit, track in tracks.items():
            size = len(track) * (4 + BLOCK // 2)
            units[unit] = (offset, size)
            offset += size
        if offset + 4096 < 1_000_000:
            break
    pcm = np.concatenate(list(tracks.values()))
    levels, data = encode(pcm)
    header = dict(rate=rate, levels=levels, units=units)
    payload = json.dumps(header, ensure_ascii=False).encode() + b'\n' + data
    if len(payload) >= 1_000_000 or len(data) != offset:
        raise ValueError(f'Invalid model size: {len(payload)}')
    decoded = np.asarray(decode(data, levels), dtype=float)
    error = pcm.ravel() - decoded
    snr = 10 * np.log10(np.sum(pcm.astype(float)**2) / np.sum(error**2))
    MODEL.write_bytes(payload)
    print(f'{len(units)} units, {rate} Hz, {pcm.size/rate:.2f}s; codec SNR={snr:.2f} dB')
    print(f'voice={len(payload)} bytes, with decoder={len(payload)+Path(__file__).with_name("tiny.py").stat().st_size} bytes')


if __name__ == '__main__':
    main()
