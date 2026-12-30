#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy<2.3", "scipy", "soundfile", "pyworld==0.3.5", "setuptools<81"]
# ///
"""Separate phrase rendering, waveform coding and WORLD reconstruction losses."""

from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf

from build_voice import encode, prepare
from tiny import BLOCK, MODEL, PAUSES, decode, read_voice

SOURCE = Path('runs/zh-01/audio/06.wav')
OUT = Path('runs/continuous')
FRAME_MS = 5.0


def controls(audio, rate):
    bank_rate, levels, _, _ = read_voice(MODEL)
    if bank_rate != rate:
        raise ValueError('The phrase bank and reference must have the same sample rate')
    pcm = np.rint(audio * 32768).astype(np.int32).reshape(-1, BLOCK)
    _, data = encode(pcm, levels)
    coded = np.asarray(decode(data, levels), dtype=float) / 32768
    snr = 10 * np.log10(np.sum(audio**2) / np.sum((audio - coded)**2))
    print(f'06 with the frozen phrase codec: SNR={snr:.2f} dB')

    # Reproduce the old morning prompt before differential coding, not a new voice.
    parts = []
    for token in ('早上好', '。', '今天的测试', '已经全部通过了', '，', '要听详细报告吗'):
        if token in PAUSES:
            parts.append(np.zeros(rate * PAUSES[token] // 1000))
        else:
            parts.append(prepare(token, rate, Path('runs/units')).ravel() / 32768)
    previous, sr = sf.read(MODEL.with_name('morning.wav'))
    joined = np.concatenate(parts)
    if sr != rate or joined.shape != previous.shape:
        raise ValueError('Unexpected previous phrase render')
    return {'original': audio, 'codec': coded, 'joined-raw': joined, 'joined-codec': previous}


def world(audio, rate):
    pitch, times = pw.dio(audio, rate, f0_floor=90, f0_ceil=600, frame_period=FRAME_MS)
    f0 = pw.stonemask(audio, pitch, times, rate)
    voiced = f0[f0 > 0]
    if not voiced.size:
        raise ValueError('No voiced frames')
    print(f'WORLD: {len(f0)} frames, {len(voiced)} voiced, median F0={np.median(voiced):.1f} Hz')
    envelope = pw.cheaptrick(audio, f0, times, rate)
    noise = pw.d4c(audio, f0, times, rate)
    fft_size = 2 * (envelope.shape[1] - 1)
    tracks = {'world-full': pw.synthesize(f0, envelope, noise, rate, FRAME_MS)[:len(audio)]}
    for dims in (48, 32, 24, 16, 12):
        coeffs = pw.code_spectral_envelope(envelope, rate, dims)
        restored = pw.decode_spectral_envelope(coeffs, rate, fft_size)
        tracks[f'world-{dims}'] = pw.synthesize(f0, restored, noise, rate, FRAME_MS)[:len(audio)]
        error = 10 * np.log10(np.maximum(restored, 1e-12) / np.maximum(envelope, 1e-12))
        print(f'{dims} coefficients: envelope RMS error={np.sqrt(np.mean(error**2)):.2f} dB')
    return tracks


def main():
    audio, rate = sf.read(SOURCE)
    if rate != 24000 or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError('Expected the mono 24 kHz reference')
    tracks = controls(audio, rate) | world(audio, rate)
    rms = {name: np.sqrt(np.mean(wave**2)) for name, wave in tracks.items()}
    if not all(np.isfinite(v) and v > 0 for v in rms.values()):
        raise ValueError('Invalid reconstruction')
    # Match clip levels with one gain per file. Never change within-phrase dynamics.
    level = min(0.95 * rms[name] / abs(wave).max() for name, wave in tracks.items())
    OUT.mkdir(exist_ok=True)
    for name, wave in tracks.items():
        sf.write(OUT / f'{name}.wav', wave * (level / rms[name]), rate)


if __name__ == '__main__':
    main()
