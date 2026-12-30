"""Use .cache/world/bin/python experiments/excitation.py after continuous.py."""

from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
from scipy import signal

from continuous import FRAME_MS, SOURCE

OUT = Path('runs/excitation')


def phase(z):
    return np.exp(1j * np.angle(z))


def pulse_noise(f0, times, samples, rate, hop):
    # Keep oscillator phase continuous. Interpolate F0 only between voiced estimates.
    t = np.arange(samples) / rate
    voiced = f0 > 0
    hz = np.interp(t, times[voiced], f0[voiced])
    cycles = np.cumsum(hz / rate)
    edges = np.flatnonzero(np.diff(np.floor(cycles))) + 1
    delay = (cycles[edges] % 1) * rate / hz[edges]
    pulses = np.zeros(samples)
    pulses[edges] = 1 - delay
    pulses[edges - 1] = delay
    pulses = (pulses - hz / rate) * np.sqrt(rate / hz)
    noise = np.random.default_rng(42).standard_normal(samples)
    gate = np.interp(t, times, voiced.astype(float))
    gate = np.convolve(gate, np.ones(hop) / hop, mode='same').clip(0, 1)
    return gate * pulses + np.sqrt(1 - gate**2) * noise


def main():
    x, rate = sf.read(SOURCE)
    if x.ndim != 1 or rate != 24000 or not np.isfinite(x).all():
        raise ValueError('Expected the mono 24 kHz reference')
    pitch, times = pw.dio(x, rate, f0_floor=90, f0_ceil=600, frame_period=FRAME_MS)
    f0 = pw.stonemask(x, pitch, times, rate)
    envelope = pw.cheaptrick(x, f0, times, rate)
    ap = pw.d4c(x, f0, times, rate)
    world = pw.synthesize(f0, envelope, ap, rate, FRAME_MS)[:len(x)]
    hop = round(rate * FRAME_MS / 1000)
    fft = 2 * (envelope.shape[1] - 1)
    params = dict(fs=rate, nperseg=fft, noverlap=fft - hop)

    def analyze(wave):
        _, centers, z = signal.stft(wave, **params)
        np.testing.assert_allclose(centers, times, atol=1e-8)
        return z

    def render(z):
        return signal.istft(z, **params)[1][:len(x)]

    original, synthesized = analyze(x), analyze(world)
    np.testing.assert_allclose(render(original), x, atol=1e-10)
    np.testing.assert_allclose(render(synthesized), world, atol=1e-10)
    # Keep the original complex residual and change only the smoothed envelope.
    coeffs = pw.code_spectral_envelope(envelope, rate, 24)
    reduced = pw.decode_spectral_envelope(coeffs, rate, fft)
    ratio = np.sqrt(reduced.T / np.maximum(envelope.T, 1e-12))
    # This branch receives only F0, the full envelope and the frame clock.
    excitation = pulse_noise(f0, times, len(x), rate, hop)
    shaped = analyze(excitation) * np.sqrt(envelope.T)
    tracks = {
        'original': x,
        'world': world,
        'original-mag': render(abs(original) * phase(synthesized)),
        'original-phase': render(abs(synthesized) * phase(original)),
        'residual-24': render(original * ratio),
        'pulse': render(shaped),
    }
    OUT.mkdir(exist_ok=True)
    rms = {k: np.sqrt(np.mean(v**2)) for k, v in tracks.items()}
    if not all(np.isfinite(r) and r > 0 for r in rms.values()):
        raise ValueError('Invalid synthesis')
    target = min(0.95 * rms[k] / abs(v).max() for k, v in tracks.items())
    for name, audio in tracks.items():
        sf.write(OUT / f'{name}.wav', audio * (target / rms[name]), rate)
    print(f'STFT round trips passed: FFT={fft} hop={hop} frames={len(times)}')


if __name__ == '__main__':
    main()
