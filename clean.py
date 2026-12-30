"""Tame air blasts and breaths in speech without touching voiced sound.

.venv/bin/python clean.py input.wav output.wav
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

RATE, HOP = 24000, 240
AIR_CAP = 10 ** (-7 / 20)  # Loudest unvoiced sound, relative to the median voiced level.
BREATH_GAIN = 0.35
LEVEL = 0.12  # Output RMS.


def smooth(x, size):
    window = np.hanning(size + 2)[1:-1]
    return signal.fftconvolve(np.pad(x, size // 2, mode='edge'), window / window.sum(), mode='valid')


def frame_levels(x, count):
    x = np.pad(x, (0, max(0, count * HOP - len(x))))[:count * HOP]
    return np.sqrt(np.mean(x.reshape(-1, HOP)**2, axis=1))


def spread(mask, size):
    gate = np.interp(np.arange(size) / HOP, np.arange(len(mask)) + 0.5, mask.astype(float))
    return smooth(gate, 361).clip(0, 1)


def breaths(f0, level):
    """Soft unvoiced stretches of 80 ms or more next to silence: inhales, not consonants."""
    soft = np.r_[0, (f0 == 0) & (level > 0.02) & (level < 0.25), 0].astype(int)
    for a, b in np.flatnonzero(np.diff(soft)).reshape(-1, 2):
        sides = level[max(0, a - 6):a], level[b:b + 6]
        if b - a >= 8 and any(len(s) and s.min() < 0.02 for s in sides):
            yield a, b


def clean(x, f0):
    """x is 24 kHz audio, f0 has one value per 10 ms with zero for unvoiced frames."""
    rms = np.sqrt(np.mean(x**2))
    level = frame_levels(x, len(f0)) / rms
    voiced = f0 > 0
    if voiced.sum() < 20:
        raise ValueError('Too little voiced speech')
    limit = AIR_CAP * np.median(level[voiced]) * rms
    envelope = np.sqrt(smooth(x**2, 289).clip(1e-12))
    gain = np.minimum(1, limit / envelope)
    inhale = np.zeros(len(f0), bool)
    for a, b in breaths(f0, level):
        inhale[max(0, a - 1):b + 1] = True
    gain = np.where(spread(inhale, len(x)) > 0.5, np.minimum(gain, BREATH_GAIN), gain)
    keep = spread(voiced, len(x))
    y = x * (keep + (1 - keep) * smooth(gain, 289))
    y = signal.sosfiltfilt(signal.butter(4, 90, 'highpass', fs=RATE, output='sos'), y)
    return y * min(LEVEL / np.sqrt(np.mean(y**2)), 0.95 / abs(y).max())


def load(path, session):
    from rvc_compare import pitch
    x, rate = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if len(x) < rate // 2 or not np.isfinite(x).all() or not x.any():
        raise ValueError(f'Invalid speech: {path}')
    f0 = pitch(session, signal.resample_poly(x, 16000, rate).astype('f'))[0].numpy()
    return signal.resample_poly(x, RATE, rate), f0


def main():
    from vocoder import pitch_session
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    sf.write(args.target, clean(*load(args.source, pitch_session())), RATE)


if __name__ == '__main__':
    main()
