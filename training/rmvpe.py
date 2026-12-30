"""The pitch of a voice every 10 ms, by RMVPE.

Weights: rmvpe.onnx from lj1995/VoiceConversionWebUI, revision e6d0c1a17da07c33557852f9dfa2bd44cc75737d, in .cache/rvc-assets.
Training on prepared data imports this file but needs neither the weights nor the two libraries imported below.
"""

from pathlib import Path

import numpy as np
import torch

ASSETS = Path('.cache/rvc-assets')


def pitch_session():
    import onnxruntime as ort
    return ort.InferenceSession(str(ASSETS / 'rmvpe.onnx'), providers=['CPUExecutionProvider'])


def pitch(session, audio):
    import librosa
    # RMVPE uses magnitude (not power), HTK mel bins and a 10 ms hop.
    mag = abs(librosa.stft(audio, n_fft=1024, hop_length=160, pad_mode='reflect'))
    bank = librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
    mel = np.log(np.maximum(bank @ mag, 1e-5))
    n = mel.shape[1]
    padded = np.pad(mel, ((0, 0), (0, -n % 32)))
    prob = session.run(None, {'input': padded[None]})[0][0, :n]
    bins = prob.argmax(1)[:, None] + np.arange(-4, 5)
    weights = np.take_along_axis(np.pad(prob, ((0, 0), (4, 4))), bins + 4, axis=1)
    avg = (bins * weights).sum(1) / np.maximum(weights.sum(1), 1e-8)
    f0 = 10 * 2 ** ((1997.3794084376191 + 20 * avg) / 1200)
    f0[prob.max(1) < 0.03] = 0
    if not np.any(f0):
        raise ValueError('No voiced frames')
    mel_min, mel_max = np.log1p(np.array([50, 1100]) / 700)
    coarse = 1 + (np.log1p(f0 / 700) - mel_min) * 254 / (mel_max - mel_min)
    return torch.tensor(f0, dtype=torch.float32), torch.tensor(coarse.round().clip(1, 255), dtype=torch.long)
