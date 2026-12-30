"""Offline comparison for the exported Tomorin 40 kHz F0 RVC v2 model.

Run with PYTHONPATH=training .venv/bin/python experiments/rvc_compare.py /path/to/tomorin.
Add --no-index input.wav ... for conversion without a retrieval index.
Source: RVC-Project/Retrieval-based-Voice-Conversion-WebUI, commit
18fe9fc8e820b9845cdfdb3b20409f5f4b17113c, infer/module in .cache/rvc-src.
Assets: lj1995/VoiceConversionWebUI revision e6d0c1a17da07c33557852f9dfa2bd44cc75737d,
hubert_base/ and rmvpe.onnx under .cache/rvc-assets.
"""

import argparse
import struct
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from transformers import HubertModel

sys.path.insert(0, str(Path('.cache/rvc-src').resolve()))
from infer.module.models import SynthesizerTrnMs768NSFsid

from rmvpe import ASSETS, pitch, pitch_session

OUT = Path('runs/rvc')
REFERENCE = Path('runs/zh-01/audio/06.wav')


def load_generator(path):
    ckpt = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if (ckpt['version'], ckpt['f0'], ckpt['sr']) != ('v2', 1, '40k'):
        raise ValueError('Expected the v2 F0 40k checkpoint')
    net = SynthesizerTrnMs768NSFsid(*ckpt['config'], is_half=False)
    del net.enc_q
    net.load_state_dict(ckpt['weight'], strict=True)
    net.remove_weight_norm()
    return net.eval()


def retrieve(path, features):
    # Read only this export's IVFFlat layout. Avoid deserializing arbitrary FAISS objects.
    with path.open('rb') as f:
        h = f.read(98)
        if (struct.unpack_from('<4sIQ', h) != (b'IwFl', 768, 123115)
                or struct.unpack_from('<QQ4sIQ', h, 37) != (256, 1, b'IxF2', 768, 256)):
            raise ValueError('Unsupported IVF header')
        centers = np.fromfile(f, '<f4', 256 * 768).reshape(256, 768)
        if struct.unpack_from('<4sQQ4sQ', f.read(41), 9) != (b'ilar', 256, 3072, b'full', 256):
            raise ValueError('Unsupported list layout')
        sizes = np.fromfile(f, '<u8', 256)
        offset = f.tell()
    if len(sizes) != 256 or sum(map(int, sizes)) != 123115 or offset + 123115 * 3080 != path.stat().st_size:
        raise ValueError('Invalid list sizes')
    starts = offset + np.r_[0, sizes.astype(int).cumsum()[:-1]] * 3080
    distances = (centers**2).sum(1) - 2 * features @ centers.T
    buckets = distances.argmin(axis=1)
    out = np.empty_like(features)
    for bucket in np.unique(buckets):
        count = int(sizes[bucket])
        if not count:
            raise ValueError('Empty nearest bucket')
        rows = np.memmap(path, mode='r', dtype='<f4', offset=int(starts[bucket]), shape=(count, 768))
        indices = np.flatnonzero(buckets == bucket)
        for i in indices:
            d = np.sum((rows - features[i])**2, axis=1)
            k = min(8, count)
            top = np.argpartition(d, k - 1)[:k]
            out[i] = np.average(rows[top], axis=0, weights=np.maximum(d[top], 1e-8)**-2)
    scale = (abs(centers).max(axis=1, keepdims=True) / 127).astype('<f2')
    codes = np.rint(centers / scale).astype('i1')
    return out, codes[buckets].astype('f') * scale[buckets]


def analyze(path, encoder, session):
    x, rate = sf.read(path, dtype='float32')
    if x.ndim != 1 or len(x) < rate or not np.isfinite(x).all() or not x.any():
        raise ValueError(f'Invalid speech: {path}')
    x = signal.resample_poly(x, 16000, rate)
    x = signal.sosfiltfilt(signal.butter(5, 48, 'highpass', fs=16000, output='sos'), x)
    audio = np.pad(x, 16000, mode='reflect').astype('f')
    f0, coarse = pitch(session, audio)
    features = encoder(torch.from_numpy(audio)[None]).last_hidden_state[0].numpy()
    n = min(len(audio) // 160, len(features) * 2)
    print(f'{path}: {n} frames, F0 median={float(f0[f0 > 0].median()):.1f} Hz')
    return features, f0[:n], coarse[:n], round(len(x) * 2.5)


def convert(net, analyzed, target=None, ratio=0):
    original, f0, coarse, length = analyzed
    mixed = original if target is None else original + ratio * (target - original)
    frames = torch.from_numpy(mixed).repeat_interleave(2, dim=0)[:len(f0)]
    source = torch.from_numpy(original).repeat_interleave(2, dim=0)[:len(f0)]
    frames = torch.where(f0[:, None] > 0, frames, 0.33 * frames + 0.67 * source)
    torch.manual_seed(42)
    result = net.infer(frames[None], torch.tensor([len(f0)]), coarse[None], f0[None], torch.tensor([0]))
    return result[0][0, 0, 40000:40000 + length].numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--no-index', type=Path, nargs='+', metavar='WAV')
    args = parser.parse_args()
    if args.no_index:
        outputs = [OUT / 'zero' / f'{p.stem}.wav' for p in args.no_index]
        if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
            parser.error('Use unique input names without existing outputs in runs/rvc/zero')
    torch.set_num_threads(4)
    net = load_generator(args.folder / 'tomorin.pth')
    encoder = HubertModel.from_pretrained(ASSETS / 'hubert_base', local_files_only=True).eval()
    session = pitch_session()
    if args.no_index:
        (OUT / 'zero').mkdir(parents=True, exist_ok=True)
        for path, output in zip(args.no_index, outputs):
            start = perf_counter()
            audio = convert(net, analyze(path, encoder, session))
            rms = np.sqrt(np.mean(audio**2))
            if not np.isfinite(rms) or rms < 1e-5:
                raise ValueError(f'Invalid synthesis for {path}')
            gain = min(0.95 / abs(audio).max(), 0.16 / rms)
            sf.write(output, audio * gain, 40000)
            print(f'{output} analysis+conversion+write={perf_counter()-start:.3f}s')
        return

    index = args.folder / 'tomorin.index'
    source = analyze(REFERENCE, encoder, session)
    system = analyze(OUT / 'system.wav', encoder, session)
    nearest, centers = retrieve(index, source[0])
    system_nearest, _ = retrieve(index, system[0])
    x, rate = sf.read(REFERENCE)
    tracks = {'A': signal.resample_poly(x, 40000, rate)}
    for name, ratio in zip('BCDEFG', [0, 0.3, 0.6, 0.9, 0.6, 0.6]):
        start = perf_counter()
        target = {'B': None, 'F': centers, 'G': system_nearest}.get(name, nearest)
        tracks[name] = convert(net, system if name == 'G' else source, target, ratio)
        print(f'{name} generator={perf_counter()-start:.3f}s')
    rms = {k: np.sqrt(np.mean(x**2)) for k, x in tracks.items()}
    if not all(np.isfinite(v) and v > 1e-5 for v in rms.values()):
        raise ValueError('Invalid synthesis')
    level = min(0.95 * rms[k] / abs(x).max() for k, x in tracks.items())
    for name, x in tracks.items():
        sf.write(OUT / f'{name}.wav', level * x / rms[name], 40000)


if __name__ == '__main__':
    main()
