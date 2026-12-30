"""One table for every candidate: brightness, clarity, speaker similarity to the real recording, pitch spread."""
import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, soundfile as sf, torch
from pathlib import Path
from scipy import signal
from transformers import AutoFeatureExtractor, WavLMForXVector
from bright import measure, load, f0_of
P = '.cache/wavlm-sv'; fe, sv = AutoFeatureExtractor.from_pretrained(P), WavLMForXVector.from_pretrained(P).eval()
@torch.inference_mode()
def embed(x):
    e = sv(**fe(signal.resample_poly(x, 2, 3).astype('f'), sampling_rate=16000, return_tensors='pt')).embeddings[0]; return (e / e.norm()).numpy()
real = {k: embed(load(f'runs/ref-{k}.wav')) for k in ('727.47', '14.18')}
print('real 727 against real 14:', round(float(real['727.47'] @ real['14.18']), 3))
print(f'{"":22s}' + ''.join(f'{q:>8s}' for q in 'sim727 sim14 <1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0 spread'.split()))
for d in sys.argv[1:] if __name__ == '__main__' else []:
    X = [load(p) for p in sorted(Path(d).glob('*.wav'))]; E = [embed(x) for x in X]; M = np.nanmean([measure(x) for x in X], 0)[:9]; F = [np.median(f[f > 0]) for f in map(f0_of, X)]
    row = [np.mean([e @ real[k] for e in E]) for k in real]; print(f'{Path(d).parent.name[:8] + "/" + Path(d).name:22s}' + ''.join(f'{q:8.3f}' for q in row) + ''.join(f'{q:8.1f}' for q in [*M, 12 * np.log2(max(F) / min(F))]), flush=True)
