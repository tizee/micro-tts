"""Rank stretches of the dry recording as teacher references: clear, bright, and long enough."""
import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, torch
from bright import measure, RATE, HOP
d = torch.load('runs/vocoder/dry.pt', weights_only=True); x, f = d[0].numpy(), d[2].numpy(); R = []
for s in range(0, len(f) - 800, 200):
    w = f[s:s + 800]; v = w > 0
    if not .5 < v.mean() < .92: continue
    # Speech glides; singing holds notes. Share of voiced frames that move more than 0.15 semitone per 10 ms.
    j = np.abs(np.diff(12 * np.log2(np.maximum(w, 1)))); ok = v[1:] & v[:-1]; move = (j[ok] > .15).mean()
    m = measure(x[s * HOP:(s + 800) * HOP].astype('float64'), w); R.append((s / 100, move, v.mean(), *m))
R = np.array(R); np.save('runs/dry/refs.npy', R)
H = 'start move voiced <1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0 range'.split(); print(len(R)); print(' '.join(f'{h:>7s}' for h in H))
print('--- clearest with F0 under 380'); z = R[R[:, 11] < 380]
for r in z[np.argsort(-(z[:, 10] - .5 * z[:, 8]))][:22]: print(' '.join(f'{q:7.2f}' for q in r))
print('--- most speech-like'); 
for r in R[np.argsort(-R[:, 1])][:22]: print(' '.join(f'{q:7.2f}' for q in r))
