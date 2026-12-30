import sys; sys.path.insert(0, 'runs/bench/run')
import json, random, numpy as np, soundfile as sf
from pathlib import Path
from bright import f0_of
print('median F0 per sentence z1 z2 z3 m1 e1 | spread st | share of gliding frames (speech high, singing low) | syllables per s')
for d in sorted(Path('runs/ref2/clean').iterdir()):
    F, M = [], []
    for k in ('z1', 'z2', 'z3', 'm1', 'e1'):
        x = sf.read(d / f'{k}.wav')[0]; f = f0_of(x); F.append(np.median(f[f > 0])); j = abs(np.diff(12 * np.log2(np.maximum(f, 1)))); ok = (f[1:] > 0) & (f[:-1] > 0); M.append((j[ok] > .15).mean())
    F = np.array(F); print(f'{d.name:12s}', F.round().astype(int), f'{12*np.log2(F.max()/F.min()):.1f}  {np.mean(M):.2f}')
