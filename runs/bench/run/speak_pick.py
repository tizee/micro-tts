"""Rank calm, clear 7 to 13 s stretches of the new recording as teacher references."""
import json, numpy as np, soundfile as sf
from bright import measure, load, f0_of
from score import embed, real
import clean
from pathlib import Path
q = lambda x: np.round(measure(x), 1).tolist()
print('columns <1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0 range')
print('ref727 raw', q(load('runs/ref-727.47.wav'))); print('ref727 cleaned', q(load('runs/dry/ref727.wav')))
x = load('audio-data/tomorin-speak.wav'); S = json.load(open('runs/speak/ja.json')); rows = []
for i in range(len(S)):
    for j in range(i, len(S)):
        a, b = S[i]['start'], S[j]['end']
        if b - a > 13: break
        if b - a < 7: continue
        y = x[int(a * 24000):int(b * 24000)]; f = f0_of(y); v = f[f > 0]
        if len(v) < 250: continue
        E = embed(y); st = 12 * np.log2(v / np.median(v))
        rows.append((a, b, float(E @ real['727.47']), float(E @ real['14.18']), float(np.median(v)), float(np.percentile(st, 95) - np.percentile(st, 5)), len(v) / len(f), i, j))
rows = [r for r in rows if r[6] > .42 and 225 < r[4] < 300 and r[5] < 14]
rows.sort(key=lambda r: -(r[2] + r[3])); used = []; k = 0
for r in rows:
    if any(r[0] < b and a < r[1] for a, b in used): continue
    used.append(r[:2]); y = x[int(r[0] * 24000):int(r[1] * 24000)]
    print(f'{r[0]:.1f}-{r[1]:.1f} sim {r[2]:.3f} {r[3]:.3f} F0 {r[4]:.0f} spread {r[5]:.1f} voiced {r[6]:.2f}', q(y), ' '.join(s['text'] for s in S[r[7]:r[8] + 1]), flush=True); k += 1
    if k == 16: break
