"""Cut calm speech of 2.5 to 10 s from both real recordings. Pauses are shortened, breaths and air blasts tamed."""
import json, numpy as np, soundfile as sf
from pathlib import Path
import clean as c
from bright import load, f0_of
from score import embed, real
OUT = Path('runs/lora/wav'); [p.unlink() for p in OUT.glob('*.wav')]
x = load('audio-data/tomorin-speak.wav'); rows = np.load('runs/speak/rows.npy'); drop = []
def good(r):
    s, n, a, b, hz, sd, v = r[:7]; ok = 195 < hz < 325 and v > .3 and (n < 1 or (a + b) / 2 > .80) and sd < 5.5
    if not ok: drop.append(n)
    return ok
rows = [r for r in rows if good(r)]; print(len(rows), 'parts kept', round(sum(r[1] for r in rows)), 's; dropped', len(drop), round(sum(drop)), 's')
def squeeze(y):
    n = len(y) // 240; l = c.frame_levels(y, n); q = np.r_[0, l < .02 * np.percentile(l, 95), 0].astype(int); keep = np.ones(n, bool)
    for s, e in np.flatnonzero(np.diff(q)).reshape(-1, 2):
        edge = s == 0 or e == n; most = 10 if edge else 35
        if e - s > most: keep[s + (0 if e == n else most // 2) if s else 0:e - (most if s == 0 else most - most // 2)] = False
        if e == n and e - s > 10: keep[s:] = False; keep[s:s + 10] = True
    return np.concatenate([y[i * 240:(i + 1) * 240] for i in range(n) if keep[i]])
groups = []
for r in rows:
    a, b = r[0], r[0] + r[1]
    if groups and a - groups[-1][-1][1] < 1.5 and sum(q - p for p, q in groups[-1]) + b - a < 9: groups[-1].append((a, b))
    else: groups.append([(a, b)])
meta, n = [], 0
def save(name, y):
    y = squeeze(y); f = f0_of(y)
    if (f > 0).sum() < 60 or not 2.2 < len(y) / 24000 < 13: return
    z = c.clean(y, f); sf.write(OUT / f'{name}.wav', z, 24000); meta.append((name, len(z) / 24000, float(np.median(f[f > 0]))))
for g in groups:
    y = np.concatenate([x[max(0, int((a - .06) * 24000)):int((b + .12) * 24000)] for a, b in g]); save(f's{int(g[0][0] * 10):05d}', y)
print('new recording', len(meta), 'clips', round(sum(m[1] for m in meta)), 's'); k = len(meta)
# Spoken narration in the dry recording: many syllables per second and a moving, unsung pitch.
for line in open('runs/gsv/dataset/tomorin.list'):
    p, _, _, text = line.rstrip('\n').split('|'); y = load(f'runs/gsv/dataset/wav/{Path(p).name}'); f = f0_of(y); v = f > 0
    st = 12 * np.log2(np.where(v, f, 1)); d = abs(np.diff(st))[v[1:] & v[:-1]]; held = (np.convolve(d < .12, np.ones(12), 'same') >= 12).mean()
    pace = len(text) / (len(y) / 24000); meta2 = (Path(p).stem, round(np.median(f[v])), round(v.mean(), 2), round(held, 2), round(pace, 1), text[:24])
    if np.median(f[v]) < 300 and v.mean() < .72: print('speech?', *meta2); save('d' + Path(p).stem, y)
print('both', len(meta), 'clips', round(sum(m[1] for m in meta)), 's; from the dry recording', len(meta) - k); json.dump(meta, open('runs/lora/meta.json', 'w'))
