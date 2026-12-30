"""Clean and score the teacher read with each new reference, then write a blind test with the current one hidden inside."""
import random, numpy as np, soundfile as sf
from pathlib import Path
import clean as c
from bright import measure, load, S
from score import embed
T = dict(l.split('\t') for l in Path('runs/ref2/texts.tsv').read_text().splitlines()); K = ('z1', 'z2', 'z3', 'm1', 'e1')
USED = [(42, 52), (24, 36), (137, 149.5), (305, 317), (416, 428.5), (571, 589), (54, 67)]
x = load('audio-data/tomorin-speak.wav'); rows = np.load('runs/speak/rows.npy')
free = [r for r in rows if r[1] > 2.5 and 220 < r[4] < 300 and not any(a < r[0] + r[1] and r[0] < b for a, b in USED)]
real = np.mean([embed(x[int(r[0] * 24000):int((r[0] + r[1]) * 24000)]) for r in free], 0); real /= np.linalg.norm(real)
print(len(free), 'unused real parts,', round(sum(r[1] for r in free)), 's')
print(f'{"":8s}' + ''.join(f'{q:>8s}' for q in 'sim <1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0 range sec'.split()))
def row(name, X): print(f'{name:8s}{np.mean([embed(y) @ real for y in X]):8.3f}' + ''.join(f'{q:8.1f}' for q in np.nanmean([[*measure(y), len(y) / 24000] for y in X], 0)), flush=True)
row('now', [load(f'runs/ref2/clean/a727/{k}.wav') for k in K])
for d in sorted(p for p in Path('runs/ref4/out').iterdir() if p.is_dir()):
    o = Path(f'runs/ref4/clean/{d.name}'); o.mkdir(parents=True, exist_ok=True); X = []
    for k in K:
        y = c.clean(*c.load(d / f'{k}.wav', S)); sf.write(o / f'{k}.wav', y, 24000); (o / f'{k}.txt').write_text(T[k]); X.append(y)
    row(d.name, X)
