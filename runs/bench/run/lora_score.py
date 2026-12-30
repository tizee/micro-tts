"""Clean and score every LoRA checkpoint. Similarity is against six real clips that the training never saw."""
import json, sys, numpy as np, soundfile as sf
from pathlib import Path
import clean as c
from bright import measure, load, S
from score import embed
root = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/lora')
held = [r['audio'] for r in json.load(open('runs/lora/data.json'))['held']]; H = [embed(load(f'runs/lora/wav/{n}')) for n in held]; real = np.mean(H, 0); real /= np.linalg.norm(real)
print('real clips against the others', round(float(np.mean([h @ ((np.sum(H, 0) - h) / np.linalg.norm(np.sum(H, 0) - h)) for h in H])), 3))
T = dict(l.split('\t') for l in Path('runs/lora/test.tsv').read_text().splitlines()); print(f'{"":8s}' + ''.join(f'{q:>8s}' for q in 'simZH simEN <1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0 range sec'.split()))
for d in sorted(p for p in (root / 'out').iterdir() if any(p.glob('*.wav'))):
    o = root / 'clean' / d.name; o.mkdir(parents=True, exist_ok=True); X = {}
    for k in T:
        if not (d / f'{k}.wav').exists(): print('missing', d.name, k); continue
        X[k] = c.clean(*c.load(d / f'{k}.wav', S)); sf.write(o / f'{k}.wav', X[k], 24000); (o / f'{k}.txt').write_text(T[k])
    sim = {k: embed(y) @ real for k, y in X.items()}
    print(f'{d.name:8s}{np.mean([v for k, v in sim.items() if k[0] != "e"]):8.3f}{np.mean([v for k, v in sim.items() if k[0] == "e"]):8.3f}' + ''.join(f'{q:8.1f}' for q in np.nanmean([[*measure(y), len(y) / 24000] for y in X.values()], 0)), flush=True)
