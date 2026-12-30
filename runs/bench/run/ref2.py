import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, soundfile as sf
from pathlib import Path
import clean as c
from bright import measure, load, S
T = dict(l.split('\t') for l in Path('runs/ref2/texts.tsv').read_text().splitlines())
print(f'{"":14s}' + ''.join(f'{q:>8s}' for q in '<1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0 range sec'.split()))
for d in sorted(Path('runs/ref2/out').iterdir()):
    for style in ('', 's'):
        o = Path(f'runs/ref2/clean/{d.name}{"-style" if style else ""}'); o.mkdir(parents=True, exist_ok=True); R = []
        for k in ('z1', 'z2', 'z3', 'm1', 'e1'):
            p = d / f'{style}{k}.wav'
            if not p.exists(): print('missing', p); continue
            y = c.clean(*c.load(p, S)); sf.write(o / f'{k}.wav', y, 24000); (o / f'{k}.txt').write_text(T[k]); R.append([*measure(y), len(y) / 24000])
        print(f'{o.name:14s}' + ''.join(f'{q:8.1f}' for q in np.nanmean(R, 0)), flush=True)
