import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, soundfile as sf
from pathlib import Path
from bright import measure, load, S
from polish import polish, c
T = dict(l.split('\t') for l in Path('runs/ref2/texts.tsv').read_text().splitlines())
print(f'{"":12s}' + ''.join(f'{q:>8s}' for q in '<1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0 range'.split()))
for n, k, db in (('plain', 0, 0), ('comb', .33, 0), ('lift4', 0, 4), ('comb+lift4', .33, 4), ('comb+lift7', .33, 7)):
    o = Path(f'runs/ref2/polish/{n}'); o.mkdir(parents=True, exist_ok=True); R = []
    for i in ('z1', 'z2', 'z3', 'm1', 'e1'):
        x, f = c.load(Path(f'runs/ref2/out/a727/{i}.wav'), S); y = polish(x, f, k, db); sf.write(o / f'{i}.wav', y, 24000); (o / f'{i}.txt').write_text(T[i]); R.append(measure(y))
    print(f'{n:12s}' + ''.join(f'{q:8.1f}' for q in np.nanmean(R, 0)), flush=True)
