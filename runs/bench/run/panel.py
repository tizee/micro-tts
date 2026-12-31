"""Compare recognizers on the same clips: which errors belong to the voice, and which to one recognizer?

PYTHONPATH=training .venv/bin/python runs/bench/run/panel.py FOLDER...     reads heard.tsv (Whisper) and every heard-NAME.tsv

A sentence that only one recognizer gets wrong is probably heard wrong. "all wrong" is the best sign of a wrong sound.
"""
import sys
from pathlib import Path

import numpy as np

from bench import edits, units

for folder in map(Path, sys.argv[1:]):
    texts = {p.stem: p.read_text() for p in sorted(folder.glob('*.txt'))}
    want = {n: units(t) for n, t in texts.items()}
    miss = {}
    for f in sorted(folder.glob('heard*.tsv')):
        said = dict(line.split('\t') for line in f.read_text(encoding='utf8').splitlines())
        miss[f.stem.partition('-')[2] or 'whisper'] = np.array([edits(want[n], units(said[n])) for n in texts])
    size = np.array([len(w) for w in want.values()])
    print(folder.name)
    for name, m in miss.items():
        print(f'  {name:8} errors {m.sum():4}/{size.sum()} {m.sum() / size.sum():6.1%}  capped {np.minimum(1, m / size).mean():6.2%}  perfect {(m == 0).sum()}/{len(m)}')
    all_ = np.array(list(miss.values()))
    if len(all_) > 1:
        # The best of the panel: what at least one recognizer understood.
        low = all_.min(axis=0)
        print(f'  best of {len(all_)}: errors {low.sum()} {low.sum() / size.sum():.1%}, all wrong {(low > 0).sum()}, '
              + ', '.join(f'only {n} wrong {((all_[i] > 0) & (np.delete(all_, i, 0) == 0).all(0)).sum()}' for i, n in enumerate(miss)))
