"""Say the public test sentences with a pair from joint.py, and compare the scores with round three or with BASE. hear.sh makes the scores.

PYTHONPATH=training:runs/bench/run .venv/bin/python runs/bench/run/joint_judge.py say|score NAME [BASE]
"""
import re
import sys
from math import comb
from pathlib import Path

import numpy as np

SETS = 'zh400', 'en200', 'hard100', 'short500', 'mix300'


def pair(name):
    import acoustic
    import joint
    import vocoder
    if name == 'now':
        return vocoder.load_int8(acoustic.Acoustic(), acoustic.VOICE), vocoder.load_int8()
    folder = Path('runs/joint') / name
    net = joint.Context() if name.startswith('context') else acoustic.Acoustic()
    return vocoder.load_int8(net, folder / 'text.bin'), vocoder.load_int8(path=folder / 'vocoder.bin')


def say(name):
    import soundfile as sf

    import acoustic
    net, voice = pair(name)
    for s in SETS:
        o = Path(f'runs/seed/{name}-{s}')
        o.mkdir(exist_ok=True)
        for i, t in enumerate(Path(f'runs/seed/{s}.txt').read_text().splitlines()):
            try:
                x = acoustic.synthesize(t, net, voice).numpy()
            except ValueError as e:
                print(f'NOT READ {s} {i:03d}: {e}')
                continue
            sf.write(o / f'{i:03d}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000)
            (o / f'{i:03d}.txt').write_text(t)


def score(name, base='round3'):
    from bench import units

    def load(p):
        return {int(a): int(b) for a, b in re.findall(r'^  (\d{3}) (\d+)/\d+ ', p.read_text(), re.M)}

    for s in SETS:
        size = [len(units(t)) for t in Path(f'runs/seed/{s}.txt').read_text().splitlines()]
        new, old = (load(Path(f'runs/seed/{n}-{s}.pc.log')) for n in (name, base))
        ids = [i for i in range(len(size)) if Path(f'runs/seed/{name}-{s}/{i:03d}.wav').exists()]
        # A sentence counts at most once: Whisper sometimes repeats itself without end.
        rate = [np.mean([min(1, d.get(i, 0) / size[i]) for i in ids]) for d in (old, new)]
        better, worse = (sum(f(new.get(i, 0), old.get(i, 0)) for i in ids) for f in (int.__lt__, int.__gt__))
        n = better + worse
        p = min(1, 2 * sum(comb(n, j) for j in range(min(better, worse) + 1)) / 2**n)
        total = [sum(d.get(i, 0) for i in ids) for d in (old, new)]
        print(f'{name} {s}: errors {total[0]} -> {total[1]}, capped {rate[0]:.2%} -> {rate[1]:.2%}, perfect {len(ids) - len(old)} -> {len(ids) - len(new)}, '
              f'better {better} worse {worse} p={p:.3f}', flush=True)


if __name__ == '__main__':
    {'say': say, 'score': score}[sys.argv[1]](*sys.argv[2:])
