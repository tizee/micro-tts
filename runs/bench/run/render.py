"""Render corpus sentences with one text model. render.py MODEL.npz TAG ; ids come from the bilingual held-out set."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import soundfile as sf
import torch
import acoustic as a
from vocoder import load_int8
model, tag, groups = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
root = Path('runs/corpus-bi')
texts = dict(l.split('\t')[:2] for l in (root / 'texts.tsv').read_text().splitlines())
ids = (root / 'kept.txt').read_text().split()[-60:]
net, voice = load_int8(a.Acoustic(), model), load_int8()
for name, test in (('zh', str.isdigit), ('en', lambda c: c == 'e'), ('mix', lambda c: c == 'm')):
    if name not in groups.split(','):
        continue
    out = Path(f'runs/bench/{tag}-{name}'); out.mkdir(exist_ok=True)
    spent = length = 0
    for i in (x for x in ids if test(x[0])):
        t = perf_counter()
        with torch.inference_mode():
            x = a.synthesize(texts[i], net, voice).numpy()
        spent += perf_counter() - t; length += len(x) / a.RATE
        sf.write(out / f'{i}.wav', x * min(0.12 / np.sqrt(np.mean(x**2)), 0.95 / abs(x).max()), a.RATE)
        (out / f'{i}.txt').write_text(texts[i])
        if tag == 'bi1' and name != 'zh':
            t2 = Path(f'runs/bench/teacher-{name}'); t2.mkdir(exist_ok=True)
            y, r = sf.read(root / 'target' / f'{i}.wav'); sf.write(t2 / f'{i}.wav', y, r); (t2 / f'{i}.txt').write_text(texts[i])
    print(out, f'{length:.1f}s audio in {spent:.2f}s')
