"""Say the public test sentences. exam.py MODULE MODEL.npz TAG"""
import sys; sys.path.insert(0, 'runs/bench/run')
import importlib, numpy as np, soundfile as sf, torch, vocoder
from pathlib import Path
a = importlib.import_module(sys.argv[1]); net, voc = vocoder.load_int8(a.Acoustic(), Path(sys.argv[2])).eval(), vocoder.load_int8()
for name in ('zh400', 'en200', 'hard100'):
    if sys.argv[1] == 'acoustic_old' and sys.argv[3] == 'v1' and name == 'en200': continue
    o = Path(f'runs/seed/{sys.argv[3]}-{name}'); o.mkdir(exist_ok=True)
    for i, t in enumerate(Path(f'runs/seed/{name}.txt').read_text().splitlines()):
        try: a.phonemes(t)
        except ValueError as e: print(f'NOT READ {name} {i:03d}: {e}', flush=True); continue
        x = a.synthesize(t, net, voc).numpy(); sf.write(o / f'{i:03d}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000); (o / f'{i:03d}.txt').write_text(t)
