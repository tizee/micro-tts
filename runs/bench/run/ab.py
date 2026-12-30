"""Teacher, old and new model on the same sentences. ab.py OUT"""
import sys, numpy as np, soundfile as sf, torch
from pathlib import Path
import acoustic as a, acoustic_old as b, vocoder
o = Path(sys.argv[1]); o.mkdir(parents=True, exist_ok=True); voc = vocoder.load_int8()
new = vocoder.load_int8(a.Acoustic(), Path(sys.argv[2])).eval(); old = vocoder.load_int8(b.Acoustic(), Path('runs/acoustic/bi1/tomorin-text.npz')).eval()
T = dict(l.split('\t') for l in Path('runs/ref2/texts.tsv').read_text().splitlines())
for n, k in enumerate(('z1', 'z3', 'm1', 'e1'), 1):
    sf.write(o / f'{n}-1-teacher.wav', *sf.read(f'runs/ref2/clean/a727/{k}.wav'))
    for tag, m, net in (('2-old', b, old), ('3-new', a, new)):
        x = m.synthesize(T[k], net, voc).numpy(); sf.write(o / f'{n}-{tag}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000)
