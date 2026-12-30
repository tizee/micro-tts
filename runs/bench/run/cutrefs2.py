import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, soundfile as sf, torch
from bright import measure, load, S, RATE, HOP
from polish import polish, c
d = torch.load('runs/vocoder/dry.pt', weights_only=True); x, f = d[0].numpy().astype('float64'), d[2].numpy(); lv = c.frame_levels(x, len(f)); soft = np.convolve(lv, np.ones(9) / 9, 'same')
near = lambda t: int(t * 100) - 120 + int(np.argmin(soft[int(t * 100) - 120:int(t * 100) + 120]))
for n, s in (('h583', 583), ('i596', 596), ('j907', 907), ('k939', 939), ('l946', 946)):
    a, b = near(s), near(s + 9); y = c.clean(x[a * HOP:b * HOP], f[a:b]); sf.write(f'runs/ref2/refs/{n}.wav', y, RATE); print(n, a / 100, b / 100, np.round(measure(y, f[a:b]), 1), flush=True)
x, f = c.load('runs/dry/ref727.wav', S); y = polish(x, f); sf.write('runs/ref2/refs/p727.wav', y, RATE); print('p727', np.round(measure(y), 1))
