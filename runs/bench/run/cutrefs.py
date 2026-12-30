import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, soundfile as sf, torch, clean as c
from bright import measure, RATE, HOP
d = torch.load('runs/vocoder/dry.pt', weights_only=True); x, f = d[0].numpy().astype('float64'), d[2].numpy(); lv = c.frame_levels(x, len(f))
soft = np.convolve(lv, np.ones(9) / 9, 'same')
near = lambda t: int(t * 100) - 120 + int(np.argmin(soft[int(t * 100) - 120:int(t * 100) + 120]))
for n, s in (('b136', 136), ('c216', 216), ('d490', 490), ('e682', 682), ('f798', 798), ('g954', 954)):
    a, b = near(s), near(s + 9); y = c.clean(x[a * HOP:b * HOP], f[a:b]); sf.write(f'runs/ref2/refs/{n}.wav', y, RATE)
    print(n, a / 100, b / 100, np.round(measure(y, f[a:b]), 1))
