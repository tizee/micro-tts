"""Cut and clean teacher references from the new spoken recording, at the quietest point near each time."""
import numpy as np, soundfile as sf
from pathlib import Path
import clean as c
from bright import measure, load, f0_of, S
from scipy import signal
x = load('audio-data/tomorin-speak.wav'); lv = np.convolve(c.frame_levels(x, len(x) // 240), np.ones(7) / 7, 'same')
near = lambda t: max(0, int(t * 100) - 35) + int(np.argmin(lv[max(0, int(t * 100) - 35):int(t * 100) + 35]))
def cut(a, b):
    a, b = near(a), near(b); y = x[a * 240:b * 240].copy(); f = f0_of(y); n = len(y) // 240; l = c.frame_levels(y, n); quiet = l < .02 * np.percentile(l, 95)
    keep = np.ones(n, bool); q = np.r_[0, quiet, 0].astype(int)
    for s, e in np.flatnonzero(np.diff(q)).reshape(-1, 2):  # No pause longer than 0.35 s.
        if e - s > 35: keep[s + 17:e - 18] = False
    y = np.concatenate([y[i * 240:(i + 1) * 240] for i in range(n) if keep[i]]); return c.clean(y, f0_of(y))
R = {'n042': [(42.6, 51.9)], 'n024': [(24.7, 35.6)], 'n137': [(137.7, 149)], 'n305': [(306, 316.7)], 'n416': [(416.4, 427.9)], 'n575': [(571.4, 588.4)], 'n064': [(54.8, 66.6)]}
old = load('runs/dry/ref727.wav'); new = {}
for n, parts in R.items(): new[n] = np.concatenate([cut(*p) for p in parts])
new['mix'] = np.concatenate([old, np.zeros(6000), new['n042']])
for n, y in new.items(): sf.write(f'runs/ref4/refs/{n}.wav', y * .12 / np.sqrt(np.mean(y**2)) if abs(y * .12 / np.sqrt(np.mean(y**2))).max() < .97 else y, 24000); print(n, f'{len(y) / 24000:.1f}s', np.round(measure(y), 1), flush=True)
