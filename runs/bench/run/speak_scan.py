"""Split a spoken recording at pauses and measure every part. speak_scan.py IN.wav OUTDIR"""
import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, soundfile as sf, torch
from pathlib import Path
from scipy import signal
from bright import measure, f0_of
from score import embed, real
src, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
x, r = sf.read(src, dtype='float32', always_2d=True); x = x.mean(1)
P = signal.welch(x, r, nperseg=4096); db = lambda a, b: 10 * np.log10(P[1][(P[0] >= a) & (P[0] < b)].mean() + 1e-20)
print('spectrum dB', {f'{a}-{b}': round(db(a, b) - db(200, 1000), 1) for a, b in ((20, 80), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000), (12000, 14000), (14000, 16000), (16000, 18000), (18000, 20000), (20000, 22000))})
print('peak', abs(x).max(), 'clipped', int((abs(x) > .999).sum()), 'rms', np.sqrt(np.mean(x**2)))
h = r // 100; e = np.sqrt(np.mean(x[:len(x) // h * h].reshape(-1, h)**2, 1)); lv = 20 * np.log10(e + 1e-7); top = np.percentile(lv, 95); print('levels pct 1/5/25/50/95', np.percentile(lv, [1, 5, 25, 50, 95]).round(1))
on = lv > top - 38; q = np.r_[0, on, 0].astype(int); seg = np.flatnonzero(np.diff(q)).reshape(-1, 2).tolist(); m = []
for a, b in seg:
    if m and a - m[-1][1] < 35: m[-1][1] = b
    else: m.append([a, b])
m = [(a, b) for a, b in m if b - a > 60]; print(len(m), 'parts', sum(b - a for a, b in m) / 100, 's')
rows = []
for a, b in m:
    s = x[max(0, a - 5) * h:(b + 5) * h]; y = signal.resample_poly(s, 24000 // 300, r // 300); f = f0_of(y); v = f[f > 0]
    if len(v) < 20: continue
    M = measure(y)[:9]; E = embed(y); st = 12 * np.log2(v / np.median(v))
    rows.append([a / 100, (b - a) / 100, float(E @ real['727.47']), float(E @ real['14.18']), np.median(v), st.std(), len(v) / len(f), *M])
rows = np.array(rows); np.save(out / 'rows.npy', rows)
print('columns: start len sim727 sim14 F0 F0sd voiced', *'<1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0'.split()); print('median', np.nanmedian(rows, 0).round(2)); print('p10   ', np.nanpercentile(rows, 10, 0).round(2)); print('p90   ', np.nanpercentile(rows, 90, 0).round(2))
