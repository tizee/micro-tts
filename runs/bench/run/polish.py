"""Same voice, less hoarseness: average each voiced period with its neighbours, then lift 1 to 6 kHz a little.
The real periods agree with each other, the breath between harmonics does not."""
import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np
from scipy import signal
import clean as c
RATE, UP = 24000, 4
def lag(x, s, w, T, sign):
    """Best shift near one period, in quarter samples (x is upsampled)."""
    p = x[s:s + w:UP]; best = (0, T)
    for l in range(int(T * .93), int(T * 1.07) + 1):
        a = s + sign * l
        if a < 0 or a + w > len(x): continue
        q = x[a:a + w:UP]; r = (p * q).sum() / np.sqrt((p**2).sum() * (q**2).sum() + 1e-12)
        if r > best[0]: best = (r, l)
    return best
def comb(x, f0, strength):
    u = signal.resample_poly(x, UP, 1); out, norm = np.zeros_like(x), np.zeros_like(x); H, W = 120, 480; win = np.hanning(W + 1)[:-1]; e = np.arange(W)
    for s in range(0, len(x) - W, H):
        i = min((s + W // 2) // 240, len(f0) - 1); y = x[s:s + W].copy()
        if f0[i] > 0:
            T = RATE * UP / f0[i]
            for sign in (1, -1):
                r, l = lag(u, s * UP, W * UP, T, sign); k = strength * np.clip((r - .5) / .3, 0, 1)
                if k: y += k * (u[(s + e) * UP + sign * l] - x[s:s + W])
        out[s:s + W] += y * win; norm[s:s + W] += win
    return np.where(norm > .05, out / np.maximum(norm, .05), x)
def lift(x, f0, db):
    f = np.array([0, 700, 1500, 5000, 8000, 12000]); g = 10 ** (np.array([0, 0, 1, 1, .3, 0]) * db / 20)
    y = signal.fftconvolve(x, signal.firwin2(255, f, g, fs=RATE), 'same'); k = c.spread(f0 > 0, len(x)); return x * (1 - k) + y * k
def polish(x, f0, strength=.33, db=4):
    y = comb(x, f0, strength) if strength else x
    y = lift(y, f0, db) if db else y
    return c.clean(y, f0)
