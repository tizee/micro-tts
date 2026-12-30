"""Is round four duller? Share of voiced-speech energy by band, relative to 0-1 kHz, for each half of the blind files and the four stages."""
import numpy as np, soundfile as sf
from pathlib import Path
B = [(1000, 2000), (2000, 4000), (4000, 8000), (8000, 11500)]
def bands(ys):
    P = 0
    for y in ys:
        f = np.lib.stride_tricks.sliding_window_view(y, 1024)[::256] * np.hanning(1024)
        e = (f**2).mean(1); P = P + (np.abs(np.fft.rfft(f[e > e.max() * 1e-3]))**2).sum(0)
    q = np.fft.rfftfreq(1024, 1 / 24000); low = P[(q > 60) & (q < 1000)].sum()
    return ' '.join(f'{10 * np.log10(P[(q >= a) & (q < b)].sum() / low):7.1f}' for a, b in B)
def halves(p):
    y, r = sf.read(p); assert r == 24000
    z = np.flatnonzero(np.abs(y) > 0); gaps = np.flatnonzero(np.diff(z) >= 26000)
    assert len(gaps) == 1, (p, len(gaps)); c = z[gaps[0]] + 1
    return y[:c], y[c:]
if __name__ == '__main__':
    print('dB relative to 0-1 kHz:   1-2k    2-4k    4-8k  8-11.5k')
    got = {'round3': [], 'round4': []}
    for line in Path('runs/acoustic/round4/blind/key.txt').read_text().split('\n')[:-1]:
        k, a, b = line.split('\t')
        for t, y in zip((a, b), halves(f'runs/acoustic/round4/blind/{k}.wav')): got[t].append(y); print(f'file {k} {t:12}', bands([y]))
    for t in got: print(f'all    {t:12}', bands(got[t]))
    for d in sorted(Path('runs/judge4').glob('*/')):
        w = sorted(d.glob('*.wav')); 
        if w and sf.info(w[0]).samplerate == 24000: print(f'{d.name:19}', bands([sf.read(p)[0] for p in w]), len(w))
