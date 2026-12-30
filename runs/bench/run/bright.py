"""Where along the chain does the voice turn soft? Voiced frames only; every clip is scaled to the same voiced level."""
import sys, numpy as np, soundfile as sf, torch
from pathlib import Path
from scipy import signal
import acoustic as a, vocoder
from rvc_compare import pitch
from vocoder import RATE, HOP, fill, inputs
S = vocoder.pitch_session()
B = [(80, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 11500)]
SOS = {'low': signal.butter(4, 1500, 'low', fs=RATE, output='sos'), 'mid': signal.butter(4, (2000, 5000), 'band', fs=RATE, output='sos')}
def f0_of(x): return pitch(S, signal.resample_poly(x, 2, 3).astype('f'))[0].numpy()
def hnr(x, f0, idx):
    out = []
    for i in idx:
        T = RATE / f0[i]; w = int(3 * T); c = i * HOP; s = c - w // 2
        if s < 0 or s + w + int(T * 1.1) + 2 > len(x): continue
        p = x[s:s + w]; best = 0
        for lag in range(int(T * .95), int(T * 1.05) + 2):
            q = x[s + lag:s + lag + w]; best = max(best, (p * q).sum() / np.sqrt((p**2).sum() * (q**2).sum() + 1e-12))
        r = min(max(best, .01), .9999); out.append(10 * np.log10(r / (1 - r)))
    return np.median(out) if out else np.nan
def measure(x, f0=None):
    x = np.asarray(x, 'float64'); f0 = f0_of(x) if f0 is None else f0
    n = min(len(f0), len(x) // HOP - 3); v = np.flatnonzero(f0[:n] > 0); v = v[(v > 3)]
    lv = np.array([np.sqrt((x[i * HOP - 240:i * HOP + 240]**2).mean()) for i in v]); v = v[lv > .25 * np.median(lv)]
    W = np.hanning(960); F = np.fft.rfftfreq(4096, 1 / RATE); P = np.zeros(len(F)); h12 = []
    for i in v:
        s = i * HOP - 480
        if s < 0 or s + 960 > len(x): continue
        q = abs(np.fft.rfft(x[s:s + 960] * W, 4096))**2; P += q / q.sum()
        pk = [q[(F > k * f0[i] * .85) & (F < k * f0[i] * 1.15)].max() for k in (1, 2)]; h12.append(10 * np.log10(pk[0] / pk[1]))
    band = [10 * np.log10(P[(F >= l) & (F < h)].sum() / P.sum()) for l, h in B]
    return [*band, np.median(h12), hnr(signal.sosfiltfilt(SOS['low'], x), f0, v[::3]), hnr(signal.sosfiltfilt(SOS['mid'], x), f0, v[::3]), np.median(f0[v]), 12 * np.log2(np.percentile(f0[v], 90) / np.percentile(f0[v], 10))]
def load(p):
    x, r = sf.read(p, always_2d=True); x = x.mean(1); return signal.resample_poly(x, RATE, r) if r != RATE else x
def show(name, xs):
    m = np.nanmean(np.array([measure(x) for x in xs]), 0); print(f'{name:34s}' + ''.join(f'{q:8.1f}' for q in m), flush=True)
if __name__ == '__main__':
    print(f'{"":34s}' + ''.join(f'{q:>8s}' for q in '<1k 1-2k 2-4k 4-8k 8k+ H1-H2 HNRlow HNRmid F0 range'.split()))
    for p in sorted(Path('runs').glob('ref-*.wav')): show(p.stem, [load(p)])
    show('ref727 cleaned (teacher input)', [load('runs/dry/ref727.wav')])
    d = torch.load('runs/vocoder/dry.pt', weights_only=True); x = d[0].numpy(); f = d[2].numpy(); hop = 8 * RATE
    sing = [x[i:i + hop] for i in range(0, len(x) - hop, hop * 6) if (f[i // HOP:(i + hop) // HOP] > 0).mean() > .6]; show(f'dry, mostly singing ({len(sing)}x8s)', sing)
    ids = [p.stem for p in sorted(Path('runs/bench/teacher-zh').glob('*.wav'))]
    show('teacher raw zh', [load(f'runs/corpus2/source/{i}.wav') if Path(f'runs/corpus2/source/{i}.wav').exists() else load(f'runs/corpus2b/source/{i}.wav') for i in ids])
    T = [load(f'runs/bench/teacher-zh/{i}.wav') for i in ids]; show('teacher cleaned zh', T)
    voc = vocoder.load_int8(); C = {c['name']: c for c in torch.load(a.DATA, weights_only=True)}
    net = vocoder.load_int8(a.Acoustic(), Path('runs/acoustic/bi1/tomorin-text.npz')).eval(); V, M, N = [], [], []
    with torch.inference_mode():
        for i in ids:
            c = C[i]; f0 = c['f0']; vo = (f0 > 0).float()[None]; V.append(voc(inputs(c['mel'].float()[None], fill(f0)[None], vo))[0].numpy())
            h, _ = net.encode(c['symbols'][None], c['tones'][None]); ix, pl = a.expand(c['frames']); m, _, _ = net.decode(h, ix[None], pl[None])
            M.append(voc(inputs(m, fill(f0)[None], vo))[0].numpy())
    show('vocoder on teacher mel', V); show('bi1 mel, teacher pitch and timing', M)
    for t in ('bi1-zh', 'v1breath-zh', 'bi1-en', 'teacher-en'): show(t, [load(p) for p in sorted(Path(f'runs/bench/{t}').glob('*.wav'))])
