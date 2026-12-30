"""Paired audio measures: teacher, vocoder copy, model with teacher timing and pitch, full model."""
import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, torch
from pathlib import Path
from scipy import signal
import acoustic as a, vocoder
from vocoder import fill, inputs
from bright import load, hnr, f0_of, RATE, HOP
C = torch.load(a.DATA, weights_only=True)[-60:]; T = dict(l.split('\t') for l in Path('runs/corpus-bi/texts.tsv').read_text().splitlines())
voc = vocoder.load_int8(); net = vocoder.load_int8(a.Acoustic(), Path('runs/acoustic/bi1/tomorin-text.npz')).eval()
SOS = {k: signal.butter(4, k, 'band', fs=RATE, output='sos') for k in ((150, 1000), (1000, 2000), (2000, 3500), (3500, 6000))}
def stats(x):
    x = np.asarray(x, 'float64'); x = x / np.sqrt((x**2).mean()); f = f0_of(x); n = min(len(f), len(x) // HOP - 3); lv = np.array([np.sqrt((x[max(0, i * HOP - 240):i * HOP + 240]**2).mean()) for i in range(n)]); f = f[:n]
    v = np.flatnonzero((f > 0) & (lv > .3 * np.median(lv[f > 0]))); v = v[v > 4]; act = lv > .05; un = act & (f == 0)
    return [*(hnr(signal.sosfiltfilt(s, x), f, v[::2]) for s in SOS.values()), 100 * un.sum() / act.sum(), 20 * np.log10(np.sqrt((lv[un]**2).mean()) / np.sqrt((lv[f > 0]**2).mean())), 20 * np.log10(np.percentile(lv[f > 0], 90) / np.percentile(lv[f > 0], 20))]
print(f'{"":36s}' + ''.join(f'{q:>10s}' for q in 'HNR<1k 1-2k 2-3.5k 3.5-6k unvoiced% unv.level range'.split()))
for g, q in (('zh', C[:20]), ('en', C[20:40])):
    R = {k: [] for k in ('teacher', 'vocoder copy', 'model mel, teacher pitch', 'model mel+pitch, teacher timing', 'full model')}
    with torch.inference_mode():
        for c in q:
            f0 = c['f0']; vo = (f0 > 0).float()[None]; R['teacher'].append(stats(load(f"runs/corpus-bi/target/{c['name']}.wav"))); R['vocoder copy'].append(stats(voc(inputs(c['mel'].float()[None], fill(f0)[None], vo))[0].numpy()))
            h, _ = net.encode(c['symbols'][None], c['tones'][None]); ix, pl = a.expand(c['frames']); m, p, w = net.decode(h, ix[None], pl[None]); R['model mel, teacher pitch'].append(stats(voc(inputs(m, fill(f0)[None], vo))[0].numpy()))
            hz = 300 * torch.exp(p[0] / 4) * (w[0] > 0); R['model mel+pitch, teacher timing'].append(stats(voc(inputs(m, fill(hz)[None], (hz > 0).float()[None]))[0].numpy())); R['full model'].append(stats(a.synthesize(T[c['name']], net, voc).numpy()))
    for k, r in R.items(): print(f'{g} {k:33s}' + ''.join(f'{z:10.1f}' for z in np.nanmean(r, 0)), flush=True)
