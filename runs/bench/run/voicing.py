"""Inference-only fixes for a breathy model: voicing threshold and unvoiced level. Compared with the teacher."""
import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, torch
from pathlib import Path
import acoustic as a, vocoder
from vocoder import fill, inputs
import importlib.util
src = Path('runs/bench/run/chain.py').read_text().split("print(f'{\"\":36s}'")[0]; exec(src)
def say(c, thr, cut, noise):
    h, l = net.encode(c['symbols'][None], c['tones'][None]); ix, pl = a.expand(c['frames']); m, p, w = net.decode(h, ix[None], pl[None])
    hz = 300 * torch.exp(p[0] / 4) * (w[0] > thr); un = hz <= 0
    m = m + (noise * torch.randn(m.shape, generator=torch.Generator().manual_seed(0)) - cut / 8.686) * un
    return voc(inputs(m, fill(hz)[None], (hz > 0).float()[None]))[0].numpy(), (hz > 0).numpy()
print(f'{"":30s}' + ''.join(f'{q:>10s}' for q in 'HNR<1k 1-2k 2-3.5k 3.5-6k unvoiced% unv.level range lost% false%'.split()))
for g, q in (('zh', C[:20]), ('en', C[20:40]), ('mix', C[40:])):
    print(f'{g} teacher{"":20s}' + ''.join(f'{z:10.1f}' for z in np.mean([stats(load(f"runs/corpus-bi/target/{c['name']}.wav")) for c in q], 0)))
    for thr, cut, noise in ((0, 0, .3), (0, 0, 0), (-1, 0, .3), (-2, 0, .3), (-1, 1.5, .3), (-1, 3, .3), (-2, 2.5, .3)):
        r, k = [], []
        with torch.inference_mode():
            for c in q:
                x, v = say(c, thr, cut, noise); r.append(stats(x)); t = c['f0'].numpy() > 0; k.append((100 * (t & ~v).sum() / t.sum(), 100 * (~t & v).sum() / (~t).sum()))
        print(f'{g} thr {thr:4.1f} cut {cut:3.1f} noise {noise:3.1f}    ' + ''.join(f'{z:10.1f}' for z in [*np.nanmean(r, 0), *np.mean(k, 0)]), flush=True)
