"""Full check of one text model. evaluate.py MODULE MODEL.npz TAG  (MODULE: acoustic or acoustic_old)"""
import sys; sys.path.insert(0, 'runs/bench/run')
import importlib, re, numpy as np, soundfile as sf, torch
from pathlib import Path
import vocoder
from vocoder import fill, inputs
a = importlib.import_module(sys.argv[1]); model, tag = Path(sys.argv[2]), sys.argv[3]
exec(Path('runs/bench/run/chain.py').read_text().split("print(f'{\"\":36s}'")[0].replace('import acoustic as a, vocoder', '').replace("Path('runs/acoustic/bi1/tomorin-text.npz')", 'model'))
print(f'{tag:34s}' + ''.join(f'{q:>10s}' for q in 'HNR<1k 1-2k 2-3.5k 3.5-6k unvoiced% unv.level range lost% false%'.split()))
def save(folder, name, text, x):
    o = Path(f'runs/bench/{tag}-{folder}'); o.mkdir(exist_ok=True); sf.write(o / f'{name}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000); (o / f'{name}.txt').write_text(text)
with torch.inference_mode():
    for g, q in (('zh', C[:20]), ('en', C[20:40]), ('mix', C[40:])):
        te, mt, fu, k = [], [], [], []
        for c in q:
            te.append(stats(load(f"runs/corpus-bi/target/{c['name']}.wav")))
            h, _ = net.encode(c['symbols'][None], c['tones'][None]); ix, pl = a.expand(c['frames']); m, p, w = net.decode(h, ix[None], pl[None]); hz = 300 * torch.exp(p[0] / 4) * (w[0] > 0)
            mt.append(stats(voc(inputs(m, fill(hz)[None], (hz > 0).float()[None]))[0].numpy())); t, v = c['f0'].numpy() > 0, hz.numpy() > 0; k.append((100 * (t & ~v).sum() / t.sum(), 100 * (~t & v).sum() / (~t).sum()))
            x = a.synthesize(T[c['name']], net, voc).numpy(); fu.append(stats(x)); save(g, c['name'], T[c['name']], x)
        for n, r, e in (('teacher', te, []), ('model, teacher timing', mt, np.mean(k, 0)), ('full model', fu, [])): print(f'{g} {n:30s} ' + ''.join(f'{z:10.1f}' for z in [*np.nanmean(r, 0), *e]), flush=True)
    for i, t in enumerate(re.search(r"S='''(.*?)'''", Path('runs/bench/run/start_old.py').read_text(), re.S)[1].split()): save('short', f'{i:02d}', t, a.synthesize(t, net, voc).numpy())
