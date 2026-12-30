"""Where does round four lose clarity? Teacher -> vocoder copy -> model mel with teacher timing -> full model."""
import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, soundfile as sf, torch, acoustic as a, vocoder
from pathlib import Path
from vocoder import fill, inputs
T = dict(l.split('\t') for l in Path('runs/corpus4/texts.tsv').read_text().splitlines()); voc = vocoder.load_int8()
net = vocoder.load_int8(a.Acoustic(), Path('runs/acoustic/round4/tomorin-text.bin')).eval()
def save(d, n, x):
    o = Path(f'runs/judge4/{d}'); o.mkdir(exist_ok=True); sf.write(o / f'{n}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000); (o / f'{n}.txt').write_text(T[n])
with torch.inference_mode():
    for c in torch.load(a.DATA, weights_only=True)[-60:]:
        n, f0 = c['name'], c['f0']; y = sf.read(f'runs/corpus4/target/{n}.wav')[0]; save('c0-teacher', n, y)
        save('c1-vocoder', n, voc(inputs(c['mel'].float()[None], fill(f0)[None], (f0 > 0).float()[None]))[0].numpy())
        h, _ = net.encode(c['symbols'][None], c['tones'][None]); ix, pl = a.expand(c['frames']); m, p, w = net.decode(h, ix[None], pl[None]); hz = 300 * torch.exp(p[0] / 4) * (w[0] > 0)
        m = m + .3 * torch.randn(m.shape, generator=torch.Generator().manual_seed(0)) * (hz <= 0)
        save('c2-timing', n, voc(inputs(m, fill(hz)[None], (hz > 0).float()[None]))[0].numpy()); save('c3-full', n, a.synthesize(T[n], net, voc).numpy())
