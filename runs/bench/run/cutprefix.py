"""Say a hidden lead-in, drop its audio: separates a weak start from a hard-to-guess short sentence."""
import re, numpy as np, soundfile as sf, torch
from pathlib import Path
import acoustic as a, vocoder
S = re.search(r"S='''(.*?)'''", open('/tmp/start.py').read(), re.S)[1].split(); voc = vocoder.load_int8()
def cut(t, n, lead):
    p = a.phonemes(lead + t); k = next(i for i, q in enumerate(p[1:], 1) if q[2] < 0)
    x, l = n.encode(torch.tensor([[a.INDEX[q[0]] for q in p]]), torch.tensor([[q[1] for q in p]]))
    f = torch.maximum(torch.expm1(l[0]).round().long(), torch.tensor([0 if q[2] < 0 else 2 for q in p])); f[k] = f[k].clamp_min(12)
    s = int(f[:k + 1].sum()) - 8
    y = a.synthesize.__wrapped__(lead + t, n, voc) if hasattr(a.synthesize, '__wrapped__') else a.synthesize(lead + t, n, voc)
    real = torch.expm1(l[0]).round().long(); real = torch.maximum(real, torch.tensor([0 if q[2] < 0 else 2 for q in p])); s = max(0, int(real[:k + 1].sum()) - 8)
    return y.numpy()[s * 240:]
with torch.inference_mode():
    for tag, m in (('v1', 'runs/acoustic/tomorin-text.npz'), ('bi1', 'runs/acoustic/bi1/tomorin-text.npz')):
        n = vocoder.load_int8(a.Acoustic(), Path(m)).eval()
        for name, lead in (('cut', '他说，'),):
            o = Path(f'runs/bench/{tag}-{name}'); o.mkdir(exist_ok=True)
            for i, t in enumerate(S):
                x = cut(t, n, lead); sf.write(o / f'{i:02d}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000); (o / f'{i:02d}.txt').write_text(t)
