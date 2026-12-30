import re, numpy as np, soundfile as sf, torch
from pathlib import Path
from collections import Counter
import acoustic as a, vocoder
S = re.search(r"S='''(.*?)'''", open('/tmp/start.py').read(), re.S)[1].split()
C = torch.load(a.DATA, weights_only=True); voc = vocoder.load_int8()
v1, bi = vocoder.load_int8(a.Acoustic(), Path('runs/acoustic/tomorin-text.npz')).eval(), vocoder.load_int8(a.Acoustic(), Path('runs/acoustic/bi1/tomorin-text.npz')).eval()
fl = a.Acoustic(); fl.load_state_dict(torch.load('runs/acoustic/bi1/float.pt', map_location='cpu', weights_only=True)); fl.eval()
with torch.inference_mode():
    for tag, n in (('v1', v1), ('bi1 int8', bi), ('bi1 float', fl)):
        for g, sel in (('zh', C[-60:-40]), ('en', C[-40:-20]), ('mix', C[-20:])):
            if tag == 'v1' and g != 'zh': continue
            L = [a.losses(n, a.collate([c], 'cpu'))[1] for c in sel]
            print(f'{tag:9s} {g:3s}', {k: round(float(np.mean([float(l[k]) for l in L])), 3) for k in L[0]})
    for tag, n in (('v1', v1), ('bi1', bi), ('bi1f', fl)):
        o = Path(f'runs/bench/{tag}-prefixed'); o.mkdir(exist_ok=True)
        for i, t in enumerate(S):
            t = '他说，' + t if tag != 'bi1f' else t
            x = a.synthesize(t, n, voc).numpy(); sf.write(o / f'{i:02d}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000); (o / f'{i:02d}.txt').write_text(t)
