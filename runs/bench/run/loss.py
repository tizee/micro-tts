"""What does the text model lose against its own teacher? Same held-out sentences, teacher timing, frame by frame."""
import sys; sys.path.insert(0, 'runs/bench/run')
import numpy as np, torch
from pathlib import Path
import acoustic as a, vocoder
from vocoder import fill, inputs
C = torch.load(a.DATA, weights_only=True)[-60:]
nets = {}
for tag, p in (('v1', 'runs/acoustic/tomorin-text.npz'), ('bi1', 'runs/acoustic/bi1/tomorin-text.npz')): nets[tag] = vocoder.load_int8(a.Acoustic(), Path(p)).eval()
dct = np.cos(np.pi * np.arange(80)[:, None] * (np.arange(80)[None] + .5) / 80) * np.sqrt(2 / 80)
Q = {'tilt 1-2': (1, 3), 'formants 3-12': (3, 13), 'fine 13-30': (13, 31), 'finest 31+': (31, 80)}
def table(tag, group):
    rows = {}
    def put(k, v): rows.setdefault(k, []).append(v)
    for c in group:
        real = c['mel'].float().numpy(); f = c['f0'].numpy(); v = f > 0
        with torch.inference_mode():
            h, l = nets[tag].encode(c['symbols'][None], c['tones'][None]); ix, pl = a.expand(c['frames']); m, p, vo = nets[tag].decode(h, ix[None], pl[None])
        m, vo = m[0].numpy(), vo[0].numpy() > 0; ok = v[:len(vo)]
        put('teacher voiced, model unvoiced %', 100 * (ok & ~vo).sum() / ok.sum()); put('teacher unvoiced, model voiced %', 100 * (~ok & vo).sum() / max(1, (~ok).sum()))
        A, B = dct @ real, dct @ m
        for k, (i, j) in Q.items():
            put(f'voiced {k}: detail kept %', 100 * np.sqrt((B[i:j][:, ok]**2).mean() / (A[i:j][:, ok]**2).mean()))
            put(f'voiced {k}: correlation', np.corrcoef(A[i:j][:, ok].ravel(), B[i:j][:, ok].ravel())[0, 1])
        d = 8.686 * (m - real)
        for n, (i, j) in {'mel 0-19 low': (0, 20), 'mel 20-39': (20, 40), 'mel 40-59': (40, 60), 'mel 60-79 high': (60, 80)}.items():
            put(f'level error voiced {n} dB', d[i:j][:, ok].mean()); put(f'level error unvoiced {n} dB', d[i:j][:, ~ok & (real.mean(0) > -8)].mean())
        s = lambda q: np.abs(np.diff(q[:, ok], axis=1)).mean(); put('movement between frames kept %', 100 * s(m) / s(real))
    return {k: np.nanmean(v) for k, v in rows.items()}
G = {'zh': C[:20], 'en': C[20:40], 'mix': C[40:]}
R = {(t, g): table(t, G[g]) for t, g in (('v1', 'zh'), ('bi1', 'zh'), ('bi1', 'en'), ('bi1', 'mix'))}
print(f'{"":44s}' + ''.join(f'{t + " " + g:>10s}' for t, g in R))
for k in next(iter(R.values())): print(f'{k:44s}' + ''.join(f'{r[k]:10.2f}' for r in R.values()))
