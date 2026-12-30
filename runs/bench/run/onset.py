"""Does clean.py weaken consonants at the start of a phrase?"""
import sys, numpy as np, torch
from collections import defaultdict
from pathlib import Path
import acoustic as a, clean as c
from vocoder import pitch_session
S = pitch_session()
C = {x['name']: x for x in torch.load(a.DATA, weights_only=True)}
names = [n for n in (Path('runs/corpus2/kept.txt').read_text().split()) if n in C][::4]
V = set('p t k f h x q ch sh c s'.split())
hit = tot = 0; cut = defaultdict(list); G = defaultdict(list)
for n in names:
    src = Path(f'runs/corpus2/source/{n}.wav')
    if not src.exists(): continue
    x, f0 = c.load(src, S); lv = c.frame_levels(x, len(f0)) / np.sqrt(np.mean(x**2)); v = f0 > 0
    first = int(np.flatnonzero(v)[0]); sym = a.SYMBOLS[int(C[n]['symbols'][1])]
    tot += sym in V
    # A stretch that runs right into a voiced frame is a consonant, not an inhale.
    B = [(s, e) for s, e in c.breaths(f0, lv)]
    k = [(s, e) for s, e in B if s <= first and e >= first - 3 and e > s]
    if sym in V: G['start of ' + ('cut' if k else 'uncut')].append(max(lv[max(0, first - 12):first], default=0)); cut[sym].append(bool(k))
    near = sum(v[e:e + 4].any() for s, e in B); G['stretches'].append(len(B)); G['touching voice'].append(near)
print('clips', len(names), 'start with an unvoiced consonant', tot, 'weakened', sum(map(sum, cut.values())))
print({k: f'{sum(q)}/{len(q)}' for k, q in cut.items()})
print('breath stretches', sum(G['stretches']), 'that run into voice', sum(G['touching voice']))
# Training mel: level of the first consonant against the same consonant inside a sentence.
E = defaultdict(lambda: ([], [])); D = defaultdict(lambda: ([], []))
for x in C.values():
    st = np.r_[0, np.cumsum(x['frames'].numpy())]; m = torch.exp(x['mel'].float()).numpy()
    for i, s in enumerate(x['symbols'].tolist()):
        q = a.SYMBOLS[s]
        if q in a.INITIALS and st[i + 1] > st[i]:
            E[q][i == 1].append(20 * np.log10(np.sqrt((m[:, st[i]:st[i + 1]]**2).sum(0)).max() + 1e-6)); D[q][i == 1].append(st[i + 1] - st[i])
print('consonant: n at start, level at start minus inside (dB), frames start/inside')
for q in a.INITIALS:
    i, s = E[q]; print(f'{q:3s} {len(s):4d} {np.median(s) - np.median(i):6.1f}  {np.median(D[q][1]):.0f}/{np.median(D[q][0]):.0f}')
