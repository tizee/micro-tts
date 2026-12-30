import re, numpy as np, torch, soundfile as sf
from pathlib import Path
from collections import defaultdict
import acoustic as a, vocoder
C = torch.load(a.DATA, weights_only=True)
lv = lambda m: 10 * np.log10((torch.exp(m.float())**2).sum(0).numpy() + 1e-9)
P = np.array([int(c['frames'][0]) for c in C]); print('lead pause frames, share', {k: round(float((P == k).mean()), 3) for k in range(9)})
for g, s in (('zh', str.isdigit), ('en', lambda x: x == 'e'), ('mix', lambda x: x == 'm')):
    Q = [c for c in C if s(c['name'][0])]; med = []
    for c in Q:
        l = lv(c['mel']); v = np.median(l[c['f0'].numpy() > 0]); med.append(np.r_[l[:20], [np.nan] * 20][:20] - v)
    print(g, 'level by frame from clip start, dB to voiced median', np.round(np.nanmedian(np.array(med), 0)[:16], 0).astype(int))
    q = [int(c['frames'][0]) for c in Q]; print('   pause median', np.median(q), 'zero', np.mean(np.array(q) == 0).round(3))
# Raw teacher files: where does sound begin?
b = []
for c in C[:300]:
    x, r = sf.read(f"runs/corpus2/source/{c['name']}.wav") if c['name'][0].isdigit() and Path(f"runs/corpus2/source/{c['name']}.wav").exists() else (None, 0)
    if x is None: continue
    x = x if x.ndim == 1 else x.mean(1); h = r // 100; e = np.sqrt((x[:len(x) // h * h].reshape(-1, h)**2).mean(1)); b.append(np.flatnonzero(e > .05 * np.percentile(e, 90))[0])
print('raw source: first loud 10 ms frame, percentiles 5/25/50/75/95', np.percentile(b, [5, 25, 50, 75, 95]))
S = re.search(r"S='''(.*?)'''", open('/tmp/start.py').read(), re.S)[1].split(); net = vocoder.load_int8(a.Acoustic(), Path('runs/acoustic/bi1/tomorin-text.npz')).eval()
with torch.inference_mode():
    out = []
    for t in S:
        p = a.phonemes(t); x, l = net.encode(torch.tensor([[a.INDEX[q[0]] for q in p]]), torch.tensor([[q[1] for q in p]])); out.append(torch.expm1(l[0])[:3].round().tolist())
print('predicted pause, initial, final frames', np.median(np.array(out), 0), 'pause range', min(o[0] for o in out), max(o[0] for o in out))
# internal phrase starts
I = [int(f) for c in C for s, f in zip(c['symbols'][1:-1], c['frames'][1:-1]) if int(s) in (1, 2, 3, 4)]; print('inside pauses', len(I), 'median', np.median(I))
