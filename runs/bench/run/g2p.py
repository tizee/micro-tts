"""How small can English spelling-to-sound get? A tiny conv net plus stored exceptions. g2p.py WIDTH BLOCKS MINUTES"""
import bz2, io, lzma, math, random, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from vocoder import Block
W, N, MIN = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); OUT = Path('runs/en/g2p'); OUT.mkdir(exist_ok=True)
D = defaultdict(list)
for line in open('runs/en/cmudict.dict'):
    w, p = line.split(' #')[0].split(' ', 1); w = re.sub(r'\(\d\)$', '', w)
    if re.fullmatch("[a-z']+", w): D[w].append(tuple(p.split()))
words = sorted(D); freq = Counter()
with bz2.open('runs/en/eng_sentences.tsv.bz2', 'rt') as f:
    for line in f: freq.update(re.findall(r"[a-z']+", line.split('\t')[2].lower()))
# Align letters to 0-2 phones (X makes K S) with hard EM.
bare = lambda p: tuple(re.sub(r'\d', '', x) for x in p)
def align(w, p, cost):
    n, m = len(w), len(p); best = [[1e9] * (m + 1) for _ in range(n + 1)]; back = {}; best[0][0] = 0
    for i in range(n):
        for j in range(m + 1):
            if best[i][j] < 1e8:
                for k in range(min(3, m - j) + 1):
                    c = best[i][j] + cost(w[i], p[j:j + k])
                    if c < best[i + 1][j + k]: best[i + 1][j + k] = c; back[i + 1, j + k] = k
    if best[n][m] > 1e8: return None
    out, j = [], m
    for i in range(n, 0, -1): k = back[i, j]; out.append(p[j - k:j]); j -= k
    return out[::-1]
cache = OUT / 'align.pt'
if cache.exists(): A = torch.load(cache, weights_only=False)
else:
    C = Counter(); start = lambda l, q: 1 + (len(q) != 1) + 3 * (len(q) > 1) + 6 * (len(q) > 2) - 2 * (len(q) == 1 and q[0][0].lower() == l)
    cost = start
    for it in range(6):
        C = Counter(); T = Counter()
        for w in words[::(4 if it < 5 else 1)]:
            p = bare(D[w][0]); a = align(w, p, cost)
            if a:
                for l, q in zip(w, a): C[l, q] += 1; T[l] += 1
        cost = lambda l, q, C=C, T=T: -math.log((C[l, q] + 1e-3) / (T[l] + 1)) + .5 * (len(q) > 1)
    A = {}
    for w in words:
        p = D[w][0]; a = align(w, bare(p), cost)
        if a: 
            j = 0; r = []
            for q in a: r.append(p[j:j + len(q)]); j += len(q)
            A[w] = r
    torch.save(A, cache)
chunk = Counter(q for a in A.values() for q in a); V = [q for q, c in chunk.items() if c >= 15]; I = {q: i for i, q in enumerate(V)}
good = [w for w in words if w in A and all(q in I for q in A[w]) and len(w) < 24]; rng = random.Random(0); rng.shuffle(good); test, train = good[:3000], good[3000:]
print(len(words), 'words', len(V), 'chunks', len(good), 'usable', flush=True)
L = {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz'")}
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.e = nn.Embedding(28, W); s.b = nn.Sequential(*[Block(W) for _ in range(N)]); s.n = nn.LayerNorm(W); s.h = nn.Linear(W, len(V))
    def forward(s, x): return s.h(s.n(s.b(s.e(x).transpose(1, 2)).transpose(1, 2)))
def pack(q): 
    n = 24; x = torch.zeros(len(q), n, dtype=torch.long); y = torch.full((len(q), n), -1)
    for i, w in enumerate(q):
        for j, c in enumerate(w): x[i, j] = L[c]; 
        if w in A and all(z in I for z in A[w]):
            for j, z in enumerate(A[w]): y[i, j] = I[z]
    return x, y
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; torch.manual_seed(0); net = Net().to(dev); X, Y = (t.to(dev) for t in pack(train))
weight = torch.tensor([1 + math.log1p(freq[w]) for w in train], dtype=torch.float)
opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.01); t0 = time.time(); step = 0
while (pr := (time.time() - t0) / (MIN * 60)) < 1:
    opt.param_groups[0]['lr'] = 3e-3 * (.02 + .98 * (1 - pr)) * min(1, (step + 1) / 200)
    i = torch.multinomial(weight, 1024, replacement=True).to(dev); loss = F.cross_entropy(net(X[i]).transpose(1, 2), Y[i], ignore_index=-1)
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); step += 1
net = net.cpu().eval(); buf = {}
with torch.no_grad():  # INT8 per row, like the other models.
    for k, p in net.named_parameters():
        if p.ndim > 1:
            s = p.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127; q = (p / s).round(); p.copy_(q * s); buf[k] = q.numpy().astype('int8'); buf[k + '.s'] = s.numpy().astype('float16')
        else: buf[k] = p.numpy().astype('float16')
order = sorted(buf, key=lambda k: buf[k].dtype.str); size = len(lzma.compress(b''.join(buf[k].tobytes() for k in order), format=lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'preset': 9}])); torch.save((net.state_dict(), V), OUT / f'{W}x{N}.pt')
@torch.no_grad()
def say(q):
    out = []
    for i in range(0, len(q), 2048):
        x, _ = pack(q[i:i + 2048]); z = net(x).argmax(-1)
        out += [tuple(ph for j in range(len(w)) for ph in V[z[k, j]]) for k, w in enumerate(q[i:i + 2048])]
    return out
P = say(test); full = np.mean([p in D[w] for w, p in zip(test, P)]); nos = np.mean([bare(p) in map(bare, D[w]) for w, p in zip(test, P)])
print(f'width {W} blocks {N}: {sum(p.numel() for p in net.parameters())} params, {step} steps, {size} bytes; unseen words right {full:.1%}, ignoring stress {nos:.1%}', flush=True)
rank = [w for w, _ in freq.most_common() if w in D and len(w) < 24]; total = sum(freq[w] for w in rank); G = dict(zip(rank, say(rank)))
for top in (3000, 5000, 10000, 20000):
    bad = sorted(w for w in rank[:top] if G[w] not in D[w]); ph = {p: i for i, p in enumerate(sorted({x for w in rank for x in D[w][0]}))}
    full_ph = {p: i for i, p in enumerate(sorted({x for w in rank for x in D[w][0]}))}; plain = sum(len(lzma.compress(z, format=lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'preset': 9}])) for z in ('\n'.join(sorted(rank[:top])).encode(), b''.join(bytes(full_ph[x] for x in D[w][0]) + b'\xff' for w in sorted(rank[:top])))); blob = lzma.compress('\n'.join(bad).encode(), format=lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'preset': 9}]); snd = lzma.compress(b''.join(bytes(ph[x] for x in D[w][0]) + b'\xff' for w in bad), format=lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'preset': 9}])
    left = sum(freq[w] for w in rank[top:] if bare(G[w]) not in map(bare, D[w])); print(f'  exceptions in top {top}: {len(bad)} words, {len(blob) + len(snd)} bytes, total {size + len(blob) + len(snd)} (plain word list {plain}); running-text words still wrong {left / total:.3%}', flush=True)
torch.save((net.state_dict(), V), OUT / f'{W}x{N}.pt')
