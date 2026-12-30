"""Learn short context rules for polyphones from CPP train, choose on dev, report test. Rules sit on top of the lexicon."""
import sys, lzma, math; sys.path.insert(0, 'runs/bench/run')
from collections import Counter, defaultdict
from pathlib import Path
from poly import rows, run_at
import lexicon as L
usual = L.load()[0]
def base(t, i):
    r, j = run_at(t, i); return L.chinese(''.join(q if q in usual else '的' for q in r))[j]
def feats(t, i):
    s = '^^^' + t + '$$$'; i += 3; c = s[i]
    yield (-1, s[i - 1] + '_'); yield (1, '_' + s[i + 1]); yield (0, s[i - 1] + '_' + s[i + 1]); yield (-2, s[i - 2:i] + '_'); yield (2, '_' + s[i + 1:i + 3])
    for d in (2, 3):
        yield (3, '<' + s[i - d]); yield (4, '>' + s[i + d])
tr, dv, te = rows('train'), rows('dev'), rows('test')
zh = lambda q: [(t, i, y, base(t, i)) for t, i, y in q]
tr, dv, te = zh(tr), zh(dv), zh(te)
by = defaultdict(list)
for t, i, y, b in tr: by[t[i]].append((t, i, y, b))
freq = Counter(c for l in open('runs/corpus/tatoeba.tsv', encoding='utf8') for c in l.split('\t')[2])
# Per character: start from the lexicon or from one fixed reading, then add rules that fix the most training errors.
model = {}; cand = []
for c, q in by.items():
    major = Counter(y for *_, y, _ in q).most_common(1)[0][0]; keep = sum(b == y for *_, y, b in q); swap = sum(major == y for *_, y, _ in q)
    F = defaultdict(list)
    for k, (t, i, y, b) in enumerate(q):
        for f in feats(t, i): F[f].append(k)
    cur = [major if swap > keep + 2 else b for *_, b in q]; fix = major if swap > keep + 2 else None; rules = []
    while len(rules) < 60:
        best = (0, None)
        for f, ks in F.items():
            if len(ks) < 2: continue
            y, n = Counter(q[k][2] for k in ks).most_common(1)[0]; gain = n - sum(cur[k] == q[k][2] for k in ks); bad = len(ks) - n
            s = gain - .5 * bad
            if gain >= 2 and s > best[0]: best = (s, f, y, gain)
        if best[1] is None: break
        _, f, y, g = best; rules.append((f, y, g))
        for k in F[f]: cur[k] = y
    model[c] = (fix, rules)
    # 170 chances per character in training; common characters matter more in real text.
    w = math.log1p(freq[c]) + 1
    cand += [(g * w / (len(f[1])), c, n) for n, (f, y, g) in enumerate(rules)]
def predict(t, i, b, keep):
    c = t[i]; 
    if c not in model: return b
    fix, rules = model[c]; out = fix or b; fs = set(feats(t, i))
    for f, y, _ in rules[:keep.get(c, 0)]:
        if f in fs: out = y
    return out
def size(keep):
    A = {c: sorted({y for _, y, _ in r[:keep.get(c, 0)]} | ({f} if f else set())) for c, (f, r) in model.items()}
    text = ''.join(f[1] for c in model for f, _, _ in model[c][1][:keep.get(c, 0)]); marks = bytes(A[c].index(y) for c in model for _, y, _ in model[c][1][:keep.get(c, 0)])
    head = '\n'.join(c + str(keep.get(c, 0)) + ('!' if f else '') + ' '.join(A[c]) for c, (f, r) in model.items() if A[c])
    return sum(len(L.squeeze(x)) for x in (text.replace('$', '末').replace('^', '首').encode('gb2312', 'ignore'), marks, head.encode('gb2312', 'ignore')))
def score(q, keep):
    hit = [predict(t, i, b, keep) == y for t, i, y, b in q]; w = [freq[t[i]] + 1 for t, i, *_ in q]; n = Counter(t[i] for t, i, *_ in q); w = [a / n[t[i]] for a, (t, i, *_) in zip(w, q)]
    return sum(hit) / len(q), sum(h * a for h, a in zip(hit, w)) / sum(w)
b0 = lambda q: sum(b == y for *_, y, b in q) / len(q)
n = Counter(t[i] for t, i, *_ in te); W = sum((freq[t[i]] + 1) / n[t[i]] for t, i, *_ in te)
print('lexicon alone', f'{b0(te):.2%}', 'by everyday frequency', f'{sum((b == y) * (freq[t[i]] + 1) / n[t[i]] for t, i, y, b in te) / W:.2%}')
cand.sort(reverse=True)
for total in (0, 1000, 2000, 3000, 4500, 6500, len(cand)):
    keep = Counter(c for _, c, _ in cand[:total]); d, t = score(dv, keep), score(te, keep); print(f'{min(total, len(cand)):6d} rules {size(keep):6d} bytes  dev {d[0]:.2%}  test {t[0]:.2%}  test by everyday frequency {t[1]:.2%}', flush=True)
