"""Learn rules from people (CPP) and from mili-yomi-zh on real sentences. Prints accuracy for several sizes."""
import sys, re, pickle, random; sys.path.insert(0, 'runs/bench/run')
from collections import Counter, defaultdict
import lexicon as L, words
from poly import rows, run_at
usual, phrases, _, *_ = L.load(); H = set(L.HANZI)
def read(run):
    out, i = [], 0
    while i < len(run):
        n = next(n for n in range(min(L.LONGEST, len(run) - i), 0, -1) if n == 1 or run[i:i + n] in phrases); out += [(s, n > 1) for s in (phrases[run[i:i + n]] if n > 1 else [usual[run[i]]])]; i += n
    return out
clean = lambda r: ''.join(x if x in H else '某' for x in r)
cases, held = defaultdict(list), []
for t, i, y in rows('train'):
    if t[i] in H: r, j = run_at(t, i); r = clean(r); cases[t[i]].append((r, j, y, 1.0))
rng = random.Random(4)
for line in open('runs/cpp/labels.tsv'):
    kind, t, marks = line.rstrip('\n').split('\t'); hold = kind == 'talk' and rng.random() < .05
    for m in marks.split():
        i, y = m.split(':'); i = int(i)
        if t[i] not in H or t[i] in '一不': continue
        r, j = run_at(t, i); r = clean(r)
        if hold: held.append((r, j, y))
        else: cases[t[i]].append((r, j, y, 1.0 if kind == 'talk' else .3))
def learn(floor):
    rules = {}
    for c, q in cases.items():
        if len(q) > 8000: q = random.Random(1).sample(q, 8000)
        base = [read(r)[j] for r, j, *_ in q]; q = [(x, b) for x, b in zip(q, base) if not b[1]]  # Whole words win.
        if not q: continue
        want, w, now = [x[2] for x, _ in q], [x[3] for x, _ in q], [b[0] for _, b in q]
        T = Counter()
        for y, a in zip(want, w): T[y] += a
        common = T.most_common(1)[0][0]; chosen = []
        if T[common] > sum(a for y, b, a in zip(want, now, w) if y == b) + floor: chosen, now = [('', common)], [common] * len(q)
        places = defaultdict(list); feats = [L.contexts(x[0], x[1]) for x, _ in q]
        for k, f in enumerate(feats):
            for g in f: places[g].append(k)
        places = {g: ks for g, ks in places.items() if len(ks) > 1}
        def rate(g):
            ks = places[g]; n = Counter()
            for k in ks: n[want[k]] += w[k]
            y, hit = max(n.items(), key=lambda p: (p[1], p[0])); gain = hit - sum(w[k] for k in ks if now[k] == want[k])
            return (gain - .5 * (sum(n.values()) - hit), gain, y)
        score = {g: rate(g) for g in places if any(now[k] != want[k] for k in places[g])}
        while score and len(chosen) < 80:
            g = max(score, key=lambda g: (score[g][0], g)); s, gain, y = score[g]
            if s <= 0 or gain < floor: break
            chosen.append((g, y)); touched = {k for k in places[g] if now[k] != y}
            for k in touched: now[k] = y
            for h in {h for k in touched for h in feats[k] if h in places}: score[h] = rate(h)
        if chosen: rules[c] = chosen
    return rules
def reader(rules):
    def go(run):
        out = read(run)
        for i, c in enumerate(run):
            if c in rules and not out[i][1]:
                f = L.contexts(run, i)
                for g, y in rules[c]:
                    if not g or g in f: out[i] = (y, False)
        return L.change(run, [s for s, _ in out])
    return go
if __name__ == '__main__':
    te = [(clean(r), j, y) for t, i, y in rows('test') for r, j in [run_at(t, i)]]
    old = lambda r: L.chinese(r)
    acc = lambda f, q: sum(f(r)[j] == y for r, j, y in q) / len(q)
    print('now', f'CPP test {acc(old, te):.2%}  everyday talk, agrees with mili {acc(old, held):.2%} of {len(held)}')
    for floor in (12, 6, 4, 3, 2):
        R = learn(floor); f = reader(R); size = len(L.squeeze('\n'.join(c + ' '.join(map('='.join, r)) for c, r in R.items()).encode('gb2312')))
        print(f'floor {floor}: {sum(map(len, R.values()))} rules {size} bytes  CPP {acc(f, te):.2%}  talk {acc(f, held):.2%}', end='  ', flush=True); words.test(lambda w: ' '.join(f(w)), 'words'); pickle.dump(R, open(f'/tmp/rules{floor}.pkl', 'wb'))
