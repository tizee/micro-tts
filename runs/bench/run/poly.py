"""Polyphone test on CPP (kakaobrain/g2pM, Apache-2.0). One marked character per sentence."""
import re, sys, lzma
from collections import Counter, defaultdict
from pathlib import Path
import lexicon as L
D = Path('runs/cpp'); M = '\u2581'
def rows(split):
    out = []
    for s, y in zip((D / f'{split}.sent').read_text().splitlines(), (D / f'{split}.lb').read_text().splitlines()):
        i = s.index(M); t = s[:i] + s[i + 1] + s[i + 3:]; assert s[i + 2] == M; out.append((t, i, y.replace('u:', 'v').replace('ü', 'v')))
    return out
def run_at(t, i):
    a = i
    while a and '\u4e00' <= t[a - 1] <= '\u9fff': a -= 1
    b = i + 1
    while b < len(t) and '\u4e00' <= t[b] <= '\u9fff': b += 1
    return t[a:b], i - a
if __name__ == '__main__':
    from pypinyin import lazy_pinyin, Style
    import frontend
    te = rows('test'); usual = L.load()[0]; ok = Counter(); miss = Counter(); skip = 0; tone = Counter()
    for t, i, y in te:
        r, j = run_at(t, i); c = t[i]
        p = lazy_pinyin(r, style=Style.TONE3, neutral_tone_with_five=True)[j]
        safe = ''.join(q if q in usual else '的' for q in r); q = L.chinese(safe)[j]
        ok['usual'] += usual.get(c) == y; ok['pypinyin'] += p == y; ok['ours'] += q == y; ok['ours, tone ignored'] += q[:-1] == y[:-1]
        if q != y: miss[c, q, y] += 1
    print(len(te), {k: f'{v / len(te):.2%}' for k, v in ok.items()}); print('most missed', miss.most_common(40)); print('label odd', [y for _, _, y in te if not re.fullmatch('[a-z]+[1-5]', y)][:5])
