"""Words an assistant says, each with one right reading. Split in two by a fixed coin: A may be fixed, B only measures."""
import sys, random
from pathlib import Path
W = [x.split(' ', 1) for l in Path('runs/bench/run/polywords.txt').read_text().splitlines() for x in l.split('|')]
order = list(range(len(W))); random.Random(9).shuffle(order); A = {i for i in order[:len(W) // 2]}
loose = lambda s: s.replace('fen4', 'fen5').replace('bu5', 'bu4').replace('ge4', 'ge5').replace('xi1', 'xi5').replace('mu2 ban3', 'mo2 ban3')
def test(read, name, show=()):
    r = {}
    for part in 'AB':
        q = [W[i] for i in range(len(W)) if (i in A) == (part == 'A')]; bad = [(w, read(w), s) for w, s in q if loose(read(w)) != loose(s)]; r[part] = f'{len(q) - len(bad)}/{len(q)}'
        if part in show: print(part, bad)
    print(name, r)
if __name__ == '__main__':
    import lexicon as L, frontend
    from pypinyin import lazy_pinyin, Style
    p = lambda w: ' '.join(L.change(w, lazy_pinyin(w, style=Style.TONE3, neutral_tone_with_five=True)))
    test(p, 'pypinyin, in use now'); test(lambda w: ' '.join(L.chinese(w)), 'new lexicon', sys.argv[1:])
