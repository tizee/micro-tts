"""Paired sign test, round three against round four."""
import re
from pathlib import Path
from math import comb
def bad(f): return {m[1]: int(m[2]) for l in Path(f).read_text().splitlines() if (m := re.match(r'\s+(\d+) (\d+)/', l))}
for n, a, b in [(x, f'runs/seed/round3-{x}.log', f'runs/seed/round4-{x}.log') for x in ('zh400', 'en200', 'hard100')] + [(x, f'runs/judge4/round3-{x}.log', f'runs/judge4/round4-{x}.log') for x in ('mix', 'words', 'short')]:
    a, b = bad(a), bad(b); x, y = len(set(a) - set(b)), len(set(b) - set(a)); k = x + y
    p = min(1, 2 * sum(comb(k, i) for i in range(min(x, y) + 1)) / 2**k) if k else 1
    print(f'{n:8s} only round3 wrong {x}, only round4 wrong {y}, both {len(set(a) & set(b))}, sign test p={p:.3f}')
