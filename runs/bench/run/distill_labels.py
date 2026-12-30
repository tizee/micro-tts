"""Label real sentences with mili-yomi-zh. Test sentences are left out."""
import sys; sys.path.insert(0, 'runs/bench/run')
import re, random
from pathlib import Path
from mili import ask
from poly import rows
test = {t for t, _, _ in rows('test')} | {l for n in ('zh400', 'hard100') for l in Path(f'runs/seed/{n}.txt').read_text().splitlines()}
S = {}
for l in open('runs/corpus/tatoeba.tsv', encoding='utf8'): S[l.split('\t')[2].strip()] = 'talk'
for k in ('train', 'dev'):
    for t, _, _ in rows(k): S.setdefault(t, 'text')
S = [(t, k) for t, k in S.items() if t not in test and 2 < len(t) < 200 and '\n' not in t]
out = open('runs/cpp/labels.tsv', 'w'); n = 0
for a in range(0, len(S), 4000):
    part = S[a:a + 4000]
    for (t, k), r in zip(part, ask([t for t, _ in part])):
        marks = [f'{i}:{x[0]}' for i, x in enumerate(r) if x and x[1] >= .9]
        if marks: out.write(f'{k}\t{t}\t{" ".join(marks)}\n'); n += len(marks)
print(len(S), 'sentences', n, 'readings')
