"""Write how the dictionary reads many sentences, to compare two versions. readings.py OUT"""
import sys, lexicon, re
from pathlib import Path
T = [l.split('\t')[1] for l in open('runs/cpp/labels.tsv')][::4] + [l for f in ('zh400', 'hard100') for l in Path(f'runs/seed/{f}.txt').read_text().splitlines()]
out = []
for t in T:
    for run in re.findall('[\u4e00-\u9fff]+', t):
        try: out.append(run + ' ' + ' '.join(lexicon.chinese(run)))
        except ValueError: out.append(run + ' ERROR')
Path(sys.argv[1]).write_text('\n'.join(out)); print(len(out), 'runs', sum(o.endswith('ERROR') for o in out), 'errors')
