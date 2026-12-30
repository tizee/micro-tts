"""Clean a restored folder the same way as the corpus, and copy the texts."""
import sys; sys.path.insert(0, 'runs/bench/run')
import soundfile as sf
from pathlib import Path
from bright import S
from polish import polish, c
T = dict(l.split('\t') for l in Path('runs/ref2/texts.tsv').read_text().splitlines())
a, b, k, db = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); b.mkdir(parents=True, exist_ok=True)
for p in sorted(a.glob('*.wav')): sf.write(b / p.name, polish(*c.load(p, S), k, db), 24000); (b / f'{p.stem}.txt').write_text(T[p.stem])
