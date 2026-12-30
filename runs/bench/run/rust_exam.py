"""Say the public test sentences with the Rust program, one process each. rust_exam.py TAG"""
import subprocess, sys
from pathlib import Path
for name in ('zh400', 'en200'):
    o = Path(f'runs/seed/{sys.argv[1]}-{name}'); o.mkdir(exist_ok=True)
    for i, t in enumerate(Path(f'runs/seed/{name}.txt').read_text().splitlines()):
        p = subprocess.run(['runtime/target/release/tomorin', 'say', t, o / f'{i:03d}.wav'], capture_output=True, text=True)
        if p.returncode: print(f'NOT READ {name} {i:03d}: {p.stderr.strip()}'); continue
        (o / f'{i:03d}.txt').write_text(t)
