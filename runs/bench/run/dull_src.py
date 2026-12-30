"""Where does the dull sound come from: the reference, the fine-tuning, or her real speech?"""
import numpy as np, soundfile as sf
from pathlib import Path
from scipy.signal import resample_poly
from dull4 import bands
def load(p):
    y, r = sf.read(p, always_2d=True); y = y.mean(1); g = np.gcd(24000, r); return resample_poly(y, 24000 // g, r // g) if r != 24000 else y
def row(n, ps): ps = list(ps); print(f'{n:28}', bands([load(p) for p in ps]), len(ps), flush=True)
for d in ('0000', '0020', '0050'): row(f'n416, LoRA step {int(d)}', sorted(Path('runs/lora/clean', d).glob('*.wav')))
for r in ('n416', 'n137', 'n064', 'n305'):
    row(f'reference {r}', [f'runs/ref4/refs/{r}.wav']); row(f'  teacher with {r}', sorted(Path('runs/ref4/clean', r).glob('*.wav')))
row('old teacher (a727/ref727)', sorted(Path('runs/corpus-bi/target').glob('*.wav'))[-60:])
row('new teacher', sorted(Path('runs/corpus4/target').glob('*.wav'))[-60:])
row('real speech, LoRA clips', sorted(Path('runs/lora/wav').glob('*.wav')))
