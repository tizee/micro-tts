"""Add a corpus to the training data of joint.py. The last 60 clips stay the same, so results can be compared.

CORPUS_ROOT=runs/corpus-hard PYTHONPATH=training:runs/bench/run .venv/bin/python runs/bench/run/hard_data.py runs/vocoder/match/data.pt runs/joint/hard.pt
"""
import os
import sys
from pathlib import Path

import torch

import acoustic
import match

S, (OLD, NEW) = acoustic.ROOT, sys.argv[1:]
(S / 'target').mkdir(exist_ok=True)
for link in (S / 'target').glob('*.wav'):
    link.unlink()
kept = []
for take in 'abc':
    for name in (S / take / 'kept.txt').read_text().split():
        if name not in kept:
            os.symlink((S / take / 'target' / f'{name}.wav').resolve(), S / 'target' / f'{name}.wav')
            kept.append(name)
(S / 'kept.txt').write_text('\n'.join(kept) + '\n')
acoustic.OUT, acoustic.DATA = S, S / 'data.pt'  # Keep runs/acoustic/data.pt as it is.
acoustic.prepare()
new = match.attach(torch.load(S / 'data.pt', weights_only=True), S / 'target')
frames = torch.cat([c['frames'][c['symbols'] > 4] for c in new])
print(f'{len(new)} new clips, {len(frames)} phones, zero {int((frames == 0).sum())}, over 0.6 s {int((frames > 60).sum())}')
assert (frames > 60).float().mean() < 0.002
data = torch.load(OLD, weights_only=True)
old, held = data['clips'], acoustic.HELD_OUT
for c in new:
    c['name'] = f"{S.name}/{c['name']}"  # Every corpus counts its texts from zero.
assert not {c['name'] for c in old} & {c['name'] for c in new}
data['clips'] = old[:-held] + new + old[-held:]
torch.save(data, NEW)
print(f"{len(data['clips'])} clips, {Path(NEW).stat().st_size} bytes")
