#!/bin/bash
# Relabel the same corpus with the new dictionary, then train 100 minutes.
set -eo pipefail
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch
CORPUS_ROOT=runs/corpus-bi3 caffeinate -i .venv/bin/python -W ignore training/acoustic.py prepare > runs/corpus-bi3/prepare3.log 2>&1 || { tail -5 runs/corpus-bi3/prepare3.log; exit 1; }
tail -1 runs/corpus-bi3/prepare3.log
.venv/bin/python -W ignore - <<'P'
import torch, acoustic as a
C = torch.load(a.DATA, weights_only=True); f = torch.cat([c['frames'][c['symbols'] > 4] for c in C])
print('clips', len(C), 'phones', len(f), 'zero', int((f == 0).sum()), 'over 0.6 s', int((f > 60).sum()))
assert len(C) > 3250 and [c['name'] for c in C[-60:]] == open('runs/corpus-bi/kept.txt').read().split()[-60:] and (f > 60).float().mean() < 0.002
P
bash runs/bench/run/remote_train.sh round3 100
