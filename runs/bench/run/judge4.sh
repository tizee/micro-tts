#!/bin/bash
# Round four against round three on every test.
set -eo pipefail
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch PYTHONPATH=training:runs/bench/run
M=runs/acoustic/round4/tomorin-text.bin
.venv/bin/python -W ignore runs/bench/run/judge4.py
for t in round3 round4; do for g in zh en mix short words; do .cache/mlx/bin/python -W ignore training/bench.py read runs/judge4/$t-$g > runs/judge4/$t-$g.log 2>&1; tail -1 runs/judge4/$t-$g.log; done; done
bash runs/bench/run/exam.sh acoustic $M round4; tail -qn1 runs/seed/round3-*.log
echo "== tones, checker fitted on the old teacher"; for m in round3 round4; do .venv/bin/python -W ignore training/tones.py speak runs/acoustic/$m/tomorin-text.bin runs/seed/zh399.txt 2>/dev/null | tail -1; done
cp runs/tones.pt runs/tones-round3.pt; .venv/bin/python -W ignore training/tones.py fit 2>&1 | grep Unseen
echo "== tones, checker fitted on the new teacher"; for m in round3 round4; do .venv/bin/python -W ignore training/tones.py speak runs/acoustic/$m/tomorin-text.bin runs/seed/zh399.txt 2>/dev/null | tail -1; done
echo DONE
