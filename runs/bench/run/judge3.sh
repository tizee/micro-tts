#!/bin/bash
# Compare round three with the current default (bi3) on every test.
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch PYTHONPATH=training:runs/bench/run
M=runs/acoustic/round3/tomorin-text.bin
echo "== exam round3"; bash runs/bench/run/exam.sh acoustic $M round3
echo "== exam bi3 with the new dictionary"; bash runs/bench/run/exam.sh acoustic runs/acoustic/tomorin-text.bin bi3dict
echo "== evaluate"; .venv/bin/python -W ignore runs/bench/run/evaluate.py acoustic $M round3 2>&1 | tail -15
for f in zh en mix short; do .cache/mlx/bin/python -W ignore training/bench.py read runs/bench/round3-$f > runs/bench/round3-$f.log 2>&1; tail -1 runs/bench/round3-$f.log; done
echo "== tones"; cp runs/tones.pt runs/tones-old.pt; .venv/bin/python -W ignore training/tones.py fit 2>&1 | tail -7
for m in $M runs/acoustic/tomorin-text.bin; do echo $m; .venv/bin/python -W ignore training/tones.py speak $m runs/seed/zh400.txt 2>&1 | tail -1; done
echo DONE
