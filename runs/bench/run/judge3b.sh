#!/bin/bash
# Public test and tone check again, now complete.
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch PYTHONPATH=training:runs/bench/run
A=runs/acoustic/round3/tomorin-text.bin B=runs/acoustic/tomorin-text.bin
cp $B runs/acoustic/bi3/dict-test.bin
echo "== tones"; for m in $A $B; do echo $m; .venv/bin/python -W ignore training/tones.py speak $m runs/seed/zh399.txt 2>&1 | tail -1; done
echo "== round3"; bash runs/bench/run/exam.sh acoustic $A round3 2>&1 | grep -v '^$'
echo "== bi3 with the new dictionary"; bash runs/bench/run/exam.sh acoustic $B bi3dict 2>&1 | grep -v '^$'
for t in round3 bi3dict; do for n in zh400 en200 hard100; do echo "$t-$n $(ls runs/seed/$t-$n/*.wav | wc -l) wav"; done; done
echo DONE
