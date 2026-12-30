#!/bin/bash
# exam.sh MODULE MODEL.npz TAG
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=training
.venv/bin/python -W ignore runs/bench/run/exam.py "$1" "$2" "$3" || exit 1
for n in zh400 en200 hard100; do [ -d runs/seed/$3-$n ] && .cache/mlx/bin/python -W ignore training/bench.py read runs/seed/$3-$n > runs/seed/$3-$n.log 2>&1 && tail -1 runs/seed/$3-$n.log; done
