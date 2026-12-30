#!/bin/bash
set -eo pipefail
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=training:runs/bench/run
O="-T -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
for _ in $(seq 80); do
  r=$(echo 'if (Test-Path D:/tiny-tts/vox-ref4.done) { Get-Content D:/tiny-tts/vox-ref4.done }' | runs/bench/run/pc.sh | tr -d '\r' | tail -1)
  [ -n "$r" ] && break; sleep 15
done
echo "teacher: ${r:-timeout}"; mkdir -p runs/ref4/out; ssh $O mypc 'tar -cf - -C D:/tiny-tts/ref4/out .' | tar -xf - -C runs/ref4/out
find runs/ref4/out -name '*.wav' | wc -l
.venv/bin/python -W ignore runs/bench/run/ref4.py 2>/dev/null
.cache/mlx/bin/python -W ignore training/bench.py read runs/ref2/clean/a727 runs/ref4/clean/*
