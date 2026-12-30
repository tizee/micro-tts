#!/bin/bash
set -eo pipefail
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
for _ in $(seq 80); do
  r=$(echo 'if (Test-Path D:/tiny-tts/vox-ref3.done) { Get-Content D:/tiny-tts/vox-ref3.done }' | runs/bench/run/pc.sh | tr -d '\r' | tail -1)
  [ -n "$r" ] && break; sleep 15
done
echo "teacher: ${r:-timeout}"; mkdir -p runs/ref2/out3; ssh -T $O mypc 'tar -cf - -C D:/tiny-tts/ref2/out3 .' | tar -xf - -C runs/ref2/out3
find runs/ref2/out3 -name '*.wav' | wc -l
PYTHONPATH=training .venv/bin/python -W ignore runs/bench/run/ref3.py 2>/dev/null
.cache/mlx/bin/python -W ignore training/bench.py read runs/ref2/clean3/*
