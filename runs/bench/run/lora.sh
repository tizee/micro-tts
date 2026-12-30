#!/bin/bash
set -eo pipefail
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=training:runs/bench/run
O="-T -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
for _ in $(seq 120); do
  r=$(echo 'if (Test-Path D:/tiny-tts/lora/lora.done) { Get-Content D:/tiny-tts/lora/lora.done }' | runs/bench/run/pc.sh | tr -d '\r' | tail -1)
  [ -n "$r" ] && break; sleep 15
done
echo "teacher: ${r:-timeout}"; echo 'Get-Content D:/tiny-tts/lora/train.log | Select-String "step|Error"; Get-Content D:/tiny-tts/lora/speak2.log | Select-String "FINISHED|Error|LoRA"' | runs/bench/run/pc.sh
ssh $O mypc 'tar -cf - -C D:/tiny-tts/lora out' | tar -xf - -C runs/lora
.venv/bin/python -W ignore runs/bench/run/lora_score.py 2>/dev/null
.cache/mlx/bin/python -W ignore training/bench.py read runs/lora/clean/*
