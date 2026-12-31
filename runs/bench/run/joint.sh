#!/bin/bash
# Train both networks as one on the PC, first as they are, then with more context. joint.sh MINUTES, after match.sh
set -eo pipefail
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
cd "$(dirname "$0")/../../.."; W=D:/tiny-tts/match
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
echo "New-Item -ItemType Directory -Force $W/runs/acoustic/round3,$W/runs/joint | Out-Null" | pc
scp $O training/{acoustic,vocoder,frontend,lexicon,pack,rmvpe}.py runs/bench/run/joint.py mypc:$W/
scp $O runs/acoustic/round3/float.pt mypc:$W/runs/acoustic/round3/float.pt
a=$(shasum -a 256 runs/vocoder/match/data.pt | cut -c1-64); b=$(echo "(Get-FileHash $W/runs/vocoder/match/data.pt).Hash.ToLower()" | pc | tr -d '\n ')
[ "$a" = "$b" ] || { echo "data.pt differs"; exit 1; }
mkdir -p runs/joint
{ printf '@echo off\r\ncd /d D:\\tiny-tts\\match\r\nset PYTHONPATH=D:\\tiny-tts\\deps\r\nset PYTHONUTF8=1\r\nset PYTHONDONTWRITEBYTECODE=1\r\nset NUMBA_CACHE_DIR=D:\\tiny-tts\\tmp\r\nset TEMP=D:\\tiny-tts\\tmp\r\nset TMP=D:\\tiny-tts\\tmp\r\n'
  for v in "joint" "context --context"; do n=${v%% *}
    printf 'E:\\Miniconda3\\envs\\sparktts\\python.exe -W ignore -u joint.py train --minutes %s --name %s > joint-%s.log 2>&1\r\necho exit %%ERRORLEVEL%% > joint-%s.done\r\n' "$1" "$v" "$n" "$n"
  done; } > runs/joint/joint.cmd
scp $O runs/joint/joint.cmd mypc:$W/joint.cmd
echo "Remove-Item $W/joint-*.done,$W/joint-*.log -ErrorAction SilentlyContinue; (Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c D:\\tiny-tts\\match\\joint.cmd';CurrentDirectory='D:\\tiny-tts\\match'}).ReturnValue" | pc
for n in joint context; do
  date; r=; for _ in $(seq $(($1 * 2 + 40))); do
    r=$(echo "if (Test-Path $W/joint-$n.done) { Get-Content $W/joint-$n.done }" | pc 2>/dev/null | tail -1 || true)
    [ -n "$r" ] && break; caffeinate -i sleep 30
  done
  mkdir -p runs/joint/$n; scp $O mypc:$W/joint-$n.log runs/joint/$n/train.log; echo "$n: ${r:-timeout}"
  case "$r" in "exit 0"*) ;; *) tail -5 runs/joint/$n/train.log; exit 1 ;; esac
  for f in text.pt text.bin vocoder.pt vocoder.bin; do scp $O mypc:$W/runs/joint/$n/$f runs/joint/$n/$f; done
  sed -n 1,3p runs/joint/$n/train.log; tail -2 runs/joint/$n/train.log
  PYTHONPATH=training:runs/bench/run NUMBA_CACHE_DIR=$PWD/.cache/numba .venv/bin/python -W ignore runs/bench/run/joint_judge.py say $n
  for s in zh400 en200 hard100; do
    HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=training caffeinate -i .cache/mlx/bin/python -W ignore training/bench.py read runs/seed/$n-$s > runs/seed/$n-$s.log 2>&1
  done
  PYTHONPATH=training:runs/bench/run NUMBA_CACHE_DIR=$PWD/.cache/numba .venv/bin/python -W ignore runs/bench/run/joint_judge.py score $n
done
