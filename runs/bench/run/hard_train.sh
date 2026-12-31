#!/bin/bash
# Go on from the voice in use on the PC: "hard" with the new clips, "longer" without them, to tell their effect from more time.
# hard_train.sh MINUTES, after hard.sh and joint.sh
set -eo pipefail
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
cd "$(dirname "$0")/../../.."; W=D:/tiny-tts/match
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch PYTHONPATH=training:runs/bench/run
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
date; CORPUS_ROOT=runs/corpus-hard caffeinate -i .venv/bin/python -W ignore runs/bench/run/hard_data.py runs/vocoder/match/data.pt runs/joint/hard.pt > runs/corpus-hard/prepare.log 2>&1 || { tail -5 runs/corpus-hard/prepare.log; exit 1; }
tail -3 runs/corpus-hard/prepare.log
echo "New-Item -ItemType Directory -Force $W/runs/joint/joint | Out-Null" | pc
scp $O training/{acoustic,vocoder,frontend,lexicon,pack,rmvpe}.py runs/bench/run/joint.py mypc:$W/
scp $O runs/joint/joint/{text,vocoder}.pt mypc:$W/runs/joint/joint/
scp $O runs/joint/hard.pt mypc:$W/runs/joint/hard.pt
for f in runs/joint/hard.pt runs/joint/joint/text.pt runs/joint/joint/vocoder.pt runs/vocoder/match/data.pt; do
  a=$(shasum -a 256 $f | cut -c1-64); b=$(echo "(Get-FileHash $W/$f).Hash.ToLower()" | pc | tr -d '\n ')
  [ "$a" = "$b" ] || { echo "$f differs on the PC"; exit 1; }
done
{ printf '@echo off\r\ncd /d D:\\tiny-tts\\match\r\nset PYTHONPATH=D:\\tiny-tts\\deps\r\nset PYTHONUTF8=1\r\nset PYTHONDONTWRITEBYTECODE=1\r\nset NUMBA_CACHE_DIR=D:\\tiny-tts\\tmp\r\nset TEMP=D:\\tiny-tts\\tmp\r\nset TMP=D:\\tiny-tts\\tmp\r\n'
  for v in "hard --data runs/joint/hard.pt" "longer"; do n=${v%% *}
    printf 'E:\\Miniconda3\\envs\\sparktts\\python.exe -W ignore -u joint.py train --minutes %s --init runs/joint/joint --name %s > joint-%s.log 2>&1\r\necho exit %%ERRORLEVEL%% > joint-%s.done\r\n' "$1" "$v" "$n" "$n"
  done; } > runs/joint/hard.cmd
scp $O runs/joint/hard.cmd mypc:$W/hard.cmd
echo "Remove-Item $W/joint-hard.*,$W/joint-longer.* -ErrorAction SilentlyContinue; (Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c D:\\tiny-tts\\match\\hard.cmd';CurrentDirectory='D:\\tiny-tts\\match'}).ReturnValue" | pc
for n in hard longer; do
  date; r=; for _ in $(seq $(($1 * 2 + 40))); do
    r=$(echo "if (Test-Path $W/joint-$n.done) { Get-Content $W/joint-$n.done }" | pc 2>/dev/null | tail -1 || true)
    [ -n "$r" ] && break; caffeinate -i sleep 30
  done
  mkdir -p runs/joint/$n; scp $O mypc:$W/joint-$n.log runs/joint/$n/train.log; echo "$n: ${r:-timeout}"
  case "$r" in "exit 0"*) ;; *) tail -5 runs/joint/$n/train.log; exit 1 ;; esac
  for f in text.pt text.bin vocoder.pt vocoder.bin; do scp $O mypc:$W/runs/joint/$n/$f runs/joint/$n/$f; done
  sed -n 1,3p runs/joint/$n/train.log; tail -2 runs/joint/$n/train.log
  .venv/bin/python -W ignore runs/bench/run/joint_judge.py say $n
  for s in zh400 en200 hard100; do
    caffeinate -i .cache/mlx/bin/python -W ignore training/bench.py read runs/seed/$n-$s > runs/seed/$n-$s.log 2>&1
  done
  .venv/bin/python -W ignore runs/bench/run/joint_judge.py score $n joint
done
.venv/bin/python -W ignore runs/bench/run/joint_judge.py score hard longer
