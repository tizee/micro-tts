#!/bin/bash
# Three clips of a game against the reference in use: the teacher reads 20 sentences with each. Waits for match.sh.
set -eo pipefail
export HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 NUMBA_CACHE_DIR=$PWD/.cache/numba PYTHONPATH=training
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
wait_for() {  # file, tries of 20 s
  for _ in $(seq "$2"); do
    r=$(echo "if (Test-Path $1) { Get-Content $1 }" | pc 2>/dev/null | tail -1 || true)
    [ -n "$r" ] && { echo "$1 $r"; return 0; }; caffeinate -i sleep 20
  done; echo "$1 timeout"; return 1; }
wait_for D:/tiny-tts/match/match.done 150
L=runs/ref5; W=D:/tiny-tts/ref5
echo "New-Item -ItemType Directory -Force $W/refs,$W/out | Out-Null" | pc
scp $O $L/refs/*.wav mypc:$W/refs/; scp $O $L/plain.tsv mypc:$W/plain.tsv
{ printf '@echo off\r\ncd /d D:\\tiny-tts\r\nset PYTHONUTF8=1\r\nset HF_HUB_OFFLINE=1\r\nset TRANSFORMERS_OFFLINE=1\r\nset NUMBA_CACHE_DIR=D:\\tiny-tts\\tmp\r\nset TEMP=D:\\tiny-tts\\tmp\r\nset TMP=D:\\tiny-tts\\tmp\r\n'
  for r in r00 r01 r02 r08; do printf 'vox\\Scripts\\python.exe -W ignore vox_speak.py ref5\\plain.tsv ref5\\refs\\%s.wav ref5\\out\\%s --seed 42 >> ref5\\vox.log 2>&1\r\n' $r $r; done
  printf 'echo exit %%ERRORLEVEL%% > ref5\\vox.done\r\n'; } > $L/vox-ref5.cmd
scp $O $L/vox-ref5.cmd mypc:$W/vox-ref5.cmd
echo "Remove-Item $W/vox.done,$W/vox.log -ErrorAction SilentlyContinue; (Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c D:\\tiny-tts\\ref5\\vox-ref5.cmd';CurrentDirectory='D:\\tiny-tts'}).ReturnValue" | pc
wait_for $W/vox.done 120
echo "Get-Content $W/vox.log | Select-String 'FINISHED|Error|invalid'" | pc
mkdir -p $L/out; ssh -T $O mypc "tar -cf - -C $W/out ." | tar -xf - -C $L/out
n=$(find $L/out -name '[zme]*.wav' | wc -l); echo "$n of 80 clips"; [ "$n" -eq 80 ]
for r in r00 r01 r02 r08; do while IFS=$'\t' read -r id text; do printf '%s' "$text" > "$L/out/$r/$id.txt"; done < $L/plain.tsv; done
.cache/mlx/bin/python -W ignore training/bench.py read $L/out/r00 $L/out/r01 $L/out/r02 $L/out/r08
