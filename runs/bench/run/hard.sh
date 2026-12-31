#!/bin/bash
# The teacher reads runs/corpus-hard/texts.tsv on the PC in the voice in use, and clips that Whisper cannot read back get two more tries.
set -eo pipefail
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=training COPYFILE_DISABLE=1
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
S=runs/corpus-hard; D=D:/tiny-tts/corpus-hard
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
read_all() {  # folder seed ids
  { printf '@echo off\r\ncd /d D:\\tiny-tts\r\nset PYTHONUTF8=1\r\nset HF_HUB_OFFLINE=1\r\nset TRANSFORMERS_OFFLINE=1\r\n'
    printf 'set NUMBA_CACHE_DIR=D:\\tiny-tts\\tmp\r\nset TEMP=D:\\tiny-tts\\tmp\r\nset TMP=D:\\tiny-tts\\tmp\r\n'
    printf 'vox\\Scripts\\python.exe -W ignore vox_speak.py corpus-hard\\texts.tsv ref5\\refs\\r00.wav corpus-hard\\%s --seed %s %s > corpus-hard\\%s.log 2>&1\r\n' "$1" "$2" "${3:+--ids corpus-hard\\$3}" "$1"
    printf 'echo exit %%ERRORLEVEL%% > corpus-hard\\%s.done\r\n' "$1"; } > $S/$1.cmd
  scp $O $S/$1.cmd $S/texts.tsv ${3:+$S/$3} mypc:$D/
  echo "Remove-Item $D/$1.done -ErrorAction SilentlyContinue; (Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c D:\\tiny-tts\\corpus-hard\\$1.cmd'}).ReturnValue" | pc
  r=; for _ in $(seq 600); do
    caffeinate -i sleep 30
    r=$(echo "if (Test-Path $D/$1.done) { Get-Content $D/$1.done }" | pc 2>/dev/null | tail -1 || true)
    [ -n "$r" ] && break
  done
  case "$r" in "exit 0"*) ;; *) echo "$1: ${r:-timeout}"; return 1 ;; esac
  T=$S/$1; mkdir -p $T/source; cp $S/texts.tsv $T/
  ssh -T $O mypc "tar -cf - -C $D/$1 ." | tar -xf - -C $T/source
  CORPUS_ROOT=$T caffeinate -i .venv/bin/python -W ignore training/corpus.py clean 2>/dev/null | tail -1
  CORPUS_ROOT=$T caffeinate -i .cache/mlx/bin/python -W ignore training/corpus.py verify > $T/verify.log 2>&1 || { tail -5 $T/verify.log; return 1; }
  tail -1 $T/verify.log; date; }
failed() {  # file, takes
  out=$1; shift; cat $(for t in "$@"; do echo $S/$t/kept.txt; done) | sort -u > $S/all-kept.txt
  cut -f1 $S/texts.tsv | sort | comm -23 - $S/all-kept.txt > $S/$out
  echo "good: $(grep -c ^w $S/all-kept.txt || true) twisters, $(grep -c ^h $S/all-kept.txt || true) sentences; missing $(wc -l < $S/$out)"; }
date; echo "New-Item -ItemType Directory -Force $D | Out-Null" | pc
scp $O training/vox_speak.py mypc:D:/tiny-tts/vox_speak.py
read_all a 42; failed retry1.txt a
read_all b 43 retry1.txt; failed retry2.txt a b
read_all c 44 retry2.txt; failed missing.txt a b c
