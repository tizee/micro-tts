#!/bin/bash
# The whole round for short and mixed sentences: the teacher reads, Whisper checks, both networks go on from the voice in use, and
# everything is scored. All heavy work runs on the PC. brief.sh MINUTES, after brief.py
#   brief    with the new clips        same    without them, to tell their effect from more time
#   teacher  the teacher says the test sentences, which is the best score to hope for
set -eo pipefail
cd "$(dirname "$0")/../../.."
export NUMBA_CACHE_DIR=$PWD/.cache/numba TORCH_HOME=$PWD/.cache/torch PYTHONPATH=training:runs/bench/run COPYFILE_DISABLE=1
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
S=runs/corpus-brief; D=D:/tiny-tts/corpus-brief; W=D:/tiny-tts/match; PY=".venv/bin/python -W ignore"
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
say() { echo "$(date +%H:%M) $*"; }
run() {  # done-file on the PC, minutes to wait, command file
  echo "Remove-Item $1 -ErrorAction SilentlyContinue; \$null = Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c ${3//\//\\}'}" | pc
  wait_for "$1" "$2"; }
wait_for() {
  local r=; for _ in $(seq $(($2 * 2))); do
    r=$(echo "if (Test-Path $1) { Get-Content $1 }" | pc 2>/dev/null | tail -1 || true)
    [ -n "$r" ] && break; caffeinate -i sleep 30
  done
  case "$r" in "exit 0"*) ;; *) echo "$1: ${r:-timeout}"; return 1 ;; esac; }
head_cmd() { printf '@echo off\r\ncd /d %s\r\nset PYTHONUTF8=1\r\nset PYTHONDONTWRITEBYTECODE=1\r\nset HF_HUB_OFFLINE=1\r\nset TRANSFORMERS_OFFLINE=1\r\nset NUMBA_CACHE_DIR=D:\\tiny-tts\\tmp\r\nset TEMP=D:\\tiny-tts\\tmp\r\nset TMP=D:\\tiny-tts\\tmp\r\n' "$1"; }
read_all() {  # folder seed texts ids
  { head_cmd 'D:\tiny-tts'
    printf 'vox\\Scripts\\python.exe -W ignore vox_speak.py corpus-brief\\%s ref5\\refs\\r00.wav corpus-brief\\%s --seed %s %s > corpus-brief\\%s.log 2>&1\r\n' "$3" "$1" "$2" "${4:+--ids corpus-brief\\$4}" "$1"
    printf 'echo exit %%ERRORLEVEL%% > corpus-brief\\%s.done\r\n' "$1"; } > $S/$1.cmd
  scp $O $S/$1.cmd $S/$3 ${4:+$S/$4} mypc:$D/
  run $D/$1.done 300 $D/$1.cmd
  mkdir -p $S/$1/source; ssh -T $O mypc "tar -cf - -C $D/$1 ." | tar -xf - -C $S/$1/source; }
check() {  # folder
  T=$S/$1; cp $S/texts.tsv $T/
  CORPUS_ROOT=$T $PY training/corpus.py clean 2>/dev/null | tail -1
  $PY -c "
import sys; from pathlib import Path
t = dict(l.split('\t') for l in Path('$S/texts.tsv').read_text().splitlines())
for p in Path('$T/target').glob('*.wav'): p.with_suffix('.txt').write_text(t[p.stem])"
  runs/bench/run/hear.sh $T/target | tail -1
  CORPUS_ROOT=$T $PY training/corpus.py verify --heard > $T/verify.log 2>&1 || { tail -5 $T/verify.log; return 1; }
  say "$1: $(tail -1 $T/verify.log)"; }
failed() {  # file, takes
  out=$1; shift; cat $(for t in "$@"; do echo $S/$t/kept.txt; done) | sort -u > $S/all-kept.txt
  cut -f1 $S/texts.tsv | sort | comm -23 - $S/all-kept.txt > $S/$out
  say "good: $(grep -c ^b $S/all-kept.txt || true) short, $(grep -c ^y $S/all-kept.txt || true) mixed; missing $(wc -l < $S/$out)"; }
score() { runs/bench/run/hear.sh $(for s in zh400 en200 hard100 short500 mix300; do echo runs/seed/$1-$s; done) | grep error; }

chmod +x runs/bench/run/hear.sh
say 'the voice in use'; $PY runs/bench/run/joint_judge.py say hard; score hard
echo "New-Item -ItemType Directory -Force $D | Out-Null" | pc; scp $O training/vox_speak.py mypc:D:/tiny-tts/vox_speak.py
say 'the teacher reads'
read_all a 42 texts.tsv; check a; failed retry1.txt a
read_all b 43 texts.tsv retry1.txt; check b; failed retry2.txt a b
read_all c 44 texts.tsv retry2.txt; check c; failed missing.txt a b c

CORPUS_ROOT=$S $PY runs/bench/run/hard_data.py runs/joint/hard.pt runs/joint/brief.pt > $S/prepare.log 2>&1 || { tail -5 $S/prepare.log; exit 1; }
tail -3 $S/prepare.log
echo "New-Item -ItemType Directory -Force $W/runs/joint/start | Out-Null" | pc
scp $O training/{acoustic,vocoder,frontend,lexicon,pack,rmvpe}.py runs/bench/run/joint.py mypc:$W/
scp $O runs/joint/hard/{text,vocoder}.pt mypc:$W/runs/joint/start/
scp $O runs/joint/brief.pt mypc:$W/runs/joint/brief.pt
a=$(shasum -a 256 runs/joint/brief.pt | cut -c1-64); b=$(echo "(Get-FileHash $W/runs/joint/brief.pt).Hash.ToLower()" | pc | tr -d '\n ')
[ "$a" = "$b" ] || { echo 'brief.pt arrived damaged'; exit 1; }
for v in "brief brief" "same hard"; do set -- "$1" $v
  { head_cmd 'D:\tiny-tts\match'; printf 'set PYTHONPATH=D:\\tiny-tts\\deps\r\n'
    printf 'E:\\Miniconda3\\envs\\sparktts\\python.exe -W ignore -u joint.py train --minutes %s --init runs/joint/start --data runs/joint/%s.pt --name %s > joint-%s.log 2>&1\r\necho exit %%ERRORLEVEL%% > joint-%s.done\r\n' "$1" "$3" "$2" "$2" "$2"; } > runs/joint/$2.cmd
  scp $O runs/joint/$2.cmd mypc:$W/$2.cmd; say "training $2"; run $W/joint-$2.done $(($1 + 20)) $W/$2.cmd
  mkdir -p runs/joint/$2; scp $O mypc:$W/joint-$2.log runs/joint/$2/train.log
  for f in text.pt text.bin vocoder.pt vocoder.bin; do scp $O mypc:$W/runs/joint/$2/$f runs/joint/$2/$f; done
  sed -n 2p runs/joint/$2/train.log; tail -2 runs/joint/$2/train.log
  $PY runs/bench/run/joint_judge.py say $2; score $2; $PY runs/bench/run/joint_judge.py score $2 hard
done
$PY runs/bench/run/joint_judge.py score brief same

say 'the teacher says the test'
for s in short500 mix300; do
  awk '{printf "%03d\t%s\n", NR - 1, $0}' runs/seed/$s.txt > $S/test-$s.tsv; read_all test-$s 42 test-$s.tsv
  o=runs/seed/teacher-$s; mkdir -p $o; cp $S/test-$s/source/*.wav $o/; while IFS=$'\t' read -r n t; do printf %s "$t" > $o/$n.txt; done < $S/test-$s.tsv
  runs/bench/run/hear.sh $o | grep error
done; say finished
