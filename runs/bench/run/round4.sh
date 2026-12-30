#!/bin/bash
# Round four: the fine-tuned teacher reads everything again, three tries for failures, then align and train 120 minutes.
set -eo pipefail
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch COPYFILE_DISABLE=1
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
S=runs/corpus4; D=D:/tiny-tts/corpus4
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
read_all() {  # folder seed ids
  { printf '@echo off\r\ncd /d D:\\tiny-tts\r\nset PYTHONUTF8=1\r\nset HF_HUB_OFFLINE=1\r\nset TRANSFORMERS_OFFLINE=1\r\n'
    printf 'set NUMBA_CACHE_DIR=D:\\tiny-tts\\tmp\r\nset TEMP=D:\\tiny-tts\\tmp\r\nset TMP=D:\\tiny-tts\\tmp\r\n'
    printf 'vox\\Scripts\\python.exe -W ignore vox_speak.py corpus4\\texts.tsv ref4\\refs\\n416.wav corpus4\\%s --seed %s --lora lora\\run1\\0020 %s > corpus4\\%s.log 2>&1\r\n' "$1" "$2" "${3:+--ids corpus4\\$3}" "$1"
    printf 'echo exit %%ERRORLEVEL%% > corpus4\\%s.done\r\n' "$1"; } > $S/$1.cmd
  scp $O $S/$1.cmd $S/texts.tsv ${3:+$S/$3} mypc:$D/
  echo "Remove-Item $D/$1.done -ErrorAction SilentlyContinue; (Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='cmd.exe /c D:\\tiny-tts\\corpus4\\$1.cmd'}).ReturnValue" | pc
  for _ in $(seq 840); do
    caffeinate -i sleep 30
    r=$(echo "if (Test-Path $D/$1.done) { Get-Content $D/$1.done }" | pc 2>/dev/null | tail -1 || true)
    case "$r" in "exit 0"*) break ;; exit*) echo "$1 $r"; return 1 ;; esac
  done
  case "$r" in "exit 0"*) ;; *) echo "$1 timeout"; return 1 ;; esac
  T=$S/$1; mkdir -p $T/source; cp $S/texts.tsv $T/
  ssh -T $O mypc "tar -cf - -C $D/$1 ." | tar -xf - -C $T/source
  check $1; }
check() {  # folder
  T=$S/$1
  CORPUS_ROOT=$T caffeinate -i .venv/bin/python -W ignore training/corpus.py clean 2>/dev/null | tail -1
  CORPUS_ROOT=$T caffeinate -i .cache/mlx/bin/python -W ignore training/corpus.py verify > $T/verify.log 2>&1; tail -1 $T/verify.log; date; }
failed() { .venv/bin/python - "$@" <<'P'
import sys
from collections import Counter
from pathlib import Path
s = Path('runs/corpus4'); out, *takes = sys.argv[1:]
kept = {x for t in takes for x in (s / t / 'kept.txt').read_text().split()}; ids = [l.split('\t')[0] for l in (s / 'texts.tsv').read_text().splitlines()]
a, b = Counter(x[0] for x in kept), Counter(x[0] for x in ids); print('kept', {k: f'{a[k]}/{b[k]}' for k in b}, flush=True)
(s / out).write_text('\n'.join(x for x in ids if x not in kept) + '\n')
assert len(kept) > 0.6 * len(ids), 'too few clips'
P
}
date; echo "New-Item -ItemType Directory -Force $D | Out-Null" | pc
if [ "$(ls $S/a/source 2>/dev/null | wc -l)" -eq 4550 ]; then check a; else read_all a 42; fi  # Resume without reading again.
failed retry1.txt a
read_all b 43 retry1.txt; failed retry2.txt a b
read_all c 44 retry2.txt; failed retry3.txt a b c
.venv/bin/python - <<'P'
import os
from pathlib import Path
s = Path('runs/corpus4'); (s / 'target').mkdir(exist_ok=True); [p.unlink() for p in (s / 'target').glob('*.wav')]; kept = []
for t in 'abc':
    for x in (s / t / 'kept.txt').read_text().split():
        if x not in kept: os.symlink((s / t / 'target' / f'{x}.wav').resolve(), s / 'target' / f'{x}.wav'); kept.append(x)
held = [h for h in (s / 'held.txt').read_text().split() if h in kept]
spare = [x for x in kept if x[0] == 'x'][:60 - len(held)]; held = spare + held  # HELD_OUT is always 60.
(s / 'kept.txt').write_text('\n'.join([x for x in kept if x not in held] + held) + '\n'); print('total', len(kept), 'held out', len(held), 'of them new', len(spare))
P
cp -n runs/acoustic/data.pt runs/acoustic/round3/data.pt || true
CORPUS_ROOT=$S caffeinate -i .venv/bin/python -W ignore training/acoustic.py prepare > $S/prepare.log 2>&1 || { tail -5 $S/prepare.log; exit 1; }
tail -1 $S/prepare.log
.venv/bin/python -W ignore - <<'P'
import torch, acoustic as a
C = torch.load(a.DATA, weights_only=True); f = torch.cat([c['frames'][c['symbols'] > 4] for c in C])
print('clips', len(C), 'phones', len(f), 'zero', int((f == 0).sum()), 'over 0.6 s', int((f > 60).sum()))
assert len(C) > 3300 and (f > 60).float().mean() < 0.002
P
bash runs/bench/run/remote_train.sh round4 120
