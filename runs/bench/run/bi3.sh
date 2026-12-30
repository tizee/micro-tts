#!/bin/bash
# Three short sentences per clip, because the teacher reads lone short ones weakly: teacher, filter, one retry, merge with the bilingual corpus, align, train 60 minutes.
set -eo pipefail
export NUMBA_CACHE_DIR=$PWD/.cache/numba HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
start() { echo "Remove-Item D:/tiny-tts/${1%.cmd}.done -ErrorAction SilentlyContinue; (Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c D:\\tiny-tts\\$1';CurrentDirectory='D:\\tiny-tts'}).ReturnValue" | pc; }
wait_for() {  # name, tries of 30 s
  for _ in $(seq "$2"); do
    r=$(echo "if (Test-Path D:/tiny-tts/$1) { Get-Content D:/tiny-tts/$1 }" | pc 2>/dev/null | tail -1 || true)
    case "$r" in "exit 0"*) return 0 ;; exit*) echo "$1 $r"; return 1 ;; esac
    caffeinate -i sleep 30
  done; echo "$1 timeout"; return 1; }
judge() { # folder
  CORPUS_ROOT=$1 caffeinate -i .venv/bin/python -W ignore training/corpus.py clean 2>/dev/null | tail -1
  CORPUS_ROOT=$1 caffeinate -i .cache/mlx/bin/python -W ignore training/corpus.py verify > "$1/verify.log" 2>&1; tail -1 "$1/verify.log"; }
while pgrep -f '[r]emote_train.sh bi-pitch' >/dev/null; do caffeinate -i sleep 20; done
S=runs/corpus-join; B=runs/corpus-joinb; date
scp $O $S/texts.tsv mypc:D:/tiny-tts/texts-join.tsv
cat <<'P' | pc
cd D:\tiny-tts
(Get-Content vox-enb.cmd) -replace 'texts-en\.tsv','texts-join.tsv' -replace 'corpus-enb','corpus-join' -replace '--seed 43 --ids retry-en\.txt','--seed 42' -replace 'vox-enb','vox-join' | Set-Content vox-join.cmd
(Get-Content vox-enb.cmd) -replace 'texts-en\.tsv','texts-join.tsv' -replace 'corpus-enb','corpus-joinb' -replace 'retry-en','retry-join' -replace 'vox-enb','vox-joinb' | Set-Content vox-joinb.cmd
Get-Content vox-join.cmd,vox-joinb.cmd | Select-String vox_speak
P
start vox-join.cmd; wait_for vox-join.done 240
mkdir -p $S/source $B/source; ssh -T $O mypc 'tar -cf - -C D:/tiny-tts/corpus-join .' | tar -xf - -C $S/source
date; judge $S
.venv/bin/python - <<'P'
from collections import Counter
from pathlib import Path
s = Path('runs/corpus-join'); kept = set((s / 'kept.txt').read_text().split())
ids = [l.split('\t')[0] for l in (s / 'texts.tsv').read_text().splitlines()]
print('kept', {k: f'{sum(x[0] == k for x in kept)}/{sum(x[0] == k for x in ids)}' for k in 'saq'})
(s / 'retry.txt').write_text('\n'.join(x for x in ids if x not in kept) + '\n')
assert len(kept) > 200
P
scp $O $S/retry.txt mypc:D:/tiny-tts/retry-join.txt
start vox-joinb.cmd; wait_for vox-joinb.done 120
cp $S/texts.tsv $B/; ssh -T $O mypc 'tar -cf - -C D:/tiny-tts/corpus-joinb .' | tar -xf - -C $B/source
date; judge $B
.venv/bin/python - <<'P'
import os, shutil
from pathlib import Path
R = Path('runs'); out = R / 'corpus-bi3'; shutil.rmtree(out, ignore_errors=True); (out / 'target').mkdir(parents=True)
old = (R / 'corpus-bi/kept.txt').read_text().split(); new = []
for x in old:
    os.symlink((R / 'corpus-bi/target' / f'{x}.wav').resolve(), out / 'target' / f'{x}.wav')
for d in ('corpus-join', 'corpus-joinb'):
    for x in (R / d / 'kept.txt').read_text().split():
        if x[0] in 'saq' and x not in new:
            os.symlink((R / d / 'target' / f'{x}.wav').resolve(), out / 'target' / f'{x}.wav'); new.append(x)
(out / 'texts.tsv').write_text((R / 'corpus-bi/texts.tsv').read_text() + (R / 'corpus-join/texts.tsv').read_text())
(out / 'kept.txt').write_text('\n'.join(new + old) + '\n')  # The same 60 clips stay held out at the end.
print('short', len(new), 'total', len(new) + len(old))
P
CORPUS_ROOT=runs/corpus-bi3 caffeinate -i .venv/bin/python -W ignore training/acoustic.py prepare > runs/corpus-bi3/prepare.log 2>&1 || { tail -5 runs/corpus-bi3/prepare.log; exit 1; }
tail -1 runs/corpus-bi3/prepare.log
.venv/bin/python -W ignore - <<'P'
import torch, acoustic as a
C = torch.load(a.DATA, weights_only=True); f = torch.cat([c['frames'][c['symbols'] > 4] for c in C])
want = open('runs/corpus-bi/kept.txt').read().split()[-60:]
print('phones', len(f), 'zero', int((f == 0).sum()), 'over 0.6 s', int((f > 60).sum()))
assert len(C) > 3150 and [c['name'] for c in C[-60:]] == want and (f > 60).float().mean() < 0.002
P
bash runs/bench/run/remote_train.sh bi3 60
