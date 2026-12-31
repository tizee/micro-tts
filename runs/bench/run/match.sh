#!/bin/bash
# Tune the vocoder on predicted spectra on the PC and fetch it. match.sh MINUTES, after match.py prepare
set -eo pipefail
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
cd "$(dirname "$0")/../../.."; L=runs/vocoder/match; W=D:/tiny-tts/match
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
echo "New-Item -ItemType Directory -Force $W/runs/vocoder/match | Out-Null" | pc
scp $O training/{acoustic,vocoder,frontend,lexicon,pack,rmvpe}.py runs/bench/run/match.py mypc:$W/
scp $O $L/data.pt mypc:$W/$L/data.pt
a=$(shasum -a 256 $L/data.pt | cut -c1-64); b=$(echo "(Get-FileHash $W/$L/data.pt).Hash.ToLower()" | pc | tr -d '\n ')
[ "$a" = "$b" ] || { echo "data.pt arrived damaged"; exit 1; }
cat <<P | pc
cd D:\\tiny-tts\\match
(Get-Content ..\\ac.cmd) -replace 'cd /d D:\\\\tiny-tts', 'cd /d D:\\tiny-tts\\match' -replace 'acoustic\\.py train --minutes \\d+', 'match.py train --minutes $1' -replace 'ac\\.(log|done)', 'match.\$1' | Set-Content match.cmd
Remove-Item match.done,match.log -ErrorAction SilentlyContinue
Get-Content match.cmd
(Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c D:\\tiny-tts\\match\\match.cmd';CurrentDirectory='D:\\tiny-tts\\match'}).ReturnValue
P
date; for _ in $(seq $(($1 * 2 + 40))); do
  r=$(echo "if (Test-Path $W/match.done) { Get-Content $W/match.done }" | pc 2>/dev/null | tail -1 || true)
  [ -n "$r" ] && break; caffeinate -i sleep 30
done
scp $O mypc:$W/match.log $L/train.log; echo "result: ${r:-timeout}"
case "$r" in "exit 0"*) ;; *) tail -5 $L/train.log; exit 1 ;; esac
for f in float.pt tomorin.bin; do scp $O "mypc:$W/$L/$f" "$L/$f"; done
head -3 $L/train.log; tail -4 $L/train.log; date
