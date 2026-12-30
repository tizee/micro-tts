#!/bin/bash
# Train the text model on the PC and fetch it. remote_train.sh NAME MINUTES
set -eo pipefail
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
cd "$(dirname "$0")/../../.."; mkdir -p "runs/acoustic/$1"; cp training/acoustic.py "runs/acoustic/$1/acoustic.py"
scp $O training/{acoustic,vocoder,frontend,lexicon,pack,rmvpe}.py mypc:D:/tiny-tts/
a=$(shasum -a 256 runs/acoustic/data.pt | cut -c1-64); b=$(echo '(Get-FileHash D:/tiny-tts/runs/acoustic/data.pt).Hash.ToLower()' | runs/bench/run/pc.sh | tr -d '\r\n ')
[ "$a" = "$b" ] || scp $O runs/acoustic/data.pt mypc:D:/tiny-tts/runs/acoustic/data.pt
cat <<P | runs/bench/run/pc.sh
cd D:\\tiny-tts
(Get-Content ac.cmd) -replace '--minutes \\d+', '--minutes $2' | Set-Content ac.cmd
Remove-Item ac.done,ac.log -ErrorAction SilentlyContinue
(Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c D:\\tiny-tts\\ac.cmd';CurrentDirectory='D:\\tiny-tts'}).ReturnValue
P
date; for _ in $(seq $(($2 * 2 + 40))); do
  r=$(echo 'if (Test-Path D:/tiny-tts/ac.done) { Get-Content D:/tiny-tts/ac.done }' | runs/bench/run/pc.sh 2>/dev/null | tr -d '\r' | tail -1 || true)
  [ -n "$r" ] && break; caffeinate -i sleep 30
done
scp $O mypc:D:/tiny-tts/ac.log "runs/acoustic/$1/train.log"; echo "result: ${r:-timeout}"
case "$r" in "exit 0"*) ;; *) tail -5 "runs/acoustic/$1/train.log"; exit 1 ;; esac
for f in float.pt tomorin-text.bin; do scp $O "mypc:D:/tiny-tts/runs/acoustic/$f" "runs/acoustic/$1/$f"; done
grep held-out "runs/acoustic/$1/train.log" | awk 'NR%25==0'; tail -1 "runs/acoustic/$1/train.log"; date
