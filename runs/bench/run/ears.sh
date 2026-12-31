#!/bin/bash
# FireRedASR2 and Qwen3-ASR (or only EARS=fire) on the PC write down the clips of every folder. ears.sh FOLDER...   writes FOLDER/heard-{fire,qwen}.tsv
set -eo pipefail
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
cd "$(dirname "$0")/../../.."; W=D:/tiny-tts/ears
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
echo "Remove-Item $W -Recurse -Force -ErrorAction SilentlyContinue; New-Item -ItemType Directory -Force $W | Out-Null" | pc
scp $O runs/bench/run/ears.py mypc:$W/
names=; for f in "$@"; do
  n=$(basename "$f"); names="$names $n"
  COPYFILE_DISABLE=1 tar -cf - -C "$(dirname "$f")" "$n" | ssh -T $O mypc "tar -xf - -C $W"
done
for m in ${EARS:-fire qwen}; do
  echo "cd $W; \$env:PYTHONUTF8=1; & D:/tiny-tts/asr/venv/Scripts/python.exe -W ignore ears.py $m$names 2>$m.err; if (\$LASTEXITCODE) { Get-Content $m.err -Tail 15 }" | pc
  for f in "$@"; do scp $O "mypc:$W/$(basename "$f")/heard-$m.tsv" "$f/"; done
done
