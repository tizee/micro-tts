#!/bin/bash
# Whisper on the PC writes down the clips of every folder, and the errors are counted here. hear.sh FOLDER...
# Writes FOLDER/heard.tsv and FOLDER.pc.log. Compare these numbers only with other .pc.log files, not with bench.py read.
set -eo pipefail
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
cd "$(dirname "$0")/../../.."; W=D:/tiny-tts/hear
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
echo "Remove-Item $W -Recurse -Force -ErrorAction SilentlyContinue; New-Item -ItemType Directory -Force $W | Out-Null" | pc
scp $O runs/bench/run/hear.py mypc:$W/
names=; for f in "$@"; do
  n=$(basename "$f"); names="$names $n"
  COPYFILE_DISABLE=1 tar -cf - -C "$(dirname "$f")" "$n" | ssh -T $O mypc "tar -xf - -C $W"
done
echo "cd $W; \$env:PYTHONUTF8=1; & E:/Miniconda3/envs/whisperx/python.exe -W ignore hear.py$names 2>hear.err; if (\$LASTEXITCODE) { Get-Content hear.err -Tail 15; 'FAILED' }" | pc | tee /tmp/hear.out
if grep -q FAILED /tmp/hear.out; then exit 1; fi
for f in "$@"; do
  scp $O "mypc:$W/$(basename "$f")/heard.tsv" "$f/heard.tsv"
  PYTHONPATH=training .venv/bin/python training/bench.py score "$f" > "${f%/}.pc.log"; tail -1 "${f%/}.pc.log"
done
