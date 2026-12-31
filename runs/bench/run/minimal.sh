#!/bin/bash
# Whisper on the PC chooses between two texts for every clip of runs/seed/NAME-minimal. minimal.sh NAME...   see minimal.py
set -eo pipefail
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
cd "$(dirname "$0")/../../.."; W=D:/tiny-tts/minimal
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
echo "Remove-Item $W -Recurse -Force -ErrorAction SilentlyContinue; New-Item -ItemType Directory -Force $W | Out-Null" | pc
scp $O runs/bench/run/minimal_score.py runs/seed/minimal.tsv mypc:$W/
names=; for n in "$@"; do
  names="$names $n-minimal"
  COPYFILE_DISABLE=1 tar -cf - -C runs/seed "$n-minimal" | ssh -T $O mypc "tar -xf - -C $W"
done
echo "cd $W; \$env:PYTHONUTF8=1; & E:/Miniconda3/envs/whisperx/python.exe -W ignore minimal_score.py$names 2>err.txt; if (\$LASTEXITCODE) { Get-Content err.txt -Tail 15 }" | pc
for n in "$@"; do scp $O "mypc:$W/$n-minimal/score.tsv" "runs/seed/$n-minimal/"; done
