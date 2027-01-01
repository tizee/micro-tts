#!/bin/bash
# Whisper on the PC chooses between two texts for every clip. minimal.sh FOLDER...   see minimal.py
# LIST=file names another list than runs/seed/minimal.tsv: the clip comes first, the right and the other text last
set -eo pipefail
O="-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?}"
cd "$(dirname "$0")/../../.."; W=D:/tiny-tts/minimal
pc() { runs/bench/run/pc.sh | tr -d '\r'; }
echo "Remove-Item $W -Recurse -Force -ErrorAction SilentlyContinue; New-Item -ItemType Directory -Force $W | Out-Null" | pc
scp $O runs/bench/run/minimal_score.py mypc:$W/; scp $O "${LIST:-runs/seed/minimal.tsv}" mypc:$W/minimal.tsv
names=; for f in "$@"; do
  n=$(basename "$f"); names="$names $n"
  COPYFILE_DISABLE=1 tar -cf - -C "$(dirname "$f")" "$n" | ssh -T $O mypc "tar -xf - -C $W"
done
echo "cd $W; \$env:PYTHONUTF8=1; & E:/Miniconda3/envs/whisperx/python.exe -W ignore minimal_score.py$names 2>err.txt; if (\$LASTEXITCODE) { Get-Content err.txt -Tail 15 }" | pc
for f in "$@"; do scp $O "mypc:$W/$(basename "$f")/score.tsv" "$f/"; done
