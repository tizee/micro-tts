"""Write down with Whisper what every clip says. Runs on the PC with the model that is already there, started by hear.sh.

python hear.py FOLDER...     reads NAME.wav and NAME.txt, writes heard.tsv
"""
import re
import sys
from pathlib import Path
from time import perf_counter

import torch  # Before faster_whisper: it brings the CUDA libraries.
from faster_whisper import WhisperModel

if not torch.cuda.is_available():
    raise SystemExit('No NVIDIA card')
net = WhisperModel('mobiuslabsgmbh/faster-whisper-large-v3-turbo', device='cuda', compute_type='float16', local_files_only=True)
for folder in map(Path, sys.argv[1:]):
    start, lines = perf_counter(), []
    paths = sorted(folder.glob('*.wav'))
    if not paths:
        raise SystemExit(f'{folder} has no clips')
    for p in paths:
        language = 'zh' if re.search('[\u4e00-\u9fff]', p.with_suffix('.txt').read_text(encoding='utf8')) else 'en'
        # The same settings as bench.py read.
        parts, _ = net.transcribe(str(p), language=language, beam_size=1, temperature=0, condition_on_previous_text=False)
        lines.append(f"{p.stem}\t{' '.join(''.join(s.text for s in parts).split())}\n")
    (folder / 'heard.tsv').write_text(''.join(lines), encoding='utf8')
    print(f'{folder.name}: {len(lines)} clips in {perf_counter() - start:.0f} s', flush=True)
