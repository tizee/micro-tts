"""Give the right text and the text with the other word a score for every clip. Runs on the PC, started by minimal.sh.

python minimal_score.py FOLDER...     reads minimal.tsv and NAME.wav, writes FOLDER/score.tsv: clip, log P(right), log P(other)
"""
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch  # Before faster_whisper: it brings the CUDA libraries.
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio, pad_or_trim
from faster_whisper.tokenizer import Tokenizer

if not torch.cuda.is_available():
    raise SystemExit('No NVIDIA card')
net = WhisperModel('mobiuslabsgmbh/faster-whisper-large-v3-turbo', device='cuda', compute_type='float16', local_files_only=True)
words = {k: Tokenizer(net.hf_tokenizer, True, task='transcribe', language=k) for k in ('zh', 'en')}
rows = [line.split('\t') for line in Path('minimal.tsv').read_text(encoding='utf8').splitlines()]
for folder in map(Path, sys.argv[1:]):
    start, lines = perf_counter(), []
    for clip, *_, right, other in rows:
        if not (folder / f'{clip}.wav').exists():
            continue
        sound = net.encode(pad_or_trim(net.feature_extractor(decode_audio(str(folder / f'{clip}.wav')))))
        score, speak = [], words['zh' if re.search('[\u4e00-\u9fff]', right) else 'en']
        for text in (right, other):
            found = net.model.align(sound, speak.sot_sequence, [speak.encode(text)], 3000)[0]
            score.append(float(np.log(np.maximum(found.text_token_probs, 1e-10)).sum()))
        lines.append(f'{clip}\t{score[0]:.4f}\t{score[1]:.4f}\n')
    (folder / 'score.tsv').write_text(''.join(lines), encoding='utf8')
    print(f'{folder.name}: {len(lines)} clips in {perf_counter() - start:.0f} s', flush=True)
