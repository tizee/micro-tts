"""Score folders of speech with one fixed ruler. Each folder holds NAME.wav and NAME.txt.

.cache/chotu/venv/bin/python training/bench.py mos FOLDER...     UTMOS, only comparable for the same voice and text
.cache/mlx/bin/python training/bench.py read FOLDER...           pronunciation error rate by Whisper read-back
.venv/bin/python training/bench.py score FOLDER...               the same from heard.tsv, which runs/bench/run/hear.sh makes on a PC
"""

import re
import sys
from pathlib import Path


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def units(text):
    """Toneless pinyin for Chinese, lower-case words for English. Homophones count as correct."""
    from pypinyin import lazy_pinyin

    from frontend import normalize
    if not re.search(r'[\u4e00-\u9fff]', text):
        return re.findall(r"[a-z0-9']+", text.lower().replace('\u2019', "'"))
    out = []
    for part in re.findall(r'[\u4e00-\u9fff]+|[A-Za-z]+', normalize(text)):
        out += [part.lower()] if part.isascii() else lazy_pinyin(part)
    return out


def read(folder, heard=None):
    if heard is None:
        import mlx_whisper
    wrong = total = perfect = 0
    paths = sorted(folder.glob('*.wav'))
    for path in paths:
        text = path.with_suffix('.txt').read_text().strip()
        language = 'zh' if re.search(r'[\u4e00-\u9fff]', text) else 'en'
        said = heard[path.stem] if heard is not None else mlx_whisper.transcribe(
            str(path), language=language, temperature=0, condition_on_previous_text=False,
            path_or_hf_repo='mlx-community/whisper-large-v3-turbo')['text']
        want, got = units(text), units(said)
        miss = edits(want, got)
        wrong, total, perfect = wrong + miss, total + len(want), perfect + (not miss)
        if miss:
            print(f'  {path.stem} {miss}/{len(want)} {text} -> {said.strip()}')
    print(f'{folder}: error {wrong / total:.1%} ({wrong}/{total}), perfect sentences {perfect}/{len(paths)}', flush=True)


def mos(folders):
    import numpy as np
    import soundfile as sf
    import torch
    judge = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)
    for folder in folders:
        scores = []
        for path in sorted(folder.glob('*.wav')):
            x, rate = sf.read(path, dtype='float32')
            with torch.inference_mode():
                scores.append(float(judge(torch.from_numpy(x)[None], rate)))
        s = np.array(scores)
        print(f'{folder}: UTMOS {s.mean():.2f} +- {1.96 * s.std(ddof=1) / len(s) ** 0.5:.2f} (min {s.min():.2f}, n={len(s)})', flush=True)


if __name__ == '__main__':
    mode, folders = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    if mode == 'mos':
        mos(folders)
    elif mode == 'read':
        for f in folders:
            read(f)
    elif mode == 'score':
        for f in folders:
            read(f, dict(line.split('\t') for line in (f / 'heard.tsv').read_text(encoding='utf8').splitlines()))
    else:
        raise SystemExit(__doc__)
