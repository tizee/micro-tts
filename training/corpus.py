"""Choose the sentences of a teacher corpus and check what the teacher read.

.venv/bin/python training/corpus.py select --count 1500                      sentences from Tatoeba (CC BY 2.0 FR)
CORPUS_ROOT=runs/corpus4 .venv/bin/python training/corpus.py clean           source/ to target/
CORPUS_ROOT=runs/corpus4 .cache/mlx/bin/python training/corpus.py verify     list the clips to keep in kept.txt
CORPUS_ROOT=runs/corpus4 .venv/bin/python training/corpus.py verify --heard  the same from target/heard.tsv, which runs/bench/run/hear.sh makes on a PC

The teacher, VoxCPM2, reads texts.tsv with vox_speak.py, and its files go to source/.
"""

import argparse
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get('CORPUS_ROOT', 'runs/corpus'))
TEXTS = ROOT / 'texts.tsv'
SECONDS_PER_SYLLABLE = (0.12, 0.45)
MEDIAN_F0 = (195, 380)  # Hz. The listener approved clips from 219 to 357 Hz.


def syllables(text, tone=True):
    from pypinyin import Style, lazy_pinyin
    style = Style.TONE3 if tone else Style.NORMAL
    options = dict(neutral_tone_with_five=True) if tone else {}
    return lazy_pinyin(re.sub(r'\W', '', text), style=style, **options)


def sounds(text):
    """Toneless pinyin and English phones, so homophones compare equal in both languages."""
    from pypinyin import lazy_pinyin

    from frontend import PAUSES, spell, split
    out = []
    for chunk in split(text):
        if chunk not in PAUSES:
            out += [p for p, _ in spell(chunk)] if chunk.isascii() else lazy_pinyin(chunk)
    return out


def select(count):
    texts = set()
    for line in (ROOT / 'tatoeba.tsv').read_text(encoding='utf8').splitlines():
        text = line.split('\t')[2]
        if not re.fullmatch(r'[\u4e00-\u9fff，。！？、]+[。！？]', text):
            continue
        if not 8 <= len(re.sub(r'\W', '', text)) <= 28:
            continue
        try:
            text.encode('gb2312')  # Drop traditional characters.
        except UnicodeEncodeError:
            continue
        texts.add(text)
    pool = {text: set(syllables(text)) for text in sorted(texts)}
    seen, chosen = Counter(), []
    # Greedy coverage: a syllable is worth less each time it has been picked.
    while len(chosen) < count and pool:
        best = max(pool, key=lambda t: sum(0.5 ** seen[s] for s in pool[t]) / len(t) ** 0.5)
        seen.update(pool.pop(best))
        chosen.append(best)
    TEXTS.write_text(''.join(f'{i:05}\t{t}\n' for i, t in enumerate(chosen)), encoding='utf8')
    print(f'{len(chosen)} sentences, {sum(len(syllables(t)) for t in chosen)} syllables, '
          f'{len(seen)} distinct toned syllables, {sum(v >= 3 for v in seen.values())} seen 3+ times')


def rows():
    return [line.split('\t') for line in TEXTS.read_text(encoding='utf8').splitlines()]


def transcribe(path, language='zh'):
    import mlx_whisper
    return mlx_whisper.transcribe(
        str(path), language=language, temperature=0, condition_on_previous_text=False,
        path_or_hf_repo='mlx-community/whisper-large-v3-turbo')['text']


def buzzes(name, limit=0.4):
    """True if RVC turned a breathy sound into a tone, as in the sh of clip 00280."""
    import numpy as np
    import soundfile as sf
    from scipy import signal

    def load(kind):
        x, rate = sf.read(ROOT / kind / f'{name}.wav')
        x = signal.resample_poly(x, 24000, rate) if rate != 24000 else x
        return x, signal.sosfiltfilt(high, x)

    def periodicity(x):
        # Strongest repeat every 2.5 to 14 ms. Breath noise stays near zero.
        c = signal.correlate(x, x)[len(x) - 1:]
        return c[60:336].max() / max(c[0], 1e-9)

    high = signal.butter(4, 2500, 'highpass', fs=24000, output='sos')
    (_, teacher), (audio, converted) = load('source'), load('target')
    floor = 0.15 * np.sqrt(np.mean(audio**2))  # Ignore near-silent pauses.
    return any(
        periodicity(converted[i:i + 1440]) - periodicity(teacher[i:i + 1440]) > limit
        for i in range(0, min(len(teacher), len(converted)) - 1440, 480)
        if np.sqrt(np.mean(audio[i:i + 1440]**2)) > floor)


def verify(from_file=False):
    # Conversion can blur consonants, so read the final audio back as well.
    kept = []
    texts = dict(rows())
    paths = sorted((ROOT / 'target').glob('*.wav'))
    said = dict(line.split('\t') for line in (ROOT / 'target/heard.tsv').read_text(encoding='utf8').splitlines()) if from_file else None
    for path in paths:
        if buzzes(path.stem):
            print(f'{path.stem} rejected for buzz')
            continue
        text = texts[path.stem]
        heard = said[path.stem] if from_file else transcribe(path, 'zh' if re.search(r'[\u4e00-\u9fff]', text) else 'en')
        try:
            same = sounds(heard) == sounds(text)
        except ValueError:  # Whisper wrote something that is not a word.
            same = False
        if same:
            kept.append(path.stem)
        else:
            print(f'{path.stem} {texts[path.stem]} -> {heard}')
    (ROOT / 'kept.txt').write_text('\n'.join(kept) + '\n')
    print(f'kept {len(kept)} of {len(paths)}')


def clean_all(pitch):
    import soundfile as sf

    from clean import RATE, clean, load
    from rmvpe import pitch_session

    target = ROOT / 'target'
    target.mkdir(exist_ok=True)
    texts, session, skipped = dict(rows()), pitch_session(), Counter()
    for path in sorted((ROOT / 'source').glob('*.wav')):
        output = target / path.name
        if output.exists():
            continue
        x, f0 = load(path, session)
        # Every English vowel is one syllable.
        beats = sum(not s.isupper() or s[0] in 'AEIOU' for s in sounds(texts[path.stem]))
        # Count from the first to the last voiced frame: silence at the ends dominates short sentences.
        voiced = (f0 > 0).nonzero()[0]
        pace = (voiced[-1] - voiced[0] + 1) / 100 / beats if len(voiced) else 0
        low, high = SECONDS_PER_SYLLABLE
        if not low < pace < high:
            skipped['pace'] += 1
        elif not pitch[0] < np_median(f0) < pitch[1]:
            skipped['pitch'] += 1
        else:
            sf.write(output, clean(x, f0), RATE)
    print(f'{len(list(target.glob("*.wav")))} cleaned, skipped {dict(skipped)}')


def np_median(f0):
    import numpy as np
    return float(np.median(f0[f0 > 0])) if (f0 > 0).any() else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('select').add_argument('--count', type=int, required=True)
    sub.add_parser('verify').add_argument('--heard', action='store_true')
    sub.add_parser('clean').add_argument('--pitch', type=float, nargs=2, default=MEDIAN_F0, metavar=('LOW', 'HIGH'),
                                         help='Drop clips whose median pitch in Hz is outside')
    args = parser.parse_args()
    if args.mode == 'select':
        select(args.count)
    elif args.mode == 'verify':
        verify(args.heard)
    else:
        clean_all(args.pitch)


if __name__ == '__main__':
    main()
