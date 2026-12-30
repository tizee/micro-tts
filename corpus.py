"""Build the Mandarin teacher corpus: text -> Qwen Mix25 -> RVC without an index.

.cache/mlx/bin/python corpus.py select --count 1500
.cache/mlx/bin/python corpus.py speak
.venv/bin/python corpus.py convert /path/to/tomorin
.cache/mlx/bin/python corpus.py verify

The current teacher is VoxCPM2 (vox_speak.py on the PC). With CORPUS_ROOT=runs/corpus2 its
files go to source/, then run clean and verify:
.venv/bin/python corpus.py clean

Every stage resumes from the files already in runs/corpus. Sentences come from
Tatoeba (CC BY 2.0 FR), exported to runs/corpus/tatoeba.tsv.
"""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get('CORPUS_ROOT', 'runs/corpus'))
TEXTS = ROOT / 'texts.tsv'
CHECKED = ROOT / 'checked.jsonl'
SEEDS = (42, 43)
SECONDS_PER_SYLLABLE = (0.12, 0.45)
MAX_TOKENS = 200  # 16 s at 12.5 Hz. The teacher sometimes never stops by itself.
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


def verify():
    # Conversion can blur consonants, so read the final audio back as well.
    kept = []
    texts = dict(rows())
    paths = sorted((ROOT / 'target').glob('*.wav'))
    for path in paths:
        if buzzes(path.stem):
            print(f'{path.stem} rejected for buzz')
            continue
        text = texts[path.stem]
        heard = transcribe(path, 'zh' if re.search(r'[\u4e00-\u9fff]', text) else 'en')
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


def speak_all(limit):
    import soundfile as sf

    from fast import BASE, load, original_voice, pack, speak, unpack

    source = ROOT / 'source'
    source.mkdir(exist_ok=True)
    done = set()
    if CHECKED.exists():
        done = {json.loads(line)['id'] for line in CHECKED.read_text(encoding='utf8').splitlines()}
    original = original_voice()
    q4 = unpack(pack(original))
    voice = q4 + 0.25 * (original - q4)
    model = load(str(BASE))
    for name, text in rows()[:limit]:
        if name in done:
            continue
        want = syllables(text, tone=False)
        path = source / f'{name}.wav'
        for seed in SEEDS:
            speak(model, 'Chinese', text, name, vector=voice, seed=seed, out=source,
                  max_tokens=MAX_TOKENS)
            pace = sf.info(path).duration / len(want)
            heard = transcribe(path)
            # Compare sounds, not characters, so homophones do not count as misreadings.
            low, high = SECONDS_PER_SYLLABLE
            ok = syllables(heard, tone=False) == want and low < pace < high
            if ok:
                break
        record = dict(id=name, text=text, heard=heard, seed=seed, pace=round(pace, 3), ok=ok)
        with CHECKED.open('a', encoding='utf8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def convert_all(folder):
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    from transformers import HubertModel

    from rvc_compare import ASSETS, analyze, convert, load_generator

    target = ROOT / 'target'
    target.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    net = load_generator(folder / 'tomorin.pth')
    encoder = HubertModel.from_pretrained(ASSETS / 'hubert_base', local_files_only=True).eval()
    session = ort.InferenceSession(str(ASSETS / 'rmvpe.onnx'), providers=['CPUExecutionProvider'])
    for line in CHECKED.read_text(encoding='utf8').splitlines():
        record = json.loads(line)
        output = target / f'{record["id"]}.wav'
        if not record['ok'] or output.exists():
            continue
        with torch.inference_mode():
            analyzed = analyze(ROOT / 'source' / output.name, encoder, session)
            f0 = analyzed[1]
            if not MEDIAN_F0[0] < f0[f0 > 0].median() < MEDIAN_F0[1]:
                print(f'{output.name}: skipped for pitch')
                continue
            audio = convert(net, analyzed)
        rms = np.sqrt(np.mean(audio**2))
        if not np.isfinite(rms) or rms < 1e-5:
            raise ValueError(f'Invalid conversion: {output}')
        sf.write(output, audio * min(0.95 / abs(audio).max(), 0.12 / rms), 40000)


def clean_all():
    import soundfile as sf

    from clean import RATE, clean, load
    from vocoder import pitch_session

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
        elif not MEDIAN_F0[0] < np_median(f0) < MEDIAN_F0[1]:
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
    sub.add_parser('speak').add_argument('--limit', type=int)
    sub.add_parser('convert').add_argument('folder', type=Path)
    sub.add_parser('verify')
    sub.add_parser('clean')
    args = parser.parse_args()
    if args.mode == 'select':
        select(args.count)
    elif args.mode == 'speak':
        speak_all(args.limit)
    elif args.mode == 'verify':
        verify()
    elif args.mode == 'clean':
        clean_all()
    else:
        convert_all(args.folder)


if __name__ == '__main__':
    main()
