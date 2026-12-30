"""The first Mandarin teacher corpus: text -> Qwen Mix25 -> RVC without an index. VoxCPM2 replaced it.

PYTHONPATH=training .cache/mlx/bin/python experiments/first_corpus.py speak
PYTHONPATH=training .venv/bin/python experiments/first_corpus.py convert /path/to/tomorin

Both stages resume from the files already in runs/corpus.
"""

import argparse
import json
from pathlib import Path

from corpus import MEDIAN_F0, ROOT, SECONDS_PER_SYLLABLE, rows, syllables, transcribe

CHECKED = ROOT / 'checked.jsonl'
SEEDS = (42, 43)
MAX_TOKENS = 200  # 16 s at 12.5 Hz. The teacher sometimes never stops by itself.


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
    import soundfile as sf
    import torch
    from transformers import HubertModel

    from rmvpe import ASSETS, pitch_session
    from rvc_compare import analyze, convert, load_generator

    target = ROOT / 'target'
    target.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    net = load_generator(folder / 'tomorin.pth')
    encoder = HubertModel.from_pretrained(ASSETS / 'hubert_base', local_files_only=True).eval()
    session = pitch_session()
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('speak').add_argument('--limit', type=int)
    sub.add_parser('convert').add_argument('folder', type=Path)
    args = parser.parse_args()
    if args.mode == 'speak':
        speak_all(args.limit)
    else:
        convert_all(args.folder)


if __name__ == '__main__':
    main()
