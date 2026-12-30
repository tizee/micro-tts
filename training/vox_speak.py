"""Read a list of sentences with VoxCPM2 in the voice of a recording. Needs an NVIDIA card and the model in the folder voxcpm2.
Resumes from existing files.

vox/Scripts/python.exe vox_speak.py texts.tsv ref.wav out --seed 42 [--ids retry.txt]
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from voxcpm import VoxCPM
from voxcpm.model.voxcpm2 import LoRAConfig

_attention = F.scaled_dot_product_attention


def grouped_attention(query, key, value, *args, enable_gqa=False, **kwargs):
    # PyTorch 2.3 lacks enable_gqa, which only repeats key and value heads.
    if enable_gqa and key.shape[-3] != query.shape[-3]:
        repeat = query.shape[-3] // key.shape[-3]
        key, value = key.repeat_interleave(repeat, dim=-3), value.repeat_interleave(repeat, dim=-3)
    return _attention(query, key, value, *args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('texts', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--ids', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--lora', help='Folder from vox_lora.py')
    args = parser.parse_args()
    rows = [line.split('\t') for line in args.texts.read_text(encoding='utf8').splitlines()]
    if args.ids:
        wanted = set(args.ids.read_text().split())
        rows = [row for row in rows if row[0] in wanted]
    args.out.mkdir(parents=True, exist_ok=True)
    if torch.__version__ < '2.5':
        F.scaled_dot_product_attention = grouped_attention
    # Release 2.0.3 does not read lora_config.json by itself.
    lora = LoRAConfig(**json.loads(Path(args.lora, 'lora_config.json').read_text())['lora_config']) if args.lora else None
    # torch.compile does not support Python 3.12 in PyTorch 2.3.
    model = VoxCPM.from_pretrained('voxcpm2', load_denoiser=False, optimize=False,
                                    lora_config=lora, lora_weights_path=args.lora)
    rate, start, total = model.tts_model.sample_rate, perf_counter(), 0
    for i, (name, text) in enumerate(rows[:args.limit], 1):
        path = args.out / f'{name}.wav'
        if path.exists():
            continue
        torch.manual_seed(args.seed)
        audio = model.generate(text=text, reference_wav_path=str(args.reference), cfg_value=2.0, inference_timesteps=args.steps)
        if not np.isfinite(audio).all() or abs(audio).max() < 1e-3:
            print(f'invalid {name}', flush=True)
            continue
        sf.write(path, audio, rate)
        total += len(audio) / rate
        if i % 10 == 0:
            print(f'{i}/{len(rows)} {total:.0f}s audio in {perf_counter()-start:.0f}s', flush=True)
    print('FINISHED', len(list(args.out.glob('*.wav'))), f'{total:.0f}s audio in {perf_counter()-start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
