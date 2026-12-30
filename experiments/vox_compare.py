"""Zero-shot Mandarin with VoxCPM2, cloned from the real recording or from clip B.

.cache/vox/bin/python experiments/vox_compare.py
Weights: openbmb/VoxCPM2 revision 7936080b41163874f38610f46f438e2c0757f9fd.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM

OUT = Path('runs/vox/raw')
B = 'runs/rvc/B.wav'
B_TEXT = '早上好。今天的测试已经全部通过了，要听详细报告吗？'
# reference_wav_path needs no transcript, so Japanese lyrics cannot leak into the Mandarin.
VOICES = {
    'real727': dict(reference_wav_path='runs/ref-727.47.wav'),
    'real14': dict(reference_wav_path='runs/ref-14.18.wav'),
    'B': dict(reference_wav_path=B),
    'Bfull': dict(reference_wav_path=B, prompt_wav_path=B, prompt_text=B_TEXT),
}
TEXTS = {
    'review': '今天的代码检查已经完成。还有两个警告，需要我帮你看一下吗？',
    'spoon': '麻烦了，请给我一把汤勺好吗？',
    'evening': '晚上好。文件备份已经完成了，今天辛苦了，早点休息吧。',
    'robe': '生命是一袭华美的袍子，爬满了虱子。',
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = VoxCPM.from_pretrained('.cache/voxcpm2', load_denoiser=False)
    rate = model.tts_model.sample_rate
    for voice, options in VOICES.items():
        for name, text in TEXTS.items():
            torch.manual_seed(42)
            start = perf_counter()
            audio = model.generate(text=text, cfg_value=2.0, inference_timesteps=10, **options)
            if not np.isfinite(audio).all() or abs(audio).max() < 1e-3:
                raise ValueError(f'Invalid synthesis: {voice} {name}')
            sf.write(OUT / f'{voice}-{name}.wav', audio, rate)
            print(f'DONE {voice} {name} {len(audio)/rate:.2f}s in {perf_counter()-start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
