"""Zero-shot Mandarin from the dry recording with GPT-SoVITS. Runs on the PC.

Run with the working directory set to the GPT-SoVITS checkout:
.venv/Scripts/python.exe D:/tiny-tts/gsv/gsv_compare.py D:/tiny-tts/gsv
"""

import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'GPT_SoVITS')]
from TTS_infer_pack.TTS import TTS, TTS_Config

# Singing in Japanese blurred the Mandarin consonants, so the approved Mandarin clip
# B leads. In the mixed setup, real recordings only contribute timbre.
SPOKEN = '早上好。今天的测试已经全部通过了，要听详细报告吗？'
REFERENCES = ('B', 'mixed', 'ref14', 'ref727')  # The words of ref14 and ref727 stand in a .txt file beside the sound.
TEXTS = {
    'evening': '晚上好。文件备份已经完成了，今天辛苦了，早点休息吧。',
    'review': '今天的代码检查已经完成。还有两个警告，需要我帮你看一下吗？',
    'spoon': '麻烦了，请给我一把汤勺好吗？',
    'robe': '生命是一袭华美的袍子，爬满了虱子。',
}


def main():
    folder = Path(sys.argv[1])
    out = folder / 'out'
    out.mkdir(exist_ok=True)
    # Fine-tuned checkpoints are named like tomorin_e8_s168.pth.
    tuned = {f"tuned{p.stem.split('_')[1]}": p for p in sorted(Path('SoVITS_weights_v2ProPlus').glob('tomorin_e*.pth'))}
    for version in ('v5dev', 'v2ProPlus', *tuned):
        if len(sys.argv) > 2 and sys.argv[2] == 'tuned' and version not in tuned:
            continue
        base = 'v2ProPlus' if version in tuned else version
        config = dict(TTS_Config.default_configs[base], device='cuda', is_half=True)
        if version in tuned:
            config['vits_weights_path'] = tuned[version].as_posix()
        tts = TTS(TTS_Config({'custom': config}))
        for ref in REFERENCES:
            if len(sys.argv) > 3 and ref not in sys.argv[3:]:
                continue
            if ref == 'mixed' and base != 'v2ProPlus':
                continue  # Only the v2 family can blend several timbre references.
            main_ref = 'B' if ref == 'mixed' else ref
            prompt = SPOKEN if main_ref == 'B' else (folder / f'{ref}.txt').read_text(encoding='utf8').strip()
            extra = [str(folder / f'{n}.wav') for n in ('ref14', 'ref727')] if ref == 'mixed' else []
            for name, text in TEXTS.items():
                start = perf_counter()
                chunks = list(tts.run(dict(
                    text=text, text_lang='zh', prompt_text=prompt, prompt_lang='zh' if main_ref == 'B' else 'ja',
                    ref_audio_path=str(folder / f'{main_ref}.wav'), aux_ref_audio_paths=extra,
                    text_split_method='cut0',
                    seed=42, use_flash_attention=False, use_cuda_graph=False)))
                rate = chunks[0][0]
                audio = np.concatenate([c[1] for c in chunks])
                audio = audio.astype('f4') / (32768 if audio.dtype == np.int16 else 1)
                if not np.isfinite(audio).all() or abs(audio).max() < 1e-3:
                    raise ValueError(f'Invalid synthesis: {version} {ref} {name}')
                sf.write(out / f'{version}-{ref}-{name}.wav', audio, rate)
                print(f'DONE {version} {ref} {name} {len(audio)/rate:.2f}s in {perf_counter()-start:.2f}s')
        del tts
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
