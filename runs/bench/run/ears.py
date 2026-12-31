"""Write down what every clip says with other recognizers than Whisper. Runs on the CPU of the PC, next to a training.

python ears.py MODEL FOLDER...     MODEL is fire (FireRedASR2-AED) or qwen (Qwen3-ASR 0.6B). Writes FOLDER/heard-MODEL.tsv
"""
import sys
from pathlib import Path
from time import perf_counter

import sherpa_onnx
import soundfile as sf

HOME = Path('D:/tiny-tts/asr')
FIRE, QWEN = (HOME / f'sherpa-onnx-{n}' for n in (
    'fire-red-asr2-zh_en-int8-2026-02-26', 'qwen3-asr-0.6B-int8-2026-03-25'))
R, threads, name = sherpa_onnx.OfflineRecognizer, 8, sys.argv[1]
if name == 'fire':
    net = R.from_fire_red_asr(encoder=str(FIRE / 'encoder.int8.onnx'), decoder=str(FIRE / 'decoder.int8.onnx'),
                              tokens=str(FIRE / 'tokens.txt'), num_threads=threads)
elif name == 'qwen':
    net = R.from_qwen3_asr(conv_frontend=str(QWEN / 'conv_frontend.onnx'), encoder=str(QWEN / 'encoder.int8.onnx'),
                           decoder=str(QWEN / 'decoder.int8.onnx'), tokenizer=str(QWEN / 'tokenizer'), num_threads=threads)
else:
    raise SystemExit(__doc__)
for folder in map(Path, sys.argv[2:]):
    start, lines = perf_counter(), []
    paths = sorted(folder.glob('*.wav'))
    if not paths:
        raise SystemExit(f'{folder} has no clips')
    for p in paths:
        x, rate = sf.read(p, dtype='float32', always_2d=True)
        s = net.create_stream()
        s.accept_waveform(rate, x.mean(axis=1))
        net.decode_stream(s)
        lines.append(f"{p.stem}\t{' '.join(s.result.text.split())}\n")
    (folder / f'heard-{name}.tsv').write_text(''.join(lines), encoding='utf8')
    print(f'{name} {folder.name}: {len(lines)} clips in {perf_counter() - start:.0f} s', flush=True)
