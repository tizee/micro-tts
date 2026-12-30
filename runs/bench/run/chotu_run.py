import sys, time, numpy as np, soundfile as sf
from pathlib import Path
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path
rows=[l.split('\t') for l in Path('runs/bench/en.tsv').read_text().splitlines()]
p=get_onnx_model_path('int8_all'); print('model bytes',Path(p).stat().st_size)
t=OnnxBackend(model_path=p,vocab_path=get_vocab_path()); v=get_voice_path('af_heart'); t.synthesize('Warm up.',voice='af_heart',voice_path=v)
d=s=0
for n,x in rows:
    a=time.perf_counter(); y=np.asarray(t.synthesize(x,voice='af_heart',voice_path=v)); s+=time.perf_counter()-a; d+=len(y)/24000
    sf.write(f'runs/bench/chotu-en/{n}.wav',y,24000); Path(f'runs/bench/chotu-en/{n}.txt').write_text(x)
print(f'{len(rows)} sentences {d:.1f}s audio in {s:.2f}s = {d/s:.0f}x realtime, includes G2P')
