"""Render the 48 short Mandarin sentences. short.py MODEL.npz OUT"""
import re, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
import acoustic as a, vocoder
S = re.search(r"S='''(.*?)'''", open('/tmp/start.py').read(), re.S)[1].split()
net, voc = vocoder.load_int8(a.Acoustic(), Path(sys.argv[1])), vocoder.load_int8()
o = Path(sys.argv[2]); o.mkdir(exist_ok=True)
with torch.inference_mode():
    for i, t in enumerate(S):
        x = a.synthesize(t, net, voc).numpy()
        sf.write(o / f'{i:02d}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000); (o / f'{i:02d}.txt').write_text(t)
