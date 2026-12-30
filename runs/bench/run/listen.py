import sys; sys.path.insert(0, 'training')
import numpy as np, soundfile as sf, torch, acoustic as a, vocoder
from pathlib import Path
n, v = vocoder.load_int8(a.Acoustic(), Path('runs/acoustic/bi1/tomorin-text.npz')).eval(), vocoder.load_int8()
T = {'zh1': '早上好，今天有三个会议，第一个在十点开始。', 'zh2': '我已经把文件整理好了，你有空的时候看一下吧。', 'en1': 'Good morning. You have three meetings today, and the first one starts at ten.',
     'en2': 'The colony rotated at just the right speed to simulate gravity.', 'en3': 'I finished the report, so you can take a break now.', 'mix1': '我刚刚检查了 GitHub，新的 pull request 已经准备好了。', 'mix2': '这个 bug 是昨天出现的，要不要我先 debug 一下？'}
for k, t in T.items():
    with torch.inference_mode(): x = a.synthesize(t, n, v).numpy()
    sf.write(f'runs/acoustic/bi1/listen/{k}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000); Path(f'runs/acoustic/bi1/listen/{k}.txt').write_text(t)
