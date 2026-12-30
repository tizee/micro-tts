"""Short status phrases: accepted sound (bi-pitch) against round two (bi3)."""
import numpy as np, soundfile as sf, torch, acoustic as a, vocoder
from pathlib import Path
o = Path('runs/acoustic/bi3/short'); o.mkdir(exist_ok=True); voc = vocoder.load_int8(); gap = np.zeros(9600)
T = ['代码改了三行。', '测试完成了。', '草稿写完了。', '共有三个。', '服务器重启了。', '构建失败了。', '警告有两个。', '日志太长了。']
for tag, m in (('1-before', 'bi-pitch'), ('2-after', 'bi3')):
    net = vocoder.load_int8(a.Acoustic(), Path(f'runs/acoustic/{m}/tomorin-text.npz')).eval(); y = []
    for t in T: x = a.synthesize(t, net, voc).numpy(); y += [x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), gap]
    sf.write(o / f'{tag}.wav', np.concatenate(y), 24000)
(o / 'text.txt').write_text('\n'.join(T))
