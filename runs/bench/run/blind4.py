"""Blind pairs: round three against round four. Each file holds the same lines twice, first voice then second voice."""
import random, numpy as np, soundfile as sf, torch, acoustic as a, vocoder
from pathlib import Path
o = Path('runs/acoustic/round4/blind'); o.mkdir(exist_ok=True); voc = vocoder.load_int8()
net = {t: vocoder.load_int8(a.Acoustic(), Path(f'runs/acoustic/{t}/tomorin-text.bin')).eval() for t in ('round3', 'round4')}
SETS = [['早上好，昨晚睡得好吗？', '别着急，我会一直陪着你把它做完。'],
        ['备份失败了。', '权限不够。', '共有三个。', '更新完成了。'],
        ['The report is ready, take a look when you have time.', 'Good morning, did you sleep well?'],
        ['Apple 的新电脑明天发布。', '这个 issue 已经关掉了。', 'Python 的版本太旧了。'],
        ['窗外下着小雨，街上的人慢慢少了，我想和你一起听一会儿歌。'],
        ['新版本要在 Docker 里面运行。', '先把 cache 清空再试一次。', '请审查这个 pull request。']]
used = Path('runs/corpus4/texts.tsv').read_text(); print('used in training:', [t for s in SETS for t in s if t in used])
def norm(x): return x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max())
rng, key = random.Random(20261230), []
for k, lines in enumerate(SETS, 1):
    order = rng.sample(['round3', 'round4'], 2); y = []
    for t in order:
        for line in lines: y += [norm(a.synthesize(line, net[t], voc).numpy()), np.zeros(9600)]
        y.append(np.zeros(19200))
    y = np.concatenate(y); assert np.isfinite(y).all(); sf.write(o / f'{k}.wav', y, 24000); key.append(f'{k}\t{order[0]}\t{order[1]}'); print(k, round(len(y) / 24000, 1), 's')
x, r = sf.read('runs/lora/wav/s01979.wav'); sf.write(o / 'real.wav', norm(x), r)
(o / 'key.txt').write_text('\n'.join(key) + '\n'); (o / 'texts.txt').write_text('\n'.join(f'{k}\t' + ' / '.join(s) for k, s in enumerate(SETS, 1)) + '\n')
