"""The vocoder in use against the one from match.py, both with the text network in use.

PYTHONPATH=training .venv/bin/python runs/bench/run/match_judge.py

Says the public test sentences to runs/seed/match-*, with the same code as exam.py made round3-*. Then writes blind
pairs: each file holds the same lines twice, first voice then second voice. The order is only in key.txt.
"""
import random
from pathlib import Path

import numpy as np
import soundfile as sf

import acoustic as a
import vocoder

OUT = Path('runs/vocoder/match/blind')
SETS = [['早上好，昨晚睡得好吗？', '别着急，我会一直陪着你把它做完。'],
        ['备份失败了。', '权限不够。', '共有三个。', '更新完成了。'],
        ['The report is ready, take a look when you have time.', 'Good morning, did you sleep well?'],
        ['Apple 的新电脑明天发布。', '这个 issue 已经关掉了。', 'Python 的版本太旧了。'],
        ['窗外下着小雨，街上的人慢慢少了，我想和你一起听一会儿歌。'],
        ['四十四只石狮子守在寺前，师傅说这事是真的。', '请先吃饭，七点钟去车站取车票。']]


def norm(x):
    return x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max())


net = vocoder.load_int8(a.Acoustic(), a.VOICE)
voices = {'now': vocoder.load_int8(), 'match': vocoder.load_int8(path=Path('runs/vocoder/match/tomorin.bin'))}
say = lambda text, tag: norm(a.synthesize(text, net, voices[tag]).numpy())

for name in ('zh400', 'en200'):
    o = Path(f'runs/seed/match-{name}')
    o.mkdir(exist_ok=True)
    for i, t in enumerate(Path(f'runs/seed/{name}.txt').read_text().splitlines()):
        try:
            a.phonemes(t)
        except ValueError as e:
            print(f'NOT READ {name} {i:03d}: {e}', flush=True)
            continue
        sf.write(o / f'{i:03d}.wav', say(t, 'match'), 24000)
        (o / f'{i:03d}.txt').write_text(t)

OUT.mkdir(parents=True, exist_ok=True)
rng, key = random.Random(), []
for k, lines in enumerate(SETS, 1):
    order = rng.sample(list(voices), 2)
    parts = []
    for tag in order:
        for line in lines:
            parts += [say(line, tag), np.zeros(9600)]
        parts.append(np.zeros(19200))
    y = np.concatenate(parts)
    if not np.isfinite(y).all():
        raise ValueError(f'Pair {k} is broken')
    sf.write(OUT / f'{k}.wav', y, 24000)
    key.append(f'{k}\t{order[0]}\t{order[1]}')
    print(f'{k}.wav {len(y) / 24000:.1f} s')
(OUT / 'key.txt').write_text('\n'.join(key) + '\n')
(OUT / 'texts.txt').write_text('\n'.join(f'{k}\t' + ' / '.join(s) for k, s in enumerate(SETS, 1)) + '\n')
