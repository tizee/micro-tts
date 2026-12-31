"""Blind pairs of the voice in use and a pair from joint.py. Every text comes twice, once in each order.

PYTHONPATH=training:runs/bench/run .venv/bin/python runs/bench/run/joint_blind.py NAME

A listener who always picks the second voice gives one vote to each. The order is only in key.txt.
"""
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import acoustic
from joint_judge import pair

TEXTS = [['早上好，昨晚睡得好吗？', '别着急，我会一直陪着你把它做完。'],
         ['备份失败了。', '权限不够。', '共有三个。', '更新完成了。'],
         ['The report is ready, take a look when you have time.', 'Good morning, did you sleep well?'],
         ['Apple 的新电脑明天发布。', '这个 issue 已经关掉了。', 'Python 的版本太旧了。'],
         ['窗外下着小雨，街上的人慢慢少了，我想和你一起听一会儿歌。'],
         ['你先把 branch 推上去，我晚点再 review。', 'Docker 又起不来了，看看 log 吧。', '晚上想看 Netflix，还是听 podcast？']]

name = sys.argv[1]
out = Path('runs/joint') / name / 'blind'
out.mkdir(exist_ok=False)
said = {}
for tag in ('now', name):
    net, voice = pair(tag)
    for k, lines in enumerate(TEXTS):
        parts = []
        for line in lines:
            x = acoustic.synthesize(line, net, voice).numpy()
            parts += [x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), np.zeros(9600)]
        said[tag, k] = np.concatenate(parts)
        if not np.isfinite(said[tag, k]).all():
            raise ValueError(f'{tag} {k} is broken')

rng = random.SystemRandom()
first = [(k, *rng.sample(['now', name], 2)) for k in range(len(TEXTS))]
second = [(k, b, a) for k, a, b in first]
rng.shuffle(first)
while True:
    rng.shuffle(second)
    if first[-1][0] != second[0][0]:  # Never the same text twice in a row.
        break
key = []
for i, (k, a, b) in enumerate(first + second, 1):
    y = np.concatenate([said[a, k], np.zeros(19200), said[b, k]])
    sf.write(out / f'{i:02d}.wav', y, 24000)
    key.append(f'{i:02d}\t{k + 1}\t{a}\t{b}')
    print(f'{i:02d}.wav {len(y) / 24000:.1f} s  {" / ".join(TEXTS[k])}')
(out / 'key.txt').write_text('\n'.join(key) + '\n')
