"""Round two (bi3) against round three, both with the new dictionary: third tones in a row, polyphones, English."""
import numpy as np, soundfile as sf, torch, acoustic as a, vocoder
from pathlib import Path
o = Path('runs/acoustic/round3/listen'); o.mkdir(exist_ok=True); voc = vocoder.load_int8(); gap = np.zeros(9600)
SETS = {'1-sandhi': ['你好，我可以帮你整理。', '老板想请你早点把表格给我。', '请你检查一下所有手稿。'],
        '2-status': ['服务器重启了。', '日志太长了。', '测试完成了。', '共有三个警告。', '登录失败了，请重新登录。'],
        '3-english': ['The build failed, please check the log.', 'Your meeting starts in ten minutes.'],
        '4-mixed': ['我把代码推到 GitHub 了，请你看一下 pull request。', 'Docker 重启以后，API 恢复正常。']}
for tag, m in (('a-round2', 'runs/acoustic/tomorin-text.bin'), ('b-round3', 'runs/acoustic/round3/tomorin-text.bin')):
    net = vocoder.load_int8(a.Acoustic(), Path(m)).eval()
    for name, T in SETS.items():
        y = []
        for t in T: x = a.synthesize(t, net, voc).numpy(); y += [x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), gap]
        sf.write(o / f'{name}-{tag}.wav', np.concatenate(y), 24000); (o / f'{name}-{tag}.txt').write_text(' '.join(T))
        if tag[0] == 'a': print(name, [[p for p in a.phonemes(t)] for t in T][:1])
