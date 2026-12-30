"""Round three against round four on sentences neither has seen, plus the new teacher. Also likeness to six real clips."""
import sys; sys.path.insert(0, 'runs/bench/run')
import json, re, numpy as np, soundfile as sf, torch, acoustic as a, vocoder
from pathlib import Path
from bright import measure, load
from score import embed
from chain_stats import stats
MIX = '''Apple 的新电脑明天发布。|我想买一台 Apple 的手表。|这个 issue 已经关掉了。|我看了一下，还有五个 issue 没有处理。|先把 cache 清空再试一次。|缓存不对，请删掉旧的 cache。|Docker 没有启动，我来看看。|新版本要在 Docker 里面运行。|GitHub 今天有点慢。|我把链接发到 GitHub 上了。|这个 bug 是昨天出现的。|他修好了三个 bug。|你的 agent 正在休息。|让 agent 帮你写邮件吧。|请审查这个 pull request。|这个 pull request 可以合并了。|server 又挂了，我马上重启。|晚上记得备份 server。|Python 的版本太旧了。|用 Python 写会更简单。|email 已经帮你发出去了。|你有两封新的 email。|明天的 meeting 改到下午了。|这个 token 快要过期了。'''.split('|')
T = dict(l.split('\t') for l in Path('runs/corpus4/texts.tsv').read_text().splitlines())
assert not set(MIX) & set(T.values()), 'a test sentence was used in training'
held = [i for i in Path('runs/corpus4/kept.txt').read_text().split()[-60:] if i[0] != 'x']
short = re.search(r"S='''(.*?)'''", Path('runs/bench/run/start_old.py').read_text(), re.S)[1].split()
print('short sentences also in the corpus:', len(set(short) & set(T.values())))
G = {'zh': [T[i] for i in held if i[0] == '0'], 'en': [T[i] for i in held if i[0] == 'e'], 'mix': [T[i] for i in held if i[0] == 'm'], 'short': short, 'words': MIX}
real = np.mean([embed(load(f"runs/lora/wav/{r['audio']}")) for r in json.load(open('runs/lora/data.json'))['held']], 0); real /= np.linalg.norm(real)
N = 'like F0 HNR<1k 1-2k 2-3.5k 3.5-6k unvoiced% unv.level range sec'.split(); print(f'{"":16s}' + ''.join(f'{q:>10s}' for q in N))
def row(name, X): print(f'{name:16s}' + ''.join(f'{q:10.3f}' if k == 0 else f'{q:10.1f}' for k, q in enumerate(np.nanmean([[embed(x) @ real, measure(x)[8], *stats(x), len(x) / 24000] for x in X], 0))), flush=True)
voc = vocoder.load_int8()
for k, c in (('zh', '0'), ('en', 'e'), ('mix', 'm')): row(f'teacher4 {k}', [load(f'runs/corpus4/target/{i}.wav') for i in held if i[0] == c])
for tag in ('round3', 'round4'):
    net = vocoder.load_int8(a.Acoustic(), Path(f'runs/acoustic/{tag}/tomorin-text.bin')).eval()
    for g, texts in G.items():
        o = Path(f'runs/judge4/{tag}-{g}'); o.mkdir(parents=True, exist_ok=True); X = []
        for i, t in enumerate(texts):
            x = a.synthesize(t, net, voc).numpy(); x = x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()); X.append(x); sf.write(o / f'{i:02d}.wav', x, 24000); (o / f'{i:02d}.txt').write_text(t)
        row(f'{tag} {g}', X)
