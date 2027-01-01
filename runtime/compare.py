"""Hold the Rust runtime against the Python code it copies.

PYTHONPATH=training .venv/bin/python runtime/compare.py text     every phone, on real sentences and on random hard text
PYTHONPATH=training .venv/bin/python runtime/compare.py sound    spectrum, pitch and samples, without the random breath
"""

import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import acoustic
from vocoder import fill, inputs, load_int8

PIECES = ('0 1 2 2 3 5 05 10 12 20 24 30 59 60 100 101 1000 1010 2000 2026 12345 10010 200000 1,234 12,34 1,2345 2,000,000 100000000 '
          '13800138000 1234567890123 1.5 0.05 3.14159 1.2.3 v2.0.1 V1.0 . .. ... … …… —— - -- – ~ ～ / : : :: % % ° °C ℃ ms s min mins h kg km cm mm m '
          '年 月 日 号 个 第 第2 2个 点 分 秒 台 倍 一 不 不是 一个 一样 十一 一月 星期一 地 慢慢地 高高兴兴地 重启 太长了 银行 行 长大 调 得 了 都 '
          'A a A B API GPU OK README NASA U.S. I I\'m it\'s API\'s boss\'s DON\'T don’t ’ ‘ “ ” " \' ` * # _ a_b x-ray and/or v V hello Room Docker '
          'issue cache tomorin qwen zzzzq strengths antidisestablishmentarianism ， 。 ！ ？ 、 ； ： , ! ? ; ( ) （ ） [ ] 【 】 《 》 １２ ３.５ 岤 é + = $ ¥ ￥ € £ $2 ¥1.50 $3.05 £0.01 12.00 & @ × → | • ▪ · 「 」 ㎡ °F g L ml kcal m/s /h /天 / 次/ 元 元/ 万 亿 million AM PM am p.m. G1234 A2039 CA-981 SF 010-62345678 138-0013-8000 400-820-8820 号 码 验证码 是 为 3/4 12/25 5/3 120/80 1/2 0/5 24/7 2026/1/5 2026-13-40 98年 08年 26年 10年 底 代 前 年3月 到 2到3 2-3 1000+ + ~5 ~~ -5 - https://a.com/b?c=1. http:// www.x.cn 链接 网址： [文](http://a.b/c) ![x](y) example.com a@b.co Dr. Mrs. vs. U.S. e.g. notes.txt m² m2 km² cm³ m³ s² ² ³ ¹⁰ ^2 ^10 kWh W V 1V1 GHz MB/s mg/L mg /kg /km L/100km μm µg Ω ℉ mAh dB t k w W+ 15k 1.5k 4k 视频 0.05k 屏 ± ≈ ≠ ≥ ≤ > < >= <= -> => ÷ √ π ∞ ‰ 3:2 78:96 1:10 9：30 28：16 2-1 比分 比例 获胜 领先 1\'30" 拨打 打 热线 110 119 或 和 400 800 820 8820 4008208820 +86 138 0013 8000 多 几 2026.12.31 1999.13.1 2026/12 2003/04 赛季 1990s 1450s 192.168.1.1 C# C++ A+ No.1 NO. Ⅲ Ⅻ ⅳ ① ⑳ · ′ ″ 岁 首 年级 元 -5~-3 ℃~ 北京-上海 COVID-19 x= =- Ａ ＋ ％ ／ － ＠ －5 half').split()


def phones(texts, *folder):
    """What both sides say for every text. Errors count as the same whatever the words."""
    with tempfile.NamedTemporaryFile('w', suffix='.txt') as f:
        f.write('\n'.join(texts))
        f.flush()
        out = subprocess.run([Path(__file__).parent / 'target/release/examples/stages', f.name, *folder],
                             capture_output=True, text=True, check=True).stdout
    return ['ERROR' if line.startswith('ERROR') else line for line in out.splitlines()]


def expected(text):
    try:
        out = acoustic.phonemes(text)
    except ValueError:
        return 'ERROR'
    return ' '.join(f'{s}:{t}' for s, t, _ in out) if len(out) > 1 else 'ERROR'  # Python speaks an empty text as noise.


def compare_text():
    rng = random.Random(7)
    real = [t for f in ('zh400', 'en200', 'hard100') for t in Path(f'runs/seed/{f}.txt').read_text().splitlines()]
    real += [line.split('\t')[1] for line in Path('runs/corpus4/texts.tsv').read_text().splitlines()]
    real += [line.split('\t')[1] for line in open('runs/cpp/labels.tsv')][::4]
    words = [w for w in {line.split()[0].split('(')[0] for line in open('runs/en/cmudict.dict')} if re.fullmatch("[a-z']+", w)]
    words = rng.sample(sorted(words), 20_000)
    odd = [''.join(rng.choice(PIECES) + rng.choice(['', '', ' ']) for _ in range(rng.randint(1, 8))) for _ in range(200_000)]
    for name, texts in (('real sentences', real), ('English words', words), ('random hard text', odd)):
        bad = [(t, a, b) for t, a, b in zip(texts, map(expected, texts), phones(texts), strict=True) if a != b]
        print(f'{name}: {len(texts)} texts, {len(bad)} differ')
        for t, a, b in bad[:12]:
            print(f'  {t!r}\n    python {a}\n    rust   {b}')


@torch.inference_mode()
def compare_sound():
    texts = [t for f, n in (('zh399', 60), ('en200', 40), ('hard100', 10)) for t in Path(f'runs/seed/{f}.txt').read_text().splitlines()[:n]]
    texts = [t for t in texts if expected(t) != 'ERROR'] + ['嗯。', '好', 'OK', '是，不是！']
    net, voice, rows = load_int8(acoustic.Acoustic(), acoustic.VOICE), load_int8(), []
    with tempfile.TemporaryDirectory() as folder:
        phones(texts, folder)
        for i, text in enumerate(texts):
            x, frames = acoustic.plan(acoustic.phonemes(text), net)
            index, place = acoustic.expand(frames)
            mel, pitch, voiced = net.decode(x, index[None], place[None])
            hz = 300 * torch.exp(pitch[0] / 4) * (voiced[0] > 0)
            sound = voice(inputs(mel, fill(hz)[None], (hz > 0).float()[None]))[0].numpy()
            mine = {k: np.fromfile(f'{folder}/{i}.{k}', 'f4') for k in ('mel', 'hz', 'sound')}
            if len(mine['hz']) != len(hz) or len(mine['sound']) != len(sound):
                raise SystemExit(f'{text}: {len(mine["hz"])} frames, Python has {len(hz)}')
            error = mine['sound'] - sound
            rows.append((abs(mine['mel'].reshape(-1, 80).T - mel[0].numpy()).max(), abs(mine['hz'] - hz.numpy()).max(),
                         10 * np.log10((sound**2).sum() / (error**2).sum())))
    mel, hz, clean = map(np.array, zip(*rows))
    print(f'{len(texts)} texts, same frame counts. Largest difference: mel {mel.max():.1e}, pitch {hz.max():.1e} Hz. '
          f'Sound against difference: median {np.median(clean):.0f} dB, worst {clean.min():.0f} dB')


def rust_noise(n):
    """SplitMix64 and Box-Muller, so PyTorch and Rust get the same air source."""
    z = np.arange(1, 2 * n + 1, dtype=np.uint64) * 0x9E3779B97F4A7C15 + 42
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    u, v = (((z ^ (z >> 31)) >> 40).astype('f') / 16777216.).reshape(-1, 2).T
    return torch.from_numpy(np.sqrt(-2 * np.log(1 - u)) * np.cos(2 * np.pi * v))[None]


@torch.inference_mode()
def compare_ddsp():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
    from ddsp import HOP, OUT, SourceFilter
    from ddsp_listen import CONTROLS, tuning

    torch.set_num_threads(1)
    model = load_int8(SourceFilter(), OUT / 'filter.bin')
    texts = ['早上好！', 'Good morning.', '请打开 Docker，然后检查 API。', '四是四，十是十。', '今天气温二十五度。']
    ratios = []
    with tempfile.TemporaryDirectory() as folder:
        phones(texts, folder, 'ddsp')
        for i, text in enumerate(texts):
            mel, f0, got = [torch.from_numpy(np.fromfile(f'{folder}/{i}.{k}', 'f4')) for k in ('mel', 'hz', 'sound')]
            hz, voiced = fill(f0)[None], (f0 > 0).float()[None]
            pitch = tuning(hz, voiced, {k: bounds[2] for k, bounds in CONTROLS.items()})
            noise = rust_noise((len(f0) - 1) * HOP)
            y = model(mel.reshape(-1, 80).T[None], hz, voiced, pitch=pitch, noise=noise)[0]
            y *= min(0.12 / y.square().mean().sqrt(), 0.95 / y.abs().max())
            ratio = 20 * torch.log10(y.norm() / (y - got).norm())
            if not ratio > 35:
                raise ValueError(f'{text}: only {ratio:.1f} dB')
            ratios.append(float(ratio))
    print(f'{len(texts)} DDSP waveforms on identical frames and noise: worst {min(ratios):.1f} dB')


if __name__ == '__main__':
    {'text': compare_text, 'sound': compare_sound, 'ddsp': compare_ddsp}[sys.argv[1]]()
