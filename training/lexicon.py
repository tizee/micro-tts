"""How Mandarin characters and English words sound, in about 80 KB.

.venv/bin/python training/lexicon.py build      -> voice/lexicon.bin, from pypinyin (MIT), CMUdict (BSD) and runs/en/g2p/40x4.pt

Mandarin: the usual reading of every character in GB2312 and in the national standard table (names such as 珺),
plus words that read differently, such as 银行.
Polyphones: rules on the neighbouring characters, learned from CPP and mili-yomi-zh (both Apache-2.0).
English: a tiny spelling network, plus the common words it gets wrong.
Third tones stay as written. Only 一 and 不 change here, so the text model must learn the rest from the teacher.
"""

import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

import pack
from vocoder import Block

FILE = Path('voice/lexicon.bin')
WIDTH, BLOCKS, LONGEST = 40, 4, 3
COMMON, EVERYDAY = 20_000, 6000  # English words by frequency that must be right.
WORDS = {  # Missing from CMUdict.
    'config': 'K AH0 N F IH1 G', 'codex': 'K OW1 D EH2 K S', 'refactor': 'R IY0 F AE1 K T ER0', 'wi': 'W AY1', 'fi': 'F AY1',
    'readme': 'R IY1 D M IY2', 'json': 'JH EY1 S AH0 N', 'chatgpt': 'CH AE1 T JH IY2 P IY2 T IY1', 'openai': 'OW2 P AH0 N EY1 AY1',
    'kubernetes': 'K UW2 B ER0 N EH1 T IY0 Z', 'anthropic': 'AE0 N TH R AA1 P IH0 K', 'pytorch': 'P AY1 T AO2 R CH',
    'numpy': 'N AH1 M P AY2', 'cuda': 'K UW1 D AH0', 'nvidia': 'EH0 N V IH1 D IY0 AH0', 'wechat': 'W IY1 CH AE2 T',
    'qwen': 'K W EH1 N', 'npm': 'EH1 N P IY1 EH1 M', 'async': 'EY1 S IH2 NG K', 'webhook': 'W EH1 B HH UH2 K',
    'frontend': 'F R AH1 N T EH2 N D', 'backend': 'B AE1 K EH2 N D', 'login': 'L AO1 G IH2 N', 'plugin': 'P L AH1 G IH2 N',
    'timeout': 'T AY1 M AW2 T', 'repo': 'R IY1 P OW0', 'sudo': 'S UW1 D UW0', 'tomorin': 'T OW0 M OW0 R IY1 N',
    'django': 'JH AE1 NG G OW0', 'airbnb': 'EH1 R B IY2 EH2 N B IY1', 'uber': 'UW1 B ER0', 'gitlab': 'G IH1 T L AE2 B',
    'mysql': 'M AY1 EH2 S K Y UW2 EH1 L', 'postgres': 'P OW1 S T G R EH2 S',
    'postgresql': 'P OW1 S T G R EH2 S K Y UW2 EH1 L', 'sqlite': 'S IY1 K W AH0 L AY2 T', 'redis': 'R EH1 D IH0 S',
    'mongodb': 'M AA1 NG G OW0 D IY2 B IY1', 'nginx': 'EH1 N JH IH0 N EH2 K S', 'terraform': 'T EH1 R AH0 F AO2 R M',
    'vercel': 'V ER0 S EH1 L', 'heroku': 'HH ER0 OW1 K UW0', 'firebase': 'F AY1 ER0 B EY2 S', 'huawei': 'HH W AA1 W EY2',
    'xiaomi': 'SH AW1 M IY2', 'alibaba': 'AE2 L IY0 B AA1 B AH0', 'baidu': 'B AY1 D UW2', 'bytedance': 'B AY1 T D AE2 N S',
    'lenovo': 'L AH0 N OW1 V OW0', 'macos': 'M AE1 K OW2 EH1 S', 'ios': 'AY1 OW2 EH1 S', 'ubuntu': 'UW0 B UH1 N T UW0',
    'vscode': 'V IY1 EH1 S K OW2 D', 'jetbrains': 'JH EH1 T B R EY2 N Z', 'pycharm': 'P AY1 CH AA2 R M',
    'intellij': 'IH2 N T EH1 L IH0 JH EY2', 'xcode': 'EH1 K S K OW2 D', 'laravel': 'L EH1 R AH0 V EH2 L',
    'scipy': 'S AY1 P AY2', 'vite': 'V IY1 T', 'eslint': 'IY1 EH1 S L IH2 N T', 'js': 'JH EY1 EH1 S',
    'jquery': 'JH EY1 K W IH2 R IY0', 'graphql': 'G R AE1 F K Y UW2 EH1 L', 'grpc': 'JH IY1 AA1 R P IY2 S IY1',
    'oauth': 'OW1 AO2 TH', 'ollama': 'OW0 L AA1 M AH0', 'tokenizer': 'T OW1 K AH0 N AY2 Z ER0',
    'metadata': 'M EH2 T AH0 D EY1 T AH0', 'changelog': 'CH EY1 N JH L AO2 G', 'dockerfile': 'D AA1 K ER0 F AY2 L',
    'makefile': 'M EY1 K F AY2 L', 'enum': 'IY1 N AH0 M', 'semaphore': 'S EH1 M AH0 F AO2 R',
    'coroutine': 'K OW1 R UW0 T IY2 N', 'goroutine': 'G OW1 R UW0 T IY2 N', 'navbar': 'N AE1 V B AA2 R',
    'configs': 'K AH0 N F IH1 G Z', 'logins': 'L AO1 G IH2 N Z', 'reinstall': 'R IY2 IH0 N S T AO1 L',
    'kubectl': 'K Y UW1 B K AH0 N T R OW2 L', 'chmod': 'CH AH0 M AA1 D', 'wget': 'D AH1 B AH0 L Y UW0 G EH2 T',
    'tmux': 'T IY1 M AH2 K S', 'zsh': 'Z IY1 SH EH1 L', 'finetune': 'F AY1 N T UW2 N', 'relu': 'R EY1 L UW2',
    'ssh': 'EH1 S EH1 S EY1 CH', 'css': 'S IY1 EH1 S EH1 S', 'https': 'EY1 CH T IY1 T IY1 P IY1 EH1 S',
    'gpt': 'JH IY1 P IY1 T IY1'}
CHECKED = '''pixar pinterest adobe apache kafka hadoop prometheus azure intel amd costco nike chanel honda hyundai debian haskell php lua vue deno
xml csv dns gemma mistral copilot disable disables compile filename schema query popup followup gmail daemon ascii gigabyte terabyte kilobyte
latency throughput'''.split()  # In CMUdict, but rare in the sentences that we count, so the spelling network was never checked.
FIRST, LAST = 0x4E00, 0x9FFF
LETTERS = "abcdefghijklmnopqrstuvwxyz'"
HANZI = [bytes([a, b]).decode('gb2312') for a in range(0xB0, 0xF8) for b in range(0xA1, 0xFF) if a != 0xD7 or b < 0xFA]
# Rules by hand, after the learned ones. a is the character before, b the one after.
HAND = {
    '重': [('b', '启新来连写试载定排置装做命跑构复现发建传叠名算开登编庆播读设绘组用申修返逢温塑演选拍测刷走说提练考', 'chong2'),
          ('a', '三双多两去', 'chong2'), ('b', '要量点大视心', 'zhong4')],
    '长': [('a', '太很不更最么多点间过超挺够漫好时全延特擅', 'chang2'), ('b', '期短度时文篇按途久远', 'chang2'),
          ('b', '大高得出成满', 'zhang3'), ('a', '成增生', 'zhang3')],
    '行': [('a', '一二三四五六七八九十几每两百千第空多逐换', 'hang2'), ('b', '动为程走驶政事', 'xing2'), ('c', ['一人'], 'xing2'), ('b', '首尾号距业', 'hang2'), ('d', ['命令'], 'hang2')],
    '调': [('b', '低高大小整参节解', 'tiao2'), ('a', '微空协', 'tiao2'), ('b', '用度取出查研动', 'diao4')],
    '种': [('b', '了地菜花草树植', 'zhong4'), ('a', '一二三四五六七八九十两几这那各每多某哪此', 'zhong3')],
    '曾': [('a', '姓', 'zeng1'), ('e', ['先生', '女士', '老师', '小姐'], 'zeng1')],
    '单': [('a', '姓', 'shan4'), ('e', ['先生', '女士', '老师', '小姐'], 'shan4'), ('a', '名订菜清账表简', 'dan1')],
    '任': [('a', '姓', 'ren2'), ('e', ['先生', '女士', '小姐'], 'ren2'), ('a', '担主责信委', 'ren4')],
    '得': [('c', [x + '去' for x in '^我你您他她它们就也还都又天'], 'dei3')], '还': [('c', ['钱了', '书了'], 'huan2')], '数': [('e', ['星星'], 'shu3'), ('a', '无', 'shu4')],
    '削': [('b', '苹皮铅水果', 'xiao1')], '石': [('a', '十百千', 'dan4'), ('c', ['一米'], 'dan4'), ('b', '头块子', 'shi2')]}
# Most common in running text. The words that differ, such as 获得 and 首都, are stored one by one.
# CPP is written text and would teach the wrong habit here.
USUAL = {'得': 'de5', '子': 'zi5', '都': 'dou1', '了': 'le5'}
FIXES = {  # pypinyin reads these wrong. Whole words win over the rules.
    '为什么': 'wei4 shen2 me5', '头发': 'tou2 fa5', '大部分': 'da4 bu4 fen5', '部分': 'bu4 fen5', '妻子': 'qi1 zi5',
    '落下': 'luo4 xia4', '卷心菜': 'juan3 xin1 cai4', '量一下': 'liang2 yi1 xia4', '数一数': 'shu3 yi1 shu3', '都会': 'dou1 hui4',
    '正当': 'zheng4 dang4', '朝鲜': 'chao2 xian3', '曲奇': 'qu3 qi2', '切换': 'qie1 huan4', '意思': 'yi4 si5',
    '重试': 'chong2 shi4', '行数': 'hang2 shu4', '行代': 'hang2 dai4', '突然地': 'tu1 ran2 de5', '忽然地': 'hu1 ran2 de5',
    '认真地': 'ren4 zhen1 de5', '仔细地': 'zi3 xi4 de5', '高兴地': 'gao1 xing4 de5', '努力地': 'nu3 li4 de5', '不断地': 'bu4 duan4 de5',
    '行号': 'hang2 hao4', '数一下': 'shu3 yi1 xia4', '答应': 'da1 ying5', '还款': 'huan2 kuan3', '结实': 'jie1 shi5',
    '弹出': 'tan2 chu1', '弹窗': 'tan2 chuang1', '时差': 'shi2 cha1', '咽下': 'yan4 xia4', '丢三': 'diu1 san1', '落四': 'la4 si4',
    '传参': 'chuan2 can1', '调参': 'tiao2 can1', '用处': 'yong4 chu4', '错处': 'cuo4 chu4', '选中': 'xuan3 zhong4', '尽量': 'jin3 liang4',
    '倒序': 'dao4 xu4', '扎实': 'zha1 shi5', '塞进去': 'sai1 jin4 qu4', '关系': 'guan1 xi5', '五载': 'wu3 zai3', '空行': 'kong4 hang2',
    '校长长': 'xiao4 zhang3 zhang3', '量一量': 'liang2 yi1 liang2', '调好': 'tiao2 hao3', '情调好': 'qing2 diao4 hao3', '格调好': 'ge2 diao4 hao3', '背不动': 'bei1 bu4 dong4', '塞车': 'sai1 che1',
    '洪洞': 'hong2 tong2', '冲着': 'chong4 zhe5', '明了': 'ming2 le5', '为了解': 'wei4 le5 jie3', '觉得': 'jue2 de5', '记得': 'ji4 de5',
    '上了当': 'shang4 le5 dang4', '得到': 'de2 dao4', '得出': 'de2 chu1', '得奖': 'de2 jiang3', '得分': 'de2 fen1',
    **{x + '种花': f'{p} zhong3 hua1' for x, p in zip('一两三几这那各每', 'yi1 liang3 san1 ji3 zhe4 na4 ge4 mei3'.split())},
    **{v + '得到': f'{p} de5 dao4' for v, p in zip('看听找想做办吃见', 'kan4 ting1 zhao3 xiang3 zuo4 ban4 chi1 jian4'.split())}}


class Speller(nn.Module):
    """One output per letter: zero, one or two phones."""

    def __init__(self, sounds):
        super().__init__()
        self.e = nn.Embedding(len(LETTERS) + 1, WIDTH)
        self.b = nn.Sequential(*[Block(WIDTH) for _ in range(BLOCKS)])
        self.n = nn.LayerNorm(WIDTH)
        self.h = nn.Linear(WIDTH, sounds)

    def forward(self, x):
        return self.h(self.n(self.b(self.e(x).transpose(1, 2)).transpose(1, 2)))


def contexts(run, i):
    """What stands around a character: one or two neighbours, or one near by. ^ and $ are the ends of the run."""
    s = '^^^' + run + '$$$'
    i += 3
    return {'a' + s[i - 1], 'b' + s[i + 1], 'c' + s[i - 1] + s[i + 1], 'd' + s[i - 2:i], 'e' + s[i + 1:i + 3],
            'f' + s[i - 2], 'f' + s[i - 3], 'g' + s[i + 2], 'g' + s[i + 3]}


def learn_rules(read):
    """Decision lists: keep adding the rule that repairs the most sentences until no rule repairs more than one.

    CPP is written text labelled by people. labels.tsv is everyday text labelled by mili-yomi-zh (Apache-2.0).
    read returns [(sound, came from a stored word)]. Stored words win, so they need no rules.
    """
    cases = defaultdict(list)

    def add(text, i, sound, weight):
        head, tail = re.search('[\u4e00-\u9fff]*$', text[:i])[0], re.match('[\u4e00-\u9fff]*', text[i:])[0]
        if text[i] in HANZI and text[i] not in '一不':
            cases[text[i]].append((''.join(x if x in HANZI else '某' for x in head + tail), len(head), sound, weight))

    for line, label in zip(open('runs/cpp/train.sent'), open('runs/cpp/train.lb'), strict=True):
        before, c, after = line.rstrip('\n').split('\u2581')
        add(before + c + after, len(before), label.strip().replace('u:', 'v'), 1)
    for line in open('runs/cpp/labels.tsv'):
        kind, text, marks = line.rstrip('\n').split('\t')
        for mark in marks.split():
            i, sound = mark.split(':')
            add(text, int(i), sound, 1 if kind == 'talk' else 0.3)
    return {c: rules for c, rows in cases.items() if (rules := decision_list(rows, read))}


def decision_list(rows, read, least=1.2, longest=80):
    if len(rows) > 8000:
        rows = random.Random(1).sample(rows, 8000)
    rows = [(contexts(run, i), sound, weight, base[0]) for run, i, sound, weight in rows
            if not (base := read(run)[i])[1]]
    if not rows:
        return []
    around, want, weight, now = map(list, zip(*rows))
    total, chosen = Counter(), []
    for sound, w in zip(want, weight):
        total[sound] += w
    common, count = total.most_common(1)[0]
    if count > sum(w for a, b, w in zip(want, now, weight) if a == b) + least:
        chosen, now = [('', common)], [common] * len(rows)
    places = defaultdict(list)
    for k, near in enumerate(around):
        for context in near:
            places[context].append(k)

    def rate(context):
        votes = Counter()
        for k in places[context]:
            votes[want[k]] += weight[k]
        sound, hits = max(votes.items(), key=lambda v: (v[1], v[0]))
        gain = hits - sum(weight[k] for k in places[context] if now[k] == want[k])
        return gain - 0.5 * (sum(votes.values()) - hits), gain, sound

    score = {c: rate(c) for c, ks in places.items() if len(ks) > 1 and any(now[k] != want[k] for k in ks)}
    while score and len(chosen) < longest:
        context = max(score, key=lambda c: (score[c][0], c))
        value, gain, sound = score[context]
        if value <= 0 or gain < least:
            break
        chosen.append((context, sound))
        changed = [k for k in places[context] if now[k] != sound]
        for k in changed:
            now[k] = sound
        for c in {c for k in changed for c in around[k] if len(places[c]) > 1}:
            score[c] = rate(c)
    return chosen


def spell_out(net, sounds, words):
    """Pad like in training: the network has seen words followed by blanks."""
    x = torch.zeros(len(words), max(24, *map(len, words)), dtype=torch.long)
    for i, word in enumerate(words):
        x[i, :len(word)] = torch.tensor([LETTERS.index(c) + 1 for c in word])
    with torch.inference_mode():
        best = net(x).argmax(-1).tolist()
    return [' '.join(filter(None, (sounds[k] for k in row[:len(word)]))) for row, word in zip(best, words)]


@lru_cache(maxsize=1)
def load():
    syllables, present, table, alternatives, words, codes, rules, sounds, bytes8, scales, wrong, right = pack.read(FILE)
    syllables = syllables.decode().split()
    # One bit per character from U+4E00 on, then one reading for every bit that is set.
    characters = [chr(FIRST + i) for i in np.flatnonzero(np.unpackbits(np.frombuffer(present, 'uint8')))]
    usual = {c: syllables[i] for c, i in zip(characters, np.frombuffer(table, '<u2'), strict=True)}
    other = {line[0]: line[1:].split() for line in alternatives.decode().splitlines()}
    phrases, i, j = {}, 0, 0
    for size, count in zip(range(2, LONGEST + 1), codes[:2 * LONGEST].hex(' ', 2).split()):
        for _ in range(int(count, 16)):
            word = words[i:i + 2 * size].decode('utf-16-be')
            marks = codes[2 * LONGEST + j:][:size]
            phrases[word] = [other[c][m - 1] if m else usual[c] for c, m in zip(word, marks)]
            i, j = i + 2 * size, j + size
    rules = {line[0]: [tuple(r.split('=')) for r in line[1:].split()] for line in rules.decode().splitlines()}
    sounds = [s.replace('_', ' ') for s in sounds.decode().split('\n')]
    net = pack.restore(Speller(len(sounds)), bytes8, scales)
    names, *rest = right.split(b'\xff')
    names = names.decode().split()
    fixed = {w: ' '.join(names[b] for b in r) for w, r in zip(wrong.decode().split(), rest)}
    return usual, phrases, rules, net, sounds, fixed


def chinese(run):
    """Return one syllable such as 'hang2' per character."""
    usual, phrases, rules, *_ = load()
    if bad := [c for c in run if c not in usual]:
        raise ValueError(f'Cannot read these characters: {"".join(bad)}')
    out, i, known = [], 0, set()
    while i < len(run):
        for size in range(min(LONGEST, len(run) - i), 0, -1):
            part = run[i:i + size]
            if size == 1 or part in phrases:
                out += phrases[part] if size > 1 else [usual[part]]
                known.update(range(i, i + size) if size > 1 else ())
                i += size
                break
    for i, c in enumerate(run):
        if c in rules and i not in known:
            around = contexts(run, i)
            for context, sound in rules[c]:
                if not context or context in around:
                    out[i] = sound
    return change(run, out)


def change(run, out):
    """不 and 一 take their tone from the next syllable. 地 after a doubled word is a particle: 慢慢地."""
    for i, c in enumerate(run):
        after, before = run[i + 1:i + 2], run[:i]
        if c == '地' and i > 1 and run[i - 1] == run[i - 2]:
            out[i] = 'de5'
        falling = i + 1 < len(run) and (out[i + 1][-1] == '4' or after == '个')
        if c == '不' and out[i][:-1] == 'bu':
            out[i] = 'bu2' if falling else 'bu4'
        elif c == '一':
            number = re.search('[零一二三四五六七八九十第周期初统唯专单]$|[零一二三四五六七八九十]点$', before) or re.match('[零一二三四五六七八九十月]', after)
            out[i] = 'yi1' if number or not after else 'yi2' if falling else 'yi4'
    return out


def parts(syllable):
    """Split a syllable without its tone into the initial and the full final: jun is j + vn, you is iou."""
    if syllable in ('n', 'ng', 'm', 'hm', 'hng', 'er', 'ê'):
        return ('h', syllable[1:]) if syllable[0] == 'h' else ('', syllable)
    start, end = re.fullmatch('([zcs]h|[bpmfdtnlgkhjqxrzcsyw]?)(.+)', syllable.replace('ü', 'v')).groups()
    if start == 'y':
        end = 'v' + end[1:] if end[0] in 'uv' else end if end[0] == 'i' else 'i' + end
        start = ''
    elif start == 'w':
        end, start = end if end[0] == 'u' else 'u' + end, ''
    elif start in ('j', 'q', 'x') and end[0] == 'u':
        end = 'v' + end[1:]
    end = {'iu': 'iou', 'ui': 'uei', 'un': 'uen', 'ue': 've'}.get(end, end)
    if end == 'i' and start in ('z', 'c', 's'):
        end = 'ii'
    elif end == 'i' and start in ('zh', 'ch', 'sh', 'r'):
        end = 'iii'
    return start, end


@lru_cache(maxsize=4096)
def english(word):
    """Return phones such as 'HH AH0 L OW1' for a lower-case word."""
    *_, net, sounds, fixed = load()
    return fixed.get(word) or spell_out(net, sounds, [word])[0]


def build():
    from pypinyin import Style, lazy_pinyin
    from pypinyin.constants import PHRASES_DICT

    import bz2
    import corpus_en
    import frontend  # noqa: F401  Loads our own corrections into pypinyin.

    say = lambda t: lazy_pinyin(t, style=Style.TONE3, neutral_tone_with_five=True)
    usual = {c: USUAL.get(c) or say(c)[0] for c in HANZI}
    phrases = {}
    for word in sorted((w for w in PHRASES_DICT if 1 < len(w) <= LONGEST and all(c in usual for c in w)),
                       key=lambda w: (len(w), w)):
        want, got, i = say(word), [], 0
        while i < len(word):
            size = next(n for n in range(len(word) - i, 0, -1) if n == 1 or word[i:i + n] in phrases)
            got += phrases[word[i:i + size]] if size > 1 else [usual[word[i]]]
            i += size
        if got != want:
            phrases[word] = want
    phrases |= {word: sounds.split() for word, sounds in FIXES.items()}
    phrases = dict(sorted(phrases.items(), key=lambda p: (len(p[0]), p[0])))
    other = defaultdict(list)
    for word, sounds in phrases.items():
        for c, s in zip(word, sounds):
            if s != usual[c] and s not in other[c]:
                other[c].append(s)
    # The standard table, levels 1 to 3. The few characters outside the basic block are left out.
    standard = ''.join(Path(f'runs/hanzi/level-{n}.txt').read_text(encoding='utf8') for n in (1, 2, 3))
    rare = sorted({c for c in standard if '\u4e00' <= c <= '\u9fff'} - set(HANZI))
    usual |= {c: say(c)[0] for c in rare}
    syllables = sorted(set(usual.values()))
    present = np.zeros(LAST - FIRST + 1, 'uint8')
    present[[ord(c) - FIRST for c in usual]] = 1
    index = np.array([syllables.index(usual[c]) for c in sorted(usual)], '<u2')
    counts = [sum(len(w) == n for w in phrases) for n in range(2, LONGEST + 1)] + [0]
    marks = bytes(other[c].index(s) + 1 if s != usual[c] else 0 for w, r in phrases.items() for c, s in zip(w, r))

    def read_words(run):
        out, i = [], 0
        while i < len(run):
            size = next(n for n in range(min(LONGEST, len(run) - i), 0, -1) if n == 1 or run[i:i + n] in phrases)
            sounds = phrases[run[i:i + size]] if size > 1 else [usual[run[i]]]
            out += [(s, size > 1) for s in sounds]
            i += size
        return out

    rules = learn_rules(read_words)
    for c, groups in HAND.items():
        rules[c] = rules.get(c, []) + [(side + x, sound) for side, near, sound in groups for x in near]
    state, sounds = torch.load('runs/en/g2p/40x4.pt', weights_only=False)
    net = Speller(len(sounds))
    net.load_state_dict(state)
    known, frequency = defaultdict(list), Counter()
    for line in open('runs/en/cmudict.dict'):
        word, phones = line.split(' #')[0].split(' ', 1)
        known[re.sub(r'\(\d\)$', '', word)].append(' '.join(phones.split()))
    known |= {word: [phones] for word, phones in WORDS.items()}
    with bz2.open('runs/en/eng_sentences.tsv.bz2', 'rt', encoding='utf8') as f:
        for line in f:
            frequency.update(re.findall(r"[a-z']+", line.split('\t')[2].lower()))
    technical = re.findall('[a-z]+', ' '.join((corpus_en.THINGS, corpus_en.PRODUCTS, corpus_en.ACTIONS)).lower())
    common = list(dict.fromkeys(w for w in [*WORDS, *CHECKED, *technical, *(w for w, _ in frequency.most_common())] if w in known))[:COMMON]

    def save(wrong):
        names = sorted({p for w in wrong for p in known[w][0].split()})
        pack.write(FILE, [' '.join(syllables).encode(), np.packbits(present).tobytes(), index.tobytes(),
               '\n'.join(c + ' '.join(v) for c, v in other.items()).encode(), ''.join(phrases).encode('utf-16-be'),
               b''.join(n.to_bytes(2, 'big') for n in counts) + marks,
               '\n'.join(c + ' '.join(map('='.join, r)) for c, r in rules.items()).encode(),
               '\n'.join('_'.join(s) for s in sounds).encode(), *pack.weights(net), '\n'.join(wrong).encode(),
               b'\xff'.join([' '.join(names).encode(), *(bytes(map(names.index, known[w][0].split())) for w in wrong)])])
        load.cache_clear()

    save([common[0]])
    *_, net, table, _ = load()  # Judge the rounded network, as it will run.
    guess = [g for i in range(0, len(common), 1000) for g in spell_out(net, table, common[i:i + 1000])]
    # Everyday words such as "and" need the first pronunciation. For rarer ones any listed one is fine.
    save(sorted(w for k, (w, g) in enumerate(zip(common, guess)) if g not in known[w][:1 if k < EVERYDAY else None]))
    print(f'{len(usual)} characters, {len(phrases)} words, {sum(map(len, rules.values()))} rules, {len(load()[-1])} English exceptions, {FILE.stat().st_size} bytes')


if __name__ == '__main__':
    if sys.argv[1:] != ['build']:
        raise SystemExit(__doc__)
    build()
