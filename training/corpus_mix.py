"""Make more Mandarin sentences with English words, so that every word is heard often and in many places.

.venv/bin/python training/corpus_mix.py 900    -> runs/corpus-mix/texts.tsv, ids x0000...
"""

import random
import re
import sys
from collections import Counter
from pathlib import Path

import lexicon
from corpus_en import ACTIONS, PRODUCTS, THINGS, load_dict

OUT = Path('runs/corpus-mix')
MORE = '''meeting|deadline|schedule|file|folder|note|list|backup|version|project|team|office|coffee|weekend|message|photo|video|music|game|
code|function|variable|class|library|framework|cloud|desktop|laptop|keyboard|screen|network|router|download|account|profile|
draft|summary|slide|table|chart|design|style|theme|button|menu|window|tab|page|website|search|filter|setting|option|mode|test case'''
TEMPLATES = '''{t} 在哪里？|{t} 呢？|这是新的 {t}。|没有 {t}。|{t} 好了。|我找到了两个 {t}。|把 {t} 关掉吧。|{t} 还在运行。|先看 {t}，再看 {t}。|{t} 和 {t} 都要改。
我觉得这个 {t} 很好用。|昨天的 {t} 你看了吗？|如果 {t} 有问题，马上告诉我。|这里少了一个 {t}。|我把旧的 {t} 删掉了。|你要的是 {t} 还是 {t}？|{t} 的名字写错了。
别忘了带上 {t}。|第三个 {t} 最重要。|所有的 {t} 都检查过了。|打开 {t} 需要一点时间。|他还在写 {t}，请等一下。|明天上午我们讨论 {t}。|为什么 {t} 又变慢了？
{p} 好像连不上了。|{p} 比 {p} 快一些。|你可以在 {p} 里搜索这个 {t}。|{p} 发来一个新的 {t}。|登录 {p} 以后，点一下 {t}。|我把 {t} 传到 {p} 了。|{p}，还有 {p}，都更新了。
请用 {p} 写一个简单的 {t}。|{p} 的 {t} 做得不错。|今天 {p} 有点不稳定。|{a} 之前，先保存一下。|我刚刚 {a} 过了。|不用 {a}，直接用就行。|{a} 需要大概五分钟。
每次 {a} 都会生成一个 {t}。|{a} 完成，没有发现错误。|下午三点开始 {a}。|是谁在 {a}？|你先 {a}，我去看 {t}。|{t} 准备好了，现在开始 {a}。'''


def main():
    rng = random.Random(7)
    clean = lambda s: [w.strip() for w in s.replace('\n', '').split('|')]
    lists = {'t': [w for w in dict.fromkeys(clean(THINGS) + clean(MORE)) if w != 'README'], 'p': clean(PRODUCTS), 'a': clean(ACTIONS)}
    known = load_dict()
    for word in {w.lower() for ws in lists.values() for x in ws for w in re.findall('[A-Za-z]{3,}', x) if not w.isupper()}:
        if word not in known and word not in lexicon.WORDS:
            raise ValueError(f'No reliable pronunciation: {word}')
    old = {line.split('\t')[1] for line in Path('runs/corpus-en/texts.tsv').read_text().splitlines()}
    templates, decks, chosen = [t for line in TEMPLATES.splitlines() for t in line.split('|')], {k: [] for k in lists}, {}

    def draw(match):
        deck = decks[match[1]]
        if not deck:  # Deal every word once before any word repeats.
            deck.extend(rng.sample(lists[match[1]], len(lists[match[1]])))
        return deck.pop()

    while len(chosen) < int(sys.argv[1]):
        for template in rng.sample(templates, len(templates)):
            text = re.sub(r'\{(\w)\}', draw, template)
            text = text[0].upper() + text[1:]
            if text not in old:
                chosen.setdefault(text)
    # The teacher reads lone short sentences weakly, so they go in pairs.
    size = lambda t: len(re.findall('[\u4e00-\u9fff]|[A-Za-z]+', t))
    short = [t for t in chosen if size(t) < 7]
    rows = [t for t in chosen if size(t) >= 7] + [a + b for a, b in zip(short[::2], short[1::2])]
    rng.shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'texts.tsv').write_text(''.join(f'x{i:04}\t{t}\n' for i, t in enumerate(rows)), encoding='utf8')
    count = Counter(w for t in rows for w in set(re.findall('[A-Za-z]+', t.lower())))
    print(len(rows), 'sentences,', len(count), 'words, rarest', count.most_common()[-5:], 'most', count.most_common(5))


if __name__ == '__main__':
    main()
