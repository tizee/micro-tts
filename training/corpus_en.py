"""Choose the English and mixed Mandarin-English sentences for the teacher.

.venv/bin/python training/corpus_en.py --english 1200 --mixed 600    -> runs/corpus-en/texts.tsv

English sentences come from Tatoeba (CC BY 2.0 FR). Pronunciations come from CMUdict (BSD).
Ids start with e for English and m for mixed.
"""

import argparse
import bz2
import heapq
import random
import re
from collections import Counter
from pathlib import Path

DATA = Path('runs/en')
OUT = Path('runs/corpus-en')
SKIP = re.compile(r"\b(tom|mary|kill\w*|die[ds]?|dead|death|murder\w*|sex\w*|rap(e|ed|ist)|suicide|nazi\w*|hitler|fuck\w*|"
                  r"shit\w*|bitch\w*|naked|drunk|whores?|hell|damn|god|porn\w*|weed|drugs?|cocaine|heroin|beer|vodka|guns?|shot|shoot\w*|corpses?|slaves?|terroris\w*|abuse\w*|demons?|boston|muslims?|jews?)\b", re.I)

# {t} is a thing, {p} a product or language, {a} an action.
THINGS = '''API|PR|CI|bug|issue|commit|pull request|server|cache|token|log|email|app|database|script|config|URL|JSON 文件|PDF|
model|prompt|agent|session|terminal|link|key|password|demo|update|release|branch|workflow|plugin|browser|test|feature|report|
code review|API key|error message|to-do list|dashboard|GPU|CPU|SSD|Wi-Fi|USB|SQL|HTTP 接口|SSH 连接|README|playlist|podcast|newsletter'''
PRODUCTS = '''GitHub|Python|Docker|Linux|JavaScript|Claude|Codex|OpenAI|Google|Chrome|Safari|Windows|Rust|Java|React|Telegram|Slack|
Notion|Excel|Photoshop|YouTube|Twitter|Netflix|Spotify|Apple|Microsoft|Amazon|Android|iPhone|MacBook'''
ACTIONS = '''deploy|merge|build|debug|push|review|rollback|restart|update|check|download|upload|refactor|commit|backup|sync'''
TEMPLATES = '''这个 {t} 有点问题，我看一下。|新的 {t} 已经准备好了。|你昨天说的 {t} 我找到了。|要不要我把 {t} 发给你？|{t} 出错了，需要重新处理。
我刚刚检查了 {t}，一切正常。|今天的 {t} 比昨天多了两个。|请先打开 {t}，再继续下一步。|没有找到你要的 {t}。|这个 {t} 是谁写的？
{t} 太慢了，我们换一个吧。|等 {t} 完成以后，我会告诉你。|我已经把 {t} 保存在桌面上了。|你的 {t} 快要过期了，记得处理。|关于 {t}，还有什么要补充的吗？
我想用 {p} 来做这件事。|{p} 今天更新了，要安装吗？|你会用 {p} 吗？|{p} 的新功能很有意思。|我在 {p} 上看到一条消息。
听说 {p} 又涨价了。|帮我打开 {p}，谢谢。|用 {p} 打开这个 {t} 就可以了。|{p} 里面的 {t} 找不到了。|从 {p} 下载的 {t} 不能用。
现在可以 {a} 了吗？|我先 {a} 一下，马上就好。|{a} 失败了，要再试一次吗？|晚上不要 {a}，明天再说。|已经 {a} 完了，请放心。
先 {a}，然后再看 {t}。|OK，我知道了。|OK，那就用 {p} 吧。|{t} 和 {t} 都没有问题。|因为 {t} 没有更新，所以 {a} 不了。
早上好，你有三个新的 {t}。|今天下午有一个 meeting，别忘了。|Deadline 是下个星期五。|Hello，今天过得怎么样？|Sorry，我没有听清楚。'''


def load_dict():
    words = {}
    for line in (DATA / 'cmudict.dict').read_text().splitlines():
        word, phones = line.split(' #')[0].split(' ', 1)
        words.setdefault(re.sub(r'\(\d\)$', '', word), phones.split())
    return words


def english(count, words):
    pool = {}
    with bz2.open(DATA / 'eng_sentences.tsv.bz2', 'rt', encoding='utf8') as f:
        for line in f:
            text = line.rstrip('\n').split('\t')[2]
            if not re.fullmatch(r"[A-Z][A-Za-z', ]+[.?!]", text) or SKIP.search(text):
                continue
            tokens = re.findall(r"[a-z']+", text.lower())
            if not 4 <= len(tokens) <= 15 or not all(t in words for t in tokens):
                continue
            pool[text] = tokens
    texts = random.Random(42).sample(sorted(pool), 80_000)
    pairs = {}
    for text in texts:
        phones = [p for t in pool[text] for p in words[t]]
        pairs[text] = set(zip(phones, phones[1:])) | {('word', t) for t in pool[text]}
    seen, chosen = Counter(), []
    score = lambda t: sum((0.5 if p[0] != 'word' else 0.3) ** seen[p] for p in pairs[t]) / len(pool[t]) ** 0.7
    # Lazy greedy: scores only fall, so a stale top entry is rescored until it stays on top.
    heap = [(-score(t), t) for t in texts]
    heapq.heapify(heap)
    while len(chosen) < count:
        _, text = heapq.heappop(heap)
        fresh = -score(text)
        if heap and fresh > heap[0][0]:
            heapq.heappush(heap, (fresh, text))
            continue
        chosen.append(text)
        seen.update(pairs[text])
    phones = Counter(re.sub(r'\d', '', p) for t in chosen for w in pool[t] for p in words[w])
    print(f'{len(pool)} usable, chose {len(chosen)}, {len({w for t in chosen for w in pool[t]})} distinct words, '
          f'{sum(map(len, (pool[t] for t in chosen)))} words, rarest phones {phones.most_common()[-5:]}')
    return chosen


def mixed(count):
    rng, chosen = random.Random(42), {}
    lists = {k: [w.strip() for w in v.replace('\n', '').split('|')] for k, v in
             (('t', THINGS), ('p', PRODUCTS), ('a', ACTIONS))}
    templates = [t for line in TEMPLATES.splitlines() for t in line.split('|')]
    decks = {k: [] for k in lists}

    def draw(match):
        deck = decks[match[1]]
        if not deck:  # Deal every word once before any word repeats.
            deck.extend(rng.sample(lists[match[1]], len(lists[match[1]])))
        return deck.pop()

    while len(chosen) < count:
        for template in rng.sample(templates, len(templates)):
            text = re.sub(r'\{(\w)\}', draw, template)
            chosen.setdefault(text[0].upper() + text[1:] if text[0].isascii() else text)
    return list(chosen)[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--english', type=int, required=True)
    parser.add_argument('--mixed', type=int, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [(f'e{i:04}', t) for i, t in enumerate(english(args.english, load_dict()))]
    rows += [(f'm{i:04}', t) for i, t in enumerate(mixed(args.mixed))]
    (OUT / 'texts.tsv').write_text(''.join(f'{n}\t{t}\n' for n, t in rows), encoding='utf8')


if __name__ == '__main__':
    main()
