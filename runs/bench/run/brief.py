"""Choose short Mandarin sentences and Mandarin with English words, and make a test of 300 mixed sentences.

PYTHONPATH=training .venv/bin/python runs/bench/run/brief.py     writes runs/seed/mix300.txt and runs/corpus-brief/texts.tsv

The voice from hard_train.sh misreads the first syllable twice as often as those in the middle, so every opening gets its turn.
Names: b three short Mandarin sentences, y two mixed ones. The teacher reads them in one go, and training cuts them at the pauses,
as in corpus-join. The test shares no sentence pattern with any corpus, and half of its words are in none.
"""
import random
import re
from collections import Counter
from pathlib import Path

from pypinyin import lazy_pinyin

import acoustic
from corpus_short import TESTS, UNSAFE, spread_openings

OUT = Path('runs/corpus-brief')
SHORT, MIXED, TEST = 1800, 1200, 300
plain = lambda t: re.sub(r'\W', '', t).lower()
words = lambda text: [w.strip() for w in text.replace('\n', '|').split('|') if w.strip()]

# {t} is a thing, {p} a product or name, {a} an action, {d} an adjective.
SHARED = dict(
    t=words('''API|bug|issue|commit|server|cache|token|email|app|script|config|model|prompt|agent|session|terminal|link|password
demo|branch|workflow|plugin|browser|feature|report|dashboard|playlist|podcast|PDF|URL|USB|GPU'''),
    p=words('GitHub|Python|Docker|Linux|Claude|Google|Chrome|Safari|Windows|Rust|Telegram|Slack|Notion|Excel|YouTube|Spotify|Apple|iPhone|MacBook'),
    a=words('deploy|merge|build|debug|push|review|restart|update|check|download|upload|refactor|backup|sync'),
    d=words('OK|ready|online|offline|public|private|busy|empty|open|closed'))
TRAIN = dict(
    t=words('''router|folder|schedule|calendar|meeting|project|deadline|budget|invoice|slide|chart|button|menu|icon|banner|screenshot
camera|speaker|microphone|keyboard|monitor|battery|charger|adapter|cookie|header|query|schema|thread|queue|worker|proxy|domain
backend|frontend|sandbox|package|library|framework|compiler|container|cluster|webhook|benchmark|dataset|checkpoint|embedding
newsletter|voucher|coupon|ticket|gate|lounge|brunch|coffee|latte|sandwich|salad|pizza|jacket|hoodie|sneaker|yoga|gym|DJ|KTV|logo|VIP|CEO|HR|PPT|WiFi'''),
    p=words('''Amazon|Netflix|Twitter|Microsoft|Android|Photoshop|JavaScript|Java|OpenAI|Codex|React|Discord|Zoom|Dropbox|Firefox|Ubuntu
Reddit|Steam|Switch|Tesla|Nike|Adobe|Oracle|Intel|Redis|Kafka|Nginx|Swift|Kotlin|Jack|Lucy|David|Emma|Kevin|Anna|Leo'''),
    a=words('commit|rollback|format|install|reset|reload|export|import|scan|copy|share|submit|cancel|confirm|archive|launch|test|clean|pause|resume'),
    d=words('stable|slow|fast|simple|complex|free|cool|nice|perfect|serious|random|normal|flexible|crazy'))
FRESH = dict(
    t=words('''firewall|snapshot|template|tutorial|warranty|gateway|payload|scheduler|notebook|headset|projector|bookmark|clipboard|avatar
sticker|widget|roadmap|milestone|proposal|contract|receipt|souvenir|passport|cocktail|muffin|burger|backpack|scooter|marathon|concert'''),
    p=words('Figma|Airbnb|Uber|Pixar|Lego|Garmin|Canon|Nvidia|Django|Flutter|Oliver|Sophia|Daniel|Grace|Melbourne|Boston'),
    a=words('migrate|compile|publish|optimize|validate|monitor|subscribe|unlock|rename|connect|disable|replace'),
    d=words('fragile|elegant|modern|outdated|expensive|temporary|invisible|awesome'))
PATTERNS = words('''把 {t} 关掉吧。|我的 {t} 呢？|{t} 在哪里？|{t} 坏了。|{t} 修好了。|换个 {t}。|{t} 不见了。|谁动了我的 {t}？|又一个 {t}。|{t} 满了。
别忘了带 {t}。|早点把 {t} 交给我。|有没有 {t}？|哪个 {t} 更好？|晚一点再看 {t}。|二号 {t} 空着。|一个 {t} 就够了。|我要两个 {t}。
{p} 打不开。|{p} 来了吗？|{p} 说他晚点到。|问问 {p}。|用 {p} 试试。|{p} 比 {p} 快。|给 {p} 回个消息。|{p} 怎么卸载？|也许 {p} 知道。
昨天晚上 {p} 找过你。|安装 {p} 要多久？|原来 {p} 也能这么用。|{p} 的 {t} 真好看。|在 {p} 里新建一个 {t}。|{p} 和 {p} 你选哪个？
开始 {a}。|别 {a}。|正在 {a}，请稍等。|{a} 完成。|{a} 成功了吗？|要 {a} 吗？|五分钟以后自动 {a}。|为什么要 {a}？|你来 {a}，我休息一会儿。
{a} 之前记得存档。|让他先 {a}。|每天早上 {a} 一次。|我 {a} 了三次都不行。|忘了 {a}。
状态是 {d}。|这样太 {d} 了。|有点 {d}。|看起来很 {d}。|他今天特别 {d}。|{d} 就好。|不够 {d}。|网络不太 {d}。
{t} 是空的，{a} 没有用。|先看 {t}，别急着 {a}。|如果 {t} 太大，就分两次 {a}。|饿了，去买个 {t} 吧。|外面下雨，{t} 改天再说。''')
TEST_PATTERNS = words('''{t} 放哪儿了？|帮我找一下 {t}。|旧的 {t} 可以扔了。|{t} 已经寄出去了。|这份 {t} 需要你签字。|谁能解释一下这个 {t}？
买 {t} 花了多少钱？|{t} 的颜色太深了。|您的 {t} 审核通过了。|我不喜欢这种 {t}。|临时加一个 {t}，来得及吗？|第一个 {t} 有错，第二个没有。
{p} 下周去北京出差。|我第一次用 {p}。|{p} 昨晚崩溃了两次。|除了 {p}，还有别的选择吗？|打电话给 {p}。|{p} 官网上写得很清楚。
从今天起，我们改用 {p}。|连 {p} 都不会，怎么办？|{p} 把 {t} 弄丢了。|谢谢 {p} 送的 {t}。
现在不能 {a}。|到底要不要 {a}？|{a} 花了半个小时。|自动 {a} 已经关闭。|他忘记 {a} 就下班了。|最后再 {a} 一遍。|{a} 出现了未知错误。
没有权限，{a} 不了。|今晚十点统一 {a}。|手动 {a} 更安全。
这个设计非常 {d}。|房间很 {d}。|他的回答不太 {d}。|听起来挺 {d} 的。|{d} 的东西我不买。|屏幕显示 {d}，是什么意思？
把 {t} 发到 {p} 的群里。|没有 {t} 就没法 {a}。|{p} 建议先 {a} 旧数据。|检查 {t} 花的时间比 {a} 还长。''')


def fill(patterns, lists, count, rng, taken):
    """Deal every word once before any word repeats."""
    decks, chosen = {k: [] for k in lists}, {}

    def draw(match):
        deck = decks[match[1]]
        if not deck:
            deck.extend(rng.sample(lists[match[1]], len(lists[match[1]])))
        return deck.pop()

    while len(chosen) < count:
        for pattern in rng.sample(patterns, len(patterns)):
            text = re.sub(r'\{(\w)\}', draw, pattern)
            text = text[0].upper() + text[1:]
            if plain(text) not in taken:
                acoustic.phonemes(text)  # Raises for a text that the voice cannot read.
                chosen.setdefault(text)
    return list(chosen)[:count]


def main():
    rng = random.Random(7)
    used = {plain(line.split('\t')[-1]) for p in Path('runs').glob('*/texts.tsv') if p.parent != OUT for line in p.read_text().splitlines()}
    used |= {plain(t) for t in [*TESTS, *Path('runs/seed/short500.txt').read_text().splitlines()]}
    corpus = {w.lower() for p in Path('runs').glob('*/texts.tsv') if p.parent != OUT for w in re.findall('[A-Za-z]+', p.read_text())}
    corpus |= {w.lower() for v in TRAIN.values() for t in v for w in t.split()}
    fresh = {k: [w for w in v if w.lower() not in corpus] for k, v in FRESH.items()}
    known = {k: rng.sample(v, min(len(v), len(fresh[k]))) for k, v in SHARED.items()}
    test = fill(TEST_PATTERNS, {k: fresh[k] + known[k] for k in fresh}, TEST, rng, used)
    Path('runs/seed/mix300.txt').write_text('\n'.join(test) + '\n')
    used |= {plain(t) for t in test}
    mixed = fill(PATTERNS, {k: SHARED[k] + TRAIN[k] for k in TRAIN}, MIXED, rng, used)

    pool = set()
    for line in Path('runs/corpus/tatoeba.tsv').read_text(encoding='utf8').splitlines():
        t = line.split('\t')[2]
        if not re.fullmatch(r'[\u4e00-\u9fff]{3,7}[。！？]', t) or UNSAFE.search(t) or plain(t) in used:
            continue
        try:
            t.encode('gb2312')  # Drop traditional characters.
            acoustic.phonemes(t)
        except (UnicodeEncodeError, ValueError):
            continue
        pool.add(t)

    def syllable(text):
        whole = lazy_pinyin(text)[0]
        return re.match('[zcs]h|[bpmfdtnlgkhjqxrzcsyw]?', whole)[0], whole

    short = spread_openings(rng.sample(sorted(pool), len(pool)), syllable, SHORT)
    OUT.mkdir(exist_ok=True)
    rng.shuffle(short)  # They came in the order of their openings.
    rows = [(f'{n}{i:04}', ''.join(texts[k:k + size])) for n, texts, size in (('b', short, 3), ('y', mixed, 2))
            for i, k in enumerate(range(0, len(texts), size))]
    (OUT / 'texts.tsv').write_text(''.join(f'{n}\t{t}\n' for n, t in rows), encoding='utf8')
    starts = Counter(syllable(t) for t in short)
    print(f'{len(short)} short of {len(pool)}, {len(starts)} first syllables, {len(mixed)} mixed, {len(test)} test')
    print('new words in the test', {k: len(v) for k, v in fresh.items()}, Counter(syllable(t)[0] for t in short).most_common())


if __name__ == '__main__':
    main()
