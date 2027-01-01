"""A corpus for the sounds that minimal.py found weak: English endings such as heart/hard, and in against ing.

P='env PYTHONPATH=training:runs/bench/run .venv/bin/python runs/bench/run/ends.py'
$P pick      writes runs/corpus-ends/texts.tsv, and pairs.tsv: name, group, target, text, text with the other sound
$P choose    after three takes: keep the take of every text in which the right sound is the clearest, in {a,b,c}/kept.txt

No word of runs/seed/minimal.tsv is used, and no sentence frame of it. Names: e English endings, i in and ing.
"""
import bz2
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path('runs/corpus-ends')
# Pairs come from the test program. How often each word is read, by the weakness of its ending.
ENDINGS = {'S Z': 4, 'N NG': 6, 'T D': 2, 'K G': 3, 'P B': 2, 'F V': 1, 'M N': 1}
NAMES = 300  # Sentences with in or ing.
ODD = set('dick crap butt psych trans com con feigned verses hens oat await stark'.split())
FRAMES = '''老师让我们读 {}，读了三遍。|How do you spell {}?|{} 怎么拼？|Please say {} again.|黑板上写着 {}，你看到了吗？|I wrote {} on the paper.
请把 {} 翻译成中文。|We heard {} very clearly.|这一页没有 {}。|The word {} is on the next page.|{} 是什么意思？|My favorite word is {}.
我想说的是 {}，不是别的。|She said {}, not the other one.|你昨天是不是写了 {}？|{} is the answer.'''.replace('\n', '|').split('|')
WORD_FRAMES = '我们今天学习{}。|书上没有写{}。|{}是什么意思？|请再读一遍{}。'.split('|')


def pick():
    import acoustic
    import corpus_en
    import lexicon
    import minimal
    from pypinyin.constants import PHRASES_DICT
    rng = random.Random(11)
    tested = {w for line in minimal.LIST.read_text().splitlines() for w in line.split('\t')[5:7]}
    rows = []

    known, count = corpus_en.load_dict(), Counter()
    with bz2.open('runs/en/eng_sentences.tsv.bz2', 'rt', encoding='utf8') as f:
        for line in f:
            count.update(re.findall(r"(?<![A-Za-z'])[a-z]+(?![a-z'])", line.split('\t')[2]))
    words, sounds = [], {}
    for w, n in count.most_common(15000):
        phones = [p.rstrip('012') for p in known.get(w, ())]
        if n < 5 or len(w) < 3 or w in tested | ODD or corpus_en.SKIP.search(w) or [p.rstrip('012') for p in lexicon.english(w).split()] != phones:
            continue
        words.append(w)
        sounds[w] = tuple(('last' if i == len(phones) - 1 else 'inside', p) for i, p in enumerate(phones))
    deck = []
    for _, name, pairs in minimal.choose(words, sounds, {'last': list(ENDINGS)}, 400):
        for pair in pairs:
            for _ in range(ENDINGS[name]):
                deck = deck or rng.sample(FRAMES, len(FRAMES))
                frame = deck.pop()
                rows += [('e', name.replace(' ', '/'), w, frame.format(w), frame.format(o)) for w, o in (pair, pair[::-1])]

    usual = lexicon.load()[0]
    text = [line.split('\t')[-1] for line in Path('runs/corpus/tatoeba.tsv').read_text().splitlines()]
    letters = Counter(c for t in text for c in t if c in usual)
    split = lambda s: (*lexicon.parts(s[:-1]), s[-1])
    best = {}
    for c, _ in letters.most_common():
        best.setdefault(split(usual[c]), c)

    def other(t):
        """The same text with in and ing exchanged. It is nonsense, but takes of one text are only compared with each other."""
        out, changed = '', 0
        for c, s in zip(t, lexicon.chinese(t)):
            start, end, tone = split(s)
            partner = best.get((start, {'in': 'ing', 'ing': 'in'}.get(end), tone))
            out, changed = out + (partner or c), changed + bool(partner)
        return out, changed

    common = Counter(t[i:i + 2] for t in text for i in range(len(t) - 1))
    common += Counter(t[i:i + 2] for t in Path('runs/cpp/train.sent').read_text().replace('\u2581', '').splitlines() for i in range(len(t) - 1))
    two = [w for w, n in common.most_common() if n > 2 and w in PHRASES_DICT and w not in tested and all(c in usual for c in w) and not set(w) & set('一不')]
    slots = {w: tuple(x for s in lexicon.chinese(w) for x in zip(('first', 'final', 'tone'), split(s))) for w in two}
    for _, _, pairs in minimal.choose(two, slots, {'final': ['in ing']}, 400):
        rows += [('i', 'in/ing', w, f.format(w), f.format(o)) for p in pairs for f in WORD_FRAMES for w, o in (p, p[::-1])]

    plain = lambda t: re.sub(r'\W', '', t).lower()
    tests = [plain(t) for p in Path('runs/seed').glob('*.txt') for t in p.read_text().splitlines()]
    grams = {t[i:i + 8] for t in tests for i in range(max(1, len(t) - 7))}
    used = {plain(line.split('\t')[-1]) for p in Path('runs').glob('*/texts.tsv') if p.parent != OUT for line in p.read_text().splitlines()}
    pool = []
    for t in sorted(set(text)):
        if not re.fullmatch(r'[\u4e00-\u9fff]{6,14}[。！？]', t) or plain(t) in used or any(w in t for w in tested if len(w) == 2):
            continue
        if any(t[i:i + 8] in grams for i in range(len(t) - 7)) or plain(t) in grams or corpus_unsafe(t):
            continue
        try:
            t.encode('gb2312')
            changed = other(t[:-1])
        except (UnicodeEncodeError, ValueError):
            continue
        if changed[1] >= 2:
            pool.append((t, changed[0] + t[-1]))
    seen = Counter()
    syllables = {t: [s for s in lexicon.chinese(t[:-1]) if lexicon.parts(s[:-1])[1] in ('in', 'ing')] for t, _ in pool}
    rng.shuffle(pool)
    for _ in range(NAMES):  # Every syllable with in or ing gets its turn.
        at = max(range(len(pool)), key=lambda i: sum(.5 ** seen[s] for s in syllables[pool[i][0]]))
        t, o = pool.pop(at)
        seen.update(syllables[t])
        rows.append(('i', 'in/ing', '', t, o))

    OUT.mkdir(exist_ok=True)
    n, lines = Counter(), []
    for kind, group, target, right, wrong in rows:
        acoustic.phonemes(right)
        lines.append((f'{kind}{n[kind]:04d}', group, target, right, wrong))
        n[kind] += 1
    (OUT / 'texts.tsv').write_text(''.join(f'{r[0]}\t{r[3]}\n' for r in lines))
    (OUT / 'pairs.tsv').write_text(''.join('\t'.join(r) + '\n' for r in lines))
    print(len(lines), dict(Counter(r[1] for r in lines)), len({r[2] for r in lines if r[0][0] == 'e'}), 'English words,', len(seen), 'syllables with in or ing')
    assert not {r[2] for r in lines} & tested
    for r in rng.sample(lines, 14):
        print(*r, sep=' | ')


def corpus_unsafe(text):
    from corpus_short import UNSAFE
    return UNSAFE.search(text)


def choose():
    from bench import edits
    from corpus import sounds
    rows = [line.split('\t') for line in (OUT / 'pairs.tsv').read_text().splitlines()]
    margin, why = defaultdict(dict), Counter()
    for take in 'abc':
        heard = dict(line.split('\t') for line in (OUT / take / 'target/heard.tsv').read_text(encoding='utf8').splitlines())
        score = {k: float(a) - float(b) for k, a, b in (line.split('\t') for line in (OUT / take / 'target/score.tsv').read_text().splitlines())}
        buzz = set(re.findall(r'^(\w+) rejected for buzz', (OUT / take / 'verify.log').read_text(), re.M))
        for name, _, target, text, _ in rows:
            if name not in heard or name in buzz:
                why['no clean clip'] += 1
                continue
            want = sounds(text)
            try:
                got = sounds(heard[name])
            except ValueError:
                why['strange text'] += 1
                continue
            # A single word is hard to write down: one phone of it may differ, for score.tsv judges the ending. All else must be right.
            allowed = 0
            if target and got != want:
                size, at = len(sounds(target)), len(sounds(text.split(target)[0] or '，'))
                after = len(want) - at - size
                allowed = int(got[:at] == want[:at] and (not after or got[-after:] == want[-after:]))
            if edits(want, got) > allowed:
                why['misheard'] += 1
                continue
            margin[name][take] = score[name]
    best = {n: max(m, key=m.get) for n, m in margin.items()}
    kept, group = {}, {}
    for a, b in zip(rows[::2], rows[1::2]):  # The two words of a pair stand together.
        if a[2]:
            both = [margin[r[0]][best[r[0]]] if r[0] in best else None for r in (a, b)]
            # Alone, a score also holds how common the word is. Both words of a pair cancel that.
            ok = None not in both and sum(both) > 2
            why['pair not clear'] += 2 * (not ok)
            if not ok:
                continue
        for r in (a, b):
            if r[0] in best and margin[r[0]][best[r[0]]] > (-1e9 if a[2] else 0):
                kept[r[0]], group[r[0]] = best[r[0]], r[1]
    for take in 'abc':
        (OUT / take / 'kept.txt').write_text('\n'.join(n for n in kept if kept[n] == take) + '\n')
    several = [n for n in kept if len(margin[n]) == 3]
    gain = sum(margin[n][kept[n]] - sum(margin[n].values()) / 3 for n in several) / max(1, len(several))
    total = Counter(r[1] for r in rows)
    print(f'kept {len(kept)} of {len(rows)}:', ', '.join(f'{g} {n}/{total[g]}' for g, n in Counter(group.values()).items()), dict(why), dict(Counter(kept.values())))
    print(f'the best of three takes is {gain:.1f} nats clearer than the mean of the three')


if __name__ == '__main__':
    {'pick': pick, 'choose': choose}[sys.argv[1]]()
