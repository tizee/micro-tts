"""Which single sounds does the voice mix up? Pairs of common words that differ in one sound, each said in the same sentence.

P='env PYTHONPATH=training:runs/bench/run .venv/bin/python runs/bench/run/minimal.py'
$P pick              writes runs/seed/minimal.tsv: clip, contrast, place, pair, side, word, other word, text, text with the other word
$P say NAME          a pair from joint.py, or now for the voice in use, says runs/seed/NAME-minimal
minimal.sh runs/seed/NAME-minimal...   Whisper on the PC gives both texts of every clip a score, in runs/seed/NAME-minimal/score.tsv
$P report NAME...    only pairs that all of them have said, sorted by the last one. teacher shows what one can hope for

Plain dictation cannot test this: a recognizer guesses the more common word. Here it only chooses between two texts.
For the clips a and b of a pair, margin = [log P(A|a) - log P(B|a)] + [log P(B|b) - log P(A|b)]. A liking for one of the words
cancels out. Above zero the pair is told apart. A voice that says both words alike gets half of the pairs right by chance.
"""
import bz2
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LIST = Path('runs/seed/minimal.tsv')
PAIRS = 12  # For every contrast.
CARRIERS = {'zh': {'start': '{}这个词很常见。', 'middle': '他刚才说{}的时候很小声。', 'end': '我听到的是{}。'},
            'en': {'start': '{} 这个词很常见。', 'middle': '他刚才说 {} 的时候很小声。', 'end': '我听到的是 {}。'}}
# '' is a syllable without a first consonant. The names are those of lexicon.parts.
FIRST = 'z zh|c ch|s sh|zh ch|z c|j q|b p|d t|g k|n l|l r|f h|zh j|ch q|sh x|h |g |n '.split('|')
FINAL = 'in ing|en eng|an ang|ian iang|uan uang|uen ong|ai ei|ao ou|e uo|an ai|ie ve|i v'.split('|')
TONES = '1 2|1 4|2 3|2 4|3 4|1 3'.split('|')
ENGLISH_FIRST = 'P B|T D|K G|S SH|S TH|F TH|F V|W V|L R|N L|CH JH|CH SH|T TH|HH F'.split('|')
ENGLISH_VOWEL = 'IY IH|AE EH|EH IH|AH AA|UW UH|EY EH|AO OW|AE AH'.split('|')
ENGLISH_LAST = 'T D|K G|P T|T K|N NG|M N|S Z|S TH|L N'.split('|')


def choose(words, sounds, contrasts, count=PAIRS):
    """words: most common first. sounds: word -> tuple of slots. Keep pairs that differ in one slot, the most common first."""
    rank, by = {w: i for i, w in enumerate(words)}, defaultdict(list)
    for w in words:
        for i in range(len(sounds[w])):
            by[i, sounds[w][:i] + (None,) + sounds[w][i + 1:]].append(w)
    found = defaultdict(list)
    for (i, _), group in by.items():
        for k, a in enumerate(group):
            for b in group[k + 1:]:
                kind, x = sounds[a][i]
                y = sounds[b][i][1]
                for name in contrasts.get(kind, ()):
                    if {x, y} == set(name.split(' ')) and x != y:
                        found[kind, name].append((a, b) if x == name.split(' ')[0] else (b, a))
    for (kind, name), pairs in found.items():
        used, kept = Counter(), []
        for a, b in sorted(set(pairs), key=lambda p: (max(rank[p[0]], rank[p[1]]), p)):
            if len(kept) < count and used[a] < 1 and used[b] < 1:
                kept.append((a, b))
                used.update((a, b))
        yield kind, name, kept


def mandarin():
    from pypinyin.constants import PHRASES_DICT

    import lexicon
    usual = lexicon.load()[0]
    # Tatoeba has few common pairs for some sounds, so the written text of CPP helps.
    text = [line.split('\t')[-1] for line in Path('runs/corpus/tatoeba.tsv').read_text().splitlines()]
    text += [line.replace('\u2581', '') for line in Path('runs/cpp/train.sent').read_text().splitlines()]
    count = Counter(s[i:i + 2] for s in text for i in range(len(s) - 1))
    words = [w for w, n in count.most_common() if n > 4 and w in PHRASES_DICT and all(c in usual for c in w) and not set(w) & set('一不')]
    sounds = {}
    for w in words:
        slots = []
        for s in lexicon.chinese(w):
            start, end = lexicon.parts(s[:-1])
            slots += [('first', start), ('final', end), ('tone', s[-1])]
        sounds[w] = tuple(slots)
    words = [w for w in words if sounds[w][2][1] + sounds[w][5][1] != '33' and '5' not in (sounds[w][2][1], sounds[w][5][1])]
    return choose(words, sounds, {'first': FIRST, 'final': FINAL, 'tone': TONES})


def english():
    import corpus_en
    import lexicon
    known = corpus_en.load_dict()
    count = Counter()
    with bz2.open('runs/en/eng_sentences.tsv.bz2', 'rt', encoding='utf8') as f:
        for line in f:
            count.update(re.findall(r"(?<![A-Za-z'])[a-z]+(?![a-z'])", line.split('\t')[2]))  # Lower case only: no names.
    words, sounds = [], {}
    for w, n in count.most_common(4000):
        phones = [p.rstrip('012') for p in known.get(w, ())]
        if len(w) < 3 or corpus_en.SKIP.search(w) or [p.rstrip('012') for p in lexicon.english(w).split()] != phones:
            continue
        vowels = [i for i, p in enumerate(phones) if p[0] in 'AEIOU']
        if len(vowels) != 1:
            continue
        kind = lambda i: 'vowel' if i in vowels else 'first' if i == 0 else 'last' if i == len(phones) - 1 else 'inside'
        words.append(w)
        sounds[w] = tuple((kind(i), p) for i, p in enumerate(phones))
    # Two spellings of one sound cannot be told apart, so they must not stand for different words.
    return choose(words, sounds, {'first': ENGLISH_FIRST, 'vowel': ENGLISH_VOWEL, 'last': ENGLISH_LAST})


def pick():
    lines, n, chosen = [], 0, [(language, *g) for language, groups in (('zh', mandarin()), ('en', english())) for g in groups]
    for places in (('start', 'middle'), ('end',)):  # The end came later. The numbers of the older clips stay.
        for language, kind, name, pairs in chosen:
            for a, b in pairs:
                for place in places:
                    carrier = CARRIERS[language][place]
                    for side, (w, o) in enumerate(((a, b), (b, a))):
                        lines.append('\t'.join((f'{n:04d}', f'{language} {kind} {"/".join(x or "0" for x in name.split(" "))}', place,
                                                f'{a}/{b}', str(side), w, o, carrier.format(w), carrier.format(o))))
                        n += 1
    LIST.write_text('\n'.join(lines) + '\n')
    for language, kind, name, pairs in chosen:
        print(language, kind, name.replace(' ', '/') + ('0' if name.endswith(' ') else ''), len(pairs), ' '.join('/'.join(p) for p in pairs))
    print(n, 'clips')


def say(name):
    import soundfile as sf

    import acoustic
    from joint_judge import pair
    net, voice = pair(name)
    out = Path(f'runs/seed/{name}-minimal')
    out.mkdir(exist_ok=True)
    for line in LIST.read_text().splitlines():
        clip, *_, text, _ = line.split('\t')
        x = acoustic.synthesize(text, net, voice).numpy()
        sf.write(out / f'{clip}.wav', x * min(.12 / np.sqrt(np.mean(x**2)), .95 / abs(x).max()), 24000)


def margins(name):
    """(contrast, place, pair) -> margin in nats, with the two halves."""
    rows = [line.split('\t') for line in LIST.read_text().splitlines()]
    score = {k: float(a) - float(b) for k, a, b in (line.split('\t') for line in Path(f'runs/seed/{name}-minimal/score.tsv').read_text().splitlines())}
    halves = defaultdict(dict)
    for clip, contrast, place, words, side, *_ in rows:
        if clip in score:
            halves[contrast, place, words][int(side)] = score[clip]
    return {k: (v[0] + v[1], v[0], v[1]) for k, v in halves.items() if len(v) == 2}


def report(*names):
    data = {n: margins(n) for n in names}
    keys = set.intersection(*(set(d) for d in data.values()))
    groups = defaultdict(list)
    for k in sorted(keys):
        for g in (k[0], f'= {k[0][:2]} {k[1]}', '= all'):
            groups[g].append(k)
    last = names[-1]
    share = lambda n, g: np.mean([data[n][k][0] > 0 for k in groups[g]])
    print(f'{"":18} pairs ' + ' '.join(f'{n:>16}' for n in names) + '   told apart, median margin')
    for g in sorted(groups, key=lambda g: (g[0] != '=', share(last, g), np.median([data[last][k][0] for k in groups[g]]))):
        print(f'{g:18} {len(groups[g]):5} ' + ' '.join(f'{share(n, g):8.0%} {np.median([data[n][k][0] for k in groups[g]]):7.1f}' for n in names))
    for k in sorted(keys, key=lambda k: data[last][k][0]):
        if data[last][k][0] <= 0:
            print(f'mixed up by {last}: {k[0]:16} {k[1]:6} {k[2]}  ' + ' '.join(f'{n} {data[n][k][0]:.1f}' for n in names))


if __name__ == '__main__':
    {'pick': pick, 'say': say, 'report': report}[sys.argv[1]](*sys.argv[2:])
