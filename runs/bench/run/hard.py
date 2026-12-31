"""Choose sentences with the sounds that Whisper misheard most in the voice from joint.py.

PYTHONPATH=training .venv/bin/python runs/bench/run/hard.py 1200     writes runs/corpus-hard/texts.tsv

Those are n against ng at the end, syllables without a first consonant after a vowel, and pairs such as zh and ch close
together. Names: h from Tatoeba, w tongue twisters. No sentence shares eight characters in a row with a public test sentence.
"""
import re
import sys
from collections import Counter
from pathlib import Path

from pypinyin import lazy_pinyin

import acoustic

OUT = Path('runs/corpus-hard')
SIZE = 8
TWISTERS = '''
四是四，十是十，十四是十四，四十是四十。
山前有四十四棵死涩柿子树，山后有四十四只石狮子。
八百标兵奔北坡，炮兵并排北边跑。
牛郎恋刘娘，刘娘念牛郎。
老龙恼怒闹老农，老农恼怒闹老龙。
蓝教练是女教练，吕教练是男教练。
板凳宽，扁担长，扁担没有板凳宽，板凳没有扁担长。
陈庄城和程庄城，两庄城墙都有门。
天上有个盆，地下有个棚，盆碰棚，棚碰盆。
小琴爱弹琴，小青爱看星，琴声轻，星光明。
门外有四辆四轮大马车，你爱拉哪两辆就拉哪两辆。
哥挎瓜筐过宽沟，过沟筐漏瓜滚沟。
粉红墙上画凤凰，凤凰画在粉红墙。
红凤凰，黄凤凰，粉红凤凰花凤凰。
小华和胖娃，两人种花又种瓜。
七巷一个漆匠，西巷一个锡匠。
司机买雌鸡，仔细看雌鸡。
这是蚕，那是蝉，蚕常在叶里藏，蝉常在林里唱。
石小四和史肖石，一同来到阅览室。
九月九，九个酒迷喝醉酒。
打南坡走来个老婆婆，两手托着两笸箩。
白石白又滑，搬来白石搭白塔。
任命是任命，人名是人名，任命不是人名。
东洞庭，西洞庭，洞庭山上一根藤。
长虫围着砖堆转，转完砖堆钻砖堆。
金鹰轻轻停，银铃叮叮鸣。
新星比星新，星新心也新。
身上穿新衣，声音真清新。
他要阴历的日期，我要英雄的姓名。
张昌重新装窗，常章专程送床。
竹床重重撞主船，主船缓缓出长江。
哦，阿姨爱吃鹅，鹅饿了要喝水。
一鹅过河，河宽鹅饿，鹅渡过了河。
额外一位外婆，要我一块儿熬药。
早起找早餐，草草炒青菜。
三哥三嫂，请借给我三斗三升酸枣。
'''


def main(count):
    tests = [line for name in ('zh-meta.lst', 'zh-hardcase.lst') for line in Path('runs/seed', name).read_text().splitlines()]
    plain = lambda t: re.sub(r'\W', '', t)
    grams = lambda t: {t[i:i + SIZE] for i in range(len(t) - SIZE + 1)}
    # Every field, because the lists hold the text and the words of the prompt.
    banned = {g for line in tests for field in line.split('|') for g in grams(plain(field))}
    known = {plain(line.split('\t')[-1]) for p in Path('runs').glob('*/texts.tsv') if p.parent != OUT
             for line in p.read_text().splitlines()}

    def usable(text):
        if grams(plain(text)) & banned or plain(text) in known:
            return False
        try:
            text.encode('gb2312')  # Drop traditional characters.
            acoustic.phonemes(text)
        except (UnicodeEncodeError, ValueError):
            return False
        return True

    twisters = [t for t in TWISTERS.split() if usable(t)]
    texts = {line.split('\t')[2] for line in Path('runs/corpus/tatoeba.tsv').read_text().splitlines()}
    texts = {t for t in texts if re.fullmatch(r'[\u4e00-\u9fff，。！？、]+[。！？]', t) and 8 <= len(plain(t)) <= 28 and usable(t)}

    contrasts = {frozenset(p) for p in (('zh', 'ch'), ('z', 'zh'), ('c', 'ch'), ('s', 'sh'), ('j', 'q'), ('n', 'l'))}

    def features(text):
        out = set()
        for part in re.findall('[\u4e00-\u9fff]+', text):
            said = lazy_pinyin(part)
            first = [re.match('zh|ch|sh|[bpmfdtnlgkhjqxrzcs]?', s)[0] for s in said]
            out |= {('nasal', s) for s in said if re.search('[aei]ng?$', s)}
            out |= {('open', a[-1], b) for a, b, c in zip(said, said[1:], first[1:]) if not c and a[-1] in 'aeiouv'}
            out |= {('pair', said[i], said[j]) for i in range(len(said)) for j in range(i + 1, min(i + 4, len(said)))
                    if frozenset((first[i], first[j])) in contrasts}
        return out

    pool, seen, chosen = {t: features(t) for t in sorted(texts)}, Counter(), []
    while len(chosen) < count:
        best = max(pool, key=lambda t: sum(.5 ** seen[f] for f in pool[t]) / len(t) ** .5)
        seen.update(pool.pop(best))
        chosen.append(best)
    rows = [(f'w{i:04}', t) for i, t in enumerate(twisters)] + [(f'h{i:04}', t) for i, t in enumerate(chosen)]
    (OUT / 'texts.tsv').write_text(''.join(f'{n}\t{t}\n' for n, t in rows))
    kinds = Counter(k[0] for k in seen.elements())
    print(f'{len(twisters)} of {len(TWISTERS.split())} twisters, {len(chosen)} of {len(texts)} sentences, '
          f'{sum(len(plain(t)) for _, t in rows)} characters, sounds {dict(kinds)}')


if __name__ == '__main__':
    main(int(sys.argv[1]))
