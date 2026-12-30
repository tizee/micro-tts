"""Written agent text to speakable Mandarin: numbers, dates, letters and a few English words."""

import re
from functools import lru_cache
from pathlib import Path

from pypinyin import load_phrases_dict

PAUSES = {'，': ',', '、': ',', '；': ',', '：': ',', '。': '.', '！': '!', '？': '?'}
DIGITS = '零一二三四五六七八九'
MEASURES = '个句条次份封位名项件种台天年周秒分小点倍行页张段处轮步块篇章家只本辆千万亿'
UNITS = {'%': '', '°C': '摄氏度', '℃': '摄氏度', 'ms': '毫秒', 's': '秒', 'min': '分钟', 'h': '小时',
         'kg': '公斤', 'km': '公里', 'cm': '厘米', 'mm': '毫米', 'm': '米'}
LETTERS = {
    'A': 'EY1', 'B': 'B IY1', 'C': 'S IY1', 'D': 'D IY1', 'E': 'IY1', 'F': 'EH1 F', 'G': 'JH IY1', 'H': 'EY1 CH',
    'I': 'AY1', 'J': 'JH EY1', 'K': 'K EY1', 'L': 'EH1 L', 'M': 'EH1 M', 'N': 'EH1 N', 'O': 'OW1', 'P': 'P IY1',
    'Q': 'K Y UW1', 'R': 'AA1 R', 'S': 'EH1 S', 'T': 'T IY1', 'U': 'Y UW1', 'V': 'V IY1',
    'W': 'D AH1 B AH0 L Y UW0', 'X': 'EH1 K S', 'Y': 'W AY1', 'Z': 'Z IY1'}
# Missing from CMUdict.
WORDS = {
    'config': 'K AH0 N F IH1 G', 'codex': 'K OW1 D EH2 K S', 'openai': 'OW2 P AH0 N EY1 AY1',
    'refactor': 'R IY0 F AE1 K T ER0', 'wi': 'W AY1', 'readme': 'R IY1 D M IY2', 'json': 'JH EY1 S AH0 N',
    'chatgpt': 'CH AE1 T JH IY2 P IY2 T IY1', 'kubernetes': 'K UW2 B ER0 N EH1 T IY0 Z'}
INITIALISMS = {'US', 'IT', 'AM', 'PM', 'ID', 'PR', 'SQL', 'URL'}  # Capitals that are also dictionary words.
ONES = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
        'seventeen eighteen nineteen').split()
TENS = '- - twenty thirty forty fifty sixty seventy eighty ninety'.split()

# pypinyin reads these wrong.
FIXES = {'重试': 'chóng shì', '行数': 'háng shù', '行代码': 'háng dài mǎ'}
FIXES |= {c + '行': f'{p} háng' for c, p in zip(DIGITS[1:] + '两十百几每这', 'yī èr sān sì wǔ liù qī bā jiǔ liǎng shí bǎi jǐ měi zhè'.split())}
load_phrases_dict({k: [[p] for p in v.split()] for k, v in FIXES.items()})


def digits(text):
    return ''.join(DIGITS[int(c)] for c in text)


def integer(value):
    """Read 0 to 9999 9999 9999 the way people count."""
    if value >= 10**12:
        return digits(str(value))
    for size, unit in ((10**8, '亿'), (10**4, '万')):
        if value >= size:
            high, low = divmod(value, size)
            gap = '零' if low and low < size // 10 else ''
            head = '两' if high == 2 else integer(high)
            return head + unit + (gap + integer(low) if low else '')
    out, zero = '', False
    for size, unit in ((1000, '千'), (100, '百'), (10, '十'), (1, '')):
        digit, value = divmod(value, size)
        if digit:
            out += ('零' if zero and out else '') + ('两' if digit == 2 and size == 1000 else DIGITS[digit]) + unit
        zero = not digit
    return out or '零'


def amount(value):
    return re.sub('^一十', '十', integer(value))


def number(text):
    whole, _, part = text.replace(',', '').partition('.')
    # Leading zeros and long runs are codes or phone numbers, not amounts.
    code = len(whole) > 1 and whole[0] == '0' or len(whole) >= 11
    read = digits(whole) if code else amount(int(whole))
    return read + ('点' + digits(part) if part else '')


def clock(match):
    hour, minute, second = (int(g) if g else None for g in match.groups())
    if hour > 24 or minute > 59 or (second or 0) > 59:
        raise ValueError(f'Not a time: {match[0]}')
    small = lambda n: ('零' if n < 10 else '') + amount(n)
    out = ('两' if hour == 2 else amount(hour)) + '点' + (small(minute) + '分' if minute or second else '')
    return out + (small(second) + '秒' if second else '')


def normalize(text):
    text = re.sub(r"(?<=[A-Za-z])[\u2019'](?=[A-Za-z])", '\0', text)  # Keep apostrophes, drop quotes.
    text = re.sub(r'[“”‘’"\'`*]', '', text).replace('\0', "'")
    text = re.sub(r'\s*(?:[（）()\[\]【】《》]|——|…+|\.{3,})\s*', '，', text)
    if not re.search(r'[\u4e00-\u9fff]', text) and re.search('[A-Za-z]{3}', text):  # Bare numbers stay Mandarin.
        text = normalize_english(text)
    text = re.sub(r'(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)',
                  lambda m: f'{digits(m[1])}年{amount(int(m[2]))}月{amount(int(m[3]))}日', text)
    text = re.sub(r'(?<=[\d%])\s*[-~～]\s*(?=\d)', '到', text)
    text = re.sub(r'(?<!\d)(\d{4}|\d{2})(?=年)', lambda m: digits(m[1]), text)
    text = re.sub(r'(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])', clock, text)
    text = re.sub(r'(?<![A-Za-z\d.])[vV]?(\d+(?:\.\d+){2,})', lambda m: '点'.join(map(number, m[1].split('.'))), text)
    value = r'\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?'
    text = re.sub(r'(?<![\dA-Za-z])-(?=\d)', '负', text)
    text = re.sub(rf'({value})\s*%', lambda m: '百分之' + number(m[1]), text)
    units = '|'.join(sorted(map(re.escape, UNITS), key=len, reverse=True))
    text = re.sub(rf'({value})\s*({units})(?![A-Za-z])',
                  lambda m: ('两' if m[1] == '2' else number(m[1])) + UNITS[m[2]], text)
    text = re.sub(rf'(?<![A-Za-z\d.第])2(?=\s*[{MEASURES}])', '两', text)
    text = re.sub(value, lambda m: number(m[0]), text)
    return re.sub(r'(?<=[A-Za-z])[-_/](?=[A-Za-z])|#', ' ', text)


def split(text):
    """Pauses, Latin words and runs of Chinese characters, after numbers became words."""
    text = normalize(text).translate(str.maketrans(',.!?;:', '，。！？；：'))
    if bad := re.sub(r"[\u4e00-\u9fffA-Za-z'，、；：。！？\s]", '', text):
        raise ValueError(f'Cannot read these characters: {bad}')
    text = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', text)
    return re.findall(r"[，、；：。！？]|[A-Za-z']+|[\u4e00-\u9fff]+", text)


@lru_cache(maxsize=1)
def cmudict():
    words = {}
    for line in Path('runs/en/cmudict.dict').read_text().splitlines():
        word, phones = line.split(' #')[0].split(' ', 1)
        words.setdefault(word, phones)
    return words


def spell(word):
    """Return [(phone, tone)] for one Latin word. Tones: 6 no stress, 7 main stress, 8 weaker stress."""
    low = word.lower()
    known = None if word in INITIALISMS else WORDS.get(low) or cmudict().get(low)
    if known is None and len(word) > 1 and low.endswith("'s"):
        return spell(word[:-2]) + [('Z', 6)]
    if known is None:
        if not word.isupper() or not word.isalpha():
            raise ValueError(f'No pronunciation for "{word}". Add it to WORDS in frontend.py')
        known = ' '.join(LETTERS[c] for c in word)
    return [(p.rstrip('012'), {'1': 7, '2': 8}.get(p[-1], 6)) for p in known.split()]


def english_number(value):
    if value < 20:
        return ONES[value]
    if value < 100:
        return TENS[value // 10] + (' ' + ONES[value % 10] if value % 10 else '')
    for size, unit in ((10**9, 'billion'), (10**6, 'million'), (1000, 'thousand'), (100, 'hundred')):
        if value >= size:
            rest = value % size
            return f'{english_number(value // size)} {unit}' + (' ' + english_number(rest) if rest else '')


def normalize_english(text):
    def say(match):
        whole, _, part = match[1].replace(',', '').partition('.')
        read = ' '.join(ONES[int(c)] for c in whole) if len(whole) > 12 else english_number(int(whole))
        return ' ' + read + (' point ' + ' '.join(ONES[int(c)] for c in part) if part else '') + ' '

    def clock(match):
        hour, minute = int(match[1]), int(match[2])
        if hour > 24 or minute > 59:
            raise ValueError(f'Not a time: {match[0]}')
        middle = ' oh ' if 0 < minute < 10 else ' '
        return english_number(hour) + (middle + english_number(minute) if minute else " o'clock")

    text = re.sub(r'(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])', clock, text)
    text = re.sub(r'(\d)\s*%', r'\1 percent', text)
    return re.sub(r'(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)', say, text)


def fix_yi(chunk, ends):
    """Correct the tone of 一 inside numbers. pypinyin only knows whole words."""
    for m in re.finditer('一', chunk):
        i = m.start()
        before, after = chunk[:i], chunk[i + 1:]
        if re.search(f'[{DIGITS}十第周期]$|[{DIGITS}十]点$', before) or re.match(f'[{DIGITS}十月]', after):
            ends[i] = 'i1'
        elif after[:1] in ('百', '千'):
            ends[i] = 'i4'
        elif after[:1] in ('万', '亿', '切'):
            ends[i] = 'i2'
    return ends
