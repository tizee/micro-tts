"""Written agent text to speakable Mandarin: numbers, dates, letters and a few English words."""

import re


PAUSES = {'，': ',', '、': ',', '；': ',', '：': ',', '。': '.', '！': '!', '？': '?'}
DIGITS = '零一二三四五六七八九'
MEASURES = '个句条次份封位名项件种台天年周秒分小点倍行页张段处轮步块篇章家只本辆千万亿元美欧英片杯瓶盒袋碗颗粒顿双把米斤公度口人'
UNITS = {'km/h': '公里每小时', 'm/s': '米每秒', 'kcal': '大卡', '°C': '摄氏度', '°F': '华氏度', 'min': '分钟', 'ms': '毫秒', 'kg': '公斤',
         'mg': '毫克', 'km': '公里', 'cm': '厘米', 'mm': '毫米', 'ml': '毫升', 'mL': '毫升', '℃': '摄氏度', '°': '度',
         's': '秒', 'h': '小时', 'm': '米', 'g': '克', 'L': '升'}  # Longer units first.
ENGLISH_UNITS = {'km/h': 'kilometers per hour', '°C': 'degrees Celsius', '°F': 'degrees Fahrenheit', 'km': 'kilometers',
                 'kg': 'kilograms', 'ml': 'milliliters', 'mL': 'milliliters', '℃': 'degrees Celsius', '°': 'degrees'}
MONEY = {'¥': ('元', 'yuan', ''), '￥': ('元', 'yuan', ''), '$': ('美元', 'dollar', 'cent'), '€': ('欧元', 'euro', 'cent'),
         '£': ('英镑', 'pound', 'penny')}
MONTHS = 'January February March April May June July August September October November December'.split()
# Full-width letters and signs, but not the Chinese marks, and other forms of the hyphen.
WIDE = {c: c - 0xFEE0 for c in range(0xFF01, 0xFF5E) if chr(c) not in '！（），：；？'} | {ord(c): '-' for c in '−–'}
VALUE = r'(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)'
LINK = r"(?:https?://|www\.)[A-Za-z0-9_\-.~:/?#@!$&'()*+,;=%]*[A-Za-z0-9/]"
LETTERS = {
    'A': 'EY1', 'B': 'B IY1', 'C': 'S IY1', 'D': 'D IY1', 'E': 'IY1', 'F': 'EH1 F', 'G': 'JH IY1', 'H': 'EY1 CH',
    'I': 'AY1', 'J': 'JH EY1', 'K': 'K EY1', 'L': 'EH1 L', 'M': 'EH1 M', 'N': 'EH1 N', 'O': 'OW1', 'P': 'P IY1',
    'Q': 'K Y UW1', 'R': 'AA1 R', 'S': 'EH1 S', 'T': 'T IY1', 'U': 'Y UW1', 'V': 'V IY1',
    'W': 'D AH1 B AH0 L Y UW0', 'X': 'EH1 K S', 'Y': 'W AY1', 'Z': 'Z IY1'}
ACRONYMS = {'NASA', 'JSON', 'RAM', 'ROM', 'GIF', 'PIN', 'SIM', 'LAN', 'OK', 'CUDA', 'ASCII', 'README', 'YAML', 'BIOS'}  # Said as words.
ONES = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
        'seventeen eighteen nineteen').split()
TENS = '- - twenty thirty forty fifty sixty seventy eighty ninety'.split()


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


def fraction(match):
    """3/4 is a fraction, 12/25 a date, and 120/80 only two numbers."""
    a, b = int(match[1]), int(match[2])
    date = 1 <= a <= 12 and 1 <= b <= 31
    if date and (b > 10 or a >= b):
        return f'{amount(a)}月{amount(b)}日'
    return f'{amount(b)}分之{amount(a)}' if 0 < a < b else match[0]


def money(match):
    sign, value, more = match.groups()
    value = re.sub(r'(\.\d*?)0+$', r'\1', value).rstrip('.')
    return ('两' if value == '2' else number(value)) + (more or '') + MONEY[sign][0]


def normalize(text):
    text = re.sub(r'!?\[([^\[\]\n]*)\]\([^()\s]*\)', r'\1', text.translate(WIDE))  # Markdown links.
    english = not re.search(r'[\u4e00-\u9fff]', text) and bool(re.search('[A-Za-z]{3}', text))  # Bare numbers stay Mandarin.
    say = english_digits if english else digits
    text = re.sub(rf'(?:(?:链接|网址)\s*[:：]?\s*)?{LINK}', ' link ' if english else '链接', text)
    text = re.sub(r'(?<=\d)\s*[×*]\s*(?=\d)', ' times ' if english else '乘', text)
    text = re.sub(r"(?<=[A-Za-z])[\u2019'](?=[A-Za-z])", '\0', text)  # Keep apostrophes, drop quotes.
    text = re.sub(r'[“”‘’"\'`*「」『』]', '', text).replace('\0', "'")
    text = re.sub(r'\s*→\s*', ' to ' if english else '到', text)
    text = re.sub(r'\s*(?:[（）()\[\]【】《》|•●▪]|—+|…+|\.{3,})\s*', '，', text)
    text = re.sub(r'(?<![A-Za-z])(Mr|Mrs|Ms|Dr|vs)\.', r'\1', text)
    text = re.sub(r'(?<![A-Za-z.])([A-Za-z])\.([A-Za-z])\.', lambda m: (m[1] + m[2]).upper(), text)  # U.S.
    text = re.sub(r'(?<=\d)\s*([AaPp])[Mm](?![A-Za-z])', lambda m: f' {m[1].upper()}M', text)
    text = re.sub(r'(?<=[A-Za-z0-9])\.(?=[a-z])', ' dot ' if english else '点', text)  # Names of sites and files.
    # Phone numbers, before a hyphen can mean "to".
    text = re.sub(r'(?<![\d-])(?:0\d{2,3}-\d{7,8}|\d{3,4}-\d{3,4}-\d{3,4})(?![\d-])',
                  lambda m: '，'.join(map(say, m[0].split('-'))), text)
    # Trains, flights and orders: G1234. Codes after their name.
    text = re.sub(r'(?<![A-Za-z\d])([A-Z]{1,3})-?(\d{3,})(?!\d|[.,]\d)', lambda m: f'{m[1]} {say(m[2])}', text)
    text = re.sub(r'((?<![\d\s])号|码)(\s*[是为:：]?\s*)(\d{3,})(?!\d|[.,]\d)', lambda m: m[1] + m[2] + digits(m[3]), text)
    if english:
        text = normalize_english(text)
    text = re.sub(r'(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)',
                  lambda m: f'{digits(m[1])}年{amount(int(m[2]))}月{amount(int(m[3]))}日', text)
    text = re.sub(r'(?<=[\d%])\s*[-~～]\s*(?=\d)', '到', text)
    text = re.sub(r'[~～]\s*(?=\d)', '约', text)
    # 98年 and 26年3月 are years, 10年 is how long.
    text = re.sub(r'(?<!\d)(\d{4}|[05-9]\d(?=年(?![代前后内间来]))|\d{2}(?=年\s*(?:\d{1,2}\s*月|[底初末])))(?=年)', lambda m: digits(m[1]), text)
    text = re.sub(r'(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])', clock, text)
    text = re.sub(r'(?<![A-Za-z\d.])[vV]?(\d+(?:\.\d+){2,})', lambda m: '点'.join(map(number, m[1].split('.'))), text)
    text = re.sub(r'(?<![\d/.])(\d{1,2})/(\d{1,3})(?![\d/]|\.\d)', fraction, text)
    text = re.sub(rf'([¥￥$€£])\s*({VALUE})(\s*[万亿千百]+)?', money, text)
    text = re.sub(r'(?<=0)\+(?!\s*\d)', '多', text)  # 1000+
    text = re.sub(r'\+\s*(?=\d)', '加', text)
    text = re.sub(r'(?<=\d)\s*=\s*(?=\d)', '等于', text)
    text = re.sub(r'(?<![\dA-Za-z])-(?=\d)', '负', text)
    text = re.sub(rf'({VALUE})\s*%', lambda m: '百分之' + number(m[1]), text)
    text = re.sub(rf"({VALUE})\s*({'|'.join(UNITS)})(?![A-Za-z])",
                  lambda m: ('两' if m[1] == '2' else number(m[1])) + UNITS[m[2]], text)
    text = re.sub(rf'(?<![A-Za-z\d.第])2(?=\s*(?:到\s*\d+\s*)?[{MEASURES}])', '两', text)
    text = re.sub(VALUE, lambda m: number(m[0]), text).replace('㎡', '平方米')
    text = re.sub(r'(?<=[次个元步杯块米里斤字卡件页篇条])\s*/\s*(?=[秒分小天日周月年人次个公米斤平])', '每', text)
    text = re.sub(r'[~～]+|(?:^|(?<=\s))-+(?=\s)', '，', text)  # A drawn-out end, or a dash that stands alone.
    text = re.sub(r'\bA(?= [a-z])', 'a', text)  # The word, not the letter.
    text = re.sub(r'(?<=[A-Za-z])\s*&\s*(?=[A-Za-z])', ' and ', text)
    text = text.replace('&', ' and ' if english else '和').replace('@', ' at ')
    return re.sub(r'(?<=[A-Za-z])[-_/](?=[A-Za-z])|#', ' ', text).replace('/', '，')


def split(text):
    """Pauses, Latin words and runs of Chinese characters, after numbers became words."""
    text = normalize(text).translate(str.maketrans(',.!?;:', '，。！？；：'))
    if bad := re.sub(r"[\u4e00-\u9fffA-Za-z'，、；：。！？\s]", '', text):
        raise ValueError(f'Cannot read these characters: {bad}')
    text = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', text)
    return re.findall(r"[，、；：。！？]|[A-Za-z']+|[\u4e00-\u9fff]+", text)


def spell(word):
    """Return [(phone, tone)] for one Latin word. Tones: 6 no stress, 7 main stress, 8 weaker stress."""
    import lexicon  # Numbers alone do not need the dictionary, nor PyTorch.
    if word.lower().endswith("'s") and len(word) > 2:
        phones = spell(word[:-2])
        last = phones[-1][0]
        if last in ('S', 'Z', 'SH', 'ZH', 'CH', 'JH'):
            return phones + [('IH', 6), ('Z', 6)]
        return phones + [('S' if last in ('P', 'T', 'K', 'F', 'TH') else 'Z', 6)]
    # Short capitals are read letter by letter: API, GPU, US.
    letters = word.isupper() and word.isalpha() and word not in ACRONYMS and word != 'I' and (len(word) < 5 or not set(word) & set('AEIOU'))
    known = ' '.join(LETTERS[c] for c in word) if letters else lexicon.english(word.lower())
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


def english_digits(text):
    return ' ' + ' '.join(ONES[int(c)] for c in text) + ' '


def english_value(text):
    whole, _, part = text.replace(',', '').partition('.')
    read = english_digits(whole).strip() if len(whole) > 12 else english_number(int(whole))
    return read + (' point ' + english_digits(part).strip() if part else '')


def english_money(match):
    sign, value, more = match.groups()
    _, name, small = MONEY[sign]
    whole, _, part = value.replace(',', '').partition('.')
    plural = '' if name == 'yuan' else 's'
    if more or not small or len(part) != 2:
        return f' {english_value(value)} {more or ""} {name}{"" if value == "1" and not more else plural} '
    out = f' {english_value(whole)} {name}{"" if whole == "1" else plural} '
    cents = int(part)
    return out + (f'and {english_number(cents)} {small if cents == 1 else "pence" if small == "penny" else small + "s"} ' if cents else '')


def normalize_english(text):
    def clock(match):
        hour, minute, half = int(match[1]), int(match[2]), match[3] or ''
        if hour > 24 or minute > 59:
            raise ValueError(f'Not a time: {match[0]}')
        middle = ' oh ' if 0 < minute < 10 else ' '
        return english_number(hour) + (middle + english_number(minute) if minute else '' if half else " o'clock") + half

    def date(match):
        month, day = int(match[2]), int(match[3])
        return f' {MONTHS[month - 1]} {english_number(day)}, {english_number(int(match[1]))} ' if 0 < month < 13 else match[0]

    def part(match):
        a, b = int(match[1]), int(match[2])
        name = {2: 'half', 3: 'third', 4: 'quarter'}.get(b)
        return f' {english_number(a)} {name}{"s" if a > 1 else ""} ' if name and 0 < a < b else match[0]

    text = re.sub(r'(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)', date, text)
    text = re.sub(r'(?<=[\d%])\s*[-~～]\s*(?=\d)', ' to ', text)
    text = re.sub(r'[~～]\s*(?=\d)', 'about ', text)
    text = re.sub(r'(?<![\d:])(\d{1,2}):(\d{2})( [AP]M)?(?![\d:])', clock, text)
    text = re.sub(r'(?<![\d/.])(\d{1,2})/(\d{1,3})(?![\d/]|\.\d)', part, text)
    text = re.sub(rf'([¥￥$€£])\s*({VALUE})(?:\s*(thousand|million|billion)(?![A-Za-z]))?', english_money, text)
    text = re.sub(r'(\d)\s*%', r'\1 percent', text)
    text = re.sub(rf"({VALUE})\s*({'|'.join(ENGLISH_UNITS)})(?![A-Za-z])", lambda m: f'{m[1]} {ENGLISH_UNITS[m[2]]}', text)
    text = re.sub(r'\+', ' plus ', text)
    text = re.sub(r'(?<=\d)\s*=\s*(?=\d)', ' equals ', text)
    text = re.sub(r'(?<![\dA-Za-z])-(?=\d)', 'minus ', text)
    return re.sub(VALUE, lambda m: f' {english_value(m[0])} ', text)
