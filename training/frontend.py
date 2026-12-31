"""Written agent text to speakable Mandarin: numbers, dates, letters and a few English words."""

import re


PAUSES = {'，': ',', '、': ',', '；': ',', '：': ',', '。': '.', '！': '!', '？': '?'}
DIGITS = '零一二三四五六七八九'
MEASURES = '个句条次份封位名项件种台天年周秒分小点倍行页张段处轮步块篇章家只本辆千万亿元美欧英片杯瓶盒袋碗颗粒顿双把米斤公度口人岁支根场首朵棵套盘座间道串笔箱包桶罐节趟遍枚滴吨升克'
# Longer units first. Two of them with a slash are read as 每, so only odd pairs stand here.
UNITS = {'L/100km': '升每百公里', 'mmHg': '毫米汞柱', 'Mbps': '兆比特每秒', 'Gbps': '吉比特每秒', 'kbps': '千比特每秒', 'mmol': '毫摩尔', 'kcal': '大卡',
         'inch': '英寸', 'MB/s': ' MB 每秒', 'GB/s': ' GB 每秒', 'KB/s': ' KB 每秒', 'mAh': '毫安时', 'kWh': '千瓦时', 'GHz': '吉赫', 'MHz': '兆赫',
         'kHz': '千赫', 'kPa': '千帕', 'hPa': '百帕', 'MPa': '兆帕', 'fps': '帧每秒', 'rpm': '转每分钟', 'mph': '英里每小时', 'mol': '摩尔', 'km²': '平方公里',
         'cm²': '平方厘米', 'mm²': '平方毫米', 'cm³': '立方厘米', 'km2': '平方公里', 'cm2': '平方厘米', 'mm2': '平方毫米', 'cm3': '立方厘米', 'min': '分钟',
         'cal': '卡', '°C': '摄氏度', '°F': '华氏度', 'ms': '毫秒', 'μs': '微秒', 'ns': '纳秒', 'kg': '公斤', 'mg': '毫克', 'μg': '微克', 'km': '公里',
         'dm': '分米', 'cm': '厘米', 'mm': '毫米', 'μm': '微米', 'nm': '纳米', 'ml': '毫升', 'mL': '毫升', 'dL': '分升', 'm²': '平方米', 'm³': '立方米',
         'm2': '平方米', 'm3': '立方米', 's²': '平方秒', 'Hz': '赫兹', 'dB': '分贝', 'Pa': '帕', 'Wh': '瓦时', 'kW': '千瓦', 'MW': '兆瓦', 'mW': '毫瓦', 'kV': '千伏',
         'mV': '毫伏', 'mA': '毫安', 'kJ': '千焦', 'kΩ': '千欧', 'lb': '磅', 'oz': '盎司', 'ft': '英尺', 'ha': '公顷', 'px': '像素', '℃': '摄氏度', '℉': '华氏度',
         '°': '度', 's': '秒', 'h': '小时', 'm': '米', 'g': '克', 't': '吨', 'L': '升', 'W': '瓦', 'V': '伏', 'Ω': '欧姆'}
ENGLISH_UNITS = {'km/h': 'kilometers per hour', 'm/s': 'meters per second', 'mAh': 'milliamp hours', 'kWh': 'kilowatt hours', 'GHz': 'gigahertz',
                 'MHz': 'megahertz', 'kHz': 'kilohertz', 'fps': 'frames per second', 'mph': 'miles per hour', 'km²': 'square kilometers',
                 '°C': 'degrees Celsius', '°F': 'degrees Fahrenheit', 'm²': 'square meters', 'm³': 'cubic meters', 'km': 'kilometers', 'cm': 'centimeters',
                 'mm': 'millimeters', 'kg': 'kilograms', 'mg': 'milligrams', 'ml': 'milliliters', 'mL': 'milliliters', 'ms': 'milliseconds', 'Hz': 'hertz',
                 'dB': 'decibels', 'kW': 'kilowatts', 'lb': 'pounds', 'oz': 'ounces', 'ft': 'feet', '℃': 'degrees Celsius', '℉': 'degrees Fahrenheit',
                 '°': 'degrees', 'm': 'meters', 'g': 'grams', 'h': 'hours', 'L': 'liters', 'W': 'watts', 'V': 'volts'}
# A number may follow, as in 8h30min, but 1V1 is a duel.
UNIT, ENGLISH_UNIT = (rf"({'|'.join(units)})(?![A-Za-z]|(?<=V)\d)" for units in (UNITS, ENGLISH_UNITS))
SIGNS = {'±': ('正负', ' plus or minus '), '≈': ('约等于', ' is about '), '≠': ('不等于', ' is not equal to '), '≥': ('大于等于', ' greater than or equal to '),
         '≤': ('小于等于', ' less than or equal to '), '>': ('大于', ' greater than '), '<': ('小于', ' less than '), '÷': ('除以', ' divided by '),
         '√': ('根号', ' the square root of '), '∞': ('无穷大', ' infinity '), 'π': ('派', ' pi ')}
POWERS = '⁰¹²³⁴⁵⁶⁷⁸⁹'
CALLS = '拨打|致电|呼叫|热线|客服|电话|打|拨'
RESULTS = '获胜|战胜|击败|取胜|险胜|大胜|完胜|领先|落后|战平|逆转'
SCREENS = '视频|画质|屏|显示|分辨|电视|高清|超清'  # 4k before these is not 4000.
MONEY = {'¥': ('元', 'yuan', ''), '￥': ('元', 'yuan', ''), '$': ('美元', 'dollar', 'cent'), '€': ('欧元', 'euro', 'cent'),
         '£': ('英镑', 'pound', 'penny')}
MONTHS = 'January February March April May June July August September October November December'.split()
# Full-width letters and signs, but not the Chinese marks, and other forms of the hyphen.
WIDE = {c: c - 0xFEE0 for c in range(0xFF01, 0xFF5E) if chr(c) not in '！（），：；？'} | {ord(a): b for a, b in zip('−–µ\u2126′″', '--μΩ\'"')}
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
    sign, value, more, last, last_more = match.groups()

    def read(value, more):
        value = re.sub(r'(\.\d*?)0+$', r'\1', value).rstrip('.')
        return ('两' if value == '2' else number(value)) + (more or '')

    return read(value, more) + ('到' + read(last, last_more) if last else '') + MONEY[sign][0]


def score(match, english):
    """3:2 is a score or a ratio. 9:30 is a time, unless the words around it say otherwise. 2-1 needs such words."""
    a, sign, b = match.groups()
    named = re.search(r'(?:比分|比例|比率)\s*[是为:：]?\s*$', match.string[:match.start()]) or re.match(rf'\s*(?:{RESULTS})', match.string[match.end():])
    time = len(a) < 3 and len(b) == 2 and int(a) <= 24 and int(b) <= 59
    return f'{a} to {b}' if english and sign == ':' and not time else f'{a}比{b}' if not english and (named or sign == ':' and not time) else match[0]


def power(match, english):
    n = int(''.join(str(POWERS.index(c)) if c in POWERS else c for c in match[0].lstrip('^')))
    if english:
        return {2: ' squared', 3: ' cubed'}.get(n, f' to the power of {n}')
    return {2: '的平方', 3: '的立方'}.get(n, f'的{n}次方')


def thousands(match):
    """15k and 1.5k as plain numbers."""
    return '到'.join(str(int(a + b.ljust(3, '0'))) for a, _, b in (v.partition('.') for v in match.groups() if v))


def dotted(match):
    year, month, day = match.groups()
    return f'{year}-{month}-{day}' if 1 <= int(month) <= 12 and 1 <= int(day) <= 31 else match[0]


def normalize(text):
    text = re.sub(r'!?\[([^\[\]\n]*)\]\([^()\s]*\)', r'\1', text.translate(WIDE))  # Markdown links.
    english = not re.search(r'[\u4e00-\u9fff]', text) and bool(re.search('[A-Za-z]{3}', text))  # Bare numbers stay Mandarin.
    say = english_digits if english else digits
    pick = lambda chinese, other: other if english else chinese
    raised = lambda t, before: re.sub(rf'(?<=[{before}])(?:[{POWERS}]+|\^\d+)', lambda m: power(m, english), t)
    text = re.sub(rf'(?:(?:链接|网址)\s*[:：]?\s*)?{LINK}', ' link ' if english else '链接', text)
    text = re.sub('[Ⅰ-Ⅻⅰ-ⅻ]', lambda m: str(ord(m[0]) % 16 + 1), text)
    text = re.sub('[①-⑳]', lambda m: f'{ord(m[0]) - 0x245F}，', text)
    text = re.sub(r'(?<!\d)([01]?\d|2[0-4])：([0-5]\d)(?!\d)', r'\1:\2', text)
    text = re.sub(r"(?<!\d)(\d{1,3})'(\d{1,2})\"", pick(r'\1分\2秒', r'\1 minutes \2 seconds'), text)
    text = re.sub(r'(?<![A-Za-z])([CF])#', r'\1 sharp ', text)
    text = re.sub(r'(?<![A-Za-z])N[Oo]\.\s*(?=\d)', pick('第', 'number '), text)
    text = raised(text, r'\d')
    text = re.sub(r'(?<=\d)\s*[×*]\s*(?=\d)', ' times ' if english else '乘', text)
    text = re.sub(r"(?<=[A-Za-z])[\u2019'](?=[A-Za-z])", '\0', text)  # Keep apostrophes, drop quotes.
    text = re.sub(r'[“”‘’"\'`*「」『』·]', '', text).replace('\0', "'")
    text = re.sub(r'\s*(?:→|[-=]>)\s*', ' to ' if english else '到', text)
    text = re.sub('>=', '≥', re.sub('<=', '≤', text))
    text = re.sub(r'(?<=\S)( *)([<>])(?= *-?\d)', lambda m: pick(*SIGNS[m[2]]), text)  # Not the mark of a quotation.
    text = re.sub('[±≈≠≥≤÷√∞π]', lambda m: pick(*SIGNS[m[0]]), text)
    text = re.sub(r'(?<=\d)\s*([-/])\s*(?=\d+(?:\.\d+)?\s*=)', lambda m: pick('减', ' minus ') if m[1] == '-' else pick('除以', ' divided by '), text)
    text = re.sub(r'\s*(?:[（）()\[\]【】《》|•●▪]|—+|…+|\.{3,})\s*', '，', text)
    text = re.sub(r'(?<![A-Za-z])(Mr|Mrs|Ms|Dr|vs)\.', r'\1', text)
    text = re.sub(r'(?<![A-Za-z.])([A-Za-z])\.([A-Za-z])\.', lambda m: (m[1] + m[2]).upper(), text)  # U.S.
    text = re.sub(r'(?<=\d)\s*([AaPp])[Mm](?![A-Za-z])', lambda m: f' {m[1].upper()}M', text)
    text = re.sub(r'(?<=[A-Za-z0-9])\.(?=[a-z])', ' dot ' if english else '点', text)  # Names of sites and files.
    text = re.sub(r'(?<![\d:.-])(\d{1,3})([:-])(\d{1,3})(?![\d:-]|\.\d)', lambda m: score(m, english), text)
    text = re.sub(r'(?<![\d.])((?:19|20)\d\d)\.(\d{1,2})\.(\d{1,2})(?![\d.])', dotted, text)
    text = re.sub(r'(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])', lambda m: pick('点', ' dot ').join(map(say, m[0].split('.'))), text)
    # Phone numbers, before a hyphen can mean "to".
    text = re.sub(r'\+86[\s-]*(?=1\d{2}[\s-]?\d{4}[\s-]?\d{4}(?!\d))', pick('加八六，', 'plus eight six, '), text)
    text = re.sub(r'(?<![\d-])(?:1\d\d \d{4} \d{4}|[48]00 \d{3} \d{4})(?!\d)', lambda m: '，'.join(map(say, m[0].split(' '))), text)
    text = re.sub(r'(?<![\d.,])[48]00\d{7}(?!\d)', lambda m: say(m[0]), text)
    text = re.sub(r'(?<![\d-])(?:0\d{2,3}-\d{7,8}|\d{3,4}-\d{3,4}-\d{3,4})(?![\d-])',
                  lambda m: '，'.join(map(say, m[0].split('-'))), text)
    # Trains, flights and orders: G1234. Codes after their name.
    text = re.sub(r'(?<![A-Za-z\d])([A-Z]{1,3})-?(\d{3,})(?!\d|[.,]\d)', lambda m: f'{m[1]} {say(m[2])}', text)
    text = re.sub(r'((?<![\d\s])号|码)(\s*[是为:：]?\s*)(\d{3,})(?!\d|[.,]\d)', lambda m: m[1] + m[2] + digits(m[3]), text)
    text = re.sub(rf'((?:{CALLS})\s*)(\d{{3,}})(?:(\s*[或和、]\s*)(\d{{3,}}))?(?!\d|[.,]\d|\s*[{MEASURES}多余几毫])',
                  lambda m: m[1] + digits(m[2]) + (m[3] + digits(m[4]) if m[4] else ''), text)
    if english:
        text = normalize_english(text)
    text = re.sub(r'(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)',
                  lambda m: f'{digits(m[1])}年{amount(int(m[2]))}月{amount(int(m[3]))}日', text)
    text = re.sub(r'(?<![\d/])((?:19|20)\d\d)/(\d{1,2})(?![\d/]|\s*[年赛学财])',
                  lambda m: f'{digits(m[1])}年{amount(int(m[2]))}月' if 1 <= int(m[2]) <= 12 else m[0], text)
    text = re.sub(rf'(?<=\d)({UNIT}|[万亿元岁号日月年点])[-~～](?=[¥￥$€£-]?\d)', r'\1到', text)
    text = re.sub(r'(?<=[\d%])\s*(?:[-~～]\s*(?=\d)|[~～]\s*(?=-\d))', '到', text)
    text = re.sub(r'(?<!\d)((?:1[5-9]|20)\d0)s(?![A-Za-z])', lambda m: digits(m[1]) + '年代', text)
    text = re.sub(r'(?<!\d)(\d{4})(?=到\d{4}\s*年)', lambda m: digits(m[1]), text)
    text = re.sub(rf'(?<![A-Za-z\d.,])(?:(\d+(?:\.\d{{1,3}})?)到)?(\d+(?:\.\d{{1,3}})?)k(?![A-Za-z\d]|\s*(?:{SCREENS}))', thousands, text)
    text = re.sub(r'(?<=\d)(?:w(?![A-Za-z\d])|W(?=\+))', '万', text)
    text = re.sub(r'[~～]\s*(?=\d)', '约', text)
    # 98年 and 26年3月 are years, 10年 is how long.
    text = re.sub(r'(?<!\d)(\d{4}(?=\s*年)|[05-9]\d(?=年(?![代前后内间来]))|\d{2}(?=年\s*(?:\d{1,2}\s*月|[底初末])))(?=\s*年)', lambda m: digits(m[1]), text)
    text = re.sub(r'(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])', clock, text)
    text = re.sub(r'(?<![A-Za-z\d.])[vV]?(\d+(?:\.\d+){2,})', lambda m: '点'.join(map(number, m[1].split('.'))), text)
    text = re.sub(r'(?<![\d/.])(\d{1,2})/(\d{1,3})(?![\d/]|\.\d)', fraction, text)
    text = re.sub(rf'([¥￥$€£])\s*({VALUE})(\s*[万亿千百]+)?(?:到[¥￥$€£]?({VALUE})(\s*[万亿千百]+)?)?(?:\s*(?:元|美元|欧元|英镑))?', money, text)
    text = re.sub(r'(?<=[万亿])\+(?!\s*\d)', '加', text)
    text = re.sub(r'(?<=0)\+(?!\s*\d)', '多', text)  # 1000+
    text = re.sub(r'\+\s*(?=\d)', '加', text)
    text = re.sub(r'(?<=[A-Za-z])\++(?![A-Za-z\d+])', lambda m: '加' * len(m[0]), text)  # A+, C++
    text = re.sub(r'(?<=[A-Za-z\d\u4e00-\u9fff])\s*=\s*(?=-?\d)', '等于', text)
    text = re.sub(r'(?<![\dA-Za-z])-(?=\d)', '负', text)
    text = re.sub(rf'({VALUE})到({VALUE})\s*%', lambda m: f'百分之{number(m[1])}到{number(m[2])}', text)
    text = re.sub(rf'({VALUE})\s*([%‰])', lambda m: ('百' if m[2] == '%' else '千') + '分之' + number(m[1]), text)
    text = re.sub(rf'({VALUE})(\s*[万亿千百]+)?\s*{UNIT}(?:/{UNIT})?',
                  lambda m: ('两' if m[1] == '2' else number(m[1])) + (m[2] or '') + UNITS[m[3]] + ('每' + UNITS[m[4]] if m[4] else ''), text)
    text = re.sub(rf'(?<=[次个元步杯块米里斤字卡件页篇条])\s*/\s*{UNIT}', lambda m: '每' + UNITS[m[1]], text)
    text = re.sub(rf'(?<![A-Za-z\d.第])(?<!第\s)2(?!\s*年级)(?=\s*(?:到\s*\d+\s*)?[{MEASURES}])', '两', text)
    text = re.sub(VALUE, lambda m: number(m[0]), text).replace('㎡', '平方米')
    text = re.sub(r'(?<=[次个元步杯块米里斤字卡件页篇条克升时])\s*/\s*(?=[秒分小天日周月年人次个公米斤平])', '每', text)
    text = re.sub(r'[~～]+|(?:^|(?<=\s))-+(?=\s)', '，', text)  # A drawn-out end, or a dash that stands alone.
    text = re.sub(r'(?<=[\u4e00-\u9fff])\s*-+\s*(?=[\u4e00-\u9fff])', '，', text)  # 北京-上海
    text = raised(text, 'A-Za-z')
    text = re.sub(r'\bA(?= [a-z])', 'a', text)  # The word, not the letter.
    text = re.sub(r'(?<=[A-Za-z])\s*&\s*(?=[A-Za-z])', ' and ', text)
    text = text.replace('&', ' and ' if english else '和').replace('@', ' at ')
    return re.sub(r'(?<=[A-Za-z])[-_/](?=[A-Za-z])|(?<=[A-Za-z])-(?=[\u4e00-\u9fff])|#', ' ', text).replace('/', '，')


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
    text = re.sub(rf'({VALUE})\s*{ENGLISH_UNIT}', lambda m: f'{m[1]} {ENGLISH_UNITS[m[2]]}', text)
    text = re.sub(r'\+', ' plus ', text)
    text = re.sub(r'(?<=[A-Za-z\d])\s*=\s*(?=-?\d)', ' equals ', text)
    text = re.sub(r'(?<![\dA-Za-z])-(?=\d)', 'minus ', text)
    text = re.sub(r'(?<=[A-Za-z])-(?=\d)', ' ', text)
    return re.sub(VALUE, lambda m: f' {english_value(m[0])} ', text)
