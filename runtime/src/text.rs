//! Written text to phones: numbers, dates, units, letters. Mirrors `frontend.py` and `phonemes()` in `acoustic.py`.

use crate::{Error, hanzi, lexicon::Lexicon};
use tomorin_engine::{Phone, SYMBOLS};

static DECIMALS: [char; 10] = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
static DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
const MEASURES: &str = "个句条次份封位名项件种台天年周秒分小点倍行页张段处轮步块篇章家只本辆千万亿元美欧英片杯瓶盒袋碗颗粒顿双把米斤公度口人岁支根场首朵棵套盘座间道串笔箱包桶罐节趟遍枚滴吨升克";
/// Longer units first. Two of them with a slash are read as 每, so only odd pairs stand here.
#[rustfmt::skip]
static UNITS: [(&str, &str); 84] = [
    ("L/100km", "升每百公里"), ("mmHg", "毫米汞柱"), ("Mbps", "兆比特每秒"), ("Gbps", "吉比特每秒"), ("kbps", "千比特每秒"), ("mmol", "毫摩尔"),
    ("kcal", "大卡"), ("inch", "英寸"), ("MB/s", " MB 每秒"), ("GB/s", " GB 每秒"), ("KB/s", " KB 每秒"), ("mAh", "毫安时"), ("kWh", "千瓦时"),
    ("GHz", "吉赫"), ("MHz", "兆赫"), ("kHz", "千赫"), ("kPa", "千帕"), ("hPa", "百帕"), ("MPa", "兆帕"), ("fps", "帧每秒"), ("rpm", "转每分钟"),
    ("mph", "英里每小时"), ("mol", "摩尔"), ("km²", "平方公里"), ("cm²", "平方厘米"), ("mm²", "平方毫米"), ("cm³", "立方厘米"), ("km2", "平方公里"),
    ("cm2", "平方厘米"), ("mm2", "平方毫米"), ("cm3", "立方厘米"), ("min", "分钟"), ("cal", "卡"), ("°C", "摄氏度"), ("°F", "华氏度"), ("ms", "毫秒"),
    ("μs", "微秒"), ("ns", "纳秒"), ("kg", "公斤"), ("mg", "毫克"), ("μg", "微克"), ("km", "公里"), ("dm", "分米"), ("cm", "厘米"),
    ("mm", "毫米"), ("μm", "微米"), ("nm", "纳米"), ("ml", "毫升"), ("mL", "毫升"), ("dL", "分升"), ("m²", "平方米"), ("m³", "立方米"),
    ("m2", "平方米"), ("m3", "立方米"), ("s²", "平方秒"), ("Hz", "赫兹"), ("dB", "分贝"), ("Pa", "帕"), ("Wh", "瓦时"), ("kW", "千瓦"),
    ("MW", "兆瓦"), ("mW", "毫瓦"), ("kV", "千伏"), ("mV", "毫伏"), ("mA", "毫安"), ("kJ", "千焦"), ("kΩ", "千欧"), ("lb", "磅"), ("oz", "盎司"),
    ("ft", "英尺"), ("ha", "公顷"), ("px", "像素"), ("℃", "摄氏度"), ("℉", "华氏度"), ("°", "度"), ("s", "秒"), ("h", "小时"), ("m", "米"),
    ("g", "克"), ("t", "吨"), ("L", "升"), ("W", "瓦"), ("V", "伏"), ("Ω", "欧姆"),
];
#[rustfmt::skip]
static ENGLISH_UNITS: [(&str, &str); 37] = [
    ("km/h", "kilometers per hour"), ("m/s", "meters per second"), ("mAh", "milliamp hours"), ("kWh", "kilowatt hours"),
    ("GHz", "gigahertz"), ("MHz", "megahertz"), ("kHz", "kilohertz"), ("fps", "frames per second"), ("mph", "miles per hour"),
    ("km²", "square kilometers"), ("°C", "degrees Celsius"), ("°F", "degrees Fahrenheit"), ("m²", "square meters"),
    ("m³", "cubic meters"), ("km", "kilometers"), ("cm", "centimeters"), ("mm", "millimeters"), ("kg", "kilograms"),
    ("mg", "milligrams"), ("ml", "milliliters"), ("mL", "milliliters"), ("ms", "milliseconds"), ("Hz", "hertz"),
    ("dB", "decibels"), ("kW", "kilowatts"), ("lb", "pounds"), ("oz", "ounces"), ("ft", "feet"), ("℃", "degrees Celsius"),
    ("℉", "degrees Fahrenheit"), ("°", "degrees"), ("m", "meters"), ("g", "grams"), ("h", "hours"), ("L", "liters"),
    ("W", "watts"), ("V", "volts"),
];
#[rustfmt::skip]
static SIGNS: [(char, &str, &str); 11] = [
    ('±', "正负", " plus or minus "),
    ('≈', "约等于", " is about "),
    ('≠', "不等于", " is not equal to "),
    ('≥', "大于等于", " greater than or equal to "),
    ('≤', "小于等于", " less than or equal to "),
    ('>', "大于", " greater than "),
    ('<', "小于", " less than "),
    ('÷', "除以", " divided by "),
    ('√', "根号", " the square root of "),
    ('∞', "无穷大", " infinity "),
    ('π', "派", " pi "),
];
const POWERS: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹";
static CALLS: [&str; 8] = ["拨打", "致电", "呼叫", "热线", "客服", "电话", "打", "拨"];
static RESULTS: [&str; 11] = ["获胜", "战胜", "击败", "取胜", "险胜", "大胜", "完胜", "领先", "落后", "战平", "逆转"];
/// 4k before these is not 4000.
static SCREENS: [&str; 8] = ["视频", "画质", "屏", "显示", "分辨", "电视", "高清", "超清"];
static MONTHS: [&str; 12] = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
];
static LETTERS: [&str; 26] = [
    "EY1", "B IY1", "S IY1", "D IY1", "IY1", "EH1 F", "JH IY1", "EY1 CH", "AY1", "JH EY1", "K EY1", "EH1 L", "EH1 M",
    "EH1 N", "OW1", "P IY1", "K Y UW1", "AA1 R", "EH1 S", "T IY1", "Y UW1", "V IY1", "D AH1 B AH0 L Y UW0", "EH1 K S",
    "W AY1", "Z IY1",
];
/// Capitals said as words.
static ACRONYMS: [&str; 14] =
    ["NASA", "JSON", "RAM", "ROM", "GIF", "PIN", "SIM", "LAN", "OK", "CUDA", "ASCII", "README", "YAML", "BIOS"];
static ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
static TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

/// Phones, and for each the character of `text` that it belongs to.
pub fn phones(text: &str, lexicon: &Lexicon) -> Result<(Vec<Phone>, Vec<usize>), Error> {
    let mut out = vec![Phone::new(",", 0)?]; // A sentence starts from silence, like after a comma.
    let mut from = vec![0];
    let after_sound = |out: &[Phone]| out.last().is_some_and(|p| !p.is_pause());
    for (chunk, at) in split(text)? {
        match chunk {
            Chunk::Pause(mark) => {
                if after_sound(&out) {
                    out.push(Phone::new(mark, 0)?);
                }
            }
            Chunk::Word(word) => out.extend(spell(&word, lexicon)?),
            Chunk::Hanzi(run) => {
                for (syllable, at) in lexicon.chinese(&run)?.into_iter().zip(at) {
                    let tone = syllable.bytes().last().filter(u8::is_ascii_digit).ok_or(Error::Corrupt("tone"))? - b'0';
                    let (start, end) = parts(&syllable[..syllable.len() - 1]);
                    if !start.is_empty() {
                        out.push(Phone::new(&start, tone)?);
                    }
                    out.push(Phone::new(&end, tone)?);
                    from.resize(out.len(), at);
                }
                continue;
            }
        }
        from.resize(out.len(), at.first().copied().unwrap_or_default());
    }
    if out.len() == 1 {
        return Err(Error::Empty);
    }
    if after_sound(&out) {
        out.push(Phone::new(".", 0)?);
        from.push(from.last().copied().unwrap_or_default());
    }
    Ok((out, from))
}

/// Split a syllable without its tone into the initial and the full final: jun is j + vn, you is iou.
fn parts(syllable: &str) -> (String, String) {
    if ["n", "ng", "m", "hm", "hng", "er", "ê"].contains(&syllable) {
        let end = syllable.strip_prefix('h');
        return (end.map_or("", |_| "h").to_owned(), end.unwrap_or(syllable).to_owned());
    }
    let syllable = syllable.replace('ü', "v");
    let size = match syllable.as_bytes() {
        [b'z' | b'c' | b's', b'h', ..] => 2,
        [b'a' | b'e' | b'i' | b'o' | b'u' | b'v', ..] | [_] => 0, // 儿 after a vowel is only r.
        _ => 1,
    };
    let (start, end) = syllable.split_at(size);
    let (start, end) = match (start, end.as_bytes().first()) {
        ("y", Some(b'u' | b'v')) => ("", format!("v{}", &end[1..])),
        ("y", Some(b'i')) | ("w", Some(b'u')) => ("", end.to_owned()),
        ("y", _) => ("", format!("i{end}")),
        ("w", _) => ("", format!("u{end}")),
        ("j" | "q" | "x", Some(b'u')) => (start, format!("v{}", &end[1..])),
        _ => (start, end.to_owned()),
    };
    let end = match (start, end.as_str()) {
        (_, "iu") => "iou",
        (_, "ui") => "uei",
        (_, "un") => "uen",
        (_, "ue") => "ve",
        ("z" | "c" | "s", "i") => "ii",
        ("zh" | "ch" | "sh" | "r", "i") => "iii",
        (_, end) => end,
    };
    (start.to_owned(), end.to_owned())
}

fn spell(word: &str, lexicon: &Lexicon) -> Result<Vec<Phone>, Error> {
    let owner = word.strip_suffix("'s").or_else(|| word.strip_suffix("'S")).filter(|w| !w.is_empty());
    if let Some(owner) = owner {
        let mut phones = spell(owner, lexicon)?;
        match phones.last().map_or("", |p| SYMBOLS[p.symbol]) {
            "S" | "Z" | "SH" | "ZH" | "CH" | "JH" => phones.extend([Phone::new("IH", 6)?, Phone::new("Z", 6)?]),
            "P" | "T" | "K" | "F" | "TH" => phones.push(Phone::new("S", 6)?),
            _ => phones.push(Phone::new("Z", 6)?),
        }
        return Ok(phones);
    }
    // Short capitals are read letter by letter: API, GPU, US.
    let short = word.len() < 5 || !word.contains(['A', 'E', 'I', 'O', 'U']);
    let letters = short && word != "I" && word.bytes().all(|b| b.is_ascii_uppercase()) && !ACRONYMS.contains(&word);
    let known = if letters {
        word.bytes().map(|b| LETTERS[usize::from(b - b'A')]).collect::<Vec<_>>().join(" ")
    } else {
        lexicon.english(&word.to_ascii_lowercase())
    };
    let phone = |p: &str| match p.strip_suffix(['0', '1', '2']) {
        Some(name) => Phone::new(name, if p.ends_with('1') { 7 } else if p.ends_with('2') { 8 } else { 6 }),
        None => Phone::new(p, 6),
    };
    Ok(known.split_ascii_whitespace().map(phone).collect::<Result<_, _>>()?)
}

enum Chunk {
    /// The pause symbol.
    Pause(&'static str),
    Word(String),
    Hanzi(Vec<char>),
}

fn letter(c: char) -> bool {
    c.is_ascii_alphabetic()
}

fn digit(c: char) -> bool {
    c.is_ascii_digit()
}

fn pause(c: char) -> Option<&'static str> {
    Some(match c {
        '，' | '、' | '；' | '：' | ',' | ';' | ':' => ",",
        '。' | '.' => ".",
        '！' | '!' => "!",
        '？' | '?' => "?",
        _ => return None,
    })
}

/// Text on its way to words. Every character knows which one of the written text it comes from.
struct Text {
    chars: Vec<char>,
    from: Vec<usize>,
}

impl std::ops::Deref for Text {
    type Target = [char];
    fn deref(&self) -> &[char] {
        &self.chars
    }
}

/// Pauses, Latin words and runs of Chinese characters, after numbers became words. With each, where its characters come from.
fn split(text: &str) -> Result<Vec<(Chunk, Vec<usize>)>, Error> {
    let text = normalize(text)?;
    let known = |c: char| hanzi(c) || letter(c) || c == '\'' || c.is_whitespace() || pause(c).is_some();
    let bad: String = text.iter().filter(|c| !known(**c)).collect();
    if !bad.is_empty() {
        return Err(Error::Unreadable(bad));
    }
    // A space between two characters is only layout.
    let text = replace(&text, |t, i| {
        let n = count(t, i, char::is_whitespace);
        (n > 0 && before(t, i, hanzi) && at(t, i + n, hanzi)).then(|| (n, String::new()))
    });
    let (mut out, mut i) = (Vec::new(), 0);
    while i < text.len() {
        let (run, word) = (count(&text, i, hanzi), count(&text, i, |c| letter(c) || c == '\''));
        if run > 0 {
            out.push((Chunk::Hanzi(text[i..i + run].to_vec()), text.from[i..i + run].to_vec()));
        } else if word > 0 {
            out.push((Chunk::Word(text[i..i + word].iter().collect()), vec![text.from[i]]));
        } else if let Some(mark) = pause(text[i]) {
            out.push((Chunk::Pause(mark), vec![text.from[i]]));
        }
        i += (run + word).max(1);
    }
    Ok(out)
}

/// Go through the text once. `rule` sees the text and a position, and returns how much to replace with what.
fn replace(text: &Text, rule: impl Fn(&[char], usize) -> Option<(usize, String)>) -> Text {
    go_through(text, &rule)
}

type Rule<'a> = &'a dyn Fn(&[char], usize) -> Option<(usize, String)>;

/// One copy for all rules. As part of `replace`, the loop would be compiled again for each of them.
fn go_through(text: &Text, rule: Rule) -> Text {
    let mut out = Text { chars: Vec::with_capacity(text.len()), from: Vec::with_capacity(text.len()) };
    let mut i = 0;
    while i < text.len() {
        if let Some((size, new)) = rule(text, i) {
            // What a rule leaves as it was keeps its place. The rest comes from the first character that changed.
            let mut old = i;
            let mut same = true;
            for c in new.chars() {
                same &= old < i + size && text[old] == c;
                while !same && old + 1 < i + size && text[old].is_whitespace() {
                    old += 1;
                }
                out.chars.push(c);
                out.from.push(text.from[old.min(i + size - 1)]);
                old += usize::from(same);
            }
            i += size;
        } else {
            out.chars.push(text[i]);
            out.from.push(text.from[i]);
            i += 1;
        }
    }
    out
}

fn at(t: &[char], i: usize, kind: impl Fn(char) -> bool) -> bool {
    t.get(i).is_some_and(|c| kind(*c))
}

fn before(t: &[char], i: usize, kind: impl Fn(char) -> bool) -> bool {
    i > 0 && kind(t[i - 1])
}

/// How many characters of one kind follow from here.
fn count(t: &[char], i: usize, kind: impl Fn(char) -> bool) -> usize {
    t.get(i..).unwrap_or_default().iter().take_while(|c| kind(**c)).count()
}

fn read(t: &[char]) -> usize {
    t.iter().filter_map(|c| c.to_digit(10)).fold(0, |n, d| 10 * n + d as usize)
}

/// A number here: with commas between thousands if possible, otherwise plain. Both may have decimals.
fn values(t: &[char], i: usize) -> [Option<usize>; 2] {
    let plain = count(t, i, digit);
    let mut end = i + plain;
    while (1..=3).contains(&plain) && at(t, end, |c| c == ',') && count(t, end + 1, digit) >= 3 {
        end += 4;
        if at(t, end, digit) {
            break;
        }
    }
    let decimals = |end: usize| match count(t, end + 1, digit) {
        n if n > 0 && t[end] == '.' => end + 1 + n,
        _ => end,
    };
    [(end > i + plain).then(|| decimals(end)), (plain > 0).then(|| decimals(i + plain))]
}

/// Numbers followed by something that `rule` reads, with spaces between them. `rule` returns the end and the words.
fn measured(t: &Text, rule: impl Fn(&[char], &[char], usize) -> Option<(usize, String)>) -> Text {
    replace(t, |t, i| {
        values(t, i).into_iter().flatten().find_map(|end| rule(&t[i..end], t, spaces(t, end)).map(|(end, new)| (end - i, new)))
    })
}

/// Runs of digits joined by one of `marks`, and where the last run ends.
fn joined<'a>(t: &'a [char], i: usize, marks: &str) -> (Vec<&'a [char]>, usize) {
    let mut end = i + count(t, i, digit);
    let mut runs = vec![&t[i..end]];
    while end > i && at(t, end, |c| marks.contains(c)) && at(t, end + 1, digit) {
        let next = end + 1 + count(t, end + 1, digit);
        runs.push(&t[end + 1..next]);
        end = next;
    }
    (runs, end)
}

fn spaces(t: &[char], i: usize) -> usize {
    i + count(t, i, char::is_whitespace)
}

fn starts(t: &[char], i: usize, word: &str) -> bool {
    t.get(i..).is_some_and(|t| t.len() >= word.chars().count() && word.chars().zip(t).all(|(a, b)| a == *b))
}

/// The word from a list that stands here, and the position behind it.
fn listed<'a, T: Copy>(t: &[char], i: usize, words: impl IntoIterator<Item = (&'a str, T)>) -> Option<(T, usize)> {
    words.into_iter().map(|(word, v)| (word, v, i + word.chars().count())).find(|(word, _, end)| starts(t, i, word) && !at(t, *end, letter)).map(|(_, v, end)| (v, end))
}

/// A unit, which no letter follows. A number may, as in 8h30min, but 1V1 is a duel.
fn unit(t: &[char], i: usize, units: &'static [(&str, &str)]) -> Option<(&'static str, usize)> {
    units.iter().map(|(word, name)| (word, name, i + word.chars().count())).find_map(|(word, name, end)| {
        (starts(t, i, word) && !at(t, end, letter) && !(word.ends_with('V') && at(t, end, digit))).then_some((*name, end))
    })
}

fn starts_any(t: &[char], i: usize, words: &[&str]) -> bool {
    words.iter().any(|w| starts(t, i, w))
}

/// Whether one of the words ends right before `i`.
fn ends_any(t: &[char], i: usize, words: &[&str]) -> bool {
    words.iter().any(|w| i.checked_sub(w.chars().count()).is_some_and(|start| starts(t, start, w)))
}

/// Back over spaces.
fn back(t: &[char], i: usize) -> usize {
    i - t[..i].iter().rev().take_while(|c| c.is_whitespace()).count()
}

/// 3:2 is a score or a ratio. 9:30 is a time, unless the words around it say otherwise. 2-1 needs such words.
fn score(t: &[char], i: usize, english: bool) -> Option<(usize, String)> {
    let first = i + count(t, i, digit);
    let colon = at(t, first, |c| c == ':');
    let end = first + 1 + count(t, first + 1, digit);
    let short = |n| (1..=3).contains(&n);
    let edge = |c: char| digit(c) || c == ':' || c == '-';
    if !(colon || at(t, first, |c| c == '-')) || !short(first - i) || !short(end - first - 1) || before(t, i, |c| edge(c) || c == '.') || at(t, end, edge) || decimals_follow(t, end, ".") {
        return None;
    }
    let (a, b) = (&t[i..first], &t[first + 1..end]);
    let sign = back(t, i);
    let name = if before(t, sign, |c| "是为:：".contains(c)) { back(t, sign - 1) } else { sign };
    let named = ends_any(t, name, &["比分", "比例", "比率"]) || starts_any(t, spaces(t, end), &RESULTS);
    let time = a.len() < 3 && b.len() == 2 && read(a) <= 24 && read(b) <= 59;
    let ratio = colon && !time;
    let word = if english { ratio.then_some(" to ") } else { (named || ratio).then_some("比") }?;
    Some((end - i, a.iter().collect::<String>() + word + &b.iter().collect::<String>()))
}

/// Raised digits or ^10 behind a character of one kind.
fn powers(t: &Text, base: fn(char) -> bool, english: bool) -> Text {
    replace(t, |t, i| {
        let raised = count(t, i, |c| POWERS.contains(c));
        let (size, value): (usize, String) = if raised > 0 {
            (raised, t[i..i + raised].iter().filter_map(|c| POWERS.chars().position(|p| p == *c)).map(|n| DECIMALS[n]).collect())
        } else {
            let n = count(t, i + 1, digit);
            (n + 1, (t[i] == '^' && n > 0).then(|| t[i + 1..=i + n].iter().collect())?)
        };
        before(t, i, base).then(|| {
            let words = match (plain(&value), english) {
                ("2", true) => " squared".to_owned(),
                ("3", true) => " cubed".to_owned(),
                (n, true) => format!(" to the power of {n}"),
                ("2", false) => "的平方".to_owned(),
                ("3", false) => "的立方".to_owned(),
                (n, false) => format!("的{n}次方"),
            };
            (size, words)
        })
    })
}

/// Digits without zeros in front.
fn plain(digits: &str) -> &str {
    match digits.trim_start_matches('0') {
        "" => "0",
        rest => rest,
    }
}

/// 15k and 1.5k as plain numbers, also 15到20k.
fn thousands(t: &[char], i: usize) -> Option<(usize, String)> {
    let value = |i: usize| {
        let whole = i + count(t, i, digit);
        let part = if at(t, whole, |c| c == '.') { count(t, whole + 1, digit) } else { 0 };
        let end = if (1..=3).contains(&part) { whole + 1 + part } else { whole };
        let mut digits: String = t[i..end].iter().filter(|c| **c != '.').collect();
        digits.extend(std::iter::repeat_n('0', 3 - (end - whole).saturating_sub(1)));
        (whole > i).then(|| (plain(&digits).to_owned(), end))
    };
    let ends = |end: usize| t.get(end) == Some(&'k') && !at(t, end + 1, |c| c.is_ascii_alphanumeric()) && !starts_any(t, spaces(t, end + 1), &SCREENS);
    if before(t, i, |c| c.is_ascii_alphanumeric() || c == '.' || c == ',') {
        return None;
    }
    let (first, end) = value(i)?;
    if at(t, end, |c| c == '到')
        && let Some((last, end)) = value(end + 1)
        && ends(end)
    {
        return Some((end + 1 - i, format!("{first}到{last}")));
    }
    ends(end).then(|| (end + 1 - i, first))
}

/// 138 0013 8000 and 400 820 8820, or with other marks, from `i` to the returned position.
fn grouped(t: &[char], i: usize) -> Option<(Vec<&[char]>, usize)> {
    let (mut runs, _) = joined(t, i, " ");
    runs.truncate(3);
    let sizes: Vec<usize> = runs.iter().map(|r| r.len()).collect();
    let fits = match sizes[..] {
        [3, 4, 4] => t[i] == '1',
        [3, 3, 4] => starts(t, i, "400") || starts(t, i, "800"),
        _ => false,
    };
    fits.then(|| (runs, i + sizes.iter().sum::<usize>() + 2))
}

/// The number behind +86, whose groups may be apart.
fn mobile(t: &[char], i: usize) -> bool {
    let mut end = i;
    for size in [3, 4, 4] {
        end += usize::from(end > i && at(t, end, |c| c == '-' || c.is_whitespace()));
        if count(&t[..t.len().min(end + size)], end, digit) < size {
            return false;
        }
        end += size;
    }
    t[i] == '1' && !at(t, end, digit)
}

/// 2026-12-30 or 2026/12/30, from `i` to the returned position.
fn date(t: &[char], i: usize) -> Option<([usize; 3], usize)> {
    let (runs, _) = joined(t, i, "-/");
    let fits = runs.len() > 2 && runs[0].len() == 4 && runs[1].len() <= 2 && runs[2].len() <= 2 && !before(t, i, digit);
    fits.then(|| ([read(runs[0]), read(runs[1]), read(runs[2])], i + 6 + runs[1].len() + runs[2].len()))
}

/// The year of a date with only two parts, or with dots.
fn century(t: &[char], i: usize) -> bool {
    starts(t, i, "19") || starts(t, i, "20")
}

fn joint(words: impl Iterator<Item = String>, mark: &str) -> String {
    words.reduce(|all, word| all + mark + &word).unwrap_or_default()
}

/// Two short numbers with a slash, and nothing else around them.
fn slashed(t: &[char], i: usize) -> Option<(usize, usize, usize)> {
    let (runs, end) = joined(t, i, "/");
    let fits = runs.len() == 2 && runs[0].len() <= 2 && runs[1].len() <= 3 && !before(t, i, |c| digit(c) || c == '/' || c == '.');
    (fits && !at(t, end, |c| c == '/') && !decimals_follow(t, end, ".")).then(|| (read(runs[0]), read(runs[1]), end))
}

fn decimals_follow(t: &[char], end: usize, marks: &str) -> bool {
    at(t, end, |c| marks.contains(c)) && at(t, end + 1, digit)
}

/// A web address, and the word 链接 or 网址 before it.
fn link(t: &[char], i: usize) -> Option<usize> {
    let named = if starts(t, i, "链接") || starts(t, i, "网址") {
        let colon = spaces(t, i + 2);
        spaces(t, colon + usize::from(at(t, colon, |c| c == ':' || c == '：')))
    } else {
        i
    };
    let start = ["https://", "http://", "www."].into_iter().find(|p| starts(t, named, p)).map(|p| named + p.len())?;
    let size = count(t, start, |c| c.is_ascii_alphanumeric() || "_-.~:/?#@!$&'()*+,;=%".contains(c));
    // Marks at the end belong to the sentence.
    t[start..start + size].iter().rposition(|c| c.is_ascii_alphanumeric() || *c == '/').map(|last| start + last + 1)
}

/// `[words](address)`: the words, and the end.
fn markdown_link(t: &[char], i: usize) -> Option<(String, usize)> {
    let open = i + usize::from(t[i] == '!');
    let close = open + 1 + count(t, open + 1, |c| !"[]\n".contains(c));
    let end = close + 2 + count(t, close + 2, |c| !"()".contains(c) && !c.is_whitespace());
    let fits = at(t, open, |c| c == '[') && starts(t, close, "](") && at(t, end, |c| c == ')');
    fits.then(|| (t[open + 1..close].iter().collect(), end + 1))
}

fn normalize(text: &str) -> Result<Text, Error> {
    // Full-width letters and signs, but not the Chinese marks, and other forms of the hyphen.
    let narrow = |c: char| match c {
        '！' | '（' | '）' | '，' | '：' | '；' | '？' => c,
        '！'..='｝' => char::from((c as u32 - 0xFEE0) as u8),
        '−' | '–' => '-',
        'µ' => 'μ',
        '\u{2126}' => 'Ω',
        '′' => '\'',
        '″' => '"',
        _ => c,
    };
    let chars: Vec<char> = text.chars().map(narrow).collect();
    let t = Text { from: (0..chars.len()).collect(), chars };
    let t = replace(&t, |t, i| markdown_link(t, i).map(|(words, end)| (end - i, words)));
    // Bare numbers stay Mandarin.
    let english = !t.iter().any(|c| hanzi(*c)) && t.windows(3).any(|w| w.iter().all(|c| letter(*c)));
    let pick = |english_word: &str, word: &str| if english { english_word.to_owned() } else { word.to_owned() };
    let say = |t: &[char]| if english { english_digits(t) } else { digits(t) };
    let t = replace(&t, |t, i| link(t, i).map(|end| (end - i, pick(" link ", "链接"))));
    let t = replace(&t, |t, i| match t[i] {
        c @ ('Ⅰ'..='Ⅻ' | 'ⅰ'..='ⅻ') => Some((1, (c as u32 % 16 + 1).to_string())),
        c @ '①'..='⑳' => Some((1, format!("{}，", c as u32 - 0x245F))),
        _ => None,
    });
    // 9：30 with a wide colon.
    let t = replace(&t, |t, i| {
        let hour = count(t, i, digit);
        let end = i + hour + 1;
        let fits = (1..=2).contains(&hour) && !before(t, i, digit) && read(&t[i..i + hour]) <= 24 && at(t, i + hour, |c| c == '：');
        (fits && count(t, end, digit) == 2 && t[end] <= '5').then(|| (hour + 1, t[i..i + hour].iter().collect::<String>() + ":"))
    });
    // 1'30"
    let t = replace(&t, |t, i| {
        let first = i + count(t, i, digit);
        let end = first + 1 + count(t, first + 1, digit);
        let fits = (1..=3).contains(&(first - i)) && (2..=3).contains(&(end - first)) && !before(t, i, digit) && t.get(first) == Some(&'\'') && t.get(end) == Some(&'"');
        let part = |t: &[char]| t.iter().collect::<String>();
        fits.then(|| (end + 1 - i, format!("{}{}{}{}", part(&t[i..first]), pick(" minutes ", "分"), part(&t[first + 1..end]), pick(" seconds", "秒"))))
    });
    let t = replace(&t, |t, i| (matches!(t[i], 'C' | 'F') && at(t, i + 1, |c| c == '#') && !before(t, i, letter)).then(|| (2, format!("{} sharp ", t[i]))));
    let t = replace(&t, |t, i| {
        let next = spaces(t, i + 3);
        let named = (starts(t, i, "No.") || starts(t, i, "NO.")) && !before(t, i, letter) && at(t, next, digit);
        named.then(|| (next - i, pick("number ", "第")))
    });
    let t = powers(&t, digit, english);
    let t = replace(&t, |t, i| {
        let sign = spaces(t, i);
        let next = spaces(t, sign + 1);
        let times = before(t, i, digit) && at(t, sign, |c| c == '×' || c == '*') && at(t, next, digit);
        times.then(|| (next - i, pick(" times ", "乘")))
    });
    // Keep apostrophes, drop quotes.
    let t = replace(&t, |t, i| match t[i] {
        '\u{2019}' | '\'' if before(t, i, letter) && at(t, i + 1, letter) => Some((1, "'".to_owned())),
        '“' | '”' | '‘' | '’' | '"' | '\'' | '`' | '*' | '「' | '」' | '『' | '』' | '·' => Some((1, String::new())),
        _ => None,
    });
    let t = replace(&t, |t, i| {
        let sign = spaces(t, i);
        let size = if t.get(sign) == Some(&'→') { 1 } else { 2 };
        (size == 1 || starts(t, sign, "->") || starts(t, sign, "=>")).then(|| (spaces(t, sign + size) - i, pick(" to ", "到")))
    });
    let t = replace(&t, |t, i| {
        let sign = if starts(t, i, "<=") { "≤" } else { "≥" };
        (sign == "≤" || starts(t, i, ">=")).then(|| (2, sign.to_owned()))
    });
    let named = |sign: char| SIGNS.iter().find(|(c, ..)| *c == sign).map(|(_, word, other)| pick(other, word));
    // Not the mark of a quotation.
    let t = replace(&t, |t, i| {
        let blank = |i| i + count(t, i, |c| c == ' ');
        let sign = blank(i);
        let next = blank(sign + 1);
        let next = next + usize::from(at(t, next, |c| c == '-'));
        let fits = before(t, i, |c| !c.is_whitespace()) && at(t, sign, |c| c == '<' || c == '>') && at(t, next, digit);
        Some((sign + 1 - i, named(*t.get(sign)?).filter(|_| fits)?))
    });
    let t = replace(&t, |t, i| Some((1, named(t[i]).filter(|_| !matches!(t[i], '<' | '>'))?)));
    // 8/2=4
    let t = replace(&t, |t, i| {
        let sign = spaces(t, i);
        let next = spaces(t, sign + 1);
        let end = next + count(t, next, digit);
        let end = if decimals_follow(t, end, ".") { end + 1 + count(t, end + 1, digit) } else { end };
        let fits = before(t, i, digit) && at(t, next, digit) && at(t, spaces(t, end), |c| c == '=');
        let word = match t.get(sign)? {
            '-' => pick(" minus ", "减"),
            '/' => pick(" divided by ", "除以"),
            _ => return None,
        };
        fits.then_some((next - i, word))
    });
    let t = replace(&t, |t, i| {
        let start = spaces(t, i);
        let size = match *t.get(start)? {
            c if "（）()[]【】《》|•●▪".contains(c) => 1,
            c @ ('—' | '…') => count(t, start, |x| x == c),
            '.' => Some(count(t, start, |c| c == '.')).filter(|n| *n >= 3)?,
            _ => return None,
        };
        Some((spaces(t, start + size) - i, "，".to_owned()))
    });
    let t = replace(&t, |t, i| {
        let title = ["Mr", "Mrs", "Ms", "Dr", "vs"].into_iter().find(|w| starts(t, i, w) && at(t, i + w.len(), |c| c == '.'))?;
        (!before(t, i, letter)).then(|| (title.len() + 1, title.to_owned()))
    });
    // U.S.
    let t = replace(&t, |t, i| {
        let dot = |i| at(t, i, |c| c == '.');
        let short = !before(t, i, |c| letter(c) || c == '.') && letter(t[i]) && dot(i + 1) && at(t, i + 2, letter) && dot(i + 3);
        short.then(|| (4, [t[i], t[i + 2]].iter().map(char::to_ascii_uppercase).collect()))
    });
    let t = replace(&t, |t, i| {
        let half = spaces(t, i);
        let fits = before(t, i, digit) && at(t, half, |c| "AaPp".contains(c)) && at(t, half + 1, |c| "Mm".contains(c)) && !at(t, half + 2, letter);
        fits.then(|| (half + 2 - i, format!(" {}M", t[half].to_ascii_uppercase())))
    });
    // Names of sites and files.
    let t = replace(&t, |t, i| {
        let inside = t[i] == '.' && before(t, i, |c| c.is_ascii_alphanumeric()) && at(t, i + 1, |c| c.is_ascii_lowercase());
        inside.then(|| (1, pick(" dot ", "点")))
    });
    let t = replace(&t, |t, i| score(t, i, english));
    // 2026.12.31
    let t = replace(&t, |t, i| {
        let (runs, end) = joined(t, i, ".");
        let sizes: Vec<usize> = runs.iter().map(|r| r.len()).collect();
        let fits = matches!(sizes[..], [4, 1..=2, 1..=2]) && century(t, i) && !before(t, i, |c| digit(c) || c == '.') && !at(t, end, |c| c == '.');
        let valid = fits && (1..=12).contains(&read(runs[1])) && (1..=31).contains(&read(runs[2]));
        valid.then(|| (end - i, t[i..end].iter().map(|c| if *c == '.' { '-' } else { *c }).collect()))
    });
    // 192.168.1.1
    let t = replace(&t, |t, i| {
        let (runs, end) = joined(t, i, ".");
        let fits = runs.len() == 4 && runs.iter().all(|r| r.len() <= 3) && !before(t, i, |c| digit(c) || c == '.') && !at(t, end, |c| c == '.');
        fits.then(|| (end - i, joint(runs.into_iter().map(say), &pick(" dot ", "点"))))
    });
    // Phone numbers, before a hyphen can mean "to".
    let t = replace(&t, |t, i| {
        let next = i + 3 + count(t, i + 3, |c| c == '-' || c.is_whitespace());
        (starts(t, i, "+86") && next < t.len() && mobile(t, next)).then(|| (next - i, pick("plus eight six, ", "加八六，")))
    });
    let t = replace(&t, |t, i| {
        let (runs, end) = grouped(t, i)?;
        let alone = !before(t, i, |c| digit(c) || c == '-');
        alone.then(|| (end - i, joint(runs.into_iter().map(say), "，")))
    });
    let t = replace(&t, |t, i| {
        let service = (starts(t, i, "400") || starts(t, i, "800")) && count(t, i, digit) == 10 && !before(t, i, |c| digit(c) || c == '.' || c == ',');
        service.then(|| (10, say(&t[i..i + 10])))
    });
    let t = replace(&t, |t, i| {
        let (runs, end) = joined(t, i, "-");
        let sizes: Vec<usize> = runs.iter().map(|r| r.len()).collect();
        let phone = match sizes[..] {
            [3 | 4, 7 | 8] => t[i] == '0',
            [3 | 4, 3 | 4, 3 | 4] => true,
            _ => false,
        };
        let alone = !before(t, i, |c| digit(c) || c == '-') && !at(t, end, |c| c == '-');
        (phone && alone).then(|| (end - i, joint(runs.into_iter().map(say), "，")))
    });
    // Trains, flights and orders: G1234.
    let t = replace(&t, |t, i| {
        let size = count(t, i, |c| c.is_ascii_uppercase());
        let start = i + size + usize::from(at(t, i + size, |c| c == '-'));
        let end = start + count(t, start, digit);
        let code = (1..=3).contains(&size) && end >= start + 3 && !before(t, i, |c| c.is_ascii_alphanumeric()) && !decimals_follow(t, end, ".,");
        code.then(|| (end - i, format!("{} {}", t[i..i + size].iter().collect::<String>(), say(&t[start..end]))))
    });
    // Codes after their name.
    let t = replace(&t, |t, i| {
        let named = t[i] == '码' || t[i] == '号' && !before(t, i, |c| digit(c) || c.is_whitespace());
        let sign = spaces(t, i + 1);
        let start = spaces(t, sign + usize::from(at(t, sign, |c| "是为:：".contains(c))));
        let end = start + count(t, start, digit);
        let code = named && end >= start + 3 && !decimals_follow(t, end, ".,");
        code.then(|| (end - i, t[i..start].iter().collect::<String>() + &digits(&t[start..end])))
    });
    // 拨打 110 或 120
    let t = replace(&t, |t, i| {
        let word = |w: &&str| Some(spaces(t, i + w.chars().count())).filter(|start| starts(t, i, w) && count(t, *start, digit) > 2);
        let start = CALLS.iter().find_map(word)?;
        let end = start + count(t, start, digit);
        let free = |end: usize| !decimals_follow(t, end, ".,") && !at(t, spaces(t, end), |c| MEASURES.contains(c) || "多余几毫".contains(c));
        let sign = spaces(t, end);
        let next = spaces(t, sign + 1);
        let last = next + count(t, next, digit);
        let head = || t[i..start].iter().collect::<String>() + &digits(&t[start..end]);
        if at(t, sign, |c| "或和、".contains(c)) && last > next + 2 && free(last) {
            return Some((last - i, head() + &t[end..next].iter().collect::<String>() + &digits(&t[next..last])));
        }
        free(end).then(|| (end - i, head()))
    });
    let t = if english { normalize_english(&t)? } else { t };
    let t = replace(&t, |t, i| {
        let ([_, month, day], end) = date(t, i)?;
        Some((end - i, format!("{}年{}月{}日", digits(&t[i..i + 4]), amount(month), amount(day))))
    });
    // 2026/12, but not the season 2003/04.
    let t = replace(&t, |t, i| {
        let (runs, end) = joined(t, i, "/");
        let sizes: Vec<usize> = runs.iter().map(|r| r.len()).collect();
        let fits = matches!(sizes[..], [4, 1..=2]) && century(t, i) && !before(t, i, |c| digit(c) || c == '/') && !at(t, end, |c| c == '/') && !at(t, spaces(t, end), |c| "年赛学财".contains(c));
        (fits && (1..=12).contains(&read(runs[1]))).then(|| (end - i, format!("{}年{}月", digits(runs[0]), amount(read(runs[1])))))
    });
    // 3kg~5kg, 5元-10元
    let t = replace(&t, |t, i| {
        let end = if at(t, i, |c| "万亿元岁号日月年点".contains(c)) { i + 1 } else { unit(t, i, &UNITS)?.1 };
        let next = end + 1 + usize::from(at(t, end + 1, |c| "¥￥$€£-".contains(c)));
        let range = before(t, i, digit) && at(t, end, |c| "-~～".contains(c)) && at(t, next, digit);
        range.then(|| (end + 1 - i, t[i..end].iter().collect::<String>() + "到"))
    });
    let t = ranges(&t, "到", true);
    // 1990s, and 2023到2026年
    let t = replace(&t, |t, i| {
        let year = count(t, i, digit) == 4 && !before(t, i, digit);
        let decade = year && (century(t, i) || t[i] == '1' && t[i + 1] >= '5') && t[i + 3] == '0' && at(t, i + 4, |c| c == 's') && !at(t, i + 5, letter);
        let span = year && at(t, i + 4, |c| c == '到') && count(t, i + 5, digit) == 4 && at(t, spaces(t, i + 9), |c| c == '年');
        match (decade, span) {
            (true, _) => Some((5, digits(&t[i..i + 4]) + "年代")),
            (_, true) => Some((4, digits(&t[i..i + 4]))),
            _ => None,
        }
    });
    let t = replace(&t, thousands);
    let t = replace(&t, |t, i| {
        let many = t[i] == 'w' && !at(t, i + 1, |c| c.is_ascii_alphanumeric()) || t[i] == 'W' && at(t, i + 1, |c| c == '+');
        (many && before(t, i, digit)).then(|| (1, "万".to_owned()))
    });
    let t = replace(&t, |t, i| about(t, i).map(|size| (size, "约".to_owned())));
    // 98年 and 26年3月 are years, 10年 is how long.
    let t = replace(&t, |t, i| {
        let n = count(t, i, digit);
        let year = if n == 4 { spaces(t, i + n) } else { i + n };
        if n != 2 && n != 4 || before(t, i, digit) || t.get(year) != Some(&'年') {
            return None;
        }
        let next = spaces(t, i + 3);
        let month = count(t, next, digit);
        let dated = at(t, next, |c| "底初末".contains(c)) || (1..=2).contains(&month) && at(t, spaces(t, next + month), |c| c == '月');
        let past = "056789".contains(t[i]) && !at(t, i + 3, |c| "代前后内间来".contains(c));
        (n == 4 || past || dated).then(|| (n, digits(&t[i..i + n])))
    });
    let t = clocks(&t, true, &|[hour, minute, second], _| {
        let small = |n: usize| if n < 10 { format!("零{}", amount(n)) } else { amount(n) };
        let mut out = if hour == 2 { "两点".to_owned() } else { amount(hour) + "点" };
        if minute > 0 || second > 0 {
            out += &(small(minute) + "分");
        }
        if second > 0 {
            out += &(small(second) + "秒");
        }
        out
    })?;
    // Versions: v1.2.3
    let t = replace(&t, |t, i| {
        let first = i + usize::from(matches!(t[i], 'v' | 'V'));
        let (runs, end) = joined(t, first, ".");
        let version = runs.len() > 2 && !before(t, i, |c| letter(c) || digit(c) || c == '.');
        version.then(|| (end - i, joint(runs.into_iter().map(number), "点")))
    });
    // 3/4 is a fraction, 12/25 a date, and 120/80 only two numbers.
    let t = replace(&t, |t, i| {
        let (a, b, end) = slashed(t, i)?;
        let date = (1..=12).contains(&a) && (1..=31).contains(&b);
        let words = if date && (b > 10 || a >= b) {
            format!("{}月{}日", amount(a), amount(b))
        } else if 0 < a && a < b {
            format!("{}分之{}", amount(b), amount(a))
        } else {
            return None;
        };
        Some((end - i, words))
    });
    let t = replace(&t, |t, i| {
        let sign = ["元", "元", "美元", "欧元", "英镑"][position(t[i])?];
        let value = |start: usize| {
            let end = values(t, start).into_iter().flatten().next()?;
            let more = spaces(t, end);
            let more = if at(t, more, |c| "万亿千百".contains(c)) { more + count(t, more, |c| "万亿千百".contains(c)) } else { end };
            let mut value = &t[start..end];
            if value.contains(&'.') {
                let size = value.iter().rposition(|c| *c != '0').map_or(0, |last| last + 1);
                value = &value[..size - usize::from(value[size - 1] == '.')];
            }
            let value = if value == ['2'] { "两".to_owned() } else { number(value) };
            Some((value + &t[end..more].iter().collect::<String>(), more))
        };
        let (mut words, mut end) = value(spaces(t, i + 1))?;
        let next = end + 1 + usize::from(t.get(end + 1).is_some_and(|c| position(*c).is_some()));
        if let Some((last, last_end)) = value(next).filter(|_| t.get(end) == Some(&'到')) {
            words = words + "到" + &last;
            end = last_end;
        }
        // The unit may be written twice: ¥100元.
        let again = spaces(t, end);
        if let Some(name) = ["元", "美元", "欧元", "英镑"].into_iter().find(|name| starts(t, again, name)) {
            end = again + name.chars().count();
        }
        Some((end - i, words + sign))
    });
    // 10万+
    let t = replace(&t, |t, i| (t[i] == '+' && before(t, i, |c| c == '万' || c == '亿') && !at(t, spaces(t, i + 1), digit)).then(|| (1, "加".to_owned())));
    // 1000+
    let t = replace(&t, |t, i| (t[i] == '+' && before(t, i, |c| c == '0') && !at(t, spaces(t, i + 1), digit)).then(|| (1, "多".to_owned())));
    let t = replace(&t, |t, i| {
        let next = spaces(t, i + 1);
        (t[i] == '+' && at(t, next, digit)).then(|| (next - i, "加".to_owned()))
    });
    // A+, C++
    let t = replace(&t, |t, i| {
        let n = count(t, i, |c| c == '+');
        (n > 0 && before(t, i, letter) && !at(t, i + n, |c| c.is_ascii_alphanumeric())).then(|| (n, "加".repeat(n)))
    });
    let t = equals(&t, "等于");
    let t = replace(&t, |t, i| minus(t, i).then(|| (1, "负".to_owned())));
    // 3到5%
    let t = replace(&t, |t, i| {
        values(t, i).into_iter().flatten().filter(|end| t.get(*end) == Some(&'到')).find_map(|end| {
            let last = values(t, end + 1).into_iter().flatten().find(|last| t.get(spaces(t, *last)) == Some(&'%'))?;
            Some((spaces(t, last) + 1 - i, format!("百分之{}到{}", number(&t[i..end]), number(&t[end + 1..last]))))
        })
    });
    let t = measured(&t, |value, t, i| {
        let whole = match t.get(i)? {
            '%' => "百",
            '‰' => "千",
            _ => return None,
        };
        Some((i + 1, format!("{whole}分之{}", number(value))))
    });
    let t = measured(&t, |value, t, i| {
        let more = i + count(t, i, |c| "万亿千百".contains(c));
        let (name, mut end) = unit(t, if more > i { spaces(t, more) } else { i }, &UNITS)?;
        // The spaces before 万 stay, as in the other rules.
        let gap = if more > i { &t[back(t, i)..more] } else { &[] };
        let mut words = if value == ['2'] { "两".to_owned() } else { number(value) } + &gap.iter().collect::<String>() + name;
        if let Some((per, last)) = unit(t, end + 1, &UNITS).filter(|_| t.get(end) == Some(&'/')) {
            words = words + "每" + per;
            end = last;
        }
        Some((end, words))
    });
    // 元/kg
    let t = replace(&t, |t, i| {
        let sign = spaces(t, i);
        let (name, end) = unit(t, spaces(t, sign + 1), &UNITS)?;
        (t.get(sign) == Some(&'/') && before(t, i, |c| "次个元步杯块米里斤字卡件页篇条".contains(c))).then(|| (end - i, format!("每{name}")))
    });
    let t = replace(&t, |t, i| {
        let next = spaces(t, i + 1);
        // 2到3点
        let last = spaces(t, next + 1);
        let last = Some(last).filter(|last| t.get(next) == Some(&'到') && at(t, *last, digit)).map(|last| spaces(t, last + count(t, last, digit)));
        let two = t[i] == '2' && !before(t, i, |c| letter(c) || digit(c) || c == '.' || c == '第');
        let ordinal = i > 1 && t[i - 1].is_whitespace() && t[i - 2] == '第' || starts(t, next, "年级");
        let measure = |i| at(t, i, |c| MEASURES.contains(c));
        (two && !ordinal && (measure(next) || last.is_some_and(measure))).then(|| (1, "两".to_owned()))
    });
    let t = replace(&t, |t, i| values(t, i).into_iter().flatten().next().map(|end| (end - i, number(&t[i..end]))));
    let t = replace(&t, |t, i| (t[i] == '㎡').then(|| (1, "平方米".to_owned())));
    let t = replace(&t, |t, i| {
        let sign = spaces(t, i);
        let next = spaces(t, sign + 1);
        let rate = before(t, i, |c| "次个元步杯块米里斤字卡件页篇条克升时".contains(c)) && t.get(sign) == Some(&'/') && at(t, next, |c| "秒分小天日周月年人次个公米斤平".contains(c));
        rate.then(|| (next - i, "每".to_owned()))
    });
    // A drawn-out end, or a dash that stands alone.
    let t = replace(&t, |t, i| {
        let waves = count(t, i, |c| c == '~' || c == '～');
        let dashes = count(t, i, |c| c == '-');
        let alone = dashes > 0 && (i == 0 || before(t, i, char::is_whitespace)) && at(t, i + dashes, char::is_whitespace);
        (waves > 0 || alone).then(|| (waves + dashes, "，".to_owned()))
    });
    // 北京-上海
    let t = replace(&t, |t, i| {
        let start = spaces(t, i);
        let dashes = count(t, start, |c| c == '-');
        let next = spaces(t, start + dashes);
        (dashes > 0 && before(t, i, hanzi) && at(t, next, hanzi)).then(|| (next - i, "，".to_owned()))
    });
    let t = powers(&t, letter, english);
    // The word a, not the letter.
    let t = replace(&t, |t, i| {
        let word = t[i] == 'A' && !before(t, i, |c| hanzi(c) || c.is_ascii_alphanumeric() || c == '_');
        (word && at(t, i + 1, |c| c == ' ') && at(t, i + 2, |c| c.is_ascii_lowercase())).then(|| (1, "a".to_owned()))
    });
    let t = replace(&t, |t, i| {
        let sign = spaces(t, i);
        let next = spaces(t, sign + 1);
        (t.get(sign) == Some(&'&') && before(t, i, letter) && at(t, next, letter)).then(|| (next - i, " and ".to_owned()))
    });
    let t = replace(&t, |t, i| match t[i] {
        '&' => Some((1, pick(" and ", "和"))),
        '@' => Some((1, " at ".to_owned())),
        _ => None,
    });
    Ok(replace(&t, |t, i| {
        let joint = matches!(t[i], '-' | '_' | '/') && before(t, i, letter) && at(t, i + 1, |c| letter(c) || t[i] == '-' && hanzi(c));
        if joint || t[i] == '#' { Some((1, " ".to_owned())) } else { (t[i] == '/').then(|| (1, "，".to_owned())) }
    }))
}

/// Which currency a sign stands for.
fn position(sign: char) -> Option<usize> {
    "¥￥$€£".chars().position(|c| c == sign)
}

/// 3-5, 10% ~ 20%, and -5~-3 if the second number may be `negative`
fn ranges(t: &Text, word: &str, negative: bool) -> Text {
    replace(t, |t, i| {
        let sign = spaces(t, i);
        let next = spaces(t, sign + 1);
        let range = before(t, i, |c| digit(c) || c == '%') && at(t, sign, |c| "-~～".contains(c));
        let below = negative && at(t, sign, |c| c != '-') && at(t, next, |c| c == '-') && at(t, next + 1, digit);
        let range = range && (at(t, next, digit) || below);
        range.then(|| (next - i, word.to_owned()))
    })
}

/// ~5
fn about(t: &[char], i: usize) -> Option<usize> {
    let next = spaces(t, i + 1);
    (matches!(t[i], '~' | '～') && at(t, next, digit)).then_some(next - i)
}

fn equals(t: &Text, word: &str) -> Text {
    replace(t, |t, i| {
        let sign = spaces(t, i);
        let next = spaces(t, sign + 1);
        let value = next + usize::from(at(t, next, |c| c == '-'));
        (before(t, i, |c| c.is_ascii_alphanumeric() || hanzi(c)) && t.get(sign) == Some(&'=') && at(t, value, digit)).then(|| (next - i, word.to_owned()))
    })
}

fn minus(t: &[char], i: usize) -> bool {
    t[i] == '-' && !before(t, i, |c| digit(c) || letter(c)) && at(t, i + 1, digit)
}

/// Read 8:30, and 8:30:05 if `seconds`, otherwise 8:30 AM.
fn clocks(t: &Text, seconds: bool, say: &dyn Fn([usize; 3], &str) -> String) -> Result<Text, Error> {
    let find = |t: &[char], i: usize| {
        let edge = |c: char| digit(c) || c == ':';
        let hour = count(t, i, digit);
        let two = |i: usize| at(t, i, |c| c == ':') && count(t, i + 1, digit) == 2;
        let middle = i + hour;
        if !(1..=2).contains(&hour) || before(t, i, edge) || !two(middle) {
            return None;
        }
        let half = [" AM", " PM"].into_iter().find(|h| !seconds && starts(t, middle + 3, h)).unwrap_or("");
        let end = if seconds && two(middle + 3) { middle + 6 } else { middle + 3 };
        let time = [&t[i..middle], &t[middle + 1..middle + 3], t.get(middle + 4..end).unwrap_or_default()].map(read);
        (!at(t, end, edge) || !half.is_empty()).then(|| (end + half.len() - i, time, half))
    };
    let valid = |[hour, minute, second]: [usize; 3]| hour <= 24 && minute <= 59 && second <= 59;
    let mut i = 0;
    while i < t.len() {
        match find(t, i) {
            Some((size, time, _)) if !valid(time) => return Err(Error::Time(t[i..i + size].iter().collect())),
            Some((size, ..)) => i += size,
            None => i += 1,
        }
    }
    Ok(replace(t, |t, i| find(t, i).map(|(size, time, half)| (size, say(time, half)))))
}

fn digits(t: &[char]) -> String {
    t.iter().filter_map(|c| c.to_digit(10)).map(|d| DIGITS[d as usize]).collect()
}

/// The way people count, below 9999 9999 9999.
fn integer(value: usize) -> String {
    for (size, unit) in [(100_000_000, "亿"), (10_000, "万")] {
        if value >= size {
            let (high, low) = (value / size, value % size);
            let head = if high == 2 { "两".to_owned() } else { integer(high) };
            let gap = if low > 0 && low < size / 10 { "零" } else { "" };
            return head + unit + gap + &if low > 0 { integer(low) } else { String::new() };
        }
    }
    let (mut out, mut zero) = (String::new(), false);
    for (size, unit) in [(1000, "千"), (100, "百"), (10, "十"), (1, "")] {
        let digit = value / size % 10;
        if digit > 0 {
            if zero && !out.is_empty() {
                out.push('零');
            }
            out.push(if digit == 2 && size == 1000 { '两' } else { DIGITS[digit] });
            out += unit;
        }
        zero = digit == 0;
    }
    if out.is_empty() { "零".to_owned() } else { out }
}

fn amount(value: usize) -> String {
    let out = integer(value);
    match out.strip_prefix('一') {
        Some(rest) if rest.starts_with('十') => rest.to_owned(),
        _ => out,
    }
}

/// Whole digits without commas, and decimals.
fn halves(text: &[char]) -> (Vec<char>, &[char]) {
    let point = text.iter().position(|c| *c == '.').unwrap_or(text.len());
    (text[..point].iter().copied().filter(|c| *c != ',').collect(), text.get(point + 1..).unwrap_or_default())
}

fn number(text: &[char]) -> String {
    let (whole, part) = halves(text);
    // Leading zeros and long runs are codes or phone numbers, not amounts.
    let code = whole.len() > 1 && whole[0] == '0' || whole.len() >= 11;
    let head = if code { digits(&whole) } else { amount(read(&whole)) };
    if part.is_empty() { head } else { head + "点" + &digits(part) }
}

fn english_number(value: usize) -> String {
    if value < 20 {
        return ONES[value].to_owned();
    }
    let join = |head: String, rest: usize| if rest > 0 { format!("{head} {}", english_number(rest)) } else { head };
    if value < 100 {
        return join(TENS[value / 10].to_owned(), value % 10);
    }
    let units = [(1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand"), (100, "hundred")];
    let (size, unit) = units.into_iter().find(|(size, _)| value >= *size).unwrap_or(units[3]);
    join(format!("{} {unit}", english_number(value / size)), value % size)
}

fn english_digits(t: &[char]) -> String {
    let words: Vec<&str> = t.iter().filter_map(|c| c.to_digit(10)).map(|d| ONES[d as usize]).collect();
    format!(" {} ", words.join(" "))
}

fn english_value(t: &[char]) -> String {
    let (whole, part) = halves(t);
    let head = if whole.len() > 12 { english_digits(&whole).trim().to_owned() } else { english_number(read(&whole)) };
    if part.is_empty() { head } else { format!("{head} point {}", english_digits(part).trim()) }
}

/// $3.50 or $2 million, from the sign on.
fn english_money(t: &[char], i: usize) -> Option<(usize, String)> {
    let (name, small, many) = [("yuan", "", ""), ("yuan", "", ""), ("dollar", "cent", "cents"), ("euro", "cent", "cents"), ("pound", "penny", "pence")][position(t[i])?];
    let start = spaces(t, i + 1);
    let end = values(t, start).into_iter().flatten().next()?;
    let value = &t[start..end];
    let more = listed(t, spaces(t, end), ["thousand", "million", "billion"].map(|w| (w, w)));
    let (whole, part) = halves(value);
    let plural = |one: bool| if one || name == "yuan" { "" } else { "s" };
    if more.is_some() || small.is_empty() || part.len() != 2 {
        let one = value == ['1'] && more.is_none();
        let (more, end) = more.unwrap_or(("", end));
        return Some((end - i, format!(" {} {more} {name}{} ", english_value(value), plural(one))));
    }
    let cents = match read(part) {
        0 => String::new(),
        n => format!("and {} {} ", english_number(n), if n == 1 { small } else { many }),
    };
    Some((end - i, format!(" {} {name}{} {cents}", english_value(&whole), plural(whole == ['1']))))
}

fn normalize_english(t: &Text) -> Result<Text, Error> {
    let t = replace(t, |t, i| {
        let ([year, month, day], end) = date(t, i)?;
        let name = MONTHS.get(month.checked_sub(1)?)?;
        Some((end - i, format!(" {name} {}, {} ", english_number(day), english_number(year))))
    });
    let t = ranges(&t, " to ", false);
    let t = replace(&t, |t, i| about(t, i).map(|size| (size, "about ".to_owned())));
    let t = clocks(&t, false, &|[hour, minute, _], half| {
        let words = match minute {
            0 if half.is_empty() => " o'clock".to_owned(),
            0 => String::new(),
            1..10 => format!(" oh {}", english_number(minute)),
            _ => format!(" {}", english_number(minute)),
        };
        english_number(hour) + &words + half
    })?;
    let t = replace(&t, |t, i| {
        let (a, b, end) = slashed(t, i)?;
        let name = ["half", "third", "quarter"].get(b.checked_sub(2)?)?;
        (0 < a && a < b).then(|| (end - i, format!(" {} {name}{} ", english_number(a), if a > 1 { "s" } else { "" })))
    });
    let t = replace(&t, english_money);
    let t = replace(&t, |t, i| {
        let next = spaces(t, i);
        (before(t, i, digit) && t.get(next) == Some(&'%')).then(|| (next + 1 - i, " percent".to_owned()))
    });
    let t = measured(&t, |value, t, i| unit(t, i, &ENGLISH_UNITS).map(|(name, end)| (end, format!("{} {name}", value.iter().collect::<String>()))));
    let t = replace(&t, |t, i| (t[i] == '+').then(|| (1, " plus ".to_owned())));
    let t = equals(&t, " equals ");
    let t = replace(&t, |t, i| minus(t, i).then(|| (1, "minus ".to_owned())));
    let t = replace(&t, |t, i| (t[i] == '-' && before(t, i, letter) && at(t, i + 1, digit)).then(|| (1, " ".to_owned())));
    Ok(replace(&t, |t, i| values(t, i).into_iter().flatten().next().map(|end| (end - i, format!(" {} ", english_value(&t[i..end]))))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everyday_text_reads_like_a_person_would() {
        for line in include_str!("../tests/everyday.tsv").lines() {
            let (text, want) = line.split_once('\t').unwrap_or_default();
            let said = split(text).map(|chunks| {
                let words = chunks.into_iter().map(|(c, _)| match c {
                    Chunk::Pause(mark) => mark.to_owned(),
                    Chunk::Word(word) => word,
                    Chunk::Hanzi(run) => run.into_iter().collect(),
                });
                words.collect::<Vec<_>>().join(" ")
            });
            assert_eq!(said.unwrap_or_else(|e| e.to_string()), want, "{text}");
        }
    }

    #[test]
    fn syllables_split_into_full_finals() {
        for (syllable, start, end) in [("jun", "j", "vn"), ("you", "", "iou"), ("zhi", "zh", "iii"), ("wu", "", "u"), ("hng", "h", "ng"), ("lüe", "l", "ve"), ("er", "", "er"), ("r", "", "r")] {
            assert_eq!(parts(syllable), (start.to_owned(), end.to_owned()), "{syllable}");
        }
    }
}
