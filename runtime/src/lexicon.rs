//! How Mandarin characters and English words sound. Mirrors the reading half of `lexicon.py`.
//!
//! The file is sorted, so everything stays in flat tables. Lookups halve the range instead of hashing.

use crate::Error;
use tomorin_engine::Speller;

const FIRST: usize = 0x4E00;
const LONGEST: usize = 3;
const NONE: u16 = u16::MAX;
const DAMAGED: Error = Error::Corrupt("dictionary");

/// For each character, what must stand around it and the syllable it then has.
type Rules = Vec<(char, Vec<(Near, String)>)>;

pub struct Lexicon {
    /// Syllables such as `hang2`. The tables below point into this list.
    syllables: Vec<String>,
    /// The usual syllable of every character from `FIRST` on, or `NONE`.
    usual: Vec<u16>,
    phrases: Vec<Phrases>,
    rules: Rules,
    speller: Speller,
    /// Words that the speller gets wrong, and where their phones stand in `names`.
    words: Vec<(String, Vec<u8>)>,
    names: Vec<String>,
}

/// All words of one length that differ from the usual reading, one after the other.
struct Phrases {
    size: usize,
    words: Vec<char>,
    sounds: Vec<u16>,
}

impl Phrases {
    fn find(&self, run: &[char]) -> Option<&[u16]> {
        let word = run.get(..self.size)?;
        let (mut low, mut high) = (0, self.words.len() / self.size);
        while low < high {
            let middle = (low + high) / 2;
            let place = middle * self.size..(middle + 1) * self.size;
            match self.words[place.clone()].cmp(word) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(&self.sounds[place]),
            }
        }
        None
    }
}

/// What must stand around a character for a rule to apply. `^` and `$` are the ends of the run.
enum Near {
    Anything,
    Before(char),
    After(char),
    Both(char, char),
    TwoBefore(char, char),
    TwoAfter(char, char),
    /// Two or three characters away.
    FarBefore(char),
    FarAfter(char),
}

impl Near {
    fn new(rule: &str) -> Option<Self> {
        let all: Vec<char> = rule.chars().collect();
        Some(match all[..] {
            [] => Self::Anything,
            ['a', x] => Self::Before(x),
            ['b', x] => Self::After(x),
            ['c', x, y] => Self::Both(x, y),
            ['d', x, y] => Self::TwoBefore(x, y),
            ['e', x, y] => Self::TwoAfter(x, y),
            ['f', x] => Self::FarBefore(x),
            ['g', x] => Self::FarAfter(x),
            _ => return None,
        })
    }

    fn fits(&self, run: &[char], i: usize) -> bool {
        let before = |n: usize| i.checked_sub(n).map_or('^', |k| run[k]);
        let after = |n: usize| run.get(i + n).copied().unwrap_or('$');
        match *self {
            Self::Anything => true,
            Self::Before(x) => before(1) == x,
            Self::After(x) => after(1) == x,
            Self::Both(x, y) => before(1) == x && after(1) == y,
            Self::TwoBefore(x, y) => before(2) == x && before(1) == y,
            Self::TwoAfter(x, y) => after(1) == x && after(2) == y,
            Self::FarBefore(x) => before(2) == x || before(3) == x,
            Self::FarAfter(x) => after(2) == x || after(3) == x,
        }
    }
}

fn utf8(block: &[u8]) -> Result<&str, Error> {
    std::str::from_utf8(block).map_err(|_| DAMAGED)
}

fn list(text: &str) -> Vec<String> {
    text.split_ascii_whitespace().map(str::to_owned).collect()
}

impl Lexicon {
    pub fn new(blocks: &[Vec<u8>]) -> Result<Self, Error> {
        let [syllables, present, table, others, phrases, codes, rules, sounds, small, exact, wrong, right] = blocks else {
            return Err(DAMAGED);
        };
        let mut syllables = list(utf8(syllables)?);
        let mut usual = vec![NONE; 8 * present.len()];
        let marked = (0..usual.len()).filter(|i| present[i / 8] >> (7 - i % 8) & 1 == 1);
        for (i, index) in marked.zip(table.as_chunks().0) {
            usual[i] = u16::from_le_bytes(*index);
        }
        if usual.iter().any(|i| *i != NONE && usize::from(*i) >= syllables.len()) {
            return Err(DAMAGED);
        }
        // The other readings of a character, by the number that `codes` uses.
        let mut other = Vec::new();
        for line in utf8(others)?.lines() {
            let mut rest = line.chars();
            let c = rest.next().ok_or(DAMAGED)?;
            let sounds = list(rest.as_str()).into_iter().map(|sound| {
                let known = syllables.iter().position(|s| *s == sound);
                known.unwrap_or_else(|| {
                    syllables.push(sound);
                    syllables.len() - 1
                }) as u16
            });
            other.push((c, sounds.collect::<Vec<_>>()));
        }
        let mut parts = right.split(|b| *b == 0xFF);
        let names = list(utf8(parts.next().unwrap_or_default())?);
        let words: Vec<_> = list(utf8(wrong)?).into_iter().zip(parts.map(<[u8]>::to_vec)).collect();
        if words.iter().any(|(_, phones)| phones.iter().any(|b| usize::from(*b) >= names.len())) {
            return Err(DAMAGED);
        }
        Ok(Self {
            phrases: read_phrases(phrases, codes, &usual, &other).ok_or(DAMAGED)?,
            rules: read_rules(utf8(rules)?).ok_or(DAMAGED)?,
            speller: Speller::new(utf8(sounds)?, small, exact)?,
            syllables,
            usual,
            words,
            names,
        })
    }

    /// One syllable such as `hang2` for every character.
    pub fn chinese(&self, run: &[char]) -> Result<Vec<&str>, Error> {
        let bad: String = run.iter().filter(|c| usual(&self.usual, **c).is_none()).collect();
        if !bad.is_empty() {
            return Err(Error::Unreadable(bad));
        }
        let mut out: Vec<&str> = Vec::with_capacity(run.len());
        while out.len() < run.len() {
            let i = out.len();
            if let Some(sounds) = self.phrases.iter().rev().find_map(|p| p.find(&run[i..])) {
                out.extend(sounds.iter().map(|s| self.syllables[usize::from(*s)].as_str()));
                continue;
            }
            // Stored words win, so rules only judge the characters outside them. The last rule that fits decides.
            let rules = self.rules.iter().find(|(c, _)| *c == run[i]);
            let rule = rules.and_then(|(_, rules)| rules.iter().rev().find(|(near, _)| near.fits(run, i)));
            let known = usual(&self.usual, run[i]).map_or("", |s| &self.syllables[usize::from(s)]);
            out.push(rule.map_or(known, |(_, sound)| sound));
        }
        change(run, &mut out);
        Ok(out)
    }

    /// Phones such as `HH AH0 L OW1` for a word in lower case.
    pub fn english(&self, word: &str) -> String {
        match self.words.binary_search_by(|(w, _)| w.as_str().cmp(word)) {
            Ok(i) => self.words[i].1.iter().map(|b| self.names[usize::from(*b)].as_str()).collect::<Vec<_>>().join(" "),
            Err(_) => self.speller.spell(word),
        }
    }
}

fn usual(table: &[u16], c: char) -> Option<u16> {
    table.get((c as usize).checked_sub(FIRST)?).copied().filter(|s| *s != NONE)
}

fn read_phrases(text: &[u8], codes: &[u8], table: &[u16], other: &[(char, Vec<u16>)]) -> Option<Vec<Phrases>> {
    let mut text = text.as_chunks().0.iter().filter_map(|b| char::from_u32(u32::from(u16::from_be_bytes(*b))));
    let (counts, codes) = codes.split_at_checked(2 * LONGEST)?;
    let mut codes = codes.iter();
    let mut out = Vec::new();
    for (size, count) in (2..=LONGEST).zip(counts.as_chunks().0) {
        let mut group = Phrases { size, words: Vec::new(), sounds: Vec::new() };
        for _ in 0..size * usize::from(u16::from_be_bytes(*count)) {
            let c = text.next()?;
            group.words.push(c);
            group.sounds.push(match codes.next()? {
                0 => usual(table, c)?,
                n => *other.iter().find(|(o, _)| *o == c)?.1.get(usize::from(*n) - 1)?,
            });
        }
        out.push(group);
    }
    Some(out)
}

fn read_rules(text: &str) -> Option<Rules> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut rest = line.chars();
        let c = rest.next()?;
        let mut rules = Vec::new();
        for rule in rest.as_str().split_ascii_whitespace() {
            let (near, sound) = rule.split_once('=')?;
            rules.push((Near::new(near)?, sound.to_owned()));
        }
        out.push((c, rules));
    }
    Some(out)
}

/// 不 and 一 take their tone from the next syllable. 地 after a doubled word is a particle: 慢慢地.
fn change(run: &[char], out: &mut [&str]) {
    let digit = |c: char| "零一二三四五六七八九十".contains(c);
    for (i, c) in run.iter().enumerate() {
        let before = |n: usize| i.checked_sub(n).map(|k| run[k]);
        let after = run.get(i + 1).copied();
        let falling = after == Some('个') || out.get(i + 1).is_some_and(|s| s.ends_with('4'));
        out[i] = match c {
            '地' if before(1).is_some() && before(1) == before(2) => "de5",
            '不' if out[i].len() == 3 && out[i].starts_with("bu") => if falling { "bu2" } else { "bu4" },
            '一' => {
                let counted = before(1).is_some_and(|c| digit(c) || "第周期初统唯专单".contains(c))
                    || before(1) == Some('点') && before(2).is_some_and(digit)
                    || after.is_none_or(|c| digit(c) || c == '月');
                if counted { "yi1" } else if falling { "yi2" } else { "yi4" }
            }
            _ => continue,
        };
    }
}
