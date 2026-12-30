//! Cut text into pieces to say while it is still being written.
//!
//! The networks see about nine phones and a quarter of a second to each side, so a cut at a mark costs almost nothing.

use crate::hanzi;

/// A sentence this long may start to sound at its first comma.
const FIRST: usize = 8;
/// Later there is sound in reserve, so only long sentences are cut at a comma.
const LATER: usize = 40;

/// Collects text of any size and hands out pieces that are ready to say.
///
/// The pieces do not depend on how the text was divided on its way in, and together they are the whole text.
#[derive(Debug, Clone, Default)]
pub struct Reader {
    waiting: String,
    /// Letters, digits and Chinese characters in `waiting`.
    size: usize,
    started: bool,
}

impl Reader {
    /// A reader for one document or one reply.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add text. Returns the pieces that it completes.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        for c in text.chars() {
            // Latin marks also stand inside numbers and names. Only a space after them ends something.
            if c.is_whitespace() && self.ends(true) {
                out.extend(self.finish());
            }
            self.waiting.push(c);
            self.size += usize::from(letter(c) || c.is_ascii_digit());
            if self.ends(false) {
                out.extend(self.finish());
            }
        }
        out
    }

    /// The text has ended, or nothing more will come for a while. Returns what is left.
    pub fn finish(&mut self) -> Option<String> {
        self.started |= self.size > 0;
        self.size = 0;
        Some(std::mem::take(&mut self.waiting)).filter(|piece| !piece.is_empty())
    }

    fn ends(&self, space_follows: bool) -> bool {
        let long = self.size >= if self.started { LATER } else { FIRST };
        match self.waiting.chars().next_back() {
            Some('。' | '！' | '？' | '；' | '…' | '\n') => true,
            Some('，') => long,
            Some('!' | '?' | ';') => space_follows,
            Some(',') => space_follows && long,
            // "1." opens a list entry and belongs to the words behind it.
            Some('.') => space_follows && self.waiting.chars().any(letter),
            _ => false,
        }
    }
}

/// What a sentence consists of, in both languages.
fn letter(c: char) -> bool {
    hanzi(c) || c.is_ascii_alphabetic()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "好的，我先看一下日志，然后告诉你。版本是 v1.2.3，共 1,234 行！真的？！\n1. Open config.toml. It costs $3.50, right? \
                        2. 完成……\n\n“走吧。”他说";

    fn pieces(chunks: impl IntoIterator<Item = String>) -> Vec<String> {
        let mut reader = Reader::new();
        let mut out: Vec<String> = chunks.into_iter().flat_map(|c| reader.push(&c)).collect();
        out.extend(reader.finish());
        out
    }

    #[test]
    fn cuts_at_the_end_of_sentences() {
        let want = [
            "好的，我先看一下日志，", "然后告诉你。", "版本是 v1.2.3，共 1,234 行！", "真的？", "！", "\n", "1. Open config.toml.",
            " It costs $3.50, right?", " 2. 完成…", "…", "\n", "\n", "“走吧。", "”他说",
        ];
        assert_eq!(pieces([TEXT.to_owned()]), want);
    }

    #[test]
    fn the_size_of_the_chunks_does_not_matter() {
        let whole = pieces([TEXT.to_owned()]);
        assert_eq!(whole.concat(), TEXT);
        let all: Vec<char> = TEXT.chars().collect();
        for n in 1..all.len() {
            assert_eq!(pieces(all.chunks(n).map(|c| c.iter().collect())), whole, "chunks of {n}");
        }
    }
}
