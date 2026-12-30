//! Decoder for one raw LZMA2 stream, as `pack.py` writes it.
//!
//! Follows the public LZMA specification. The whole output stays in memory, so it is its own dictionary.

use crate::Corrupt;

const CORRUPT: Corrupt = Corrupt("LZMA data");
const HALF: u16 = 1 << 10;

/// Arithmetic decoder over one chunk.
struct Range<'a> {
    data: &'a [u8],
    at: usize,
    range: u32,
    code: u32,
}

impl<'a> Range<'a> {
    fn new(data: &'a [u8]) -> Result<Self, Corrupt> {
        let head = data.first_chunk::<5>().ok_or(CORRUPT)?;
        let code = u32::from_be_bytes([head[1], head[2], head[3], head[4]]);
        Ok(Self { data, at: 5, range: u32::MAX, code })
    }

    fn refill(&mut self) {
        if self.range < 1 << 24 {
            // Past the end the bits are wrong, and `decode` reports it from `at`.
            let next = self.data.get(self.at).copied().unwrap_or(0);
            self.at += 1;
            self.range <<= 8;
            self.code = self.code << 8 | u32::from(next);
        }
    }

    fn bit(&mut self, chance: &mut u16) -> usize {
        self.refill();
        let bound = (self.range >> 11) * u32::from(*chance);
        // Weights are close to noise. A branch here would be guessed wrong every other time.
        let one = self.code >= bound;
        let mask = u32::from(one).wrapping_neg();
        self.code -= bound & mask;
        self.range = bound.wrapping_add(mask & self.range.wrapping_sub(bound.wrapping_mul(2)));
        // Towards 2048 after a zero, towards 31 after a one.
        let goal = if one { 31 } else { 2048 };
        *chance = chance.wrapping_add(((goal - i32::from(*chance)) >> 5) as u16);
        usize::from(one)
    }

    /// Bits without a model, highest first.
    fn plain(&mut self, count: usize) -> usize {
        (0..count).fold(0, |value, _| {
            self.refill();
            self.range >>= 1;
            let one = self.code >= self.range;
            if one {
                self.code -= self.range;
            }
            value << 1 | usize::from(one)
        })
    }

    fn tree(&mut self, chances: &mut [u16], bits: usize) -> usize {
        (0..bits).fold(1, |node, _| node << 1 | self.bit(&mut chances[node])) - (1 << bits)
    }

    /// Like `tree`, lowest bit first.
    fn reverse(&mut self, chances: &mut [u16], bits: usize) -> usize {
        let (mut node, mut value) = (1, 0);
        for i in 0..bits {
            let bit = self.bit(&mut chances[node]);
            node = node << 1 | bit;
            value |= bit << i;
        }
        value
    }
}

struct Length {
    choice: [u16; 2],
    low: [[u16; 8]; 16],
    mid: [[u16; 8]; 16],
    high: [u16; 256],
}

impl Length {
    fn new() -> Self {
        Self { choice: [HALF; 2], low: [[HALF; 8]; 16], mid: [[HALF; 8]; 16], high: [HALF; 256] }
    }

    fn read(&mut self, range: &mut Range, slot: usize) -> usize {
        if range.bit(&mut self.choice[0]) == 0 {
            2 + range.tree(&mut self.low[slot], 3)
        } else if range.bit(&mut self.choice[1]) == 0 {
            10 + range.tree(&mut self.mid[slot], 3)
        } else {
            18 + range.tree(&mut self.high, 8)
        }
    }
}

/// Everything that a state reset clears.
struct Model {
    lc: usize,
    lp: usize,
    pb: usize,
    state: usize,
    last: [usize; 4],
    literal: Vec<[u16; 0x300]>,
    is_match: [[u16; 16]; 12],
    is_repeat: [u16; 12],
    /// Which of the last four distances: not the first, not the second, not the third.
    older: [[u16; 12]; 3],
    is_long: [[u16; 16]; 12],
    slot: [[u16; 64]; 4],
    special: [[u16; 32]; 14],
    align: [u16; 16],
    length: Length,
    repeat: Length,
}

impl Model {
    fn new(properties: u8) -> Result<Self, Corrupt> {
        let p = usize::from(properties);
        let (lc, lp, pb) = (p % 9, p / 9 % 5, p / 45);
        if pb > 4 || lc + lp > 4 {
            return Err(CORRUPT);
        }
        Ok(Self {
            lc,
            lp,
            pb,
            state: 0,
            last: [0; 4],
            literal: vec![[HALF; 0x300]; 1 << (lc + lp)],
            is_match: [[HALF; 16]; 12],
            is_repeat: [HALF; 12],
            older: [[HALF; 12]; 3],
            is_long: [[HALF; 16]; 12],
            slot: [[HALF; 64]; 4],
            special: [[HALF; 32]; 14],
            align: [HALF; 16],
            length: Length::new(),
            repeat: Length::new(),
        })
    }

    fn properties(&self) -> u8 {
        ((self.pb * 5 + self.lp) * 9 + self.lc) as u8
    }

    fn literal(&mut self, range: &mut Range, out: &mut Vec<u8>) {
        let before = usize::from(out.last().copied().unwrap_or(0));
        let place = (out.len() & ((1 << self.lp) - 1)) << self.lc | before >> (8 - self.lc);
        let chances = &mut self.literal[place];
        let mut node = 1;
        if self.state >= 7 {
            // After a match, the byte at the last distance predicts this one until they differ.
            let mut hint = usize::from(out[out.len() - self.last[0] - 1]);
            while node < 0x100 {
                hint <<= 1;
                let want = hint >> 8 & 1;
                let bit = range.bit(&mut chances[(1 + want) << 8 | node]);
                node = node << 1 | bit;
                if bit != want {
                    break;
                }
            }
        }
        while node < 0x100 {
            node = node << 1 | range.bit(&mut chances[node]);
        }
        out.push(node as u8);
        self.state = match self.state {
            0..4 => 0,
            s @ 4..10 => s - 3,
            s => s - 6,
        };
    }

    fn distance(&mut self, range: &mut Range, length: usize) -> usize {
        let slot = range.tree(&mut self.slot[(length - 2).min(3)], 6);
        if slot < 4 {
            return slot;
        }
        let bits = (slot >> 1) - 1;
        let base = (2 | slot & 1) << bits;
        if slot < 14 {
            base + range.reverse(&mut self.special[slot], bits)
        } else {
            base + (range.plain(bits - 4) << 4) + range.reverse(&mut self.align, 4)
        }
    }

    fn decode(&mut self, data: &[u8], size: usize, out: &mut Vec<u8>) -> Result<(), Corrupt> {
        let (mut range, end) = (Range::new(data)?, out.len() + size);
        while out.len() < end {
            let (state, slot) = (self.state, out.len() & ((1 << self.pb) - 1));
            if range.bit(&mut self.is_match[state][slot]) == 0 {
                if state >= 7 && self.last[0] >= out.len() {
                    return Err(CORRUPT);
                }
                self.literal(&mut range, out);
                continue;
            }
            let late = state >= 7;
            let length = if range.bit(&mut self.is_repeat[state]) == 0 {
                let length = self.length.read(&mut range, slot);
                let distance = self.distance(&mut range, length);
                self.last = [distance, self.last[0], self.last[1], self.last[2]];
                self.state = if late { 10 } else { 7 };
                length
            } else {
                let mut which = 0;
                while which < 3 && range.bit(&mut self.older[which][state]) == 1 {
                    which += 1;
                }
                if which == 0 && range.bit(&mut self.is_long[state][slot]) == 0 {
                    self.state = if late { 11 } else { 9 };
                    1
                } else {
                    self.last[..=which].rotate_right(1);
                    self.state = if late { 11 } else { 8 };
                    self.repeat.read(&mut range, slot)
                }
            };
            let from = out.len().checked_sub(self.last[0] + 1).ok_or(CORRUPT)?;
            if out.len() + length > end {
                return Err(CORRUPT);
            }
            for i in from..from + length {
                out.push(out[i]);
            }
        }
        range.refill();
        if range.at > data.len() { Err(CORRUPT) } else { Ok(()) }
    }
}

/// Decode all chunks up to the end mark.
pub fn decode(mut data: &[u8]) -> Result<Vec<u8>, Corrupt> {
    let (mut out, mut model) = (Vec::new(), None::<Model>);
    let mut take = |count: usize| {
        let (head, rest) = data.split_at_checked(count).ok_or(CORRUPT)?;
        data = rest;
        Ok::<_, Corrupt>(head)
    };
    loop {
        let control = take(1)?[0];
        if control == 0 {
            return Ok(out);
        }
        let head = take(2)?;
        let size = usize::from(u16::from_be_bytes([head[0], head[1]])) + 1;
        if control < 0x80 {
            if control > 2 {
                return Err(CORRUPT);
            }
            out.extend_from_slice(take(size)?);
            continue;
        }
        let size = size + (usize::from(control & 0x1F) << 16);
        let head = take(2)?;
        let packed = usize::from(u16::from_be_bytes([head[0], head[1]])) + 1;
        match control >> 5 & 3 {
            0 => {}
            1 => model = Some(Model::new(model.as_ref().ok_or(CORRUPT)?.properties())?),
            _ => model = Some(Model::new(take(1)?[0])?),
        }
        model.as_mut().ok_or(CORRUPT)?.decode(take(packed)?, size, &mut out)?;
    }
}
