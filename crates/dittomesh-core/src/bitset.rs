//! Dense bitset with hardware CTZ (`trailing_zeros`) iteration for selections, seams, visibility, and liveness.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    pub fn new(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }

    pub fn filled(len: usize, value: bool) -> Self {
        if !value {
            return Self::new(len);
        }
        let mut words = vec![u64::MAX; len.div_ceil(64)];
        let rem = len % 64;
        if rem != 0
            && let Some(last) = words.last_mut()
        {
            *last = (1u64 << rem) - 1;
        }
        Self { words, len }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn resize(&mut self, new_len: usize, value: bool) {
        let old_len = self.len;
        let new_words = new_len.div_ceil(64);
        if new_len > old_len {
            if value {
                let rem = old_len % 64;
                if rem != 0 && !self.words.is_empty() {
                    let last_idx = old_len / 64;
                    self.words[last_idx] |= !((1u64 << rem) - 1);
                }
                self.words.resize(new_words, u64::MAX);
                let new_rem = new_len % 64;
                if new_rem != 0
                    && let Some(last) = self.words.last_mut()
                {
                    *last &= (1u64 << new_rem) - 1;
                }
            } else {
                self.words.resize(new_words, 0);
            }
        } else {
            self.words.truncate(new_words);
            let new_rem = new_len % 64;
            if new_rem != 0
                && let Some(last) = self.words.last_mut()
            {
                *last &= (1u64 << new_rem) - 1;
            }
        }
        self.len = new_len;
    }

    #[inline]
    pub fn push(&mut self, value: bool) {
        let idx = self.len;
        if idx >= self.words.len() * 64 {
            self.words.push(0);
        }
        self.len += 1;
        if value {
            self.words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    pub fn swap_remove(&mut self, idx: usize) {
        if idx >= self.len {
            return;
        }
        let last = self.len - 1;
        if idx != last {
            let v = self.get(last);
            self.set(idx, v);
        }
        self.set(last, false);
        self.len = last;
        let new_words = self.len.div_ceil(64);
        self.words.truncate(new_words);
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        (self.words[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize, value: bool) {
        debug_assert!(idx < self.len);
        let word = &mut self.words[idx >> 6];
        let mask = 1u64 << (idx & 63);
        if value {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }

    #[inline]
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    pub fn set_all(&mut self) {
        self.words.fill(u64::MAX);
        let rem = self.len % 64;
        if rem != 0
            && let Some(last) = self.words.last_mut()
        {
            *last = (1u64 << rem) - 1;
        }
    }

    pub fn invert_all(&mut self) {
        for w in &mut self.words {
            *w = !*w;
        }
        let rem = self.len % 64;
        if rem != 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1u64 << rem) - 1;
        }
    }

    /// Sets bits `0..count` to match `mask` (word-wise) and clears all bits beyond `count`.
    pub fn copy_masked(&mut self, mask: &BitSet, count: usize) {
        let n = count.min(self.len).min(mask.len);
        self.clear_all();
        if n == 0 {
            return;
        }
        let full = n / 64;
        self.words[..full].copy_from_slice(&mask.words[..full]);
        let rem = n % 64;
        if rem != 0 {
            self.words[full] = mask.words[full] & ((1u64 << rem) - 1);
        }
    }

    /// Toggles every bit in `0..count` where `mask` is set (word-wise).
    pub fn xor_masked(&mut self, mask: &BitSet, count: usize) {
        let n = count.min(self.len).min(mask.len);
        if n == 0 {
            return;
        }
        let full = n / 64;
        for w in 0..full {
            self.words[w] ^= mask.words[w];
        }
        let rem = n % 64;
        if rem != 0 {
            self.words[full] ^= mask.words[full] & ((1u64 << rem) - 1);
        }
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn as_words(&self) -> &[u64] {
        &self.words
    }

    #[inline]
    pub fn as_words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    #[inline]
    pub fn iter_ones(&self) -> BitSetOnes<'_> {
        BitSetOnes {
            words: &self.words,
            word_idx: 0,
            current: self.words.first().copied().unwrap_or(0),
        }
    }
}

pub struct BitSetOnes<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
}

impl Iterator for BitSetOnes<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        while self.current == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.current = self.words[self.word_idx];
        }
        let tz = self.current.trailing_zeros();
        self.current &= self.current - 1;
        Some(((self.word_idx << 6) as u32) + tz)
    }
}
