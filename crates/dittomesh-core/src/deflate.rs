//! Compression of PNG pictures: DEFLATE (RFC 1951) in a zlib stream (RFC 1950), and the filters that PNG puts before it.
//!
//! Made for exports that take little time. The data is cut into pieces of [`PIECE`] bytes that are compressed at the same
//! time, each with the end of the piece before it as its dictionary. The result does not depend on the number of threads.

use crate::pool::parallel_for;

const PIECE: usize = 1 << 18;
const WINDOW: usize = 1 << 15;
const HASH_BITS: u32 = 15;
const MIN_MATCH: usize = 4;
const MAX_MATCH: usize = 258;
/// How many earlier places are compared at each position. More make files little smaller and exports slower.
const TRIES: usize = 6;
/// A match of this length is taken without looking for a longer one at the next byte.
const GOOD_MATCH: usize = 32;
const TOKENS: usize = 1 << 15;

const LITERALS: usize = 286;
const DISTANCES: usize = 30;
const END: usize = 256;
const CODE_LENGTH_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// A zlib stream that holds `raw`.
pub(crate) fn zlib_encode(raw: &[u8]) -> Vec<u8> {
    let count = raw.len().div_ceil(PIECE).max(1);
    let pieces = parallel_map(count, |i| {
        let start = i * PIECE;
        let end = (start + PIECE).min(raw.len());
        let sum = adler32(&raw[start..end]);
        (deflate_piece(raw, start, end, i + 1 == count), sum, end - start)
    });
    let mut out = Vec::with_capacity(pieces.iter().map(|(p, _, _)| p.len()).sum::<usize>() + 6);
    out.extend_from_slice(&[0x78, 0x01]);
    let mut checksum = 1u32;
    for (piece, part_sum, part_len) in &pieces {
        out.extend_from_slice(piece);
        checksum = adler32_combine(checksum, *part_sum, *part_len);
    }
    out.extend_from_slice(&checksum.to_be_bytes());
    out
}

#[inline]
fn adler32_combine(adler1: u32, adler2: u32, len2: usize) -> u32 {
    const ADLER_MOD: u64 = 65521;
    let rem = (len2 as u64) % ADLER_MOD;
    let a1 = u64::from(adler1 & 0xFFFF);
    let b1 = u64::from(adler1 >> 16);
    let a2 = u64::from(adler2 & 0xFFFF);
    let b2 = u64::from(adler2 >> 16);
    let a = (a1 + a2 + ADLER_MOD - 1) % ADLER_MOD;
    let b = (b1 + b2 + rem * ((a1 + ADLER_MOD - 1) % ADLER_MOD)) % ADLER_MOD;
    ((b as u32) << 16) | (a as u32)
}

pub(crate) fn adler32(data: &[u8]) -> u32 {
    // So many bytes fit into 32 bits before the remainder has to be taken.
    const RUN: usize = 5552;
    let (mut a, mut b) = (1u32, 0u32);
    for run in data.chunks(RUN) {
        let mut chunks = run.chunks_exact(16);
        for c in &mut chunks {
            let (c0, c1, c2, c3) = (u32::from(c[0]), u32::from(c[1]), u32::from(c[2]), u32::from(c[3]));
            let (c4, c5, c6, c7) = (u32::from(c[4]), u32::from(c[5]), u32::from(c[6]), u32::from(c[7]));
            let (c8, c9, c10, c11) = (u32::from(c[8]), u32::from(c[9]), u32::from(c[10]), u32::from(c[11]));
            let (c12, c13, c14, c15) = (u32::from(c[12]), u32::from(c[13]), u32::from(c[14]), u32::from(c[15]));
            let sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 + c10 + c11 + c12 + c13 + c14 + c15;
            let weighted = 16 * c0
                + 15 * c1
                + 14 * c2
                + 13 * c3
                + 12 * c4
                + 11 * c5
                + 10 * c6
                + 9 * c7
                + 8 * c8
                + 7 * c9
                + 6 * c10
                + 5 * c11
                + 4 * c12
                + 3 * c13
                + 2 * c14
                + c15;
            b += 16 * a + weighted;
            a += sum;
        }
        for &byte in chunks.remainder() {
            a += u32::from(byte);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

pub(crate) fn parallel_map<T: Send>(count: usize, make: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let slots = out.as_mut_ptr() as usize;
    parallel_for(count, 1, |from, to| {
        for i in from..to {
            // SAFETY: every slot belongs to one call, and `out` outlives the loop.
            unsafe { *(slots as *mut Option<T>).add(i) = Some(make(i)) };
        }
    });
    out.into_iter().flatten().collect()
}

/// The rows of a picture, each after the number of the filter that PNG names for it. `bpp` is the bytes of a pixel.
pub(crate) fn filter_rows(pixels: &[u8], stride: usize, bpp: usize) -> Vec<u8> {
    let rows = pixels.len() / stride;
    let total = rows * (stride + 1);
    let mut out = Vec::with_capacity(total);
    let target = out.as_mut_ptr() as usize;
    let first = vec![0u8; stride];
    parallel_for(rows, 16, |from, to| {
        let mut tried = vec![0u8; stride];
        for y in from..to {
            // SAFETY: every row belongs to one call, `out` has capacity `total`, and `filter_row` writes every byte.
            let row = unsafe { std::slice::from_raw_parts_mut((target as *mut u8).add(y * (stride + 1)), stride + 1) };
            let above = if y == 0 { &first[..] } else { &pixels[(y - 1) * stride..y * stride] };
            filter_row(&pixels[y * stride..(y + 1) * stride], above, bpp, row, &mut tried);
        }
    });
    // SAFETY: every row `0..rows` wrote all `stride + 1` bytes.
    unsafe { out.set_len(total) };
    out
}

/// Takes the filter that leaves the smallest numbers, which compress best.
fn filter_row(row: &[u8], above: &[u8], bpp: usize, out: &mut [u8], tried: &mut [u8]) {
    let (kind, best) = out.split_first_mut().expect("a row has a filter");
    *kind = 0;
    let mut least = 0u64;
    for (dst_chunk, src_chunk) in best.chunks_mut(1 << 16).zip(row.chunks(1 << 16)) {
        dst_chunk.copy_from_slice(src_chunk);
        least += u64::from(src_chunk.iter().map(|&v| u32::from((v as i8).unsigned_abs())).sum::<u32>());
    }
    if least == 0 {
        return;
    }

    // Filter 1 (Sub): fuse residual write + SAD sum in 64-byte blocks with early abort when beaten.
    {
        let mut size = 0u64;
        for (dst, &v) in tried[..bpp].iter_mut().zip(&row[..bpp]) {
            *dst = v;
            size += u64::from((v as i8).unsigned_abs());
        }
        let mut x = bpp;
        while x < row.len() && size < least {
            let end = (x + 64).min(row.len());
            let mut blk = 0u32;
            for ((dst, &cur), &left) in tried[x..end].iter_mut().zip(&row[x..end]).zip(&row[x - bpp..end - bpp]) {
                let d = cur.wrapping_sub(left);
                *dst = d;
                blk += u32::from((d as i8).unsigned_abs());
            }
            size += u64::from(blk);
            x = end;
        }
        if size < least {
            least = size;
            *kind = 1;
            best.copy_from_slice(tried);
            if least == 0 {
                return;
            }
        }
    }

    // Filter 2 (Up): fuse residual write + SAD sum in 64-byte blocks with early abort when beaten.
    {
        let mut size = 0u64;
        let mut x = 0;
        while x < row.len() && size < least {
            let end = (x + 64).min(row.len());
            let mut blk = 0u32;
            for ((dst, &cur), &up) in tried[x..end].iter_mut().zip(&row[x..end]).zip(&above[x..end]) {
                let d = cur.wrapping_sub(up);
                *dst = d;
                blk += u32::from((d as i8).unsigned_abs());
            }
            size += u64::from(blk);
            x = end;
        }
        if size < least {
            least = size;
            *kind = 2;
            best.copy_from_slice(tried);
            if least == 0 {
                return;
            }
        }
    }

    // Filter 4 (Paeth): fuse residual write + SAD sum in 64-byte blocks with early abort when beaten.
    {
        let mut size = 0u64;
        for ((dst, &cur), &up) in tried[..bpp].iter_mut().zip(&row[..bpp]).zip(&above[..bpp]) {
            let d = cur.wrapping_sub(up);
            *dst = d;
            size += u64::from((d as i8).unsigned_abs());
        }
        let mut x = bpp;
        while x < row.len() && size < least {
            let end = (x + 64).min(row.len());
            let mut blk = 0u32;
            for ((((dst, &cur), &left), &up), &ul) in tried[x..end]
                .iter_mut()
                .zip(&row[x..end])
                .zip(&row[x - bpp..end - bpp])
                .zip(&above[x..end])
                .zip(&above[x - bpp..end - bpp])
            {
                let d = cur.wrapping_sub(paeth(left, up, ul));
                *dst = d;
                blk += u32::from((d as i8).unsigned_abs());
            }
            size += u64::from(blk);
            x = end;
        }
        if size < least {
            *kind = 4;
            best.copy_from_slice(tried);
        }
    }
}

#[inline(always)]
pub(crate) fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (across, down) = (i16::from(b) - i16::from(c), i16::from(a) - i16::from(c));
    let (pa, pb, pc) = (across.abs(), down.abs(), (across + down).abs());
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

/// A literal byte, or [`MATCH`] with the length and the distance of a match.
type Token = u32;
const MATCH: Token = 1 << 31;

struct Finder {
    /// The last position with each hash, counted from 1. 0 for none.
    heads: Vec<u32>,
    /// The position before each one with the same hash.
    earlier: Vec<u32>,
}

impl Finder {
    #[inline(always)]
    fn add(&mut self, data: &[u8], at: usize) -> u32 {
        let word = u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        let head = &mut self.heads[(word.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize];
        let last = *head;
        self.earlier[at % WINDOW] = last;
        *head = at as u32 + 1;
        last
    }

    /// The longest match at `at`, which is added. Length 0 for none.
    #[inline]
    fn find(&mut self, data: &[u8], at: usize, end: usize) -> (usize, usize) {
        if at + MIN_MATCH > end {
            return (0, 0);
        }
        let mut next = self.add(data, at);
        let most = (end - at).min(MAX_MATCH);
        let (mut length, mut distance) = (0, 0);
        for _ in 0..TRIES {
            let Some(place) = (next as usize).checked_sub(1) else { break };
            if at - place > WINDOW {
                break;
            }
            // A longer match also has the byte after the best one.
            if length == 0 || data[place + length] == data[at + length] {
                let same = common(data, place, at, most);
                if same > length {
                    (length, distance) = (same, at - place);
                    if same >= GOOD_MATCH || same == most {
                        break;
                    }
                }
            }
            let before = self.earlier[place % WINDOW];
            if before >= next {
                break;
            }
            next = before;
        }
        if length >= MIN_MATCH { (length, distance) } else { (0, 0) }
    }
}

#[inline]
fn common(data: &[u8], a: usize, b: usize, most: usize) -> usize {
    let a_s = &data[a..a + most];
    let b_s = &data[b..b + most];
    let mut n = 0usize;
    let ac = a_s.chunks_exact(8);
    let bc = b_s.chunks_exact(8);
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (aw, bw) in ac.zip(bc) {
        let differs = u64::from_le_bytes(aw.try_into().unwrap()) ^ u64::from_le_bytes(bw.try_into().unwrap());
        if differs != 0 {
            return n + differs.trailing_zeros() as usize / 8;
        }
        n += 8;
    }
    for (&x, &y) in ar.iter().zip(br) {
        if x != y {
            break;
        }
        n += 1;
    }
    n
}

/// Compresses `data[start..end]`. Ends at a whole byte.
fn deflate_piece(data: &[u8], start: usize, end: usize, last: bool) -> Vec<u8> {
    let origin = start.saturating_sub(WINDOW);
    let (data, start, end) = (&data[origin..end], start - origin, end - origin);
    let mut finder = Finder { heads: vec![0; 1 << HASH_BITS], earlier: vec![0; WINDOW] };
    let addable = end.saturating_sub(MIN_MATCH - 1);
    (0..start.min(addable)).for_each(|at| {
        finder.add(data, at);
    });

    let mut out = BitWriter { out: Vec::with_capacity((end - start) / 3 + 64), bits: 0, count: 0 };
    let mut tokens: Vec<Token> = Vec::with_capacity(TOKENS + 1);
    let (mut at, mut written, mut misses) = (start, start, 0usize);
    let mut found = None;
    while at < end {
        let (length, distance) = found.take().unwrap_or_else(|| finder.find(data, at, end));
        if length == 0 {
            tokens.push(u32::from(data[at]));
            at += 1;
            misses += 1;
            // Data that repeats nowhere is passed over quickly.
            let skip = (misses >> 7).min(8).min(end - at);
            tokens.extend(data[at..at + skip].iter().map(|&v| u32::from(v)));
            at += skip;
        } else {
            misses = 0;
            if length < GOOD_MATCH && at + 1 < end {
                let next = finder.find(data, at + 1, end);
                if next.0 > length {
                    tokens.push(u32::from(data[at]));
                    at += 1;
                    found = Some(next);
                    continue;
                }
                (at + 2..(at + length).min(addable)).for_each(|p| {
                    finder.add(data, p);
                });
            } else {
                // The ends of a long match are enough to find it again.
                let to = (at + length).min(addable);
                (at + 1..to.min(at + 9)).chain((at + 9).max(to.saturating_sub(8))..to).for_each(|p| {
                    finder.add(data, p);
                });
            }
            tokens.push(MATCH | ((length - 3) as u32) << 16 | (distance - 1) as u32);
            at += length;
        }
        if tokens.len() >= TOKENS {
            write_block(&mut out, &tokens, &data[written..at], last && at == end);
            tokens.clear();
            written = at;
        }
    }
    if written < end || (last && start == end) {
        write_block(&mut out, &tokens, &data[written..end], last);
    }
    if last {
        out.align();
    } else {
        // An empty stored block ends at a whole byte.
        out.stored(&[], false);
    }
    out.out
}

struct BitWriter {
    out: Vec<u8>,
    bits: u64,
    count: u32,
}

impl BitWriter {
    /// Up to 32 bits.
    #[inline(always)]
    fn put(&mut self, value: u32, count: u32) {
        self.bits |= u64::from(value) << self.count;
        self.count += count;
        if self.count >= 32 {
            self.out.extend_from_slice(&(self.bits as u32).to_le_bytes());
            self.bits >>= 32;
            self.count -= 32;
        }
    }

    fn align(&mut self) {
        let bytes = self.count.div_ceil(8) as usize;
        self.out.extend_from_slice(&self.bits.to_le_bytes()[..bytes]);
        (self.bits, self.count) = (0, 0);
    }

    fn stored(&mut self, raw: &[u8], last: bool) {
        let count = raw.len().div_ceil(0xFFFF).max(1);
        for i in 0..count {
            let part = &raw[i * 0xFFFF..((i + 1) * 0xFFFF).min(raw.len())];
            self.put(u32::from(last && i + 1 == count), 3);
            self.align();
            self.out.extend_from_slice(&(part.len() as u16).to_le_bytes());
            self.out.extend_from_slice(&(!(part.len() as u16)).to_le_bytes());
            self.out.extend_from_slice(part);
        }
    }
}

/// The symbol of a value, the number of its extra bits, and those.
#[inline(always)]
fn split(value: u32, fine: u32) -> (usize, u32, u32) {
    // Each power of two is cut into `1 << fine` symbols.
    if value < 2 << fine {
        return (value as usize, 0, 0);
    }
    let extra = value.ilog2() - fine;
    ((((extra + 1) << fine) + ((value >> extra) & ((1 << fine) - 1))) as usize, extra, value & ((1 << extra) - 1))
}

const LEN_LUT: [(u16, u8, u8); 256] = {
    let mut lut = [(0u16, 0u8, 0u8); 256];
    let mut length = 0u32;
    while length < 256 {
        lut[length as usize] = if length == (MAX_MATCH - 3) as u32 {
            (285, 0, 0)
        } else if length < 8 {
            ((length + 257) as u16, 0, 0)
        } else {
            let extra = length.ilog2() - 2;
            let sym = ((extra + 1) << 2) + ((length >> extra) & 3) + 257;
            let bits = length & ((1 << extra) - 1);
            (sym as u16, extra as u8, bits as u8)
        };
        length += 1;
    }
    lut
};

#[inline(always)]
fn length_symbol(token: Token) -> (usize, u32, u32) {
    let (sym, extra, bits) = LEN_LUT[((token >> 16) & 0xFF) as usize];
    (usize::from(sym), u32::from(extra), u32::from(bits))
}

#[inline(always)]
fn distance_symbol(token: Token) -> (usize, u32, u32) {
    split(token & 0xFFFF, 1)
}

fn write_block(out: &mut BitWriter, tokens: &[Token], raw: &[u8], last: bool) {
    let (mut literals, mut distances) = ([0u32; LITERALS], [0u32; DISTANCES]);
    literals[END] = 1;
    let mut size = 0u64;
    for &token in tokens {
        if token < MATCH {
            literals[token as usize] += 1;
        } else {
            let ((length, a, _), (distance, b, _)) = (length_symbol(token), distance_symbol(token));
            literals[length] += 1;
            distances[distance] += 1;
            size += u64::from(a + b);
        }
    }
    let (literal_code, distance_code) = (Code::new(&literals, 15), Code::new(&distances, 15));
    let used = |lengths: &[u8], least: usize| lengths.iter().rposition(|&l| l != 0).map_or(least, |i| (i + 1).max(least));
    let (literal_count, distance_count) = (used(&literal_code.lengths, 257), used(&distance_code.lengths, 1));

    let lengths = [&literal_code.lengths[..literal_count], &distance_code.lengths[..distance_count]].concat();
    let runs = runs(&lengths);
    let mut counts = [0u32; 19];
    runs.iter().for_each(|&(symbol, ..)| counts[symbol] += 1);
    let run_code = Code::new(&counts, 7);
    let order = CODE_LENGTH_ORDER.iter().rposition(|&s| run_code.lengths[s] != 0).map_or(4, |i| (i + 1).max(4));

    size += literal_code.size(&literals) + distance_code.size(&distances) + run_code.size(&counts);
    size += 17 + order as u64 * 3 + runs.iter().map(|&(_, extra, _)| u64::from(extra)).sum::<u64>();
    if size / 8 >= raw.len() as u64 + raw.len().div_ceil(0xFFFF) as u64 * 5 {
        out.stored(raw, last);
        return;
    }

    out.put(u32::from(last) | 2 << 1, 3);
    out.put((literal_count - 257) as u32 | ((distance_count - 1) as u32) << 5 | ((order - 4) as u32) << 10, 14);
    CODE_LENGTH_ORDER[..order].iter().for_each(|&s| out.put(u32::from(run_code.lengths[s]), 3));
    for (symbol, extra, bits) in runs {
        run_code.put(out, symbol);
        out.put(bits, extra);
    }
    for &token in tokens {
        if token < MATCH {
            literal_code.put(out, token as usize);
        } else {
            let (symbol, extra, bits) = length_symbol(token);
            literal_code.put_with_extra(out, symbol, bits, extra);
            let (symbol, extra, bits) = distance_symbol(token);
            distance_code.put_with_extra(out, symbol, bits, extra);
        }
    }
    literal_code.put(out, END);
}

/// Code lengths with their repetitions: symbol, number of extra bits, and those.
fn runs(lengths: &[u8]) -> Vec<(usize, u32, u32)> {
    let mut out = Vec::new();
    for run in lengths.chunk_by(|a, b| a == b) {
        let (value, mut left) = (run[0], run.len());
        if value != 0 {
            out.push((usize::from(value), 0, 0));
            left -= 1;
        }
        while left >= 3 {
            let (symbol, extra, least, most) = match (value, left) {
                (0, 11..) => (18, 7, 11, 138),
                (0, _) => (17, 3, 3, 10),
                _ => (16, 2, 3, 6),
            };
            let taken = left.min(most);
            out.push((symbol, extra, (taken - least) as u32));
            left -= taken;
        }
        out.extend((0..left).map(|_| (usize::from(value), 0, 0)));
    }
    out
}

struct Code {
    lengths: Vec<u8>,
    /// With the first bit lowest, as they are written.
    codes: Vec<u16>,
}

impl Code {
    /// The Huffman code for symbols that occur `counts` times, with at most `longest` bits.
    fn new(counts: &[u32], longest: usize) -> Self {
        let mut symbols: Vec<(u32, usize)> = counts.iter().enumerate().filter(|&(_, &n)| n > 0).map(|(s, &n)| (n, s)).collect();
        // Some readers refuse a code with fewer than two symbols.
        for symbol in 0..2 {
            if symbols.len() < 2 && counts[symbol] == 0 {
                symbols.push((0, symbol));
            }
        }
        symbols.sort_unstable();

        // How many codes have each length, longest first from the rarest symbol.
        let mut sizes = vec![0usize; longest + 1];
        depths(&symbols).into_iter().for_each(|depth| sizes[depth.min(longest)] += 1);
        let mut space: usize = sizes.iter().enumerate().skip(1).map(|(bits, n)| n << (longest - bits)).sum();
        while space > 1 << longest {
            // Too many codes were cut short: one shorter code makes room for one of them.
            sizes[longest] -= 1;
            let bits = (1..longest).rev().find(|&bits| sizes[bits] > 0).expect("a shorter code");
            sizes[bits] -= 1;
            sizes[bits + 1] += 2;
            space -= 1;
        }

        let mut lengths = vec![0u8; counts.len()];
        let by_length = (1..=longest).rev().flat_map(|bits| std::iter::repeat_n(bits as u8, sizes[bits]));
        symbols.iter().zip(by_length).for_each(|(&(_, symbol), bits)| lengths[symbol] = bits);

        let mut next = vec![0u32; longest + 2];
        (1..=longest).for_each(|bits| next[bits + 1] = (next[bits] + sizes[bits] as u32) << 1);
        let codes = lengths.iter().map(|&bits| {
            if bits == 0 {
                return 0;
            }
            let code = &mut next[usize::from(bits)];
            *code += 1;
            ((*code - 1) as u16).reverse_bits() >> (16 - bits)
        });
        Self { codes: codes.collect(), lengths }
    }

    fn size(&self, counts: &[u32]) -> u64 {
        self.lengths.iter().zip(counts).map(|(&bits, &n)| u64::from(bits) * u64::from(n)).sum()
    }

    #[inline(always)]
    fn put(&self, out: &mut BitWriter, symbol: usize) {
        out.put(u32::from(self.codes[symbol]), u32::from(self.lengths[symbol]));
    }

    #[inline(always)]
    fn put_with_extra(&self, out: &mut BitWriter, symbol: usize, extra_bits: u32, extra_len: u32) {
        let len = u32::from(self.lengths[symbol]);
        out.put(u32::from(self.codes[symbol]) | (extra_bits << len), len + extra_len);
    }
}

/// How deep each of the `symbols`, which are sorted by how often they occur, lies in a Huffman tree.
fn depths(symbols: &[(u32, usize)]) -> Vec<usize> {
    let count = symbols.len();
    let mut weights: Vec<u64> = symbols.iter().map(|&(n, _)| u64::from(n)).collect();
    let mut parents = vec![0; 2 * count - 1];
    // Joined nodes come in the order of their weights, so the lightest is first among the symbols or among those.
    let (mut leaf, mut joined) = (0, count);
    for node in count..2 * count - 1 {
        let mut weight = 0;
        for _ in 0..2 {
            let lightest = if leaf < count && (joined >= node || weights[leaf] <= weights[joined]) { &mut leaf } else { &mut joined };
            weight += weights[*lightest];
            parents[*lightest] = node;
            *lightest += 1;
        }
        weights.push(weight);
    }
    let mut depths = vec![0; 2 * count - 1];
    (0..2 * count - 2).rev().for_each(|node| depths[node] = depths[parents[node]] + 1);
    depths.truncate(count);
    depths
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_io::zlib_decode;

    fn noise(len: usize, of: u32) -> Vec<u8> {
        let mut seed = 7u32;
        let next = |_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 16) % of) as u8
        };
        (0..len).map(next).collect()
    }

    /// Few symbols are very common and the others rare, so that some codes would need more than 15 bits.
    fn steep() -> Vec<u8> {
        (0..26u32).flat_map(|i| std::iter::repeat_n(i as u8 * 9, 1 << (i * 2 / 3))).collect()
    }

    #[test]
    fn everything_comes_back() {
        let ramp: Vec<u8> = (0..3 * PIECE + 77).map(|i| (i / 500) as u8).collect();
        for raw in [Vec::new(), vec![5], vec![0; PIECE + 1], noise(PIECE * 2, 256), noise(PIECE + 9, 3), noise(300, 40), steep(), ramp] {
            let packed = zlib_encode(&raw);
            assert!(zlib_decode(&packed).unwrap() == raw, "{} bytes", raw.len());
            assert!(packed.len() <= raw.len() + raw.len() / 1000 + 32, "{} bytes became {}", raw.len(), packed.len());
        }
        assert!(zlib_encode(&vec![9; 1 << 20]).len() < 3000);
    }

    #[test]
    fn codes_are_never_too_long() {
        // Fibonacci numbers make the deepest tree.
        let mut counts = vec![1u32, 1];
        (2..30).for_each(|i| counts.push(counts[i - 1] + counts[i - 2]));
        for longest in [5, 7, 15] {
            let code = Code::new(&counts, longest);
            let space: usize = code.lengths.iter().map(|&bits| 1 << (longest - usize::from(bits))).sum();
            assert!(code.lengths.iter().all(|&bits| (1..=longest).contains(&usize::from(bits))));
            assert_eq!(space, 1 << longest);
        }
    }

    #[test]
    fn parallel_adler32_combine_matches_sequential() {
        for raw in [Vec::new(), vec![42], noise(1234, 256), noise(PIECE + 17, 256), noise(PIECE * 3 + 5553, 256)] {
            let expected = adler32(&raw);
            let mut combined = 1u32;
            for chunk in raw.chunks(PIECE) {
                combined = adler32_combine(combined, adler32(chunk), chunk.len());
            }
            assert_eq!(combined, expected, "mismatch for len {}", raw.len());
            let encoded = zlib_encode(&raw);
            let trailer = u32::from_be_bytes(encoded[encoded.len() - 4..].try_into().unwrap());
            assert_eq!(trailer, expected, "zlib trailer mismatch for len {}", raw.len());
        }
    }
}
