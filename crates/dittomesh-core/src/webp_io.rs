//! Zero-Dependency RFC 9649 WebP Lossless (VP8L) Decoder (`webp_io.rs`).
//! - **Decoder**: Supports plain `VP8L` and extended `VP8X` containers, all 4 VP8L transforms
//!   (Predictor 0..=13, Cross-Color, Subtract-Green, Color-Indexing w/ 1/2/4-bit pixel packing),
//!   color cache, meta-Huffman entropy images, canonical Huffman prefix codes, and 2D plane-code LZ77.
//! - **Encoder**: in `webp_encode.rs`.

use crate::material_graph::{Tex2D, srgb8_to_linear_lut, u8_to_linear_lut};

pub(crate) const DISTANCE_MAP: [(i32, i32); 120] = [
    (0, 1), (1, 0), (1, 1), (-1, 1), (0, 2), (2, 0), (1, 2), (-1, 2),
    (2, 1), (-2, 1), (2, 2), (-2, 2), (0, 3), (3, 0), (1, 3), (-1, 3),
    (3, 1), (-3, 1), (2, 3), (-2, 3), (3, 2), (-3, 2), (0, 4), (4, 0),
    (1, 4), (-1, 4), (4, 1), (-4, 1), (3, 3), (-3, 3), (2, 4), (-2, 4),
    (4, 2), (-4, 2), (0, 5), (3, 4), (-3, 4), (4, 3), (-4, 3), (5, 0),
    (1, 5), (-1, 5), (5, 1), (-5, 1), (2, 5), (-2, 5), (5, 2), (-5, 2),
    (4, 4), (-4, 4), (3, 5), (-3, 5), (5, 3), (-5, 3), (0, 6), (6, 0),
    (1, 6), (-1, 6), (6, 1), (-6, 1), (2, 6), (-2, 6), (6, 2), (-6, 2),
    (4, 5), (-4, 5), (5, 4), (-5, 4), (3, 6), (-3, 6), (6, 3), (-6, 3),
    (0, 7), (7, 0), (1, 7), (-1, 7), (5, 5), (-5, 5), (7, 1), (-7, 1),
    (4, 6), (-4, 6), (6, 4), (-6, 4), (2, 7), (-2, 7), (7, 2), (-7, 2),
    (3, 7), (-3, 7), (7, 3), (-7, 3), (5, 6), (-5, 6), (6, 5), (-6, 5),
    (8, 0), (4, 7), (-4, 7), (7, 4), (-7, 4), (8, 1), (8, 2), (6, 6),
    (-6, 6), (8, 3), (5, 7), (-5, 7), (7, 5), (-7, 5), (8, 4), (6, 7),
    (-6, 7), (7, 6), (-7, 6), (8, 5), (7, 7), (-7, 7), (8, 6), (8, 7),
];

pub(crate) const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Returns true if `bytes` begins with a WebP RIFF signature (`RIFF....WEBP`).
pub fn is_webp(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP"
}

// ============================================================================
// LSB-First Bit Reader & Canonical Huffman Prefix Tree
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    #[inline]
    fn fill(&mut self) {
        if self.bits <= 56 && self.pos + 8 <= self.data.len() {
            let word = u64::from_le_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
            let free_bytes = (64 - self.bits) >> 3;
            if free_bytes == 8 {
                self.buf = word;
                self.pos += 8;
                self.bits = 64;
            } else {
                let mask = (1u64 << (free_bytes * 8)) - 1;
                self.buf |= (word & mask) << self.bits;
                self.pos += free_bytes as usize;
                self.bits += free_bytes * 8;
            }
            return;
        }
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.fill();
            if self.bits < n {
                return Err("truncated VP8L bitstream".into());
            }
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }
}

#[inline]
pub(crate) fn bit_reverse(v: u32, len: u32) -> u32 {
    if len == 0 { 0 } else { v.reverse_bits() >> (32 - len) }
}

const ROOT_BITS: u32 = 9;
const SUBTABLE_FLAG: u32 = 0x8000_0000;

struct PrefixTree {
    single_symbol: Option<u16>,
    max_bits: u32,
    root_mask: u64,
    /// Two-level lookup table: root `[0 .. 1<<root_bits)` followed by compact secondary subtables.
    /// Leaf entry: `(sym << 8) | len`. Subtable link: `SUBTABLE_FLAG | (sub_offset << 8) | sub_bits`.
    table: Vec<u32>,
}

impl PrefixTree {
    fn single(sym: u16) -> Self {
        Self { single_symbol: Some(sym), max_bits: 0, root_mask: 0, table: Vec::new() }
    }

    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u32; 16];
        let mut max_bits = 0u32;
        let mut non_zero = 0usize;
        let mut last_sym = 0u16;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 15 {
                return Err("VP8L Huffman code length > 15".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
                max_bits = max_bits.max(len as u32);
                non_zero += 1;
                last_sym = sym as u16;
            }
        }
        if non_zero == 0 {
            return Ok(Self::single(0));
        }
        if non_zero == 1 {
            return Ok(Self::single(last_sym));
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for b in 1..=15 {
            code = (code + counts[b - 1]) << 1;
            next_code[b] = code;
        }
        let root_bits = max_bits.min(ROOT_BITS);
        let root_len = 1usize << root_bits;
        let root_mask = (root_len - 1) as u64;
        let mut table = vec![0u32; root_len];
        let mut long_syms: Vec<(u16, u32, u32)> = Vec::new();
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as u32;
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let rev = bit_reverse(c, l) as usize;
            if l <= root_bits {
                let step = 1usize << l;
                let entry = ((sym as u32) << 8) | l;
                let mut idx = rev;
                while idx < root_len {
                    table[idx] = entry;
                    idx += step;
                }
            } else {
                long_syms.push((sym as u16, l, rev as u32));
            }
        }
        if !long_syms.is_empty() {
            let mut max_extra = [0u32; 1 << ROOT_BITS];
            for &(_, l, rev) in &long_syms {
                let prefix = (rev as usize) & (root_len - 1);
                let extra = l - ROOT_BITS;
                if extra > max_extra[prefix] {
                    max_extra[prefix] = extra;
                }
            }
            for prefix in 0..root_len {
                let sub_bits = max_extra[prefix];
                if sub_bits > 0 {
                    let sub_off = table.len();
                    table[prefix] = SUBTABLE_FLAG | ((sub_off as u32) << 8) | sub_bits;
                    table.resize(sub_off + (1usize << sub_bits), 0);
                }
            }
            for &(sym, l, rev) in &long_syms {
                let prefix = (rev as usize) & (root_len - 1);
                let link = table[prefix];
                let sub_bits = link & 0xFF;
                let sub_off = ((link & !SUBTABLE_FLAG) >> 8) as usize;
                let sub_len = l - ROOT_BITS;
                let suffix = (rev as usize) >> ROOT_BITS;
                let step = 1usize << sub_len;
                let sub_size = 1usize << sub_bits;
                let entry = ((sym as u32) << 8) | sub_len;
                let mut idx = suffix;
                while idx < sub_size {
                    table[sub_off + idx] = entry;
                    idx += step;
                }
            }
        }
        Ok(Self { single_symbol: None, max_bits, root_mask, table })
    }

    /// Single-level fast decode when `self.max_bits <= ROOT_BITS` and caller ensured `br.bits >= self.max_bits`.
    #[inline(always)]
    fn decode_root_fast(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if let Some(s) = self.single_symbol {
            return Ok(s);
        }
        let entry = self.table[(br.buf & self.root_mask) as usize];
        let len = entry & 0xFF;
        if len == 0 {
            return Err("invalid VP8L Huffman symbol".into());
        }
        br.buf >>= len;
        br.bits -= len;
        Ok((entry >> 8) as u16)
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if let Some(s) = self.single_symbol {
            return Ok(s);
        }
        if br.bits < self.max_bits {
            br.fill();
        }
        let entry = self.table[(br.buf & self.root_mask) as usize];
        if entry & SUBTABLE_FLAG == 0 {
            let len = entry & 0xFF;
            if len == 0 {
                return Err("invalid VP8L Huffman symbol".into());
            }
            if br.bits < len {
                return Err("truncated VP8L bitstream".into());
            }
            br.buf >>= len;
            br.bits -= len;
            return Ok((entry >> 8) as u16);
        }
        let sub_bits = entry & 0xFF;
        let sub_off = ((entry & !SUBTABLE_FLAG) >> 8) as usize;
        if br.bits < ROOT_BITS {
            return Err("truncated VP8L bitstream".into());
        }
        let sub_idx = ((br.buf >> ROOT_BITS) & ((1u64 << sub_bits) - 1)) as usize;
        let sub_entry = self.table[sub_off + sub_idx];
        let sub_len = sub_entry & 0xFF;
        if sub_len == 0 {
            return Err("invalid VP8L Huffman symbol".into());
        }
        let total_len = ROOT_BITS + sub_len;
        if br.bits < total_len {
            return Err("truncated VP8L bitstream".into());
        }
        br.buf >>= total_len;
        br.bits -= total_len;
        Ok((sub_entry >> 8) as u16)
    }
}

fn read_prefix_tree(br: &mut BitReader<'_>, alphabet_size: usize) -> Result<PrefixTree, String> {
    let is_simple = br.read_bits(1)?;
    if is_simple == 1 {
        let num_symbols = br.read_bits(1)? + 1;
        let is_first_8bits = br.read_bits(1)?;
        let sym0 = br.read_bits(if is_first_8bits == 1 { 8 } else { 1 })? as usize;
        if sym0 >= alphabet_size {
            return Err("VP8L simple symbol out of range".into());
        }
        if num_symbols == 1 {
            return Ok(PrefixTree::single(sym0 as u16));
        }
        let sym1 = br.read_bits(8)? as usize;
        if sym1 >= alphabet_size {
            return Err("VP8L simple symbol1 out of range".into());
        }
        // RFC 9649 simple 2-symbol code explicitly assigns code 0 to sym0 and code 1 to sym1.
        let table = vec![((sym0 as u32) << 8) | 1, ((sym1 as u32) << 8) | 1];
        return Ok(PrefixTree { single_symbol: None, max_bits: 1, root_mask: 1, table });
    }

    let num_cl = (br.read_bits(4)? + 4) as usize;
    let mut cl_lengths = [0u8; 19];
    for i in 0..num_cl.min(19) {
        cl_lengths[CODE_LENGTH_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_tree = PrefixTree::from_lengths(&cl_lengths)?;

    let use_max_sym = br.read_bits(1)?;
    let mut max_symbol = if use_max_sym == 1 {
        let length_nbits = 2 + 2 * br.read_bits(3)?;
        let ms = 2 + br.read_bits(length_nbits)? as usize;
        if ms > alphabet_size {
            return Err("VP8L max_symbol exceeds alphabet".into());
        }
        ms
    } else {
        alphabet_size
    };

    let mut lengths = vec![0u8; alphabet_size];
    let mut sym = 0usize;
    let mut prev_len = 8u8;
    while sym < alphabet_size && max_symbol > 0 {
        let code_len = cl_tree.decode(br)? as u8;
        max_symbol -= 1;
        if code_len < 16 {
            lengths[sym] = code_len;
            sym += 1;
            if code_len != 0 {
                prev_len = code_len;
            }
        } else {
            let (repeat, val) = match code_len {
                16 => (3 + br.read_bits(2)? as usize, prev_len),
                17 => (3 + br.read_bits(3)? as usize, 0u8),
                18 => (11 + br.read_bits(7)? as usize, 0u8),
                _ => return Err("invalid VP8L RLE code length".into()),
            };
            if sym + repeat > alphabet_size {
                return Err("VP8L code length repeat overflow".into());
            }
            for _ in 0..repeat {
                lengths[sym] = val;
                sym += 1;
            }
        }
    }
    PrefixTree::from_lengths(&lengths)
}

#[inline]
fn decode_prefix_val(br: &mut BitReader<'_>, sym: u32) -> Result<usize, String> {
    if sym < 4 {
        return Ok(sym as usize + 1);
    }
    let extra = (sym - 2) >> 1;
    let offset = (2 + (sym & 1)) << extra;
    let bits = br.read_bits(extra)?;
    Ok((offset + bits + 1) as usize)
}

struct HuffmanGroup {
    green: PrefixTree,
    red: PrefixTree,
    blue: PrefixTree,
    alpha: PrefixTree,
    dist: PrefixTree,
    fast_rgba: bool,
}

fn read_huffman_group(br: &mut BitReader<'_>, cache_size: usize) -> Result<HuffmanGroup, String> {
    let green = read_prefix_tree(br, 256 + 24 + cache_size)?;
    let red = read_prefix_tree(br, 256)?;
    let blue = read_prefix_tree(br, 256)?;
    let alpha = read_prefix_tree(br, 256)?;
    let dist = read_prefix_tree(br, 40)?;
    let fast_rgba = green.max_bits <= ROOT_BITS
        && red.max_bits <= ROOT_BITS
        && blue.max_bits <= ROOT_BITS
        && alpha.max_bits <= ROOT_BITS;
    Ok(HuffmanGroup { green, red, blue, alpha, dist, fast_rgba })
}

fn decode_vp8l_image_data(
    br: &mut BitReader<'_>,
    width: usize,
    height: usize,
    is_top_level: bool,
) -> Result<Vec<u32>, String> {
    let use_cache = br.read_bits(1)?;
    let (cache_bits, cache_size) = if use_cache == 1 {
        let cb = br.read_bits(4)?;
        if cb == 0 || cb > 11 {
            return Err(format!("invalid VP8L color_cache_bits {cb}"));
        }
        (cb, 1usize << cb)
    } else {
        (0u32, 0usize)
    };
    let mut color_cache = vec![0u32; cache_size];

    let mut huff_bits = 0u32;
    let mut huff_xsize = 0usize;
    let mut huff_image: Vec<u32> = Vec::new();
    let mut num_groups = 1usize;

    if is_top_level && br.read_bits(1)? == 1 {
        huff_bits = br.read_bits(3)? + 2;
        huff_xsize = (width + (1 << huff_bits) - 1) >> huff_bits;
        let huff_ysize = (height + (1 << huff_bits) - 1) >> huff_bits;
        huff_image = decode_vp8l_image_data(br, huff_xsize, huff_ysize, false)?;
        let mut max_g = 0usize;
        for &px in &huff_image {
            let gid = ((px >> 8) & 0xFFFF) as usize;
            max_g = max_g.max(gid);
        }
        num_groups = max_g + 1;
    }

    let mut groups = Vec::with_capacity(num_groups);
    for _ in 0..num_groups {
        groups.push(read_huffman_group(br, cache_size)?);
    }

    let total = width.checked_mul(height).ok_or("VP8L dimensions overflow")?;
    let mut out = vec![0u32; total];
    let mut idx = 0usize;
    let cache_shift = 32u32.saturating_sub(cache_bits);
    let single_group = huff_image.is_empty();
    let max_group = groups.len() - 1;
    let group_ids: Vec<u16> = if single_group {
        Vec::new()
    } else {
        huff_image
            .iter()
            .map(|&px| (((px >> 8) & 0xFFFF) as usize).min(max_group) as u16)
            .collect()
    };
    let tile_mask = if single_group { 0 } else { (1usize << huff_bits) - 1 };
    let mut g = &groups[0];
    let mut next_switch = if single_group { total } else { 0 };

    while idx < total {
        if idx >= next_switch {
            let y = idx / width;
            let x = idx - y * width;
            let mi = (y >> huff_bits) * huff_xsize + (x >> huff_bits);
            g = &groups[group_ids[mi] as usize];
            let tile_end_x = ((x | tile_mask) + 1).min(width);
            next_switch = idx + (tile_end_x - x);
        }

        if g.fast_rgba && (br.bits >= 36 || br.pos + 8 <= br.data.len()) {
            if br.bits < 36 {
                br.fill();
            }
            let sym = g.green.decode_root_fast(br)? as u32;
            if sym < 256 {
                let r = g.red.decode_root_fast(br)? as u32;
                let b = g.blue.decode_root_fast(br)? as u32;
                let a = g.alpha.decode_root_fast(br)? as u32;
                let argb = (a << 24) | (r << 16) | (sym << 8) | b;
                out[idx] = argb;
                if cache_size > 0 {
                    let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                    color_cache[key] = argb;
                }
                idx += 1;
                continue;
            }
            if sym >= 256 + 24 {
                let ci = (sym - 280) as usize;
                if ci >= color_cache.len() {
                    return Err("VP8L color cache index out of bounds".into());
                }
                out[idx] = color_cache[ci];
                idx += 1;
                continue;
            }
            let len = decode_prefix_val(br, sym - 256)?;
            let dist_sym = g.dist.decode(br)? as u32;
            let dist_code = decode_prefix_val(br, dist_sym)?;
            let dist = if dist_code > 120 {
                dist_code - 120
            } else {
                let (xi, yi) = DISTANCE_MAP[dist_code - 1];
                (xi + yi * (width as i32)).max(1) as usize
            };
            if dist == 0 || dist > idx || idx + len > total {
                return Err("VP8L LZ77 back-reference out of bounds".into());
            }
            if dist == 1 {
                let argb = out[idx - 1];
                out[idx..idx + len].fill(argb);
                if cache_size > 0 {
                    let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                    color_cache[key] = argb;
                }
                idx += len;
            } else if dist >= len {
                out.copy_within(idx - dist..idx - dist + len, idx);
                if cache_size > 0 {
                    for &argb in &out[idx..idx + len] {
                        let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                        color_cache[key] = argb;
                    }
                }
                idx += len;
            } else if cache_size == 0 {
                let mut copied = 0usize;
                while copied < len {
                    let chunk = (len - copied).min(dist);
                    out.copy_within(idx - dist..idx - dist + chunk, idx);
                    idx += chunk;
                    copied += chunk;
                }
            } else {
                for _ in 0..len {
                    let argb = out[idx - dist];
                    out[idx] = argb;
                    let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                    color_cache[key] = argb;
                    idx += 1;
                }
            }
            continue;
        }

        let sym = g.green.decode(br)? as u32;
        if sym < 256 {
            let r = g.red.decode(br)? as u32;
            let b = g.blue.decode(br)? as u32;
            let a = g.alpha.decode(br)? as u32;
            let argb = (a << 24) | (r << 16) | (sym << 8) | b;
            out[idx] = argb;
            if cache_size > 0 {
                let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                color_cache[key] = argb;
            }
            idx += 1;
        } else if sym < 256 + 24 {
            let len = decode_prefix_val(br, sym - 256)?;
            let dist_sym = g.dist.decode(br)? as u32;
            let dist_code = decode_prefix_val(br, dist_sym)?;
            let dist = if dist_code > 120 {
                dist_code - 120
            } else {
                let (xi, yi) = DISTANCE_MAP[dist_code - 1];
                let d = xi + yi * (width as i32);
                d.max(1) as usize
            };
            if dist == 0 || dist > idx || idx + len > total {
                return Err("VP8L LZ77 back-reference out of bounds".into());
            }
            if dist == 1 {
                let argb = out[idx - 1];
                out[idx..idx + len].fill(argb);
                if cache_size > 0 {
                    let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                    color_cache[key] = argb;
                }
                idx += len;
            } else if dist >= len {
                out.copy_within(idx - dist..idx - dist + len, idx);
                if cache_size > 0 {
                    for &argb in &out[idx..idx + len] {
                        let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                        color_cache[key] = argb;
                    }
                }
                idx += len;
            } else if cache_size == 0 {
                let mut copied = 0usize;
                while copied < len {
                    let chunk = (len - copied).min(dist);
                    out.copy_within(idx - dist..idx - dist + chunk, idx);
                    idx += chunk;
                    copied += chunk;
                }
            } else {
                for _ in 0..len {
                    let argb = out[idx - dist];
                    out[idx] = argb;
                    let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                    color_cache[key] = argb;
                    idx += 1;
                }
            }
        } else {
            let ci = (sym - 280) as usize;
            if ci >= color_cache.len() {
                return Err("VP8L color cache index out of bounds".into());
            }
            let argb = color_cache[ci];
            out[idx] = argb;
            idx += 1;
        }
    }
    Ok(out)
}

enum Vp8lTransform {
    Predictor { bits: u32, xsize: usize, modes: Vec<u32> },
    CrossColor { bits: u32, xsize: usize, data: Vec<u32> },
    SubtractGreen,
    ColorIndexing { width_bits: u32, orig_width: usize, palette: Vec<u32> },
}

#[inline(always)]
fn add_pixels(a: u32, b: u32) -> u32 {
    let rb = (a & 0x00FF_00FF).wrapping_add(b & 0x00FF_00FF) & 0x00FF_00FF;
    let ag = (a & 0xFF00_FF00).wrapping_add(b & 0xFF00_FF00) & 0xFF00_FF00;
    ag | rb
}

#[inline(always)]
fn predict_mode<const MODE: u32>(l: u32, t: u32, tl: u32, tr: u32) -> u32 {
    match MODE {
        0 => 0xFF00_0000,
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => avg2(avg2(l, tr), t),
        6 => avg2(l, tl),
        7 => avg2(l, t),
        8 => avg2(tl, t),
        9 => avg2(t, tr),
        10 => avg2(avg2(l, tl), avg2(t, tr)),
        11 => select_predictor(l, t, tl),
        12 => clamp_add_sub_full(l, t, tl),
        13 => clamp_add_sub_half(avg2(l, t), tl),
        _ => 0xFF00_0000,
    }
}

#[inline(always)]
fn undo_predictor_span<const MODE: u32>(
    cur: &mut [u32],
    prev: &[u32],
    x_start: usize,
    x_end: usize,
    w: usize,
) {
    let row0 = cur[0];
    let mut l = cur[x_start - 1];
    let body_end = x_end.min(w.saturating_sub(1));
    for x in x_start..body_end {
        let t = prev[x];
        let tl = prev[x - 1];
        let tr = prev[x + 1];
        l = add_pixels(cur[x], predict_mode::<MODE>(l, t, tl, tr));
        cur[x] = l;
    }
    if x_end == w && body_end >= x_start && body_end < w {
        let x = w - 1;
        let t = prev[x];
        let tl = prev[x - 1];
        l = add_pixels(cur[x], predict_mode::<MODE>(l, t, tl, row0));
        cur[x] = l;
    }
}

#[inline]
pub(crate) fn avg2(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1).wrapping_add(a & b)
}

#[inline]
fn clamp_u8(v: i32) -> u32 {
    v.clamp(0, 255) as u32
}

#[inline]
pub(crate) fn clamp_add_sub_full(a: u32, b: u32, c: u32) -> u32 {
    let mut out = 0u32;
    for shift in [0u32, 8, 16, 24] {
        let va = ((a >> shift) & 0xFF) as i32;
        let vb = ((b >> shift) & 0xFF) as i32;
        let vc = ((c >> shift) & 0xFF) as i32;
        out |= clamp_u8(va + vb - vc) << shift;
    }
    out
}

#[inline]
pub(crate) fn clamp_add_sub_half(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for shift in [0u32, 8, 16, 24] {
        let va = ((a >> shift) & 0xFF) as i32;
        let vb = ((b >> shift) & 0xFF) as i32;
        out |= clamp_u8(va + (va - vb) / 2) << shift;
    }
    out
}

#[inline]
pub(crate) fn select_predictor(l: u32, t: u32, tl: u32) -> u32 {
    let mut pa = 0i32;
    let mut pb = 0i32;
    for shift in [0u32, 8, 16, 24] {
        let vl = ((l >> shift) & 0xFF) as i32;
        let vt = ((t >> shift) & 0xFF) as i32;
        let vtl = ((tl >> shift) & 0xFF) as i32;
        pa += (vt - vtl).abs();
        pb += (vl - vtl).abs();
    }
    if pa < pb { l } else { t }
}

/// Decodes a WebP Lossless (`VP8L` or `VP8X` containing `VP8L`) image into `Tex2D`.
pub fn decode_webp(bytes: &[u8], decode_srgb: bool) -> Result<Tex2D, String> {
    if !is_webp(bytes) {
        return Err("not a WebP RIFF file".into());
    }
    let mut pos = 12usize;
    let mut vp8l: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let fourcc = &bytes[pos..pos + 4];
        let clen = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos.checked_add(clen).is_none_or(|e| e > bytes.len()) {
            return Err("truncated WebP chunk".into());
        }
        if fourcc == b"VP8L" {
            vp8l = Some(&bytes[pos..pos + clen]);
            break;
        }
        if fourcc == b"VP8 " {
            return Err("lossy VP8 WebP chunk not yet supported in pure-Rust decoder (use VP8L lossless WebP)".into());
        }
        pos += clen + (clen & 1);
    }
    let payload = vp8l.ok_or("missing VP8L chunk in WebP")?;
    if payload.len() < 5 || payload[0] != 0x2F {
        return Err("invalid VP8L signature".into());
    }
    let mut br = BitReader::new(&payload[1..]);
    let orig_width = br.read_bits(14)? as usize + 1;
    let height = br.read_bits(14)? as usize + 1;
    let _alpha_used = br.read_bits(1)?;
    let version = br.read_bits(3)?;
    if version != 0 {
        return Err(format!("unsupported VP8L version {version}"));
    }
    if orig_width > 16384 || height > 16384 {
        return Err("WebP dimensions exceed 16384".into());
    }

    let mut cur_width = orig_width;
    let mut transforms: Vec<Vp8lTransform> = Vec::new();
    while br.read_bits(1)? == 1 {
        let kind = br.read_bits(2)?;
        match kind {
            0 => {
                let bits = br.read_bits(3)? + 2;
                let xs = (cur_width + (1 << bits) - 1) >> bits;
                let ys = (height + (1 << bits) - 1) >> bits;
                let modes = decode_vp8l_image_data(&mut br, xs, ys, false)?;
                transforms.push(Vp8lTransform::Predictor { bits, xsize: xs, modes });
            }
            1 => {
                let bits = br.read_bits(3)? + 2;
                let xs = (cur_width + (1 << bits) - 1) >> bits;
                let ys = (height + (1 << bits) - 1) >> bits;
                let data = decode_vp8l_image_data(&mut br, xs, ys, false)?;
                transforms.push(Vp8lTransform::CrossColor { bits, xsize: xs, data });
            }
            2 => {
                transforms.push(Vp8lTransform::SubtractGreen);
            }
            3 => {
                let table_size = br.read_bits(8)? as usize + 1;
                let mut palette = decode_vp8l_image_data(&mut br, table_size, 1, false)?;
                for i in 1..palette.len() {
                    palette[i] = add_pixels(palette[i], palette[i - 1]);
                }
                let width_bits = if table_size <= 2 {
                    3
                } else if table_size <= 4 {
                    2
                } else if table_size <= 16 {
                    1
                } else {
                    0
                };
                let saved_w = cur_width;
                cur_width = (cur_width + (1 << width_bits) - 1) >> width_bits;
                transforms.push(Vp8lTransform::ColorIndexing {
                    width_bits,
                    orig_width: saved_w,
                    palette,
                });
            }
            _ => unreachable!(),
        }
    }

    let mut pixels = decode_vp8l_image_data(&mut br, cur_width, height, true)?;

    // Inverse transforms in reverse order!
    let mut w = cur_width;
    for tr in transforms.into_iter().rev() {
        match tr {
            Vp8lTransform::SubtractGreen => {
                let n = pixels.len();
                let px_p = pixels.as_mut_ptr() as usize;
                crate::pool::parallel_for(n, 8192, |s, e| unsafe {
                    let dst = px_p as *mut u32;
                    for i in s..e {
                        let p = *dst.add(i);
                        let g = (p >> 8) & 0xFF;
                        let rb = (p & 0x00FF_00FF).wrapping_add((g << 16) | g) & 0x00FF_00FF;
                        *dst.add(i) = (p & 0xFF00_FF00) | rb;
                    }
                });
            }
            Vp8lTransform::CrossColor { bits, xsize, data } => {
                let px_p = pixels.as_mut_ptr() as usize;
                let data_ref = &data;
                crate::pool::parallel_for(height, 16, |y_beg, y_end| unsafe {
                    let dst = px_p as *mut u32;
                    for y in y_beg..y_end {
                        let trow = (y >> bits) * xsize;
                        let prow = y * w;
                        for tx in 0..xsize {
                            let x_start = tx << bits;
                            let x_end = ((tx + 1) << bits).min(w);
                            let c = data_ref[trow + tx];
                            let g2r = (c & 0xFF) as u8 as i8 as i32;
                            let g2b = ((c >> 8) & 0xFF) as u8 as i8 as i32;
                            let r2b = ((c >> 16) & 0xFF) as u8 as i8 as i32;
                            for x in x_start..x_end {
                                let v = *dst.add(prow + x);
                                let a = v & 0xFF00_0000;
                                let g_u = (v >> 8) & 0xFF;
                                let g = g_u as u8 as i8 as i32;
                                let r_raw = ((v >> 16) & 0xFF) as i32;
                                let b_raw = (v & 0xFF) as i32;
                                let r = (r_raw + ((g2r * g) >> 5)) as u32 & 0xFF;
                                let r_s = r as u8 as i8 as i32;
                                let b = (b_raw + ((g2b * g) >> 5) + ((r2b * r_s) >> 5)) as u32 & 0xFF;
                                *dst.add(prow + x) = a | (r << 16) | (g_u << 8) | b;
                            }
                        }
                    }
                });
            }
            Vp8lTransform::Predictor { bits, xsize, modes } => {
                if !pixels.is_empty() {
                    pixels[0] = add_pixels(pixels[0], 0xFF00_0000);
                }
                for x in 1..w {
                    pixels[x] = add_pixels(pixels[x], pixels[x - 1]);
                }
                for y in 1..height {
                    let (prev_rows, cur_rows) = pixels.split_at_mut(y * w);
                    let prev = &prev_rows[(y - 1) * w..];
                    let cur = &mut cur_rows[..w];
                    cur[0] = add_pixels(cur[0], prev[0]);
                    let mrow = (y >> bits) * xsize;
                    for tx in 0..xsize {
                        let x_start = (tx << bits).max(1);
                        let x_end = ((tx + 1) << bits).min(w);
                        if x_start >= x_end {
                            continue;
                        }
                        match (modes[mrow + tx] >> 8) & 0xFF {
                            0 => undo_predictor_span::<0>(cur, prev, x_start, x_end, w),
                            1 => undo_predictor_span::<1>(cur, prev, x_start, x_end, w),
                            2 => undo_predictor_span::<2>(cur, prev, x_start, x_end, w),
                            3 => undo_predictor_span::<3>(cur, prev, x_start, x_end, w),
                            4 => undo_predictor_span::<4>(cur, prev, x_start, x_end, w),
                            5 => undo_predictor_span::<5>(cur, prev, x_start, x_end, w),
                            6 => undo_predictor_span::<6>(cur, prev, x_start, x_end, w),
                            7 => undo_predictor_span::<7>(cur, prev, x_start, x_end, w),
                            8 => undo_predictor_span::<8>(cur, prev, x_start, x_end, w),
                            9 => undo_predictor_span::<9>(cur, prev, x_start, x_end, w),
                            10 => undo_predictor_span::<10>(cur, prev, x_start, x_end, w),
                            11 => undo_predictor_span::<11>(cur, prev, x_start, x_end, w),
                            12 => undo_predictor_span::<12>(cur, prev, x_start, x_end, w),
                            13 => undo_predictor_span::<13>(cur, prev, x_start, x_end, w),
                            _ => undo_predictor_span::<0>(cur, prev, x_start, x_end, w),
                        }
                    }
                }
            }
            Vp8lTransform::ColorIndexing { width_bits, orig_width: ow, palette } => {
                let total_out = ow * height;
                let mut unpacked: Vec<u32> = Vec::with_capacity(total_out);
                // SAFETY: `u32` is Copy; `parallel_for(height, ...)` below writes every pixel `0..ow * height`.
                unsafe { unpacked.set_len(total_out); }
                let ppb = 1usize << width_bits;
                let bits_per_idx = 8u32 >> width_bits;
                let mask = (1u32 << bits_per_idx) - 1;
                let mut pal_lut = [0u32; 256];
                let copy_len = palette.len().min(256);
                pal_lut[..copy_len].copy_from_slice(&palette[..copy_len]);
                let dst_p = unpacked.as_mut_ptr() as usize;
                let src_ref = &pixels;
                let pal_ref = &pal_lut;
                crate::pool::parallel_for(height, 16, |y_beg, y_end| unsafe {
                    let dst = dst_p as *mut u32;
                    if width_bits == 0 {
                        for y in y_beg..y_end {
                            let srow = &src_ref[y * w..y * w + ow];
                            let drow = dst.add(y * ow);
                            for (x, &px) in srow.iter().enumerate() {
                                *drow.add(x) = pal_ref[((px >> 8) & 0xFF) as usize];
                            }
                        }
                    } else {
                        let full_groups = ow / ppb;
                        let tail_start = full_groups * ppb;
                        for y in y_beg..y_end {
                            let srow = &src_ref[y * w..];
                            let drow = dst.add(y * ow);
                            for g in 0..full_groups {
                                let mut packed = (srow[g] >> 8) & 0xFF;
                                let base = g * ppb;
                                for k in 0..ppb {
                                    *drow.add(base + k) = pal_ref[(packed & mask) as usize];
                                    packed >>= bits_per_idx;
                                }
                            }
                            if tail_start < ow {
                                let mut packed = (srow[full_groups] >> 8) & 0xFF;
                                for x in tail_start..ow {
                                    *drow.add(x) = pal_ref[(packed & mask) as usize];
                                    packed >>= bits_per_idx;
                                }
                            }
                        }
                    }
                });
                pixels = unpacked;
                w = ow;
            }
        }
    }

    let npix = orig_width * height;
    let mut out_data: Vec<[f32; 4]> = Vec::with_capacity(npix);
    // SAFETY: `[f32; 4]` is Copy; `parallel_for(npix, ...)` writes every pixel `0..npix`.
    unsafe { out_data.set_len(npix); }
    let lin = u8_to_linear_lut();
    let dst_p = out_data.as_mut_ptr() as usize;
    let px_ref = &pixels;
    if decode_srgb {
        let srgb = srgb8_to_linear_lut();
        crate::pool::parallel_for(npix, 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for i in s..e {
                let p = px_ref[i];
                *dst.add(i) = [
                    srgb[((p >> 16) & 0xFF) as usize],
                    srgb[((p >> 8) & 0xFF) as usize],
                    srgb[(p & 0xFF) as usize],
                    lin[((p >> 24) & 0xFF) as usize],
                ];
            }
        });
    } else {
        crate::pool::parallel_for(npix, 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for i in s..e {
                let p = px_ref[i];
                *dst.add(i) = [
                    lin[((p >> 16) & 0xFF) as usize],
                    lin[((p >> 8) & 0xFF) as usize],
                    lin[(p & 0xFF) as usize],
                    lin[((p >> 24) & 0xFF) as usize],
                ];
            }
        });
    }
    Ok(Tex2D { width: orig_width as u32, height: height as u32, data: out_data })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::webp_encode::encode_webp_lossless;

    #[test]
    fn webp_vp8l_lossless_roundtrip_srgb_alpha_and_gradients() {
        let mut tex = Tex2D::new(64, 48, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..48u32 {
            for x in 0..64u32 {
                let idx = (y * 64 + x) as usize;
                let r = if x < 16 { 0.85 } else { x as f32 / 63.0 };
                let g = y as f32 / 47.0;
                let b = ((x ^ y) & 15) as f32 / 15.0;
                let a = if (x + y) % 7 == 0 { 0.5 } else { 1.0 };
                tex.data[idx] = [r, g, b, a];
            }
        }
        let encoded = encode_webp_lossless(&tex, true);
        assert!(is_webp(&encoded));
        assert_eq!(&encoded[12..16], b"VP8L");
        let decoded = decode_webp(&encoded, true).expect("decode VP8L");
        assert_eq!((decoded.width, decoded.height), (64, 48));
        for i in 0..tex.data.len() {
            for k in 0..4 {
                let diff = (tex.data[i][k] - decoded.data[i][k]).abs();
                assert!(diff < 0.012, "WebP roundtrip mismatch at pixel {i} ch {k}: {} vs {}", tex.data[i][k], decoded.data[i][k]);
            }
        }
    }

    #[test]
    fn webp_vp8l_solid_color_and_tiny_1x1_roundtrip() {
        let solid = Tex2D::new(32, 32, [0.2, 0.6, 0.9, 1.0]);
        let bytes = encode_webp_lossless(&solid, false);
        assert!(bytes.len() < 120, "Solid 32x32 WebP should LZ77-compress tightly, got {} bytes", bytes.len());
        let dec = decode_webp(&bytes, false).expect("decode solid WebP");
        assert_eq!((dec.width, dec.height), (32, 32));
        assert!((dec.data[500][1] - 0.6).abs() < 0.01);

        let one = Tex2D::new(1, 1, [0.5, 0.25, 0.75, 0.8]);
        let one_bytes = encode_webp_lossless(&one, false);
        let one_dec = decode_webp(&one_bytes, false).expect("decode 1x1 WebP");
        assert_eq!((one_dec.width, one_dec.height), (1, 1));
        assert!((one_dec.data[0][3] - 0.8).abs() < 0.01);
    }

    #[test]
    fn prefix_tree_two_level_decodes_up_to_15_bit_codes() {
        // Skewed complete canonical tree with lengths 1, 2, ..., 14, 15, 15 (Kraft sum = 1).
        let mut lengths = vec![0u8; 32];
        for i in 0..14 {
            lengths[i] = (i + 1) as u8;
        }
        lengths[14] = 15;
        lengths[15] = 15;
        let tree = PrefixTree::from_lengths(&lengths).expect("build 15-bit tree");
        assert!(tree.table.len() < 1024, "two-level table stays compact (got {})", tree.table.len());

        // Compute canonical LSB-first codes and encode every symbol twice.
        let mut counts = [0u32; 16];
        for &l in &lengths {
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for b in 1..=15 {
            code = (code + counts[b - 1]) << 1;
            next_code[b] = code;
        }
        let mut bytes: Vec<u8> = Vec::new();
        let mut buf = 0u64;
        let mut nbits = 0u32;
        let seq: Vec<u16> = (0u16..16).chain((0u16..16).rev()).collect();
        let mut sym_codes = [(0u32, 0u32); 16];
        for sym in 0..16 {
            let l = lengths[sym] as u32;
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            sym_codes[sym] = (bit_reverse(c, l), l);
        }
        for &sym in &seq {
            let (rev, l) = sym_codes[sym as usize];
            buf |= u64::from(rev) << nbits;
            nbits += l;
            while nbits >= 8 {
                bytes.push((buf & 0xFF) as u8);
                buf >>= 8;
                nbits -= 8;
            }
        }
        if nbits > 0 {
            bytes.push((buf & 0xFF) as u8);
        }
        let mut br = BitReader::new(&bytes);
        for &expected in &seq {
            let got = tree.decode(&mut br).expect("decode long symbol");
            assert_eq!(got, expected);
        }
    }
}
