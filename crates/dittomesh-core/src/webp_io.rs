//! Zero-Dependency RFC 9649 WebP Lossless (VP8L) Encoder & Decoder (`webp_io.rs`).
//! - **Decoder**: Supports plain `VP8L` and extended `VP8X` containers, all 4 VP8L transforms
//!   (Predictor 0..=13, Cross-Color, Subtract-Green, Color-Indexing w/ 1/2/4-bit pixel packing),
//!   color cache, meta-Huffman entropy images, canonical Huffman prefix codes, and 2D plane-code LZ77.
//! - **Encoder**: Emits standards-compliant RFC 9649 `VP8L` files using Subtract-Green decorrelation,
//!   fast hash-chain LZ77 backward matching, and length-limited canonical Huffman prefix codes.

use crate::material_graph::Tex2D;

const DISTANCE_MAP: [(i32, i32); 120] = [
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

const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

#[inline]
fn lin_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn srgb_u8_to_lin(b: u8) -> f32 {
    let s = b as f32 / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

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

    #[inline]
    fn peek_bits(&mut self, n: u32) -> u32 {
        if self.bits < n {
            self.fill();
        }
        (self.buf & ((1u64 << n) - 1)) as u32
    }

    #[inline]
    fn consume(&mut self, n: u32) -> Result<(), String> {
        if self.bits < n {
            self.fill();
            if self.bits < n {
                return Err("truncated VP8L bitstream".into());
            }
        }
        self.buf >>= n;
        self.bits -= n;
        Ok(())
    }
}

#[inline]
fn bit_reverse(mut v: u32, len: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..len {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

struct PrefixTree {
    single_symbol: Option<u16>,
    max_bits: u32,
    /// Packed `(sym << 8) | len` table indexed by LSB-first `max_bits` bits.
    table: Vec<u32>,
}

impl PrefixTree {
    fn single(sym: u16) -> Self {
        Self { single_symbol: Some(sym), max_bits: 0, table: Vec::new() }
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
        let table_len = 1usize << max_bits;
        let mut table = vec![0u32; table_len];
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as u32;
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let rev = bit_reverse(c, l) as usize;
            let step = 1usize << l;
            let entry = ((sym as u32) << 8) | l;
            let mut idx = rev;
            while idx < table_len {
                table[idx] = entry;
                idx += step;
            }
        }
        Ok(Self { single_symbol: None, max_bits, table })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if let Some(s) = self.single_symbol {
            return Ok(s);
        }
        let idx = br.peek_bits(self.max_bits) as usize;
        let entry = self.table[idx];
        let len = entry & 0xFF;
        if len == 0 {
            return Err("invalid VP8L Huffman symbol".into());
        }
        br.consume(len)?;
        Ok((entry >> 8) as u16)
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
        let mut lengths = vec![0u8; alphabet_size];
        lengths[sym0] = 1;
        lengths[sym1] = 1;
        // RFC 9649 simple 2-symbol code explicitly assigns code 0 to sym0 and code 1 to sym1.
        let table = vec![((sym0 as u32) << 8) | 1, ((sym1 as u32) << 8) | 1];
        return Ok(PrefixTree { single_symbol: None, max_bits: 1, table });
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
}

fn read_huffman_group(br: &mut BitReader<'_>, cache_size: usize) -> Result<HuffmanGroup, String> {
    Ok(HuffmanGroup {
        green: read_prefix_tree(br, 256 + 24 + cache_size)?,
        red: read_prefix_tree(br, 256)?,
        blue: read_prefix_tree(br, 256)?,
        alpha: read_prefix_tree(br, 256)?,
        dist: read_prefix_tree(br, 40)?,
    })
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
    let mut x = 0usize;
    let mut y = 0usize;
    let cache_shift = 32u32.saturating_sub(cache_bits);

    while idx < total {
        let g = if huff_image.is_empty() {
            &groups[0]
        } else {
            let mi = (y >> huff_bits) * huff_xsize + (x >> huff_bits);
            let gid = ((huff_image[mi] >> 8) & 0xFFFF) as usize;
            &groups[gid.min(groups.len() - 1)]
        };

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
            x += 1;
            if x >= width {
                x = 0;
                y += 1;
            }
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
            for _ in 0..len {
                let argb = out[idx - dist];
                out[idx] = argb;
                if cache_size > 0 {
                    let key = (argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize;
                    color_cache[key] = argb;
                }
                idx += 1;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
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
            x += 1;
            if x >= width {
                x = 0;
                y += 1;
            }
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

#[inline]
fn add_pixels(a: u32, b: u32) -> u32 {
    let aa = ((a >> 24) & 0xFF).wrapping_add((b >> 24) & 0xFF) & 0xFF;
    let rr = ((a >> 16) & 0xFF).wrapping_add((b >> 16) & 0xFF) & 0xFF;
    let gg = ((a >> 8) & 0xFF).wrapping_add((b >> 8) & 0xFF) & 0xFF;
    let bb = (a & 0xFF).wrapping_add(b & 0xFF) & 0xFF;
    (aa << 24) | (rr << 16) | (gg << 8) | bb
}

#[inline]
fn avg2(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1).wrapping_add(a & b)
}

#[inline]
fn clamp_u8(v: i32) -> u32 {
    v.clamp(0, 255) as u32
}

#[inline]
fn clamp_add_sub_full(a: u32, b: u32, c: u32) -> u32 {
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
fn clamp_add_sub_half(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for shift in [0u32, 8, 16, 24] {
        let va = ((a >> shift) & 0xFF) as i32;
        let vb = ((b >> shift) & 0xFF) as i32;
        out |= clamp_u8(va + (va - vb) / 2) << shift;
    }
    out
}

#[inline]
fn select_predictor(l: u32, t: u32, tl: u32) -> u32 {
    let mut pa = 0i32;
    let mut pb = 0i32;
    for shift in [0u32, 8, 16, 24] {
        let vl = ((l >> shift) & 0xFF) as i32;
        let vt = ((t >> shift) & 0xFF) as i32;
        let vtl = ((tl >> shift) & 0xFF) as i32;
        let p = vl + vt - vtl;
        pa += (p - vl).abs();
        pb += (p - vt).abs();
    }
    if pa <= pb { l } else { t }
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
                for p in &mut pixels {
                    let a = *p & 0xFF00_0000;
                    let g = (*p >> 8) & 0xFF;
                    let r = ((*p >> 16) & 0xFF).wrapping_add(g) & 0xFF;
                    let b = (*p & 0xFF).wrapping_add(g) & 0xFF;
                    *p = a | (r << 16) | (g << 8) | b;
                }
            }
            Vp8lTransform::CrossColor { bits, xsize, data } => {
                #[inline]
                fn cdelta(t: u32, c: u32) -> i32 {
                    ((t as u8 as i8 as i32) * (c as u8 as i8 as i32)) >> 5
                }
                for y in 0..height {
                    let trow = (y >> bits) * xsize;
                    let prow = y * w;
                    for x in 0..w {
                        let c = data[trow + (x >> bits)];
                        let g2r = c & 0xFF;
                        let g2b = (c >> 8) & 0xFF;
                        let r2b = (c >> 16) & 0xFF;
                        let p = pixels[prow + x];
                        let a = p & 0xFF00_0000;
                        let g = (p >> 8) & 0xFF;
                        let r_raw = (p >> 16) & 0xFF;
                        let b_raw = p & 0xFF;
                        let r = (r_raw as i32 + cdelta(g2r, g)) as u32 & 0xFF;
                        let b = (b_raw as i32 + cdelta(g2b, g) + cdelta(r2b, r)) as u32 & 0xFF;
                        pixels[prow + x] = a | (r << 16) | (g << 8) | b;
                    }
                }
            }
            Vp8lTransform::Predictor { bits, xsize, modes } => {
                if !pixels.is_empty() {
                    pixels[0] = add_pixels(pixels[0], 0xFF00_0000);
                }
                for x in 1..w {
                    pixels[x] = add_pixels(pixels[x], pixels[x - 1]);
                }
                for y in 1..height {
                    let row = y * w;
                    let prev = (y - 1) * w;
                    pixels[row] = add_pixels(pixels[row], pixels[prev]);
                    let mrow = (y >> bits) * xsize;
                    for x in 1..w {
                        let mode = (modes[mrow + (x >> bits)] >> 8) & 0xFF;
                        let l = pixels[row + x - 1];
                        let t = pixels[prev + x];
                        let tl = pixels[prev + x - 1];
                        let tr = if x + 1 < w { pixels[prev + x + 1] } else { pixels[row] };
                        let pred = match mode {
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
                        };
                        pixels[row + x] = add_pixels(pixels[row + x], pred);
                    }
                }
            }
            Vp8lTransform::ColorIndexing { width_bits, orig_width: ow, palette } => {
                let mut unpacked = vec![0u32; ow * height];
                let ppb = 1usize << width_bits;
                let bits_per_idx = 8u32 >> width_bits;
                let mask = (1u32 << bits_per_idx) - 1;
                for y in 0..height {
                    let srow = y * w;
                    let drow = y * ow;
                    for x in 0..ow {
                        let packed = (pixels[srow + (x >> width_bits)] >> 8) & 0xFF;
                        let shift = ((x & (ppb - 1)) as u32) * bits_per_idx;
                        let pi = ((packed >> shift) & mask) as usize;
                        unpacked[drow + x] = palette.get(pi).copied().unwrap_or(0);
                    }
                }
                pixels = unpacked;
                w = ow;
            }
        }
    }

    let mut out = Tex2D::new(orig_width as u32, height as u32, [0.0, 0.0, 0.0, 1.0]);
    for i in 0..(orig_width * height) {
        let p = pixels[i];
        let a = ((p >> 24) & 0xFF) as f32 / 255.0;
        let r_b = ((p >> 16) & 0xFF) as u8;
        let g_b = ((p >> 8) & 0xFF) as u8;
        let b_b = (p & 0xFF) as u8;
        out.data[i] = if decode_srgb {
            [srgb_u8_to_lin(r_b), srgb_u8_to_lin(g_b), srgb_u8_to_lin(b_b), a]
        } else {
            [r_b as f32 / 255.0, g_b as f32 / 255.0, b_b as f32 / 255.0, a]
        };
    }
    Ok(out)
}

// ============================================================================
// RFC 9649 WebP Lossless (VP8L) Encoder (Subtract-Green + LZ77 + Canonical Huffman)
// ============================================================================

struct BitWriter {
    bytes: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self { bytes: Vec::with_capacity(cap), buf: 0, bits: 0 }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.buf |= ((val as u64) & ((1u64 << n) - 1)) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push((self.buf & 0xFF) as u8);
        }
        self.bytes
    }
}

#[inline]
fn encode_prefix_val(val: usize) -> (u32, u32, u32) {
    debug_assert!(val >= 1);
    if val <= 4 {
        return ((val - 1) as u32, 0, 0);
    }
    let v = (val - 1) as u32;
    let highest = 31 - v.leading_zeros();
    let extra = highest - 1;
    let second_bit = (v >> extra) & 1;
    let sym = 2 * highest + second_bit;
    let extra_val = v & ((1u32 << extra) - 1);
    (sym, extra, extra_val)
}

/// Computes valid length-limited (`<= max_len`) canonical Huffman code lengths for `freqs`.
fn build_huffman_lengths(freqs: &[u32], max_len: u8) -> Vec<u8> {
    let n = freqs.len();
    let mut active: Vec<(u32, usize)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| if f > 0 { Some((f, i)) } else { None })
        .collect();
    let mut lengths = vec![0u8; n];
    if active.is_empty() {
        return lengths;
    }
    if active.len() == 1 {
        lengths[active[0].1] = 1;
        return lengths;
    }
    if active.len() == 2 {
        lengths[active[0].1] = 1;
        lengths[active[1].1] = 1;
        return lengths;
    }

    // Standard min-heap Huffman tree, capped to `max_len` with Kraft-sum balancing.
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut nodes: Vec<(usize, usize)> = Vec::with_capacity(active.len() * 2);
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for &(f, sym) in &active {
        let id = nodes.len();
        nodes.push((sym, usize::MAX));
        heap.push(Reverse((f as u64, id)));
    }
    while heap.len() > 1 {
        let Reverse((fa, a)) = heap.pop().unwrap();
        let Reverse((fb, b)) = heap.pop().unwrap();
        let id = nodes.len();
        nodes.push((a, b));
        heap.push(Reverse((fa + fb, id)));
    }
    let root = heap.pop().unwrap().0.1;
    let mut stack = vec![(root, 0u8)];
    while let Some((id, depth)) = stack.pop() {
        let (l, r) = nodes[id];
        if r == usize::MAX {
            lengths[l] = depth.max(1);
        } else {
            stack.push((l, depth + 1));
            stack.push((r, depth + 1));
        }
    }

    // Clamp depths > max_len and restore exact Kraft sum `== 1 << max_len`.
    let mut overflow = false;
    for l in &mut lengths {
        if *l > max_len {
            *l = max_len;
            overflow = true;
        }
    }
    if overflow {
        active.sort_by(|a, b| b.0.cmp(&a.0));
        let target: i64 = 1i64 << max_len;
        let kraft = |ls: &[u8]| -> i64 {
            ls.iter().filter(|&&l| l > 0).map(|&l| 1i64 << (max_len - l)).sum()
        };
        let mut cur = kraft(&lengths);
        // Oversubscribed (`cur > target`): lengthen lowest-frequency symbols (< max_len).
        while cur > target {
            let mut changed = false;
            for &(_, sym) in active.iter().rev() {
                let l = lengths[sym];
                if l > 0 && l < max_len {
                    lengths[sym] = l + 1;
                    cur -= 1i64 << (max_len - l - 1);
                    changed = true;
                    if cur <= target {
                        break;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        // Undersubscribed (`cur < target`): shorten highest-frequency symbols that fit.
        while cur < target {
            let mut changed = false;
            for &(_, sym) in &active {
                let l = lengths[sym];
                if l > 1 {
                    let add = 1i64 << (max_len - l);
                    if cur + add <= target {
                        lengths[sym] = l - 1;
                        cur += add;
                        changed = true;
                        if cur == target {
                            break;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    lengths
}

struct EncTable {
    codes: Vec<u32>,
    lens: Vec<u8>,
    is_single: bool,
}

fn write_prefix_tree(bw: &mut BitWriter, freqs: &[u32]) -> EncTable {
    let n = freqs.len();
    let nonzero: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| if f > 0 { Some(i) } else { None })
        .collect();

    if nonzero.is_empty() {
        // Simple 1-symbol code for symbol 0.
        bw.write_bits(1, 1); // is_simple = 1
        bw.write_bits(0, 1); // num_symbols - 1 = 0
        bw.write_bits(0, 1); // is_first_8bits = 0
        bw.write_bits(0, 1); // sym0 = 0
        return EncTable { codes: vec![0; n], lens: vec![0; n], is_single: true };
    }
    if nonzero.len() == 1 && nonzero[0] < 256 {
        let s0 = nonzero[0] as u32;
        bw.write_bits(1, 1);
        bw.write_bits(0, 1);
        if s0 <= 1 {
            bw.write_bits(0, 1);
            bw.write_bits(s0, 1);
        } else {
            bw.write_bits(1, 1);
            bw.write_bits(s0, 8);
        }
        return EncTable { codes: vec![0; n], lens: vec![0; n], is_single: true };
    }
    if nonzero.len() == 2 && nonzero[0] < 256 && nonzero[1] < 256 {
        let s0 = nonzero[0] as u32;
        let s1 = nonzero[1] as u32;
        bw.write_bits(1, 1); // is_simple = 1
        bw.write_bits(1, 1); // num_symbols - 1 = 1 (2 symbols)
        if s0 <= 1 {
            bw.write_bits(0, 1);
            bw.write_bits(s0, 1);
        } else {
            bw.write_bits(1, 1);
            bw.write_bits(s0, 8);
        }
        bw.write_bits(s1, 8);
        let mut codes = vec![0u32; n];
        let mut lens = vec![0u8; n];
        codes[s0 as usize] = 0;
        lens[s0 as usize] = 1;
        codes[s1 as usize] = 1;
        lens[s1 as usize] = 1;
        return EncTable { codes, lens, is_single: false };
    }

    let lens = build_huffman_lengths(freqs, 15);
    // RLE-encode `lens` using symbols 0..=18 (code-length alphabet).
    let mut rle_syms: Vec<(u8, u32, u32)> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        let v = lens[i];
        let mut run = 1usize;
        while i + run < n && lens[i + run] == v {
            run += 1;
        }
        if v == 0 {
            let mut rem = run;
            while rem >= 11 {
                let take = rem.min(138);
                rle_syms.push((18, 7, (take - 11) as u32));
                rem -= take;
            }
            while rem >= 3 {
                let take = rem.min(10);
                rle_syms.push((17, 3, (take - 3) as u32));
                rem -= take;
            }
            for _ in 0..rem {
                rle_syms.push((0, 0, 0));
            }
        } else {
            rle_syms.push((v, 0, 0));
            let mut rem = run - 1;
            while rem >= 3 {
                let take = rem.min(6);
                rle_syms.push((16, 2, (take - 3) as u32));
                rem -= take;
            }
            for _ in 0..rem {
                rle_syms.push((v, 0, 0));
            }
        }
        i += run;
    }

    let mut cl_freqs = [0u32; 19];
    for &(s, _, _) in &rle_syms {
        cl_freqs[s as usize] += 1;
    }
    let cl_lens = build_huffman_lengths(&cl_freqs, 7);
    let mut cl_counts = [0u32; 8];
    for &l in &cl_lens {
        if l > 0 {
            cl_counts[l as usize] += 1;
        }
    }
    let mut cl_next = [0u32; 8];
    let mut c = 0u32;
    for b in 1..=7 {
        c = (c + cl_counts[b - 1]) << 1;
        cl_next[b] = c;
    }
    let mut cl_codes = [0u32; 19];
    let cl_single = cl_freqs.iter().filter(|&&f| f > 0).count() <= 1;
    for s in 0..19 {
        let l = cl_lens[s];
        if l > 0 {
            cl_codes[s] = bit_reverse(cl_next[l as usize], l as u32);
            cl_next[l as usize] += 1;
        }
    }

    // Trim trailing zeros in CODE_LENGTH_ORDER (min 4 entries).
    let mut num_cl = 19usize;
    while num_cl > 4 && cl_lens[CODE_LENGTH_ORDER[num_cl - 1]] == 0 {
        num_cl -= 1;
    }

    bw.write_bits(0, 1); // is_simple = 0 (normal Huffman tree)
    bw.write_bits((num_cl - 4) as u32, 4);
    for k in 0..num_cl {
        bw.write_bits(cl_lens[CODE_LENGTH_ORDER[k]] as u32, 3);
    }
    bw.write_bits(0, 1); // use_max_symbol = 0
    for &(s, eb, ev) in &rle_syms {
        if !cl_single {
            bw.write_bits(cl_codes[s as usize], cl_lens[s as usize] as u32);
        }
        if eb > 0 {
            bw.write_bits(ev, eb);
        }
    }

    // Build reversed canonical codes for the data alphabet.
    let mut counts = [0u32; 16];
    for &l in &lens {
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
    let mut codes = vec![0u32; n];
    for s in 0..n {
        let l = lens[s];
        if l > 0 {
            codes[s] = bit_reverse(next_code[l as usize], l as u32);
            next_code[l as usize] += 1;
        }
    }
    EncTable { codes, lens, is_single: false }
}

enum Token {
    Lit(u32),
    Match { len: usize, dist: usize },
}

/// Encodes `Tex2D` as a standards-compliant RFC 9649 WebP Lossless (`VP8L`) file!
pub fn encode_webp_lossless(tex: &Tex2D, srgb: bool) -> Vec<u8> {
    let w = tex.width.clamp(1, 16384) as usize;
    let h = tex.height.clamp(1, 16384) as usize;
    let total = w * h;

    let mut pixels = Vec::with_capacity(total);
    let mut alpha_used = false;
    for i in 0..total {
        let p = tex.data.get(i).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let r = if srgb { lin_to_srgb_u8(p[0]) } else { (p[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };
        let g = if srgb { lin_to_srgb_u8(p[1]) } else { (p[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };
        let b = if srgb { lin_to_srgb_u8(p[2]) } else { (p[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };
        let a = (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        if a < 255 {
            alpha_used = true;
        }
        // Apply Subtract-Green decorrelation transform (`r -= g`, `b -= g`).
        let rg = r.wrapping_sub(g);
        let bg = b.wrapping_sub(g);
        pixels.push(((a as u32) << 24) | ((rg as u32) << 16) | ((g as u32) << 8) | (bg as u32));
    }

    // Fast 1-pass LZ77 hash-chain match finder (4096-pixel max match, 16K hash table).
    const HASH_BITS: u32 = 14;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut tokens: Vec<Token> = Vec::with_capacity(total / 2 + 16);
    let mut green_freq = [0u32; 280];
    let mut red_freq = [0u32; 256];
    let mut blue_freq = [0u32; 256];
    let mut alpha_freq = [0u32; 256];
    let mut dist_freq = [0u32; 40];

    #[inline]
    fn hash2(a: u32, b: u32) -> usize {
        let h = a.wrapping_mul(0x1e35_a7bd) ^ b.wrapping_mul(0x9e37_79b1);
        (h >> (32 - HASH_BITS)) as usize
    }

    let mut i = 0usize;
    while i < total {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 2 <= total {
            let max_l = (total - i).min(4096);
            // Check fast RLE (distance 1) and row-above (distance w) plus hash candidate.
            let cands = [
                if i >= 1 { Some(i - 1) } else { None },
                if i >= w { Some(i - w) } else { None },
                {
                    let hidx = hash2(pixels[i], pixels[i + 1]);
                    let prev = head[hidx];
                    head[hidx] = i as u32;
                    if prev != u32::MAX { Some(prev as usize) } else { None }
                },
            ];
            for cand in cands.into_iter().flatten() {
                let dist = i - cand;
                if dist == 0 || dist > 65536 {
                    continue;
                }
                if pixels[cand] != pixels[i] || pixels[cand + 1] != pixels[i + 1] {
                    continue;
                }
                let mut l = 2usize;
                while l < max_l && pixels[cand + l] == pixels[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = dist;
                    if best_len >= 256 {
                        break;
                    }
                }
            }
        }
        if best_len >= 3 {
            let (lsym, _, _) = encode_prefix_val(best_len);
            let (dsym, _, _) = encode_prefix_val(best_dist + 120);
            green_freq[256 + lsym as usize] += 1;
            dist_freq[dsym as usize] += 1;
            tokens.push(Token::Match { len: best_len, dist: best_dist });
            i += best_len;
        } else {
            let p = pixels[i];
            green_freq[((p >> 8) & 0xFF) as usize] += 1;
            red_freq[((p >> 16) & 0xFF) as usize] += 1;
            blue_freq[(p & 0xFF) as usize] += 1;
            alpha_freq[((p >> 24) & 0xFF) as usize] += 1;
            tokens.push(Token::Lit(p));
            i += 1;
        }
    }

    let mut bw = BitWriter::with_capacity(total + 512);
    bw.write_bits(0x2F, 8); // VP8L signature
    bw.write_bits((w - 1) as u32, 14);
    bw.write_bits((h - 1) as u32, 14);
    bw.write_bits(if alpha_used { 1 } else { 0 }, 1);
    bw.write_bits(0, 3); // version = 0

    // Header transform: Subtract-Green (type 2), then end of transforms (0).
    bw.write_bits(1, 1);
    bw.write_bits(2, 2);
    bw.write_bits(0, 1);

    bw.write_bits(0, 1); // use_color_cache = 0
    bw.write_bits(0, 1); // use_meta_huffman = 0

    let g_enc = write_prefix_tree(&mut bw, &green_freq);
    let r_enc = write_prefix_tree(&mut bw, &red_freq);
    let b_enc = write_prefix_tree(&mut bw, &blue_freq);
    let a_enc = write_prefix_tree(&mut bw, &alpha_freq);
    let d_enc = write_prefix_tree(&mut bw, &dist_freq);

    for tok in tokens {
        match tok {
            Token::Lit(p) => {
                let g = ((p >> 8) & 0xFF) as usize;
                let r = ((p >> 16) & 0xFF) as usize;
                let b = (p & 0xFF) as usize;
                let a = ((p >> 24) & 0xFF) as usize;
                if !g_enc.is_single { bw.write_bits(g_enc.codes[g], g_enc.lens[g] as u32); }
                if !r_enc.is_single { bw.write_bits(r_enc.codes[r], r_enc.lens[r] as u32); }
                if !b_enc.is_single { bw.write_bits(b_enc.codes[b], b_enc.lens[b] as u32); }
                if !a_enc.is_single { bw.write_bits(a_enc.codes[a], a_enc.lens[a] as u32); }
            }
            Token::Match { len, dist } => {
                let (lsym, leb, lev) = encode_prefix_val(len);
                let gsym = 256 + lsym as usize;
                if !g_enc.is_single { bw.write_bits(g_enc.codes[gsym], g_enc.lens[gsym] as u32); }
                if leb > 0 { bw.write_bits(lev, leb); }
                let (dsym, deb, dev) = encode_prefix_val(dist + 120);
                if !d_enc.is_single { bw.write_bits(d_enc.codes[dsym as usize], d_enc.lens[dsym as usize] as u32); }
                if deb > 0 { bw.write_bits(dev, deb); }
            }
        }
    }

    let vp8l_bytes = bw.finish();
    let pad = vp8l_bytes.len() & 1;
    let riff_size = (4 + 8 + vp8l_bytes.len() + pad) as u32;
    let mut out = Vec::with_capacity(12 + 8 + vp8l_bytes.len() + pad);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8L");
    out.extend_from_slice(&(vp8l_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&vp8l_bytes);
    if pad == 1 {
        out.push(0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
