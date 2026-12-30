//! Zero-Dependency Production Image & HDR Texture Codecs (`image_io.rs`).
//!
//! Supports full round-trip encode & decode with ZERO third-party crates:
//! - **PNG (8-bit & 16-bit RGBA/RGB/Grayscale)**: RFC 1950 zlib + full RFC 1951 DEFLATE/INFLATE
//!   (stored, fixed Huffman, AND dynamic Huffman blocks!), all 5 PNG scanline filters (`None`/`Sub`/`Up`/`Average`/`Paeth`),
//!   exact IEEE CRC32 & Adler32!
//! - **OpenEXR (`.exr` Scanline Uncompressed `HALF` 16-bit IEEE 754 & `FLOAT` 32-bit HDR)**:
//!   supports arbitrary RGBA + **arbitrary named Custom Channels** (e.g. `subsurface.R`, `anisotropy.X`, `coat`, `mask_id`)
//!   directly round-tripping `Tex2D` and `PbrTextureSet`!
//! - **Radiance HDR (`.hdr` RGBE)** & **TGA (24/32-bit uncompressed & RLE)**!

use std::collections::BTreeMap;

use crate::deflate::{adler32, filter_rows, paeth, zlib_encode};
use crate::material_graph::{
    ColorDepth, PbrTextureSet, Tex2D, f16_to_f32, f32_to_f16, linear_to_srgb_lut,
    srgb8_to_linear_lut, srgb16_to_linear_lut, u8_to_linear_lut,
};
pub use crate::webp_encode::encode_webp_lossless;
pub use crate::webp_io::{decode_webp, is_webp};

// ============================================================================
// CRC32 + Adler32 + Full RFC 1951 INFLATE / Zlib Encode-Decode
// ============================================================================

/// Table `k` tells what a byte does to the sum `k` bytes later.
static CRC_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let (mut crc, mut bit) = (i as u32, 0);
        while bit < 8 {
            crc = if crc & 1 != 0 { crc >> 1 ^ 0xEDB8_8320 } else { crc >> 1 };
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let crc = tables[k - 1][i];
            tables[k][i] = crc >> 8 ^ tables[0][(crc & 0xFF) as usize];
            i += 1;
        }
        k += 1;
    }
    tables
};

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut words = data.chunks_exact(8);
    for word in &mut words {
        let bytes = (u64::from_le_bytes(word.try_into().unwrap()) ^ u64::from(crc)).to_le_bytes();
        crc = (0..8).fold(0, |sum, i| sum ^ CRC_TABLES[7 - i][bytes[i] as usize]);
    }
    for &b in words.remainder() {
        crc = crc >> 8 ^ CRC_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    !crc
}

/// Fast zlib wrapper using stored DEFLATE blocks (100% RFC 1950/1951 compliant, instant encode, readable by every PNG viewer!).
pub fn zlib_encode_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 16);
    out.push(0x78);
    out.push(0x01);
    let mut pos = 0usize;
    if raw.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    } else {
        while pos < raw.len() {
            let chunk = (raw.len() - pos).min(65535);
            let is_last = pos + chunk >= raw.len();
            out.push(if is_last { 1 } else { 0 });
            let len = chunk as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(&raw[pos..pos + chunk]);
            pos += chunk;
        }
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_buf: 0, bit_cnt: 0 }
    }
    #[inline(always)]
    fn fill_fast(&mut self) {
        let word = u64::from_le_bytes(self.data[self.byte_pos..self.byte_pos + 8].try_into().unwrap());
        self.bit_buf |= word << self.bit_cnt;
        let consumed = (63 - self.bit_cnt) >> 3;
        self.byte_pos += consumed as usize;
        self.bit_cnt += consumed << 3;
        self.bit_buf &= (1u64 << self.bit_cnt) - 1;
    }

    #[inline(always)]
    fn fill(&mut self) {
        if self.bit_cnt >= 56 {
            return;
        }
        if self.byte_pos + 8 <= self.data.len() {
            self.fill_fast();
        } else {
            while self.bit_cnt < 56 && self.byte_pos < self.data.len() {
                self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
                self.byte_pos += 1;
                self.bit_cnt += 8;
            }
        }
    }
    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 { return Ok(0); }
        if self.bit_cnt < n {
            self.fill();
            if self.bit_cnt < n {
                return Err("unexpected EOF in deflate stream".into());
            }
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }
    fn read_u16_le(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
    fn read_aligned_bytes(&mut self, mut len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        out.reserve(len);
        while len > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            len -= 1;
        }
        if len > 0 {
            let end = self.byte_pos.checked_add(len).ok_or("deflate stored overflow")?;
            if end > self.data.len() {
                return Err("unexpected EOF in deflate stored block".into());
            }
            out.extend_from_slice(&self.data[self.byte_pos..end]);
            self.byte_pos = end;
        }
        Ok(())
    }
}

struct HuffTree {
    fast: [u32; 1024], // (sym << 5) | len, 0 = slow fallback (>10 bits)
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 { return Err("invalid huffman length".into()); }
            if l > 0 { counts[l as usize] += 1; }
        }
        let mut offs = [0u16; 16];
        let mut sum = 0u16;
        for bits in 1..16 {
            offs[bits] = sum;
            sum = sum.saturating_add(counts[bits]);
        }
        let mut symbols = vec![0u16; sum as usize];
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..16 {
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }
        let mut fast = [0u32; 1024];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let len = l as usize;
                let o = offs[len] as usize;
                symbols[o] = sym as u16;
                offs[len] += 1;
                let c = next_code[len];
                next_code[len] += 1;
                if len <= 10 {
                    // Reverse the `len` bits for LSB-first DEFLATE BitReader!
                    let mut rev = 0usize;
                    let mut tmp = c;
                    for _ in 0..len {
                        rev = (rev << 1) | (tmp as usize & 1);
                        tmp >>= 1;
                    }
                    let entry = ((sym as u32) << 5) | (len as u32);
                    let step = 1usize << len;
                    let mut idx = rev;
                    while idx < 1024 {
                        fast[idx] = entry;
                        idx += step;
                    }
                }
            }
        }
        Ok(Self { fast, counts, symbols })
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if br.bit_cnt < 15 {
            br.fill();
        }
        let entry = self.fast[(br.bit_buf & 1023) as usize];
        if entry != 0 {
            let len = entry & 31;
            if br.bit_cnt >= len {
                br.bit_buf >>= len;
                br.bit_cnt -= len;
                return Ok((entry >> 5) as u16);
            }
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid huffman code in deflate stream".into())
    }
}

/// Complete RFC 1950 + RFC 1951 zlib INFLATE decoder (handles Stored, Fixed Huffman, AND Dynamic Huffman blocks!).
pub fn zlib_decode(data: &[u8]) -> Result<Vec<u8>, String> {
    zlib_decode_with_capacity(data, data.len().saturating_mul(3).min(64 * 1024 * 1024))
}

pub(crate) fn zlib_decode_with_capacity(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 { return Err("zlib stream too short".into()); }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | flg as u16) % 31) != 0 {
        return Err("invalid zlib header".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start > data.len() - 4 { return Err("truncated zlib payload".into()); }
    let mut br = BitReader::new(&data[start..data.len() - 4]);
    let mut out = Vec::with_capacity(expected_len.min(128 * 1024 * 1024));

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ];
    const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_le()?;
                let nlen = br.read_u16_le()?;
                if len != !nlen { return Err("deflate stored length mismatch".into()); }
                br.read_aligned_bytes(len as usize, &mut out)?;
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    for i in 0..=143 { ll[i] = 8; }
                    for i in 144..=255 { ll[i] = 9; }
                    for i in 256..=279 { ll[i] = 7; }
                    for i in 280..=287 { ll[i] = 8; }
                    let dl = [5u8; 32];
                    (HuffTree::from_lengths(&ll)?, HuffTree::from_lengths(&dl)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffTree::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tree.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or("invalid repeat 16")?;
                                let rep = br.read_bits(2)? as usize + 3;
                                for _ in 0..rep { lens.push(prev); }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                for _ in 0..rep { lens.push(0); }
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                for _ in 0..rep { lens.push(0); }
                            }
                            _ => return Err("invalid code length symbol".into()),
                        }
                    }
                    lens.truncate(total);
                    (HuffTree::from_lengths(&lens[..hlit])?, HuffTree::from_lengths(&lens[hlit..])?)
                };

                let safe_end = br.data.len().saturating_sub(8);
                'block: loop {
                    // Fast path: 56+ bits live in `bit_buf`, decoding up to 4 literals (<=40 bits)
                    // or a full fast lit+extra+dist+extra match (<=38 bits) per single refill.
                    // Capacity is checked once per iteration (`>= 264` spare bytes covers 4 literals or a 258-byte match).
                    let mut out_len = out.len();
                    let mut out_cap = out.capacity();
                    let mut out_ptr = out.as_mut_ptr();
                    while br.byte_pos <= safe_end {
                        if out_cap - out_len < 264 {
                            // SAFETY: `out_len` bytes are initialized before growing `out`.
                            unsafe { out.set_len(out_len); }
                            out.reserve(4096);
                            out_cap = out.capacity();
                            out_ptr = out.as_mut_ptr();
                        }
                        if br.bit_cnt < 48 {
                            br.fill_fast();
                        }
                        let mut entry = lit_tree.fast[(br.bit_buf & 1023) as usize];
                        if entry == 0 {
                            break;
                        }
                        let sym = entry >> 5;
                        let mut len = entry & 31;
                        br.bit_buf >>= len;
                        br.bit_cnt -= len;
                        if sym < 256 {
                            // SAFETY: `out_cap - out_len >= 264` guarantees room for up to 4 literals.
                            unsafe {
                                *out_ptr.add(out_len) = sym as u8;
                                out_len += 1;
                                for _ in 0..3 {
                                    entry = lit_tree.fast[(br.bit_buf & 1023) as usize];
                                    if entry == 0 || (entry >> 5) >= 256 {
                                        break;
                                    }
                                    len = entry & 31;
                                    br.bit_buf >>= len;
                                    br.bit_cnt -= len;
                                    *out_ptr.add(out_len) = (entry >> 5) as u8;
                                    out_len += 1;
                                }
                            }
                            continue;
                        }
                        if sym == 256 {
                            // SAFETY: `out_len` bytes are initialized.
                            unsafe { out.set_len(out_len); }
                            break 'block;
                        }
                        let li = (sym - 257) as usize;
                        if li >= 29 {
                            return Err("invalid length symbol".into());
                        }
                        let lextra = LEN_EXTRA[li];
                        let length = LEN_BASE[li] as usize + (br.bit_buf & ((1u64 << lextra) - 1)) as usize;
                        br.bit_buf >>= lextra;
                        br.bit_cnt -= lextra;
                        let dentry = dist_tree.fast[(br.bit_buf & 1023) as usize];
                        let dist = if dentry != 0 {
                            let dlen = dentry & 31;
                            br.bit_buf >>= dlen;
                            br.bit_cnt -= dlen;
                            let di = (dentry >> 5) as usize;
                            if di >= 30 {
                                return Err("invalid distance symbol".into());
                            }
                            let dextra = DIST_EXTRA[di];
                            let d = DIST_BASE[di] as usize + (br.bit_buf & ((1u64 << dextra) - 1)) as usize;
                            br.bit_buf >>= dextra;
                            br.bit_cnt -= dextra;
                            d
                        } else {
                            let di = dist_tree.decode(&mut br)? as usize;
                            if di >= 30 {
                                return Err("invalid distance symbol".into());
                            }
                            DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di])? as usize
                        };
                        if dist == 0 || dist > out_len {
                            return Err("invalid back-reference distance".into());
                        }
                        // SAFETY: `length <= 258 <= out_cap - out_len` and `1 <= dist <= out_len`.
                        unsafe {
                            if dist >= length {
                                std::ptr::copy_nonoverlapping(out_ptr.add(out_len - dist), out_ptr.add(out_len), length);
                            } else if dist == 1 {
                                let b = *out_ptr.add(out_len - 1);
                                std::ptr::write_bytes(out_ptr.add(out_len), b, length);
                            } else {
                                let base = out_len - dist;
                                let mut avail = dist;
                                let mut rem = length;
                                let mut dst_off = out_len;
                                while rem > 0 {
                                    let chunk = avail.min(rem);
                                    std::ptr::copy_nonoverlapping(out_ptr.add(base), out_ptr.add(dst_off), chunk);
                                    dst_off += chunk;
                                    avail += chunk;
                                    rem -= chunk;
                                }
                            }
                        }
                        out_len += length;
                    }
                    // SAFETY: `out_len` bytes are initialized before falling back to the slow path.
                    unsafe { out.set_len(out_len); }

                    let sym = lit_tree.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= 29 { return Err("invalid length symbol".into()); }
                        let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li])? as usize;
                        let di = dist_tree.decode(&mut br)? as usize;
                        if di >= 30 { return Err("invalid distance symbol".into()); }
                        let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di])? as usize;
                        if dist == 0 || dist > out.len() { return Err("invalid back-reference distance".into()); }
                        if dist >= length {
                            let start_copy = out.len() - dist;
                            out.extend_from_within(start_copy..start_copy + length);
                        } else if dist == 1 {
                            let b = out[out.len() - 1];
                            out.resize(out.len() + length, b);
                        } else {
                            out.reserve(length);
                            let base = out.len() - dist;
                            let mut avail = dist;
                            let mut rem = length;
                            while rem > 0 {
                                let chunk = avail.min(rem);
                                out.extend_from_within(base..base + chunk);
                                avail += chunk;
                                rem -= chunk;
                            }
                        }
                    }
                }
            }
            _ => return Err("invalid deflate block type".into()),
        }
        if bfinal != 0 { break; }
    }
    Ok(out)
}

// ============================================================================
// 1. PNG Encoder & Decoder (8-bit AND 16-bit RGBA/RGB/Grayscale!)
// ============================================================================

fn png_push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

/// The numbers that a PNG holds for each pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PngPixels {
    /// The first number of each texel.
    Gray,
    Rgb,
    Rgba,
}

/// Encodes `Tex2D` as a standard **PNG** in either **8-bit RGBA** or **16-bit UNORM RGBA** (`bit_depth_16 = true`)!
pub fn encode_png(tex: &Tex2D, bit_depth_16: bool, srgb: bool) -> Vec<u8> {
    encode_png_as(tex, PngPixels::Rgba, bit_depth_16, srgb, true)
}

/// Encodes a **PNG** with only the numbers that are needed. `dither` hides the steps of 8 bits and is for colours: plain
/// numbers would come back changed.
pub fn encode_png_as(tex: &Tex2D, pixels: PngPixels, bit_depth_16: bool, srgb: bool, dither: bool) -> Vec<u8> {
    encode_png_as_flipped(tex, false, pixels, bit_depth_16, srgb, dither)
}

/// Like [`encode_png_as`], optionally reading rows bottom-to-top (`flip_v = true`) without cloning the texture.
pub(crate) fn encode_png_as_flipped(
    tex: &Tex2D,
    flip_v: bool,
    pixels: PngPixels,
    bit_depth_16: bool,
    srgb: bool,
    dither: bool,
) -> Vec<u8> {
    let w = tex.width.max(1);
    let h = tex.height.max(1);
    let (kept, color_type) = match pixels {
        PngPixels::Gray => (1, 0),
        PngPixels::Rgb => (3, 2),
        PngPixels::Rgba => (4, 6),
    };
    let bpp = kept * if bit_depth_16 { 2 } else { 1 };
    let stride = w as usize * bpp;
    let raw = if bit_depth_16 {
        tex.pack_channels_16be(flip_v, kept, srgb)
    } else {
        tex.pack_channels_8(flip_v, kept, srgb, dither)
    };

    let z = zlib_encode(&filter_rows(&raw, stride, bpp));
    let mut out = Vec::with_capacity(z.len() + 128);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = if bit_depth_16 { 16 } else { 8 };
    ihdr[9] = color_type;
    png_push_chunk(&mut out, b"IHDR", &ihdr);
    png_push_chunk(&mut out, b"IDAT", &z);
    png_push_chunk(&mut out, b"IEND", &[]);
    out
}

/// Decodes an 8-bit or 16-bit PNG (Gray, Gray+Alpha, RGB, RGBA, all 5 scanline filters) into linear/sRGB `Tex2D`!
pub fn decode_png(bytes: &[u8], decode_srgb: bool) -> Result<Tex2D, String> {
    if bytes.len() < 33 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let (mut w, mut h, mut bit_depth, mut color_type) = (0u32, 0u32, 0u8, 0u8);
    let mut single_idat: Option<&[u8]> = None;
    let mut idat_buf = Vec::new();
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let tag = &bytes[pos + 4..pos + 8];
        let Some(chunk_end) = pos.checked_add(12).and_then(|v| v.checked_add(len)) else { break; };
        if chunk_end > bytes.len() { break; }
        let payload = &bytes[pos + 8..pos + 8 + len];
        match tag {
            b"IHDR" if len >= 13 => {
                w = u32::from_be_bytes(payload[0..4].try_into().unwrap());
                h = u32::from_be_bytes(payload[4..8].try_into().unwrap());
                bit_depth = payload[8];
                color_type = payload[9];
            }
            b"IDAT" => {
                if idat_buf.is_empty() {
                    if let Some(prev) = single_idat.take() {
                        idat_buf.reserve(prev.len() + payload.len());
                        idat_buf.extend_from_slice(prev);
                        idat_buf.extend_from_slice(payload);
                    } else {
                        single_idat = Some(payload);
                    }
                } else {
                    idat_buf.extend_from_slice(payload);
                }
            }
            b"IEND" => break,
            _ => {}
        }
        pos = chunk_end;
    }
    let idat: &[u8] = single_idat.unwrap_or(&idat_buf);
    if w == 0 || h == 0 || w > 32768 || h > 32768 || (bit_depth != 8 && bit_depth != 16) {
        return Err(format!("unsupported PNG geometry/depth: {w}x{h} {bit_depth}b"));
    }
    let ch = match color_type {
        0 => 1usize,
        2 => 3usize,
        4 => 2usize,
        6 => 4usize,
        _ => return Err(format!("unsupported PNG color type {color_type}")),
    };
    let bpp = ch * (bit_depth as usize / 8);
    let stride = w as usize * bpp;
    let raw = zlib_decode_with_capacity(idat, h as usize * (stride + 1))?;
    if raw.len() < h as usize * (stride + 1) {
        return Err("truncated PNG scanlines".into());
    }

    let recon_len = h as usize * stride;
    let mut recon: Vec<u8> = Vec::with_capacity(recon_len);
    // SAFETY: `u8` is Copy; the reconstruction loop below writes every row `0..h` in order before any later row reads it.
    unsafe { recon.set_len(recon_len); }
    for y in 0..h as usize {
        let filt = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        let row_off = y * stride;
        let (above_all, cur_all) = recon.split_at_mut(row_off);
        let cur = &mut cur_all[..stride];
        match filt {
            0 => cur.copy_from_slice(src),
            1 => {
                if bpp == 4 {
                    let (mut a0, mut a1, mut a2, mut a3) = (0u8, 0u8, 0u8, 0u8);
                    for (dst_px, src_px) in cur.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                        a0 = src_px[0].wrapping_add(a0);
                        a1 = src_px[1].wrapping_add(a1);
                        a2 = src_px[2].wrapping_add(a2);
                        a3 = src_px[3].wrapping_add(a3);
                        dst_px[0] = a0;
                        dst_px[1] = a1;
                        dst_px[2] = a2;
                        dst_px[3] = a3;
                    }
                } else if bpp == 3 {
                    let (mut a0, mut a1, mut a2) = (0u8, 0u8, 0u8);
                    for (dst_px, src_px) in cur.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
                        a0 = src_px[0].wrapping_add(a0);
                        a1 = src_px[1].wrapping_add(a1);
                        a2 = src_px[2].wrapping_add(a2);
                        dst_px[0] = a0;
                        dst_px[1] = a1;
                        dst_px[2] = a2;
                    }
                } else {
                    cur[..bpp].copy_from_slice(&src[..bpp]);
                    for x in bpp..stride {
                        cur[x] = src[x].wrapping_add(cur[x - bpp]);
                    }
                }
            }
            2 => {
                if y == 0 {
                    cur.copy_from_slice(src);
                } else {
                    let prev = &above_all[row_off - stride..row_off];
                    for ((d, &s), &p) in cur.iter_mut().zip(src).zip(prev) {
                        *d = s.wrapping_add(p);
                    }
                }
            }
            3 => {
                if y == 0 {
                    cur[..bpp].copy_from_slice(&src[..bpp]);
                    for x in bpp..stride {
                        cur[x] = src[x].wrapping_add(cur[x - bpp] >> 1);
                    }
                } else {
                    let prev = &above_all[row_off - stride..row_off];
                    if bpp == 4 {
                        let (mut a0, mut a1, mut a2, mut a3) = (0u8, 0u8, 0u8, 0u8);
                        for ((dst_px, src_px), prev_px) in cur.chunks_exact_mut(4).zip(src.chunks_exact(4)).zip(prev.chunks_exact(4)) {
                            a0 = src_px[0].wrapping_add(((a0 as u16 + prev_px[0] as u16) >> 1) as u8);
                            a1 = src_px[1].wrapping_add(((a1 as u16 + prev_px[1] as u16) >> 1) as u8);
                            a2 = src_px[2].wrapping_add(((a2 as u16 + prev_px[2] as u16) >> 1) as u8);
                            a3 = src_px[3].wrapping_add(((a3 as u16 + prev_px[3] as u16) >> 1) as u8);
                            dst_px[0] = a0;
                            dst_px[1] = a1;
                            dst_px[2] = a2;
                            dst_px[3] = a3;
                        }
                    } else if bpp == 3 {
                        let (mut a0, mut a1, mut a2) = (0u8, 0u8, 0u8);
                        for ((dst_px, src_px), prev_px) in cur.chunks_exact_mut(3).zip(src.chunks_exact(3)).zip(prev.chunks_exact(3)) {
                            a0 = src_px[0].wrapping_add(((a0 as u16 + prev_px[0] as u16) >> 1) as u8);
                            a1 = src_px[1].wrapping_add(((a1 as u16 + prev_px[1] as u16) >> 1) as u8);
                            a2 = src_px[2].wrapping_add(((a2 as u16 + prev_px[2] as u16) >> 1) as u8);
                            dst_px[0] = a0;
                            dst_px[1] = a1;
                            dst_px[2] = a2;
                        }
                    } else {
                        for x in 0..bpp {
                            cur[x] = src[x].wrapping_add(prev[x] >> 1);
                        }
                        for x in bpp..stride {
                            cur[x] = src[x].wrapping_add(((cur[x - bpp] as u16 + prev[x] as u16) >> 1) as u8);
                        }
                    }
                }
            }
            4 => {
                if y == 0 {
                    cur[..bpp].copy_from_slice(&src[..bpp]);
                    for x in bpp..stride {
                        cur[x] = src[x].wrapping_add(cur[x - bpp]);
                    }
                } else {
                    let prev = &above_all[row_off - stride..row_off];
                    if bpp == 4 {
                        let (mut a0, mut a1, mut a2, mut a3) = (0u8, 0u8, 0u8, 0u8);
                        let (mut c0, mut c1, mut c2, mut c3) = (0u8, 0u8, 0u8, 0u8);
                        for ((dst_px, src_px), prev_px) in cur.chunks_exact_mut(4).zip(src.chunks_exact(4)).zip(prev.chunks_exact(4)) {
                            let (b0, b1, b2, b3) = (prev_px[0], prev_px[1], prev_px[2], prev_px[3]);
                            a0 = src_px[0].wrapping_add(paeth(a0, b0, c0));
                            a1 = src_px[1].wrapping_add(paeth(a1, b1, c1));
                            a2 = src_px[2].wrapping_add(paeth(a2, b2, c2));
                            a3 = src_px[3].wrapping_add(paeth(a3, b3, c3));
                            dst_px[0] = a0;
                            dst_px[1] = a1;
                            dst_px[2] = a2;
                            dst_px[3] = a3;
                            (c0, c1, c2, c3) = (b0, b1, b2, b3);
                        }
                    } else if bpp == 3 {
                        let (mut a0, mut a1, mut a2) = (0u8, 0u8, 0u8);
                        let (mut c0, mut c1, mut c2) = (0u8, 0u8, 0u8);
                        for ((dst_px, src_px), prev_px) in cur.chunks_exact_mut(3).zip(src.chunks_exact(3)).zip(prev.chunks_exact(3)) {
                            let (b0, b1, b2) = (prev_px[0], prev_px[1], prev_px[2]);
                            a0 = src_px[0].wrapping_add(paeth(a0, b0, c0));
                            a1 = src_px[1].wrapping_add(paeth(a1, b1, c1));
                            a2 = src_px[2].wrapping_add(paeth(a2, b2, c2));
                            dst_px[0] = a0;
                            dst_px[1] = a1;
                            dst_px[2] = a2;
                            (c0, c1, c2) = (b0, b1, b2);
                        }
                    } else {
                        for x in 0..bpp {
                            cur[x] = src[x].wrapping_add(prev[x]);
                        }
                        for x in bpp..stride {
                            cur[x] = src[x].wrapping_add(paeth(cur[x - bpp], prev[x], prev[x - bpp]));
                        }
                    }
                }
            }
            _ => return Err(format!("invalid PNG filter {filt}")),
        }
    }

    let npix = w as usize * h as usize;
    let mut out_data: Vec<[f32; 4]> = Vec::with_capacity(npix);
    // SAFETY: `[f32; 4]` is Copy; `parallel_for(npix, ...)` below writes every pixel `0..npix` unconditionally.
    unsafe { out_data.set_len(npix); }
    let mut out = Tex2D { width: w, height: h, data: out_data };
    let lut8 = if decode_srgb { srgb8_to_linear_lut() } else { u8_to_linear_lut() };
    let lut16_ref: Option<&'static [f32; 65536]> = if bit_depth == 16 && decode_srgb {
        Some(srgb16_to_linear_lut())
    } else {
        None
    };
    let dst_p = out.data.as_mut_ptr() as usize;
    let recon_ref = &recon;
    crate::pool::parallel_for(npix, 4096, |p_beg, p_end| {
        let dst = dst_p as *mut [f32; 4];
        if bit_depth == 8 {
            match color_type {
                2 => {
                    for p in p_beg..p_end {
                        let base = p * 3;
                        unsafe {
                            *dst.add(p) = [
                                lut8[recon_ref[base] as usize],
                                lut8[recon_ref[base + 1] as usize],
                                lut8[recon_ref[base + 2] as usize],
                                1.0,
                            ];
                        }
                    }
                }
                6 => {
                    for p in p_beg..p_end {
                        let base = p * 4;
                        unsafe {
                            *dst.add(p) = [
                                lut8[recon_ref[base] as usize],
                                lut8[recon_ref[base + 1] as usize],
                                lut8[recon_ref[base + 2] as usize],
                                recon_ref[base + 3] as f32 * (1.0 / 255.0),
                            ];
                        }
                    }
                }
                0 => {
                    for p in p_beg..p_end {
                        let g = lut8[recon_ref[p] as usize];
                        unsafe { *dst.add(p) = [g, g, g, 1.0]; }
                    }
                }
                4 => {
                    for p in p_beg..p_end {
                        let base = p * 2;
                        let g = lut8[recon_ref[base] as usize];
                        let a = recon_ref[base + 1] as f32 * (1.0 / 255.0);
                        unsafe { *dst.add(p) = [g, g, g, a]; }
                    }
                }
                _ => {}
            }
        } else {
            const INV_65535: f32 = 1.0 / 65535.0;
            let read16 = |off: usize| -> u16 { u16::from_be_bytes([recon_ref[off], recon_ref[off + 1]]) };
            let conv16 = |raw16: u16| -> f32 {
                if let Some(lut) = lut16_ref {
                    lut[raw16 as usize]
                } else {
                    raw16 as f32 * INV_65535
                }
            };
            match color_type {
                6 => {
                    for p in p_beg..p_end {
                        let base = p * 8;
                        unsafe {
                            *dst.add(p) = [
                                conv16(read16(base)),
                                conv16(read16(base + 2)),
                                conv16(read16(base + 4)),
                                read16(base + 6) as f32 * INV_65535,
                            ];
                        }
                    }
                }
                2 => {
                    for p in p_beg..p_end {
                        let base = p * 6;
                        unsafe {
                            *dst.add(p) = [
                                conv16(read16(base)),
                                conv16(read16(base + 2)),
                                conv16(read16(base + 4)),
                                1.0,
                            ];
                        }
                    }
                }
                0 => {
                    for p in p_beg..p_end {
                        let g = conv16(read16(p * 2));
                        unsafe { *dst.add(p) = [g, g, g, 1.0]; }
                    }
                }
                4 => {
                    for p in p_beg..p_end {
                        let base = p * 4;
                        let g = conv16(read16(base));
                        let a = read16(base + 2) as f32 * INV_65535;
                        unsafe { *dst.add(p) = [g, g, g, a]; }
                    }
                }
                _ => {}
            }
        }
    });
    Ok(out)
}

// ============================================================================
// 2. OpenEXR (`.exr`) 16-bit Half-Float & 32-bit Float HDR + Arbitrary Custom Channels!
// ============================================================================

#[derive(Clone, Copy)]
enum ExrChannelSrc<'a> {
    Slice(&'a [f32]),
    Tex2D { data: &'a [[f32; 4]], stride: usize, rows: usize, comp: usize, flip_v: bool },
}

fn encode_exr_sources(
    width: u32,
    height: u32,
    channels: &[(&str, ExrChannelSrc<'_>)],
    use_half_float: bool,
) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let npix = (w as usize) * (h as usize);
    let ptype: i32 = if use_half_float { 1 } else { 2 }; // 1 = HALF, 2 = FLOAT
    let bpp: usize = if use_half_float { 2 } else { 4 };

    let mut out = Vec::with_capacity(npix * channels.len() * bpp + 512);
    // EXR Magic (0x01312f76 LE) + Version 2 (single-part scanline)
    out.extend_from_slice(&[0x76, 0x2F, 0x31, 0x01, 0x02, 0x00, 0x00, 0x00]);

    let write_attr = |buf: &mut Vec<u8>, name: &str, ty: &str, val: &[u8]| {
        buf.extend_from_slice(name.as_bytes()); buf.push(0);
        buf.extend_from_slice(ty.as_bytes()); buf.push(0);
        buf.extend_from_slice(&(val.len() as i32).to_le_bytes());
        buf.extend_from_slice(val);
    };

    // 1. `channels` attribute (alphabetically sorted by caller, required by OpenEXR spec!)
    let mut ch_list = Vec::new();
    for &(name, _) in channels {
        ch_list.extend_from_slice(name.as_bytes());
        ch_list.push(0);
        ch_list.extend_from_slice(&ptype.to_le_bytes());
        ch_list.extend_from_slice(&[0, 0, 0, 0]); // pLinear=0 + 3 reserved
        ch_list.extend_from_slice(&1i32.to_le_bytes()); // xSampling
        ch_list.extend_from_slice(&1i32.to_le_bytes()); // ySampling
    }
    ch_list.push(0); // End of chlist
    write_attr(&mut out, "channels", "chlist", &ch_list);

    // 2. Required standard EXR header attributes
    write_attr(&mut out, "compression", "compression", &[0u8]); // NO_COMPRESSION
    let mut bbox = [0u8; 16];
    bbox[0..4].copy_from_slice(&0i32.to_le_bytes());
    bbox[4..8].copy_from_slice(&0i32.to_le_bytes());
    bbox[8..12].copy_from_slice(&(w as i32 - 1).to_le_bytes());
    bbox[12..16].copy_from_slice(&(h as i32 - 1).to_le_bytes());
    write_attr(&mut out, "dataWindow", "box2i", &bbox);
    write_attr(&mut out, "displayWindow", "box2i", &bbox);
    write_attr(&mut out, "lineOrder", "lineOrder", &[0u8]); // INCREASING_Y
    write_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    let zero_v2 = [0u8; 8];
    write_attr(&mut out, "screenWindowCenter", "v2f", &zero_v2);
    write_attr(&mut out, "screenWindowWidth", "float", &1.0f32.to_le_bytes());
    out.push(0); // End of header

    // 3. Scanline offset table (`h` u64 byte offsets)
    let line_payload_bytes = (w as usize) * channels.len() * bpp;
    let line_block_bytes = 8 + line_payload_bytes;
    let first_line_off = (out.len() + (h as usize) * 8) as u64;
    for y in 0..h as u64 {
        out.extend_from_slice(&(first_line_off + y * line_block_bytes as u64).to_le_bytes());
    }

    // 4. Scanline data blocks (y: i32, payload_size: i32, then channel-planar scanline data in alphabetical order!)
    let payload_start = out.len();
    let total_payload = (h as usize) * line_block_bytes;
    out.reserve(total_payload);
    // SAFETY: `u8` is Copy; `parallel_for(h, ...)` below writes every byte of each scanline block `0..h`.
    unsafe { out.set_len(payload_start + total_payload); }
    let wu = w as usize;
    let out_p = out.as_mut_ptr() as usize;
    crate::pool::parallel_for(h as usize, 16, |y_beg, y_end| unsafe {
        let base_ptr = (out_p as *mut u8).add(payload_start);
        for y in y_beg..y_end {
            let block = std::slice::from_raw_parts_mut(base_ptr.add(y * line_block_bytes), line_block_bytes);
            block[0..4].copy_from_slice(&(y as i32).to_le_bytes());
            block[4..8].copy_from_slice(&(line_payload_bytes as i32).to_le_bytes());
            let mut pos = 8usize;
            for &(_, src) in channels {
                match src {
                    ExrChannelSrc::Slice(vals) => {
                        let row = y * wu;
                        if row + wu <= vals.len() {
                            let row_vals = &vals[row..row + wu];
                            if use_half_float {
                                for &v in row_vals {
                                    block[pos..pos + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
                                    pos += 2;
                                }
                            } else {
                                #[cfg(target_endian = "little")]
                                {
                                    let byte_len = wu * 4;
                                    let src_bytes = std::slice::from_raw_parts(row_vals.as_ptr().cast::<u8>(), byte_len);
                                    block[pos..pos + byte_len].copy_from_slice(src_bytes);
                                    pos += byte_len;
                                }
                                #[cfg(not(target_endian = "little"))]
                                for &v in row_vals {
                                    block[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                                    pos += 4;
                                }
                            }
                        } else if use_half_float {
                            for x in 0..wu {
                                let v = vals.get(row + x).copied().unwrap_or(0.0);
                                block[pos..pos + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
                                pos += 2;
                            }
                        } else {
                            for x in 0..wu {
                                let v = vals.get(row + x).copied().unwrap_or(0.0);
                                block[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                                pos += 4;
                            }
                        }
                    }
                    ExrChannelSrc::Tex2D { data, stride, rows, comp, flip_v } => {
                        let src_y = if flip_v { rows.saturating_sub(1).saturating_sub(y) } else { y };
                        let row = src_y * stride;
                        if row + wu <= data.len() {
                            let row_data = &data[row..row + wu];
                            if use_half_float {
                                let byte_len = wu * 2;
                                for (dst2, p) in block[pos..pos + byte_len].chunks_exact_mut(2).zip(row_data) {
                                    dst2.copy_from_slice(&f32_to_f16(p[comp]).to_le_bytes());
                                }
                                pos += byte_len;
                            } else {
                                let byte_len = wu * 4;
                                for (dst4, p) in block[pos..pos + byte_len].chunks_exact_mut(4).zip(row_data) {
                                    dst4.copy_from_slice(&p[comp].to_le_bytes());
                                }
                                pos += byte_len;
                            }
                        } else if use_half_float {
                            for x in 0..wu {
                                let v = data.get(row + x).map_or(0.0, |p| p[comp]);
                                block[pos..pos + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
                                pos += 2;
                            }
                        } else {
                            for x in 0..wu {
                                let v = data.get(row + x).map_or(0.0, |p| p[comp]);
                                block[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                                pos += 4;
                            }
                        }
                    }
                }
            }
        }
    });
    out
}

/// Encodes one or more named channels (`BTreeMap<String, Vec<f32>>` of `width * height` floats) into a standard
/// **OpenEXR 2.0** scanline file (`use_half_float = true` -> `HALF` 16f, `false` -> `FLOAT` 32f)!
/// Readable by Blender, Nuke, Houdini, Photoshop, and `decode_exr_channels`!
pub fn encode_exr_channels(
    width: u32,
    height: u32,
    channels: &BTreeMap<String, Vec<f32>>,
    use_half_float: bool,
) -> Vec<u8> {
    let sources: Vec<(&str, ExrChannelSrc<'_>)> = channels
        .iter()
        .map(|(name, vals)| (name.as_str(), ExrChannelSrc::Slice(vals.as_slice())))
        .collect();
    encode_exr_sources(width, height, &sources, use_half_float)
}

/// Encodes a single `Tex2D` (RGBA) directly as an OpenEXR 16-bit half-float or 32-bit float HDR image!
pub fn encode_exr_tex2d(tex: &Tex2D, use_half_float: bool) -> Vec<u8> {
    let stride = tex.width.max(1) as usize;
    let rows = tex.data.len() / stride;
    let make = |comp: usize| ExrChannelSrc::Tex2D { data: &tex.data, stride, rows, comp, flip_v: false };
    let sources = [("A", make(3)), ("B", make(2)), ("G", make(1)), ("R", make(0))];
    encode_exr_sources(tex.width, tex.height, &sources, use_half_float)
}

/// Encodes an entire `PbrTextureSet` — **including ALL arbitrary Custom Channels** — into a single Multi-Channel OpenEXR!
/// The set keeps V = 0 in its first row; the file keeps the top of the image (V = 1) there.
pub fn encode_exr_pbr_set(set: &PbrTextureSet, depth: ColorDepth) -> Vec<u8> {
    let use_half = matches!(depth, ColorDepth::F16Half);
    let w = set.base_color.width;
    let h = set.base_color.height;
    let mut ch: BTreeMap<String, ExrChannelSrc<'_>> = BTreeMap::new();
    fn tex_src<'a>(tex: &'a Tex2D, comp: usize) -> ExrChannelSrc<'a> {
        let stride = tex.width.max(1) as usize;
        let rows = tex.data.len() / stride;
        ExrChannelSrc::Tex2D { data: &tex.data, stride, rows, comp, flip_v: true }
    }
    fn insert_rgba<'a>(ch: &mut BTreeMap<String, ExrChannelSrc<'a>>, prefix: &str, tex: &'a Tex2D) {
        if prefix.is_empty() {
            ch.insert("R".into(), tex_src(tex, 0));
            ch.insert("G".into(), tex_src(tex, 1));
            ch.insert("B".into(), tex_src(tex, 2));
            ch.insert("A".into(), tex_src(tex, 3));
        } else {
            ch.insert(format!("{prefix}.R"), tex_src(tex, 0));
            ch.insert(format!("{prefix}.G"), tex_src(tex, 1));
            ch.insert(format!("{prefix}.B"), tex_src(tex, 2));
            ch.insert(format!("{prefix}.A"), tex_src(tex, 3));
        }
    }
    insert_rgba(&mut ch, "", &set.base_color);
    insert_rgba(&mut ch, "normal", &set.normal);
    insert_rgba(&mut ch, "emissive", &set.emissive);
    ch.insert("metallic.Y".into(), tex_src(&set.metallic, 0));
    ch.insert("roughness.Y".into(), tex_src(&set.roughness, 0));
    ch.insert("height.Y".into(), tex_src(&set.height, 0));
    ch.insert("ao.Y".into(), tex_src(&set.ao, 0));
    for (name, ctex) in &set.custom {
        insert_rgba(&mut ch, name, ctex);
    }
    let sources: Vec<(&str, ExrChannelSrc<'_>)> = ch.iter().map(|(k, &v)| (k.as_str(), v)).collect();
    encode_exr_sources(w, h, &sources, use_half)
}

/// Decodes a scanline uncompressed OpenEXR (`.exr`, `HALF` 16f or `FLOAT` 32f, arbitrary custom channels)!
pub fn decode_exr_channels(bytes: &[u8]) -> Result<(u32, u32, BTreeMap<String, Vec<f32>>), String> {
    if bytes.len() < 16 || &bytes[0..4] != &[0x76, 0x2F, 0x31, 0x01] {
        return Err("invalid OpenEXR magic".into());
    }
    let mut pos = 8usize;
    let read_cstr = |b: &[u8], p: &mut usize| -> Result<String, String> {
        let s = *p;
        while *p < b.len() && b[*p] != 0 { *p += 1; }
        if *p >= b.len() { return Err("unterminated EXR string".into()); }
        let out = String::from_utf8_lossy(&b[s..*p]).to_string();
        *p += 1;
        Ok(out)
    };

    let mut ch_meta: Vec<(String, i32)> = Vec::new();
    let mut data_win = [0i32; 4];
    let mut compression = 0u8;

    while pos < bytes.len() {
        if bytes[pos] == 0 { pos += 1; break; }
        let name = read_cstr(bytes, &mut pos)?;
        let _ty = read_cstr(bytes, &mut pos)?;
        if pos + 4 > bytes.len() { return Err("truncated EXR attr size".into()); }
        let sz_i = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        if sz_i < 0 { return Err("negative EXR attr size".into()); }
        let sz = sz_i as usize;
        pos += 4;
        if pos.checked_add(sz).is_none_or(|end| end > bytes.len()) { return Err("truncated EXR attr payload".into()); }
        let val = &bytes[pos..pos + sz];
        match name.as_str() {
            "channels" => {
                let mut cp = 0usize;
                while cp < val.len() && val[cp] != 0 {
                    let cname = read_cstr(val, &mut cp)?;
                    if cp + 16 > val.len() { break; }
                    let ptype = i32::from_le_bytes(val[cp..cp + 4].try_into().unwrap());
                    cp += 16;
                    ch_meta.push((cname, ptype));
                }
            }
            "dataWindow" if sz >= 16 => {
                for k in 0..4 { data_win[k] = i32::from_le_bytes(val[k * 4..k * 4 + 4].try_into().unwrap()); }
            }
            "compression" if sz >= 1 => compression = val[0],
            _ => {}
        }
        pos += sz;
    }
    if compression != 0 {
        return Err(format!("EXR compression mode {compression} not supported (use uncompressed scanline)"));
    }
    let w64 = (data_win[2] as i64) - (data_win[0] as i64) + 1;
    let h64 = (data_win[3] as i64) - (data_win[1] as i64) + 1;
    if w64 <= 0 || h64 <= 0 || w64 > 32768 || h64 > 32768 || ch_meta.is_empty() {
        return Err("empty or invalid EXR dimensions or channels".into());
    }
    let (w, h) = (w64 as u32, h64 as u32);
    let wu = w as usize;
    let hu = h as usize;
    let npix = wu * hu;

    let mut expected_row_bytes = 0usize;
    let mut ptypes: Vec<i32> = Vec::with_capacity(ch_meta.len());
    for &(_, ptype) in &ch_meta {
        let ch_bytes = match ptype {
            1 => wu.checked_mul(2),
            0 | 2 => wu.checked_mul(4),
            _ => return Err(format!("unknown EXR pixel type {ptype}")),
        }
        .ok_or_else(|| "EXR scanline size overflow".to_string())?;
        expected_row_bytes = expected_row_bytes
            .checked_add(ch_bytes)
            .ok_or_else(|| "EXR scanline size overflow".to_string())?;
        ptypes.push(ptype);
    }

    if pos.checked_add(hu * 8).is_none_or(|end| end > bytes.len()) { return Err("truncated EXR offset table".into()); }
    let mut scanlines: Vec<(usize, usize)> = Vec::with_capacity(hu);
    let mut seen_row = vec![false; hu];
    let mut all_unique = true;
    for row_i in 0..hu {
        let off = u64::from_le_bytes(bytes[pos + row_i * 8..pos + row_i * 8 + 8].try_into().unwrap()) as usize;
        if off.checked_add(8).is_none_or(|end| end > bytes.len()) { return Err("truncated EXR scanline header".into()); }
        let y_coord = (i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as i64) - (data_win[1] as i64);
        let payload_i = i32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
        if payload_i < 0 { return Err("negative EXR scanline payload".into()); }
        let payload_sz = payload_i as usize;
        if y_coord < 0
            || y_coord >= h as i64
            || payload_sz < expected_row_bytes
            || off.checked_add(8).and_then(|v| v.checked_add(payload_sz)).is_none_or(|end| end > bytes.len())
        {
            return Err("invalid EXR scanline bounds".into());
        }
        let yu = y_coord as usize;
        if seen_row[yu] {
            all_unique = false;
        } else {
            seen_row[yu] = true;
        }
        scanlines.push((off + 8, yu));
    }

    let mut out_chs: Vec<Vec<f32>> = if all_unique {
        (0..ch_meta.len())
            .map(|_| {
                let mut v = Vec::with_capacity(npix);
                // SAFETY: `f32` is Copy; `all_unique` guarantees every row `0..hu` is written exactly once below.
                unsafe { v.set_len(npix); }
                v
            })
            .collect()
    } else {
        vec![vec![0.0f32; npix]; ch_meta.len()]
    };

    if all_unique && npix >= 4096 {
        let ch_ptrs: Vec<usize> = out_chs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let ch_ptrs_ref = &ch_ptrs;
        let ptypes_ref = &ptypes;
        let scan_ref = &scanlines;
        crate::pool::parallel_for(hu, 16, |r_beg, r_end| unsafe {
            for r in r_beg..r_end {
                let (mut dp, yu) = scan_ref[r];
                let row_base = yu * wu;
                for (ci, &ptype) in ptypes_ref.iter().enumerate() {
                    let dst = (ch_ptrs_ref[ci] as *mut f32).add(row_base);
                    match ptype {
                        1 => {
                            for x in 0..wu {
                                let bits = u16::from_le_bytes([bytes[dp], bytes[dp + 1]]);
                                *dst.add(x) = f16_to_f32(bits);
                                dp += 2;
                            }
                        }
                        2 => {
                            #[cfg(target_endian = "little")]
                            {
                                let byte_len = wu * 4;
                                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(dp), dst.cast::<u8>(), byte_len);
                                dp += byte_len;
                            }
                            #[cfg(not(target_endian = "little"))]
                            for x in 0..wu {
                                *dst.add(x) = f32::from_le_bytes(bytes[dp..dp + 4].try_into().unwrap());
                                dp += 4;
                            }
                        }
                        _ => {
                            for x in 0..wu {
                                *dst.add(x) = u32::from_le_bytes(bytes[dp..dp + 4].try_into().unwrap()) as f32;
                                dp += 4;
                            }
                        }
                    }
                }
            }
        });
    } else {
        for &(mut dp, yu) in &scanlines {
            let row_base = yu * wu;
            for (ci, &ptype) in ptypes.iter().enumerate() {
                match ptype {
                    1 => {
                        for x in 0..wu {
                            let bits = u16::from_le_bytes([bytes[dp], bytes[dp + 1]]);
                            out_chs[ci][row_base + x] = f16_to_f32(bits);
                            dp += 2;
                        }
                    }
                    2 => {
                        #[cfg(target_endian = "little")]
                        {
                            let byte_len = wu * 4;
                            // SAFETY: `expected_row_bytes` verified `dp + byte_len <= bytes.len()` and `row_base + wu <= out_chs[ci].len()`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr().add(dp),
                                    out_chs[ci].as_mut_ptr().add(row_base).cast::<u8>(),
                                    byte_len,
                                );
                            }
                            dp += byte_len;
                        }
                        #[cfg(not(target_endian = "little"))]
                        for x in 0..wu {
                            out_chs[ci][row_base + x] = f32::from_le_bytes(bytes[dp..dp + 4].try_into().unwrap());
                            dp += 4;
                        }
                    }
                    _ => {
                        for x in 0..wu {
                            out_chs[ci][row_base + x] = u32::from_le_bytes(bytes[dp..dp + 4].try_into().unwrap()) as f32;
                            dp += 4;
                        }
                    }
                }
            }
        }
    }

    let mut map = BTreeMap::new();
    for ((name, _), data) in ch_meta.into_iter().zip(out_chs.into_iter()) {
        map.insert(name, data);
    }
    Ok((w, h, map))
}

/// Decodes RGBA channels from an OpenEXR file directly into an HDR `Tex2D`!
pub fn decode_exr_tex2d(bytes: &[u8]) -> Result<Tex2D, String> {
    let (w, h, ch) = decode_exr_channels(bytes)?;
    let n = (w as usize) * (h as usize);
    let r = ch.get("R").or_else(|| ch.get("Y")).map(Vec::as_slice);
    let g = ch.get("G").map(Vec::as_slice).or(r);
    let b = ch.get("B").map(Vec::as_slice).or(r);
    let a = ch.get("A").map(Vec::as_slice);
    let mut data: Vec<[f32; 4]> = Vec::with_capacity(n);
    // SAFETY: `[f32; 4]` is Copy; `parallel_for(n, ...)` writes every pixel `0..n` unconditionally.
    unsafe { data.set_len(n); }
    let dst_p = data.as_mut_ptr() as usize;
    match (r, g, b, a) {
        (Some(rs), Some(gs), Some(bs), Some(as_)) if rs.len() >= n && gs.len() >= n && bs.len() >= n && as_.len() >= n => {
            crate::pool::parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    *dst.add(i) = [rs[i], gs[i], bs[i], as_[i]];
                }
            });
        }
        (Some(rs), Some(gs), Some(bs), None) if rs.len() >= n && gs.len() >= n && bs.len() >= n => {
            crate::pool::parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    *dst.add(i) = [rs[i], gs[i], bs[i], 1.0];
                }
            });
        }
        _ => {
            crate::pool::parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    *dst.add(i) = [
                        r.and_then(|v| v.get(i).copied()).unwrap_or(0.0),
                        g.and_then(|v| v.get(i).copied()).unwrap_or(0.0),
                        b.and_then(|v| v.get(i).copied()).unwrap_or(0.0),
                        a.and_then(|v| v.get(i).copied()).unwrap_or(1.0),
                    ];
                }
            });
        }
    }
    Ok(Tex2D { width: w, height: h, data })
}

// ============================================================================
// 3. Radiance HDR (`.hdr` RGBE) & TGA (24/32-bit)
// ============================================================================

/// Encodes an unclamped HDR `Tex2D` into **Radiance `.hdr` (RGBE)** format!
pub fn encode_hdr_rgbe(tex: &Tex2D) -> Vec<u8> {
    let mut out = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {} +X {}\n", tex.height, tex.width).into_bytes();
    let hdr_len = out.len();
    let n = tex.data.len();
    out.reserve(n * 4);
    // SAFETY: `u8` is Copy; `parallel_for(n, ...)` writes all `4` bytes for every pixel `0..n`.
    unsafe { out.set_len(hdr_len + n * 4); }
    let dst_p = out.as_mut_ptr() as usize;
    let src = &tex.data;
    crate::pool::parallel_for(n, 4096, |s, e| unsafe {
        let dst = (dst_p as *mut u8).add(hdr_len);
        for i in s..e {
            let px = src[i];
            let r = px[0].max(0.0);
            let g = px[1].max(0.0);
            let b = px[2].max(0.0);
            let max_c = r.max(g).max(b);
            let base = i * 4;
            if max_c < 1e-32 {
                *dst.add(base) = 0;
                *dst.add(base + 1) = 0;
                *dst.add(base + 2) = 0;
                *dst.add(base + 3) = 0;
            } else if max_c.is_finite() {
                // `max_c >= 1e-32` is a normal positive `f32`, so raw exponent lies in `21..=254`:
                // `exp = floor(log2(max_c)) + 1 = raw_exp - 126` and `2^(-exp) * 256 = 2^(261 - raw_exp - 127)`.
                let raw_exp = ((max_c.to_bits() >> 23) & 0xFF) as i32;
                let exp = raw_exp - 126;
                let scale = f32::from_bits(((261 - raw_exp) as u32) << 23);
                *dst.add(base) = (r * scale).clamp(0.0, 255.0) as u8;
                *dst.add(base + 1) = (g * scale).clamp(0.0, 255.0) as u8;
                *dst.add(base + 2) = (b * scale).clamp(0.0, 255.0) as u8;
                *dst.add(base + 3) = (exp + 128).clamp(0, 255) as u8;
            } else {
                let exp = max_c.log2().floor() as i32 + 1;
                let scale = 2.0f32.powi(-exp) * 256.0;
                *dst.add(base) = (r * scale).clamp(0.0, 255.0) as u8;
                *dst.add(base + 1) = (g * scale).clamp(0.0, 255.0) as u8;
                *dst.add(base + 2) = (b * scale).clamp(0.0, 255.0) as u8;
                *dst.add(base + 3) = (exp + 128).clamp(0, 255) as u8;
            }
        }
    });
    out
}

/// Decodes both uncompressed AND New-Style RLE **Radiance `.hdr` (RGBE)** images into unclamped HDR `Tex2D`!
pub fn decode_hdr_rgbe(bytes: &[u8]) -> Result<Tex2D, String> {
    let mut pos = 0usize;
    let mut w = 0u32;
    let mut h = 0u32;
    let mut past_blank = false;
    while pos < bytes.len() {
        let line_start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' { pos += 1; }
        let line = String::from_utf8_lossy(&bytes[line_start..pos]).trim().to_string();
        if pos < bytes.len() { pos += 1; }
        if !past_blank {
            if line.is_empty() { past_blank = true; }
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() >= 4 {
            h = toks[1].parse().unwrap_or(0);
            w = toks[3].parse().unwrap_or(0);
        }
        break;
    }
    if w == 0 || h == 0 || w > 32768 || h > 32768 {
        return Err("invalid Radiance HDR dimensions".into());
    }
    let npix = (w as usize) * (h as usize);
    let mut data: Vec<[f32; 4]> = Vec::with_capacity(npix);
    // SAFETY: `[f32; 4]` is Copy; every row `0..h` below writes all `w` pixels before returning.
    unsafe { data.set_len(npix); }
    let mut tex = Tex2D { width: w, height: h, data };
    let wu = w as usize;
    let mut planes: Option<[Vec<u8>; 4]> = None;
    let exp_lut: [f32; 256] = std::array::from_fn(|e| if e == 0 { 0.0 } else { 2.0f32.powi(e as i32 - 128 - 8) });
    for y in 0..h as usize {
        if pos + 4 > bytes.len() {
            return Err("truncated Radiance HDR scanline".into());
        }
        let is_new_rle = w >= 8
            && w <= 0x7fff
            && bytes[pos] == 2
            && bytes[pos + 1] == 2
            && (((bytes[pos + 2] as u32) << 8) | bytes[pos + 3] as u32) == w;
        let row_dst = &mut tex.data[y * wu..(y + 1) * wu];
        if is_new_rle {
            pos += 4;
            let planes = planes.get_or_insert_with(|| [vec![0u8; wu], vec![0u8; wu], vec![0u8; wu], vec![0u8; wu]]);
            for plane in planes.iter_mut() {
                let mut x = 0usize;
                while x < wu {
                    if pos >= bytes.len() { return Err("truncated HDR RLE stream".into()); }
                    let code = bytes[pos];
                    pos += 1;
                    if code > 128 {
                        let count = (code - 128) as usize;
                        if pos >= bytes.len() || x + count > wu { return Err("invalid HDR RLE run".into()); }
                        let val = bytes[pos];
                        pos += 1;
                        plane[x..x + count].fill(val);
                        x += count;
                    } else {
                        let count = code as usize;
                        if count == 0 || pos + count > bytes.len() || x + count > wu { return Err("invalid HDR RLE literal".into()); }
                        plane[x..x + count].copy_from_slice(&bytes[pos..pos + count]);
                        pos += count;
                        x += count;
                    }
                }
            }
            let [pr, pg, pb, pe] = planes;
            for x in 0..wu {
                let e = pe[x];
                if e == 0 {
                    row_dst[x] = [0.0, 0.0, 0.0, 1.0];
                } else {
                    let f = exp_lut[e as usize];
                    row_dst[x] = [(pr[x] as f32 + 0.5) * f, (pg[x] as f32 + 0.5) * f, (pb[x] as f32 + 0.5) * f, 1.0];
                }
            }
        } else {
            let row_bytes = wu * 4;
            if pos + row_bytes > bytes.len() {
                return Err("truncated uncompressed Radiance HDR scanline".into());
            }
            let src = &bytes[pos..pos + row_bytes];
            pos += row_bytes;
            for (dst, b) in row_dst.iter_mut().zip(src.chunks_exact(4)) {
                if b[3] == 0 {
                    *dst = [0.0, 0.0, 0.0, 1.0];
                } else {
                    let f = exp_lut[b[3] as usize];
                    *dst = [(b[0] as f32 + 0.5) * f, (b[1] as f32 + 0.5) * f, (b[2] as f32 + 0.5) * f, 1.0];
                }
            }
        }
    }
    Ok(tex)
}

/// Encodes `Tex2D` as a standard 32-bit uncompressed **TGA** (BGRA, top-left origin)!
pub fn encode_tga(tex: &Tex2D, srgb: bool) -> Vec<u8> {
    let n = tex.data.len();
    let mut out = Vec::with_capacity(18 + n * 4);
    let mut hdr = [0u8; 18];
    hdr[2] = 2; // uncompressed true-color
    hdr[12..14].copy_from_slice(&(tex.width as u16).to_le_bytes());
    hdr[14..16].copy_from_slice(&(tex.height as u16).to_le_bytes());
    hdr[16] = 32;
    hdr[17] = 0x28; // top-left origin + 8-bit alpha
    out.extend_from_slice(&hdr);
    // SAFETY: `u8` is Copy; `parallel_for(n, ...)` writes all 4 bytes for every pixel `0..n`.
    unsafe { out.set_len(18 + n * 4); }
    let dst_p = out.as_mut_ptr() as usize;
    let src = &tex.data;
    crate::pool::parallel_for(n, 4096, |s, e| unsafe {
        let dst = (dst_p as *mut u8).add(18);
        if srgb {
            for i in s..e {
                let px = src[i];
                let base = i * 4;
                *dst.add(base) = (linear_to_srgb_lut(px[2]) * 255.0 + 0.5) as u8;
                *dst.add(base + 1) = (linear_to_srgb_lut(px[1]) * 255.0 + 0.5) as u8;
                *dst.add(base + 2) = (linear_to_srgb_lut(px[0]) * 255.0 + 0.5) as u8;
                *dst.add(base + 3) = (px[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        } else {
            for i in s..e {
                let px = src[i];
                let base = i * 4;
                *dst.add(base) = (px[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                *dst.add(base + 1) = (px[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                *dst.add(base + 2) = (px[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                *dst.add(base + 3) = (px[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    });
    out
}

/// Decodes a 24-bit or 32-bit uncompressed (Type 2) OR RLE (Type 10) **TGA** into `Tex2D`!
pub fn decode_tga(bytes: &[u8], decode_srgb: bool) -> Result<Tex2D, String> {
    if bytes.len() < 18 || (bytes[2] != 2 && bytes[2] != 10) { return Err("unsupported TGA header".into()); }
    let is_rle = bytes[2] == 10;
    let id_len = bytes[0] as usize;
    let w = u16::from_le_bytes([bytes[12], bytes[13]]) as u32;
    let h = u16::from_le_bytes([bytes[14], bytes[15]]) as u32;
    let bpp = bytes[16] as usize / 8;
    let top_origin = (bytes[17] & 0x20) != 0;
    let start = 18 + id_len;
    if (bpp != 3 && bpp != 4) || w == 0 || h == 0 || w > 32768 || h > 32768 || start > bytes.len() {
        return Err("invalid or truncated TGA payload".into());
    }
    let total_pix = (w as usize) * (h as usize);
    let owned_raw;
    let raw: &[u8] = if !is_rle {
        if start + total_pix * bpp > bytes.len() {
            return Err("truncated uncompressed TGA payload".into());
        }
        &bytes[start..start + total_pix * bpp]
    } else {
        let mut decoded = Vec::with_capacity(total_pix * bpp);
        let mut p = start;
        while decoded.len() < total_pix * bpp {
            if p >= bytes.len() { return Err("truncated RLE TGA".into()); }
            let hdr = bytes[p];
            p += 1;
            let count = (hdr & 0x7F) as usize + 1;
            if (hdr & 0x80) != 0 {
                if p + bpp > bytes.len() { return Err("truncated RLE TGA packet".into()); }
                for _ in 0..count {
                    if decoded.len() + bpp <= total_pix * bpp {
                        decoded.extend_from_slice(&bytes[p..p + bpp]);
                    }
                }
                p += bpp;
            } else {
                let nbytes = count * bpp;
                if p + nbytes > bytes.len() { return Err("truncated RLE TGA raw packet".into()); }
                let take = nbytes.min(total_pix * bpp - decoded.len());
                decoded.extend_from_slice(&bytes[p..p + take]);
                p += nbytes;
            }
        }
        owned_raw = decoded;
        &owned_raw
    };
    let mut data: Vec<[f32; 4]> = Vec::with_capacity(total_pix);
    // SAFETY: `[f32; 4]` is Copy; `parallel_for(h, ...)` below writes every pixel `0..total_pix`.
    unsafe { data.set_len(total_pix); }
    const INV_255: f32 = 1.0 / 255.0;
    let lut8 = if decode_srgb { srgb8_to_linear_lut() } else { u8_to_linear_lut() };
    let wu = w as usize;
    let hu = h as usize;
    let dst_p = data.as_mut_ptr() as usize;
    crate::pool::parallel_for(hu, 16, |y_beg, y_end| unsafe {
        let dst = dst_p as *mut [f32; 4];
        if bpp == 4 {
            for y in y_beg..y_end {
                let dst_y = if top_origin { y } else { hu - 1 - y };
                let dst_row = dst_y * wu;
                let src_row = y * wu * 4;
                for x in 0..wu {
                    let off = src_row + x * 4;
                    *dst.add(dst_row + x) = [
                        lut8[raw[off + 2] as usize],
                        lut8[raw[off + 1] as usize],
                        lut8[raw[off] as usize],
                        raw[off + 3] as f32 * INV_255,
                    ];
                }
            }
        } else {
            for y in y_beg..y_end {
                let dst_y = if top_origin { y } else { hu - 1 - y };
                let dst_row = dst_y * wu;
                let src_row = y * wu * 3;
                for x in 0..wu {
                    let off = src_row + x * 3;
                    *dst.add(dst_row + x) = [
                        lut8[raw[off + 2] as usize],
                        lut8[raw[off + 1] as usize],
                        lut8[raw[off] as usize],
                        1.0,
                    ];
                }
            }
        }
    });
    Ok(Tex2D { width: w, height: h, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dithering_changes_only_what_would_have_bands() {
        let even = Tex2D::new(16, 16, [0.123, 0.456, 0.789, 1.0]);
        assert_eq!(even.pack_rgba8_dithered(true, true), even.pack_rgba8(true));
        let mut exact = Tex2D::new(256, 2, [0.0, 0.0, 0.0, 1.0]);
        exact.data.iter_mut().enumerate().for_each(|(i, px)| px[..3].fill((i % 256) as f32 / 255.0));
        assert_eq!(exact.pack_rgba8_dithered(false, true), exact.pack_rgba8(false));
        let mut slow = Tex2D::new(256, 2, [0.0, 0.0, 0.0, 1.0]);
        slow.data.iter_mut().enumerate().for_each(|(i, px)| px[..3].fill(0.5 + (i % 256) as f32 / 25500.0));
        assert_ne!(slow.pack_rgba8_dithered(false, true), slow.pack_rgba8(false));
        // Half floats turn a slower one into wide steps, which are no even areas either.
        let mut slower = Tex2D::new(64, 1024, [0.0, 0.0, 0.0, 1.0]);
        for (i, px) in slower.data.iter_mut().enumerate() {
            px[..3].fill(f16_to_f32(f32_to_f16(0.5 + (i / 64) as f32 / 1023.0 * 2.0 / 255.0)));
        }
        let packed = slower.pack_rgba8_dithered(false, true);
        for y in (0..1024).step_by(16) {
            let mean = |of: &dyn Fn(usize) -> f32| (y * 64..(y + 16) * 64).map(of).sum::<f32>() / 1024.0;
            let (is, was) = (mean(&|i| f32::from(packed[i * 4])), mean(&|i| slower.data[i][0] * 255.0));
            assert!((is - was).abs() < 0.12, "Row {y} is {is} instead of {was}");
        }
    }

    #[test]
    fn png_keeps_every_number() {
        // Smooth, noisy and even rows, so that every filter and kind of block has its turn.
        let (width, height) = (97u32, 60u32);
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65535.0
        };
        let mut tex = Tex2D::new(width, height, [0.25, 0.5, 0.75, 1.0]);
        for (i, px) in tex.data.iter_mut().enumerate() {
            let (x, y) = (i as u32 % width, i as u32 / width);
            match y / 20 {
                0 => *px = [x as f32 / 96.0, y as f32 / 60.0, 0.5, (x + y) as f32 / 160.0],
                1 => *px = [noise(), noise(), noise(), noise()],
                _ => {}
            }
        }
        for (pixels, kept) in [(PngPixels::Gray, 1), (PngPixels::Rgb, 3), (PngPixels::Rgba, 4)] {
            for fine in [false, true] {
                for srgb in [false, true] {
                    let back = decode_png(&encode_png_as(&tex, pixels, fine, srgb, false), srgb).unwrap();
                    assert_eq!((back.width, back.height), (width, height));
                    let numbers = |tex: &Tex2D| -> Vec<u16> {
                        if fine { tex.pack_rgba16_unorm(srgb) } else { tex.pack_rgba8_dithered(srgb, false).into_iter().map(u16::from).collect() }
                    };
                    let (sent, found) = (numbers(&tex), numbers(&back));
                    assert!(sent.chunks(4).zip(found.chunks(4)).all(|(a, b)| a[..kept] == b[..kept]), "{kept} numbers, fine: {fine}, sRGB: {srgb}");
                }
            }
        }
    }

    #[test]
    fn zlib_decode_handles_stored_rle_and_short_period_overlapping_matches() {
        // Stored blocks roundtrip (multi-block > 65535 bytes)
        let stored_src: Vec<u8> = (0..70_000usize).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        assert_eq!(zlib_decode(&zlib_encode_stored(&stored_src)).unwrap(), stored_src);

        // RLE (dist == 1) and short-period overlapping matches (dist == 3, dist == 5)
        let mut pat = Vec::new();
        pat.resize(4096, 0xAB);
        for _ in 0..500 { pat.extend_from_slice(&[1, 2, 3]); }
        for _ in 0..400 { pat.extend_from_slice(&[10, 20, 30, 40, 50]); }
        assert_eq!(zlib_decode(&zlib_encode(&pat)).unwrap(), pat);
    }
}
