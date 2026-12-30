//! Writes lossless WebP pictures (VP8L, RFC 9649).
//!
//! A picture of up to 256 colours becomes numbers of a palette where that is smaller. Any other is predicted from the pixels
//! around each one, tile by tile, and the differences are written with codes that suit the parts of the picture. The result
//! does not depend on the number of threads.

use crate::deflate::parallel_map;
use crate::material_graph::Tex2D;
use crate::pool::map_parts;
use crate::webp_io::{CODE_LENGTH_ORDER, DISTANCE_MAP, avg2, bit_reverse, clamp_add_sub_full, clamp_add_sub_half, select_predictor};

/// The longest side that the format allows.
pub(crate) const MAX_SIDE: u32 = 16384;
const BLACK: u32 = 0xFF00_0000;
const LENGTHS: usize = 24;
const GREENS: usize = 256 + LENGTHS;
const DISTANCES: usize = 40;

/// How many pixels are searched for repetitions at a time, and how far back.
const PIECE: usize = 1 << 17;
const WINDOW: usize = 1 << 16;
const HASH_BITS: u32 = 15;
const TRIES: usize = 4;
const MAX_MATCH: usize = 4096;
/// A match of this length is taken without looking for a better one.
const GOOD_MATCH: usize = 128;

/// Parts of the picture with codes of their own: the side of a tile is 2 to this power, and there are so many sets of codes.
const GROUP_BITS: u32 = 6;
const GROUPS: usize = 24;

/// A lossless WebP file of a texture. `srgb` turns its colours from linear light into sRGB.
pub fn encode_webp_lossless(tex: &Tex2D, srgb: bool) -> Vec<u8> {
    encode_webp_rgba8(tex.width, tex.height, &tex.pack_rgba8(srgb))
}

/// A lossless WebP file of rows of RGBA, whose sides are at most [`MAX_SIDE`].
pub(crate) fn encode_webp_rgba8(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let (w, h) = (width.clamp(1, MAX_SIDE) as usize, height.clamp(1, MAX_SIDE) as usize);
    let given = rgba.len() / 4;
    let mut pixels = map_parts(given.min(w * h), PIECE, |part| {
        rgba[part.start * 4..part.end * 4].chunks_exact(4).map(|px| u32::from_be_bytes([px[3], px[0], px[1], px[2]])).collect()
    });
    pixels.resize(w * h, BLACK);
    let mut head = BitWriter::with_capacity(16);
    head.write_bits(0x2F, 8);
    head.write_bits(w as u32 - 1, 14);
    head.write_bits(h as u32 - 1, 14);
    head.write_bits(u32::from(pixels.iter().any(|px| px >> 24 != 0xFF)), 1);
    head.write_bits(0, 3);
    let head = head.finish();

    let mut body = predicted(&pixels, w, h);
    if let Some(palette) = palette_of(&pixels) {
        let other = with_palette(&pixels, w, h, &palette);
        if other.len() < body.len() {
            body = other;
        }
    }
    let length = head.len() + body.len();
    let pad = length & 1;
    let mut out = Vec::with_capacity(20 + length + pad);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((12 + length + pad) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBPVP8L");
    out.extend_from_slice(&(length as u32).to_le_bytes());
    out.extend_from_slice(&head);
    out.extend_from_slice(&body);
    out.resize(20 + length + pad, 0);
    out
}

// The head of the stream is 40 bits long, so what follows can be made apart from it.

fn with_palette(pixels: &[u32], w: usize, h: usize, palette: &[u32]) -> Vec<u8> {
    let mut out = BitWriter::with_capacity(pixels.len() / 4 + 64);
    out.write_bits(1, 1);
    out.write_bits(3, 2);
    out.write_bits(palette.len() as u32 - 1, 8);
    let steps: Vec<u32> = palette.iter().enumerate().map(|(i, &px)| if i == 0 { px } else { sub_pixels(px, palette[i - 1]) }).collect();
    write_image(&mut out, &steps, steps.len(), false);
    let packed_bits = match palette.len() {
        ..=2 => 3,
        3..=4 => 2,
        5..=16 => 1,
        _ => 0,
    };
    let (each, bits) = (1usize << packed_bits, 8u32 >> packed_bits);
    let out_w = w.div_ceil(each);
    let numbers: Vec<u32> = if pixels.len() >= 16_384 && h >= 16 {
        let mut out_nums: Vec<u32> = Vec::with_capacity(out_w * h);
        // SAFETY: `u32` is Copy; `parallel_for(h, ...)` below writes every slot in `0..out_w * h`.
        unsafe { out_nums.set_len(out_w * h); }
        let dst_p = out_nums.as_mut_ptr() as usize;
        crate::pool::parallel_for(h, 16, |y_beg, y_end| unsafe {
            let dst = dst_p as *mut u32;
            let mut last_px = u32::MAX;
            let mut last_idx = 0u32;
            for y in y_beg..y_end {
                let row = &pixels[y * w..(y + 1) * w];
                let mut out_at = y * out_w;
                for px in row.chunks(each) {
                    let mut packed = 0u32;
                    for (i, &c) in px.iter().enumerate() {
                        if c != last_px {
                            last_px = c;
                            last_idx = palette.binary_search(&c).unwrap_or(0) as u32;
                        }
                        packed |= last_idx << (i as u32 * bits);
                    }
                    *dst.add(out_at) = BLACK | packed << 8;
                    out_at += 1;
                }
            }
        });
        out_nums
    } else {
        let mut numbers = Vec::with_capacity(out_w * h);
        let mut last_px = u32::MAX;
        let mut last_idx = 0u32;
        let mut lookup = |px: u32| -> u32 {
            if px != last_px {
                last_px = px;
                last_idx = palette.binary_search(&px).unwrap_or(0) as u32;
            }
            last_idx
        };
        for row in pixels.chunks_exact(w) {
            for px in row.chunks(each) {
                let mut packed = 0u32;
                for (i, &c) in px.iter().enumerate() {
                    packed |= lookup(c) << (i as u32 * bits);
                }
                numbers.push(BLACK | packed << 8);
            }
        }
        numbers
    };
    out.write_bits(0, 1);
    write_image(&mut out, &numbers, out_w, true);
    out.finish()
}

/// The colours in order, if they are few enough.
fn palette_of(pixels: &[u32]) -> Option<Vec<u32>> {
    let mut found: Vec<u32> = Vec::with_capacity(256);
    let mut last = None;
    for &px in pixels {
        if last == Some(px) {
            continue;
        }
        last = Some(px);
        if let Err(at) = found.binary_search(&px) {
            if found.len() == 256 {
                return None;
            }
            found.insert(at, px);
        }
    }
    Some(found)
}

fn predicted(pixels: &[u32], w: usize, h: usize) -> Vec<u8> {
    let mut out = BitWriter::with_capacity(pixels.len() + 64);
    let shifted: Vec<u32>;
    let pixels = if green_helps(pixels, w) {
        out.write_bits(1, 1);
        out.write_bits(2, 2);
        shifted = map_parts(pixels.len(), PIECE, |part| pixels[part].iter().map(|&px| minus_green(px)).collect());
        &shifted[..]
    } else {
        pixels
    };
    let bits = if w * h > 1 << 20 { 5 } else { 4 };
    let (columns, rows) = (w.div_ceil(1 << bits), h.div_ceil(1 << bits));
    let costs = byte_costs();
    let mut modes: Vec<u32> = Vec::with_capacity(columns * rows);
    let mut rest: Vec<u32> = Vec::with_capacity(pixels.len());
    // SAFETY: `u32` is Copy; every strip `0..rows` writes its disjoint slice of `modes` and `rest` below.
    unsafe {
        modes.set_len(columns * rows);
        rest.set_len(pixels.len());
    }
    let modes_p = modes.as_mut_ptr() as usize;
    let rest_p = rest.as_mut_ptr() as usize;
    crate::pool::parallel_for(rows, 1, |r_beg, r_end| {
        let mut strip_modes = vec![0u8; columns];
        for row in r_beg..r_end {
            let from = row << bits;
            let to = ((row + 1) << bits).min(h);
            // SAFETY: each `row` owns disjoint ranges `[row * columns .. (row + 1) * columns]` and `[from * w .. to * w]`.
            let dst_modes = unsafe { std::slice::from_raw_parts_mut((modes_p as *mut u32).add(row * columns), columns) };
            let dst_rest = unsafe { std::slice::from_raw_parts_mut((rest_p as *mut u32).add(from * w), (to - from) * w) };
            predict_strip_into(pixels, w, from, to, bits, costs, &mut strip_modes, dst_rest);
            for (d, &m) in dst_modes.iter_mut().zip(&strip_modes) {
                *d = BLACK | u32::from(m) << 8;
            }
        }
    });
    out.write_bits(1, 1);
    out.write_bits(0, 2);
    out.write_bits(bits as u32 - 2, 3);
    write_image(&mut out, &modes, columns, false);
    out.write_bits(0, 1);
    write_image(&mut out, &rest, w, true);
    out.finish()
}

#[inline]
fn minus_green(px: u32) -> u32 {
    let green = px >> 8 & 0xFF;
    sub_pixels(px, green << 16 | green)
}

#[inline]
fn sub_pixels(a: u32, b: u32) -> u32 {
    let ag = 0x00FF_00FFu32.wrapping_add(a & 0xFF00_FF00).wrapping_sub(b & 0xFF00_FF00);
    let rb = 0xFF00_FF00u32.wrapping_add(a & 0x00FF_00FF).wrapping_sub(b & 0x00FF_00FF);
    ag & 0xFF00_FF00 | rb & 0x00FF_00FF
}

/// About how many bits a difference takes, in eighths: small ones are frequent.
fn byte_costs() -> &'static [u16; 256] {
    static COSTS: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    COSTS.get_or_init(|| {
        std::array::from_fn(|v| {
            let size = f32::from((v as u8 as i8).unsigned_abs());
            ((1.0 + 2.0 * size).log2() * 8.0) as u16
        })
    })
}

#[inline]
fn cost_of(px: u32, costs: &[u16; 256]) -> u32 {
    px.to_le_bytes().iter().map(|&byte| u32::from(costs[usize::from(byte)])).sum()
}

/// Whether red and blue follow green, looking at some of the rows.
fn green_helps(pixels: &[u32], w: usize) -> bool {
    let costs = byte_costs();
    let (mut with, mut without) = (0u64, 0u64);
    for row in pixels.chunks_exact(w).step_by(7) {
        for pair in row.windows(2) {
            without += u64::from(cost_of(sub_pixels(pair[1], pair[0]), costs));
            with += u64::from(cost_of(sub_pixels(minus_green(pair[1]), minus_green(pair[0])), costs));
        }
    }
    with <= without
}

/// The ways of prediction that are tried, by their numbers in the format.
const MODES: [u8; 11] = [1, 2, 11, 12, 7, 13, 10, 5, 4, 3, 0];

/// The best way for each tile of a strip, and the differences that are left, written directly into caller buffers.
#[allow(clippy::too_many_arguments)]
fn predict_strip_into(
    pixels: &[u32],
    w: usize,
    from: usize,
    to: usize,
    bits: usize,
    costs: &[u16; 256],
    modes: &mut [u8],
    rest: &mut [u32],
) {
    modes.fill(0);
    for (column, best) in modes.iter_mut().enumerate() {
        let (left, right) = ((column << bits).max(1), ((column + 1) << bits).min(w));
        let mut least = u32::MAX;
        for mode in MODES {
            let mut cost = 0;
            // Every other row tells enough.
            for y in (from.max(1)..to).step_by(2) {
                cost += row_cost(mode, pixels, y * w + left..y * w + right, w, costs);
                if cost >= least {
                    break;
                }
            }
            if cost < least {
                (least, *best) = (cost, mode);
                if least == 0 {
                    break;
                }
            }
        }
    }
    for y in from..to {
        let out = &mut rest[(y - from) * w..(y - from + 1) * w];
        let start = y * w;
        if y == 0 {
            out[0] = sub_pixels(pixels[0], BLACK);
            (1..w).for_each(|x| out[x] = sub_pixels(pixels[x], pixels[x - 1]));
            continue;
        }
        out[0] = sub_pixels(pixels[start], pixels[start - w]);
        for (column, &mode) in modes.iter().enumerate() {
            let left = (column << bits).max(1);
            let right = ((column + 1) << bits).min(w);
            apply_row_mode(mode, out, pixels, start, left, right, w);
        }
    }
}

fn apply_row_mode(mode: u8, out: &mut [u32], pixels: &[u32], start: usize, left: usize, right: usize, w: usize) {
    if left >= right {
        return;
    }
    let dst = &mut out[left..right];
    let cur = &pixels[start + left..start + right];
    match mode {
        0 => {
            for (d, &c) in dst.iter_mut().zip(cur) {
                *d = sub_pixels(c, BLACK);
            }
        }
        1 => {
            let l_s = &pixels[start + left - 1..start + right - 1];
            for ((d, &c), &l) in dst.iter_mut().zip(cur).zip(l_s) {
                *d = sub_pixels(c, l);
            }
        }
        2 => {
            let t_s = &pixels[start - w + left..start - w + right];
            for ((d, &c), &t) in dst.iter_mut().zip(cur).zip(t_s) {
                *d = sub_pixels(c, t);
            }
        }
        3 => {
            let tr_s = &pixels[start - w + left + 1..start - w + right + 1];
            for ((d, &c), &tr) in dst.iter_mut().zip(cur).zip(tr_s) {
                *d = sub_pixels(c, tr);
            }
        }
        4 => {
            let tl_s = &pixels[start - w + left - 1..start - w + right - 1];
            for ((d, &c), &tl) in dst.iter_mut().zip(cur).zip(tl_s) {
                *d = sub_pixels(c, tl);
            }
        }
        7 => {
            let l_s = &pixels[start + left - 1..start + right - 1];
            let t_s = &pixels[start - w + left..start - w + right];
            for (((d, &c), &l), &t) in dst.iter_mut().zip(cur).zip(l_s).zip(t_s) {
                *d = sub_pixels(c, avg2(l, t));
            }
        }
        11 => {
            let l_s = &pixels[start + left - 1..start + right - 1];
            let t_s = &pixels[start - w + left..start - w + right];
            let tl_s = &pixels[start - w + left - 1..start - w + right - 1];
            for ((((d, &c), &l), &t), &tl) in dst.iter_mut().zip(cur).zip(l_s).zip(t_s).zip(tl_s) {
                *d = sub_pixels(c, select_predictor(l, t, tl));
            }
        }
        12 => {
            let l_s = &pixels[start + left - 1..start + right - 1];
            let t_s = &pixels[start - w + left..start - w + right];
            let tl_s = &pixels[start - w + left - 1..start - w + right - 1];
            for ((((d, &c), &l), &t), &tl) in dst.iter_mut().zip(cur).zip(l_s).zip(t_s).zip(tl_s) {
                *d = sub_pixels(c, clamp_add_sub_full(l, t, tl));
            }
        }
        13 => {
            let l_s = &pixels[start + left - 1..start + right - 1];
            let t_s = &pixels[start - w + left..start - w + right];
            let tl_s = &pixels[start - w + left - 1..start - w + right - 1];
            for ((((d, &c), &l), &t), &tl) in dst.iter_mut().zip(cur).zip(l_s).zip(t_s).zip(tl_s) {
                *d = sub_pixels(c, clamp_add_sub_half(avg2(l, t), tl));
            }
        }
        5 => {
            let l_s = &pixels[start + left - 1..start + right - 1];
            let t_s = &pixels[start - w + left..start - w + right];
            let tr_s = &pixels[start - w + left + 1..start - w + right + 1];
            for ((((d, &c), &l), &t), &tr) in dst.iter_mut().zip(cur).zip(l_s).zip(t_s).zip(tr_s) {
                *d = sub_pixels(c, avg2(avg2(l, tr), t));
            }
        }
        10 => {
            let l_s = &pixels[start + left - 1..start + right - 1];
            let t_s = &pixels[start - w + left..start - w + right];
            let tl_s = &pixels[start - w + left - 1..start - w + right - 1];
            let tr_s = &pixels[start - w + left + 1..start - w + right + 1];
            for (((((d, &c), &l), &t), &tl), &tr) in dst.iter_mut().zip(cur).zip(l_s).zip(t_s).zip(tl_s).zip(tr_s) {
                *d = sub_pixels(c, avg2(avg2(l, tl), avg2(t, tr)));
            }
        }
        _ => {
            for (d, &c) in dst.iter_mut().zip(cur) {
                *d = sub_pixels(c, BLACK);
            }
        }
    }
}

fn row_cost(mode: u8, pixels: &[u32], range: std::ops::Range<usize>, w: usize, costs: &[u16; 256]) -> u32 {
    if range.start >= range.end {
        return 0;
    }
    let cur = &pixels[range.start..range.end];
    let mut total = 0u32;
    match mode {
        0 => {
            for &c in cur {
                total += cost_of(sub_pixels(c, BLACK), costs);
            }
        }
        1 => {
            let l_s = &pixels[range.start - 1..range.end - 1];
            for (&c, &l) in cur.iter().zip(l_s) {
                total += cost_of(sub_pixels(c, l), costs);
            }
        }
        2 => {
            let t_s = &pixels[range.start - w..range.end - w];
            for (&c, &t) in cur.iter().zip(t_s) {
                total += cost_of(sub_pixels(c, t), costs);
            }
        }
        3 => {
            let tr_s = &pixels[range.start - w + 1..range.end - w + 1];
            for (&c, &tr) in cur.iter().zip(tr_s) {
                total += cost_of(sub_pixels(c, tr), costs);
            }
        }
        4 => {
            let tl_s = &pixels[range.start - w - 1..range.end - w - 1];
            for (&c, &tl) in cur.iter().zip(tl_s) {
                total += cost_of(sub_pixels(c, tl), costs);
            }
        }
        7 => {
            let l_s = &pixels[range.start - 1..range.end - 1];
            let t_s = &pixels[range.start - w..range.end - w];
            for ((&c, &l), &t) in cur.iter().zip(l_s).zip(t_s) {
                total += cost_of(sub_pixels(c, avg2(l, t)), costs);
            }
        }
        11 => {
            let l_s = &pixels[range.start - 1..range.end - 1];
            let t_s = &pixels[range.start - w..range.end - w];
            let tl_s = &pixels[range.start - w - 1..range.end - w - 1];
            for (((&c, &l), &t), &tl) in cur.iter().zip(l_s).zip(t_s).zip(tl_s) {
                total += cost_of(sub_pixels(c, select_predictor(l, t, tl)), costs);
            }
        }
        12 => {
            let l_s = &pixels[range.start - 1..range.end - 1];
            let t_s = &pixels[range.start - w..range.end - w];
            let tl_s = &pixels[range.start - w - 1..range.end - w - 1];
            for (((&c, &l), &t), &tl) in cur.iter().zip(l_s).zip(t_s).zip(tl_s) {
                total += cost_of(sub_pixels(c, clamp_add_sub_full(l, t, tl)), costs);
            }
        }
        13 => {
            let l_s = &pixels[range.start - 1..range.end - 1];
            let t_s = &pixels[range.start - w..range.end - w];
            let tl_s = &pixels[range.start - w - 1..range.end - w - 1];
            for (((&c, &l), &t), &tl) in cur.iter().zip(l_s).zip(t_s).zip(tl_s) {
                total += cost_of(sub_pixels(c, clamp_add_sub_half(avg2(l, t), tl)), costs);
            }
        }
        5 => {
            let l_s = &pixels[range.start - 1..range.end - 1];
            let t_s = &pixels[range.start - w..range.end - w];
            let tr_s = &pixels[range.start - w + 1..range.end - w + 1];
            for (((&c, &l), &t), &tr) in cur.iter().zip(l_s).zip(t_s).zip(tr_s) {
                total += cost_of(sub_pixels(c, avg2(avg2(l, tr), t)), costs);
            }
        }
        10 => {
            let l_s = &pixels[range.start - 1..range.end - 1];
            let t_s = &pixels[range.start - w..range.end - w];
            let tl_s = &pixels[range.start - w - 1..range.end - w - 1];
            let tr_s = &pixels[range.start - w + 1..range.end - w + 1];
            for ((((&c, &l), &t), &tl), &tr) in cur.iter().zip(l_s).zip(t_s).zip(tl_s).zip(tr_s) {
                total += cost_of(sub_pixels(c, avg2(avg2(l, tl), avg2(t, tr))), costs);
            }
        }
        _ => {
            for &c in cur {
                total += cost_of(sub_pixels(c, BLACK), costs);
            }
        }
    }
    total
}

/// A pixel, or a repetition of `length` pixels from `distance` before.
#[derive(Clone, Copy)]
enum Token {
    Pixel(u32),
    Match { length: u32, distance: u32 },
}

/// How often each code is used.
#[derive(Clone)]
struct Counts {
    green: [u32; GREENS],
    red: [u32; 256],
    blue: [u32; 256],
    alpha: [u32; 256],
    distance: [u32; DISTANCES],
}

/// Fixed-size stack bit-cost table matching [`Counts`] with zero heap allocations.
struct BitCosts {
    green: [f32; GREENS],
    red: [f32; 256],
    blue: [f32; 256],
    alpha: [f32; 256],
    distance: [f32; DISTANCES],
}

impl BitCosts {
    fn parts(&self) -> [&[f32]; 5] {
        [&self.green, &self.red, &self.blue, &self.alpha, &self.distance]
    }
}

/// Non-zero `(symbol, count as f32)` entries per channel for fast exact cost evaluation of sparse tiles.
struct SparseTile {
    entries: Vec<(u16, f32)>,
    offsets: [usize; 6],
}

impl SparseTile {
    fn from_counts(counts: &Counts) -> Self {
        let mut entries = Vec::with_capacity(64);
        let mut offsets = [0usize; 6];
        for (pi, part) in counts.parts().iter().enumerate() {
            offsets[pi] = entries.len();
            for (sym, &c) in part.iter().enumerate() {
                if c > 0 {
                    entries.push((sym as u16, c as f32));
                }
            }
        }
        offsets[5] = entries.len();
        Self { entries, offsets }
    }

    fn cost(&self, bits: &BitCosts) -> f32 {
        let bparts = bits.parts();
        let mut sum = 0.0f32;
        for pi in 0..5 {
            let b = bparts[pi];
            let mut psum = 0.0f32;
            for &(sym, cnt) in &self.entries[self.offsets[pi]..self.offsets[pi + 1]] {
                psum += cnt * b[sym as usize];
            }
            sum += psum;
        }
        sum
    }
}

fn fill_part_bits(part: &[u32], out: &mut [f32]) {
    let mut total = 0u32;
    let mut used = 0usize;
    for &c in part {
        total += c;
        if c > 0 {
            used += 1;
        }
    }
    let least = if used < 2 { 0.0 } else { 1.0 };
    let all = (total as f32).max(1.0).log2();
    let missing = all + 4.0;
    for (&c, dst) in part.iter().zip(out.iter_mut()) {
        *dst = if c == 0 { missing } else { (all - (c as f32).log2()).clamp(least, 15.0) };
    }
}

fn part_self_cost(part: &[u32]) -> f32 {
    let mut total = 0u32;
    let mut used = 0usize;
    for &c in part {
        total += c;
        if c > 0 {
            used += 1;
        }
    }
    let least = if used < 2 { 0.0 } else { 1.0 };
    let all = (total as f32).max(1.0).log2();
    let mut sum = 0.0f32;
    for &c in part {
        if c > 0 {
            let cf = c as f32;
            sum += cf * (all - cf.log2()).clamp(least, 15.0);
        }
    }
    sum
}

fn part_joined_cost_and_used(a: &[u32], b: &[u32]) -> (f32, usize) {
    let mut total = 0u32;
    let mut used = 0usize;
    for (&ca, &cb) in a.iter().zip(b) {
        let c = ca + cb;
        total += c;
        if c > 0 {
            used += 1;
        }
    }
    let least = if used < 2 { 0.0 } else { 1.0 };
    let all = (total as f32).max(1.0).log2();
    let mut sum = 0.0f32;
    for (&ca, &cb) in a.iter().zip(b) {
        let c = ca + cb;
        if c > 0 {
            let cf = c as f32;
            sum += cf * (all - cf.log2()).clamp(least, 15.0);
        }
    }
    (sum, used)
}

impl Counts {
    const NONE: Self = Self { green: [0; GREENS], red: [0; 256], blue: [0; 256], alpha: [0; 256], distance: [0; DISTANCES] };

    fn add(&mut self, token: Token, near: &Near) {
        match token {
            Token::Pixel(px) => {
                let [b, g, r, a] = px.to_le_bytes().map(usize::from);
                self.green[g] += 1;
                self.red[r] += 1;
                self.blue[b] += 1;
                self.alpha[a] += 1;
            }
            Token::Match { length, distance } => {
                self.green[256 + encode_prefix_val(length as usize).0 as usize] += 1;
                self.distance[encode_prefix_val(near.code(distance as usize)).0 as usize] += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        self.parts_mut().into_iter().zip(other.parts()).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(a, b)| *a += b));
    }

    fn parts(&self) -> [&[u32]; 5] {
        [&self.green, &self.red, &self.blue, &self.alpha, &self.distance]
    }

    fn parts_mut(&mut self) -> [&mut [u32]; 5] {
        [&mut self.green, &mut self.red, &mut self.blue, &mut self.alpha, &mut self.distance]
    }

    /// The bits that each code would take. One that isn't used takes more than all others.
    fn bits(&self) -> BitCosts {
        let mut out = BitCosts {
            green: [0.0; GREENS],
            red: [0.0; 256],
            blue: [0.0; 256],
            alpha: [0.0; 256],
            distance: [0.0; DISTANCES],
        };
        fill_part_bits(&self.green, &mut out.green);
        fill_part_bits(&self.red, &mut out.red);
        fill_part_bits(&self.blue, &mut out.blue);
        fill_part_bits(&self.alpha, &mut out.alpha);
        fill_part_bits(&self.distance, &mut out.distance);
        out
    }

    fn whole_cost(&self) -> f32 {
        let cost: f32 = self.parts().iter().map(|part| part_self_cost(part)).sum();
        cost + self.head()
    }

    fn joined_whole_cost(&self, other: &Self) -> f32 {
        let mut cost = 0.0f32;
        let mut head = 0.0f32;
        for (a, b) in self.parts().iter().zip(other.parts()) {
            let (c, used) = part_joined_cost_and_used(a, b);
            cost += c;
            head += 20.0 + 3.5 * used as f32;
        }
        cost + head
    }

    /// About the bits that the lengths of the codes take in the file.
    fn head(&self) -> f32 {
        self.parts().iter().map(|part| 20.0 + 3.5 * part.iter().filter(|&&count| count > 0).count() as f32).sum()
    }
}

/// The short numbers that the format has for distances to pixels close by.
struct Near {
    width: usize,
    max_near: usize,
    width_mask: usize,
    width_shift: u32,
    /// By row above and column from 8 to the right to 8 to the left. Zero for those without one.
    codes: [[u8; 17]; 8],
}

impl Near {
    fn of(width: usize) -> Self {
        let mut codes = [[0u8; 17]; 8];
        for (i, &(x, y)) in DISTANCE_MAP.iter().enumerate() {
            codes[y as usize][(x + 8) as usize] = i as u8 + 1;
        }
        let (width_mask, width_shift) = if width.is_power_of_two() {
            (width - 1, width.trailing_zeros())
        } else {
            (usize::MAX, 0)
        };
        Self { width, max_near: width * 7 + 8, width_mask, width_shift, codes }
    }

    #[inline]
    fn code(&self, distance: usize) -> usize {
        if distance > self.max_near {
            return distance + 120;
        }
        let (y, x) = if self.width_mask != usize::MAX {
            (distance >> self.width_shift, distance & self.width_mask)
        } else {
            (distance / self.width, distance % self.width)
        };
        let code = if x <= 8 && y < 8 {
            self.codes[y][x + 8]
        } else if x + 8 >= self.width && y < 7 {
            self.codes[y + 1][x + 8 - self.width]
        } else {
            0
        };
        if code == 0 { distance + 120 } else { usize::from(code) }
    }
}

/// Writes pixels with their codes. Only the picture itself, `whole`, may have several sets of codes.
fn write_image(out: &mut BitWriter, pixels: &[u32], w: usize, whole: bool) {
    let near = Near::of(w);
    let count = pixels.len().div_ceil(PIECE);
    let costs = pixel_costs(pixels);
    let pieces = parallel_map(count, |i| find_repetitions(pixels, i * PIECE, ((i + 1) * PIECE).min(pixels.len()), w, &near, &costs));

    let h = pixels.len() / w;
    let columns = w.div_ceil(1 << GROUP_BITS);
    let (w_mask, w_shift) = if w.is_power_of_two() { (w - 1, w.trailing_zeros()) } else { (usize::MAX, 0) };
    let tile_of = |at: usize| {
        let (row, col) = if w_mask != usize::MAX { (at >> w_shift, at & w_mask) } else { (at / w, at % w) };
        (row >> GROUP_BITS) * columns + (col >> GROUP_BITS)
    };
    out.write_bits(0, 1);
    let (groups, of_tile) = if whole {
        let tiles = columns * h.div_ceil(1 << GROUP_BITS);
        let mut counts = vec![Counts::NONE; tiles];
        let of_pieces = parallel_map(count, |i| {
            let (from, end) = (i * PIECE, ((i + 1) * PIECE).min(pixels.len()));
            let first = ((from / w) >> GROUP_BITS) * columns;
            let last = (((end - 1) / w) >> GROUP_BITS) * columns + columns;
            let mut counts = vec![Counts::NONE; last - first];
            each_token(&pieces[i], from, |at, token| counts[tile_of(at) - first].add(token, &near));
            (first, counts)
        });
        for (first, piece) in &of_pieces {
            counts[*first..].iter_mut().zip(piece).for_each(|(all, piece)| all.merge(piece));
        }
        let (groups, of_tile) = share_codes(&counts);
        out.write_bits(u32::from(groups.len() > 1), 1);
        if groups.len() > 1 {
            out.write_bits(GROUP_BITS - 2, 3);
            let numbers: Vec<u32> = of_tile.iter().map(|&group| BLACK | u32::from(group) << 8).collect();
            write_image(out, &numbers, columns, false);
        }
        (groups, of_tile)
    } else {
        let mut all = Counts::NONE;
        pieces.iter().flatten().for_each(|&token| all.add(token, &near));
        (vec![all], Vec::new())
    };

    let tables: Vec<[EncTable; 5]> = groups.iter().map(|counts| counts.parts().map(|part| write_prefix_tree(out, part))).collect();
    let several = tables.len() > 1;
    let written = parallel_map(count, |i| {
        let mut out = BitWriter::with_capacity(pieces[i].len() + 16);
        write_tokens(&mut out, &pieces[i], &near, i * PIECE, |at| &tables[if several { usize::from(of_tile[tile_of(at)]) } else { 0 }]);
        out
    });
    written.into_iter().for_each(|piece| out.append(piece));
}

fn write_tokens<'a>(out: &mut BitWriter, tokens: &[Token], near: &Near, from: usize, tables: impl Fn(usize) -> &'a [EncTable; 5]) {
    each_token(tokens, from, |at, token| {
        let [green, red, blue, alpha, distances] = tables(at);
        match token {
            Token::Pixel(px) => {
                let [b, g, r, a] = px.to_le_bytes().map(usize::from);
                green.write(out, g);
                red.write(out, r);
                blue.write(out, b);
                alpha.write(out, a);
            }
            Token::Match { length, distance } => {
                let (code, more, value) = encode_prefix_val(length as usize);
                green.write(out, 256 + code as usize);
                out.write_bits(value, more);
                let (code, more, value) = encode_prefix_val(near.code(distance as usize));
                distances.write(out, code as usize);
                out.write_bits(value, more);
            }
        }
    });
}

/// Gives `act` the place of each token, of which the first one is at `from`.
fn each_token(tokens: &[Token], from: usize, mut act: impl FnMut(usize, Token)) {
    let mut at = from;
    for &token in tokens {
        act(at, token);
        at += match token {
            Token::Pixel(_) => 1,
            Token::Match { length, .. } => length as usize,
        };
    }
}

/// Tiles that are alike get the same codes. Returns the codes' counts, and which of them each tile has.
fn share_codes(tiles: &[Counts]) -> (Vec<Counts>, Vec<u8>) {
    let mut all = Counts::NONE;
    tiles.iter().for_each(|tile| all.merge(tile));
    let one = (vec![all.clone()], vec![0; tiles.len()]);
    if tiles.len() < 2 {
        return one;
    }
    let sparse: Vec<SparseTile> = tiles.iter().map(SparseTile::from_counts).collect();
    // Begins with the tiles in the order of how dear they are, in equal parts.
    let bits = all.bits();
    let mut order: Vec<(f32, usize)> = sparse.iter().enumerate().map(|(i, tile)| (tile.cost(&bits), i)).collect();
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let count = GROUPS.min(tiles.len().div_ceil(4));
    let mut of_tile = vec![0u8; tiles.len()];
    order.iter().enumerate().for_each(|(place, &(_, tile))| of_tile[tile] = (place * count / tiles.len()) as u8);
    let mut groups = vec![Counts::NONE; count];
    for _ in 0..4 {
        groups.fill(Counts::NONE);
        tiles.iter().zip(&of_tile).for_each(|(tile, &group)| groups[usize::from(group)].merge(tile));
        let bits: Vec<BitCosts> = groups.iter().map(Counts::bits).collect();
        let out_p = of_tile.as_mut_ptr() as usize;
        let bits_ref = &bits;
        let sparse_ref = &sparse;
        crate::pool::parallel_for(tiles.len(), 32, |beg, end| unsafe {
            let dst = out_p as *mut u8;
            for i in beg..end {
                let mut best_g = 0u8;
                let mut best_c = f32::INFINITY;
                for (g, b) in bits_ref.iter().enumerate() {
                    let c = sparse_ref[i].cost(b);
                    if c < best_c {
                        best_c = c;
                        best_g = g as u8;
                    }
                }
                *dst.add(i) = best_g;
            }
        });
    }
    groups.fill(Counts::NONE);
    tiles.iter().zip(&of_tile).for_each(|(tile, &group)| groups[usize::from(group)].merge(tile));

    // Joins groups that save less than their codes take.
    let mut target: Vec<usize> = (0..count).collect();
    let mut sizes: Vec<f32> = groups.iter().map(Counts::whole_cost).collect();
    let mut alive: Vec<usize> = (0..count).filter(|&g| groups[g].green.iter().any(|&n| n > 0)).collect();
    let mut gains: Vec<(usize, usize, f32)> = Vec::new();
    for (i, &a) in alive.iter().enumerate() {
        gains.extend(alive[i + 1..].iter().map(|&b| (a, b, sizes[a] + sizes[b] - groups[a].joined_whole_cost(&groups[b]))));
    }
    while let Some(&(a, b, gain)) = gains.iter().max_by(|x, y| x.2.total_cmp(&y.2)) {
        if gain <= 0.0 {
            break;
        }
        let merged = groups[b].clone();
        groups[a].merge(&merged);
        sizes[a] = groups[a].whole_cost();
        target.iter_mut().filter(|t| **t == b).for_each(|t| *t = a);
        alive.retain(|&g| g != b);
        gains.retain(|&(x, y, _)| ![x, y].contains(&a) && ![x, y].contains(&b));
        gains.extend(alive.iter().filter(|&&g| g != a).map(|&g| (a, g, sizes[a] + sizes[g] - groups[a].joined_whole_cost(&groups[g]))));
    }
    if alive.len() < 2 {
        return one;
    }
    let place = |group: u8| alive.iter().position(|&g| g == target[usize::from(group)]).unwrap_or(0) as u8;
    (alive.iter().map(|&g| groups[g].clone()).collect(), of_tile.into_iter().map(place).collect())
}

/// About the bits that each pixel takes by itself, in sixteenths, added up from the first one.
fn pixel_costs(pixels: &[u32]) -> Vec<u64> {
    let mut counts = Counts::NONE;
    let near = Near::of(1);
    pixels.iter().step_by(1 + (pixels.len() >> 20)).for_each(|&px| counts.add(Token::Pixel(px), &near));
    let bc = counts.bits();
    let green: [u64; 256] = std::array::from_fn(|i| (bc.green[i] * 16.0) as u64);
    let red: [u64; 256] = std::array::from_fn(|i| (bc.red[i] * 16.0) as u64);
    let blue: [u64; 256] = std::array::from_fn(|i| (bc.blue[i] * 16.0) as u64);
    let alpha: [u64; 256] = std::array::from_fn(|i| (bc.alpha[i] * 16.0) as u64);
    let cost = |px: &u32| {
        let [b, g, r, a] = px.to_le_bytes().map(usize::from);
        // Without any cost no match would save anything, and pixels that are all the same would be looked at again and again.
        (green[g] + red[r] + blue[b] + alpha[a]).max(1)
    };
    let n = pixels.len();
    let n_parts = n.div_ceil(PIECE);
    let parts = parallel_map(n_parts, |i| pixels[i * PIECE..((i + 1) * PIECE).min(n)].iter().map(cost).sum::<u64>());
    let before: Vec<u64> = parts.iter().scan(0, |sum, part| Some(std::mem::replace(sum, *sum + part))).collect();
    let mut out: Vec<u64> = Vec::with_capacity(n + 1);
    // SAFETY: `u64` is Copy; every element `0..n` is written in disjoint chunks below and `n` is written immediately after.
    unsafe { out.set_len(n + 1); }
    let out_p = out.as_mut_ptr() as usize;
    let before_ref = &before;
    crate::pool::parallel_for(n_parts, 1, |p_beg, p_end| unsafe {
        let dst = out_p as *mut u64;
        for p in p_beg..p_end {
            let start = p * PIECE;
            let end = (start + PIECE).min(n);
            let mut sum = before_ref[p];
            for i in start..end {
                *dst.add(i) = sum;
                sum += cost(&pixels[i]);
            }
        }
    });
    out[n] = before.last().zip(parts.last()).map_or(0, |(before, part)| before + part);
    out
}

struct Finder<'a> {
    pixels: &'a [u32],
    /// Where the numbers in `last` and `before` count from.
    base: usize,
    end: usize,
    w: usize,
    near: &'a Near,
    costs: &'a [u64],
    /// The latest place of each hash, and for each place the one before it with the same. One more than the place.
    last: Vec<u32>,
    before: Vec<u32>,
}

impl Finder<'_> {
    fn hash(&self, at: usize) -> usize {
        let pair = u64::from(self.pixels[at]) << 32 | u64::from(self.pixels[at + 1]);
        (pair.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - HASH_BITS)) as usize
    }

    fn insert(&mut self, at: usize) {
        if at + 1 < self.end {
            let hash = self.hash(at);
            self.before[at - self.base] = self.last[hash];
            self.last[hash] = (at - self.base) as u32 + 1;
        }
    }

    /// The match that saves most, with its length, distance and savings.
    fn find(&self, at: usize) -> Option<(usize, usize, u64)> {
        if at + 2 > self.end {
            return None;
        }
        let most = (self.end - at).min(MAX_MATCH);
        let mut best: Option<(usize, usize, u64)> = None;
        let mut consider = |distance: usize| {
            let from = at - distance;
            if let Some((length, ..)) = best {
                if length >= most || self.pixels[from + length] != self.pixels[at + length] {
                    return false;
                }
            }
            if self.pixels[from] != self.pixels[at] || self.pixels[from + 1] != self.pixels[at + 1] {
                return false;
            }
            let a = &self.pixels[at..at + most];
            let b = &self.pixels[from..from + most];
            let mut length = 2usize;
            while length + 4 <= most {
                if a[length] != b[length] {
                    break;
                }
                if a[length + 1] != b[length + 1] {
                    length += 1;
                    break;
                }
                if a[length + 2] != b[length + 2] {
                    length += 2;
                    break;
                }
                if a[length + 3] != b[length + 3] {
                    length += 3;
                    break;
                }
                length += 4;
            }
            while length < most && a[length] == b[length] {
                length += 1;
            }
            let own = self.costs[at + length] - self.costs[at];
            // The codes for length and distance take about 6 and 5 bits, and more for large numbers.
            let price = 16 * u64::from(11 + encode_prefix_val(length).1 + encode_prefix_val(self.near.code(distance)).1);
            if own > price && best.is_none_or(|(.., saved)| own - price > saved) {
                best = Some((length, distance, own - price));
            }
            length >= GOOD_MATCH
        };
        for distance in [1, self.w] {
            if distance <= at && consider(distance) {
                return best;
            }
        }
        let mut place = self.last[self.hash(at)] as usize;
        for _ in 0..TRIES {
            let Some(found) = place.checked_sub(1) else { break };
            if consider(at - self.base - found) {
                break;
            }
            place = self.before[found] as usize;
        }
        best
    }
}

fn find_repetitions(pixels: &[u32], from: usize, end: usize, w: usize, near: &Near, costs: &[u64]) -> Vec<Token> {
    let base = from.saturating_sub(WINDOW);
    let mut finder = Finder { pixels, base, end, w, near, costs, last: vec![0; 1 << HASH_BITS], before: vec![0; end - base] };
    (base..from).for_each(|at| finder.insert(at));
    let mut out = Vec::with_capacity(end - from);
    let mut at = from;
    let mut found = finder.find(at);
    while at < end {
        finder.insert(at);
        let next = if at + 1 < end && found.is_none_or(|(length, ..)| length < GOOD_MATCH) { finder.find(at + 1) } else { None };
        match found {
            // One that begins a pixel later may save more.
            Some((length, distance, saved)) if next.is_none_or(|(.., later)| later <= saved) => {
                out.push(Token::Match { length: length as u32, distance: distance as u32 });
                (at + 1..at + length).for_each(|at| finder.insert(at));
                at += length;
                found = if at < end { finder.find(at) } else { None };
            }
            _ => {
                out.push(Token::Pixel(pixels[at]));
                at += 1;
                found = next;
            }
        }
    }
    out
}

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
        if self.bits >= 32 {
            self.bytes.extend_from_slice(&(self.buf as u32).to_le_bytes());
            self.buf >>= 32;
            self.bits -= 32;
        }
    }

    /// Writes what another one has written.
    fn append(&mut self, other: Self) {
        self.bytes.reserve(other.bytes.len() + 8);
        // It has written whole words so far.
        for word in other.bytes.chunks_exact(4) {
            self.write_bits(u32::from_le_bytes([word[0], word[1], word[2], word[3]]), 32);
        }
        self.write_bits(other.buf as u32, other.bits);
    }

    fn finish(mut self) -> Vec<u8> {
        self.bytes.extend_from_slice(&self.buf.to_le_bytes()[..self.bits.div_ceil(8) as usize]);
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

impl EncTable {
    #[inline]
    fn write(&self, out: &mut BitWriter, code: usize) {
        if !self.is_single {
            out.write_bits(self.codes[code], u32::from(self.lens[code]));
        }
    }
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
    // The only symbol takes no bits, also where it is one that the short form above can't hold.
    EncTable { codes, lens, is_single: nonzero.len() == 1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::webp_io::decode_webp;

    fn assert_same(width: u32, height: u32, rgba: &[u8]) -> usize {
        let file = encode_webp_rgba8(width, height, rgba);
        let back = decode_webp(&file, false).unwrap();
        assert_eq!((back.width, back.height), (width, height));
        assert!(back.pack_rgba8(false) == rgba, "{width} x {height}");
        file.len()
    }

    fn picture(width: u32, height: u32, color: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
        (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).flat_map(|(x, y)| color(x, y)).collect()
    }

    /// Made by Google's library, which has its own idea of what this format is.
    #[test]
    fn reads_a_file_of_another_program() {
        let expected = picture(40, 30, |x, y| {
            [(x * x + y * 3) as u8, (x * 5 + y * y) as u8, ((x ^ y) * 9) as u8, if (x + y).is_multiple_of(11) { 200 } else { 255 }]
        });
        let back = decode_webp(include_bytes!("fixtures/libwebp-lossless.webp"), false).unwrap();
        assert!(back.pack_rgba8(false) == expected);
        assert_same(40, 30, &expected);
    }

    #[test]
    fn every_kind_of_picture_stays_the_same() {
        let noise = |x: u32, y: u32| (x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B)).wrapping_mul(0xC2B2_AE35).to_be_bytes();
        assert_same(1, 1, &[7, 8, 9, 10]);
        assert_same(300, 1, &picture(300, 1, |x, _| [x as u8, 0, (x / 2) as u8, 255]));
        assert_same(1, 300, &picture(1, 300, |_, y| [y as u8, 0, (y / 2) as u8, 255]));
        assert_same(129, 67, &picture(129, 67, noise));
        // Several pieces and sets of codes: smooth, noisy, even and repeated parts.
        let mixed = picture(640, 500, |x, y| match (x / 160, y / 250) {
            (0, _) => [(x / 2 + y / 4) as u8, (x / 3) as u8, (y / 3) as u8, 255],
            (1, 0) => noise(x, y),
            (2, _) => noise(x % 37, y % 23),
            _ => [90, 20, 200, 255],
        });
        assert_same(640, 500, &mixed);
        // All the same, in long matches.
        assert!(assert_same(1024, 1024, &[9, 9, 9, 255].repeat(1 << 20)) < 200);
        for colors in [1, 2, 4, 16, 200] {
            let few = picture(211, 97, |x, y| [(noise(x, y)[1] as u32 % colors) as u8, 40, 0, 255]);
            assert!(assert_same(211, 97, &few) < 211 * 97 * 9 / 8);
        }
    }
}
