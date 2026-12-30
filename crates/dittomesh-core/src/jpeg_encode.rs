//! Writes JPEG pictures (ITU T.81, baseline, in a JFIF file) with a colour for every pixel.

use crate::deflate::parallel_map;

/// The longest side that the format allows.
pub(crate) const MAX_SIDE: u32 = 65535;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57,
    50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The steps for light and colour that the standard suggests, for a quality of 50.
const STEPS: [[u8; 64]; 2] = [
    [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22,
        37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ],
    [
        17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    ],
];

/// How many codes there are of each length from 1 to 16, and what they mean. The standard's own, first for the first number of
/// a block and then for the others, each for light and colour.
const FIRST: [([u8; 16], [u8; 12]); 2] = [
    ([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    ([0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
];
const OTHERS: [([u8; 16], [u8; 162]); 2] = [
    (
        [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D],
        [
            0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91,
            0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A,
            0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53,
            0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
            0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
            0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9,
            0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2,
            0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
        ],
    ),
    (
        [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
        [
            0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14,
            0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17,
            0x18, 0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A,
            0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
            0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3,
            0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7,
            0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2,
            0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
        ],
    ),
];

/// A JPEG of rows of RGBA, without the alpha. `quality` is from 1 to 100, as in other programs.
pub(crate) fn encode_jpeg_rgba8(width: u32, height: u32, rgba: &[u8], quality: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let quality = quality.clamp(1, 100);
    let scale = if quality < 50 { 5000 / quality } else { 200 - quality * 2 };
    let steps = STEPS.map(|table| table.map(|step| ((u32::from(step) * scale + 50) / 100).clamp(1, 255) as u8));
    let inv_steps = steps.map(|table| scaled_inv_steps(&table.map(|step| 1.0 / f32::from(step))));
    let rows = parallel_map(h.div_ceil(8), |row| row_of_blocks(rgba, w, h, row, &inv_steps));

    let mut out = Vec::with_capacity((w * h / 4).max(4096));
    out.extend_from_slice(&[0xFF, 0xD8]);
    segment(&mut out, 0xE0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
    for (i, table) in steps.iter().enumerate() {
        let body: Vec<u8> = std::iter::once(i as u8).chain(ZIGZAG.iter().map(|&at| table[at])).collect();
        segment(&mut out, 0xDB, &body);
    }
    let [[w1, w0], [h1, h0]] = [width as u16, height as u16].map(|side| side.to_be_bytes());
    segment(&mut out, 0xC0, &[8, h1, h0, w1, w0, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    for i in 0..2 {
        segment(&mut out, 0xC4, &[&[i as u8][..], &FIRST[i].0, &FIRST[i].1].concat());
        segment(&mut out, 0xC4, &[&[0x10 | i as u8][..], &OTHERS[i].0, &OTHERS[i].1].concat());
    }
    segment(&mut out, 0xDA, &[3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0]);

    let first = [0, 1].map(|i| codes(&FIRST[i].0, &FIRST[i].1));
    let others = [0, 1].map(|i| codes(&OTHERS[i].0, &OTHERS[i].1));
    let mut bits = Bits { out, held: 0, count: 0 };
    let mut before = [0i32; 3];
    for row in &rows {
        for mcu in row.chunks_exact(3) {
            for (part, block) in mcu.iter().enumerate() {
                let table = usize::from(part > 0);
                let value = i32::from(block[0]);
                bits.number(&first[table], 0, value - before[part]);
                before[part] = value;
                let last = (1..64).rev().find(|&k| block[k] != 0).unwrap_or(0);
                let mut zeros = 0;
                for &value in &block[1..=last] {
                    if value == 0 {
                        zeros += 1;
                        continue;
                    }
                    while zeros > 15 {
                        bits.code(others[table][0xF0]);
                        zeros -= 16;
                    }
                    bits.number(&others[table], zeros << 4, i32::from(value));
                    zeros = 0;
                }
                if last < 63 {
                    bits.code(others[table][0]);
                }
            }
        }
    }
    // The last byte is filled up with ones.
    bits.put(0x7F, 7);
    bits.flush_bytes();
    let mut out = bits.out;
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn segment(out: &mut Vec<u8>, kind: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, kind]);
    out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(body);
}

/// The code and its length for every meaning.
fn codes(counts: &[u8; 16], meanings: &[u8]) -> [(u32, u32); 256] {
    let mut out = [(0, 0); 256];
    let (mut code, mut meanings) = (0, meanings.iter());
    for (length, &count) in (1..).zip(counts) {
        for &meaning in meanings.by_ref().take(usize::from(count)) {
            out[usize::from(meaning)] = (code, length);
            code += 1;
        }
        code <<= 1;
    }
    out
}

struct Bits {
    out: Vec<u8>,
    held: u64,
    count: u32,
}

impl Bits {
    #[inline(always)]
    fn put(&mut self, value: u32, count: u32) {
        self.held = (self.held << count) | u64::from(value);
        self.count += count;
        if self.count >= 32 {
            self.count -= 32;
            let word = (self.held >> self.count) as u32;
            // Fast 4-byte emit when none of the four bytes is 0xFF (SWAR has_zero(!word)).
            if ((!word).wrapping_sub(0x0101_0101) & word & 0x8080_8080) == 0 {
                self.out.extend_from_slice(&word.to_be_bytes());
            } else {
                for byte in word.to_be_bytes() {
                    self.out.push(byte);
                    if byte == 0xFF {
                        self.out.push(0);
                    }
                }
            }
            self.held &= (1u64 << self.count) - 1;
        }
    }

    fn flush_bytes(&mut self) {
        while self.count >= 8 {
            self.count -= 8;
            let byte = (self.held >> self.count) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
        self.held &= (1u64 << self.count) - 1;
    }

    #[inline(always)]
    fn code(&mut self, (code, length): (u32, u32)) {
        self.put(code, length);
    }

    /// A number: the code tells how many bits it has and what is in `more`, and its bits follow.
    #[inline(always)]
    fn number(&mut self, codes: &[(u32, u32); 256], more: usize, value: i32) {
        let size = 32 - value.unsigned_abs().leading_zeros();
        let (code, length) = codes[more | size as usize];
        let bits = if value < 0 { value - 1 } else { value } as u32 & ((1u32 << size) - 1);
        self.put((code << size) | bits, length + size);
    }
}

/// Folds the 2D AAN post-scaling factors into the inverse quantization table so the 1D DCT needs only 5 multiplies.
fn scaled_inv_steps(inv_steps: &[f32; 64]) -> [f32; 64] {
    let aan: [f64; 8] = std::array::from_fn(|u| {
        if u == 0 {
            1.0 / (2.0 * std::f64::consts::SQRT_2)
        } else {
            1.0 / (4.0 * (u as f64 * std::f64::consts::PI / 16.0).cos())
        }
    });
    std::array::from_fn(|at| (f64::from(inv_steps[at]) * aan[at >> 3] * aan[at & 7]) as f32)
}

/// The blocks of one row for light and both parts of the colour in turn, with their numbers in the order of the file.
fn row_of_blocks(rgba: &[u8], w: usize, h: usize, row: usize, inv_steps: &[[f32; 64]; 2]) -> Vec<[i16; 64]> {
    let mut out = Vec::with_capacity(w.div_ceil(8) * 3);
    let y_base = row * 8;
    let full_y = y_base + 8 <= h;
    for column in 0..w.div_ceil(8) {
        let mut parts = [[[0f32; 8]; 8]; 3];
        let x_base = column * 8;
        if full_y && x_base + 8 <= w {
            for y in 0..8 {
                let row_off = ((y_base + y) * w + x_base) * 4;
                for x in 0..8 {
                    let at = row_off + x * 4;
                    let [r, g, b] = [rgba[at], rgba[at + 1], rgba[at + 2]].map(f32::from);
                    parts[0][y][x] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    parts[1][y][x] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                    parts[2][y][x] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                }
            }
        } else {
            for y in 0..8 {
                let py = (y_base + y).min(h - 1) * w;
                for x in 0..8 {
                    // The last pixels go on where the picture ends.
                    let at = (py + (x_base + x).min(w - 1)) * 4;
                    let [r, g, b] = [rgba[at], rgba[at + 1], rgba[at + 2]].map(f32::from);
                    parts[0][y][x] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    parts[1][y][x] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                    parts[2][y][x] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                }
            }
        }
        for (part, values) in parts.iter().enumerate() {
            let turned = aan_transform(&aan_transform(values));
            let inv = &inv_steps[usize::from(part > 0)];
            out.push(ZIGZAG.map(|at| (turned[at >> 3][at & 7] * inv[at]).round() as i16));
        }
    }
    out
}

/// Fast AAN 1D DCT of every row, transposed into columns (5 multiplies per 8-point transform; scale folded into `inv_steps`).
#[inline]
fn aan_transform(rows: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    const C4: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const C6: f32 = 0.382_683_43;
    const C2_MINUS_C6: f32 = 0.541_196_1;
    const C2_PLUS_C6: f32 = 1.306_563;
    let mut out = [[0f32; 8]; 8];
    for (y, r) in rows.iter().enumerate() {
        let tmp0 = r[0] + r[7];
        let tmp7 = r[0] - r[7];
        let tmp1 = r[1] + r[6];
        let tmp6 = r[1] - r[6];
        let tmp2 = r[2] + r[5];
        let tmp5 = r[2] - r[5];
        let tmp3 = r[3] + r[4];
        let tmp4 = r[3] - r[4];

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        out[0][y] = tmp10 + tmp11;
        out[4][y] = tmp10 - tmp11;
        let z1 = (tmp12 + tmp13) * C4;
        out[2][y] = tmp13 + z1;
        out[6][y] = tmp13 - z1;

        let tmp10 = tmp4 + tmp5;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp6 + tmp7;
        let z5 = (tmp10 - tmp12) * C6;
        let z2 = C2_MINUS_C6 * tmp10 + z5;
        let z4 = C2_PLUS_C6 * tmp12 + z5;
        let z3 = tmp11 * C4;
        let z11 = tmp7 + z3;
        let z13 = tmp7 - z3;

        out[5][y] = z13 + z2;
        out[3][y] = z13 - z2;
        out[1][y] = z11 + z4;
        out[7][y] = z11 - z4;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_has_the_parts_of_a_jpeg_and_ends() {
        let rgba: Vec<u8> = (0..19 * 11u32).flat_map(|i| [(i * 7) as u8, (i * 3) as u8, 255 - i as u8, 255]).collect();
        let file = encode_jpeg_rgba8(19, 11, &rgba, 95);
        assert_eq!(file[..4], [0xFF, 0xD8, 0xFF, 0xE0]);
        assert_eq!(file[file.len() - 2..], [0xFF, 0xD9]);
        let size = file.windows(2).position(|pair| pair == [0xFF, 0xC0]).unwrap();
        assert_eq!(file[size + 5..size + 9], [0, 11, 0, 19]);
    }

    #[test]
    fn a_plain_picture_is_one_number_for_each_part() {
        // Gray of 192 is 64 above the middle, which is 8 times as much in a block of 64.
        let inv_steps = [scaled_inv_steps(&[1.0f32; 64]); 2];
        let blocks = row_of_blocks(&[192; 8 * 8 * 4], 8, 8, 0, &inv_steps);
        assert_eq!(blocks.iter().map(|block| block[0]).collect::<Vec<_>>(), [512, 0, 0]);
        assert!(blocks.iter().all(|block| block[1..].iter().all(|&v| v == 0)));
    }

    #[test]
    fn aan_dct_matches_reference_orthonormal_dct() {
        let cosines: [[f64; 8]; 8] = std::array::from_fn(|u| {
            let scale = if u == 0 { 0.125f64.sqrt() } else { 0.5 };
            std::array::from_fn(|x| scale * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos())
        });
        let block: [[f32; 8]; 8] = std::array::from_fn(|y| std::array::from_fn(|x| (((y * 13 + x * 29) % 256) as f32) - 128.0));
        let aan = aan_transform(&aan_transform(&block));
        let scale = scaled_inv_steps(&[1.0f32; 64]);
        for v in 0..8 {
            for u in 0..8 {
                let mut exact = 0.0f64;
                for y in 0..8 {
                    for x in 0..8 {
                        exact += f64::from(block[y][x]) * cosines[v][y] * cosines[u][x];
                    }
                }
                let got = f64::from(aan[v][u] * scale[v * 8 + u]);
                assert!((got - exact).abs() < 1e-3, "mismatch at ({v},{u}): got {got}, exact {exact}");
            }
        }
    }
}
