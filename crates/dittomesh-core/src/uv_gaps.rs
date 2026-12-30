//! What a finished texture shows between the UV islands.
//!
//! While someone paints, only a narrow rim around the islands is kept up to date, which is all that the model shows. In a file,
//! smaller versions of the texture mix in what lies further out. So there every other texel shows the nearest one of an island.

use super::*;

const NONE: u32 = u32::MAX;

/// A part of a texture as it lies in memory, one row after the other.
#[derive(Clone, Copy)]
struct Part {
    first: usize,
    stride: usize,
    size: (usize, usize),
}

impl Part {
    fn at(&self, x: usize, y: usize) -> usize {
        self.first + y * self.stride + x
    }
}

/// Memory that threads write to in different places.
struct Shared<T>(*mut T);

// SAFETY: whoever uses it keeps the threads apart.
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    /// # Safety
    /// `at` lies in the memory, and no thread writes there meanwhile.
    unsafe fn get(&self, at: usize) -> T {
        unsafe { *self.0.add(at) }
    }

    /// # Safety
    /// `at` lies in the memory, and no other thread uses it meanwhile.
    unsafe fn set(&self, at: usize, value: T) {
        unsafe { *self.0.add(at) = value }
    }
}

/// The texels of a part that belong to an island: those that a triangle has, and one more all around.
fn islands(owned: &[u8], part: Part) -> (Vec<bool>, bool, bool) {
    let (w, h) = part.size;
    let total = w * h;
    if total == 0 {
        return (Vec::new(), false, false);
    }
    let mut out: Vec<bool> = Vec::with_capacity(total);
    // SAFETY: `bool` is Copy and every index `0..total` is written below before `out` is read.
    unsafe { out.set_len(total); }
    let texels = Shared(out.as_mut_ptr());
    let any_true = std::sync::atomic::AtomicBool::new(false);
    let any_false = std::sync::atomic::AtomicBool::new(false);
    parallel_for(h, 64, |from, to| {
        let texels = &texels;
        let mut local_true = false;
        let mut local_false = false;
        for y in from..to {
            let r_prev = &owned[part.at(0, y.saturating_sub(1))..part.at(w, y.saturating_sub(1))];
            let r_cur = &owned[part.at(0, y)..part.at(w, y)];
            let y_next = (y + 1).min(h - 1);
            let r_next = &owned[part.at(0, y_next)..part.at(w, y_next)];
            let row_base = y * w;
            let mut prev_col = 0u8;
            let mut cur_col = r_prev[0] | r_cur[0] | r_next[0];
            for x in 0..w {
                let next_col = if x + 1 < w {
                    r_prev[x + 1] | r_cur[x + 1] | r_next[x + 1]
                } else {
                    0
                };
                let is_near = (prev_col | cur_col | next_col) != 0;
                local_true |= is_near;
                local_false |= !is_near;
                // SAFETY: each row is written by one thread, and `out` outlives the loop.
                unsafe { texels.set(row_base + x, is_near) };
                prev_col = cur_col;
                cur_col = next_col;
            }
        }
        if local_true {
            any_true.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if local_false {
            any_false.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    (
        out,
        any_true.load(std::sync::atomic::Ordering::Relaxed),
        any_false.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// For each texel the row of the nearest one of an island in its column. Of two that are as near, the upper one counts.
fn nearest_rows(island: &[bool], (w, h): (usize, usize)) -> Vec<u32> {
    let total = w * h;
    let mut out: Vec<u32> = Vec::with_capacity(total);
    // SAFETY: `u32` is Copy POD and pass 1 writes every `(x, y)` in `0..w * h` before any read.
    unsafe { out.set_len(total); }
    let rows = Shared(out.as_mut_ptr());
    const COL_STRIP: usize = 64;
    parallel_for(w, COL_STRIP, |from, to| {
        let rows = &rows;
        let mut x0 = from;
        while x0 < to {
            let x1 = (x0 + COL_STRIP).min(to);
            let len = x1 - x0;
            // Pass 1 (top-down, rows go up so last row is on top): keep previous row in L1 registers.
            let mut prev = [NONE; COL_STRIP];
            for y in (0..h).rev() {
                let row_base = y * w + x0;
                let y32 = y as u32;
                let isl = &island[row_base..row_base + len];
                for k in 0..len {
                    let v = if isl[k] { y32 } else { prev[k] };
                    prev[k] = v;
                    // SAFETY: each column is owned exclusively by one thread, and `out` outlives the loop.
                    unsafe { rows.set(row_base + k, v) };
                }
            }
            // Pass 2 (bottom-up): compare `above` with register-kept `below`, writing only when closer.
            let mut below = [NONE; COL_STRIP];
            for k in 0..len {
                below[k] = unsafe { rows.get(x0 + k) };
            }
            for y in 1..h {
                let row_base = y * w + x0;
                let y32 = y as u32;
                for k in 0..len {
                    let at = row_base + k;
                    let above = unsafe { rows.get(at) };
                    let b = below[k];
                    if b < y32 && (above == NONE || y32 - b < above - y32) {
                        unsafe { rows.set(at, b) };
                    } else {
                        below[k] = above;
                    }
                }
            }
            x0 = x1;
        }
    });
    out
}

/// Gives every texel of the part that is on no island the value of the nearest one that is, after Meijster. Of two that are as
/// near, the upper or the right one counts. Runs the distance transform once and applies it to every slice in `textures`.
fn fill_many<T: Copy + Send>(textures: &mut [&mut [T]], part: Part, island: &[bool], has_island: bool, has_gap: bool) {
    let (w, h) = part.size;
    if textures.is_empty() || !has_island || !has_gap {
        return;
    }
    let last = part.at(w - 1, h - 1);
    for data in textures.iter() {
        assert!(last < data.len());
    }
    let nearest = nearest_rows(island, part.size);
    let ptrs: Vec<Shared<T>> = textures.iter_mut().map(|d| Shared(d.as_mut_ptr())).collect();
    parallel_for(h, 16, |from, to| {
        let ptrs = &ptrs;
        // Columns that are the nearest ones to some texels of the row, the first of these texels, and `dy^2`.
        let mut spans: Vec<(usize, i64, i64)> = Vec::with_capacity(w);
        for y in from..to {
            let island_row = &island[y * w..][..w];
            if island_row.iter().all(|&is_island| is_island) {
                continue;
            }
            let rows = &nearest[y * w..][..w];
            let y64 = y as i64;
            spans.clear();
            for column in (0..w).filter(|&column| rows[column] != NONE) {
                let away_col = (i64::from(rows[column]) - y64).pow(2);
                let col64 = column as i64;
                while spans.last().is_some_and(|&(last, start, away_last)| {
                    (start - last as i64).pow(2) + away_last >= (start - col64).pow(2) + away_col
                }) {
                    spans.pop();
                }
                let start = spans.last().map_or(0, |&(last, _, away_last)| {
                    let one = last as i64;
                    let squares = col64 * col64 - one * one + away_col - away_last;
                    -(-squares).div_euclid(2 * (col64 - one))
                });
                if start < w as i64 {
                    spans.push((column, start, away_col));
                }
            }
            let dst_row = part.at(0, y);
            let mut seg_end = w;
            while let Some((column, start, _)) = spans.pop() {
                let seg_start = start.max(0) as usize;
                if seg_start >= seg_end {
                    continue;
                }
                let src = part.at(column, rows[column] as usize);
                // SAFETY: both lie in the part. Only texels off the islands are written, each once, and only others are read.
                for texels in ptrs {
                    let val = unsafe { texels.get(src) };
                    for x in seg_start..seg_end {
                        if !island_row[x] {
                            unsafe { texels.set(dst_row + x, val) };
                        }
                    }
                }
                seg_end = seg_start;
                if seg_end == 0 {
                    break;
                }
            }
        }
    });
}

fn fill<T: Copy + Send>(data: &mut [T], part: Part, island: &[bool], has_island: bool, has_gap: bool) {
    fill_many(&mut [data], part, island, has_island, has_gap);
}

/// Makes the first row the last one.
fn turn_over(pixels: &mut [u32], row: usize) {
    let rows = pixels.len() / row.max(1);
    let (above, below) = pixels.split_at_mut(rows.div_ceil(2) * row);
    above.chunks_exact_mut(row).zip(below.chunks_exact_mut(row).rev()).for_each(|(one, other)| one.swap_with_slice(other));
}

impl MaterialLayerStack {
    /// Which texels of a UV tile belong to an island. None if the texture isn't known to fit a mesh.
    fn islands_of(&self, (tile_u, tile_v): (u32, u32)) -> Option<(Vec<bool>, bool, bool)> {
        let stride = self.width as usize;
        let first = (tile_v * self.tile_height()) as usize * stride + (tile_u * self.tile_width()) as usize;
        let part = Part { first, stride, size: (self.tile_width() as usize, self.tile_height() as usize) };
        (self.uv_strict_inside.len() == stride * self.height as usize).then(|| islands(&self.uv_strict_inside, part))
    }

    /// Fills the space between the UV islands in the texture of one UV tile.
    pub(super) fn fill_tile_gaps<const N: usize>(&self, tex: &mut Texture<N>, tile: (u32, u32)) {
        if let Some((island, has_island, has_gap)) = self.islands_of(tile) {
            let size = (tex.width as usize, tex.height as usize);
            fill(&mut tex.data, Part { first: 0, stride: size.0, size }, &island, has_island, has_gap);
        }
    }

    /// Fills the space between the UV islands in textures of all UV tiles, for a file.
    pub fn fill_gaps<'a, const N: usize>(&self, textures: impl IntoIterator<Item = &'a mut Texture<N>>) {
        let size = (self.width, self.height);
        self.fill_all_gaps(textures.into_iter().filter(|tex| (tex.width, tex.height) == size).map(|tex| &mut tex.data[..]));
    }

    /// The same for the pixels of a picture as large as the texture, with the top row first. False if it has another size.
    pub fn fill_picture_gaps(&self, pixels: &mut [u32]) -> bool {
        let row = self.width as usize;
        if pixels.len() != row * self.height as usize {
            return false;
        }
        turn_over(pixels, row);
        self.fill_all_gaps([&mut *pixels]);
        turn_over(pixels, row);
        true
    }

    fn fill_all_gaps<'a, T: Copy + Send + 'a>(&self, textures: impl IntoIterator<Item = &'a mut [T]>) {
        let mut slices: Vec<&mut [T]> = textures.into_iter().collect();
        if slices.is_empty() {
            return;
        }
        let (cols, rows) = (self.udim_cols.max(1), self.udim_rows.max(1));
        let size = (self.tile_width() as usize, self.tile_height() as usize);
        let stride = self.width as usize;
        for v in 0..rows {
            for u in 0..cols {
                let Some((island, has_island, has_gap)) = self.islands_of((u, v)) else { continue };
                let first = v as usize * size.1 * stride + u as usize * size.0;
                fill_many(&mut slices, Part { first, stride, size }, &island, has_island, has_gap);
            }
        }
    }

    /// All that the layers show, as it goes into a file.
    pub fn export_set(&self) -> PbrTextureSet {
        let mut set = PbrTextureSet { normal: self.export_normal(), ..self.composite.to_pbr() };
        let PbrTextureSet { base_color, metallic, roughness, height, normal, ao, emissive, custom } = &mut set;
        self.fill_gaps([base_color, metallic, roughness, height, normal, ao, emissive].into_iter().chain(custom.values_mut()));
        set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (usize, usize) = (23, 17);

    fn whole() -> Part {
        Part { first: 0, stride: SIZE.0, size: SIZE }
    }

    fn away(one: usize, other: usize) -> usize {
        (one % SIZE.0).abs_diff(other % SIZE.0).pow(2) + (one / SIZE.0).abs_diff(other / SIZE.0).pow(2)
    }

    /// The texel that each one shows.
    fn sources(owned: &[u8]) -> Vec<usize> {
        let mut data: Vec<[f32; 1]> = (0..owned.len()).map(|i| [i as f32]).collect();
        let (island, has_island, has_gap) = islands(owned, whole());
        fill(&mut data, whole(), &island, has_island, has_gap);
        data.iter().map(|[v]| *v as usize).collect()
    }

    #[test]
    fn gaps_show_the_nearest_texel_of_an_island() {
        let mut random = 5u32;
        for _ in 0..20 {
            let mut owned = vec![0u8; SIZE.0 * SIZE.1];
            for texel in &mut owned {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *texel = u8::from(random >> 16 & 0x3f == 0);
            }
            let island: Vec<usize> = (0..owned.len()).filter(|&i| (0..owned.len()).any(|j| owned[j] != 0 && away(i, j) <= 2)).collect();
            for (texel, source) in sources(&owned).into_iter().enumerate() {
                assert_eq!(away(texel, source), island.iter().map(|&i| away(texel, i)).min().unwrap_or(0));
            }
        }
    }

    #[test]
    fn of_two_the_upper_and_the_right_one_count() {
        let source_between = |one: usize, other: usize| {
            let mut owned = vec![0u8; SIZE.0 * SIZE.1];
            (owned[one], owned[other]) = (1, 1);
            sources(&owned)[(one + other) / 2]
        };
        // One less far out than the texel itself, because the island has one more around.
        assert_eq!(source_between(2 * SIZE.0 + 5, 10 * SIZE.0 + 5), 9 * SIZE.0 + 5);
        assert_eq!(source_between(4 * SIZE.0 + 2, 4 * SIZE.0 + 12), 4 * SIZE.0 + 11);
    }

    /// A square on the lower left quarter of the texture, painted in four stripes.
    fn painted(size: u32) -> MaterialLayerStack {
        let mut mesh = Mesh::from_polygons("Square", &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], &[0, 4], &[0, 1, 2, 3]);
        let uvs = mesh.geom.tri_indices.iter().map(|&v| mesh.geom.vertex_pos(v)).map(|p| [p[0] / 2.0, p[1] / 2.0]).collect();
        mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uvs));
        let mut stack = MaterialLayerStack::new(size, size);
        stack.sync_uv_gutter(&mesh);
        stack.evaluate_dirty();
        let half = size as usize / 2;
        for (i, texel) in stack.composite.roughness.data.iter_mut().enumerate() {
            let (x, y) = (i % size as usize, i / size as usize);
            *texel = [if x <= half && y <= half { (y * 4 / (half + 1)) as f32 / 4.0 } else { 0.9 }];
        }
        stack
    }

    #[test]
    fn files_have_no_gaps_and_the_shown_texture_stays() {
        const SIZE: u32 = 128;
        let stack = painted(SIZE);
        let shown = stack.composite.roughness.data.clone();
        let (set, tile) = (stack.export_set(), stack.extract_udim_tile_tex(2, 0, 0).unwrap());
        for texture in [&set.roughness, &tile] {
            let at = |x: usize, y: usize| texture.data[y * SIZE as usize + x][0];
            for x in [0, 30, 100, 127] {
                assert_eq!([5, 25, 40, 60, 90, 127].map(|y| at(x, y)), [0.0, 0.25, 0.5, 0.75, 0.75, 0.75]);
            }
        }
        assert_eq!(stack.composite.roughness.data, shown);
        let packed = stack.build_packed_export_tex(0);
        assert_eq!(packed.data[127 * SIZE as usize + 127][1], 0.75);
    }

    #[test]
    fn pictures_are_filled_like_textures() {
        const SIZE: usize = 128;
        let stack = painted(SIZE as u32);
        let mut picture: Vec<u32> = stack.composite.roughness.data.rchunks_exact(SIZE).flatten().map(|[v]| (v * 100.0) as u32).collect();
        assert!(stack.fill_picture_gaps(&mut picture));
        let filled = stack.export_set().roughness;
        let expected: Vec<u32> = filled.data.rchunks_exact(SIZE).flatten().map(|v| (v[0] * 100.0) as u32).collect();
        assert_eq!(picture, expected);
        assert!(!stack.fill_picture_gaps(&mut picture[1..]));
    }
}
