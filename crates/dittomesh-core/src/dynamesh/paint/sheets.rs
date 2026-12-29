//! Texture paint through a change of the UVs or of the texture size.
//!
//! The surface stays, so a texel moves with its triangle from the old sheet to the new one.

use std::sync::atomic::AtomicU32;

use super::*;
use crate::material_graph::MeshMapKind;
use crate::material_layers::Reduce;

const FREE: u32 = u32::MAX;
/// A source this near to the centre of a texel is that texel: UVs are not more exact.
const SNAP: f64 = 2e-3;

/// UVs, three to a triangle, and the texture they lie on.
#[derive(Clone, Copy)]
pub(crate) struct Sheet<'a> {
    pub uv: &'a [[f32; 2]],
    pub size: (u32, u32),
    /// Columns and rows of UDIM tiles.
    pub grid: (u32, u32),
}

impl Sheet<'_> {
    fn corners(&self, t: usize) -> [[f64; 2]; 3] {
        let uv = [self.uv[t * 3], self.uv[t * 3 + 1], self.uv[t * 3 + 2]];
        tri_uvs_to_atlas_px(uv, self.size.0, self.size.1, self.grid.0, self.grid.1).map(|c| c.map(f64::from))
    }

    fn cover(&self) -> Vec<u64> {
        cover_corners(self.uv.len() / 3, self.size, |t| self.corners(t))
    }

    fn tile(&self) -> [f64; 2] {
        [f64::from(self.size.0 / self.grid.0.max(1)), f64::from(self.size.1 / self.grid.1.max(1))]
    }
}

/// The way from one sheet to another.
pub(crate) struct Move {
    pub(super) remap: Remap,
    /// The texels are first laid out so many times finer in each direction and then averaged.
    finer: u32,
    /// The finer texels on the surface, if there are any.
    inside: Vec<u8>,
}

/// The triangle and the tangent frame turn between its two places on the sheets.
fn turn_of(geom: &GeometryStore, t: usize, old: &[[f64; 2]; 3], new: &[[f64; 2]; 3]) -> u32 {
    let at = |k: usize| {
        let v = geom.tri_indices[t * 3 + k] as usize;
        [geom.px[v] as f64, geom.py[v] as f64, geom.pz[v] as f64]
    };
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let unit = |a: [f64; 3]| {
        let len = dot(a, a).sqrt();
        (len > 0.0 && len.is_finite()).then(|| a.map(|x| x / len))
    };
    let (d1, d2) = (sub(at(1), at(0)), sub(at(2), at(0)));
    let tangent = |c: &[[f64; 2]; 3]| {
        let (u1, v1, u2, v2) = (c[1][0] - c[0][0], c[1][1] - c[0][1], c[2][0] - c[0][0], c[2][1] - c[0][1]);
        let area = u1 * v2 - u2 * v1;
        unit(std::array::from_fn(|k| (v2 * d1[k] - v1 * d2[k]) * area.signum())).filter(|_| area != 0.0).map(|t| (t, area.signum()))
    };
    let (Some(n), Some((was, was_hand)), Some((now, hand))) = (unit(cross(d1, d2)), tangent(old), tangent(new)) else { return Turn::NONE };
    Turn { cos: dot(was, now) as f32, sin: (hand * dot(was, cross(n, now))) as f32, mirrored: was_hand != hand }.pack()
}

impl Move {
    /// `was` tells for a triangle which one it was on the old sheet, or `u32::MAX`.
    pub fn between(geom: &GeometryStore, old: Sheet, new: Sheet, was: &(dyn Fn(usize) -> u32 + Sync), turns: bool) -> Self {
        let (old_tile, new_tile) = (old.tile(), new.tile());
        let shrinks = (old_tile[0] / new_tile[0]).min(old_tile[1] / new_tile[1]);
        let finer = (1..=6).map(|k| 1u32 << k).take_while(|&k| f64::from(k) <= shrinks).last().unwrap_or(1);
        let new = Sheet { size: (new.size.0 * finer, new.size.1 * finer), ..new };
        let new_tile = new.tile();
        let (w, h) = (new.size.0 as usize, new.size.1 as usize);
        let tris = new.uv.len() / 3;
        // Texels between the islands stay where they are when the islands do.
        let stays = old.uv == new.uv && (0..tris).all(|t| was(t) == t as u32);
        let whole = stays && old.grid == new.grid;

        let owner: Vec<AtomicU32> = par_fill(if whole { 0 } else { w * h }, |_| AtomicU32::new(FREE));
        if !whole {
            parallel_for(tris, 2048, |from, to| {
                for t in from..to {
                    if was(t) != FREE {
                        // Where triangles share texels the first one has them, whatever thread comes first.
                        raster(new.corners(t), (w as i32, h as i32), |x, y, _| {
                            owner[y as usize * w + x as usize].fetch_min(t as u32, Ordering::Relaxed);
                        });
                    }
                }
            });
        }

        let mut src = TexelMap::whole(new.size);
        let mut turned = vec![Turn::NONE; if turns && !whole { src.texels.len() } else { 0 }];
        let (out, turned_out) = (SendPtr(src.texels.as_mut_ptr()), SendPtr(turned.as_mut_ptr()));
        let copied = AtomicU64::new(0);
        let found = AtomicU64::new(0);
        let inv_new_tile = [1.0 / new_tile[0], 1.0 / new_tile[1]];
        let old_grid_f = [f64::from(old.grid.0), f64::from(old.grid.1)];
        let tile_cols = src.cols;
        let tile_mask = (1usize << TILE_SHIFT) - 1;
        let has_turns = !turned.is_empty();
        parallel_for(h, 16, |from, to| {
            let (out, turned_out) = (out, turned_out);
            let (mut exact, mut all) = (0u64, 0u64);
            let mut last_t = FREE;
            let mut last_carry = CarryAffine::IDENTITY;
            let mut last_turn = Turn::NONE;
            for y in from..to {
                let cy = y as f64 + 0.5;
                let y_row = y * w;
                let tile_row = (y >> TILE_SHIFT) * tile_cols;
                let ly_off = (y & tile_mask) << TILE_SHIFT;
                let stay_tile_y = (cy * inv_new_tile[1]).floor();
                let stay_y_ok = stay_tile_y < old_grid_f[1];
                let stay_y = (cy * inv_new_tile[1]) * old_tile[1];
                for x in 0..w {
                    let cx = x as f64 + 0.5;
                    let t = if whole { FREE } else { owner[y_row + x].load(Ordering::Relaxed) };
                    let mut turn = Turn::NONE;
                    let at = if t != FREE {
                        if last_t != t {
                            let (a, b) = (old.corners(was(t as usize) as usize), new.corners(t as usize));
                            last_t = t;
                            last_carry = if a == b && old.size == new.size {
                                CarryAffine::IDENTITY
                            } else {
                                CarryAffine::new(&a, &b)
                            };
                            last_turn = if has_turns { turn_of(geom, t as usize, &a, &b) } else { Turn::NONE };
                        }
                        turn = last_turn;
                        Some(last_carry.apply([cx, cy]))
                    } else if stays && stay_y_ok {
                        let tx = cx * inv_new_tile[0];
                        (tx.floor() < old_grid_f[0]).then_some([tx * old_tile[0], stay_y])
                    } else {
                        None
                    };
                    let Some(mut at) = at.filter(|at| at[0].is_finite() && at[1].is_finite()) else { continue };
                    all += 1;
                    let near = [at[0].floor() + 0.5, at[1].floor() + 0.5];
                    if (at[0] - near[0]).abs() < SNAP && (at[1] - near[1]).abs() < SNAP {
                        at = near;
                        exact += 1;
                    }
                    // `TexelMap::whole` lays out tiles in row-major order `slot = tile_row + (x >> TILE_SHIFT)`.
                    let slot = tile_row + (x >> TILE_SHIFT);
                    let i = (slot << (2 * TILE_SHIFT)) | ly_off | (x & tile_mask);
                    // SAFETY: each row is written by one thread, and both maps outlive the loop.
                    unsafe {
                        *out.0.add(i) = [at[0] as f32, at[1] as f32];
                        if has_turns {
                            *turned_out.0.add(i) = turn;
                        }
                    }
                }
            }
            copied.fetch_add(exact, Ordering::Relaxed);
            found.fetch_add(all, Ordering::Relaxed);
        });
        drop(owner);

        let old_inside = old.cover();
        let whole_tiles = whole_tiles(&old_inside, old.size);
        let copied = copied.into_inner();
        let mut remap = Remap {
            size: new.size,
            old_size: old.size,
            src,
            turns: turned,
            slots: Vec::new(),
            old_inside,
            whole_tiles,
            read: OnceLock::new(),
            copied,
            resampled: found.into_inner() - copied,
            unmatched: 0,
            stage_ms: [0.0; 3],
            part: None,
        };
        if !stays {
            remap.widen(None);
        }
        let inside = if finer == 1 {
            Vec::new()
        } else {
            let on = new.cover();
            par_fill(w * h, |i| (on[i >> 6] >> (i & 63) & 1) as u8)
        };
        Self { remap, finer, inside }
    }

    fn reduce(&self) -> Reduce<'_> {
        Reduce::blocks(self.finer, &self.inside, self.remap.size.0 as usize)
    }

    pub fn move_layers(&self, layers: &mut [MaterialLayer]) {
        remap_layers(layers, &self.remap);
        if self.finer > 1 {
            reduce_layers(layers, &self.reduce());
        }
    }

    /// Lays out a map that was baked for the old sheet for the new one.
    pub fn move_map(&self, kind: MeshMapKind, map: &BakedMap) -> BakedMap {
        let ids = kind.holds_ids();
        let moved = self.remap.map(kind, map);
        if self.finer == 1 {
            return moved.to_texture().into();
        }
        if !ids {
            return self.reduce().plane(&moved, None).to_texture().into();
        }
        let (n, w) = (self.finer as usize, (self.remap.size.0 / self.finer) as usize);
        let h = (self.remap.size.1 / self.finer) as usize;
        let data = par_fill(w * h, |i| texel_at(&moved, i % w * n + n / 2, i / w * n + n / 2));
        Texture { width: w as u32, height: h as u32, data }.into()
    }
}

/// Precomputed affine map from triangle `new` to triangle `old`, avoiding per-texel divisions.
#[derive(Clone, Copy)]
struct CarryAffine {
    identity: bool,
    new0: [f64; 2],
    old0: [f64; 2],
    m00: f64,
    m01: f64,
    m10: f64,
    m11: f64,
}

impl CarryAffine {
    const IDENTITY: Self = Self { identity: true, new0: [0.0; 2], old0: [0.0; 2], m00: 1.0, m01: 0.0, m10: 0.0, m11: 1.0 };

    #[inline]
    fn new(old: &[[f64; 2]; 3], new: &[[f64; 2]; 3]) -> Self {
        let (b0, b1) = (new[1][0] - new[0][0], new[1][1] - new[0][1]);
        let (c0, c1) = (new[2][0] - new[0][0], new[2][1] - new[0][1]);
        let inv_area = 1.0 / (b0 * c1 - b1 * c0);
        let (sx, sy) = (c1 * inv_area, -c0 * inv_area);
        let (tx, ty) = (-b1 * inv_area, b0 * inv_area);
        let (o1x, o1y) = (old[1][0] - old[0][0], old[1][1] - old[0][1]);
        let (o2x, o2y) = (old[2][0] - old[0][0], old[2][1] - old[0][1]);
        Self {
            identity: false,
            new0: new[0],
            old0: old[0],
            m00: o1x * sx + o2x * tx,
            m01: o1x * sy + o2x * ty,
            m10: o1y * sx + o2y * tx,
            m11: o1y * sy + o2y * ty,
        }
    }

    #[inline(always)]
    fn apply(self, at: [f64; 2]) -> [f64; 2] {
        if self.identity {
            return at;
        }
        let px = at[0] - self.new0[0];
        let py = at[1] - self.new0[1];
        [self.old0[0] + self.m00 * px + self.m01 * py, self.old0[1] + self.m10 * px + self.m11 * py]
    }
}

fn reduce_layers(layers: &mut [MaterialLayer], by: &Reduce) {
    for layer in layers {
        if let Some(mask) = &mut layer.mask.bitmap {
            *mask = std::sync::Arc::new(by.plane(mask, None));
        }
        match &mut layer.kind {
            MaterialLayerKind::Paint { channels, paint_alpha } => {
                *channels = std::sync::Arc::new(by.channels(channels, paint_alpha));
                *paint_alpha = std::sync::Arc::new(by.plane(paint_alpha, None));
            }
            MaterialLayerKind::Group { children, .. } => reduce_layers(children, by),
            _ => {}
        }
        layer.move_steps(|layers| reduce_layers(layers, by));
    }
}

/// Lays the pictures that fills and masks show over the old UVs out for the new ones. Patterns that repeat go with the UVs.
pub(crate) fn move_fills(stack: &mut MaterialLayerStack, geom: &GeometryStore, old: Sheet, new: Sheet, was: &(dyn Fn(usize) -> u32 + Sync)) {
    if old.grid != (1, 1) || new.grid != (1, 1) {
        return;
    }
    let mut fills = Vec::new();
    uv_fills(&stack.layers, &mut fills);
    let mut made: Vec<((u32, u32), Remap)> = Vec::new();
    for fill in fills.into_iter().filter(UvFill::is_plain) {
        // Not smaller than it was, so that a sharp picture stays sharp on a small texture set.
        let from = fill.maps.size();
        let size = (from.0.max(new.size.0), from.1.max(new.size.1));
        if from.0 == 0 || from.1 == 0 {
            continue;
        }
        if !made.iter().any(|(of, _)| *of == size) {
            made.push((size, Move::between(geom, Sheet { size, ..old }, Sheet { size, ..new }, was, true).remap));
        }
        if let Some((_, remap)) = made.iter().find(|(of, _)| *of == size) {
            remap_fill(stack, &fill, remap);
        }
    }
}

/// How far apart two numbers may be to count as the same paint.
const ALIKE: f32 = 0.02;

/// Paints the strokes of a layer left where they are all there is in a tile, sharper than texels that were moved. Takes such tiles
/// of `painted` over into `moved`, and leaves those with any other paint. `reach` is how many texels a moved edge may be wide.
pub(crate) fn take_sharper(moved: &mut [MaterialLayer], painted: &[MaterialLayer], reach: usize) {
    for (layer, painted) in moved.iter_mut().zip(painted) {
        match (&mut layer.kind, &painted.kind) {
            (MaterialLayerKind::Group { children, .. }, MaterialLayerKind::Group { children: painted, .. }) => take_sharper(children, painted, reach),
            (MaterialLayerKind::Paint { channels, paint_alpha }, MaterialLayerKind::Paint { channels: new, paint_alpha: new_alpha }) => {
                if new_alpha.painted_tile_count() == 0 {
                    continue;
                }
                let alike = par_fill(paint_alpha.tile_count(), |tile| {
                    !new_alpha.is_unpainted(tile)
                        && alike(paint_alpha, new_alpha, tile, reach)
                        && alike(&channels.base_color, &new.base_color, tile, reach)
                        && alike(&channels.metallic, &new.metallic, tile, reach)
                        && alike(&channels.roughness, &new.roughness, tile, reach)
                        && alike(&channels.height, &new.height, tile, reach)
                        && alike(&channels.normal, &new.normal, tile, reach)
                        && alike(&channels.ao, &new.ao, tile, reach)
                        && alike(&channels.emissive, &new.emissive, tile, reach)
                        && channels.custom.iter().all(|(name, tex)| tex.is_empty() || tex.is_unpainted(tile) || new.custom.get(name).is_some_and(|new| alike(tex, new, tile, reach)))
                });
                let tiles: Vec<usize> = (0..alike.len()).filter(|&tile| alike[tile]).collect();
                if tiles.is_empty() {
                    continue;
                }
                let channels = std::sync::Arc::make_mut(channels);
                take(std::sync::Arc::make_mut(paint_alpha), new_alpha, &tiles);
                take(&mut channels.base_color, &new.base_color, &tiles);
                take(&mut channels.metallic, &new.metallic, &tiles);
                take(&mut channels.roughness, &new.roughness, &tiles);
                take(&mut channels.height, &new.height, &tiles);
                take(&mut channels.normal, &new.normal, &tiles);
                take(&mut channels.ao, &new.ao, &tiles);
                take(&mut channels.emissive, &new.emissive, &tiles);
            }
            _ => {}
        }
    }
}

fn take<const N: usize>(to: &mut TiledTex<N>, from: &TiledTex<N>, tiles: &[usize]) {
    if to.is_empty() || from.is_empty() {
        return;
    }
    for &tile in tiles {
        to.swap_tile(tile, from.tiles()[tile].clone());
    }
}

/// Whether both hold the same picture in a tile, apart from how sharp it is: every texel lies between the ones around it in the other.
fn alike<const N: usize>(a: &TiledTex<N>, b: &TiledTex<N>, tile: usize, reach: usize) -> bool {
    let clear = |tex: &TiledTex<N>| tex.is_empty() || tex.is_unpainted(tile);
    if clear(a) && clear(b) {
        return true;
    }
    if a.is_empty() || b.is_empty() {
        return false;
    }
    within(a, b, tile, reach) && within(b, a, tile, reach)
}

/// Computes O(1)-per-element sliding-window `[min, max]` over `src[0..len]` with radius `reach`
/// using the van Herk / Gil-Werman block prefix/suffix algorithm (exact for all window positions).
fn sliding_min_max_1d<const N: usize>(
    src_lo: &[[f32; N]],
    src_hi: &[[f32; N]],
    reach: usize,
    pre_lo: &mut Vec<[f32; N]>,
    pre_hi: &mut Vec<[f32; N]>,
    suf_lo: &mut Vec<[f32; N]>,
    suf_hi: &mut Vec<[f32; N]>,
) {
    let len = src_lo.len();
    let win = (2 * reach + 1).max(1);
    pre_lo.resize(len, [0.0; N]);
    pre_hi.resize(len, [0.0; N]);
    suf_lo.resize(len, [0.0; N]);
    suf_hi.resize(len, [0.0; N]);
    let mut start = 0;
    while start < len {
        let end = (start + win).min(len);
        pre_lo[start] = src_lo[start];
        pre_hi[start] = src_hi[start];
        for i in (start + 1)..end {
            for c in 0..N {
                pre_lo[i][c] = pre_lo[i - 1][c].min(src_lo[i][c]);
                pre_hi[i][c] = pre_hi[i - 1][c].max(src_hi[i][c]);
            }
        }
        suf_lo[end - 1] = src_lo[end - 1];
        suf_hi[end - 1] = src_hi[end - 1];
        for i in (start..end - 1).rev() {
            for c in 0..N {
                suf_lo[i][c] = suf_lo[i + 1][c].min(src_lo[i][c]);
                suf_hi[i][c] = suf_hi[i + 1][c].max(src_hi[i][c]);
            }
        }
        start = end;
    }
}

#[inline(always)]
fn query_sliding_window<const N: usize>(
    l: usize,
    r: usize,
    win: usize,
    pre_lo: &[[f32; N]],
    pre_hi: &[[f32; N]],
    suf_lo: &[[f32; N]],
    suf_hi: &[[f32; N]],
) -> ([f32; N], [f32; N]) {
    if l / win == r / win {
        if l.is_multiple_of(win) {
            (pre_lo[r], pre_hi[r])
        } else {
            (suf_lo[l], suf_hi[l])
        }
    } else {
        let mut lo = [0.0; N];
        let mut hi = [0.0; N];
        for c in 0..N {
            lo[c] = suf_lo[l][c].min(pre_lo[r][c]);
            hi[c] = suf_hi[l][c].max(pre_hi[r][c]);
        }
        (lo, hi)
    }
}

fn within<const N: usize>(a: &TiledTex<N>, b: &TiledTex<N>, tile: usize, reach: usize) -> bool {
    let (w, h) = (a.width as usize, a.height as usize);
    let cols = w.div_ceil(1 << TILE_SHIFT);
    let (x0, y0) = ((tile % cols) << TILE_SHIFT, (tile / cols) << TILE_SHIFT);
    let (x1, y1) = ((x0 + (1 << TILE_SHIFT)).min(w), (y0 + (1 << TILE_SHIFT)).min(h));
    let (from, to) = (y0.saturating_sub(reach), (y1 + reach).min(h));
    let width = x1 - x0;
    let row_count = to - from;
    let win = (2 * reach + 1).max(1);
    let around = (x0.saturating_sub(reach), (x1 + reach).min(w));
    let mut line = Vec::with_capacity(around.1 - around.0);
    let mut pre_lo = Vec::with_capacity(around.1 - around.0);
    let mut pre_hi = Vec::with_capacity(around.1 - around.0);
    let mut suf_lo = Vec::with_capacity(around.1 - around.0);
    let mut suf_hi = Vec::with_capacity(around.1 - around.0);
    // Horizontal O(1)/texel van Herk sliding min/max stored column-major (`i * row_count + r`) for contiguous vertical pass.
    let mut col_lo = vec![[0.0f32; N]; width * row_count];
    let mut col_hi = vec![[0.0f32; N]; width * row_count];
    for y in from..to {
        line.clear();
        let mut x = around.0;
        while x < around.1 {
            let end = ((x | ((1 << TILE_SHIFT) - 1)) + 1).min(around.1);
            line.extend_from_slice(b.data.span(y, x, end));
            x = end;
        }
        sliding_min_max_1d(&line, &line, reach, &mut pre_lo, &mut pre_hi, &mut suf_lo, &mut suf_hi);
        let ry = y - from;
        let line_last = line.len() - 1;
        for i in 0..width {
            let at = x0 + i - around.0;
            let l = at.saturating_sub(reach);
            let r = (at + reach).min(line_last);
            let (lo, hi) = query_sliding_window(l, r, win, &pre_lo, &pre_hi, &suf_lo, &suf_hi);
            let dst = i * row_count + ry;
            col_lo[dst] = lo;
            col_hi[dst] = hi;
        }
    }
    // Vertical O(1)/texel van Herk sliding min/max per column, checking `a` immediately with early exit.
    let tile_h = y1 - y0;
    let mut a_rows: Vec<&[[f32; N]]> = Vec::with_capacity(tile_h);
    for y in y0..y1 {
        a_rows.push(a.data.span(y, x0, x1));
    }
    let row_last = row_count - 1;
    for i in 0..width {
        let base = i * row_count;
        sliding_min_max_1d(
            &col_lo[base..base + row_count],
            &col_hi[base..base + row_count],
            reach,
            &mut pre_lo,
            &mut pre_hi,
            &mut suf_lo,
            &mut suf_hi,
        );
        for (ty, y) in (y0..y1).enumerate() {
            let ry = y - from;
            let l = ry.saturating_sub(reach);
            let r = (ry + reach).min(row_last);
            let (lo, hi) = query_sliding_window(l, r, win, &pre_lo, &pre_hi, &suf_lo, &suf_hi);
            let px = &a_rows[ty][i];
            for c in 0..N {
                if px[c] < lo[c] - ALIKE || px[c] > hi[c] + ALIKE {
                    return false;
                }
            }
        }
    }
    true
}
