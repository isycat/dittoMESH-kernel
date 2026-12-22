//! Sparse 64×64 dirty-tile grid and multi-threaded tile-binned 3D ribbon rasterizer helpers
//! for O(touched_tiles) PBR painting, compositing, normal synthesis, seam blending, and packing.

use crate::attr::{AttrDomain, AttributeStore, semantic};
use crate::geometry::GeometryStore;
use crate::material_layers::{PbrChannelMask, tri_uvs_to_atlas_px};
use crate::ray_bvh::RayBvh;

pub const DIRTY_TILE_SIZE: u32 = 64;
pub const DIRTY_TILE_SHIFT: u32 = 6;

pub const PACK_CH_BASE: u32 = 1 << 0;
pub const PACK_CH_AORM: u32 = 1 << 1;
pub const PACK_CH_NORMAL: u32 = 1 << 2;
pub const PACK_CH_EMISSIVE: u32 = 1 << 3;
pub const PACK_CH_ALL: u32 = PACK_CH_BASE | PACK_CH_AORM | PACK_CH_NORMAL | PACK_CH_EMISSIVE;

#[inline]
pub const fn pack_channels_for_pbr_mask(mask: PbrChannelMask, eraser: bool) -> u32 {
    if eraser {
        return PACK_CH_ALL;
    }
    let mut out = 0u32;
    if mask.contains(PbrChannelMask::BASE_COLOR) || mask.contains(PbrChannelMask::OPACITY) {
        out |= PACK_CH_BASE;
    }
    if mask.contains(PbrChannelMask::METALLIC)
        || mask.contains(PbrChannelMask::ROUGHNESS)
        || mask.contains(PbrChannelMask::AO)
    {
        out |= PACK_CH_AORM;
    }
    if mask.contains(PbrChannelMask::HEIGHT) || mask.contains(PbrChannelMask::NORMAL) {
        out |= PACK_CH_NORMAL;
    }
    if mask.contains(PbrChannelMask::EMISSIVE) {
        out |= PACK_CH_EMISSIVE;
    }
    out
}

#[derive(Debug, Clone)]
pub struct DirtyTileGrid {
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub rows: u32,
    bits: Vec<u64>,
    tile_bounds_px: Vec<[u8; 4]>,
}

impl DirtyTileGrid {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let cols = (w + DIRTY_TILE_SIZE - 1) >> DIRTY_TILE_SHIFT;
        let rows = (h + DIRTY_TILE_SIZE - 1) >> DIRTY_TILE_SHIFT;
        let total = (cols as usize) * (rows as usize);
        let words = (total + 63) >> 6;
        Self {
            width: w,
            height: h,
            cols,
            rows,
            bits: vec![0u64; words],
            tile_bounds_px: vec![[0, 0, DIRTY_TILE_SIZE as u8, DIRTY_TILE_SIZE as u8]; total],
        }
    }

    #[inline]
    pub fn tile_count(&self) -> usize {
        (self.cols as usize) * (self.rows as usize)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.bits.fill(0);
    }

    pub fn mark_all(&mut self) {
        let total = self.tile_count();
        self.bits.fill(u64::MAX);
        let rem = total & 63;
        if rem != 0 {
            if let Some(last) = self.bits.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
        for ty in 0..self.rows {
            let y0 = ty << DIRTY_TILE_SHIFT;
            let th = (self.height - y0).min(DIRTY_TILE_SIZE) as u8;
            let row_base = (ty as usize) * (self.cols as usize);
            for tx in 0..self.cols {
                let x0 = tx << DIRTY_TILE_SHIFT;
                let tw = (self.width - x0).min(DIRTY_TILE_SIZE) as u8;
                self.tile_bounds_px[row_base + (tx as usize)] = [0, 0, tw, th];
            }
        }
    }

    #[inline]
    pub fn mark_tile(&mut self, tx: u32, ty: u32) {
        if tx < self.cols && ty < self.rows {
            let idx = (ty as usize) * (self.cols as usize) + (tx as usize);
            self.bits[idx >> 6] |= 1u64 << (idx & 63);
            let x0 = tx << DIRTY_TILE_SHIFT;
            let y0 = ty << DIRTY_TILE_SHIFT;
            let tw = (self.width - x0).min(DIRTY_TILE_SIZE) as u8;
            let th = (self.height - y0).min(DIRTY_TILE_SIZE) as u8;
            self.tile_bounds_px[idx] = [0, 0, tw, th];
        }
    }

    #[inline]
    pub fn mark_tile_index(&mut self, tile_idx: u32) {
        let idx = tile_idx as usize;
        if idx < self.tile_count() {
            let tx = tile_idx % self.cols;
            let ty = tile_idx / self.cols;
            self.mark_tile(tx, ty);
        }
    }

    /// Marks an exact local pixel rect `[lx0, ly0, lx1, ly1]` (`0 <= lx0 < lx1 <= 64`) inside `tile_idx`.
    #[inline]
    pub fn mark_tile_local_rect(&mut self, tile_idx: u32, lx0: u8, ly0: u8, lx1: u8, ly1: u8) {
        let idx = tile_idx as usize;
        if idx >= self.tile_count() || lx0 >= lx1 || ly0 >= ly1 {
            return;
        }
        let word = &mut self.bits[idx >> 6];
        let bit = 1u64 << (idx & 63);
        if (*word & bit) == 0 {
            *word |= bit;
            self.tile_bounds_px[idx] = [lx0, ly0, lx1, ly1];
        } else {
            let b = &mut self.tile_bounds_px[idx];
            b[0] = b[0].min(lx0);
            b[1] = b[1].min(ly0);
            b[2] = b[2].max(lx1);
            b[3] = b[3].max(ly1);
        }
    }

    #[inline]
    pub fn mark_pixel(&mut self, px: u32, py: u32) {
        if px < self.width && py < self.height {
            let tx = px >> DIRTY_TILE_SHIFT;
            let ty = py >> DIRTY_TILE_SHIFT;
            let lx = (px & (DIRTY_TILE_SIZE - 1)) as u8;
            let ly = (py & (DIRTY_TILE_SIZE - 1)) as u8;
            self.mark_tile_local_rect(ty * self.cols + tx, lx, ly, lx + 1, ly + 1);
        }
    }

    #[inline]
    pub fn is_tile_dirty(&self, tx: u32, ty: u32) -> bool {
        if tx >= self.cols || ty >= self.rows {
            return false;
        }
        let idx = (ty as usize) * (self.cols as usize) + (tx as usize);
        (self.bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Returns `true` iff pixel `(px, py)` lies inside its tile's exact marked dirty pixel bbox.
    #[inline]
    pub fn contains_pixel(&self, px: u32, py: u32) -> bool {
        if px >= self.width || py >= self.height {
            return false;
        }
        let tx = px >> DIRTY_TILE_SHIFT;
        let ty = py >> DIRTY_TILE_SHIFT;
        let idx = (ty as usize) * (self.cols as usize) + (tx as usize);
        if (self.bits[idx >> 6] & (1u64 << (idx & 63))) == 0 {
            return false;
        }
        let b = self.tile_bounds_px[idx];
        let lx = (px & (DIRTY_TILE_SIZE - 1)) as u8;
        let ly = (py & (DIRTY_TILE_SIZE - 1)) as u8;
        lx >= b[0] && lx < b[2] && ly >= b[1] && ly < b[3]
    }

    /// Returns the exact global pixel bounds `[x0, y0, x1, y1]` marked dirty inside `tile_idx`, or `None`.
    #[inline]
    pub fn tile_dirty_pixel_bounds(&self, tile_idx: u32) -> Option<[u32; 4]> {
        let idx = tile_idx as usize;
        if idx >= self.tile_count() || (self.bits[idx >> 6] & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        let tx = tile_idx % self.cols;
        let ty = tile_idx / self.cols;
        let ox = tx << DIRTY_TILE_SHIFT;
        let oy = ty << DIRTY_TILE_SHIFT;
        let b = self.tile_bounds_px[idx];
        Some([
            ox + b[0] as u32,
            oy + b[1] as u32,
            (ox + b[2] as u32).min(self.width),
            (oy + b[3] as u32).min(self.height),
        ])
    }

    pub fn mark_rect(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) {
        let nx0 = x0.min(self.width);
        let ny0 = y0.min(self.height);
        let nx1 = x1.min(self.width);
        let ny1 = y1.min(self.height);
        if nx0 >= nx1 || ny0 >= ny1 {
            return;
        }
        let tx0 = nx0 >> DIRTY_TILE_SHIFT;
        let ty0 = ny0 >> DIRTY_TILE_SHIFT;
        let tx1 = (nx1 - 1) >> DIRTY_TILE_SHIFT;
        let ty1 = (ny1 - 1) >> DIRTY_TILE_SHIFT;
        for ty in ty0..=ty1 {
            let tile_y0 = ty << DIRTY_TILE_SHIFT;
            let ly0 = (ny0.saturating_sub(tile_y0)) as u8;
            let ly1 = (ny1.min(tile_y0 + DIRTY_TILE_SIZE) - tile_y0) as u8;
            let row_base = ty * self.cols;
            for tx in tx0..=tx1 {
                let tile_x0 = tx << DIRTY_TILE_SHIFT;
                let lx0 = (nx0.saturating_sub(tile_x0)) as u8;
                let lx1 = (nx1.min(tile_x0 + DIRTY_TILE_SIZE) - tile_x0) as u8;
                self.mark_tile_local_rect(row_base + tx, lx0, ly0, lx1, ly1);
            }
        }
    }

    /// Expands every dirty tile's exact pixel bbox by `margin` pixels (clamped to `[0..w, 0..h]`),
    /// crossing into a neighbor tile ONLY when dirty pixels are actually within `margin` of that border!
    pub fn expand_pixels_by(&mut self, margin: u32) {
        if margin == 0 || self.is_empty() {
            return;
        }
        let mut rects: Vec<[u32; 4]> = Vec::new();
        let total = self.tile_count();
        for (wi, &word_orig) in self.bits.iter().enumerate() {
            let mut w = word_orig;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let idx = base + tz;
                if idx < total {
                    let tx = (idx as u32) % self.cols;
                    let ty = (idx as u32) / self.cols;
                    let ox = tx << DIRTY_TILE_SHIFT;
                    let oy = ty << DIRTY_TILE_SHIFT;
                    let b = self.tile_bounds_px[idx];
                    rects.push([
                        (ox + b[0] as u32).saturating_sub(margin),
                        (oy + b[1] as u32).saturating_sub(margin),
                        (ox + b[2] as u32 + margin).min(self.width),
                        (oy + b[3] as u32 + margin).min(self.height),
                    ]);
                }
                w &= w - 1;
            }
        }
        for [rx0, ry0, rx1, ry1] in rects {
            self.mark_rect(rx0, ry0, rx1, ry1);
        }
    }

    /// Emits exact tight pixel rects from each dirty tile's `tile_bounds_px`, merged horizontally
    /// and vertically when adjacent ranges match cleanly (zero wasted work on untouched parts of a tile!).
    pub fn collect_tight_merged_rects(&self, out: &mut Vec<[u32; 4]>) {
        out.clear();
        if self.is_empty() {
            return;
        }
        if self.is_full() {
            let all_full = (0..self.tile_count()).all(|idx| {
                let tx = (idx as u32) % self.cols;
                let ty = (idx as u32) / self.cols;
                let tw = (self.width - (tx << DIRTY_TILE_SHIFT)).min(DIRTY_TILE_SIZE) as u8;
                let th = (self.height - (ty << DIRTY_TILE_SHIFT)).min(DIRTY_TILE_SIZE) as u8;
                self.tile_bounds_px[idx] == [0, 0, tw, th]
            });
            if all_full {
                out.push([0, 0, self.width, self.height]);
                return;
            }
        }
        for ty in 0..self.rows {
            let oy = ty << DIRTY_TILE_SHIFT;
            let row_base = (ty as usize) * (self.cols as usize);
            let mut tx = 0u32;
            while tx < self.cols {
                let idx = row_base + (tx as usize);
                if (self.bits[idx >> 6] & (1u64 << (idx & 63))) == 0 {
                    tx += 1;
                    continue;
                }
                let b = self.tile_bounds_px[idx];
                let mut x0 = (tx << DIRTY_TILE_SHIFT) + b[0] as u32;
                let y0 = oy + b[1] as u32;
                let mut x1 = ((tx << DIRTY_TILE_SHIFT) + b[2] as u32).min(self.width);
                let y1 = (oy + b[3] as u32).min(self.height);
                // Merge horizontally with immediately adjacent dirty tiles that share exact [y0, y1] and touch x1.
                tx += 1;
                while tx < self.cols {
                    let nidx = row_base + (tx as usize);
                    if (self.bits[nidx >> 6] & (1u64 << (nidx & 63))) == 0 {
                        break;
                    }
                    let nb = self.tile_bounds_px[nidx];
                    let nx0 = (tx << DIRTY_TILE_SHIFT) + nb[0] as u32;
                    let ny0 = oy + nb[1] as u32;
                    let ny1 = (oy + nb[3] as u32).min(self.height);
                    if nx0 == x1 && ny0 == y0 && ny1 == y1 {
                        x1 = ((tx << DIRTY_TILE_SHIFT) + nb[2] as u32).min(self.width);
                        tx += 1;
                    } else {
                        break;
                    }
                }
                let _ = &mut x0;
                // Merge vertically with a strip on the immediately previous row sharing exact [x0, x1] and touching y0.
                let mut merged = false;
                for prev in out.iter_mut().rev() {
                    if prev[3] < y0 {
                        break;
                    }
                    if prev[3] == y0 && prev[0] == x0 && prev[2] == x1 {
                        prev[3] = y1;
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    out.push([x0, y0, x1, y1]);
                }
            }
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bits.iter().all(|&w| w == 0)
    }

    pub fn dirty_count(&self) -> u32 {
        self.bits.iter().map(|w| w.count_ones()).sum()
    }

    pub fn is_full(&self) -> bool {
        self.dirty_count() as usize >= self.tile_count()
    }

    pub fn union_with(&mut self, other: &DirtyTileGrid) {
        if self.bits.len() != other.bits.len() {
            self.mark_all();
            return;
        }
        let total = self.tile_count();
        for (wi, &word_orig) in other.bits.iter().enumerate() {
            let mut w = word_orig;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let idx = base + tz;
                if idx < total {
                    let ob = other.tile_bounds_px[idx];
                    self.mark_tile_local_rect(idx as u32, ob[0], ob[1], ob[2], ob[3]);
                }
                w &= w - 1;
            }
        }
    }

    pub fn tile_bounds(&self, tile_idx: u32) -> [u32; 4] {
        let tx = tile_idx % self.cols;
        let ty = tile_idx / self.cols;
        let x0 = tx << DIRTY_TILE_SHIFT;
        let y0 = ty << DIRTY_TILE_SHIFT;
        let x1 = (x0 + DIRTY_TILE_SIZE).min(self.width);
        let y1 = (y0 + DIRTY_TILE_SIZE).min(self.height);
        [x0, y0, x1, y1]
    }

    pub fn collect_dirty_tile_indices(&self, out: &mut Vec<u32>) {
        out.clear();
        let total = self.tile_count();
        for (wi, &word_orig) in self.bits.iter().enumerate() {
            let mut w = word_orig;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let idx = base + tz;
                if idx < total {
                    out.push(idx as u32);
                }
                w &= w - 1;
            }
        }
    }

    /// Computes bottom-up `[x0, y0, x1, y1]` bounding box of all dirty tiles (or `None` if empty).
    pub fn bounding_rect(&self) -> Option<[u32; 4]> {
        if self.is_empty() {
            return None;
        }
        let mut min_tx = self.cols;
        let mut min_ty = self.rows;
        let mut max_tx = 0u32;
        let mut max_ty = 0u32;
        let total = self.tile_count();
        for (wi, &word_orig) in self.bits.iter().enumerate() {
            let mut w = word_orig;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let idx = base + tz;
                if idx < total {
                    let tx = (idx as u32) % self.cols;
                    let ty = (idx as u32) / self.cols;
                    min_tx = min_tx.min(tx);
                    min_ty = min_ty.min(ty);
                    max_tx = max_tx.max(tx);
                    max_ty = max_ty.max(ty);
                }
                w &= w - 1;
            }
        }
        Some([
            min_tx << DIRTY_TILE_SHIFT,
            min_ty << DIRTY_TILE_SHIFT,
            ((max_tx + 1) << DIRTY_TILE_SHIFT).min(self.width),
            ((max_ty + 1) << DIRTY_TILE_SHIFT).min(self.height),
        ])
    }

    /// Merges adjacent dirty tiles into horizontal strips and collapses vertically identical strips,
    /// returning bottom-up `[x0, y0, x1, y1]` pixel rects (minimizing loop overhead & `glTexSubImage2D` calls
    /// while NEVER merging across distant UV islands or symmetry mirrors!).
    pub fn collect_merged_rects(&self, out: &mut Vec<[u32; 4]>) {
        out.clear();
        if self.is_empty() {
            return;
        }
        if self.is_full() {
            out.push([0, 0, self.width, self.height]);
            return;
        }
        for ty in 0..self.rows {
            let y0 = ty << DIRTY_TILE_SHIFT;
            let y1 = (y0 + DIRTY_TILE_SIZE).min(self.height);
            let mut tx = 0u32;
            while tx < self.cols {
                if !self.is_tile_dirty(tx, ty) {
                    tx += 1;
                    continue;
                }
                let run_start = tx;
                while tx < self.cols && self.is_tile_dirty(tx, ty) {
                    tx += 1;
                }
                let x0 = run_start << DIRTY_TILE_SHIFT;
                let x1 = (tx << DIRTY_TILE_SHIFT).min(self.width);
                // Merge vertically with a strip on the immediately previous row sharing exact [x0, x1].
                let mut merged = false;
                for prev in out.iter_mut().rev() {
                    if prev[3] < y0 {
                        break;
                    }
                    if prev[3] == y0 && prev[0] == x0 && prev[2] == x1 {
                        prev[3] = y1;
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    out.push([x0, y0, x1, y1]);
                }
            }
        }
    }

    /// Same merged strips converted to top-down `[x, y_top, w, h]` rects for OpenGL `glTexSubImage2D`.
    pub fn collect_merged_rects_flipped(&self, out: &mut Vec<[u32; 4]>) {
        self.collect_merged_rects(out);
        let h = self.height;
        for r in out.iter_mut() {
            let [x0, y0, x1, y1] = *r;
            *r = [x0, h - y1, x1 - x0, y1 - y0];
        }
    }
}

pub type UndoPixelEntry = (usize, ([f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4]));

/// Cache-line-friendly packed pixel for a sparse 64×64 below-stack tile (56 bytes per pixel).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct BelowTilePx {
    pub bc: [f32; 4],
    pub mt: f32,
    pub rg: f32,
    pub ht: f32,
    pub ao: f32,
    pub nr: [f32; 3],
    pub em: [f32; 3],
}

impl Default for BelowTilePx {
    fn default() -> Self {
        Self {
            bc: [0.5, 0.5, 0.5, 1.0],
            mt: 0.0,
            rg: 0.5,
            ht: 0.5,
            ao: 1.0,
            nr: [0.5, 0.5, 1.0],
            em: [0.0, 0.0, 0.0],
        }
    }
}

/// Sparse per-tile cache of the flattened layer stack strictly BELOW `active_layer_id`.
/// Allocates ONLY touched 64×64 tiles (224 KiB/tile vs 448 MB full 2K PbrTextureSet!),
/// reducing multi-layer compositing from `O(L × touched_px)` to `O(1 × touched_px)`!
#[derive(Debug, Clone)]
pub struct BelowLayerCache {
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub rows: u32,
    pub active_layer_id: u32,
    pub active_layer_idx: usize,
    pub valid_tiles: DirtyTileGrid,
    pub tiles: Vec<Option<Box<[BelowTilePx; 4096]>>>,
}

impl BelowLayerCache {
    pub fn new(width: u32, height: u32, active_layer_id: u32, active_layer_idx: usize) -> Self {
        let valid_tiles = DirtyTileGrid::new(width, height);
        let cols = valid_tiles.cols;
        let rows = valid_tiles.rows;
        let total = (cols as usize) * (rows as usize);
        Self {
            width,
            height,
            cols,
            rows,
            active_layer_id,
            active_layer_idx,
            valid_tiles,
            tiles: vec![None; total],
        }
    }

    #[inline]
    pub fn invalidate(&mut self) {
        self.valid_tiles.clear();
    }
}

/// Reusable zero-allocation scratch buffers for multi-threaded tile-binned 3D ribbon painting.
#[derive(Debug, Default, Clone)]
pub struct RibbonScratch {
    pub tri_seen: Vec<u64>,
    pub cand_tris: Vec<u32>,
    pub query_buf: Vec<u32>,
    pub tile_bins: Vec<(u32, u32)>,
    pub active_tiles: Vec<(u32, usize, usize)>,
    pub tile_hits: Vec<u32>,
    pub tile_px_bounds: Vec<[u8; 4]>,
    pub tile_undos: Vec<Vec<UndoPixelEntry>>,
}

/// Bound the brush box in atlas pixels using the triangle's affine world-to-UV map.
/// Drop the dominant normal axis for a stable 2D inverse. An ill-conditioned
/// triangle keeps the original bounds, as do the small faces on dense meshes.
fn brush_pixel_bounds(
    v: [[f32; 3]; 3],
    p: [[f32; 2]; 3],
    lo: [f32; 3],
    hi: [f32; 3],
) -> Option<[[f64; 2]; 2]> {
    let edge = |i: usize| -> [f64; 3] {
        std::array::from_fn(|k| v[i][k] as f64 - v[0][k] as f64)
    };
    let a = edge(1);
    let b = edge(2);
    let mut best = (0, 1, 0.0_f64);
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let d = a[i] * b[j] - a[j] * b[i];
        if d.abs() > best.2.abs() {
            best = (i, j, d);
        }
    }
    let (i, j, det) = best;
    let scale = a.iter().chain(&b).fold(0.0_f64, |s, x| s.max(x.abs()));
    let uv_edge = |n: usize, k: usize| p[n][k] as f64 - p[0][k] as f64;
    let (u, w) = (uv_edge(1, 0), uv_edge(1, 1));
    let (x, y) = (uv_edge(2, 0), uv_edge(2, 1));
    let span = u.abs().max(w.abs()).max(x.abs()).max(y.abs());
    if det.abs() <= scale * scale * 1e-4 || (u * y - w * x).abs() <= span * span * 0.01 {
        return None;
    }
    // Include f32 barycentric rounding and incremental stepping across a 64px row.
    let axis = |k: usize| {
        let mid = (hi[k] as f64 + lo[k] as f64) * 0.5;
        let pad = scale * 0.001 + (v[0][k] as f64).abs() * 0.00002;
        (mid - v[0][k] as f64, (hi[k] as f64 - lo[k] as f64) * 0.5 + pad)
    };
    let (mx, rx) = axis(i);
    let (my, ry) = axis(j);
    let bounds = std::array::from_fn(|k| {
        let dx = (uv_edge(1, k) * b[j] - uv_edge(2, k) * a[j]) / det;
        let dy = (uv_edge(2, k) * a[i] - uv_edge(1, k) * b[i]) / det;
        let center = p[0][k] as f64 + dx * mx + dy * my;
        let radius = dx.abs() * rx + dy.abs() * ry + 2.0;
        [center - radius, center + radius]
    });
    bounds.iter().flatten().all(|n| n.is_finite()).then_some(bounds)
}


/// Bins all mesh triangles overlapping a ribbon of 3D brush spheres (`centers`, `radius`)
/// into 64×64 UV tiles so worker threads can rasterize each tile in parallel with zero locks!
#[allow(clippy::too_many_arguments)]
pub fn bin_ribbon_triangles_by_uv_tile(
    geom: &GeometryStore,
    attrs: &AttributeStore,
    precomputed_tri_uvs: Option<&[[f32; 2]]>,
    ray_bvh: Option<&RayBvh>,
    pbvh: Option<&crate::pbvh::Pbvh>,
    w: u32,
    h: u32,
    udim_cols: u32,
    udim_rows: u32,
    face_group_filter: Option<i32>,
    sym_groups: &[&[[f32; 3]]],
    radius: f32,
    front_face_normal: Option<[f32; 3]>,
    front_face_min_dot: f32,
    scratch: &mut RibbonScratch,
) {
    scratch.cand_tris.clear();
    scratch.tile_bins.clear();
    scratch.active_tiles.clear();

    let tc = geom.tri_count();
    if tc == 0 || sym_groups.is_empty() || !radius.is_finite() {
        return;
    }
    let corner_uvs = precomputed_tri_uvs
        .filter(|u| u.len() == tc * 3)
        .or_else(|| attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3));
    let vert_uvs = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    if corner_uvs.is_none() && vert_uvs.is_none() {
        return;
    }
    let face_sets = if face_group_filter.is_some() {
        attrs.get_i32(AttrDomain::Face, semantic::FACE_SET)
    } else {
        None
    };

    let words = (tc + 63) >> 6;
    if scratch.tri_seen.len() < words {
        scratch.tri_seen.resize(words, 0);
    }

    let r = radius.max(1e-5);
    let tile_cols = (w + DIRTY_TILE_SIZE - 1) >> DIRTY_TILE_SHIFT;
    let tile_rows = (h + DIRTY_TILE_SIZE - 1) >> DIRTY_TILE_SHIFT;
    let mut pbvh_leaves: Vec<u32> = Vec::new();

    // 1. Gather unique candidate triangles across all symmetry ribbon groups using ONE BVH/PBVH sphere query per group!
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for group in sym_groups {
        if group.is_empty() {
            continue;
        }
        let mut gmin = [f32::INFINITY; 3];
        let mut gmax = [f32::NEG_INFINITY; 3];
        for c in *group {
            for k in 0..3 {
                gmin[k] = gmin[k].min(c[k]);
                gmax[k] = gmax[k].max(c[k]);
            }
        }
        for k in 0..3 {
            lo[k] = lo[k].min(gmin[k] - r);
            hi[k] = hi[k].max(gmax[k] + r);
        }
        let mid = [
            0.5 * (gmin[0] + gmax[0]),
            0.5 * (gmin[1] + gmax[1]),
            0.5 * (gmin[2] + gmax[2]),
        ];
        let half_diag = ((gmax[0] - mid[0]).powi(2) + (gmax[1] - mid[1]).powi(2) + (gmax[2] - mid[2]).powi(2)).sqrt();
        let query_r = half_diag + r;

        let use_bvh = if ray_bvh.is_some_and(|bvh| bvh.query_sphere(mid, query_r, &mut scratch.query_buf)) {
            true
        } else if let Some(p) = pbvh.filter(|p| p.valid && !p.leaves.is_empty()) {
            p.query_sphere(mid, query_r, &mut pbvh_leaves);
            scratch.query_buf.clear();
            for &li in &pbvh_leaves {
                scratch.query_buf.extend_from_slice(p.leaf_tris_slice(li as usize));
            }
            true
        } else {
            false
        };
        let iter_len = if use_bvh { scratch.query_buf.len() } else { tc };
        for i in 0..iter_len {
            let t = if use_bvh { scratch.query_buf[i] as usize } else { i };
            if t >= tc {
                continue;
            }
            let wi = t >> 6;
            let bit = 1u64 << (t & 63);
            if (scratch.tri_seen[wi] & bit) != 0 {
                continue;
            }
            if let Some(target_gid) = face_group_filter {
                let fid = geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                let gid = face_sets.and_then(|fs| fs.get(fid).copied()).unwrap_or(0);
                if gid != target_gid {
                    continue;
                }
            }
            let tb = t * 3;
            let (a, b, c) = (
                geom.tri_indices[tb] as usize,
                geom.tri_indices[tb + 1] as usize,
                geom.tri_indices[tb + 2] as usize,
            );
            let minx = geom.px[a].min(geom.px[b]).min(geom.px[c]);
            let maxx = geom.px[a].max(geom.px[b]).max(geom.px[c]);
            if gmax[0] + r < minx || gmin[0] - r > maxx {
                continue;
            }
            let miny = geom.py[a].min(geom.py[b]).min(geom.py[c]);
            let maxy = geom.py[a].max(geom.py[b]).max(geom.py[c]);
            if gmax[1] + r < miny || gmin[1] - r > maxy {
                continue;
            }
            let minz = geom.pz[a].min(geom.pz[b]).min(geom.pz[c]);
            let maxz = geom.pz[a].max(geom.pz[b]).max(geom.pz[c]);
            if gmax[2] + r < minz || gmin[2] - r > maxz {
                continue;
            }
            // Fast triangle-level front-face cull only when single symmetry copy (no mirrored normals)
            if sym_groups.len() == 1 {
                if let Some(fnrm) = front_face_normal {
                    let da = geom.nx[a] * fnrm[0] + geom.ny[a] * fnrm[1] + geom.nz[a] * fnrm[2];
                    let db = geom.nx[b] * fnrm[0] + geom.ny[b] * fnrm[1] + geom.nz[b] * fnrm[2];
                    let dc = geom.nx[c] * fnrm[0] + geom.ny[c] * fnrm[1] + geom.nz[c] * fnrm[2];
                    if da.max(db).max(dc) < front_face_min_dot {
                        continue;
                    }
                }
            }
            scratch.tri_seen[wi] |= bit;
            scratch.cand_tris.push(t as u32);
        }
    }

    // Clear ONLY the touched bitset words so next ribbon is O(cand_tris), never O(total_tris)!
    for &t in &scratch.cand_tris {
        scratch.tri_seen[(t as usize) >> 6] = 0;
    }
    if scratch.cand_tris.is_empty() {
        return;
    }

    // 2. Intersect large UV bounds with the footprint of all symmetry copies.
    for &t_u32 in &scratch.cand_tris {
        let t = t_u32 as usize;
        let tb = t * 3;
        let uvs = if let Some(cu) = corner_uvs {
            [cu[tb], cu[tb + 1], cu[tb + 2]]
        } else if let Some(vu) = vert_uvs {
            let (a, b, c) = (
                geom.tri_indices[tb] as usize,
                geom.tri_indices[tb + 1] as usize,
                geom.tri_indices[tb + 2] as usize,
            );
            if a >= vu.len() || b >= vu.len() || c >= vu.len() {
                continue;
            }
            [vu[a], vu[b], vu[c]]
        } else {
            continue;
        };
        let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
        let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if denom.abs() < 1e-8 {
            continue;
        }
        let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32 - 1).clamp(0, w as i32 - 1) as u32;
        let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32 + 1).clamp(0, w as i32 - 1) as u32;
        let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32 - 1).clamp(0, h as i32 - 1) as u32;
        let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32 + 1).clamp(0, h as i32 - 1) as u32;
        let mut tx0 = (x0 >> DIRTY_TILE_SHIFT).min(tile_cols - 1);
        let mut tx1 = (x1 >> DIRTY_TILE_SHIFT).min(tile_cols - 1);
        let mut ty0 = (y0 >> DIRTY_TILE_SHIFT).min(tile_rows - 1);
        let mut ty1 = (y1 >> DIRTY_TILE_SHIFT).min(tile_rows - 1);
        if tx1 - tx0 > 1 || ty1 - ty0 > 1 {
            let vertices = std::array::from_fn(|k| {
                let i = geom.tri_indices[tb + k] as usize;
                [geom.px[i], geom.py[i], geom.pz[i]]
            });
            if let Some([[xmin, xmax], [ymin, ymax]]) = brush_pixel_bounds(vertices, [p0, p1, p2], lo, hi) {
                tx0 = tx0.max(xmin as u32 >> DIRTY_TILE_SHIFT);
                tx1 = tx1.min(xmax as u32 >> DIRTY_TILE_SHIFT);
                ty0 = ty0.max(ymin as u32 >> DIRTY_TILE_SHIFT);
                ty1 = ty1.min(ymax as u32 >> DIRTY_TILE_SHIFT);
            }
        }
        for ty in ty0..=ty1 {
            let row_base = ty * tile_cols;
            for tx in tx0..=tx1 {
                scratch.tile_bins.push((row_base + tx, t_u32));
            }
        }
    }

    if scratch.tile_bins.is_empty() {
        return;
    }
    scratch.tile_bins.sort_unstable_by_key(|&(tile, _)| tile);
    let mut start = 0usize;
    while start < scratch.tile_bins.len() {
        let tile = scratch.tile_bins[start].0;
        let mut end = start + 1;
        while end < scratch.tile_bins.len() && scratch.tile_bins[end].0 == tile {
            end += 1;
        }
        scratch.active_tiles.push((tile, start, end));
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_layers::{MaterialLayerStack, MultiChannelBrush, PbrChannelMask};
    use crate::primitives::make_uv_sphere;
    use crate::sculpt::{FalloffCurve, SymmetryFlags};

    #[test]
    fn large_uv_faces_bin_only_the_brush_footprint() {
        let mesh = crate::primitives::make_grid(2.0, 2.0, 1, 1);
        let mut scratch = RibbonScratch::default();
        for offset in [0.0, 0.25] {
            let left = [[-offset, 0.0, 0.0]];
            let right = [[offset, 0.0, 0.0]];
            bin_ribbon_triangles_by_uv_tile(
                &mesh.geom, &mesh.attrs, None, None, None, 4096, 4096, 1, 1,
                None, &[&left, &right], 0.02, None, 0.0, &mut scratch,
            );
            let n = (offset * 32.0) as u32;
            assert_eq!(scratch.active_tiles.len(), (2 * (2 + 2 * n)) as usize);
            for y in [31, 32] {
                for x in [31 - n, 32 - n, 31 + n, 32 + n] {
                    assert!(scratch.active_tiles.iter().any(|t| t.0 == y * 64 + x));
                }
            }
        }
    }

    #[test]
    fn tiled_ribbon_stays_sparse_across_symmetry_and_matches_single_dabs() {
        let mut mesh = make_uv_sphere(1.0, 32, 20);
        mesh.ensure_ray_bvh();
        let mut stack_ribbon = MaterialLayerStack::new(1024, 1024);
        stack_ribbon.add_fill_layer("Base", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5, 0.5);
        let pl_r = stack_ribbon.add_paint_layer("Paint");
        stack_ribbon.evaluate_dirty();
        let mut out_base = vec![0u32; 1024 * 1024];
        let mut out_aorm = vec![0u32; 1024 * 1024];
        let mut out_nrm = vec![0u32; 1024 * 1024];
        let mut out_em = vec![0u32; 1024 * 1024];
        let mut rects = [[0u32; 4]; 64];
        let _ = stack_ribbon.pack_dirty_pbr_tiles_argb_flipped(
            &mut out_base,
            &mut out_aorm,
            Some(&mut out_nrm),
            Some(&mut out_em),
            &mut rects,
            true,
        );

        let mut stack_seq = MaterialLayerStack::new(1024, 1024);
        stack_seq.add_fill_layer("Base", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5, 0.5);
        let pl_s = stack_seq.add_paint_layer("Paint");
        stack_seq.evaluate_dirty();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.9, 0.15, 0.25, 1.0],
            radius: 0.18,
            strength: 0.75,
            falloff: FalloffCurve::Smooth,
            symmetry: SymmetryFlags::X,
            ..Default::default()
        };
        // Opposite X-hemisphere strokes (u ~ 0.05 vs u ~ 0.45 on 1024px) must stay disjoint sparse tiles!
        let pts: Vec<[f32; 3]> = (0..12)
            .map(|i| {
                let y = -0.28 + 0.05 * i as f32;
                let x = 0.90;
                let z = (1.0 - x * x - y * y).max(0.01).sqrt();
                [x, y, z]
            })
            .collect();

        let hits_r = stack_ribbon.paint_3d_material_ribbon(&mesh, pl_r, &pts, brush, None, 1.0, [0.0; 3], 1, 1, false);
        assert!(hits_r > 0);
        // Dirty tiles with X symmetry must stay a tiny fraction of all 256 tiles (never exploding into a full bbox!).
        let touched_tiles = stack_ribbon.dirty_tile_count();
        assert!(touched_tiles <= 40, "Expected sparse dirty tiles (<=40/256), got {touched_tiles}");

        let (rcnt, ch_mask) = stack_ribbon.pack_dirty_pbr_tiles_argb_flipped(
            &mut out_base,
            &mut out_aorm,
            Some(&mut out_nrm),
            Some(&mut out_em),
            &mut rects,
            false,
        );
        assert!(rcnt >= 2, "X-symmetry must emit separate disjoint tile strips (got {rcnt})");
        assert_eq!(ch_mask, PACK_CH_BASE, "BaseColor-only stroke must pack ONLY BaseColor channel");
        let packed_px: u32 = rects[..rcnt as usize].iter().map(|r| r[2] * r[3]).sum();
        assert!(packed_px < (1024 * 1024) / 4, "Sparse tile pack must cover <25% of 1024x1024 (got {packed_px})");

        for &p in &pts {
            stack_seq.paint_3d_material_dab(&mesh, pl_s, p, brush, None, 1.0, [0.0; 3], 1, 1, false);
        }
        stack_seq.evaluate_dirty();

        let mut max_diff = 0.0f32;
        for (a, b) in stack_ribbon.composite.base_color.data.iter().zip(stack_seq.composite.base_color.data.iter()) {
            for k in 0..3 {
                max_diff = max_diff.max((a[k] - b[k]).abs());
            }
        }
        assert!(max_diff < 1e-3, "Tiled ribbon must match sequential dabs identically (max_diff={max_diff})");
    }

    #[test]
    fn below_cache_keeps_layer_passes_constant_and_matches_full_eval() {
        let mut mesh = make_uv_sphere(1.0, 32, 20);
        mesh.ensure_ray_bvh();
        let brush = MultiChannelBrush {
            channels: PbrChannelMask(
                PbrChannelMask::BASE_COLOR.0
                    | PbrChannelMask::METALLIC.0
                    | PbrChannelMask::ROUGHNESS.0
                    | PbrChannelMask::HEIGHT.0,
            ),
            base_color: [0.85, 0.20, 0.45, 1.0],
            metallic: 0.35,
            roughness: 0.25,
            height: 0.72,
            radius: 0.22,
            strength: 0.80,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        let pts = [[0.0f32, 0.0, 1.0], [0.06, 0.02, 0.998], [0.12, 0.04, 0.992]];

        let run_case = |extra_layers: usize| -> (u32, f32) {
            let mut stack = MaterialLayerStack::new(256, 256);
            stack.add_fill_layer("Base", [0.75, 0.75, 0.78, 1.0], 0.0, 0.5, 0.5);
            for li in 0..extra_layers {
                let lid = stack.add_paint_layer(&format!("Mid{li}"));
                let mb = MultiChannelBrush {
                    channels: PbrChannelMask(PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::ROUGHNESS.0),
                    base_color: [0.2 + 0.03 * li as f32, 0.4, 0.7, 1.0],
                    roughness: 0.6,
                    radius: 0.35,
                    strength: 0.4,
                    ..Default::default()
                };
                stack.paint_3d_material_dab(&mesh, lid, [0.05, 0.0, 0.998], mb, None, 1.0, [0.0; 3], 1, 1, false);
            }
            let top = stack.add_paint_layer("Top");
            stack.evaluate_dirty();

            // First stroke populates sparse below-tiles; second stroke hits them O(1).
            stack.paint_3d_material_ribbon(&mesh, top, &pts, brush, None, 1.0, [0.0; 3], 1, 1, false);
            stack.evaluate_dirty();
            stack.paint_3d_material_ribbon(&mesh, top, &pts, brush, None, 1.0, [0.0; 3], 1, 1, false);
            stack.evaluate_dirty();
            let passes = stack.last_eval_layer_pass_count();

            let mut reference = stack.clone();
            reference.evaluate_full();
            let mut max_diff = 0.0f32;
            for (a, b) in stack.composite.base_color.data.iter().zip(reference.composite.base_color.data.iter()) {
                for k in 0..3 {
                    max_diff = max_diff.max((a[k] - b[k]).abs());
                }
            }
            for (a, b) in stack.composite.normal.data.iter().zip(reference.composite.normal.data.iter()) {
                for k in 0..3 {
                    max_diff = max_diff.max((a[k] - b[k]).abs());
                }
            }
            for (a, b) in stack.composite.roughness.data.iter().zip(reference.composite.roughness.data.iter()) {
                max_diff = max_diff.max((a[0] - b[0]).abs());
            }
            (passes, max_diff)
        };

        let (passes_2, diff_2) = run_case(0);
        let (passes_16, diff_16) = run_case(14);
        assert_eq!(passes_2, 1, "2-layer stack should composite in 1 fused pass");
        assert_eq!(passes_16, 1, "16-layer stack should still composite in 1 fused pass via sparse below-cache");
        assert!(diff_2 < 1e-4, "2-layer fused eval must match evaluate_full (max_diff={diff_2})");
        assert!(diff_16 < 1e-4, "16-layer sparse below-cache eval must match evaluate_full (max_diff={diff_16})");
    }

    #[test]
    fn below_cache_repaint_on_filled_black_layer_never_corrupts_surrounding_64px_tiles() {
        let mut mesh = make_uv_sphere(1.0, 32, 20);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(512, 512);
        // Layer 0: default grey fill; Layer 1: intermediate paint; Layer 2: completely filled black paint layer (triggers Case B BelowLayerCache).
        stack.add_fill_layer("BaseGrey", [0.75, 0.75, 0.78, 1.0], 0.0, 0.5, 0.5);
        let _mid = stack.add_paint_layer("Mid");
        let black_layer = stack.add_paint_layer("BlackTop");
        let black_fill = MultiChannelBrush {
            channels: PbrChannelMask::ALL,
            base_color: [0.0, 0.0, 0.0, 1.0],
            metallic: 0.0,
            roughness: 1.0,
            height: 0.5,
            radius: 1.0,
            strength: 1.0,
            ..Default::default()
        };
        stack.polygon_fill_3d(&mesh, black_layer, 0, crate::material_layers::PolygonFillMode::ConnectedMesh, false, black_fill, 1.0);
        stack.evaluate_dirty();

        // Now paint a small stroke with Height enabled (triggers ±1px normal expansion into neighbor 64×64 tiles)
        // and another stroke with BaseColor-only (tests ch_gate preservation on neighbor channels).
        let dab_with_height = MultiChannelBrush {
            channels: PbrChannelMask(PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::HEIGHT.0),
            base_color: [0.0, 0.0, 0.0, 1.0],
            roughness: 1.0,
            height: 0.5,
            radius: 0.14,
            strength: 0.85,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        stack.paint_3d_material_ribbon(&mesh, black_layer, &[[0.0, 0.0, 1.0]], dab_with_height, None, 1.0, [0.0; 3], 1, 1, false);
        stack.evaluate_dirty();

        let dab_base_only = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.0, 0.0, 0.0, 1.0],
            roughness: 1.0,
            radius: 0.14,
            strength: 0.85,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        stack.paint_3d_material_ribbon(&mesh, black_layer, &[[0.6, 0.2, 0.77]], dab_base_only, None, 1.0, [0.0; 3], 1, 1, false);
        stack.evaluate_dirty();

        let mut reference = stack.clone();
        reference.evaluate_full();
        let mut max_bc_diff = 0.0f32;
        let mut max_rg_diff = 0.0f32;
        for (a, b) in stack.composite.base_color.data.iter().zip(reference.composite.base_color.data.iter()) {
            for k in 0..3 {
                max_bc_diff = max_bc_diff.max((a[k] - b[k]).abs());
            }
        }
        for (a, b) in stack.composite.roughness.data.iter().zip(reference.composite.roughness.data.iter()) {
            max_rg_diff = max_rg_diff.max((a[0] - b[0]).abs());
        }
        assert!(max_bc_diff < 1e-4, "Repainting black layer leaked grey 64px tiles (max_bc_diff={max_bc_diff})");
        assert!(max_rg_diff < 1e-4, "Repainting black layer corrupted roughness on 64px tiles (max_rg_diff={max_rg_diff})");
    }

    #[test]
    fn smooth_emissive_stroke_across_diagonal_uv_seam_has_no_dark_notch() {
        use crate::attr::{semantic, AttrColumn, AttrDomain, AttrType};
        use crate::Mesh;

        let mut mesh = Mesh::from_triangles(
            "SeamPlane",
            &[
                0.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 1.0, 0.0,
                0.0, 1.0, 0.0,
            ],
            &[0, 1, 2, 0, 2, 3],
        );
        // Separate the two triangles into two disjoint UV islands sharing diagonal edge (0, 2) as a UV seam!
        let corner_uvs = vec![
            [0.10, 0.15], [0.42, 0.15], [0.42, 0.47],
            [0.56, 0.52], [0.88, 0.84], [0.56, 0.84],
        ];
        if let AttrColumn::Vec2(v) = mesh.attrs.ensure_column(AttrDomain::Corner, semantic::UV0, AttrType::Vec2, corner_uvs.len()) {
            v.copy_from_slice(&corner_uvs);
        }
        mesh.ensure_ray_bvh();

        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_fill_layer("Dark", [0.05, 0.05, 0.05, 1.0], 0.0, 0.9, 0.5);
        let em_layer = stack.add_paint_layer("Glow");
        stack.evaluate_dirty();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask::EMISSIVE,
            emissive: [1.0, 0.85, 0.4],
            radius: 0.35,
            strength: 1.0,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        let hits = stack.paint_3d_material_ribbon(&mesh, em_layer, &[[0.5, 0.5, 0.0]], brush, None, 1.0, [0.0; 3], 1, 1, false);
        assert!(hits > 0);
        stack.evaluate_dirty();

        // Sample right at the seam midpoint (t=0.5 along diagonal edge 0->2) on BOTH UV islands via bilinear sample!
        let uv_a = [0.26f32, 0.31f32];
        let uv_b = [0.72f32, 0.68f32];
        let em_a = stack.composite.emissive.sample_wrap(uv_a[0], uv_a[1]);
        let em_b = stack.composite.emissive.sample_wrap(uv_b[0], uv_b[1]);
        assert!(em_a[0] > 0.92, "Island A seam edge must not dip dark under bilinear sampling (got {:?})", em_a);
        assert!(em_b[0] > 0.92, "Island B seam edge must not dip dark under bilinear sampling (got {:?})", em_b);
        assert!((em_a[0] - em_b[0]).abs() < 0.05, "Seam sides must match smoothly: A={:?}, B={:?}", em_a, em_b);
    }

    #[test]
    fn smooth_sphere_paint_has_no_shared_vertex_speckles() {
        let mut mesh = crate::primitives::make_uv_sphere(1.0, 32, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(512, 512);
        stack.add_fill_layer("White", [0.85, 0.85, 0.88, 1.0], 0.0, 0.5, 0.5);
        let paint_layer = stack.add_paint_layer("Dark");
        stack.evaluate_dirty();

        // Low-strength smooth brush: any double/6x-painted shared UV vertex or edge creates an obvious dark speckle!
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.05, 0.05, 0.05, 1.0],
            radius: 0.45,
            strength: 0.25,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        let hits = stack.paint_3d_material_ribbon(
            &mesh,
            paint_layer,
            &[[0.0, 0.0, 1.0], [0.15, 0.12, 0.98], [0.28, 0.24, 0.93]],
            brush,
            None,
            1.0,
            [0.0; 3],
            1,
            1,
            false,
        );
        assert!(hits > 100);
        stack.evaluate_dirty();

        let w = 512usize;
        let h = 512usize;
        let data = &stack.composite.base_color.data;
        let mut max_speckle = 0.0f32;
        for y in 4..(h - 4) {
            for x in 4..(w - 4) {
                let c = data[y * w + x][0];
                let n_avg = 0.25
                    * (data[y * w + (x - 1)][0]
                        + data[y * w + (x + 1)][0]
                        + data[(y - 1) * w + x][0]
                        + data[(y + 1) * w + x][0]);
                // Isolated dark dot (c much lower than all 4 neighbors).
                let all_brighter = data[y * w + (x - 1)][0] > c + 0.05
                    && data[y * w + (x + 1)][0] > c + 0.05
                    && data[(y - 1) * w + x][0] > c + 0.05
                    && data[(y + 1) * w + x][0] > c + 0.05;
                if all_brighter {
                    max_speckle = max_speckle.max(n_avg - c);
                }
            }
        }
        assert!(
            max_speckle < 0.03,
            "Found isolated dark speckle dot on smoothly painted UV sphere (max_speckle={max_speckle:.4})"
        );
    }

    #[test]
    fn dirty_tile_grid_exact_pixel_bounds_avoid_neighbor_tile_explosion() {
        let mut grid = DirtyTileGrid::new(1024, 1024);
        // Paint a 16x16 region well inside tile (2, 3): [140..156, 210..226].
        grid.mark_rect(140, 210, 156, 226);
        assert_eq!(grid.dirty_count(), 1);
        grid.expand_pixels_by(1);
        assert_eq!(
            grid.dirty_count(),
            1,
            "±1px Scharr expansion of an interior rect must stay strictly in 1 tile (never 9!)"
        );
        let mut tight = Vec::new();
        grid.collect_tight_merged_rects(&mut tight);
        assert_eq!(tight, vec![[139, 209, 157, 227]]);

        // Paint touching the left boundary of tile (5, 5) at x=320: ±1px crosses into ONLY tile (4, 5) as a 1px strip.
        let mut edge_grid = DirtyTileGrid::new(1024, 1024);
        edge_grid.mark_rect(320, 340, 336, 356);
        edge_grid.expand_pixels_by(1);
        assert_eq!(edge_grid.dirty_count(), 2);
        edge_grid.collect_tight_merged_rects(&mut tight);
        assert_eq!(tight, vec![[319, 339, 337, 357]]);
    }

    #[test]
    fn brushed_copper_incremental_eval_matches_evaluate_full_across_uv_seams() {
        use crate::material_graph::PbrTextureSet;
        use crate::material_layers::{BrushAlignment, BrushMaterialStamp};
        use std::sync::Arc;

        let mut mesh = crate::primitives::make_icosphere(1.0, 4);
        mesh.uv_smart_project(66.0f32.to_radians(), 0.02);
        mesh.ensure_ray_bvh();

        let mut mat = PbrTextureSet::new(64, 64);
        for y in 0..64usize {
            for x in 0..64usize {
                let i = y * 64 + x;
                let grain = ((y as f32 * 0.7).sin() * 0.5 + 0.5) * 0.35;
                mat.base_color.data[i] = [0.85 - grain * 0.2, 0.50 + grain * 0.1, 0.36, 1.0];
                mat.metallic.data[i] = [0.92; 4];
                mat.roughness.data[i] = [0.28 + grain * 0.3; 4];
                mat.height.data[i] = [0.5 + (grain - 0.175) * 0.6; 4];
            }
        }
        let stamp = Arc::new(BrushMaterialStamp::from_pbr(mat));
        assert!(stamp.has_height_variation);

        let mut stack = MaterialLayerStack::new(512, 512);
        stack.seam_blend_px = 4;
        stack.brush_alignment = BrushAlignment::ModelAligned;
        stack.add_fill_layer("Base", [0.75, 0.75, 0.78, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Copper");
        stack.sync_uv_gutter(&mesh);
        stack.evaluate_full();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask(
                PbrChannelMask::BASE_COLOR.0
                    | PbrChannelMask::METALLIC.0
                    | PbrChannelMask::ROUGHNESS.0
                    | PbrChannelMask::HEIGHT.0,
            ),
            radius: 0.22,
            strength: 0.85,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };

        stack.begin_paint_stroke(paint_id);
        for step in 0..5 {
            let a0 = -0.4 + 0.16 * step as f32;
            let pts: Vec<[f32; 3]> = (0..4)
                .map(|k| {
                    let ang = a0 + 0.04 * k as f32;
                    let x = ang.sin() * 0.85;
                    let y = 0.1 * (step as f32 - 2.0);
                    let z = (1.0 - x * x - y * y).max(0.02).sqrt();
                    [x, y, z]
                })
                .collect();
            assert!(
                stack.paint_3d_material_ribbon_stamped(&mesh, paint_id, &pts, brush, Some(&stamp), 1.0, [0.0; 3], 1, 1, false)
                    > 0
            );
            stack.evaluate_dirty();
        }
        stack.end_paint_stroke();

        let mut reference = stack.clone();
        reference.evaluate_full();
        let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).unwrap();
        let mut max_bc = 0.0f32;
        let mut max_ht = 0.0f32;
        let mut max_nr = 0.0f32;
        // Sample every triangle centroid and edge midpoint via bilinear wrap (exact GPU shader footprint!).
        for t in 0..mesh.geom.tri_count() {
            let tb = t * 3;
            let u0 = corner_uvs[tb];
            let u1 = corner_uvs[tb + 1];
            let u2 = corner_uvs[tb + 2];
            let samples = [
                [(u0[0] + u1[0] + u2[0]) / 3.0, (u0[1] + u1[1] + u2[1]) / 3.0],
                [0.5 * (u0[0] + u1[0]), 0.5 * (u0[1] + u1[1])],
                [0.5 * (u1[0] + u2[0]), 0.5 * (u1[1] + u2[1])],
                [0.5 * (u2[0] + u0[0]), 0.5 * (u2[1] + u0[1])],
            ];
            for [u, v] in samples {
                let bca = stack.composite.base_color.sample_wrap(u, v);
                let bcb = reference.composite.base_color.sample_wrap(u, v);
                let nra = stack.composite.normal.sample_wrap(u, v);
                let nrb = reference.composite.normal.sample_wrap(u, v);
                let hta = stack.composite.height.sample_wrap(u, v)[0];
                let htb = reference.composite.height.sample_wrap(u, v)[0];
                for k in 0..3 {
                    max_bc = max_bc.max((bca[k] - bcb[k]).abs());
                    max_nr = max_nr.max((nra[k] - nrb[k]).abs());
                }
                max_ht = max_ht.max((hta - htb).abs());
            }
        }
        assert!(max_bc < 2e-2, "Brushed Copper base_color drift vs evaluate_full: {max_bc}");
        assert!(max_ht < 2e-2, "Brushed Copper height drift vs evaluate_full: {max_ht}");
        assert!(max_nr < 5e-2, "Brushed Copper normal drift vs evaluate_full: {max_nr}");

        // With seam_blend_px = 0, incremental eval must match evaluate_full() across all UV samples to < 1e-4!
        let mut stack0 = MaterialLayerStack::new(512, 512);
        stack0.seam_blend_px = 0;
        stack0.brush_alignment = BrushAlignment::ModelAligned;
        stack0.add_fill_layer("Base", [0.75, 0.75, 0.78, 1.0], 0.0, 0.5, 0.5);
        let pid0 = stack0.add_paint_layer("Copper");
        stack0.sync_uv_gutter(&mesh);
        stack0.evaluate_full();
        assert!(
            stack0.paint_3d_material_ribbon_stamped(&mesh, pid0, &[[0.0, 0.0, 1.0], [0.1, 0.05, 0.99]], brush, Some(&stamp), 1.0, [0.0; 3], 1, 1, false)
                > 0
        );
        stack0.evaluate_dirty();
        let mut ref0 = stack0.clone();
        ref0.evaluate_full();
        let mut exact_bc = 0.0f32;
        let mut exact_nr = 0.0f32;
        for t in 0..mesh.geom.tri_count() {
            let tb = t * 3;
            let u0 = corner_uvs[tb];
            let u1 = corner_uvs[tb + 1];
            let u2 = corner_uvs[tb + 2];
            let c = [(u0[0] + u1[0] + u2[0]) / 3.0, (u0[1] + u1[1] + u2[1]) / 3.0];
            let bca = stack0.composite.base_color.sample_wrap(c[0], c[1]);
            let bcb = ref0.composite.base_color.sample_wrap(c[0], c[1]);
            let nra = stack0.composite.normal.sample_wrap(c[0], c[1]);
            let nrb = ref0.composite.normal.sample_wrap(c[0], c[1]);
            for k in 0..3 {
                exact_bc = exact_bc.max((bca[k] - bcb[k]).abs());
                exact_nr = exact_nr.max((nra[k] - nrb[k]).abs());
            }
        }
        assert!(exact_bc < 1e-4, "Exact Brushed Copper base_color mismatch: {exact_bc}");
        assert!(exact_nr < 1e-3, "Exact Brushed Copper normal mismatch: {exact_nr}");
    }
}
