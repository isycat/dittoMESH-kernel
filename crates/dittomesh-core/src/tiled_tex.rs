//! Texture planes for painted layers and masks, stored as shared 64×64 tiles.
//!
//! A new plane holds one blank tile that every slot points to. Writing to a slot copies that tile first, so a plane
//! costs memory only where it was painted, and a clone (undo, a duplicated layer) shares every tile until one side
//! paints over it.

use std::ops::{Index, IndexMut};
use std::sync::Arc;

use crate::material_graph::{Tex2D, Texture};
use crate::rect_tex::{Rect, crop};
use crate::paint_tile_engine::{DIRTY_TILE_SHIFT, DIRTY_TILE_SIZE};
use crate::pool::parallel_for;

const SIDE: usize = DIRTY_TILE_SIZE as usize;
const MASK: usize = SIDE - 1;
/// Texels in one tile.
pub const TILE_TEXELS: usize = SIDE * SIDE;
/// Texels of one 64×64 tile, row by row. Tiles at the right and top edge keep unused texels.
pub type Tile<const N: usize = 4> = [[f32; N]; TILE_TEXELS];

#[inline]
fn same_bits<const N: usize>(a: [f32; N], b: [f32; N]) -> bool {
    a.map(f32::to_bits) == b.map(f32::to_bits)
}

/// Texels of a [`TiledTex`], indexed by `y * width + x` like the `data` of a [`Tex2D`].
#[derive(Debug, Clone)]
pub struct TileData<const N: usize = 4> {
    width: usize,
    height: usize,
    cols: usize,
    /// When `width` is a power of two, `width_mask == width - 1` and `width_shift == width.trailing_zeros()`;
    /// otherwise `width_mask == usize::MAX` so `locate()` falls back to integer division.
    width_mask: usize,
    width_shift: u32,
    blank: Arc<Tile<N>>,
    /// Empty while the plane has never been needed.
    tiles: Vec<Arc<Tile<N>>>,
}

impl<const N: usize> TileData<N> {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        if self.tiles.is_empty() { 0 } else { self.width * self.height }
    }

    #[inline]
    fn locate(&self, i: usize) -> (usize, usize) {
        let (x, y) = if self.width_mask != usize::MAX {
            (i & self.width_mask, i >> self.width_shift)
        } else {
            ((i as u32 % self.width as u32) as usize, (i as u32 / self.width as u32) as usize)
        };
        ((y >> DIRTY_TILE_SHIFT) * self.cols + (x >> DIRTY_TILE_SHIFT), ((y & MASK) << DIRTY_TILE_SHIFT) | (x & MASK))
    }

    /// Direct `(x, y)` texel read without linear-index division/modulo round-trip.
    #[inline]
    pub fn get_xy(&self, x: usize, y: usize) -> [f32; N] {
        let tile = (y >> DIRTY_TILE_SHIFT) * self.cols + (x >> DIRTY_TILE_SHIFT);
        let texel = ((y & MASK) << DIRTY_TILE_SHIFT) | (x & MASK);
        self.tiles[tile][texel]
    }

    /// Texels `x0..x1` of row `y`, which must lie in one tile column.
    #[inline]
    pub fn span(&self, y: usize, x0: usize, x1: usize) -> &[[f32; N]] {
        let tile = &self.tiles[(y >> DIRTY_TILE_SHIFT) * self.cols + (x0 >> DIRTY_TILE_SHIFT)];
        let start = ((y & MASK) << DIRTY_TILE_SHIFT) | (x0 & MASK);
        &tile[start..start + (x1 - x0)]
    }

    #[inline]
    fn is_blank(&self, tile: usize) -> bool {
        Arc::ptr_eq(&self.tiles[tile], &self.blank)
    }
}

impl<const N: usize> Index<usize> for TileData<N> {
    type Output = [f32; N];

    #[inline]
    fn index(&self, i: usize) -> &[f32; N] {
        let (tile, texel) = self.locate(i);
        &self.tiles[tile][texel]
    }
}

impl<const N: usize> IndexMut<usize> for TileData<N> {
    /// Copies the texel's tile first when another plane shares it.
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut [f32; N] {
        let (tile, texel) = self.locate(i);
        &mut Arc::make_mut(&mut self.tiles[tile])[texel]
    }
}

/// A texture that stores only its painted 64×64 tiles. Texels have `N` numbers: four for colors, one for masks.
#[derive(Debug, Clone)]
pub struct TiledTex<const N: usize = 4> {
    pub width: u32,
    pub height: u32,
    pub data: TileData<N>,
}

impl<const N: usize> TiledTex<N> {
    pub fn new(width: u32, height: u32, fill: [f32; N]) -> Self {
        let mut tex = Self::empty(width, height);
        tex.ensure_allocated(fill);
        tex
    }

    /// A plane without texels until [`Self::ensure_allocated`].
    pub fn empty(width: u32, height: u32) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let w = width as usize;
        let (width_mask, width_shift) = if w.is_power_of_two() {
            (w - 1, w.trailing_zeros())
        } else {
            (usize::MAX, 0)
        };
        Self {
            width,
            height,
            data: TileData {
                width: w,
                height: height as usize,
                cols: width.div_ceil(DIRTY_TILE_SIZE) as usize,
                width_mask,
                width_shift,
                blank: Arc::new([[0.0; N]; TILE_TEXELS]),
                tiles: Vec::new(),
            },
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn ensure_allocated(&mut self, fill: [f32; N]) {
        if self.data.is_empty() {
            self.fill(fill);
        }
    }

    /// Gives every texel the same value.
    pub fn fill(&mut self, value: [f32; N]) {
        let rows = self.height.div_ceil(DIRTY_TILE_SIZE) as usize;
        self.data.blank = Arc::new([value; TILE_TEXELS]);
        self.data.tiles = vec![Arc::clone(&self.data.blank); self.data.cols * rows];
    }

    /// Value of the tiles that were never painted.
    pub fn blank_value(&self) -> [f32; N] {
        self.data.blank[0]
    }

    pub fn tile_count(&self) -> usize {
        self.data.tiles.len()
    }

    #[inline]
    pub(crate) fn tile_cols(&self) -> usize {
        self.data.cols
    }

    #[inline]
    pub(crate) fn tile_mut(&mut self, slot: usize) -> &mut Tile<N> {
        Arc::make_mut(&mut self.data.tiles[slot])
    }

    /// Tiles with texels of their own.
    pub fn painted_tile_count(&self) -> usize {
        (0..self.data.tiles.len()).filter(|&t| !self.data.is_blank(t)).count()
    }

    pub(crate) fn is_unpainted(&self, slot: usize) -> bool {
        self.is_empty() || self.data.is_blank(slot)
    }

    /// Whether tile `slot` was never painted and stands for zero in its first number.
    pub(crate) fn is_clear(&self, slot: usize) -> bool {
        self.is_unpainted(slot) && self.blank_value()[0] == 0.0
    }

    /// Whether each tile is the very same block of memory as in `other`.
    pub(crate) fn shares_all_tiles(&self, other: &Self) -> bool {
        self.tiles().len() == other.tiles().len() && self.tiles().iter().zip(other.tiles()).all(|(a, b)| Arc::ptr_eq(a, b))
    }

    pub(crate) fn tiles(&self) -> &[Arc<Tile<N>>] {
        &self.data.tiles
    }

    pub(crate) fn blank_tile(&self) -> &Arc<Tile<N>> {
        &self.data.blank
    }

    /// Puts `tile` in a slot and returns the one that was there.
    pub(crate) fn swap_tile(&mut self, slot: usize, tile: Arc<Tile<N>>) -> Option<Arc<Tile<N>>> {
        self.data.tiles.get_mut(slot).map(|t| std::mem::replace(t, tile))
    }

    /// Handle through which worker threads write separate tiles.
    pub(crate) fn slots(&mut self) -> TileSlots<N> {
        TileSlots { tiles: self.data.tiles.as_mut_ptr(), blank: Arc::as_ptr(&self.data.blank), len: self.data.tiles.len() }
    }

    /// A plane whose texels `piece` works out, one tile at a time. It gets `[x0, y0, x1, y1]`.
    pub(crate) fn from_pieces(width: u32, height: u32, blank: [f32; N], piece: impl Fn([u32; 4]) -> Texture<N> + Sync) -> Self {
        let mut tex = Self::new(width, height, blank);
        let cols = tex.data.cols;
        let slots = tex.slots();
        parallel_for(slots.len, 1, |from, to| {
            for tile in from..to {
                let (x0, y0) = ((tile % cols * SIDE) as u32, (tile / cols * SIDE) as u32);
                let texels = piece([x0, y0, (x0 + DIRTY_TILE_SIZE).min(width), (y0 + DIRTY_TILE_SIZE).min(height)]);
                if texels.data.iter().all(|&px| same_bits(px, blank)) {
                    continue;
                }
                // SAFETY: each worker gets its own range of slots, and `tex` outlives the loop.
                let dst = unsafe { &mut *slots.write(tile) };
                for (dst, row) in dst.chunks_exact_mut(SIDE).zip(texels.data.chunks_exact(texels.width as usize)) {
                    dst[..row.len()].copy_from_slice(row);
                }
            }
        });
        tex
    }

    /// Like [`Self::from_pieces`], reusing one scratch buffer per worker across tiles to avoid per-tile heap allocations.
    pub(crate) fn from_tile_buf(width: u32, height: u32, blank: [f32; N], fill: impl Fn([u32; 4], &mut [[f32; N]]) + Sync) -> Self {
        Self::from_tile_buf_opt(width, height, blank, |rect, buf| {
            fill(rect, buf);
            true
        })
    }

    /// Like [`Self::from_tile_buf`], skipping tiles for which `fill` returns `false` without scanning `buf`.
    pub(crate) fn from_tile_buf_opt(
        width: u32,
        height: u32,
        blank: [f32; N],
        fill: impl Fn([u32; 4], &mut [[f32; N]]) -> bool + Sync,
    ) -> Self {
        let mut tex = Self::new(width, height, blank);
        let cols = tex.data.cols;
        let slots = tex.slots();
        parallel_for(slots.len, 1, |from, to| {
            let mut buf = vec![blank; TILE_TEXELS];
            for tile in from..to {
                let (x0, y0) = ((tile % cols * SIDE) as u32, (tile / cols * SIDE) as u32);
                let (x1, y1) = ((x0 + DIRTY_TILE_SIZE).min(width), (y0 + DIRTY_TILE_SIZE).min(height));
                let tw = (x1 - x0) as usize;
                let th = (y1 - y0) as usize;
                let slice = &mut buf[..tw * th];
                if !fill([x0, y0, x1, y1], slice) {
                    continue;
                }
                if slice.iter().all(|&px| same_bits(px, blank)) {
                    continue;
                }
                // SAFETY: each worker gets its own range of slots, and `tex` outlives the loop.
                let dst = unsafe { &mut *slots.write(tile) };
                for (dst, row) in dst.chunks_exact_mut(SIDE).zip(slice.chunks_exact(tw)) {
                    dst[..row.len()].copy_from_slice(row);
                }
            }
        });
        tex
    }

    /// Fills two aligned planes in one parallel pass with reusable per-worker scratch buffers.
    pub(crate) fn from_tile_pair<const B: usize>(
        width: u32,
        height: u32,
        blank_a: [f32; N],
        blank_b: [f32; B],
        fill: impl Fn([u32; 4], &mut [[f32; N]], &mut [[f32; B]]) + Sync,
    ) -> (Self, TiledTex<B>) {
        let mut tex_a = Self::new(width, height, blank_a);
        let mut tex_b = TiledTex::<B>::new(width, height, blank_b);
        let cols = tex_a.data.cols;
        let slots_a = tex_a.slots();
        let slots_b = tex_b.slots();
        parallel_for(slots_a.len, 1, |from, to| {
            let mut buf_a = vec![blank_a; TILE_TEXELS];
            let mut buf_b = vec![blank_b; TILE_TEXELS];
            for tile in from..to {
                let (x0, y0) = ((tile % cols * SIDE) as u32, (tile / cols * SIDE) as u32);
                let (x1, y1) = ((x0 + DIRTY_TILE_SIZE).min(width), (y0 + DIRTY_TILE_SIZE).min(height));
                let tw = (x1 - x0) as usize;
                let th = (y1 - y0) as usize;
                let slice_a = &mut buf_a[..tw * th];
                let slice_b = &mut buf_b[..tw * th];
                fill([x0, y0, x1, y1], slice_a, slice_b);
                if slice_a.iter().any(|&px| !same_bits(px, blank_a)) {
                    // SAFETY: each worker gets its own range of slots, and `tex_a` outlives the loop.
                    let dst = unsafe { &mut *slots_a.write(tile) };
                    for (dst, row) in dst.chunks_exact_mut(SIDE).zip(slice_a.chunks_exact(tw)) {
                        dst[..row.len()].copy_from_slice(row);
                    }
                }
                if slice_b.iter().any(|&px| !same_bits(px, blank_b)) {
                    // SAFETY: each worker gets its own range of slots, and `tex_b` outlives the loop.
                    let dst = unsafe { &mut *slots_b.write(tile) };
                    for (dst, row) in dst.chunks_exact_mut(SIDE).zip(slice_b.chunks_exact(tw)) {
                        dst[..row.len()].copy_from_slice(row);
                    }
                }
            }
        });
        (tex_a, tex_b)
    }

    /// A copy in which `write` has changed the texels of some tiles, which come row by row with their
    /// rectangle. Tiles that come out as they were stay shared with this one.
    pub(crate) fn with_tiles(&self, tiles: &[u32], write: impl Fn([u32; 4], &mut [[f32; N]]) + Sync) -> Self {
        let mut tex = self.clone();
        let cols = tex.data.cols;
        let slots = tex.slots();
        parallel_for(tiles.len(), 1, |from, to| {
            let (mut was, mut now) = (Vec::new(), Vec::new());
            for &tile in &tiles[from..to] {
                let tile = tile as usize;
                let (x0, y0) = ((tile % cols * SIDE) as u32, (tile / cols * SIDE) as u32);
                let [x1, y1] = [(x0 + DIRTY_TILE_SIZE).min(self.width), (y0 + DIRTY_TILE_SIZE).min(self.height)];
                was.clear();
                (y0..y1).for_each(|y| was.extend_from_slice(self.data.span(y as usize, x0 as usize, x1 as usize)));
                now.clone_from(&was);
                write([x0, y0, x1, y1], &mut now);
                if was.iter().zip(&now).all(|(&a, &b)| same_bits(a, b)) {
                    continue;
                }
                // SAFETY: the tiles are all different, so each worker has its own slots, and `tex` outlives the loop.
                let dst = unsafe { &mut *slots.write(tile) };
                for (dst, row) in dst.chunks_exact_mut(SIDE).zip(now.chunks_exact((x1 - x0) as usize)) {
                    dst[..row.len()].copy_from_slice(row);
                }
            }
        });
        tex
    }

    pub fn from_tex2d(src: &Texture<N>, blank: [f32; N]) -> Self {
        let mut tex = Self::new(src.width, src.height, blank);
        if src.data.is_empty() {
            return tex;
        }
        let (w, h, cols) = (tex.data.width, tex.data.height, tex.data.cols);
        let slots = tex.slots();
        parallel_for(slots.len, 8, |from, to| {
            for tile in from..to {
                let (x0, y0) = ((tile % cols) * SIDE, (tile / cols) * SIDE);
                let (x1, y1) = ((x0 + SIDE).min(w), (y0 + SIDE).min(h));
                let rows = || (y0..y1).map(|y| &src.data[y * w + x0..y * w + x1]);
                if rows().flatten().all(|&px| same_bits(px, blank)) {
                    continue;
                }
                // SAFETY: each worker gets its own range of slots, and `tex` outlives the loop.
                let dst = unsafe { &mut *slots.write(tile) };
                for (row, texels) in rows().enumerate() {
                    dst[row * SIDE..row * SIDE + texels.len()].copy_from_slice(texels);
                }
            }
        });
        tex
    }

    pub fn to_texture(&self) -> Texture<N> {
        if self.is_empty() {
            return Texture::empty(self.width, self.height);
        }
        let (w, h) = (self.data.width, self.data.height);
        // SAFETY: `copy_rows` writes every texel in `0..w * h` before `out` is returned.
        let mut out = unsafe { Texture::<N>::new_uninit(self.width, self.height) };
        let dst_p = out.data.as_mut_ptr() as usize;
        let copy_rows = |y0: usize, y1: usize| {
            let dst_base = dst_p as *mut [f32; N];
            for y in y0..y1 {
                let row_off = y * w;
                let mut x = 0usize;
                while x < w {
                    let x_end = (x + SIDE).min(w);
                    let src = self.data.span(y, x, x_end);
                    // SAFETY: each row `y` is exclusively owned in `y0..y1` and `row_off + x_end <= w * h`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), dst_base.add(row_off + x), src.len());
                    }
                    x = x_end;
                }
            }
        };
        if w * h >= 16_384 {
            parallel_for(h, 16, copy_rows);
        } else {
            copy_rows(0, h);
        }
        out
    }

    /// The rows of a tile as far as they lie on the texture.
    pub(crate) fn tile_rows(&self, tile: usize) -> impl Iterator<Item = &[[f32; N]]> {
        let (x0, y0) = (tile % self.data.cols * SIDE, tile / self.data.cols * SIDE);
        let (width, rows) = ((self.data.width - x0).min(SIDE), (self.data.height - y0).min(SIDE));
        self.data.tiles[tile].chunks_exact(SIDE).take(rows).map(move |row| &row[..width])
    }

    /// Writes `n` texels from index `at` on and returns how many blank tiles that filled in.
    pub(crate) fn write_run(&mut self, mut at: usize, n: usize, color: [f32; N]) -> usize {
        let end = at + n;
        let mut new_tiles = 0;
        while at < end {
            let (tile, texel) = self.data.locate(at);
            let col = if self.data.width_mask != usize::MAX { at & self.data.width_mask } else { at % self.data.width };
            let to_row_end = self.data.width - col;
            let len = (SIDE - (texel & MASK)).min(to_row_end).min(end - at);
            new_tiles += usize::from(self.data.is_blank(tile));
            Arc::make_mut(&mut self.data.tiles[tile])[texel..texel + len].fill(color);
            at += len;
        }
        new_tiles
    }

    pub fn sample_clamp(&self, u: f32, v: f32) -> [f32; N] {
        let (w, h) = (self.width as i32, self.height as i32);
        let fu = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let fv = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (fu.floor() as usize, fv.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w as usize - 1), (y0 + 1).min(h as usize - 1));
        let (tx, ty) = (fu - x0 as f32, fv - y0 as f32);
        let (c00, c10, c01, c11) = (
            self.data.get_xy(x0, y0),
            self.data.get_xy(x1, y0),
            self.data.get_xy(x0, y1),
            self.data.get_xy(x1, y1),
        );
        std::array::from_fn(|k| {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            a + (b - a) * ty
        })
    }
}

/// Unchecked access to the tiles of one [`TiledTex`] for parallel painting.
#[derive(Clone, Copy)]
pub(crate) struct TileSlots<const N: usize = 4> {
    tiles: *mut Arc<Tile<N>>,
    blank: *const Tile<N>,
    len: usize,
}

// SAFETY: the pointers are only followed by the unsafe methods, whose callers keep threads on separate tiles.
unsafe impl<const N: usize> Send for TileSlots<N> {}
unsafe impl<const N: usize> Sync for TileSlots<N> {}

impl<const N: usize> TileSlots<N> {
    pub fn len(self) -> usize {
        self.len
    }

    /// The slot's own texels, copied first if they are shared.
    ///
    /// # Safety
    /// The plane must be alive and unborrowed, and no other thread may use the same slot.
    #[inline]
    pub unsafe fn write(self, tile: usize) -> *mut Tile<N> {
        debug_assert!(tile < self.len);
        unsafe { Arc::make_mut(&mut *self.tiles.add(tile)) as *mut Tile<N> }
    }

    /// Like [`Self::write`], but null for a slot that is still blank or a plane without texels.
    ///
    /// # Safety
    /// As for [`Self::write`].
    #[inline]
    pub unsafe fn write_painted(self, tile: usize) -> *mut Tile<N> {
        if tile >= self.len || unsafe { Arc::as_ptr(&*self.tiles.add(tile)) } == self.blank {
            return std::ptr::null_mut();
        }
        unsafe { self.write(tile) }
    }
}

/// Texels readable row by row, whether stored whole or in tiles.
pub(crate) trait TexelPlane<const N: usize = 4>: Sync {
    fn has_texels(&self) -> bool;
    /// Texels `x0..x1` of row `y`, all within one 64-texel column.
    fn row(&self, y: usize, x0: usize, x1: usize) -> &[[f32; N]];
    fn size(&self) -> (u32, u32);
    /// True when the tile around `(x, y)` is known to hold only zeros.
    #[inline]
    fn zero_at(&self, _x: usize, _y: usize) -> bool {
        false
    }
    /// [`Self::row`], or nothing for a plane without texels.
    #[inline]
    fn row_or_none(&self, y: usize, x0: usize, x1: usize) -> &[[f32; N]] {
        if self.has_texels() { self.row(y, x0, x1) } else { &[] }
    }
}

impl<const N: usize> TexelPlane<N> for Texture<N> {
    #[inline]
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
    #[inline]
    fn has_texels(&self) -> bool {
        !self.data.is_empty()
    }
    #[inline]
    fn row(&self, y: usize, x0: usize, x1: usize) -> &[[f32; N]] {
        let row = y * self.width as usize;
        &self.data[row + x0..row + x1]
    }
}

impl<const N: usize> TexelPlane<N> for TiledTex<N> {
    #[inline]
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
    #[inline]
    fn has_texels(&self) -> bool {
        !self.data.is_empty()
    }
    #[inline]
    fn row(&self, y: usize, x0: usize, x1: usize) -> &[[f32; N]] {
        self.data.span(y, x0, x1)
    }
    #[inline]
    fn zero_at(&self, x: usize, y: usize) -> bool {
        self.is_empty()
            || (self.data.is_blank((y >> DIRTY_TILE_SHIFT) * self.data.cols + (x >> DIRTY_TILE_SHIFT))
                && self.blank_value() == [0.0; N])
    }
}

/// A texel as a color. One number is a gray, two are a gray and its coverage.
#[inline]
pub(crate) fn widen<const N: usize>(texel: [f32; N]) -> [f32; 4] {
    match N {
        1 => [texel[0], texel[0], texel[0], 1.0],
        2 => [texel[0], texel[0], texel[0], texel[N - 1]],
        _ => std::array::from_fn(|k| texel[k]),
    }
}

/// The part of a color that a texel of `N` numbers keeps.
#[inline]
pub(crate) fn narrow<const N: usize>(color: [f32; 4]) -> [f32; N] {
    std::array::from_fn(|k| if N == 2 && k == 1 { color[3] } else { color[k] })
}

/// One channel of a layer, in any of the forms in which layers keep them.
#[derive(Clone, Copy)]
pub(crate) enum PlaneRef<'a> {
    Whole(&'a Tex2D),
    Color(&'a TiledTex),
    /// A gray and its coverage.
    Covered(&'a TiledTex<2>),
    Gray(&'a TiledTex<1>),
}

/// Texels of a [`PlaneRef`] that lie side by side.
#[derive(Clone, Copy)]
pub(crate) enum PlaneRow<'a> {
    Color(&'a [[f32; 4]]),
    Covered(&'a [[f32; 2]]),
    Gray(&'a [[f32; 1]]),
}

macro_rules! each_plane {
    ($plane:expr, $tex:ident => $do:expr) => {
        match $plane {
            PlaneRef::Whole($tex) => $do,
            PlaneRef::Color($tex) => $do,
            PlaneRef::Covered($tex) => $do,
            PlaneRef::Gray($tex) => $do,
        }
    };
}

impl<'a> PlaneRef<'a> {
    pub fn has_texels(self) -> bool {
        each_plane!(self, tex => !tex.data.is_empty())
    }

    pub fn size(self) -> (u32, u32) {
        each_plane!(self, tex => (tex.width, tex.height))
    }

    /// True when the tile around `(x, y)` is known to hold only zeros.
    #[inline]
    pub fn zero_at(self, x: usize, y: usize) -> bool {
        each_plane!(self, tex => tex.zero_at(x, y))
    }

    pub fn is_unpainted(self, slot: usize) -> bool {
        match self {
            Self::Whole(_) => false,
            Self::Color(tex) => tex.is_unpainted(slot),
            Self::Covered(tex) => tex.is_unpainted(slot),
            Self::Gray(tex) => tex.is_unpainted(slot),
        }
    }

    /// Texels `x0..x1` of row `y`, all within one 64-texel column, or none of a plane without texels.
    #[inline]
    pub fn row(self, y: usize, x0: usize, x1: usize) -> PlaneRow<'a> {
        match self {
            Self::Whole(tex) => PlaneRow::Color(tex.row_or_none(y, x0, x1)),
            Self::Color(tex) => PlaneRow::Color(tex.row_or_none(y, x0, x1)),
            Self::Covered(tex) => PlaneRow::Covered(tex.row_or_none(y, x0, x1)),
            Self::Gray(tex) => PlaneRow::Gray(tex.row_or_none(y, x0, x1)),
        }
    }

    pub fn crop(self, rect: Rect) -> Tex2D {
        fn wide<const N: usize>(tex: &TiledTex<N>, rect: Rect) -> Tex2D {
            let piece = crop(tex, rect);
            Tex2D { width: piece.width, height: piece.height, data: piece.data.into_iter().map(widen).collect() }
        }
        match self {
            Self::Whole(tex) => crop(tex, rect),
            Self::Color(tex) => crop(tex, rect),
            Self::Covered(tex) => wide(tex, rect),
            Self::Gray(tex) => wide(tex, rect),
        }
    }
}

impl<'a> PlaneRow<'a> {
    /// Calls `each` with every value and component `k` of the texel that it belongs to, taken as a color.
    #[inline(always)]
    pub fn zip(self, values: &mut [f32], k: usize, mut each: impl FnMut(&mut f32, f32)) {
        match self {
            Self::Color(texels) => values.iter_mut().zip(texels).for_each(|(value, texel)| each(value, texel[k])),
            Self::Covered(texels) => values.iter_mut().zip(texels).for_each(|(value, texel)| each(value, texel[usize::from(k == 3)])),
            Self::Gray(_) if k == 3 => values.iter_mut().for_each(|value| each(value, 1.0)),
            Self::Gray(texels) => values.iter_mut().zip(texels).for_each(|(value, texel)| each(value, texel[0])),
        }
    }

    /// The colors, for a plane that keeps an opacity of its own.
    #[inline]
    pub fn colors(self) -> Option<&'a [[f32; 4]]> {
        if let Self::Color(texels) = self { Some(texels) } else { None }
    }
}

/// Splits `x0..x1` where tile columns meet.
#[inline]
pub(crate) fn tile_columns(x0: usize, x1: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut x = x0;
    std::iter::from_fn(move || {
        (x < x1).then(|| {
            let start = x;
            x = ((start | MASK) + 1).min(x1);
            (start, x)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_store_only_painted_tiles_and_clones_share_them() {
        let mut tex = TiledTex::new(4096, 4096, [0.5; 4]);
        assert_eq!((tex.tile_count(), tex.painted_tile_count()), (4096, 0));
        tex.data[70 * 4096 + 65] = [1.0; 4];
        assert_eq!(tex.painted_tile_count(), 1);
        let copy = tex.clone();
        tex.data[70 * 4096 + 66] = [2.0; 4];
        assert_eq!(copy.data[70 * 4096 + 66], [0.5; 4]);
        assert_eq!(copy.data[70 * 4096 + 65], [1.0; 4]);
        let shared = tex.tiles().iter().zip(copy.tiles()).filter(|(a, b)| Arc::ptr_eq(a, b)).count();
        assert_eq!(shared, 4095);
    }

    #[test]
    fn odd_sizes_survive_the_trip_through_a_whole_texture() {
        let mut whole = Tex2D::new(130, 67, [0.0; 4]);
        for (i, px) in whole.data.iter_mut().enumerate().filter(|(i, _)| i % 130 > 64) {
            *px = [i as f32, 1.0, -0.0, 7.5];
        }
        let tiled = TiledTex::from_tex2d(&whole, [0.0; 4]);
        assert_eq!((tiled.tile_count(), tiled.painted_tile_count()), (6, 4));
        assert_eq!(tiled.to_texture().data, whole.data);
        assert!((0..whole.data.len()).all(|i| tiled.data[i] == whole.data[i]));
        assert_eq!(tile_columns(60, 130).collect::<Vec<_>>(), [(60, 64), (64, 128), (128, 130)]);
    }
}
