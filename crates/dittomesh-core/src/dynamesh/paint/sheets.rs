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
        let stays = old.uv == new.uv && par_fill(tris, |t| was(t) == t as u32).into_iter().all(|same| same);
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
        parallel_for(h, 16, |from, to| {
            let (out, turned_out) = (out, turned_out);
            let (mut exact, mut all) = (0, 0);
            let mut last = (FREE, [[0.0; 2]; 3], [[0.0; 2]; 3], Turn::NONE);
            for (y, x) in (from..to).flat_map(|y| (0..w).map(move |x| (y, x))) {
                let centre = [x as f64 + 0.5, y as f64 + 0.5];
                let t = owner.get(y * w + x).map_or(FREE, |t| t.load(Ordering::Relaxed));
                let mut turn = Turn::NONE;
                let at = if t != FREE {
                    if last.0 != t {
                        let (a, b) = (old.corners(was(t as usize) as usize), new.corners(t as usize));
                        last = (t, a, b, if turned.is_empty() { Turn::NONE } else { turn_of(geom, t as usize, &a, &b) });
                    }
                    let (_, a, b, turned) = last;
                    turn = turned;
                    if a == b && old.size == new.size { Some(centre) } else { Some(carry(&a, &b, centre)) }
                } else if stays {
                    let tile = [(centre[0] / new_tile[0]).floor(), (centre[1] / new_tile[1]).floor()];
                    (tile[0] < f64::from(old.grid.0) && tile[1] < f64::from(old.grid.1))
                        .then(|| [0, 1].map(|k| (tile[k] + centre[k] / new_tile[k] - tile[k]) * old_tile[k]))
                } else {
                    None
                };
                let Some(mut at) = at.filter(|at| at.iter().all(|c| c.is_finite())) else { continue };
                all += 1;
                let near = at.map(|c| c.floor() + 0.5);
                if (0..2).all(|k| (at[k] - near[k]).abs() < SNAP) {
                    at = near;
                    exact += 1;
                }
                if let Some(i) = src.index(x, y) {
                    // SAFETY: each row is written by one thread, and both maps outlive the loop.
                    unsafe {
                        *out.0.add(i) = at.map(|c| c as f32);
                        if !turned.is_empty() {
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

/// The point of triangle `old` that lies where `at` lies in `new`.
fn carry(old: &[[f64; 2]; 3], new: &[[f64; 2]; 3], at: [f64; 2]) -> [f64; 2] {
    let (b, c) = ([new[1][0] - new[0][0], new[1][1] - new[0][1]], [new[2][0] - new[0][0], new[2][1] - new[0][1]]);
    let p = [at[0] - new[0][0], at[1] - new[0][1]];
    let area = b[0] * c[1] - b[1] * c[0];
    let (s, t) = ((p[0] * c[1] - p[1] * c[0]) / area, (b[0] * p[1] - b[1] * p[0]) / area);
    std::array::from_fn(|k| old[0][k] + (old[1][k] - old[0][k]) * s + (old[2][k] - old[0][k]) * t)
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

fn within<const N: usize>(a: &TiledTex<N>, b: &TiledTex<N>, tile: usize, reach: usize) -> bool {
    let (w, h) = (a.width as usize, a.height as usize);
    let cols = w.div_ceil(1 << TILE_SHIFT);
    let (x0, y0) = ((tile % cols) << TILE_SHIFT, (tile / cols) << TILE_SHIFT);
    let (x1, y1) = ((x0 + (1 << TILE_SHIFT)).min(w), (y0 + (1 << TILE_SHIFT)).min(h));
    let (from, to) = (y0.saturating_sub(reach), (y1 + reach).min(h));
    // The least and the most of `b` around each texel, first along the rows and then across them.
    let width = x1 - x0;
    let mut rows = vec![([f32::MAX; N], [f32::MIN; N]); width * (to - from)];
    let around = (x0.saturating_sub(reach), (x1 + reach).min(w));
    let mut line = Vec::with_capacity(around.1 - around.0);
    for y in from..to {
        line.clear();
        let mut x = around.0;
        while x < around.1 {
            let end = ((x | ((1 << TILE_SHIFT) - 1)) + 1).min(around.1);
            line.extend_from_slice(b.data.span(y, x, end));
            x = end;
        }
        for (i, (lo, hi)) in rows[(y - from) * width..(y - from + 1) * width].iter_mut().enumerate() {
            let at = x0 + i - around.0;
            for px in &line[at.saturating_sub(reach)..(at + reach + 1).min(line.len())] {
                for c in 0..N {
                    lo[c] = lo[c].min(px[c]);
                    hi[c] = hi[c].max(px[c]);
                }
            }
        }
    }
    (y0..y1).all(|y| {
        let near = y.saturating_sub(reach).max(from)..(y + reach + 1).min(to);
        a.data.span(y, x0, x1).iter().enumerate().all(|(i, px)| {
            (0..N).all(|c| {
                let least = near.clone().map(|row| rows[(row - from) * width + i].0[c]).fold(f32::MAX, f32::min);
                let most = near.clone().map(|row| rows[(row - from) * width + i].1[c]).fold(f32::MIN, f32::max);
                (least - ALIKE..=most + ALIKE).contains(&px[c])
            })
        })
    })
}
