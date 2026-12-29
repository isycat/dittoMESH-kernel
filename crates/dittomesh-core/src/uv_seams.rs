//! Evens out the texture where UV islands meet on the surface.
//!
//! Blending reads the texels on both sides of a seam as they are before any blending. They are kept here, so that a
//! change on one side reaches the other without compositing it again, and a small edit gives what a full refresh gives.

use crate::material_graph::Composite;
use crate::paint_tile_engine::{DIRTY_TILE_SHIFT, DirtyTileGrid, PACK_CH_AORM, PACK_CH_BASE, PACK_CH_EMISSIVE, PACK_CH_NORMAL};

pub(crate) const MAX_RADIUS: u32 = 8;

/// A texel at a seam, and the directions along the seam and into its island.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SeamSide {
    pub texel: u32,
    pub along: [f32; 2],
    pub inward: [f32; 2],
}

/// Two texels that show the same place on the surface.
pub(crate) type SeamPair = [SeamSide; 2];

/// What a texel holds before blending.
#[derive(Debug, Clone, Copy, Default)]
struct Plain {
    color: [f32; 3],
    metallic: f32,
    roughness: f32,
    height: f32,
    emissive: [f32; 3],
    normal: [f32; 3],
}

/// A texel with at least one partner.
#[derive(Debug, Clone, Copy)]
struct End {
    texel: u32,
    /// Where its links start.
    links: u32,
}

/// Layout of the texture: its size, and that of a UDIM tile.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SeamFrame {
    pub size: (u32, u32),
    pub udim: (u32, u32),
}

#[derive(Debug, Clone, Copy, Default)]
struct FastFrame {
    size: (u32, u32),
    udim: (u32, u32),
    w_pow2: bool,
    w_mask: u32,
    w_shift: u32,
    single_udim: bool,
}

impl FastFrame {
    fn new(frame: SeamFrame) -> Self {
        let w = frame.size.0;
        Self {
            size: frame.size,
            udim: frame.udim,
            w_pow2: w.is_power_of_two(),
            w_mask: w.wrapping_sub(1),
            w_shift: w.trailing_zeros(),
            single_udim: frame.udim.0 >= frame.size.0 && frame.udim.1 >= frame.size.1,
        }
    }

    #[inline]
    fn at(&self, texel: u32) -> (u32, u32) {
        if self.w_pow2 {
            (texel & self.w_mask, texel >> self.w_shift)
        } else {
            (texel % self.size.0, texel / self.size.0)
        }
    }

    /// The texels from a seam into its island, each with its distance.
    #[inline]
    fn ray(self, side: SeamSide, radius: u32) -> impl Iterator<Item = (u32, u32, u32)> {
        let (x, y) = self.at(side.texel);
        let (min_x, max_x, min_y, max_y) = if self.single_udim {
            (0i32, self.size.0 as i32, 0i32, self.size.1 as i32)
        } else {
            let mx = (x / self.udim.0) * self.udim.0;
            let my = (y / self.udim.1) * self.udim.1;
            (
                mx as i32,
                (mx + self.udim.0).min(self.size.0) as i32,
                my as i32,
                (my + self.udim.1).min(self.size.1) as i32,
            )
        };
        let (fx, fy) = (x as f32, y as f32);
        let (ix_dir, iy_dir) = (side.inward[0], side.inward[1]);
        (0..=radius).filter_map(move |step| {
            let s = step as f32;
            let px = (fx + ix_dir * s).round() as i32;
            let py = (fy + iy_dir * s).round() as i32;
            if px >= min_x && px < max_x && py >= min_y && py < max_y {
                Some((px as u32, py as u32, step))
            } else {
                None
            }
        })
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct UvSeams {
    frame: FastFrame,
    pairs: Vec<SeamPair>,
    /// The ends that each pair joins.
    joined: Vec<[u32; 2]>,
    /// Sorted by texel, with one more at the end that closes the last links.
    ends: Vec<End>,
    /// The pairs of each end, with the side it is on.
    links: Vec<(u32, u8)>,
    ends_by_tile: Vec<Vec<u32>>,
    /// One for each end.
    plain: Vec<Plain>,
    /// Texels to blend, each with a pair and the distance from it.
    reached: Vec<(u32, u32, u32)>,
    tiles_scratch: Vec<u32>,
    ends_scratch: Vec<u32>,
    pairs_scratch: Vec<u32>,
    around_scratch: Option<DirtyTileGrid>,
}

impl UvSeams {
    /// Takes the texels of `composite` as not blended yet.
    pub fn new(pairs: Vec<SeamPair>, frame: SeamFrame, composite: &Composite) -> Self {
        let fast = FastFrame::new(frame);
        let mut order: Vec<(u32, u32, u8)> = Vec::with_capacity(pairs.len() * 2);
        for (p, [a, b]) in pairs.iter().enumerate() {
            order.push((a.texel, p as u32, 0));
            order.push((b.texel, p as u32, 1));
        }
        order.sort_unstable();
        let columns = frame.size.0.div_ceil(1 << DIRTY_TILE_SHIFT);
        let mut seams = Self {
            frame: fast,
            joined: vec![[0; 2]; pairs.len()],
            links: Vec::with_capacity(order.len()),
            pairs,
            ends_by_tile: vec![Vec::new(); (columns * frame.size.1.div_ceil(1 << DIRTY_TILE_SHIFT)) as usize],
            ..Self::default()
        };
        for same in order.chunk_by(|a, b| a.0 == b.0) {
            let (texel, end) = (same[0].0, seams.ends.len() as u32);
            let (x, y) = fast.at(texel);
            seams.ends_by_tile[((y >> DIRTY_TILE_SHIFT) * columns + (x >> DIRTY_TILE_SHIFT)) as usize].push(end);
            seams.ends.push(End { texel, links: seams.links.len() as u32 });
            for &(_, pair, side) in same {
                seams.joined[pair as usize][side as usize] = end;
                seams.links.push((pair, side));
            }
        }
        seams.plain = vec![Plain::default(); seams.ends.len()];
        seams.ends.push(End { texel: u32::MAX, links: seams.links.len() as u32 });
        if (composite.height.width, composite.height.height) == frame.size {
            let mut all = std::mem::take(&mut seams.ends_scratch);
            all.clear();
            all.extend(0..seams.plain.len() as u32);
            seams.keep(&all, composite, PACK_CH_BASE | PACK_CH_AORM | PACK_CH_NORMAL | PACK_CH_EMISSIVE);
            seams.keep_normals(&all, composite);
            seams.ends_scratch = all;
        }
        seams
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub fn bytes(&self) -> usize {
        let index: usize = self.ends_by_tile.iter().map(|ends| size_of_val(ends.as_slice())).sum();
        index
            + size_of_val(self.pairs.as_slice())
            + size_of_val(self.joined.as_slice())
            + size_of_val(self.ends.as_slice())
            + size_of_val(self.links.as_slice())
            + size_of_val(self.plain.as_slice())
    }

    #[inline]
    fn links_of(&self, end: u32) -> &[(u32, u8)] {
        let at = end as usize;
        &self.links[self.ends[at].links as usize..self.ends[at + 1].links as usize]
    }

    fn collect_ends_in(&self, area: &DirtyTileGrid, tiles: &mut Vec<u32>, out: &mut Vec<u32>) {
        out.clear();
        tiles.clear();
        area.collect_dirty_tile_indices(tiles);
        for &tile in tiles.iter() {
            for &end in &self.ends_by_tile[tile as usize] {
                if self.holds(area, end) {
                    out.push(end);
                }
            }
        }
    }

    #[inline]
    fn holds(&self, area: &DirtyTileGrid, end: u32) -> bool {
        let (x, y) = self.frame.at(self.ends[end as usize].texel);
        area.contains_pixel(x, y)
    }

    /// Adds the texels to `area` that blending changes when a seam within it changes.
    pub fn spread(&mut self, area: &mut DirtyTileGrid, radius: u32) {
        let mut tiles = std::mem::take(&mut self.tiles_scratch);
        let mut ends = std::mem::take(&mut self.ends_scratch);
        let mut pairs = std::mem::take(&mut self.pairs_scratch);
        self.collect_ends_in(area, &mut tiles, &mut ends);
        pairs.clear();
        for &end in &ends {
            for &(pair, _) in self.links_of(end) {
                pairs.push(pair);
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        let frame = self.frame;
        for &pair in &pairs {
            for side in self.pairs[pair as usize] {
                frame.ray(side, radius).for_each(|(x, y, _)| area.mark_pixel(x, y));
            }
        }
        self.tiles_scratch = tiles;
        self.ends_scratch = ends;
        self.pairs_scratch = pairs;
    }

    fn keep(&mut self, ends: &[u32], composite: &Composite, gate: u32) {
        let first = |[a, b, c, _]: [f32; 4]| [a, b, c];
        let do_base = gate & PACK_CH_BASE != 0;
        let do_aorm = gate & PACK_CH_AORM != 0;
        let do_normal = gate & PACK_CH_NORMAL != 0;
        let do_emissive = gate & PACK_CH_EMISSIVE != 0;
        for &end in ends {
            let texel = self.ends[end as usize].texel as usize;
            let plain = &mut self.plain[end as usize];
            if do_base {
                plain.color = first(composite.base_color.data[texel]);
            }
            if do_aorm {
                [plain.metallic] = composite.metallic.data[texel];
                [plain.roughness] = composite.roughness.data[texel];
            }
            if do_normal {
                [plain.height] = composite.height.data[texel];
            }
            if do_emissive {
                plain.emissive = composite.emissive.data[texel];
            }
        }
    }

    fn keep_normals(&mut self, ends: &[u32], composite: &Composite) {
        for &end in ends {
            self.plain[end as usize].normal = composite.normal.data[self.ends[end as usize].texel as usize];
        }
    }

    /// Blends the texels of `area`, all of them freshly composited in the channels of `gate`, up to `radius` from a seam.
    /// `inside` tells which texels lie in an island.
    pub fn blend(&mut self, composite: &mut Composite, area: &DirtyTileGrid, radius: u32, gate: u32, inside: &[u8]) {
        let mut tiles = std::mem::take(&mut self.tiles_scratch);
        let mut ends = std::mem::take(&mut self.ends_scratch);
        let mut reached = std::mem::take(&mut self.reached);
        reached.clear();

        let all_full = area.is_all_pixels_full();
        if all_full {
            ends.clear();
            ends.extend(0..self.plain.len() as u32);
            self.keep(&ends, composite, gate);
        } else {
            self.collect_ends_in(area, &mut tiles, &mut ends);
            self.keep(&ends, composite, gate);
            let mut around = self.around_scratch.take().unwrap_or_else(|| area.clone());
            around.copy_from(area);
            around.expand_pixels_by(radius + 1);
            self.collect_ends_in(&around, &mut tiles, &mut ends);
            self.around_scratch = Some(around);
        }

        let frame = self.frame;
        let stride = frame.size.0;
        for &end in &ends {
            for &(pair, side) in self.links_of(end) {
                for (x, y, step) in frame.ray(self.pairs[pair as usize][side as usize], radius) {
                    if !all_full && !area.contains_pixel(x, y) {
                        continue;
                    }
                    let texel = y * stride + x;
                    if step == 0 || inside[texel as usize] != 0 {
                        reached.push((texel, pair, step));
                    }
                }
            }
        }
        // The pairs in order too, so that sums round alike whatever the area is.
        reached.sort_unstable();
        let weights: [f32; MAX_RADIUS as usize + 1] = std::array::from_fn(|step| {
            let t = (1.0 - step as f32 / (radius as f32 + 0.5)).clamp(0.0, 1.0);
            if step == 0 { 1.0 } else { t * t * (3.0 - 2.0 * t) * 0.25 }
        });
        let do_base = gate & PACK_CH_BASE != 0;
        let do_aorm = gate & PACK_CH_AORM != 0;
        let do_normal = gate & PACK_CH_NORMAL != 0;
        let do_emissive = gate & PACK_CH_EMISSIVE != 0;
        for same in reached.chunk_by(|a, b| a.0 == b.0) {
            let texel = same[0].0 as usize;
            let (mut sum, mut total, mut most) = (Plain::default(), 0.0, 0.0f32);
            for &(_, pair, step) in same {
                let weight = weights[step as usize];
                let half_w = 0.5 * weight;
                let [e0, e1] = self.joined[pair as usize];
                sum.add_gated(&self.plain[e0 as usize], half_w, do_base, do_aorm, do_normal, do_emissive);
                sum.add_gated(&self.plain[e1 as usize], half_w, do_base, do_aorm, do_normal, do_emissive);
                total += weight;
                most = most.max(weight);
            }
            if total <= 1e-6 {
                continue;
            }
            let inv_total = 1.0 / total;
            let mix = |dst: &mut f32, sum: f32| *dst += (sum * inv_total - *dst) * most;
            if do_base {
                let dst = &mut composite.base_color.data[texel];
                mix(&mut dst[0], sum.color[0]);
                mix(&mut dst[1], sum.color[1]);
                mix(&mut dst[2], sum.color[2]);
            }
            if do_aorm {
                mix(&mut composite.metallic.data[texel][0], sum.metallic);
                mix(&mut composite.roughness.data[texel][0], sum.roughness);
            }
            if do_normal {
                mix(&mut composite.height.data[texel][0], sum.height);
            }
            if do_emissive {
                let dst = &mut composite.emissive.data[texel];
                mix(&mut dst[0], sum.emissive[0]);
                mix(&mut dst[1], sum.emissive[1]);
                mix(&mut dst[2], sum.emissive[2]);
            }
        }
        self.tiles_scratch = tiles;
        self.ends_scratch = ends;
        self.reached = reached;
    }

    /// Makes the normals on both sides of a seam agree, after those within `area` were made anew.
    /// Returns the texels outside of it that changed too, in order.
    pub fn stitch_normals(&mut self, composite: &mut Composite, area: &DirtyTileGrid) -> Vec<u32> {
        let mut tiles = std::mem::take(&mut self.tiles_scratch);
        let mut fresh = std::mem::take(&mut self.ends_scratch);
        let mut ends = std::mem::take(&mut self.pairs_scratch);
        self.collect_ends_in(area, &mut tiles, &mut fresh);
        self.keep_normals(&fresh, composite);
        ends.clear();
        for &end in &fresh {
            for &(pair, _) in self.links_of(end) {
                let [a, b] = self.joined[pair as usize];
                ends.push(a);
                ends.push(b);
            }
        }
        ends.sort_unstable();
        ends.dedup();
        for &end in &ends {
            let links = self.links_of(end);
            let mut sum = [0.0; 2];
            for &(pair, side) in links {
                let (side, sides) = (side as usize, &self.pairs[pair as usize]);
                // Into one island is out of the other.
                let [own, other] = [side, 1 - side].map(|k| {
                    let [x, y, _] = self.plain[self.joined[pair as usize][k] as usize].normal.map(|v| v * 2.0 - 1.0);
                    let SeamSide { along, inward, .. } = sides[k];
                    [x * along[0] + y * along[1], x * inward[0] + y * inward[1]]
                });
                let (t, b) = (0.5 * (own[0] + other[0]), 0.5 * (own[1] - other[1]));
                let SeamSide { along, inward, .. } = sides[side];
                sum = [sum[0] + t * along[0] + b * inward[0], sum[1] + t * along[1] + b * inward[1]];
            }
            let inv_len = 1.0 / links.len() as f32;
            let [x, y] = [(sum[0] * inv_len).clamp(-0.98, 0.98), (sum[1] * inv_len).clamp(-0.98, 0.98)];
            let z = (1.0 - x * x - y * y).max(0.01).sqrt();
            composite.normal.data[self.ends[end as usize].texel as usize] = [x * 0.5 + 0.5, y * 0.5 + 0.5, z * 0.5 + 0.5];
        }
        let outside: Vec<u32> = ends
            .iter()
            .copied()
            .filter(|&end| !self.holds(area, end))
            .map(|end| self.ends[end as usize].texel)
            .collect();
        self.tiles_scratch = tiles;
        self.ends_scratch = fresh;
        self.pairs_scratch = ends;
        outside
    }
}

impl Plain {
    #[inline]
    fn add_gated(&mut self, other: &Self, weight: f32, do_base: bool, do_aorm: bool, do_normal: bool, do_emissive: bool) {
        if do_base {
            self.color[0] += other.color[0] * weight;
            self.color[1] += other.color[1] * weight;
            self.color[2] += other.color[2] * weight;
        }
        if do_aorm {
            self.metallic += other.metallic * weight;
            self.roughness += other.roughness * weight;
        }
        if do_normal {
            self.height += other.height * weight;
        }
        if do_emissive {
            self.emissive[0] += other.emissive[0] * weight;
            self.emissive[1] += other.emissive[1] * weight;
            self.emissive[2] += other.emissive[2] * weight;
        }
    }
}
