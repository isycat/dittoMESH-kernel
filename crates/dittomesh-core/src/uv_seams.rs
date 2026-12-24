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

impl SeamFrame {
    fn at(&self, texel: u32) -> (u32, u32) {
        (texel % self.size.0, texel / self.size.0)
    }

    /// The texels from a seam into its island, each with its distance.
    fn ray(self, side: SeamSide, radius: u32) -> impl Iterator<Item = (u32, u32, u32)> {
        let (x, y) = self.at(side.texel);
        let udim = (x / self.udim.0, y / self.udim.1);
        (0..=radius).filter_map(move |step| {
            let near = |from: u32, toward: f32| u32::try_from((from as f32 + toward * step as f32).round() as i32).ok();
            let (px, py) = (near(x, side.inward[0])?, near(y, side.inward[1])?);
            let within = px < self.size.0 && py < self.size.1 && (px / self.udim.0, py / self.udim.1) == udim;
            within.then_some((px, py, step))
        })
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct UvSeams {
    frame: SeamFrame,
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
}

impl UvSeams {
    /// Takes the texels of `composite` as not blended yet.
    pub fn new(pairs: Vec<SeamPair>, frame: SeamFrame, composite: &Composite) -> Self {
        let sides = pairs.iter().enumerate();
        let mut order: Vec<(u32, u32, u8)> = sides.flat_map(|(p, [a, b])| [(a.texel, p as u32, 0), (b.texel, p as u32, 1)]).collect();
        order.sort_unstable();
        let columns = frame.size.0.div_ceil(1 << DIRTY_TILE_SHIFT);
        let mut seams = Self {
            frame,
            joined: vec![[0; 2]; pairs.len()],
            pairs,
            ends_by_tile: vec![Vec::new(); (columns * frame.size.1.div_ceil(1 << DIRTY_TILE_SHIFT)) as usize],
            ..Self::default()
        };
        for same in order.chunk_by(|a, b| a.0 == b.0) {
            let (texel, end) = (same[0].0, seams.ends.len() as u32);
            let (x, y) = frame.at(texel);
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
            let all: Vec<u32> = (0..seams.plain.len() as u32).collect();
            seams.keep(&all, composite, PACK_CH_BASE | PACK_CH_AORM | PACK_CH_NORMAL | PACK_CH_EMISSIVE);
            seams.keep_normals(&all, composite);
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

    fn links_of(&self, end: u32) -> &[(u32, u8)] {
        let at = end as usize;
        &self.links[self.ends[at].links as usize..self.ends[at + 1].links as usize]
    }

    fn ends_in(&self, area: &DirtyTileGrid) -> Vec<u32> {
        let mut tiles = Vec::new();
        area.collect_dirty_tile_indices(&mut tiles);
        let ends = tiles.iter().flat_map(|&tile| &self.ends_by_tile[tile as usize]).copied();
        ends.filter(|&end| self.holds(area, end)).collect()
    }

    fn holds(&self, area: &DirtyTileGrid, end: u32) -> bool {
        let (x, y) = self.frame.at(self.ends[end as usize].texel);
        area.contains_pixel(x, y)
    }

    /// Adds the texels to `area` that blending changes when a seam within it changes.
    pub fn spread(&self, area: &mut DirtyTileGrid, radius: u32) {
        let mut pairs: Vec<u32> = self.ends_in(area).iter().flat_map(|&end| self.links_of(end)).map(|link| link.0).collect();
        pairs.sort_unstable();
        pairs.dedup();
        for side in pairs.iter().flat_map(|&pair| self.pairs[pair as usize]) {
            self.frame.ray(side, radius).for_each(|(x, y, _)| area.mark_pixel(x, y));
        }
    }

    fn keep(&mut self, ends: &[u32], composite: &Composite, gate: u32) {
        let first = |[a, b, c, _]: [f32; 4]| [a, b, c];
        for &end in ends {
            let texel = self.ends[end as usize].texel as usize;
            let plain = &mut self.plain[end as usize];
            if gate & PACK_CH_BASE != 0 {
                plain.color = first(composite.base_color.data[texel]);
            }
            if gate & PACK_CH_AORM != 0 {
                [plain.metallic] = composite.metallic.data[texel];
                [plain.roughness] = composite.roughness.data[texel];
            }
            if gate & PACK_CH_NORMAL != 0 {
                [plain.height] = composite.height.data[texel];
            }
            if gate & PACK_CH_EMISSIVE != 0 {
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
        let fresh = self.ends_in(area);
        self.keep(&fresh, composite, gate);
        let mut around = area.clone();
        around.expand_pixels_by(radius + 1);
        let mut reached = std::mem::take(&mut self.reached);
        reached.clear();
        for end in self.ends_in(&around) {
            for &(pair, side) in self.links_of(end) {
                let ray = self.frame.ray(self.pairs[pair as usize][side as usize], radius);
                let texels = ray.filter(|&(x, y, _)| area.contains_pixel(x, y)).map(|(x, y, step)| (y * self.frame.size.0 + x, pair, step));
                reached.extend(texels.filter(|&(texel, _, step)| step == 0 || inside[texel as usize] != 0));
            }
        }
        // The pairs in order too, so that sums round alike whatever the area is.
        reached.sort_unstable();
        let weights: [f32; MAX_RADIUS as usize + 1] = std::array::from_fn(|step| {
            let t = (1.0 - step as f32 / (radius as f32 + 0.5)).clamp(0.0, 1.0);
            if step == 0 { 1.0 } else { t * t * (3.0 - 2.0 * t) * 0.25 }
        });
        for same in reached.chunk_by(|a, b| a.0 == b.0) {
            let texel = same[0].0 as usize;
            let (mut sum, mut total, mut most) = (Plain::default(), 0.0, 0.0f32);
            for &(_, pair, step) in same {
                let weight = weights[step as usize];
                for end in self.joined[pair as usize] {
                    sum.add(&self.plain[end as usize], 0.5 * weight);
                }
                total += weight;
                most = most.max(weight);
            }
            if total <= 1e-6 {
                continue;
            }
            let mix = |dst: &mut f32, sum: f32| *dst += (sum / total - *dst) * most;
            if gate & PACK_CH_BASE != 0 {
                composite.base_color.data[texel].iter_mut().zip(sum.color).for_each(|(dst, sum)| mix(dst, sum));
            }
            if gate & PACK_CH_AORM != 0 {
                mix(&mut composite.metallic.data[texel][0], sum.metallic);
                mix(&mut composite.roughness.data[texel][0], sum.roughness);
            }
            if gate & PACK_CH_NORMAL != 0 {
                mix(&mut composite.height.data[texel][0], sum.height);
            }
            if gate & PACK_CH_EMISSIVE != 0 {
                composite.emissive.data[texel].iter_mut().zip(sum.emissive).for_each(|(dst, sum)| mix(dst, sum));
            }
        }
        self.reached = reached;
    }

    /// Makes the normals on both sides of a seam agree, after those within `area` were made anew.
    /// Returns the texels outside of it that changed too, in order.
    pub fn stitch_normals(&mut self, composite: &mut Composite, area: &DirtyTileGrid) -> Vec<u32> {
        let fresh = self.ends_in(area);
        self.keep_normals(&fresh, composite);
        let mut ends: Vec<u32> = fresh.iter().flat_map(|&end| self.links_of(end)).flat_map(|link| self.joined[link.0 as usize]).collect();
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
            let [x, y] = sum.map(|v| (v / links.len() as f32).clamp(-0.98, 0.98));
            let z = (1.0 - x * x - y * y).max(0.01).sqrt();
            composite.normal.data[self.ends[end as usize].texel as usize] = [x, y, z].map(|v| v * 0.5 + 0.5);
        }
        ends.retain(|&end| !self.holds(area, end));
        ends.into_iter().map(|end| self.ends[end as usize].texel).collect()
    }
}

impl Plain {
    fn add(&mut self, other: &Self, weight: f32) {
        let add = |sum: &mut f32, value: f32| *sum += value * weight;
        self.color.iter_mut().zip(other.color).for_each(|(sum, value)| add(sum, value));
        self.emissive.iter_mut().zip(other.emissive).for_each(|(sum, value)| add(sum, value));
        add(&mut self.metallic, other.metallic);
        add(&mut self.roughness, other.roughness);
        add(&mut self.height, other.height);
    }
}
