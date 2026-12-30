//! Antialiasing: a texel on an edge of the baked detail takes the mean of the surface it covers.
//!
//! The first pass reads each texel at its centre. Where that differs much from the texels around it, the texel is read
//! again at `SAMPLES` places. Everywhere else one reading says enough, so a smooth surface costs nothing extra. Each map
//! is judged by itself, so what it holds does not depend on which others are baked with it.
//! IDs, face groups and positions stay as read at the centre: a mix of two IDs is a third one.

use super::*;

/// Where an edge texel is read, in texels from its centre: every sample has a row and a column of its own.
const SAMPLES: [[f32; 2]; 8] = [
    [-0.4375, 0.0625],
    [-0.3125, -0.3125],
    [-0.1875, 0.3125],
    [-0.0625, -0.0625],
    [0.0625, -0.4375],
    [0.1875, 0.1875],
    [0.3125, -0.1875],
    [0.4375, 0.4375],
];
/// How far a map's values may differ between neighbours before a texel is read again, from 0 to 1.
const MOST_DIFFERENCE: f32 = 0.1;
/// The same for the direction of the surface, where rays need it.
const LEAST_ALIGNED: f32 = 0.99;

fn is_smoothed(kind: MeshMapKind) -> bool {
    !matches!(kind, MeshMapKind::IdMap | MeshMapKind::FaceGroups | MeshMapKind::Position)
}

/// Means of one texel's samples.
#[derive(Default, Clone, Copy)]
struct Mean {
    sum: [f32; 4],
    count: f32,
}

impl Mean {
    fn add(&mut self, value: [f32; 4]) {
        self.sum = [0, 1, 2, 3].map(|k| self.sum[k] + value[k]);
        self.count += 1.0;
    }
}

impl Bake<'_> {
    /// Reads the texels on edges again and writes their means.
    pub(super) fn smooth_edges(&self, rays: Option<&RayBuffers>, outputs: &[(MeshMapKind, usize)]) {
        let outputs: Vec<_> = outputs.iter().copied().filter(|(kind, _)| is_smoothed(*kind)).collect();
        if outputs.is_empty() {
            return;
        }
        let edges = self.find_edges(rays, &outputs);
        let w = self.texels.width;
        parallel_for(self.texels.height, 4, |y0, y1| {
            for y in y0..y1 {
                let row = y * w;
                for x in 0..w {
                    let i = row + x;
                    let mask = edges[i];
                    if mask != 0 {
                        self.smooth_texel(i, x, y, mask, rays, &outputs);
                    }
                }
            }
        });
    }

    /// For every texel, a bit for each of `outputs` that has an edge there.
    fn find_edges(&self, rays: Option<&RayBuffers>, outputs: &[(MeshMapKind, usize)]) -> Vec<u16> {
        let (w, h) = (self.texels.width, self.texels.height);
        let most_height = self.height_range(outputs) * MOST_DIFFERENCE;
        let mut non_ray = Vec::with_capacity(outputs.len());
        let mut ray_maps = 0u16;
        for (n, &(kind, map)) in outputs.iter().enumerate() {
            if is_from_rays(kind) {
                ray_maps |= 1 << n;
            } else {
                let most = if kind == MeshMapKind::Height { most_height } else { MOST_DIFFERENCE };
                non_ray.push((1u16 << n, map, most));
            }
        }
        let total = w * h;
        let mut edges: Vec<u16> = Vec::with_capacity(total);
        // SAFETY: `u16` is `Copy`; every slot `0..total` is written in `parallel_for` below.
        unsafe { edges.set_len(total) };
        let out = edges.as_mut_ptr() as usize;
        let tris = &self.texels.tri;
        let sizes = &self.texels.size;
        parallel_for(h, 16, |y0, y1| {
            let out_ptr = out as *mut u16;
            for y in y0..y1 {
                let row = y * w;
                let has_top = y > 0;
                let has_bot = y + 1 < h;
                for x in 0..w {
                    let i = row + x;
                    let tri = tris[i];
                    if tri == NONE {
                        // SAFETY: the texel is inside this call's own rows.
                        unsafe { *out_ptr.add(i) = 0 };
                        continue;
                    }
                    let mut near = [0usize; 4];
                    let mut near_n = 0usize;
                    if x > 0 && tris[i - 1] != NONE {
                        near[near_n] = i - 1;
                        near_n += 1;
                    }
                    if x + 1 < w && tris[i + 1] != NONE {
                        near[near_n] = i + 1;
                        near_n += 1;
                    }
                    if has_top && tris[i - w] != NONE {
                        near[near_n] = i - w;
                        near_n += 1;
                    }
                    if has_bot && tris[i + w] != NONE {
                        near[near_n] = i + w;
                        near_n += 1;
                    }
                    if near_n == 0 {
                        // SAFETY: the texel is inside this call's own rows.
                        unsafe { *out_ptr.add(i) = 0 };
                        continue;
                    }
                    let mut bits = 0u16;
                    for &(bit, map, most) in &non_ray {
                        // SAFETY: nothing writes the maps while edges are looked for, and all indices are inside them.
                        let a = unsafe { *(map as *const [f32; 4]).add(i) };
                        for &j in &near[..near_n] {
                            let b = unsafe { *(map as *const [f32; 4]).add(j) };
                            if (a[0] - b[0]).abs() > most || (a[1] - b[1]).abs() > most || (a[2] - b[2]).abs() > most {
                                bits |= bit;
                                break;
                            }
                        }
                    }
                    // Rays leave noise, so what they make is judged by the surface they start on.
                    if let Some(rays) = rays {
                        let texel = sizes[tri as usize].max(self.min_texel_size);
                        let pi = rays.pos[i];
                        let ni = rays.nrm[i];
                        for &j in &near[..near_n] {
                            let step = dot(sub(rays.pos[j], pi), ni).abs();
                            if step > texel || dot(ni, rays.nrm[j]) < LEAST_ALIGNED {
                                bits |= ray_maps;
                                break;
                            }
                        }
                    }
                    // SAFETY: the texel is inside this call's own rows.
                    unsafe { *out_ptr.add(i) = bits };
                }
            }
        });
        edges
    }

    /// The largest height, which `scale_height` later makes 0.5.
    fn height_range(&self, outputs: &[(MeshMapKind, usize)]) -> f32 {
        let Some(&(_, map)) = outputs.iter().find(|(kind, _)| *kind == MeshMapKind::Height) else { return 0.0 };
        // SAFETY: the map has a value for every texel, and nothing writes it now.
        let heights = unsafe { std::slice::from_raw_parts(map as *const [f32; 4], self.texels.tri.len()) };
        2.0 * max_abs_channel0(heights)
    }

    fn smooth_texel(&self, i: usize, x: usize, y: usize, edges: u16, rays: Option<&RayBuffers>, outputs: &[(MeshMapKind, usize)]) {
        let g = &self.low.geom;
        let has_edge = |n: usize| edges & (1 << n) != 0;
        let rays = rays.filter(|_| outputs.iter().enumerate().any(|(n, (kind, _))| has_edge(n) && is_from_rays(*kind)));
        let mut neighborhood = AroundCache::new(self.texels, i);
        // Where rays miss the high-poly mesh a sample reads the low-poly one, which must not mix with what was hit.
        let samples = SAMPLES.map(|at| {
            let (tri, weight) = neighborhood.sample(self.texels, g, i, x, y, at)?;
            let c = corners(g, tri);
            let pos = mix3(c.map(|v| position(g, v)), weight);
            let high = self.high.for_tri(tri);
            let (hit, cage_up) = match high {
                Some(h) => h.transfer_with_low(c, pos, weight),
                None => (None, None),
            };
            Some((LowTexel { tri, c, pos, w: weight, cage_up }, high, hit))
        });
        let any_hit = samples.iter().flatten().any(|(.., hit)| hit.is_some());
        let mut means = [Mean::default(); 16];
        let mut ray_mean = ([0.0f32; 5], 0.0f32);
        let mut id_cache = (u32::MAX, [0.0f32; 4]);
        let gather_taps = rays.filter(|_| self.spacing.is_some()).map(|r| {
            let (y_taps, y_count) = y_gather_taps(y, self.texels.height, r.grid);
            let (x_taps, x_count) = x_gather_taps(x, self.texels.width, x / r.grid.spacing, r.grid);
            (x_taps, x_count, y_taps, y_count)
        });
        for (n, sample) in samples.iter().enumerate() {
            let Some((low, high, hit)) = sample else { continue };
            if any_hit && hit.is_none() {
                continue;
            }
            let surface = self.surface_with(*low, *high, hit.as_ref());
            for (m, (&(kind, _), mean)) in outputs.iter().zip(&mut means).enumerate() {
                if !has_edge(m) {
                    continue;
                }
                if let Some(value) = self.surface_map_with(kind, *low, *high, hit.as_ref(), &surface, &mut id_cache) {
                    mean.add(value);
                }
            }
            if let Some(rays) = rays {
                let around = gather_taps.as_ref().map_or(([0.0; 5], 0.0), |(xt, xc, yt, yc)| {
                    self.gather_block_taps(rays, i, surface.pos, surface.nrm, &xt[..*xc], &yt[..*yc])
                });
                let sums = if around.1 > 0.0 {
                    let inv = 1.0 / around.1;
                    around.0.map(|s| s * inv)
                } else {
                    self.cast(&surface, n)
                };
                ray_mean = ([0, 1, 2, 3, 4].map(|k| ray_mean.0[k] + sums[k]), ray_mean.1 + 1.0);
            }
        }
        let inv_ray = if ray_mean.1 > 0.0 { 1.0 / ray_mean.1 } else { 0.0 };
        for (n, (&(kind, map), mean)) in outputs.iter().zip(&means).enumerate() {
            if !has_edge(n) {
                continue;
            }
            let value = if is_from_rays(kind) {
                if ray_mean.1 == 0.0 {
                    continue;
                }
                let up = rays.map_or([0.0, 0.0, 1.0], |rays| rays.nrm[i]);
                ray_value(kind, ray_mean.0.map(|s| s * inv_ray), up)
            } else if mean.count > 0.0 {
                let inv = 1.0 / mean.count;
                let value = mean.sum.map(|s| s * inv);
                if matches!(kind, MeshMapKind::TangentNormal | MeshMapKind::WorldNormal) { normal_again(value) } else { Some(value) }
            } else {
                None
            };
            if let Some(value) = value {
                // SAFETY: the caller's own row.
                unsafe { *(map as *mut [f32; 4]).add(i) = value };
            }
        }
    }
}

/// The mean of encoded normals at full length, or `None` if they cancel out.
fn normal_again(mean: [f32; 4]) -> Option<[f32; 4]> {
    let n = [0, 1, 2].map(|k| mean[k] * 2.0 - 1.0);
    (dot(n, n) > 1e-4).then(|| encode_normal(unit(n)))
}

fn is_from_rays(kind: MeshMapKind) -> bool {
    matches!(kind, MeshMapKind::AmbientOcclusion | MeshMapKind::Thickness | MeshMapKind::BentNormal)
}

#[derive(Clone, Copy)]
struct TriWeights {
    p2: [f32; 2],
    a00: f32,
    a01: f32,
    a10: f32,
    a11: f32,
    inv_area: f32,
}

impl TriWeights {
    #[inline(always)]
    fn new(uv: &[[f32; 2]; 3]) -> Self {
        let [p0, p1, p2] = *uv;
        let a00 = p1[1] - p2[1];
        let a01 = p2[0] - p1[0];
        let a10 = p2[1] - p0[1];
        let a11 = p0[0] - p2[0];
        let inv_area = 1.0 / (a00 * a11 + a01 * (p0[1] - p2[1]));
        Self { p2, a00, a01, a10, a11, inv_area }
    }

    #[inline(always)]
    fn eval(&self, at: [f32; 2]) -> Option<V3> {
        let (fx, fy) = (at[0] - self.p2[0], at[1] - self.p2[1]);
        let l0 = (self.a00 * fx + self.a01 * fy) * self.inv_area;
        let l1 = (self.a10 * fx + self.a11 * fy) * self.inv_area;
        let l2 = 1.0 - l0 - l1;
        (l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4).then_some([l0, l1, l2])
    }
}

/// Reuses the centre triangle's barycentric matrix, 3D centre position, and deduplicated 3x3 neighbour
/// triangles across all 8 edge-smoothing samples of one texel.
struct AroundCache {
    own: usize,
    own_w: TriWeights,
    fallback_ready: bool,
    centre: Option<V3>,
    own_size: f32,
    neighbors: [(usize, TriWeights); 8],
    neighbor_count: usize,
}

impl AroundCache {
    #[inline(always)]
    fn new(texels: &Texels, i: usize) -> Self {
        let own = texels.tri[i] as usize;
        let own_w = TriWeights::new(&texels.uv[own]);
        Self {
            own,
            own_w,
            fallback_ready: false,
            centre: None,
            own_size: texels.size[own],
            neighbors: [(0, own_w); 8],
            neighbor_count: 0,
        }
    }

    fn init_fallback(&mut self, texels: &Texels, low: &GeometryStore, i: usize, x: usize, y: usize) {
        self.fallback_ready = true;
        let Some((_, c_w)) = texels.at(i) else { return };
        self.centre = Some(mix3(corners(low, self.own).map(|v| position(low, v)), c_w));
        for ny in y.saturating_sub(1)..=(y + 1).min(texels.height - 1) {
            let row = ny * texels.width;
            for nx in x.saturating_sub(1)..=(x + 1).min(texels.width - 1) {
                let tri = texels.tri[row + nx];
                if tri == NONE || tri as usize == self.own {
                    continue;
                }
                let t = tri as usize;
                if self.neighbors[..self.neighbor_count].iter().any(|&(prev, _)| prev == t) {
                    continue;
                }
                self.neighbors[self.neighbor_count] = (t, TriWeights::new(&texels.uv[t]));
                self.neighbor_count += 1;
            }
        }
    }

    /// The triangle and weights at `offset` texels from the centre of texel `i`: in its own triangle or one of its
    /// neighbours', as long as that lies next to it on the surface too and not only in the UVs.
    fn sample(&mut self, texels: &Texels, low: &GeometryStore, i: usize, x: usize, y: usize, offset: [f32; 2]) -> Option<(usize, V3)> {
        let at = [x as f32 + 0.5 + offset[0], y as f32 + 0.5 + offset[1]];
        if let Some(weight) = self.own_w.eval(at) {
            return Some((self.own, weight));
        }
        if !self.fallback_ready {
            self.init_fallback(texels, low, i, x, y);
        }
        let centre = self.centre?;
        for &(tri, ref tw) in &self.neighbors[..self.neighbor_count] {
            let Some(weight) = tw.eval(at) else { continue };
            let p = mix3(corners(low, tri).map(|v| position(low, v)), weight);
            let step = sub(p, centre);
            let max_step = 4.0 * self.own_size.max(texels.size[tri]);
            if dot(step, step) <= max_step * max_step {
                return Some((tri, weight));
            }
        }
        None
    }
}
