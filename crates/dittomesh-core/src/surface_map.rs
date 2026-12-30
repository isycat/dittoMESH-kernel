//! Which point of a mesh each texel of its texture shows, kept from one brush step to the next.
//!
//! A brush touches mostly the same texels again while it moves, so the triangles under it are drawn into a tile once.
//! After that a step costs as much on a dense mesh as on a coarse one. Texels that several parts of a surface share
//! get a [`Sheet`] for each part.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::attr::{AttrDomain, semantic};
use crate::geometry::GeometryStore;
use crate::material_layers::{StrokeAnchorFrame, tri_uvs_to_atlas_px};
use crate::paint_tile_engine::{DIRTY_TILE_SHIFT, DIRTY_TILE_SIZE, triangle_normal};
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::sculpt::FalloffCurve;
use crate::sculpt_b5_ext::{BrushTextureStamp, TextureMappingMode};

const SIDE: usize = DIRTY_TILE_SIZE as usize;
const TEXELS: usize = SIDE * SIDE;
/// Texels are culled in squares of this edge, and it is also the number of lanes worked on together.
const LANES: usize = 8;
const BLOCKS: usize = SIDE / LANES;

/// Bytes of drawn tiles kept between steps. Larger brushes draw the rest anew each time.
const BUDGET: usize = if cfg!(target_pointer_width = "32") { 48 << 20 } else { 128 << 20 };
/// More parts of a surface than this on one texel are not painted.
const MAX_SHEETS: usize = 15;
/// Two faces bend the surface if the cosine between their normals is less.
const BEND: f32 = 0.95;

#[derive(Debug, Clone, Copy)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl Bounds {
    const EMPTY: Self = Self { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };

    fn add(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
    }

    fn join(&mut self, other: &Self) {
        self.add(other.min);
        self.add(other.max);
    }

    /// Whether a sphere of `radius` around a point in this box can touch `other`.
    fn meets(&self, other: &Self, radius: f32) -> bool {
        (0..3).all(|k| self.min[k] - radius <= other.max[k] && self.max[k] + radius >= other.min[k])
    }

    fn near(&self, center: [f32; 3], radius_sq: f32) -> bool {
        let gap = |k: usize| (self.min[k] - center[k]).max(center[k] - self.max[k]).max(0.0);
        let (x, y, z) = (gap(0), gap(1), gap(2));
        x * x + y * y + z * z < radius_sq
    }
}

/// The UVs of a mesh's triangles.
#[derive(Clone, Copy)]
pub(crate) struct UvMesh<'a> {
    pub mesh: &'a Mesh,
    /// One UV for each corner of each triangle, when the mesh doesn't store them that way.
    pub expanded: Option<&'a [[f32; 2]]>,
    pub size: (u32, u32),
    pub udims: (u32, u32),
}

/// A triangle in texture space. The first two weights belong to its first two vertices.
struct Placed {
    vertices: [usize; 3],
    /// Texels to look at, `[x0, y0, x1, y1]` with the last ones included.
    texels: [i32; 4],
    corners: [[f32; 2]; 3],
    origin: [f32; 2],
    dx: [f32; 2],
    dy: [f32; 2],
    /// True when the triangle collapsed to a 1D segment or point in UV space (`|area| < 1e-8`).
    degenerate: bool,
}

impl Placed {
    /// Nothing if any corner is non-finite. Collapsed 1D/point UV triangles stay valid (`degenerate = true`)
    /// so `loose_texels` still paints every texel along them instead of leaving bare specks.
    fn new(vertices: [usize; 3], [a, b, c]: [[f32; 2]; 3], (w, h): (u32, u32)) -> Option<Self> {
        if ![a, b, c].iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let area = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if !area.is_finite() {
            return None;
        }
        let texels = |k: usize, last: u32| {
            let (low, high) = (a[k].min(b[k]).min(c[k]).floor() as i32 - 1, a[k].max(b[k]).max(c[k]).ceil() as i32 + 1);
            (low.clamp(0, last as i32 - 1), high.clamp(0, last as i32 - 1))
        };
        let ((x0, x1), (y0, y1)) = (texels(0, w), texels(1, h));
        let degenerate = area.abs() < 1e-8;
        let (dx, dy) = if degenerate {
            ([0.0; 2], [0.0; 2])
        } else {
            let inv_area = 1.0 / area;
            ([(b[1] - c[1]) * inv_area, (c[1] - a[1]) * inv_area], [(c[0] - b[0]) * inv_area, (a[0] - c[0]) * inv_area])
        };
        Some(Placed {
            vertices,
            texels: [x0, y0, x1, y1],
            corners: [a, b, c],
            origin: c,
            dx,
            dy,
            degenerate,
        })
    }

    fn weights(&self, x: i32, y: i32) -> [f32; 2] {
        let (x, y) = (x as f32 + 0.5 - self.origin[0], y as f32 + 0.5 - self.origin[1]);
        [self.dx[0] * x + self.dy[0] * y, self.dx[1] * x + self.dy[1] * y]
    }

    /// Weights of a point in the triangle, given in texels.
    fn weights_at(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        if self.degenerate {
            let edges = [(0usize, 1usize), (1, 2), (2, 0)];
            let (mut best_len2, mut best_e) = (0.0f32, (0usize, 1usize));
            for (i, j) in edges {
                let dx = self.corners[j][0] - self.corners[i][0];
                let dy = self.corners[j][1] - self.corners[i][1];
                let len2 = dx * dx + dy * dy;
                if len2 > best_len2 {
                    best_len2 = len2;
                    best_e = (i, j);
                }
            }
            if best_len2 <= 1e-12 {
                return [1.0 / 3.0, 1.0 / 3.0];
            }
            let (i, j) = best_e;
            let ex = self.corners[j][0] - self.corners[i][0];
            let ey = self.corners[j][1] - self.corners[i][1];
            let t = (((x - self.corners[i][0]) * ex + (y - self.corners[i][1]) * ey) / best_len2).clamp(0.0, 1.0);
            let mut w = [0.0f32; 3];
            w[i] = 1.0 - t;
            w[j] = t;
            return [w[0], w[1]];
        }
        let (x, y) = (x - self.origin[0], y - self.origin[1]);
        let shares = [self.dx[0] * x + self.dy[0] * y, self.dx[1] * x + self.dy[1] * y];
        let [l0, l1, l2] = [shares[0], shares[1], 1.0 - shares[0] - shares[1]].map(|share| share.clamp(0.0, 1.0));
        let all = l0 + l1 + l2;
        [l0 / all, l1 / all]
    }

    /// Whether the center of any texel lies in the triangle.
    fn holds_any(&self) -> bool {
        if self.degenerate {
            return false;
        }
        let [x0, y0, x1, y1] = self.texels;
        let [dx0, dx1] = self.dx;
        let [dy0, dy1] = self.dy;
        let dx2 = -(dx0 + dx1);
        let fx0 = x0 as f32 + 0.5 - self.origin[0];
        let mut row0 = dx0 * fx0 + dy0 * (y0 as f32 + 0.5 - self.origin[1]);
        let mut row1 = dx1 * fx0 + dy1 * (y0 as f32 + 0.5 - self.origin[1]);
        let span_hi = x1 - x0;
        const EPS: f32 = -1.1e-4;
        for _ in y0..=y1 {
            let (k0, k1) = clip_linear_ge(0, span_hi, row0, dx0, EPS);
            let (k0, k1) = clip_linear_ge(k0, k1, row1, dx1, EPS);
            let (k0, k1) = clip_linear_ge(k0, k1, 1.0 - row0 - row1, dx2, EPS);
            if k0 <= k1 {
                let mut l0 = row0 + dx0 * (k0 as f32);
                let mut l1 = row1 + dx1 * (k0 as f32);
                for _ in k0..=k1 {
                    if holds([l0, l1]) {
                        return true;
                    }
                    l0 += dx0;
                    l1 += dx1;
                }
            }
            row0 += dy0;
            row1 += dy1;
        }
        false
    }
}

/// Whether a point with these weights lies in its triangle.
#[inline(always)]
pub(crate) fn holds([l0, l1]: [f32; 2]) -> bool {
    l0 >= -1e-4 && l1 >= -1e-4 && 1.0 - l0 - l1 >= -1e-4
}

impl<'a> UvMesh<'a> {
    fn corners(&self) -> Option<&'a [[f32; 2]]> {
        let corners = self.mesh.geom.tri_count() * 3;
        let whole = |uvs: &&[[f32; 2]]| uvs.len() == corners;
        self.mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(whole).or(self.expanded.filter(whole))
    }

    fn place(&self, corners: Option<&[[f32; 2]]>, by_vertex: Option<&[[f32; 2]]>, tri: usize) -> Option<Placed> {
        let geom = &self.mesh.geom;
        let vertices = std::array::from_fn(|k| geom.tri_indices[tri * 3 + k] as usize);
        let uvs = match (corners, by_vertex) {
            (Some(uvs), _) => [uvs[tri * 3], uvs[tri * 3 + 1], uvs[tri * 3 + 2]],
            (None, Some(uvs)) => [*uvs.get(vertices[0])?, *uvs.get(vertices[1])?, *uvs.get(vertices[2])?],
            (None, None) => return None,
        };
        let (w, h) = self.size;
        Placed::new(vertices, tri_uvs_to_atlas_px(uvs, w, h, self.udims.0, self.udims.1), self.size)
    }
}

/// The rim around the islands of a texture shows texels up to this far away.
const RIM: f32 = 8.0;

/// Whether a triangle, given in texels, has tips between the centers of texels that are longer than the rim is wide.
fn has_tips([a, b, c]: [[f32; 2]; 3]) -> bool {
    let extent = |k: usize| a[k].max(b[k]).max(c[k]) - a[k].min(b[k]).min(c[k]);
    let long = extent(0).max(extent(1));
    long > RIM && long * long > RIM * ((b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])).abs()
}

/// Visits the texels that show a triangle, given in texels, without having their center in it: one for each row or column
/// along long thin tips, or the one at its middle if it holds no center at all. Also gives the point that they show.
pub(crate) fn loose_texels(corners: [[f32; 2]; 3], (w, h): (u32, u32), holds_any: bool, mut visit: impl FnMut([u32; 2], [f32; 2])) {
    let [a, b, c] = corners;
    let texel = |point: [f32; 2]| [(point[0], w), (point[1], h)].map(|(at, last)| (at.floor().max(0.0) as u32).min(last - 1));
    let mut found = holds_any;
    if has_tips(corners) {
        let ends = |k: usize| (a[k].min(b[k]).min(c[k]), a[k].max(b[k]).max(c[k]));
        let along = usize::from(ends(1).1 - ends(1).0 > ends(0).1 - ends(0).0);
        let (first, last) = ends(along);
        for step in first.floor() as i32..=last.floor() as i32 {
            let at = (step as f32 + 0.5).clamp(first, last);
            // Where the sides of the triangle cross the middle of the row or column.
            let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
            for (from, to) in [(a, b), (b, c), (c, a)] {
                let length = to[along] - from[along];
                if (from[along].min(to[along])..=from[along].max(to[along])).contains(&at) && length != 0.0 {
                    let cross = from[1 - along] + (to[1 - along] - from[1 - along]) * ((at - from[along]) / length);
                    (low, high) = (low.min(cross), high.max(cross));
                }
            }
            if low <= high && ((low - 0.5).ceil() + 0.5 > high || (!holds_any && high - low < 1e-4)) {
                let mut point = [at; 2];
                point[1 - along] = (low + high) * 0.5;
                visit(texel(point), point);
                found = true;
            }
        }
    }
    if !found {
        let middle = [0, 1].map(|k| (a[k] + b[k] + c[k]) * (1.0 / 3.0));
        visit(texel(middle), middle);
    }
}

/// Tightens integer offset range `[k0, k1]` to indices where `val0 + step * k >= rhs`,
/// conservatively rounded so no valid texel is ever skipped.
#[inline(always)]
fn clip_linear_ge(k0: i32, k1: i32, val0: f32, step: f32, rhs: f32) -> (i32, i32) {
    if k0 > k1 {
        return (k0, k1);
    }
    if step > 1e-12 {
        if val0 + step * (k1 as f32) < rhs {
            return (1, 0);
        }
        if val0 + step * (k0 as f32) >= rhs {
            return (k0, k1);
        }
        let lo = ((rhs - val0) / step).floor() as i32;
        (k0.max(lo), k1)
    } else if step < -1e-12 {
        if val0 + step * (k0 as f32) < rhs {
            return (1, 0);
        }
        if val0 + step * (k1 as f32) >= rhs {
            return (k0, k1);
        }
        let hi = ((rhs - val0) / step).ceil() as i32;
        (k0, k1.min(hi))
    } else if val0 < rhs {
        (1, 0)
    } else {
        (k0, k1)
    }
}

/// Lists all texels that show a triangle, given in texels, each with the weights of its first two corners.
pub(crate) fn shown_texels(corners: [[f32; 2]; 3], size: (u32, u32), shown: &mut Vec<([u32; 2], [f32; 2])>) {
    shown.clear();
    let Some(placed) = Placed::new([0; 3], corners, size) else { return };
    if !placed.degenerate {
        let [x0, y0, x1, y1] = placed.texels;
        let [dx0, dx1] = placed.dx;
        let [dy0, dy1] = placed.dy;
        let dx2 = -(dx0 + dx1);
        let fx0 = x0 as f32 + 0.5 - placed.origin[0];
        let mut row0 = dx0 * fx0 + dy0 * (y0 as f32 + 0.5 - placed.origin[1]);
        let mut row1 = dx1 * fx0 + dy1 * (y0 as f32 + 0.5 - placed.origin[1]);
        let span_hi = x1 - x0;
        const EPS: f32 = -1.1e-4;
        for y in y0..=y1 {
            let (k0, k1) = clip_linear_ge(0, span_hi, row0, dx0, EPS);
            let (k0, k1) = clip_linear_ge(k0, k1, row1, dx1, EPS);
            let (k0, k1) = clip_linear_ge(k0, k1, 1.0 - row0 - row1, dx2, EPS);
            if k0 <= k1 {
                let mut l0 = row0 + dx0 * (k0 as f32);
                let mut l1 = row1 + dx1 * (k0 as f32);
                for x in (x0 + k0)..=(x0 + k1) {
                    let weights = [l0, l1];
                    if holds(weights) {
                        shown.push(([x as u32, y as u32], weights));
                    }
                    l0 += dx0;
                    l1 += dx1;
                }
            }
            row0 += dy0;
            row1 += dy1;
        }
    }
    loose_texels(corners, size, !shown.is_empty(), |texel, point| shown.push((texel, placed.weights_at(point))));
}

/// What must be the same for drawn tiles to hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Key {
    generations: [u64; 3],
    stores: [usize; 4],
    counts: [usize; 2],
    layout: [u32; 4],
    sample: u64,
}

impl Key {
    fn of(source: &UvMesh) -> Self {
        let (geom, dirty) = (&source.mesh.geom, &source.mesh.dirty);
        let uvs = source.corners().or_else(|| source.mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0)).unwrap_or(&[]);
        let mut sample = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |value: f32| sample = (sample ^ u64::from(value.to_bits())).wrapping_mul(0x100_0000_01b3);
        // The generations tell edits apart. A few values also catch a store that was changed directly.
        for i in (0..geom.px.len()).step_by((geom.px.len() / 64).max(1)) {
            [geom.px[i], geom.py[i], geom.pz[i], geom.nx[i], geom.ny[i], geom.nz[i]].into_iter().for_each(&mut mix);
        }
        uvs.iter().step_by((uvs.len() / 64).max(1)).flatten().copied().for_each(&mut mix);
        Self {
            generations: [dirty.geometry_generation, dirty.topology_generation, dirty.attribute_generation],
            stores: [geom.px.as_ptr() as usize, geom.nx.as_ptr() as usize, geom.tri_indices.as_ptr() as usize, uvs.as_ptr() as usize],
            counts: [geom.vertex_count(), geom.tri_count()],
            layout: [source.size.0, source.size.1, source.udims.0, source.udims.1],
            sample,
        }
    }
}

/// One part of a surface within a tile. Texels it doesn't cover hold nothing useful.
#[derive(Debug)]
struct Sheet {
    position: [[f32; TEXELS]; 3],
    normal: [[f32; TEXELS]; 3],
    /// How far a texel reaches on the surface.
    reach: [f32; TEXELS],
    /// Index into [`Patch::faces`].
    face: [u16; TEXELS],
    /// Covered texels of each row.
    rows: [u64; SIDE],
    blocks: [Bounds; BLOCKS * BLOCKS],
    /// The largest [`Face::least`] in each block.
    least: [f32; BLOCKS * BLOCKS],
}

impl Sheet {
    fn new() -> Box<Self> {
        // SAFETY: every field is made of numbers, for which zero is a value.
        let mut sheet: Box<Self> = unsafe { Box::new_zeroed().assume_init() };
        sheet.blocks = [Bounds::EMPTY; BLOCKS * BLOCKS];
        sheet
    }

    fn covers(&self, x: usize, y: usize) -> bool {
        self.rows[y] >> x & 1 != 0
    }
}

#[derive(Debug, Clone, Copy)]
struct Face {
    normal: [f32; 3],
    group: i32,
    /// The smallest brush that misses none of its texels.
    least: f32,
}

/// A texel that the view blends into a face that looks another way. Whoever sees that face sees the texel too.
#[derive(Debug, Clone, Copy)]
struct Bend {
    sheet: u16,
    texel: u16,
    face: u16,
}

impl Bend {
    fn block(&self) -> (u16, usize) {
        let texel = usize::from(self.texel);
        (self.sheet, texel / SIDE / LANES * BLOCKS + texel % SIDE / LANES)
    }
}

/// The surface that a tile shows.
#[derive(Debug, Default)]
struct Patch {
    sheets: Vec<Box<Sheet>>,
    faces: Vec<Face>,
    /// In the order of their blocks.
    bends: Vec<Bend>,
}

impl Patch {
    fn bytes(&self) -> usize {
        self.sheets.len() * size_of::<Sheet>() + self.faces.len() * size_of::<Face>() + self.bends.len() * size_of::<Bend>()
    }

    fn draw(source: &UvMesh, tris: &[u32], [left, top]: [i32; 2]) -> Self {
        let geom = &source.mesh.geom;
        let (corners, by_vertex) = (source.corners(), source.mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0));
        let groups = source.mesh.attrs.get_i32(AttrDomain::Face, semantic::FACE_SET);
        let (right, bottom) = (left + SIDE as i32 - 1, top + SIDE as i32 - 1);
        let mut patch = Self::default();
        let mut missed: Vec<(usize, bool, Part)> = Vec::new();
        let mut placed_tris: Vec<(u32, Placed, [f32; 3])> = Vec::with_capacity(tris.len());
        const HOLD_CLIP_EPS: f32 = -1.1e-4;
        for &tri in tris {
            let Some(placed) = source.place(corners, by_vertex, tri as usize) else { continue };
            let part = Part::of(geom, groups, tri, &placed);
            let mut face = None;
            let mut is_missed = true;
            if !placed.degenerate {
                let [x0, y0, x1, y1] = placed.texels;
                let (cx0, cx1) = (x0.max(left), x1.min(right));
                let (cy0, cy1) = (y0.max(top), y1.min(bottom));
                if cx0 <= cx1 && cy0 <= cy1 {
                    let [dx0, dx1] = placed.dx;
                    let [dy0, dy1] = placed.dy;
                    let dx2 = -(dx0 + dx1);
                    let fx0 = cx0 as f32 + 0.5 - placed.origin[0];
                    let mut row0 = dx0 * fx0 + dy0 * (cy0 as f32 + 0.5 - placed.origin[1]);
                    let mut row1 = dx1 * fx0 + dy1 * (cy0 as f32 + 0.5 - placed.origin[1]);
                    let span_hi = cx1 - cx0;
                    for y in cy0..=cy1 {
                        let (k0, k1) = clip_linear_ge(0, span_hi, row0, dx0, HOLD_CLIP_EPS);
                        let (k0, k1) = clip_linear_ge(k0, k1, row1, dx1, HOLD_CLIP_EPS);
                        let (k0, k1) = clip_linear_ge(k0, k1, 1.0 - row0 - row1, dx2, HOLD_CLIP_EPS);
                        if k0 <= k1 {
                            let mut l0 = row0 + dx0 * (k0 as f32);
                            let mut l1 = row1 + dx1 * (k0 as f32);
                            let ty = (y - top) as usize;
                            for x in (cx0 + k0)..=(cx0 + k1) {
                                let weights = [l0, l1];
                                if holds(weights) {
                                    is_missed = false;
                                    patch.put([(x - left) as usize, ty], weights, &part, &mut face, false);
                                }
                                l0 += dx0;
                                l1 += dx1;
                            }
                        }
                        row0 += dy0;
                        row1 += dy1;
                    }
                }
            }
            let pidx = placed_tris.len();
            let needs_loose = is_missed || has_tips(placed.corners);
            let own = part.own;
            placed_tris.push((tri, placed, own));
            if needs_loose {
                missed.push((pidx, !is_missed, part));
            }
        }
        // Triangles that lie between the centers of texels. Those with a center of their own come first.
        for (pidx, hit_here, part) in missed {
            let (_, ref placed, _) = placed_tris[pidx];
            let mut face = None;
            let holds_any = hit_here || placed.holds_any();
            loose_texels(placed.corners, source.size, holds_any, |[x, y], point| {
                let (x, y) = (x as i32 - left, y as i32 - top);
                if (0..SIDE as i32).contains(&x) && (0..SIDE as i32).contains(&y) {
                    patch.put([x as usize, y as usize], placed.weights_at(point), &part, &mut face, true);
                }
            });
        }
        if !is_flat(&placed_tris) {
            patch.find_bends(source, &placed_tris, [left, top]);
        }
        patch
    }

    fn face_of(&mut self, part: &Part, face: &mut Option<usize>, least: f32) -> usize {
        *face.get_or_insert_with(|| {
            self.faces.push(Face { normal: part.own, group: part.group, least });
            self.faces.len() - 1
        })
    }

    /// Notes the texels that are blended into the look of a triangle that faces another way than they do.
    fn find_bends(&mut self, source: &UvMesh, placed_tris: &[(u32, Placed, [f32; 3])], [left, top]: [i32; 2]) {
        let geom = &source.mesh.geom;
        let groups = source.mesh.attrs.get_i32(AttrDomain::Face, semantic::FACE_SET);
        for &(tri, ref placed, own) in placed_tris {
            if placed.degenerate {
                continue;
            }
            let mut whole: Option<(Part, Option<usize>)> = None;
            // How much the weights change over one texel, which is how far blending reaches.
            let ([x0, y0], [x1, y1]) = (placed.dx, placed.dy);
            let reach = [x0.abs() + x1.abs(), y0.abs() + y1.abs(), (x0 + y0).abs() + (x1 + y1).abs()];
            let [x0, y0, x1, y1] = placed.texels;
            let (lx0, lx1) = ((x0 - left).max(0), (x1 - left).min(SIDE as i32 - 1));
            let (ly0, ly1) = ((y0 - top).max(0), (y1 - top).min(SIDE as i32 - 1));
            if lx0 > lx1 || ly0 > ly1 {
                continue;
            }
            let [dx0, dx1] = placed.dx;
            let [dy0, dy1] = placed.dy;
            let dx2 = -(dx0 + dx1);
            let fx0 = (lx0 + left) as f32 + 0.5 - placed.origin[0];
            let mut row0 = dx0 * fx0 + dy0 * ((ly0 + top) as f32 + 0.5 - placed.origin[1]);
            let mut row1 = dx1 * fx0 + dy1 * ((ly0 + top) as f32 + 0.5 - placed.origin[1]);
            let span_hi = lx1 - lx0;
            let (r0, r1, r2) = (-reach[0] - 1e-5, -reach[1] - 1e-5, -reach[2] - 1e-5);
            for y in ly0..=ly1 {
                let (k0, k1) = clip_linear_ge(0, span_hi, row0, dx0, r0);
                let (k0, k1) = clip_linear_ge(k0, k1, row1, dx1, r1);
                let (k0, k1) = clip_linear_ge(k0, k1, 1.0 - row0 - row1, dx2, r2);
                if k0 <= k1 {
                    let mut l0 = row0 + dx0 * (k0 as f32);
                    let mut l1 = row1 + dx1 * (k0 as f32);
                    for x in (lx0 + k0)..=(lx0 + k1) {
                        let shares = [l0, l1, 1.0 - l0 - l1];
                        l0 += dx0;
                        l1 += dx1;
                        if shares[0] < -reach[0] || shares[1] < -reach[1] || shares[2] < -reach[2] {
                            continue;
                        }
                        let Some([tx, ty]) = self.shown_at([x, y]) else { continue };
                        let at = ty * SIDE + tx;
                        for layer in 0..self.sheets.len() {
                            let sheet = &*self.sheets[layer];
                            if !sheet.covers(tx, ty) {
                                break;
                            }
                            let other = self.faces[usize::from(sheet.face[at])];
                            if (0..3).map(|k| own[k] * other.normal[k]).sum::<f32>() >= BEND {
                                continue;
                            }
                            let (part, face) = whole.get_or_insert_with(|| (Part::of(geom, groups, tri, &placed), None));
                            // The nearest point of the triangle, more or less.
                            let inside = shares.map(|share| share.max(0.0));
                            let all = inside[0] + inside[1] + inside[2];
                            let point = part.point([inside[0] / all, inside[1] / all]);
                            let near = 4.0 * sheet.reach[at];
                            if part.group == other.group && (0..3).all(|k| (sheet.position[k][at] - point[k]).abs() <= near) {
                                let face = self.face_of(part, face, part.least) as u16;
                                self.bends.push(Bend { sheet: layer as u16, texel: at as u16, face });
                            }
                        }
                    }
                }
                row0 += dy0;
                row1 += dy1;
            }
        }
        self.bends.sort_unstable_by_key(Bend::block);
    }

    /// The covered texel that one shows: itself, or the one that the rim around the islands copies there.
    #[inline(always)]
    fn shown_at(&self, [x, y]: [i32; 2]) -> Option<[usize; 2]> {
        let sheet = self.sheets.first()?;
        if sheet.covers(x as usize, y as usize) {
            return Some([x as usize, y as usize]);
        }
        let x0 = (x - 1).max(0) as usize;
        let x1 = (x + 1).min(SIDE as i32 - 1) as usize;
        let y0 = (y - 1).max(0) as usize;
        let y1 = (y + 1).min(SIDE as i32 - 1) as usize;
        let mask = ((1u64 << (x1 - x0 + 1)) - 1) << x0;
        for ny in y0..=y1 {
            let hits = sheet.rows[ny] & mask;
            if hits != 0 {
                return Some([hits.trailing_zeros() as usize, ny]);
            }
        }
        None
    }

    /// Lets a texel show the point of `part` with these weights, unless it shows that place already. A `loose` part has no
    /// texel center of its own, so any point that lies within the texel will do.
    #[inline(always)]
    fn put(&mut self, [tx, ty]: [usize; 2], [l0, l1]: [f32; 2], part: &Part, face: &mut Option<usize>, loose: bool) {
        let at = ty * SIDE + tx;
        let point = part.point([l0, l1]);
        let mut layer = 0;
        while let Some(sheet) = self.sheets.get(layer).filter(|sheet| sheet.covers(tx, ty)) {
            let other = self.faces[sheet.face[at] as usize].normal;
            let facing = (0..3).map(|k| part.own[k] * other[k]).sum::<f32>();
            let same = if loose { part.same.max(sheet.reach[at]) } else { part.same };
            if facing > -0.5 && (0..3).all(|k| (sheet.position[k][at] - point[k]).abs() <= same) {
                return;
            }
            layer += 1;
        }
        if layer >= MAX_SHEETS {
            return;
        }
        if layer == self.sheets.len() {
            self.sheets.push(Sheet::new());
        }
        // Texels between which a triangle lies go far beyond it.
        let [reach, least] = [part.reach, part.least].map(|far| if loose { far.min(part.size) } else { far });
        let face = self.face_of(part, face, least);
        let sheet = &mut self.sheets[layer];
        for k in 0..3 {
            sheet.position[k][at] = point[k];
            sheet.normal[k][at] = part.normal_at[k] + part.normal[k][0] * l0 + part.normal[k][1] * l1;
        }
        sheet.reach[at] = reach;
        sheet.face[at] = face as u16;
        sheet.rows[ty] |= 1 << tx;
        let block = ty / LANES * BLOCKS + tx / LANES;
        sheet.blocks[block].add(point);
        sheet.least[block] = sheet.least[block].max(least);
    }
}

/// Whether no two of these normals can be as far apart as [`BEND`]. Those of triangles without a size don't count.
fn is_flat(placed_tris: &[(u32, Placed, [f32; 3])]) -> bool {
    let sum = placed_tris.iter().fold([0.0f32; 3], |sum, (_, _, normal)| std::array::from_fn(|k| sum[k] + normal[k]));
    let length = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
    // The cosine of half the angle.
    let least = ((1.0 + BEND) * 0.5).sqrt() * length;
    placed_tris.iter().all(|(_, _, normal)| *normal == [0.0; 3] || (0..3).map(|k| normal[k] * sum[k]).sum::<f32>() > least)
}

/// What a triangle gives the texels that show it. Values go from the third vertex to the first two.
struct Part {
    position: [[f32; 2]; 3],
    position_at: [f32; 3],
    normal: [[f32; 2]; 3],
    normal_at: [f32; 3],
    own: [f32; 3],
    group: i32,
    reach: f32,
    /// See [`Face::least`].
    least: f32,
    /// How far apart two points can be that are the same place. Two triangles can both hold a texel on the edge between
    /// them, a little further along it.
    same: f32,
    /// How far the triangle goes at most.
    size: f32,
}

impl Part {
    #[inline(always)]
    fn point(&self, [l0, l1]: [f32; 2]) -> [f32; 3] {
        std::array::from_fn(|k| self.position_at[k] + self.position[k][0] * l0 + self.position[k][1] * l1)
    }

    #[inline(always)]
    fn of(geom: &GeometryStore, groups: Option<&[i32]>, tri: u32, placed: &Placed) -> Self {
        let [a, b, c] = placed.vertices;
        let read = |[x, y, z]: [&Vec<f32>; 3]| [a, b, c].map(|v| [x[v], y[v], z[v]]);
        let sides = |[a, b, c]: [[f32; 3]; 3]| (std::array::from_fn(|k| [a[k] - c[k], b[k] - c[k]]), c);
        let (position, position_at): ([[f32; 2]; 3], _) = sides(read([&geom.px, &geom.py, &geom.pz]));
        let (normal, normal_at) = sides(read([&geom.nx, &geom.ny, &geom.nz]));
        let step = |along: [f32; 2]| (0..3).map(|k| (along[0] * position[k][0] + along[1] * position[k][1]).powi(2)).sum::<f32>();
        let (along, across) = (step(placed.dx).sqrt(), step(placed.dy).sqrt());
        let size = position.iter().map(|side| side[0].abs() + side[1].abs()).sum::<f32>();
        let polygon = geom.tri_to_face.get(tri as usize).copied().unwrap_or(tri) as usize;
        Self {
            position,
            position_at,
            normal,
            normal_at,
            own: triangle_normal(geom, a, b, c),
            group: groups.and_then(|groups| groups.get(polygon).copied()).unwrap_or(0),
            reach: along.max(across),
            // Texels drawn out along the surface don't make the brush as wide as they are long.
            least: along.max(across).min(2.0 * along.min(across)),
            same: 1e-3 * size,
            size,
        }
    }
}

/// The dabs of one brush step.
///
/// A brush smaller than a texel would slip through between their middles, so on each texel it is at least as large as that.
#[derive(Clone, Copy)]
pub(crate) struct Dabs<'a> {
    /// Dab centers for each copy that symmetry makes of the brush.
    pub copies: &'a [Vec<[f32; 3]>],
    /// Only faces that look this way are painted, for each copy.
    pub fronts: &'a [Option<[f32; 3]>],
    pub front_min: f32,
    pub frames: &'a [StrokeAnchorFrame],
    pub radius: f32,
    pub falloff: FalloffCurve,
    pub hardness: f32,
    pub strength: f32,
    /// Scales the weight of a dab once it is known where it paints.
    pub flow: f32,
    pub stamp: Option<&'a BrushTextureStamp>,
    pub angle: f32,
    pub face_group: Option<i32>,
}

impl<'a> Dabs<'a> {
    /// The copies as steps of their own, for paint that differs between them.
    pub fn one_by_one(self) -> impl Iterator<Item = Dabs<'a>> {
        (0..self.copies.len()).map(move |i| Dabs {
            copies: &self.copies[i..=i],
            fronts: &self.fronts[i..=i],
            frames: self.frames.get(i..=i).unwrap_or_default(),
            ..self
        })
    }
}

/// Texels that a step paints, all in one tile.
pub(crate) struct Hits<'a> {
    pub weight: &'a [f32; TEXELS],
    /// The symmetry copy that painted a texel last.
    pub copy: &'a [u8; TEXELS],
    pub rows: &'a [u64; SIDE],
    sheet: &'a Sheet,
}

impl Hits<'_> {
    #[inline(always)]
    pub fn position(&self, texel: usize) -> [f32; 3] {
        std::array::from_fn(|k| self.sheet.position[k][texel])
    }

    #[inline(always)]
    pub fn normal(&self, texel: usize) -> [f32; 3] {
        std::array::from_fn(|k| self.sheet.normal[k][texel])
    }

    /// Calls `visit` with each texel's place in the tile and its weight.
    #[inline(always)]
    pub fn for_each(&self, mut visit: impl FnMut(usize, f32)) {
        for (y, &row) in self.rows.iter().enumerate() {
            let mut left = row;
            while left != 0 {
                let texel = y * SIDE + left.trailing_zeros() as usize;
                visit(texel, self.weight[texel]);
                left &= left - 1;
            }
        }
    }
}

/// A tile that a step painted.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Painted {
    pub tile: u32,
    pub texels: u32,
    /// `[x0, y0, x1, y1]` within the tile.
    pub bounds: [u8; 4],
}

/// Room to work out one sheet's weights in.
#[derive(Debug)]
struct Work {
    weight: [f32; TEXELS],
    copy: [u8; TEXELS],
    /// Strength of the brush on each face, which is zero outside the painted face group.
    strength: Vec<f32>,
    /// How much each face looks at the brush, for each copy of it.
    toward: Vec<f32>,
}

impl Work {
    fn new() -> Box<Self> {
        Box::new(Self {
            weight: [0.0; TEXELS],
            copy: [0; TEXELS],
            strength: Vec::new(),
            toward: Vec::new(),
        })
    }
}

type Lanes = [f32; LANES];

/// Precomputed stamp state hoisted out of the per-texel brush loop.
#[derive(Clone, Copy)]
struct StampSampler<'a> {
    data: &'a [f32],
    w: usize,
    max_x: usize,
    max_y: usize,
    max_xf: f32,
    max_yf: f32,
    scale: [f32; 2],
    offset: [f32; 2],
    mid_level: f32,
    tiled: bool,
    full_backing: bool,
}

impl<'a> StampSampler<'a> {
    fn new(stamp: &'a BrushTextureStamp) -> Option<Self> {
        if stamp.width == 0 || stamp.height == 0 || stamp.data.is_empty() {
            return None;
        }
        let w = stamp.width as usize;
        let h = stamp.height as usize;
        let max_x = w - 1;
        let max_y = h - 1;
        Some(Self {
            data: &stamp.data,
            w,
            max_x,
            max_y,
            max_xf: max_x as f32,
            max_yf: max_y as f32,
            scale: stamp.scale,
            offset: stamp.offset,
            mid_level: stamp.mid_level,
            tiled: matches!(stamp.mapping, TextureMappingMode::Tiled),
            full_backing: stamp.data.len() >= w.saturating_mul(h),
        })
    }

    #[inline(always)]
    fn sample(&self, u: f32, v: f32) -> f32 {
        if !u.is_finite() || !v.is_finite() {
            return 1.0;
        }
        let (su, sv) = if self.tiled {
            let ru = u * self.scale[0] + self.offset[0];
            let rv = v * self.scale[1] + self.offset[1];
            (ru - ru.floor(), rv - rv.floor())
        } else {
            let tu = (u - 0.5) * self.scale[0] + 0.5 + self.offset[0];
            let tv = (v - 0.5) * self.scale[1] + 0.5 + self.offset[1];
            if !(0.0..=1.0).contains(&tu) || !(0.0..=1.0).contains(&tv) {
                return 0.0;
            }
            (tu, tv)
        };
        let fx = su * self.max_xf;
        let fy = sv * self.max_yf;
        let x0 = (fx.floor() as usize).min(self.max_x);
        let y0 = (fy.floor() as usize).min(self.max_y);
        let x1 = (x0 + 1).min(self.max_x);
        let y1 = (y0 + 1).min(self.max_y);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let row0 = y0 * self.w;
        let row1 = y1 * self.w;
        let (c00, c10, c01, c11) = if self.full_backing {
            // SAFETY: x0, x1 <= max_x < w, y0, y1 <= max_y < h, and data.len() >= w * h.
            unsafe {
                (
                    *self.data.get_unchecked(row0 + x0),
                    *self.data.get_unchecked(row0 + x1),
                    *self.data.get_unchecked(row1 + x0),
                    *self.data.get_unchecked(row1 + x1),
                )
            }
        } else {
            (
                self.data.get(row0 + x0).copied().unwrap_or(0.0),
                self.data.get(row0 + x1).copied().unwrap_or(0.0),
                self.data.get(row1 + x0).copied().unwrap_or(0.0),
                self.data.get(row1 + x1).copied().unwrap_or(0.0),
            )
        };
        let c0 = c00 + (c10 - c00) * tx;
        let c1 = c01 + (c11 - c01) * tx;
        (c0 + (c1 - c0) * ty) - self.mid_level
    }
}

/// How large the brush is on the texels of a row, and where its soft edge begins.
struct Edge {
    radius_sq: Lanes,
    inverse: Lanes,
    inv_soft: Lanes,
    hard_soft: Lanes,
}

impl Dabs<'_> {
    fn reaches(&self, bounds: &Bounds, radius: f32) -> bool {
        let radius_sq = radius * radius;
        self.copies.iter().flatten().any(|&center| bounds.near(center, radius_sq))
    }

    /// Works out what is the same for all texels of a face.
    fn look_at(&self, patch: &Patch, work: &mut Work) {
        work.strength.clear();
        if let Some(group) = self.face_group {
            work.strength.extend(patch.faces.iter().map(|face| if face.group == group { self.strength } else { 0.0 }));
        }
        work.toward.clear();
        if self.fronts.iter().any(Option::is_some) {
            for front in self.fronts {
                if let Some(front) = front {
                    work.toward.extend(patch.faces.iter().map(|face| face.normal[0] * front[0] + face.normal[1] * front[1] + face.normal[2] * front[2]));
                } else {
                    work.toward.resize(work.toward.len() + patch.faces.len(), 0.0);
                }
            }
        }
    }

    /// How much of the brush gets on a face that looks at it as much as `toward` says.
    #[inline(always)]
    fn facing(&self, toward: f32) -> f32 {
        ((toward - self.front_min) * (1.0 / 0.15)).clamp(0.0, 1.0)
    }

    /// Works out the weights within a block and returns the texels of each of its rows that are painted.
    #[inline(always)]
    fn block<const NEEDS_DIST: bool>(
        &self,
        patch: &Patch,
        sheet: &Sheet,
        bends: &[Bend],
        at: usize,
        around: &[Bounds],
        rot_axes: &[([f32; 3], [f32; 3])],
        stamp_sampler: Option<StampSampler<'_>>,
        falloff: impl Fn(f32) -> f32,
        work: &mut Work,
    ) -> [u8; LANES] {
        let widest = self.radius.max(sheet.least[at]);
        let widest_sq = widest * widest;
        let top = at / BLOCKS * LANES;
        let left = at % BLOCKS * LANES;
        let start = top * SIDE + left;
        let row_masks: [u8; LANES] = std::array::from_fn(|row| (sheet.rows[top + row] >> left) as u8);
        let lanes = |plane: &[f32; TEXELS], row: usize| -> Lanes { std::array::from_fn(|k| plane[start + row * SIDE + k]) };
        let mut remaining = [[1.0f32; LANES]; LANES];
        let mut sat_mask = [0u8; LANES];
        let mut touched_rows = 0u8;
        let mut copies = [[0u8; LANES]; LANES];
        let mut edges: Option<[Edge; LANES]> = None;
        let multi_copy = self.copies.len() > 1;
        'copies: for (copy, centers) in self.copies.iter().enumerate() {
            if !around[copy].meets(&sheet.blocks[at], widest) {
                continue;
            }
            let mut facing: Option<[Lanes; LANES]> = None;
            for &center in centers {
                if !sheet.blocks[at].near(center, widest_sq) {
                    continue;
                }
                let edges = edges.get_or_insert_with(|| {
                    let uniform = sheet.least[at] <= self.radius;
                    let uniform_r2 = self.radius * self.radius;
                    let uniform_inv = 1.0 / self.radius;
                    let zero_hardness = self.hardness <= 0.0;
                    std::array::from_fn(|row| {
                        if row_masks[row] == 0 {
                            return Edge {
                                radius_sq: [0.0; LANES],
                                inverse: [0.0; LANES],
                                inv_soft: [0.0; LANES],
                                hard_soft: [0.0; LANES],
                            };
                        }
                        let (radius_sq, inverse) = if uniform {
                            ([uniform_r2; LANES], [uniform_inv; LANES])
                        } else {
                            let radius: Lanes = std::array::from_fn(|l| {
                                self.radius.max(patch.faces[usize::from(sheet.face[start + row * SIDE + l])].least)
                            });
                            (radius.map(|r| r * r), radius.map(|r| 1.0 / r))
                        };
                        let (inv_soft, hard_soft) = if !NEEDS_DIST {
                            ([0.0; LANES], [0.0; LANES])
                        } else if zero_hardness {
                            (inverse, [0.0; LANES])
                        } else {
                            let reach = lanes(&sheet.reach, row);
                            // Keep the soft edge at least a texel wide.
                            let hard: Lanes = std::array::from_fn(|l| self.hardness.min((1.0 - reach[l] * 1.25 * inverse[l]).clamp(0.0, 0.995)));
                            let soft: Lanes = hard.map(|h| 1.0 / (1.0 - h));
                            (
                                std::array::from_fn(|l| inverse[l] * soft[l]),
                                std::array::from_fn(|l| hard[l] * soft[l]),
                            )
                        };
                        Edge { radius_sq, inverse, inv_soft, hard_soft }
                    })
                });
                let facing = facing.get_or_insert_with(|| {
                    let has_group = self.face_group.is_some();
                    let Some(front) = self.fronts[copy] else {
                        if !has_group {
                            return [[self.strength; LANES]; LANES];
                        }
                        return std::array::from_fn(|row| {
                            if row_masks[row] == 0 {
                                return [0.0; LANES];
                            }
                            std::array::from_fn(|l| work.strength[usize::from(sheet.face[start + row * SIDE + l])])
                        });
                    };
                    let copy_off = copy * patch.faces.len();
                    let mut facing: [Lanes; LANES] = std::array::from_fn(|row| {
                        if row_masks[row] == 0 {
                            return [0.0; LANES];
                        }
                        let faces: [usize; LANES] = std::array::from_fn(|l| usize::from(sheet.face[start + row * SIDE + l]));
                        let normal: [Lanes; 3] = std::array::from_fn(|k| lanes(&sheet.normal[k], row));
                        std::array::from_fn(|l| {
                            let face = faces[l];
                            let s = if has_group { work.strength[face] } else { self.strength };
                            let toward = (normal[0][l] * front[0] + normal[1][l] * front[1] + normal[2][l] * front[2]).max(work.toward[copy_off + face]);
                            s * self.facing(toward)
                        })
                    });
                    for bend in bends {
                        let (texel, face) = (usize::from(bend.texel), usize::from(bend.face));
                        let s = if has_group { work.strength[face] } else { self.strength };
                        let facing = &mut facing[texel / SIDE % LANES][texel % LANES];
                        *facing = facing.max(s * self.facing(work.toward[copy_off + face]));
                    }
                    facing
                });
                for (row, edge) in edges.iter().enumerate() {
                    let active = row_masks[row] & !sat_mask[row];
                    if active == 0 {
                        continue;
                    }
                    let offset: [Lanes; 3] = std::array::from_fn(|k| lanes(&sheet.position[k], row).map(|p| p - center[k]));
                    let dist_sq: Lanes = std::array::from_fn(|l| {
                        offset[0][l] * offset[0][l] + offset[1][l] * offset[1][l] + offset[2][l] * offset[2][l]
                    });
                    let mut hit_mask = 0u8;
                    for l in 0..LANES {
                        hit_mask |= u8::from(dist_sq[l] < edge.radius_sq[l]) << l;
                    }
                    hit_mask &= active;
                    if hit_mask == 0 {
                        continue;
                    }
                    touched_rows |= 1u8 << row;
                    let mut weight: Lanes = if NEEDS_DIST {
                        std::array::from_fn(|l| {
                            let distance = (dist_sq[l].sqrt() * edge.inv_soft[l] - edge.hard_soft[l]).clamp(0.0, 1.0);
                            let weight = falloff(distance) * facing[row][l];
                            if dist_sq[l] < edge.radius_sq[l] { weight } else { 0.0 }
                        })
                    } else {
                        std::array::from_fn(|l| if dist_sq[l] < edge.radius_sq[l] { facing[row][l] } else { 0.0 })
                    };
                    if let Some(stamp) = stamp_sampler {
                        let (rx, ry) = rot_axes[copy];
                        let mut bits = hit_mask;
                        while bits != 0 {
                            let l = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            if weight[l] > 1e-6 {
                                let s = 0.5 * edge.inverse[l];
                                let u = (offset[0][l] * rx[0] + offset[1][l] * rx[1] + offset[2][l] * rx[2]) * s + 0.5;
                                let v = (offset[0][l] * ry[0] + offset[1][l] * ry[1] + offset[2][l] * ry[2]) * s + 0.5;
                                weight[l] *= stamp.sample(u, v).clamp(0.0, 1.0);
                            }
                        }
                    }
                    if multi_copy {
                        for l in 0..LANES {
                            let adds = weight[l] > 1e-6 && remaining[row][l] > 1e-4;
                            copies[row][l] = if adds { copy as u8 } else { copies[row][l] };
                            remaining[row][l] *= 1.0 - (weight[l] * self.flow).clamp(0.0, 1.0);
                            sat_mask[row] |= u8::from(remaining[row][l] == 0.0) << l;
                        }
                    } else {
                        for l in 0..LANES {
                            remaining[row][l] *= 1.0 - (weight[l] * self.flow).clamp(0.0, 1.0);
                            sat_mask[row] |= u8::from(remaining[row][l] == 0.0) << l;
                        }
                    }
                }
                if sat_mask.iter().zip(row_masks).all(|(&s, m)| (s & m) == m) {
                    break 'copies;
                }
            }
        }
        if touched_rows == 0 {
            return [0; LANES];
        }
        std::array::from_fn(|row| {
            let rmask = row_masks[row];
            if rmask == 0 || (touched_rows & (1u8 << row)) == 0 {
                return 0;
            }
            let mut painted = 0;
            let row_start = start + row * SIDE;
            for l in 0..LANES {
                let texel = row_start + l;
                let weight = 1.0 - remaining[row][l];
                work.weight[texel] = weight;
                work.copy[texel] = if multi_copy { copies[row][l] } else { 0 };
                painted |= u8::from(weight > 1e-6) << l;
            }
            painted & rmask
        })
    }

    /// Texels of each row that the step paints. Their weights go to `work`.
    fn cover<const NEEDS_DIST: bool>(
        &self,
        patch: &Patch,
        sheet: usize,
        around: &[Bounds],
        rot_axes: &[([f32; 3], [f32; 3])],
        stamp_sampler: Option<StampSampler<'_>>,
        falloff: impl Fn(f32) -> f32 + Copy,
        work: &mut Work,
    ) -> [u64; SIDE] {
        let mut rows = [0u64; SIDE];
        let index = sheet as u16;
        let sheet = &*patch.sheets[sheet];
        let mut bends = &patch.bends[patch.bends.partition_point(|bend| bend.sheet < index)..];
        for at in 0..BLOCKS * BLOCKS {
            let widest = self.radius.max(sheet.least[at]);
            if around.iter().any(|a| a.meets(&sheet.blocks[at], widest)) && self.reaches(&sheet.blocks[at], widest) {
                let (top, left) = (at / BLOCKS * LANES, at % BLOCKS * LANES);
                bends = &bends[bends.partition_point(|bend| bend.block() < (index, at))..];
                let own = &bends[..bends.partition_point(|bend| bend.block() == (index, at))];
                for (row, painted) in self
                    .block::<NEEDS_DIST>(patch, sheet, own, at, around, rot_axes, stamp_sampler, falloff, work)
                    .into_iter()
                    .enumerate()
                {
                    rows[top + row] |= u64::from(painted) << left & sheet.rows[top + row];
                }
            }
        }
        rows
    }

    fn cover_with_falloff(
        &self,
        patch: &Patch,
        sheet: usize,
        around: &[Bounds],
        rot_axes: &[([f32; 3], [f32; 3])],
        stamp_sampler: Option<StampSampler<'_>>,
        work: &mut Work,
    ) -> [u64; SIDE] {
        // One loop for each curve, so that none decides on it texel by texel. They get 0 at the center and 1 at the edge.
        match self.falloff {
            FalloffCurve::Smooth => {
                self.cover::<true>(patch, sheet, around, rot_axes, stamp_sampler, |d| (1.0 - d) * (1.0 - d) * (3.0 - 2.0 * (1.0 - d)), work)
            }
            FalloffCurve::Sphere => {
                self.cover::<true>(patch, sheet, around, rot_axes, stamp_sampler, |d| (1.0 - d * d).max(0.0).sqrt(), work)
            }
            FalloffCurve::Root => {
                self.cover::<true>(patch, sheet, around, rot_axes, stamp_sampler, |d| (1.0 - d).sqrt(), work)
            }
            FalloffCurve::Sharp => {
                self.cover::<true>(patch, sheet, around, rot_axes, stamp_sampler, |d| (1.0 - d) * (1.0 - d), work)
            }
            FalloffCurve::Linear => {
                self.cover::<true>(patch, sheet, around, rot_axes, stamp_sampler, |d| 1.0 - d, work)
            }
            FalloffCurve::Constant => {
                self.cover::<false>(patch, sheet, around, rot_axes, stamp_sampler, |_| 1.0, work)
            }
        }
    }
}

/// The triangles of each tile of a texture.
#[derive(Debug, Default)]
pub(crate) struct TileTris {
    columns: usize,
    /// Where each tile's triangles start in `tris`.
    starts: Vec<u32>,
    tris: Vec<u32>,
    bounds: Vec<Bounds>,
}

impl TileTris {
    /// The triangles that may cover texels of a tile, in the order of the mesh.
    pub fn of_tile(&self, tile: usize) -> &[u32] {
        &self.tris[self.starts[tile] as usize..self.starts[tile + 1] as usize]
    }

    pub fn tiles(&self) -> usize {
        self.bounds.len()
    }

    /// The first texel of a tile.
    pub fn corner(&self, tile: usize) -> [usize; 2] {
        [tile % self.columns * SIDE, tile / self.columns * SIDE]
    }

    pub fn of(source: &UvMesh) -> Self {
        let columns = source.size.0.div_ceil(DIRTY_TILE_SIZE) as usize;
        let tiles = columns * source.size.1.div_ceil(DIRTY_TILE_SIZE) as usize;
        let geom = &source.mesh.geom;
        let (corners, by_vertex) = (source.corners(), source.mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0));
        let parts = Mutex::new(Vec::new());
        parallel_for(geom.tri_count(), 16_384, |from, to| {
            let mut part: Vec<(u32, u32, Bounds)> = Vec::with_capacity((to - from) * 5 / 4);
            for tri in from..to {
                let Some(placed) = source.place(corners, by_vertex, tri) else { continue };
                let points = placed.vertices.map(|v| [geom.px[v], geom.py[v], geom.pz[v]]);
                let mut whole = Bounds::EMPTY;
                points.into_iter().for_each(|p| whole.add(p));
                let [x0, y0, x1, y1] = placed.texels;
                let large = !placed.degenerate && (x1 - x0).max(y1 - y0) >= DIRTY_TILE_SIZE as i32;
                let [a, b, c] = points;
                let ac = [a[0] - c[0], a[1] - c[1], a[2] - c[2]];
                let bc = [b[0] - c[0], b[1] - c[1], b[2] - c[2]];
                let slack: [f32; 3] = std::array::from_fn(|k| {
                    1e-3 * (whole.max[k] - whole.min[k]) + 1e-6 * whole.max[k].abs().max(whole.min[k].abs())
                });
                for ty in y0 >> DIRTY_TILE_SHIFT..=y1 >> DIRTY_TILE_SHIFT {
                    for tx in x0 >> DIRTY_TILE_SHIFT..=x1 >> DIRTY_TILE_SHIFT {
                        let mut bounds = whole;
                        if large {
                            // The part of a large triangle's plane that lies in the tile.
                            let (left, top) = (tx << DIRTY_TILE_SHIFT, ty << DIRTY_TILE_SHIFT);
                            let w4 = [
                                placed.weights(left - 1, top - 1),
                                placed.weights(left + 64, top - 1),
                                placed.weights(left - 1, top + 64),
                                placed.weights(left + 64, top + 64),
                            ];
                            let max_l0 = w4[0][0].max(w4[1][0]).max(w4[2][0]).max(w4[3][0]);
                            let max_l1 = w4[0][1].max(w4[1][1]).max(w4[2][1]).max(w4[3][1]);
                            let min_l01 = (w4[0][0] + w4[0][1])
                                .min(w4[1][0] + w4[1][1])
                                .min(w4[2][0] + w4[2][1])
                                .min(w4[3][0] + w4[3][1]);
                            if max_l0 < -1e-3 || max_l1 < -1e-3 || min_l01 > 1.0 + 1e-3 {
                                continue;
                            }
                            let mut within = Bounds::EMPTY;
                            for [l0, l1] in w4 {
                                within.add([
                                    c[0] + ac[0] * l0 + bc[0] * l1,
                                    c[1] + ac[1] * l0 + bc[1] * l1,
                                    c[2] + ac[2] * l0 + bc[2] * l1,
                                ]);
                            }
                            for k in 0..3 {
                                // Also room for rounding, where the triangle is flat along this axis.
                                bounds.min[k] = whole.min[k].max(within.min[k] - slack[k]);
                                bounds.max[k] = whole.max[k].min(within.max[k] + slack[k]);
                            }
                            if (0..3).any(|k| bounds.min[k] > bounds.max[k]) {
                                continue;
                            }
                        }
                        part.push(((ty as usize * columns) as u32 + tx as u32, tri as u32, bounds));
                    }
                }
            }
            parts.lock().unwrap().push((from, part));
        });
        let mut parts = parts.into_inner().unwrap();
        parts.sort_unstable_by_key(|&(from, _)| from);
        let mut starts = vec![0u32; tiles + 1];
        let entries = || parts.iter().flat_map(|(_, part)| part);
        entries().for_each(|&(tile, ..)| starts[tile as usize + 1] += 1);
        for tile in 0..tiles {
            starts[tile + 1] += starts[tile];
        }
        let mut next = starts.clone();
        let total_tris = starts[tiles] as usize;
        let mut tris: Vec<u32> = Vec::with_capacity(total_tris);
        // SAFETY: `u32` is Copy and every index `0..total_tris` is written exactly once below.
        unsafe { tris.set_len(total_tris) };
        let mut bounds_of = vec![Bounds::EMPTY; tiles];
        for (tile, tri, bounds) in entries() {
            let slot = &mut next[*tile as usize];
            tris[*slot as usize] = *tri;
            *slot += 1;
            bounds_of[*tile as usize].join(bounds);
        }
        Self { columns, starts, tris, bounds: bounds_of }
    }
}

/// The triangles of each tile of a texture, and the tiles drawn so far.
#[derive(Debug)]
pub(crate) struct SurfaceMap {
    key: Option<Key>,
    index: TileTris,
    patches: Vec<Option<Box<Patch>>>,
    /// The step that last used a patch.
    used: Vec<u32>,
    step: u32,
    held: usize,
    budget: usize,
    /// Reusable per-worker workspaces across brush dabs (zero 20 KB alloc/zero-fill per tile).
    work_pool: Vec<Box<Work>>,
}

impl Default for SurfaceMap {
    fn default() -> Self {
        Self {
            key: None,
            index: TileTris::default(),
            patches: Vec::new(),
            used: Vec::new(),
            step: 0,
            held: 0,
            budget: BUDGET,
            work_pool: Vec::new(),
        }
    }
}

/// What it holds can be made again, so a copy starts empty.
impl Clone for SurfaceMap {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl SurfaceMap {
    pub(crate) fn bytes(&self) -> usize {
        self.held
    }

    /// The triangles of each tile, made anew only when `source` changed.
    pub fn index(&mut self, source: &UvMesh) -> &TileTris {
        self.sync(source);
        &self.index
    }

    /// Forgets what no longer fits `source`.
    fn sync(&mut self, source: &UvMesh) {
        let key = Key::of(source);
        if self.key == Some(key) {
            return;
        }
        self.index = TileTris::of(source);
        let tiles = self.index.tiles();
        self.patches = (0..tiles).map(|_| None).collect();
        self.used = vec![0; tiles];
        self.held = 0;
        self.key = Some(key);
    }

    /// Drops the tiles that were used longest ago until `wanted` more bytes fit.
    fn make_room(&mut self, wanted: usize) {
        if self.held + wanted <= self.budget {
            return;
        }
        let mut old: Vec<usize> = (0..self.patches.len()).filter(|&t| self.patches[t].is_some() && self.used[t] != self.step).collect();
        old.sort_unstable_by_key(|&tile| self.used[tile]);
        for tile in old {
            if self.held + wanted <= self.budget {
                break;
            }
            self.held -= self.patches[tile].take().map_or(0, |patch| patch.bytes());
        }
    }

    /// Paints with `dabs`: calls `apply` with a tile and what is hit in it, from many threads, but one at a time for each tile.
    pub fn paint(&mut self, source: &UvMesh, dabs: &Dabs, apply: impl Fn(u32, &Hits) + Sync) -> Vec<Painted> {
        self.sync(source);
        self.step = self.step.wrapping_add(1);
        // The box around the dabs of each copy settles most tiles without a look at every dab.
        let around: Vec<Bounds> = dabs.copies.iter().map(|centers| {
            let mut around = Bounds::EMPTY;
            centers.iter().for_each(|&center| around.add(center));
            around
        }).collect();
        let near = |bounds: &Bounds| around.iter().any(|around| around.meets(bounds, dabs.radius)) && dabs.reaches(bounds, dabs.radius);
        let tiles: Vec<usize> = (0..self.index.tiles()).filter(|&tile| near(&self.index.bounds[tile])).collect();
        if tiles.is_empty() {
            return Vec::new();
        }
        let mut missing = 0;
        for &tile in &tiles {
            self.used[tile] = self.step;
            missing += usize::from(self.patches[tile].is_none());
        }
        self.make_room(missing * size_of::<Sheet>());
        let stamp_sampler = dabs.stamp.and_then(StampSampler::new);
        let rot_axes: Vec<([f32; 3], [f32; 3])> = if stamp_sampler.is_some() {
            let (sin, cos) = dabs.angle.sin_cos();
            dabs.frames
                .iter()
                .map(|f| {
                    let (t, b) = (f.tangent, f.bitangent);
                    (
                        [t[0] * cos - b[0] * sin, t[1] * cos - b[1] * sin, t[2] * cos - b[2] * sin],
                        [t[0] * sin + b[0] * cos, t[1] * sin + b[1] * cos, t[2] * sin + b[2] * cos],
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let paint_one = |tile: usize,
                         kept: &mut Option<Box<Patch>>,
                         index: &TileTris,
                         held: &AtomicUsize,
                         budget: usize,
                         work: &mut Work|
         -> Option<Painted> {
            let mut passing = None;
            let patch = match kept {
                Some(patch) => &**patch,
                None => {
                    let corner = index.corner(tile).map(|at| at as i32);
                    let patch = Box::new(Patch::draw(source, index.of_tile(tile), corner));
                    let bytes = patch.bytes();
                    if held.fetch_add(bytes, Ordering::Relaxed) + bytes <= budget {
                        &**kept.insert(patch)
                    } else {
                        held.fetch_sub(bytes, Ordering::Relaxed);
                        &**passing.insert(patch)
                    }
                }
            };
            dabs.look_at(patch, work);
            let mut done = [0u64; SIDE];
            for (at, sheet) in patch.sheets.iter().enumerate() {
                let mut rows = dabs.cover_with_falloff(patch, at, &around, &rot_axes, stamp_sampler, work);
                rows.iter_mut().zip(&mut done).for_each(|(row, done)| {
                    *row &= !*done;
                    *done |= *row;
                });
                if rows.iter().any(|&row| row != 0) {
                    apply(tile as u32, &Hits { weight: &work.weight, copy: &work.copy, rows: &rows, sheet });
                }
            }
            let texels = done.iter().map(|row| row.count_ones()).sum();
            if texels > 0 {
                let across = done.iter().fold(0, |all, row| all | row);
                let down = |row: &u64| *row != 0;
                let (y0, y1) = (done.iter().position(down).unwrap_or(0), done.iter().rposition(down).unwrap_or(0) + 1);
                let bounds = [across.trailing_zeros() as u8, y0 as u8, (64 - across.leading_zeros()) as u8, y1 as u8];
                Some(Painted { tile: tile as u32, texels, bounds })
            } else {
                None
            }
        };
        let (held, budget) = (AtomicUsize::new(self.held), self.budget);
        if tiles.len() == 1 {
            let tile = tiles[0];
            let mut work = self.work_pool.pop().unwrap_or_else(Work::new);
            let out = paint_one(tile, &mut self.patches[tile], &self.index, &held, budget, &mut work);
            self.work_pool.push(work);
            self.held = held.into_inner();
            return out.into_iter().collect();
        }
        let index = &self.index;
        let patches = self.patches.as_mut_ptr() as usize;
        let pool = Mutex::new(std::mem::take(&mut self.work_pool));
        let mut slots: Vec<Option<Painted>> = vec![None; tiles.len()];
        let slots_ptr = slots.as_mut_ptr() as usize;
        parallel_for(tiles.len(), 1, |from, to| {
            let mut work = pool.lock().unwrap().pop().unwrap_or_else(Work::new);
            let out_slots = slots_ptr as *mut Option<Painted>;
            for idx in from..to {
                let tile = tiles[idx];
                // SAFETY: a tile is in `tiles` once, `self.patches` stays as it is until the loop ends,
                // and `idx` is unique to this worker range.
                let kept = unsafe { &mut *(patches as *mut Option<Box<Patch>>).add(tile) };
                if let Some(p) = paint_one(tile, kept, index, &held, budget, &mut work) {
                    unsafe { *out_slots.add(idx) = Some(p) };
                }
            }
            pool.lock().unwrap().push(work);
        });
        self.work_pool = pool.into_inner().unwrap();
        self.held = held.into_inner();
        slots.into_iter().flatten().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attr::AttrColumn;
    use crate::primitives;

    const SIZE: u32 = 256;

    /// Weights of one dab by texel of the whole texture.
    fn dab(map: &mut SurfaceMap, mesh: &Mesh, center: [f32; 3], front: Option<[f32; 3]>, face_group: Option<i32>) -> Vec<f32> {
        let copies = [vec![center]];
        let dabs = Dabs {
            copies: &copies,
            fronts: &[front],
            front_min: 0.05,
            frames: &[],
            radius: 0.3,
            falloff: FalloffCurve::Smooth,
            hardness: 0.0,
            strength: 1.0,
            flow: 1.0,
            stamp: None,
            angle: 0.0,
            face_group,
        };
        let source = UvMesh { mesh, expanded: None, size: (SIZE, SIZE), udims: (1, 1) };
        let out = Mutex::new(vec![0.0; (SIZE * SIZE) as usize]);
        let painted = map.paint(&source, &dabs, |tile, hits| {
            let (left, top) = ((tile % 4) as usize * SIDE, (tile / 4) as usize * SIDE);
            hits.for_each(|at, weight| out.lock().unwrap()[(top + at / SIDE) * SIZE as usize + left + at % SIDE] = weight);
        });
        let out = out.into_inner().unwrap();
        assert_eq!(painted.iter().map(|tile| tile.texels as usize).sum::<usize>(), out.iter().filter(|&&w| w > 0.0).count());
        out
    }

    /// A brush far smaller than a texel draws a line one to three texels wide without gaps.
    #[test]
    fn tiny_brushes_draw_unbroken_lines() {
        let mesh = primitives::make_grid(2.0, 2.0, 8, 8);
        let at = |i: usize| [-0.7 + 0.0021 * i as f32, 0.0, 0.31 - 0.0007 * i as f32];
        for radius in [1e-5, 1e-3, 5e-3] {
            let copies = [(0..600).map(at).collect::<Vec<_>>()];
            let dabs = Dabs { copies: &copies, fronts: &[None], radius, hardness: 0.0, strength: 1.0, ..EMPTY };
            let source = UvMesh { mesh: &mesh, expanded: None, size: (SIZE, SIZE), udims: (1, 1) };
            let near = Mutex::new([0.0f32; 600]);
            let farthest = Mutex::new(0.0f32);
            SurfaceMap::default().paint(&source, &dabs, |_, hits| {
                hits.for_each(|texel, weight| {
                    let place = hits.position(texel);
                    let mut nearest = f32::INFINITY;
                    for (i, best) in near.lock().unwrap().iter_mut().enumerate() {
                        let away = (0..3).map(|k| (place[k] - at(i)[k]).powi(2)).sum::<f32>().sqrt();
                        nearest = nearest.min(away);
                        // A texel is 1/128 wide, so the middle of one lies this near.
                        *best = if away < 0.72 / 128.0 { best.max(weight) } else { *best };
                    }
                    let mut farthest = farthest.lock().unwrap();
                    *farthest = farthest.max(nearest);
                });
            });
            let faintest = near.into_inner().unwrap().into_iter().fold(1.0, f32::min);
            assert!(faintest > 0.5, "radius {radius}: a gap of weight {faintest}");
            let farthest = farthest.into_inner().unwrap() * 128.0;
            assert!(farthest <= 1.01, "radius {radius}: paints {farthest} texels away");
        }
    }

    const EMPTY: Dabs = Dabs {
        copies: &[],
        fronts: &[],
        front_min: 0.05,
        frames: &[],
        radius: 0.3,
        falloff: FalloffCurve::Smooth,
        hardness: 0.0,
        strength: 1.0,
        flow: 1.0,
        stamp: None,
        angle: 0.0,
        face_group: None,
    };

    fn texels(weights: &[f32]) -> usize {
        weights.iter().filter(|&&weight| weight > 0.0).count()
    }

    /// Two sheets that share all of their UVs, `gap` apart, the second one facing down if `flipped`.
    fn stacked(gap: f32, flipped: bool) -> Mesh {
        let mut mesh = primitives::make_grid(2.0, 2.0, 8, 8);
        let (vertices, tris) = (mesh.geom.vertex_count() as u32, mesh.geom.tri_count() as u32);
        let uvs = UvMesh { mesh: &mesh, expanded: None, size: (SIZE, SIZE), udims: (1, 1) }.corners().map(<[_]>::to_vec);
        let uvs = uvs.unwrap_or_else(|| mesh.extract_triangle_uvs());
        let geom = &mut mesh.geom;
        for v in 0..vertices as usize {
            let sign = if flipped { -1.0 } else { 1.0 };
            let (x, y, z) = (geom.px[v], geom.py[v] - gap, geom.pz[v]);
            let (nx, ny, nz) = (geom.nx[v] * sign, geom.ny[v] * sign, geom.nz[v] * sign);
            [(&mut geom.px, x), (&mut geom.py, y), (&mut geom.pz, z), (&mut geom.nx, nx), (&mut geom.ny, ny), (&mut geom.nz, nz)]
                .into_iter()
                .for_each(|(store, value)| store.push(value));
        }
        geom.tri_indices.extend_from_within(..);
        geom.tri_indices[tris as usize * 3..].iter_mut().for_each(|v| *v += vertices);
        geom.tri_to_face = (0..tris * 2).collect();
        mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2([uvs.clone(), uvs].concat()));
        mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32((0..tris * 2).map(|t| i32::from(t >= tris)).collect()));
        mesh
    }

    #[test]
    fn parts_that_share_texels_are_all_painted() {
        let mesh = stacked(1.0, false);
        let mut map = SurfaceMap::default();
        let above = dab(&mut map, &mesh, [0.2, 0.0, 0.1], None, None);
        let below = dab(&mut map, &mesh, [0.2, -1.0, 0.1], None, None);
        assert!(texels(&above) > 500);
        assert!(above == below, "The part underneath gets the same paint");
    }

    #[test]
    fn a_thin_wall_is_painted_from_either_side() {
        let mesh = stacked(0.0, true);
        let mut map = SurfaceMap::default();
        let up = dab(&mut map, &mesh, [0.2, 0.0, 0.1], Some([0.0, 1.0, 0.0]), None);
        let down = dab(&mut map, &mesh, [0.2, 0.0, 0.1], Some([0.0, -1.0, 0.0]), None);
        assert!(texels(&up) > 500);
        assert!(up == down);
        assert_eq!(texels(&dab(&mut map, &mesh, [0.2, 0.0, 0.1], Some([1.0, 0.0, 0.0]), None)), 0);
        let group = |map: &mut SurfaceMap, group| texels(&dab(map, &mesh, [0.2, 0.0, 0.1], Some([0.0, 1.0, 0.0]), Some(group)));
        assert_eq!((group(&mut map, 0), group(&mut map, 1), group(&mut map, 2)), (texels(&up), 0, 0));
    }

    #[test]
    fn edits_and_other_meshes_draw_the_tiles_again() {
        let mut mesh = stacked(1.0, false);
        let mut map = SurfaceMap::default();
        let at = [0.2, 0.0, 0.1];
        let before = dab(&mut map, &mesh, at, None, None);
        let copy = mesh.clone();
        // One vertex under the brush moves away, then comes back.
        let near = (0..mesh.geom.vertex_count()).min_by(|&a, &b| {
            let far = |v: usize| (mesh.geom.px[v] - at[0]).powi(2) + (mesh.geom.py[v] - at[1]).powi(2) + (mesh.geom.pz[v] - at[2]).powi(2);
            far(a).total_cmp(&far(b))
        }).unwrap();
        let vertices = mesh.geom.vertex_count() as u32;
        mesh.geom.py[near] += 0.5;
        mesh.dirty.mark_all_dirty(vertices);
        let moved = dab(&mut map, &mesh, at, None, None);
        assert!(texels(&moved) < texels(&before));
        assert!(dab(&mut map, &copy, at, None, None) == before);
        assert!(dab(&mut map, &mesh, at, None, None) == moved);
        mesh.geom.py[near] -= 0.5;
        mesh.dirty.mark_all_dirty(vertices);
        assert!(dab(&mut map, &mesh, at, None, None) == before);
    }

    #[test]
    fn a_small_budget_paints_the_same_and_is_kept() {
        let mesh = stacked(1.0, false);
        let mut roomy = SurfaceMap::default();
        let mut tight = SurfaceMap { budget: 3 * size_of::<Sheet>(), ..SurfaceMap::default() };
        for step in 0..12 {
            let at = [step as f32 * 0.15 - 0.9, 0.0, 0.1];
            assert!(dab(&mut roomy, &mesh, at, None, None) == dab(&mut tight, &mesh, at, None, None));
            let bytes = tight.patches.iter().flatten().map(|patch| patch.bytes()).sum::<usize>();
            assert_eq!(bytes, tight.held);
            assert!(bytes <= tight.budget);
        }
        assert!(roomy.held > tight.held);
    }

    #[test]
    fn stamp_sampler_matches_brush_texture_stamp_bit_exact() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin() * 0.5 + 0.5).collect();
        for mapping in [TextureMappingMode::AreaPlane, TextureMappingMode::Tiled] {
            let mut stamp = BrushTextureStamp::new(8, 8, data.clone());
            stamp.mapping = mapping;
            stamp.scale = [1.35, 0.8];
            stamp.offset = [-0.15, 0.25];
            stamp.mid_level = 0.2;
            let fast = StampSampler::new(&stamp).expect("non-empty stamp");
            for &u in &[-0.25f32, 0.0, 0.13, 0.5, 0.87, 1.0, 1.4, f32::NAN, f32::INFINITY] {
                for &v in &[-0.1f32, 0.0, 0.29, 0.5, 0.91, 1.0, 1.2, f32::NEG_INFINITY] {
                    assert_eq!(fast.sample(u, v).to_bits(), stamp.sample(u, v).to_bits(), "mismatch at ({u}, {v})");
                }
            }
        }
        let empty = BrushTextureStamp::new(0, 0, Vec::new());
        assert!(StampSampler::new(&empty).is_none());
    }
}
