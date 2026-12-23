//! Which point of a mesh each texel of its texture shows, kept from one brush step to the next.
//!
//! A brush touches mostly the same texels again while it moves, so the triangles under it are drawn into a tile once.
//! After that a step costs as much on a dense mesh as on a coarse one. Texels that several parts of a surface share
//! get a [`Sheet`] for each part.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::attr::{AttrDomain, semantic};
use crate::material_layers::{StrokeAnchorFrame, tri_uvs_to_atlas_px};
use crate::paint_tile_engine::{DIRTY_TILE_SHIFT, DIRTY_TILE_SIZE, triangle_normal};
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::sculpt::FalloffCurve;
use crate::sculpt_b5_ext::BrushTextureStamp;

const SIDE: usize = DIRTY_TILE_SIZE as usize;
const TEXELS: usize = SIDE * SIDE;
/// Texels are culled in squares of this edge, and it is also the number of lanes worked on together.
const LANES: usize = 8;
const BLOCKS: usize = SIDE / LANES;

/// Bytes of drawn tiles kept between steps. Larger brushes draw the rest anew each time.
const BUDGET: usize = if cfg!(target_pointer_width = "32") { 48 << 20 } else { 128 << 20 };
/// More parts of a surface than this on one texel are not painted.
const MAX_SHEETS: usize = 15;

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
    origin: [f32; 2],
    dx: [f32; 2],
    dy: [f32; 2],
}

impl Placed {
    fn weights(&self, x: i32, y: i32) -> [f32; 2] {
        let (x, y) = (x as f32 + 0.5 - self.origin[0], y as f32 + 0.5 - self.origin[1]);
        [self.dx[0] * x + self.dy[0] * y, self.dx[1] * x + self.dy[1] * y]
    }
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
        let [a, b, c] = tri_uvs_to_atlas_px(uvs, w, h, self.udims.0, self.udims.1);
        let area = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if area.is_nan() || area.abs() < 1e-8 {
            return None;
        }
        let texels = |k: usize, last: u32| {
            let (low, high) = (a[k].min(b[k]).min(c[k]).floor() as i32 - 1, a[k].max(b[k]).max(c[k]).ceil() as i32 + 1);
            (low.clamp(0, last as i32 - 1), high.clamp(0, last as i32 - 1))
        };
        let ((x0, x1), (y0, y1)) = (texels(0, w), texels(1, h));
        Some(Placed {
            vertices,
            texels: [x0, y0, x1, y1],
            origin: c,
            dx: [(b[1] - c[1]) / area, (c[1] - a[1]) / area],
            dy: [(c[0] - b[0]) / area, (a[0] - c[0]) / area],
        })
    }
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
}

/// The surface that a tile shows.
#[derive(Debug, Default)]
struct Patch {
    sheets: Vec<Box<Sheet>>,
    faces: Vec<Face>,
}

impl Patch {
    fn bytes(&self) -> usize {
        self.sheets.len() * size_of::<Sheet>() + self.faces.len() * size_of::<Face>()
    }

    fn draw(source: &UvMesh, tris: &[u32], [left, top]: [i32; 2]) -> Self {
        let geom = &source.mesh.geom;
        let (corners, by_vertex) = (source.corners(), source.mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0));
        let groups = source.mesh.attrs.get_i32(AttrDomain::Face, semantic::FACE_SET);
        let (right, bottom) = (left + SIDE as i32 - 1, top + SIDE as i32 - 1);
        let mut patch = Self::default();
        for &tri in tris {
            let Some(placed) = source.place(corners, by_vertex, tri as usize) else { continue };
            let [a, b, c] = placed.vertices;
            let read = |[x, y, z]: [&Vec<f32>; 3]| [a, b, c].map(|v| [x[v], y[v], z[v]]);
            let positions = read([&geom.px, &geom.py, &geom.pz]);
            let normals = read([&geom.nx, &geom.ny, &geom.nz]);
            // From the third vertex to the first two.
            let sides = |[a, b, c]: [[f32; 3]; 3]| (std::array::from_fn(|k| [a[k] - c[k], b[k] - c[k]]), c);
            let (position, position_at): ([[f32; 2]; 3], _) = sides(positions);
            let (normal, normal_at): ([[f32; 2]; 3], _) = sides(normals);
            let step = |along: [f32; 2]| (0..3).map(|k| (along[0] * position[k][0] + along[1] * position[k][1]).powi(2)).sum::<f32>();
            let reach = step(placed.dx).max(step(placed.dy)).sqrt();
            // Two triangles can both hold a texel on the edge between them, a little further along it.
            let same = 1e-3 * position.iter().map(|side| side[0].abs() + side[1].abs()).sum::<f32>();
            let own = triangle_normal(geom, a, b, c);
            let mut face = None;
            let [x0, y0, x1, y1] = placed.texels;
            for y in y0.max(top)..=y1.min(bottom) {
                for x in x0.max(left)..=x1.min(right) {
                    let [l0, l1] = placed.weights(x, y);
                    if !(l0 >= -1e-4 && l1 >= -1e-4 && 1.0 - l0 - l1 >= -1e-4) {
                        continue;
                    }
                    let (tx, ty) = ((x - left) as usize, (y - top) as usize);
                    let at = ty * SIDE + tx;
                    let point: [f32; 3] = std::array::from_fn(|k| position_at[k] + position[k][0] * l0 + position[k][1] * l1);
                    let mut layer = 0;
                    let known = loop {
                        let Some(sheet) = patch.sheets.get(layer).filter(|sheet| sheet.covers(tx, ty)) else { break false };
                        let other = patch.faces[sheet.face[at] as usize].normal;
                        let facing = (0..3).map(|k| own[k] * other[k]).sum::<f32>();
                        if facing > -0.5 && (0..3).all(|k| (sheet.position[k][at] - point[k]).abs() <= same) {
                            break true;
                        }
                        layer += 1;
                    };
                    if known || layer >= MAX_SHEETS {
                        continue;
                    }
                    if layer == patch.sheets.len() {
                        patch.sheets.push(Sheet::new());
                    }
                    let face = *face.get_or_insert_with(|| {
                        let polygon = geom.tri_to_face.get(tri as usize).copied().unwrap_or(tri) as usize;
                        patch.faces.push(Face { normal: own, group: groups.and_then(|groups| groups.get(polygon).copied()).unwrap_or(0) });
                        patch.faces.len() - 1
                    });
                    let sheet = &mut patch.sheets[layer];
                    for k in 0..3 {
                        sheet.position[k][at] = point[k];
                        sheet.normal[k][at] = normal_at[k] + normal[k][0] * l0 + normal[k][1] * l1;
                    }
                    sheet.reach[at] = reach;
                    sheet.face[at] = face as u16;
                    sheet.rows[ty] |= 1 << tx;
                    sheet.blocks[ty / LANES * BLOCKS + tx / LANES].add(point);
                }
            }
        }
        patch
    }
}

/// The dabs of one brush step.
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

/// Texels that a step paints, all in one tile.
pub(crate) struct Hits<'a> {
    pub weight: &'a [f32; TEXELS],
    /// The symmetry copy that painted a texel last.
    pub copy: &'a [u8; TEXELS],
    pub rows: &'a [u64; SIDE],
    sheet: &'a Sheet,
}

impl Hits<'_> {
    pub fn position(&self, texel: usize) -> [f32; 3] {
        std::array::from_fn(|k| self.sheet.position[k][texel])
    }

    pub fn normal(&self, texel: usize) -> [f32; 3] {
        std::array::from_fn(|k| self.sheet.normal[k][texel])
    }

    /// Calls `visit` with each texel's place in the tile and its weight.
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
struct Work {
    weight: [f32; TEXELS],
    copy: [u8; TEXELS],
    /// Strength of the brush on each face, which is zero outside the painted face group.
    strength: Vec<f32>,
    /// How much each face looks at the brush, for each copy of it.
    toward: Vec<f32>,
}

type Lanes = [f32; LANES];

impl Dabs<'_> {
    fn reaches(&self, bounds: &Bounds) -> bool {
        let radius_sq = self.radius * self.radius;
        self.copies.iter().flatten().any(|&center| bounds.near(center, radius_sq))
    }

    /// Works out what is the same for all texels of a face.
    fn look_at(&self, patch: &Patch, work: &mut Work) {
        let painted = |face: &Face| self.face_group.is_none_or(|group| face.group == group);
        work.strength.clear();
        work.strength.extend(patch.faces.iter().map(|face| if painted(face) { self.strength } else { 0.0 }));
        work.toward.clear();
        for front in self.fronts {
            let front = front.unwrap_or_default();
            work.toward.extend(patch.faces.iter().map(|face| (0..3).map(|k| face.normal[k] * front[k]).sum::<f32>()));
        }
    }

    /// Works out the weights within a block and returns the texels of each of its rows that are painted.
    #[inline(always)]
    fn block(&self, patch: &Patch, sheet: &Sheet, at: usize, falloff: impl Fn(f32) -> f32, work: &mut Work) -> [u8; LANES] {
        let radius_sq = self.radius * self.radius;
        let inverse = 1.0 / self.radius;
        let start = at / BLOCKS * LANES * SIDE + at % BLOCKS * LANES;
        let lanes = |plane: &[f32; TEXELS], row: usize| -> Lanes { std::array::from_fn(|k| plane[start + row * SIDE + k]) };
        let mut remaining = [[1.0f32; LANES]; LANES];
        let mut copies = [[0u8; LANES]; LANES];
        let mut edges: Option<([Lanes; LANES], [Lanes; LANES])> = None;
        for (copy, centers) in self.copies.iter().enumerate() {
            let mut facing: Option<[Lanes; LANES]> = None;
            for &center in centers {
                if !sheet.blocks[at].near(center, radius_sq) {
                    continue;
                }
                // Keep the soft edge at least a texel wide.
                let (hard, soft) = edges.get_or_insert_with(|| {
                    let hard = std::array::from_fn(|row| {
                        lanes(&sheet.reach, row).map(|reach| self.hardness.min((1.0 - reach * 1.25 * inverse).clamp(0.0, 0.995)))
                    });
                    (hard, hard.map(|row: Lanes| row.map(|hard| 1.0 / (1.0 - hard))))
                });
                let facing = facing.get_or_insert_with(|| {
                    std::array::from_fn(|row| {
                        let faces: [usize; LANES] = std::array::from_fn(|l| usize::from(sheet.face[start + row * SIDE + l]));
                        let strength: Lanes = faces.map(|face| work.strength[face]);
                        let Some(front) = self.fronts[copy] else { return strength };
                        let own: Lanes = faces.map(|face| work.toward[copy * patch.faces.len() + face]);
                        let normal: [Lanes; 3] = std::array::from_fn(|k| lanes(&sheet.normal[k], row));
                        std::array::from_fn(|l| {
                            let toward = (normal[0][l] * front[0] + normal[1][l] * front[1] + normal[2][l] * front[2]).max(own[l]);
                            strength[l] * ((toward - self.front_min) * (1.0 / 0.15)).clamp(0.0, 1.0)
                        })
                    })
                });
                for row in 0..LANES {
                    let offset: [Lanes; 3] = std::array::from_fn(|k| lanes(&sheet.position[k], row).map(|p| p - center[k]));
                    let mut weight: Lanes = std::array::from_fn(|l| {
                        let distance_sq = offset[0][l] * offset[0][l] + offset[1][l] * offset[1][l] + offset[2][l] * offset[2][l];
                        let distance = ((distance_sq.sqrt() * inverse - hard[row][l]) * soft[row][l]).clamp(0.0, 1.0);
                        let weight = falloff(distance) * facing[row][l];
                        if distance_sq < radius_sq { weight } else { 0.0 }
                    });
                    if let Some(stamp) = self.stamp {
                        let (sin, cos) = self.angle.sin_cos();
                        let frame = &self.frames[copy];
                        for (l, weight) in weight.iter_mut().enumerate().filter(|(_, weight)| **weight > 1e-6) {
                            let along = |axis: [f32; 3]| (0..3).map(|k| offset[k][l] * axis[k]).sum::<f32>() * 0.5 * inverse;
                            let (x, y) = (along(frame.tangent), along(frame.bitangent));
                            *weight *= stamp.sample(x * cos - y * sin + 0.5, x * sin + y * cos + 0.5).clamp(0.0, 1.0);
                        }
                    }
                    for l in 0..LANES {
                        let adds = weight[l] > 1e-6 && remaining[row][l] > 1e-4;
                        copies[row][l] = if adds { copy as u8 } else { copies[row][l] };
                        remaining[row][l] *= 1.0 - (weight[l] * self.flow).clamp(0.0, 1.0);
                    }
                }
            }
        }
        if edges.is_none() {
            return [0; LANES];
        }
        std::array::from_fn(|row| {
            let mut painted = 0;
            for l in 0..LANES {
                let texel = start + row * SIDE + l;
                let weight = 1.0 - remaining[row][l];
                work.weight[texel] = weight;
                work.copy[texel] = copies[row][l];
                painted |= u8::from(weight > 1e-6) << l;
            }
            painted
        })
    }

    /// Texels of each row that the step paints. Their weights go to `work`.
    fn cover(&self, patch: &Patch, sheet: &Sheet, falloff: impl Fn(f32) -> f32 + Copy, work: &mut Work) -> [u64; SIDE] {
        let mut rows = [0u64; SIDE];
        for at in 0..BLOCKS * BLOCKS {
            if self.reaches(&sheet.blocks[at]) {
                let (top, left) = (at / BLOCKS * LANES, at % BLOCKS * LANES);
                for (row, painted) in self.block(patch, sheet, at, falloff, work).into_iter().enumerate() {
                    rows[top + row] |= u64::from(painted) << left & sheet.rows[top + row];
                }
            }
        }
        rows
    }

    fn cover_with_falloff(&self, patch: &Patch, sheet: &Sheet, work: &mut Work) -> [u64; SIDE] {
        // One loop for each curve, so that none decides on it texel by texel. They get 0 at the center and 1 at the edge.
        match self.falloff {
            FalloffCurve::Smooth => self.cover(patch, sheet, |d| (1.0 - d) * (1.0 - d) * (3.0 - 2.0 * (1.0 - d)), work),
            FalloffCurve::Sphere => self.cover(patch, sheet, |d| (1.0 - d * d).max(0.0).sqrt(), work),
            FalloffCurve::Root => self.cover(patch, sheet, |d| (1.0 - d).sqrt(), work),
            FalloffCurve::Sharp => self.cover(patch, sheet, |d| (1.0 - d) * (1.0 - d), work),
            FalloffCurve::Linear => self.cover(patch, sheet, |d| 1.0 - d, work),
            FalloffCurve::Constant => self.cover(patch, sheet, |_| 1.0, work),
        }
    }
}

/// The triangles of each tile of a texture, and the tiles drawn so far.
#[derive(Debug)]
pub(crate) struct SurfaceMap {
    key: Option<Key>,
    /// Where each tile's triangles start in `tris`.
    starts: Vec<u32>,
    tris: Vec<u32>,
    bounds: Vec<Bounds>,
    patches: Vec<Option<Box<Patch>>>,
    /// The step that last used a patch.
    used: Vec<u32>,
    step: u32,
    held: usize,
    budget: usize,
}

impl Default for SurfaceMap {
    fn default() -> Self {
        Self {
            key: None,
            starts: Vec::new(),
            tris: Vec::new(),
            bounds: Vec::new(),
            patches: Vec::new(),
            used: Vec::new(),
            step: 0,
            held: 0,
            budget: BUDGET,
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

    /// Forgets what no longer fits `source`.
    fn sync(&mut self, source: &UvMesh) {
        let key = Key::of(source);
        if self.key == Some(key) {
            return;
        }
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
                for ty in y0 >> DIRTY_TILE_SHIFT..=y1 >> DIRTY_TILE_SHIFT {
                    for tx in x0 >> DIRTY_TILE_SHIFT..=x1 >> DIRTY_TILE_SHIFT {
                        let mut bounds = whole;
                        if (x1 - x0).max(y1 - y0) >= DIRTY_TILE_SIZE as i32 {
                            // The part of a large triangle's plane that lies in the tile.
                            let mut within = Bounds::EMPTY;
                            let (left, top) = (tx << DIRTY_TILE_SHIFT, ty << DIRTY_TILE_SHIFT);
                            for (x, y) in [(left, top), (left + 63, top), (left, top + 63), (left + 63, top + 63)] {
                                let [l0, l1] = placed.weights(x, y);
                                let [a, b, c] = points;
                                within.add(std::array::from_fn(|k| c[k] + (a[k] - c[k]) * l0 + (b[k] - c[k]) * l1));
                            }
                            for k in 0..3 {
                                let slack = 1e-3 * (whole.max[k] - whole.min[k]);
                                bounds.min[k] = whole.min[k].max(within.min[k] - slack);
                                bounds.max[k] = whole.max[k].min(within.max[k] + slack);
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
        self.tris = vec![0; starts[tiles] as usize];
        self.bounds = vec![Bounds::EMPTY; tiles];
        for (tile, tri, bounds) in entries() {
            let slot = &mut next[*tile as usize];
            self.tris[*slot as usize] = *tri;
            *slot += 1;
            self.bounds[*tile as usize].join(bounds);
        }
        self.starts = starts;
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
        let tiles: Vec<usize> = (0..self.bounds.len()).filter(|&tile| dabs.reaches(&self.bounds[tile])).collect();
        let mut missing = 0;
        for &tile in &tiles {
            self.used[tile] = self.step;
            missing += usize::from(self.patches[tile].is_none());
        }
        self.make_room(missing * size_of::<Sheet>());
        let columns = source.size.0.div_ceil(DIRTY_TILE_SIZE) as usize;
        let (starts, tris) = (&self.starts, &self.tris);
        let (held, budget) = (AtomicUsize::new(self.held), self.budget);
        let patches = self.patches.as_mut_ptr() as usize;
        let painted = Mutex::new(Vec::with_capacity(tiles.len()));
        parallel_for(tiles.len(), 1, |from, to| {
            let mut work = Box::new(Work { weight: [0.0; TEXELS], copy: [0; TEXELS], strength: Vec::new(), toward: Vec::new() });
            for &tile in &tiles[from..to] {
                // SAFETY: a tile is in `tiles` once, and `self.patches` stays as it is until the loop ends.
                let kept = unsafe { &mut *(patches as *mut Option<Box<Patch>>).add(tile) };
                let mut passing = None;
                let patch = match kept {
                    Some(patch) => &**patch,
                    None => {
                        let corner = [(tile % columns * SIDE) as i32, (tile / columns * SIDE) as i32];
                        let patch = Box::new(Patch::draw(source, &tris[starts[tile] as usize..starts[tile + 1] as usize], corner));
                        let bytes = patch.bytes();
                        if held.fetch_add(bytes, Ordering::Relaxed) + bytes <= budget {
                            &**kept.insert(patch)
                        } else {
                            held.fetch_sub(bytes, Ordering::Relaxed);
                            &**passing.insert(patch)
                        }
                    }
                };
                dabs.look_at(patch, &mut work);
                let mut done = [0u64; SIDE];
                for sheet in &patch.sheets {
                    let mut rows = dabs.cover_with_falloff(patch, sheet, &mut work);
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
                    painted.lock().unwrap().push(Painted { tile: tile as u32, texels, bounds });
                }
            }
        });
        self.held = held.into_inner();
        let mut painted = painted.into_inner().unwrap();
        painted.sort_unstable_by_key(|tile| tile.tile);
        painted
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
}
