//! General Procedural Geometry Nodes DAG VM (`geo_nodes.rs`).
//!
//! Zero-dependency Blender Geometry Nodes-compatible procedural evaluation engine:
//! - **First-class Geometry Types**: `Mesh`, `PointCloud` (positions, normals, rotations, scales),
//!   and `Curve` (polylines / cyclic loops).
//! - **22 Procedural Nodes**:
//!   - Primitives: `ExternalMesh`, `PrimitiveCube`, `PrimitiveGrid`, `PrimitiveIcosphere`,
//!     `PrimitiveTorus`, `CurveLine`, `CurveCircle`, `CurveHelix`.
//!   - Mesh Ops: `Transform`, `SetPositionOffset`, `SetPositionNoise` (3D fBm along normal or XYZ),
//!     `JoinGeometry`, `Boolean` (`Union`/`Difference`/`Intersect`/`Slice`), `SubdivideMesh`,
//!     `ExtrudeMesh`, `VoxelRemesh`, `MergeByDistance`, `SetShadeSmooth`, `DeleteGeometryByAxis`,
//!     `CurveToMesh` (parallel-transport Rotation-Minimizing Frame sweep!).
//!   - Scatter & Instancing: `DistributePointsOnFaces` (triangle-area CDF + spatial-hash Poisson-disk
//!     minimum-distance filtering) & `InstanceOnPoints` (normal alignment + randomized scale/yaw +
//!     full `RealizeInstances` mesh merging!).
//! - **Cycle-Safe DAG Execution & Incremental Generation Caching**: detects cycles cleanly without
//!   panicking and caches upstream node outputs across downstream parameter edits.

use crate::det_hash::DetHashMap;
use std::f32::consts::TAU;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::boolean::{BooleanOp, mesh_boolean};
use crate::curves::{BezierSpline3D, MetaballField, NurbsSurface3D};
use crate::data_transfer::{DataTransferFlags, dual_mesh, transfer_mesh_data};
use crate::edit_b5::TriangulateMethod;
use crate::geometry::GeometryStore;
use crate::menu_ops::shade_faces;
use crate::primitives;
use crate::rigging::{quat_from_axis_angle, quat_from_two_vectors, quat_mul, quat_norm, quat_rotate};
use crate::scene::Mesh;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GeoNodeId(pub u32);

#[derive(Debug, Clone, Default)]
pub struct PointCloud {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub rotations: Vec<[f32; 4]>,
    pub scales: Vec<[f32; 3]>,
}

#[derive(Debug, Clone)]
pub enum GeoValue {
    Mesh(Mesh),
    Points(PointCloud),
    Curve { points: Vec<[f32; 3]>, cyclic: bool },
}

impl GeoValue {
    pub fn into_mesh(self) -> Mesh {
        match self {
            GeoValue::Mesh(m) => m,
            GeoValue::Points(_) | GeoValue::Curve { .. } => {
                Mesh::from_parts("Empty", GeometryStore::with_capacity(0, 0), None)
            }
        }
    }

    fn clone_mesh(&self) -> Mesh {
        match self {
            GeoValue::Mesh(m) => m.bare_copy(),
            GeoValue::Points(_) | GeoValue::Curve { .. } => {
                Mesh::from_parts("Empty", GeometryStore::with_capacity(0, 0), None)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum GeoNodeOp {
    ExternalMesh(Mesh),
    PrimitiveCube { size: f32 },
    PrimitiveGrid { width: f32, depth: f32, cols: u32, rows: u32 },
    PrimitiveIcosphere { radius: f32, subdivisions: u32 },
    PrimitiveTorus { major_radius: f32, minor_radius: f32, major_segs: u32, minor_segs: u32 },
    PrimitiveUvSphere { radius: f32, segments: u32, rings: u32 },
    PrimitiveCylinder { radius: f32, depth: f32, vertices: u32, cap_ends: bool },
    PrimitiveCone { radius_bottom: f32, radius_top: f32, depth: f32, vertices: u32, cap_ends: bool },
    PrimitiveCapsule { radius: f32, height: f32, segments: u32, hemi_rings: u32 },
    CurveLine { start: [f32; 3], end: [f32; 3], count: u32 },
    CurveCircle { radius: f32, resolution: u32 },
    CurveHelix { radius: f32, height: f32, turns: f32, resolution: u32 },
    CurveBezier { spline: BezierSpline3D, samples_per_segment: u32 },
    NurbsSurface { surface: NurbsSurface3D, res_u: u32, res_v: u32 },
    MetaballMesh { field: MetaballField, voxel_size: f32 },
    DualMesh { input: GeoNodeId },
    TransferData { source: GeoNodeId, target: GeoNodeId, flags: u32, max_distance: Option<f32> },
    ConvexHull { input: GeoNodeId },
    Triangulate { input: GeoNodeId },
    Solidify { input: GeoNodeId, thickness: f32, offset: f32 },
    FlipFaces { input: GeoNodeId },
    MeshToPoints { input: GeoNodeId },
    CurveToMesh {
        curve: GeoNodeId,
        profile_radius: f32,
        profile_sides: u32,
        fill_caps: bool,
    },
    Transform {
        input: GeoNodeId,
        translate: [f32; 3],
        rotate_euler: [f32; 3],
        scale: [f32; 3],
    },
    SetPositionOffset {
        input: GeoNodeId,
        offset: [f32; 3],
    },
    SetPositionNoise {
        input: GeoNodeId,
        scale: f32,
        amplitude: f32,
        octaves: u32,
        seed: u32,
        along_normal: bool,
    },
    JoinGeometry(Vec<GeoNodeId>),
    Boolean {
        a: GeoNodeId,
        b: GeoNodeId,
        op: BooleanOp,
    },
    SubdivideMesh {
        input: GeoNodeId,
        levels: u32,
    },
    ExtrudeMesh {
        input: GeoNodeId,
        offset: f32,
    },
    VoxelRemesh {
        input: GeoNodeId,
        voxel_size: f32,
        smooth_iters: u32,
        /// Goes on showing the texture of the input, see [`crate::dynamesh::DynaMeshParams::follow_uvs`].
        follow_uvs: bool,
    },
    MergeByDistance {
        input: GeoNodeId,
        threshold: f32,
    },
    SetShadeSmooth {
        input: GeoNodeId,
        smooth: bool,
    },
    DeleteGeometryByAxis {
        input: GeoNodeId,
        axis: u8,
        min: f32,
        max: f32,
        invert: bool,
    },
    DistributePointsOnFaces {
        input: GeoNodeId,
        count: u32,
        min_distance: f32,
        seed: u32,
    },
    InstanceOnPoints {
        points: GeoNodeId,
        instance: GeoNodeId,
        align_to_normal: bool,
        scale_min: f32,
        scale_max: f32,
        random_yaw: bool,
        seed: u32,
    },
}

impl GeoNodeOp {
    fn dependencies(&self) -> Vec<GeoNodeId> {
        match self {
            GeoNodeOp::ExternalMesh(_)
            | GeoNodeOp::PrimitiveCube { .. }
            | GeoNodeOp::PrimitiveGrid { .. }
            | GeoNodeOp::PrimitiveIcosphere { .. }
            | GeoNodeOp::PrimitiveTorus { .. }
            | GeoNodeOp::PrimitiveUvSphere { .. }
            | GeoNodeOp::PrimitiveCylinder { .. }
            | GeoNodeOp::PrimitiveCone { .. }
            | GeoNodeOp::PrimitiveCapsule { .. }
            | GeoNodeOp::CurveLine { .. }
            | GeoNodeOp::CurveCircle { .. }
            | GeoNodeOp::CurveHelix { .. }
            | GeoNodeOp::CurveBezier { .. }
            | GeoNodeOp::NurbsSurface { .. }
            | GeoNodeOp::MetaballMesh { .. } => Vec::new(),
            GeoNodeOp::CurveToMesh { curve, .. } => vec![*curve],
            GeoNodeOp::DualMesh { input }
            | GeoNodeOp::ConvexHull { input }
            | GeoNodeOp::Triangulate { input }
            | GeoNodeOp::Solidify { input, .. }
            | GeoNodeOp::FlipFaces { input }
            | GeoNodeOp::MeshToPoints { input }
            | GeoNodeOp::Transform { input, .. }
            | GeoNodeOp::SetPositionOffset { input, .. }
            | GeoNodeOp::SetPositionNoise { input, .. }
            | GeoNodeOp::SubdivideMesh { input, .. }
            | GeoNodeOp::ExtrudeMesh { input, .. }
            | GeoNodeOp::VoxelRemesh { input, .. }
            | GeoNodeOp::MergeByDistance { input, .. }
            | GeoNodeOp::SetShadeSmooth { input, .. }
            | GeoNodeOp::DeleteGeometryByAxis { input, .. }
            | GeoNodeOp::DistributePointsOnFaces { input, .. } => vec![*input],
            GeoNodeOp::JoinGeometry(ids) => ids.clone(),
            GeoNodeOp::Boolean { a, b, .. } => vec![*a, *b],
            GeoNodeOp::TransferData { source, target, .. } => vec![*source, *target],
            GeoNodeOp::InstanceOnPoints { points, instance, .. } => vec![*points, *instance],
        }
    }
}

struct GeoNodeEntry {
    op: GeoNodeOp,
    version: u64,
}

struct CachedNode {
    sig: u64,
    value: GeoValue,
}

#[derive(Default)]
pub struct GeoNodeGraph {
    nodes: Vec<GeoNodeEntry>,
    output: Option<GeoNodeId>,
    version_counter: u64,
    cache: DetHashMap<u32, CachedNode>,
}

impl GeoNodeGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, op: GeoNodeOp) -> GeoNodeId {
        self.version_counter += 1;
        let id = GeoNodeId(self.nodes.len() as u32);
        self.nodes.push(GeoNodeEntry { op, version: self.version_counter });
        id
    }

    pub fn set_node(&mut self, id: GeoNodeId, op: GeoNodeOp) -> bool {
        let idx = id.0 as usize;
        if idx >= self.nodes.len() {
            return false;
        }
        self.version_counter += 1;
        self.nodes[idx].op = op;
        self.nodes[idx].version = self.version_counter;
        self.cache.remove(&id.0);
        true
    }

    pub fn set_output(&mut self, id: GeoNodeId) {
        self.output = Some(id);
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Evaluates the configured output node as a `Mesh` (detecting cycles & missing nodes safely).
    pub fn evaluate_output(&mut self) -> Result<Mesh, String> {
        let out_id = self.output.ok_or_else(|| "GeoNodeGraph has no output node set".to_string())?;
        let val = self.evaluate_node(out_id)?;
        Ok(val.into_mesh())
    }

    /// Evaluates any node ID, using cycle-safe topological sort and per-node signature caching.
    pub fn evaluate_node(&mut self, target: GeoNodeId) -> Result<GeoValue, String> {
        if (target.0 as usize) >= self.nodes.len() {
            return Err(format!("GeoNodeId {} out of bounds", target.0));
        }
        let mut state = vec![0u8; self.nodes.len()]; // 0=unvisited, 1=visiting, 2=done
        let mut order = Vec::new();
        self.topo_dfs(target, &mut state, &mut order)?;

        let mut sigs: DetHashMap<u32, u64> = DetHashMap::with_capacity_and_hasher(order.len(), Default::default());
        for &id in &order {
            let entry = &self.nodes[id.0 as usize];
            let mut h = entry.version.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for dep in entry.op.dependencies() {
                let ds = sigs.get(&dep.0).copied().unwrap_or(0);
                h ^= ds.wrapping_add(0x517c_c1b7_2722_0a95).wrapping_add(h << 6).wrapping_add(h >> 2);
            }
            sigs.insert(id.0, h);

            if let Some(cached) = self.cache.get(&id.0) {
                if cached.sig == h {
                    continue;
                }
            }
            let val = self.exec_node(id)?;
            self.cache.insert(id.0, CachedNode { sig: h, value: val });
        }

        self.cache
            .get(&target.0)
            .map(|c| match &c.value {
                GeoValue::Mesh(m) => GeoValue::Mesh(m.bare_copy()),
                other => other.clone(),
            })
            .ok_or_else(|| "Internal GeoNodeGraph cache miss".to_string())
    }

    fn topo_dfs(&self, id: GeoNodeId, state: &mut [u8], order: &mut Vec<GeoNodeId>) -> Result<(), String> {
        let idx = id.0 as usize;
        if idx >= self.nodes.len() {
            return Err(format!("GeoNodeId {} out of bounds", id.0));
        }
        match state[idx] {
            1 => return Err(format!("Cycle detected in GeoNodeGraph at node {}", id.0)),
            2 => return Ok(()),
            _ => {}
        }
        state[idx] = 1;
        for dep in self.nodes[idx].op.dependencies() {
            self.topo_dfs(dep, state, order)?;
        }
        state[idx] = 2;
        order.push(id);
        Ok(())
    }

    fn get_cached(&self, id: GeoNodeId) -> Result<&GeoValue, String> {
        self.cache
            .get(&id.0)
            .map(|c| &c.value)
            .ok_or_else(|| format!("Missing evaluated input node {}", id.0))
    }

    fn cached_mesh_or_empty<'a>(&'a self, id: GeoNodeId, fallback: &'a mut Option<Mesh>) -> Result<&'a Mesh, String> {
        match self.get_cached(id)? {
            GeoValue::Mesh(m) => Ok(m),
            _ => Ok(fallback.get_or_insert_with(|| Mesh::from_parts("Empty", GeometryStore::with_capacity(0, 0), None))),
        }
    }

    fn exec_node(&self, id: GeoNodeId) -> Result<GeoValue, String> {
        match &self.nodes[id.0 as usize].op {
            GeoNodeOp::ExternalMesh(m) => Ok(GeoValue::Mesh(m.bare_copy())),
            GeoNodeOp::PrimitiveCube { size } => Ok(GeoValue::Mesh(primitives::make_cube(size.max(1e-4)))),
            GeoNodeOp::PrimitiveGrid { width, depth, cols, rows } => Ok(GeoValue::Mesh(
                primitives::make_grid(width.max(1e-4), depth.max(1e-4), (*cols).clamp(1, 256), (*rows).clamp(1, 256)),
            )),
            GeoNodeOp::PrimitiveIcosphere { radius, subdivisions } => Ok(GeoValue::Mesh(
                primitives::make_icosphere(radius.max(1e-4), (*subdivisions).min(5)),
            )),
            GeoNodeOp::PrimitiveTorus { major_radius, minor_radius, major_segs, minor_segs } => Ok(
                GeoValue::Mesh(primitives::make_torus(
                    major_radius.max(1e-4),
                    minor_radius.max(1e-4),
                    (*major_segs).clamp(3, 128),
                    (*minor_segs).clamp(3, 128),
                )),
            ),
            GeoNodeOp::PrimitiveUvSphere { radius, segments, rings } => Ok(GeoValue::Mesh(
                primitives::make_uv_sphere(radius.max(1e-4), *segments, *rings),
            )),
            GeoNodeOp::PrimitiveCylinder { radius, depth, vertices, cap_ends } => Ok(GeoValue::Mesh(
                primitives::make_cylinder(radius.max(1e-4), depth.max(1e-4), *vertices, *cap_ends),
            )),
            GeoNodeOp::PrimitiveCone { radius_bottom, radius_top, depth, vertices, cap_ends } => Ok(GeoValue::Mesh(
                primitives::make_cone(*radius_bottom, *radius_top, depth.max(1e-4), *vertices, *cap_ends),
            )),
            GeoNodeOp::PrimitiveCapsule { radius, height, segments, hemi_rings } => Ok(GeoValue::Mesh(
                primitives::make_capsule(radius.max(1e-4), height.max(0.0), *segments, *hemi_rings),
            )),
            GeoNodeOp::CurveBezier { spline, samples_per_segment } => {
                let pts = spline.sample(*samples_per_segment).into_iter().map(|s| s.pos).collect();
                Ok(GeoValue::Curve { points: pts, cyclic: spline.cyclic })
            }
            GeoNodeOp::NurbsSurface { surface, res_u, res_v } => {
                Ok(GeoValue::Mesh(surface.to_mesh(*res_u, *res_v)))
            }
            GeoNodeOp::MetaballMesh { field, voxel_size } => {
                Ok(GeoValue::Mesh(field.to_mesh(*voxel_size)))
            }
            GeoNodeOp::DualMesh { input } => {
                let mut empty = None;
                let src = self.cached_mesh_or_empty(*input, &mut empty)?;
                Ok(GeoValue::Mesh(dual_mesh(src)))
            }
            GeoNodeOp::TransferData { source, target, flags, max_distance } => {
                let mut empty = None;
                let src = self.cached_mesh_or_empty(*source, &mut empty)?;
                let mut dst = self.get_cached(*target)?.clone_mesh();
                transfer_mesh_data(src, &mut dst, DataTransferFlags(*flags), *max_distance);
                Ok(GeoValue::Mesh(dst))
            }
            GeoNodeOp::ConvexHull { input } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let _ = out.convex_hull();
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::Triangulate { input } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let _ = out.triangulate_faces(TriangulateMethod::Beauty);
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::Solidify { input, thickness, offset } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let _ = out.solidify(*thickness, *offset);
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::FlipFaces { input } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let _ = out.flip_normals();
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::MeshToPoints { input } => {
                let mut empty = None;
                let src = self.cached_mesh_or_empty(*input, &mut empty)?;
                let vc = src.geom.vertex_count();
                let mut pc = PointCloud::default();
                if vc >= 8192 {
                    pc.positions = Vec::with_capacity(vc);
                    pc.normals = Vec::with_capacity(vc);
                    pc.rotations = Vec::with_capacity(vc);
                    // SAFETY: `[f32; 3]` and `[f32; 4]` are `Copy`; every slot `0..vc` is written below.
                    unsafe {
                        pc.positions.set_len(vc);
                        pc.normals.set_len(vc);
                        pc.rotations.set_len(vc);
                    }
                    pc.scales = vec![[1.0; 3]; vc];
                    let pos_p = pc.positions.as_mut_ptr() as usize;
                    let nrm_p = pc.normals.as_mut_ptr() as usize;
                    let rot_p = pc.rotations.as_mut_ptr() as usize;
                    let g = &src.geom;
                    crate::pool::parallel_for(vc, 4096, |start, end| unsafe {
                        let pos = pos_p as *mut [f32; 3];
                        let nrm = nrm_p as *mut [f32; 3];
                        let rot = rot_p as *mut [f32; 4];
                        for i in start..end {
                            let n = norm3([g.nx[i], g.ny[i], g.nz[i]]);
                            *pos.add(i) = [g.px[i], g.py[i], g.pz[i]];
                            *nrm.add(i) = n;
                            *rot.add(i) = quat_from_two_vectors([0.0, 1.0, 0.0], n);
                        }
                    });
                } else {
                    pc.positions.reserve(vc);
                    pc.normals.reserve(vc);
                    pc.rotations.reserve(vc);
                    pc.scales.reserve(vc);
                    for i in 0..vc {
                        let n = norm3([src.geom.nx[i], src.geom.ny[i], src.geom.nz[i]]);
                        pc.positions.push([src.geom.px[i], src.geom.py[i], src.geom.pz[i]]);
                        pc.normals.push(n);
                        pc.rotations.push(quat_from_two_vectors([0.0, 1.0, 0.0], n));
                        pc.scales.push([1.0; 3]);
                    }
                }
                Ok(GeoValue::Points(pc))
            }
            GeoNodeOp::CurveLine { start, end, count } => {
                let n = (*count).clamp(2, 1024) as usize;
                let inv_nm1 = 1.0 / (n - 1) as f32;
                let dx = end[0] - start[0];
                let dy = end[1] - start[1];
                let dz = end[2] - start[2];
                let mut pts = Vec::with_capacity(n);
                for i in 0..n {
                    let t = i as f32 * inv_nm1;
                    pts.push([start[0] + dx * t, start[1] + dy * t, start[2] + dz * t]);
                }
                Ok(GeoValue::Curve { points: pts, cyclic: false })
            }
            GeoNodeOp::CurveCircle { radius, resolution } => {
                let n = (*resolution).clamp(3, 1024) as usize;
                let r = radius.max(1e-4);
                let step = TAU / n as f32;
                let mut pts = Vec::with_capacity(n);
                for i in 0..n {
                    let (s, c) = (i as f32 * step).sin_cos();
                    pts.push([c * r, 0.0, s * r]);
                }
                Ok(GeoValue::Curve { points: pts, cyclic: true })
            }
            GeoNodeOp::CurveHelix { radius, height, turns, resolution } => {
                let n = (*resolution).clamp(4, 2048) as usize;
                let r = radius.max(1e-4);
                let inv_nm1 = 1.0 / (n - 1) as f32;
                let ang_scale = (*turns) * TAU;
                let mut pts = Vec::with_capacity(n);
                for i in 0..n {
                    let t = i as f32 * inv_nm1;
                    let (s, c) = (t * ang_scale).sin_cos();
                    pts.push([c * r, t * (*height), s * r]);
                }
                Ok(GeoValue::Curve { points: pts, cyclic: false })
            }
            GeoNodeOp::CurveToMesh { curve, profile_radius, profile_sides, fill_caps } => {
                let GeoValue::Curve { points, cyclic } = self.get_cached(*curve)? else {
                    return Err("CurveToMesh expects a Curve input".to_string());
                };
                Ok(GeoValue::Mesh(sweep_curve_to_mesh(
                    points,
                    *cyclic,
                    profile_radius.max(1e-4),
                    (*profile_sides).clamp(3, 64) as usize,
                    *fill_caps,
                )))
            }
            GeoNodeOp::Transform { input, translate, rotate_euler, scale } => {
                let q = euler_xyz_to_quat(*rotate_euler);
                let r = quat_to_mat3(q);
                let rs = [
                    [r[0][0] * scale[0], r[0][1] * scale[1], r[0][2] * scale[2]],
                    [r[1][0] * scale[0], r[1][1] * scale[1], r[1][2] * scale[2]],
                    [r[2][0] * scale[0], r[2][1] * scale[1], r[2][2] * scale[2]],
                ];
                let tx = translate[0];
                let ty = translate[1];
                let tz = translate[2];
                match self.get_cached(*input)? {
                    GeoValue::Mesh(m) => {
                        let mut out = m.bare_copy();
                        let vc = out.geom.vertex_count();
                        let px_p = out.geom.px.as_mut_ptr() as usize;
                        let py_p = out.geom.py.as_mut_ptr() as usize;
                        let pz_p = out.geom.pz.as_mut_ptr() as usize;
                        crate::pool::parallel_for(vc, 4096, |start, end| unsafe {
                            let px = px_p as *mut f32;
                            let py = py_p as *mut f32;
                            let pz = pz_p as *mut f32;
                            for i in start..end {
                                let x = *px.add(i);
                                let y = *py.add(i);
                                let z = *pz.add(i);
                                *px.add(i) = rs[0][0] * x + rs[0][1] * y + rs[0][2] * z + tx;
                                *py.add(i) = rs[1][0] * x + rs[1][1] * y + rs[1][2] * z + ty;
                                *pz.add(i) = rs[2][0] * x + rs[2][1] * y + rs[2][2] * z + tz;
                            }
                        });
                        out.geom.recompute_normals_full();
                        out.geom.recompute_aabb();
                        Ok(GeoValue::Mesh(out))
                    }
                    GeoValue::Points(pc) => {
                        let mut out = pc.clone();
                        let n_pts = out.positions.len();
                        let pos_p = out.positions.as_mut_ptr() as usize;
                        let nrm_p = out.normals.as_mut_ptr() as usize;
                        let rot_p = out.rotations.as_mut_ptr() as usize;
                        let scl_p = out.scales.as_mut_ptr() as usize;
                        let sx = scale[0];
                        let sy = scale[1];
                        let sz = scale[2];
                        crate::pool::parallel_for(n_pts, 4096, |start, end| unsafe {
                            let pos = pos_p as *mut [f32; 3];
                            let nrm = nrm_p as *mut [f32; 3];
                            let rot = rot_p as *mut [f32; 4];
                            let scl = scl_p as *mut [f32; 3];
                            for i in start..end {
                                let p = *pos.add(i);
                                *pos.add(i) = [
                                    rs[0][0] * p[0] + rs[0][1] * p[1] + rs[0][2] * p[2] + tx,
                                    rs[1][0] * p[0] + rs[1][1] * p[1] + rs[1][2] * p[2] + ty,
                                    rs[2][0] * p[0] + rs[2][1] * p[1] + rs[2][2] * p[2] + tz,
                                ];
                                let n = *nrm.add(i);
                                *nrm.add(i) = norm3([
                                    r[0][0] * n[0] + r[0][1] * n[1] + r[0][2] * n[2],
                                    r[1][0] * n[0] + r[1][1] * n[1] + r[1][2] * n[2],
                                    r[2][0] * n[0] + r[2][1] * n[1] + r[2][2] * n[2],
                                ]);
                                *rot.add(i) = quat_norm(quat_mul(q, *rot.add(i)));
                                let s = *scl.add(i);
                                *scl.add(i) = [s[0] * sx, s[1] * sy, s[2] * sz];
                            }
                        });
                        Ok(GeoValue::Points(out))
                    }
                    GeoValue::Curve { points, cyclic } => {
                        let pts = points
                            .iter()
                            .map(|p| {
                                [
                                    rs[0][0] * p[0] + rs[0][1] * p[1] + rs[0][2] * p[2] + tx,
                                    rs[1][0] * p[0] + rs[1][1] * p[1] + rs[1][2] * p[2] + ty,
                                    rs[2][0] * p[0] + rs[2][1] * p[1] + rs[2][2] * p[2] + tz,
                                ]
                            })
                            .collect();
                        Ok(GeoValue::Curve { points: pts, cyclic: *cyclic })
                    }
                }
            }
            GeoNodeOp::SetPositionOffset { input, offset } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let vc = out.geom.vertex_count();
                let (ox, oy, oz) = (offset[0], offset[1], offset[2]);
                let px_p = out.geom.px.as_mut_ptr() as usize;
                let py_p = out.geom.py.as_mut_ptr() as usize;
                let pz_p = out.geom.pz.as_mut_ptr() as usize;
                crate::pool::parallel_for(vc, 4096, |start, end| unsafe {
                    let px = px_p as *mut f32;
                    let py = py_p as *mut f32;
                    let pz = pz_p as *mut f32;
                    for i in start..end {
                        *px.add(i) += ox;
                        *py.add(i) += oy;
                        *pz.add(i) += oz;
                    }
                });
                out.geom.recompute_aabb();
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::SetPositionNoise { input, scale, amplitude, octaves, seed, along_normal } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                if *along_normal {
                    out.geom.recompute_normals_full();
                }
                let sc = scale.max(1e-4);
                let oct = (*octaves).clamp(1, 8);
                let amp = *amplitude;
                let sd = *seed;
                let along = *along_normal;
                let vc = out.geom.vertex_count();
                let px_p = out.geom.px.as_mut_ptr() as usize;
                let py_p = out.geom.py.as_mut_ptr() as usize;
                let pz_p = out.geom.pz.as_mut_ptr() as usize;
                let nx_p = out.geom.nx.as_ptr() as usize;
                let ny_p = out.geom.ny.as_ptr() as usize;
                let nz_p = out.geom.nz.as_ptr() as usize;
                crate::pool::parallel_for(vc, 2048, |start, end| unsafe {
                    let px = px_p as *mut f32;
                    let py = py_p as *mut f32;
                    let pz = pz_p as *mut f32;
                    if along {
                        let nx = nx_p as *const f32;
                        let ny = ny_p as *const f32;
                        let nz = nz_p as *const f32;
                        for i in start..end {
                            let p = [*px.add(i) * sc, *py.add(i) * sc, *pz.add(i) * sc];
                            let d = fbm3(p, oct, sd) * amp;
                            *px.add(i) += *nx.add(i) * d;
                            *py.add(i) += *ny.add(i) * d;
                            *pz.add(i) += *nz.add(i) * d;
                        }
                    } else {
                        for i in start..end {
                            let p = [*px.add(i) * sc, *py.add(i) * sc, *pz.add(i) * sc];
                            *px.add(i) += fbm3(p, oct, sd) * amp;
                            *py.add(i) += fbm3([p[0] + 17.3, p[1] + 31.7, p[2] + 5.1], oct, sd) * amp;
                            *pz.add(i) += fbm3([p[0] - 23.1, p[1] + 11.9, p[2] + 41.3], oct, sd) * amp;
                        }
                    }
                });
                out.geom.recompute_normals_full();
                out.geom.recompute_aabb();
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::JoinGeometry(ids) => {
                let mut meshes = Vec::new();
                let mut points = PointCloud::default();
                let mut has_points = false;
                for &gid in ids {
                    match self.get_cached(gid)? {
                        GeoValue::Mesh(m) => meshes.push(m),
                        GeoValue::Points(pc) => {
                            has_points = true;
                            points.positions.extend_from_slice(&pc.positions);
                            points.normals.extend_from_slice(&pc.normals);
                            points.rotations.extend_from_slice(&pc.rotations);
                            points.scales.extend_from_slice(&pc.scales);
                        }
                        GeoValue::Curve { .. } => {}
                    }
                }
                if meshes.is_empty() && has_points {
                    Ok(GeoValue::Points(points))
                } else {
                    Ok(GeoValue::Mesh(join_meshes(&meshes)))
                }
            }
            GeoNodeOp::Boolean { a, b, op } => {
                let mut ma = self.get_cached(*a)?.clone_mesh();
                let mut empty = None;
                let mb = self.cached_mesh_or_empty(*b, &mut empty)?;
                let _ = mesh_boolean(
                    &mut ma.geom,
                    &mut ma.topo,
                    &mut ma.attrs,
                    &mut ma.pbvh,
                    &mut ma.dirty,
                    None,
                    &mb.geom,
                    *op,
                );
                Ok(GeoValue::Mesh(ma))
            }
            GeoNodeOp::SubdivideMesh { input, levels } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let lv = (*levels).min(4);
                if lv > 0 {
                    let _ = out.subdivide_catmull_clark(lv);
                }
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::ExtrudeMesh { input, offset } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                out.ensure_topology();
                let f_cnt = out.topo.as_ref().map(|t| t.face_alive.len()).unwrap_or(0);
                out.attrs.face_select = crate::bitset::BitSet::filled(f_cnt, true);
                let _ = out.extrude_selected_faces([0.0; 3], *offset);
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::VoxelRemesh { input, voxel_size, smooth_iters, follow_uvs } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let (voxel_size, smooth_iters) = (voxel_size.max(1e-3), (*smooth_iters).min(16));
                if *follow_uvs {
                    out.voxel_remesh_following_uvs(voxel_size, smooth_iters);
                } else {
                    let _ = out.voxel_remesh(voxel_size, smooth_iters);
                }
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::MergeByDistance { input, threshold } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let _ = out.merge_vertices_by_distance(threshold.max(1e-6));
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::SetShadeSmooth { input, smooth } => {
                let mut out = self.get_cached(*input)?.clone_mesh();
                let _ = shade_faces(&mut out, *smooth);
                Ok(GeoValue::Mesh(out))
            }
            GeoNodeOp::DeleteGeometryByAxis { input, axis, min, max, invert } => {
                let mut empty = None;
                let src = self.cached_mesh_or_empty(*input, &mut empty)?;
                Ok(GeoValue::Mesh(delete_tris_by_axis(src, (*axis).min(2) as usize, *min, *max, *invert)))
            }
            GeoNodeOp::DistributePointsOnFaces { input, count, min_distance, seed } => {
                let mut empty = None;
                let src = self.cached_mesh_or_empty(*input, &mut empty)?;
                Ok(GeoValue::Points(distribute_points_on_faces(
                    src,
                    (*count).min(200_000),
                    min_distance.max(0.0),
                    *seed,
                )))
            }
            GeoNodeOp::InstanceOnPoints {
                points,
                instance,
                align_to_normal,
                scale_min,
                scale_max,
                random_yaw,
                seed,
            } => {
                let GeoValue::Points(pc) = self.get_cached(*points)? else {
                    return Err("InstanceOnPoints expects Points input".to_string());
                };
                let mut empty = None;
                let inst = self.cached_mesh_or_empty(*instance, &mut empty)?;
                Ok(GeoValue::Mesh(realize_instances(
                    pc,
                    inst,
                    *align_to_normal,
                    *scale_min,
                    *scale_max,
                    *random_yaw,
                    *seed,
                )))
            }
        }
    }
}

// ============================================================================
// Geometry Nodes Algorithms (Sweep, Join, Poisson Scatter, Instance Realize)
// ============================================================================

fn sweep_curve_to_mesh(
    pts: &[[f32; 3]],
    cyclic: bool,
    radius: f32,
    sides: usize,
    fill_caps: bool,
) -> Mesh {
    let n = pts.len();
    if n < 2 || sides < 3 {
        return Mesh::from_parts("CurveMesh", GeometryStore::with_capacity(0, 0), None);
    }
    let mut verts: Vec<[f32; 3]> = Vec::with_capacity(n * sides + 2);
    let mut tangents: Vec<[f32; 3]> = Vec::with_capacity(n);
    for i in 0..n {
        let prev = if i == 0 {
            if cyclic { pts[n - 1] } else { pts[0] }
        } else {
            pts[i - 1]
        };
        let next = if i + 1 == n {
            if cyclic { pts[0] } else { pts[n - 1] }
        } else {
            pts[i + 1]
        };
        tangents.push(norm3(sub3(next, prev)));
    }
    let ring: Vec<(f32, f32)> = (0..sides)
        .map(|s| {
            let (sa, ca) = ((s as f32 / sides as f32) * TAU).sin_cos();
            (ca * radius, sa * radius)
        })
        .collect();
    // Parallel-transport (Rotation-Minimizing Frame) normal along curve!
    let t0 = tangents[0];
    let up_ref = if t0[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let mut normal = norm3(cross3(t0, up_ref));
    let mut binormal = norm3(cross3(t0, normal));
    for i in 0..n {
        if i > 0 {
            let q = quat_from_two_vectors(tangents[i - 1], tangents[i]);
            normal = norm3(quat_rotate(q, normal));
            binormal = norm3(cross3(tangents[i], normal));
        }
        let c = pts[i];
        for &(cr, sr) in &ring {
            verts.push([
                c[0] + normal[0] * cr + binormal[0] * sr,
                c[1] + normal[1] * cr + binormal[1] * sr,
                c[2] + normal[2] * cr + binormal[2] * sr,
            ]);
        }
    }
    let segs = if cyclic { n } else { n - 1 };
    let mut offsets = Vec::with_capacity(segs * sides + 3);
    offsets.push(0u32);
    let mut flat = Vec::with_capacity(segs * sides * 4 + if fill_caps && !cyclic { sides * 2 } else { 0 });
    for i in 0..segs {
        let ni = (i + 1) % n;
        for s in 0..sides {
            let ns = (s + 1) % sides;
            let a = (i * sides + s) as u32;
            let b = (i * sides + ns) as u32;
            let c = (ni * sides + ns) as u32;
            let d = (ni * sides + s) as u32;
            flat.extend_from_slice(&[a, b, c, d]);
            offsets.push(flat.len() as u32);
        }
    }
    if fill_caps && !cyclic {
        // Start cap (reversed winding)
        for s in (0..sides).rev() {
            flat.push(s as u32);
        }
        offsets.push(flat.len() as u32);
        // End cap
        let base = (n - 1) * sides;
        for s in 0..sides {
            flat.push((base + s) as u32);
        }
        offsets.push(flat.len() as u32);
    }
    Mesh::from_polygons("CurveMesh", &verts, &offsets, &flat)
}

fn join_meshes(meshes: &[&Mesh]) -> Mesh {
    let total_v: usize = meshes.iter().map(|m| m.geom.vertex_count()).sum();
    let total_t: usize = meshes.iter().map(|m| m.geom.tri_count()).sum();
    let mut geom = GeometryStore::with_capacity(total_v, total_t);
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    for m in meshes {
        let base = geom.vertex_count() as u32;
        let vc = m.geom.vertex_count();
        geom.px.extend_from_slice(&m.geom.px);
        geom.py.extend_from_slice(&m.geom.py);
        geom.pz.extend_from_slice(&m.geom.pz);
        geom.nx.extend_from_slice(&m.geom.nx);
        geom.ny.extend_from_slice(&m.geom.ny);
        geom.nz.extend_from_slice(&m.geom.nz);
        for &idx in &m.geom.tri_indices {
            geom.tri_indices.push(idx + base);
        }
        if let Some(AttrColumn::Vec2(uv_col)) = m.attrs.get(AttrDomain::Vertex, semantic::UV0)
            && uv_col.len() == vc
        {
            if uvs.is_empty() {
                uvs.reserve(total_v);
                uvs.resize(base as usize, [0.0, 0.0]);
            }
            uvs.extend_from_slice(uv_col);
        } else if !uvs.is_empty() {
            uvs.resize(uvs.len() + vc, [0.0, 0.0]);
        }
    }
    let tc = geom.tri_count();
    geom.tri_to_face = (0..tc as u32).collect();
    geom.recompute_aabb();
    let mut out = Mesh::from_parts("JoinedGeometry", geom, None);
    if !uvs.is_empty() {
        out.attrs.set_column(AttrDomain::Vertex, semantic::UV0, AttrColumn::Vec2(uvs));
    }
    out
}

fn delete_tris_by_axis(src: &Mesh, axis: usize, min: f32, max: f32, invert: bool) -> Mesh {
    let tc = src.geom.tri_count();
    let mut remap = vec![u32::MAX; src.geom.vertex_count()];
    let mut geom = GeometryStore::with_capacity(src.geom.vertex_count(), tc);
    let coord = match axis {
        0 => &src.geom.px,
        1 => &src.geom.py,
        _ => &src.geom.pz,
    };
    let min3 = min * 3.0;
    let max3 = max * 3.0;
    for t in 0..tc {
        let tb = t * 3;
        let a = src.geom.tri_indices[tb] as usize;
        let b = src.geom.tri_indices[tb + 1] as usize;
        let c = src.geom.tri_indices[tb + 2] as usize;
        let sum = coord[a] + coord[b] + coord[c];
        let in_range = sum >= min3 && sum <= max3;
        let delete = if invert { !in_range } else { in_range };
        if delete {
            continue;
        }
        for vi in [a, b, c] {
            if remap[vi] == u32::MAX {
                let ni = geom.vertex_count() as u32;
                remap[vi] = ni;
                geom.px.push(src.geom.px[vi]);
                geom.py.push(src.geom.py[vi]);
                geom.pz.push(src.geom.pz[vi]);
                geom.nx.push(src.geom.nx[vi]);
                geom.ny.push(src.geom.ny[vi]);
                geom.nz.push(src.geom.nz[vi]);
            }
            geom.tri_indices.push(remap[vi]);
        }
    }
    geom.tri_to_face = (0..geom.tri_count() as u32).collect();
    geom.recompute_aabb();
    Mesh::from_parts("FilteredGeometry", geom, None)
}

fn distribute_points_on_faces(src: &Mesh, count: u32, min_distance: f32, seed: u32) -> PointCloud {
    let tc = src.geom.tri_count();
    let mut pc = PointCloud::default();
    if tc == 0 || count == 0 {
        return pc;
    }
    let mut total_area = 0.0f64;
    let cdf = if tc >= 16_384 {
        let mut cdf: Vec<f64> = Vec::with_capacity(tc);
        // SAFETY: `f64` is `Copy`; every slot `0..tc` is written in `parallel_for` below.
        unsafe { cdf.set_len(tc) };
        let cdf_p = cdf.as_mut_ptr() as usize;
        let g = &src.geom;
        crate::pool::parallel_for(tc, 4096, |start, end| unsafe {
            let out = cdf_p as *mut f64;
            for t in start..end {
                let tb = t * 3;
                let a = g.tri_indices[tb] as usize;
                let b = g.tri_indices[tb + 1] as usize;
                let c = g.tri_indices[tb + 2] as usize;
                let pa = [g.px[a], g.py[a], g.pz[a]];
                let pb = [g.px[b], g.py[b], g.pz[b]];
                let pc_v = [g.px[c], g.py[c], g.pz[c]];
                let cr = cross3(sub3(pb, pa), sub3(pc_v, pa));
                *out.add(t) = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() as f64;
            }
        });
        for v in &mut cdf {
            total_area += *v;
            *v = total_area;
        }
        cdf
    } else {
        let mut cdf = Vec::with_capacity(tc);
        for t in 0..tc {
            let tb = t * 3;
            let a = src.geom.tri_indices[tb] as usize;
            let b = src.geom.tri_indices[tb + 1] as usize;
            let c = src.geom.tri_indices[tb + 2] as usize;
            let pa = [src.geom.px[a], src.geom.py[a], src.geom.pz[a]];
            let pb = [src.geom.px[b], src.geom.py[b], src.geom.pz[b]];
            let pc_v = [src.geom.px[c], src.geom.py[c], src.geom.pz[c]];
            let cr = cross3(sub3(pb, pa), sub3(pc_v, pa));
            total_area += 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() as f64;
            cdf.push(total_area);
        }
        cdf
    };
    if total_area <= 1e-12 {
        return pc;
    }

    let mut rng = XorShift64::new(seed as u64 ^ 0x9e37_79b9_7f4a_7c15);
    let use_poisson = min_distance > 1e-5;
    let inv_cell = 1.0 / min_distance.max(1e-4);
    let min_d2 = min_distance * min_distance;
    let cap = count as usize;
    // Intrusive spatial hash list eliminates up to `cap` per-cell Vec heap allocations.
    let mut grid_head: DetHashMap<(i32, i32, i32), u32> =
        DetHashMap::with_capacity_and_hasher(if use_poisson { cap } else { 0 }, Default::default());
    let mut grid_next: Vec<u32> = Vec::with_capacity(if use_poisson { cap } else { 0 });
    let max_attempts = if use_poisson { (count as usize).saturating_mul(12).min(500_000) } else { count as usize };
    pc.positions.reserve(cap);
    pc.normals.reserve(cap);
    pc.rotations.reserve(cap);
    pc.scales.reserve(cap);

    for _ in 0..max_attempts {
        if pc.positions.len() >= cap {
            break;
        }
        let r_area = rng.next_f64() * total_area;
        let t = cdf.partition_point(|&v| v < r_area).min(tc - 1);
        let tb = t * 3;
        let a = src.geom.tri_indices[tb] as usize;
        let b = src.geom.tri_indices[tb + 1] as usize;
        let c = src.geom.tri_indices[tb + 2] as usize;
        let r1 = rng.next_f32().sqrt();
        let r2 = rng.next_f32();
        let wa = 1.0 - r1;
        let wb = r1 * (1.0 - r2);
        let wc = r1 * r2;
        let pos = [
            src.geom.px[a] * wa + src.geom.px[b] * wb + src.geom.px[c] * wc,
            src.geom.py[a] * wa + src.geom.py[b] * wb + src.geom.py[c] * wc,
            src.geom.pz[a] * wa + src.geom.pz[b] * wb + src.geom.pz[c] * wc,
        ];
        if use_poisson {
            let cx = (pos[0] * inv_cell).floor() as i32;
            let cy = (pos[1] * inv_cell).floor() as i32;
            let cz = (pos[2] * inv_cell).floor() as i32;
            let mut too_close = false;
            'check: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(&head) = grid_head.get(&(cx + dx, cy + dy, cz + dz)) {
                            let mut cur = head;
                            while cur != u32::MAX {
                                let d = sub3(pos, pc.positions[cur as usize]);
                                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < min_d2 {
                                    too_close = true;
                                    break 'check;
                                }
                                cur = grid_next[cur as usize];
                            }
                        }
                    }
                }
            }
            if too_close {
                continue;
            }
            let idx = pc.positions.len() as u32;
            let prev = grid_head.insert((cx, cy, cz), idx).unwrap_or(u32::MAX);
            grid_next.push(prev);
        }
        let pa = [src.geom.px[a], src.geom.py[a], src.geom.pz[a]];
        let pb = [src.geom.px[b], src.geom.py[b], src.geom.pz[b]];
        let pv = [src.geom.px[c], src.geom.py[c], src.geom.pz[c]];
        let n = norm3(cross3(sub3(pb, pa), sub3(pv, pa)));
        pc.positions.push(pos);
        pc.normals.push(n);
        pc.rotations.push(quat_from_two_vectors([0.0, 1.0, 0.0], n));
        pc.scales.push([1.0, 1.0, 1.0]);
    }
    pc
}

fn realize_instances(
    pc: &PointCloud,
    instance: &Mesh,
    align_to_normal: bool,
    scale_min: f32,
    scale_max: f32,
    random_yaw: bool,
    seed: u32,
) -> Mesh {
    let np = pc.positions.len();
    let iv = instance.geom.vertex_count();
    let it = instance.geom.tri_count();
    if np == 0 || iv == 0 || it == 0 {
        return Mesh::from_parts("RealizedInstances", GeometryStore::with_capacity(0, 0), None);
    }
    let total_v = np * iv;
    let total_t = np * it;
    let mut geom = GeometryStore::with_capacity(total_v, total_t);
    let mut rng = XorShift64::new(seed as u64 ^ 0x517c_c1b7_2722_0a95);
    let s_lo = scale_min.min(scale_max).max(1e-4);
    let s_hi = scale_max.max(scale_min).max(1e-4);

    struct InstXform {
        pos: [f32; 3],
        r: [[f32; 3]; 3],
        rs: [[f32; 3]; 3],
    }
    let mut xforms = Vec::with_capacity(np);
    for pi in 0..np {
        let pos = pc.positions[pi];
        let s_rand = s_lo + (s_hi - s_lo) * rng.next_f32();
        let sc = [pc.scales[pi][0] * s_rand, pc.scales[pi][1] * s_rand, pc.scales[pi][2] * s_rand];
        let mut q = if align_to_normal {
            quat_from_two_vectors([0.0, 1.0, 0.0], pc.normals[pi])
        } else {
            pc.rotations[pi]
        };
        if random_yaw {
            let yaw = quat_from_axis_angle([0.0, 1.0, 0.0], rng.next_f32() * TAU);
            q = quat_norm(quat_mul(q, yaw));
        }
        let r = quat_to_mat3(q);
        let rs = [
            [r[0][0] * sc[0], r[0][1] * sc[1], r[0][2] * sc[2]],
            [r[1][0] * sc[0], r[1][1] * sc[1], r[1][2] * sc[2]],
            [r[2][0] * sc[0], r[2][1] * sc[1], r[2][2] * sc[2]],
        ];
        xforms.push(InstXform { pos, r, rs });
    }

    let inst_g = &instance.geom;
    let px_p = geom.px.as_mut_ptr() as usize;
    let py_p = geom.py.as_mut_ptr() as usize;
    let pz_p = geom.pz.as_mut_ptr() as usize;
    let nx_p = geom.nx.as_mut_ptr() as usize;
    let ny_p = geom.ny.as_mut_ptr() as usize;
    let nz_p = geom.nz.as_mut_ptr() as usize;
    crate::pool::parallel_for(total_v, 4096, |beg, end| unsafe {
        let px = px_p as *mut f32;
        let py = py_p as *mut f32;
        let pz = pz_p as *mut f32;
        let nx = nx_p as *mut f32;
        let ny = ny_p as *mut f32;
        let nz = nz_p as *mut f32;
        let mut cur = beg;
        while cur < end {
            let pi = cur / iv;
            let v_start = cur - pi * iv;
            let v_end = iv.min(v_start + (end - cur));
            let dst_base = pi * iv;
            let xf = &xforms[pi];
            let pos = xf.pos;
            let r = xf.r;
            let rs = xf.rs;
            for vi in v_start..v_end {
                let x = inst_g.px[vi];
                let y = inst_g.py[vi];
                let z = inst_g.pz[vi];
                let inx = inst_g.nx[vi];
                let iny = inst_g.ny[vi];
                let inz = inst_g.nz[vi];
                let rn = norm3([
                    r[0][0] * inx + r[0][1] * iny + r[0][2] * inz,
                    r[1][0] * inx + r[1][1] * iny + r[1][2] * inz,
                    r[2][0] * inx + r[2][1] * iny + r[2][2] * inz,
                ]);
                let d = dst_base + vi;
                *px.add(d) = rs[0][0] * x + rs[0][1] * y + rs[0][2] * z + pos[0];
                *py.add(d) = rs[1][0] * x + rs[1][1] * y + rs[1][2] * z + pos[1];
                *pz.add(d) = rs[2][0] * x + rs[2][1] * y + rs[2][2] * z + pos[2];
                *nx.add(d) = rn[0];
                *ny.add(d) = rn[1];
                *nz.add(d) = rn[2];
            }
            cur += v_end - v_start;
        }
    });
    unsafe {
        geom.px.set_len(total_v);
        geom.py.set_len(total_v);
        geom.pz.set_len(total_v);
        geom.nx.set_len(total_v);
        geom.ny.set_len(total_v);
        geom.nz.set_len(total_v);
    }

    let tri_p = geom.tri_indices.as_mut_ptr() as usize;
    let ttf_p = geom.tri_to_face.as_mut_ptr() as usize;
    crate::pool::parallel_for(total_t, 4096, |beg, end| unsafe {
        let tri = tri_p as *mut u32;
        let ttf = ttf_p as *mut u32;
        let mut cur = beg;
        while cur < end {
            let pi = cur / it;
            let t_start = cur - pi * it;
            let t_end = it.min(t_start + (end - cur));
            let base = (pi * iv) as u32;
            let dst_t_base = pi * it;
            for ti in t_start..t_end {
                let sb = ti * 3;
                let dt = dst_t_base + ti;
                let db = dt * 3;
                *tri.add(db) = inst_g.tri_indices[sb] + base;
                *tri.add(db + 1) = inst_g.tri_indices[sb + 1] + base;
                *tri.add(db + 2) = inst_g.tri_indices[sb + 2] + base;
                *ttf.add(dt) = dt as u32;
            }
            cur += t_end - t_start;
        }
    });
    unsafe {
        geom.tri_indices.set_len(total_t * 3);
        geom.tri_to_face.set_len(total_t);
    }
    geom.recompute_aabb();
    Mesh::from_parts("RealizedInstances", geom, None)
}

// ============================================================================
// Math & Noise Helpers
// ============================================================================

struct XorShift64(u64);
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0xdead_beef_cafe_babe } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[inline]
fn quat_to_mat3(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [x, y, z, w] = q;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;
    [
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if l > 1e-12 {
        let inv = 1.0 / l;
        [a[0] * inv, a[1] * inv, a[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn euler_xyz_to_quat(e: [f32; 3]) -> [f32; 4] {
    let qx = quat_from_axis_angle([1.0, 0.0, 0.0], e[0]);
    let qy = quat_from_axis_angle([0.0, 1.0, 0.0], e[1]);
    let qz = quat_from_axis_angle([0.0, 0.0, 1.0], e[2]);
    quat_norm(quat_mul(qz, quat_mul(qy, qx)))
}

#[inline]
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x27d4_eb2d)
        ^ (y as u32).wrapping_mul(0x85eb_ca6b)
        ^ (z as u32).wrapping_mul(0xc2b2_ae35)
        ^ seed.wrapping_mul(0x1656_67b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    ((h & 0x00ff_ffff) as f32 * (2.0 / 16_777_215.0)) - 1.0
}

#[inline]
fn value_noise_3d(p: [f32; 3], seed: u32) -> f32 {
    let ix = p[0].floor() as i32;
    let iy = p[1].floor() as i32;
    let iz = p[2].floor() as i32;
    let fx = p[0] - ix as f32;
    let fy = p[1] - iy as f32;
    let fz = p[2] - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let c0 = hash3(ix, iy, iz, seed);
    let c1 = hash3(ix + 1, iy, iz, seed);
    let c2 = hash3(ix, iy + 1, iz, seed);
    let c3 = hash3(ix + 1, iy + 1, iz, seed);
    let c4 = hash3(ix, iy, iz + 1, seed);
    let c5 = hash3(ix + 1, iy, iz + 1, seed);
    let c6 = hash3(ix, iy + 1, iz + 1, seed);
    let c7 = hash3(ix + 1, iy + 1, iz + 1, seed);
    let x00 = c0 + (c1 - c0) * ux;
    let x10 = c2 + (c3 - c2) * ux;
    let x01 = c4 + (c5 - c4) * ux;
    let x11 = c6 + (c7 - c6) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

fn fbm3(mut p: [f32; 3], octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        sum += value_noise_3d(p, seed.wrapping_add(o * 97)) * amp;
        norm += amp;
        p = [p[0] * 2.03, p[1] * 2.03, p[2] * 2.03];
        amp *= 0.5;
    }
    if norm > 1e-6 { sum / norm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;

    fn evaluated(ops: Vec<GeoNodeOp>) -> Mesh {
        let mut graph = GeoNodeGraph::default();
        let last = ops.into_iter().map(|op| graph.add_node(op)).last().unwrap();
        graph.set_output(last);
        graph.evaluate_output().unwrap()
    }

    #[test]
    fn extrude_moves_every_face() {
        let grid = || GeoNodeOp::PrimitiveGrid { width: 2.0, depth: 2.0, cols: 2, rows: 2 };
        let flat = evaluated(vec![grid()]);
        let thick = evaluated(vec![grid(), GeoNodeOp::ExtrudeMesh { input: GeoNodeId(0), offset: 0.5 }]);
        assert!(thick.geom.vertex_count() > flat.geom.vertex_count());
        assert!((thick.geom.aabb.extent()[1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn a_mesh_made_again_stays_where_it_was_moved() {
        let mut scene = Scene::new();
        let id = scene.put_generated(0, crate::primitives::make_cube(2.0));
        let mut to_the_right = Mesh::IDENTITY_MAT4;
        to_the_right[12] = 5.0;
        let mut twice = Mesh::IDENTITY_MAT4;
        [0, 5, 10].iter().for_each(|&k| twice[k] = 2.0);
        let mesh = scene.get_mut(id).unwrap();
        mesh.transform_selected_mat4(&to_the_right);
        // A drag of the gizmo goes through a session.
        let mut session = std::mem::take(&mut mesh.transform_session);
        session.begin(mesh);
        session.update(mesh, &twice);
        session.end(mesh);
        mesh.transform_session = session;
        let x = |scene: &Scene| {
            let px = &scene.get(id).unwrap().geom.px;
            (px.iter().copied().fold(f32::MAX, f32::min), px.iter().copied().fold(f32::MIN, f32::max))
        };
        assert_eq!(x(&scene), (8.0, 12.0));
        assert_eq!(scene.put_generated(id, crate::primitives::make_cube(1.0)), id);
        assert_eq!(x(&scene), (9.0, 11.0));

        let bytes = crate::io_d3d::export_d3d(&[scene.get(id).unwrap()], &[]);
        let mut opened = Scene::new();
        let (ids, _) = crate::io_d3d::import_d3d(&mut opened, &bytes).unwrap();
        assert_eq!(opened.get(ids[0]).unwrap().placement, scene.get(id).unwrap().placement);

        let mesh = scene.get_mut(id).unwrap();
        assert!(mesh.undo());
        assert!(mesh.undo());
        scene.put_generated(id, crate::primitives::make_cube(2.0));
        assert_eq!(x(&scene), (-1.0, 1.0));
    }

    #[test]
    fn a_mesh_of_the_scene_comes_without_its_modifiers() {
        let mut source = crate::primitives::make_cube(1.0);
        source.modifiers.push("Subdivision", crate::modifiers::Modifier::Subsurf { levels: 1 });
        let made = evaluated(vec![GeoNodeOp::ExternalMesh(source.bare_copy())]);
        assert!(made.modifiers.entries.is_empty());
        assert_eq!(made.geom.vertex_count(), source.geom.vertex_count());
    }
}
