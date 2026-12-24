//! DynaMesh: rebuilds a whole mesh as even quads on a lattice fixed in space.
//!
//! There is no voxel grid and no distance field. Rays along the lattice lines give the solid as
//! runs of inside nodes and the exact point where each lattice edge meets the surface ([`rays`],
//! [`runs`]). A quad mesh is extracted from those and put back on the source surface
//! ([`extract`]), and attributes follow through the source triangle every vertex and quad
//! already knows ([`transfer`]). Time and memory follow the surface area.

pub mod extract;
pub mod pipeline;
pub mod rays;
pub mod runs;
mod votes;
pub mod paint;
mod transfer;

#[cfg(test)]
mod tests;

pub use pipeline::{CoreStats, JobControl};

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore};
use crate::dirty::DirtyTracker;
use crate::edit::EditResult;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};
use pipeline::{CoreError, CoreParams, remesh_core};
use rays::{SendPtr, Source};
use std::sync::atomic::{AtomicU8, Ordering};

/// The code behind [`crate::Mesh::voxel_remesh`], its modifier and its geometry node.
///
/// `Rays` is this module. `Legacy` is the dense-grid remesh in `remesh.rs`, which stays one call
/// away until it is removed on purpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RemeshEngine {
    Legacy = 0,
    Rays = 1,
}

/// The environment variable that chooses the engine when the process starts: `legacy` or `rays`.
pub const REMESH_ENGINE_ENV: &str = "DITTOMESH_REMESH_ENGINE";

const ENGINE_UNSET: u8 = u8::MAX;
static ENGINE: AtomicU8 = AtomicU8::new(ENGINE_UNSET);

#[cfg(test)]
thread_local! {
    static TEST_ENGINE: std::cell::Cell<Option<RemeshEngine>> = const { std::cell::Cell::new(None) };
}

/// Chooses the engine for every voxel remesh of this process from now on.
pub fn set_remesh_engine(engine: RemeshEngine) {
    ENGINE.store(engine as u8, Ordering::Relaxed);
}

/// The engine voxel remeshes run: what [`set_remesh_engine`] chose, else what
/// [`REMESH_ENGINE_ENV`] names, else `Rays`.
pub fn remesh_engine() -> RemeshEngine {
    #[cfg(test)]
    if let Some(engine) = TEST_ENGINE.with(std::cell::Cell::get) {
        return engine;
    }
    match ENGINE.load(Ordering::Relaxed) {
        0 => RemeshEngine::Legacy,
        1 => RemeshEngine::Rays,
        _ => {
            let named = std::env::var(REMESH_ENGINE_ENV).ok();
            let engine = match named.as_deref().map(str::trim) {
                Some(name) if name.eq_ignore_ascii_case("legacy") => RemeshEngine::Legacy,
                _ => RemeshEngine::Rays,
            };
            set_remesh_engine(engine);
            engine
        }
    }
}

/// Runs `f` with the given engine on this thread only, so tests of one engine do not disturb
/// tests of the other that run beside them.
#[cfg(test)]
pub fn with_test_engine<R>(engine: RemeshEngine, f: impl FnOnce() -> R) -> R {
    let before = TEST_ENGINE.with(|e| e.replace(Some(engine)));
    let out = f();
    TEST_ENGINE.with(|e| e.set(before));
    out
}

/// How fine the new mesh is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DynaSize {
    /// Voxels along the longest side of the mesh's bounds.
    Resolution(u32),
    /// Voxel size in the mesh's own units. Quad edges come out about this long.
    EdgeLength(f32),
}

/// Quads a remesh may make before it stops with [`DynaMeshError::OverBudget`].
#[cfg(not(target_arch = "wasm32"))]
pub const DEFAULT_MAX_QUADS: u32 = 8_000_000;
#[cfg(target_arch = "wasm32")]
pub const DEFAULT_MAX_QUADS: u32 = 2_000_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynaMeshParams {
    pub size: DynaSize,
    /// 0 leaves each vertex at the mean of its lattice crossings, 1 puts it on the old surface.
    /// On the old surface, repeated remeshes do not shrink the model.
    pub project: f32,
    /// Taubin smoothing passes over the result. They soften detail; 0 keeps it.
    pub smooth_iterations: u32,
    pub max_quads: u32,
}

impl Default for DynaMeshParams {
    fn default() -> Self {
        Self { size: DynaSize::Resolution(128), project: 1.0, smooth_iterations: 0, max_quads: DEFAULT_MAX_QUADS }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DynaMeshError {
    Cancelled,
    /// The remesh would make more quads than the budget. `edge_length_that_fits` is a voxel size
    /// that stays under it.
    OverBudget { quads_needed: u64, edge_length_that_fits: f32 },
    /// The mesh has no triangle with finite corners, or the size is not a positive number.
    EmptyOrNonFinite,
    /// The mesh has painted layers that cannot move to a new UV layout, because they are split into
    /// UDIM tiles or the UVs cannot be read. A remesh would lose them.
    PaintCannotFollow,
}

#[derive(Clone, Debug, Default)]
pub struct DynaMeshReport {
    pub result: EditResult,
    pub voxel_size: f32,
    /// Rows of the lattice whose inside and outside did not add up: the mesh has a hole there.
    pub leaking_rows: u32,
    /// Lattice crossings with no surface under them: the caps over the holes of the mesh. A closed
    /// mesh has none, or a handful where a node was filled to keep the result manifold.
    pub hole_caps: u32,
    /// Lattice nodes filled so that no edge is shared by four quads.
    pub nodes_filled: u32,
    /// The mesh was inside out as a whole and was read the other way.
    pub was_inside_out: bool,
    /// Rays, runs, sign repair, crossing edges, vertices and quads, smoothing and normals,
    /// attributes, hand-over. Milliseconds; zero in the browser.
    pub stage_ms: [f32; 8],
    /// What became of the painted textures, when a paint stack was given.
    pub paint: paint::PaintReport,
}

fn unchanged(geom: &GeometryStore, topo: &Option<HalfEdgeMesh>) -> EditResult {
    EditResult {
        vert_count: geom.vertex_count() as u32,
        edge_count: topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
        face_count: topo.as_ref().map_or(0, |t| t.live_face_count() as u32),
        tri_count: geom.tri_count() as u32,
    }
}

/// The voxel size `size` asks for on a mesh with these bounds.
pub fn voxel_size_for(size: DynaSize, aabb: &crate::geometry::Aabb) -> f32 {
    match size {
        DynaSize::EdgeLength(h) => h,
        DynaSize::Resolution(n) => {
            let side = (0..3).map(|a| aabb.max[a] - aabb.min[a]).fold(0.0f32, f32::max);
            side / n.max(1) as f32
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn now() -> Option<std::time::Instant> {
    Some(std::time::Instant::now())
}
#[cfg(target_arch = "wasm32")]
fn now() -> Option<std::time::Instant> {
    None
}
fn ms(since: Option<std::time::Instant>) -> f32 {
    since.map_or(0.0, |t| t.elapsed().as_secs_f32() * 1e3)
}

/// Taubin smoothing over the quad edges: a pass inwards and a pass outwards, so the volume stays.
fn taubin_smooth(px: &mut [f32], py: &mut [f32], pz: &mut [f32], quads: &[[u32; 4]], iterations: u32) {
    let n = px.len();
    let mut count = vec![0u32; n];
    for q in quads {
        for &v in q {
            count[v as usize] += 2;
        }
    }
    let (mut sx, mut sy, mut sz) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    for _ in 0..iterations {
        for factor in [0.33f32, -0.34f32] {
            sx.fill(0.0);
            sy.fill(0.0);
            sz.fill(0.0);
            for q in quads {
                for s in 0..4 {
                    let (a, b) = (q[s] as usize, q[(s + 1) & 3] as usize);
                    sx[a] += px[b];
                    sy[a] += py[b];
                    sz[a] += pz[b];
                    sx[b] += px[a];
                    sy[b] += py[a];
                    sz[b] += pz[a];
                }
            }
            let (ppx, ppy, ppz) = (SendPtr(px.as_mut_ptr()), SendPtr(py.as_mut_ptr()), SendPtr(pz.as_mut_ptr()));
            let (sx, sy, sz, count) = (&sx, &sy, &sz, &count);
            parallel_for(n, 4096, |b, e| {
                let (ppx, ppy, ppz) = (ppx, ppy, ppz);
                for v in b..e {
                    if count[v] > 0 {
                        let inv = 1.0 / count[v] as f32;
                        unsafe {
                            *ppx.0.add(v) += (sx[v] * inv - *ppx.0.add(v)) * factor;
                            *ppy.0.add(v) += (sy[v] * inv - *ppy.0.add(v)) * factor;
                            *ppz.0.add(v) += (sz[v] * inv - *ppz.0.add(v)) * factor;
                        }
                    }
                }
            });
        }
    }
}

/// Rebuilds the mesh as even quads. The old mesh goes into one undo entry, moved and not copied.
/// On an error the mesh is untouched.
#[allow(clippy::too_many_arguments)]
pub fn dynamesh(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    params: &DynaMeshParams,
    job: Option<&JobControl>,
) -> Result<DynaMeshReport, DynaMeshError> {
    dynamesh_painted(geom, topo, attrs, pbvh, dirty, undo, params, job, None)
}

/// [`dynamesh`] for a mesh with painted textures: the remeshed surface gets a new UV layout and
/// the layers of `paint` move to it, as one step of that stack's own history. The caller pairs
/// that step with the undo entry of the mesh. A mesh that has no UVs, and so shows no paint, is
/// remeshed without touching the layers.
#[allow(clippy::too_many_arguments)]
pub fn dynamesh_painted(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    params: &DynaMeshParams,
    job: Option<&JobControl>,
    paint: Option<&mut crate::material_layers::MaterialLayerStack>,
) -> Result<DynaMeshReport, DynaMeshError> {
    if geom.tri_count() == 0 {
        return Err(DynaMeshError::EmptyOrNonFinite);
    }
    let aabb = geom.recompute_aabb();
    if !aabb.min.iter().chain(aabb.max.iter()).all(|v| v.is_finite()) {
        return Err(DynaMeshError::EmptyOrNonFinite);
    }
    let voxel = voxel_size_for(params.size, &aabb);
    if !voxel.is_finite() || voxel <= 1e-9 {
        return Err(DynaMeshError::EmptyOrNonFinite);
    }
    let mut report = DynaMeshReport { voxel_size: voxel, ..Default::default() };
    let paint = match paint {
        Some(stack) => match paint::readable(geom, attrs, stack) {
            paint::Readable::Yes => Some(stack),
            paint::Readable::NothingShows => None,
            paint::Readable::No => return Err(DynaMeshError::PaintCannotFollow),
        },
        None => None,
    };

    let src = Source { px: &geom.px, py: &geom.py, pz: &geom.pz, tris: &geom.tri_indices };
    let core = remesh_core(&src, &CoreParams { voxel, project: params.project, max_quads: u64::from(params.max_quads) }, job).map_err(|e| match e {
        CoreError::Cancelled => DynaMeshError::Cancelled,
        CoreError::Empty => DynaMeshError::EmptyOrNonFinite,
        CoreError::OverBudget { quads_needed } => DynaMeshError::OverBudget {
            quads_needed,
            // Quads grow with the inverse square of the voxel size.
            edge_length_that_fits: voxel * (quads_needed as f32 / params.max_quads.max(1) as f32).sqrt() * 1.02,
        },
    })?;
    report.stage_ms[..5].copy_from_slice(&core.stats.stage_ms);
    report.leaking_rows = core.stats.leaking_rows;
    report.hole_caps = core.stats.cap_crossings + core.stats.unplaced_edges as u32;
    report.nodes_filled = core.stats.nodes_filled as u32;
    report.was_inside_out = core.stats.inside_out;
    let mut surf = core.surface;
    let (nv, nq) = (surf.px.len(), surf.quads.len());

    let t = now();
    if params.smooth_iterations > 0 {
        taubin_smooth(&mut surf.px, &mut surf.py, &mut surf.pz, &surf.quads, params.smooth_iterations);
    }
    let mut new_geom = GeometryStore {
        px: std::mem::take(&mut surf.px),
        py: std::mem::take(&mut surf.py),
        pz: std::mem::take(&mut surf.pz),
        nx: vec![0.0; nv],
        ny: vec![0.0; nv],
        nz: vec![0.0; nv],
        tri_indices: vec![0; nq * 6],
        tri_to_face: vec![0; nq * 2],
        moonshine_vertices: Vec::new(),
        adjacency: Default::default(),
        aabb: Default::default(),
    };
    {
        let (pt, pf) = (SendPtr(new_geom.tri_indices.as_mut_ptr()), SendPtr(new_geom.tri_to_face.as_mut_ptr()));
        let quads = &surf.quads;
        parallel_for(nq, 8192, |b, e| {
            let (pt, pf) = (pt, pf);
            for qi in b..e {
                let q = quads[qi];
                unsafe {
                    let t = pt.0.add(qi * 6);
                    *t = q[0];
                    *t.add(1) = q[1];
                    *t.add(2) = q[2];
                    *t.add(3) = q[0];
                    *t.add(4) = q[2];
                    *t.add(5) = q[3];
                    *pf.0.add(qi * 2) = qi as u32;
                    *pf.0.add(qi * 2 + 1) = qi as u32;
                }
            }
        });
    }
    new_geom.recompute_normals_full();
    new_geom.recompute_aabb();
    report.stage_ms[5] = ms(t);

    let t = now();
    let mut new_attrs = transfer::transfer_attributes(geom, attrs, &surf);
    if let AttrColumn::F32(col) = new_attrs.ensure_column(AttrDomain::Mesh, "auto_smooth_cos", AttrType::F32, 1) {
        if col.is_empty() {
            col.push(-1.1);
        } else {
            col[0] = -1.1;
        }
    }
    report.stage_ms[6] = ms(t);
    if job.is_some_and(JobControl::is_cancelled) {
        return Err(DynaMeshError::Cancelled);
    }
    if let Some(stack) = paint {
        let t = now();
        report.paint =
            paint::transfer(geom, attrs, &new_geom, &surf, &mut new_attrs, stack, voxel).ok_or(DynaMeshError::PaintCannotFollow)?;
        report.paint.ms = ms(t);
    }

    let t = now();
    let old_geom = std::mem::replace(geom, new_geom);
    let old_topo = topo.take();
    let old_attrs = std::mem::replace(attrs, new_attrs);
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot { label: "Voxel Remesh", geom: old_geom, topo: old_topo, attrs: old_attrs });
    }
    pbvh.invalidate();
    report.result = EditResult { vert_count: nv as u32, edge_count: (nq * 2) as u32, face_count: nq as u32, tri_count: (nq * 2) as u32 };
    dirty.mark_all_dirty(report.result.vert_count);
    report.stage_ms[7] = ms(t);
    if let Some(j) = job {
        j.set_progress(1.0);
    }
    Ok(report)
}

/// The voxel remesh as its older callers ask for it: a voxel size and a number of smoothing
/// passes, and the counts of the mesh afterwards whether it changed or not.
#[allow(clippy::too_many_arguments)]
pub fn voxel_remesh(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    voxel_size: f32,
    smooth_iterations: u32,
) -> EditResult {
    let params = DynaMeshParams { size: DynaSize::EdgeLength(voxel_size), smooth_iterations, ..Default::default() };
    match dynamesh(geom, topo, attrs, pbvh, dirty, undo, &params, None) {
        Ok(report) => report.result,
        Err(_) => unchanged(geom, topo),
    }
}
