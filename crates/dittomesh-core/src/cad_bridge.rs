//! Zero-copy CAD provenance bridge for hybrid CAD + Mesh workflows with `dittoCAD`.
//!
//! `dittomesh` never copies or reimplements CAD B-Rep geometry: instead, when `dittoCAD`'s kernel
//! tessellates a solid body, `dittomesh` ingests its packed positions/normals/triangles and stores
//! lightweight `CAD_BODY_ID` and `CAD_FACE_ID` columns on the `Face` domain so users can:
//! - Select, sculpt, UV-unwrap, or paint directly on CAD-origin faces with zero export/import friction.
//! - Query which B-Rep face/body a picked mesh triangle belongs to (`cad_provenance_of_face`) and route
//!   parametric B-Rep operations straight back to `dittoCAD`'s kernel.
//! - Locally replace tessellation patches when `dittoCAD` updates a subset of B-Rep faces.

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::topology::HalfEdgeMesh;

/// Identifies the originating `dittoCAD` B-Rep entity for a mesh face.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CadFaceRef {
    pub body_id: u64,
    pub face_id: u32,
    pub _pad: u32,
}

/// Ingests a tessellated CAD solid body directly from `dittoCAD` (interleaved f32 or f64 positions,
/// triangle indices, and per-triangle CAD B-Rep face IDs) into `dittomesh` with full provenance tracking.
#[allow(clippy::too_many_arguments)]
pub fn ingest_cad_tessellation(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    body_id: u64,
    positions_xyz: &[f32],
    normals_xyz: Option<&[f32]>,
    tri_indices: &[u32],
    tri_cad_face_ids: &[u32],
) {
    let vert_count = positions_xyz.len() / 3;
    let tri_count = tri_indices.len() / 3;

    let mut new_geom = GeometryStore::with_capacity(vert_count, tri_count);
    for chunk in positions_xyz[..vert_count * 3].chunks_exact(3) {
        new_geom.px.push(chunk[0]);
        new_geom.py.push(chunk[1]);
        new_geom.pz.push(chunk[2]);
    }
    if let Some(norms) = normals_xyz {
        let n_provided = (norms.len() / 3).min(vert_count);
        for chunk in norms[..n_provided * 3].chunks_exact(3) {
            new_geom.nx.push(chunk[0]);
            new_geom.ny.push(chunk[1]);
            new_geom.nz.push(chunk[2]);
        }
        if n_provided < vert_count {
            new_geom.nx.resize(vert_count, 0.0);
            new_geom.ny.resize(vert_count, 1.0);
            new_geom.nz.resize(vert_count, 0.0);
        }
    } else {
        new_geom.nx.resize(vert_count, 0.0);
        new_geom.ny.resize(vert_count, 1.0);
        new_geom.nz.resize(vert_count, 0.0);
    }
    new_geom.tri_indices.extend_from_slice(&tri_indices[..tri_count * 3]);
    new_geom.tri_to_face = (0..tri_count as u32).collect();
    if normals_xyz.is_none() {
        new_geom.recompute_normals_full();
    }
    new_geom.recompute_aabb();

    let new_topo = HalfEdgeMesh::from_triangles(vert_count, &new_geom.tri_indices);
    let mut new_attrs = AttributeStore::new(
        vert_count,
        new_topo.total_edge_slots(),
        new_topo.total_face_slots(),
        new_topo.total_corner_slots(),
    );

    if let AttrColumn::U64(bodies) = new_attrs.ensure_column(
        AttrDomain::Face,
        semantic::CAD_BODY_ID,
        AttrType::U64,
        tri_count,
    ) {
        bodies.fill(body_id);
    }

    if let AttrColumn::U32(cad_faces) = new_attrs.ensure_column(
        AttrDomain::Face,
        semantic::CAD_FACE_ID,
        AttrType::U32,
        tri_count,
    ) {
        for (i, slot) in cad_faces.iter_mut().enumerate() {
            *slot = tri_cad_face_ids.get(i).copied().unwrap_or(0);
        }
    }

    *geom = new_geom;
    *topo = Some(new_topo);
    *attrs = new_attrs;
    pbvh.invalidate();
    dirty.mark_all_dirty(vert_count as u32);
    dirty.mark_attribute_dirty(DirtyFlags::CAD_PROVENANCE, None);
}

/// Returns the originating `dittoCAD` `(body_id, face_id)` for a mesh face, if any.
pub fn cad_provenance_of_face(attrs: &AttributeStore, mesh_face: u32) -> Option<CadFaceRef> {
    let fi = mesh_face as usize;
    let body_id = match attrs.get(AttrDomain::Face, semantic::CAD_BODY_ID)? {
        AttrColumn::U64(v) => *v.get(fi)?,
        _ => return None,
    };
    let face_id = match attrs.get(AttrDomain::Face, semantic::CAD_FACE_ID)? {
        AttrColumn::U32(v) => *v.get(fi)?,
        _ => return None,
    };
    Some(CadFaceRef {
        body_id,
        face_id,
        _pad: 0,
    })
}

/// Selects all mesh faces belonging to a specific `dittoCAD` `(body_id, cad_face_id)`.
pub fn select_by_cad_face(attrs: &mut AttributeStore, body_id: u64, cad_face_id: u32) -> u32 {
    let body_key = (AttrDomain::Face, semantic::CAD_BODY_ID.to_string());
    let face_key = (AttrDomain::Face, semantic::CAD_FACE_ID.to_string());
    let (Some(AttrColumn::U64(bodies)), Some(AttrColumn::U32(faces))) =
        (attrs.columns.get(&body_key), attrs.columns.get(&face_key))
    else {
        return 0;
    };
    let sel_len = attrs.face_select.len();
    let mut count = 0u32;
    for (fi, (&b, &f)) in bodies.iter().zip(faces.iter()).enumerate() {
        if b == body_id && f == cad_face_id {
            count += 1;
            if fi < sel_len {
                attrs.face_select.set(fi, true);
            }
        }
    }
    count
}
