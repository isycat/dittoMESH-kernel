//! Carries attributes from the old mesh to the remeshed one. Every new vertex knows the source
//! triangle it lies on and its weights there, and every new quad knows the source triangle its
//! lattice edge crossed, so nothing is searched for.

use super::extract::Surface;
use super::rays::{SendPtr, par_fill};
use super::runs::NO_TRI;
use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;

/// Where each new vertex reads its values: three old vertices and their weights.
struct VertexSources {
    corners: Vec<[u32; 3]>,
    weights: Vec<[f32; 3]>,
    /// The corner with the largest weight, for values that cannot be blended.
    nearest: Vec<u32>,
}

/// Gives every vertex an old triangle. One made only by filled nodes or by a cap over a hole has
/// none of its own and takes that of a neighbour across a quad edge, ring by ring.
pub(super) fn spread_sources(quads: &[[u32; 4]], tri: &mut [u32], bary: &mut [[f32; 2]]) {
    if !tri.contains(&NO_TRI) {
        return;
    }
    let mut active: Vec<usize> = quads
        .iter()
        .enumerate()
        .filter_map(|(qi, q)| q.iter().any(|&v| tri[v as usize] == NO_TRI).then_some(qi))
        .collect();
    if active.is_empty() {
        return;
    }
    let mut written = BitSet::new(tri.len());
    let mut writes: Vec<(usize, u32, [f32; 2])> = Vec::new();
    let mut next_active: Vec<usize> = Vec::with_capacity(active.len());
    for _ in 0..64 {
        writes.clear();
        next_active.clear();
        for &qi in &active {
            let q = quads[qi];
            let edges = [(q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])];
            for (a_u32, b_u32) in edges {
                let (a, b) = (a_u32 as usize, b_u32 as usize);
                if tri[a] == NO_TRI && tri[b] != NO_TRI && !written.get(a) {
                    written.set(a, true);
                    writes.push((a, tri[b], bary[b]));
                } else if tri[b] == NO_TRI && tri[a] != NO_TRI && !written.get(b) {
                    written.set(b, true);
                    writes.push((b, tri[a], bary[a]));
                }
            }
            if q.iter().any(|&v| {
                let vi = v as usize;
                tri[vi] == NO_TRI && !written.get(vi)
            }) {
                next_active.push(qi);
            }
        }
        if writes.is_empty() {
            break;
        }
        for &(v, t, b) in &writes {
            tri[v] = t;
            bary[v] = b;
            written.set(v, false);
        }
        if next_active.is_empty() {
            break;
        }
        std::mem::swap(&mut active, &mut next_active);
    }
}

/// The old triangle of every vertex, and the weights of its second and third corner there.
pub(super) fn vertex_triangles(surf: &Surface) -> (Vec<u32>, Vec<[f32; 2]>) {
    let mut tri = surf.vert_tri.clone();
    let mut bary = surf.vert_bary.clone();
    spread_sources(&surf.quads, &mut tri, &mut bary);
    (tri, bary)
}

/// Gives every vertex a source.
fn vertex_sources(old: &GeometryStore, surf: &Surface) -> VertexSources {
    let nv = surf.vert_tri.len();
    let old_vc = old.vertex_count() as u32;
    let (tri, bary) = vertex_triangles(surf);
    let mut corners: Vec<[u32; 3]> = Vec::with_capacity(nv);
    let mut weights: Vec<[f32; 3]> = Vec::with_capacity(nv);
    let mut nearest: Vec<u32> = Vec::with_capacity(nv);
    // SAFETY: primitive `Copy` types; every index `0..nv` is written below.
    unsafe {
        corners.set_len(nv);
        weights.set_len(nv);
        nearest.set_len(nv);
    }
    let (pc, pw, pn) = (SendPtr(corners.as_mut_ptr()), SendPtr(weights.as_mut_ptr()), SendPtr(nearest.as_mut_ptr()));
    let (tri, bary) = (&tri, &bary);
    parallel_for(nv, 8192, |b, e| {
        let (pc, pw, pn) = (pc, pw, pn);
        for v in b..e {
            let t = tri[v];
            let valid = if t != NO_TRI {
                let base = t as usize * 3;
                old.tri_indices.get(base..base + 3).filter(|idx| idx.iter().all(|&i| i < old_vc))
            } else {
                None
            };
            if let Some(idx) = valid {
                let w = [1.0 - bary[v][0] - bary[v][1], bary[v][0], bary[v][1]];
                let near = if w[0] >= w[1] && w[0] >= w[2] { idx[0] } else if w[1] >= w[2] { idx[1] } else { idx[2] };
                unsafe {
                    *pc.0.add(v) = [idx[0], idx[1], idx[2]];
                    *pw.0.add(v) = w;
                    *pn.0.add(v) = near;
                }
            } else {
                unsafe {
                    *pc.0.add(v) = [0; 3];
                    *pw.0.add(v) = [0.0; 3];
                    *pn.0.add(v) = u32::MAX;
                }
            }
        }
    });
    VertexSources { corners, weights, nearest }
}

fn blend<const N: usize>(data: &[[f32; N]], src: &VertexSources) -> Vec<[f32; N]> {
    par_fill(src.nearest.len(), |v| {
        if src.nearest[v] == u32::MAX {
            return [0.0; N];
        }
        let (c, w) = (src.corners[v], src.weights[v]);
        let d = [data[c[0] as usize], data[c[1] as usize], data[c[2] as usize]];
        let mut out = [0.0f32; N];
        for n in 0..N {
            // Rounding must not carry a value past the three it is blended from: a mask of 1
            // stays exactly 1.
            let (lo, hi) = (d[0][n].min(d[1][n]).min(d[2][n]), d[0][n].max(d[1][n]).max(d[2][n]));
            let x = d[0][n] * w[0] + d[1][n] * w[1] + d[2][n] * w[2];
            out[n] = if x >= lo && x <= hi { x } else if x > hi { hi } else { lo };
        }
        out
    })
}

fn blend_f32(data: &[f32], src: &VertexSources) -> Vec<f32> {
    par_fill(src.nearest.len(), |v| {
        if src.nearest[v] == u32::MAX {
            return 0.0;
        }
        let (c, w) = (src.corners[v], src.weights[v]);
        let (d0, d1, d2) = (data[c[0] as usize], data[c[1] as usize], data[c[2] as usize]);
        let (lo, hi) = (d0.min(d1).min(d2), d0.max(d1).max(d2));
        let x = d0 * w[0] + d1 * w[1] + d2 * w[2];
        if x >= lo && x <= hi { x } else if x > hi { hi } else { lo }
    })
}

fn nearest<T: Copy + Default + Send + Sync>(data: &[T], src: &VertexSources) -> Vec<T> {
    par_fill(src.nearest.len(), |v| if src.nearest[v] == u32::MAX { T::default() } else { data[src.nearest[v] as usize] })
}

fn pick<T: Copy + Default + Send + Sync>(data: &[T], from: &[u32]) -> Vec<T> {
    par_fill(from.len(), |i| data.get(from[i] as usize).copied().unwrap_or_default())
}

/// The values of `col` at `from`.
pub(super) fn pick_column(col: &AttrColumn, from: &[u32]) -> AttrColumn {
    match col {
        AttrColumn::F32(d) => AttrColumn::F32(pick(d, from)),
        AttrColumn::Vec2(d) => AttrColumn::Vec2(pick(d, from)),
        AttrColumn::Vec3(d) => AttrColumn::Vec3(pick(d, from)),
        AttrColumn::Vec4(d) => AttrColumn::Vec4(pick(d, from)),
        AttrColumn::U32(d) => AttrColumn::U32(pick(d, from)),
        AttrColumn::I32(d) => AttrColumn::I32(pick(d, from)),
        AttrColumn::U8(d) => AttrColumn::U8(pick(d, from)),
        AttrColumn::U16x4(d) => AttrColumn::U16x4(pick(d, from)),
        AttrColumn::U64(d) => AttrColumn::U64(pick(d, from)),
    }
}

/// The old face each new quad takes its face values from, `u32::MAX` for none: the face of the
/// triangle the quad's own lattice edge crossed, else that of a triangle one of its corners lies on.
fn face_sources(old: &GeometryStore, surf: &Surface) -> Vec<u32> {
    par_fill(surf.quads.len(), |q| {
        let mut t = surf.quad_tri[q];
        if t == NO_TRI {
            t = surf.quads[q].iter().map(|&v| surf.vert_tri[v as usize]).find(|&t| t != NO_TRI).unwrap_or(NO_TRI);
        }
        if t == NO_TRI {
            return u32::MAX;
        }
        old.tri_to_face.get(t as usize).copied().unwrap_or(t)
    })
}

/// The attribute store of the remeshed surface, read from the old mesh.
pub(super) fn transfer_attributes(old: &GeometryStore, old_attrs: &AttributeStore, surf: &Surface) -> AttributeStore {
    let (nv, nq) = (surf.vert_tri.len(), surf.quads.len());
    let (edge_count, corner_count, tri_corners) = (nq * 2, nq * 4, nq * 6);
    let old_vc = old.vertex_count();
    let mut out = AttributeStore::new(nv, edge_count, nq, corner_count);
    out.mask_disabled = old_attrs.mask_disabled;

    let wants_vertex = old_attrs.columns.keys().any(|(d, _)| *d == AttrDomain::Vertex) || old_attrs.vert_hide.count_ones() > 0;
    let wants_face = old_attrs.columns.keys().any(|(d, _)| *d == AttrDomain::Face) || old_attrs.face_hide.count_ones() > 0;
    let verts = wants_vertex.then(|| vertex_sources(old, surf));
    let faces = wants_face.then(|| face_sources(old, surf));

    for ((domain, name), col) in &old_attrs.columns {
        let new_col = match domain {
            AttrDomain::Vertex if col.len() == old_vc => {
                let src = verts.as_ref().unwrap();
                // Skin weights go with their joint indices, which cannot be blended.
                let whole = name == semantic::SKIN_WEIGHTS4;
                match col {
                    AttrColumn::F32(d) => AttrColumn::F32(blend_f32(d, src)),
                    AttrColumn::Vec2(d) => AttrColumn::Vec2(blend(d, src)),
                    AttrColumn::Vec3(d) => AttrColumn::Vec3(blend(d, src)),
                    AttrColumn::Vec4(d) if !whole => AttrColumn::Vec4(blend(d, src)),
                    AttrColumn::Vec4(d) => AttrColumn::Vec4(nearest(d, src)),
                    AttrColumn::U32(d) => AttrColumn::U32(nearest(d, src)),
                    AttrColumn::I32(d) => AttrColumn::I32(nearest(d, src)),
                    AttrColumn::U8(d) => AttrColumn::U8(nearest(d, src)),
                    AttrColumn::U16x4(d) => AttrColumn::U16x4(nearest(d, src)),
                    AttrColumn::U64(d) => AttrColumn::U64(nearest(d, src)),
                }
            }
            AttrDomain::Face => pick_column(col, faces.as_ref().unwrap()),
            AttrDomain::Mesh => col.clone(),
            // Edges and corners have no counterpart on the new topology. The columns stay, empty of
            // values, so code that expects them still finds them at the right length.
            AttrDomain::Vertex => AttrColumn::new(col.attr_type(), nv),
            AttrDomain::Edge => AttrColumn::new(col.attr_type(), edge_count),
            AttrDomain::Corner => AttrColumn::new(col.attr_type(), if name == semantic::UV0 { tri_corners } else { corner_count }),
        };
        out.columns.insert((*domain, name.clone()), new_col);
    }

    if old_attrs.vert_hide.count_ones() > 0 {
        let src = verts.as_ref().unwrap();
        let mut hide = BitSet::new(nv);
        for v in 0..nv {
            let n = src.nearest[v] as usize;
            if n < old_attrs.vert_hide.len() && old_attrs.vert_hide.get(n) {
                hide.set(v, true);
            }
        }
        out.vert_hide = hide;
    }
    if old_attrs.face_hide.count_ones() > 0 {
        let from = faces.as_ref().unwrap();
        let mut hide = BitSet::new(nq);
        for (q, &f) in from.iter().enumerate() {
            if (f as usize) < old_attrs.face_hide.len() && old_attrs.face_hide.get(f as usize) {
                hide.set(q, true);
            }
        }
        out.face_hide = hide;
    }
    out
}
